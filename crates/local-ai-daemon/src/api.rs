#![forbid(unsafe_code)]

use std::str::FromStr;
use std::sync::Arc;

use axum::Router;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Query, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Json, Response};
use axum::routing::{get, post};
use local_ai_core::{
    BackendKind, BenchmarkRecord, BenchmarkRunRequest, BenchmarkRunResponse, BenchmarksResponse,
    DashboardSnapshot, HistoryResponse, HistoryWindow, ModelActionRequest, ModelActionResponse,
    ModelRegistry, RouteDecision, StreamEvent,
};
use serde::Deserialize;
use tokio::sync::broadcast::error::RecvError;
use tracing::{debug, warn};

use crate::backends::{
    ModelActionErrorKind, backend_base_url, load_model, unload_model,
};
use crate::benchmark::{BenchmarkConfig, run_streaming_benchmark};
use crate::state::{DaemonState, now_epoch};

const DEFAULT_HISTORY_WINDOW: &str = "15m";
const DEFAULT_MAX_POINTS: usize = 300;
const MAX_ALLOWED_POINTS: usize = 2000;
const DEFAULT_BENCH_MAX_TOKENS: u32 = 128;
const DEFAULT_BENCH_PROMPT: &str =
    "Write a concise technical explanation of how KV caching speeds up autoregressive transformer decoding.";

pub fn router() -> Router<Arc<DaemonState>> {
    Router::new()
        .route("/api/v1/snapshot", get(snapshot_handler))
        .route("/api/v1/history", get(history_handler))
        .route("/api/v1/benchmarks", get(benchmarks_handler))
        .route("/api/v1/models/load", post(load_model_handler))
        .route("/api/v1/models/unload", post(unload_model_handler))
        .route("/api/v1/benchmarks/run", post(run_benchmark_handler))
        .route("/api/v1/stream", get(stream_ws_handler))
}

async fn snapshot_handler(State(state): State<Arc<DaemonState>>) -> Json<DashboardSnapshot> {
    Json(state.current_snapshot().await)
}

#[derive(Debug, Deserialize)]
struct HistoryQuery {
    window: Option<String>,
    max_points: Option<usize>,
}

async fn history_handler(
    State(state): State<Arc<DaemonState>>,
    Query(params): Query<HistoryQuery>,
) -> Response {
    let window_str = params
        .window
        .as_deref()
        .unwrap_or(DEFAULT_HISTORY_WINDOW)
        .trim();
    let window = match HistoryWindow::from_str(window_str) {
        Ok(w) => w,
        Err(err) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({ "error": err.to_string() })),
            )
                .into_response();
        }
    };

    let max_points = params
        .max_points
        .unwrap_or(DEFAULT_MAX_POINTS)
        .clamp(1, MAX_ALLOWED_POINTS);
    let now = now_epoch();

    let buckets = {
        let store = state
            .store
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match store.query_window(window, now, max_points) {
            Ok(b) => b,
            Err(err) => {
                warn!(error = %err, "history query failed");
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(serde_json::json!({ "error": "failed to query telemetry history" })),
                )
                    .into_response();
            }
        }
    };

    Json(HistoryResponse {
        window: window_str.to_string(),
        buckets,
    })
    .into_response()
}

async fn benchmarks_handler(State(state): State<Arc<DaemonState>>) -> Response {
    let benchmarks = {
        let store = state
            .store
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match store.list_benchmarks() {
            Ok(list) => list,
            Err(err) => {
                warn!(error = %err, "benchmarks list failed");
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(serde_json::json!({ "error": "failed to list benchmarks" })),
                )
                    .into_response();
            }
        }
    };
    Json(BenchmarksResponse { benchmarks }).into_response()
}

async fn resolve_target_for_action(
    state: &DaemonState,
    model: &str,
    explicit_backend: Option<BackendKind>,
) -> Result<(BackendKind, String, bool), String> {
    let probe = state.prober.probe_all(&state.config, false).await;
    if let Some(backend) = explicit_backend {
        let backend_state = probe.probes.get(backend);
        let target = state
            .registry
            .lookup(model)
            .and_then(|e| ModelRegistry::match_upstream_id(model, &e.folder, &backend_state.models))
            .or_else(|| ModelRegistry::match_upstream_id(model, model, &backend_state.models))
            .unwrap_or_else(|| model.to_string());
        return Ok((backend, target, backend_state.online));
    }

    match state.registry.resolve_route(model, false, &probe.probes) {
        RouteDecision::Matched {
            backend,
            target_model,
            backend_online,
            ..
        } => Ok((backend, target_model, backend_online)),
        RouteDecision::NotFound { requested } => Err(format!("Unknown model '{requested}'")),
    }
}

async fn load_model_handler(
    State(state): State<Arc<DaemonState>>,
    Json(req): Json<ModelActionRequest>,
) -> Response {
    handle_model_action(state, req, true).await
}

async fn unload_model_handler(
    State(state): State<Arc<DaemonState>>,
    Json(req): Json<ModelActionRequest>,
) -> Response {
    handle_model_action(state, req, false).await
}

async fn handle_model_action(
    state: Arc<DaemonState>,
    req: ModelActionRequest,
    is_load: bool,
) -> Response {
    let (backend, target_model, online) =
        match resolve_target_for_action(&state, &req.model, req.backend).await {
            Ok(resolved) => resolved,
            Err(msg) => {
                return (
                    StatusCode::NOT_FOUND,
                    Json(ModelActionResponse {
                        ok: false,
                        model: req.model,
                        backend: req.backend.unwrap_or(BackendKind::Unsloth),
                        message: msg,
                    }),
                )
                    .into_response();
            }
        };

    if !online {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(ModelActionResponse {
                ok: false,
                model: target_model,
                backend,
                message: format!("{backend} backend is offline"),
            }),
        )
            .into_response();
    }

    let result = if is_load {
        load_model(&state.client, &state.config, backend, &target_model).await
    } else {
        unload_model(&state.client, &state.config, backend, &target_model).await
    };

    match result {
        Ok(message) => {
            state.prober.invalidate_backend(backend).await;
            (
                StatusCode::OK,
                Json(ModelActionResponse {
                    ok: true,
                    model: target_model,
                    backend,
                    message,
                }),
            )
                .into_response()
        }
        Err(err) => {
            let status = match err.kind {
                ModelActionErrorKind::Offline => StatusCode::SERVICE_UNAVAILABLE,
                ModelActionErrorKind::Unsupported => StatusCode::NOT_IMPLEMENTED,
                ModelActionErrorKind::Upstream => StatusCode::BAD_GATEWAY,
            };
            (
                status,
                Json(ModelActionResponse {
                    ok: false,
                    model: target_model,
                    backend,
                    message: err.message,
                }),
            )
                .into_response()
        }
    }
}

async fn run_benchmark_handler(
    State(state): State<Arc<DaemonState>>,
    Json(req): Json<BenchmarkRunRequest>,
) -> Response {
    let (backend, target_model, online) =
        match resolve_target_for_action(&state, &req.model, req.backend).await {
            Ok(resolved) => resolved,
            Err(msg) => {
                return (
                    StatusCode::NOT_FOUND,
                    Json(serde_json::json!({ "ok": false, "error": msg })),
                )
                    .into_response();
            }
        };

    if !online {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({
                "ok": false,
                "error": format!("{backend} backend is offline")
            })),
        )
            .into_response();
    }

    let base_url = backend_base_url(&state.config, backend).to_string();
    let api_key = if backend == BackendKind::Unsloth {
        state.config.resolve_unsloth_api_key()
    } else {
        None
    };

    let cfg = BenchmarkConfig {
        model: target_model.clone(),
        backend,
        base_url,
        api_key,
        max_tokens: req.max_tokens.unwrap_or(DEFAULT_BENCH_MAX_TOKENS).clamp(1, 4096),
        prompt: req
            .prompt
            .filter(|p| !p.trim().is_empty())
            .unwrap_or_else(|| DEFAULT_BENCH_PROMPT.to_string()),
    };

    let _ = state.events_tx.send(StreamEvent::BenchmarkProgress {
        model: target_model.clone(),
        stage: "starting".to_string(),
        progress: 0.0,
    });

    let _wake_guard = state.wake_lock.acquire_inference().await;
    let _active_guard = state.enter_request(backend, &target_model);

    let fallback_hw = state.latest_hardware.read().await.clone();
    let hw_ref = Arc::clone(&state.latest_hardware);
    let hw_sampler = move || {
        hw_ref
            .try_read()
            .map(|g| g.clone())
            .unwrap_or_else(|_| fallback_hw.clone())
    };

    let _ = state.events_tx.send(StreamEvent::BenchmarkProgress {
        model: target_model.clone(),
        stage: "streaming".to_string(),
        progress: 0.25,
    });

    match run_streaming_benchmark(&state.client, &cfg, hw_sampler).await {
        Ok(record) => {
            {
                let mut store = state
                    .store
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if let Err(err) = store.upsert_benchmark(&record) {
                    warn!(error = %err, "failed to persist benchmark record");
                }
            }
            let _ = state.events_tx.send(StreamEvent::BenchmarkProgress {
                model: target_model,
                stage: "complete".to_string(),
                progress: 1.0,
            });
            (
                StatusCode::OK,
                Json(BenchmarkRunResponse { ok: true, record }),
            )
                .into_response()
        }
        Err(err) => {
            let _ = state.events_tx.send(StreamEvent::BenchmarkProgress {
                model: target_model.clone(),
                stage: "failed".to_string(),
                progress: 1.0,
            });
            let record = BenchmarkRecord {
                engine: backend.to_string(),
                model_id: target_model.clone(),
                display_name: target_model,
                quant: String::new(),
                size_gb: 0.0,
                context_tested: 0,
                total_tokens: 0,
                decode_tok_s: 0.0,
                prefill_tok_s: 0.0,
                ttft_ms: 0.0,
                elapsed_s: 0.0,
                draft_accept_pct: 0.0,
                peak_mem_gb: 0.0,
                avg_power_w: 0.0,
                tok_per_w: 0.0,
                joules_per_tok: 0.0,
                status: "error".to_string(),
                error: err,
                tags: Vec::new(),
                last_tested: chrono::Utc::now().to_rfc3339(),
            };
            (
                StatusCode::BAD_GATEWAY,
                Json(BenchmarkRunResponse { ok: false, record }),
            )
                .into_response()
        }
    }
}

async fn stream_ws_handler(
    ws: WebSocketUpgrade,
    State(state): State<Arc<DaemonState>>,
) -> Response {
    ws.on_upgrade(move |socket| handle_ws_client(socket, state))
}

async fn handle_ws_client(mut socket: WebSocket, state: Arc<DaemonState>) {
    let mut rx = state.events_tx.subscribe();

    let initial = state.current_snapshot().await;
    let initial_event = StreamEvent::Snapshot {
        snapshot: Box::new(initial),
    };
    if let Ok(json) = serde_json::to_string(&initial_event)
        && socket.send(Message::Text(json.into())).await.is_err()
    {
        return;
    }

    loop {
        tokio::select! {
            ev = rx.recv() => {
                match ev {
                    Ok(event) => {
                        let Ok(json) = serde_json::to_string(&event) else {
                            continue;
                        };
                        if socket.send(Message::Text(json.into())).await.is_err() {
                            break;
                        }
                    }
                    Err(RecvError::Lagged(skipped)) => {
                        debug!(skipped, "websocket stream lagged; continuing");
                    }
                    Err(RecvError::Closed) => break,
                }
            }
            incoming = socket.recv() => {
                match incoming {
                    Some(Ok(Message::Close(_))) | None => break,
                    Some(Ok(Message::Ping(payload))) => {
                        if socket.send(Message::Pong(payload)).await.is_err() {
                            break;
                        }
                    }
                    Some(Ok(_)) => {}
                    Some(Err(_)) => break,
                }
            }
        }
    }
}
