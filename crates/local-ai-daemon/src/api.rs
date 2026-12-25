#![forbid(unsafe_code)]

use std::str::FromStr;
use std::sync::Arc;

use axum::Router;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Path, Query, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Json, Response};
use axum::routing::{delete, get, post};
use bytes::Bytes;
use local_ai_core::{
    BackendKind, BenchmarkRecord, BenchmarkRunRequest, BenchmarkRunResponse, BenchmarksResponse,
    CodingEvalAppendResponse, CodingEvalRecord, CodingEvalsResponse, DashboardSnapshot,
    HistoryResponse, HistoryWindow, HiveEvent, HiveEventIngestRequest, HiveEventIngestResponse,
    HiveSnapshotResponse, ModelActionRequest, ModelActionResponse, ModelRegistry, ModelType,
    ProvidersResponse, RouteDecision, StreamEvent, TraceFilter, TracePruneResponse,
    append_coding_eval, evaluate_provider_statuses, scan_folder_readiness,
};
use serde::Deserialize;
use tokio::sync::broadcast::error::RecvError;
use tracing::{debug, warn};

use crate::backends::{
    ModelActionErrorKind, backend_base_url, load_model, unload_model,
};
use crate::benchmark::{BenchmarkConfig, run_streaming_benchmark};
use crate::otlp::{hive_events_from_span, parse_otlp_traces_http};
use crate::state::{DaemonState, now_epoch, now_epoch_ms};

const DEFAULT_HISTORY_WINDOW: &str = "15m";
const DEFAULT_MAX_POINTS: usize = 300;
const MAX_ALLOWED_POINTS: usize = 2000;
const DEFAULT_BENCH_MAX_TOKENS: u32 = 256;
const DEFAULT_BENCH_PROMPT: &str =
    "Write a concise technical explanation of how KV caching speeds up autoregressive transformer decoding.";
const DEFAULT_IMAGE_BENCH_PROMPT: &str =
    "Minimalist studio photograph of a matte black mechanical keyboard on dark obsidian glass, crisp white rim lighting";

pub fn router() -> Router<Arc<DaemonState>> {
    Router::new()
        .route("/v1/traces", post(ingest_otlp_traces_handler))
        .route("/api/v1/snapshot", get(snapshot_handler))
        .route("/api/v1/history", get(history_handler))
        .route("/api/v1/benchmarks", get(benchmarks_handler))
        .route(
            "/api/v1/coding-evals",
            get(coding_evals_handler).post(append_coding_eval_handler),
        )
        .route("/api/v1/traces", get(list_traces_handler))
        .route("/api/v1/traces/analytics", get(trace_analytics_handler))
        .route("/api/v1/traces/export", get(export_traces_handler))
        .route("/api/v1/traces/prune", delete(prune_traces_handler))
        .route("/api/v1/traces/{trace_id}", get(trace_detail_handler))
        .route("/api/v1/hive/state", get(hive_state_handler))
        .route("/api/v1/hive/events", post(ingest_hive_event_handler))
        .route("/api/v1/models/load", post(load_model_handler))
        .route("/api/v1/models/unload", post(unload_model_handler))
        .route("/api/v1/benchmarks/run", post(run_benchmark_handler))
        .route("/api/v1/providers", get(providers_handler))
        .route("/api/v1/stream", get(stream_ws_handler))
}

async fn providers_handler(State(state): State<Arc<DaemonState>>) -> Json<ProvidersResponse> {
    let gateway_url = format!("http://127.0.0.1:{}", state.config.port);
    Json(evaluate_provider_statuses(&state.config, &gateway_url))
}

async fn snapshot_handler(State(state): State<Arc<DaemonState>>) -> Json<DashboardSnapshot> {
    Json(state.current_snapshot().await)
}

async fn hive_state_handler(State(state): State<Arc<DaemonState>>) -> Json<HiveSnapshotResponse> {
    Json(state.hive_snapshot())
}

async fn ingest_hive_event_handler(
    State(state): State<Arc<DaemonState>>,
    Json(req): Json<HiveEventIngestRequest>,
) -> Response {
    let now_ms = now_epoch_ms();
    let fallback_req_id = format!("hive-ext-{}", state.next_request_id());
    match req.into_event(now_ms, &fallback_req_id) {
        Ok(event) => {
            let kind = event.kind_str().to_string();
            state.record_hive_event(event);
            (
                StatusCode::OK,
                Json(HiveEventIngestResponse { ok: true, kind }),
            )
                .into_response()
        }
        Err(err) => (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "ok": false, "error": err })),
        )
            .into_response(),
    }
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

async fn coding_evals_handler(State(state): State<Arc<DaemonState>>) -> Json<CodingEvalsResponse> {
    Json(state.coding_evals_response())
}

async fn append_coding_eval_handler(
    State(state): State<Arc<DaemonState>>,
    Json(mut record): Json<CodingEvalRecord>,
) -> Response {
    if record.model_id.trim().is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "ok": false, "error": "model_id is required" })),
        )
            .into_response();
    }
    if record.ts.trim().is_empty() {
        record.ts = chrono::Utc::now().to_rfc3339();
    }
    if record.task_type.trim().is_empty() {
        record.task_type = "code".to_string();
    }
    if record.attempts == 0 {
        record.attempts = 1;
    }
    if let Err(err) = append_coding_eval(&state.config.storage.coding_evals_path, &record) {
        warn!(error = %err, "failed to append coding eval JSONL record");
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "ok": false, "error": "failed to persist coding eval" })),
        )
            .into_response();
    }
    state.invalidate_coding_eval_cache();
    let refreshed = state.coding_evals_response();
    (
        StatusCode::OK,
        Json(CodingEvalAppendResponse {
            ok: true,
            total_records: refreshed.total_records,
        }),
    )
        .into_response()
}

async fn resolve_target_for_action(
    state: &DaemonState,
    model: &str,
    explicit_backend: Option<BackendKind>,
) -> Result<(BackendKind, String, bool), String> {
    let probe = state.prober.probe_all(&state.config, false).await;
    let is_image = state
        .registry
        .lookup(model)
        .is_some_and(|e| e.model_type == ModelType::Image);
    if let Some(backend) = explicit_backend {
        let backend_state = probe.probes.get(backend);
        let entry_opt = state.registry.lookup(model);
        let target = entry_opt
            .and_then(|e| {
                if is_image {
                    let img_ids: Vec<String> = backend_state
                        .models
                        .iter()
                        .filter(|m| {
                            let ml = m.to_ascii_lowercase();
                            (ml.contains("image") || ml.contains("flux") || ml.contains("sdxl"))
                                && !ml.contains("vl-")
                                && !ml.contains("text-encoder")
                        })
                        .cloned()
                        .collect();
                    ModelRegistry::match_upstream_id(model, &e.folder, &img_ids)
                } else {
                    None
                }
                .or_else(|| {
                    ModelRegistry::match_upstream_id(model, &e.folder, &backend_state.models)
                })
            })
            .or_else(|| ModelRegistry::match_upstream_id(model, model, &backend_state.models))
            .unwrap_or_else(|| {
                if is_image {
                    "Qwen-Image-2.1-Turbo/qwen-image-2.1-turbo-Q8_0".to_string()
                } else {
                    entry_opt
                        .map(|e| e.folder.clone())
                        .unwrap_or_else(|| model.to_string())
                }
            });
        return Ok((backend, target, backend_state.online));
    }

    match state.registry.resolve_route(model, is_image, &probe.probes) {
        RouteDecision::Matched {
            backend,
            target_model,
            backend_online,
            ..
        } => Ok((backend, target_model, backend_online)),
        RouteDecision::NotFound { requested } => Err(format!("Unknown model '{requested}'")),
    }
}

fn infer_quant_from_id(id: &str, backend: BackendKind) -> String {
    let upper = id.to_ascii_uppercase();
    for pat in [
        "UD-Q4_K_XL",
        "UD-Q8_K_XL",
        "UD-IQ4_XS",
        "Q4_K_M",
        "Q4_K_S",
        "Q5_K_M",
        "Q6_K",
        "Q8_0",
        "SQ-96",
        "SQ96",
        "ULTRA",
        "IQ3_S",
        "IQ1_M",
        "BF16",
        "FP16",
        "FP8",
    ] {
        if upper.contains(pat) {
            return pat.to_string();
        }
    }
    match backend {
        BackendKind::Strata => "STRATA".to_string(),
        BackendKind::Ollama => "OLLAMA".to_string(),
        BackendKind::LlamaServer => "GGUF".to_string(),
        BackendKind::Unsloth => "GGUF".to_string(),
        BackendKind::Remote => "REMOTE".to_string(),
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
    // Support benchmarking online remote/ephemeral models addressed as `<node>/<model>`.
    let effective_nodes = state.config.effective_remote_nodes();
    if let Some((prefix, stripped_model)) = req.model.split_once('/')
        && let Some(remote_node) = effective_nodes
            .iter()
            .find(|n| n.name.eq_ignore_ascii_case(prefix.trim()) && !n.url.is_empty())
        && !stripped_model.trim().is_empty()
    {
        let target_model = stripped_model.trim().to_string();
        let node_name = remote_node.name.clone();
        let remote_statuses = state.remote_prober.probe_all(&state.config, false).await;
        let node_online = remote_statuses
            .iter()
            .find(|s| s.name.eq_ignore_ascii_case(&node_name))
            .is_some_and(|s| s.online);
        if !node_online {
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(serde_json::json!({
                    "ok": false,
                    "error": format!("Remote node '{node_name}' is offline")
                })),
            )
                .into_response();
        }
        let api_key = remote_node
            .api_key_env
            .as_deref()
            .and_then(|k| state.config.resolve_env_secret(k));
        let max_tokens = req
            .max_tokens
            .unwrap_or(DEFAULT_BENCH_MAX_TOKENS)
            .clamp(1, 4096);
        let engine_name = format!("remote:{node_name}");
        let mut tags = vec![format!("NODE:{}", node_name.to_ascii_uppercase())];
        if remote_node.ephemeral {
            tags.push("EPHEMERAL".to_string());
        }
        let cfg = BenchmarkConfig {
            model: target_model.clone(),
            display_name: format!("{node_name}/{target_model}"),
            backend: BackendKind::Remote,
            engine_override: Some(engine_name.clone()),
            base_url: remote_node.api_base_url(),
            api_key,
            max_tokens,
            prompt: req
                .prompt
                .filter(|p| !p.trim().is_empty())
                .unwrap_or_else(|| DEFAULT_BENCH_PROMPT.to_string()),
            quant: infer_quant_from_id(&target_model, BackendKind::Remote),
            size_gb: 0.0,
            context_tested: max_tokens,
            tags: tags.clone(),
            is_image: false,
        };

        let _ = state.events_tx.send(StreamEvent::BenchmarkProgress {
            model: cfg.display_name.clone(),
            stage: "streaming".to_string(),
            progress: 0.25,
        });
        let _wake_guard = state.wake_lock.acquire_inference().await;
        let fallback_hw = state.latest_hardware.read().await.clone();
        let hw_ref = Arc::clone(&state.latest_hardware);
        let hw_sampler = move || {
            hw_ref
                .try_read()
                .map(|g| g.clone())
                .unwrap_or_else(|_| fallback_hw.clone())
        };
        return match run_streaming_benchmark(&state.client, &cfg, hw_sampler).await {
            Ok(record) => {
                {
                    let mut store = state
                        .store
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    if let Err(err) = store.upsert_benchmark(&record) {
                        warn!(error = %err, "failed to persist remote benchmark record");
                    } else if let Err(err) =
                        store.export_benchmarks_json(&state.config.storage.benchmarks_path)
                    {
                        warn!(error = %err, "failed to export benchmarks JSON");
                    }
                }
                let _ = state.events_tx.send(StreamEvent::BenchmarkProgress {
                    model: cfg.display_name,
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
                    model: cfg.display_name.clone(),
                    stage: "failed".to_string(),
                    progress: 1.0,
                });
                let record = BenchmarkRecord {
                    engine: engine_name,
                    model_id: target_model,
                    display_name: cfg.display_name,
                    quant: cfg.quant,
                    size_gb: 0.0,
                    context_tested: max_tokens,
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
                    status: "ERROR".to_string(),
                    error: err,
                    tags,
                    last_tested: chrono::Local::now().to_rfc3339(),
                };
                {
                    let mut store = state
                        .store
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    if let Err(store_err) = store.upsert_benchmark(&record) {
                        warn!(error = %store_err, "failed to persist failed remote benchmark record");
                    } else if let Err(export_err) =
                        store.export_benchmarks_json(&state.config.storage.benchmarks_path)
                    {
                        warn!(error = %export_err, "failed to export benchmarks JSON");
                    }
                }
                (
                    StatusCode::BAD_GATEWAY,
                    Json(BenchmarkRunResponse { ok: false, record }),
                )
                    .into_response()
            }
        };
    }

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

    let probe = state.prober.probe_all(&state.config, false).await;
    let entry_opt = state
        .registry
        .lookup(&req.model)
        .or_else(|| state.registry.lookup(&target_model));
    let is_image = entry_opt.is_some_and(|e| e.model_type == ModelType::Image)
        || target_model.to_ascii_lowercase().contains("qwen-image");
    let display_name = entry_opt
        .map(|e| e.alias.clone())
        .unwrap_or_else(|| req.model.clone());
    let size_gb = entry_opt
        .and_then(|e| {
            state
                .config
                .models_dir
                .as_deref()
                .map(|dir| scan_folder_readiness(dir, &e.folder).size_gb)
        })
        .or_else(|| {
            state.config.models_dir.as_deref().map(|dir| {
                let folder = target_model.split('/').next().unwrap_or(&target_model);
                scan_folder_readiness(dir, folder).size_gb
            })
        })
        .or_else(|| probe.backend_meta(backend).get(&target_model).map(|m| m.size_gb))
        .unwrap_or(0.0);
    let max_tokens = req
        .max_tokens
        .unwrap_or(DEFAULT_BENCH_MAX_TOKENS)
        .clamp(1, 4096);
    let context_tested = probe
        .backend_meta(backend)
        .get(&target_model)
        .and_then(|m| m.context_length)
        .unwrap_or(max_tokens);
    let quant = if is_image {
        "IMAGE-GEN".to_string()
    } else {
        infer_quant_from_id(&target_model, backend)
    };
    let mut tags = Vec::new();
    if backend == BackendKind::Strata {
        tags.push("STRATA".to_string());
    }
    if is_image {
        tags.push("IMAGE-GEN".to_string());
    }

    let cfg = BenchmarkConfig {
        model: target_model.clone(),
        display_name: display_name.clone(),
        backend,
        engine_override: None,
        base_url,
        api_key,
        max_tokens,
        prompt: req
            .prompt
            .filter(|p| !p.trim().is_empty())
            .unwrap_or_else(|| {
                if is_image {
                    DEFAULT_IMAGE_BENCH_PROMPT.to_string()
                } else {
                    DEFAULT_BENCH_PROMPT.to_string()
                }
            }),
        quant: quant.clone(),
        size_gb,
        context_tested,
        tags: tags.clone(),
        is_image,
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
        stage: if is_image { "generating" } else { "streaming" }.to_string(),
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
                } else if let Err(err) =
                    store.export_benchmarks_json(&state.config.storage.benchmarks_path)
                {
                    warn!(error = %err, "failed to export benchmarks JSON");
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
                display_name,
                quant,
                size_gb,
                context_tested,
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
                status: "ERROR".to_string(),
                error: err,
                tags,
                last_tested: chrono::Local::now().to_rfc3339(),
            };
            {
                let mut store = state
                    .store
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if let Err(store_err) = store.upsert_benchmark(&record) {
                    warn!(error = %store_err, "failed to persist failed benchmark record");
                } else if let Err(export_err) =
                    store.export_benchmarks_json(&state.config.storage.benchmarks_path)
                {
                    warn!(error = %export_err, "failed to export benchmarks JSON");
                }
            }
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

async fn ingest_otlp_traces_handler(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let content_type = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok());
    let project_hdr = headers
        .get("x-project-name")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let mut spans = match parse_otlp_traces_http(content_type, &body) {
        Ok(s) => s,
        Err(err) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({ "error": err })),
            )
                .into_response();
        }
    };

    if let Some(proj) = project_hdr {
        for sp in &mut spans {
            if sp.project_name == "otlp" || sp.project_name.trim().is_empty() {
                sp.project_name = proj.to_string();
            }
        }
    }

    let accepted = spans.len();
    if !spans.is_empty() {
        let hive_pairs: Vec<(HiveEvent, HiveEvent)> =
            spans.iter().map(hive_events_from_span).collect();
        let store = Arc::clone(&state.store);
        let res = tokio::task::spawn_blocking(move || {
            let mut guard = store
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.insert_llm_spans_batch(&spans)
        })
        .await;
        match res {
            Ok(Ok(())) => {
                for (dispatch, complete) in hive_pairs {
                    state.record_hive_event(dispatch);
                    state.record_hive_event(complete);
                }
            }
            Ok(Err(err)) => {
                warn!(error = %err, "failed to store ingested OTLP spans");
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(serde_json::json!({ "error": "failed to persist traces" })),
                )
                    .into_response();
            }
            Err(err) => {
                warn!(error = %err, "trace ingest task join failed");
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(serde_json::json!({ "error": "trace ingest interrupted" })),
                )
                    .into_response();
            }
        }
    }

    (
        StatusCode::OK,
        Json(serde_json::json!({
            "partialSuccess": {},
            "acceptedSpans": accepted
        })),
    )
        .into_response()
}

#[derive(Debug, Deserialize)]
struct TraceListQuery {
    node: Option<String>,
    model: Option<String>,
    project: Option<String>,
    status: Option<String>,
    q: Option<String>,
    since_ms: Option<i64>,
    min_latency_ms: Option<f64>,
    limit: Option<usize>,
    offset: Option<usize>,
    format: Option<String>,
}

impl TraceListQuery {
    fn into_filter(self) -> (TraceFilter, Option<String>) {
        let fmt = self.format;
        (
            TraceFilter {
                node: self.node,
                model: self.model,
                project: self.project,
                status: self.status,
                q: self.q,
                since_ms: self.since_ms,
                min_latency_ms: self.min_latency_ms,
                limit: self.limit,
                offset: self.offset,
            },
            fmt,
        )
    }
}

async fn list_traces_handler(
    State(state): State<Arc<DaemonState>>,
    Query(query): Query<TraceListQuery>,
) -> Response {
    let (filter, _) = query.into_filter();
    let store = Arc::clone(&state.store);
    let res = tokio::task::spawn_blocking(move || {
        let guard = store
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.query_traces(&filter)
    })
    .await;
    match res {
        Ok(Ok(payload)) => Json(payload).into_response(),
        Ok(Err(err)) => {
            warn!(error = %err, "list traces failed");
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({ "error": "failed to query traces" })),
            )
                .into_response()
        }
        Err(_) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": "trace query interrupted" })),
        )
            .into_response(),
    }
}

async fn trace_detail_handler(
    State(state): State<Arc<DaemonState>>,
    Path(trace_id): Path<String>,
) -> Response {
    let store = Arc::clone(&state.store);
    let res = tokio::task::spawn_blocking(move || {
        let guard = store
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.get_trace_detail(&trace_id)
    })
    .await;
    match res {
        Ok(Ok(Some(detail))) => Json(detail).into_response(),
        Ok(Ok(None)) => (
            StatusCode::NOT_FOUND,
            Json(serde_json::json!({ "error": "trace not found" })),
        )
            .into_response(),
        Ok(Err(err)) => {
            warn!(error = %err, "trace detail query failed");
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({ "error": "failed to load trace detail" })),
            )
                .into_response()
        }
        Err(_) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": "trace detail interrupted" })),
        )
            .into_response(),
    }
}

#[derive(Debug, Deserialize)]
struct TraceAnalyticsQuery {
    window: Option<String>,
}

async fn trace_analytics_handler(
    State(state): State<Arc<DaemonState>>,
    Query(query): Query<TraceAnalyticsQuery>,
) -> Response {
    let window = query.window.unwrap_or_else(|| "24h".to_string());
    let now_ms = (now_epoch() * 1000.0).round() as i64;
    let store = Arc::clone(&state.store);
    let res = tokio::task::spawn_blocking(move || {
        let guard = store
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.query_trace_analytics(&window, now_ms)
    })
    .await;
    match res {
        Ok(Ok(payload)) => Json(payload).into_response(),
        Ok(Err(err)) => {
            warn!(error = %err, "trace analytics query failed");
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({ "error": "failed to compute trace analytics" })),
            )
                .into_response()
        }
        Err(_) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": "trace analytics interrupted" })),
        )
            .into_response(),
    }
}

async fn export_traces_handler(
    State(state): State<Arc<DaemonState>>,
    Query(query): Query<TraceListQuery>,
) -> Response {
    let (filter, fmt_opt) = query.into_filter();
    let format = fmt_opt.unwrap_or_else(|| "jsonl".to_string());
    let is_csv = format.trim().eq_ignore_ascii_case("csv");
    let store = Arc::clone(&state.store);
    let fmt_c = format.clone();
    let res = tokio::task::spawn_blocking(move || {
        let guard = store
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.export_traces(&filter, &fmt_c)
    })
    .await;
    match res {
        Ok(Ok(body)) => {
            let (ct, ext) = if is_csv {
                ("text/csv; charset=utf-8", "csv")
            } else {
                ("application/x-ndjson; charset=utf-8", "jsonl")
            };
            Response::builder()
                .status(StatusCode::OK)
                .header(header::CONTENT_TYPE, ct)
                .header(
                    header::CONTENT_DISPOSITION,
                    format!("attachment; filename=\"local-ai-traces.{ext}\""),
                )
                .body(axum::body::Body::from(body))
                .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
        }
        Ok(Err(err)) => {
            warn!(error = %err, "trace export failed");
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({ "error": "failed to export traces" })),
            )
                .into_response()
        }
        Err(_) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": "trace export interrupted" })),
        )
            .into_response(),
    }
}

#[derive(Debug, Deserialize)]
struct TracePruneQuery {
    retention_days: Option<u32>,
    max_rows: Option<usize>,
}

async fn prune_traces_handler(
    State(state): State<Arc<DaemonState>>,
    Query(query): Query<TracePruneQuery>,
) -> Response {
    let retention_days = query
        .retention_days
        .unwrap_or(state.config.storage.trace_retention_days);
    let max_rows = query
        .max_rows
        .unwrap_or(state.config.storage.trace_max_rows);
    let now_ms = (now_epoch() * 1000.0).round() as i64;
    let store = Arc::clone(&state.store);
    let res = tokio::task::spawn_blocking(move || {
        let mut guard = store
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.prune_llm_spans(now_ms, retention_days, max_rows)
    })
    .await;
    match res {
        Ok(Ok(deleted)) => Json(TracePruneResponse { ok: true, deleted }).into_response(),
        Ok(Err(err)) => {
            warn!(error = %err, "trace prune failed");
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({ "ok": false, "error": "failed to prune traces" })),
            )
                .into_response()
        }
        Err(_) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "ok": false, "error": "trace prune interrupted" })),
        )
            .into_response(),
    }
}
