#![forbid(unsafe_code)]

use std::fs;
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::Router;
use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Json, Response};
use axum::routing::{get, post};
use bytes::Bytes;
use futures_util::StreamExt;
use local_ai_core::{
    AliasesResponse, AppConfig, BackendConfig, BackendKind, BenchmarkRunResponse,
    BenchmarksResponse, CodingEvalAppendResponse, CodingEvalRecord, CodingEvalsResponse,
    DashboardSnapshot, HealthResponse, HistoryResponse, ModelActionResponse, ModelsListResponse,
    SlotResidencyStatus, StreamEvent, TelemetryCollector, TelemetrySample, TelemetryStore,
    TraceAnalyticsResponse, TraceDetailResponse, TracePruneResponse, TracesListResponse,
    WakeLockMode, append_coding_eval,
};
use local_ai_daemon::{DaemonState, build_router};
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tokio::sync::{Notify, mpsc};
use tokio_tungstenite::connect_async;
use tokio_tungstenite::tungstenite::Message as WsMessage;

#[derive(Default)]
struct MockBackendLog {
    auth_headers: Mutex<Vec<(String, Option<String>)>>,
    ollama_generate_bodies: Mutex<Vec<Value>>,
    unsloth_chat_models: Mutex<Vec<String>>,
    strata_chat_models: Mutex<Vec<String>>,
    ollama_chat_models: Mutex<Vec<String>>,
}

#[derive(Clone)]
struct MockUnslothState {
    log: Arc<MockBackendLog>,
    sse_gate: Arc<Notify>,
    sse_first_chunk_sent: Arc<Notify>,
}

async fn spawn_axum(app: Router) -> (String, tokio::task::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("local addr");
    let url = format!("http://{addr}");
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (url, handle)
}

fn record_auth(log: &MockBackendLog, tag: &str, headers: &HeaderMap) {
    let auth = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    log.auth_headers
        .lock()
        .expect("lock")
        .push((tag.to_string(), auth));
}

fn mock_unsloth_router(state: MockUnslothState) -> Router {
    Router::new()
        .route(
            "/v1/models",
            get(|State(st): State<MockUnslothState>, headers: HeaderMap| async move {
                record_auth(&st.log, "unsloth:/v1/models", &headers);
                Json(json!({
                    "object": "list",
                    "data": [
                        {
                            "id": "Qwen4-35B-A3B/UD-Q4_K_XL",
                            "loaded": true,
                            "size_gb": 19.5,
                            "vram_gb": 19.5,
                            "context_length": 65536
                        },
                        {
                            "id": "Inkling-2-Mini/UD-Q4_K_XL",
                            "loaded": false,
                            "size_gb": 8.0
                        },
                        {
                            "id": "Inkling-2-Mini/vae",
                            "loaded": false
                        },
                        {
                            "id": "Strata-Qwen4-35B-A3B",
                            "loaded": false
                        }
                    ]
                }))
            }),
        )
        .route(
            "/v1/chat/completions",
            post(
                |State(st): State<MockUnslothState>, headers: HeaderMap, Json(body): Json<Value>| async move {
                    record_auth(&st.log, "unsloth:/v1/chat/completions", &headers);
                    let model = body
                        .get("model")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    st.log
                        .unsloth_chat_models
                        .lock()
                        .expect("lock")
                        .push(model.clone());

                    let wants_stream = body
                        .get("stream")
                        .and_then(Value::as_bool)
                        .unwrap_or(false);
                    if !wants_stream {
                        return Json(json!({
                            "id": "chatcmpl-test",
                            "object": "chat.completion",
                            "model": model,
                            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}]
                        }))
                        .into_response();
                    }

                    let gated = body
                        .get("messages")
                        .and_then(Value::as_array)
                        .and_then(|arr| arr.first())
                        .and_then(|m| m.get("content"))
                        .and_then(Value::as_str)
                        .is_some_and(|c| c.contains("GATE_TEST"));

                    let (tx, rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(8);
                    let gate = Arc::clone(&st.sse_gate);
                    let first_sent = Arc::clone(&st.sse_first_chunk_sent);
                    tokio::spawn(async move {
                        let c1 = format!(
                            "data: {}\n\n",
                            json!({"choices":[{"delta":{"content":"first"}}]})
                        );
                        let _ = tx.send(Ok(Bytes::from(c1))).await;
                        first_sent.notify_waiters();
                        if gated {
                            gate.notified().await;
                        }
                        let c2 = format!(
                            "data: {}\n\n",
                            json!({
                                "choices":[{"delta":{"content":" second"}}],
                                "usage":{"prompt_tokens":12,"completion_tokens":2}
                            })
                        );
                        let _ = tx.send(Ok(Bytes::from(c2))).await;
                        let _ = tx.send(Ok(Bytes::from_static(b"data: [DONE]\n\n"))).await;
                    });

                    let stream = futures_util::stream::unfold(rx, |mut r| async move {
                        r.recv().await.map(|item| (item, r))
                    });
                    Response::builder()
                        .status(StatusCode::OK)
                        .header(header::CONTENT_TYPE, "text/event-stream")
                        .body(Body::from_stream(stream))
                        .expect("sse response")
                },
            ),
        )
        .route(
            "/v1/load",
            post(|headers: HeaderMap, State(st): State<MockUnslothState>, Json(body): Json<Value>| async move {
                record_auth(&st.log, "unsloth:/v1/load", &headers);
                let model_path = body.get("model_path").and_then(Value::as_str).unwrap_or("");
                if model_path.is_empty() {
                    return (StatusCode::UNPROCESSABLE_ENTITY, Json(json!({"detail": "model_path required"}))).into_response();
                }
                (StatusCode::OK, Json(json!({"status": "loaded", "model": model_path}))).into_response()
            }),
        )
        .route(
            "/v1/unload",
            post(|headers: HeaderMap, State(st): State<MockUnslothState>, Json(body): Json<Value>| async move {
                record_auth(&st.log, "unsloth:/v1/unload", &headers);
                let model_path = body.get("model_path").and_then(Value::as_str).unwrap_or("");
                if model_path.is_empty() {
                    return (StatusCode::UNPROCESSABLE_ENTITY, Json(json!({"detail": "model_path required"}))).into_response();
                }
                (StatusCode::OK, Json(json!({"status": "unloaded", "model": model_path}))).into_response()
            }),
        )
        .with_state(state)
}

fn mock_ollama_router(log: Arc<MockBackendLog>) -> Router {
    Router::new()
        .route(
            "/api/tags",
            get(|State(log): State<Arc<MockBackendLog>>, headers: HeaderMap| async move {
                record_auth(&log, "ollama:/api/tags", &headers);
                Json(json!({
                    "models": [
                        { "name": "qwen3:14b", "size": 9_000_000_000u64 },
                        { "name": "nomic-embed-text:latest", "size": 274_000_000u64 }
                    ]
                }))
            }),
        )
        .route(
            "/api/ps",
            get(|State(log): State<Arc<MockBackendLog>>, headers: HeaderMap| async move {
                record_auth(&log, "ollama:/api/ps", &headers);
                Json(json!({
                    "models": [
                        {
                            "name": "qwen3:14b",
                            "size": 9_000_000_000u64,
                            "size_vram": 8_500_000_000u64,
                            "context_length": 40960
                        }
                    ]
                }))
            }),
        )
        .route(
            "/api/generate",
            post(
                |State(log): State<Arc<MockBackendLog>>, headers: HeaderMap, Json(body): Json<Value>| async move {
                    record_auth(&log, "ollama:/api/generate", &headers);
                    log.ollama_generate_bodies
                        .lock()
                        .expect("lock")
                        .push(body);
                    Json(json!({ "done": true }))
                },
            ),
        )
        .route(
            "/v1/chat/completions",
            post(
                |State(log): State<Arc<MockBackendLog>>, headers: HeaderMap, Json(body): Json<Value>| async move {
                    record_auth(&log, "ollama:/v1/chat/completions", &headers);
                    let model = body
                        .get("model")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    log.ollama_chat_models
                        .lock()
                        .expect("lock")
                        .push(model.clone());
                    let wants_stream = body
                        .get("stream")
                        .and_then(Value::as_bool)
                        .unwrap_or(false);
                    if wants_stream {
                        let body_sse = concat!(
                            "data: {\"choices\":[{\"delta\":{\"content\":\"hello\"}}]}\n\n",
                            "data: {\"choices\":[{\"delta\":{\"content\":\" world\"}}],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":2}}\n\n",
                            "data: [DONE]\n\n"
                        );
                        return Response::builder()
                            .status(StatusCode::OK)
                            .header(header::CONTENT_TYPE, "text/event-stream")
                            .body(Body::from(body_sse))
                            .expect("sse");
                    }
                    Json(json!({
                        "id": "chatcmpl-ollama",
                        "object": "chat.completion",
                        "model": model,
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}]
                    }))
                    .into_response()
                },
            ),
        )
        .with_state(log)
}

fn mock_strata_router(log: Arc<MockBackendLog>) -> Router {
    Router::new()
        .route(
            "/v1/models",
            get(|State(log): State<Arc<MockBackendLog>>, headers: HeaderMap| async move {
                record_auth(&log, "strata:/v1/models", &headers);
                Json(json!({
                    "object": "list",
                    "data": [
                        { "id": "Strata-Ling-3.2-Air/SQ-96", "loaded": true }
                    ]
                }))
            }),
        )
        .route(
            "/v1/load",
            post(|State(log): State<Arc<MockBackendLog>>, headers: HeaderMap, Json(body): Json<Value>| async move {
                record_auth(&log, "strata:/v1/load", &headers);
                let model = body.get("model").and_then(Value::as_str).unwrap_or("");
                if model != "Strata-Ling-3.2-Air/SQ-96" {
                    return (StatusCode::NOT_FOUND, Json(json!({"error": {"message": "model not found"}}))).into_response();
                }
                (StatusCode::OK, Json(json!({"status": "loaded"}))).into_response()
            }),
        )
        .route(
            "/v1/unload",
            post(|State(log): State<Arc<MockBackendLog>>, headers: HeaderMap, Json(body): Json<Value>| async move {
                record_auth(&log, "strata:/v1/unload", &headers);
                let model = body.get("model").and_then(Value::as_str).unwrap_or("");
                if model != "Strata-Ling-3.2-Air/SQ-96" {
                    return (StatusCode::NOT_FOUND, Json(json!({"error": {"message": "model not found"}}))).into_response();
                }
                (StatusCode::OK, Json(json!({"status": "unloaded"}))).into_response()
            }),
        )
        .route(
            "/v1/chat/completions",
            post(
                |State(log): State<Arc<MockBackendLog>>, headers: HeaderMap, Json(body): Json<Value>| async move {
                    record_auth(&log, "strata:/v1/chat/completions", &headers);
                    let model = body
                        .get("model")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    log.strata_chat_models
                        .lock()
                        .expect("lock")
                        .push(model.clone());
                    Json(json!({
                        "id": "chatcmpl-strata",
                        "object": "chat.completion",
                        "model": model,
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "ling"}, "finish_reason": "stop"}]
                    }))
                },
            ),
        )
        .with_state(log)
}

fn closed_local_url() -> String {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind temp");
    let port = listener.local_addr().expect("addr").port();
    drop(listener);
    format!("http://127.0.0.1:{port}")
}

fn build_test_daemon(
    unsloth_url: String,
    strata_url: String,
    ollama_url: String,
    hermes_env_path: std::path::PathBuf,
) -> Arc<DaemonState> {
    let config = AppConfig {
        host: "127.0.0.1".to_string(),
        port: 0,
        backends: BackendConfig {
            unsloth_url,
            llama_server_url: closed_local_url(),
            strata_url,
            ollama_url,
        },
        models_dir: None,
        hermes_env_path,
        wake_lock: Some(WakeLockMode::Off),
        storage: local_ai_core::StorageConfig {
            db_path: std::path::PathBuf::from(":memory:"),
            benchmarks_path: std::env::temp_dir().join(format!(
                "local-ai-dash-test-benchmarks-{}.json",
                std::process::id()
            )),
            ..Default::default()
        },
        ..Default::default()
    };
    let mut store = TelemetryStore::open_in_memory().expect("in-memory sqlite");
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_secs_f64();
    store
        .insert_sample(&TelemetrySample {
            ts: now - 10.0,
            cpu_busy: 12.5,
            gpu_busy: 5.0,
            system_mem_gb: 20.0,
            ..Default::default()
        })
        .expect("seed sample");
    let collector = TelemetryCollector::new();
    Arc::new(DaemonState::new(config, store, collector))
}

#[tokio::test]
async fn full_router_api_routing_auth_sse_ws_actions_and_benchmarks() {
    let dir = tempfile::tempdir().expect("tempdir");
    let env_file = dir.path().join(".env");
    let test_secret = "qa-dummy-unsloth-bearer-token-0001";
    fs::write(&env_file, format!("UNSLOTH_STUDIO_API_KEY=\"{test_secret}\"\n")).expect("write env");

    let log = Arc::new(MockBackendLog::default());
    let sse_gate = Arc::new(Notify::new());
    let sse_first_chunk_sent = Arc::new(Notify::new());

    let (unsloth_url, _u_h) = spawn_axum(mock_unsloth_router(MockUnslothState {
        log: Arc::clone(&log),
        sse_gate: Arc::clone(&sse_gate),
        sse_first_chunk_sent: Arc::clone(&sse_first_chunk_sent),
    }))
    .await;
    let (ollama_url, _o_h) = spawn_axum(mock_ollama_router(Arc::clone(&log))).await;
    let offline_strata_url = closed_local_url();

    let state = build_test_daemon(unsloth_url, offline_strata_url, ollama_url, env_file);
    let (daemon_url, _d_h) = spawn_axum(build_router(Arc::clone(&state))).await;
    let client = reqwest::Client::new();

    // 1. GET /health & GET /api/aliases
    let health: HealthResponse = client
        .get(format!("{daemon_url}/health"))
        .send()
        .await
        .expect("health")
        .error_for_status()
        .expect("200")
        .json()
        .await
        .expect("json");
    assert_eq!(health.status, "ok");
    assert_eq!(health.provider, "local");
    assert_eq!(health.aliases_count, 17);
    assert!(health.backends["unsloth"].online);
    assert_eq!(health.backends["unsloth"].models, 2); // /vae auxiliary excluded
    assert!(!health.backends["strata"].online);
    assert!(health.backends["ollama"].online);
    assert_eq!(health.backends["ollama"].models, 2);

    let aliases: AliasesResponse = client
        .get(format!("{daemon_url}/api/aliases"))
        .send()
        .await
        .expect("aliases")
        .error_for_status()
        .expect("200")
        .json()
        .await
        .expect("json");
    assert_eq!(aliases.aliases.len(), 17);

    // 2. GET /v1/models verifies real loaded residency
    let models_resp: ModelsListResponse = client
        .get(format!("{daemon_url}/v1/models"))
        .send()
        .await
        .expect("models")
        .error_for_status()
        .expect("200")
        .json()
        .await
        .expect("json");
    let qwen4 = models_resp.data.iter().find(|m| m.id == "qwen4").expect("qwen4");
    assert!(qwen4.loaded);
    assert_eq!(qwen4.backend, BackendKind::Unsloth);
    let inkling = models_resp.data.iter().find(|m| m.id == "inkling").expect("inkling");
    assert!(!inkling.loaded);
    let qwen3 = models_resp.data.iter().find(|m| m.id == "qwen3:14b").expect("qwen3:14b");
    assert!(qwen3.loaded);
    assert_eq!(qwen3.backend, BackendKind::Ollama);
    let embed = models_resp
        .data
        .iter()
        .find(|m| m.id == "nomic-embed-text:latest")
        .expect("embed");
    assert!(!embed.loaded);
    assert!(models_resp.data.iter().all(|m| !m.id.ends_with("/vae")));

    // 3. Routing regression: `ling` -> 503 backend_unavailable (never Inkling!), unknown -> 404
    let ling_resp = client
        .post(format!("{daemon_url}/v1/chat/completions"))
        .json(&json!({"model": "ling", "messages": [{"role": "user", "content": "hi"}]}))
        .send()
        .await
        .expect("ling");
    assert_eq!(ling_resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    let ling_body: Value = ling_resp.json().await.expect("json");
    assert_eq!(ling_body["error"]["code"], "backend_unavailable");
    assert!(
        log.unsloth_chat_models.lock().expect("lock").is_empty(),
        "ling must NEVER route to Unsloth/Inkling"
    );

    let unknown_resp = client
        .post(format!("{daemon_url}/v1/chat/completions"))
        .json(&json!({"model": "nonexistent-model-qa", "messages": [{"role": "user", "content": "hi"}]}))
        .send()
        .await
        .expect("unknown");
    assert_eq!(unknown_resp.status(), StatusCode::NOT_FOUND);
    let unknown_body: Value = unknown_resp.json().await.expect("json");
    assert_eq!(unknown_body["error"]["code"], "model_not_found");

    // 4. Auth hygiene + X-Local-AI-Backend header
    let unsloth_chat = client
        .post(format!("{daemon_url}/v1/chat/completions"))
        .header(header::AUTHORIZATION, "Bearer client-supplied-secret")
        .json(&json!({"model": "qwen4", "messages": [{"role": "user", "content": "ping"}]}))
        .send()
        .await
        .expect("qwen4 chat");
    assert_eq!(unsloth_chat.status(), StatusCode::OK);
    assert_eq!(
        unsloth_chat
            .headers()
            .get("x-local-ai-backend")
            .and_then(|v| v.to_str().ok()),
        Some("unsloth")
    );

    let ollama_chat = client
        .post(format!("{daemon_url}/v1/chat/completions"))
        .header(header::AUTHORIZATION, "Bearer client-supplied-secret")
        .json(&json!({"model": "qwen3:14b", "messages": [{"role": "user", "content": "ping"}]}))
        .send()
        .await
        .expect("ollama chat");
    assert_eq!(ollama_chat.status(), StatusCode::OK);
    assert_eq!(
        ollama_chat
            .headers()
            .get("x-local-ai-backend")
            .and_then(|v| v.to_str().ok()),
        Some("ollama")
    );

    {
        let auths = log.auth_headers.lock().expect("lock");
        let unsloth_auth = auths
            .iter()
            .find(|(tag, _)| tag == "unsloth:/v1/chat/completions")
            .expect("unsloth auth recorded");
        assert_eq!(
            unsloth_auth.1.as_deref(),
            Some(format!("Bearer {test_secret}").as_str())
        );
        let ollama_auth = auths
            .iter()
            .find(|(tag, _)| tag == "ollama:/v1/chat/completions")
            .expect("ollama auth recorded");
        assert_eq!(
            ollama_auth.1, None,
            "client Authorization header must be stripped for Ollama"
        );
    }

    // 5. WebSocket stream + Zero-buffering SSE pass-through + TokenPeek
    let ws_url = format!(
        "{}/api/v1/stream",
        daemon_url.replacen("http://", "ws://", 1)
    );
    let (mut ws_stream, _) = connect_async(&ws_url).await.expect("ws connect");
    let first_ws = tokio::time::timeout(Duration::from_secs(3), ws_stream.next())
        .await
        .expect("ws initial timeout")
        .expect("ws frame")
        .expect("ws ok");
    match first_ws {
        WsMessage::Text(txt) => {
            let ev: StreamEvent = serde_json::from_str(&txt).expect("parse StreamEvent");
            assert!(matches!(ev, StreamEvent::Snapshot { .. }));
        }
        other => panic!("expected text frame, got {other:?}"),
    }

    let sse_resp = client
        .post(format!("{daemon_url}/v1/chat/completions"))
        .json(&json!({
            "model": "qwen4",
            "stream": true,
            "messages": [{"role": "user", "content": "GATE_TEST"}]
        }))
        .send()
        .await
        .expect("sse send");
    assert_eq!(sse_resp.status(), StatusCode::OK);
    assert_eq!(
        sse_resp
            .headers()
            .get("x-local-ai-backend")
            .and_then(|v| v.to_str().ok()),
        Some("unsloth")
    );
    let mut byte_stream = sse_resp.bytes_stream();
    // First chunk must arrive BEFORE we notify sse_gate (proving zero buffering).
    let chunk1 = tokio::time::timeout(Duration::from_secs(2), byte_stream.next())
        .await
        .expect("first SSE chunk must stream without waiting for upstream EOF")
        .expect("chunk1 present")
        .expect("chunk1 ok");
    let chunk1_str = String::from_utf8_lossy(&chunk1);
    assert!(chunk1_str.contains("first"), "got: {chunk1_str}");

    sse_gate.notify_waiters();
    let mut rest = String::new();
    while let Some(c) = byte_stream.next().await {
        rest.push_str(&String::from_utf8_lossy(&c.expect("chunk")));
    }
    assert!(rest.contains("second") && rest.contains("[DONE]"), "rest: {rest}");

    let mut saw_token_peek = false;
    let mut saw_done_peek = false;
    for _ in 0..10 {
        if let Ok(Some(Ok(WsMessage::Text(txt)))) =
            tokio::time::timeout(Duration::from_millis(500), ws_stream.next()).await
            && let Ok(StreamEvent::TokenPeek { token, done, .. }) = serde_json::from_str(&txt)
        {
            if token == "first" {
                saw_token_peek = true;
            }
            if done {
                saw_done_peek = true;
                break;
            }
        }
    }
    assert!(saw_token_peek, "expected TokenPeek for 'first' over WS");
    assert!(saw_done_peek, "expected done TokenPeek over WS");

    // 6. Snapshot, history (valid + invalid), benchmarks
    let snap: DashboardSnapshot = client
        .get(format!("{daemon_url}/api/v1/snapshot"))
        .send()
        .await
        .expect("snapshot")
        .error_for_status()
        .expect("200")
        .json()
        .await
        .expect("json");
    assert!(!snap.slots.is_empty());

    let hist: HistoryResponse = client
        .get(format!("{daemon_url}/api/v1/history?window=1m"))
        .send()
        .await
        .expect("history")
        .error_for_status()
        .expect("200")
        .json()
        .await
        .expect("json");
    assert_eq!(hist.window, "1m");
    assert!(!hist.buckets.is_empty());

    let bad_hist = client
        .get(format!("{daemon_url}/api/v1/history?window=invalid_window"))
        .send()
        .await
        .expect("bad history");
    assert_eq!(bad_hist.status(), StatusCode::BAD_REQUEST);

    // 7. Model load/unload on Ollama + truthful 501 on Unsloth 404
    let load_ollama: ModelActionResponse = client
        .post(format!("{daemon_url}/api/v1/models/load"))
        .json(&json!({"model": "qwen3:14b"}))
        .send()
        .await
        .expect("load ollama")
        .error_for_status()
        .expect("200")
        .json()
        .await
        .expect("json");
    assert!(load_ollama.ok);
    assert_eq!(load_ollama.backend, BackendKind::Ollama);

    let unload_ollama: ModelActionResponse = client
        .post(format!("{daemon_url}/api/v1/models/unload"))
        .json(&json!({"model": "qwen3:14b"}))
        .send()
        .await
        .expect("unload ollama")
        .error_for_status()
        .expect("200")
        .json()
        .await
        .expect("json");
    assert!(unload_ollama.ok);

    {
        let gens = log.ollama_generate_bodies.lock().expect("lock");
        assert_eq!(gens.len(), 2);
        assert_eq!(gens[0]["keep_alive"], "10m");
        assert_eq!(gens[1]["keep_alive"], 0);
    }

    let load_unsloth = client
        .post(format!("{daemon_url}/api/v1/models/load"))
        .json(&json!({"model": "qwen4"}))
        .send()
        .await
        .expect("load unsloth");
    assert_eq!(load_unsloth.status(), StatusCode::OK);
    let load_unsloth_body: ModelActionResponse = load_unsloth.json().await.expect("json");
    assert!(load_unsloth_body.ok);
    assert_eq!(load_unsloth_body.backend, BackendKind::Unsloth);

    let unload_unsloth = client
        .post(format!("{daemon_url}/api/v1/models/unload"))
        .json(&json!({"model": "qwen4"}))
        .send()
        .await
        .expect("unload unsloth");
    assert_eq!(unload_unsloth.status(), StatusCode::OK);
    let unload_unsloth_body: ModelActionResponse = unload_unsloth.json().await.expect("json");
    assert!(unload_unsloth_body.ok);

    // 8. POST /api/v1/benchmarks/run persists & broadcasts BenchmarkProgress
    let bench_resp: BenchmarkRunResponse = client
        .post(format!("{daemon_url}/api/v1/benchmarks/run"))
        .json(&json!({"model": "qwen3:14b", "max_tokens": 16, "prompt": "say hi"}))
        .send()
        .await
        .expect("bench run")
        .error_for_status()
        .expect("200")
        .json()
        .await
        .expect("json");
    assert!(bench_resp.ok);
    assert_eq!(bench_resp.record.model_id, "qwen3:14b");
    assert_eq!(bench_resp.record.status, "PASSED");

    let list_bench: BenchmarksResponse = client
        .get(format!("{daemon_url}/api/v1/benchmarks"))
        .send()
        .await
        .expect("list bench")
        .error_for_status()
        .expect("200")
        .json()
        .await
        .expect("json");
    assert_eq!(list_bench.benchmarks.len(), 1);
    assert_eq!(list_bench.benchmarks[0].model_id, "qwen3:14b");

    let mut saw_bench_complete = false;
    for _ in 0..10 {
        if let Ok(Some(Ok(WsMessage::Text(txt)))) =
            tokio::time::timeout(Duration::from_millis(500), ws_stream.next()).await
            && let Ok(StreamEvent::BenchmarkProgress { stage, .. }) = serde_json::from_str(&txt)
            && stage == "complete"
        {
            saw_bench_complete = true;
            break;
        }
    }
    assert!(saw_bench_complete, "expected BenchmarkProgress(complete) over WS");
}

#[tokio::test]
async fn strata_online_strips_unsloth_auth_header() {
    let dir = tempfile::tempdir().expect("tempdir");
    let env_file = dir.path().join(".env");
    fs::write(&env_file, "UNSLOTH_STUDIO_API_KEY=\"qa-dummy-secret-2\"\n").expect("write env");

    let log = Arc::new(MockBackendLog::default());
    let (strata_url, _s_h) = spawn_axum(mock_strata_router(Arc::clone(&log))).await;
    let state = build_test_daemon(closed_local_url(), strata_url, closed_local_url(), env_file);
    let (daemon_url, _d_h) = spawn_axum(build_router(state)).await;

    let client = reqwest::Client::new();
    let resp = client
        .post(format!("{daemon_url}/v1/chat/completions"))
        .header(header::AUTHORIZATION, "Bearer client-secret")
        .json(&json!({"model": "ling", "messages": [{"role": "user", "content": "hi"}]}))
        .send()
        .await
        .expect("strata chat");
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        resp.headers()
            .get("x-local-ai-backend")
            .and_then(|v| v.to_str().ok()),
        Some("strata")
    );

    let load_strata = client
        .post(format!("{daemon_url}/api/v1/models/load"))
        .json(&json!({"model": "ling", "backend": "strata"}))
        .send()
        .await
        .expect("strata load");
    assert_eq!(load_strata.status(), StatusCode::OK);

    let unload_strata = client
        .post(format!("{daemon_url}/api/v1/models/unload"))
        .json(&json!({"model": "ling", "backend": "strata"}))
        .send()
        .await
        .expect("strata unload");
    assert_eq!(unload_strata.status(), StatusCode::OK);

    let auths = log.auth_headers.lock().expect("lock");
    assert!(
        auths
            .iter()
            .filter(|(tag, _)| tag.starts_with("strata:"))
            .all(|(_, auth)| auth.is_none()),
        "Authorization must be stripped for Strata: {auths:?}"
    );
}

#[tokio::test]
async fn llama_server_router_mode_and_models_dir_discovery() {
    let dir = tempfile::tempdir().expect("tempdir");
    let models_dir = dir.path().join("models");
    let falcon_dir = models_dir.join("Falcon-H1R-7B");
    fs::create_dir_all(&falcon_dir).expect("mkdir");
    fs::File::create(falcon_dir.join("Falcon-H1R-7B-Q4_K_M.gguf"))
        .expect("create gguf")
        .set_len(51 * 1024 * 1024)
        .expect("set_len");

    let loaded_flag = Arc::new(Mutex::new(false));
    let loaded_for_models = Arc::clone(&loaded_flag);
    let loaded_for_load = Arc::clone(&loaded_flag);
    let loaded_for_unload = Arc::clone(&loaded_flag);

    let mock_llama = Router::new()
        .route(
            "/v1/models",
            get(move || {
                let is_loaded = *loaded_for_models.lock().expect("lock");
                async move {
                    Json(json!({
                        "object": "list",
                        "data": [
                            {
                                "id": "Falcon-H1R-7B",
                                "status": { "value": if is_loaded { "loaded" } else { "unloaded" } }
                            }
                        ]
                    }))
                }
            }),
        )
        .route(
            "/models/load",
            post(move |Json(body): Json<Value>| {
                let flag = Arc::clone(&loaded_for_load);
                async move {
                    assert_eq!(body.get("model").and_then(Value::as_str), Some("Falcon-H1R-7B"));
                    *flag.lock().expect("lock") = true;
                    Json(json!({ "success": true }))
                }
            }),
        )
        .route(
            "/models/unload",
            post(move |Json(body): Json<Value>| {
                let flag = Arc::clone(&loaded_for_unload);
                async move {
                    assert_eq!(body.get("model").and_then(Value::as_str), Some("Falcon-H1R-7B"));
                    *flag.lock().expect("lock") = false;
                    Json(json!({ "success": true }))
                }
            }),
        )
        .route(
            "/v1/chat/completions",
            post(|Json(body): Json<Value>| async move {
                Json(json!({
                    "id": "chatcmpl-llama",
                    "object": "chat.completion",
                    "model": body.get("model").cloned().unwrap_or(json!("")),
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "router-ok"}, "finish_reason": "stop"}]
                }))
            }),
        );

    let (llama_url, _l_h) = spawn_axum(mock_llama).await;
    let config = AppConfig {
        host: "127.0.0.1".to_string(),
        port: 0,
        backends: BackendConfig {
            unsloth_url: closed_local_url(),
            llama_server_url: llama_url,
            strata_url: closed_local_url(),
            ollama_url: closed_local_url(),
        },
        models_dir: Some(models_dir),
        hermes_env_path: dir.path().join("missing.env"),
        wake_lock: Some(WakeLockMode::Off),
        ..Default::default()
    };
    let store = TelemetryStore::open_in_memory().expect("in-memory sqlite");
    let state = Arc::new(DaemonState::new(config, store, TelemetryCollector::new()));
    let (daemon_url, _d_h) = spawn_axum(build_router(state)).await;
    let client = reqwest::Client::new();

    // /health exposes llama-server online
    let health: HealthResponse = client
        .get(format!("{daemon_url}/health"))
        .send()
        .await
        .expect("health")
        .error_for_status()
        .expect("200")
        .json()
        .await
        .expect("json");
    assert!(health.backends["llama-server"].online);
    assert_eq!(health.backends["llama-server"].models, 1);

    // /api/v1/snapshot includes auto-discovered Falcon-H1R-7B
    let snap: DashboardSnapshot = client
        .get(format!("{daemon_url}/api/v1/snapshot"))
        .send()
        .await
        .expect("snapshot")
        .error_for_status()
        .expect("200")
        .json()
        .await
        .expect("json");
    let falcon = snap
        .models
        .iter()
        .find(|m| m.id == "Falcon-H1R-7B")
        .expect("Falcon-H1R-7B auto-discovered");
    assert_eq!(falcon.backend, BackendKind::LlamaServer);
    assert!(falcon.backend_online);
    assert!(!falcon.loaded);

    // Load model via daemon
    let load_resp: ModelActionResponse = client
        .post(format!("{daemon_url}/api/v1/models/load"))
        .json(&json!({"model": "Falcon-H1R-7B", "backend": "llama-server"}))
        .send()
        .await
        .expect("load")
        .error_for_status()
        .expect("200")
        .json()
        .await
        .expect("json");
    assert!(load_resp.ok);

    // Route chat completion to llama-server
    let chat_resp = client
        .post(format!("{daemon_url}/v1/chat/completions"))
        .json(&json!({"model": "Falcon-H1R-7B", "messages": [{"role": "user", "content": "hi"}]}))
        .send()
        .await
        .expect("chat");
    assert_eq!(chat_resp.status(), StatusCode::OK);
    assert_eq!(
        chat_resp
            .headers()
            .get("x-local-ai-backend")
            .and_then(|v| v.to_str().ok()),
        Some("llama-server")
    );

    // Snapshot now shows loaded
    let snap2: DashboardSnapshot = client
        .get(format!("{daemon_url}/api/v1/snapshot"))
        .send()
        .await
        .expect("snapshot2")
        .error_for_status()
        .expect("200")
        .json()
        .await
        .expect("json");
    assert!(
        snap2
            .models
            .iter()
            .find(|m| m.id == "Falcon-H1R-7B")
            .expect("falcon")
            .loaded
    );

    // Unload model via daemon
    let unload_resp: ModelActionResponse = client
        .post(format!("{daemon_url}/api/v1/models/unload"))
        .json(&json!({"model": "Falcon-H1R-7B", "backend": "llama-server"}))
        .send()
        .await
        .expect("unload")
        .error_for_status()
        .expect("200")
        .json()
        .await
        .expect("json");
    assert!(unload_resp.ok);
}

#[tokio::test]
async fn remote_node_prefix_routes_and_emits_otlp_protobuf() {
    let dir = tempfile::tempdir().expect("tempdir");
    let env_file = dir.path().join(".env");
    fs::write(&env_file, "").expect("write env");

    let seen_model = Arc::new(Mutex::new(None::<String>));
    let seen_model_srv = Arc::clone(&seen_model);
    let mock_remote = Router::new().route(
        "/v1/chat/completions",
        post(move |Json(body): Json<Value>| {
            let seen_model_srv = Arc::clone(&seen_model_srv);
            async move {
                let model = body
                    .get("model")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                *seen_model_srv.lock().expect("lock") = Some(model.clone());
                Json(json!({
                    "id": "chatcmpl-remote",
                    "object": "chat.completion",
                    "model": model,
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": "REMOTE_PROXY_OK"},
                        "finish_reason": "stop"
                    }],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}
                }))
            }
        }),
    );
    let (mock_remote_url, _r_h) = spawn_axum(mock_remote).await;

    let otlp_seen = Arc::new(Mutex::new(None::<(String, usize)>));
    let otlp_notify = Arc::new(Notify::new());
    let otlp_seen_srv = Arc::clone(&otlp_seen);
    let otlp_notify_srv = Arc::clone(&otlp_notify);
    let mock_otlp = Router::new().route(
        "/v1/traces",
        post(move |headers: HeaderMap, body: bytes::Bytes| {
            let otlp_seen_srv = Arc::clone(&otlp_seen_srv);
            let otlp_notify_srv = Arc::clone(&otlp_notify_srv);
            async move {
                let ct = headers
                    .get("content-type")
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or("")
                    .to_string();
                *otlp_seen_srv.lock().expect("lock") = Some((ct, body.len()));
                otlp_notify_srv.notify_one();
                StatusCode::OK
            }
        }),
    );
    let (mock_otlp_url, _o_h) = spawn_axum(mock_otlp).await;

    let config = AppConfig {
        host: "127.0.0.1".to_string(),
        port: 0,
        backends: BackendConfig {
            unsloth_url: closed_local_url(),
            llama_server_url: closed_local_url(),
            strata_url: closed_local_url(),
            ollama_url: closed_local_url(),
        },
        models_dir: None,
        hermes_env_path: env_file,
        wake_lock: Some(WakeLockMode::Off),
        otlp_traces_endpoint: Some(format!("{mock_otlp_url}/v1/traces")),
        otlp_project_name: "test-project".to_string(),
        remote_nodes: vec![local_ai_core::RemoteNode {
            name: "RemoteBox".to_string(),
            url: mock_remote_url,
            ephemeral: false,
            api_key_env: None,
        }],
        ..Default::default()
    };
    let store = TelemetryStore::open_in_memory().expect("in-memory sqlite");
    let state = Arc::new(DaemonState::new(config, store, TelemetryCollector::new()));
    let (daemon_url, _d_h) = spawn_axum(build_router(state)).await;

    let client = reqwest::Client::new();
    let resp = client
        .post(format!("{daemon_url}/v1/chat/completions"))
        .json(&json!({
            "model": "remotebox/test-35b",
            "messages": [{"role": "user", "content": "ping"}]
        }))
        .send()
        .await
        .expect("send");
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        resp.headers()
            .get("x-local-ai-backend")
            .and_then(|v| v.to_str().ok()),
        Some("remote:RemoteBox")
    );
    let body: Value = resp.json().await.expect("json");
    assert_eq!(
        body["choices"][0]["message"]["content"],
        "REMOTE_PROXY_OK"
    );
    assert_eq!(
        seen_model.lock().expect("lock").as_deref(),
        Some("test-35b")
    );

    tokio::time::timeout(std::time::Duration::from_secs(2), otlp_notify.notified())
        .await
        .expect("OTLP trace should arrive within 2s");
    let (ct, len) = otlp_seen
        .lock()
        .expect("lock")
        .clone()
        .expect("otlp payload");
    assert_eq!(ct, "application/x-protobuf");
    assert!(len > 0);
}

#[tokio::test]
async fn non_streaming_chat_completion_emits_token_peek_and_updates_tps() {
    let mock_upstream = Router::new()
        .route(
            "/v1/models",
            get(|| async {
                Json(json!({
                    "object": "list",
                    "data": [{
                        "id": "Ornith-1.5-35B-A3B/UD-Q4_K_XL",
                        "loaded": true
                    }]
                }))
            }),
        )
        .route(
            "/v1/chat/completions",
        post(|| async {
            Json(json!({
                "id": "chatcmpl-dspy-1",
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "```python\nprint('dspy ok')\n```"
                    },
                    "finish_reason": "stop"
                }],
                "usage": {
                    "prompt_tokens": 32,
                    "completion_tokens": 64,
                    "total_tokens": 96
                },
                "timings": {
                    "predicted_per_second": 99.5,
                    "prompt_per_second": 850.0
                }
            }))
        }),
    );
    let (mock_url, _m_h) = spawn_axum(mock_upstream).await;

    let tmp_dir = tempfile::tempdir().expect("tmp");
    let config = AppConfig {
        backends: BackendConfig {
            unsloth_url: mock_url,
            llama_server_url: "http://127.0.0.1:9".to_string(),
            strata_url: "http://127.0.0.1:9".to_string(),
            ollama_url: "http://127.0.0.1:9".to_string(),
        },
        storage: local_ai_core::StorageConfig {
            benchmarks_path: tmp_dir.path().join("bench.json"),
            ..Default::default()
        },
        ..Default::default()
    };
    let store = TelemetryStore::open_in_memory().expect("in-memory sqlite");
    let state = Arc::new(DaemonState::new(config, store, TelemetryCollector::new()));
    let mut events_rx = state.events_tx.subscribe();
    let (daemon_url, _d_h) = spawn_axum(build_router(Arc::clone(&state))).await;

    let resp = reqwest::Client::new()
        .post(format!("{daemon_url}/v1/chat/completions"))
        .json(&json!({
            "model": "unsloth/ornith",
            "stream": false,
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .send()
        .await
        .expect("send");
    assert_eq!(resp.status(), StatusCode::OK);
    let body: Value = resp.json().await.expect("json");
    assert_eq!(
        body["choices"][0]["message"]["content"],
        "```python\nprint('dspy ok')\n```"
    );

    let ev = tokio::time::timeout(Duration::from_secs(2), events_rx.recv())
        .await
        .expect("TokenPeek event emitted")
        .expect("channel ok");
    match ev {
        StreamEvent::TokenPeek {
            model,
            backend,
            token,
            decode_tps,
            done,
            request_id,
            source_label,
            node,
        } => {
            assert_eq!(backend, BackendKind::Unsloth);
            assert_eq!(model, "Ornith-1.5-35B-A3B/UD-Q4_K_XL");
            assert!(token.contains("print('dspy ok')"));
            assert!((decode_tps - 99.5).abs() < 0.01);
            assert!(done);
            assert!(request_id.as_deref().is_some_and(|id| id.contains('#')));
            assert!(source_label.as_deref().is_some_and(|l| l.contains('#')));
            assert_eq!(node, None);
        }
        other => panic!("expected TokenPeek event, got {other:?}"),
    }

    let rt = state.runtime.lock().expect("runtime lock");
    assert!((rt.decode_tps - 99.5).abs() < 0.01);
    assert!((rt.prefill_tps - 850.0).abs() < 0.01);
}

#[tokio::test]
async fn ephemeral_remote_nodes_probe_auth_stream_peek_otlp_and_503_when_offline() {
    let seen_models_auth: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
    let seen_chat_auth: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
    let seen_chat_model: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));

    let m_auth = Arc::clone(&seen_models_auth);
    let c_auth = Arc::clone(&seen_chat_auth);
    let c_model = Arc::clone(&seen_chat_model);

    let mock_remote = Router::new()
        .route(
            "/v1/models",
            get(move |headers: HeaderMap| {
                let m_auth = Arc::clone(&m_auth);
                async move {
                    *m_auth.lock().expect("lock") = headers
                        .get(header::AUTHORIZATION)
                        .and_then(|v| v.to_str().ok())
                        .map(str::to_string);
                    Json(json!({
                        "object": "list",
                        "data": [{"id": "demo-org/Remote-122B", "object": "model"}]
                    }))
                }
            }),
        )
        .route(
            "/v1/chat/completions",
            post(move |headers: HeaderMap, Json(body): Json<Value>| {
                let c_auth = Arc::clone(&c_auth);
                let c_model = Arc::clone(&c_model);
                async move {
                    *c_auth.lock().expect("lock") = headers
                        .get(header::AUTHORIZATION)
                        .and_then(|v| v.to_str().ok())
                        .map(str::to_string);
                    *c_model.lock().expect("lock") =
                        body.get("model").and_then(Value::as_str).map(str::to_string);

                    let chunks = vec![
                        Ok::<Bytes, std::io::Error>(Bytes::from(
                            "data: {\"id\":\"rem-1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"remote \"}}]}\n\n",
                        )),
                        Ok(Bytes::from(
                            "data: {\"id\":\"rem-1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"stream\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":14,\"completion_tokens\":9,\"total_tokens\":23}}\n\n",
                        )),
                        Ok(Bytes::from("data: [DONE]\n\n")),
                    ];
                    let stream = futures_util::stream::iter(chunks);
                    Response::builder()
                        .status(StatusCode::OK)
                        .header(header::CONTENT_TYPE, "text/event-stream")
                        .body(Body::from_stream(stream))
                        .expect("sse response")
                }
            }),
        );
    let (mock_remote_url, _r_h) = spawn_axum(mock_remote).await;

    let otlp_seen: Arc<Mutex<Option<(String, usize)>>> = Arc::new(Mutex::new(None));
    let otlp_notify = Arc::new(Notify::new());
    let otlp_seen_c = Arc::clone(&otlp_seen);
    let otlp_notify_c = Arc::clone(&otlp_notify);
    let mock_otlp = Router::new().route(
        "/v1/traces",
        post(move |headers: HeaderMap, body: Bytes| {
            let otlp_seen = Arc::clone(&otlp_seen_c);
            let otlp_notify = Arc::clone(&otlp_notify_c);
            async move {
                let ct = headers
                    .get(header::CONTENT_TYPE)
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or("")
                    .to_string();
                *otlp_seen.lock().expect("lock") = Some((ct, body.len()));
                otlp_notify.notify_one();
                StatusCode::OK
            }
        }),
    );
    let (mock_otlp_url, _o_h) = spawn_axum(mock_otlp).await;

    let dir = tempfile::tempdir().expect("tmp");
    let env_file = dir.path().join(".env");
    fs::write(&env_file, "MOCK_EPHEMERAL_TOKEN=secret-remote-bearer\n").expect("write env");
    let nodes_file = dir.path().join("nodes.json");
    let closed_url = closed_local_url();
    fs::write(
        &nodes_file,
        serde_json::to_string(&json!([
            {
                "name": "tunnel",
                "url": format!("{mock_remote_url}/v1"),
                "kind": "ephemeral",
                "api_key_env": "MOCK_EPHEMERAL_TOKEN"
            },
            {
                "name": "down-gpu",
                "url": format!("{closed_url}/v1"),
                "kind": "ephemeral",
                "api_key_env": ""
            }
        ]))
        .expect("json"),
    )
    .expect("write nodes.json");

    let config = AppConfig {
        backends: BackendConfig {
            unsloth_url: closed_local_url(),
            llama_server_url: closed_local_url(),
            strata_url: closed_local_url(),
            ollama_url: closed_local_url(),
        },
        storage: local_ai_core::StorageConfig {
            benchmarks_path: dir.path().join("bench.json"),
            dynamic_nodes_path: nodes_file,
            coding_evals_path: dir.path().join("evals.jsonl"),
            model_profiles_path: dir.path().join("profiles.json"),
            ..Default::default()
        },
        models_dir: None,
        hermes_env_path: env_file,
        wake_lock: Some(WakeLockMode::Off),
        otlp_traces_endpoint: Some(format!("{mock_otlp_url}/v1/traces")),
        otlp_project_name: "remote-test".to_string(),
        ..Default::default()
    };
    let store = TelemetryStore::open_in_memory().expect("sqlite");
    let state = Arc::new(DaemonState::new(config, store, TelemetryCollector::new()));
    let mut events_rx = state.events_tx.subscribe();
    let (daemon_url, _d_h) = spawn_axum(build_router(state)).await;

    let client = reqwest::Client::new();

    // 1. GET /v1/models lists online remote model prefixed `<node>/<model_id>` with tags.
    let models_resp: ModelsListResponse = client
        .get(format!("{daemon_url}/v1/models"))
        .send()
        .await
        .expect("models")
        .json()
        .await
        .expect("models json");
    assert_eq!(
        seen_models_auth.lock().expect("lock").as_deref(),
        Some("Bearer secret-remote-bearer")
    );
    let remote_m = models_resp
        .data
        .iter()
        .find(|m| m.id == "tunnel/demo-org/Remote-122B")
        .expect("remote model in /v1/models");
    assert_eq!(remote_m.backend, BackendKind::Remote);
    assert_eq!(remote_m.node.as_deref(), Some("tunnel"));
    assert!(remote_m.ephemeral);
    assert_eq!(remote_m.online, Some(true));
    assert!(models_resp.backends["remote:tunnel"].online);
    assert!(!models_resp.backends["remote:down-gpu"].online);

    // 2. GET /api/v1/snapshot reflects both dynamic nodes cleanly.
    let snap: DashboardSnapshot = client
        .get(format!("{daemon_url}/api/v1/snapshot"))
        .send()
        .await
        .expect("snap")
        .json()
        .await
        .expect("snap json");
    assert_eq!(snap.remote_nodes.len(), 2);
    let tunnel_st = snap
        .remote_nodes
        .iter()
        .find(|n| n.name == "tunnel")
        .expect("tunnel status");
    assert!(tunnel_st.online && tunnel_st.ephemeral && tunnel_st.dynamic);
    assert_eq!(tunnel_st.models, vec!["demo-org/Remote-122B"]);
    let down_st = snap
        .remote_nodes
        .iter()
        .find(|n| n.name == "down-gpu")
        .expect("down-gpu status");
    assert!(!down_st.online && down_st.ephemeral && down_st.dynamic);

    // 3. Proxied SSE stream attaches Bearer auth, feeds Token Peek with `node`, and sends OTLP.
    let sse_resp = client
        .post(format!("{daemon_url}/v1/chat/completions"))
        .json(&json!({
            "model": "tunnel/demo-org/Remote-122B",
            "stream": true,
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .send()
        .await
        .expect("sse send");
    assert_eq!(sse_resp.status(), StatusCode::OK);
    let sse_text = sse_resp.text().await.expect("sse body");
    assert!(sse_text.contains("remote "));
    assert!(sse_text.contains("stream"));
    assert_eq!(
        seen_chat_auth.lock().expect("lock").as_deref(),
        Some("Bearer secret-remote-bearer")
    );
    assert_eq!(
        seen_chat_model.lock().expect("lock").as_deref(),
        Some("demo-org/Remote-122B")
    );

    let mut saw_remote_token = false;
    let mut saw_remote_done = false;
    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    while tokio::time::Instant::now() < deadline && !(saw_remote_token && saw_remote_done) {
        if let Ok(Ok(ev)) =
            tokio::time::timeout(Duration::from_millis(300), events_rx.recv()).await
            && let StreamEvent::TokenPeek {
                backend,
                token,
                done,
                source_label,
                node,
                ..
            } = ev
            && node.as_deref() == Some("tunnel")
        {
            assert_eq!(backend, BackendKind::Remote);
            assert!(
                source_label
                    .as_deref()
                    .is_some_and(|l| l.starts_with("[tunnel]"))
            );
            if token.contains("remote") || token.contains("stream") {
                saw_remote_token = true;
            }
            if done {
                saw_remote_done = true;
            }
        }
    }
    assert!(saw_remote_token, "expected remote TokenPeek token event");
    assert!(saw_remote_done, "expected remote TokenPeek done event");

    tokio::time::timeout(Duration::from_secs(2), otlp_notify.notified())
        .await
        .expect("OTLP trace for remote stream");
    let (ct, len) = otlp_seen
        .lock()
        .expect("lock")
        .clone()
        .expect("otlp payload");
    assert_eq!(ct, "application/x-protobuf");
    assert!(len > 0);

    // 4. Offline ephemeral remote node returns clean 503 Service Unavailable JSON.
    let offline_resp = client
        .post(format!("{daemon_url}/v1/chat/completions"))
        .json(&json!({
            "model": "down-gpu/demo-org/Remote-122B",
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .send()
        .await
        .expect("offline send");
    assert_eq!(offline_resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    let err_json: Value = offline_resp.json().await.expect("503 json");
    assert_eq!(err_json["error"]["code"], "ephemeral_node_offline");
}

#[tokio::test]
async fn coding_evals_get_post_and_external_mtime_live_reload() {
    let dir = tempfile::tempdir().expect("tmp");
    let evals_path = dir.path().join("coding_evals.jsonl");
    let profiles_path = dir.path().join("model_profiles.json");
    fs::write(
        &profiles_path,
        r#"{
  "Remote-122B": {
    "aliases": ["demo-org/Remote-122B"],
    "notes": "Seeded profile for coding evals test.",
    "prefer_no_think": false,
    "scores": {"fix": 0.90, "security": 0.92},
    "source": "seeded",
    "updated_at": "2026-12-25T00:00:00Z"
  }
}"#,
    )
    .expect("write profiles");

    let config = AppConfig {
        backends: BackendConfig {
            unsloth_url: closed_local_url(),
            llama_server_url: closed_local_url(),
            strata_url: closed_local_url(),
            ollama_url: closed_local_url(),
        },
        storage: local_ai_core::StorageConfig {
            benchmarks_path: dir.path().join("bench.json"),
            coding_evals_path: evals_path.clone(),
            model_profiles_path: profiles_path,
            dynamic_nodes_path: dir.path().join("nodes.json"),
            ..Default::default()
        },
        models_dir: None,
        wake_lock: Some(WakeLockMode::Off),
        ..Default::default()
    };
    let store = TelemetryStore::open_in_memory().expect("sqlite");
    let state = Arc::new(DaemonState::new(config, store, TelemetryCollector::new()));
    let (daemon_url, _d_h) = spawn_axum(build_router(state)).await;
    let client = reqwest::Client::new();

    // Missing jsonl file is a clean no-op while model_profiles.json still loads.
    let initial: CodingEvalsResponse = client
        .get(format!("{daemon_url}/api/v1/coding-evals"))
        .send()
        .await
        .expect("get evals")
        .json()
        .await
        .expect("evals json");
    assert_eq!(initial.total_records, 0);
    assert_eq!(initial.summaries.len(), 1);
    assert_eq!(initial.summaries[0].model_id, "Remote-122B");
    assert_eq!(initial.summaries[0].runs, 0);

    // POST appends one JSONL record and refreshes immediately.
    let post_resp: CodingEvalAppendResponse = client
        .post(format!("{daemon_url}/api/v1/coding-evals"))
        .json(&CodingEvalRecord {
            ts: "2026-12-25T02:00:00Z".to_string(),
            node: "tunnel".to_string(),
            model_id: "demo-org/Remote-122B".to_string(),
            backend: "openai".to_string(),
            task_type: "fix".to_string(),
            no_think: false,
            attempts: 1,
            attempt_1_pass: true,
            final_pass: true,
            elapsed_s: 3.5,
            prompt_tokens: 400,
            completion_tokens: 280,
            effective_tok_s: 42.0,
            verify_cmd: "cargo test".to_string(),
        })
        .send()
        .await
        .expect("post eval")
        .json()
        .await
        .expect("post json");
    assert!(post_resp.ok);
    assert_eq!(post_resp.total_records, 1);

    // Simulate out-of-band external append (as written by `local-coder`), verify live mtime/size reload.
    append_coding_eval(
        &evals_path,
        &CodingEvalRecord {
            ts: "2026-12-25T02:05:00Z".to_string(),
            node: "tunnel".to_string(),
            model_id: "demo-org/Remote-122B".to_string(),
            backend: "openai".to_string(),
            task_type: "security".to_string(),
            no_think: false,
            attempts: 2,
            attempt_1_pass: false,
            final_pass: true,
            elapsed_s: 5.0,
            prompt_tokens: 600,
            completion_tokens: 320,
            effective_tok_s: 38.0,
            verify_cmd: "cargo clippy".to_string(),
        },
    )
    .expect("external append");

    let reloaded: CodingEvalsResponse = client
        .get(format!("{daemon_url}/api/v1/coding-evals"))
        .send()
        .await
        .expect("reload evals")
        .json()
        .await
        .expect("reload json");
    assert_eq!(reloaded.total_records, 2);
    let summary = reloaded
        .summaries
        .iter()
        .find(|s| s.model_id == "Remote-122B")
        .expect("Remote-122B");
    assert_eq!(summary.runs, 2);
    assert!((summary.attempt_1_pass_rate - 0.5).abs() < 0.001);
    assert!((summary.final_pass_rate - 1.0).abs() < 0.001);
    assert_eq!(summary.total_output_tokens, 600);
    assert_eq!(summary.by_task["fix"].runs, 1);
    assert_eq!(summary.by_task["security"].runs, 1);
}

#[tokio::test]
async fn benchmark_runner_supports_online_remote_ephemeral_models_and_503_offline() {
    let mock_remote = Router::new()
        .route(
            "/v1/models",
            get(|| async {
                Json(json!({
                    "object": "list",
                    "data": [{"id": "demo-org/Remote-122B"}]
                }))
            }),
        )
        .route(
            "/v1/chat/completions",
            post(|| async {
                let chunks = vec![
                    Ok::<Bytes, std::io::Error>(Bytes::from(
                        "data: {\"choices\":[{\"delta\":{\"content\":\"one \"}}]}\n\n",
                    )),
                    Ok(Bytes::from(
                        "data: {\"choices\":[{\"delta\":{\"content\":\"two \"}}]}\n\n",
                    )),
                    Ok(Bytes::from(
                        "data: {\"choices\":[{\"delta\":{\"content\":\"three\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":20,\"completion_tokens\":32,\"total_tokens\":52},\"timings\":{\"predicted_per_second\":44.5,\"prompt_per_second\":610.0}}\n\n",
                    )),
                    Ok(Bytes::from("data: [DONE]\n\n")),
                ];
                Response::builder()
                    .status(StatusCode::OK)
                    .header(header::CONTENT_TYPE, "text/event-stream")
                    .body(Body::from_stream(futures_util::stream::iter(chunks)))
                    .expect("sse")
            }),
        );
    let (mock_remote_url, _r_h) = spawn_axum(mock_remote).await;

    let dir = tempfile::tempdir().expect("tmp");
    let nodes_file = dir.path().join("nodes.json");
    let closed_url = closed_local_url();
    fs::write(
        &nodes_file,
        serde_json::to_string(&json!([
            {"name": "gpu-a", "url": format!("{mock_remote_url}/v1"), "kind": "ephemeral", "api_key_env": ""},
            {"name": "gpu-off", "url": format!("{closed_url}/v1"), "kind": "ephemeral", "api_key_env": ""}
        ]))
        .expect("json"),
    )
    .expect("write nodes");

    let config = AppConfig {
        backends: BackendConfig {
            unsloth_url: closed_local_url(),
            llama_server_url: closed_local_url(),
            strata_url: closed_local_url(),
            ollama_url: closed_local_url(),
        },
        storage: local_ai_core::StorageConfig {
            benchmarks_path: dir.path().join("bench.json"),
            dynamic_nodes_path: nodes_file,
            coding_evals_path: dir.path().join("evals.jsonl"),
            model_profiles_path: dir.path().join("profiles.json"),
            ..Default::default()
        },
        models_dir: None,
        wake_lock: Some(WakeLockMode::Off),
        ..Default::default()
    };
    let store = TelemetryStore::open_in_memory().expect("sqlite");
    let state = Arc::new(DaemonState::new(config, store, TelemetryCollector::new()));
    let (daemon_url, _d_h) = spawn_axum(build_router(state)).await;
    let client = reqwest::Client::new();

    // Online remote model benchmark succeeds and stores `remote:gpu-a` record.
    let run_resp = client
        .post(format!("{daemon_url}/api/v1/benchmarks/run"))
        .json(&json!({
            "model": "gpu-a/demo-org/Remote-122B",
            "max_tokens": 32
        }))
        .send()
        .await
        .expect("run remote bench");
    assert_eq!(run_resp.status(), StatusCode::OK);
    let body: BenchmarkRunResponse = run_resp.json().await.expect("bench json");
    assert!(body.ok);
    assert_eq!(body.record.engine, "remote:gpu-a");
    assert_eq!(body.record.model_id, "demo-org/Remote-122B");
    assert_eq!(body.record.display_name, "gpu-a/demo-org/Remote-122B");
    assert!(body.record.decode_tok_s > 0.0);
    assert!(body.record.ttft_ms >= 0.0);

    let list: BenchmarksResponse = client
        .get(format!("{daemon_url}/api/v1/benchmarks"))
        .send()
        .await
        .expect("list benches")
        .json()
        .await
        .expect("list json");
    assert!(
        list.benchmarks
            .iter()
            .any(|b| b.engine == "remote:gpu-a" && b.model_id == "demo-org/Remote-122B")
    );

    // Offline ephemeral node benchmark fails cleanly with 503.
    let off_resp = client
        .post(format!("{daemon_url}/api/v1/benchmarks/run"))
        .json(&json!({
            "model": "gpu-off/demo-org/Remote-122B",
            "max_tokens": 16
        }))
        .send()
        .await
        .expect("run offline bench");
    assert_eq!(off_resp.status(), StatusCode::SERVICE_UNAVAILABLE);
}

#[tokio::test]
async fn remote_ephemeral_active_slot_and_always_on_local_trace_capture_without_phoenix() {
    let gate = Arc::new(Notify::new());
    let first_chunk_sent = Arc::new(Notify::new());
    let gate_c = Arc::clone(&gate);
    let sent_c = Arc::clone(&first_chunk_sent);

    let mock_remote = Router::new()
        .route(
            "/v1/models",
            get(|| async {
                Json(json!({
                    "object": "list",
                    "data": [{"id": "demo-org/Remote-122B"}]
                }))
            }),
        )
        .route(
            "/v1/chat/completions",
            post(move |Json(body): Json<Value>| {
                let gate = Arc::clone(&gate_c);
                let sent = Arc::clone(&sent_c);
                async move {
                    let is_stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
                    if !is_stream {
                        return Json(json!({
                            "id": "rem-nonstream",
                            "choices": [{
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "content": "<think>checking cache</think>NONSTREAM_REMOTE_OK"
                                },
                                "finish_reason": "stop"
                            }],
                            "usage": {"prompt_tokens": 42, "completion_tokens": 18, "total_tokens": 60},
                            "timings": {"predicted_per_second": 52.0}
                        }))
                        .into_response();
                    }

                    let (tx, rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(4);
                    tokio::spawn(async move {
                        let _ = tx
                            .send(Ok(Bytes::from(
                                "data: {\"id\":\"rem-s1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"live \"}}]}\n\n",
                            )))
                            .await;
                        sent.notify_one();
                        gate.notified().await;
                        let _ = tx
                            .send(Ok(Bytes::from(
                                "data: {\"id\":\"rem-s1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"slot\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":30,\"completion_tokens\":12,\"total_tokens\":42}}\n\n",
                            )))
                            .await;
                        let _ = tx.send(Ok(Bytes::from("data: [DONE]\n\n"))).await;
                    });
                    let stream = futures_util::stream::unfold(rx, |mut rx| async move {
                        rx.recv().await.map(|item| (item, rx))
                    });
                    Response::builder()
                        .status(StatusCode::OK)
                        .header(header::CONTENT_TYPE, "text/event-stream")
                        .body(Body::from_stream(stream))
                        .expect("sse")
                }
            }),
        );
    let (mock_remote_url, _r_h) = spawn_axum(mock_remote).await;

    let dir = tempfile::tempdir().expect("tmp");
    let nodes_file = dir.path().join("nodes.json");
    fs::write(
        &nodes_file,
        serde_json::to_string(&json!([
            {"name": "tunnel", "url": format!("{mock_remote_url}/v1"), "kind": "ephemeral", "api_key_env": ""}
        ]))
        .expect("json"),
    )
    .expect("write nodes");

    // Deliberately leave `otlp_traces_endpoint: None` to verify always-on local SQLite tracing!
    let config = AppConfig {
        backends: BackendConfig {
            unsloth_url: closed_local_url(),
            llama_server_url: closed_local_url(),
            strata_url: closed_local_url(),
            ollama_url: closed_local_url(),
        },
        storage: local_ai_core::StorageConfig {
            benchmarks_path: dir.path().join("bench.json"),
            dynamic_nodes_path: nodes_file,
            coding_evals_path: dir.path().join("evals.jsonl"),
            model_profiles_path: dir.path().join("profiles.json"),
            ..Default::default()
        },
        models_dir: None,
        wake_lock: Some(WakeLockMode::Off),
        otlp_traces_endpoint: None,
        ..Default::default()
    };

    let mut store = TelemetryStore::open_in_memory().expect("sqlite");
    let now_s = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs_f64();
    let hw = TelemetrySample {
        ts: now_s,
        gpu_temp: 66.0,
        power_w: 78.0,
        gpu_busy: 72.0,
        ..Default::default()
    };
    store.insert_sample(&hw).expect("insert sample");

    let state = Arc::new(DaemonState::new(config, store, TelemetryCollector::new()));
    let mut events_rx = state.events_tx.subscribe();
    let (daemon_url, _d_h) = spawn_axum(build_router(Arc::clone(&state))).await;
    let client = reqwest::Client::new();

    // 1. Start streaming remote request and hold gate mid-flight to verify live remote Slot!
    let stream_url = format!("{daemon_url}/v1/chat/completions");
    let stream_client = client.clone();
    let stream_task = tokio::spawn(async move {
        let resp = stream_client
            .post(&stream_url)
            .json(&json!({
                "model": "tunnel/demo-org/Remote-122B",
                "stream": true,
                "messages": [{"role": "user", "content": "Verify live remote active slot"}]
            }))
            .send()
            .await
            .expect("send stream");
        assert_eq!(resp.status(), StatusCode::OK);
        resp.text().await.expect("body")
    });

    tokio::time::timeout(Duration::from_secs(3), first_chunk_sent.notified())
        .await
        .expect("first SSE chunk sent");
    tokio::time::sleep(Duration::from_millis(50)).await;

    let snap_mid: DashboardSnapshot = client
        .get(format!("{daemon_url}/api/v1/snapshot"))
        .send()
        .await
        .expect("snap mid")
        .json()
        .await
        .expect("snap mid json");
    let remote_slot = snap_mid
        .slots
        .iter()
        .find(|s| s.backend == BackendKind::Remote && s.node.as_deref() == Some("tunnel"))
        .expect("expected live BackendKind::Remote slot for in-flight ephemeral request");
    assert_eq!(remote_slot.status, SlotResidencyStatus::Hot);
    assert!(remote_slot.ephemeral);
    assert_eq!(remote_slot.active_requests, 1);
    let tunnel_node = snap_mid
        .remote_nodes
        .iter()
        .find(|n| n.name == "tunnel")
        .expect("tunnel remote node");
    assert_eq!(tunnel_node.active_requests, 1);

    // Release gate and wait for SSE stream completion.
    gate.notify_one();
    let body_text = stream_task.await.expect("join");
    assert!(body_text.contains("slot"));

    // 2. Also send a non-streaming remote request and verify Token Peek + Reasoning extraction.
    let ns_resp = client
        .post(format!("{daemon_url}/v1/chat/completions"))
        .json(&json!({
            "model": "tunnel/demo-org/Remote-122B",
            "stream": false,
            "messages": [{"role": "user", "content": "Non-streaming remote check"}]
        }))
        .send()
        .await
        .expect("non-stream");
    assert_eq!(ns_resp.status(), StatusCode::OK);

    let mut saw_nonstream_peek = false;
    let peek_deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    while tokio::time::Instant::now() < peek_deadline && !saw_nonstream_peek {
        if let Ok(Ok(StreamEvent::TokenPeek {
            node,
            source_label,
            token,
            done,
            ..
        })) = tokio::time::timeout(Duration::from_millis(200), events_rx.recv()).await
            && node.as_deref() == Some("tunnel")
            && source_label
                .as_deref()
                .is_some_and(|l| l.starts_with("[tunnel]"))
            && token.contains("NONSTREAM_REMOTE_OK")
            && done
        {
            saw_nonstream_peek = true;
        }
    }
    assert!(
        saw_nonstream_peek,
        "expected non-streaming remote response to feed Token Peek with [tunnel] badge"
    );

    // 3. Verify BOTH proxy spans were persisted automatically into local SQLite (no Phoenix needed!).
    let mut list = TracesListResponse::default();
    for _ in 0..25 {
        list = client
            .get(format!("{daemon_url}/api/v1/traces"))
            .send()
            .await
            .expect("list traces")
            .json()
            .await
            .expect("list traces json");
        if list.total >= 2 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(30)).await;
    }
    assert_eq!(list.total, 2);
    assert!(list.spans.iter().all(|s| s.node == "tunnel" && s.source == "proxy"));

    // Inspect detail of non-streaming span -> verify inline <think> split + hardware correlation!
    let ns_summary = list
        .spans
        .iter()
        .find(|s| s.output_preview.contains("NONSTREAM_REMOTE_OK"))
        .expect("nonstream summary");
    let detail: TraceDetailResponse = client
        .get(format!("{daemon_url}/api/v1/traces/{}", ns_summary.trace_id))
        .send()
        .await
        .expect("detail")
        .json()
        .await
        .expect("detail json");
    assert_eq!(detail.spans.len(), 1);
    assert_eq!(detail.spans[0].reasoning_content, "checking cache");
    assert_eq!(detail.spans[0].output_content, "NONSTREAM_REMOTE_OK");
    let hw_ctx = detail.hardware.expect("hardware correlated with samples_raw");
    assert!((hw_ctx.avg_gpu_temp_c - 66.0).abs() < 0.01);
}

#[tokio::test]
async fn otlp_http_ingest_query_fts_analytics_export_and_prune() {
    let dir = tempfile::tempdir().expect("tmp");
    let config = AppConfig {
        backends: BackendConfig {
            unsloth_url: closed_local_url(),
            llama_server_url: closed_local_url(),
            strata_url: closed_local_url(),
            ollama_url: closed_local_url(),
        },
        storage: local_ai_core::StorageConfig {
            benchmarks_path: dir.path().join("bench.json"),
            dynamic_nodes_path: dir.path().join("nodes.json"),
            coding_evals_path: dir.path().join("evals.jsonl"),
            model_profiles_path: dir.path().join("profiles.json"),
            ..Default::default()
        },
        models_dir: None,
        wake_lock: Some(WakeLockMode::Off),
        ..Default::default()
    };
    let store = TelemetryStore::open_in_memory().expect("sqlite");
    let state = Arc::new(DaemonState::new(config, store, TelemetryCollector::new()));
    let (daemon_url, _d_h) = spawn_axum(build_router(state)).await;
    let client = reqwest::Client::new();

    let now_ns = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos() as u64;
    let otlp_json = json!({
        "resourceSpans": [{
            "resource": {
                "attributes": [
                    {"key": "openinference.project.name", "value": {"stringValue": "fuzzer-llm"}}
                ]
            },
            "scopeSpans": [{
                "spans": [
                    {
                        "traceId": "aaaa1111bbbb2222cccc3333dddd4444",
                        "spanId": "1111222233334444",
                        "name": "DSPy.Chain",
                        "startTimeUnixNano": (now_ns - 2_000_000_000).to_string(),
                        "endTimeUnixNano": (now_ns - 500_000_000).to_string(),
                        "status": {"code": 1},
                        "attributes": [
                            {"key": "openinference.span.kind", "value": {"stringValue": "CHAIN"}},
                            {"key": "llm.model_name", "value": {"stringValue": "model-alpha"}},
                            {"key": "llm.token_count.prompt", "value": {"intValue": "2000"}},
                            {"key": "llm.token_count.completion", "value": {"intValue": "500"}},
                            {"key": "input.value", "value": {"stringValue": "Fuzz parser state machine"}},
                            {"key": "output.value", "value": {"stringValue": "Synthesized libFuzzer harness"}},
                            {"key": "metadata", "value": {"stringValue": "{\"node\":\"nyx\"}"}}
                        ]
                    },
                    {
                        "traceId": "aaaa1111bbbb2222cccc3333dddd4444",
                        "spanId": "5555666677778888",
                        "parentSpanId": "1111222233334444",
                        "name": "DSPy.Verify",
                        "startTimeUnixNano": (now_ns - 1_200_000_000).to_string(),
                        "endTimeUnixNano": (now_ns - 600_000_000).to_string(),
                        "status": {"code": 2, "message": "sanitizer timeout"},
                        "attributes": [
                            {"key": "openinference.span.kind", "value": {"stringValue": "LLM"}},
                            {"key": "llm.model_name", "value": {"stringValue": "model-beta"}},
                            {"key": "llm.token_count.prompt", "value": {"intValue": "1000"}},
                            {"key": "llm.token_count.completion", "value": {"intValue": "250"}},
                            {"key": "input.value", "value": {"stringValue": "Validate harness crash"}},
                            {"key": "output.value", "value": {"stringValue": ""}},
                            {"key": "local_ai.node", "value": {"stringValue": "colab"}}
                        ]
                    }
                ]
            }]
        }]
    });

    // 1. Ingest via POST /v1/traces (Phoenix-compatible OTLP/HTTP JSON)
    let ingest_resp = client
        .post(format!("{daemon_url}/v1/traces"))
        .header(header::CONTENT_TYPE, "application/json")
        .json(&otlp_json)
        .send()
        .await
        .expect("post /v1/traces");
    assert_eq!(ingest_resp.status(), StatusCode::OK);
    let ingest_val: Value = ingest_resp.json().await.expect("ingest json");
    assert_eq!(ingest_val["acceptedSpans"], 2);

    // 2. Query with FTS5 search + project filter
    let fts_list: TracesListResponse = client
        .get(format!("{daemon_url}/api/v1/traces?project=fuzzer-llm&q=libFuzzer"))
        .send()
        .await
        .expect("fts query")
        .json()
        .await
        .expect("fts json");
    assert_eq!(fts_list.total, 1);
    assert_eq!(fts_list.spans[0].node, "nyx");
    assert_eq!(fts_list.spans[0].source, "otlp_ingest");

    // 3. Trace tree detail returns parent + child span in order
    let det: TraceDetailResponse = client
        .get(format!("{daemon_url}/api/v1/traces/aaaa1111bbbb2222cccc3333dddd4444"))
        .send()
        .await
        .expect("trace detail")
        .json()
        .await
        .expect("detail json");
    assert_eq!(det.spans.len(), 2);
    assert_eq!(det.spans[1].parent_span_id.as_deref(), Some("1111222233334444"));
    assert!(!det.spans[1].status_ok);

    // 4. Analytics computes error rate, tokens, per-node/per-model breakdown & cloud spend saved
    let an: TraceAnalyticsResponse = client
        .get(format!("{daemon_url}/api/v1/traces/analytics?window=24h"))
        .send()
        .await
        .expect("analytics")
        .json()
        .await
        .expect("analytics json");
    assert_eq!(an.total_calls, 2);
    assert_eq!(an.error_calls, 1);
    assert!((an.error_rate_pct - 50.0).abs() < 0.01);
    assert_eq!(an.prompt_tokens, 3_000);
    assert_eq!(an.completion_tokens, 750);
    assert_eq!(an.by_node.len(), 2);
    assert!(an.cloud_savings.len() >= 3);

    // 5. Export JSONL and CSV
    let csv = client
        .get(format!("{daemon_url}/api/v1/traces/export?format=csv"))
        .send()
        .await
        .expect("export csv")
        .text()
        .await
        .expect("csv text");
    assert!(csv.contains("sanitizer timeout"));
    assert_eq!(csv.lines().count(), 3); // header + 2 spans

    // 6. Prune with max_rows=1 deletes 1 oldest span
    let prune: TracePruneResponse = client
        .delete(format!("{daemon_url}/api/v1/traces/prune?retention_days=365&max_rows=1"))
        .send()
        .await
        .expect("prune")
        .json()
        .await
        .expect("prune json");
    assert!(prune.ok);
    assert_eq!(prune.deleted, 1);
}

#[tokio::test]
async fn mutual_remote_peer_probe_does_not_amplify_or_reexport_remote_models() {
    let saw_probe_header = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let saw_hdr_srv = Arc::clone(&saw_probe_header);

    // Mock peer returns both its own local model AND an already-proxied remote model
    // (simulating an older peer daemon that ignores X-Local-AI-Dash-Probe).
    let mock_peer = Router::new().route(
        "/v1/models",
        get(move |headers: axum::http::HeaderMap| {
            let saw_hdr_srv = Arc::clone(&saw_hdr_srv);
            async move {
                if headers.contains_key("x-local-ai-dash-probe") {
                    saw_hdr_srv.store(true, std::sync::atomic::Ordering::SeqCst);
                }
                Json(json!({
                    "object": "list",
                    "data": [
                        {"id": "gemma-4-26B-A4B-it", "owned_by": "llama-server", "backend": "llama-server"},
                        {"id": "Ananke/ornith", "owned_by": "remote", "backend": "remote", "node": "Ananke"},
                        {"id": "Ananke/NYX/qwen4", "node": "Ananke"}
                    ]
                }))
            }
        }),
    );
    let (mock_peer_url, _p_h) = spawn_axum(mock_peer).await;

    let tmp_dir = tempfile::tempdir().expect("tmp");
    let config = AppConfig {
        host: "127.0.0.1".to_string(),
        port: 0,
        backends: BackendConfig {
            unsloth_url: closed_local_url(),
            llama_server_url: closed_local_url(),
            strata_url: closed_local_url(),
            ollama_url: closed_local_url(),
        },
        models_dir: None,
        hermes_env_path: tmp_dir.path().join("missing.env"),
        wake_lock: Some(WakeLockMode::Off),
        remote_nodes: vec![local_ai_core::RemoteNode {
            name: "NYX".to_string(),
            url: mock_peer_url,
            ephemeral: false,
            api_key_env: None,
        }],
        storage: local_ai_core::StorageConfig {
            benchmarks_path: tmp_dir.path().join("bench.json"),
            coding_evals_path: tmp_dir.path().join("coding_evals.jsonl"),
            model_profiles_path: tmp_dir.path().join("profiles.json"),
            dynamic_nodes_path: tmp_dir.path().join("missing-nodes.json"),
            ..Default::default()
        },
        ..Default::default()
    };
    let store = TelemetryStore::open_in_memory().expect("in-memory sqlite");
    let state = Arc::new(DaemonState::new(config, store, TelemetryCollector::new()));
    let (daemon_url, _d_h) = spawn_axum(build_router(state)).await;

    let client = reqwest::Client::new();

    // 1. Normal /v1/models includes ONLY the peer's local model (NYX/gemma-4-26B-A4B-it),
    // never NYX/Ananke/ornith or NYX/Ananke/NYX/qwen4.
    let body: Value = client
        .get(format!("{daemon_url}/v1/models"))
        .send()
        .await
        .expect("get /v1/models")
        .json()
        .await
        .expect("json");
    assert!(
        saw_probe_header.load(std::sync::atomic::Ordering::SeqCst),
        "RemoteNodeProber must send X-Local-AI-Dash-Probe header"
    );
    let remote_ids: Vec<String> = body["data"]
        .as_array()
        .expect("data array")
        .iter()
        .filter(|m| m.get("node").and_then(Value::as_str) == Some("NYX"))
        .filter_map(|m| m.get("id").and_then(Value::as_str).map(ToString::to_string))
        .collect();
    assert_eq!(remote_ids, vec!["NYX/gemma-4-26B-A4B-it".to_string()]);

    // 2. Peer-probe /v1/models (X-Local-AI-Dash-Probe: 1) omits remote nodes entirely.
    let probe_body: Value = client
        .get(format!("{daemon_url}/v1/models"))
        .header("x-local-ai-dash-probe", "1")
        .send()
        .await
        .expect("get probe /v1/models")
        .json()
        .await
        .expect("probe json");
    let probe_remote_count = probe_body["data"]
        .as_array()
        .expect("data array")
        .iter()
        .filter(|m| m.get("node").and_then(Value::as_str).is_some())
        .count();
    assert_eq!(probe_remote_count, 0);

    // 3. ?local_only=true also omits remote nodes.
    let local_body: Value = client
        .get(format!("{daemon_url}/v1/models?local_only=true"))
        .send()
        .await
        .expect("get local_only /v1/models")
        .json()
        .await
        .expect("local_only json");
    let local_remote_count = local_body["data"]
        .as_array()
        .expect("data array")
        .iter()
        .filter(|m| m.get("node").and_then(Value::as_str).is_some())
        .count();
    assert_eq!(local_remote_count, 0);
}
