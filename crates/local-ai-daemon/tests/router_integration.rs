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
    BenchmarksResponse, DashboardSnapshot, HealthResponse, HistoryResponse, ModelActionResponse,
    ModelsListResponse, StreamEvent, TelemetryCollector, TelemetrySample, TelemetryStore,
    WakeLockMode,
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
        } => {
            assert_eq!(backend, BackendKind::Unsloth);
            assert_eq!(model, "Ornith-1.5-35B-A3B/UD-Q4_K_XL");
            assert!(token.contains("print('dspy ok')"));
            assert!((decode_tps - 99.5).abs() < 0.01);
            assert!(done);
            assert!(request_id.as_deref().is_some_and(|id| id.contains('#')));
            assert!(source_label.as_deref().is_some_and(|l| l.contains('#')));
        }
        other => panic!("expected TokenPeek event, got {other:?}"),
    }

    let rt = state.runtime.lock().expect("runtime lock");
    assert!((rt.decode_tps - 99.5).abs() < 0.01);
    assert!((rt.prefill_tps - 850.0).abs() < 0.01);
}
