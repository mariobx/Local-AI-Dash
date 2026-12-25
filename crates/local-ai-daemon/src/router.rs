#![forbid(unsafe_code)]

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::Router;
use axum::body::Body;
use axum::extract::{ConnectInfo, FromRequestParts, OriginalUri, Query, State};
use axum::http::request::Parts;
use axum::http::{HeaderMap, HeaderName, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Json, Response};
use axum::routing::{get, post};
use bytes::Bytes;
use futures_util::StreamExt;
use local_ai_core::{
    AliasEntryInfo, AliasesResponse, BackendHealth, BackendKind, HealthResponse,
    ModelsListResponse, OpenAiErrorBody, OpenAiErrorResponse, RouteDecision, scan_folder_readiness,
};
use serde::Deserialize;
use serde_json::Value;
use tracing::{debug, warn};

use crate::backends::{REMOTE_PROBE_HEADER, backend_base_url, build_remote_unified_models};
use crate::otlp::{LlmTraceCollector, parse_incoming_trace_context};
use crate::state::{ActiveRequestGuard, DaemonState, now_epoch};
use crate::wakelock::InferenceGuard;

const MAX_SSE_LINE_BYTES: usize = 64 * 1024;
const MAX_NON_STREAM_PEEK_BYTES: usize = 256 * 1024;

pub fn router() -> Router<Arc<DaemonState>> {
    Router::new()
        .route("/health", get(health_handler))
        .route("/api/health", get(health_handler))
        .route("/v1/models", get(models_handler))
        .route("/models", get(models_handler))
        .route("/api/aliases", get(aliases_handler))
        .route("/v1/aliases", get(aliases_handler))
        .route("/v1/chat/completions", post(proxy_chat_completions))
        .route("/v1/completions", post(proxy_completions))
        .route("/v1/embeddings", post(proxy_embeddings))
        .route("/v1/images/generations", post(proxy_images_generations))
}

async fn health_handler(State(state): State<Arc<DaemonState>>) -> Json<HealthResponse> {
    let probe = state.prober.probe_all(&state.config, false).await;
    let backends = probe.backend_health_map(&state.config);
    Json(HealthResponse {
        status: "ok".to_string(),
        provider: "local".to_string(),
        backends,
        aliases_count: state.registry.entries().len(),
    })
}

#[derive(Debug, Default, Deserialize)]
struct ModelsQuery {
    #[serde(default)]
    local_only: bool,
}

async fn models_handler(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Query(query): Query<ModelsQuery>,
) -> Json<ModelsListResponse> {
    let local_only = query.local_only || headers.contains_key(REMOTE_PROBE_HEADER);
    let (probe, remote_nodes) = if local_only {
        (state.prober.probe_all(&state.config, false).await, Vec::new())
    } else {
        tokio::join!(
            state.prober.probe_all(&state.config, false),
            state.remote_prober.probe_all(&state.config, false),
        )
    };
    let mut backends = probe.backend_health_map(&state.config);
    for rnode in &remote_nodes {
        backends.insert(
            format!("remote:{}", rnode.name),
            BackendHealth {
                online: rnode.online,
                models: rnode.models.len(),
                url: Some(rnode.url.clone()),
            },
        );
    }
    let now = now_epoch() as i64;
    let mut data = state.registry.build_unified_model_list(
        state.config.models_dir.as_deref(),
        &probe.probes,
        now,
    );
    data.extend(build_remote_unified_models(&remote_nodes, now));
    Json(ModelsListResponse {
        object: "list".to_string(),
        data,
        backends,
    })
}

async fn aliases_handler(State(state): State<Arc<DaemonState>>) -> Json<AliasesResponse> {
    let aliases = state
        .registry
        .entries()
        .iter()
        .map(|entry| {
            let (ready, size_gb) = state
                .config
                .models_dir
                .as_deref()
                .map(|dir| {
                    let r = scan_folder_readiness(dir, &entry.folder);
                    (r.ready, r.size_gb)
                })
                .unwrap_or((false, 0.0));
            AliasEntryInfo {
                alias: entry.alias.clone(),
                backend: entry.backend,
                folder: entry.folder.clone(),
                extra_aliases: entry.extra_aliases.clone(),
                description: entry.description.clone(),
                ready,
                size_gb,
            }
        })
        .collect();
    Json(AliasesResponse { aliases })
}

struct OptionalClientIp(Option<SocketAddr>);

impl<S: Send + Sync> FromRequestParts<S> for OptionalClientIp {
    type Rejection = std::convert::Infallible;

    async fn from_request_parts(parts: &mut Parts, _state: &S) -> Result<Self, Self::Rejection> {
        let addr = parts
            .extensions
            .get::<ConnectInfo<SocketAddr>>()
            .map(|ci| ci.0);
        Ok(Self(addr))
    }
}

fn format_stream_label(model: &str, req_seq: u64, client_ip: Option<SocketAddr>) -> String {
    let short = model.split('/').next().unwrap_or(model);
    let short = short.chars().take(14).collect::<String>();
    match client_ip.map(|a| a.ip()) {
        Some(ip) if !ip.is_loopback() => {
            let ip_s = ip.to_string();
            let tail = ip_s.rsplit('.').next().unwrap_or(&ip_s);
            format!("{short} · #{req_seq} (.{tail})")
        }
        _ => format!("{short} · #{req_seq}"),
    }
}

async fn proxy_chat_completions(
    state: State<Arc<DaemonState>>,
    OptionalClientIp(client_ip): OptionalClientIp,
    headers: HeaderMap,
    uri: OriginalUri,
    body: Bytes,
) -> Response {
    proxy_openai_request(
        state.0,
        "/v1/chat/completions",
        false,
        client_ip,
        headers,
        uri,
        body,
    )
    .await
}

async fn proxy_completions(
    state: State<Arc<DaemonState>>,
    OptionalClientIp(client_ip): OptionalClientIp,
    headers: HeaderMap,
    uri: OriginalUri,
    body: Bytes,
) -> Response {
    proxy_openai_request(
        state.0,
        "/v1/completions",
        false,
        client_ip,
        headers,
        uri,
        body,
    )
    .await
}

async fn proxy_embeddings(
    state: State<Arc<DaemonState>>,
    OptionalClientIp(client_ip): OptionalClientIp,
    headers: HeaderMap,
    uri: OriginalUri,
    body: Bytes,
) -> Response {
    proxy_openai_request(
        state.0,
        "/v1/embeddings",
        false,
        client_ip,
        headers,
        uri,
        body,
    )
    .await
}

async fn proxy_images_generations(
    state: State<Arc<DaemonState>>,
    OptionalClientIp(client_ip): OptionalClientIp,
    headers: HeaderMap,
    uri: OriginalUri,
    body: Bytes,
) -> Response {
    proxy_openai_request(
        state.0,
        "/v1/images/generations",
        true,
        client_ip,
        headers,
        uri,
        body,
    )
    .await
}

fn is_hop_by_hop(name: &str) -> bool {
    matches!(
        name.to_ascii_lowercase().as_str(),
        "host"
            | "content-length"
            | "connection"
            | "transfer-encoding"
            | "keep-alive"
            | "upgrade"
            | "proxy-authenticate"
            | "proxy-authorization"
            | "te"
            | "trailers"
    )
}

fn invalid_json_response(message: impl Into<String>) -> Response {
    let body = OpenAiErrorResponse {
        error: OpenAiErrorBody {
            message: message.into(),
            error_type: "invalid_request_error".to_string(),
            param: None,
            code: Some("invalid_json".to_string()),
        },
    };
    (StatusCode::BAD_REQUEST, Json(body)).into_response()
}

fn resolve_remote_node<'a>(
    remote_nodes: &'a [local_ai_core::RemoteNode],
    asked_model: &'a str,
) -> Option<(&'a local_ai_core::RemoteNode, &'a str)> {
    let (prefix, rest) = asked_model.split_once('/')?;
    let prefix = prefix.trim();
    let rest = rest.trim();
    if prefix.is_empty() || rest.is_empty() {
        return None;
    }
    let node = remote_nodes
        .iter()
        .find(|n| !n.url.is_empty() && n.name.eq_ignore_ascii_case(prefix))?;
    Some((node, rest))
}

enum ProxyTarget {
    Local {
        backend: BackendKind,
        target_model: String,
        base_url: String,
    },
    Remote {
        node_name: String,
        ephemeral: bool,
        api_key_env: Option<String>,
        target_model: String,
        base_url: String,
    },
}

async fn proxy_openai_request(
    state: Arc<DaemonState>,
    path: &str,
    is_image_req: bool,
    client_ip: Option<SocketAddr>,
    incoming_headers: HeaderMap,
    uri: OriginalUri,
    raw_body: Bytes,
) -> Response {
    let mut payload: Value = match serde_json::from_slice(&raw_body) {
        Ok(v) => v,
        Err(_) => return invalid_json_response("Request body must be valid JSON."),
    };
    let Some(obj) = payload.as_object_mut() else {
        return invalid_json_response("Request body must be a JSON object.");
    };

    let asked_model = obj
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();

    let effective_nodes = state.config.effective_remote_nodes();
    let target = if let Some((node, stripped_model)) =
        resolve_remote_node(&effective_nodes, &asked_model)
    {
        ProxyTarget::Remote {
            node_name: node.name.clone(),
            ephemeral: node.ephemeral,
            api_key_env: node.api_key_env.clone(),
            target_model: stripped_model.to_string(),
            base_url: node.api_base_url(),
        }
    } else {
        let probe = state.prober.probe_all(&state.config, false).await;
        let decision = state
            .registry
            .resolve_route(&asked_model, is_image_req, &probe.probes);

        let (backend, target_model, backend_online) = match decision {
            RouteDecision::NotFound { requested } => {
                return (
                    StatusCode::NOT_FOUND,
                    Json(OpenAiErrorResponse::model_not_found(&requested)),
                )
                    .into_response();
            }
            RouteDecision::Matched {
                backend,
                target_model,
                backend_online,
                ..
            } => (backend, target_model, backend_online),
        };

        let base_url = backend_base_url(&state.config, backend)
            .trim_end_matches('/')
            .to_string();
        if !backend_online {
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(OpenAiErrorResponse::backend_unavailable(
                    backend,
                    &base_url,
                    "backend is offline",
                )),
            )
                .into_response();
        }
        ProxyTarget::Local {
            backend,
            target_model,
            base_url,
        }
    };

    let (target_model, base_url, provider_label, local_target, remote_info) = match target {
        ProxyTarget::Local {
            backend,
            target_model,
            base_url,
        } => {
            let label = backend.to_string();
            (target_model, base_url, label, Some(backend), None)
        }
        ProxyTarget::Remote {
            node_name,
            ephemeral,
            api_key_env,
            target_model,
            base_url,
        } => {
            let label = format!("remote:{node_name}");
            (
                target_model,
                base_url,
                label,
                None,
                Some((node_name, ephemeral, api_key_env)),
            )
        }
    };

    obj.insert("model".to_string(), Value::String(target_model.clone()));
    let rewritten_body = match serde_json::to_vec(&payload) {
        Ok(b) => b,
        Err(_) => return invalid_json_response("Failed to serialize request payload."),
    };

    let target_url = match uri.query() {
        Some(q) if !q.is_empty() => format!("{base_url}{path}?{q}"),
        _ => format!("{base_url}{path}"),
    };

    let mut req_builder = state.client.post(&target_url);
    for (name, value) in &incoming_headers {
        let lower = name.as_str().to_ascii_lowercase();
        if is_hop_by_hop(&lower) || lower == "authorization" || lower == "content-type" {
            continue;
        }
        req_builder = req_builder.header(name.clone(), value.clone());
    }
    req_builder = req_builder.header(header::CONTENT_TYPE, "application/json");

    if local_target == Some(BackendKind::Unsloth)
        && let Some(api_key) = state.config.resolve_unsloth_api_key()
        && !api_key.is_empty()
    {
        req_builder = req_builder.bearer_auth(api_key.expose());
    } else if let Some((_, _, Some(ref env_key))) = remote_info
        && let Some(api_key) = state.config.resolve_env_secret(env_key)
        && !api_key.is_empty()
    {
        req_builder = req_builder.bearer_auth(api_key.expose());
    }

    debug!(
        provider = %provider_label,
        model = %target_model,
        path = %path,
        "proxying OpenAI-compatible request"
    );

    // Hold wake lock and track live Slots + Token Peek metadata for BOTH local AND remote/ephemeral targets.
    let wake_guard = state.wake_lock.acquire_inference().await;
    let stream_meta = if let Some(backend) = local_target {
        let seq = state.next_request_id();
        let req_id = format!("{target_model}#{seq}");
        let label = format_stream_label(&target_model, seq, client_ip);
        Some(StreamPeekMeta {
            backend,
            slot_key: target_model.clone(),
            node: None,
            request_id: req_id,
            source_label: label,
        })
    } else if let Some((ref node_name, _, _)) = remote_info {
        let seq = state.next_request_id();
        let slot_key = format!("{node_name}/{target_model}");
        let req_id = format!("{slot_key}#{seq}");
        let label = format!(
            "[{node_name}] {}",
            format_stream_label(&target_model, seq, client_ip)
        );
        Some(StreamPeekMeta {
            backend: BackendKind::Remote,
            slot_key,
            node: Some(node_name.clone()),
            request_id: req_id,
            source_label: label,
        })
    } else {
        None
    };
    let active_guard = stream_meta.as_ref().map(|m| {
        state.enter_request_with_id(m.backend, &m.slot_key, Some(m.request_id.clone()))
    });

    let parent_ctx = parse_incoming_trace_context(
        incoming_headers
            .get("traceparent")
            .and_then(|v| v.to_str().ok()),
        incoming_headers
            .get("x-trace-id")
            .and_then(|v| v.to_str().ok()),
        incoming_headers
            .get("x-parent-span-id")
            .and_then(|v| v.to_str().ok()),
    );
    let trace_node = remote_info
        .as_ref()
        .map(|(n, _, _)| n.clone())
        .unwrap_or_else(|| "local".to_string());

    // Always capture and persist spans locally into SQLite; external OTLP export is optional.
    let mut tracer = if matches!(path, "/v1/chat/completions" | "/v1/completions") {
        payload.as_object().map(|map| {
            LlmTraceCollector::new(
                state.config.otlp_traces_endpoint.clone(),
                state.config.otlp_project_name.clone(),
                state.client.clone(),
                Some(state.trace_tx.clone()),
                path,
                &asked_model,
                &target_model,
                trace_node,
                provider_label.clone(),
                parent_ctx,
                map,
            )
        })
    } else {
        None
    };

    let req_started = Instant::now();
    let upstream_resp = match req_builder.body(rewritten_body).send().await {
        Ok(resp) => resp,
        Err(err) => {
            let reason = if err.is_connect() {
                "connection refused".to_string()
            } else if err.is_timeout() {
                "upstream timed out".to_string()
            } else {
                err.without_url().to_string()
            };
            let is_ephemeral_remote = remote_info.as_ref().is_some_and(|(_, eph, _)| *eph);
            let err_status = if is_ephemeral_remote {
                StatusCode::SERVICE_UNAVAILABLE
            } else {
                StatusCode::BAD_GATEWAY
            };
            if let Some(ref mut t) = tracer {
                t.record_error(Some(err_status.as_u16()), &reason);
                t.finish();
            }
            if is_ephemeral_remote {
                debug!(provider = %provider_label, model = %target_model, reason = %reason, "ephemeral remote node offline");
            } else {
                warn!(provider = %provider_label, model = %target_model, reason = %reason, "upstream proxy error");
            }
            return if let Some(backend) = local_target {
                (
                    StatusCode::BAD_GATEWAY,
                    Json(OpenAiErrorResponse::backend_unavailable(
                        backend, &base_url, &reason,
                    )),
                )
                    .into_response()
            } else {
                let node_name = provider_label
                    .strip_prefix("remote:")
                    .unwrap_or(&provider_label);
                let code = if is_ephemeral_remote {
                    "ephemeral_node_offline"
                } else {
                    "remote_node_unavailable"
                };
                (
                    err_status,
                    Json(OpenAiErrorResponse {
                        error: OpenAiErrorBody {
                            message: format!(
                                "Remote node '{node_name}' at {base_url} is unavailable: {reason}"
                            ),
                            error_type: "api_error".to_string(),
                            param: None,
                            code: Some(code.to_string()),
                        },
                    }),
                )
                    .into_response()
            };
        }
    };

    let status = upstream_resp.status();
    if let Some(ref mut t) = tracer {
        t.set_status(status.as_u16());
    }
    let is_sse = upstream_resp
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|ct| ct.to_ascii_lowercase().contains("text/event-stream"));

    let mut resp_headers = HeaderMap::new();
    for (name, value) in upstream_resp.headers() {
        if is_hop_by_hop(name.as_str()) {
            continue;
        }
        resp_headers.append(name.clone(), value.clone());
    }
    if let Ok(val) = HeaderValue::from_str(&provider_label) {
        resp_headers.insert(HeaderName::from_static("x-local-ai-backend"), val);
    }

    let capture_non_stream_peek = !is_sse
        && stream_meta.is_some()
        && status.is_success()
        && matches!(path, "/v1/chat/completions" | "/v1/completions");

    let upstream_stream = upstream_resp.bytes_stream();
    let stream_state = PassThroughState {
        inner: upstream_stream,
        state: Arc::clone(&state),
        stream_meta,
        is_sse,
        capture_non_stream_peek,
        non_stream_buf: Vec::new(),
        non_stream_truncated: false,
        req_started,
        line_buf: Vec::new(),
        tracer,
        _wake_guard: wake_guard,
        _active_guard: active_guard,
    };

    let out_stream = futures_util::stream::unfold(stream_state, |mut st| async move {
        match st.inner.next().await {
            Some(Ok(chunk)) => {
                if st.is_sse {
                    tap_sse_chunk(
                        &mut st.line_buf,
                        &chunk,
                        &st.state,
                        st.stream_meta.as_ref(),
                        st.tracer.as_mut(),
                    );
                } else {
                    if st.capture_non_stream_peek && !st.non_stream_truncated {
                        if st.non_stream_buf.len() + chunk.len() <= MAX_NON_STREAM_PEEK_BYTES {
                            st.non_stream_buf.extend_from_slice(&chunk);
                        } else {
                            st.non_stream_truncated = true;
                            st.non_stream_buf.clear();
                        }
                    }
                    if let Some(ref mut t) = st.tracer {
                        t.record_non_stream_chunk(&chunk);
                    }
                }
                Some((Ok::<Bytes, reqwest::Error>(chunk), st))
            }
            Some(Err(err)) => {
                let err = err.without_url();
                if let Some(ref mut t) = st.tracer {
                    t.record_error(None, err.to_string());
                    t.finish();
                }
                Some((Err(err), st))
            }
            None => {
                if st.is_sse && !st.line_buf.is_empty() {
                    process_sse_line(
                        &st.line_buf,
                        &st.state,
                        st.stream_meta.as_ref(),
                        st.tracer.as_mut(),
                    );
                    st.line_buf.clear();
                } else if st.capture_non_stream_peek
                    && !st.non_stream_truncated
                    && !st.non_stream_buf.is_empty()
                    && let Some(meta) = st.stream_meta.as_ref()
                {
                    process_non_stream_peek(
                        &st.non_stream_buf,
                        &st.state,
                        meta,
                        st.req_started.elapsed(),
                    );
                    st.non_stream_buf.clear();
                }
                if let Some(ref mut t) = st.tracer {
                    t.finish();
                }
                None
            }
        }
    });

    let mut response = Response::new(Body::from_stream(out_stream));
    *response.status_mut() = status;
    *response.headers_mut() = resp_headers;
    response
}

struct StreamPeekMeta {
    backend: BackendKind,
    slot_key: String,
    node: Option<String>,
    request_id: String,
    source_label: String,
}

struct PassThroughState<S> {
    inner: S,
    state: Arc<DaemonState>,
    stream_meta: Option<StreamPeekMeta>,
    is_sse: bool,
    capture_non_stream_peek: bool,
    non_stream_buf: Vec<u8>,
    non_stream_truncated: bool,
    req_started: Instant,
    line_buf: Vec<u8>,
    tracer: Option<LlmTraceCollector>,
    _wake_guard: InferenceGuard,
    _active_guard: Option<ActiveRequestGuard>,
}

fn tap_sse_chunk(
    line_buf: &mut Vec<u8>,
    chunk: &[u8],
    state: &DaemonState,
    stream_meta: Option<&StreamPeekMeta>,
    mut tracer: Option<&mut LlmTraceCollector>,
) {
    for &b in chunk {
        if b == b'\n' {
            process_sse_line(line_buf, state, stream_meta, tracer.as_deref_mut());
            line_buf.clear();
        } else if b != b'\r' && line_buf.len() < MAX_SSE_LINE_BYTES {
            line_buf.push(b);
        }
    }
}

fn extract_sse_token(json: &Value) -> Option<&str> {
    let choice = json
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())?;
    let delta = choice.get("delta");

    fn nonempty(v: Option<&Value>) -> Option<&str> {
        v.and_then(Value::as_str).filter(|s| !s.is_empty())
    }

    nonempty(delta.and_then(|d| d.get("content")))
        .or_else(|| nonempty(delta.and_then(|d| d.get("reasoning_content"))))
        .or_else(|| nonempty(delta.and_then(|d| d.get("reasoning"))))
        .or_else(|| nonempty(choice.get("text")))
}

fn extract_non_stream_text(json: &Value) -> Option<&str> {
    let choice = json
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())?;
    let msg = choice.get("message");

    fn nonempty(v: Option<&Value>) -> Option<&str> {
        v.and_then(Value::as_str).filter(|s| !s.is_empty())
    }

    nonempty(msg.and_then(|m| m.get("content")))
        .or_else(|| nonempty(msg.and_then(|m| m.get("reasoning_content"))))
        .or_else(|| nonempty(msg.and_then(|m| m.get("reasoning"))))
        .or_else(|| nonempty(choice.get("text")))
}

fn extract_non_stream_timings(json: &Value, elapsed: Duration) -> (f64, f64) {
    let timings = json.get("timings");
    let prefill_tps = timings
        .and_then(|t| t.get("prompt_per_second"))
        .and_then(Value::as_f64)
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(0.0);

    let decode_tps = timings
        .and_then(|t| t.get("predicted_per_second"))
        .and_then(Value::as_f64)
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or_else(|| {
            let toks = json
                .get("usage")
                .and_then(|u| u.get("completion_tokens"))
                .and_then(Value::as_f64)
                .unwrap_or(0.0);
            let secs = elapsed.as_secs_f64();
            if toks > 0.0 && secs > 0.001 {
                (toks / secs).min(2000.0)
            } else {
                0.0
            }
        });

    (decode_tps, prefill_tps)
}

fn process_non_stream_peek(
    body: &[u8],
    state: &DaemonState,
    meta: &StreamPeekMeta,
    elapsed: Duration,
) {
    let Ok(json) = serde_json::from_slice::<Value>(body) else {
        return;
    };
    let Some(text) = extract_non_stream_text(&json) else {
        return;
    };
    let (decode_tps, prefill_tps) = extract_non_stream_timings(&json, elapsed);
    state.record_completed_response_for_request(
        meta.backend,
        &meta.slot_key,
        meta.node.as_deref(),
        Some(&meta.request_id),
        Some(&meta.source_label),
        text,
        decode_tps,
        prefill_tps,
    );
}

fn process_sse_line(
    line_bytes: &[u8],
    state: &DaemonState,
    stream_meta: Option<&StreamPeekMeta>,
    tracer: Option<&mut LlmTraceCollector>,
) {
    let Ok(line) = std::str::from_utf8(line_bytes) else {
        return;
    };
    let trimmed = line.trim();
    let Some(data) = trimmed.strip_prefix("data:") else {
        return;
    };
    let data = data.trim();
    if data.is_empty() {
        return;
    }
    if data == "[DONE]" {
        if let Some(meta) = stream_meta {
            state.record_token_peek_for_request(
                meta.backend,
                &meta.slot_key,
                meta.node.as_deref(),
                Some(&meta.request_id),
                Some(&meta.source_label),
                "",
                true,
            );
        }
        return;
    }
    let Ok(json) = serde_json::from_str::<Value>(data) else {
        return;
    };
    if let Some(t) = tracer {
        t.record_sse_json(&json);
    }
    if let Some(meta) = stream_meta
        && let Some(tok) = extract_sse_token(&json)
    {
        state.record_token_peek_for_request(
            meta.backend,
            &meta.slot_key,
            meta.node.as_deref(),
            Some(&meta.request_id),
            Some(&meta.source_label),
            tok,
            false,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_sse_token_priority_order() {
        // 1. content wins when non-empty
        let j = serde_json::json!({
            "choices": [{
                "delta": {
                    "content": "hello",
                    "reasoning_content": "rc",
                    "reasoning": "r"
                },
                "text": "t"
            }]
        });
        assert_eq!(extract_sse_token(&j), Some("hello"));

        // 2. reasoning_content wins when content is empty
        let j = serde_json::json!({
            "choices": [{
                "delta": {
                    "content": "",
                    "reasoning_content": "thinking-rc",
                    "reasoning": "thinking-r"
                },
                "text": "t"
            }]
        });
        assert_eq!(extract_sse_token(&j), Some("thinking-rc"));

        // 3. reasoning (Ollama qwen3 style) wins when content and reasoning_content are empty/absent
        let j = serde_json::json!({
            "choices": [{
                "delta": {
                    "content": "",
                    "reasoning": "Okay"
                }
            }]
        });
        assert_eq!(extract_sse_token(&j), Some("Okay"));

        // 4. text fallback for /v1/completions
        let j = serde_json::json!({
            "choices": [{
                "delta": { "content": "" },
                "text": "completion-tok"
            }]
        });
        assert_eq!(extract_sse_token(&j), Some("completion-tok"));

        // All empty/missing -> None
        let j = serde_json::json!({
            "choices": [{
                "delta": { "content": "", "reasoning_content": "", "reasoning": "" },
                "text": ""
            }]
        });
        assert_eq!(extract_sse_token(&j), None);
    }

    #[test]
    fn resolve_remote_node_matches_case_insensitively_and_rejects_invalid() {
        let nodes = vec![
            local_ai_core::RemoteNode {
                name: "RemoteBox".to_string(),
                url: "http://100.64.0.99:11435".to_string(),
                ephemeral: false,
                api_key_env: None,
            },
            local_ai_core::RemoteNode {
                name: "EmptyUrl".to_string(),
                url: String::new(),
                ephemeral: false,
                api_key_env: None,
            },
        ];

        let (node, model) =
            resolve_remote_node(&nodes, "remotebox/qwen4-35b-a3b-ultra").expect("match");
        assert_eq!(node.name, "RemoteBox");
        assert_eq!(model, "qwen4-35b-a3b-ultra");

        assert!(resolve_remote_node(&nodes, "unknown/model").is_none());
        assert!(resolve_remote_node(&nodes, "remotebox/").is_none());
        assert!(resolve_remote_node(&nodes, "remotebox/   ").is_none());
        assert!(resolve_remote_node(&nodes, "emptyurl/model").is_none());
        assert!(resolve_remote_node(&nodes, "qwen4").is_none());
    }

    #[test]
    fn extract_non_stream_text_and_timings_support_dspy_and_fallbacks() {
        // 1. Standard non-streaming chat completion with llama/unsloth timings.
        let j = serde_json::json!({
            "choices": [{
                "message": {
                    "content": "def test_fuzz(): pass",
                    "reasoning_content": "thinking"
                }
            }],
            "timings": {
                "predicted_per_second": 98.4,
                "prompt_per_second": 1240.0
            }
        });
        assert_eq!(extract_non_stream_text(&j), Some("def test_fuzz(): pass"));
        let (dec, pre) = extract_non_stream_timings(&j, Duration::from_secs(2));
        assert!((dec - 98.4).abs() < 0.01);
        assert!((pre - 1240.0).abs() < 0.01);

        // 2. Falls back to reasoning_content when content is empty and estimates tok/s from usage.
        let j2 = serde_json::json!({
            "choices": [{
                "message": {
                    "content": "",
                    "reasoning_content": "analyzing harness"
                }
            }],
            "usage": { "completion_tokens": 100 }
        });
        assert_eq!(extract_non_stream_text(&j2), Some("analyzing harness"));
        let (dec2, pre2) = extract_non_stream_timings(&j2, Duration::from_secs(2));
        assert!((dec2 - 50.0).abs() < 0.01);
        assert_eq!(pre2, 0.0);

        // 3. Falls back to /v1/completions text field.
        let j3 = serde_json::json!({
            "choices": [{ "text": "completed text" }]
        });
        assert_eq!(extract_non_stream_text(&j3), Some("completed text"));
    }
}
