#![forbid(unsafe_code)]

use std::time::{Duration, Instant};

use futures_util::StreamExt;
use local_ai_core::{BackendKind, BenchmarkRecord, HardwareSnapshot, SecretString};
use serde_json::{Value, json};

const BYTES_PER_GIB: f64 = 1024.0 * 1024.0 * 1024.0;
const HW_SAMPLE_INTERVAL: Duration = Duration::from_millis(200);
const MIN_DECODE_WINDOW_S: f64 = 0.001;
const MAX_ERROR_SNIPPET_CHARS: usize = 200;

#[derive(Debug, Clone)]
pub struct BenchmarkConfig {
    pub model: String,
    pub backend: BackendKind,
    pub base_url: String,
    pub api_key: Option<SecretString>,
    pub max_tokens: u32,
    pub prompt: String,
}

#[derive(Default)]
struct HwAccumulator {
    peak_mem_gb: f64,
    power_sum: f64,
    power_count: u64,
}

impl HwAccumulator {
    fn record(&mut self, snap: &HardwareSnapshot) {
        let used_bytes = snap.mem_used_bytes.saturating_add(snap.vram_used_bytes);
        let mem_gb = used_bytes as f64 / BYTES_PER_GIB;
        if mem_gb.is_finite() && mem_gb > self.peak_mem_gb {
            self.peak_mem_gb = mem_gb;
        }
        if let Some(power_w) = snap.gpu_power_w
            && power_w.is_finite()
            && power_w > 0.0
        {
            self.power_sum += power_w;
            self.power_count += 1;
        }
    }

    fn avg_power_w(&self) -> f64 {
        if self.power_count > 0 {
            self.power_sum / self.power_count as f64
        } else {
            0.0
        }
    }
}

#[derive(Default)]
struct SseStats {
    ttft_ms: Option<f64>,
    delta_chunks: u32,
    usage_completion_tokens: Option<u32>,
    usage_prompt_tokens: Option<u32>,
    done: bool,
}

fn process_sse_line(line_bytes: &[u8], start: Instant, stats: &mut SseStats) {
    let Ok(raw) = std::str::from_utf8(line_bytes) else {
        return;
    };
    let line = raw.trim();
    if line.is_empty() || line.starts_with(':') {
        return;
    }
    let Some(payload_raw) = line.strip_prefix("data:") else {
        return;
    };
    let payload = payload_raw.trim();
    if payload == "[DONE]" {
        stats.done = true;
        return;
    }
    let Ok(value) = serde_json::from_str::<Value>(payload) else {
        return;
    };

    if let Some(usage) = value.get("usage") {
        if let Some(ct) = usage.get("completion_tokens").and_then(Value::as_u64) {
            stats.usage_completion_tokens = Some(ct.min(u32::MAX as u64) as u32);
        }
        if let Some(pt) = usage.get("prompt_tokens").and_then(Value::as_u64) {
            stats.usage_prompt_tokens = Some(pt.min(u32::MAX as u64) as u32);
        }
    }

    let delta_text = extract_delta_text(&value);
    if let Some(text) = delta_text
        && !text.is_empty()
    {
        if stats.ttft_ms.is_none() {
            stats.ttft_ms = Some(start.elapsed().as_secs_f64() * 1000.0);
        }
        stats.delta_chunks = stats.delta_chunks.saturating_add(1);
    }
}

fn extract_delta_text(value: &Value) -> Option<&str> {
    let choice = value.get("choices")?.as_array()?.first()?;
    if let Some(delta) = choice.get("delta") {
        if let Some(content) = delta.get("content").and_then(Value::as_str)
            && !content.is_empty()
        {
            return Some(content);
        }
        if let Some(reasoning) = delta.get("reasoning_content").and_then(Value::as_str)
            && !reasoning.is_empty()
        {
            return Some(reasoning);
        }
        if let Some(reasoning) = delta.get("reasoning").and_then(Value::as_str)
            && !reasoning.is_empty()
        {
            return Some(reasoning);
        }
    }
    choice
        .get("text")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
}

fn sanitize_error(msg: &str, api_key: Option<&SecretString>) -> String {
    let mut out = msg.to_string();
    if let Some(secret) = api_key {
        let raw = secret.expose().trim();
        if !raw.is_empty() && out.contains(raw) {
            out = out.replace(raw, "[REDACTED]");
        }
    }
    out
}

fn extract_error_snippet(body: &str) -> String {
    let candidate = if let Ok(val) = serde_json::from_str::<Value>(body) {
        val.get("error")
            .and_then(|e| e.get("message").or(Some(e)))
            .and_then(Value::as_str)
            .map(ToString::to_string)
            .unwrap_or_default()
    } else {
        body.trim().to_string()
    };
    let single_line = candidate.split_whitespace().collect::<Vec<_>>().join(" ");
    single_line.chars().take(MAX_ERROR_SNIPPET_CHARS).collect()
}

pub async fn run_streaming_benchmark<F>(
    client: &reqwest::Client,
    cfg: &BenchmarkConfig,
    hw_sampler: F,
) -> Result<BenchmarkRecord, String>
where
    F: Fn() -> HardwareSnapshot + Send + Sync,
{
    let base = cfg.base_url.trim().trim_end_matches('/');
    if base.is_empty() {
        return Err("benchmark base_url cannot be empty".to_string());
    }
    if cfg.model.trim().is_empty() {
        return Err("benchmark model cannot be empty".to_string());
    }

    let url = format!("{base}/v1/chat/completions");
    let body = json!({
        "model": cfg.model,
        "messages": [
            { "role": "user", "content": cfg.prompt }
        ],
        "stream": true,
        "max_tokens": cfg.max_tokens,
        "temperature": 0.0,
        "stream_options": { "include_usage": true },
    });

    let mut req = client.post(&url).json(&body);
    if let Some(secret) = cfg.api_key.as_ref() {
        let raw = secret.expose().trim();
        if !raw.is_empty() {
            req = req.bearer_auth(raw);
        }
    }

    let mut hw = HwAccumulator::default();
    let start = Instant::now();
    let mut last_sample = start;
    hw.record(&hw_sampler());

    let response = req
        .send()
        .await
        .map_err(|err| sanitize_error(&format!("benchmark request failed: {err}"), cfg.api_key.as_ref()))?;

    let status = response.status();
    if !status.is_success() {
        let err_body = response.text().await.unwrap_or_default();
        let snippet = extract_error_snippet(&err_body);
        let msg = if snippet.is_empty() {
            format!("benchmark HTTP {} from {}", status.as_u16(), cfg.backend)
        } else {
            format!(
                "benchmark HTTP {} from {}: {}",
                status.as_u16(),
                cfg.backend,
                snippet
            )
        };
        return Err(sanitize_error(&msg, cfg.api_key.as_ref()));
    }

    let mut stream = response.bytes_stream();
    let mut line_buf: Vec<u8> = Vec::new();
    let mut stats = SseStats::default();

    while let Some(chunk_res) = stream.next().await {
        let chunk = chunk_res.map_err(|err| {
            sanitize_error(
                &format!("benchmark stream read failed: {err}"),
                cfg.api_key.as_ref(),
            )
        })?;
        line_buf.extend_from_slice(&chunk);

        while let Some(pos) = line_buf.iter().position(|&b| b == b'\n') {
            let line = line_buf.drain(..=pos).collect::<Vec<u8>>();
            let trimmed = line
                .strip_suffix(b"\n")
                .unwrap_or(&line);
            let trimmed = trimmed
                .strip_suffix(b"\r")
                .unwrap_or(trimmed);
            process_sse_line(trimmed, start, &mut stats);
            if stats.done {
                break;
            }
        }

        if last_sample.elapsed() >= HW_SAMPLE_INTERVAL {
            hw.record(&hw_sampler());
            last_sample = Instant::now();
        }

        if stats.done {
            break;
        }
    }

    if !stats.done && !line_buf.is_empty() {
        let trimmed = line_buf.strip_suffix(b"\r").unwrap_or(&line_buf);
        process_sse_line(trimmed, start, &mut stats);
    }

    let elapsed_s = start.elapsed().as_secs_f64();
    hw.record(&hw_sampler());

    let total_tokens = stats.usage_completion_tokens.unwrap_or(stats.delta_chunks);
    let ttft_ms = stats.ttft_ms.unwrap_or(0.0);
    let ttft_s = ttft_ms / 1000.0;

    let decode_tok_s = if total_tokens > 0 {
        let decode_window = if ttft_ms > 0.0 && (elapsed_s - ttft_s) >= MIN_DECODE_WINDOW_S {
            elapsed_s - ttft_s
        } else {
            elapsed_s.max(1e-6)
        };
        total_tokens as f64 / decode_window
    } else {
        0.0
    };

    let prefill_tok_s = match (stats.usage_prompt_tokens, ttft_ms) {
        (Some(prompt_tokens), t_ms) if prompt_tokens > 0 && t_ms > 0.0 => {
            prompt_tokens as f64 / (t_ms / 1000.0)
        }
        _ => 0.0,
    };

    let peak_mem_gb = hw.peak_mem_gb;
    let avg_power_w = hw.avg_power_w();
    let tok_per_w = if avg_power_w > 0.0 && decode_tok_s > 0.0 {
        decode_tok_s / avg_power_w
    } else {
        0.0
    };
    let joules_per_tok = if avg_power_w > 0.0 && decode_tok_s > 0.0 {
        avg_power_w / decode_tok_s
    } else {
        0.0
    };

    Ok(BenchmarkRecord {
        engine: cfg.backend.to_string(),
        model_id: cfg.model.clone(),
        display_name: cfg.model.clone(),
        quant: String::new(),
        size_gb: 0.0,
        context_tested: cfg.max_tokens,
        total_tokens,
        decode_tok_s,
        prefill_tok_s,
        ttft_ms,
        elapsed_s,
        draft_accept_pct: 0.0,
        peak_mem_gb,
        avg_power_w,
        tok_per_w,
        joules_per_tok,
        status: "PASSED".to_string(),
        error: String::new(),
        tags: Vec::new(),
        last_tested: chrono::Local::now().to_rfc3339(),
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use axum::Router;
    use axum::body::Body;
    use axum::extract::State;
    use axum::http::{HeaderMap, StatusCode, header};
    use axum::response::Response;
    use axum::routing::post;
    use bytes::Bytes;
    use futures_util::stream;
    use tokio::net::TcpListener;
    use tokio::sync::Mutex;

    use super::*;

    fn sample_hw(mem_used_gib: f64, vram_used_gib: f64, power_w: f64) -> HardwareSnapshot {
        HardwareSnapshot {
            ts_epoch: 0.0,
            cpu_busy_pct: 10.0,
            cpu_freq_mhz: None,
            load_1m: 0.5,
            load_5m: 0.4,
            load_15m: 0.3,
            mem_total_bytes: (128.0 * BYTES_PER_GIB) as u64,
            mem_available_bytes: (64.0 * BYTES_PER_GIB) as u64,
            mem_free_bytes: (32.0 * BYTES_PER_GIB) as u64,
            mem_used_bytes: (mem_used_gib * BYTES_PER_GIB) as u64,
            cached_bytes: 0,
            buffers_bytes: 0,
            swap_total_bytes: 0,
            swap_used_bytes: 0,
            gpu_busy_pct: Some(90.0),
            vram_total_bytes: (32.0 * BYTES_PER_GIB) as u64,
            vram_used_bytes: (vram_used_gib * BYTES_PER_GIB) as u64,
            gtt_total_bytes: 0,
            gtt_used_bytes: 0,
            sclk_mhz: None,
            gpu_power_w: Some(power_w),
            vddgfx_mv: None,
            vddnb_mv: None,
            gpu_temp_c: None,
            cpu_temp_c: None,
            ram_temp_c: None,
            nvme_temp_c: None,
            ambient_temp_c: None,
            fans_rpm: Vec::new(),
            max_fan_rpm: None,
            disk_read_mb_s: 0.0,
            disk_write_mb_s: 0.0,
            net_rx_mb_s: 0.0,
            net_tx_mb_s: 0.0,
            zfs_arc: None,
            battery: None,
            sensors: Vec::new(),
        }
    }

    async fn spawn_server(router: Router) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, router).await.unwrap();
        });
        format!("http://{addr}")
    }

    #[tokio::test]
    async fn streaming_benchmark_handles_split_chunks_and_computes_metrics() {
        #[derive(Clone)]
        struct TestState {
            seen_auth: Arc<Mutex<Option<String>>>,
        }

        async fn handler(State(st): State<TestState>, headers: HeaderMap) -> Response {
            let auth = headers
                .get(header::AUTHORIZATION)
                .and_then(|v| v.to_str().ok())
                .map(ToString::to_string);
            *st.seen_auth.lock().await = auth;

            let chunks: Vec<(u64, &'static str)> = vec![
                // Split mid-line across two SSE chunks.
                (25, "data: {\"choices\":[{\"delta\":{\"con"),
                (0, "tent\":\"Hello\"}}]}\n\n: keep-alive\n\n"),
                // Reasoning delta counts as token output too.
                (
                    30,
                    "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"think\"}}]}\n\n",
                ),
                // Non-JSON line ignored cleanly.
                (0, "data: not-json\n\n"),
                // Final chunk with usage and [DONE].
                (
                    25,
                    "data: {\"choices\":[{\"delta\":{\"content\":\" world\"}}],\"usage\":{\"prompt_tokens\":16,\"completion_tokens\":8}}\n\ndata: [DONE]\n\n",
                ),
            ];

            let body_stream = stream::unfold(chunks.into_iter(), |mut iter| async move {
                let (delay_ms, payload) = iter.next()?;
                if delay_ms > 0 {
                    tokio::time::sleep(Duration::from_millis(delay_ms)).await;
                }
                Some((Ok::<Bytes, std::io::Error>(Bytes::from_static(payload.as_bytes())), iter))
            });

            Response::builder()
                .status(StatusCode::OK)
                .header(header::CONTENT_TYPE, "text/event-stream")
                .body(Body::from_stream(body_stream))
                .unwrap()
        }

        let st = TestState {
            seen_auth: Arc::new(Mutex::new(None)),
        };
        let router = Router::new()
            .route("/v1/chat/completions", post(handler))
            .with_state(st.clone());
        let base_url = spawn_server(router).await;

        let sample_idx = AtomicUsize::new(0);
        let cfg = BenchmarkConfig {
            model: "qwen-test".to_string(),
            backend: BackendKind::Unsloth,
            base_url,
            api_key: Some(SecretString::new("sk-top-secret-999")),
            max_tokens: 64,
            prompt: "Count slowly".to_string(),
        };

        let client = reqwest::Client::new();
        let rec = run_streaming_benchmark(&client, &cfg, || {
            let idx = sample_idx.fetch_add(1, Ordering::AcqRel);
            if idx == 0 {
                sample_hw(20.0, 4.0, 40.0)
            } else {
                sample_hw(22.0, 6.0, 60.0)
            }
        })
        .await
        .unwrap();

        assert_eq!(
            st.seen_auth.lock().await.as_deref(),
            Some("Bearer sk-top-secret-999")
        );
        assert_eq!(rec.engine, "unsloth");
        assert_eq!(rec.model_id, "qwen-test");
        assert_eq!(rec.context_tested, 64);
        assert_eq!(rec.total_tokens, 8);
        assert_eq!(rec.status, "PASSED");
        assert!(rec.ttft_ms >= 20.0, "ttft_ms={}", rec.ttft_ms);
        assert!(rec.elapsed_s >= 0.07, "elapsed_s={}", rec.elapsed_s);
        assert!(rec.decode_tok_s > 0.0, "decode_tok_s={}", rec.decode_tok_s);
        assert!(rec.prefill_tok_s > 0.0, "prefill_tok_s={}", rec.prefill_tok_s);
        assert!((rec.peak_mem_gb - 28.0).abs() < 1e-6, "peak_mem_gb={}", rec.peak_mem_gb);
        assert!((rec.avg_power_w - 50.0).abs() < 1e-6, "avg_power_w={}", rec.avg_power_w);
        assert!((rec.tok_per_w - (rec.decode_tok_s / 50.0)).abs() < 1e-6);
        assert!((rec.joules_per_tok - (50.0 / rec.decode_tok_s)).abs() < 1e-6);
        assert!(!rec.last_tested.is_empty());
    }

    #[tokio::test]
    async fn streaming_benchmark_counts_deltas_without_usage_and_omits_empty_auth() {
        #[derive(Clone)]
        struct TestState {
            had_auth: Arc<Mutex<bool>>,
        }

        async fn handler(State(st): State<TestState>, headers: HeaderMap) -> Response {
            *st.had_auth.lock().await = headers.contains_key(header::AUTHORIZATION);
            let sse = concat!(
                "data: {\"choices\":[{\"text\":\"a\"}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"content\":\"\"}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"content\":\"b\"}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"content\":\"c\"}}]}\n\n",
                "data: [DONE]\n\n",
            );
            Response::builder()
                .status(StatusCode::OK)
                .header(header::CONTENT_TYPE, "text/event-stream")
                .body(Body::from(sse))
                .unwrap()
        }

        let st = TestState {
            had_auth: Arc::new(Mutex::new(true)),
        };
        let router = Router::new()
            .route("/v1/chat/completions", post(handler))
            .with_state(st.clone());
        let base_url = spawn_server(router).await;

        let cfg = BenchmarkConfig {
            model: "local-test".to_string(),
            backend: BackendKind::LlamaServer,
            base_url,
            api_key: Some(SecretString::new("   ")),
            max_tokens: 16,
            prompt: "hi".to_string(),
        };

        let rec = run_streaming_benchmark(&reqwest::Client::new(), &cfg, || {
            sample_hw(10.0, 2.0, 25.0)
        })
        .await
        .unwrap();

        assert!(!*st.had_auth.lock().await);
        assert_eq!(rec.total_tokens, 3);
        assert_eq!(rec.prefill_tok_s, 0.0);
        assert!((rec.peak_mem_gb - 12.0).abs() < 1e-6);
    }

    #[tokio::test]
    async fn streaming_benchmark_counts_ollama_reasoning_delta_and_ttft() {
        async fn handler() -> Response {
            let chunks: Vec<(u64, &'static str)> = vec![
                (25, "data: {\"choices\":[{\"delta\":{\"content\":\"\",\"reasoning\":\"Okay\"}}]}\n\n"),
                (10, "data: {\"choices\":[{\"delta\":{\"content\":\"\",\"reasoning\":\", let's\"}}]}\n\n"),
                (10, "data: {\"choices\":[{\"delta\":{\"content\":\"\",\"reasoning\":\" check\"}}]}\n\ndata: [DONE]\n\n"),
            ];
            let body_stream = stream::unfold(chunks.into_iter(), |mut iter| async move {
                let (delay_ms, payload) = iter.next()?;
                tokio::time::sleep(Duration::from_millis(delay_ms)).await;
                Some((
                    Ok::<Bytes, std::io::Error>(Bytes::from_static(payload.as_bytes())),
                    iter,
                ))
            });
            Response::builder()
                .status(StatusCode::OK)
                .header(header::CONTENT_TYPE, "text/event-stream")
                .body(Body::from_stream(body_stream))
                .unwrap()
        }

        let router = Router::new().route("/v1/chat/completions", post(handler));
        let base_url = spawn_server(router).await;

        let cfg = BenchmarkConfig {
            model: "qwen3:14b".to_string(),
            backend: BackendKind::Ollama,
            base_url,
            api_key: None,
            max_tokens: 32,
            prompt: "think".to_string(),
        };

        let rec = run_streaming_benchmark(&reqwest::Client::new(), &cfg, || {
            sample_hw(12.0, 0.0, 30.0)
        })
        .await
        .unwrap();

        assert_eq!(rec.total_tokens, 3);
        assert!(rec.ttft_ms >= 20.0, "ttft_ms={}", rec.ttft_ms);
        assert!(rec.decode_tok_s > 0.0, "decode_tok_s={}", rec.decode_tok_s);
        assert!((rec.peak_mem_gb - 12.0).abs() < 1e-6);
    }

    #[tokio::test]
    async fn streaming_benchmark_handles_non_2xx_and_scrubs_secret() {
        async fn handler() -> Response {
            let body = json!({
                "error": { "message": "invalid key sk-echoed-secret-123" }
            })
            .to_string();
            Response::builder()
                .status(StatusCode::UNAUTHORIZED)
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(body))
                .unwrap()
        }

        let router = Router::new().route("/v1/chat/completions", post(handler));
        let base_url = spawn_server(router).await;

        let cfg = BenchmarkConfig {
            model: "test-model".to_string(),
            backend: BackendKind::Unsloth,
            base_url,
            api_key: Some(SecretString::new("sk-echoed-secret-123")),
            max_tokens: 32,
            prompt: "hi".to_string(),
        };

        let err = run_streaming_benchmark(&reqwest::Client::new(), &cfg, || {
            sample_hw(1.0, 0.0, 0.0)
        })
        .await
        .unwrap_err();

        assert!(err.contains("401"), "err={err}");
        assert!(err.contains("[REDACTED]"), "err={err}");
        assert!(!err.contains("sk-echoed-secret-123"), "secret leaked in {err}");
    }

    #[tokio::test]
    async fn streaming_benchmark_handles_transport_failure() {
        let cfg = BenchmarkConfig {
            model: "test-model".to_string(),
            backend: BackendKind::Ollama,
            base_url: "http://127.0.0.1:1".to_string(),
            api_key: None,
            max_tokens: 16,
            prompt: "hi".to_string(),
        };

        let err = run_streaming_benchmark(&reqwest::Client::new(), &cfg, || {
            sample_hw(1.0, 0.0, 0.0)
        })
        .await
        .unwrap_err();
        assert!(err.contains("benchmark request failed"), "err={err}");
    }
}
