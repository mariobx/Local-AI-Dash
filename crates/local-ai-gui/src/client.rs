#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures_util::StreamExt;
use local_ai_core::{
    BackendKind, BenchmarkRecord, BenchmarkRunRequest, BenchmarkRunResponse, BenchmarksResponse,
    CodingEvalSummary, CodingEvalsResponse, DashboardSnapshot, HistoryBucket, HistoryResponse,
    ModelActionRequest, ModelActionResponse, StreamEvent, TraceAnalyticsResponse,
    TraceDetailResponse, TraceFilter, TracePruneResponse, TracesListResponse,
};
use rust_glass::Waker;
use tokio::sync::mpsc;
use tokio_tungstenite::tungstenite::Message;

const MAX_PEEK_CHARS: usize = 8000;
const MAX_TRACKED_PEEK_MODELS: usize = 16;
const MAX_QUICK_OUTPUT_CHARS: usize = 8000;

/// Configured target daemon node (e.g. Local or a remote GPU box).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NodeTarget {
    pub name: String,
    pub base_url: String,
}

/// Shared live telemetry & interaction state updated by the background daemon worker.
#[derive(Debug, Clone)]
pub struct LiveDataState {
    pub snapshot: Option<DashboardSnapshot>,
    pub history: Vec<HistoryBucket>,
    pub current_window: String,
    pub benchmarks: Vec<BenchmarkRecord>,
    pub coding_evals: Vec<CodingEvalSummary>,
    pub coding_evals_total: usize,
    pub traces_list: Option<TracesListResponse>,
    pub trace_analytics: Option<TraceAnalyticsResponse>,
    pub selected_trace_detail: Option<TraceDetailResponse>,
    pub peek_buffer: String,
    pub peek_model: String,
    pub peek_tps: f64,
    /// Bounded per-stream buffers (keyed by `request_id` when present, else `model`)
    /// so concurrent calls to the same model never interleave.
    pub peek_buffers: BTreeMap<String, String>,
    pub peek_model_tps: BTreeMap<String, f64>,
    pub peek_labels: BTreeMap<String, String>,
    pub peek_nodes: BTreeMap<String, String>,
    pub connected: bool,
    pub last_error: Option<String>,
    pub quick_prompt_output: String,
    pub quick_prompt_running: bool,
    pub benchmark_running: bool,
    pub benchmark_progress: Option<(String, String, f32)>,
    pub status_toast: Option<String>,
    pub active_node_name: String,
    pub active_node_url: String,
}

impl Default for LiveDataState {
    fn default() -> Self {
        Self {
            snapshot: None,
            history: Vec::new(),
            current_window: "15m".to_string(),
            benchmarks: Vec::new(),
            coding_evals: Vec::new(),
            coding_evals_total: 0,
            traces_list: None,
            trace_analytics: None,
            selected_trace_detail: None,
            peek_buffer: String::new(),
            peek_model: String::new(),
            peek_tps: 0.0,
            peek_buffers: BTreeMap::new(),
            peek_model_tps: BTreeMap::new(),
            peek_labels: BTreeMap::new(),
            peek_nodes: BTreeMap::new(),
            connected: false,
            last_error: None,
            quick_prompt_output: String::new(),
            quick_prompt_running: false,
            benchmark_running: false,
            benchmark_progress: None,
            status_toast: None,
            active_node_name: "Local".to_string(),
            active_node_url: "http://127.0.0.1:11435".to_string(),
        }
    }
}

/// Commands dispatched from UI threads to the background daemon client thread.
#[derive(Debug, Clone)]
pub enum ClientCommand {
    SwitchNode {
        name: String,
        base_url: String,
    },
    FetchHistory(String),
    LoadModel {
        model: String,
        backend: Option<BackendKind>,
    },
    UnloadModel {
        model: String,
        backend: Option<BackendKind>,
    },
    RunBenchmark {
        model: String,
        backend: Option<BackendKind>,
        max_tokens: u32,
    },
    SendQuickPrompt {
        model: String,
        prompt: String,
    },
    FetchTraces(TraceFilter),
    FetchTraceAnalytics(String),
    FetchTraceDetail(String),
    ExportTraces {
        filter: TraceFilter,
        format: String,
    },
    PruneTraces {
        retention_days: Option<u32>,
        max_rows: Option<usize>,
    },
    RefreshNow,
    Shutdown,
}

/// Handle owning the background tokio worker thread for HTTP + WebSocket daemon comms.
pub struct DaemonClientHandle {
    pub state: Arc<Mutex<LiveDataState>>,
    tx: mpsc::UnboundedSender<ClientCommand>,
    waker: Arc<Mutex<Option<Waker>>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl DaemonClientHandle {
    pub fn spawn(initial_node: NodeTarget) -> Self {
        let initial_state = LiveDataState {
            active_node_name: initial_node.name.clone(),
            active_node_url: normalize_base_url(&initial_node.base_url),
            ..Default::default()
        };
        let state = Arc::new(Mutex::new(initial_state));
        let waker: Arc<Mutex<Option<Waker>>> = Arc::new(Mutex::new(None));
        let (tx, rx) = mpsc::unbounded_channel();

        let state_bg = Arc::clone(&state);
        let waker_bg = Arc::clone(&waker);
        let thread = std::thread::Builder::new()
            .name("local-ai-dash-client".to_string())
            .spawn(move || {
                let rt = match tokio::runtime::Builder::new_multi_thread()
                    .worker_threads(2)
                    .enable_all()
                    .build()
                {
                    Ok(rt) => rt,
                    Err(err) => {
                        if let Ok(mut guard) = state_bg.lock() {
                            guard.last_error = Some(format!("Runtime init error: {err}"));
                        }
                        wake_ui(&waker_bg);
                        return;
                    }
                };
                rt.block_on(worker_loop(initial_node, state_bg, waker_bg, rx));
            })
            .ok();

        Self {
            state,
            tx,
            waker,
            thread,
        }
    }

    pub fn set_waker(&self, waker: Option<Waker>) {
        if let Ok(mut guard) = self.waker.lock() {
            *guard = waker;
        }
    }

    pub fn send(&self, cmd: ClientCommand) {
        let _ = self.tx.send(cmd);
    }

    pub fn snapshot_state(&self) -> LiveDataState {
        self.state
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default()
    }

    pub fn take_toast(&self) -> Option<String> {
        self.state.lock().ok().and_then(|mut g| g.status_toast.take())
    }

    pub fn clear_peek(&self) {
        if let Ok(mut g) = self.state.lock() {
            g.peek_buffer.clear();
            g.peek_tps = 0.0;
            g.peek_buffers.clear();
            g.peek_model_tps.clear();
            g.peek_labels.clear();
            g.peek_nodes.clear();
        }
        wake_ui(&self.waker);
    }

    pub fn clear_peek_model(&self, model: &str) {
        if let Ok(mut g) = self.state.lock() {
            g.peek_buffers.remove(model);
            g.peek_model_tps.remove(model);
            g.peek_labels.remove(model);
            g.peek_nodes.remove(model);
            if g.peek_model == model {
                g.peek_buffer.clear();
                g.peek_tps = 0.0;
            }
        }
        wake_ui(&self.waker);
    }
}

impl Drop for DaemonClientHandle {
    fn drop(&mut self) {
        let _ = self.tx.send(ClientCommand::Shutdown);
        if let Some(handle) = self.thread.take() {
            // Do not block window close forever if a socket is draining.
            drop(handle);
        }
    }
}

fn wake_ui(waker: &Arc<Mutex<Option<Waker>>>) {
    if let Ok(guard) = waker.lock()
        && let Some(ref w) = *guard
    {
        w.wake();
    }
}

fn normalize_base_url(url: &str) -> String {
    url.trim().trim_end_matches('/').to_string()
}

fn ws_stream_url(base_url: &str) -> String {
    let base = normalize_base_url(base_url);
    if let Some(rest) = base.strip_prefix("https://") {
        format!("wss://{rest}/api/v1/stream")
    } else if let Some(rest) = base.strip_prefix("http://") {
        format!("ws://{rest}/api/v1/stream")
    } else {
        format!("ws://{base}/api/v1/stream")
    }
}

fn push_bounded(buf: &mut String, addition: &str, max_chars: usize) {
    buf.push_str(addition);
    if max_chars == 0 {
        buf.clear();
        return;
    }
    let char_count = buf.chars().count();
    if char_count > max_chars {
        let drop_chars = char_count - max_chars;
        if let Some((mut byte_idx, _)) = buf.char_indices().nth(drop_chars) {
            // Prefer trimming on a newline boundary nearby so lines and code fences stay intact.
            // Scan raw bytes instead of slicing `byte_idx + 256`, which can split multi-byte UTF-8.
            if let Some(rel_nl) = buf[byte_idx..].bytes().take(256).position(|b| b == b'\n') {
                byte_idx += rel_nl + 1;
            }
            buf.drain(..byte_idx);
        }
    }
}

async fn fetch_initial_data(
    http: &reqwest::Client,
    base_url: &str,
    window: &str,
    state: &Arc<Mutex<LiveDataState>>,
    waker: &Arc<Mutex<Option<Waker>>>,
) -> bool {
    let mut changed = false;
    let mut any_ok = false;

    let snap_url = format!("{base_url}/api/v1/snapshot");
    match http.get(&snap_url).send().await {
        Ok(resp) if resp.status().is_success() => {
            if let Ok(snap) = resp.json::<DashboardSnapshot>().await
                && let Ok(mut g) = state.lock()
            {
                g.snapshot = Some(snap);
                g.connected = true;
                g.last_error = None;
                changed = true;
                any_ok = true;
            }
        }
        Ok(resp) => {
            if let Ok(mut g) = state.lock() {
                g.last_error = Some(format!("Snapshot HTTP {}", resp.status().as_u16()));
                changed = true;
            }
        }
        Err(_) => {
            if let Ok(mut g) = state.lock()
                && (g.connected || g.last_error.is_none())
            {
                g.connected = false;
                g.last_error = Some("Daemon unreachable — retrying…".to_string());
                changed = true;
            }
        }
    }

    if any_ok {
        let hist_url = format!("{base_url}/api/v1/history?window={window}");
        if let Ok(resp) = http.get(&hist_url).send().await
            && resp.status().is_success()
            && let Ok(hist) = resp.json::<HistoryResponse>().await
            && let Ok(mut g) = state.lock()
        {
            g.history = hist.buckets;
            g.current_window = hist.window;
            changed = true;
        }

        let bench_url = format!("{base_url}/api/v1/benchmarks");
        if let Ok(resp) = http.get(&bench_url).send().await
            && resp.status().is_success()
            && let Ok(bench) = resp.json::<BenchmarksResponse>().await
            && let Ok(mut g) = state.lock()
        {
            g.benchmarks = bench.benchmarks;
            changed = true;
        }

        if fetch_coding_evals_inner(http, base_url, state).await {
            changed = true;
        }
        if fetch_traces_inner(http, base_url, &TraceFilter::default(), state).await {
            changed = true;
        }
        if fetch_trace_analytics_inner(http, base_url, "24h", state).await {
            changed = true;
        }
        // Auto-load detail for the newest trace if none is loaded yet.
        let first_tid = state.lock().ok().and_then(|g| {
            if g.selected_trace_detail.is_some() {
                None
            } else {
                g.traces_list
                    .as_ref()
                    .and_then(|l| l.spans.first())
                    .map(|s| s.trace_id.clone())
            }
        });
        if let Some(tid) = first_tid
            && fetch_trace_detail_inner(http, base_url, &tid, state).await
        {
            changed = true;
        }
    }

    if changed {
        wake_ui(waker);
    }
    any_ok
}

fn trace_filter_query_pairs(filter: &TraceFilter) -> Vec<(&'static str, String)> {
    let mut pairs = Vec::new();
    if let Some(ref n) = filter.node {
        pairs.push(("node", n.clone()));
    }
    if let Some(ref m) = filter.model {
        pairs.push(("model", m.clone()));
    }
    if let Some(ref p) = filter.project {
        pairs.push(("project", p.clone()));
    }
    if let Some(ref s) = filter.status {
        pairs.push(("status", s.clone()));
    }
    if let Some(ref q) = filter.q {
        pairs.push(("q", q.clone()));
    }
    if let Some(since) = filter.since_ms {
        pairs.push(("since_ms", since.to_string()));
    }
    if let Some(min_lat) = filter.min_latency_ms {
        pairs.push(("min_latency_ms", format!("{min_lat}")));
    }
    if let Some(lim) = filter.limit {
        pairs.push(("limit", lim.to_string()));
    }
    if let Some(off) = filter.offset {
        pairs.push(("offset", off.to_string()));
    }
    pairs
}

fn percent_encode_query(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else if b == b' ' {
            out.push_str("%20");
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

fn build_query_url(base: &str, pairs: &[(&str, String)]) -> String {
    if pairs.is_empty() {
        return base.to_string();
    }
    let qs: Vec<String> = pairs
        .iter()
        .map(|(k, v)| format!("{}={}", percent_encode_query(k), percent_encode_query(v)))
        .collect();
    format!("{base}?{}", qs.join("&"))
}

async fn fetch_traces_inner(
    http: &reqwest::Client,
    base_url: &str,
    filter: &TraceFilter,
    state: &Arc<Mutex<LiveDataState>>,
) -> bool {
    let query = trace_filter_query_pairs(filter);
    let url = build_query_url(&format!("{base_url}/api/v1/traces"), &query);
    if let Ok(resp) = http.get(&url).send().await
        && resp.status().is_success()
        && let Ok(list) = resp.json::<TracesListResponse>().await
        && let Ok(mut g) = state.lock()
        && g.traces_list.as_ref() != Some(&list)
    {
        g.traces_list = Some(list);
        return true;
    }
    false
}

async fn fetch_trace_analytics_inner(
    http: &reqwest::Client,
    base_url: &str,
    window: &str,
    state: &Arc<Mutex<LiveDataState>>,
) -> bool {
    let url = build_query_url(
        &format!("{base_url}/api/v1/traces/analytics"),
        &[("window", window.to_string())],
    );
    if let Ok(resp) = http.get(&url).send().await
        && resp.status().is_success()
        && let Ok(an) = resp.json::<TraceAnalyticsResponse>().await
        && let Ok(mut g) = state.lock()
        && g.trace_analytics.as_ref() != Some(&an)
    {
        g.trace_analytics = Some(an);
        return true;
    }
    false
}

async fn fetch_trace_detail_inner(
    http: &reqwest::Client,
    base_url: &str,
    trace_id: &str,
    state: &Arc<Mutex<LiveDataState>>,
) -> bool {
    let url = format!("{base_url}/api/v1/traces/{trace_id}");
    if let Ok(resp) = http.get(&url).send().await
        && resp.status().is_success()
        && let Ok(det) = resp.json::<TraceDetailResponse>().await
        && let Ok(mut g) = state.lock()
        && g.selected_trace_detail.as_ref() != Some(&det)
    {
        g.selected_trace_detail = Some(det);
        return true;
    }
    false
}

async fn export_traces_task(
    http: reqwest::Client,
    base_url: String,
    filter: TraceFilter,
    format: String,
    state: Arc<Mutex<LiveDataState>>,
    waker: Arc<Mutex<Option<Waker>>>,
) {
    let mut query = trace_filter_query_pairs(&filter);
    query.push(("format", format.clone()));
    let url = build_query_url(&format!("{base_url}/api/v1/traces/export"), &query);
    let toast = match http.get(&url).send().await {
        Ok(resp) if resp.status().is_success() => match resp.text().await {
            Ok(body) => {
                let ext = if format.eq_ignore_ascii_case("csv") {
                    "csv"
                } else {
                    "jsonl"
                };
                let ts = chrono::Utc::now().format("%Y%m%d_%H%M%S");
                let dir = local_ai_core::StorageConfig::default()
                    .db_path
                    .parent()
                    .map(|p| p.join("exports"))
                    .unwrap_or_else(|| std::path::PathBuf::from("."));
                let out_path = dir.join(format!("traces_{ts}.{ext}"));
                if let Err(err) = std::fs::create_dir_all(&dir)
                    .and_then(|_| std::fs::write(&out_path, body))
                {
                    format!("Export save failed: {err}")
                } else {
                    format!("Exported traces to {}", out_path.display())
                }
            }
            Err(_) => "Export response unreadable".to_string(),
        },
        Ok(resp) => format!("Export failed (HTTP {})", resp.status().as_u16()),
        Err(_) => "Export request failed (daemon offline)".to_string(),
    };
    if let Ok(mut g) = state.lock() {
        g.status_toast = Some(toast);
    }
    wake_ui(&waker);
}

async fn prune_traces_task(
    http: reqwest::Client,
    base_url: String,
    retention_days: Option<u32>,
    max_rows: Option<usize>,
    state: Arc<Mutex<LiveDataState>>,
    waker: Arc<Mutex<Option<Waker>>>,
) {
    let mut query: Vec<(&str, String)> = Vec::new();
    if let Some(d) = retention_days {
        query.push(("retention_days", d.to_string()));
    }
    if let Some(m) = max_rows {
        query.push(("max_rows", m.to_string()));
    }
    let url = build_query_url(&format!("{base_url}/api/v1/traces/prune"), &query);
    let toast = match http.delete(&url).send().await {
        Ok(resp) if resp.status().is_success() => match resp.json::<TracePruneResponse>().await {
            Ok(res) => format!("Pruned {} old trace span(s)", res.deleted),
            Err(_) => "Trace prune completed".to_string(),
        },
        Ok(resp) => format!("Prune failed (HTTP {})", resp.status().as_u16()),
        Err(_) => "Prune request failed (daemon offline)".to_string(),
    };
    let _ = fetch_traces_inner(&http, &base_url, &TraceFilter::default(), &state).await;
    let _ = fetch_trace_analytics_inner(&http, &base_url, "24h", &state).await;
    if let Ok(mut g) = state.lock() {
        g.status_toast = Some(toast);
    }
    wake_ui(&waker);
}

async fn fetch_coding_evals_inner(
    http: &reqwest::Client,
    base_url: &str,
    state: &Arc<Mutex<LiveDataState>>,
) -> bool {
    let url = format!("{base_url}/api/v1/coding-evals");
    if let Ok(resp) = http.get(&url).send().await
        && resp.status().is_success()
        && let Ok(evals) = resp.json::<CodingEvalsResponse>().await
        && let Ok(mut g) = state.lock()
        && (g.coding_evals != evals.summaries || g.coding_evals_total != evals.total_records)
    {
        g.coding_evals = evals.summaries;
        g.coding_evals_total = evals.total_records;
        return true;
    }
    false
}

async fn fetch_history_only(
    http: &reqwest::Client,
    base_url: &str,
    window: &str,
    state: &Arc<Mutex<LiveDataState>>,
    waker: &Arc<Mutex<Option<Waker>>>,
) {
    let url = format!("{base_url}/api/v1/history?window={window}");
    match http.get(&url).send().await {
        Ok(resp) if resp.status().is_success() => {
            if let Ok(hist) = resp.json::<HistoryResponse>().await
                && let Ok(mut g) = state.lock()
            {
                g.history = hist.buckets;
                g.current_window = hist.window;
            }
            wake_ui(waker);
        }
        Ok(resp) => {
            if let Ok(mut g) = state.lock() {
                g.status_toast = Some(format!("History failed (HTTP {})", resp.status().as_u16()));
            }
            wake_ui(waker);
        }
        Err(_) => {
            if let Ok(mut g) = state.lock() {
                g.status_toast = Some("Failed to fetch history".to_string());
            }
            wake_ui(waker);
        }
    }
}

async fn run_model_action(
    http: &reqwest::Client,
    base_url: &str,
    action: &str,
    model: String,
    backend: Option<BackendKind>,
    state: &Arc<Mutex<LiveDataState>>,
    waker: &Arc<Mutex<Option<Waker>>>,
) {
    let url = format!("{base_url}/api/v1/models/{action}");
    let body = ModelActionRequest {
        model: model.clone(),
        backend,
    };
    let toast = match http.post(&url).json(&body).send().await {
        Ok(resp) if resp.status().is_success() => match resp.json::<ModelActionResponse>().await {
            Ok(res) if res.ok => format!("{}: {}", res.model, res.message),
            Ok(res) => format!("{} failed: {}", res.model, res.message),
            Err(_) => format!("{action} sent for {model}"),
        },
        Ok(resp) => {
            let code = resp.status().as_u16();
            match resp.json::<ModelActionResponse>().await {
                Ok(res) if !res.message.is_empty() => res.message,
                _ => format!("{action} {model} failed (HTTP {code})"),
            }
        }
        Err(_) => format!("Daemon offline while requesting {action} for {model}"),
    };
    if let Ok(mut g) = state.lock() {
        g.status_toast = Some(toast);
    }
    wake_ui(waker);
    let win = state
        .lock()
        .map(|g| g.current_window.clone())
        .unwrap_or_else(|_| "15m".to_string());
    fetch_initial_data(http, base_url, &win, state, waker).await;
}

async fn run_benchmark_task(
    http: reqwest::Client,
    base_url: String,
    model: String,
    backend: Option<BackendKind>,
    max_tokens: u32,
    state: Arc<Mutex<LiveDataState>>,
    waker: Arc<Mutex<Option<Waker>>>,
) {
    if let Ok(mut g) = state.lock() {
        g.benchmark_running = true;
        g.benchmark_progress = Some((model.clone(), "Starting".to_string(), 0.05));
    }
    wake_ui(&waker);

    let url = format!("{base_url}/api/v1/benchmarks/run");
    let req = BenchmarkRunRequest {
        model: model.clone(),
        backend,
        max_tokens: Some(max_tokens),
        prompt: None,
    };

    let toast = match http
        .post(&url)
        .timeout(Duration::from_secs(300))
        .json(&req)
        .send()
        .await
    {
        Ok(resp) if resp.status().is_success() => match resp.json::<BenchmarkRunResponse>().await {
            Ok(res) => {
                let speed = res.record.decode_tok_s;
                let key = res.record.key();
                if let Ok(mut g) = state.lock() {
                    if let Some(existing) = g.benchmarks.iter_mut().find(|r| r.key() == key) {
                        *existing = res.record;
                    } else {
                        g.benchmarks.push(res.record);
                    }
                }
                if res.ok {
                    if speed > 0.0 {
                        format!("Benchmark complete: {model} ({speed:.1} tok/s)")
                    } else {
                        format!("Benchmark complete: {model}")
                    }
                } else {
                    format!("Benchmark failed: {model}")
                }
            }
            Err(_) => format!("Benchmark response unreadable for {model}"),
        },
        Ok(resp) => {
            let code = resp.status().as_u16();
            match resp.json::<BenchmarkRunResponse>().await {
                Ok(res) => {
                    let err_msg = res.record.error.clone();
                    let key = res.record.key();
                    if let Ok(mut g) = state.lock() {
                        if let Some(existing) = g.benchmarks.iter_mut().find(|r| r.key() == key) {
                            *existing = res.record;
                        } else {
                            g.benchmarks.push(res.record);
                        }
                    }
                    if err_msg.is_empty() {
                        format!("Benchmark {model} failed (HTTP {code})")
                    } else {
                        format!("Benchmark {model} failed: {err_msg}")
                    }
                }
                Err(_) => format!("Benchmark {model} HTTP {code}"),
            }
        }
        Err(_) => format!("Benchmark request failed for {model}"),
    };

    if let Ok(mut g) = state.lock() {
        g.benchmark_running = false;
        g.benchmark_progress = None;
        g.status_toast = Some(toast);
    }
    wake_ui(&waker);
}

/// Streams a quick test prompt via OpenAI-compatible SSE `/v1/chat/completions`.
/// Never logs prompt or completion text.
async fn run_quick_prompt_task(
    http: reqwest::Client,
    base_url: String,
    model: String,
    prompt: String,
    state: Arc<Mutex<LiveDataState>>,
    waker: Arc<Mutex<Option<Waker>>>,
) {
    if let Ok(mut g) = state.lock() {
        g.quick_prompt_running = true;
        g.quick_prompt_output.clear();
        g.peek_model = model.clone();
    }
    wake_ui(&waker);

    let url = format!("{base_url}/v1/chat/completions");
    let payload = serde_json::json!({
        "model": model,
        "stream": true,
        "max_tokens": 256,
        "messages": [
            { "role": "user", "content": prompt }
        ]
    });

    let started = std::time::Instant::now();
    let mut emitted_tokens: u64 = 0;

    let result = http
        .post(&url)
        .timeout(Duration::from_secs(120))
        .json(&payload)
        .send()
        .await;

    match result {
        Ok(resp) if resp.status().is_success() => {
            let mut stream = resp.bytes_stream();
            let mut line_buf = String::new();
            while let Some(chunk_res) = stream.next().await {
                let Ok(bytes) = chunk_res else {
                    break;
                };
                line_buf.push_str(&String::from_utf8_lossy(&bytes));
                while let Some(pos) = line_buf.find('\n') {
                    let line = line_buf[..pos].trim().to_string();
                    line_buf.drain(..=pos);
                    if let Some(data) = line.strip_prefix("data:") {
                        let trimmed = data.trim();
                        if trimmed == "[DONE]" {
                            break;
                        }
                        if let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed)
                            && let Some(d_obj) = val
                                .get("choices")
                                .and_then(|c| c.get(0))
                                .and_then(|c| c.get("delta"))
                            && let Some(delta) = d_obj
                                .get("content")
                                .and_then(|s| s.as_str())
                                .filter(|s| !s.is_empty())
                                .or_else(|| {
                                    d_obj
                                        .get("reasoning_content")
                                        .and_then(|s| s.as_str())
                                        .filter(|s| !s.is_empty())
                                })
                                .or_else(|| {
                                    d_obj
                                        .get("reasoning")
                                        .and_then(|s| s.as_str())
                                        .filter(|s| !s.is_empty())
                                })
                        {
                            emitted_tokens = emitted_tokens.saturating_add(1);
                            let secs = started.elapsed().as_secs_f64().max(0.05);
                            let tps = emitted_tokens as f64 / secs;
                            if let Ok(mut g) = state.lock() {
                                push_bounded(&mut g.quick_prompt_output, delta, MAX_QUICK_OUTPUT_CHARS);
                                push_peek_for_model(&mut g, &model, delta, tps, false);
                            }
                            wake_ui(&waker);
                        }
                    }
                }
            }
        }
        Ok(resp) => {
            if let Ok(mut g) = state.lock() {
                g.quick_prompt_output = format!("HTTP error {}", resp.status().as_u16());
                g.status_toast = Some(format!("Prompt HTTP {}", resp.status().as_u16()));
            }
        }
        Err(_) => {
            if let Ok(mut g) = state.lock() {
                g.quick_prompt_output = "Daemon unreachable or timed out.".to_string();
                g.status_toast = Some("Quick prompt failed".to_string());
            }
        }
    }

    if let Ok(mut g) = state.lock() {
        g.quick_prompt_running = false;
    }
    wake_ui(&waker);
}

fn handle_stream_event(
    ev: StreamEvent,
    state: &Arc<Mutex<LiveDataState>>,
    waker: &Arc<Mutex<Option<Waker>>>,
) {
    if let Ok(mut g) = state.lock() {
        match ev {
            StreamEvent::Snapshot { snapshot } => {
                g.snapshot = Some(*snapshot);
                g.connected = true;
                g.last_error = None;
            }
            StreamEvent::TokenPeek {
                model,
                backend: _,
                token,
                decode_tps,
                done,
                request_id,
                source_label,
                node,
            } => {
                push_peek_for_stream(
                    &mut g,
                    &model,
                    request_id.as_deref(),
                    source_label.as_deref(),
                    node.as_deref(),
                    &token,
                    decode_tps,
                    done,
                );
            }
            StreamEvent::BenchmarkProgress {
                model,
                stage,
                progress,
            } => {
                g.benchmark_running = progress < 1.0;
                g.benchmark_progress = if progress >= 1.0 {
                    None
                } else {
                    Some((model, stage, progress))
                };
            }
            StreamEvent::Alert { level: _, message } => {
                g.status_toast = Some(message);
            }
        }
    }
    wake_ui(waker);
}

async fn worker_loop(
    initial_node: NodeTarget,
    state: Arc<Mutex<LiveDataState>>,
    waker: Arc<Mutex<Option<Waker>>>,
    mut rx: mpsc::UnboundedReceiver<ClientCommand>,
) {
    let http = reqwest::Client::builder()
        .timeout(Duration::from_secs(10))
        .connect_timeout(Duration::from_secs(4))
        .build()
        .unwrap_or_else(|_| reqwest::Client::new());

    let mut base_url = normalize_base_url(&initial_node.base_url);
    let mut window = "15m".to_string();
    let mut trace_filter = TraceFilter::default();
    let mut trace_window = "24h".to_string();
    let mut backoff_secs = 1u64;
    let mut history_tick = tokio::time::interval(Duration::from_secs(60));
    history_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let mut evals_tick = tokio::time::interval(Duration::from_secs(15));
    evals_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

    loop {
        let online = fetch_initial_data(&http, &base_url, &window, &state, &waker).await;
        if online {
            backoff_secs = 1;
            let ws_url = ws_stream_url(&base_url);
            if let Ok((mut ws, _)) = tokio_tungstenite::connect_async(&ws_url).await {
                loop {
                    tokio::select! {
                        msg = ws.next() => {
                            match msg {
                                Some(Ok(Message::Text(text))) => {
                                    if let Ok(ev) = serde_json::from_str::<StreamEvent>(&text) {
                                        handle_stream_event(ev, &state, &waker);
                                    }
                                }
                                Some(Ok(Message::Close(_))) | Some(Err(_)) | None => {
                                    if let Ok(mut g) = state.lock() {
                                        g.connected = false;
                                        g.last_error = Some("Stream disconnected — reconnecting…".to_string());
                                    }
                                    wake_ui(&waker);
                                    break;
                                }
                                _ => {}
                            }
                        }
                        _ = history_tick.tick() => {
                            fetch_history_only(&http, &base_url, &window, &state, &waker).await;
                        }
                        _ = evals_tick.tick() => {
                            let mut woke = fetch_coding_evals_inner(&http, &base_url, &state).await;
                            if fetch_traces_inner(&http, &base_url, &trace_filter, &state).await {
                                woke = true;
                            }
                            if fetch_trace_analytics_inner(&http, &base_url, &trace_window, &state).await {
                                woke = true;
                            }
                            if woke {
                                wake_ui(&waker);
                            }
                        }
                        cmd = rx.recv() => {
                            match cmd {
                                Some(ClientCommand::Shutdown) | None => return,
                                Some(ClientCommand::SwitchNode { name, base_url: next_url }) => {
                                    base_url = normalize_base_url(&next_url);
                                    reset_for_node(&state, &waker, name, base_url.clone());
                                    backoff_secs = 1;
                                    break;
                                }
                                Some(ClientCommand::FetchHistory(next_win)) => {
                                    window = next_win.clone();
                                    fetch_history_only(&http, &base_url, &next_win, &state, &waker).await;
                                }
                                Some(ClientCommand::LoadModel { model, backend }) => {
                                    let h = http.clone();
                                    let b = base_url.clone();
                                    let s = Arc::clone(&state);
                                    let w = Arc::clone(&waker);
                                    tokio::spawn(async move {
                                        run_model_action(&h, &b, "load", model, backend, &s, &w).await;
                                    });
                                }
                                Some(ClientCommand::UnloadModel { model, backend }) => {
                                    let h = http.clone();
                                    let b = base_url.clone();
                                    let s = Arc::clone(&state);
                                    let w = Arc::clone(&waker);
                                    tokio::spawn(async move {
                                        run_model_action(&h, &b, "unload", model, backend, &s, &w).await;
                                    });
                                }
                                Some(ClientCommand::RunBenchmark { model, backend, max_tokens }) => {
                                    tokio::spawn(run_benchmark_task(
                                        http.clone(),
                                        base_url.clone(),
                                        model,
                                        backend,
                                        max_tokens,
                                        Arc::clone(&state),
                                        Arc::clone(&waker),
                                    ));
                                }
                                Some(ClientCommand::SendQuickPrompt { model, prompt }) => {
                                    tokio::spawn(run_quick_prompt_task(
                                        http.clone(),
                                        base_url.clone(),
                                        model,
                                        prompt,
                                        Arc::clone(&state),
                                        Arc::clone(&waker),
                                    ));
                                }
                                Some(ClientCommand::FetchTraces(next_filter)) => {
                                    trace_filter = next_filter.clone();
                                    let h = http.clone();
                                    let b = base_url.clone();
                                    let s = Arc::clone(&state);
                                    let w = Arc::clone(&waker);
                                    tokio::spawn(async move {
                                        if fetch_traces_inner(&h, &b, &next_filter, &s).await {
                                            wake_ui(&w);
                                        }
                                    });
                                }
                                Some(ClientCommand::FetchTraceAnalytics(next_win)) => {
                                    trace_window = next_win.clone();
                                    let h = http.clone();
                                    let b = base_url.clone();
                                    let s = Arc::clone(&state);
                                    let w = Arc::clone(&waker);
                                    tokio::spawn(async move {
                                        if fetch_trace_analytics_inner(&h, &b, &next_win, &s).await {
                                            wake_ui(&w);
                                        }
                                    });
                                }
                                Some(ClientCommand::FetchTraceDetail(tid)) => {
                                    let h = http.clone();
                                    let b = base_url.clone();
                                    let s = Arc::clone(&state);
                                    let w = Arc::clone(&waker);
                                    tokio::spawn(async move {
                                        if fetch_trace_detail_inner(&h, &b, &tid, &s).await {
                                            wake_ui(&w);
                                        }
                                    });
                                }
                                Some(ClientCommand::ExportTraces { filter, format }) => {
                                    tokio::spawn(export_traces_task(
                                        http.clone(),
                                        base_url.clone(),
                                        filter,
                                        format,
                                        Arc::clone(&state),
                                        Arc::clone(&waker),
                                    ));
                                }
                                Some(ClientCommand::PruneTraces {
                                    retention_days,
                                    max_rows,
                                }) => {
                                    tokio::spawn(prune_traces_task(
                                        http.clone(),
                                        base_url.clone(),
                                        retention_days,
                                        max_rows,
                                        Arc::clone(&state),
                                        Arc::clone(&waker),
                                    ));
                                }
                                Some(ClientCommand::RefreshNow) => {
                                    fetch_initial_data(&http, &base_url, &window, &state, &waker).await;
                                }
                            }
                        }
                    }
                }
            }
        }

        // Offline backoff wait — wakes immediately on SwitchNode / RefreshNow / Shutdown.
        let delay = Duration::from_secs(backoff_secs);
        backoff_secs = (backoff_secs * 2).min(15);
        tokio::select! {
            _ = tokio::time::sleep(delay) => {}
            cmd = rx.recv() => {
                match cmd {
                    Some(ClientCommand::Shutdown) | None => return,
                    Some(ClientCommand::SwitchNode { name, base_url: next_url }) => {
                        base_url = normalize_base_url(&next_url);
                        reset_for_node(&state, &waker, name, base_url.clone());
                        backoff_secs = 1;
                    }
                    Some(ClientCommand::FetchHistory(next_win)) => {
                        window = next_win;
                    }
                    Some(ClientCommand::RefreshNow) => {
                        backoff_secs = 1;
                    }
                    Some(ClientCommand::LoadModel { model, backend }) => {
                        let h = http.clone();
                        let b = base_url.clone();
                        let s = Arc::clone(&state);
                        let w = Arc::clone(&waker);
                        tokio::spawn(async move {
                            run_model_action(&h, &b, "load", model, backend, &s, &w).await;
                        });
                    }
                    Some(ClientCommand::UnloadModel { model, backend }) => {
                        let h = http.clone();
                        let b = base_url.clone();
                        let s = Arc::clone(&state);
                        let w = Arc::clone(&waker);
                        tokio::spawn(async move {
                            run_model_action(&h, &b, "unload", model, backend, &s, &w).await;
                        });
                    }
                    Some(ClientCommand::RunBenchmark { model, backend, max_tokens }) => {
                        tokio::spawn(run_benchmark_task(
                            http.clone(),
                            base_url.clone(),
                            model,
                            backend,
                            max_tokens,
                            Arc::clone(&state),
                            Arc::clone(&waker),
                        ));
                    }
                    Some(ClientCommand::SendQuickPrompt { model, prompt }) => {
                        tokio::spawn(run_quick_prompt_task(
                            http.clone(),
                            base_url.clone(),
                            model,
                            prompt,
                            Arc::clone(&state),
                            Arc::clone(&waker),
                        ));
                    }
                    Some(ClientCommand::FetchTraces(next_filter)) => {
                        trace_filter = next_filter;
                    }
                    Some(ClientCommand::FetchTraceAnalytics(next_win)) => {
                        trace_window = next_win;
                    }
                    Some(ClientCommand::FetchTraceDetail(_))
                    | Some(ClientCommand::ExportTraces { .. })
                    | Some(ClientCommand::PruneTraces { .. }) => {}
                }
            }
        }
    }
}

fn push_peek_for_model(
    g: &mut LiveDataState,
    model: &str,
    token: &str,
    decode_tps: f64,
    done: bool,
) {
    push_peek_for_stream(g, model, None, None, None, token, decode_tps, done);
}

#[allow(clippy::too_many_arguments)]
fn push_peek_for_stream(
    g: &mut LiveDataState,
    model: &str,
    request_id: Option<&str>,
    source_label: Option<&str>,
    node: Option<&str>,
    token: &str,
    decode_tps: f64,
    done: bool,
) {
    let stream_key = request_id.filter(|s| !s.is_empty()).unwrap_or(model);
    if !stream_key.is_empty() {
        if !g.peek_buffers.contains_key(stream_key) && g.peek_buffers.len() >= MAX_TRACKED_PEEK_MODELS {
            // Keep memory strictly bounded overnight by evicting the first idle key if full.
            let evict_key = g
                .peek_buffers
                .keys()
                .find(|k| g.peek_model_tps.get(*k).copied().unwrap_or(0.0) <= 0.0)
                .cloned()
                .or_else(|| g.peek_buffers.keys().next().cloned());
            if let Some(k) = evict_key {
                g.peek_buffers.remove(&k);
                g.peek_model_tps.remove(&k);
                g.peek_labels.remove(&k);
                g.peek_nodes.remove(&k);
            }
        }
        let entry = g.peek_buffers.entry(stream_key.to_string()).or_default();
        if !token.is_empty() {
            push_bounded(entry, token, MAX_PEEK_CHARS);
        }
        if done && !entry.trim().is_empty() && !entry.ends_with("\n\n───\n\n") {
            push_bounded(entry, "\n\n───\n\n", MAX_PEEK_CHARS);
        }
        if let Some(lbl) = source_label.filter(|s| !s.is_empty()) {
            g.peek_labels.insert(stream_key.to_string(), lbl.to_string());
        }
        if let Some(n) = node.filter(|s| !s.is_empty()) {
            g.peek_nodes.insert(stream_key.to_string(), n.to_string());
        }
        if done {
            g.peek_model_tps.insert(stream_key.to_string(), 0.0);
        } else if decode_tps > 0.0 {
            g.peek_model_tps.insert(stream_key.to_string(), decode_tps);
        }
    }

    if !token.is_empty() {
        push_bounded(&mut g.peek_buffer, token, MAX_PEEK_CHARS);
    }
    if done && !g.peek_buffer.trim().is_empty() && !g.peek_buffer.ends_with("\n\n───\n\n") {
        push_bounded(&mut g.peek_buffer, "\n\n───\n\n", MAX_PEEK_CHARS);
    }
    g.peek_model = stream_key.to_string();
    if done {
        g.peek_tps = 0.0;
    } else if decode_tps > 0.0 {
        g.peek_tps = decode_tps;
    }
}

fn reset_for_node(
    state: &Arc<Mutex<LiveDataState>>,
    waker: &Arc<Mutex<Option<Waker>>>,
    name: String,
    base_url: String,
) {
    if let Ok(mut g) = state.lock() {
        g.active_node_name = name;
        g.active_node_url = base_url;
        g.snapshot = None;
        g.history.clear();
        g.benchmarks.clear();
        g.coding_evals.clear();
        g.coding_evals_total = 0;
        g.traces_list = None;
        g.trace_analytics = None;
        g.selected_trace_detail = None;
        g.peek_buffer.clear();
        g.peek_model.clear();
        g.peek_tps = 0.0;
        g.peek_buffers.clear();
        g.peek_model_tps.clear();
        g.peek_labels.clear();
        g.peek_nodes.clear();
        g.connected = false;
        g.last_error = Some("Connecting…".to_string());
    }
    wake_ui(waker);
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures_util::SinkExt;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    #[test]
    fn push_bounded_never_panics_on_multibyte_utf8_boundaries() {
        // Place multi-byte chars (2-byte, 3-byte em dash '—' / '•', 4-byte emoji) at every
        // alignment around the 256-byte newline lookahead window.
        let fillers = ["—", "•", "→", "é", "🚀", "日本語"];
        for filler in fillers {
            for pad in 0..=270 {
                let mut buf = "x".repeat(pad);
                buf.push_str(filler);
                buf.push_str(&"a".repeat(32));
                buf.push('\n');
                buf.push_str("tail");
                let addition = "—end";
                push_bounded(&mut buf, addition, 40);
                assert!(buf.ends_with("—end"));
                assert!(buf.len() < 400);
            }
        }

        // Exact regression of the live crash: '—' spanning bytes 257..260 past byte_idx.
        let mut reg = String::new();
        reg.push_str(&"p".repeat(100)); // dropped prefix
        reg.push_str(&"a".repeat(257));
        reg.push('—');
        reg.push_str(&"b".repeat(40));
        push_bounded(&mut reg, "ok", 302);
        assert!(reg.ends_with("ok"));
        assert!(reg.contains('—'));
    }

    #[test]
    fn push_bounded_prefers_nearby_newline_and_handles_edges() {
        // drop_chars = 5 lands inside "dropme", advances cleanly to first '\n'.
        let mut buf = "dropme\nkeep line 1\nkeep line 2".to_string();
        push_bounded(&mut buf, "!", 26);
        assert_eq!(buf, "keep line 1\nkeep line 2!");

        // drop_chars = 7 lands at 'k' of "keep line 1", advances cleanly to second '\n'.
        let mut buf2 = "dropme\nkeep line 1\nkeep line 2".to_string();
        push_bounded(&mut buf2, "!", 24);
        assert_eq!(buf2, "keep line 2!");

        // Newline further than 256 bytes falls back cleanly to exact char boundary.
        let mut long = format!("{}{}\nend", "a".repeat(50), "b".repeat(300));
        push_bounded(&mut long, "", 304);
        assert!(long.ends_with("\nend"));

        // Zero cap clears buffer cleanly.
        let mut z = "hello".to_string();
        push_bounded(&mut z, " world", 0);
        assert!(z.is_empty());
    }

    #[test]
    fn push_peek_for_model_isolates_evicts_and_stays_bounded_with_utf8() {
        let mut g = LiveDataState::default();
        let chunk = "token — • → 🚀\n";
        for _ in 0..800 {
            push_peek_for_model(&mut g, "ornith", chunk, 45.2, false);
        }
        assert!(g.peek_buffers["ornith"].chars().count() <= MAX_PEEK_CHARS);
        assert!((g.peek_model_tps["ornith"] - 45.2).abs() < 0.01);

        // Concurrent model does not overwrite ornith's buffer.
        push_peek_for_model(&mut g, "qwen4-strata", "hello", 60.0, true);
        assert!(g.peek_buffers["qwen4-strata"].ends_with("\n\n───\n\n"));
        assert_eq!(g.peek_model_tps["qwen4-strata"], 0.0);
        assert!(g.peek_buffers["ornith"].contains("token"));

        // Eviction caps tracked models at MAX_TRACKED_PEEK_MODELS.
        for i in 0..(MAX_TRACKED_PEEK_MODELS + 5) {
            push_peek_for_model(&mut g, &format!("m-{i}"), "hi", 0.0, true);
        }
        assert!(g.peek_buffers.len() <= MAX_TRACKED_PEEK_MODELS);
    }

    #[test]
    fn daemon_client_survives_multibyte_ws_flood_and_keeps_models() {
        let rt = tokio::runtime::Runtime::new().expect("tokio runtime");
        let (addr, _server_task, expected_models, expected_slots) = rt.block_on(async {
            let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind mock");
            let addr = listener.local_addr().expect("mock addr");

            // Reuse the app's real DashboardSnapshot struct so mock schema can never drift.
            let snapshot = crate::app::build_demo_live_state()
                .snapshot
                .expect("demo snapshot");
            let expected_models = snapshot.models.len();
            let expected_slots = snapshot.slots.len();
            let snap_body = serde_json::to_string(&snapshot).expect("serialize snapshot");

            let server_task = tokio::spawn(async move {
                loop {
                    let Ok((mut stream, _)) = listener.accept().await else {
                        break;
                    };
                    let snap_body = snap_body.clone();
                    tokio::spawn(async move {
                        let mut buf = [0u8; 4096];
                        let Ok(n) = stream.peek(&mut buf).await else {
                            return;
                        };
                        let head = String::from_utf8_lossy(&buf[..n]).into_owned();
                        if head.starts_with("GET /api/v1/stream") {
                            let Ok(mut ws) = tokio_tungstenite::accept_async(stream).await else {
                                return;
                            };
                            // Flood > MAX_PEEK_CHARS with em dashes, bullets, and emoji at varied offsets.
                            let piece = "alpha — beta • gamma → delta 🚀\n".to_string();
                            for i in 0..420 {
                                let ev = StreamEvent::TokenPeek {
                                    model: "ornith".to_string(),
                                    backend: BackendKind::Unsloth,
                                    token: format!("{i}: {piece}"),
                                    decode_tps: 55.0,
                                    done: false,
                                    request_id: None,
                                    source_label: None,
                                    node: None,
                                };
                                let txt = serde_json::to_string(&ev).expect("serialize ev");
                                if ws.send(Message::Text(txt.into())).await.is_err() {
                                    return;
                                }
                            }
                            let done_ev = StreamEvent::TokenPeek {
                                model: "ornith".to_string(),
                                backend: BackendKind::Unsloth,
                                token: String::new(),
                                decode_tps: 0.0,
                                done: true,
                                request_id: None,
                                source_label: None,
                                node: None,
                            };
                            let _ = ws
                                .send(Message::Text(
                                    serde_json::to_string(&done_ev).expect("done").into(),
                                ))
                                .await;
                            let _ = tokio::time::sleep(Duration::from_secs(2)).await;
                        } else {
                            let _ = stream.read(&mut buf).await;
                            let body = if head.starts_with("GET /api/v1/snapshot") {
                                snap_body
                            } else if head.starts_with("GET /api/v1/history") {
                                r#"{"window":"15m","buckets":[]}"#.to_string()
                            } else if head.starts_with("GET /api/v1/benchmarks") {
                                r#"{"benchmarks":[]}"#.to_string()
                            } else if head.starts_with("GET /api/v1/coding-evals") {
                                r#"{"total_records":0,"summaries":[]}"#.to_string()
                            } else if head.starts_with("GET /api/v1/traces/analytics") {
                                r#"{"window":"24h","total_calls":0,"error_calls":0,"error_rate_pct":0.0,"prompt_tokens":0,"completion_tokens":0,"reasoning_tokens":0,"total_tokens":0,"p50_latency_ms":0.0,"p95_latency_ms":0.0,"p50_ttft_ms":0.0,"avg_decode_tps":0.0,"by_node":[],"by_model":[],"series":[],"cloud_savings":[]}"#.to_string()
                            } else if head.starts_with("GET /api/v1/traces") {
                                r#"{"total":0,"limit":100,"offset":0,"spans":[],"facets":{"nodes":[],"models":[],"projects":[]}}"#.to_string()
                            } else {
                                "{}".to_string()
                            };
                            let resp = format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                                body.len()
                            );
                            let _ = stream.write_all(resp.as_bytes()).await;
                        }
                    });
                }
            });
            (addr, server_task, expected_models, expected_slots)
        });

        let client = DaemonClientHandle::spawn(NodeTarget {
            name: "Mock".to_string(),
            base_url: format!("http://{addr}"),
        });

        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        let mut saw_done = false;
        while std::time::Instant::now() < deadline {
            let st = client.snapshot_state();
            if st.connected
                && st
                    .snapshot
                    .as_ref()
                    .is_some_and(|s| s.models.len() == expected_models && s.slots.len() == expected_slots)
                && st
                    .peek_buffers
                    .get("ornith")
                    .is_some_and(|b| b.ends_with("\n\n───\n\n") && b.contains('—'))
            {
                saw_done = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(25));
        }

        let final_state = client.snapshot_state();
        assert!(
            saw_done,
            "client stopped or failed during multi-byte WS flood: connected={}, models={}, peek_len={}",
            final_state.connected,
            final_state.snapshot.as_ref().map(|s| s.models.len()).unwrap_or(0),
            final_state.peek_buffers.get("ornith").map(|s| s.len()).unwrap_or(0),
        );
        assert!(final_state.peek_buffers["ornith"].chars().count() <= MAX_PEEK_CHARS);
    }

    #[test]
    fn concurrent_ornith_requests_stay_isolated_with_labels() {
        let mut g = LiveDataState::default();
        push_peek_for_stream(
            &mut g,
            "Ornith-1.5-35B-A3B",
            Some("Ornith-1.5#1"),
            Some("Ornith-1.5 · #1 (.3)"),
            None,
            "class KotlinBackend:",
            44.0,
            false,
        );
        push_peek_for_stream(
            &mut g,
            "Ornith-1.5-35B-A3B",
            Some("Ornith-1.5#2"),
            Some("Ornith-1.5 · #2 (.4)"),
            Some("gpu-a"),
            "func validateSwift()",
            41.0,
            false,
        );

        assert_eq!(g.peek_buffers["Ornith-1.5#1"], "class KotlinBackend:");
        assert_eq!(g.peek_buffers["Ornith-1.5#2"], "func validateSwift()");
        assert_eq!(g.peek_labels["Ornith-1.5#1"], "Ornith-1.5 · #1 (.3)");
        assert_eq!(g.peek_labels["Ornith-1.5#2"], "Ornith-1.5 · #2 (.4)");
        assert_eq!(g.peek_nodes.get("Ornith-1.5#1"), None);
        assert_eq!(g.peek_nodes.get("Ornith-1.5#2").map(String::as_str), Some("gpu-a"));

        // Finishing request #1 must NOT zero out request #2's live speed.
        push_peek_for_stream(
            &mut g,
            "Ornith-1.5-35B-A3B",
            Some("Ornith-1.5#1"),
            Some("Ornith-1.5 · #1 (.3)"),
            None,
            "",
            0.0,
            true,
        );
        assert_eq!(g.peek_model_tps["Ornith-1.5#1"], 0.0);
        assert_eq!(g.peek_model_tps["Ornith-1.5#2"], 41.0);
        assert!(g.peek_buffers["Ornith-1.5#1"].ends_with("\n\n───\n\n"));
        assert!(!g.peek_buffers["Ornith-1.5#2"].contains("───"));
    }
}
