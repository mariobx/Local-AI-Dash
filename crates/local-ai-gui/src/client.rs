#![forbid(unsafe_code)]

use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures_util::StreamExt;
use local_ai_core::{
    BackendKind, BenchmarkRecord, BenchmarkRunRequest, BenchmarkRunResponse, BenchmarksResponse,
    DashboardSnapshot, HistoryBucket, HistoryResponse, ModelActionRequest, ModelActionResponse,
    StreamEvent,
};
use rust_glass::Waker;
use tokio::sync::mpsc;
use tokio_tungstenite::tungstenite::Message;

const MAX_PEEK_CHARS: usize = 4000;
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
    pub peek_buffer: String,
    pub peek_model: String,
    pub peek_tps: f64,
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
            peek_buffer: String::new(),
            peek_model: String::new(),
            peek_tps: 0.0,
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
    let char_count = buf.chars().count();
    if char_count > max_chars {
        let drop_chars = char_count - max_chars;
        if let Some((byte_idx, _)) = buf.char_indices().nth(drop_chars) {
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
    }

    if changed {
        wake_ui(waker);
    }
    any_ok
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
        Ok(resp) => format!("{action} {model} failed (HTTP {})", resp.status().as_u16()),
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
                    format!("Benchmark complete: {model} ({speed:.1} tok/s)")
                } else {
                    format!("Benchmark failed: {model}")
                }
            }
            Err(_) => format!("Benchmark response unreadable for {model}"),
        },
        Ok(resp) => format!("Benchmark {model} HTTP {}", resp.status().as_u16()),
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
                            && let Some(delta) = val
                                .get("choices")
                                .and_then(|c| c.get(0))
                                .and_then(|c| c.get("delta"))
                                .and_then(|d| d.get("content"))
                                .and_then(|s| s.as_str())
                            && !delta.is_empty()
                        {
                            emitted_tokens = emitted_tokens.saturating_add(1);
                            let secs = started.elapsed().as_secs_f64().max(0.05);
                            let tps = emitted_tokens as f64 / secs;
                            if let Ok(mut g) = state.lock() {
                                push_bounded(&mut g.quick_prompt_output, delta, MAX_QUICK_OUTPUT_CHARS);
                                push_bounded(&mut g.peek_buffer, delta, MAX_PEEK_CHARS);
                                g.peek_model = model.clone();
                                g.peek_tps = tps;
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
            } => {
                if !token.is_empty() {
                    push_bounded(&mut g.peek_buffer, &token, MAX_PEEK_CHARS);
                }
                g.peek_model = model;
                if decode_tps > 0.0 {
                    g.peek_tps = decode_tps;
                } else if done {
                    g.peek_tps = 0.0;
                }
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
    let mut backoff_secs = 1u64;
    let mut history_tick = tokio::time::interval(Duration::from_secs(15));
    history_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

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
                }
            }
        }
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
        g.peek_buffer.clear();
        g.peek_model.clear();
        g.peek_tps = 0.0;
        g.connected = false;
        g.last_error = Some("Connecting…".to_string());
    }
    wake_ui(waker);
}
