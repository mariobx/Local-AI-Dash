#![forbid(unsafe_code)]

//! Native Rust single-file and parallel-batch coding worker engine.
//!
//! Builds prompts, calls Murmur's loopback or CLI bridges, extracts code,
//! runs verification, and records results.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use tokio::process::Command;
use tokio::sync::Mutex;
use tokio::time::{timeout, Duration};

use super::router::{recommend_routes, select_anti_thrash_per_node, LiveModelOffer};
use super::signatures::{
    extract_api_signatures, extract_code_from_response, resolve_jailed_path, resolve_workspace_root,
};
use crate::cli_bridge::run_cli_bridge_prompt;
use crate::router::with_sanitized_header;
use crate::state::{now_epoch_ms, DaemonState};
use murmur_core::{
    CodingEvalRecord, OrchestrateAttemptSummary, OrchestrateBatchRequest,
    OrchestrateBatchResponse, OrchestrateFileRequest, OrchestrateFileResponse, RouteCandidate,
    RouteRecommendationResponse, RoutingScope, SubscriptionBridgeKind, SwarmEvent, TaskKind,
    MURMUR_HDR_AGENT, MURMUR_HDR_ATTEMPT, MURMUR_HDR_GOAL, MURMUR_HDR_ORCHESTRATOR,
    MURMUR_HDR_PARENT, MURMUR_HDR_REASON, MURMUR_HDR_TASK, MURMUR_HDR_WORKSPACE,
};

/// Maximum size (in bytes) for a single context or API signature file.
const MAX_FILE_BYTES: usize = 12 * 1024;

/// Maximum total attempts per file (including first try).
const MAX_ATTEMPTS: u32 = 5;

/// Timeout for verification commands (seconds).
const VERIFY_TIMEOUT_SECS: u64 = 120;

/// Default retries if not specified.
const DEFAULT_RETRIES: u32 = 2;

/// Returns `true` if the URL indicates a cloud endpoint.
fn is_cloud_url(url: &str) -> bool {
    let lower = url.trim().to_ascii_lowercase();
    if lower.starts_with("https://") {
        if lower.contains("127.0.0.1")
            || lower.contains("localhost")
            || lower.contains("::1")
            || lower.contains("10.")
            || lower.contains("172.16.")
            || lower.contains("192.168.")
        {
            return false;
        }
        return true;
    }
    false
}

/// Returns `true` if the node name corresponds to a subscription CLI bridge.
fn is_cli_bridge_node(node: &str) -> bool {
    matches!(node, "claude-cli" | "codex-cli")
}

/// Returns the `SubscriptionBridgeKind` for a CLI bridge node, if applicable.
fn cli_bridge_kind(node: &str) -> Option<SubscriptionBridgeKind> {
    match node {
        "claude-cli" => Some(SubscriptionBridgeKind::ClaudeCli),
        "codex-cli" => Some(SubscriptionBridgeKind::CodexCli),
        _ => None,
    }
}

/// Read a file, returning its content truncated to `MAX_FILE_BYTES`.
fn read_file_capped(path: &Path) -> String {
    match std::fs::read_to_string(path) {
        Ok(content) => {
            if content.len() > MAX_FILE_BYTES {
                let mut end = MAX_FILE_BYTES;
                while !content.is_char_boundary(end) {
                    end -= 1;
                }
                let mut truncated = content[..end].to_string();
                truncated.push_str("\n\n[... truncated ...]");
                truncated
            } else {
                content
            }
        }
        Err(_) => String::new(),
    }
}

/// Combines online local backend models, remote/ephemeral/cloud nodes, and
/// logged-in official CLI subscription bridges into a list of live offers.
pub async fn collect_live_offers(state: &DaemonState) -> Vec<LiveModelOffer> {
    let mut offers: Vec<LiveModelOffer> = Vec::new();

    // 1. Local backends from prober snapshot
    let local_snap = state.prober.probe_all(&state.config, false).await;
    let local_backends = [
        (murmur_core::BackendKind::Ollama, "ollama"),
        (murmur_core::BackendKind::LmStudio, "lmstudio"),
        (murmur_core::BackendKind::LlamaServer, "llama_server"),
        (murmur_core::BackendKind::Vllm, "vllm"),
        (murmur_core::BackendKind::Sglang, "sglang"),
        (murmur_core::BackendKind::Mlx, "mlx"),
        (murmur_core::BackendKind::Unsloth, "unsloth"),
        (murmur_core::BackendKind::Strata, "strata"),
    ];
    for (backend, prefix) in local_backends {
        let probe = local_snap.probes.get(backend);
        if !probe.online {
            continue;
        }
        for m in &probe.models {
            offers.push(LiveModelOffer {
                node: "local".to_string(),
                model: m.clone(),
                asked_model: format!("{prefix}/{m}"),
                is_cloud: false,
                ephemeral: false,
                loaded: true,
                bench_tok_s: None,
            });
        }
    }

    // 2. Remote / ephemeral / cloud nodes
    let remote_nodes = state.remote_prober.probe_all(&state.config, false).await;
    for node in remote_nodes {
        let is_cloud = is_cloud_url(&node.url);
        for m in &node.models {
            offers.push(LiveModelOffer {
                node: node.name.clone(),
                model: m.clone(),
                asked_model: m.clone(),
                is_cloud,
                ephemeral: node.ephemeral,
                loaded: node.online,
                bench_tok_s: None,
            });
        }
    }

    // 3. Logged-in subscription CLI bridges
    let bridges = crate::cli_bridge::probe_subscription_bridges();
    for bridge in &bridges {
        if !bridge.logged_in {
            continue;
        }
        for model in &bridge.default_models {
            offers.push(LiveModelOffer {
                node: bridge.node_name.clone(),
                model: model.clone(),
                asked_model: model.clone(),
                is_cloud: true,
                ephemeral: false,
                loaded: true,
                bench_tok_s: None,
            });
        }
    }

    // Deduplicate by (node, asked_model) keeping first occurrence
    let mut seen = HashSet::new();
    offers.retain(|o| seen.insert((o.node.clone(), o.asked_model.clone())));
    offers
}

/// Loads SQLite priors & coding eval summaries from state and delegates to
/// `recommend_routes`.
pub async fn recommend_for_state(
    state: &DaemonState,
    task_type: TaskKind,
    routing_scope: RoutingScope,
    preferred_node: Option<&str>,
    preferred_model: Option<&str>,
) -> RouteRecommendationResponse {
    let offers = collect_live_offers(state).await;
    let priors = state.list_orch_profiles();
    let evals = state.coding_evals_response().summaries;

    recommend_routes(
        &offers,
        &priors,
        &evals,
        task_type,
        routing_scope,
        preferred_node,
        preferred_model,
    )
}

/// Orchestrates a single file: builds prompt, calls model, extracts code,
/// writes atomically, runs verification, and records the result.
pub async fn run_orchestrate_file(
    state: Arc<DaemonState>,
    req: OrchestrateFileRequest,
) -> OrchestrateFileResponse {
    let start = Instant::now();

    let workspace_root = match resolve_workspace_root(&req.workspace) {
        Ok(p) => p,
        Err(e) => {
            return OrchestrateFileResponse {
                ok: false,
                target: req.target.clone(),
                node: String::new(),
                model: String::new(),
                attempts: 0,
                attempt_1_pass: false,
                final_pass: false,
                lines_written: 0,
                elapsed_ms: start.elapsed().as_millis() as u64,
                effective_tok_s: 0.0,
                verify_output: String::new(),
                error: Some(e),
                history: Vec::new(),
            };
        }
    };

    let target_path = match resolve_jailed_path(&workspace_root, &req.target) {
        Ok(p) => p,
        Err(e) => {
            return OrchestrateFileResponse {
                ok: false,
                target: req.target.clone(),
                node: String::new(),
                model: String::new(),
                attempts: 0,
                attempt_1_pass: false,
                final_pass: false,
                lines_written: 0,
                elapsed_ms: start.elapsed().as_millis() as u64,
                effective_tok_s: 0.0,
                verify_output: String::new(),
                error: Some(e),
                history: Vec::new(),
            };
        }
    };

    let policy = state.get_workspace_policy(Some(&req.workspace));
    let routing_scope = req.routing_scope.unwrap_or(policy.routing_scope);

    let recommendation = recommend_for_state(
        &state,
        req.task_type,
        routing_scope,
        req.node.as_deref(),
        req.model.as_deref(),
    )
    .await;

    let mut candidates = select_anti_thrash_per_node(&recommendation.candidates);

    if let Some(ref node) = req.node
        && let Some(pos) = candidates.iter().position(|c| c.node == *node)
    {
        let exact = candidates.remove(pos);
        candidates.insert(0, exact);
    }
    if let Some(ref model) = req.model
        && let Some(pos) = candidates.iter().position(|c| c.asked_model == *model)
    {
        let exact = candidates.remove(pos);
        candidates.insert(0, exact);
    }

    let system_prompt = build_system_prompt(&req, &workspace_root);
    let base_user_prompt = build_user_prompt(&req, &workspace_root, &target_path);

    let max_attempts = (req.retries.unwrap_or(DEFAULT_RETRIES) + 1).min(MAX_ATTEMPTS);

    let mut history: Vec<OrchestrateAttemptSummary> = Vec::new();
    let mut final_ok = false;
    let mut final_node = String::new();
    let mut final_model = String::new();
    let mut final_verify_output = String::new();
    let mut final_error: Option<String> = None;
    let mut lines_written: usize = 0;
    let mut total_prompt_tokens: u64 = 0;
    let mut total_completion_tokens: u64 = 0;

    let verify_cmd = req
        .verify_cmd
        .clone()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            if policy.gate_cmd.trim().is_empty() {
                None
            } else {
                Some(policy.gate_cmd.clone())
            }
        });

    emit_pulse(
        &state,
        &req,
        Some(format!("dispatch:{}", req.target)),
        Some(format!(
            "dispatching · {} across {} candidates",
            req.target,
            candidates.len()
        )),
    );

    let fallback = RouteCandidate {
        node: "local".to_string(),
        model: "default".to_string(),
        asked_model: "default".to_string(),
        is_cloud: false,
        ephemeral: false,
        loaded: true,
        prior_score: 0.5,
        empirical_score: None,
        blended_score: 0.5,
        first_try_pass_rate: None,
        final_pass_rate: None,
        runs: 0,
        prefer_no_think: false,
        avg_tok_s: None,
        route_reason: "fallback".to_string(),
    };

    let mut current_user_prompt = base_user_prompt;

    for attempt in 0..max_attempts {
        let candidate = if candidates.is_empty() {
            &fallback
        } else {
            &candidates[(attempt as usize) % candidates.len()]
        };

        let node = &candidate.node;
        let model = &candidate.asked_model;

        emit_pulse(
            &state,
            &req,
            Some(format!("attempt:{node}:{model}")),
            Some(format!(
                "attempt {}/{} · {} on {node}/{model}",
                attempt + 1,
                max_attempts,
                req.target
            )),
        );

        let attempt_start = Instant::now();
        let max_tokens = req.max_tokens.unwrap_or(4096);

        let call_result = if is_cli_bridge_node(node) {
            call_cli_bridge(node, model, &system_prompt, &current_user_prompt, &workspace_root)
                .await
        } else {
            call_loopback(
                &state,
                node,
                model,
                &system_prompt,
                &current_user_prompt,
                &req,
                attempt,
                max_tokens,
            )
            .await
        };

        let attempt_elapsed = attempt_start.elapsed().as_millis() as u64;

        match call_result {
            Ok(response) => {
                total_prompt_tokens += response.prompt_tokens;
                total_completion_tokens += response.completion_tokens;

                let code = match extract_non_empty_code(&response.content, req.markdown) {
                    Ok(c) => c,
                    Err(err_msg) => {
                        history.push(OrchestrateAttemptSummary {
                            attempt: attempt + 1,
                            node: node.clone(),
                            model: model.clone(),
                            ok: false,
                            verify_passed: false,
                            elapsed_ms: attempt_elapsed,
                            prompt_tokens: response.prompt_tokens,
                            completion_tokens: response.completion_tokens,
                            effective_tok_s: tok_s(response.completion_tokens, attempt_elapsed),
                            error: Some(err_msg.clone()),
                        });
                        final_error = Some(err_msg);
                        final_node = node.clone();
                        final_model = model.clone();
                        continue;
                    }
                };
                if let Err(e) = write_atomic(&target_path, &code) {
                    let err_msg = format!("atomic write failed: {e}");
                    history.push(OrchestrateAttemptSummary {
                        attempt: attempt + 1,
                        node: node.clone(),
                        model: model.clone(),
                        ok: false,
                        verify_passed: false,
                        elapsed_ms: attempt_elapsed,
                        prompt_tokens: response.prompt_tokens,
                        completion_tokens: response.completion_tokens,
                        effective_tok_s: tok_s(response.completion_tokens, attempt_elapsed),
                        error: Some(err_msg.clone()),
                    });
                    final_error = Some(err_msg);
                    continue;
                }
                lines_written = code.lines().count();

                let (verify_passed, verify_output) = if let Some(ref cmd) = verify_cmd {
                    emit_pulse(
                        &state,
                        &req,
                        Some(format!("verify:{node}:{model}")),
                        Some(format!(
                            "verifying · {} via `{cmd}` on {node}/{model}",
                            req.target
                        )),
                    );
                    run_verify_cmd(cmd, &workspace_root).await
                } else {
                    (true, String::new())
                };

                final_verify_output = verify_output.clone();

                if verify_passed {
                    history.push(OrchestrateAttemptSummary {
                        attempt: attempt + 1,
                        node: node.clone(),
                        model: model.clone(),
                        ok: true,
                        verify_passed: true,
                        elapsed_ms: attempt_elapsed,
                        prompt_tokens: response.prompt_tokens,
                        completion_tokens: response.completion_tokens,
                        effective_tok_s: tok_s(response.completion_tokens, attempt_elapsed),
                        error: None,
                    });
                    final_ok = true;
                    final_node = node.clone();
                    final_model = model.clone();
                    emit_pulse(
                        &state,
                        &req,
                        Some(format!("verify:{node}:{model}")),
                        Some(format!("verify PASS · {} on {node}/{model}", req.target)),
                    );
                    break;
                }

                let err_msg = format!("verify failed: {}", verify_output.trim());
                history.push(OrchestrateAttemptSummary {
                    attempt: attempt + 1,
                    node: node.clone(),
                    model: model.clone(),
                    ok: true,
                    verify_passed: false,
                    elapsed_ms: attempt_elapsed,
                    prompt_tokens: response.prompt_tokens,
                    completion_tokens: response.completion_tokens,
                    effective_tok_s: tok_s(response.completion_tokens, attempt_elapsed),
                    error: Some(err_msg.clone()),
                });
                final_error = Some(err_msg);
                final_node = node.clone();
                final_model = model.clone();
                current_user_prompt.push_str(&format!(
                    "\n\n# Previous verification failure\n{}\nFix all reported errors.",
                    verify_output.trim()
                ));
                emit_pulse(
                    &state,
                    &req,
                    Some(format!("verify:{node}:{model}")),
                    Some(format!("verify FAIL · {} on {node}/{model}", req.target)),
                );
            }
            Err(e) => {
                let err_msg = format!("call error: {e}");
                history.push(OrchestrateAttemptSummary {
                    attempt: attempt + 1,
                    node: node.clone(),
                    model: model.clone(),
                    ok: false,
                    verify_passed: false,
                    elapsed_ms: attempt_elapsed,
                    prompt_tokens: 0,
                    completion_tokens: 0,
                    effective_tok_s: 0.0,
                    error: Some(err_msg.clone()),
                });
                final_error = Some(err_msg);
                final_node = node.clone();
                final_model = model.clone();
            }
        }
    }

    let elapsed_ms = start.elapsed().as_millis() as u64;
    let effective_tok_s = tok_s(total_completion_tokens, elapsed_ms);
    let attempt_1_pass = history
        .first()
        .map(|h| h.ok && h.verify_passed)
        .unwrap_or(false);

    let record = CodingEvalRecord {
        ts: now_epoch_ms().to_string(),
        node: final_node.clone(),
        model_id: final_model.clone(),
        backend: if is_cli_bridge_node(&final_node) {
            "cli_bridge".to_string()
        } else {
            "loopback".to_string()
        },
        task_type: req.task_type.as_str().to_string(),
        no_think: req.no_think.unwrap_or(false),
        attempts: history.len() as u32,
        attempt_1_pass,
        final_pass: final_ok,
        elapsed_s: elapsed_ms as f64 / 1000.0,
        prompt_tokens: total_prompt_tokens,
        completion_tokens: total_completion_tokens,
        effective_tok_s,
        verify_cmd: verify_cmd.unwrap_or_default(),
    };
    state.record_coding_eval(&record);

    OrchestrateFileResponse {
        ok: final_ok,
        target: req.target,
        node: final_node,
        model: final_model,
        attempts: history.len() as u32,
        attempt_1_pass,
        final_pass: final_ok,
        lines_written,
        elapsed_ms,
        effective_tok_s,
        verify_output: final_verify_output,
        error: final_error,
        history,
    }
}

/// Dispatches tasks in parallel, at most one per physical node at a time.
pub async fn run_orchestrate_batch(
    state: Arc<DaemonState>,
    req: OrchestrateBatchRequest,
) -> OrchestrateBatchResponse {
    let max_parallel = req.max_parallel.unwrap_or(4).clamp(1, 8);
    let semaphore = Arc::new(tokio::sync::Semaphore::new(max_parallel));

    let node_locks: Arc<Mutex<HashMap<String, Arc<Mutex<()>>>>> =
        Arc::new(Mutex::new(HashMap::new()));

    let mut handles = Vec::with_capacity(req.tasks.len());

    for task in req.tasks {
        let state = state.clone();
        let sem = semaphore.clone();
        let locks = node_locks.clone();

        handles.push(tokio::spawn(async move {
            let _permit = sem.acquire().await.expect("semaphore closed");
            let node = task.node.clone().unwrap_or_else(|| "local".to_string());
            let node_mutex = {
                let mut map = locks.lock().await;
                map.entry(node)
                    .or_insert_with(|| Arc::new(Mutex::new(())))
                    .clone()
            };
            let _node_guard = node_mutex.lock().await;
            run_orchestrate_file(state, task).await
        }));
    }

    let mut results = Vec::with_capacity(handles.len());
    for handle in handles {
        match handle.await {
            Ok(resp) => results.push(resp),
            Err(e) => results.push(OrchestrateFileResponse {
                ok: false,
                target: String::new(),
                node: String::new(),
                model: String::new(),
                attempts: 0,
                attempt_1_pass: false,
                final_pass: false,
                lines_written: 0,
                elapsed_ms: 0,
                effective_tok_s: 0.0,
                verify_output: String::new(),
                error: Some(format!("task panicked: {e}")),
                history: Vec::new(),
            }),
        }
    }

    let passed = results.iter().filter(|r| r.ok).count();
    let failed = results.len() - passed;

    OrchestrateBatchResponse {
        ok: failed == 0,
        passed,
        failed,
        results,
    }
}

fn tok_s(completion_tokens: u64, elapsed_ms: u64) -> f64 {
    if elapsed_ms == 0 {
        0.0
    } else {
        completion_tokens as f64 / (elapsed_ms as f64 / 1000.0)
    }
}

/// Build the system prompt for a coding task.
fn build_system_prompt(req: &OrchestrateFileRequest, workspace_root: &Path) -> String {
    let mut parts: Vec<String> = Vec::new();
    parts.push(
        "You are an expert software engineer. Generate only the requested file content."
            .to_string(),
    );

    if !req.spec.is_empty() {
        parts.push(format!("# Specification\n{}", req.spec));
    }

    for api_path in &req.api_from {
        if let Ok(jailed) = resolve_jailed_path(workspace_root, api_path) {
            let content = read_file_capped(&jailed);
            if !content.is_empty() {
                let sigs = extract_api_signatures(&jailed, &content, MAX_FILE_BYTES);
                if !sigs.is_empty() {
                    parts.push(format!("# API signatures from {api_path}\n{sigs}"));
                }
            }
        }
    }

    parts.join("\n\n")
}

/// Build the user prompt including context files and current target content.
fn build_user_prompt(
    req: &OrchestrateFileRequest,
    workspace_root: &Path,
    target_path: &Path,
) -> String {
    let mut parts: Vec<String> = Vec::new();

    for ctx_path in &req.context_files {
        if let Ok(jailed) = resolve_jailed_path(workspace_root, ctx_path) {
            let content = read_file_capped(&jailed);
            if !content.is_empty() {
                parts.push(format!("# Context from {ctx_path}\n{content}"));
            }
        }
    }

    if target_path.exists() {
        let content = read_file_capped(target_path);
        if !content.is_empty() {
            parts.push(format!("# Current file: {}\n{content}", req.target));
        }
    }

    let task_instruction = match req.task_type {
        TaskKind::Code => "Write the code for the specified file.",
        TaskKind::Fix => "Fix the bugs in the specified file.",
        TaskKind::Test => "Write tests for the specified file.",
        TaskKind::Markdown => "Write documentation in Markdown.",
        TaskKind::Architecture => "Write an architecture document.",
        TaskKind::Security => "Write a security analysis.",
    };
    parts.push(format!("# Task\n{task_instruction}"));
    parts.push(
        "Output the file content inside a single fenced code block with the appropriate language tag."
            .to_string(),
    );

    parts.join("\n\n")
}

struct ModelCallResult {
    content: String,
    prompt_tokens: u64,
    completion_tokens: u64,
}

/// Prefix `model` with `"{node}/"` when routing to a non-local node so Murmur's
/// gateway dispatches to that remote/cloud node instead of returning 404.
fn resolve_gateway_model(node: &str, model: &str) -> String {
    let trimmed_node = node.trim();
    if trimmed_node.is_empty() || trimmed_node.eq_ignore_ascii_case("local") {
        return model.to_string();
    }
    let prefix = format!("{trimmed_node}/");
    if model.len() >= prefix.len() && model[..prefix.len()].eq_ignore_ascii_case(&prefix) {
        model.to_string()
    } else {
        format!("{trimmed_node}/{model}")
    }
}

/// Build the JSON request body for Murmur's loopback `/v1/chat/completions`.
/// Always requests SSE streaming (`"stream": true`) so intermediate NAT/Cloudflare/Tailscale
/// connections stay active during long generations and Murmur Swarm displays live tok/s & peek.
fn build_loopback_body(
    node: &str,
    model: &str,
    system: &str,
    user: &str,
    max_tokens: u64,
    no_think: bool,
) -> serde_json::Value {
    let gateway_model = resolve_gateway_model(node, model);
    let mut body = serde_json::json!({
        "model": gateway_model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user}
        ],
        "max_tokens": max_tokens,
        "stream": true,
        "no_think": no_think,
    });
    if no_think && let Some(obj) = body.as_object_mut() {
        obj.insert(
            "chat_template_kwargs".to_string(),
            serde_json::json!({ "enable_thinking": false }),
        );
    }
    body
}

/// Accumulate one SSE line (`data: {...}`) into content and usage counters.
fn accumulate_sse_line(
    line: &str,
    content: &mut String,
    prompt_tokens: &mut u64,
    completion_tokens: &mut u64,
) {
    let trimmed = line.trim();
    let Some(payload) = trimmed.strip_prefix("data:") else {
        return;
    };
    let payload = payload.trim();
    if payload.is_empty() || payload == "[DONE]" {
        return;
    }
    let Ok(val) = serde_json::from_str::<serde_json::Value>(payload) else {
        return;
    };
    if let Some(choice) = val.get("choices").and_then(|c| c.get(0)) {
        if let Some(piece) = choice
            .get("delta")
            .and_then(|d| d.get("content"))
            .and_then(|c| c.as_str())
        {
            content.push_str(piece);
        } else if let Some(piece) = choice
            .get("message")
            .and_then(|m| m.get("content"))
            .and_then(|c| c.as_str())
        {
            content.push_str(piece);
        }
    }
    if let Some(usage) = val.get("usage") {
        if let Some(pt) = usage.get("prompt_tokens").and_then(|v| v.as_u64())
            && pt > 0
        {
            *prompt_tokens = pt;
        }
        if let Some(ct) = usage.get("completion_tokens").and_then(|v| v.as_u64())
            && ct > 0
        {
            *completion_tokens = ct;
        }
    }
}

/// Parse a non-streaming JSON response (or fallback SSE payload) into `ModelCallResult`.
fn parse_loopback_text_response(text: &str) -> Result<ModelCallResult, String> {
    if text.lines().any(|l| l.trim_start().starts_with("data:")) {
        let mut content = String::new();
        let mut prompt_tokens = 0u64;
        let mut completion_tokens = 0u64;
        for line in text.lines() {
            accumulate_sse_line(line, &mut content, &mut prompt_tokens, &mut completion_tokens);
        }
        if completion_tokens == 0 && !content.is_empty() {
            completion_tokens = ((content.len() as f64) / 3.6).ceil() as u64;
        }
        return Ok(ModelCallResult {
            content,
            prompt_tokens,
            completion_tokens,
        });
    }

    let json: serde_json::Value =
        serde_json::from_str(text).map_err(|e| format!("invalid JSON from loopback: {e}"))?;

    let content = json["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or_default()
        .to_string();
    let prompt_tokens = json["usage"]["prompt_tokens"].as_u64().unwrap_or(0);
    let completion_tokens = json["usage"]["completion_tokens"].as_u64().unwrap_or(0);

    Ok(ModelCallResult {
        content,
        prompt_tokens,
        completion_tokens,
    })
}

/// Strip fences/`<think>` blocks and reject empty output so the retry/failover loop continues.
fn extract_non_empty_code(raw_content: &str, markdown: bool) -> Result<String, String> {
    let cleaned = extract_code_from_response(raw_content, markdown);
    if cleaned.trim().is_empty() {
        Err("model returned empty code output".to_string())
    } else {
        Ok(cleaned)
    }
}

/// Call Murmur's loopback `/v1/chat/completions` endpoint.
#[allow(clippy::too_many_arguments)]
async fn call_loopback(
    state: &DaemonState,
    node: &str,
    model: &str,
    system: &str,
    user: &str,
    req: &OrchestrateFileRequest,
    attempt: u32,
    max_tokens: u64,
) -> Result<ModelCallResult, String> {
    let body = build_loopback_body(
        node,
        model,
        system,
        user,
        max_tokens,
        req.no_think.unwrap_or(false),
    );

    let url = format!("http://127.0.0.1:{}/v1/chat/completions", state.config.port);
    let orch_name =
        state.resolve_workspace_orchestrator(&req.workspace, req.orchestrator.as_deref());
    let mut rb = state.client.post(&url).json(&body);
    rb = with_sanitized_header(
        rb,
        reqwest::header::HeaderName::from_static(MURMUR_HDR_ORCHESTRATOR),
        &orch_name,
        128,
    );
    rb = with_sanitized_header(
        rb,
        reqwest::header::HeaderName::from_static(MURMUR_HDR_WORKSPACE),
        &req.workspace,
        512,
    );
    if let Some(ref agent) = req.agent_name {
        rb = with_sanitized_header(
            rb,
            reqwest::header::HeaderName::from_static(MURMUR_HDR_AGENT),
            agent,
            128,
        );
    }
    rb = with_sanitized_header(
        rb,
        reqwest::header::HeaderName::from_static(MURMUR_HDR_TASK),
        &req.target,
        256,
    );
    rb = with_sanitized_header(
        rb,
        reqwest::header::HeaderName::from_static(MURMUR_HDR_GOAL),
        &req.spec,
        512,
    );
    rb = with_sanitized_header(
        rb,
        reqwest::header::HeaderName::from_static(MURMUR_HDR_REASON),
        &format!("orchestrate:{node}"),
        256,
    );
    rb = with_sanitized_header(
        rb,
        reqwest::header::HeaderName::from_static(MURMUR_HDR_ATTEMPT),
        &(attempt + 1).to_string(),
        16,
    );
    if let Some(ref parent) = req.parent_request_id {
        rb = with_sanitized_header(
            rb,
            reqwest::header::HeaderName::from_static(MURMUR_HDR_PARENT),
            parent,
            128,
        );
    }

    let mut resp = rb
        .send()
        .await
        .map_err(|e| format!("loopback request failed: {e}"))?;

    let status = resp.status();
    if !status.is_success() {
        let text = resp
            .text()
            .await
            .map_err(|e| format!("failed to read loopback error body: {e}"))?;
        return Err(format!("loopback returned {status}: {text}"));
    }

    let is_sse = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|ct| ct.to_ascii_lowercase().contains("text/event-stream"));

    if is_sse {
        let mut content = String::new();
        let mut prompt_tokens = 0u64;
        let mut completion_tokens = 0u64;
        let mut pending: Vec<u8> = Vec::new();

        while let Some(chunk) = resp
            .chunk()
            .await
            .map_err(|e| format!("failed reading loopback SSE chunk: {e}"))?
        {
            pending.extend_from_slice(&chunk);
            while let Some(pos) = pending.iter().position(|&b| b == b'\n') {
                let line_bytes: Vec<u8> = pending.drain(..=pos).collect();
                let line = String::from_utf8_lossy(&line_bytes);
                accumulate_sse_line(&line, &mut content, &mut prompt_tokens, &mut completion_tokens);
            }
        }
        if !pending.is_empty() {
            let line = String::from_utf8_lossy(&pending);
            accumulate_sse_line(&line, &mut content, &mut prompt_tokens, &mut completion_tokens);
        }
        if completion_tokens == 0 && !content.is_empty() {
            completion_tokens = ((content.len() as f64) / 3.6).ceil() as u64;
        }
        return Ok(ModelCallResult {
            content,
            prompt_tokens,
            completion_tokens,
        });
    }

    let text = resp
        .text()
        .await
        .map_err(|e| format!("failed to read loopback response body: {e}"))?;
    parse_loopback_text_response(&text)
}

/// Call a logged-in subscription CLI bridge.
async fn call_cli_bridge(
    node: &str,
    model: &str,
    system: &str,
    user: &str,
    workspace_root: &Path,
) -> Result<ModelCallResult, String> {
    let kind = cli_bridge_kind(node).ok_or_else(|| format!("unknown CLI bridge node: {node}"))?;
    let sys_opt = if system.is_empty() {
        None
    } else {
        Some(system)
    };
    let out = run_cli_bridge_prompt(
        kind,
        Some(model),
        sys_opt,
        user,
        Some(workspace_root),
        VERIFY_TIMEOUT_SECS,
        |_kind, _chunk| {},
    )
    .await?;
    Ok(ModelCallResult {
        content: out.content,
        prompt_tokens: out.prompt_tokens,
        completion_tokens: out.completion_tokens,
    })
}

/// Write `content` to `target_path` atomically via a temp sibling + rename.
fn write_atomic(target_path: &Path, content: &str) -> std::io::Result<()> {
    if let Some(parent) = target_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp_name = format!(
        ".{}.{}.tmp",
        target_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("file"),
        std::process::id()
    );
    let tmp_path: PathBuf = target_path.with_file_name(tmp_name);
    std::fs::write(&tmp_path, content)?;
    std::fs::rename(&tmp_path, target_path)?;
    Ok(())
}

/// Run a verification shell command inside `workspace_root` with timeout.
async fn run_verify_cmd(cmd: &str, workspace_root: &Path) -> (bool, String) {
    let fut = Command::new("sh")
        .arg("-c")
        .arg(cmd)
        .current_dir(workspace_root)
        .output();

    match timeout(Duration::from_secs(VERIFY_TIMEOUT_SECS), fut).await {
        Ok(Ok(output)) => {
            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);
            let mut combined = String::new();
            if !stdout.is_empty() {
                combined.push_str(&stdout);
            }
            if !stderr.is_empty() {
                if !combined.is_empty() && !combined.ends_with('\n') {
                    combined.push('\n');
                }
                combined.push_str(&stderr);
            }
            (output.status.success(), combined)
        }
        Ok(Err(e)) => (false, format!("failed to spawn verify command: {e}")),
        Err(_) => (
            false,
            format!("verify command timed out after {VERIFY_TIMEOUT_SECS}s"),
        ),
    }
}

/// Emit an `OrchestratorPulse` swarm event for UI telemetry.
fn emit_pulse(
    state: &DaemonState,
    req: &OrchestrateFileRequest,
    active_task: Option<String>,
    detail: Option<String>,
) {
    let orchestrator =
        state.resolve_workspace_orchestrator(&req.workspace, req.orchestrator.as_deref());
    state.record_swarm_event(SwarmEvent::OrchestratorPulse {
        ts_ms: now_epoch_ms(),
        orchestrator,
        goal: None,
        status: "running".to_string(),
        active_task,
        detail,
        session_id: req.session_id.clone(),
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_run_verify_cmd_pass_and_fail() {
        let dir = std::env::temp_dir();
        let (ok, out) = run_verify_cmd("echo hello-verify", &dir).await;
        assert!(ok);
        assert!(out.contains("hello-verify"));

        let (ok2, out2) = run_verify_cmd("echo bad-verify >&2; exit 2", &dir).await;
        assert!(!ok2);
        assert!(out2.contains("bad-verify"));
    }

    #[test]
    fn test_is_cloud_url() {
        assert!(!is_cloud_url("http://127.0.0.1:8080"));
        assert!(!is_cloud_url("https://localhost:8443"));
        assert!(!is_cloud_url("https://192.168.1.10:8080"));
        assert!(is_cloud_url("https://api.example.com/v1"));
    }

    #[test]
    fn test_cli_bridge_helpers() {
        assert!(is_cli_bridge_node("claude-cli"));
        assert!(is_cli_bridge_node("codex-cli"));
        assert!(!is_cli_bridge_node("ananke"));
        assert!(matches!(
            cli_bridge_kind("claude-cli"),
            Some(SubscriptionBridgeKind::ClaudeCli)
        ));
        assert!(matches!(
            cli_bridge_kind("codex-cli"),
            Some(SubscriptionBridgeKind::CodexCli)
        ));
        assert!(cli_bridge_kind("nyx").is_none());
    }

    #[test]
    fn test_build_prompts_include_spec_and_task() {
        let req = OrchestrateFileRequest {
            workspace: "/tmp".to_string(),
            target: "src/lib.rs".to_string(),
            spec: "Add greet helper".to_string(),
            task_type: TaskKind::Code,
            ..Default::default()
        };
        let root = std::env::temp_dir();
        let sys = build_system_prompt(&req, &root);
        let usr = build_user_prompt(&req, &root, &root.join("nonexistent_murmur_test.rs"));
        assert!(sys.contains("Add greet helper"));
        assert!(usr.contains("Write the code for the specified file."));
    }

    #[test]
    fn test_anti_thrash_node_locking_per_node_map() {
        let mut map: HashMap<String, Arc<Mutex<()>>> = HashMap::new();
        let a1 = map
            .entry("node-a".to_string())
            .or_insert_with(|| Arc::new(Mutex::new(())))
            .clone();
        let a2 = map
            .entry("node-a".to_string())
            .or_insert_with(|| Arc::new(Mutex::new(())))
            .clone();
        let b1 = map
            .entry("node-b".to_string())
            .or_insert_with(|| Arc::new(Mutex::new(())))
            .clone();
        assert!(Arc::ptr_eq(&a1, &a2));
        assert!(!Arc::ptr_eq(&a1, &b1));
    }

    #[test]
    fn test_resolve_gateway_model_prefixing() {
        assert_eq!(
            resolve_gateway_model("nous", "deepseek/deepseek-v4-flash"),
            "nous/deepseek/deepseek-v4-flash"
        );
        assert_eq!(
            resolve_gateway_model("nous", "nous/deepseek/deepseek-v4-flash"),
            "nous/deepseek/deepseek-v4-flash"
        );
        assert_eq!(
            resolve_gateway_model("NOUS", "nous/deepseek/deepseek-v4-flash"),
            "nous/deepseek/deepseek-v4-flash"
        );
        assert_eq!(
            resolve_gateway_model("local", "qwen3-coder"),
            "qwen3-coder"
        );
        assert_eq!(
            resolve_gateway_model("LOCAL", "ollama/qwen3-coder"),
            "ollama/qwen3-coder"
        );
    }

    #[test]
    fn test_build_loopback_body_no_think_kwargs() {
        let with_no_think =
            build_loopback_body("nous", "deepseek/deepseek-v4-flash", "sys", "usr", 512, true);
        assert_eq!(with_no_think["model"], "nous/deepseek/deepseek-v4-flash");
        assert_eq!(with_no_think["stream"], true);
        assert_eq!(
            with_no_think["chat_template_kwargs"]["enable_thinking"],
            false
        );

        let with_think = build_loopback_body("local", "qwen3-coder", "sys", "usr", 512, false);
        assert_eq!(with_think["model"], "qwen3-coder");
        assert_eq!(with_think["stream"], true);
        assert!(with_think.get("chat_template_kwargs").is_none());
    }

    #[test]
    fn test_parse_loopback_sse_and_json_responses() {
        let sse = concat!(
            ": keepalive\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"fn hi() \"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"{ println!(\\\"ok\\\"); }\"}}]}\n\n",
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":42,\"completion_tokens\":9}}\n\n",
            "data: [DONE]\n"
        );
        let parsed = parse_loopback_text_response(sse).unwrap();
        assert_eq!(parsed.content, "fn hi() { println!(\"ok\"); }");
        assert_eq!(parsed.prompt_tokens, 42);
        assert_eq!(parsed.completion_tokens, 9);

        let json = r#"{"choices":[{"message":{"content":"plain json"}}],"usage":{"prompt_tokens":10,"completion_tokens":3}}"#;
        let parsed_json = parse_loopback_text_response(json).unwrap();
        assert_eq!(parsed_json.content, "plain json");
        assert_eq!(parsed_json.prompt_tokens, 10);
        assert_eq!(parsed_json.completion_tokens, 3);
    }

    #[test]
    fn test_extract_non_empty_code_empty_fails() {
        assert_eq!(
            extract_non_empty_code("", false),
            Err("model returned empty code output".to_string())
        );
        assert_eq!(
            extract_non_empty_code("   \n\t  ", false),
            Err("model returned empty code output".to_string())
        );
        assert_eq!(
            extract_non_empty_code("<think>still thinking...</think>\n", false),
            Err("model returned empty code output".to_string())
        );
        let ok = extract_non_empty_code("```rust\npub fn hi() {}\n```", false).unwrap();
        assert_eq!(ok.trim(), "pub fn hi() {}");
    }
}
