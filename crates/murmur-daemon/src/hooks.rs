#![forbid(unsafe_code)]

use std::sync::Arc;

use axum::Json;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::IntoResponse;
use murmur_core::{
    BackendKind, SwarmEvent, SwarmTokenKind, compose_orchestrator_id, truncate_utf8,
    workspace_basename,
};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::state::{DaemonState, now_epoch_ms};

/// `POST /api/v1/hooks/antigravity`
///
/// Receives Antigravity lifecycle hook payloads (`SessionStart`, `PreInvocation`,
/// `PreToolUse`, `PostToolUse`, `PostInvocation`, `Stop`) and maps them into live
/// Swarm Core status updates, tool sparks, and branded subagent petals.
///
/// Always returns `200 OK` with `{}` so hooks remain strictly fail-open.
pub async fn antigravity_hook(
    State(state): State<Arc<DaemonState>>,
    Json(payload): Json<Value>,
) -> impl IntoResponse {
    let now_ms = now_epoch_ms();
    for ev in normalize_antigravity_hook(&payload, now_ms) {
        state.record_swarm_event(ev);
    }
    (StatusCode::OK, Json(json!({})))
}

/// `POST /api/v1/hooks/claude-code`
///
/// Receives Claude Code lifecycle hooks (`SessionStart`, `SubagentStart`, `SubagentStop`,
/// `PreToolUse`, `PostToolUse`, `Stop`) and maps them into live Swarm Core pulses,
/// tool sparks, and branded Claude subagent petals.
pub async fn claude_code_hook(
    State(state): State<Arc<DaemonState>>,
    Json(payload): Json<Value>,
) -> impl IntoResponse {
    let now_ms = now_epoch_ms();
    for ev in normalize_claude_code_hook(&payload, now_ms) {
        state.record_swarm_event(ev);
    }
    (StatusCode::OK, Json(json!({})))
}

#[derive(Debug, Clone, Deserialize)]
pub struct GenericHookPayload {
    pub orchestrator: String,
    pub event: String,
    #[serde(default)]
    pub session_id: Option<String>,
    #[serde(default)]
    pub workspace: Option<String>,
    #[serde(default)]
    pub cwd: Option<String>,
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub parent_id: Option<String>,
    #[serde(default)]
    pub agent_name: Option<String>,
    #[serde(default)]
    pub node: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub goal: Option<String>,
    #[serde(default)]
    pub status: Option<String>,
    #[serde(default)]
    pub task: Option<String>,
    #[serde(default)]
    pub detail: Option<String>,
    #[serde(default)]
    pub text: Option<String>,
    #[serde(default)]
    pub ok: Option<bool>,
    #[serde(default)]
    pub error: Option<String>,
    #[serde(default)]
    pub decode_tps: Option<f64>,
}

/// `POST /api/v1/hooks/generic`
///
/// Universal webhook for Codex, Cursor, Gemini CLI, Kimi CLI, OpenClaw, or custom scripts.
pub async fn generic_hook(
    State(state): State<Arc<DaemonState>>,
    Json(payload): Json<GenericHookPayload>,
) -> impl IntoResponse {
    let now_ms = now_epoch_ms();
    let events = normalize_generic_hook(&payload, now_ms);
    let emitted = events.len();
    for ev in events {
        state.record_swarm_event(ev);
    }
    (
        StatusCode::OK,
        Json(json!({ "ok": true, "emitted": emitted })),
    )
}

fn non_empty_str(v: Option<&Value>) -> Option<String> {
    v.and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

fn looks_like_verify_cmd(cmd: &str) -> bool {
    let l = cmd.to_ascii_lowercase();
    l.contains("cargo test")
        || l.contains("cargo clippy")
        || l.contains("pytest")
        || l.contains("ruff")
        || l.contains("vitest")
        || l.contains("jest")
        || l.contains("npm test")
        || l.contains("go test")
}

fn extract_workspace_from_payload(payload: &Value) -> Option<String> {
    if let Some(arr) = payload.get("workspacePaths").and_then(Value::as_array) {
        for item in arr {
            if let Some(s) = item.as_str()
                && let Some(ws) = workspace_basename(s)
            {
                return Some(ws);
            }
        }
    }
    for key in ["workspace", "project", "cwd", "workingDirectory"] {
        if let Some(s) = non_empty_str(payload.get(key))
            && let Some(ws) = workspace_basename(&s)
        {
            return Some(ws);
        }
    }
    None
}

pub fn normalize_antigravity_hook(payload: &Value, now_ms: i64) -> Vec<SwarmEvent> {
    let hook_event = payload
        .get("hookEventName")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    let session_id = non_empty_str(payload.get("conversationId"));
    let workspace = extract_workspace_from_payload(payload);
    let orchestrator = compose_orchestrator_id("Antigravity", workspace.as_deref(), None);
    let goal = non_empty_str(payload.get("lastUserInput")).map(|s| truncate_utf8(&s, 180));
    let model_name = non_empty_str(payload.get("modelName"));

    let mut out = Vec::new();
    match hook_event {
        "SessionStart" => {
            out.push(SwarmEvent::OrchestratorPulse {
                ts_ms: now_ms,
                orchestrator,
                goal,
                status: "idle".to_string(),
                active_task: None,
                detail: Some("Session started".to_string()),
                session_id,
            });
        }
        "PreInvocation" => {
            out.push(SwarmEvent::OrchestratorPulse {
                ts_ms: now_ms,
                orchestrator,
                goal,
                status: "planning".to_string(),
                active_task: Some("Reasoning next step".to_string()),
                detail: model_name,
                session_id,
            });
        }
        "PostInvocation" => {
            out.push(SwarmEvent::OrchestratorPulse {
                ts_ms: now_ms,
                orchestrator,
                goal,
                status: "active".to_string(),
                active_task: None,
                detail: None,
                session_id,
            });
        }
        "PreToolUse" => {
            let tool_call = payload.get("toolCall");
            let tool_name =
                non_empty_str(tool_call.and_then(|t| t.get("name"))).unwrap_or_default();
            let tool_id = non_empty_str(tool_call.and_then(|t| t.get("id")));
            let args = tool_call.and_then(|t| t.get("args"));

            let is_subagent = tool_name == "invoke_subagent"
                || (tool_name == "swarm"
                    && non_empty_str(args.and_then(|a| a.get("action"))).as_deref() == Some("add"));

            if is_subagent {
                let role = non_empty_str(args.and_then(|a| a.get("Role")))
                    .or_else(|| non_empty_str(args.and_then(|a| a.get("name"))))
                    .unwrap_or_else(|| "subagent".to_string());
                let prompt = non_empty_str(args.and_then(|a| a.get("Prompt")))
                    .or_else(|| non_empty_str(args.and_then(|a| a.get("brief"))))
                    .unwrap_or_default();
                let raw_model = non_empty_str(args.and_then(|a| a.get("Model")))
                    .or_else(|| non_empty_str(args.and_then(|a| a.get("model"))))
                    .or(model_name);
                let model = match raw_model.as_deref() {
                    None | Some("inherit") | Some("auto") | Some("") => {
                        "Antigravity Subagent".to_string()
                    }
                    Some(m) => m.to_string(),
                };
                let req_suffix = tool_id
                    .clone()
                    .unwrap_or_else(|| format!("{now_ms}"));
                let request_id = format!("agy-sub-{req_suffix}");

                out.push(SwarmEvent::OrchestratorPulse {
                    ts_ms: now_ms,
                    orchestrator: orchestrator.clone(),
                    goal,
                    status: "active".to_string(),
                    active_task: Some(format!("Spawned {role}")),
                    detail: (!prompt.is_empty()).then(|| truncate_utf8(&prompt, 160)),
                    session_id: session_id.clone(),
                });
                out.push(SwarmEvent::Dispatch {
                    ts_ms: now_ms,
                    request_id,
                    correlation_id: None,
                    parent_request_id: None,
                    orchestrator,
                    agent_name: Some(role),
                    node: "antigravity".to_string(),
                    backend: BackendKind::Remote,
                    model: model.clone(),
                    asked_model: model,
                    task_type: Some("subagent".to_string()),
                    route_reason: Some("Antigravity subagent".to_string()),
                    attempt: Some(1),
                    prompt_preview: truncate_utf8(&prompt, 1024),
                    system_preview: None,
                    stream: true,
                    trace_id: session_id,
                    span_id: tool_id,
                });
            } else if !tool_name.is_empty() {
                let detail = non_empty_str(args.and_then(|a| a.get("toolSummary")))
                    .or_else(|| non_empty_str(args.and_then(|a| a.get("Path"))))
                    .or_else(|| non_empty_str(args.and_then(|a| a.get("CommandLine"))))
                    .or_else(|| non_empty_str(args.and_then(|a| a.get("query"))))
                    .map(|s| truncate_utf8(&s, 140));
                let cmd_line = non_empty_str(args.and_then(|a| a.get("CommandLine")))
                    .unwrap_or_default();
                let status = if tool_name == "run_command" && looks_like_verify_cmd(&cmd_line) {
                    "verifying"
                } else {
                    "active"
                };
                out.push(SwarmEvent::OrchestratorPulse {
                    ts_ms: now_ms,
                    orchestrator,
                    goal,
                    status: status.to_string(),
                    active_task: Some(tool_name),
                    detail,
                    session_id,
                });
            }
        }
        "PostToolUse" => {
            let tool_call = payload.get("toolCall");
            let tool_name =
                non_empty_str(tool_call.and_then(|t| t.get("name"))).unwrap_or_default();
            let tool_id = non_empty_str(tool_call.and_then(|t| t.get("id")));
            let args = tool_call.and_then(|t| t.get("args"));
            let error = non_empty_str(payload.get("error"));

            if tool_name == "invoke_subagent"
                && let Some(tid) = tool_id
            {
                let ok = error.is_none();
                out.push(SwarmEvent::Complete {
                    ts_ms: now_ms,
                    request_id: format!("agy-sub-{tid}"),
                    correlation_id: None,
                    node: "antigravity".to_string(),
                    model: "Antigravity Subagent".to_string(),
                    ok,
                    status_code: if ok { 200 } else { 500 },
                    latency_ms: 0.0,
                    ttft_ms: None,
                    decode_tps: 0.0,
                    prompt_tokens: 0,
                    completion_tokens: 0,
                    reasoning_tokens: 0,
                    error: error.map(|e| truncate_utf8(&e, 512)),
                    trace_id: session_id,
                });
            } else if tool_name == "run_command" {
                let cmd_line = non_empty_str(args.and_then(|a| a.get("CommandLine")))
                    .unwrap_or_default();
                if looks_like_verify_cmd(&cmd_line) {
                    let ok = error.is_none();
                    let label = if ok { "verify pass" } else { "verify fail" };
                    out.push(SwarmEvent::OrchestratorPulse {
                        ts_ms: now_ms,
                        orchestrator,
                        goal,
                        status: if ok { "verifying" } else { "error" }.to_string(),
                        active_task: Some(label.to_string()),
                        detail: Some(truncate_utf8(&cmd_line, 140)),
                        session_id,
                    });
                } else if let Some(err) = error {
                    out.push(SwarmEvent::OrchestratorPulse {
                        ts_ms: now_ms,
                        orchestrator,
                        goal,
                        status: "error".to_string(),
                        active_task: Some("run_command".to_string()),
                        detail: Some(truncate_utf8(&err, 140)),
                        session_id,
                    });
                }
            }
        }
        "Stop" => {
            out.push(SwarmEvent::OrchestratorPulse {
                ts_ms: now_ms,
                orchestrator,
                goal: None,
                status: "idle".to_string(),
                active_task: None,
                detail: Some("Turn complete".to_string()),
                session_id,
            });
        }
        _ => {}
    }
    out
}

pub fn normalize_claude_code_hook(payload: &Value, now_ms: i64) -> Vec<SwarmEvent> {
    let hook_event = payload
        .get("hook_event_name")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    let session_id = non_empty_str(payload.get("session_id"));
    let workspace = extract_workspace_from_payload(payload);
    let orchestrator = compose_orchestrator_id("Claude Code", workspace.as_deref(), None);
    let tool_name = non_empty_str(payload.get("tool_name")).unwrap_or_default();
    let tool_use_id = non_empty_str(payload.get("tool_use_id"));
    let tool_input = payload.get("tool_input");
    let agent_id = non_empty_str(payload.get("agent_id"));
    let error = non_empty_str(payload.get("error"));

    let mut out = Vec::new();
    match hook_event {
        "SessionStart" => {
            out.push(SwarmEvent::OrchestratorPulse {
                ts_ms: now_ms,
                orchestrator,
                goal: None,
                status: "idle".to_string(),
                active_task: None,
                detail: Some("Session started".to_string()),
                session_id,
            });
        }
        "SubagentStart" => {
            let sub_id = agent_id
                .or(tool_use_id)
                .unwrap_or_else(|| format!("{now_ms}"));
            let agent_name = non_empty_str(payload.get("agent_type"))
                .or_else(|| non_empty_str(payload.get("subagent_type")))
                .or_else(|| non_empty_str(tool_input.and_then(|t| t.get("subagent_type"))))
                .or_else(|| non_empty_str(tool_input.and_then(|t| t.get("description"))))
                .unwrap_or_else(|| "claude-subagent".to_string());
            let prompt = non_empty_str(payload.get("prompt"))
                .or_else(|| non_empty_str(tool_input.and_then(|t| t.get("prompt"))))
                .unwrap_or_default();
            let model = non_empty_str(payload.get("model"))
                .or_else(|| non_empty_str(tool_input.and_then(|t| t.get("model"))))
                .unwrap_or_else(|| "Claude Subagent".to_string());

            out.push(SwarmEvent::OrchestratorPulse {
                ts_ms: now_ms,
                orchestrator: orchestrator.clone(),
                goal: None,
                status: "active".to_string(),
                active_task: Some(format!("Spawned {agent_name}")),
                detail: (!prompt.is_empty()).then(|| truncate_utf8(&prompt, 160)),
                session_id: session_id.clone(),
            });
            out.push(SwarmEvent::Dispatch {
                ts_ms: now_ms,
                request_id: format!("cc-sub-{sub_id}"),
                correlation_id: None,
                parent_request_id: None,
                orchestrator,
                agent_name: Some(agent_name),
                node: "anthropic".to_string(),
                backend: BackendKind::Remote,
                model: model.clone(),
                asked_model: model,
                task_type: Some("subagent".to_string()),
                route_reason: Some("Claude Code subagent".to_string()),
                attempt: Some(1),
                prompt_preview: truncate_utf8(&prompt, 1024),
                system_preview: None,
                stream: true,
                trace_id: session_id,
                span_id: Some(sub_id),
            });
        }
        "SubagentStop" => {
            let sub_id = agent_id
                .or(tool_use_id)
                .unwrap_or_else(|| format!("{now_ms}"));
            let ok = error.is_none();
            out.push(SwarmEvent::Complete {
                ts_ms: now_ms,
                request_id: format!("cc-sub-{sub_id}"),
                correlation_id: None,
                node: "anthropic".to_string(),
                model: "Claude Subagent".to_string(),
                ok,
                status_code: if ok { 200 } else { 500 },
                latency_ms: 0.0,
                ttft_ms: None,
                decode_tps: 0.0,
                prompt_tokens: 0,
                completion_tokens: 0,
                reasoning_tokens: 0,
                error: error.map(|e| truncate_utf8(&e, 512)),
                trace_id: session_id,
            });
        }
        "PreToolUse" if tool_name == "Task" || tool_name == "Agent" => {
            let mut synth = payload.clone();
            if let Some(obj) = synth.as_object_mut() {
                obj.insert("hook_event_name".to_string(), json!("SubagentStart"));
            }
            return normalize_claude_code_hook(&synth, now_ms);
        }
        "PostToolUse" if tool_name == "Task" || tool_name == "Agent" => {
            let mut synth = payload.clone();
            if let Some(obj) = synth.as_object_mut() {
                obj.insert("hook_event_name".to_string(), json!("SubagentStop"));
            }
            return normalize_claude_code_hook(&synth, now_ms);
        }
        "PreToolUse" if !tool_name.is_empty() => {
            let (mapped_task, detail) = match tool_name.as_str() {
                "Bash" => (
                    "run_command",
                    non_empty_str(tool_input.and_then(|t| t.get("command"))),
                ),
                "Edit" | "MultiEdit" => (
                    "edit_file",
                    non_empty_str(tool_input.and_then(|t| t.get("file_path"))),
                ),
                "Write" => (
                    "write_file",
                    non_empty_str(tool_input.and_then(|t| t.get("file_path"))),
                ),
                "Read" => (
                    "read_file",
                    non_empty_str(tool_input.and_then(|t| t.get("file_path"))),
                ),
                "Grep" => (
                    "grep_search",
                    non_empty_str(tool_input.and_then(|t| t.get("pattern"))),
                ),
                other => (
                    other,
                    non_empty_str(tool_input.and_then(|t| t.get("description"))),
                ),
            };
            let status = if mapped_task == "run_command"
                && detail.as_deref().is_some_and(looks_like_verify_cmd)
            {
                "verifying"
            } else {
                "active"
            };
            out.push(SwarmEvent::OrchestratorPulse {
                ts_ms: now_ms,
                orchestrator,
                goal: None,
                status: status.to_string(),
                active_task: Some(mapped_task.to_string()),
                detail: detail.map(|s| truncate_utf8(&s, 140)),
                session_id,
            });
        }
        "PostToolUse" => {
            let cmd = non_empty_str(tool_input.and_then(|t| t.get("command")));
            if tool_name == "Bash" && cmd.as_deref().is_some_and(looks_like_verify_cmd) {
                let ok = error.is_none();
                out.push(SwarmEvent::OrchestratorPulse {
                    ts_ms: now_ms,
                    orchestrator,
                    goal: None,
                    status: if ok { "verifying" } else { "error" }.to_string(),
                    active_task: Some(if ok { "verify pass" } else { "verify fail" }.to_string()),
                    detail: cmd.map(|s| truncate_utf8(&s, 140)),
                    session_id,
                });
            } else if let Some(err) = error {
                out.push(SwarmEvent::OrchestratorPulse {
                    ts_ms: now_ms,
                    orchestrator,
                    goal: None,
                    status: "error".to_string(),
                    active_task: (!tool_name.is_empty()).then_some(tool_name),
                    detail: Some(truncate_utf8(&err, 140)),
                    session_id,
                });
            }
        }
        "Stop" => {
            out.push(SwarmEvent::OrchestratorPulse {
                ts_ms: now_ms,
                orchestrator,
                goal: None,
                status: "idle".to_string(),
                active_task: None,
                detail: Some("Turn complete".to_string()),
                session_id,
            });
        }
        _ => {}
    }
    out
}

pub fn normalize_generic_hook(payload: &GenericHookPayload, now_ms: i64) -> Vec<SwarmEvent> {
    let ws = payload
        .workspace
        .as_deref()
        .or(payload.cwd.as_deref())
        .and_then(workspace_basename);
    let orchestrator = compose_orchestrator_id(&payload.orchestrator, ws.as_deref(), None);
    let clean = |o: &Option<String>| {
        o.as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
    };
    let session_id = clean(&payload.session_id);
    let id = clean(&payload.id);
    let parent_id = clean(&payload.parent_id);
    let agent_name = clean(&payload.agent_name);
    let node = clean(&payload.node).unwrap_or_else(|| "local".to_string());
    let model = clean(&payload.model).unwrap_or_else(|| orchestrator.clone());
    let goal = clean(&payload.goal).map(|s| truncate_utf8(&s, 180));
    let task = clean(&payload.task);
    let detail = clean(&payload.detail).map(|s| truncate_utf8(&s, 160));
    let text = clean(&payload.text);
    let error = clean(&payload.error);
    let decode_tps = payload.decode_tps.unwrap_or(0.0).max(0.0);

    match payload.event.trim().to_ascii_lowercase().as_str() {
        "session_start" => vec![SwarmEvent::OrchestratorPulse {
            ts_ms: now_ms,
            orchestrator,
            goal,
            status: "idle".to_string(),
            active_task: None,
            detail: detail.or_else(|| Some("Session started".to_string())),
            session_id,
        }],
        "pulse" | "tool_start" => vec![SwarmEvent::OrchestratorPulse {
            ts_ms: now_ms,
            orchestrator,
            goal,
            status: clean(&payload.status).unwrap_or_else(|| "active".to_string()),
            active_task: task,
            detail,
            session_id,
        }],
        "tool_end" => vec![SwarmEvent::OrchestratorPulse {
            ts_ms: now_ms,
            orchestrator,
            goal,
            status: if error.is_some() || payload.ok == Some(false) {
                "error".to_string()
            } else {
                clean(&payload.status).unwrap_or_else(|| "active".to_string())
            },
            active_task: task,
            detail: error.or(detail),
            session_id,
        }],
        "subagent_start" => {
            let request_id = id.clone().unwrap_or_else(|| format!("gen-sub-{now_ms}"));
            vec![
                SwarmEvent::OrchestratorPulse {
                    ts_ms: now_ms,
                    orchestrator: orchestrator.clone(),
                    goal,
                    status: "active".to_string(),
                    active_task: Some(format!(
                        "Spawned {}",
                        agent_name.as_deref().unwrap_or("subagent")
                    )),
                    detail,
                    session_id: session_id.clone(),
                },
                SwarmEvent::Dispatch {
                    ts_ms: now_ms,
                    request_id,
                    correlation_id: None,
                    parent_request_id: parent_id,
                    orchestrator,
                    agent_name,
                    node,
                    backend: BackendKind::Remote,
                    model: model.clone(),
                    asked_model: model,
                    task_type: task.or_else(|| Some("subagent".to_string())),
                    route_reason: Some("Agent lifecycle hook".to_string()),
                    attempt: Some(1),
                    prompt_preview: truncate_utf8(text.as_deref().unwrap_or(""), 1024),
                    system_preview: None,
                    stream: true,
                    trace_id: session_id,
                    span_id: id,
                },
            ]
        }
        "subagent_token" => {
            let request_id = id.unwrap_or_else(|| format!("gen-sub-{now_ms}"));
            vec![SwarmEvent::Token {
                ts_ms: now_ms,
                request_id,
                correlation_id: None,
                node,
                model,
                token_kind: SwarmTokenKind::Output,
                text: truncate_utf8(text.as_deref().unwrap_or(""), 4096),
                decode_tps,
            }]
        }
        "subagent_stop" => {
            let request_id = id.unwrap_or_else(|| format!("gen-sub-{now_ms}"));
            let ok = payload.ok.unwrap_or(error.is_none());
            vec![SwarmEvent::Complete {
                ts_ms: now_ms,
                request_id,
                correlation_id: None,
                node,
                model,
                ok,
                status_code: if ok { 200 } else { 500 },
                latency_ms: 0.0,
                ttft_ms: None,
                decode_tps,
                prompt_tokens: 0,
                completion_tokens: 0,
                reasoning_tokens: 0,
                error: error.map(|e| truncate_utf8(&e, 512)),
                trace_id: session_id,
            }]
        }
        "stop" => vec![SwarmEvent::OrchestratorPulse {
            ts_ms: now_ms,
            orchestrator,
            goal: None,
            status: "idle".to_string(),
            active_task: None,
            detail: Some("Turn complete".to_string()),
            session_id,
        }],
        _ => Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn antigravity_hook_maps_subagent_lifecycle_tools_and_stop() {
        let start = json!({
            "hookEventName": "PreToolUse",
            "conversationId": "conv-1",
            "lastUserInput": "Build Murmur",
            "modelName": "Gemini 3",
            "toolCall": {
                "id": "call-7",
                "name": "invoke_subagent",
                "args": {
                    "Role": "GUI Engineer",
                    "Prompt": "Build multi-core swarm layout",
                    "Model": "inherit"
                }
            }
        });
        let evs = normalize_antigravity_hook(&start, 1000);
        assert_eq!(evs.len(), 2);
        match &evs[1] {
            SwarmEvent::Dispatch {
                request_id,
                orchestrator,
                node,
                agent_name,
                model,
                ..
            } => {
                assert_eq!(request_id, "agy-sub-call-7");
                assert_eq!(orchestrator, "Antigravity");
                assert_eq!(node, "antigravity");
                assert_eq!(agent_name.as_deref(), Some("GUI Engineer"));
                assert_eq!(model, "Antigravity Subagent");
            }
            other => panic!("expected Dispatch, got {other:?}"),
        }

        let finish = json!({
            "hookEventName": "PostToolUse",
            "conversationId": "conv-1",
            "toolCall": { "id": "call-7", "name": "invoke_subagent", "args": {} }
        });
        let done = normalize_antigravity_hook(&finish, 2000);
        assert_eq!(done.len(), 1);
        assert!(matches!(
            &done[0],
            SwarmEvent::Complete { request_id, ok: true, .. } if request_id == "agy-sub-call-7"
        ));

        let verify = json!({
            "hookEventName": "PreToolUse",
            "toolCall": {
                "id": "call-8",
                "name": "run_command",
                "args": { "CommandLine": "cargo test --workspace" }
            }
        });
        let ver = normalize_antigravity_hook(&verify, 3000);
        assert!(matches!(
            &ver[0],
            SwarmEvent::OrchestratorPulse { status, .. } if status == "verifying"
        ));

        let stop = json!({ "hookEventName": "Stop", "conversationId": "conv-1" });
        let stopped = normalize_antigravity_hook(&stop, 4000);
        assert!(matches!(
            &stopped[0],
            SwarmEvent::OrchestratorPulse { status, .. } if status == "idle"
        ));
    }

    #[test]
    fn claude_code_hook_maps_subagent_start_stop_and_task_tool() {
        let task = json!({
            "hook_event_name": "PreToolUse",
            "session_id": "cc-1",
            "tool_name": "Task",
            "tool_use_id": "tu-99",
            "tool_input": {
                "subagent_type": "Explore",
                "prompt": "Find MCP routes",
                "model": "claude-sonnet-4"
            }
        });
        let evs = normalize_claude_code_hook(&task, 100);
        assert_eq!(evs.len(), 2);
        assert!(matches!(
            &evs[1],
            SwarmEvent::Dispatch {
                request_id,
                orchestrator,
                node,
                model,
                ..
            } if request_id == "cc-sub-tu-99"
                && orchestrator == "Claude Code"
                && node == "anthropic"
                && model == "claude-sonnet-4"
        ));

        let stop = json!({
            "hook_event_name": "SubagentStop",
            "session_id": "cc-1",
            "agent_id": "tu-99"
        });
        let fin = normalize_claude_code_hook(&stop, 200);
        assert!(matches!(
            &fin[0],
            SwarmEvent::Complete { request_id, ok: true, .. } if request_id == "cc-sub-tu-99"
        ));
    }

    #[test]
    fn generic_hook_supports_custom_orchestrator_chained_parent_and_tokens() {
        let start = GenericHookPayload {
            orchestrator: "Kimi".to_string(),
            event: "subagent_start".to_string(),
            session_id: Some("k-1".to_string()),
            workspace: None,
            cwd: None,
            id: Some("kimi-sub-1".to_string()),
            parent_id: Some("agy-req-1".to_string()),
            agent_name: Some("code-reviewer".to_string()),
            node: Some("kimi".to_string()),
            model: Some("kimi-k2.5".to_string()),
            goal: Some("Audit PR".to_string()),
            status: None,
            task: Some("review".to_string()),
            detail: None,
            text: Some("Check auth flows".to_string()),
            ok: None,
            error: None,
            decode_tps: None,
        };
        let evs = normalize_generic_hook(&start, 500);
        assert_eq!(evs.len(), 2);
        assert!(matches!(
            &evs[1],
            SwarmEvent::Dispatch {
                request_id,
                parent_request_id: Some(parent),
                orchestrator,
                ..
            } if request_id == "kimi-sub-1" && parent == "agy-req-1" && orchestrator == "Kimi"
        ));

        let tok = GenericHookPayload {
            event: "subagent_token".to_string(),
            text: Some("All checks look solid.".to_string()),
            decode_tps: Some(88.5),
            ..start.clone()
        };
        let toks = normalize_generic_hook(&tok, 600);
        assert!(matches!(
            &toks[0],
            SwarmEvent::Token { request_id, decode_tps, .. }
                if request_id == "kimi-sub-1" && *decode_tps > 88.0
        ));
    }
}
