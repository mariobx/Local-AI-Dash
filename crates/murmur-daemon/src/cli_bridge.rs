#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};
use std::process::Stdio;

use murmur_core::{SubscriptionBridgeKind, SubscriptionBridgeStatus, SwarmTokenKind};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::Command;
use tokio::time::{timeout, Duration};

fn home_dir() -> Option<PathBuf> {
    std::env::var_os("HOME").map(PathBuf::from)
}

/// Searches PATH (plus common global binary directories) for an executable named `binary`.
pub fn find_in_path(binary: &str) -> Option<PathBuf> {
    let mut search_dirs: Vec<PathBuf> = std::env::var_os("PATH")
        .map(|p| std::env::split_paths(&p).collect())
        .unwrap_or_default();

    // Add common global binary directories
    if let Some(home) = home_dir() {
        search_dirs.push(home.join(".local").join("bin"));
        search_dirs.push(home.join(".npm-global").join("bin"));
    }
    search_dirs.push(PathBuf::from("/usr/local/bin"));

    for dir in &search_dirs {
        let candidate = dir.join(binary);
        if candidate.is_file() {
            // On Unix, check executable bit; on Windows, existence is sufficient
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                if let Ok(metadata) = candidate.metadata()
                    && metadata.permissions().mode() & 0o111 != 0
                {
                    return Some(candidate);
                }
            }
            #[cfg(not(unix))]
            {
                return Some(candidate);
            }
        }
    }
    None
}

fn read_claude_configured_model(home: &Path) -> Option<String> {
    let settings = home.join(".claude").join("settings.json");
    let text = std::fs::read_to_string(settings).ok()?;
    let val: serde_json::Value = serde_json::from_str(&text).ok()?;
    val.get("model")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
}

fn read_codex_configured_model(home: &Path) -> Option<String> {
    let cfg = home.join(".codex").join("config.toml");
    let text = std::fs::read_to_string(cfg).ok()?;
    for line in text.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("model") {
            let rest = rest.trim_start();
            if let Some(rhs) = rest.strip_prefix('=') {
                let val = rhs.trim().trim_matches('"').trim_matches('\'').trim();
                if !val.is_empty() {
                    return Some(val.to_string());
                }
            }
        }
    }
    None
}

/// Probes both subscription bridges and returns their status.
pub fn probe_subscription_bridges() -> Vec<SubscriptionBridgeStatus> {
    let mut results = Vec::new();
    let home = home_dir();

    // Claude CLI — use timeless official CLI aliases (`default`, `sonnet`, `opus`, `haiku`)
    // plus any explicit model from `~/.claude/settings.json` so versions never go stale.
    let claude_path = find_in_path("claude");
    let claude_installed = claude_path.is_some();
    let claude_logged_in = home.as_ref().is_some_and(|h| {
        let creds_path = h.join(".claude").join(".credentials.json");
        let legacy_path = h.join(".claude.json");
        (creds_path.exists() && creds_path.metadata().map(|m| m.len() > 0).unwrap_or(false))
            || (legacy_path.exists()
                && legacy_path.metadata().map(|m| m.len() > 0).unwrap_or(false))
    });
    let mut claude_models: Vec<String> = Vec::new();
    if let Some(m) = home.as_deref().and_then(read_claude_configured_model) {
        claude_models.push(m);
    }
    for alias in ["default", "sonnet", "opus", "haiku"] {
        if !claude_models.iter().any(|m| m.eq_ignore_ascii_case(alias)) {
            claude_models.push(alias.to_string());
        }
    }
    results.push(SubscriptionBridgeStatus {
        kind: SubscriptionBridgeKind::ClaudeCli,
        display_name: SubscriptionBridgeKind::ClaudeCli.display_name().to_string(),
        node_name: SubscriptionBridgeKind::ClaudeCli.node_name().to_string(),
        binary_path: claude_path.map(|p| p.display().to_string()),
        installed: claude_installed,
        logged_in: claude_logged_in,
        account_hint: claude_logged_in.then(|| "Claude Pro/Max CLI".to_string()),
        install_url: SubscriptionBridgeKind::ClaudeCli.install_url().to_string(),
        login_command: "claude auth login".to_string(),
        default_models: claude_models,
    });

    // Codex CLI — read live `~/.codex/config.toml` model if configured, otherwise `default`
    // (lets Codex CLI pick its latest account default instead of hardcoded stale versions).
    let codex_path = find_in_path("codex");
    let codex_installed = codex_path.is_some();
    let codex_logged_in = home.as_ref().is_some_and(|h| {
        let auth_path = h.join(".codex").join("auth.json");
        auth_path.exists() && auth_path.metadata().map(|m| m.len() > 0).unwrap_or(false)
    });
    let mut codex_models: Vec<String> = Vec::new();
    if let Some(m) = home.as_deref().and_then(read_codex_configured_model) {
        codex_models.push(m);
    }
    if !codex_models.iter().any(|m| m.eq_ignore_ascii_case("default")) {
        codex_models.push("default".to_string());
    }
    results.push(SubscriptionBridgeStatus {
        kind: SubscriptionBridgeKind::CodexCli,
        display_name: SubscriptionBridgeKind::CodexCli.display_name().to_string(),
        node_name: SubscriptionBridgeKind::CodexCli.node_name().to_string(),
        binary_path: codex_path.map(|p| p.display().to_string()),
        installed: codex_installed,
        logged_in: codex_logged_in,
        account_hint: codex_logged_in.then(|| "ChatGPT Plus/Pro CLI".to_string()),
        install_url: SubscriptionBridgeKind::CodexCli.install_url().to_string(),
        login_command: "codex login".to_string(),
        default_models: codex_models,
    });

    results
}

/// Events emitted during CLI stream parsing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CliStreamEvent {
    Thinking(String),
    Output(String),
    ToolCall(String),
    Usage {
        prompt_tokens: u64,
        completion_tokens: u64,
    },
    Error(String),
}

/// Parses NDJSON output from `claude -p --output-format stream-json --verbose`.
pub fn parse_claude_stream_json_line(line: &str) -> Vec<CliStreamEvent> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }

    let value: serde_json::Value = match serde_json::from_str(trimmed) {
        Ok(v) => v,
        Err(_) => return Vec::new(),
    };

    let mut events = Vec::new();

    // Handle type-based dispatch
    match value.get("type").and_then(|t| t.as_str()) {
        Some("assistant") => {
            if let Some(blocks) = value
                .get("message")
                .and_then(|m| m.get("content"))
                .and_then(|c| c.as_array())
            {
                for block in blocks {
                    match block.get("type").and_then(|t| t.as_str()) {
                        Some("thinking") => {
                            if let Some(text) = block.get("thinking").and_then(|t| t.as_str()) {
                                events.push(CliStreamEvent::Thinking(text.to_string()));
                            }
                        }
                        Some("text") => {
                            if let Some(text) = block.get("text").and_then(|t| t.as_str()) {
                                events.push(CliStreamEvent::Output(text.to_string()));
                            }
                        }
                        Some("tool_use") => {
                            let name = block
                                .get("name")
                                .and_then(|n| n.as_str())
                                .unwrap_or("unknown");
                            let input = block
                                .get("input")
                                .map(|i| {
                                    i.as_str()
                                        .map(str::to_string)
                                        .unwrap_or_else(|| i.to_string())
                                })
                                .unwrap_or_default();
                            events.push(CliStreamEvent::ToolCall(format!("{}({})", name, input)));
                        }
                        _ => {}
                    }
                }
            }
        }
        Some("content_block_delta") => {
            if let Some(delta) = value.get("delta") {
                match delta.get("type").and_then(|t| t.as_str()) {
                    Some("text_delta") => {
                        if let Some(text) = delta.get("text").and_then(|t| t.as_str()) {
                            events.push(CliStreamEvent::Output(text.to_string()));
                        }
                    }
                    Some("thinking_delta") => {
                        if let Some(thinking) = delta.get("thinking").and_then(|t| t.as_str()) {
                            events.push(CliStreamEvent::Thinking(thinking.to_string()));
                        }
                    }
                    _ => {}
                }
            }
        }
        Some("result") => {
            // Check for error
            if value.get("is_error").and_then(|e| e.as_bool()).unwrap_or(false) {
                let error_msg = value
                    .get("error")
                    .and_then(|e| e.as_str())
                    .unwrap_or("Unknown error")
                    .to_string();
                events.push(CliStreamEvent::Error(error_msg));
            }

            // Extract usage
            if let Some(usage) = value.get("usage") {
                let prompt_tokens = usage
                    .get("input_tokens")
                    .and_then(|t| t.as_u64())
                    .unwrap_or(0);
                let completion_tokens = usage
                    .get("output_tokens")
                    .and_then(|t| t.as_u64())
                    .unwrap_or(0);
                events.push(CliStreamEvent::Usage {
                    prompt_tokens,
                    completion_tokens,
                });
            }

            // If there's a result string, emit as output
            if let Some(result_str) = value.get("result").and_then(|r| r.as_str())
                && !result_str.is_empty()
            {
                events.push(CliStreamEvent::Output(result_str.to_string()));
            }
        }
        _ => {}
    }

    events
}

/// Parses JSONL output from `codex exec --json`.
pub fn parse_codex_jsonl_line(line: &str) -> Vec<CliStreamEvent> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }

    let value: serde_json::Value = match serde_json::from_str(trimmed) {
        Ok(v) => v,
        Err(_) => return Vec::new(),
    };

    let mut events = Vec::new();

    match value.get("type").and_then(|t| t.as_str()) {
        Some("item.completed") | Some("item.updated") => {
            if let Some(item) = value.get("item") {
                match item.get("type").and_then(|t| t.as_str()) {
                    Some("reasoning") => {
                        if let Some(text) = item.get("text").and_then(|t| t.as_str()) {
                            events.push(CliStreamEvent::Thinking(text.to_string()));
                        }
                    }
                    Some("agent_message") => {
                        if let Some(text) = item.get("text").and_then(|t| t.as_str()) {
                            events.push(CliStreamEvent::Output(text.to_string()));
                        }
                    }
                    Some("command_execution") => {
                        if let Some(command) = item.get("command").and_then(|c| c.as_str()) {
                            events.push(CliStreamEvent::ToolCall(format!("bash({})", command)));
                        }
                    }
                    Some("mcp_tool_call") => {
                        let tool = item
                            .get("tool")
                            .and_then(|t| t.as_str())
                            .unwrap_or("unknown");
                        let args = item
                            .get("args")
                            .map(|a| a.to_string())
                            .unwrap_or_default();
                        events.push(CliStreamEvent::ToolCall(format!("{}({})", tool, args)));
                    }
                    _ => {}
                }
            }
        }
        Some("turn.completed") => {
            if let Some(usage) = value.get("usage") {
                let prompt_tokens = usage
                    .get("input_tokens")
                    .and_then(|t| t.as_u64())
                    .unwrap_or(0);
                let completion_tokens = usage
                    .get("output_tokens")
                    .and_then(|t| t.as_u64())
                    .unwrap_or(0);
                events.push(CliStreamEvent::Usage {
                    prompt_tokens,
                    completion_tokens,
                });
            }
        }
        Some("error") | Some("turn.failed") => {
            let error_msg = value
                .get("error")
                .and_then(|e| e.as_str())
                .or_else(|| value.get("message").and_then(|m| m.as_str()))
                .unwrap_or("Unknown error")
                .to_string();
            events.push(CliStreamEvent::Error(error_msg));
        }
        _ => {}
    }

    events
}

/// Result from a CLI bridge prompt execution.
#[derive(Debug, Clone)]
pub struct CliBridgeResult {
    pub ok: bool,
    pub content: String,
    pub reasoning: String,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub error: Option<String>,
}

/// Runs a prompt through a subscription CLI bridge.
pub async fn run_cli_bridge_prompt<F>(
    kind: SubscriptionBridgeKind,
    model: Option<&str>,
    system: Option<&str>,
    prompt: &str,
    workspace: Option<&Path>,
    timeout_secs: u64,
    mut on_event: F,
) -> Result<CliBridgeResult, String>
where
    F: FnMut(SwarmTokenKind, &str),
{
    // Build the full prompt with system if provided
    let full_prompt = match system {
        Some(sys) => format!("{}\n\n{}", sys, prompt),
        None => prompt.to_string(),
    };

    let explicit_model = model
        .map(str::trim)
        .filter(|m| !m.is_empty() && !m.eq_ignore_ascii_case("default"));
    // Build command based on kind
    let (mut cmd, binary_name) = match kind {
        SubscriptionBridgeKind::ClaudeCli => {
            let mut c = Command::new("claude");
            c.arg("-p")
                .arg(&full_prompt)
                .arg("--output-format")
                .arg("stream-json")
                .arg("--verbose")
                .arg("--permission-mode")
                .arg("default");
            if let Some(m) = explicit_model {
                c.arg("--model").arg(m);
            }
            (c, "claude")
        }
        SubscriptionBridgeKind::CodexCli => {
            let mut c = Command::new("codex");
            c.arg("exec").arg("--json");
            if let Some(m) = explicit_model {
                c.arg("--model").arg(m);
            }
            c.arg(&full_prompt);
            (c, "codex")
        }
    };

    // Configure process
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    if let Some(ws) = workspace {
        cmd.current_dir(ws);
    }

    // Spawn the process
    let mut child = cmd.spawn().map_err(|e| format!("Failed to spawn {}: {}", binary_name, e))?;

    let stdout = child.stdout.take().ok_or("Failed to capture stdout")?;
    let stderr = child.stderr.take().ok_or("Failed to capture stderr")?;

    let mut reader = BufReader::new(stdout).lines();
    let mut stderr_reader = BufReader::new(stderr).lines();

    let mut result = CliBridgeResult {
        ok: false,
        content: String::new(),
        reasoning: String::new(),
        prompt_tokens: 0,
        completion_tokens: 0,
        error: None,
    };

    // Read stdout lines with timeout
    let timeout_dur = Duration::from_secs(timeout_secs);

    loop {
        let line_future = reader.next_line();
        match timeout(timeout_dur, line_future).await {
            Ok(Ok(Some(line))) => {
                let events = match kind {
                    SubscriptionBridgeKind::ClaudeCli => {
                        parse_claude_stream_json_line(&line)
                    }
                    SubscriptionBridgeKind::CodexCli => {
                        parse_codex_jsonl_line(&line)
                    }
                };

                for event in events {
                    match event {
                        CliStreamEvent::Thinking(text) => {
                            result.reasoning.push_str(&text);
                            on_event(SwarmTokenKind::Thinking, &text);
                        }
                        CliStreamEvent::Output(text) => {
                            result.content.push_str(&text);
                            on_event(SwarmTokenKind::Output, &text);
                        }
                        CliStreamEvent::ToolCall(text) => {
                            on_event(SwarmTokenKind::ToolCall, &text);
                        }
                        CliStreamEvent::Usage {
                            prompt_tokens,
                            completion_tokens,
                        } => {
                            result.prompt_tokens = prompt_tokens;
                            result.completion_tokens = completion_tokens;
                        }
                        CliStreamEvent::Error(err) => {
                            result.error = Some(err);
                        }
                    }
                }
            }
            Ok(Ok(None)) => break, // EOF
            Ok(Err(e)) => {
                return Err(format!("Error reading stdout from {}: {}", binary_name, e));
            }
            Err(_) => {
                // Timeout - kill the process
                let _ = child.kill().await;
                return Err(format!("{} timed out after {} seconds", binary_name, timeout_secs));
            }
        }
    }

    // Wait for the process to finish
    let status = child.wait().await.map_err(|e| format!("Failed to wait on {}: {}", binary_name, e))?;

    // Collect stderr
    let mut stderr_output = String::new();
    while let Ok(Some(line)) = stderr_reader.next_line().await {
        stderr_output.push_str(&line);
        stderr_output.push('\n');
    }

    if status.success() {
        result.ok = true;
        Ok(result)
    } else {
        let err_msg = result.error.unwrap_or_else(|| {
            if stderr_output.is_empty() {
                format!("{} exited with non-zero status", binary_name)
            } else {
                stderr_output.trim().to_string()
            }
        });
        result.error = Some(err_msg.clone());
        result.ok = false;
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_claude_stream_json_line_thinking() {
        let line = r#"{"type":"assistant","message":{"content":[{"type":"thinking","thinking":"Let me think about this..."}]}}"#;
        let events = parse_claude_stream_json_line(line);
        assert_eq!(events.len(), 1);
        assert_eq!(
            events[0],
            CliStreamEvent::Thinking("Let me think about this...".to_string())
        );
    }

    #[test]
    fn test_parse_claude_stream_json_line_text() {
        let line = r#"{"type":"assistant","message":{"content":[{"type":"text","text":"Hello world"}]}}"#;
        let events = parse_claude_stream_json_line(line);
        assert_eq!(events.len(), 1);
        assert_eq!(events[0], CliStreamEvent::Output("Hello world".to_string()));
    }

    #[test]
    fn test_parse_claude_stream_json_line_tool_use() {
        let line = r#"{"type":"assistant","message":{"content":[{"type":"tool_use","name":"bash","input":"ls -la"}]}}"#;
        let events = parse_claude_stream_json_line(line);
        assert_eq!(events.len(), 1);
        assert_eq!(
            events[0],
            CliStreamEvent::ToolCall("bash(ls -la)".to_string())
        );
    }

    #[test]
    fn test_parse_claude_stream_json_line_result_usage() {
        let line = r#"{"type":"result","usage":{"input_tokens":10,"output_tokens":20}}"#;
        let events = parse_claude_stream_json_line(line);
        assert_eq!(events.len(), 1);
        assert_eq!(
            events[0],
            CliStreamEvent::Usage {
                prompt_tokens: 10,
                completion_tokens: 20
            }
        );
    }

    #[test]
    fn test_parse_claude_stream_json_line_error() {
        let line = r#"{"type":"result","is_error":true,"error":"Something went wrong"}"#;
        let events = parse_claude_stream_json_line(line);
        assert_eq!(events.len(), 1);
        assert_eq!(
            events[0],
            CliStreamEvent::Error("Something went wrong".to_string())
        );
    }

    #[test]
    fn test_parse_claude_stream_json_line_invalid() {
        let events = parse_claude_stream_json_line("not json");
        assert!(events.is_empty());
    }

    #[test]
    fn test_parse_codex_jsonl_line_reasoning() {
        let line = r#"{"type":"item.completed","item":{"type":"reasoning","text":"Thinking step by step"}}"#;
        let events = parse_codex_jsonl_line(line);
        assert_eq!(events.len(), 1);
        assert_eq!(
            events[0],
            CliStreamEvent::Thinking("Thinking step by step".to_string())
        );
    }

    #[test]
    fn test_parse_codex_jsonl_line_agent_message() {
        let line = r#"{"type":"item.completed","item":{"type":"agent_message","text":"Hello from agent"}}"#;
        let events = parse_codex_jsonl_line(line);
        assert_eq!(events.len(), 1);
        assert_eq!(
            events[0],
            CliStreamEvent::Output("Hello from agent".to_string())
        );
    }

    #[test]
    fn test_parse_codex_jsonl_line_command_execution() {
        let line = r#"{"type":"item.completed","item":{"type":"command_execution","command":"ls -la"}}"#;
        let events = parse_codex_jsonl_line(line);
        assert_eq!(events.len(), 1);
        assert_eq!(
            events[0],
            CliStreamEvent::ToolCall("bash(ls -la)".to_string())
        );
    }

    #[test]
    fn test_parse_codex_jsonl_line_turn_completed_usage() {
        let line = r#"{"type":"turn.completed","usage":{"input_tokens":5,"output_tokens":15}}"#;
        let events = parse_codex_jsonl_line(line);
        assert_eq!(events.len(), 1);
        assert_eq!(
            events[0],
            CliStreamEvent::Usage {
                prompt_tokens: 5,
                completion_tokens: 15
            }
        );
    }

    #[test]
    fn test_parse_codex_jsonl_line_turn_failed() {
        let line = r#"{"type":"turn.failed","error":"Execution failed"}"#;
        let events = parse_codex_jsonl_line(line);
        assert_eq!(events.len(), 1);
        assert_eq!(
            events[0],
            CliStreamEvent::Error("Execution failed".to_string())
        );
    }

    #[test]
    fn test_parse_codex_jsonl_line_invalid() {
        let events = parse_codex_jsonl_line("not json");
        assert!(events.is_empty());
    }

    #[test]
    fn test_probe_subscription_bridges_does_not_panic() {
        let results = probe_subscription_bridges();
        assert_eq!(results.len(), 2);
        assert!(results.iter().any(|r| r.kind == SubscriptionBridgeKind::ClaudeCli));
        assert!(results.iter().any(|r| r.kind == SubscriptionBridgeKind::CodexCli));
    }
}
