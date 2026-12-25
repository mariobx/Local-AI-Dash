#![forbid(unsafe_code)]

use murmur_core::{
    HarnessConnectRequest, HarnessConnectResponse, HarnessKind, HarnessStatus,
};
use serde_json::{Map, Value, json};
use std::path::{Path, PathBuf};

const MCP_URL: &str = "http://127.0.0.1:PORT/mcp";
const ANTIGRAVITY_HOOK: &str = "/api/v1/hooks/antigravity";
const CLAUDE_CODE_HOOK: &str = "/api/v1/hooks/claude-code";
const KIMI_HOOK: &str = "/api/v1/hooks/kimi";
const CODEX_HOOK: &str = "/api/v1/hooks/codex";
const CURSOR_HOOK: &str = "/api/v1/hooks/cursor";
const HERMES_HOOK: &str = "/api/v1/hooks/hermes";

const KIMI_HOOK_BEGIN: &str = "# BEGIN MURMUR HOOKS";
const KIMI_HOOK_END: &str = "# END MURMUR HOOKS";

fn mcp_url(port: u16) -> String {
    MCP_URL.replace("PORT", &port.to_string())
}

fn read_json(path: &Path) -> Option<Value> {
    let text = std::fs::read_to_string(path).ok()?;
    serde_json::from_str::<Value>(&text).ok()
}

fn write_atomic(path: &Path, contents: &str) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, contents)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

fn write_json_atomic(path: &Path, value: &Value) -> std::io::Result<()> {
    let contents = serde_json::to_string_pretty(value).map_err(std::io::Error::other)?;
    write_atomic(path, &contents)
}

fn curl_hook_command(url: &str, max_time: &str) -> String {
    format!(
        "sh -c 'out=$(curl -sS --max-time {max_time} -X POST {url} -H \"Content-Type: application/json\" --data-binary @- 2>/dev/null) && [ -n \"$out\" ] && printf \"%s\" \"$out\" || printf \"{{}}\"'"
    )
}

fn grouped_hook_entry(url: &str, timeout: u64) -> Value {
    let cmd = curl_hook_command(url, &timeout.to_string());
    json!([{
        "matcher": "*",
        "hooks": [{
            "type": "command",
            "command": cmd,
            "timeout": timeout.max(2)
        }]
    }])
}

fn flat_hook_entry(url: &str, max_time: &str, timeout: u64) -> Value {
    let cmd = curl_hook_command(url, max_time);
    json!([{
        "type": "command",
        "command": cmd,
        "timeout": timeout.max(2)
    }])
}

/// Antigravity `hooks.json` schema (`agy-customizations/docs/hooks.md`):
/// - `PreToolUse` and `PostToolUse` use grouped `[{ "matcher": "*", "hooks": [...] }]`.
/// - `SessionStart`, `PreInvocation`, and `Stop` use flat `[{ "type": "command", ... }]`.
fn antigravity_hooks(port: u16) -> Value {
    let url = format!("http://127.0.0.1:{port}{ANTIGRAVITY_HOOK}");
    json!({
        "murmur-telemetry": {
            "enabled": true,
            "SessionStart": flat_hook_entry(&url, "0.25", 2),
            "PreInvocation": flat_hook_entry(&url, "0.25", 2),
            "PreToolUse": grouped_hook_entry(&url, 3),
            "PostToolUse": grouped_hook_entry(&url, 2),
            "Stop": flat_hook_entry(&url, "2", 15)
        }
    })
}

fn claude_code_hooks(port: u16) -> Value {
    let url = format!("http://127.0.0.1:{port}{CLAUDE_CODE_HOOK}");
    let entry = grouped_hook_entry(&url, 2);
    json!({
        "SessionStart": entry,
        "PreToolUse": entry,
        "PostToolUse": entry,
        "SubagentStart": entry,
        "SubagentStop": entry,
        "TeammateIdle": entry,
        "TaskCreated": entry,
        "Stop": grouped_hook_entry(&url, 15)
    })
}

fn codex_hooks(port: u16) -> Value {
    let url = format!("http://127.0.0.1:{port}{CODEX_HOOK}");
    let entry = grouped_hook_entry(&url, 2);
    json!({
        "SessionStart": entry,
        "PreToolUse": entry,
        "PostToolUse": entry,
        "SubagentStart": entry,
        "SubagentStop": entry,
        "Stop": grouped_hook_entry(&url, 15)
    })
}

fn cursor_hooks(port: u16) -> Value {
    let url = format!("http://127.0.0.1:{port}{CURSOR_HOOK}");
    let entry = json!([{ "command": curl_hook_command(&url, "0.5") }]);
    json!({
        "beforeSubmitPrompt": entry,
        "subagentStart": entry,
        "subagentStop": entry,
        "preToolUse": entry,
        "postToolUse": entry,
        "beforeShellExecution": entry,
        "afterShellExecution": entry,
        "beforeMCPExecution": entry,
        "afterMCPExecution": entry,
        "stop": entry
    })
}

fn kimi_hooks_toml_block(port: u16) -> String {
    let url = format!("http://127.0.0.1:{port}{KIMI_HOOK}");
    let cmd = curl_hook_command(&url, "0.5").replace('"', "\\\"");
    let mut out = String::new();
    out.push_str(KIMI_HOOK_BEGIN);
    out.push('\n');
    for event in [
        "SessionStart",
        "PreToolUse",
        "PostToolUse",
        "SubagentStart",
        "SubagentStop",
        "Stop",
    ] {
        out.push_str("[[hooks]]\n");
        out.push_str(&format!("event = \"{event}\"\n"));
        out.push_str("matcher = \"*\"\n");
        out.push_str(&format!("command = \"{cmd}\"\n"));
        out.push_str("timeout = 3\n\n");
    }
    out.push_str(KIMI_HOOK_END);
    out.push('\n');
    out
}

fn detect_antigravity(home: &Path, port: u16) -> HarnessStatus {
    let base = home.join(".gemini");
    let mcp_path = base.join("config").join("mcp_config.json");
    let hooks_path = base.join("config").join("hooks.json");

    let mcp_configured = read_json(&mcp_path)
        .and_then(|v| {
            v.get("mcpServers")
                .and_then(|m| m.get("murmur"))
                .and_then(|m| m.get("serverUrl"))
                .and_then(|u| u.as_str())
                .map(|url| url.contains(&format!("127.0.0.1:{port}/mcp")))
        })
        .unwrap_or(false);

    let hooks_configured = read_json(&hooks_path)
        .map(|v| {
            let text = serde_json::to_string(&v).unwrap_or_default();
            text.contains(ANTIGRAVITY_HOOK)
        })
        .unwrap_or(false);

    let installed = which_in_path("agy").is_some()
        || which_in_path("antigravity").is_some()
        || base.join("antigravity-cli").exists()
        || base.join("antigravity").exists();
    let detected = installed || base.exists();
    HarnessStatus {
        kind: HarnessKind::Antigravity,
        display_name: HarnessKind::Antigravity.display_name().to_string(),
        installed,
        detected,
        mcp_configured,
        hooks_configured,
        config_path: mcp_path.to_string_lossy().to_string(),
        detail: String::new(),
    }
}

fn detect_claude_code(home: &Path, _port: u16) -> HarnessStatus {
    let claude_json = home.join(".claude.json");
    let claude_dir = home.join(".claude");
    let settings_path = claude_dir.join("settings.json");

    let mcp_configured = read_json(&claude_json)
        .map(|v| {
            v.get("mcpServers")
                .and_then(|m| m.get("murmur"))
                .is_some_and(Value::is_object)
        })
        .unwrap_or(false);

    let hooks_configured = read_json(&settings_path)
        .map(|v| {
            let text = serde_json::to_string(&v).unwrap_or_default();
            text.contains(CLAUDE_CODE_HOOK)
        })
        .unwrap_or(false);

    let installed = which_in_path("claude").is_some();
    let detected = installed || claude_json.exists() || claude_dir.exists();

    HarnessStatus {
        kind: HarnessKind::ClaudeCode,
        display_name: HarnessKind::ClaudeCode.display_name().to_string(),
        installed,
        detected,
        mcp_configured,
        hooks_configured,
        config_path: claude_json.to_string_lossy().to_string(),
        detail: String::new(),
    }
}

fn detect_kimi_cli(home: &Path, port: u16) -> HarnessStatus {
    let kimi_dir = home.join(".kimi");
    let config_path = kimi_dir.join("config.toml");
    let mcp_path = kimi_dir.join("mcp.json");
    let expected_mcp = format!("127.0.0.1:{port}/mcp");

    let mcp_configured = read_json(&mcp_path)
        .map(|v| serde_json::to_string(&v).unwrap_or_default().contains(&expected_mcp))
        .unwrap_or(false)
        || std::fs::read_to_string(&config_path)
            .ok()
            .is_some_and(|text| text.contains(&expected_mcp));

    let hooks_configured = std::fs::read_to_string(&config_path)
        .ok()
        .is_some_and(|text| text.contains(KIMI_HOOK));

    let installed = which_in_path("kimi").is_some();
    let detected = installed || kimi_dir.exists();

    HarnessStatus {
        kind: HarnessKind::KimiCli,
        display_name: HarnessKind::KimiCli.display_name().to_string(),
        installed,
        detected,
        mcp_configured,
        hooks_configured,
        config_path: config_path.to_string_lossy().to_string(),
        detail: String::new(),
    }
}

fn detect_codex(home: &Path, port: u16) -> HarnessStatus {
    let codex_dir = home.join(".codex");
    let config_path = codex_dir.join("config.toml");
    let hooks_path = codex_dir.join("hooks.json");

    let mcp_configured = std::fs::read_to_string(&config_path)
        .ok()
        .is_some_and(|text| text.contains(&format!("127.0.0.1:{port}/mcp")));

    let hooks_configured = read_json(&hooks_path)
        .map(|v| serde_json::to_string(&v).unwrap_or_default().contains(CODEX_HOOK))
        .unwrap_or(false);

    let installed = which_in_path("codex").is_some();
    let detected = installed || codex_dir.exists();

    HarnessStatus {
        kind: HarnessKind::Codex,
        display_name: HarnessKind::Codex.display_name().to_string(),
        installed,
        detected,
        mcp_configured,
        hooks_configured,
        config_path: config_path.to_string_lossy().to_string(),
        detail: String::new(),
    }
}

fn detect_cursor(home: &Path, _port: u16) -> HarnessStatus {
    let cursor_dir = home.join(".cursor");
    let config_path = cursor_dir.join("mcp.json");
    let hooks_path = cursor_dir.join("hooks.json");

    let mcp_configured = read_json(&config_path)
        .map(|v| {
            v.get("mcpServers")
                .and_then(|m| m.get("murmur"))
                .is_some_and(Value::is_object)
        })
        .unwrap_or(false);

    let hooks_configured = read_json(&hooks_path)
        .map(|v| serde_json::to_string(&v).unwrap_or_default().contains(CURSOR_HOOK))
        .unwrap_or(false);

    let installed = which_in_path("cursor").is_some()
        || Path::new("/opt/cursor").exists()
        || Path::new("/usr/share/cursor").exists();
    let detected = installed || cursor_dir.exists();

    HarnessStatus {
        kind: HarnessKind::Cursor,
        display_name: HarnessKind::Cursor.display_name().to_string(),
        installed,
        detected,
        mcp_configured,
        hooks_configured,
        config_path: config_path.to_string_lossy().to_string(),
        detail: String::new(),
    }
}

fn detect_hermes(home: &Path, port: u16) -> HarnessStatus {
    let hermes_dir = home.join(".hermes");
    let config_path = hermes_dir.join("config.yaml");

    let text = std::fs::read_to_string(&config_path).unwrap_or_default();
    let mcp_configured = text.contains("murmur") && text.contains(&format!("127.0.0.1:{port}"));
    let hooks_configured = text.contains(HERMES_HOOK);

    let installed = which_in_path("hermes").is_some();
    let detected = installed || hermes_dir.exists();

    HarnessStatus {
        kind: HarnessKind::Hermes,
        display_name: HarnessKind::Hermes.display_name().to_string(),
        installed,
        detected,
        mcp_configured,
        hooks_configured,
        config_path: config_path.to_string_lossy().to_string(),
        detail: String::new(),
    }
}

fn which_in_path(binary: &str) -> Option<PathBuf> {
    crate::cli_bridge::find_in_path(binary)
}

pub fn detect_harnesses_in_home(home: &Path, port: u16) -> Vec<HarnessStatus> {
    vec![
        detect_antigravity(home, port),
        detect_claude_code(home, port),
        detect_kimi_cli(home, port),
        detect_codex(home, port),
        detect_cursor(home, port),
        detect_hermes(home, port),
    ]
}

pub fn detect_harnesses(port: u16) -> Vec<HarnessStatus> {
    let home = std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    detect_harnesses_in_home(&home, port)
}

fn connect_antigravity(
    home: &Path,
    req: &HarnessConnectRequest,
    port: u16,
) -> HarnessConnectResponse {
    let mut files_updated: Vec<String> = Vec::new();
    let mut messages: Vec<String> = Vec::new();

    let config_dir = home.join(".gemini").join("config");
    let mcp_path = config_dir.join("mcp_config.json");
    let hooks_path = config_dir.join("hooks.json");

    let mut mcp_value = read_json(&mcp_path).unwrap_or_else(|| json!({ "mcpServers": Map::new() }));
    if !mcp_value.is_object() {
        mcp_value = json!({ "mcpServers": Map::new() });
    }
    let servers = mcp_value
        .as_object_mut()
        .expect("mcp_value must be object")
        .entry("mcpServers")
        .or_insert_with(|| Value::Object(Map::new()))
        .as_object_mut()
        .expect("mcpServers must be object");
    servers.insert("murmur".to_string(), json!({ "serverUrl": mcp_url(port) }));
    if write_json_atomic(&mcp_path, &mcp_value).is_ok() {
        files_updated.push(mcp_path.to_string_lossy().to_string());
    }

    if req.enable_hooks {
        let mut hooks_value = read_json(&hooks_path).unwrap_or_else(|| json!({}));
        if !hooks_value.is_object() {
            hooks_value = json!({});
        }
        let hook = antigravity_hooks(port);
        if let Some(root) = hooks_value.as_object_mut() {
            for (key, value) in hook.as_object().expect("hook object") {
                root.insert(key.clone(), value.clone());
            }
        }
        if write_json_atomic(&hooks_path, &hooks_value).is_ok() {
            files_updated.push(hooks_path.to_string_lossy().to_string());
        }
    }

    if req.retire_legacy_local_orch {
        let retired = retire_local_orchestrator(home, &hooks_path);
        if !retired.is_empty() {
            messages.push(retired);
        }
    }

    if messages.is_empty() {
        messages.push("Antigravity connected".to_string());
    }

    HarnessConnectResponse {
        ok: true,
        harness: HarnessKind::Antigravity,
        message: messages.join("; "),
        files_updated,
    }
}

fn retire_local_orchestrator(home: &Path, hooks_path: &Path) -> String {
    let mut retired = String::new();

    if let Some(mut value) = read_json(hooks_path)
        && let Some(root) = value.as_object_mut()
    {
        let mut changed = root.remove("local-orchestrator-guard").is_some();
        if let Some(hooks) = root.get_mut("hooks").and_then(|h| h.as_object_mut())
            && hooks.remove("local-orchestrator-guard").is_some()
        {
            changed = true;
        }
        if changed && write_json_atomic(hooks_path, &value).is_ok() {
            retired.push_str("disabled local-orchestrator-guard hook; ");
        }
    }

    // Remove symlinked local-orchestrator plugin directory safely (never deletes source dir!).
    let plugin_dir = home
        .join(".gemini")
        .join("config")
        .join("plugins")
        .join("local-orchestrator");
    if let Ok(meta) = plugin_dir.symlink_metadata()
        && meta.file_type().is_symlink()
        && std::fs::remove_file(&plugin_dir).is_ok()
    {
        retired.push_str("removed local-orchestrator symlink; ");
    }

    for bin_name in ["local-orch", "local-coder"] {
        let bin_path = home.join(".local").join("bin").join(bin_name);
        if let Ok(meta) = bin_path.symlink_metadata()
            && meta.file_type().is_symlink()
            && let Ok(target) = std::fs::read_link(&bin_path)
            && target.to_string_lossy().contains("local-orchestrator")
            && std::fs::remove_file(&bin_path).is_ok()
        {
            retired.push_str(&format!("removed legacy {bin_name} symlink; "));
        }
    }

    retired
}

fn connect_claude_code(
    home: &Path,
    req: &HarnessConnectRequest,
    port: u16,
) -> HarnessConnectResponse {
    let mut files_updated: Vec<String> = Vec::new();
    let claude_json = home.join(".claude.json");
    let settings_path = home.join(".claude").join("settings.json");

    let mut value = read_json(&claude_json).unwrap_or_else(|| json!({ "mcpServers": Map::new() }));
    if !value.is_object() {
        value = json!({ "mcpServers": Map::new() });
    }
    let servers = value
        .as_object_mut()
        .expect("value must be object")
        .entry("mcpServers")
        .or_insert_with(|| Value::Object(Map::new()))
        .as_object_mut()
        .expect("mcpServers must be object");
    servers.insert(
        "murmur".to_string(),
        json!({ "type": "http", "url": mcp_url(port) }),
    );
    if write_json_atomic(&claude_json, &value).is_ok() {
        files_updated.push(claude_json.to_string_lossy().to_string());
    }

    if req.enable_hooks {
        let mut settings = read_json(&settings_path).unwrap_or_else(|| json!({}));
        if !settings.is_object() {
            settings = json!({});
        }
        let hook_map = claude_code_hooks(port);
        if let Some(root) = settings.as_object_mut() {
            let hooks_obj = root
                .entry("hooks")
                .or_insert_with(|| Value::Object(Map::new()));
            if !hooks_obj.is_object() {
                *hooks_obj = Value::Object(Map::new());
            }
            if let (Some(dst), Some(src)) = (hooks_obj.as_object_mut(), hook_map.as_object()) {
                for (k, v) in src {
                    dst.insert(k.clone(), v.clone());
                }
            }
        }
        if write_json_atomic(&settings_path, &settings).is_ok() {
            files_updated.push(settings_path.to_string_lossy().to_string());
        }
    }

    HarnessConnectResponse {
        ok: true,
        harness: HarnessKind::ClaudeCode,
        message: "Claude Code connected".to_string(),
        files_updated,
    }
}

fn strip_marked_block(text: &str, begin: &str, end: &str) -> String {
    let mut out = String::new();
    let mut inside = false;
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed == begin {
            inside = true;
            continue;
        }
        if trimmed == end {
            inside = false;
            continue;
        }
        if !inside {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

fn connect_kimi_cli(
    home: &Path,
    req: &HarnessConnectRequest,
    port: u16,
) -> HarnessConnectResponse {
    let mut files_updated: Vec<String> = Vec::new();
    let kimi_dir = home.join(".kimi");
    let mcp_path = kimi_dir.join("mcp.json");
    let config_path = kimi_dir.join("config.toml");

    let mut mcp_value = read_json(&mcp_path).unwrap_or_else(|| json!({ "mcpServers": Map::new() }));
    if !mcp_value.is_object() {
        mcp_value = json!({ "mcpServers": Map::new() });
    }
    let servers = mcp_value
        .as_object_mut()
        .expect("mcp_value must be object")
        .entry("mcpServers")
        .or_insert_with(|| Value::Object(Map::new()))
        .as_object_mut()
        .expect("mcpServers must be object");
    servers.insert("murmur".to_string(), json!({ "url": mcp_url(port) }));
    if write_json_atomic(&mcp_path, &mcp_value).is_ok() {
        files_updated.push(mcp_path.to_string_lossy().to_string());
    }

    if req.enable_hooks {
        let existing = std::fs::read_to_string(&config_path).unwrap_or_default();
        let mut cleaned = strip_marked_block(&existing, KIMI_HOOK_BEGIN, KIMI_HOOK_END);
        if !cleaned.is_empty() && !cleaned.ends_with("\n\n") {
            if !cleaned.ends_with('\n') {
                cleaned.push('\n');
            }
            cleaned.push('\n');
        }
        cleaned.push_str(&kimi_hooks_toml_block(port));
        if write_atomic(&config_path, &cleaned).is_ok() {
            files_updated.push(config_path.to_string_lossy().to_string());
        }
    }

    HarnessConnectResponse {
        ok: true,
        harness: HarnessKind::KimiCli,
        message: "Kimi Code CLI connected".to_string(),
        files_updated,
    }
}

fn connect_codex(home: &Path, req: &HarnessConnectRequest, port: u16) -> HarnessConnectResponse {
    let mut files_updated: Vec<String> = Vec::new();
    let codex_dir = home.join(".codex");
    let config_path = codex_dir.join("config.toml");
    let hooks_path = codex_dir.join("hooks.json");
    let url = mcp_url(port);
    let section = "[mcp_servers.murmur]";

    let existing = std::fs::read_to_string(&config_path).unwrap_or_default();
    let mut output = String::new();
    let mut found = false;
    let mut skip_section = false;

    for line in existing.lines() {
        let trimmed = line.trim();
        if trimmed == section {
            found = true;
            skip_section = true;
            output.push_str(section);
            output.push('\n');
            output.push_str(&format!("url = \"{url}\"\n"));
            continue;
        }
        if skip_section {
            if trimmed.starts_with('[') {
                skip_section = false;
                output.push_str(line);
                output.push('\n');
            }
            continue;
        }
        output.push_str(line);
        output.push('\n');
    }

    if !found {
        if !output.is_empty() && !output.ends_with('\n') {
            output.push('\n');
        }
        output.push_str(section);
        output.push('\n');
        output.push_str(&format!("url = \"{url}\"\n"));
    }

    if write_atomic(&config_path, &output).is_ok() {
        files_updated.push(config_path.to_string_lossy().to_string());
    }

    if req.enable_hooks {
        let mut hooks_doc = read_json(&hooks_path).unwrap_or_else(|| json!({}));
        if !hooks_doc.is_object() {
            hooks_doc = json!({});
        }
        let hook_map = codex_hooks(port);
        if let Some(root) = hooks_doc.as_object_mut() {
            let hooks_obj = root
                .entry("hooks")
                .or_insert_with(|| Value::Object(Map::new()));
            if !hooks_obj.is_object() {
                *hooks_obj = Value::Object(Map::new());
            }
            if let (Some(dst), Some(src)) = (hooks_obj.as_object_mut(), hook_map.as_object()) {
                for (k, v) in src {
                    dst.insert(k.clone(), v.clone());
                }
            }
        }
        if write_json_atomic(&hooks_path, &hooks_doc).is_ok() {
            files_updated.push(hooks_path.to_string_lossy().to_string());
        }
    }

    HarnessConnectResponse {
        ok: true,
        harness: HarnessKind::Codex,
        message: "Codex connected".to_string(),
        files_updated,
    }
}

fn connect_cursor(home: &Path, req: &HarnessConnectRequest, port: u16) -> HarnessConnectResponse {
    let mut files_updated: Vec<String> = Vec::new();
    let cursor_dir = home.join(".cursor");
    let config_path = cursor_dir.join("mcp.json");
    let hooks_path = cursor_dir.join("hooks.json");

    let mut value = read_json(&config_path).unwrap_or_else(|| json!({ "mcpServers": Map::new() }));
    if !value.is_object() {
        value = json!({ "mcpServers": Map::new() });
    }
    let servers = value
        .as_object_mut()
        .expect("value must be object")
        .entry("mcpServers")
        .or_insert_with(|| Value::Object(Map::new()))
        .as_object_mut()
        .expect("mcpServers must be object");
    servers.insert("murmur".to_string(), json!({ "url": mcp_url(port) }));
    if write_json_atomic(&config_path, &value).is_ok() {
        files_updated.push(config_path.to_string_lossy().to_string());
    }

    if req.enable_hooks {
        let mut hooks_doc = read_json(&hooks_path).unwrap_or_else(|| json!({ "version": 1 }));
        if !hooks_doc.is_object() {
            hooks_doc = json!({ "version": 1 });
        }
        let hook_map = cursor_hooks(port);
        if let Some(root) = hooks_doc.as_object_mut() {
            root.entry("version").or_insert_with(|| json!(1));
            let hooks_obj = root
                .entry("hooks")
                .or_insert_with(|| Value::Object(Map::new()));
            if !hooks_obj.is_object() {
                *hooks_obj = Value::Object(Map::new());
            }
            if let (Some(dst), Some(src)) = (hooks_obj.as_object_mut(), hook_map.as_object()) {
                for (k, v) in src {
                    dst.insert(k.clone(), v.clone());
                }
            }
        }
        if write_json_atomic(&hooks_path, &hooks_doc).is_ok() {
            files_updated.push(hooks_path.to_string_lossy().to_string());
        }
    }

    HarnessConnectResponse {
        ok: true,
        harness: HarnessKind::Cursor,
        message: "Cursor connected".to_string(),
        files_updated,
    }
}

fn is_top_level_yaml_key(line: &str) -> bool {
    if line.starts_with(' ') || line.starts_with('\t') {
        return false;
    }
    let trimmed = line.trim();
    !trimmed.is_empty() && !trimmed.starts_with('#') && !trimmed.starts_with('-')
}

fn is_top_level_mcp_servers(line: &str) -> bool {
    is_top_level_yaml_key(line)
        && line
            .trim_start()
            .strip_prefix("mcp_servers:")
            .is_some_and(|rest| {
                let r = rest.trim();
                r.is_empty() || r.starts_with('#') || r == "{}" || r == "null" || r == "~"
            })
}

/// Inserts or updates `murmur` inside the single top-level `mcp_servers:` mapping in
/// `~/.hermes/config.yaml` (healing any duplicate `mcp_servers:` stanza containing only
/// `murmur:`) so YAML parsers never reject duplicate mapping keys.
fn upsert_hermes_config_yaml(existing: &str, url: &str, hook_url: Option<&str>) -> String {
    let raw_lines: Vec<String> = existing.lines().map(str::to_string).collect();

    // Locate all top-level `mcp_servers:` blocks as `(start_idx, end_idx)` ranges.
    let mut blocks: Vec<(usize, usize)> = Vec::new();
    let mut i = 0;
    while i < raw_lines.len() {
        if is_top_level_mcp_servers(&raw_lines[i]) {
            let start = i;
            let mut end = i + 1;
            while end < raw_lines.len() && !is_top_level_yaml_key(&raw_lines[end]) {
                end += 1;
            }
            blocks.push((start, end));
            i = end;
        } else {
            i += 1;
        }
    }

    // Drop any duplicate trailing `mcp_servers:` block that only held Murmur's entry.
    let mut drop_ranges: Vec<(usize, usize)> = Vec::new();
    if blocks.len() > 1 {
        for &(start, end) in &blocks[1..] {
            let only_murmur = raw_lines[start + 1..end].iter().all(|l| {
                let t = l.trim();
                t.is_empty()
                    || t.starts_with('#')
                    || t.starts_with("murmur:")
                    || (l.starts_with("    ") && t.starts_with("url:"))
            });
            if only_murmur {
                let drop_start = if start > 0 && raw_lines[start - 1].trim().is_empty() {
                    start - 1
                } else {
                    start
                };
                drop_ranges.push((drop_start, end));
            }
        }
    }

    let mut lines: Vec<String> = raw_lines
        .into_iter()
        .enumerate()
        .filter(|(idx, _)| !drop_ranges.iter().any(|&(s, e)| *idx >= s && *idx < e))
        .map(|(_, l)| l)
        .collect();

    // Update or insert `murmur:` under the existing top-level `mcp_servers:` mapping.
    let mcp_start = lines.iter().position(|l| is_top_level_mcp_servers(l));
    if let Some(start) = mcp_start {
        let mut end = start + 1;
        while end < lines.len() && !is_top_level_yaml_key(&lines[end]) {
            end += 1;
        }

        // Normalize `mcp_servers: {}` / `mcp_servers: null` to block mapping header.
        if lines[start].trim() != "mcp_servers:" {
            lines[start] = "mcp_servers:".to_string();
        }

        // Detect child indentation inside this `mcp_servers:` block (default 2 spaces).
        let child_indent_len = lines[start + 1..end]
            .iter()
            .filter_map(|l| {
                let t = l.trim();
                if t.is_empty() || t.starts_with('#') {
                    None
                } else {
                    Some(l.len() - l.trim_start().len())
                }
            })
            .min()
            .filter(|&n| n > 0)
            .unwrap_or(2);
        let child_indent = " ".repeat(child_indent_len);

        // Look for an existing `murmur:` key at child indentation within `start + 1..end`.
        let existing_murmur = (start + 1..end).find(|&idx| {
            let l = &lines[idx];
            let indent = l.len() - l.trim_start().len();
            indent == child_indent_len && l.trim_start().starts_with("murmur:")
        });

        let murmur_line = format!("{child_indent}murmur: {{ url: \"{url}\" }}");
        if let Some(m_idx) = existing_murmur {
            // Remove any multi-line sub-keys indented deeper than `murmur:`.
            let mut m_end = m_idx + 1;
            while m_end < end {
                let t = lines[m_end].trim();
                let ind = lines[m_end].len() - lines[m_end].trim_start().len();
                if t.is_empty() || ind > child_indent_len {
                    m_end += 1;
                } else {
                    break;
                }
            }
            lines[m_idx] = murmur_line;
            if m_end > m_idx + 1 {
                lines.drain(m_idx + 1..m_end);
            }
        } else {
            // Insert right after the last non-blank line inside `mcp_servers:`.
            let mut insert_at = end;
            while insert_at > start + 1 && lines[insert_at - 1].trim().is_empty() {
                insert_at -= 1;
            }
            lines.insert(insert_at, murmur_line);
        }
    } else {
        if !lines.is_empty() && !lines.last().is_some_and(|l| l.trim().is_empty()) {
            lines.push(String::new());
        }
        lines.push("mcp_servers:".to_string());
        lines.push(format!("  murmur: {{ url: \"{url}\" }}"));
    }

    if let Some(h_url) = hook_url {
        let mut found_hook = false;
        for line in &mut lines {
            if is_top_level_yaml_key(line) && line.trim_start().starts_with("murmur_hook_url:") {
                *line = format!("murmur_hook_url: \"{h_url}\"");
                found_hook = true;
            }
        }
        if !found_hook {
            lines.push(format!("murmur_hook_url: \"{h_url}\""));
        }
    }

    let mut output = lines.join("\n");
    if !output.ends_with('\n') {
        output.push('\n');
    }
    output
}

fn connect_hermes(home: &Path, req: &HarnessConnectRequest, port: u16) -> HarnessConnectResponse {
    let mut files_updated: Vec<String> = Vec::new();
    let config_path = home.join(".hermes").join("config.yaml");
    let url = mcp_url(port);
    let hook_url = req
        .enable_hooks
        .then(|| format!("http://127.0.0.1:{port}{HERMES_HOOK}"));

    let existing = std::fs::read_to_string(&config_path).unwrap_or_default();
    let output = upsert_hermes_config_yaml(&existing, &url, hook_url.as_deref());
    if write_atomic(&config_path, &output).is_ok() {
        files_updated.push(config_path.to_string_lossy().to_string());
    }

    HarnessConnectResponse {
        ok: true,
        harness: HarnessKind::Hermes,
        message: "Hermes connected".to_string(),
        files_updated,
    }
}

pub fn connect_harness_in_home(
    home: &Path,
    req: &HarnessConnectRequest,
    port: u16,
) -> HarnessConnectResponse {
    match req.harness {
        HarnessKind::Antigravity => connect_antigravity(home, req, port),
        HarnessKind::ClaudeCode => connect_claude_code(home, req, port),
        HarnessKind::KimiCli => connect_kimi_cli(home, req, port),
        HarnessKind::Codex => connect_codex(home, req, port),
        HarnessKind::Cursor => connect_cursor(home, req, port),
        HarnessKind::Hermes => connect_hermes(home, req, port),
    }
}

pub fn connect_harness(req: &HarnessConnectRequest, port: u16) -> HarnessConnectResponse {
    let home = std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    connect_harness_in_home(&home, req, port)
}

#[cfg(test)]
mod tests {
    use super::*;
    use murmur_core::HarnessConnectRequest;

    fn request(kind: HarnessKind, enable_hooks: bool, retire: bool) -> HarnessConnectRequest {
        HarnessConnectRequest {
            harness: kind,
            enable_hooks,
            retire_legacy_local_orch: retire,
        }
    }

    #[test]
    fn test_detect_all_six_harnesses_present() {
        let dir = tempfile::tempdir().unwrap();
        let statuses = detect_harnesses_in_home(dir.path(), 11435);
        assert_eq!(statuses.len(), 6);
        assert!(statuses.iter().any(|s| s.kind == HarnessKind::KimiCli));
    }

    #[test]
    fn test_connect_antigravity_uses_flat_and_grouped_schema() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        std::fs::create_dir_all(home.join(".gemini/config")).unwrap();
        std::fs::write(
            home.join(".gemini/config/mcp_config.json"),
            json!({ "mcpServers": { "other": { "serverUrl": "http://x/mcp" } } }).to_string(),
        )
        .unwrap();

        let resp = connect_harness_in_home(
            home,
            &request(HarnessKind::Antigravity, true, false),
            11435,
        );
        assert!(resp.ok);

        let hooks: Value = serde_json::from_str(
            &std::fs::read_to_string(home.join(".gemini/config/hooks.json")).unwrap(),
        )
        .unwrap();
        let mt = &hooks["murmur-telemetry"];
        assert_eq!(mt["enabled"].as_bool(), Some(true));
        // Flat arrays for SessionStart / PreInvocation / Stop:
        assert_eq!(mt["SessionStart"][0]["type"].as_str(), Some("command"));
        assert_eq!(mt["PreInvocation"][0]["type"].as_str(), Some("command"));
        assert_eq!(mt["Stop"][0]["type"].as_str(), Some("command"));
        // Grouped matcher arrays for PreToolUse / PostToolUse:
        assert_eq!(mt["PreToolUse"][0]["matcher"].as_str(), Some("*"));
        assert_eq!(
            mt["PreToolUse"][0]["hooks"][0]["type"].as_str(),
            Some("command")
        );
        assert_eq!(mt["PostToolUse"][0]["matcher"].as_str(), Some("*"));
    }

    #[test]
    fn test_connect_antigravity_retire_local_orchestrator() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        std::fs::create_dir_all(home.join(".gemini/config")).unwrap();
        let source = home.join("Personal-Configs/local-orchestrator");
        std::fs::create_dir_all(&source).unwrap();
        std::fs::write(source.join("mod.rs"), "pub fn guard() {}").unwrap();
        let link = home.join(".gemini/config/plugins/local-orchestrator");
        std::fs::create_dir_all(link.parent().unwrap()).unwrap();
        std::os::unix::fs::symlink(&source, &link).unwrap();

        std::fs::write(
            home.join(".gemini/config/hooks.json"),
            json!({ "hooks": { "local-orchestrator-guard": { "type": "command" } } }).to_string(),
        )
        .unwrap();

        let resp = connect_harness_in_home(
            home,
            &request(HarnessKind::Antigravity, false, true),
            11435,
        );
        assert!(resp.ok);
        assert!(resp.message.contains("local-orchestrator"));
        assert!(link.symlink_metadata().is_err(), "symlink removed");
        assert!(source.join("mod.rs").exists(), "source files untouched");
    }

    #[test]
    fn test_connect_claude_code_includes_agent_team_hooks() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        std::fs::create_dir_all(home.join(".claude")).unwrap();

        let resp = connect_harness_in_home(
            home,
            &request(HarnessKind::ClaudeCode, true, false),
            11435,
        );
        assert!(resp.ok);
        let settings: Value = serde_json::from_str(
            &std::fs::read_to_string(home.join(".claude/settings.json")).unwrap(),
        )
        .unwrap();
        assert!(settings["hooks"]["SubagentStart"].is_array());
        assert!(settings["hooks"]["SubagentStop"].is_array());
        assert!(settings["hooks"]["TeammateIdle"].is_array());
        assert!(settings["hooks"]["TaskCreated"].is_array());
    }

    #[test]
    fn test_connect_kimi_cli_mcp_and_idempotent_toml_hooks() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        std::fs::create_dir_all(home.join(".kimi")).unwrap();
        std::fs::write(
            home.join(".kimi/config.toml"),
            "default_model = \"kimi-k2.5\"\n",
        )
        .unwrap();

        let resp1 = connect_harness_in_home(
            home,
            &request(HarnessKind::KimiCli, true, false),
            11435,
        );
        let resp2 = connect_harness_in_home(
            home,
            &request(HarnessKind::KimiCli, true, false),
            11435,
        );
        assert!(resp1.ok && resp2.ok);

        let toml = std::fs::read_to_string(home.join(".kimi/config.toml")).unwrap();
        assert!(toml.contains("default_model = \"kimi-k2.5\""));
        assert_eq!(toml.matches(KIMI_HOOK_BEGIN).count(), 1);
        assert!(toml.contains("event = \"SubagentStart\""));
        assert!(toml.contains("/api/v1/hooks/kimi"));

        let statuses = detect_harnesses_in_home(home, 11435);
        let kimi = statuses
            .iter()
            .find(|s| s.kind == HarnessKind::KimiCli)
            .unwrap();
        assert!(kimi.detected);
        assert!(kimi.mcp_configured);
        assert!(kimi.hooks_configured);
    }

    #[test]
    fn test_connect_codex_cursor_and_hermes_with_hooks() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();

        let _ = connect_harness_in_home(home, &request(HarnessKind::Codex, true, false), 11435);
        let _ = connect_harness_in_home(home, &request(HarnessKind::Cursor, true, false), 11435);
        let _ = connect_harness_in_home(home, &request(HarnessKind::Hermes, true, false), 11435);

        let statuses = detect_harnesses_in_home(home, 11435);
        for kind in [HarnessKind::Codex, HarnessKind::Cursor, HarnessKind::Hermes] {
            let st = statuses.iter().find(|s| s.kind == kind).unwrap();
            assert!(st.mcp_configured, "{:?} mcp should be configured", kind);
            assert!(st.hooks_configured, "{:?} hooks should be configured", kind);
        }
    }

    #[test]
    fn test_connect_hermes_merges_existing_mcp_servers_and_heals_duplicate_key() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        std::fs::create_dir_all(home.join(".hermes")).unwrap();
        let existing = concat!(
            "model:\n",
            "  default: test\n",
            "mcp_servers:\n",
            "  ghidra:\n",
            "    command: /usr/bin/env\n",
            "plugins:\n",
            "  enabled: []\n",
        );
        std::fs::write(home.join(".hermes/config.yaml"), existing).unwrap();

        let resp1 = connect_harness_in_home(home, &request(HarnessKind::Hermes, true, false), 11435);
        assert!(resp1.ok);
        let yaml1 = std::fs::read_to_string(home.join(".hermes/config.yaml")).unwrap();
        assert_eq!(yaml1.matches("\nmcp_servers:").count(), 1);
        assert!(yaml1.contains("  ghidra:\n"));
        assert!(yaml1.contains("  murmur: { url: \"http://127.0.0.1:11435/mcp\" }\nplugins:"));
        assert!(yaml1.contains("murmur_hook_url: \"http://127.0.0.1:11435/api/v1/hooks/hermes\""));

        // Re-running is idempotent and also heals a previously duplicated `mcp_servers:` stanza.
        let duplicated = format!(
            "{existing}\nmcp_servers:\n  murmur: {{ url: \"http://127.0.0.1:11435/mcp\" }}\nmurmur_hook_url: \"http://127.0.0.1:11435/api/v1/hooks/hermes\"\n"
        );
        std::fs::write(home.join(".hermes/config.yaml"), duplicated).unwrap();
        let resp2 = connect_harness_in_home(home, &request(HarnessKind::Hermes, true, false), 11435);
        assert!(resp2.ok);
        let yaml2 = std::fs::read_to_string(home.join(".hermes/config.yaml")).unwrap();
        assert_eq!(yaml2.matches("\nmcp_servers:").count(), 1);
        assert_eq!(yaml2.matches("murmur: {").count(), 1);
        assert_eq!(yaml2.matches("murmur_hook_url:").count(), 1);
    }
}
