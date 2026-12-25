#![forbid(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};

use murmur_core::{AutoConfigureFilePreview, AutoConfigureResponse};
use serde_json::{Map, Value, json};

fn fail_open_hook_cmd(url: &str) -> String {
    format!(
        "sh -c 'out=$(curl -sS --max-time 0.25 -X POST {url} -H \"Content-Type: application/json\" --data-binary @- 2>/dev/null) && [ -n \"$out\" ] && printf \"%s\" \"$out\" || printf \"{{}}\"'"
    )
}

fn read_json_object(path: &Path) -> Result<(Map<String, Value>, bool), String> {
    if !path.is_file() {
        return Ok((Map::new(), false));
    }
    let raw = fs::read_to_string(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    if raw.trim().is_empty() {
        return Ok((Map::new(), true));
    }
    let val: Value = serde_json::from_str(&raw)
        .map_err(|e| format!("invalid JSON in {}: {e}", path.display()))?;
    let obj = val
        .as_object()
        .cloned()
        .ok_or_else(|| format!("expected top-level JSON object in {}", path.display()))?;
    Ok((obj, true))
}

fn ensure_object_field<'a>(root: &'a mut Map<String, Value>, key: &str) -> &'a mut Map<String, Value> {
    if !root.get(key).is_some_and(Value::is_object) {
        root.insert(key.to_string(), Value::Object(Map::new()));
    }
    root.get_mut(key)
        .and_then(Value::as_object_mut)
        .expect("object inserted above")
}

fn backup_path_for(path: &Path) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(".murmur.bak");
    PathBuf::from(os)
}

fn redact_sensitive_json(val: &Value) -> Value {
    match val {
        Value::Object(map) => {
            let mut out = Map::with_capacity(map.len());
            for (k, v) in map {
                let lower = k.to_ascii_lowercase();
                let is_secret_key = lower.contains("authorization")
                    || lower.contains("api_key")
                    || lower.contains("apikey")
                    || lower.contains("token")
                    || lower.contains("secret")
                    || lower.contains("password");
                if is_secret_key && v.is_string() {
                    out.insert(k.clone(), Value::String("[REDACTED]".to_string()));
                } else {
                    out.insert(k.clone(), redact_sensitive_json(v));
                }
            }
            Value::Object(out)
        }
        Value::Array(items) => Value::Array(items.iter().map(redact_sensitive_json).collect()),
        _ => val.clone(),
    }
}

fn apply_json_update(
    path: &Path,
    existed: bool,
    merged: &Map<String, Value>,
    dry_run: bool,
) -> Result<AutoConfigureFilePreview, String> {
    let disk_json = serde_json::to_string_pretty(&Value::Object(merged.clone()))
        .map_err(|e| format!("serialize error: {e}"))?;
    let redacted = redact_sensitive_json(&Value::Object(merged.clone()));
    let preview_json = serde_json::to_string_pretty(&redacted)
        .map_err(|e| format!("serialize error: {e}"))?;
    let backup = backup_path_for(path);

    if !dry_run {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
        }
        #[cfg(unix)]
        let orig_perms = existed
            .then(|| fs::metadata(path).ok().map(|m| m.permissions()))
            .flatten();

        if existed {
            fs::copy(path, &backup)
                .map_err(|e| format!("failed to back up {} -> {}: {e}", path.display(), backup.display()))?;
            #[cfg(unix)]
            if let Some(ref perms) = orig_perms {
                let _ = fs::set_permissions(&backup, perms.clone());
            }
        }
        let tmp = {
            let mut os = path.as_os_str().to_os_string();
            os.push(".murmur.tmp");
            PathBuf::from(os)
        };
        fs::write(&tmp, format!("{disk_json}\n"))
            .map_err(|e| format!("failed to write {}: {e}", tmp.display()))?;
        #[cfg(unix)]
        if let Some(perms) = orig_perms {
            let _ = fs::set_permissions(&tmp, perms);
        }
        fs::rename(&tmp, path)
            .map_err(|e| format!("failed to replace {}: {e}", path.display()))?;
    }

    Ok(AutoConfigureFilePreview {
        path: path.display().to_string(),
        existed,
        backup_path: existed.then(|| backup.display().to_string()),
        preview_json,
    })
}

/// Safely previews (`dry_run: true`) or applies (`dry_run: false`, with `.murmur.bak` backup)
/// MCP server and lifecycle hook configuration for standard AI orchestrators under `home_dir`.
pub fn auto_configure_for_home(
    home_dir: &Path,
    target: &str,
    gateway_base_url: &str,
    dry_run: bool,
) -> AutoConfigureResponse {
    let base = gateway_base_url.trim_end_matches('/');
    let mcp_url = format!("{base}/mcp");
    let norm = target.trim().to_ascii_lowercase();

    let res: Result<Vec<AutoConfigureFilePreview>, String> = match norm.as_str() {
        "antigravity" => (|| {
            let mcp_path = home_dir.join(".gemini/config/mcp_config.json");
            let (mut mcp_obj, mcp_existed) = read_json_object(&mcp_path)?;
            ensure_object_field(&mut mcp_obj, "mcpServers")
                .insert("murmur".to_string(), json!({ "url": mcp_url }));
            let f1 = apply_json_update(&mcp_path, mcp_existed, &mcp_obj, dry_run)?;

            let hooks_path = home_dir.join(".gemini/config/hooks.json");
            let (mut hooks_obj, hooks_existed) = read_json_object(&hooks_path)?;
            let cmd = fail_open_hook_cmd(&format!("{base}/api/v1/hooks/antigravity"));
            let handler = json!({ "type": "command", "command": cmd, "timeout": 2 });
            hooks_obj.insert(
                "murmur-telemetry".to_string(),
                json!({
                    "enabled": true,
                    "SessionStart": [handler.clone()],
                    "PreInvocation": [handler.clone()],
                    "PreToolUse": [{ "matcher": "*", "hooks": [handler.clone()] }],
                    "PostToolUse": [{ "matcher": "*", "hooks": [handler.clone()] }],
                    "Stop": [handler]
                }),
            );
            let f2 = apply_json_update(&hooks_path, hooks_existed, &hooks_obj, dry_run)?;
            Ok(vec![f1, f2])
        })(),
        "claude-code" => (|| {
            let claude_json = home_dir.join(".claude.json");
            let (mut mcp_obj, mcp_existed) = read_json_object(&claude_json)?;
            ensure_object_field(&mut mcp_obj, "mcpServers")
                .insert("murmur".to_string(), json!({ "type": "http", "url": mcp_url }));
            let f1 = apply_json_update(&claude_json, mcp_existed, &mcp_obj, dry_run)?;

            let settings_path = home_dir.join(".claude/settings.json");
            let (mut settings_obj, settings_existed) = read_json_object(&settings_path)?;
            let cmd = fail_open_hook_cmd(&format!("{base}/api/v1/hooks/claude-code"));
            let entry = json!({
                "matcher": "*",
                "hooks": [{ "type": "command", "command": cmd, "timeout": 2 }]
            });
            let hooks_map = ensure_object_field(&mut settings_obj, "hooks");
            for ev in [
                "SessionStart",
                "SubagentStart",
                "SubagentStop",
                "PreToolUse",
                "PostToolUse",
                "Stop",
            ] {
                let arr = hooks_map
                    .entry(ev.to_string())
                    .or_insert_with(|| Value::Array(Vec::new()));
                if let Some(list) = arr.as_array_mut() {
                    let already = list
                        .iter()
                        .any(|item| item.to_string().contains("/api/v1/hooks/claude-code"));
                    if !already {
                        list.push(entry.clone());
                    }
                }
            }
            let f2 = apply_json_update(&settings_path, settings_existed, &settings_obj, dry_run)?;
            Ok(vec![f1, f2])
        })(),
        "claude-desktop" => (|| {
            let path = home_dir.join(".config/Claude/claude_desktop_config.json");
            let (mut obj, existed) = read_json_object(&path)?;
            ensure_object_field(&mut obj, "mcpServers")
                .insert("murmur".to_string(), json!({ "url": mcp_url }));
            Ok(vec![apply_json_update(&path, existed, &obj, dry_run)?])
        })(),
        "cursor" => (|| {
            let path = home_dir.join(".cursor/mcp.json");
            let (mut obj, existed) = read_json_object(&path)?;
            ensure_object_field(&mut obj, "mcpServers")
                .insert("murmur".to_string(), json!({ "url": mcp_url }));
            Ok(vec![apply_json_update(&path, existed, &obj, dry_run)?])
        })(),
        "gemini-cli" => (|| {
            let path = home_dir.join(".gemini/settings.json");
            let (mut obj, existed) = read_json_object(&path)?;
            ensure_object_field(&mut obj, "mcpServers")
                .insert("murmur".to_string(), json!({ "httpUrl": mcp_url }));
            Ok(vec![apply_json_update(&path, existed, &obj, dry_run)?])
        })(),
        _ => Err(format!(
            "unsupported auto-configure target '{target}' (supported: antigravity, claude-code, claude-desktop, cursor, gemini-cli)"
        )),
    };

    match res {
        Ok(files) => AutoConfigureResponse {
            ok: true,
            target: norm,
            applied: !dry_run,
            message: if dry_run {
                format!("Preview ready for {} file(s).", files.len())
            } else {
                format!("Updated {} file(s) with backup.", files.len())
            },
            files,
        },
        Err(err) => AutoConfigureResponse {
            ok: false,
            target: norm,
            applied: false,
            files: Vec::new(),
            message: err,
        },
    }
}

pub fn auto_configure_orchestrator(
    target: &str,
    gateway_base_url: &str,
    dry_run: bool,
) -> AutoConfigureResponse {
    let Some(home) = dirs::home_dir() else {
        return AutoConfigureResponse {
            ok: false,
            target: target.to_string(),
            applied: false,
            files: Vec::new(),
            message: "could not determine user home directory".to_string(),
        };
    };
    auto_configure_for_home(&home, target, gateway_base_url, dry_run)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn antigravity_dry_run_and_apply_preserves_existing_servers_and_creates_backup() {
        let dir = tempfile::tempdir().unwrap();
        let mcp_path = dir.path().join(".gemini/config/mcp_config.json");
        fs::create_dir_all(mcp_path.parent().unwrap()).unwrap();
        fs::write(
            &mcp_path,
            r#"{"mcpServers": {"existing": {"command": "echo", "headers": {"Authorization": "Bearer secret-do-not-preview"}}}}"#,
        )
        .unwrap();

        let preview =
            auto_configure_for_home(dir.path(), "antigravity", "http://127.0.0.1:11435", true);
        assert!(preview.ok && !preview.applied);
        assert_eq!(preview.files.len(), 2);
        assert!(preview.files[0].preview_json.contains("\"existing\""));
        assert!(preview.files[0].preview_json.contains("[REDACTED]"));
        assert!(
            !preview.files[0].preview_json.contains("secret-do-not-preview"),
            "preview_json must redact existing auth headers"
        );
        assert!(preview.files[0].preview_json.contains("http://127.0.0.1:11435/mcp"));
        assert!(!dir.path().join(".gemini/config/hooks.json").exists());

        let applied =
            auto_configure_for_home(dir.path(), "antigravity", "http://127.0.0.1:11435", false);
        assert!(applied.ok && applied.applied);
        assert!(dir.path().join(".gemini/config/mcp_config.json.murmur.bak").is_file());
        let saved_mcp = fs::read_to_string(&mcp_path).unwrap();
        assert!(saved_mcp.contains("\"existing\""));
        assert!(
            saved_mcp.contains("secret-do-not-preview"),
            "on-disk file must preserve existing user credentials intact"
        );
        assert!(saved_mcp.contains("\"murmur\""));
        let saved_hooks = fs::read_to_string(dir.path().join(".gemini/config/hooks.json")).unwrap();
        assert!(saved_hooks.contains("murmur-telemetry"));
        assert!(saved_hooks.contains("/api/v1/hooks/antigravity"));
    }

    #[test]
    fn claude_code_and_cursor_auto_configure_cleanly_without_duplicates() {
        let dir = tempfile::tempdir().unwrap();
        let r1 = auto_configure_for_home(dir.path(), "claude-code", "http://127.0.0.1:11435", false);
        assert!(r1.ok && r1.applied);
        // Second call must be idempotent for hooks
        let r2 = auto_configure_for_home(dir.path(), "claude-code", "http://127.0.0.1:11435", false);
        assert!(r2.ok);
        let settings: Value = serde_json::from_str(
            &fs::read_to_string(dir.path().join(".claude/settings.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(settings["hooks"]["SubagentStart"].as_array().unwrap().len(), 1);

        let cur = auto_configure_for_home(dir.path(), "cursor", "http://127.0.0.1:11435", false);
        assert!(cur.ok);
        assert!(dir.path().join(".cursor/mcp.json").is_file());
    }
}
