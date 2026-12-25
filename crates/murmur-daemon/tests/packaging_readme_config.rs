use std::fs;
use std::path::{Path, PathBuf};

use murmur_core::{AppConfig, WakeLockMode};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

fn extract_toml_block(markdown: &str) -> String {
    let fence = "```toml";
    let start = markdown
        .find(fence)
        .expect("README.md should contain a ```toml example block")
        + fence.len();
    let rest = &markdown[start..];
    let rest = rest.strip_prefix('\n').unwrap_or(rest);
    let end = rest
        .find("\n```")
        .expect("README.md TOML block should be closed");
    rest[..end].to_string()
}

#[test]
fn readme_toml_example_deserializes_into_app_config() {
    let readme = fs::read_to_string(repo_root().join("README.md")).expect("read README.md");
    let toml_snippet = extract_toml_block(&readme);

    let dir = tempfile::tempdir().expect("tempdir");
    let cfg_path = dir.path().join("config.toml");
    fs::write(&cfg_path, &toml_snippet).expect("write temp config.toml");

    let cfg = AppConfig::load_or_default(Some(&cfg_path))
        .expect("README.md TOML example must deserialize cleanly into AppConfig");

    assert_eq!(cfg.host, "127.0.0.1");
    assert_eq!(cfg.port, 11435);
    assert_eq!(cfg.models_dir, Some(PathBuf::from("/path/to/models")));
    assert_eq!(
        cfg.secrets_env_path,
        PathBuf::from("/home/you/.config/murmur/secrets.env")
    );
    assert_eq!(cfg.wake_lock, Some(WakeLockMode::OnInference));
    assert_eq!(cfg.backends.ollama_url, "http://127.0.0.1:11434");
    assert_eq!(cfg.backends.lmstudio_url, "http://127.0.0.1:1234");
    assert_eq!(cfg.backends.llama_server_url, "http://127.0.0.1:8080");
    assert_eq!(cfg.backends.vllm_url, "http://127.0.0.1:8000");
    assert_eq!(cfg.backends.sglang_url, "http://127.0.0.1:30000");
    assert_eq!(cfg.backends.mlx_url, "http://127.0.0.1:8081");
    assert_eq!(cfg.backends.unsloth_url, "http://127.0.0.1:8888");
    assert_eq!(cfg.backends.strata_url, "http://127.0.0.1:11436");
    assert_eq!(
        cfg.storage.db_path,
        PathBuf::from("/home/you/.local/share/murmur/telemetry_history.sqlite3")
    );
    assert_eq!(
        cfg.storage.benchmarks_path,
        PathBuf::from("/home/you/.local/share/murmur/model_benchmarks.json")
    );
    assert_eq!(cfg.storage.raw_retention_days, 7);
    assert_eq!(cfg.storage.rollup_retention_days, 365);
    assert_eq!(cfg.ui.accent_preset, "pro-monochrome");
    assert!(!cfg.ui.reduce_transparency);
    assert!(!cfg.ui.reduce_motion);
    assert!((cfg.ui.glass_tint - 0.35).abs() < 1e-6);
    assert_eq!(cfg.remote_nodes.len(), 2);
    assert_eq!(cfg.remote_nodes[0].name, "nous");
    assert_eq!(
        cfg.remote_nodes[0].url,
        "https://inference-api.nousresearch.com/v1"
    );
    assert_eq!(cfg.remote_nodes[1].name, "gpu-box");
    assert_eq!(cfg.remote_nodes[1].url, "http://100.64.0.10:11435");
}

#[test]
fn readme_license_and_hygiene_checks() {
    let readme = fs::read_to_string(repo_root().join("README.md")).expect("read README.md");
    assert!(
        !readme.contains("HANDOFF.md"),
        "README.md must not reference HANDOFF.md"
    );
    assert!(
        readme.contains("MIT + NO CLAUDE License") && readme.contains("MITNC-1.0"),
        "README.md must accurately state MIT + NO CLAUDE License (MITNC-1.0)"
    );
    assert!(
        !readme.contains("sk-"),
        "README.md must not contain API key prefixes"
    );
}
