use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::error::{CoreError, CoreResult};
use crate::models::ModelRegistryEntry;

/// Wrapper for sensitive values such as API keys.
///
/// Always redacts its contents in `Debug` and `Display` output and intentionally
/// does not implement `Serialize` so secrets cannot accidentally be emitted in
/// TOML/JSON responses or logs.
#[derive(Clone, PartialEq, Eq)]
pub struct SecretString(String);

impl SecretString {
    pub fn new(value: impl Into<String>) -> Self {
        Self(value.into())
    }

    pub fn expose(&self) -> &str {
        &self.0
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl fmt::Debug for SecretString {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("SecretString([REDACTED])")
    }
}

impl fmt::Display for SecretString {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("[REDACTED]")
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum WakeLockMode {
    Always,
    OnInference,
    Off,
}

impl fmt::Display for WakeLockMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            Self::Always => "always",
            Self::OnInference => "on-inference",
            Self::Off => "off",
        };
        f.write_str(s)
    }
}

impl FromStr for WakeLockMode {
    type Err = CoreError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "always" => Ok(Self::Always),
            "on-inference" | "on_inference" | "inference" => Ok(Self::OnInference),
            "off" | "disabled" | "none" => Ok(Self::Off),
            other => Err(CoreError::InvalidConfig(format!(
                "invalid wake_lock mode '{other}' (expected: always, on-inference, off)"
            ))),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemoteNode {
    pub name: String,
    pub url: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct BackendConfig {
    pub unsloth_url: String,
    pub llama_server_url: String,
    pub strata_url: String,
    pub ollama_url: String,
}

impl Default for BackendConfig {
    fn default() -> Self {
        Self {
            unsloth_url: "http://127.0.0.1:8888".to_string(),
            llama_server_url: "http://127.0.0.1:8080".to_string(),
            strata_url: "http://127.0.0.1:11436".to_string(),
            ollama_url: "http://127.0.0.1:11434".to_string(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct StorageConfig {
    pub db_path: PathBuf,
    pub benchmarks_path: PathBuf,
    pub raw_retention_days: u32,
    pub rollup_retention_days: u32,
}

impl Default for StorageConfig {
    fn default() -> Self {
        let base = dirs::data_local_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join("local-ai-dash");
        Self {
            db_path: base.join("telemetry_history.sqlite3"),
            benchmarks_path: base.join("model_benchmarks.json"),
            raw_retention_days: 7,
            rollup_retention_days: 365,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct UiConfig {
    pub accent_preset: String,
    pub reduce_transparency: bool,
    pub reduce_motion: bool,
    pub glass_tint: f32,
}

impl Default for UiConfig {
    fn default() -> Self {
        Self {
            accent_preset: "oled".to_string(),
            reduce_transparency: false,
            reduce_motion: false,
            glass_tint: 0.35,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    pub host: String,
    pub port: u16,
    pub backends: BackendConfig,
    pub models_dir: Option<PathBuf>,
    pub hermes_env_path: PathBuf,
    pub wake_lock: Option<WakeLockMode>,
    pub otlp_traces_endpoint: Option<String>,
    pub otlp_project_name: String,
    pub remote_nodes: Vec<RemoteNode>,
    pub storage: StorageConfig,
    pub ui: UiConfig,
    pub custom_aliases: Vec<ModelRegistryEntry>,
}

impl Default for AppConfig {
    fn default() -> Self {
        let hermes_env_path = dirs::home_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join(".hermes")
            .join(".env");
        Self {
            host: "0.0.0.0".to_string(),
            port: 11435,
            backends: BackendConfig::default(),
            models_dir: None,
            hermes_env_path,
            wake_lock: None,
            otlp_traces_endpoint: None,
            otlp_project_name: "local-ai-dash".to_string(),
            remote_nodes: Vec::new(),
            storage: StorageConfig::default(),
            ui: UiConfig::default(),
            custom_aliases: Vec::new(),
        }
    }
}

fn trim_trailing_slashes(url: &str) -> String {
    url.trim().trim_end_matches('/').to_string()
}

fn first_nonempty_env<F>(get_env: &F, primary: &str, fallback: Option<&str>) -> Option<String>
where
    F: Fn(&str) -> Option<String>,
{
    for key in std::iter::once(primary).chain(fallback) {
        if let Some(val) = get_env(key) {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    None
}

impl AppConfig {
    pub fn default_config_path() -> PathBuf {
        dirs::config_dir()
            .unwrap_or_else(|| PathBuf::from(".config"))
            .join("local-ai-dash")
            .join("config.toml")
    }

    pub fn normalize(&mut self) {
        self.host = self.host.trim().to_string();
        self.backends.unsloth_url = trim_trailing_slashes(&self.backends.unsloth_url);
        self.backends.llama_server_url = trim_trailing_slashes(&self.backends.llama_server_url);
        self.backends.strata_url = trim_trailing_slashes(&self.backends.strata_url);
        self.backends.ollama_url = trim_trailing_slashes(&self.backends.ollama_url);
        self.otlp_traces_endpoint = self
            .otlp_traces_endpoint
            .take()
            .map(|url| trim_trailing_slashes(&url))
            .filter(|url| !url.is_empty());
        let project = self.otlp_project_name.trim().to_string();
        self.otlp_project_name = if project.is_empty() {
            "local-ai-dash".to_string()
        } else {
            project
        };
        for node in &mut self.remote_nodes {
            node.name = node.name.trim().to_string();
            node.url = trim_trailing_slashes(&node.url);
        }
    }

    pub fn load_or_default(path: Option<&Path>) -> CoreResult<Self> {
        let cfg_path = path
            .map(Path::to_path_buf)
            .unwrap_or_else(Self::default_config_path);
        let mut cfg = if cfg_path.is_file() {
            let raw = fs::read_to_string(&cfg_path)?;
            toml::from_str::<Self>(&raw)?
        } else {
            Self::default()
        };
        cfg.apply_env_with(|key| std::env::var(key).ok())?;
        cfg.normalize();
        Ok(cfg)
    }

    pub fn apply_env_with<F>(&mut self, get_env: F) -> CoreResult<()>
    where
        F: Fn(&str) -> Option<String>,
    {
        if let Some(host) = first_nonempty_env(&get_env, "LOCAL_AI_HOST", None) {
            self.host = host;
        }
        if let Some(port_s) = first_nonempty_env(&get_env, "LOCAL_AI_PORT", None) {
            let port = port_s.parse::<u16>().map_err(|_| {
                CoreError::InvalidConfig(format!("invalid port value '{port_s}' in env"))
            })?;
            if port == 0 {
                return Err(CoreError::InvalidConfig(
                    "port must be between 1 and 65535".to_string(),
                ));
            }
            self.port = port;
        }
        if let Some(url) = first_nonempty_env(&get_env, "UNSLOTH_URL", None) {
            self.backends.unsloth_url = url;
        }
        if let Some(url) = first_nonempty_env(&get_env, "LLAMA_SERVER_URL", None) {
            self.backends.llama_server_url = url;
        }
        if let Some(url) = first_nonempty_env(&get_env, "STRATA_URL", None) {
            self.backends.strata_url = url;
        }
        if let Some(url) = first_nonempty_env(&get_env, "OLLAMA_URL", None) {
            self.backends.ollama_url = url;
        }
        if let Some(dir) = first_nonempty_env(&get_env, "MODELS_DIR", None) {
            self.models_dir = Some(PathBuf::from(dir));
        }
        if let Some(db_path) = first_nonempty_env(&get_env, "LOCAL_AI_DB_PATH", None) {
            self.storage.db_path = PathBuf::from(db_path);
        }
        if let Some(bench_path) = first_nonempty_env(&get_env, "LOCAL_AI_BENCHMARKS_PATH", None) {
            self.storage.benchmarks_path = PathBuf::from(bench_path);
        }
        if let Some(env_path) = first_nonempty_env(&get_env, "LOCAL_AI_HERMES_ENV", None) {
            self.hermes_env_path = PathBuf::from(env_path);
        }
        if let Some(wl) = first_nonempty_env(&get_env, "LOCAL_AI_WAKE_LOCK", None) {
            self.wake_lock = Some(wl.parse::<WakeLockMode>()?);
        }
        if let Some(ep) = first_nonempty_env(&get_env, "LOCAL_AI_OTLP_ENDPOINT", None) {
            self.otlp_traces_endpoint = Some(ep);
        }
        if let Some(proj) = first_nonempty_env(&get_env, "LOCAL_AI_OTLP_PROJECT", None) {
            self.otlp_project_name = proj;
        }
        self.normalize();
        Ok(())
    }

    pub fn save(&self, path: &Path) -> CoreResult<()> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let body = toml::to_string_pretty(self)?;
        fs::write(path, body)?;
        Ok(())
    }

    pub fn effective_wake_lock_mode(&self, is_laptop: bool) -> WakeLockMode {
        self.wake_lock.unwrap_or({
            if is_laptop {
                WakeLockMode::OnInference
            } else {
                WakeLockMode::Always
            }
        })
    }

    pub fn resolve_unsloth_api_key(&self) -> Option<SecretString> {
        self.resolve_unsloth_api_key_with(|key| std::env::var(key).ok())
    }

    pub fn resolve_unsloth_api_key_with<F>(&self, get_env: F) -> Option<SecretString>
    where
        F: Fn(&str) -> Option<String>,
    {
        if let Some(val) = first_nonempty_env(&get_env, "UNSLOTH_STUDIO_API_KEY", None) {
            return Some(SecretString::new(val));
        }
        parse_env_file_value(&self.hermes_env_path, "UNSLOTH_STUDIO_API_KEY")
            .map(SecretString::new)
    }
}

fn parse_env_file_value(path: &Path, key: &str) -> Option<String> {
    let raw = fs::read_to_string(path).ok()?;
    let prefix = format!("{key}=");
    for raw_line in raw.lines() {
        let mut line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(stripped) = line.strip_prefix("export ") {
            line = stripped.trim();
        }
        if let Some(val_raw) = line.strip_prefix(&prefix) {
            let mut val = val_raw.trim();
            if val.len() >= 2
                && ((val.starts_with('"') && val.ends_with('"'))
                    || (val.starts_with('\'') && val.ends_with('\'')))
            {
                val = &val[1..val.len() - 1];
            }
            let val = val.trim();
            if !val.is_empty() {
                return Some(val.to_string());
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    #[test]
    fn secret_string_redacts_debug_and_display() {
        let secret = SecretString::new("sk-super-secret-value-1234");
        assert_eq!(format!("{secret}"), "[REDACTED]");
        assert_eq!(format!("{secret:?}"), "SecretString([REDACTED])");
        assert!(!format!("{secret:?}").contains("sk-super-secret"));
        assert_eq!(secret.expose(), "sk-super-secret-value-1234");
    }

    #[test]
    fn toml_round_trip_and_partial_deserialize() {
        let dir = tempfile::tempdir().unwrap();
        let cfg_path = dir.path().join("nested").join("config.toml");

        let mut cfg = AppConfig {
            port: 11440,
            models_dir: Some(PathBuf::from("/mnt/models")),
            wake_lock: Some(WakeLockMode::Always),
            ..Default::default()
        };
        cfg.remote_nodes.push(RemoteNode {
            name: "GPU Box".to_string(),
            url: "http://100.64.0.10:11435/".to_string(),
        });
        cfg.normalize();
        cfg.save(&cfg_path).unwrap();

        let loaded = AppConfig::load_or_default(Some(&cfg_path)).unwrap();
        assert_eq!(loaded.port, 11440);
        assert_eq!(loaded.models_dir, Some(PathBuf::from("/mnt/models")));
        assert_eq!(loaded.wake_lock, Some(WakeLockMode::Always));
        assert_eq!(loaded.remote_nodes[0].url, "http://100.64.0.10:11435");

        let partial_path = dir.path().join("partial.toml");
        fs::write(&partial_path, "port = 12345\n").unwrap();
        let partial: AppConfig = toml::from_str(&fs::read_to_string(partial_path).unwrap()).unwrap();
        assert_eq!(partial.port, 12345);
        assert_eq!(partial.host, "0.0.0.0");
        assert_eq!(partial.backends.ollama_url, "http://127.0.0.1:11434");
        assert_eq!(partial.backends.llama_server_url, "http://127.0.0.1:8080");
    }

    #[test]
    fn apply_env_overrides_and_fallbacks() {
        let mut cfg = AppConfig::default();
        let env: HashMap<&str, &str> = HashMap::from([
            ("LOCAL_AI_HOST", "127.0.0.1"),
            ("LOCAL_AI_PORT", "11500"),
            ("UNSLOTH_URL", "http://127.0.0.1:9999/"),
            ("LLAMA_SERVER_URL", "http://127.0.0.1:8088/"),
            ("STRATA_URL", "http://127.0.0.1:11499/"),
            ("OLLAMA_URL", "http://127.0.0.1:11439/"),
            ("MODELS_DIR", "/data/models"),
            ("LOCAL_AI_WAKE_LOCK", "on-inference"),
        ]);
        cfg.apply_env_with(|k| env.get(k).map(|v| (*v).to_string()))
            .unwrap();

        assert_eq!(cfg.host, "127.0.0.1");
        assert_eq!(cfg.port, 11500);
        assert_eq!(cfg.backends.unsloth_url, "http://127.0.0.1:9999");
        assert_eq!(cfg.backends.llama_server_url, "http://127.0.0.1:8088");
        assert_eq!(cfg.backends.strata_url, "http://127.0.0.1:11499");
        assert_eq!(cfg.backends.ollama_url, "http://127.0.0.1:11439");
        assert_eq!(cfg.models_dir, Some(PathBuf::from("/data/models")));
        assert_eq!(cfg.wake_lock, Some(WakeLockMode::OnInference));
    }

    #[test]
    fn apply_env_rejects_invalid_port_and_wake_lock() {
        let mut cfg = AppConfig::default();
        let err = cfg
            .apply_env_with(|k| (k == "LOCAL_AI_PORT").then(|| "0".to_string()))
            .unwrap_err();
        assert!(err.to_string().contains("port"));

        let err = cfg
            .apply_env_with(|k| (k == "LOCAL_AI_WAKE_LOCK").then(|| "maybe".to_string()))
            .unwrap_err();
        assert!(err.to_string().contains("wake_lock"));
    }

    #[test]
    fn resolve_unsloth_api_key_prefers_env_then_dotenv() {
        let dir = tempfile::tempdir().unwrap();
        let env_file = dir.path().join(".env");
        fs::write(
            &env_file,
            "# comment\n\nOTHER=foo\nexport UNSLOTH_STUDIO_API_KEY=\"from-dotenv-secret\"\n",
        )
        .unwrap();

        let cfg = AppConfig {
            hermes_env_path: env_file,
            ..Default::default()
        };

        let from_file = cfg.resolve_unsloth_api_key_with(|_| None).unwrap();
        assert_eq!(from_file.expose(), "from-dotenv-secret");
        assert_eq!(format!("{from_file}"), "[REDACTED]");

        let from_env = cfg
            .resolve_unsloth_api_key_with(|k| {
                (k == "UNSLOTH_STUDIO_API_KEY").then(|| "from-env-secret".to_string())
            })
            .unwrap();
        assert_eq!(from_env.expose(), "from-env-secret");
    }

    #[test]
    fn wake_lock_defaults_depend_on_laptop_flag() {
        let mut cfg = AppConfig::default();
        assert_eq!(
            cfg.effective_wake_lock_mode(true),
            WakeLockMode::OnInference
        );
        assert_eq!(cfg.effective_wake_lock_mode(false), WakeLockMode::Always);

        cfg.wake_lock = Some(WakeLockMode::Off);
        assert_eq!(cfg.effective_wake_lock_mode(true), WakeLockMode::Off);
        assert_eq!(cfg.effective_wake_lock_mode(false), WakeLockMode::Off);
    }

    #[test]
    fn otlp_config_defaults_toml_and_env_overrides() {
        let mut cfg = AppConfig::default();
        assert_eq!(cfg.otlp_traces_endpoint, None);
        assert_eq!(cfg.otlp_project_name, "local-ai-dash");

        let parsed: AppConfig = toml::from_str(
            "otlp_traces_endpoint = \" http://127.0.0.1:6006/v1/traces/ \"\notlp_project_name = \"   \"\n",
        )
        .unwrap();
        let mut parsed = parsed;
        parsed.normalize();
        assert_eq!(
            parsed.otlp_traces_endpoint.as_deref(),
            Some("http://127.0.0.1:6006/v1/traces")
        );
        assert_eq!(parsed.otlp_project_name, "local-ai-dash");

        let env: HashMap<&str, &str> = HashMap::from([
            ("LOCAL_AI_OTLP_ENDPOINT", "http://127.0.0.1:6006/v1/traces/"),
            ("LOCAL_AI_OTLP_PROJECT", "nyx-workers"),
        ]);
        cfg.apply_env_with(|k| env.get(k).map(|v| (*v).to_string()))
            .unwrap();
        assert_eq!(
            cfg.otlp_traces_endpoint.as_deref(),
            Some("http://127.0.0.1:6006/v1/traces")
        );
        assert_eq!(cfg.otlp_project_name, "nyx-workers");

        cfg.otlp_traces_endpoint = Some("   ".to_string());
        cfg.normalize();
        assert_eq!(cfg.otlp_traces_endpoint, None);
    }
}
