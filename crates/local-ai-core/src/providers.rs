#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

use crate::config::{AppConfig, RemoteProtocol};

/// Built-in BYOK (Bring Your Own Key) provider preset.
/// Stores ONLY official public URLs and environment-variable names — NEVER raw API keys.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProviderPreset {
    pub id: String,
    pub label: String,
    pub default_url: String,
    pub protocol: RemoteProtocol,
    /// Ordered candidate environment-variable names (first detected wins in UI quick-add).
    pub env_keys: Vec<String>,
    pub category: String,
    pub description: String,
}

/// Live status of a provider preset evaluated against the host environment / `hermes_env_path`
/// and `config.toml` (reports presence booleans only — NEVER exposes raw key values).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProviderStatusEntry {
    pub preset: ProviderPreset,
    pub detected_env_key: Option<String>,
    pub key_detected: bool,
    pub configured: bool,
}

/// One-line copyable SDK integration snippet for plugging external tools into Local-AI-Dash.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SdkConnectSnippet {
    pub name: String,
    pub protocol: String,
    pub env_hint: String,
}

/// Response returned by `GET /api/v1/providers`.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ProvidersResponse {
    pub gateway_base_url: String,
    pub providers: Vec<ProviderStatusEntry>,
    pub sdk_snippets: Vec<SdkConnectSnippet>,
}

/// Returns the built-in catalog of official OpenAI-compatible, Anthropic, Gemini, and
/// aggregator gateway presets.
pub fn default_provider_presets() -> Vec<ProviderPreset> {
    vec![
        ProviderPreset {
            id: "kimi".to_string(),
            label: "Kimi Coding".to_string(),
            default_url: "https://api.kimi.ai/coding/v1".to_string(),
            protocol: RemoteProtocol::OpenAi,
            env_keys: vec!["KIMI_API_KEY".to_string()],
            category: "Frontier".to_string(),
            description: "Kimi Coding Plan (OpenAI-compatible chat completions)".to_string(),
        },
        ProviderPreset {
            id: "moonshot".to_string(),
            label: "Moonshot / Kimi API".to_string(),
            default_url: "https://api.moonshot.ai/v1".to_string(),
            protocol: RemoteProtocol::OpenAi,
            env_keys: vec!["MOONSHOT_API_KEY".to_string(), "KIMI_API_KEY".to_string()],
            category: "Frontier".to_string(),
            description: "Moonshot global OpenAI-compatible API".to_string(),
        },
        ProviderPreset {
            id: "gemini".to_string(),
            label: "Google Gemini".to_string(),
            default_url: "https://generativelanguage.googleapis.com/v1beta/openai".to_string(),
            protocol: RemoteProtocol::OpenAi,
            env_keys: vec!["GEMINI_API_KEY".to_string(), "GOOGLE_API_KEY".to_string()],
            category: "Frontier".to_string(),
            description: "Google AI Studio official OpenAI-compatible + native Gemini bridge"
                .to_string(),
        },
        ProviderPreset {
            id: "anthropic".to_string(),
            label: "Anthropic Claude".to_string(),
            default_url: "https://api.anthropic.com".to_string(),
            protocol: RemoteProtocol::Anthropic,
            env_keys: vec!["ANTHROPIC_API_KEY".to_string()],
            category: "Frontier".to_string(),
            description: "Native Anthropic Messages API (/v1/messages + OpenAI translation)"
                .to_string(),
        },
        ProviderPreset {
            id: "openai".to_string(),
            label: "OpenAI".to_string(),
            default_url: "https://api.openai.com/v1".to_string(),
            protocol: RemoteProtocol::OpenAi,
            env_keys: vec!["OPENAI_API_KEY".to_string()],
            category: "Frontier".to_string(),
            description: "OpenAI Chat Completions & Responses API".to_string(),
        },
        ProviderPreset {
            id: "openrouter".to_string(),
            label: "OpenRouter".to_string(),
            default_url: "https://openrouter.ai/api/v1".to_string(),
            protocol: RemoteProtocol::OpenAi,
            env_keys: vec!["OPENROUTER_API_KEY".to_string()],
            category: "Aggregator".to_string(),
            description: "Single key -> 300+ models (Claude, Gemini, GPT, Kimi, DeepSeek)"
                .to_string(),
        },
        ProviderPreset {
            id: "deepseek".to_string(),
            label: "DeepSeek".to_string(),
            default_url: "https://api.deepseek.com/v1".to_string(),
            protocol: RemoteProtocol::OpenAi,
            env_keys: vec!["DEEPSEEK_API_KEY".to_string()],
            category: "Frontier".to_string(),
            description: "DeepSeek OpenAI-compatible reasoning & chat API".to_string(),
        },
        ProviderPreset {
            id: "groq".to_string(),
            label: "Groq".to_string(),
            default_url: "https://api.groq.com/openai/v1".to_string(),
            protocol: RemoteProtocol::OpenAi,
            env_keys: vec!["GROQ_API_KEY".to_string()],
            category: "Fast Inference".to_string(),
            description: "Groq ultra-low-latency OpenAI-compatible API".to_string(),
        },
        ProviderPreset {
            id: "xai".to_string(),
            label: "xAI / Grok".to_string(),
            default_url: "https://api.x.ai/v1".to_string(),
            protocol: RemoteProtocol::OpenAi,
            env_keys: vec!["XAI_API_KEY".to_string()],
            category: "Frontier".to_string(),
            description: "xAI Grok OpenAI-compatible API".to_string(),
        },
        ProviderPreset {
            id: "mistral".to_string(),
            label: "Mistral AI".to_string(),
            default_url: "https://api.mistral.ai/v1".to_string(),
            protocol: RemoteProtocol::OpenAi,
            env_keys: vec!["MISTRAL_API_KEY".to_string()],
            category: "Frontier".to_string(),
            description: "Mistral official OpenAI-compatible API".to_string(),
        },
        ProviderPreset {
            id: "together".to_string(),
            label: "Together AI".to_string(),
            default_url: "https://api.together.xyz/v1".to_string(),
            protocol: RemoteProtocol::OpenAi,
            env_keys: vec!["TOGETHER_API_KEY".to_string()],
            category: "Fast Inference".to_string(),
            description: "Together open-weights OpenAI-compatible API".to_string(),
        },
        ProviderPreset {
            id: "fireworks".to_string(),
            label: "Fireworks AI".to_string(),
            default_url: "https://api.fireworks.ai/inference/v1".to_string(),
            protocol: RemoteProtocol::OpenAi,
            env_keys: vec!["FIREWORKS_API_KEY".to_string()],
            category: "Fast Inference".to_string(),
            description: "Fireworks OpenAI-compatible inference API".to_string(),
        },
        ProviderPreset {
            id: "cerebras".to_string(),
            label: "Cerebras".to_string(),
            default_url: "https://api.cerebras.ai/v1".to_string(),
            protocol: RemoteProtocol::OpenAi,
            env_keys: vec!["CEREBRAS_API_KEY".to_string()],
            category: "Fast Inference".to_string(),
            description: "Cerebras wafer-scale OpenAI-compatible API".to_string(),
        },
        ProviderPreset {
            id: "litellm".to_string(),
            label: "LiteLLM / Bifrost".to_string(),
            default_url: "http://127.0.0.1:4000/v1".to_string(),
            protocol: RemoteProtocol::OpenAi,
            env_keys: vec!["LITELLM_API_KEY".to_string()],
            category: "Gateway".to_string(),
            description: "Delegate to a local LiteLLM Proxy or Bifrost AI Gateway".to_string(),
        },
    ]
}

/// Builds copy-ready SDK connection snippets targeting the given Local-AI-Dash base URL.
pub fn default_sdk_snippets(gateway_base_url: &str) -> Vec<SdkConnectSnippet> {
    let base = gateway_base_url.trim_end_matches('/');
    vec![
        SdkConnectSnippet {
            name: "Claude Code / Anthropic SDK".to_string(),
            protocol: "POST /v1/messages".to_string(),
            env_hint: format!("ANTHROPIC_BASE_URL={base} ANTHROPIC_API_KEY=local"),
        },
        SdkConnectSnippet {
            name: "OpenAI / Codex / Agents SDK / DSPy / LangChain".to_string(),
            protocol: "POST /v1/chat/completions & /v1/responses".to_string(),
            env_hint: format!("OPENAI_BASE_URL={base}/v1 OPENAI_API_KEY=local"),
        },
        SdkConnectSnippet {
            name: "Google GenAI SDK (google-genai)".to_string(),
            protocol: "POST /v1beta/models/{model}:generateContent".to_string(),
            env_hint: format!("http_options={{\"base_url\": \"{base}\"}}"),
        },
        SdkConnectSnippet {
            name: "OpenTelemetry / Phoenix / LangGraph".to_string(),
            protocol: "POST /v1/traces".to_string(),
            env_hint: format!("PHOENIX_COLLECTOR_ENDPOINT={base}"),
        },
        SdkConnectSnippet {
            name: "Custom Orchestrator -> Hive Mind".to_string(),
            protocol: "X-Hive-* headers / POST /api/v1/hive/events".to_string(),
            env_hint: format!("curl -X POST {base}/api/v1/hive/events -d '{{\"orchestrator\":\"MyAgent\",\"goal\":\"...\"}}'"),
        },
    ]
}

/// Evaluates all built-in provider presets against `config` without ever returning secret values.
pub fn evaluate_provider_statuses(config: &AppConfig, gateway_base_url: &str) -> ProvidersResponse {
    let effective_nodes = config.effective_remote_nodes();
    let providers = default_provider_presets()
        .into_iter()
        .map(|preset| {
            let detected_env_key = preset
                .env_keys
                .iter()
                .find(|key| config.resolve_env_secret(key).is_some())
                .cloned();
            let key_detected = detected_env_key.is_some();
            let configured = effective_nodes.iter().any(|rn| {
                rn.name.eq_ignore_ascii_case(&preset.id)
                    || rn
                        .api_base_url()
                        .eq_ignore_ascii_case(preset.default_url.trim_end_matches("/v1").trim_end_matches('/'))
            });
            ProviderStatusEntry {
                preset,
                detected_env_key,
                key_detected,
                configured,
            }
        })
        .collect();

    ProvidersResponse {
        gateway_base_url: gateway_base_url.trim_end_matches('/').to_string(),
        providers,
        sdk_snippets: default_sdk_snippets(gateway_base_url),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn provider_presets_detect_env_keys_from_hermes_env_without_exposing_values() {
        let dir = tempfile::tempdir().expect("tmp");
        let env_file = dir.path().join(".env");
        fs::write(
            &env_file,
            "KIMI_API_KEY=dummy-kimi-token-value\nGOOGLE_API_KEY=dummy-gem-token-value\n",
        )
        .expect("write env");

        let cfg = AppConfig {
            hermes_env_path: env_file,
            ..Default::default()
        };
        let resp = evaluate_provider_statuses(&cfg, "http://127.0.0.1:11435");
        let json = serde_json::to_string(&resp).expect("serialize");
        assert!(!json.contains("dummy-kimi-token-value"));
        assert!(!json.contains("dummy-gem-token-value"));

        let kimi = resp
            .providers
            .iter()
            .find(|p| p.preset.id == "kimi")
            .expect("kimi preset");
        assert!(kimi.key_detected);
        assert_eq!(kimi.detected_env_key.as_deref(), Some("KIMI_API_KEY"));

        let gemini = resp
            .providers
            .iter()
            .find(|p| p.preset.id == "gemini")
            .expect("gemini preset");
        assert!(gemini.key_detected);
        assert_eq!(gemini.detected_env_key.as_deref(), Some("GOOGLE_API_KEY"));
        assert!(resp.sdk_snippets.len() >= 4);
    }
}
