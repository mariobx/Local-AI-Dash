#![forbid(unsafe_code)]

use std::process::{Command, Stdio};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use murmur_core::{AppConfig, GCLOUD_ADC_ENV_MARKER, GoogleCloudStatusResponse, GoogleLoginResponse, SecretString};

const GCLOUD_INSTALL_URL: &str = "https://cloud.google.com/sdk/docs/install";
const COLAB_NOTEBOOK_URL: &str =
    "https://colab.research.google.com/github/mariobx/Murmur/blob/main/contrib/colab-serve.ipynb";
const AI_STUDIO_KEY_URL: &str = "https://aistudio.google.com/apikey";
const DEFAULT_VERTEX_REGION: &str = "us-central1";
const ADC_TOKEN_TTL: Duration = Duration::from_secs(45 * 60);

struct CachedAdcToken {
    token: SecretString,
    fetched_at: Instant,
}

static ADC_TOKEN_CACHE: OnceLock<Mutex<Option<CachedAdcToken>>> = OnceLock::new();

fn cache_lock() -> &'static Mutex<Option<CachedAdcToken>> {
    ADC_TOKEN_CACHE.get_or_init(|| Mutex::new(None))
}

fn run_gcloud_capture(args: &[&str]) -> Option<String> {
    let out = Command::new("gcloud")
        .args(args)
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if text.is_empty() || text == "(unset)" {
        None
    } else {
        Some(text)
    }
}

/// Checks whether the official Google Cloud CLI (`gcloud`) is installed on PATH.
pub fn is_gcloud_installed() -> bool {
    Command::new("gcloud")
        .arg("--version")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

/// Resolves a fresh OAuth2 access token from official `gcloud auth application-default
/// print-access-token`, cached in memory for 45 minutes (never written to disk or logged).
pub fn resolve_gcloud_adc_token() -> Option<SecretString> {
    if let Ok(guard) = cache_lock().lock()
        && let Some(ref cached) = *guard
        && cached.fetched_at.elapsed() < ADC_TOKEN_TTL
    {
        return Some(cached.token.clone());
    }

    let raw = run_gcloud_capture(&["auth", "application-default", "print-access-token"])?;
    let secret = SecretString::new(raw);
    if let Ok(mut guard) = cache_lock().lock() {
        *guard = Some(CachedAdcToken {
            token: secret.clone(),
            fetched_at: Instant::now(),
        });
    }
    Some(secret)
}

/// Resolves an endpoint API key from either official Google `GCLOUD_ADC` OAuth2 credentials
/// or standard environment / `secrets.env` variables.
pub fn resolve_node_api_key(config: &AppConfig, env_key: &str) -> Option<SecretString> {
    let trimmed = env_key.trim();
    if trimmed.eq_ignore_ascii_case(GCLOUD_ADC_ENV_MARKER) {
        return resolve_gcloud_adc_token();
    }
    config.resolve_env_secret(trimmed)
}

/// Computes the official Vertex AI OpenAI-compatible chat completions base URL for a GCP project/region.
pub fn build_vertex_openai_url(project_id: &str, region: &str) -> String {
    let r = if region.trim().is_empty() {
        DEFAULT_VERTEX_REGION
    } else {
        region.trim()
    };
    format!(
        "https://{r}-aiplatform.googleapis.com/v1beta1/projects/{}/locations/{r}/endpoints/openapi",
        project_id.trim()
    )
}

/// Probes official Google Cloud CLI (`gcloud` ADC), Google AI Studio API key status,
/// and local Google Colab GPU tunnel availability (`127.0.0.1:8000`).
pub async fn probe_google_cloud_status(
    http: &reqwest::Client,
    config: &AppConfig,
) -> GoogleCloudStatusResponse {
    let ai_studio_key_set = config.resolve_env_secret("GEMINI_API_KEY").is_some()
        || config.resolve_env_secret("GOOGLE_API_KEY").is_some();

    let colab_local_online = http
        .get("http://127.0.0.1:8000/v1/models")
        .timeout(Duration::from_millis(900))
        .send()
        .await
        .is_ok_and(|r| r.status().is_success());

    let gcloud_info = tokio::task::spawn_blocking(|| {
        if !is_gcloud_installed() {
            return (false, false, None, None, DEFAULT_VERTEX_REGION.to_string());
        }
        let account = run_gcloud_capture(&[
            "auth",
            "list",
            "--filter=status:ACTIVE",
            "--format=value(account)",
        ])
        .and_then(|s| s.lines().next().map(str::trim).map(str::to_string));
        let project_id = run_gcloud_capture(&["config", "get-value", "project"]);
        let region = run_gcloud_capture(&["config", "get-value", "ai/region"])
            .or_else(|| run_gcloud_capture(&["config", "get-value", "compute/region"]))
            .unwrap_or_else(|| DEFAULT_VERTEX_REGION.to_string());
        let authenticated = resolve_gcloud_adc_token().is_some();
        (true, authenticated, account, project_id, region)
    })
    .await
    .unwrap_or((false, false, None, None, DEFAULT_VERTEX_REGION.to_string()));

    let (gcloud_installed, authenticated, account, project_id, region) = gcloud_info;
    let vertex_openai_url = project_id
        .as_deref()
        .map(|pid| build_vertex_openai_url(pid, &region));

    GoogleCloudStatusResponse {
        gcloud_installed,
        authenticated,
        account,
        project_id,
        region,
        vertex_openai_url,
        colab_notebook_url: COLAB_NOTEBOOK_URL.to_string(),
        colab_local_online,
        ai_studio_key_set,
        ai_studio_key_url: AI_STUDIO_KEY_URL.to_string(),
        gcloud_install_url: GCLOUD_INSTALL_URL.to_string(),
    }
}

/// Launches the official browser-based `gcloud auth application-default login` flow.
/// Never stores or logs OAuth tokens; delegates credential handling strictly to Google's CLI.
pub fn trigger_gcloud_adc_login() -> GoogleLoginResponse {
    if !is_gcloud_installed() {
        return GoogleLoginResponse {
            ok: false,
            started: false,
            message: "Google Cloud CLI (gcloud) is not installed yet — click Install gcloud to set it up.".to_string(),
            install_url: Some(GCLOUD_INSTALL_URL.to_string()),
        };
    }

    // Clear stale cached token before starting fresh login.
    if let Ok(mut guard) = cache_lock().lock() {
        *guard = None;
    }

    match Command::new("gcloud")
        .args(["auth", "application-default", "login"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
    {
        Ok(_) => GoogleLoginResponse {
            ok: true,
            started: true,
            message: "Opened official Google sign-in in your browser. Complete login, then click Re-check.".to_string(),
            install_url: None,
        },
        Err(err) => GoogleLoginResponse {
            ok: false,
            started: false,
            message: format!("Could not launch gcloud login: {err}"),
            install_url: Some(GCLOUD_INSTALL_URL.to_string()),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vertex_openai_url_formats_project_and_default_region() {
        assert_eq!(
            build_vertex_openai_url("my-gcp-proj", ""),
            "https://us-central1-aiplatform.googleapis.com/v1beta1/projects/my-gcp-proj/locations/us-central1/endpoints/openapi"
        );
        assert_eq!(
            build_vertex_openai_url("my-gcp-proj", "europe-west4"),
            "https://europe-west4-aiplatform.googleapis.com/v1beta1/projects/my-gcp-proj/locations/europe-west4/endpoints/openapi"
        );
    }
}
