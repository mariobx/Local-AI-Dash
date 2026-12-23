#![forbid(unsafe_code)]

use local_ai_core::AppConfig;
use local_ai_gui::DashApp;
use rust_glass::{Options, run};

fn main() -> Result<(), String> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let cfg = match AppConfig::load_or_default(None) {
        Ok(cfg) => cfg,
        Err(err) => {
            tracing::warn!("Failed to load config, falling back to defaults: {err}");
            AppConfig::default()
        }
    };

    let options = Options {
        title: "Local AI Dash".into(),
        size: (1280.0, 820.0),
        min_size: (960.0, 640.0),
        ..Default::default()
    };

    run(options, DashApp::new(cfg))
}
