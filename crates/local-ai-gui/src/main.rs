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

    let mut app = DashApp::new(cfg);
    let args: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < args.len() {
        let arg = args[i].as_str();
        let tab_val = if let Some(rest) = arg.strip_prefix("--tab=") {
            Some(rest)
        } else if arg == "--tab" && i + 1 < args.len() {
            i += 1;
            Some(args[i].as_str())
        } else {
            None
        };
        if let Some(tab) = tab_val {
            match tab.trim().to_ascii_lowercase().as_str() {
                "slots" | "0" => app.set_tab(0),
                "hive" | "hivemind" | "hive-mind" | "peek" | "1" => {
                    app.set_tab(1);
                    app.set_peek_hive_mode(true);
                }
                "reader" | "peek-reader" => {
                    app.set_tab(1);
                    app.set_peek_hive_mode(false);
                }
                "performance" | "perf" | "2" => app.set_tab(2),
                "models" | "settings" | "providers" | "3" => app.set_tab(3),
                "benchmarks" | "bench" | "4" => app.set_tab(4),
                "traces" | "5" => app.set_tab(5),
                _ => {}
            }
        }
        i += 1;
    }

    let options = Options {
        title: "Local AI Dash".into(),
        size: (1280.0, 820.0),
        min_size: (960.0, 640.0),
        ..Default::default()
    };

    run(options, app)
}
