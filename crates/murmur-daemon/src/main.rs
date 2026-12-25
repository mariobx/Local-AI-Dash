#![forbid(unsafe_code)]

use std::future::IntoFuture;
use std::sync::Arc;
use std::time::Duration;

use murmur_core::{AppConfig, TelemetryCollector, TelemetryStore};
use murmur_daemon::{DaemonState, build_router, spawn_sampler_task};
use tokio::net::TcpListener;
use tokio::sync::watch;
use tracing::{info, warn};
use tracing_subscriber::EnvFilter;

// Cap Tokio workers to 6 instead of spawning one per logical core (32+ on Strix Halo),
// preventing glibc multi-arena RSS proliferation while keeping async I/O throughput high.
#[tokio::main(worker_threads = 6)]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    tracing_subscriber::fmt().with_env_filter(filter).init();

    let config_path = AppConfig::default_config_path();
    let config = AppConfig::load_or_default(Some(&config_path))?;
    let collector = TelemetryCollector::new();
    let profile = collector.host_profile().clone();
    let wake_mode = config.effective_wake_lock_mode(profile.is_laptop);

    let mut store = TelemetryStore::open(&config.storage.db_path)?;
    if config.storage.benchmarks_path.is_file() {
        let existing_count = store.list_benchmarks().map(|v| v.len()).unwrap_or(0);
        if existing_count == 0 {
            match store.import_benchmarks_json(&config.storage.benchmarks_path) {
                Ok(n) => info!(
                    count = n,
                    path = %config.storage.benchmarks_path.display(),
                    "imported existing benchmarks JSON into SQLite store"
                ),
                Err(err) => warn!(
                    error = %err,
                    path = %config.storage.benchmarks_path.display(),
                    "failed to import benchmarks JSON; continuing"
                ),
            }
        }
    }

    let bind_addr = format!("{}:{}", config.host, config.port);
    let listener = TcpListener::bind(&bind_addr).await?;

    let state = Arc::new(
        DaemonState::new(config.clone(), store, collector).with_config_path(config_path),
    );
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let sampler_handle = spawn_sampler_task(Arc::clone(&state), shutdown_rx.clone()).await;
    let task_runner_handle =
        murmur_daemon::task_runner::spawn_task_runner_task(Arc::clone(&state), shutdown_rx);

    info!(
        listen = %bind_addr,
        hostname = %profile.hostname,
        is_laptop = profile.is_laptop,
        wake_lock = %wake_mode,
        unsloth_url = %config.backends.unsloth_url,
        llama_server_url = %config.backends.llama_server_url,
        strata_url = %config.backends.strata_url,
        ollama_url = %config.backends.ollama_url,
        "murmurd listening"
    );

    let app = build_router(Arc::clone(&state));
    let mut server_shutdown_rx = shutdown_tx.subscribe();
    let server = axum::serve(
        listener,
        app.into_make_service_with_connect_info::<std::net::SocketAddr>(),
    )
    .with_graceful_shutdown(async move {
        let _ = server_shutdown_rx.changed().await;
    })
    .into_future();
    tokio::pin!(server);

    tokio::select! {
        res = &mut server => {
            res?;
        }
        () = shutdown_signal() => {
            info!("shutting down murmurd");
            let _ = shutdown_tx.send(true);
            if tokio::time::timeout(Duration::from_secs(3), &mut server).await.is_err() {
                warn!("HTTP drain timed out after 3s (stale keep-alive sockets); exiting cleanly");
            }
        }
    }

    let _ = shutdown_tx.send(true);
    let _ = sampler_handle.await;
    let _ = task_runner_handle.await;
    state.wake_lock.shutdown().await;
    Ok(())
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };

    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        } else {
            std::future::pending::<()>().await;
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        () = ctrl_c => {}
        () = terminate => {}
    }
}
