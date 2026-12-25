#![forbid(unsafe_code)]

pub mod api;
pub mod backends;
pub mod benchmark;
pub mod cli_bridge;
pub mod google_auth;
pub mod harness_connect;
pub mod hooks;
pub mod mcp;
pub mod onboarding;
pub mod orchestrator;
pub mod otlp;
pub mod router;
pub mod sdk_bridge;
pub mod state;
pub mod task_runner;
pub mod wakelock;

use std::sync::Arc;

use axum::Router;
use axum::routing::{get, post};
use tower_http::cors::CorsLayer;

pub use state::{DaemonState, spawn_sampler_task};

pub fn build_router(state: Arc<DaemonState>) -> Router {
    Router::new()
        .route("/mcp", get(mcp::mcp_get_handler).post(mcp::mcp_post_handler))
        .route("/api/v1/hooks/antigravity", post(hooks::antigravity_hook))
        .route("/api/v1/hooks/claude-code", post(hooks::claude_code_hook))
        .route("/api/v1/hooks/kimi", post(hooks::kimi_hook))
        .route("/api/v1/hooks/codex", post(hooks::codex_hook))
        .route("/api/v1/hooks/cursor", post(hooks::cursor_hook))
        .route("/api/v1/hooks/hermes", post(hooks::hermes_hook))
        .route("/api/v1/hooks/generic", post(hooks::generic_hook))
        .merge(router::router())
        .merge(api::router())
        .layer(CorsLayer::permissive())
        .with_state(state)
}
