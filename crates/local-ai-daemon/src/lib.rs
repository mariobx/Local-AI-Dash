#![forbid(unsafe_code)]

pub mod api;
pub mod backends;
pub mod benchmark;
pub mod otlp;
pub mod router;
pub mod sdk_bridge;
pub mod state;
pub mod wakelock;

use std::sync::Arc;

use axum::Router;
use tower_http::cors::CorsLayer;

pub use state::{DaemonState, spawn_sampler_task};

pub fn build_router(state: Arc<DaemonState>) -> Router {
    Router::new()
        .merge(router::router())
        .merge(api::router())
        .layer(CorsLayer::permissive())
        .with_state(state)
}
