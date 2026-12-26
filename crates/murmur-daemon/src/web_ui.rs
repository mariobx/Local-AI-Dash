#![forbid(unsafe_code)]

//! Serves the browser build of the GUI, embedded at compile time.

use std::sync::Arc;

use axum::Router;
use axum::http::header;
use axum::response::{IntoResponse, Redirect};
use axum::routing::get;

use crate::state::DaemonState;

/// Scripts and connections are limited to this daemon, and no other site may
/// embed the page, since its buttons can run commands.
const CSP: &str = "default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; \
                   style-src 'self' 'unsafe-inline'; img-src 'self' data:; \
                   object-src 'none'; base-uri 'none'; frame-ancestors 'none'";

fn file(content_type: &'static str, gzipped: &'static [u8]) -> impl IntoResponse {
    (
        [
            (header::CONTENT_TYPE, content_type),
            (header::CONTENT_ENCODING, "gzip"),
            (header::CACHE_CONTROL, "no-cache"),
            (header::CONTENT_SECURITY_POLICY, CSP),
            (header::X_CONTENT_TYPE_OPTIONS, "nosniff"),
        ],
        gzipped,
    )
}

macro_rules! dist {
    ($name:literal) => {
        include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/web-dist/", $name, ".gz"))
    };
}

pub(crate) fn router() -> Router<Arc<DaemonState>> {
    Router::new()
        .route("/app", get(|| async { Redirect::permanent("/app/") }))
        .route(
            "/app/",
            get(|| async { file("text/html; charset=utf-8", dist!("index.html")) }),
        )
        .route(
            "/app/start.js",
            get(|| async { file("text/javascript", dist!("start.js")) }),
        )
        .route(
            "/app/murmur-web.js",
            get(|| async { file("text/javascript", dist!("murmur-web.js")) }),
        )
        .route(
            "/app/murmur-web_bg.wasm",
            get(|| async { file("application/wasm", dist!("murmur-web_bg.wasm")) }),
        )
}
