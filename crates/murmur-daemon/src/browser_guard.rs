#![forbid(unsafe_code)]

//! Decides which web pages may talk to the daemon.
//!
//! Browsers let any page send requests to `localhost`, so without this check any site the user
//! visits could spend model credits or read stored traces. The guard runs in front of every
//! route, including the WebSocket stream, which CORS does not cover. Clients that are not
//! browsers send no `Origin` header and are unaffected.

use std::collections::HashSet;
use std::sync::Arc;

use axum::Json;
use axum::extract::{Request, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use tower_http::cors::{AllowHeaders, AllowMethods, AllowOrigin, CorsLayer, ExposeHeaders};
use tracing::warn;

use crate::api::{OptionalPeerAddr, is_loopback_origin};

/// Web origins allowed to call the daemon, in addition to loopback ones.
#[derive(Debug, Default)]
pub(crate) struct BrowserPolicy {
    origins: HashSet<String>,
    hosts: HashSet<String>,
}

impl BrowserPolicy {
    /// Builds the policy from the `allowed_origins` setting, skipping entries that are not an
    /// exact `http(s)://host[:port]` origin.
    pub(crate) fn new(allowed_origins: &[String]) -> Self {
        let mut policy = Self::default();
        for entry in allowed_origins {
            let parsed = reqwest::Url::parse(entry.trim())
                .ok()
                .filter(|u| matches!(u.scheme(), "http" | "https") && u.path() == "/");
            let Some((url, host)) =
                parsed.and_then(|u| u.host_str().map(str::to_string).map(|h| (u, h)))
            else {
                warn!(%entry, "ignoring invalid allowed_origins entry; expected e.g. https://chat.example.com");
                continue;
            };
            policy.origins.insert(url.origin().ascii_serialization());
            policy.hosts.insert(host);
        }
        policy
    }

    fn allows_origin(&self, origin: &HeaderValue) -> bool {
        origin
            .to_str()
            .is_ok_and(|o| is_loopback_origin(o) || self.origins.contains(o))
    }

    /// Detects DNS rebinding: a site whose own domain resolves to loopback makes same-origin
    /// requests, so the browser may send no `Origin`, but `Host` still carries that domain.
    /// IP addresses and single-label names cannot be used for this.
    fn allows_host(&self, host: &str) -> bool {
        let Ok(url) = reqwest::Url::parse(&format!("http://{}", host.trim())) else {
            return false;
        };
        let Some(name) = url.host_str() else {
            return false;
        };
        let name = name.trim_end_matches('.');
        name.parse::<std::net::Ipv4Addr>().is_ok()
            || name.starts_with('[')
            || !name.contains('.')
            || name.ends_with(".localhost")
            || self.hosts.contains(name)
    }

    fn check(&self, peer_is_remote: bool, headers: &HeaderMap) -> Result<(), &'static str> {
        if let Some(origin) = headers.get(header::ORIGIN)
            && !self.allows_origin(origin)
        {
            return Err("this web origin is not permitted; add it to allowed_origins in config.toml");
        }
        // Other machines may reach this daemon by its DNS name, so only loopback is checked.
        if !peer_is_remote
            && let Some(host) = headers.get(header::HOST)
            && !host.to_str().is_ok_and(|h| self.allows_host(h))
        {
            return Err("this host name is not permitted; add its origin to allowed_origins in config.toml");
        }
        Ok(())
    }
}

/// Middleware that rejects disallowed web pages before any handler runs.
pub(crate) async fn guard(
    State(policy): State<Arc<BrowserPolicy>>,
    peer: OptionalPeerAddr,
    request: Request,
    next: Next,
) -> Response {
    match policy.check(peer.is_remote(), request.headers()) {
        Ok(()) => next.run(request).await,
        Err(error) => (
            StatusCode::FORBIDDEN,
            Json(serde_json::json!({ "ok": false, "error": error })),
        )
            .into_response(),
    }
}

/// CORS headers that let the allowed origins read responses.
pub(crate) fn cors_layer(policy: Arc<BrowserPolicy>) -> CorsLayer {
    CorsLayer::new()
        .allow_origin(AllowOrigin::predicate(move |origin, _| {
            policy.allows_origin(origin)
        }))
        .allow_methods(AllowMethods::mirror_request())
        .allow_headers(AllowHeaders::mirror_request())
        .expose_headers(ExposeHeaders::any())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn policy() -> BrowserPolicy {
        BrowserPolicy::new(&[
            "https://chat.example.com/".to_string(),
            "HTTP://Lab.Example.com:8080".to_string(),
            "*".to_string(),
            "chat.example.org".to_string(),
            "https://example.net/path".to_string(),
        ])
    }

    #[test]
    fn only_loopback_and_exact_configured_origins_are_allowed() {
        let p = policy();
        for origin in [
            "http://localhost:3000",
            "http://127.0.0.1:11435",
            "https://chat.example.com",
            "http://lab.example.com:8080",
        ] {
            assert!(p.allows_origin(&HeaderValue::from_static(origin)), "{origin}");
        }
        for origin in [
            "http://chat.example.com",
            "https://chat.example.com:8443",
            "https://sub.chat.example.com",
            "https://chat.example.com.evil.example",
            "http://lab.example.com",
            "https://example.net",
            "https://evil.example",
            "http://localhost.evil.example",
            "null",
            "",
        ] {
            assert!(!p.allows_origin(&HeaderValue::from_static(origin)), "{origin}");
        }
    }

    #[test]
    fn rebinding_host_names_are_rejected_for_loopback_peers_only() {
        let p = policy();
        for host in [
            "localhost:11435",
            "127.0.0.1:11435",
            "[::1]:11435",
            "192.168.1.5:11435",
            "gpu-box:11435",
            "murmur.localhost:11435",
            "chat.example.com",
        ] {
            assert!(p.allows_host(host), "{host}");
        }
        for host in ["evil.example:11435", "127.0.0.1.evil.example", "evil.example.", ""] {
            assert!(!p.allows_host(host), "{host}");
        }

        let mut headers = HeaderMap::new();
        headers.insert(header::HOST, HeaderValue::from_static("gpu.lan.example:11435"));
        assert!(p.check(true, &headers).is_ok());
        assert!(p.check(false, &headers).is_err());
    }
}
