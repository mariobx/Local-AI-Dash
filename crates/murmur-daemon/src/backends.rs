#![forbid(unsafe_code)]

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;
use std::time::{Duration, Instant};

use futures_util::future::join_all;
use murmur_core::{
    AppConfig, BackendHealth, BackendKind, BackendProbeState, BackendProbes, LocalEngineStatus,
    ModelRegistry, ModelSlotInfo, ModelType, RemoteNode, RemoteNodeStatus, RemoteProtocol,
    SecretString, SlotResidencyStatus, UnifiedModelInfo, default_local_engine_presets,
};
use serde_json::Value;
use tokio::sync::Mutex;
use tracing::{debug, warn};

const CACHE_TTL: Duration = Duration::from_millis(1500);
const INITIAL_BACKOFF: Duration = Duration::from_millis(1500);
const MAX_BACKOFF: Duration = Duration::from_secs(15);
const PROBE_TIMEOUT: Duration = Duration::from_millis(2500);
const ACTION_TIMEOUT: Duration = Duration::from_secs(300);
const BYTES_PER_GIB: f64 = 1024.0 * 1024.0 * 1024.0;

#[derive(Debug, Clone, Default)]
pub struct ModelRuntimeMeta {
    pub loaded: bool,
    pub size_gb: f64,
    pub vram_gb: f64,
    pub context_length: Option<u32>,
}

#[derive(Debug, Clone, Default)]
pub struct ProbeSnapshot {
    pub probes: BackendProbes,
    pub unsloth_latency_ms: f64,
    pub ollama_latency_ms: f64,
    pub lmstudio_latency_ms: f64,
    pub llama_server_latency_ms: f64,
    pub vllm_latency_ms: f64,
    pub sglang_latency_ms: f64,
    pub mlx_latency_ms: f64,
    pub strata_latency_ms: f64,
    pub unsloth_meta: BTreeMap<String, ModelRuntimeMeta>,
    pub llama_server_meta: BTreeMap<String, ModelRuntimeMeta>,
    pub strata_meta: BTreeMap<String, ModelRuntimeMeta>,
    pub ollama_meta: BTreeMap<String, ModelRuntimeMeta>,
    pub lmstudio_meta: BTreeMap<String, ModelRuntimeMeta>,
    pub vllm_meta: BTreeMap<String, ModelRuntimeMeta>,
    pub sglang_meta: BTreeMap<String, ModelRuntimeMeta>,
    pub mlx_meta: BTreeMap<String, ModelRuntimeMeta>,
}

impl ProbeSnapshot {
    pub fn backend_health_map(&self, config: &AppConfig) -> BTreeMap<String, BackendHealth> {
        let mut map = BTreeMap::new();
        for (key, state, url) in [
            ("ollama", &self.probes.ollama, &config.backends.ollama_url),
            (
                "lmstudio",
                &self.probes.lmstudio,
                &config.backends.lmstudio_url,
            ),
            (
                "llama-server",
                &self.probes.llama_server,
                &config.backends.llama_server_url,
            ),
            ("vllm", &self.probes.vllm, &config.backends.vllm_url),
            ("sglang", &self.probes.sglang, &config.backends.sglang_url),
            ("mlx", &self.probes.mlx, &config.backends.mlx_url),
            ("unsloth", &self.probes.unsloth, &config.backends.unsloth_url),
            ("strata", &self.probes.strata, &config.backends.strata_url),
        ] {
            map.insert(
                key.to_string(),
                BackendHealth {
                    online: state.online,
                    models: count_primary_models(&state.models),
                    url: Some(url.clone()),
                },
            );
        }
        map
    }

    pub fn build_local_engines_status(&self, config: &AppConfig) -> Vec<LocalEngineStatus> {
        default_local_engine_presets()
            .into_iter()
            .map(|preset| {
                let (url, state, latency_ms) = match preset.id.as_str() {
                    "ollama" => (
                        config.backends.ollama_url.clone(),
                        &self.probes.ollama,
                        self.ollama_latency_ms,
                    ),
                    "lmstudio" => (
                        config.backends.lmstudio_url.clone(),
                        &self.probes.lmstudio,
                        self.lmstudio_latency_ms,
                    ),
                    "llama-server" => (
                        config.backends.llama_server_url.clone(),
                        &self.probes.llama_server,
                        self.llama_server_latency_ms,
                    ),
                    "vllm" => (
                        config.backends.vllm_url.clone(),
                        &self.probes.vllm,
                        self.vllm_latency_ms,
                    ),
                    "sglang" => (
                        config.backends.sglang_url.clone(),
                        &self.probes.sglang,
                        self.sglang_latency_ms,
                    ),
                    "mlx" => (
                        config.backends.mlx_url.clone(),
                        &self.probes.mlx,
                        self.mlx_latency_ms,
                    ),
                    "unsloth" => (
                        config.backends.unsloth_url.clone(),
                        &self.probes.unsloth,
                        self.unsloth_latency_ms,
                    ),
                    "strata" => (
                        config.backends.strata_url.clone(),
                        &self.probes.strata,
                        self.strata_latency_ms,
                    ),
                    _ => (preset.default_url.clone(), &self.probes.remote, 0.0),
                };
                let models: Vec<String> = state
                    .models
                    .iter()
                    .filter(|m| !ModelRegistry::is_auxiliary_artifact(m))
                    .cloned()
                    .collect();
                LocalEngineStatus {
                    id: preset.id,
                    label: preset.label,
                    url,
                    install_url: preset.install_url,
                    category: preset.category,
                    description: preset.description,
                    online: state.online,
                    latency_ms,
                    models,
                }
            })
            .collect()
    }

    pub fn backend_meta(&self, backend: BackendKind) -> &BTreeMap<String, ModelRuntimeMeta> {
        static EMPTY_META: std::sync::OnceLock<BTreeMap<String, ModelRuntimeMeta>> =
            std::sync::OnceLock::new();
        match backend {
            BackendKind::Ollama => &self.ollama_meta,
            BackendKind::LmStudio => &self.lmstudio_meta,
            BackendKind::LlamaServer => &self.llama_server_meta,
            BackendKind::Vllm => &self.vllm_meta,
            BackendKind::Sglang => &self.sglang_meta,
            BackendKind::Mlx => &self.mlx_meta,
            BackendKind::Unsloth => &self.unsloth_meta,
            BackendKind::Strata => &self.strata_meta,
            BackendKind::Remote => EMPTY_META.get_or_init(BTreeMap::new),
        }
    }

    pub fn total_ai_mem_gb(&self) -> (f64, f64, f64) {
        let sum_meta = |m: &BTreeMap<String, ModelRuntimeMeta>| -> f64 {
            m.values()
                .filter(|x| x.loaded)
                .map(|x| if x.vram_gb > 0.0 { x.vram_gb } else { x.size_gb })
                .sum()
        };
        let ollama_gb = sum_meta(&self.ollama_meta);
        let strata_gb = sum_meta(&self.strata_meta);
        let total = ollama_gb
            + strata_gb
            + sum_meta(&self.llama_server_meta)
            + sum_meta(&self.unsloth_meta)
            + sum_meta(&self.lmstudio_meta)
            + sum_meta(&self.vllm_meta)
            + sum_meta(&self.sglang_meta)
            + sum_meta(&self.mlx_meta);
        (total, strata_gb, ollama_gb)
    }

    pub fn build_slots(
        &self,
        registry: &ModelRegistry,
        active_counts: &HashMap<(BackendKind, String), u32>,
        model_decode_tps: &HashMap<String, f64>,
        model_prefill_tps: &HashMap<String, f64>,
        remote_nodes: &[RemoteNodeStatus],
    ) -> Vec<ModelSlotInfo> {
        let mut slots = Vec::new();
        let mut seen = std::collections::HashSet::<(BackendKind, String)>::new();

        for (backend, state, meta_map) in [
            (BackendKind::Ollama, &self.probes.ollama, &self.ollama_meta),
            (
                BackendKind::LmStudio,
                &self.probes.lmstudio,
                &self.lmstudio_meta,
            ),
            (
                BackendKind::LlamaServer,
                &self.probes.llama_server,
                &self.llama_server_meta,
            ),
            (BackendKind::Vllm, &self.probes.vllm, &self.vllm_meta),
            (BackendKind::Sglang, &self.probes.sglang, &self.sglang_meta),
            (BackendKind::Mlx, &self.probes.mlx, &self.mlx_meta),
            (
                BackendKind::Unsloth,
                &self.probes.unsloth,
                &self.unsloth_meta,
            ),
            (BackendKind::Strata, &self.probes.strata, &self.strata_meta),
        ] {
            for model_id in &state.loaded_models {
                if ModelRegistry::is_auxiliary_artifact(model_id) {
                    continue;
                }
                let key = (backend, model_id.clone());
                if !seen.insert(key.clone()) {
                    continue;
                }
                let meta = meta_map.get(model_id);
                let active_requests = active_counts.get(&key).copied().unwrap_or(0);
                let status = if active_requests > 0 {
                    SlotResidencyStatus::Hot
                } else {
                    SlotResidencyStatus::Warm
                };
                let display_name = registry
                    .lookup(model_id)
                    .map(|e| e.alias.clone())
                    .unwrap_or_else(|| model_id.clone());
                let tps_key = format!("{backend}:{model_id}");
                slots.push(ModelSlotInfo {
                    id: model_id.clone(),
                    display_name,
                    backend,
                    status,
                    vram_gb: meta.map(|m| m.vram_gb).unwrap_or(0.0),
                    size_gb: meta.map(|m| m.size_gb).unwrap_or(0.0),
                    context_length: meta.and_then(|m| m.context_length),
                    decode_tps: model_decode_tps.get(&tps_key).copied().unwrap_or(0.0),
                    prefill_tps: model_prefill_tps.get(&tps_key).copied().unwrap_or(0.0),
                    active_requests,
                    node: None,
                    ephemeral: false,
                });
            }
        }

        // Also surface any model (local OR remote/ephemeral) that currently has active requests
        // even if not listed in a local backend's loaded residency response.
        for ((backend, model_id), &active_requests) in active_counts {
            if active_requests == 0 {
                continue;
            }
            let key = (*backend, model_id.clone());
            if !seen.insert(key) {
                continue;
            }
            let (node, ephemeral, display_name) = if *backend == BackendKind::Remote {
                if let Some((node_name, inner_model)) = model_id.split_once('/') {
                    let is_eph = remote_nodes
                        .iter()
                        .find(|r| r.name.eq_ignore_ascii_case(node_name))
                        .is_some_and(|r| r.ephemeral);
                    (
                        Some(node_name.to_string()),
                        is_eph,
                        inner_model.to_string(),
                    )
                } else {
                    (None, false, model_id.clone())
                }
            } else {
                let disp = registry
                    .lookup(model_id)
                    .map(|e| e.alias.clone())
                    .unwrap_or_else(|| model_id.clone());
                (None, false, disp)
            };
            let meta = self.backend_meta(*backend).get(model_id);
            let tps_key = format!("{backend}:{model_id}");
            slots.push(ModelSlotInfo {
                id: model_id.clone(),
                display_name,
                backend: *backend,
                status: SlotResidencyStatus::Hot,
                vram_gb: meta.map(|m| m.vram_gb).unwrap_or(0.0),
                size_gb: meta.map(|m| m.size_gb).unwrap_or(0.0),
                context_length: meta.and_then(|m| m.context_length),
                decode_tps: model_decode_tps.get(&tps_key).copied().unwrap_or(0.0),
                prefill_tps: model_prefill_tps.get(&tps_key).copied().unwrap_or(0.0),
                active_requests,
                node,
                ephemeral,
            });
        }

        slots
    }
}

fn count_primary_models(models: &[String]) -> usize {
    models
        .iter()
        .filter(|m| !ModelRegistry::is_auxiliary_artifact(m))
        .count()
}

#[derive(Debug, Clone)]
struct BackendCacheEntry {
    state: BackendProbeState,
    meta: BTreeMap<String, ModelRuntimeMeta>,
    latency_ms: f64,
    next_probe_after: Option<Instant>,
    backoff: Duration,
}

impl Default for BackendCacheEntry {
    fn default() -> Self {
        Self {
            state: BackendProbeState::default(),
            meta: BTreeMap::new(),
            latency_ms: 0.0,
            next_probe_after: None,
            backoff: INITIAL_BACKOFF,
        }
    }
}

impl BackendCacheEntry {
    fn should_probe(&self, now: Instant, force: bool) -> bool {
        if force {
            return true;
        }
        match self.next_probe_after {
            None => true,
            Some(deadline) => now >= deadline,
        }
    }

    fn record_success(
        &mut self,
        now: Instant,
        state: BackendProbeState,
        meta: BTreeMap<String, ModelRuntimeMeta>,
        latency_ms: f64,
    ) {
        self.state = state;
        self.meta = meta;
        self.latency_ms = latency_ms;
        self.backoff = INITIAL_BACKOFF;
        self.next_probe_after = Some(now + CACHE_TTL);
    }

    fn record_offline(&mut self, now: Instant) {
        let was_online = self.state.online;
        self.state = BackendProbeState::default();
        self.meta.clear();
        self.latency_ms = 0.0;
        let delay = if was_online {
            INITIAL_BACKOFF
        } else {
            self.backoff
        };
        self.next_probe_after = Some(now + delay);
        self.backoff = next_backoff(delay);
    }

    fn invalidate(&mut self) {
        self.next_probe_after = None;
        self.backoff = INITIAL_BACKOFF;
    }
}

fn next_backoff(current: Duration) -> Duration {
    (current.saturating_mul(2)).min(MAX_BACKOFF)
}

#[derive(Debug, Default)]
struct ProberInner {
    ollama: BackendCacheEntry,
    lmstudio: BackendCacheEntry,
    llama_server: BackendCacheEntry,
    vllm: BackendCacheEntry,
    sglang: BackendCacheEntry,
    mlx: BackendCacheEntry,
    unsloth: BackendCacheEntry,
    strata: BackendCacheEntry,
}

#[derive(Clone)]
pub struct BackendProber {
    client: reqwest::Client,
    inner: Arc<Mutex<ProberInner>>,
    probe_gate: Arc<Mutex<()>>,
}

impl BackendProber {
    pub fn new() -> Self {
        let client = reqwest::Client::builder()
            .user_agent(crate::state::GATEWAY_USER_AGENT)
            .connect_timeout(PROBE_TIMEOUT)
            .timeout(PROBE_TIMEOUT)
            .pool_max_idle_per_host(4)
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self {
            client,
            inner: Arc::new(Mutex::new(ProberInner::default())),
            probe_gate: Arc::new(Mutex::new(())),
        }
    }

    pub fn with_client(client: reqwest::Client) -> Self {
        Self {
            client,
            inner: Arc::new(Mutex::new(ProberInner::default())),
            probe_gate: Arc::new(Mutex::new(())),
        }
    }

    pub async fn invalidate_backend(&self, backend: BackendKind) {
        let mut inner = self.inner.lock().await;
        match backend {
            BackendKind::Ollama => inner.ollama.invalidate(),
            BackendKind::LmStudio => inner.lmstudio.invalidate(),
            BackendKind::LlamaServer => inner.llama_server.invalidate(),
            BackendKind::Vllm => inner.vllm.invalidate(),
            BackendKind::Sglang => inner.sglang.invalidate(),
            BackendKind::Mlx => inner.mlx.invalidate(),
            BackendKind::Unsloth => inner.unsloth.invalidate(),
            BackendKind::Strata => inner.strata.invalidate(),
            BackendKind::Remote => {}
        }
    }

    pub async fn cached_snapshot(&self) -> ProbeSnapshot {
        let inner = self.inner.lock().await;
        Self::snapshot_from_inner(&inner)
    }

    fn snapshot_from_inner(inner: &ProberInner) -> ProbeSnapshot {
        ProbeSnapshot {
            probes: BackendProbes {
                ollama: inner.ollama.state.clone(),
                lmstudio: inner.lmstudio.state.clone(),
                llama_server: inner.llama_server.state.clone(),
                vllm: inner.vllm.state.clone(),
                sglang: inner.sglang.state.clone(),
                mlx: inner.mlx.state.clone(),
                unsloth: inner.unsloth.state.clone(),
                strata: inner.strata.state.clone(),
                remote: BackendProbeState::default(),
            },
            unsloth_latency_ms: inner.unsloth.latency_ms,
            ollama_latency_ms: inner.ollama.latency_ms,
            lmstudio_latency_ms: inner.lmstudio.latency_ms,
            llama_server_latency_ms: inner.llama_server.latency_ms,
            vllm_latency_ms: inner.vllm.latency_ms,
            sglang_latency_ms: inner.sglang.latency_ms,
            mlx_latency_ms: inner.mlx.latency_ms,
            strata_latency_ms: inner.strata.latency_ms,
            unsloth_meta: inner.unsloth.meta.clone(),
            llama_server_meta: inner.llama_server.meta.clone(),
            strata_meta: inner.strata.meta.clone(),
            ollama_meta: inner.ollama.meta.clone(),
            lmstudio_meta: inner.lmstudio.meta.clone(),
            vllm_meta: inner.vllm.meta.clone(),
            sglang_meta: inner.sglang.meta.clone(),
            mlx_meta: inner.mlx.meta.clone(),
        }
    }

    pub async fn probe_all(&self, config: &AppConfig, force: bool) -> ProbeSnapshot {
        let now = Instant::now();
        let any_stale = {
            let inner = self.inner.lock().await;
            inner.ollama.should_probe(now, force)
                || inner.lmstudio.should_probe(now, force)
                || inner.llama_server.should_probe(now, force)
                || inner.vllm.should_probe(now, force)
                || inner.sglang.should_probe(now, force)
                || inner.mlx.should_probe(now, force)
                || inner.unsloth.should_probe(now, force)
                || inner.strata.should_probe(now, force)
        };
        if !any_stale {
            return self.cached_snapshot().await;
        }

        // Single-flight gate: prevent concurrent callers from stampeding local backends.
        let _gate = if force {
            self.probe_gate.lock().await
        } else {
            match self.probe_gate.try_lock() {
                Ok(guard) => guard,
                Err(_) => return self.cached_snapshot().await,
            }
        };

        let now = Instant::now();
        let (do_ollama, do_lmstudio, do_llama, do_vllm, do_sglang, do_mlx, do_unsloth, do_strata) = {
            let inner = self.inner.lock().await;
            (
                inner.ollama.should_probe(now, force),
                inner.lmstudio.should_probe(now, force),
                inner.llama_server.should_probe(now, force),
                inner.vllm.should_probe(now, force),
                inner.sglang.should_probe(now, force),
                inner.mlx.should_probe(now, force),
                inner.unsloth.should_probe(now, force),
                inner.strata.should_probe(now, force),
            )
        };

        if !(do_ollama
            || do_lmstudio
            || do_llama
            || do_vllm
            || do_sglang
            || do_mlx
            || do_unsloth
            || do_strata)
        {
            return self.cached_snapshot().await;
        }

        let unsloth_key = config.resolve_unsloth_api_key();
        let ollama_url = config.backends.ollama_url.clone();
        let lmstudio_url = config.backends.lmstudio_url.clone();
        let llama_url = config.backends.llama_server_url.clone();
        let vllm_url = config.backends.vllm_url.clone();
        let sglang_url = config.backends.sglang_url.clone();
        let mlx_url = config.backends.mlx_url.clone();
        let unsloth_url = config.backends.unsloth_url.clone();
        let strata_url = config.backends.strata_url.clone();

        let (
            ollama_res,
            lmstudio_res,
            llama_res,
            vllm_res,
            sglang_res,
            mlx_res,
            unsloth_res,
            strata_res,
        ) = tokio::join!(
            async {
                if do_ollama {
                    Some(probe_ollama(&self.client, &ollama_url).await)
                } else {
                    None
                }
            },
            async {
                if do_lmstudio {
                    Some(probe_openai_backend(&self.client, &lmstudio_url, None, false, false).await)
                } else {
                    None
                }
            },
            async {
                if do_llama {
                    Some(probe_openai_backend(&self.client, &llama_url, None, false, true).await)
                } else {
                    None
                }
            },
            async {
                if do_vllm {
                    Some(probe_openai_backend(&self.client, &vllm_url, None, false, false).await)
                } else {
                    None
                }
            },
            async {
                if do_sglang {
                    Some(probe_openai_backend(&self.client, &sglang_url, None, false, false).await)
                } else {
                    None
                }
            },
            async {
                if do_mlx {
                    Some(probe_openai_backend(&self.client, &mlx_url, None, false, false).await)
                } else {
                    None
                }
            },
            async {
                if do_unsloth {
                    Some(probe_openai_backend(&self.client, &unsloth_url, unsloth_key.as_ref(), true, true).await)
                } else {
                    None
                }
            },
            async {
                if do_strata {
                    Some(probe_openai_backend(&self.client, &strata_url, None, false, false).await)
                } else {
                    None
                }
            }
        );

        let finished = Instant::now();
        let mut inner = self.inner.lock().await;
        type ProbeOutcome = Option<(BackendProbeState, BTreeMap<String, ModelRuntimeMeta>, f64)>;
        let apply = |entry: &mut BackendCacheEntry, name: &str, res: Option<ProbeOutcome>| {
            if let Some(res) = res {
                match res {
                    Some((state, meta, latency_ms)) => {
                        entry.record_success(finished, state, meta, latency_ms);
                    }
                    None => {
                        debug!("{name} backend offline; backing off");
                        entry.record_offline(finished);
                    }
                }
            }
        };
        apply(&mut inner.ollama, "ollama", ollama_res);
        apply(&mut inner.lmstudio, "lmstudio", lmstudio_res);
        apply(&mut inner.llama_server, "llama-server", llama_res);
        apply(&mut inner.vllm, "vllm", vllm_res);
        apply(&mut inner.sglang, "sglang", sglang_res);
        apply(&mut inner.mlx, "mlx", mlx_res);
        apply(&mut inner.unsloth, "unsloth", unsloth_res);
        apply(&mut inner.strata, "strata", strata_res);

        Self::snapshot_from_inner(&inner)
    }
}

impl Default for BackendProber {
    fn default() -> Self {
        Self::new()
    }
}

const REMOTE_CONNECT_TIMEOUT: Duration = Duration::from_secs(2);
const REMOTE_PROBE_TIMEOUT: Duration = Duration::from_secs(5);
const REMOTE_CACHE_TTL: Duration = Duration::from_secs(5);
const REMOTE_OFFLINE_TTL: Duration = Duration::from_secs(8);
const REMOTE_RETRY_GRACE_TTL: Duration = Duration::from_secs(3);
const REMOTE_CLOUD_CACHE_TTL: Duration = Duration::from_secs(300);
const REMOTE_CLOUD_ERROR_TTL: Duration = Duration::from_secs(120);
const REMOTE_CLOUD_RATE_LIMIT_TTL: Duration = Duration::from_secs(300);
pub const REMOTE_PROBE_HEADER: &str = "x-murmur-probe";

#[derive(Debug, Clone)]
struct RemoteNodeCacheEntry {
    url: String,
    online: bool,
    latency_ms: f64,
    models: Vec<String>,
    error: Option<String>,
    consecutive_timeouts: u8,
    next_probe_after: Instant,
}

fn is_external_https_url(url: &str) -> bool {
    url.trim().to_ascii_lowercase().starts_with("https://")
}

fn remote_probe_ttl(url: &str, online: bool, error: Option<&str>) -> Duration {
    if is_external_https_url(url) {
        if online {
            REMOTE_CLOUD_CACHE_TTL
        } else if error.is_some_and(|e| e.contains("429") || e.contains("403")) {
            REMOTE_CLOUD_RATE_LIMIT_TTL
        } else {
            REMOTE_CLOUD_ERROR_TTL
        }
    } else if online {
        REMOTE_CACHE_TTL
    } else {
        REMOTE_OFFLINE_TTL
    }
}

#[derive(Debug, Clone, PartialEq)]
struct RemoteProbeCacheUpdate {
    online: bool,
    latency_ms: f64,
    models: Vec<String>,
    error: Option<String>,
    consecutive_timeouts: u8,
    ttl: Duration,
}

fn resolve_remote_probe_cache_update(
    node_url: &str,
    ephemeral: bool,
    prev: Option<&RemoteNodeCacheEntry>,
    online: bool,
    latency_ms: f64,
    models: Vec<String>,
    error: Option<String>,
) -> RemoteProbeCacheUpdate {
    let is_single_timeout_grace = !online
        && !ephemeral
        && error.as_deref() == Some("timeout")
        && prev.is_some_and(|p| p.url == node_url && p.online && p.consecutive_timeouts == 0);
    if is_single_timeout_grace {
        let p = prev.expect("checked above");
        RemoteProbeCacheUpdate {
            online: true,
            latency_ms: p.latency_ms,
            models: p.models.clone(),
            error: None,
            consecutive_timeouts: 1,
            ttl: REMOTE_RETRY_GRACE_TTL,
        }
    } else {
        let consecutive_timeouts = if online { 0 } else { 2 };
        let ttl = remote_probe_ttl(node_url, online, error.as_deref());
        RemoteProbeCacheUpdate {
            online,
            latency_ms,
            models,
            error,
            consecutive_timeouts,
            ttl,
        }
    }
}

/// Concurrent, short-timeout prober for configured + dynamic (`nodes.json`) remote and
/// ephemeral OpenAI-compatible nodes. Uses single-flight deduplication and long cloud TTLs
/// so UI polls never stall, sockets never stampede, and HTTPS providers are never rate-limited.
#[derive(Clone)]
pub struct RemoteNodeProber {
    client: reqwest::Client,
    cache: Arc<Mutex<HashMap<String, RemoteNodeCacheEntry>>>,
    probe_gate: Arc<Mutex<()>>,
}

impl RemoteNodeProber {
    pub fn new() -> Self {
        let client = reqwest::Client::builder()
            .user_agent(crate::state::GATEWAY_USER_AGENT)
            .connect_timeout(REMOTE_CONNECT_TIMEOUT)
            .timeout(REMOTE_PROBE_TIMEOUT)
            .pool_max_idle_per_host(4)
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self {
            client,
            cache: Arc::new(Mutex::new(HashMap::new())),
            probe_gate: Arc::new(Mutex::new(())),
        }
    }

    fn build_cached_results(
        nodes: &[(RemoteNode, bool)],
        cache: &HashMap<String, RemoteNodeCacheEntry>,
    ) -> Vec<RemoteNodeStatus> {
        nodes
            .iter()
            .map(|(node, is_dynamic)| {
                let key = node.name.to_ascii_lowercase();
                if let Some(entry) = cache.get(&key)
                    && entry.url == node.url
                {
                    RemoteNodeStatus {
                        name: node.name.clone(),
                        url: node.url.clone(),
                        ephemeral: node.ephemeral,
                        dynamic: *is_dynamic,
                        online: entry.online,
                        latency_ms: entry.latency_ms,
                        models: entry.models.clone(),
                        active_requests: 0,
                        decode_tps: 0.0,
                        error: entry.error.clone(),
                    }
                } else {
                    RemoteNodeStatus {
                        name: node.name.clone(),
                        url: node.url.clone(),
                        ephemeral: node.ephemeral,
                        dynamic: *is_dynamic,
                        online: false,
                        latency_ms: 0.0,
                        models: Vec::new(),
                        active_requests: 0,
                        decode_tps: 0.0,
                        error: None,
                    }
                }
            })
            .collect()
    }

    pub async fn invalidate(&self) {
        self.cache.lock().await.clear();
    }

    pub async fn probe_all(&self, config: &AppConfig, force: bool) -> Vec<RemoteNodeStatus> {
        let nodes = config.effective_remote_nodes_with_source();
        if nodes.is_empty() {
            return Vec::new();
        }
        let now = Instant::now();

        // Fast path: if every node has a fresh cache entry, return without touching probe_gate.
        if !force {
            let cache = self.cache.lock().await;
            let all_fresh = nodes.iter().all(|(node, _)| {
                let key = node.name.to_ascii_lowercase();
                cache
                    .get(&key)
                    .is_some_and(|e| e.url == node.url && now < e.next_probe_after)
            });
            if all_fresh {
                return Self::build_cached_results(&nodes, &cache);
            }
        }

        // Single-flight gate: non-forced callers immediately reuse the last cached snapshot
        // while a refresh is already in flight, preventing FD exhaustion & cloud rate limits.
        let _gate = if force {
            self.probe_gate.lock().await
        } else {
            match self.probe_gate.try_lock() {
                Ok(guard) => guard,
                Err(_) => {
                    let cache = self.cache.lock().await;
                    return Self::build_cached_results(&nodes, &cache);
                }
            }
        };

        let now = Instant::now();
        let mut to_probe: Vec<(usize, RemoteNode, bool, Option<SecretString>)> = Vec::new();
        let mut results: Vec<Option<RemoteNodeStatus>> = vec![None; nodes.len()];

        {
            let cache = self.cache.lock().await;
            for (idx, (node, is_dynamic)) in nodes.iter().enumerate() {
                let key = node.name.to_ascii_lowercase();
                if !force
                    && let Some(entry) = cache.get(&key)
                    && entry.url == node.url
                    && now < entry.next_probe_after
                {
                    results[idx] = Some(RemoteNodeStatus {
                        name: node.name.clone(),
                        url: node.url.clone(),
                        ephemeral: node.ephemeral,
                        dynamic: *is_dynamic,
                        online: entry.online,
                        latency_ms: entry.latency_ms,
                        models: entry.models.clone(),
                        active_requests: 0,
                        decode_tps: 0.0,
                        error: entry.error.clone(),
                    });
                    continue;
                }
                let secret = node
                    .api_key_env
                    .as_deref()
                    .and_then(|k| crate::google_auth::resolve_node_api_key(config, k));
                to_probe.push((idx, node.clone(), *is_dynamic, secret));
            }
        }

        if !to_probe.is_empty() {
            let futs = to_probe.into_iter().map(|(idx, node, is_dynamic, secret)| {
                let client = self.client.clone();
                async move {
                    let probed = probe_single_remote_node(&client, &node, secret.as_ref()).await;
                    (idx, node, is_dynamic, probed)
                }
            });
            let probed_list = join_all(futs).await;
            let finished = Instant::now();
            let mut cache = self.cache.lock().await;
            for (idx, node, is_dynamic, (online, latency_ms, models, error)) in probed_list {
                let key = node.name.to_ascii_lowercase();
                let updated = resolve_remote_probe_cache_update(
                    &node.url,
                    node.ephemeral,
                    cache.get(&key),
                    online,
                    latency_ms,
                    models,
                    error,
                );
                cache.insert(
                    key,
                    RemoteNodeCacheEntry {
                        url: node.url.clone(),
                        online: updated.online,
                        latency_ms: updated.latency_ms,
                        models: updated.models.clone(),
                        error: updated.error.clone(),
                        consecutive_timeouts: updated.consecutive_timeouts,
                        next_probe_after: finished + updated.ttl,
                    },
                );
                results[idx] = Some(RemoteNodeStatus {
                    name: node.name,
                    url: node.url,
                    ephemeral: node.ephemeral,
                    dynamic: is_dynamic,
                    online: updated.online,
                    latency_ms: updated.latency_ms,
                    models: updated.models,
                    active_requests: 0,
                    decode_tps: 0.0,
                    error: updated.error,
                });
            }
        }

        results.into_iter().flatten().collect()
    }
}

impl Default for RemoteNodeProber {
    fn default() -> Self {
        Self::new()
    }
}

async fn probe_single_remote_node(
    client: &reqwest::Client,
    node: &RemoteNode,
    api_key: Option<&SecretString>,
) -> (bool, f64, Vec<String>, Option<String>) {
    let protocol = node.effective_protocol();
    let (models_url, req, strip_models_prefix) = match protocol {
        RemoteProtocol::OpenAi => {
            let url = node.openai_endpoint_url("/models");
            if url.is_empty() {
                return (false, 0.0, Vec::new(), Some("empty node url".to_string()));
            }
            let lower = url.to_ascii_lowercase();
            let mut rb = client.get(&url);
            // Send anti-loop probe header only to plain HTTP LAN/Tailscale peers, never
            // external HTTPS cloud providers whose WAFs may reject unknown custom headers.
            if lower.starts_with("http://") {
                rb = rb.header(REMOTE_PROBE_HEADER, "1");
            }
            let strip_prefix = lower.contains("generativelanguage.googleapis.com")
                || lower.contains("/v1beta/openai/");
            (url, apply_auth(rb, api_key), strip_prefix)
        }
        RemoteProtocol::Anthropic => {
            let base = node.api_base_url();
            if base.is_empty() {
                return (false, 0.0, Vec::new(), Some("empty node url".to_string()));
            }
            let url = format!("{base}/v1/models");
            let mut rb = client.get(&url).header("anthropic-version", "2023-06-01");
            if let Some(key) = api_key
                && !key.is_empty()
            {
                rb = rb.header("x-api-key", key.expose());
            }
            (url, rb, false)
        }
        RemoteProtocol::Gemini => {
            let base = node.api_base_url();
            let root = base
                .strip_suffix("/v1beta/openai")
                .or_else(|| base.strip_suffix("/v1beta"))
                .unwrap_or(&base)
                .trim_end_matches('/');
            if root.is_empty() {
                return (false, 0.0, Vec::new(), Some("empty node url".to_string()));
            }
            let url = format!("{root}/v1beta/models");
            let mut rb = client.get(&url);
            if let Some(key) = api_key
                && !key.is_empty()
            {
                rb = rb.header("x-goog-api-key", key.expose());
            }
            (url, rb, true)
        }
    };
    let _ = &models_url;
    let start = Instant::now();
    match req.send().await {
        Ok(resp) if resp.status().is_success() => {
            let latency_ms = round_2(start.elapsed().as_secs_f64() * 1000.0);
            let body = resp.json::<Value>().await.unwrap_or(Value::Null);
            let models = parse_remote_models_payload(&body, strip_models_prefix);
            (true, latency_ms, models, None)
        }
        Ok(resp) => {
            let status = resp.status().as_u16();
            if node.ephemeral {
                debug!(node = %node.name, status, "ephemeral remote node returned non-success");
            }
            (false, 0.0, Vec::new(), Some(format!("HTTP {status}")))
        }
        Err(err) => {
            let reason = if err.is_connect() {
                "offline".to_string()
            } else if err.is_timeout() {
                "timeout".to_string()
            } else {
                "unreachable".to_string()
            };
            if node.ephemeral {
                debug!(node = %node.name, reason = %reason, "ephemeral remote node offline");
            }
            (false, 0.0, Vec::new(), Some(reason))
        }
    }
}

/// Parses a remote `/v1/models` (or Gemini `/v1beta/models`) payload while filtering out
/// already-proxied transitive peer models (preventing mutual `PeerA <-> PeerB` model-list
/// amplification loops) and deduplicating.
fn parse_remote_models_payload(body: &Value, strip_models_prefix: bool) -> Vec<String> {
    let items = body
        .get("data")
        .and_then(Value::as_array)
        .filter(|a| !a.is_empty())
        .or_else(|| body.get("models").and_then(Value::as_array));

    let Some(arr) = items else {
        return Vec::new();
    };

    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for item in arr {
        // Skip entries that are already proxied from another remote node on the peer.
        if item
            .get("node")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.trim().is_empty())
        {
            continue;
        }
        if item
            .get("owned_by")
            .and_then(Value::as_str)
            .is_some_and(|s| s.eq_ignore_ascii_case("remote"))
            || item
                .get("backend")
                .and_then(Value::as_str)
                .is_some_and(|s| s.eq_ignore_ascii_case("remote"))
        {
            continue;
        }
        let Some(raw_id) = item
            .get("id")
            .or_else(|| item.get("name"))
            .or_else(|| item.get("model"))
            .and_then(Value::as_str)
            .map(str::trim)
        else {
            continue;
        };
        let id = if strip_models_prefix {
            raw_id.strip_prefix("models/").unwrap_or(raw_id).trim()
        } else {
            raw_id
        };
        if id.is_empty() || ModelRegistry::is_auxiliary_artifact(id) {
            continue;
        }
        if seen.insert(id.to_string()) {
            out.push(id.to_string());
        }
    }
    out
}

/// Converts online remote node models into `UnifiedModelInfo` entries prefixed as
/// `<node>/<model_id>` and tagged with `node`, `ephemeral`, and `online`.
pub fn build_remote_unified_models(
    remote_nodes: &[RemoteNodeStatus],
    now_epoch: i64,
) -> Vec<UnifiedModelInfo> {
    let mut out = Vec::new();
    for node in remote_nodes {
        if !node.online {
            continue;
        }
        for model_id in &node.models {
            if model_id.trim().is_empty() || ModelRegistry::is_auxiliary_artifact(model_id) {
                continue;
            }
            let prefixed = format!("{}/{}", node.name, model_id);
            let ml = model_id.to_ascii_lowercase();
            let model_type = if ml.contains("embed") {
                ModelType::Embedding
            } else if ml.contains("image") && !ml.contains("vl-") {
                ModelType::Image
            } else {
                ModelType::Chat
            };
            let desc = if node.ephemeral {
                format!("Ephemeral remote model on {}", node.name)
            } else {
                format!("Remote model on {}", node.name)
            };
            out.push(UnifiedModelInfo {
                id: prefixed,
                object: "model".to_string(),
                created: now_epoch,
                owned_by: BackendKind::Remote,
                backend: BackendKind::Remote,
                backend_online: true,
                loaded: true,
                available: true,
                upstream_id: model_id.clone(),
                folder: None,
                size_gb: 0.0,
                aliases: Vec::new(),
                description: desc,
                model_type,
                node: Some(node.name.clone()),
                ephemeral: node.ephemeral,
                online: Some(true),
            });
        }
    }
    out
}

fn apply_auth(req: reqwest::RequestBuilder, api_key: Option<&SecretString>) -> reqwest::RequestBuilder {
    if let Some(key) = api_key
        && !key.is_empty()
    {
        req.bearer_auth(key.expose())
    } else {
        req
    }
}

async fn probe_openai_backend(
    client: &reqwest::Client,
    base_url: &str,
    api_key: Option<&SecretString>,
    try_api_health: bool,
    exclude_strata_prefix: bool,
) -> Option<(BackendProbeState, BTreeMap<String, ModelRuntimeMeta>, f64)> {
    let base = base_url.trim_end_matches('/');
    let models_url = format!("{base}/v1/models");
    let start = Instant::now();

    let req = apply_auth(client.get(&models_url), api_key);
    match req.send().await {
        Ok(resp) if resp.status().is_success() => {
            let latency_ms = start.elapsed().as_secs_f64() * 1000.0;
            let body = resp.json::<Value>().await.unwrap_or(Value::Null);
            let (mut state, mut meta) = parse_openai_models_payload(&body);
            // Exclude Strata PLE sidecar GGUFs discovered inside Strata-* folders.
            if exclude_strata_prefix {
                state
                    .models
                    .retain(|id| !id.to_ascii_lowercase().starts_with("strata-"));
                state
                    .loaded_models
                    .retain(|id| !id.to_ascii_lowercase().starts_with("strata-"));
                meta.retain(|id, _| !id.to_ascii_lowercase().starts_with("strata-"));
            }
            return Some((state, meta, latency_ms));
        }
        Ok(resp) => {
            debug!(status = %resp.status(), url = %base, "/v1/models returned non-success; checking health fallback");
        }
        Err(err) => {
            if err.is_connect() || err.is_timeout() {
                return None;
            }
            debug!(url = %base, "probe error on /v1/models; checking health fallback");
        }
    }

    let health_paths: &[&str] = if try_api_health {
        &["/api/health", "/health"]
    } else {
        &["/health"]
    };

    for path in health_paths {
        let h_url = format!("{base}{path}");
        let h_start = Instant::now();
        let h_req = apply_auth(client.get(&h_url), api_key);
        if let Ok(resp) = h_req.send().await
            && resp.status().is_success()
        {
            let latency_ms = h_start.elapsed().as_secs_f64() * 1000.0;
            let state = BackendProbeState {
                online: true,
                models: Vec::new(),
                loaded_models: Vec::new(),
            };
            return Some((state, BTreeMap::new(), latency_ms));
        }
    }

    None
}

fn parse_openai_models_payload(body: &Value) -> (BackendProbeState, BTreeMap<String, ModelRuntimeMeta>) {
    let mut models = Vec::new();
    let mut loaded_models = Vec::new();
    let mut meta = BTreeMap::new();

    let items = body
        .get("data")
        .and_then(Value::as_array)
        .filter(|a| !a.is_empty())
        .or_else(|| body.get("models").and_then(Value::as_array));

    if let Some(arr) = items {
        for item in arr {
            let Some(id) = item
                .get("id")
                .or_else(|| item.get("name"))
                .or_else(|| item.get("model"))
                .and_then(Value::as_str)
            else {
                continue;
            };
            if id.is_empty() {
                continue;
            }
            let loaded = item
                .get("loaded")
                .and_then(Value::as_bool)
                .unwrap_or_else(|| {
                    item.get("state")
                        .and_then(Value::as_str)
                        .is_some_and(|s| s.eq_ignore_ascii_case("loaded"))
                        || item
                            .get("status")
                            .and_then(|v| v.get("value"))
                            .and_then(Value::as_str)
                            .is_some_and(|s| s.eq_ignore_ascii_case("loaded"))
                });
            let size_bytes = item.get("size").and_then(Value::as_u64).unwrap_or(0);
            let vram_bytes = item.get("size_vram").and_then(Value::as_u64).unwrap_or(0);
            let size_gb = item
                .get("size_gb")
                .and_then(Value::as_f64)
                .unwrap_or(size_bytes as f64 / BYTES_PER_GIB);
            let vram_gb = item
                .get("vram_gb")
                .and_then(Value::as_f64)
                .unwrap_or(vram_bytes as f64 / BYTES_PER_GIB);
            let context_length = item
                .get("context_length")
                .or_else(|| item.get("max_model_len"))
                .or_else(|| item.get("max_context_length"))
                .and_then(Value::as_u64)
                .and_then(|v| u32::try_from(v).ok());

            models.push(id.to_string());
            if loaded {
                loaded_models.push(id.to_string());
            }
            meta.insert(
                id.to_string(),
                ModelRuntimeMeta {
                    loaded,
                    size_gb: round_2(size_gb),
                    vram_gb: round_2(vram_gb),
                    context_length,
                },
            );
        }
    }

    (
        BackendProbeState {
            online: true,
            models,
            loaded_models,
        },
        meta,
    )
}

async fn probe_ollama(
    client: &reqwest::Client,
    base_url: &str,
) -> Option<(BackendProbeState, BTreeMap<String, ModelRuntimeMeta>, f64)> {
    let base = base_url.trim_end_matches('/');
    let tags_url = format!("{base}/api/tags");
    let ps_url = format!("{base}/api/ps");
    let start = Instant::now();

    let (tags_res, ps_res) = tokio::join!(
        client.get(&tags_url).send(),
        client.get(&ps_url).send(),
    );

    let tags_json = match tags_res {
        Ok(resp) if resp.status().is_success() => Some(resp.json::<Value>().await.unwrap_or(Value::Null)),
        _ => None,
    };
    let ps_json = match ps_res {
        Ok(resp) if resp.status().is_success() => Some(resp.json::<Value>().await.unwrap_or(Value::Null)),
        _ => None,
    };

    if tags_json.is_none() && ps_json.is_none() {
        return None;
    }

    let latency_ms = start.elapsed().as_secs_f64() * 1000.0;
    let mut models = Vec::new();
    let mut loaded_models = Vec::new();
    let mut meta: BTreeMap<String, ModelRuntimeMeta> = BTreeMap::new();

    if let Some(tags) = tags_json.as_ref()
        && let Some(arr) = tags.get("models").and_then(Value::as_array)
    {
        for item in arr {
            let Some(name) = item
                .get("name")
                .or_else(|| item.get("model"))
                .and_then(Value::as_str)
            else {
                continue;
            };
            if name.is_empty() {
                continue;
            }
            let size_bytes = item.get("size").and_then(Value::as_u64).unwrap_or(0);
            let size_gb = round_2(size_bytes as f64 / BYTES_PER_GIB);
            models.push(name.to_string());
            meta.entry(name.to_string()).or_insert(ModelRuntimeMeta {
                loaded: false,
                size_gb,
                vram_gb: 0.0,
                context_length: None,
            });
        }
    }

    if let Some(ps) = ps_json.as_ref()
        && let Some(arr) = ps.get("models").and_then(Value::as_array)
    {
        for item in arr {
            let Some(name) = item
                .get("name")
                .or_else(|| item.get("model"))
                .and_then(Value::as_str)
            else {
                continue;
            };
            if name.is_empty() {
                continue;
            }
            let size_bytes = item.get("size").and_then(Value::as_u64).unwrap_or(0);
            let vram_bytes = item.get("size_vram").and_then(Value::as_u64).unwrap_or(0);
            let context_length = item
                .get("context_length")
                .and_then(Value::as_u64)
                .and_then(|v| u32::try_from(v).ok());

            if !models.iter().any(|m| m == name) {
                models.push(name.to_string());
            }
            if !loaded_models.iter().any(|m| m == name) {
                loaded_models.push(name.to_string());
            }
            let entry = meta.entry(name.to_string()).or_default();
            entry.loaded = true;
            if size_bytes > 0 {
                entry.size_gb = round_2(size_bytes as f64 / BYTES_PER_GIB);
            }
            entry.vram_gb = round_2(vram_bytes as f64 / BYTES_PER_GIB);
            if context_length.is_some() {
                entry.context_length = context_length;
            }
        }
    }

    Some((
        BackendProbeState {
            online: true,
            models,
            loaded_models,
        },
        meta,
        latency_ms,
    ))
}

fn round_2(val: f64) -> f64 {
    (val * 100.0).round() / 100.0
}

pub fn backend_base_url(config: &AppConfig, backend: BackendKind) -> &str {
    match backend {
        BackendKind::Ollama => config.backends.ollama_url.as_str(),
        BackendKind::LmStudio => config.backends.lmstudio_url.as_str(),
        BackendKind::LlamaServer => config.backends.llama_server_url.as_str(),
        BackendKind::Vllm => config.backends.vllm_url.as_str(),
        BackendKind::Sglang => config.backends.sglang_url.as_str(),
        BackendKind::Mlx => config.backends.mlx_url.as_str(),
        BackendKind::Unsloth => config.backends.unsloth_url.as_str(),
        BackendKind::Strata => config.backends.strata_url.as_str(),
        BackendKind::Remote => "",
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelActionErrorKind {
    Offline,
    Unsupported,
    Upstream,
}

#[derive(Debug, Clone)]
pub struct ModelActionError {
    pub kind: ModelActionErrorKind,
    pub message: String,
}

pub async fn load_model(
    client: &reqwest::Client,
    config: &AppConfig,
    backend: BackendKind,
    model_id: &str,
) -> Result<String, ModelActionError> {
    let base = backend_base_url(config, backend).trim_end_matches('/');
    match backend {
        BackendKind::Ollama => {
            let url = format!("{base}/api/generate");
            let payload = serde_json::json!({
                "model": model_id,
                "prompt": "",
                "stream": false,
                "keep_alive": "10m",
            });
            let resp = client
                .post(&url)
                .timeout(ACTION_TIMEOUT)
                .json(&payload)
                .send()
                .await
                .map_err(|e| map_reqwest_err(backend, e))?;
            if resp.status().is_success() {
                Ok(format!("Loaded '{model_id}' on ollama (keep_alive=10m)"))
            } else {
                let status = resp.status();
                let detail = extract_action_error_snippet(resp.text().await.unwrap_or_default(), None);
                Err(ModelActionError {
                    kind: ModelActionErrorKind::Upstream,
                    message: format_http_action_error("ollama", "loading", model_id, status, &detail),
                })
            }
        }
        BackendKind::Unsloth => {
            let api_key = config.resolve_unsloth_api_key();
            if model_id.to_ascii_lowercase().contains("qwen-image") {
                return Err(ModelActionError {
                    kind: ModelActionErrorKind::Unsupported,
                    message: format!(
                        "image model '{model_id}' loads on demand via /v1/images/generations"
                    ),
                });
            }
            // Prefer a 1-token chat warmup when Unsloth accepts the public model ID directly;
            // this avoids Unsloth's /v1/load basename aliasing bug on nested shard paths (e.g.
            // Qwen4-35B-A3B/UD-Q4_K_XL becoming an extra "UD-Q4_K_XL" entry).
            let warm_url = format!("{base}/v1/chat/completions");
            let warm_payload = serde_json::json!({
                "model": model_id,
                "messages": [{ "role": "user", "content": "hi" }],
                "max_tokens": 1,
                "stream": false,
            });
            let warm_req = apply_auth(
                client.post(&warm_url).timeout(ACTION_TIMEOUT).json(&warm_payload),
                api_key.as_ref(),
            );
            let warm_resp = warm_req.send().await.map_err(|e| map_reqwest_err(backend, e))?;
            let warm_status = warm_resp.status();
            if warm_status.is_success() {
                return Ok(format!("Loaded '{model_id}' on unsloth"));
            }
            // Fall back to /v1/load with full local path when chat warmup isn't implemented (404/405).
            if warm_status != reqwest::StatusCode::NOT_FOUND
                && warm_status != reqwest::StatusCode::METHOD_NOT_ALLOWED
            {
                let detail = extract_action_error_snippet(
                    warm_resp.text().await.unwrap_or_default(),
                    api_key.as_ref(),
                );
                warn!(status = %warm_status, model = %model_id, "unsloth model load failed");
                return Err(ModelActionError {
                    kind: ModelActionErrorKind::Upstream,
                    message: format_http_action_error(
                        "unsloth",
                        "loading",
                        model_id,
                        warm_status,
                        &detail,
                    ),
                });
            }
            let model_path = resolve_unsloth_load_path(config.models_dir.as_deref(), model_id);
            let url = format!("{base}/v1/load");
            let payload = serde_json::json!({ "model_path": model_path });
            let req = apply_auth(
                client.post(&url).timeout(ACTION_TIMEOUT).json(&payload),
                api_key.as_ref(),
            );
            let resp = req.send().await.map_err(|e| map_reqwest_err(backend, e))?;
            let status = resp.status();
            if status.is_success() {
                Ok(format!("Loaded '{model_id}' on unsloth"))
            } else if status == reqwest::StatusCode::NOT_FOUND
                || status == reqwest::StatusCode::METHOD_NOT_ALLOWED
            {
                Err(ModelActionError {
                    kind: ModelActionErrorKind::Unsupported,
                    message: format!(
                        "unsloth at {base} does not expose /v1/load (HTTP {status}); load models in Unsloth Studio or via first inference request"
                    ),
                })
            } else {
                let detail = extract_action_error_snippet(
                    resp.text().await.unwrap_or_default(),
                    api_key.as_ref(),
                );
                warn!(status = %status, model = %model_id, "unsloth model load failed");
                Err(ModelActionError {
                    kind: ModelActionErrorKind::Upstream,
                    message: format_http_action_error("unsloth", "loading", model_id, status, &detail),
                })
            }
        }
        BackendKind::Strata => {
            let url = format!("{base}/v1/load");
            let payload = serde_json::json!({ "model": model_id });
            let resp = client
                .post(&url)
                .timeout(ACTION_TIMEOUT)
                .json(&payload)
                .send()
                .await
                .map_err(|e| map_reqwest_err(backend, e))?;
            let status = resp.status();
            if status.is_success() {
                Ok(format!("Loaded '{model_id}' on strata"))
            } else if status == reqwest::StatusCode::NOT_FOUND
                || status == reqwest::StatusCode::METHOD_NOT_ALLOWED
            {
                let detail = extract_action_error_snippet(resp.text().await.unwrap_or_default(), None);
                if detail.to_ascii_lowercase().contains("model not found") {
                    Err(ModelActionError {
                        kind: ModelActionErrorKind::Upstream,
                        message: format_http_action_error("strata", "loading", model_id, status, &detail),
                    })
                } else {
                    Err(ModelActionError {
                        kind: ModelActionErrorKind::Unsupported,
                        message: format!(
                            "strata at {base} does not expose /v1/load (HTTP {status})"
                        ),
                    })
                }
            } else {
                let detail = extract_action_error_snippet(resp.text().await.unwrap_or_default(), None);
                Err(ModelActionError {
                    kind: ModelActionErrorKind::Upstream,
                    message: format_http_action_error("strata", "loading", model_id, status, &detail),
                })
            }
        }
        BackendKind::LlamaServer => {
            let url = format!("{base}/models/load");
            let payload = serde_json::json!({ "model": model_id });
            let resp = client
                .post(&url)
                .timeout(ACTION_TIMEOUT)
                .json(&payload)
                .send()
                .await
                .map_err(|e| map_reqwest_err(backend, e))?;
            let status = resp.status();
            if status.is_success() {
                wait_for_llama_model_state(client, base, model_id, true).await?;
                Ok(format!("Loaded '{model_id}' on llama-server"))
            } else if status == reqwest::StatusCode::NOT_FOUND
                || status == reqwest::StatusCode::METHOD_NOT_ALLOWED
                || status == reqwest::StatusCode::NOT_IMPLEMENTED
            {
                Err(ModelActionError {
                    kind: ModelActionErrorKind::Unsupported,
                    message: format!("llama-server at {base} is not in router mode (HTTP {status})"),
                })
            } else {
                let detail = extract_action_error_snippet(resp.text().await.unwrap_or_default(), None);
                Err(ModelActionError {
                    kind: ModelActionErrorKind::Upstream,
                    message: format_http_action_error("llama-server", "loading", model_id, status, &detail),
                })
            }
        }
        BackendKind::LmStudio
        | BackendKind::Vllm
        | BackendKind::Sglang
        | BackendKind::Mlx => Err(ModelActionError {
            kind: ModelActionErrorKind::Unsupported,
            message: format!(
                "{backend} manages model loading automatically in its own runtime; select models directly via /v1/chat/completions"
            ),
        }),
        BackendKind::Remote => Err(ModelActionError {
            kind: ModelActionErrorKind::Unsupported,
            message: "Load/unload actions are not supported directly on remote proxy nodes"
                .to_string(),
        }),
    }
}

pub async fn unload_model(
    client: &reqwest::Client,
    config: &AppConfig,
    backend: BackendKind,
    model_id: &str,
) -> Result<String, ModelActionError> {
    let base = backend_base_url(config, backend).trim_end_matches('/');
    match backend {
        BackendKind::Ollama => {
            let url = format!("{base}/api/generate");
            let payload = serde_json::json!({
                "model": model_id,
                "prompt": "",
                "stream": false,
                "keep_alive": 0,
            });
            let resp = client
                .post(&url)
                .timeout(ACTION_TIMEOUT)
                .json(&payload)
                .send()
                .await
                .map_err(|e| map_reqwest_err(backend, e))?;
            if resp.status().is_success() {
                Ok(format!("Unloaded '{model_id}' from ollama"))
            } else {
                let status = resp.status();
                let detail = extract_action_error_snippet(resp.text().await.unwrap_or_default(), None);
                Err(ModelActionError {
                    kind: ModelActionErrorKind::Upstream,
                    message: format_http_action_error("ollama", "unloading", model_id, status, &detail),
                })
            }
        }
        BackendKind::Unsloth => {
            let api_key = config.resolve_unsloth_api_key();
            let is_image = model_id.to_ascii_lowercase().contains("qwen-image");
            let (url, payload) = if is_image {
                (
                    format!("{base}/api/inference/images/unload"),
                    serde_json::json!({}),
                )
            } else {
                (
                    format!("{base}/v1/unload"),
                    serde_json::json!({ "model_path": model_id }),
                )
            };
            let req = apply_auth(client.post(&url).timeout(ACTION_TIMEOUT).json(&payload), api_key.as_ref());
            let resp = req.send().await.map_err(|e| map_reqwest_err(backend, e))?;
            let status = resp.status();
            if status.is_success() {
                Ok(format!("Unloaded '{model_id}' from unsloth"))
            } else if status == reqwest::StatusCode::NOT_FOUND
                || status == reqwest::StatusCode::METHOD_NOT_ALLOWED
            {
                Err(ModelActionError {
                    kind: ModelActionErrorKind::Unsupported,
                    message: format!(
                        "unsloth at {base} does not expose /v1/unload (HTTP {status}); unload models in Unsloth Studio"
                    ),
                })
            } else {
                let detail = extract_action_error_snippet(resp.text().await.unwrap_or_default(), api_key.as_ref());
                warn!(status = %status, model = %model_id, "unsloth model unload failed");
                Err(ModelActionError {
                    kind: ModelActionErrorKind::Upstream,
                    message: format_http_action_error("unsloth", "unloading", model_id, status, &detail),
                })
            }
        }
        BackendKind::Strata => {
            let url = format!("{base}/v1/unload");
            let payload = serde_json::json!({ "model": model_id });
            let resp = client
                .post(&url)
                .timeout(ACTION_TIMEOUT)
                .json(&payload)
                .send()
                .await
                .map_err(|e| map_reqwest_err(backend, e))?;
            let status = resp.status();
            if status.is_success() {
                Ok(format!("Unloaded '{model_id}' from strata"))
            } else if status == reqwest::StatusCode::NOT_FOUND
                || status == reqwest::StatusCode::METHOD_NOT_ALLOWED
            {
                let detail = extract_action_error_snippet(resp.text().await.unwrap_or_default(), None);
                if detail.to_ascii_lowercase().contains("model not found") {
                    Err(ModelActionError {
                        kind: ModelActionErrorKind::Upstream,
                        message: format_http_action_error("strata", "unloading", model_id, status, &detail),
                    })
                } else {
                    Err(ModelActionError {
                        kind: ModelActionErrorKind::Unsupported,
                        message: format!(
                            "strata at {base} does not expose /v1/unload (HTTP {status})"
                        ),
                    })
                }
            } else {
                let detail = extract_action_error_snippet(resp.text().await.unwrap_or_default(), None);
                Err(ModelActionError {
                    kind: ModelActionErrorKind::Upstream,
                    message: format_http_action_error("strata", "unloading", model_id, status, &detail),
                })
            }
        }
        BackendKind::LlamaServer => {
            let url = format!("{base}/models/unload");
            let payload = serde_json::json!({ "model": model_id });
            let resp = client
                .post(&url)
                .timeout(ACTION_TIMEOUT)
                .json(&payload)
                .send()
                .await
                .map_err(|e| map_reqwest_err(backend, e))?;
            let status = resp.status();
            if status.is_success() {
                wait_for_llama_model_state(client, base, model_id, false).await?;
                Ok(format!("Unloaded '{model_id}' from llama-server"))
            } else if status == reqwest::StatusCode::NOT_FOUND
                || status == reqwest::StatusCode::METHOD_NOT_ALLOWED
                || status == reqwest::StatusCode::NOT_IMPLEMENTED
            {
                Err(ModelActionError {
                    kind: ModelActionErrorKind::Unsupported,
                    message: format!("llama-server at {base} is not in router mode (HTTP {status})"),
                })
            } else {
                let detail = extract_action_error_snippet(resp.text().await.unwrap_or_default(), None);
                Err(ModelActionError {
                    kind: ModelActionErrorKind::Upstream,
                    message: format_http_action_error("llama-server", "unloading", model_id, status, &detail),
                })
            }
        }
        BackendKind::LmStudio
        | BackendKind::Vllm
        | BackendKind::Sglang
        | BackendKind::Mlx => Err(ModelActionError {
            kind: ModelActionErrorKind::Unsupported,
            message: format!(
                "{backend} manages model loading automatically in its own runtime; select models directly via /v1/chat/completions"
            ),
        }),
        BackendKind::Remote => Err(ModelActionError {
            kind: ModelActionErrorKind::Unsupported,
            message: "Load/unload actions are not supported directly on remote proxy nodes"
                .to_string(),
        }),
    }
}

async fn wait_for_llama_model_state(
    client: &reqwest::Client,
    base_url: &str,
    model_id: &str,
    want_loaded: bool,
) -> Result<(), ModelActionError> {
    let models_url = format!("{base_url}/v1/models");
    let deadline = Instant::now() + ACTION_TIMEOUT;
    let mut saw_loading = false;

    while Instant::now() < deadline {
        if let Ok(resp) = client
            .get(&models_url)
            .timeout(Duration::from_secs(5))
            .send()
            .await
            && resp.status().is_success()
            && let Ok(body) = resp.json::<Value>().await
            && let Some(items) = body.get("data").and_then(Value::as_array)
            && let Some(item) = items.iter().find(|it| {
                it.get("id")
                    .and_then(Value::as_str)
                    .is_some_and(|id| id == model_id)
            })
        {
            let status_obj = item.get("status");
            let status_val = status_obj
                .and_then(|s| s.get("value"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_ascii_lowercase();
            let failed = status_obj
                .and_then(|s| s.get("failed"))
                .and_then(Value::as_bool)
                .unwrap_or(false);

            if want_loaded {
                if status_val == "loaded" {
                    return Ok(());
                }
                if status_val == "loading" {
                    saw_loading = true;
                } else if failed || (saw_loading && status_val == "unloaded") {
                    let exit_code = status_obj
                        .and_then(|s| s.get("exit_code"))
                        .and_then(Value::as_i64);
                    let detail = match exit_code {
                        Some(code) => format!("child exited with code {code}"),
                        None => "child failed to start".to_string(),
                    };
                    return Err(ModelActionError {
                        kind: ModelActionErrorKind::Upstream,
                        message: format!(
                            "llama-server failed while loading '{model_id}': {detail}"
                        ),
                    });
                }
            } else if status_val == "unloaded" {
                return Ok(());
            }
        }
        tokio::time::sleep(Duration::from_millis(250)).await;
    }

    Err(ModelActionError {
        kind: ModelActionErrorKind::Upstream,
        message: format!(
            "timed out waiting for llama-server to {} '{model_id}'",
            if want_loaded { "load" } else { "unload" }
        ),
    })
}

fn resolve_unsloth_load_path(models_dir: Option<&std::path::Path>, model_id: &str) -> String {
    if let Some(dir) = models_dir {
        let candidate = dir.join(model_id);
        if candidate.exists() {
            return candidate.to_string_lossy().to_string();
        }
    }
    model_id.to_string()
}

fn extract_action_error_snippet(body: String, api_key: Option<&SecretString>) -> String {
    let raw = if let Ok(val) = serde_json::from_str::<Value>(&body) {
        val.get("error")
            .and_then(|e| e.get("message").or(Some(e)))
            .or_else(|| val.get("detail"))
            .and_then(Value::as_str)
            .map(ToString::to_string)
            .unwrap_or_else(|| body.trim().to_string())
    } else {
        body.trim().to_string()
    };
    let mut cleaned = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    if let Some(secret) = api_key {
        let s = secret.expose().trim();
        if !s.is_empty() && cleaned.contains(s) {
            cleaned = cleaned.replace(s, "[REDACTED]");
        }
    }
    cleaned.chars().take(200).collect()
}

fn format_http_action_error(
    backend: &str,
    action: &str,
    model_id: &str,
    status: reqwest::StatusCode,
    detail: &str,
) -> String {
    if detail.is_empty() {
        format!("{backend} returned HTTP {status} while {action} '{model_id}'")
    } else {
        format!("{backend} returned HTTP {status} while {action} '{model_id}': {detail}")
    }
}

fn map_reqwest_err(backend: BackendKind, err: reqwest::Error) -> ModelActionError {
    if err.is_connect() || err.is_timeout() {
        ModelActionError {
            kind: ModelActionErrorKind::Offline,
            message: format!("{backend} backend is offline or unreachable"),
        }
    } else {
        ModelActionError {
            kind: ModelActionErrorKind::Upstream,
            message: format!("{backend} request failed: {}", err.without_url()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backoff_doubles_and_caps_at_15s() {
        let b1 = next_backoff(INITIAL_BACKOFF);
        assert_eq!(b1, Duration::from_secs(3));
        let b2 = next_backoff(b1);
        assert_eq!(b2, Duration::from_secs(6));
        let b3 = next_backoff(b2);
        assert_eq!(b3, Duration::from_secs(12));
        let b4 = next_backoff(b3);
        assert_eq!(b4, Duration::from_secs(15));
        let b5 = next_backoff(b4);
        assert_eq!(b5, Duration::from_secs(15));
    }

    #[test]
    fn parse_openai_models_detects_loaded_flag() {
        let payload = serde_json::json!({
            "data": [
                {"id": "Qwen4-35B-A3B/UD-Q4_K_XL", "loaded": true, "context_length": 65536},
                {"id": "Inkling-2-Mini/UD-Q4_K_XL", "loaded": false}
            ]
        });
        let (state, meta) = parse_openai_models_payload(&payload);
        assert!(state.online);
        assert_eq!(state.models.len(), 2);
        assert_eq!(state.loaded_models, vec!["Qwen4-35B-A3B/UD-Q4_K_XL"]);
        assert_eq!(
            meta.get("Qwen4-35B-A3B/UD-Q4_K_XL")
                .and_then(|m| m.context_length),
            Some(65536)
        );
    }

    #[test]
    fn parse_llama_server_router_models_payload() {
        let payload = serde_json::json!({
            "object": "list",
            "data": [
                {"id": "Falcon-H1R-7B", "status": {"value": "loaded"}},
                {"id": "molmoweb2-4B", "status": {"value": "unloaded"}}
            ]
        });
        let (state, meta) = parse_openai_models_payload(&payload);
        assert!(state.online);
        assert_eq!(state.models, vec!["Falcon-H1R-7B", "molmoweb2-4B"]);
        assert_eq!(state.loaded_models, vec!["Falcon-H1R-7B"]);
        assert!(meta["Falcon-H1R-7B"].loaded);
        assert!(!meta["molmoweb2-4B"].loaded);
    }

    #[test]
    fn parse_unsloth_max_context_length() {
        let payload = serde_json::json!({
            "data": [
                {"id": "Qwen4-35B-A3B/UD-Q4_K_XL", "loaded": false, "max_context_length": 1048576, "status": {"value": "unloaded"}}
            ]
        });
        let (state, meta) = parse_openai_models_payload(&payload);
        assert!(state.online);
        assert_eq!(
            meta["Qwen4-35B-A3B/UD-Q4_K_XL"].context_length,
            Some(1_048_576)
        );
    }

    #[test]
    fn parse_remote_models_skips_transitive_peer_models_and_deduplicates() {
        let payload = serde_json::json!({
            "object": "list",
            "data": [
                {"id": "gemma-4-26B-A4B-it", "owned_by": "llama-server", "backend": "llama-server"},
                {"id": "gemma-4-26B-A4B-it", "owned_by": "llama-server"},
                {"id": "Ananke/ornith", "owned_by": "remote", "backend": "remote", "node": "Ananke"},
                {"id": "Ananke/NYX/qwen4", "node": "Ananke"},
                {"id": "colab/Qwen3.8-27B-Coder390", "owned_by": "remote"},
                {"id": "ornith-ai/Ornith-1.5-122B", "owned_by": "vllm"},
                {"id": "mmproj-BF16.gguf", "owned_by": "llama-server"}
            ]
        });
        let models = parse_remote_models_payload(&payload, false);
        assert_eq!(
            models,
            vec![
                "gemma-4-26B-A4B-it".to_string(),
                "ornith-ai/Ornith-1.5-122B".to_string(),
            ]
        );
    }

    #[test]
    fn parse_remote_models_strips_gemini_models_prefix() {
        let payload = serde_json::json!({
            "models": [
                {"name": "models/gemini-2.5-pro"},
                {"name": "models/gemini-2.5-flash"},
                {"name": "gemini-2.0-flash"}
            ]
        });
        let models = parse_remote_models_payload(&payload, true);
        assert_eq!(
            models,
            vec![
                "gemini-2.5-pro".to_string(),
                "gemini-2.5-flash".to_string(),
                "gemini-2.0-flash".to_string(),
            ]
        );
    }

    #[test]
    fn remote_probe_ttl_protects_https_cloud_providers_from_rate_limits() {
        assert_eq!(
            remote_probe_ttl("http://100.64.0.10:11435", true, None),
            REMOTE_CACHE_TTL
        );
        assert_eq!(
            remote_probe_ttl("http://100.64.0.10:11435", false, Some("timeout")),
            REMOTE_OFFLINE_TTL
        );
        assert_eq!(
            remote_probe_ttl("https://api.kimi.ai/coding/v1", true, None),
            REMOTE_CLOUD_CACHE_TTL
        );
        assert_eq!(
            remote_probe_ttl("https://api.kimi.ai/coding/v1", false, Some("HTTP 403")),
            REMOTE_CLOUD_RATE_LIMIT_TTL
        );
        assert_eq!(
            remote_probe_ttl("https://api.openai.com/v1", false, Some("timeout")),
            REMOTE_CLOUD_ERROR_TTL
        );
    }

    #[test]
    fn remote_prober_single_timeout_grace_prevents_nyx_offline_flap() {
        let nyx_url = "http://100.64.0.10:11435";
        let now = Instant::now();

        // (a) First probe succeeds -> online = true, consecutive_timeouts = 0
        let first = resolve_remote_probe_cache_update(
            nyx_url,
            false,
            None,
            true,
            12.5,
            vec!["qwen4".to_string()],
            None,
        );
        assert!(first.online);
        assert_eq!(first.consecutive_timeouts, 0);
        assert_eq!(first.models, vec!["qwen4".to_string()]);
        assert_eq!(first.ttl, REMOTE_CACHE_TTL);

        let entry_online = RemoteNodeCacheEntry {
            url: nyx_url.to_string(),
            online: first.online,
            latency_ms: first.latency_ms,
            models: first.models.clone(),
            error: first.error.clone(),
            consecutive_timeouts: first.consecutive_timeouts,
            next_probe_after: now + first.ttl,
        };

        // (b) Non-ephemeral previously-online peer hits 1 "timeout" -> grace keeps online = true,
        // preserves cached models, sets consecutive_timeouts = 1, ttl = REMOTE_RETRY_GRACE_TTL
        let single_timeout = resolve_remote_probe_cache_update(
            nyx_url,
            false,
            Some(&entry_online),
            false,
            0.0,
            Vec::new(),
            Some("timeout".to_string()),
        );
        assert!(single_timeout.online);
        assert_eq!(single_timeout.latency_ms, 12.5);
        assert_eq!(single_timeout.models, vec!["qwen4".to_string()]);
        assert_eq!(single_timeout.error, None);
        assert_eq!(single_timeout.consecutive_timeouts, 1);
        assert_eq!(single_timeout.ttl, REMOTE_RETRY_GRACE_TTL);

        let entry_grace = RemoteNodeCacheEntry {
            url: nyx_url.to_string(),
            online: single_timeout.online,
            latency_ms: single_timeout.latency_ms,
            models: single_timeout.models.clone(),
            error: single_timeout.error.clone(),
            consecutive_timeouts: single_timeout.consecutive_timeouts,
            next_probe_after: now + single_timeout.ttl,
        };

        // (c) Second consecutive "timeout" -> flips online = false, consecutive_timeouts = 2
        let second_timeout = resolve_remote_probe_cache_update(
            nyx_url,
            false,
            Some(&entry_grace),
            false,
            0.0,
            Vec::new(),
            Some("timeout".to_string()),
        );
        assert!(!second_timeout.online);
        assert_eq!(second_timeout.consecutive_timeouts, 2);
        assert_eq!(second_timeout.error.as_deref(), Some("timeout"));
        assert_eq!(second_timeout.ttl, REMOTE_OFFLINE_TTL);

        // (d) Immediate TCP "offline" on a previously-online peer -> flips online = false immediately
        let immediate_offline = resolve_remote_probe_cache_update(
            nyx_url,
            false,
            Some(&entry_online),
            false,
            0.0,
            Vec::new(),
            Some("offline".to_string()),
        );
        assert!(!immediate_offline.online);
        assert_eq!(immediate_offline.consecutive_timeouts, 2);
        assert_eq!(immediate_offline.error.as_deref(), Some("offline"));
        assert_eq!(immediate_offline.ttl, REMOTE_OFFLINE_TTL);
    }
}
