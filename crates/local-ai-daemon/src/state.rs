#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use local_ai_core::{
    AppConfig, BackendKind, DashboardSnapshot, HardwareSnapshot, HostProfile, InferenceMetrics,
    MemoryHeadroom, ModelRegistry, StreamEvent, TelemetryCollector, TelemetryStore,
};
use tokio::sync::{RwLock, broadcast, watch};
use tracing::{info, warn};

use crate::backends::{BackendProber, ProbeSnapshot};
use crate::wakelock::WakeLockManager;

const EVENT_CHANNEL_CAPACITY: usize = 256;
const SAMPLE_INTERVAL: Duration = Duration::from_secs(1);
const ROLLUP_INTERVAL_TICKS: u64 = 60;
const PRUNE_INTERVAL_TICKS: u64 = 3600;
const TPS_IDLE_TIMEOUT: Duration = Duration::from_secs(4);

#[derive(Debug, Default)]
pub struct RuntimeMetrics {
    pub active_requests: HashMap<(BackendKind, String), u32>,
    pub total_active_requests: u32,
    pub decode_tps: f64,
    pub prefill_tps: f64,
    pub strata_decode_tps: f64,
    pub ollama_decode_tps: f64,
    pub model_decode_tps: HashMap<String, f64>,
    pub model_prefill_tps: HashMap<String, f64>,
    last_token_ts: Option<Instant>,
    model_last_token_ts: HashMap<String, Instant>,
}

impl RuntimeMetrics {
    pub fn record_token(&mut self, backend: BackendKind, model: &str, now: Instant) -> f64 {
        let key = format!("{backend}:{model}");
        let model_tps = if let Some(prev) = self.model_last_token_ts.insert(key.clone(), now) {
            let dt = now.duration_since(prev).as_secs_f64();
            if dt > 0.001 && dt < 5.0 {
                let inst_tps = (1.0 / dt).min(500.0);
                let prev_ema = self.model_decode_tps.get(&key).copied().unwrap_or(inst_tps);
                let ema = prev_ema * 0.75 + inst_tps * 0.25;
                self.model_decode_tps.insert(key, ema);
                ema
            } else {
                self.model_decode_tps.get(&key).copied().unwrap_or(0.0)
            }
        } else {
            self.model_decode_tps.get(&key).copied().unwrap_or(0.0)
        };

        self.last_token_ts = Some(now);
        if model_tps > 0.0 {
            self.decode_tps = model_tps;
            match backend {
                BackendKind::Strata => self.strata_decode_tps = model_tps,
                BackendKind::Ollama => self.ollama_decode_tps = model_tps,
                BackendKind::Unsloth | BackendKind::LlamaServer => {}
            }
        }
        model_tps
    }

    pub fn decay_if_idle(&mut self, now: Instant) {
        if let Some(last) = self.last_token_ts
            && now.duration_since(last) > TPS_IDLE_TIMEOUT
            && self.total_active_requests == 0
        {
            self.decode_tps = 0.0;
            self.strata_decode_tps = 0.0;
            self.ollama_decode_tps = 0.0;
        }
    }
}

pub struct ActiveRequestGuard {
    runtime: Arc<Mutex<RuntimeMetrics>>,
    key: (BackendKind, String),
}

impl Drop for ActiveRequestGuard {
    fn drop(&mut self) {
        if let Ok(mut rt) = self.runtime.lock() {
            rt.total_active_requests = rt.total_active_requests.saturating_sub(1);
            if let Some(count) = rt.active_requests.get_mut(&self.key) {
                *count = count.saturating_sub(1);
                if *count == 0 {
                    rt.active_requests.remove(&self.key);
                }
            }
        }
    }
}

pub struct DaemonState {
    pub config: AppConfig,
    pub registry: ModelRegistry,
    pub client: reqwest::Client,
    pub prober: BackendProber,
    pub store: Arc<Mutex<TelemetryStore>>,
    pub collector: Arc<Mutex<TelemetryCollector>>,
    pub host_profile: HostProfile,
    pub wake_lock: WakeLockManager,
    pub events_tx: broadcast::Sender<StreamEvent>,
    pub latest_hardware: Arc<RwLock<HardwareSnapshot>>,
    pub latest_snapshot: Arc<RwLock<Option<DashboardSnapshot>>>,
    pub runtime: Arc<Mutex<RuntimeMetrics>>,
}

impl DaemonState {
    pub fn new(
        config: AppConfig,
        store: TelemetryStore,
        mut collector: TelemetryCollector,
    ) -> Self {
        let host_profile = collector.host_profile().clone();
        let initial_hw = collector.sample();
        let wake_mode = config.effective_wake_lock_mode(host_profile.is_laptop);
        let wake_lock = WakeLockManager::new(wake_mode);
        let registry = ModelRegistry::with_custom_entries(config.custom_aliases.clone());
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        let prober = BackendProber::new();
        let (events_tx, _) = broadcast::channel(EVENT_CHANNEL_CAPACITY);

        Self {
            config,
            registry,
            client,
            prober,
            store: Arc::new(Mutex::new(store)),
            collector: Arc::new(Mutex::new(collector)),
            host_profile,
            wake_lock,
            events_tx,
            latest_hardware: Arc::new(RwLock::new(initial_hw)),
            latest_snapshot: Arc::new(RwLock::new(None)),
            runtime: Arc::new(Mutex::new(RuntimeMetrics::default())),
        }
    }

    pub fn enter_request(&self, backend: BackendKind, model: &str) -> ActiveRequestGuard {
        let key = (backend, model.to_string());
        if let Ok(mut rt) = self.runtime.lock() {
            rt.total_active_requests = rt.total_active_requests.saturating_add(1);
            *rt.active_requests.entry(key.clone()).or_insert(0) += 1;
        }
        ActiveRequestGuard {
            runtime: Arc::clone(&self.runtime),
            key,
        }
    }

    pub fn record_token_peek(&self, backend: BackendKind, model: &str, token: &str, done: bool) {
        let now = Instant::now();
        let decode_tps = self
            .runtime
            .lock()
            .map(|mut rt| {
                if !done && !token.is_empty() {
                    rt.record_token(backend, model, now)
                } else {
                    rt.decode_tps
                }
            })
            .unwrap_or(0.0);

        let _ = self.events_tx.send(StreamEvent::TokenPeek {
            model: model.to_string(),
            backend,
            token: token.to_string(),
            decode_tps,
            done,
        });
    }

    /// Records a completed non-streaming (`stream: false`) response so DSPy/LiteLLM/curl
    /// clients still show up in Token Peek and update live `decode_tps`/`prefill_tps`.
    pub fn record_completed_response(
        &self,
        backend: BackendKind,
        model: &str,
        text: &str,
        decode_tps: f64,
        prefill_tps: f64,
    ) {
        let now = Instant::now();
        let recorded_tps = self
            .runtime
            .lock()
            .map(|mut rt| {
                let key = format!("{backend}:{model}");
                if decode_tps > 0.0 {
                    rt.model_decode_tps.insert(key.clone(), decode_tps);
                    rt.decode_tps = decode_tps;
                    rt.last_token_ts = Some(now);
                    match backend {
                        BackendKind::Strata => rt.strata_decode_tps = decode_tps,
                        BackendKind::Ollama => rt.ollama_decode_tps = decode_tps,
                        BackendKind::Unsloth | BackendKind::LlamaServer => {}
                    }
                }
                if prefill_tps > 0.0 {
                    rt.model_prefill_tps.insert(key, prefill_tps);
                    rt.prefill_tps = prefill_tps;
                }
                if decode_tps > 0.0 {
                    decode_tps
                } else {
                    rt.decode_tps
                }
            })
            .unwrap_or(decode_tps.max(0.0));

        if !text.is_empty() {
            let _ = self.events_tx.send(StreamEvent::TokenPeek {
                model: model.to_string(),
                backend,
                token: text.to_string(),
                decode_tps: recorded_tps,
                done: true,
            });
        }
    }

    pub async fn build_snapshot(
        &self,
        hardware: HardwareSnapshot,
        probe: &ProbeSnapshot,
    ) -> (DashboardSnapshot, InferenceMetrics) {
        let headroom = MemoryHeadroom::from_hardware(&hardware);
        let wake_lock = self.wake_lock.status().await;
        let now_epoch = hardware.ts_epoch;
        let models = self.registry.build_unified_model_list(
            self.config.models_dir.as_deref(),
            &probe.probes,
            now_epoch as i64,
        );
        let local_gguf_count = models.iter().filter(|m| m.available).count() as u32;

        let (ai_mem_gb, strata_mem_gb, ollama_mem_gb) = probe.total_ai_mem_gb();

        let (
            active_counts,
            decode_tps,
            prefill_tps,
            strata_decode_tps,
            ollama_decode_tps,
            model_decode_tps,
            model_prefill_tps,
        ) = {
            let mut rt = self
                .runtime
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            rt.decay_if_idle(Instant::now());
            (
                rt.active_requests.clone(),
                rt.decode_tps,
                rt.prefill_tps,
                rt.strata_decode_tps,
                rt.ollama_decode_tps,
                rt.model_decode_tps.clone(),
                rt.model_prefill_tps.clone(),
            )
        };

        let ms_per_tok = if decode_tps > 0.0 {
            1000.0 / decode_tps
        } else {
            0.0
        };

        let inference = InferenceMetrics {
            ai_mem_gb,
            strata_mem_gb,
            ollama_mem_gb,
            decode_tps,
            prefill_tps,
            strata_decode_tps,
            ollama_decode_tps,
            ms_per_tok,
            mtp_accept_pct: 0.0,
            unsloth_online: probe.probes.unsloth.online,
            unsloth_latency_ms: probe.unsloth_latency_ms,
            local_gguf_count,
        };

        let slots = probe.build_slots(
            &self.registry,
            &active_counts,
            &model_decode_tps,
            &model_prefill_tps,
        );
        let backends = probe.backend_health_map(&self.config);

        let snapshot = DashboardSnapshot {
            ts_epoch: now_epoch,
            host: self.host_profile.clone(),
            hardware,
            headroom,
            inference: inference.clone(),
            wake_lock,
            backends,
            slots,
            models,
        };

        (snapshot, inference)
    }

    pub async fn current_snapshot(&self) -> DashboardSnapshot {
        let probe = self.prober.probe_all(&self.config, false).await;
        let hw = self.latest_hardware.read().await.clone();
        let (snapshot, _) = self.build_snapshot(hw, &probe).await;
        snapshot
    }
}

pub fn now_epoch() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

pub async fn spawn_sampler_task(
    state: Arc<DaemonState>,
    mut shutdown: watch::Receiver<bool>,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut ticker = tokio::time::interval(SAMPLE_INTERVAL);
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        let mut tick_count: u64 = 0;

        info!("telemetry sampler task started (1Hz)");
        loop {
            tokio::select! {
                _ = shutdown.changed() => {
                    if *shutdown.borrow() {
                        info!("telemetry sampler task stopping");
                        break;
                    }
                }
                _ = ticker.tick() => {
                    tick_count = tick_count.wrapping_add(1);

                    let hw = {
                        let mut collector = state
                            .collector
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        collector.sample()
                    };
                    let probe = state.prober.probe_all(&state.config, false).await;
                    let (snapshot, inference) = state.build_snapshot(hw.clone(), &probe).await;
                    let sample = hw.to_telemetry_sample(&inference);

                    {
                        let mut latest_hw = state.latest_hardware.write().await;
                        *latest_hw = hw;
                    }
                    {
                        let mut latest_snap = state.latest_snapshot.write().await;
                        *latest_snap = Some(snapshot.clone());
                    }

                    {
                        let raw_retention_secs =
                            u64::from(state.config.storage.raw_retention_days) * 86_400;
                        let rollup_retention_secs =
                            u64::from(state.config.storage.rollup_retention_days) * 86_400;
                        let mut store = state
                            .store
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        if let Err(err) = store.insert_sample(&sample) {
                            warn!(error = %err, "failed to persist telemetry sample");
                        }
                        if tick_count.is_multiple_of(ROLLUP_INTERVAL_TICKS)
                            && let Err(err) = store.rollup_completed_minutes(sample.ts)
                        {
                            warn!(error = %err, "failed to rollup 1m telemetry buckets");
                        }
                        if tick_count.is_multiple_of(PRUNE_INTERVAL_TICKS)
                            && let Err(err) = store.prune_retention(
                                sample.ts,
                                raw_retention_secs,
                                rollup_retention_secs,
                            )
                        {
                            warn!(error = %err, "failed to prune telemetry retention");
                        }
                    }

                    let _ = state.events_tx.send(StreamEvent::Snapshot {
                        snapshot: Box::new(snapshot),
                    });
                }
            }
        }
    })
}
