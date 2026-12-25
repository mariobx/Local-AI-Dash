#![forbid(unsafe_code)]

pub mod api;
pub mod config;
pub mod error;
pub mod fit;
pub mod hive;
pub mod models;
pub mod providers;
pub mod store;
pub mod telemetry;
pub mod traces;

pub use api::{
    AliasEntryInfo, AliasesResponse, BackendHealth, BenchmarkRunRequest, BenchmarkRunResponse,
    BenchmarksResponse, CodingEvalAppendResponse, CodingEvalsResponse, DashboardSnapshot,
    HealthResponse, HistoryResponse, ModelActionRequest, ModelActionResponse, ModelSlotInfo,
    ModelsListResponse, OpenAiErrorBody, OpenAiErrorResponse, RemoteNodeStatus,
    SlotResidencyStatus, StreamEvent, WakeLockStatus,
};
pub use config::{
    AppConfig, BackendConfig, RemoteNode, RemoteProtocol, SecretString, StorageConfig, UiConfig,
    WakeLockMode, load_dynamic_nodes,
};
pub use error::{CoreError, CoreResult};
pub use fit::{
    DEFAULT_KV_OVERHEAD_FACTOR, FITS_MARGIN_RATIO, FitEvaluation, MemoryFitStatus, MemoryHeadroom,
    evaluate_model_fit,
};
pub use hive::{
    HIVE_HDR_AGENT, HIVE_HDR_ATTEMPT, HIVE_HDR_CORRELATION, HIVE_HDR_GOAL, HIVE_HDR_ORCHESTRATOR,
    HIVE_HDR_PARENT, HIVE_HDR_REASON, HIVE_HDR_TASK, HiveEvent, HiveEventIngestRequest,
    HiveEventIngestResponse, HiveOrchestratorState, HivePhase, HiveRunSummary,
    HiveSnapshotResponse, HiveTokenKind, truncate_utf8,
};
pub use models::{
    BackendKind, BackendProbeState, BackendProbes, FolderReadiness, ModelRegistry,
    ModelRegistryEntry, ModelType, RouteDecision, UnifiedModelInfo, default_registry,
    scan_folder_readiness, scan_folder_readiness_with_threshold,
};
pub use providers::{
    ProviderPreset, ProviderStatusEntry, ProvidersResponse, SdkConnectSnippet,
    default_provider_presets, default_sdk_snippets, evaluate_provider_statuses,
};
pub use store::{
    BenchmarkRecord, CodingEvalRecord, CodingEvalSummary, CodingTaskBreakdown, HistoryBucket,
    HistoryWindow, METRIC_COLUMNS, ModelProfileEntry, TelemetrySample, TelemetryStore,
    append_coding_eval, load_coding_evals_and_profiles, load_model_profiles,
    normalize_eval_model_key,
};
pub use telemetry::{
    BatteryStatus, HardwareSnapshot, HostProfile, InferenceMetrics, SensorKind, SensorReading,
    SysfsRoots, TelemetryCollector, ZfsArcStats, detect_host_profile,
};
pub use traces::{
    CloudPriceTier, CloudSavingsEstimate, LlmSpanRecord, LlmSpanSummary, TraceAnalyticsResponse,
    TraceBreakdownRow, TraceDetailResponse, TraceFacets, TraceFilter, TraceHardwareContext,
    TraceHardwarePoint, TracePruneResponse, TraceTimeBucket, TracesListResponse,
    default_cloud_price_tiers, estimate_cloud_cost_usd,
};
