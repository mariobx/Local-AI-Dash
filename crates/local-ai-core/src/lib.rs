#![forbid(unsafe_code)]

pub mod api;
pub mod config;
pub mod error;
pub mod fit;
pub mod models;
pub mod store;
pub mod telemetry;

pub use api::{
    AliasEntryInfo, AliasesResponse, BackendHealth, BenchmarkRunRequest, BenchmarkRunResponse,
    BenchmarksResponse, DashboardSnapshot, HealthResponse, HistoryResponse, ModelActionRequest,
    ModelActionResponse, ModelSlotInfo, ModelsListResponse, OpenAiErrorBody, OpenAiErrorResponse,
    SlotResidencyStatus, StreamEvent, WakeLockStatus,
};
pub use config::{
    AppConfig, BackendConfig, RemoteNode, SecretString, StorageConfig, UiConfig, WakeLockMode,
};
pub use error::{CoreError, CoreResult};
pub use fit::{
    DEFAULT_KV_OVERHEAD_FACTOR, FITS_MARGIN_RATIO, FitEvaluation, MemoryFitStatus, MemoryHeadroom,
    evaluate_model_fit,
};
pub use models::{
    BackendKind, BackendProbeState, BackendProbes, FolderReadiness, ModelRegistry,
    ModelRegistryEntry, ModelType, RouteDecision, UnifiedModelInfo, default_registry,
    scan_folder_readiness, scan_folder_readiness_with_threshold,
};
pub use store::{
    BenchmarkRecord, HistoryBucket, HistoryWindow, METRIC_COLUMNS, TelemetrySample, TelemetryStore,
};
pub use telemetry::{
    BatteryStatus, HardwareSnapshot, HostProfile, InferenceMetrics, SensorKind, SensorReading,
    SysfsRoots, TelemetryCollector, ZfsArcStats, detect_host_profile,
};
