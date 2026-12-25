#![forbid(unsafe_code)]

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::f32::consts::{FRAC_PI_2, PI, TAU};
use std::rc::Rc;
use std::time::{Duration, Instant};

use murmur_core::{
    BackendKind, BenchmarkRecord, CodingEvalSummary, DashboardSnapshot, LlmSpanSummary, SwarmEvent,
    SwarmOrchestratorState, SwarmPhase, SwarmRunSummary, SwarmTokenKind, TraceAnalyticsResponse,
    split_orchestrator_id, truncate_utf8,
};
use rust_glass::Painter;
use rust_glass::context::Cursor;
use rust_glass::geometry::lerp;
use rust_glass::input::Key;
use rust_glass::prelude::*;
use rust_glass::text::TextLayout;

use crate::brands::{BrandIconKey, BrandTextureAtlas, draw_brand_texture_medallion};
use crate::client::LiveDataState;
use crate::theme::{
    AccentPreset, BG_ACTIVE, BG_BLACK, BG_ELEVATED, BG_SURFACE, BORDER, BORDER_STRONG,
    BORDER_SUBTLE, DOT_BAD, DOT_IDLE, DOT_OK, DOT_WARN, SEMANTIC_AMBER, SEMANTIC_BLUE,
    SEMANTIC_PURPLE, SEMANTIC_TEAL, TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY, backend_badge_color,
    backend_short_label, card_glass_material, draw_glass_card_frame, draw_rfc_pill, format_tps,
    truncate_chars,
};

// ---------------------------------------------------------------------------
// Geometry, Physics & OLED Palette Constants
// ---------------------------------------------------------------------------

const CORE_SIZE: Vec2 = vec2(176.0, 176.0);
const POD_SIZE: Vec2 = vec2(216.0, 140.0);
const PETAL_SIZE: Vec2 = vec2(172.0, 94.0);
const SPARK_SIZE: Vec2 = vec2(142.0, 24.0);

const RING1_BASE_RADIUS: f32 = 292.0;
const RING2_OFFSET_RADIUS: f32 = 204.0;

const MIN_NODE_PAD: f32 = 28.0;
const MIN_CORE_CLEARANCE: f32 = 34.0;
const MIN_SPARK_PAD: f32 = 12.0;

const MIN_ZOOM: f32 = 0.38;
const MAX_ZOOM: f32 = 2.20;
const DRAG_THRESHOLD_PT: f32 = 5.0;
const WIRE_HIT_THRESHOLD_PT: f32 = 13.0;
const BEZIER_SEGMENTS: usize = 26;

/// True-to-life exit timings: nodes stay solid while active, flash briefly on completion,
/// then glide out naturally (hover or selection pauses fade cleanly at full opacity).
const LIVE_EXIT_HOLD_SECS: f32 = 0.45;
const LIVE_EXIT_FADE_SECS: f32 = 1.80;
const LIVE_ERROR_HOLD_SECS: f32 = 0.85;
const LIVE_ERROR_EXIT_SECS: f32 = 2.80;
const CORE_IDLE_EXIT_SECS: f32 = 4.0;
const CORE_EXIT_FADE_SECS: f32 = 1.4;

/// Command/verify spark pills ("after words") stay on for 4.0s max (paused on hover/select).
const SPARK_COOLDOWN_SECS: f32 = 4.0;
const SPARK_FADE_SECS: f32 = 1.2;

const REPLAY_WINDOWS_SECS: [i64; 3] = [3_600, 21_600, 86_400];
const REPLAY_WINDOW_LABELS: [&str; 3] = ["1H", "6H", "24H"];
const REPLAY_SPEEDS: [f32; 4] = [10.0, 30.0, 60.0, 120.0];
const REPLAY_SPEED_LABELS: [&str; 4] = ["10×", "30×", "60×", "120×"];
const REPLAY_IDLE_GAP_THRESHOLD_MS: i64 = 2_500;
const REPLAY_COMPRESSED_GAP_S: f32 = 0.5;

const MAX_STREAM_BUF_BYTES: usize = 16_384;
const MAX_RETAINED_RUNS: usize = 64;
const TPS_SPARKLINE_CAP: usize = 36;
const TPS_SPARKLINE_SAMPLE_DT: f32 = 0.45;
const ORCH_STALE_IDLE_SECS: f32 = 90.0;

const SWARM_OUTPUT_INK: Color = Color::hex(0xE8E8ED);
const SWARM_THINK_INK: Color = Color::hex(0xC4B5FD);
const SWARM_TOOL_INK: Color = Color::hex(0x7DD3FC);
const SWARM_DOT_GRID: Color = Color::white(0.042);

/// Curated 8-color hardware-exclusive palette for local & remote GPU nodes.
/// Deliberately avoids Kimi cobalt blue (#2563EB) and Claude terracotta orange (#EA723D)
/// so local/remote hardware boxes NEVER collide with cloud vendor outlines!
const DISTINCT_NODE_PALETTE: [Color; 8] = [
    Color::hex(0x30D158), // Hardware Emerald
    Color::hex(0xD946EF), // Hardware Electric Orchid
    Color::hex(0xA3E635), // Hardware Acid Lime
    Color::hex(0xFF375F), // Hardware Neon Coral
    Color::hex(0x2DD4BF), // Hardware Seafoam Teal
    Color::hex(0xFACC15), // Hardware Solar Gold
    Color::hex(0xC084FC), // Hardware Lavender Violet
    Color::hex(0xFB7185), // Hardware Rose
];

/// Signature Google 4-color wave palette for Antigravity Core & Gemini highlights.
const GOOGLE_WAVE_COLORS: [Color; 4] = [
    Color::hex(0x4285F4), // Google Blue
    Color::hex(0xEA4335), // Google Red
    Color::hex(0xFBBC05), // Google Yellow
    Color::hex(0x34A853), // Google Green
];

// ---------------------------------------------------------------------------
// Public API Types
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SwarmAction {
    None,
    /// User clicked "View in Traces" inside a wire/pod inspector.
    JumpToTrace { trace_id: String },
    /// User entered Replay mode or changed replay window -> fetch spans once from SQLite.
    FetchReplayTraces { since_ms: i64 },
    /// User clicked the "Connect" button in the Swarm HUD to launch the Setup Wizard.
    OpenWizard,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum SwarmMode {
    #[default]
    Live,
    Replay,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EndpointBrand {
    Antigravity,
    Nous,
    OpenRouter,
    Kimi,
    Anthropic,
    Gemini,
    OpenAi,
    Copilot,
    DeepSeek,
    Xai,
    Mistral,
    LocalGpu,
    CloudTunnel,
    Generic,
}

impl EndpointBrand {
    fn vendor_color(self) -> Option<Color> {
        match self {
            Self::Antigravity => Some(Color::hex(0x4285F4)),
            Self::Nous => Some(Color::hex(0xF59E0B)),
            Self::OpenRouter => Some(Color::hex(0x6366F1)),
            Self::Kimi => Some(Color::hex(0x2563EB)),
            Self::Anthropic => Some(Color::hex(0xEA723D)),
            Self::Gemini => Some(Color::hex(0x4E8CFF)),
            Self::OpenAi => Some(Color::hex(0x10A37F)),
            Self::Copilot => Some(Color::hex(0x58A6FF)),
            Self::DeepSeek => Some(Color::hex(0x4D6BFE)),
            Self::Xai => Some(Color::hex(0xE4E4E7)),
            Self::Mistral => Some(Color::hex(0xFF7000)),
            Self::LocalGpu | Self::CloudTunnel | Self::Generic => None,
        }
    }

    /// Secondary highlight sheen paired with `vendor_color()` for dual-tone box rims.
    fn highlight_color(self, fallback: Color) -> Color {
        match self {
            Self::Kimi => Color::hex(0x60A5FA),       // Ice-cobalt highlight over Moonshot black-blue
            Self::Anthropic => Color::hex(0xFDBA74),  // Warm peach-orange highlight over Anthropic terracotta
            Self::OpenAi => Color::hex(0x34D399),     // Bright emerald-mint highlight
            Self::DeepSeek => Color::hex(0x93C5FD),   // Luminous periwinkle highlight
            Self::Nous => Color::hex(0xFDE68A),       // Warm gold sheen
            Self::OpenRouter => Color::hex(0xA5B4FC), // Indigo-lavender highlight
            Self::Mistral => Color::hex(0xFDE047),    // Solar amber highlight
            Self::Xai => Color::WHITE,                // Titanium highlight
            Self::Gemini | Self::Antigravity => Color::hex(0x60A5FA),
            Self::Copilot => Color::hex(0x93C5FD),
            Self::LocalGpu | Self::CloudTunnel | Self::Generic => {
                fallback.lerp(Color::WHITE, 0.32)
            }
        }
    }

    /// Subtle signature dark-glass interior tint so Kimi feels like Moonshot black-blue,
    /// Claude glows warm dark-terracotta, and local GPUs carry a crisp hardware sheen.
    fn card_glass_tint(self, base: Color) -> Color {
        match self {
            Self::Kimi => Color::hex(0x040A18),       // Deep Moonshot black + midnight cobalt
            Self::Anthropic => Color::hex(0x190B05),  // Deep warm espresso-orange
            Self::OpenAi => Color::hex(0x051510),     // Deep emerald-obsidian
            Self::DeepSeek => Color::hex(0x080D20),   // Deep indigo-obsidian
            Self::Mistral => Color::hex(0x1A0C04),    // Deep blaze-obsidian
            Self::Nous => Color::hex(0x171005),       // Deep gold-obsidian
            _ => BG_SURFACE.lerp(base, 0.08),
        }
    }

    fn is_cloud_vendor(self) -> bool {
        matches!(
            self,
            Self::Nous
                | Self::OpenRouter
                | Self::Kimi
                | Self::Anthropic
                | Self::Gemini
                | Self::OpenAi
                | Self::Copilot
                | Self::DeepSeek
                | Self::Xai
                | Self::Mistral
        )
    }

    fn display_label(self) -> &'static str {
        match self {
            Self::Antigravity => "Antigravity",
            Self::Nous => "Nous Research",
            Self::OpenRouter => "OpenRouter",
            Self::Kimi => "Kimi",
            Self::Anthropic => "Anthropic",
            Self::Gemini => "Gemini",
            Self::OpenAi => "OpenAI",
            Self::Copilot => "Copilot",
            Self::DeepSeek => "DeepSeek",
            Self::Xai => "xAI",
            Self::Mistral => "Mistral",
            Self::LocalGpu => "GPU Node",
            Self::CloudTunnel => "Cloud Tunnel",
            Self::Generic => "Endpoint",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum SwarmSelection {
    Core(String),
    Pod(String),
    Petal(String),
    Wire(String),
    Spark(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum InspectorStreamFilter {
    #[default]
    Split,
    Thinking,
    Output,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum PetalParent {
    Pod(String),
    Petal(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum SparkAnchor {
    Core(String),
    Pod(String),
    Petal(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SparkKind {
    Tool,
    VerifyPass,
    VerifyFail,
}

impl SparkKind {
    fn status_label(self) -> &'static str {
        match self {
            Self::Tool => "RUNNING",
            Self::VerifyPass => "PASS",
            Self::VerifyFail => "FAIL",
        }
    }

    fn accent_color(self) -> Color {
        match self {
            Self::Tool => SWARM_TOOL_INK,
            Self::VerifyPass => DOT_OK,
            Self::VerifyFail => DOT_BAD,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum HitTarget {
    Background,
    Core(String),
    Pod(String),
    Petal(String),
    Wire(String),
    Spark(String),
}

// ---------------------------------------------------------------------------
// Internal Topology, Replay & Animation Models
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct SwarmRun {
    request_id: String,
    correlation_id: Option<String>,
    parent_request_id: Option<String>,
    orchestrator: String,
    agent_name: Option<String>,
    node: String,
    backend: BackendKind,
    model: String,
    asked_model: String,
    task_type: Option<String>,
    route_reason: Option<String>,
    attempt: Option<u32>,
    phase: SwarmPhase,
    started_at_ms: i64,
    ended_at_ms: Option<i64>,
    prompt_preview: String,
    system_preview: Option<String>,
    thinking_buf: String,
    output_buf: String,
    tool_buf: String,
    decode_tps: f64,
    latency_ms: f64,
    ttft_ms: Option<f64>,
    prompt_tokens: u64,
    completion_tokens: u64,
    reasoning_tokens: u64,
    streamed_chunks: u64,
    streamed_bytes_acc: f64,
    reasoning_bytes_acc: f64,
    status_code: u16,
    error: Option<String>,
    trace_id: Option<String>,
    endpoint_id: String,
    is_petal: bool,
    order_idx: u64,
    started_instant: Instant,
    first_token_instant: Option<Instant>,
    last_activity: Instant,
}

impl SwarmRun {
    fn effective_completion_tokens(&self) -> u64 {
        if self.phase.is_terminal() && self.completion_tokens > 0 {
            self.completion_tokens
        } else {
            self.completion_tokens.max(self.streamed_chunks)
        }
    }

    fn effective_latency_ms(&self) -> f64 {
        if self.latency_ms > 0.0 {
            self.latency_ms
        } else if let Some(end) = self.ended_at_ms {
            (end - self.started_at_ms).max(0) as f64
        } else {
            self.started_instant.elapsed().as_secs_f64() * 1000.0
        }
    }

    fn effective_tps(&self) -> f64 {
        if self.decode_tps > 0.0 && self.decode_tps.is_finite() {
            self.decode_tps
        } else if self.streamed_chunks > 0 {
            let elapsed = self.started_instant.elapsed().as_secs_f64().max(0.25);
            self.streamed_chunks as f64 / elapsed
        } else {
            0.0
        }
    }
}

#[derive(Debug, Clone)]
struct EndpointPod {
    id: String,
    node: String,
    model: String,
    backend: BackendKind,
    brand: EndpointBrand,
    color: Color,
    primary_run_id: String,
    run_ids: Vec<String>,
    order_idx: u64,
    pos: Vec2,
    target_pos: Vec2,
    user_offset: Vec2,
    spawn_t: f32,
    fade_t: f32,
    cooldown_elapsed: f32,
    flash_t: f32,
    selected_run_override: Option<String>,
    /// Bounded live throughput ECG ring buffer (`tok/s` sampled every `TPS_SPARKLINE_SAMPLE_DT`).
    tps_history: VecDeque<f32>,
}

#[derive(Debug, Clone)]
struct SubagentPetal {
    request_id: String,
    endpoint_id: String,
    parent: PetalParent,
    badge_label: String,
    order_idx: u64,
    pos: Vec2,
    target_pos: Vec2,
    user_offset: Vec2,
    spawn_t: f32,
    fade_t: f32,
    cooldown_elapsed: f32,
    flash_t: f32,
}

#[derive(Debug, Clone)]
struct ToolSpark {
    id: String,
    anchor: SparkAnchor,
    label: String,
    detail: String,
    kind: SparkKind,
    ts_ms: i64,
    pos: Vec2,
    target_pos: Vec2,
    spawn_t: f32,
    fade_t: f32,
    cooldown_elapsed: f32,
    order_idx: u64,
}

/// Ballistic flint-and-steel ember streak emitted when a command or verify spark strikes.
#[derive(Debug, Clone, Copy)]
struct FlintParticle {
    pos: Vec2,
    prev_pos: Vec2,
    vel: Vec2,
    age: f32,
    lifetime: f32,
    size: f32,
    accent: Color,
    split_done: bool,
}

/// Incandescent white-gold impact star & shock-ring at the exact Core/Pod rim strike point.
#[derive(Debug, Clone, Copy)]
struct FlintStrikeFlash {
    pos: Vec2,
    age: f32,
    duration: f32,
    color: Color,
}

#[derive(Debug, Clone, Copy)]
struct WireParticle {
    t: f32,
    speed: f32,
    /// +1.0 moves outward (Orchestrator -> Endpoint), -1.0 moves inward (return token streak).
    dir: f32,
    size: f32,
    phase_offset: f32,
    strand: u8,
}

#[derive(Debug, Clone)]
struct PromptPacket {
    t: f32,
    speed: f32,
    snippet: String,
}

#[derive(Debug, Clone)]
struct WireAnimState {
    particles: Vec<WireParticle>,
    spawn_accum: f32,
    spawn_seq: u32,
    /// Traveling route deployment progress (`0.0 -> 1.0` over ~0.38s on new Dispatch).
    travel_t: f32,
    impact_triggered: bool,
    /// Traveling mini Liquid Glass prompt capsule gliding `0.0 -> 1.0` along the Bezier wire.
    prompt_packet: Option<PromptPacket>,
    flash_t: f32,
    flash_is_error: bool,
    shimmer_phase: f32,
}

impl Default for WireAnimState {
    fn default() -> Self {
        Self {
            particles: Vec::new(),
            spawn_accum: 0.0,
            spawn_seq: 0,
            travel_t: 1.0,
            impact_triggered: true,
            prompt_packet: None,
            flash_t: 0.0,
            flash_is_error: false,
            shimmer_phase: 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct SwarmCamera {
    pan: Vec2,
    target_pan: Vec2,
    pan_vel: Vec2,
    zoom: f32,
    target_zoom: f32,
    inspector_open_t: f32,
}

impl Default for SwarmCamera {
    fn default() -> Self {
        Self {
            pan: Vec2::ZERO,
            target_pan: Vec2::ZERO,
            pan_vel: Vec2::ZERO,
            zoom: 0.90,
            target_zoom: 0.90,
            inspector_open_t: 0.0,
        }
    }
}

impl SwarmCamera {
    fn world_to_screen(&self, world: Vec2, viewport_center: Vec2) -> Vec2 {
        viewport_center + (world - self.pan) * self.zoom
    }

    fn screen_to_world(&self, screen: Vec2, viewport_center: Vec2) -> Vec2 {
        self.pan + (screen - viewport_center) / self.zoom.max(0.01)
    }

    fn world_rect_to_screen(
        &self,
        center_world: Vec2,
        size_world: Vec2,
        viewport_center: Vec2,
    ) -> Rect {
        let sc = self.world_to_screen(center_world, viewport_center);
        Rect::from_center_size(sc, size_world * self.zoom)
    }
}

#[derive(Debug, Clone)]
struct DragSession {
    target: HitTarget,
    origin_screen: Vec2,
    moved: bool,
}

#[derive(Debug, Clone, Default)]
struct DemoSimState {
    active: bool,
    elapsed: f32,
    step_accum: f32,
    burst_id: u64,
    token_cursor: usize,
    spawned_followup: bool,
    pod1_req: String,
    petal1a_req: String,
    petal1b_req: String,
    petal1c_req: String,
    pod2_req: String,
    petal2a_req: String,
    pod3_req: String,
}

#[derive(Debug, Clone)]
struct ComputedWireGeom {
    wire_key: String,
    request_id: String,
    #[cfg_attr(not(test), allow(dead_code))]
    owner_core_key: String,
    is_ring2: bool,
    thread_count: usize,
    node_color: Color,
    p0_screen: Vec2,
    p1_screen: Vec2,
    p2_screen: Vec2,
    p3_screen: Vec2,
    pill_rect: Rect,
    pill_label: String,
    alpha: f32,
    phase: SwarmPhase,
    is_selected: bool,
    is_hovered: bool,
}

#[derive(Debug, Clone, Copy)]
struct FleetAggregate {
    active_routes: usize,
    total_routes: usize,
    aggregate_tps: f64,
    total_prompt_tokens: u64,
    total_completion_tokens: u64,
    total_reasoning_tokens: u64,
    error_count: usize,
    completed_count: usize,
}

impl FleetAggregate {
    fn error_rate_pct(self) -> f64 {
        let denom = (self.completed_count + self.error_count).max(self.total_routes);
        if denom == 0 {
            0.0
        } else {
            (self.error_count as f64 / denom as f64) * 100.0
        }
    }
}

// ---------------------------------------------------------------------------
// Replay Timelapse Schedule (Smart Idle-Gap Compression)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct ReplayScheduleItem {
    span: LlmSpanSummary,
    comp_start_s: f32,
    comp_token_s: f32,
    comp_end_s: f32,
}

#[derive(Debug, Clone, Copy)]
struct ReplayTimeSegment {
    comp_start_s: f32,
    comp_end_s: f32,
    wall_start_ms: i64,
    wall_end_ms: i64,
}

#[derive(Debug, Clone, Copy)]
struct ReplayTick {
    pos_frac: f32,
    intensity: f32,
    is_error: bool,
}

#[derive(Debug, Clone, Default)]
struct ReplaySchedule {
    items: Vec<ReplayScheduleItem>,
    segments: Vec<ReplayTimeSegment>,
    /// Burst/error ticks (bucketed to <=96 histogram bars for large overnight runs).
    density_ticks: Vec<ReplayTick>,
    total_compressed_s: f32,
}

impl ReplaySchedule {
    fn build(spans: &[LlmSpanSummary]) -> Self {
        if spans.is_empty() {
            return Self::default();
        }
        let mut sorted: Vec<LlmSpanSummary> = spans.to_vec();
        sorted.sort_by_key(|s| s.started_at_ms);

        // Merge overlapping active intervals so any silent gap > 2.5s collapses to 0.5s,
        // while keeping active runs at exact 1:1 wall-clock ratios so sequential calls
        // NEVER artificially overlap into fake concurrent subagent petals.
        let mut bursts: Vec<(i64, i64)> = Vec::new();
        for s in &sorted {
            let st = s.started_at_ms;
            let en = s
                .ended_at_ms
                .max(st + (s.latency_ms.round() as i64).max(1));
            if let Some(last) = bursts.last_mut()
                && st <= last.1 + REPLAY_IDLE_GAP_THRESHOLD_MS
            {
                last.1 = last.1.max(en);
            } else {
                bursts.push((st, en));
            }
        }

        let mut segments: Vec<ReplayTimeSegment> = Vec::new();
        let mut comp_cursor = 0.25_f32;
        for (idx, &(b_start, b_end)) in bursts.iter().enumerate() {
            if idx > 0 {
                let prev_end = bursts[idx - 1].1;
                let raw_gap_ms = (b_start - prev_end).max(0);
                let comp_gap = if raw_gap_ms > REPLAY_IDLE_GAP_THRESHOLD_MS {
                    REPLAY_COMPRESSED_GAP_S
                } else {
                    (raw_gap_ms as f32 / 1000.0).max(0.001)
                };
                segments.push(ReplayTimeSegment {
                    comp_start_s: comp_cursor,
                    comp_end_s: comp_cursor + comp_gap,
                    wall_start_ms: prev_end,
                    wall_end_ms: b_start,
                });
                comp_cursor += comp_gap;
            }
            let raw_dur_s = ((b_end - b_start).max(1) as f32 / 1000.0).max(0.05);
            segments.push(ReplayTimeSegment {
                comp_start_s: comp_cursor,
                comp_end_s: comp_cursor + raw_dur_s,
                wall_start_ms: b_start,
                wall_end_ms: b_end,
            });
            comp_cursor += raw_dur_s;
        }

        let map_wall_to_comp = |ts_ms: i64, segs: &[ReplayTimeSegment]| -> f32 {
            for seg in segs {
                if ts_ms <= seg.wall_start_ms {
                    return seg.comp_start_s;
                }
                if ts_ms <= seg.wall_end_ms {
                    let span_w = (seg.wall_end_ms - seg.wall_start_ms).max(1) as f32;
                    let frac = ((ts_ms - seg.wall_start_ms) as f32 / span_w).clamp(0.0, 1.0);
                    return lerp(seg.comp_start_s, seg.comp_end_s, frac);
                }
            }
            segs.last().map(|s| s.comp_end_s).unwrap_or(0.0)
        };

        let mut items: Vec<ReplayScheduleItem> = Vec::with_capacity(sorted.len());
        let mut max_comp = comp_cursor;
        for span in sorted {
            let st = map_wall_to_comp(span.started_at_ms, &segments);
            let raw_end = span
                .ended_at_ms
                .max(span.started_at_ms + (span.latency_ms.round() as i64).max(1));
            let en = map_wall_to_comp(raw_end, &segments).max(st + 0.001);
            let tok = lerp(st, en, 0.36);
            max_comp = max_comp.max(en + 0.6);
            items.push(ReplayScheduleItem {
                span,
                comp_start_s: st,
                comp_token_s: tok,
                comp_end_s: en,
            });
        }

        let total = max_comp.max(1.0);
        const MAX_HISTOGRAM_BUCKETS: usize = 96;
        let density_ticks: Vec<ReplayTick> = if items.len() <= 64 {
            items
                .iter()
                .map(|it| ReplayTick {
                    pos_frac: (it.comp_start_s / total).clamp(0.0, 1.0),
                    intensity: if it.span.status_ok { 0.70 } else { 1.0 },
                    is_error: !it.span.status_ok,
                })
                .collect()
        } else {
            let mut counts = [0u32; MAX_HISTOGRAM_BUCKETS];
            let mut errs = [false; MAX_HISTOGRAM_BUCKETS];
            for it in &items {
                let f = (it.comp_start_s / total).clamp(0.0, 0.9999);
                let b = ((f * MAX_HISTOGRAM_BUCKETS as f32) as usize).min(MAX_HISTOGRAM_BUCKETS - 1);
                counts[b] = counts[b].saturating_add(1);
                if !it.span.status_ok {
                    errs[b] = true;
                }
            }
            let max_c = counts.iter().copied().max().unwrap_or(1).max(1) as f32;
            let mut out = Vec::with_capacity(MAX_HISTOGRAM_BUCKETS);
            for b in 0..MAX_HISTOGRAM_BUCKETS {
                if counts[b] > 0 {
                    out.push(ReplayTick {
                        pos_frac: (b as f32 + 0.5) / MAX_HISTOGRAM_BUCKETS as f32,
                        intensity: (counts[b] as f32 / max_c).clamp(0.25, 1.0),
                        is_error: errs[b],
                    });
                }
            }
            out
        };

        Self {
            items,
            segments,
            density_ticks,
            total_compressed_s: total,
        }
    }

    /// Finds the active span covering `comp_s` (preferring an error span if multiple overlap),
    /// or the closest span in compressed timeline space for scrubber hover preview.
    fn nearest_item_at(&self, comp_s: f32) -> Option<&ReplayScheduleItem> {
        let mut active_best: Option<&ReplayScheduleItem> = None;
        for it in &self.items {
            if comp_s >= it.comp_start_s && comp_s <= it.comp_end_s {
                match active_best {
                    None => active_best = Some(it),
                    Some(prev) => {
                        if (!it.span.status_ok && prev.span.status_ok)
                            || (it.span.status_ok == prev.span.status_ok
                                && (comp_s - it.comp_start_s).abs()
                                    < (comp_s - prev.comp_start_s).abs())
                        {
                            active_best = Some(it);
                        }
                    }
                }
            }
        }
        if active_best.is_some() {
            return active_best;
        }
        self.items.iter().min_by(|a, b| {
            let da = (comp_s - a.comp_start_s)
                .abs()
                .min((comp_s - a.comp_end_s).abs());
            let db = (comp_s - b.comp_start_s)
                .abs()
                .min((comp_s - b.comp_end_s).abs());
            da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
        })
    }

    fn error_count(&self) -> usize {
        self.items.iter().filter(|it| !it.span.status_ok).count()
    }

    /// Returns the next error span after `comp_s` (wrapping cleanly to the first error).
    fn next_error_after(&self, comp_s: f32) -> Option<&ReplayScheduleItem> {
        self.items
            .iter()
            .find(|it| !it.span.status_ok && it.comp_start_s > comp_s + 0.08)
            .or_else(|| self.items.iter().find(|it| !it.span.status_ok))
    }

    fn wall_ms_at(&self, comp_s: f32) -> Option<i64> {
        let first = self.segments.first()?;
        if comp_s <= first.comp_start_s {
            return Some(first.wall_start_ms);
        }
        for seg in &self.segments {
            if comp_s <= seg.comp_end_s {
                let dur = (seg.comp_end_s - seg.comp_start_s).max(1e-4);
                let frac = ((comp_s - seg.comp_start_s) / dur).clamp(0.0, 1.0);
                let delta = (seg.wall_end_ms - seg.wall_start_ms) as f64 * frac as f64;
                return Some(seg.wall_start_ms + delta.round() as i64);
            }
        }
        self.segments.last().map(|s| s.wall_end_ms)
    }
}

#[derive(Debug, Clone)]
struct ReplayState {
    window_idx: usize,
    speed_idx: usize,
    playing: bool,
    playhead_s: f32,
    schedule: ReplaySchedule,
    last_replay_gen: u64,
    emitted_dispatches: HashSet<String>,
    emitted_tokens: HashSet<String>,
    emitted_completes: HashSet<String>,
    scrub_dragging: bool,
    demo_synthetic: bool,
}

impl Default for ReplayState {
    fn default() -> Self {
        Self {
            window_idx: 1, // 6H default
            speed_idx: 1,  // 30× default
            playing: true,
            playhead_s: 0.0,
            schedule: ReplaySchedule::default(),
            last_replay_gen: 0,
            emitted_dispatches: HashSet::new(),
            emitted_tokens: HashSet::new(),
            emitted_completes: HashSet::new(),
            scrub_dragging: false,
            demo_synthetic: false,
        }
    }
}

// ---------------------------------------------------------------------------
// SwarmGraph: Isolated Topology (Instantiated Independently for Live & Replay)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct SwarmGraph {
    orchestrator: SwarmOrchestratorState,
    /// Distinct active/recent orchestrators for Elastic Multi-Core rendering.
    orchestrators: BTreeMap<String, SwarmOrchestratorState>,
    /// User drag offsets per Orchestrator Core key (`Auto-Arrange` resets to empty).
    core_user_offsets: HashMap<String, Vec2>,
    /// Per-Core idle retraction timers (for secondary project Cores).
    core_cooldowns: HashMap<String, f32>,
    /// Per-Core smooth fade alpha (`1.0` solid -> `0.0` exited) for true-to-life Core lifecycle.
    core_fade: HashMap<String, f32>,
    /// Per-Core quiet seconds with 0 active runs/pods (for honest stale-to-idle decay).
    core_quiet_secs: HashMap<String, f32>,
    runs: HashMap<String, SwarmRun>,
    corr_to_req: HashMap<String, String>,
    req_alias: HashMap<String, String>,
    pods: BTreeMap<String, EndpointPod>,
    petals: BTreeMap<String, SubagentPetal>,
    sparks: BTreeMap<String, ToolSpark>,
    flint_particles: Vec<FlintParticle>,
    flint_flashes: Vec<FlintStrikeFlash>,
    wire_anims: HashMap<String, WireAnimState>,
    node_color_map: HashMap<String, Color>,
    fleet_tps_history: VecDeque<f32>,
    tps_sample_accum: f32,
    /// Real-event-driven Core dispatch/heartbeat shockwave `(progress 0..1, color)`.
    core_pulse: Option<(f32, Color)>,
    /// Seconds elapsed since last orchestrator pulse or active route (for honest idle decay).
    orch_quiet_secs: f32,
    next_order_idx: u64,
}

impl Default for SwarmGraph {
    fn default() -> Self {
        Self {
            orchestrator: SwarmOrchestratorState::default(),
            orchestrators: BTreeMap::new(),
            core_user_offsets: HashMap::new(),
            core_cooldowns: HashMap::new(),
            core_fade: HashMap::new(),
            core_quiet_secs: HashMap::new(),
            runs: HashMap::new(),
            corr_to_req: HashMap::new(),
            req_alias: HashMap::new(),
            pods: BTreeMap::new(),
            petals: BTreeMap::new(),
            sparks: BTreeMap::new(),
            flint_particles: Vec::new(),
            flint_flashes: Vec::new(),
            wire_anims: HashMap::new(),
            node_color_map: HashMap::new(),
            fleet_tps_history: VecDeque::with_capacity(TPS_SPARKLINE_CAP),
            tps_sample_accum: 0.0,
            core_pulse: None,
            orch_quiet_secs: 0.0,
            next_order_idx: 1,
        }
    }
}

impl SwarmGraph {
    fn clear(&mut self) {
        self.orchestrators.clear();
        self.core_user_offsets.clear();
        self.core_cooldowns.clear();
        self.core_fade.clear();
        self.core_quiet_secs.clear();
        self.runs.clear();
        self.corr_to_req.clear();
        self.req_alias.clear();
        self.pods.clear();
        self.petals.clear();
        self.sparks.clear();
        self.flint_particles.clear();
        self.flint_flashes.clear();
        self.wire_anims.clear();
        self.node_color_map.clear();
        self.fleet_tps_history.clear();
        self.tps_sample_accum = 0.0;
        self.core_pulse = None;
        self.orch_quiet_secs = 0.0;
    }

    fn normalize_orch_key(name: &str) -> String {
        let trimmed = name.trim();
        if trimmed.is_empty() {
            "orchestrator".to_string()
        } else {
            let (h, ws) = split_orchestrator_id(trimmed);
            if let Some(w) = ws {
                format!("{} · {}", h.to_ascii_lowercase(), w.to_ascii_lowercase())
            } else {
                h.to_ascii_lowercase()
            }
        }
    }

    /// Resolves a bare harness label (`"Antigravity"`) into an already-tracked workspace Core
    /// (`"Antigravity · FuzzerLLM"` / `"Antigravity · Local-AI-Dash"`) so a 3rd bare harness Core
    /// can NEVER appear alongside workspace-qualified project Cores.
    fn resolve_live_orch_name(&self, raw: &str, node: &str, model: &str) -> String {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return self.orchestrator.name.clone();
        }
        let (harness, ws) = split_orchestrator_id(trimmed);
        if ws.is_some() {
            return trimmed.to_string();
        }
        let best_ws = self
            .orchestrators
            .values()
            .filter(|o| {
                o.workspace.is_some()
                    && split_orchestrator_id(&o.name)
                        .0
                        .eq_ignore_ascii_case(&harness)
            })
            .max_by_key(|o| {
                let mut active_nm = false;
                let mut active_node = false;
                let mut active_any = false;
                for r in self.runs.values() {
                    if !r.phase.is_terminal() && r.orchestrator.eq_ignore_ascii_case(&o.name) {
                        active_any = true;
                        if !node.is_empty() && r.node.eq_ignore_ascii_case(node) {
                            active_node = true;
                            if !model.is_empty() && r.model.eq_ignore_ascii_case(model) {
                                active_nm = true;
                            }
                        }
                    }
                }
                (
                    active_nm,
                    active_node,
                    active_any,
                    !o.status.eq_ignore_ascii_case("idle"),
                    o.updated_at_ms,
                )
            })
            .map(|o| o.name.clone());
        best_ws.unwrap_or_else(|| trimmed.to_string())
    }

    fn upsert_orchestrator(&mut self, incoming: &SwarmOrchestratorState) {
        let raw_clean = incoming.name.trim();
        if raw_clean.is_empty() {
            return;
        }
        let resolved = self.resolve_live_orch_name(raw_clean, "", "");
        let clean = resolved.as_str();
        let key = Self::normalize_orch_key(clean);
        let (_, inferred_ws) = split_orchestrator_id(clean);
        let entry = self
            .orchestrators
            .entry(key.clone())
            .or_insert_with(|| SwarmOrchestratorState {
                name: clean.to_string(),
                workspace: incoming.workspace.clone().or(inferred_ws.clone()),
                ..Default::default()
            });
        entry.name = clean.to_string();
        if incoming.workspace.is_some() {
            entry.workspace = incoming.workspace.clone();
        } else if entry.workspace.is_none() {
            entry.workspace = inferred_ws;
        }
        if incoming.goal.is_some() {
            entry.goal = incoming.goal.clone();
        }
        if !incoming.status.trim().is_empty() {
            entry.status = incoming.status.clone();
        }
        if incoming.active_task.is_some() {
            entry.active_task = incoming.active_task.clone();
        }
        if incoming.detail.is_some() {
            entry.detail = incoming.detail.clone();
        }
        if let Some(ref sid) = incoming.session_id
            && !sid.trim().is_empty()
        {
            entry.session_id = Some(sid.clone());
            if !entry.active_sessions.iter().any(|s| s == sid) {
                entry.active_sessions.push(sid.clone());
                if entry.active_sessions.len() > 16 {
                    let excess = entry.active_sessions.len() - 16;
                    entry.active_sessions.drain(..excess);
                }
            }
        }
        for sid in &incoming.active_sessions {
            if !sid.trim().is_empty() && !entry.active_sessions.iter().any(|s| s == sid) {
                entry.active_sessions.push(sid.clone());
            }
        }
        if entry.active_sessions.len() > 16 {
            let excess = entry.active_sessions.len() - 16;
            entry.active_sessions.drain(..excess);
        }
        entry.updated_at_ms = entry.updated_at_ms.max(incoming.updated_at_ms);
        let has_ws = entry.workspace.is_some();
        self.core_cooldowns.insert(key.clone(), 0.0);
        self.core_fade.insert(key.clone(), 1.0);
        self.core_quiet_secs.insert(key.clone(), 0.0);

        // When a workspace-qualified Core arrives (e.g. `Antigravity · FuzzerLLM`), ALWAYS
        // dissolve any bare harness Core (`antigravity`) and migrate its runs & sparks cleanly so
        // a 3rd bare `Antigravity` Core can NEVER coexist alongside workspace Cores!
        if has_ws {
            let (harness, _) = split_orchestrator_id(clean);
            let bare_key = harness.to_ascii_lowercase();
            if bare_key != key {
                self.orchestrators.remove(&bare_key);
                self.core_cooldowns.remove(&bare_key);
                self.core_fade.remove(&bare_key);
                self.core_quiet_secs.remove(&bare_key);
                for run in self.runs.values_mut() {
                    if Self::normalize_orch_key(&run.orchestrator) == bare_key {
                        run.orchestrator = clean.to_string();
                    }
                }
                for sp in self.sparks.values_mut() {
                    if matches!(&sp.anchor, SparkAnchor::Core(ck) if ck == &bare_key) {
                        sp.anchor = SparkAnchor::Core(key.clone());
                    }
                }
            }
        }
    }

    /// Computes Elastic Multi-Core positions (including per-Core user drag offsets):
    /// - 0 or 1 active orchestrators -> single centered Core at `(0, 0) + offset`.
    /// - 2 distinct orchestrators -> clean dual horizontal Cores at `(-330, 0)` and `(+330, 0)`.
    /// - 3+ distinct orchestrators -> balanced radial ring of branded Cores.
    fn active_cores(&self) -> Vec<(String, Vec2, SwarmOrchestratorState)> {
        let mut by_key: BTreeMap<String, SwarmOrchestratorState> = BTreeMap::new();
        for (k, st) in &self.orchestrators {
            if st.updated_at_ms > 0 {
                by_key.insert(k.clone(), st.clone());
            }
        }
        // Only synthesize fallback Cores for actively in-flight runs (or when no Core exists yet)
        // so terminal completed runs never resurrect a secondary Core that already faded out!
        for run in self.runs.values() {
            if run.phase.is_terminal() && !by_key.is_empty() {
                continue;
            }
            let clean = run.orchestrator.trim();
            if !clean.is_empty() {
                let k = Self::normalize_orch_key(clean);
                let (_, ws) = split_orchestrator_id(clean);
                by_key.entry(k).or_insert_with(|| SwarmOrchestratorState {
                    name: clean.to_string(),
                    workspace: ws,
                    status: if run.phase.is_terminal() {
                        "idle".to_string()
                    } else {
                        "active".to_string()
                    },
                    updated_at_ms: run.started_at_ms,
                    ..Default::default()
                });
            }
        }
        if by_key.len() > 1 {
            let has_real_core = by_key.keys().any(|k| {
                !matches!(
                    k.as_str(),
                    "orchestrator" | "local client" | "curl" | "mcp client"
                )
            });
            if has_real_core {
                by_key.retain(|k, _| {
                    !matches!(
                        k.as_str(),
                        "orchestrator" | "local client" | "curl" | "mcp client"
                    )
                });
            }
        }
        let apply_offset = |key: &str, base: Vec2| -> Vec2 {
            base + self
                .core_user_offsets
                .get(key)
                .copied()
                .unwrap_or(Vec2::ZERO)
        };
        if by_key.len() <= 1 {
            let st = by_key
                .into_values()
                .next()
                .unwrap_or_else(|| self.orchestrator.clone());
            let k = Self::normalize_orch_key(&st.name);
            let pos = apply_offset(&k, Vec2::ZERO);
            return vec![(k, pos, st)];
        }
        let items: Vec<(String, SwarmOrchestratorState)> = by_key.into_iter().collect();
        let n = items.len();
        if n == 2 {
            let p0 = apply_offset(&items[0].0, vec2(-330.0, 0.0));
            let p1 = apply_offset(&items[1].0, vec2(330.0, 0.0));
            return vec![
                (items[0].0.clone(), p0, items[0].1.clone()),
                (items[1].0.clone(), p1, items[1].1.clone()),
            ];
        }
        let ring_r = 290.0 + ((n.saturating_sub(3)) as f32 * 56.0).min(180.0);
        items
            .into_iter()
            .enumerate()
            .map(|(i, (k, st))| {
                let ang = -FRAC_PI_2 + i as f32 * (TAU / n as f32);
                let pos = apply_offset(&k, vec2(ang.cos() * ring_r, ang.sin() * ring_r));
                (k, pos, st)
            })
            .collect()
    }

    fn core_pos_for_key(&self, target_key: &str) -> Vec2 {
        let cores = self.active_cores();
        cores
            .iter()
            .find(|(k, _, _)| k == target_key)
            .map(|(_, pos, _)| *pos)
            .or_else(|| cores.first().map(|(_, pos, _)| *pos))
            .unwrap_or(Vec2::ZERO)
    }

    fn core_pos_for_orchestrator(&self, orch_name: &str) -> Vec2 {
        let target = Self::normalize_orch_key(orch_name);
        self.core_pos_for_key(&target)
    }

    /// Computes a crisp, distinct rim hue for each Core. When 2+ Cores share the same harness
    /// (e.g. `Antigravity · Local-AI-Dash` and `Antigravity · FuzzerLLM`), each project folder
    /// gets its own guaranteed collision-free hue from `DISTINCT_NODE_PALETTE`.
    fn core_rim_color(
        &self,
        core_key: &str,
        cores: &[(String, Vec2, SwarmOrchestratorState)],
    ) -> Color {
        let Some((_, _, st)) = cores.iter().find(|(k, _, _)| k == core_key) else {
            return SEMANTIC_TEAL;
        };
        let (harness, _) = split_orchestrator_id(&st.name);
        let h_lower = harness.to_ascii_lowercase();
        let same_harness_keys: Vec<&str> = cores
            .iter()
            .filter(|(_, _, s)| split_orchestrator_id(&s.name).0.eq_ignore_ascii_case(&h_lower))
            .map(|(k, _, _)| k.as_str())
            .collect();
        if same_harness_keys.len() >= 2 {
            let mut used: HashSet<u32> = HashSet::new();
            for sk in same_harness_keys {
                let ws_seed = cores
                    .iter()
                    .find(|(k, _, _)| k == sk)
                    .and_then(|(_, _, s)| {
                        s.workspace
                            .clone()
                            .or_else(|| split_orchestrator_id(&s.name).1)
                    })
                    .unwrap_or_else(|| sk.to_string());
                let start = fnv1a_index(&ws_seed.to_ascii_lowercase(), DISTINCT_NODE_PALETTE.len());
                let chosen = (0..DISTINCT_NODE_PALETTE.len())
                    .map(|off| DISTINCT_NODE_PALETTE[(start + off) % DISTINCT_NODE_PALETTE.len()])
                    .find(|c| !used.contains(&c.to_hex()))
                    .unwrap_or(DISTINCT_NODE_PALETTE[start]);
                used.insert(chosen.to_hex());
                if sk == core_key {
                    return chosen;
                }
            }
        }
        infer_orchestrator_brand(&st.name).1
    }

    /// Returns the distinct owning `(core_key, representative_run_id)` list for an EndpointPod.
    /// When 2+ Project Cores hit the same GPU/model simultaneously, this returns all of them
    /// so Murmur renders ONE shared Endpoint Pod with dual color-coded wires!
    fn pod_owning_cores(
        &self,
        pod: &EndpointPod,
        cores: &[(String, Vec2, SwarmOrchestratorState)],
    ) -> Vec<(String, String)> {
        let mut out: Vec<(String, String)> = Vec::new();
        let mut seen_cores: HashSet<String> = HashSet::new();
        let resolve_core = |orch: &str| -> String {
            let k = Self::normalize_orch_key(orch);
            if cores.iter().any(|(ck, _, _)| *ck == k) {
                k
            } else {
                cores
                    .first()
                    .map(|(ck, _, _)| ck.clone())
                    .unwrap_or(k)
            }
        };

        // Check active runs first so live contention always wins; fall back to primary + recent.
        let mut candidate_rids: Vec<String> = Vec::with_capacity(pod.run_ids.len() + 2);
        candidate_rids.push(pod.primary_run_id.clone());
        for rid in &pod.run_ids {
            if !candidate_rids.contains(rid) {
                candidate_rids.push(rid.clone());
            }
        }
        for pt in self.petals.values() {
            if pt.endpoint_id == pod.id && !candidate_rids.contains(&pt.request_id) {
                candidate_rids.push(pt.request_id.clone());
            }
        }

        let any_active = candidate_rids
            .iter()
            .any(|rid| self.runs.get(rid).is_some_and(|r| !r.phase.is_terminal()));

        for rid in &candidate_rids {
            let Some(run) = self.runs.get(rid) else {
                continue;
            };
            if any_active && run.phase.is_terminal() && rid != &pod.primary_run_id {
                continue;
            }
            let ck = resolve_core(&run.orchestrator);
            if seen_cores.insert(ck.clone()) {
                out.push((ck, rid.clone()));
            }
        }
        if out.is_empty()
            && let Some((ck, _, _)) = cores.first()
        {
            out.push((ck.clone(), pod.primary_run_id.clone()));
        }
        out
    }

    fn alloc_order(&mut self) -> u64 {
        let id = self.next_order_idx;
        self.next_order_idx += 1;
        id
    }

    fn ordered_pods(&self) -> Vec<&EndpointPod> {
        let mut list: Vec<&EndpointPod> = self.pods.values().collect();
        list.sort_by_key(|p| p.order_idx);
        list
    }

    fn ordered_petals(&self) -> Vec<&SubagentPetal> {
        let mut list: Vec<&SubagentPetal> = self.petals.values().collect();
        list.sort_by_key(|p| p.order_idx);
        list
    }

    fn ordered_sparks(&self) -> Vec<&ToolSpark> {
        let mut list: Vec<&ToolSpark> = self.sparks.values().collect();
        list.sort_by_key(|s| s.order_idx);
        list
    }

    fn resolve_canonical_req_id(&self, request_id: &str, correlation_id: Option<&str>) -> String {
        if let Some(mapped) = self.req_alias.get(request_id) {
            return mapped.clone();
        }
        if let Some(cid) = correlation_id
            && let Some(existing) = self.corr_to_req.get(cid)
        {
            return existing.clone();
        }
        request_id.to_string()
    }

    /// Assigns a guaranteed collision-free color for `(node, model)`:
    /// - Multi-model cloud aggregators (Nous, OpenRouter, Together, Fireworks, Groq, Cerebras)
    ///   and vendor endpoints inherit the **model company's** official signature color so
    ///   `nous/deepseek-r1`, `nous/claude-sonnet-4`, `nous/qwen3-coder`, `nous/llama-4`, etc.
    ///   each pop with their own company's true brand hue AND full-color logo!
    /// - Hardware / remote / custom nodes pick the first unused color from `DISTINCT_NODE_PALETTE`
    ///   so two distinct non-vendor endpoints on screen NEVER collide.
    fn assign_endpoint_color(&mut self, node: &str, model: &str, brand: EndpointBrand) -> Color {
        let norm = node.trim().to_ascii_lowercase();
        let key = if norm.is_empty() {
            "local".to_string()
        } else {
            norm
        };
        let is_cloud_aggregator = matches!(
            key.as_str(),
            "nous" | "openrouter" | "together" | "fireworks" | "groq" | "cerebras"
        );
        if is_cloud_aggregator
            && let Some(model_col) = BrandTextureAtlas::infer_model_only(model)
                .and_then(BrandIconKey::signature_color)
        {
            return model_col;
        }
        if let Some(vc) = brand.vendor_color() {
            self.node_color_map.insert(key, vc);
            return vc;
        }
        if let Some(&existing) = self.node_color_map.get(&key) {
            return existing;
        }
        let mut used_hex: HashSet<u32> = self.node_color_map.values().map(|c| c.to_hex()).collect();
        for pod in self.pods.values() {
            used_hex.insert(pod.color.to_hex());
        }
        let start = fnv1a_index(&key, DISTINCT_NODE_PALETTE.len());
        let chosen = (0..DISTINCT_NODE_PALETTE.len())
            .map(|off| DISTINCT_NODE_PALETTE[(start + off) % DISTINCT_NODE_PALETTE.len()])
            .find(|c| !used_hex.contains(&c.to_hex()))
            .unwrap_or(DISTINCT_NODE_PALETTE[start]);
        self.node_color_map.insert(key, chosen);
        chosen
    }

    fn lookup_node_color(&self, node: &str, model: &str, backend: BackendKind) -> Color {
        let key = node.trim().to_ascii_lowercase();
        if let Some(&c) = self.node_color_map.get(&key) {
            return c;
        }
        let brand = infer_endpoint_brand(node, model, backend, None, None);
        if let Some(vc) = brand.vendor_color() {
            return vc;
        }
        DISTINCT_NODE_PALETTE[fnv1a_index(&key, DISTINCT_NODE_PALETTE.len())]
    }

    fn refresh_pod_brands_from_snapshot(&mut self, snapshot: Option<&DashboardSnapshot>) {
        let Some(snap) = snapshot else {
            return;
        };
        let local_host = snap.host.hostname.as_str();
        let updates: Vec<(String, EndpointBrand)> = self
            .pods
            .values()
            .map(|pod| {
                let remote_url = snap
                    .remote_nodes
                    .iter()
                    .find(|rn| rn.name.eq_ignore_ascii_case(&pod.node))
                    .map(|rn| rn.url.as_str());
                let brand = infer_endpoint_brand(
                    &pod.node,
                    &pod.model,
                    pod.backend,
                    remote_url,
                    Some(local_host),
                );
                (pod.id.clone(), brand)
            })
            .collect();

        for (ep_id, brand) in updates {
            let pod_meta = self
                .pods
                .get(&ep_id)
                .map(|p| (p.node.clone(), p.model.clone(), p.brand));
            if let Some((node, model, old_brand)) = pod_meta
                && old_brand != brand
            {
                let new_col = self.assign_endpoint_color(&node, &model, brand);
                if let Some(pod) = self.pods.get_mut(&ep_id) {
                    pod.brand = brand;
                    pod.color = new_col;
                }
            }
        }
    }

    fn emit_flint_burst(
        &mut self,
        anchor: &SparkAnchor,
        spark_target: Vec2,
        kind: SparkKind,
        seed: u64,
    ) {
        let anchor_pos = self.spark_anchor_pos(anchor);
        let anchor_size = self.spark_anchor_size(anchor);
        let (strike_pos, normal) = rect_rim_port(anchor_pos, anchor_size, spark_target);
        let base_ang = normal.y.atan2(normal.x);

        let accent = match kind {
            SparkKind::VerifyPass => DOT_OK.lerp(Color::hex(0xFDE047), 0.65),
            SparkKind::VerifyFail => DOT_BAD.lerp(Color::hex(0xFB923C), 0.45),
            SparkKind::Tool => Color::hex(0xFDE047),
        };

        self.flint_flashes.push(FlintStrikeFlash {
            pos: strike_pos,
            age: 0.0,
            duration: 0.24,
            color: accent,
        });
        if self.flint_flashes.len() > 16 {
            let excess = self.flint_flashes.len() - 16;
            self.flint_flashes.drain(..excess);
        }

        // Emit 22 incandescent flint-and-steel spark streaks fanning along the strike normal
        const COUNT: usize = 22;
        let mut h = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5A5_5A5A_1234_5678;
        let mut next_unit = || -> f32 {
            h ^= h >> 12;
            h ^= h << 25;
            h ^= h >> 27;
            let v = h.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40;
            (v as f32) / 16_777_216.0
        };

        for i in 0..COUNT {
            let fan_frac = (i as f32 / (COUNT - 1) as f32) - 0.5;
            let jitter = (next_unit() - 0.5) * 0.28;
            let ang = base_ang + fan_frac * 1.95 + jitter;
            let speed = 155.0 + next_unit() * 245.0;
            let vel = vec2(ang.cos(), ang.sin()) * speed;
            let lifetime = 0.50 + next_unit() * 0.55;
            let size = 1.7 + next_unit() * 1.7;
            let start = strike_pos + normal * (1.5 + next_unit() * 4.0);
            self.flint_particles.push(FlintParticle {
                pos: start,
                prev_pos: start - vel * 0.016,
                vel,
                age: 0.0,
                lifetime,
                size,
                accent,
                split_done: false,
            });
        }
        if self.flint_particles.len() > 220 {
            let excess = self.flint_particles.len() - 220;
            self.flint_particles.drain(..excess);
        }
    }

    fn spawn_or_refresh_spark(
        &mut self,
        anchor: SparkAnchor,
        kind: SparkKind,
        label: String,
        detail: String,
        ts_ms: i64,
    ) {
        let clean_label = truncate_chars(label.trim(), 15);
        if clean_label.is_empty() {
            return;
        }
        // Deduplicate by (anchor, label, kind) so repeated heartbeats refresh cleanly AND re-strike flint!
        let existing_id = self
            .sparks
            .values()
            .find(|s| s.anchor == anchor && s.label == clean_label && s.kind == kind)
            .map(|s| s.id.clone());
        if let Some(eid) = existing_id
            && let Some(sp) = self.sparks.get_mut(&eid)
        {
            sp.detail = detail;
            sp.ts_ms = ts_ms;
            sp.cooldown_elapsed = 0.0;
            sp.fade_t = 1.0;
            let tpos = sp.target_pos;
            let ord = sp.order_idx ^ (ts_ms as u64);
            self.emit_flint_burst(&anchor, tpos, kind, ord);
            return;
        }

        let order = self.alloc_order();
        let id = format!("spark-{order}");
        let anchor_pos = self.spark_anchor_pos(&anchor);
        let init_pos = anchor_pos + vec2(0.0, -(self.spark_anchor_size(&anchor).y * 0.5 + 34.0));
        self.emit_flint_burst(&anchor, init_pos, kind, order ^ (ts_ms as u64));
        self.sparks.insert(
            id.clone(),
            ToolSpark {
                id,
                anchor,
                label: clean_label,
                detail,
                kind,
                ts_ms,
                pos: init_pos,
                target_pos: init_pos,
                spawn_t: 0.0,
                fade_t: 1.0,
                cooldown_elapsed: 0.0,
                order_idx: order,
            },
        );

        // Keep at most 10 visible sparks at once so the canvas stays razor-clean.
        while self.sparks.len() > 10 {
            if let Some(oldest) = self
                .sparks
                .values()
                .min_by_key(|s| s.order_idx)
                .map(|s| s.id.clone())
            {
                self.sparks.remove(&oldest);
            } else {
                break;
            }
        }
    }

    fn spark_anchor_pos(&self, anchor: &SparkAnchor) -> Vec2 {
        match anchor {
            SparkAnchor::Core(core_key) => self.core_pos_for_key(core_key),
            SparkAnchor::Pod(ep_id) => self.pods.get(ep_id).map(|p| p.pos).unwrap_or(Vec2::ZERO),
            SparkAnchor::Petal(req_id) => {
                self.petals.get(req_id).map(|p| p.pos).unwrap_or(Vec2::ZERO)
            }
        }
    }

    fn spark_anchor_size(&self, anchor: &SparkAnchor) -> Vec2 {
        match anchor {
            SparkAnchor::Core(_) => CORE_SIZE,
            SparkAnchor::Pod(_) => POD_SIZE,
            SparkAnchor::Petal(_) => PETAL_SIZE,
        }
    }

    fn maybe_spawn_pulse_spark(
        &mut self,
        core_key: &str,
        ts_ms: i64,
        active_task: Option<&str>,
        detail: Option<&str>,
    ) {
        let task_str = active_task.unwrap_or("").trim();
        let det_str = detail.unwrap_or("").trim();
        if task_str.is_empty() && det_str.is_empty() {
            return;
        }
        let combined = if task_str.is_empty() {
            det_str.to_string()
        } else if det_str.is_empty() {
            task_str.to_string()
        } else {
            format!("{task_str} — {det_str}")
        };
        let lower = combined.to_ascii_lowercase();

        // 1. Verify PASS / FAIL detection (anchors to matching active Pod, or owning Core fallback)
        let is_verify_pass = lower.contains("verify pass")
            || lower.contains("test pass")
            || lower.contains("passed")
            || (lower.contains("attempt") && lower.contains("pass"));
        let is_verify_fail = !is_verify_pass
            && (lower.contains("verify fail")
                || lower.contains("test fail")
                || lower.contains("clippy fail")
                || (lower.contains("attempt") && lower.contains("fail"))
                || lower.contains("failed"));

        if is_verify_pass || is_verify_fail {
            let kind = if is_verify_pass {
                SparkKind::VerifyPass
            } else {
                SparkKind::VerifyFail
            };
            let anchor = self
                .pods
                .values()
                .find(|p| {
                    lower.contains(&p.node.to_ascii_lowercase())
                        || lower.contains(&p.model.to_ascii_lowercase())
                })
                .or_else(|| {
                    self.ordered_pods().into_iter().rev().find(|p| {
                        self.runs.get(&p.primary_run_id).is_some_and(|r| {
                            !r.phase.is_terminal()
                                && Self::normalize_orch_key(&r.orchestrator) == core_key
                        })
                    })
                })
                .map(|p| SparkAnchor::Pod(p.id.clone()))
                .unwrap_or_else(|| SparkAnchor::Core(core_key.to_string()));
            let sym = if is_verify_pass { "✓" } else { "✗" };
            let short = if !task_str.is_empty() {
                truncate_chars(task_str, 13)
            } else {
                truncate_chars(det_str, 13)
            };
            self.spawn_or_refresh_spark(anchor, kind, format!("{sym} {short}"), combined, ts_ms);
            return;
        }

        // 2. Command / tool / verification spark detection.
        //    If the pulse comes from a subagent verification run (e.g. `verify:kimi:k3.1-pro`
        //    from `local-coder`) or explicitly targets an active Pod, anchor the spark directly
        //    to that Pod so Kimi / Claude / Local pods shoot live flint sparks on their own work!
        let matched_pod_anchor = self
            .pods
            .values()
            .find(|p| {
                let n = p.node.to_ascii_lowercase();
                let m = p.model.to_ascii_lowercase();
                lower.contains(&format!("{n}/{m}"))
                    || lower.contains(&format!("{n}:{m}"))
                    || (task_str.to_ascii_lowercase().starts_with("verify:")
                        && (lower.contains(&m) || (!n.is_empty() && lower.contains(&n))))
            })
            .map(|p| SparkAnchor::Pod(p.id.clone()));

        let tool_badge: Option<&str> = if lower.contains("edit_file") {
            Some("✎ edit_file")
        } else if lower.contains("write_file") {
            Some("✎ write_file")
        } else if lower.contains("run_command") {
            Some("⌘ run_command")
        } else if lower.contains("read_file") {
            Some("⌕ read_file")
        } else if lower.contains("grep") || lower.contains("ripgrep") {
            Some("⌕ grep")
        } else if lower.contains("ghidra") {
            Some("⚙ ghidra")
        } else if lower.contains("search_web") {
            Some("⌕ search_web")
        } else if lower.contains("guarding") {
            Some("⛨ guarding")
        } else if lower.contains("esbuild") {
            Some("⌘ esbuild")
        } else if lower.contains("tsc ") || lower.contains("/tsc") || lower.contains("typecheck") {
            Some("⌘ tsc")
        } else if lower.contains("vitest") {
            Some("⌘ vitest")
        } else if lower.contains("jest") {
            Some("⌘ jest")
        } else if lower.contains("cargo ") || lower.starts_with("cargo") {
            Some("⌘ cargo")
        } else if lower.contains("pytest") {
            Some("⌘ pytest")
        } else if lower.contains("ruff") {
            Some("⌘ ruff")
        } else if lower.contains("git ") {
            Some("⌘ git")
        } else if lower.contains("bash") || lower.contains("shell") {
            Some("⌘ bash")
        } else if lower.contains("python") || lower.contains("uv run") {
            Some("⌘ python")
        } else if lower.contains("npm ") || lower.contains("pnpm ") || lower.contains("node ") {
            Some("⌘ node")
        } else if lower.contains("delegate") || lower.contains("mcp") {
            Some("⚙ mcp")
        } else if task_str.to_ascii_lowercase().starts_with("verify:")
            || lower.contains("verifying")
        {
            Some("⌘ verify")
        } else {
            None
        };

        if let Some(badge) = tool_badge {
            let is_pod_verify = matched_pod_anchor.is_some()
                && (task_str.to_ascii_lowercase().starts_with("verify:")
                    || lower.contains("verifying"));
            let anchor = if is_pod_verify {
                matched_pod_anchor.unwrap_or_else(|| SparkAnchor::Core(core_key.to_string()))
            } else {
                SparkAnchor::Core(core_key.to_string())
            };
            // Preserve the concise command title unless it's a raw `verify:<node>:<model>` key
            let label = if !is_pod_verify
                && !task_str.is_empty()
                && task_str.len() <= 20
                && !task_str.eq_ignore_ascii_case("active")
            {
                let sym = badge.chars().next().unwrap_or('⌘');
                if task_str.starts_with(sym) {
                    truncate_chars(task_str, 16)
                } else {
                    format!("{sym} {}", truncate_chars(task_str, 14))
                }
            } else {
                badge.to_string()
            };
            self.spawn_or_refresh_spark(anchor, SparkKind::Tool, label, combined, ts_ms);
        }
    }

    fn ingest_event(&mut self, event: &SwarmEvent, snapshot: Option<&DashboardSnapshot>) {
        let now = Instant::now();
        match event {
            SwarmEvent::OrchestratorPulse {
                ts_ms,
                orchestrator,
                goal,
                status,
                active_task,
                detail,
                session_id,
            } => {
                if !orchestrator.trim().is_empty() {
                    self.orchestrator.name = orchestrator.trim().to_string();
                }
                if goal.is_some() {
                    self.orchestrator.goal = goal.clone();
                }
                if !status.trim().is_empty() {
                    self.orchestrator.status = status.trim().to_string();
                }
                if active_task.is_some() {
                    self.orchestrator.active_task = active_task.clone();
                }
                if detail.is_some() {
                    self.orchestrator.detail = detail.clone();
                }
                if session_id.is_some() {
                    self.orchestrator.session_id = session_id.clone();
                }
                self.orchestrator.updated_at_ms = *ts_ms;
                let raw_pulse_orch = if !orchestrator.trim().is_empty() {
                    orchestrator.trim().to_string()
                } else {
                    self.orchestrator.name.clone()
                };
                let pulse_orch_name = self.resolve_live_orch_name(&raw_pulse_orch, "", "");
                self.orchestrator.name = pulse_orch_name.clone();
                let (_, pulse_ws) = split_orchestrator_id(&pulse_orch_name);
                let pulse_state = SwarmOrchestratorState {
                    name: pulse_orch_name.clone(),
                    workspace: pulse_ws,
                    goal: goal.clone(),
                    status: if !status.trim().is_empty() {
                        status.trim().to_string()
                    } else {
                        "active".to_string()
                    },
                    active_task: active_task.clone(),
                    detail: detail.clone(),
                    session_id: session_id.clone(),
                    active_sessions: session_id.clone().into_iter().collect(),
                    updated_at_ms: *ts_ms,
                };
                let pulse_core_key = Self::normalize_orch_key(&pulse_orch_name);
                self.upsert_orchestrator(&pulse_state);
                self.orch_quiet_secs = 0.0;
                let (_, pulse_col, active) = orchestrator_status_presentation(
                    &self.orchestrator.status,
                    0,
                    SwarmMode::Live,
                    false,
                );
                if active {
                    self.core_pulse = Some((0.0, pulse_col));
                }
                self.maybe_spawn_pulse_spark(
                    &pulse_core_key,
                    *ts_ms,
                    active_task.as_deref(),
                    detail.as_deref(),
                );
            }
            SwarmEvent::Dispatch {
                ts_ms,
                request_id,
                correlation_id,
                parent_request_id,
                orchestrator,
                agent_name,
                node,
                backend,
                model,
                asked_model,
                task_type,
                route_reason,
                attempt,
                prompt_preview,
                system_preview,
                trace_id,
                ..
            } => {
                let resolved_dispatch_orch = self.resolve_live_orch_name(
                    if orchestrator.trim().is_empty() {
                        &self.orchestrator.name
                    } else {
                        orchestrator.trim()
                    },
                    node,
                    model,
                );
                if !resolved_dispatch_orch.trim().is_empty() {
                    if self.orchestrator.name == "Orchestrator"
                        || self.orchestrator.updated_at_ms == 0
                    {
                        self.orchestrator.name = resolved_dispatch_orch.clone();
                    }
                    let d_orch = SwarmOrchestratorState {
                        name: resolved_dispatch_orch.clone(),
                        status: "active".to_string(),
                        updated_at_ms: *ts_ms,
                        ..Default::default()
                    };
                    self.upsert_orchestrator(&d_orch);
                }

                let canon_id =
                    self.resolve_canonical_req_id(request_id, correlation_id.as_deref());
                if canon_id != *request_id {
                    self.req_alias.insert(request_id.clone(), canon_id.clone());
                }
                if let Some(cid) = correlation_id {
                    self.corr_to_req
                        .entry(cid.clone())
                        .or_insert_with(|| canon_id.clone());
                }

                if let Some(existing) = self.runs.get_mut(&canon_id) {
                    if existing.node.eq_ignore_ascii_case("local")
                        && !node.trim().is_empty()
                        && !node.eq_ignore_ascii_case("local")
                    {
                        existing.node = node.trim().to_string();
                    }
                    if existing.prompt_preview.is_empty() && !prompt_preview.is_empty() {
                        existing.prompt_preview = prompt_preview.clone();
                    }
                    if existing.system_preview.is_none() && system_preview.is_some() {
                        existing.system_preview = system_preview.clone();
                    }
                    if existing.trace_id.is_none() && trace_id.is_some() {
                        existing.trace_id = trace_id.clone();
                    }
                    if existing.route_reason.is_none() && route_reason.is_some() {
                        existing.route_reason = route_reason.clone();
                    }
                    existing.last_activity = now;
                    return;
                }

                let clean_node = if node.trim().is_empty() {
                    "local".to_string()
                } else {
                    node.trim().to_string()
                };
                let clean_model = if model.trim().is_empty() {
                    "unknown".to_string()
                } else {
                    model.trim().to_string()
                };
                let ep_id = endpoint_key(&clean_node, &clean_model);
                let order = self.alloc_order();

                let remote_url = snapshot.and_then(|s| {
                    s.remote_nodes
                        .iter()
                        .find(|rn| rn.name.eq_ignore_ascii_case(&clean_node))
                        .map(|rn| rn.url.as_str())
                });
                let local_host = snapshot.map(|s| s.host.hostname.as_str());
                let brand = infer_endpoint_brand(
                    &clean_node,
                    &clean_model,
                    *backend,
                    remote_url,
                    local_host,
                );
                let assigned_color =
                    self.assign_endpoint_color(&clean_node, &clean_model, brand);
                self.core_pulse = Some((0.0, assigned_color));
                self.orch_quiet_secs = 0.0;

                let resolved_parent = parent_request_id
                    .as_deref()
                    .map(|pid| self.resolve_canonical_req_id(pid, None));

                let parent_anchor: Option<PetalParent> = if let Some(ref pid) = resolved_parent {
                    if self.petals.contains_key(pid) {
                        Some(PetalParent::Petal(pid.clone()))
                    } else if let Some(parent_run) = self.runs.get(pid) {
                        if self.pods.contains_key(&parent_run.endpoint_id) {
                            Some(PetalParent::Pod(parent_run.endpoint_id.clone()))
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                };

                // Check if endpoint already has ANY live (non-terminal) run -> concurrent Ring 2 petal!
                let pod_has_any_active_run = self.pods.get(&ep_id).is_some_and(|pod| {
                    pod.run_ids
                        .iter()
                        .any(|rid| self.runs.get(rid).is_some_and(|r| !r.phase.is_terminal()))
                        || self.petals.values().any(|pt| {
                            pt.endpoint_id == ep_id
                                && self
                                    .runs
                                    .get(&pt.request_id)
                                    .is_some_and(|r| !r.phase.is_terminal())
                        })
                });

                let spawn_as_petal = parent_anchor.is_some()
                    || (resolved_parent.is_some() && self.pods.contains_key(&ep_id))
                    || pod_has_any_active_run;

                let run = SwarmRun {
                    request_id: canon_id.clone(),
                    correlation_id: correlation_id.clone(),
                    parent_request_id: resolved_parent.clone(),
                    orchestrator: resolved_dispatch_orch,
                    agent_name: agent_name.clone(),
                    node: clean_node.clone(),
                    backend: *backend,
                    model: clean_model.clone(),
                    asked_model: asked_model.clone(),
                    task_type: task_type.clone(),
                    route_reason: route_reason.clone(),
                    attempt: *attempt,
                    phase: SwarmPhase::Prompting,
                    started_at_ms: *ts_ms,
                    ended_at_ms: None,
                    prompt_preview: prompt_preview.clone(),
                    system_preview: system_preview.clone(),
                    thinking_buf: String::new(),
                    output_buf: String::new(),
                    tool_buf: String::new(),
                    decode_tps: 0.0,
                    latency_ms: 0.0,
                    ttft_ms: None,
                    prompt_tokens: 0,
                    completion_tokens: 0,
                    reasoning_tokens: 0,
                    streamed_chunks: 0,
                    streamed_bytes_acc: 0.0,
                    reasoning_bytes_acc: 0.0,
                    status_code: 0,
                    error: None,
                    trace_id: trace_id.clone(),
                    endpoint_id: ep_id.clone(),
                    is_petal: spawn_as_petal,
                    order_idx: order,
                    started_instant: now,
                    first_token_instant: None,
                    last_activity: now,
                };
                self.runs.insert(canon_id.clone(), run);

                if spawn_as_petal {
                    let effective_parent =
                        parent_anchor.unwrap_or_else(|| PetalParent::Pod(ep_id.clone()));

                    let sibling_num = if let Some(pod) = self.pods.get_mut(&ep_id) {
                        if !pod.run_ids.contains(&canon_id) {
                            pod.run_ids.push(canon_id.clone());
                        }
                        pod.cooldown_elapsed = 0.0;
                        pod.fade_t = 1.0;
                        pod.flash_t = 0.75;
                        pod.run_ids.len()
                    } else {
                        self.petals.len() + 2
                    };

                    if let PetalParent::Pod(ref parent_ep) = effective_parent
                        && let Some(parent_pod) = self.pods.get_mut(parent_ep)
                    {
                        parent_pod.cooldown_elapsed = 0.0;
                        parent_pod.fade_t = 1.0;
                    }

                    let parent_pos = match &effective_parent {
                        PetalParent::Pod(pid) => {
                            self.pods.get(pid).map(|p| p.pos).unwrap_or(Vec2::ZERO)
                        }
                        PetalParent::Petal(pid) => {
                            self.petals.get(pid).map(|p| p.pos).unwrap_or(Vec2::ZERO)
                        }
                    };
                    let outward = if parent_pos.length() > 1.0 {
                        parent_pos.normalized()
                    } else {
                        vec2(1.0, 0.0)
                    };
                    let initial_pos = parent_pos + outward * (RING2_OFFSET_RADIUS * 0.65);

                    let badge = agent_name
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(|s| short_agent_badge(s, 14))
                        .unwrap_or_else(|| format!("#{sibling_num}"));

                    self.petals.insert(
                        canon_id.clone(),
                        SubagentPetal {
                            request_id: canon_id.clone(),
                            endpoint_id: ep_id,
                            parent: effective_parent,
                            badge_label: badge,
                            order_idx: order,
                            pos: initial_pos,
                            target_pos: initial_pos,
                            user_offset: Vec2::ZERO,
                            spawn_t: 0.0,
                            fade_t: 1.0,
                            cooldown_elapsed: 0.0,
                            flash_t: 1.0,
                        },
                    );
                } else if let Some(pod) = self.pods.get_mut(&ep_id) {
                    pod.primary_run_id = canon_id.clone();
                    if !pod.run_ids.contains(&canon_id) {
                        pod.run_ids.push(canon_id.clone());
                    }
                    // Keep pod.run_ids bounded so long replays stay O(1) and old terminal runs can prune
                    const MAX_POD_HISTORY_RUNS: usize = 10;
                    if pod.run_ids.len() > MAX_POD_HISTORY_RUNS {
                        let excess = pod.run_ids.len() - MAX_POD_HISTORY_RUNS;
                        let mut dropped = 0usize;
                        pod.run_ids.retain(|rid| {
                            if dropped < excess
                                && rid != &pod.primary_run_id
                                && !self.petals.contains_key(rid)
                                && self.runs.get(rid).is_none_or(|r| r.phase.is_terminal())
                            {
                                dropped += 1;
                                false
                            } else {
                                true
                            }
                        });
                    }
                    pod.backend = *backend;
                    pod.brand = brand;
                    pod.color = assigned_color;
                    pod.cooldown_elapsed = 0.0;
                    pod.fade_t = 1.0;
                    pod.flash_t = 1.0;
                } else {
                    let idx = self.pods.len();
                    let angle = ring1_angle(idx, self.pods.len() + 1);
                    let initial_pos = vec2(angle.cos(), angle.sin()) * (RING1_BASE_RADIUS * 0.68);
                    self.pods.insert(
                        ep_id.clone(),
                        EndpointPod {
                            id: ep_id,
                            node: clean_node,
                            model: clean_model,
                            backend: *backend,
                            brand,
                            color: assigned_color,
                            primary_run_id: canon_id.clone(),
                            run_ids: vec![canon_id.clone()],
                            order_idx: order,
                            pos: initial_pos,
                            target_pos: initial_pos,
                            user_offset: Vec2::ZERO,
                            spawn_t: 0.0,
                            fade_t: 1.0,
                            cooldown_elapsed: 0.0,
                            flash_t: 1.0,
                            selected_run_override: None,
                            tps_history: VecDeque::with_capacity(TPS_SPARKLINE_CAP),
                        },
                    );
                }

                // Launch literal traveling route deployment (`travel_t: 0.0 -> 1.0`) +
                // traveling mini Liquid Glass Prompt Capsule gliding Orchestrator -> Endpoint!
                let prompt_snippet = {
                    let clean = collapse_whitespace(prompt_preview);
                    if !clean.is_empty() {
                        truncate_chars(&clean, 20)
                    } else if let Some(tt) = task_type.as_deref().filter(|s| !s.is_empty()) {
                        truncate_chars(tt, 16)
                    } else {
                        "dispatch".to_string()
                    }
                };
                let wire = self.wire_anims.entry(canon_id).or_default();
                wire.travel_t = 0.0;
                wire.impact_triggered = false;
                wire.flash_t = 0.7;
                wire.flash_is_error = false;
                wire.prompt_packet = Some(PromptPacket {
                    t: 0.0,
                    speed: 0.95,
                    snippet: prompt_snippet,
                });
                if wire.particles.is_empty() {
                    for k in 0..3 {
                        wire.particles.push(WireParticle {
                            t: (k as f32) * 0.24,
                            speed: 1.65,
                            dir: 1.0,
                            size: 4.6,
                            phase_offset: k as f32 * 1.1,
                            strand: k as u8,
                        });
                    }
                }

                self.prune_old_runs();
            }
            SwarmEvent::Token {
                ts_ms,
                request_id,
                correlation_id,
                node,
                model,
                token_kind,
                text,
                decode_tps,
            } => {
                let canon_id =
                    self.resolve_canonical_req_id(request_id, correlation_id.as_deref());
                if !self.runs.contains_key(&canon_id) {
                    let fallback_orch = self.resolve_live_orch_name(
                        &self.orchestrator.name,
                        node,
                        model,
                    );
                    self.ingest_event(
                        &SwarmEvent::Dispatch {
                            ts_ms: *ts_ms,
                            request_id: canon_id.clone(),
                            correlation_id: correlation_id.clone(),
                            parent_request_id: None,
                            orchestrator: fallback_orch,
                            agent_name: None,
                            node: node.clone(),
                            backend: BackendKind::Remote,
                            model: model.clone(),
                            asked_model: model.clone(),
                            task_type: None,
                            route_reason: None,
                            attempt: None,
                            prompt_preview: String::new(),
                            system_preview: None,
                            stream: true,
                            trace_id: None,
                            span_id: None,
                        },
                        snapshot,
                    );
                }

                let mut spark_spawn: Option<(SparkAnchor, String, String)> = None;
                if let Some(run) = self.runs.get_mut(&canon_id) {
                    if run.first_token_instant.is_none() {
                        run.first_token_instant = Some(now);
                        if run.ttft_ms.is_none() {
                            let dt_ms = (*ts_ms - run.started_at_ms).max(0) as f64;
                            run.ttft_ms = Some(if dt_ms > 0.0 {
                                dt_ms
                            } else {
                                run.started_instant.elapsed().as_secs_f64() * 1000.0
                            });
                        }
                    }
                    run.last_activity = now;
                    if *decode_tps > 0.0 {
                        run.decode_tps = *decode_tps;
                    }
                    run.streamed_bytes_acc += text.len() as f64;
                    run.streamed_chunks = (run.streamed_bytes_acc / 3.6).round().max(1.0) as u64;

                    match token_kind {
                        SwarmTokenKind::Thinking => {
                            run.phase = SwarmPhase::Thinking;
                            append_bounded_tail(&mut run.thinking_buf, text, MAX_STREAM_BUF_BYTES);
                            run.reasoning_bytes_acc += text.len() as f64;
                            run.reasoning_tokens =
                                (run.reasoning_bytes_acc / 3.6).round().max(1.0) as u64;
                        }
                        SwarmTokenKind::Output => {
                            run.phase = SwarmPhase::Streaming;
                            append_bounded_tail(&mut run.output_buf, text, MAX_STREAM_BUF_BYTES);
                        }
                        SwarmTokenKind::ToolCall => {
                            let buf_was_empty = run.tool_buf.is_empty();
                            run.phase = SwarmPhase::ToolCalling;
                            append_bounded_tail(&mut run.tool_buf, text, MAX_STREAM_BUF_BYTES);
                            let anchor = if run.is_petal && self.petals.contains_key(&canon_id) {
                                SparkAnchor::Petal(canon_id.clone())
                            } else {
                                SparkAnchor::Pod(run.endpoint_id.clone())
                            };
                            let detail_preview = truncate_chars(run.tool_buf.trim(), 240);
                            if let Some(fn_name) =
                                extract_new_tool_call_name(text, buf_was_empty)
                            {
                                spark_spawn = Some((
                                    anchor,
                                    format_tool_spark_label(&fn_name),
                                    detail_preview,
                                ));
                            } else if let Some(sp) = self
                                .sparks
                                .values_mut()
                                .rev()
                                .find(|s| s.anchor == anchor && s.kind == SparkKind::Tool)
                            {
                                // Continuation argument chunk: enrich existing Pod/Petal spark
                                // detail without spawning noisy JSON-fragment sparks!
                                sp.detail = detail_preview;
                                sp.cooldown_elapsed = 0.0;
                                sp.fade_t = 1.0;
                            }
                        }
                    }

                    let ep_id = run.endpoint_id.clone();
                    if let Some(pod) = self.pods.get_mut(&ep_id) {
                        pod.cooldown_elapsed = 0.0;
                        pod.fade_t = 1.0;
                    }
                    if let Some(petal) = self.petals.get_mut(&canon_id) {
                        petal.cooldown_elapsed = 0.0;
                        petal.fade_t = 1.0;
                    }
                }

                if let Some((anchor, label, detail)) = spark_spawn {
                    self.spawn_or_refresh_spark(anchor, SparkKind::Tool, label, detail, *ts_ms);
                }
            }
            SwarmEvent::Complete {
                ts_ms,
                request_id,
                correlation_id,
                ok,
                status_code,
                latency_ms,
                ttft_ms,
                decode_tps,
                prompt_tokens,
                completion_tokens,
                reasoning_tokens,
                error,
                trace_id,
                ..
            } => {
                let canon_id =
                    self.resolve_canonical_req_id(request_id, correlation_id.as_deref());
                let Some(run) = self.runs.get_mut(&canon_id) else {
                    return;
                };
                let was_tool_calling = run.phase == SwarmPhase::ToolCalling;
                let was_petal = run.is_petal;
                run.phase = if *ok {
                    SwarmPhase::Done
                } else {
                    SwarmPhase::Error
                };
                run.ended_at_ms = Some(*ts_ms);
                run.status_code = *status_code;
                if *latency_ms > 0.0 {
                    run.latency_ms = *latency_ms;
                }
                if ttft_ms.is_some() {
                    run.ttft_ms = *ttft_ms;
                }
                if *decode_tps > 0.0 {
                    run.decode_tps = *decode_tps;
                }
                if *prompt_tokens > 0 {
                    run.prompt_tokens = *prompt_tokens;
                }
                if *completion_tokens > 0 {
                    run.completion_tokens = *completion_tokens;
                }
                if *reasoning_tokens > 0 {
                    run.reasoning_tokens = *reasoning_tokens;
                }
                if error.is_some() {
                    run.error = error.clone();
                }
                if trace_id.is_some() {
                    run.trace_id = trace_id.clone();
                }
                run.last_activity = now;

                let ep_id = run.endpoint_id.clone();
                let wire = self.wire_anims.entry(canon_id.clone()).or_default();
                wire.travel_t = 1.0;
                wire.impact_triggered = true;
                wire.prompt_packet = None;
                wire.flash_t = 1.0;
                wire.flash_is_error = !*ok;

                if let Some(petal) = self.petals.get_mut(&canon_id) {
                    petal.flash_t = 1.0;
                    petal.cooldown_elapsed = 0.0;
                }
                if let Some(pod) = self.pods.get_mut(&ep_id) {
                    pod.flash_t = 1.0;
                }
                if was_tool_calling {
                    let anchor = if was_petal && self.petals.contains_key(&canon_id) {
                        SparkAnchor::Petal(canon_id.clone())
                    } else {
                        SparkAnchor::Pod(ep_id.clone())
                    };
                    let tpos = self
                        .sparks
                        .values()
                        .rev()
                        .find(|s| s.anchor == anchor)
                        .map(|s| s.pos)
                        .unwrap_or_else(|| self.spark_anchor_pos(&anchor) + vec2(0.0, -70.0));
                    let burst_kind = if *ok {
                        SparkKind::VerifyPass
                    } else {
                        SparkKind::VerifyFail
                    };
                    self.emit_flint_burst(&anchor, tpos, burst_kind, (*ts_ms as u64) ^ 0x5A5A);
                }
            }
        }
    }

    fn hydrate_from_summaries(
        &mut self,
        summaries: &[SwarmRunSummary],
        snapshot: Option<&DashboardSnapshot>,
    ) {
        for s in summaries {
            let ev = SwarmEvent::Dispatch {
                ts_ms: s.started_at_ms,
                request_id: s.request_id.clone(),
                correlation_id: s.correlation_id.clone(),
                parent_request_id: s.parent_request_id.clone(),
                orchestrator: s.orchestrator.clone(),
                agent_name: s.agent_name.clone(),
                node: s.node.clone(),
                backend: s.backend,
                model: s.model.clone(),
                asked_model: s.asked_model.clone(),
                task_type: s.task_type.clone(),
                route_reason: s.route_reason.clone(),
                attempt: s.attempt,
                prompt_preview: s.prompt_preview.clone(),
                system_preview: s.system_preview.clone(),
                stream: true,
                trace_id: s.trace_id.clone(),
                span_id: None,
            };
            self.ingest_event(&ev, snapshot);

            let canon_id = self.resolve_canonical_req_id(&s.request_id, s.correlation_id.as_deref());
            if let Some(run) = self.runs.get_mut(&canon_id) {
                run.phase = s.phase;
                run.ended_at_ms = s.ended_at_ms;
                if !s.thinking_preview.is_empty() {
                    run.thinking_buf = s.thinking_preview.clone();
                }
                if !s.output_preview.is_empty() {
                    run.output_buf = s.output_preview.clone();
                }
                if !s.tool_preview.is_empty() {
                    run.tool_buf = s.tool_preview.clone();
                }
                run.decode_tps = s.decode_tps;
                run.latency_ms = s.latency_ms;
                run.ttft_ms = s.ttft_ms;
                run.prompt_tokens = s.prompt_tokens;
                run.completion_tokens = s.completion_tokens;
                run.reasoning_tokens = s.reasoning_tokens;
                if !s.phase.is_terminal() && s.completion_tokens > 0 {
                    run.streamed_chunks = s.completion_tokens;
                    run.streamed_bytes_acc = (s.completion_tokens as f64) * 3.6;
                    run.reasoning_bytes_acc = (s.reasoning_tokens as f64) * 3.6;
                }
                run.status_code = s.status_code;
                run.error = s.error.clone();
            }
            if let Some(w) = self.wire_anims.get_mut(&canon_id) {
                w.travel_t = 1.0;
                w.impact_triggered = true;
                w.prompt_packet = None;
            }
        }
        for pod in self.pods.values_mut() {
            pod.spawn_t = 1.0;
        }
        for petal in self.petals.values_mut() {
            petal.spawn_t = 1.0;
        }
        self.solve_layout_immediate(None);
    }

    fn prune_old_runs(&mut self) {
        if self.runs.len() <= MAX_RETAINED_RUNS {
            return;
        }
        let mut active_refs: HashSet<String> = HashSet::new();
        for pod in self.pods.values() {
            active_refs.insert(pod.primary_run_id.clone());
            for rid in &pod.run_ids {
                active_refs.insert(rid.clone());
            }
        }
        for pid in self.petals.keys() {
            active_refs.insert(pid.clone());
        }
        let mut removable: Vec<(u64, String)> = self
            .runs
            .iter()
            .filter(|(id, r)| r.phase.is_terminal() && !active_refs.contains(*id))
            .map(|(id, r)| (r.order_idx, id.clone()))
            .collect();
        removable.sort_by_key(|(ord, _)| *ord);
        let to_drop = self.runs.len().saturating_sub(MAX_RETAINED_RUNS);
        for (_, rid) in removable.into_iter().take(to_drop) {
            if let Some(removed) = self.runs.remove(&rid)
                && let Some(cid) = removed.correlation_id
            {
                self.corr_to_req.remove(&cid);
            }
            self.wire_anims.remove(&rid);
        }
    }

    fn pod_visible_thread_count(&self, pod: &EndpointPod) -> usize {
        let attached_petals = self
            .petals
            .values()
            .filter(|pt| {
                pt.endpoint_id == pod.id
                    || matches!(&pt.parent, PetalParent::Pod(ep) if ep == &pod.id)
            })
            .count();
        (1 + attached_petals).max(1)
    }

    fn pod_endpoint_stats(&self, pod: &EndpointPod) -> (usize, f64, SwarmPhase) {
        let mut seen: HashSet<&str> = HashSet::new();
        let mut active_threads = 0usize;
        let mut combined_tps = 0.0_f64;
        let mut rep_phase: Option<SwarmPhase> = None;

        for rid in &pod.run_ids {
            if seen.insert(rid.as_str())
                && let Some(r) = self.runs.get(rid)
                && !r.phase.is_terminal()
            {
                active_threads += 1;
                combined_tps += r.effective_tps();
                if rep_phase.is_none() || r.phase == SwarmPhase::Streaming {
                    rep_phase = Some(r.phase);
                }
            }
        }
        for pt in self.petals.values() {
            let belongs = pt.endpoint_id == pod.id
                || matches!(&pt.parent, PetalParent::Pod(ep) if ep == &pod.id);
            if belongs
                && seen.insert(pt.request_id.as_str())
                && let Some(r) = self.runs.get(&pt.request_id)
                && !r.phase.is_terminal()
            {
                active_threads += 1;
                combined_tps += r.effective_tps();
                if rep_phase.is_none() || r.phase == SwarmPhase::Streaming {
                    rep_phase = Some(r.phase);
                }
            }
        }

        let fallback_phase = self
            .runs
            .get(&pod.primary_run_id)
            .map(|r| r.phase)
            .unwrap_or(SwarmPhase::Done);
        (active_threads, combined_tps, rep_phase.unwrap_or(fallback_phase))
    }

    fn compute_desired_targets(&mut self) {
        let cores = self.active_cores();
        let pod_order: Vec<String> = self
            .ordered_pods()
            .into_iter()
            .map(|p| p.id.clone())
            .collect();
        let pod_count = pod_order.len();

        if cores.len() <= 1 {
            let core_pos = cores.first().map(|(_, p, _)| *p).unwrap_or(Vec2::ZERO);
            let ring1_r =
                RING1_BASE_RADIUS + ((pod_count as f32 - 4.0).max(0.0) * 28.0).min(150.0);
            for (idx, pid) in pod_order.iter().enumerate() {
                if let Some(pod) = self.pods.get_mut(pid) {
                    let ang = ring1_angle(idx, pod_count);
                    pod.target_pos =
                        core_pos + vec2(ang.cos(), ang.sin()) * ring1_r + pod.user_offset;
                }
            }
        } else {
            // Multi-Core elastic clustering + Shared Endpoint Pods:
            // - Pods hit simultaneously by 2+ distinct Project Cores sit cleanly between
            //   those Cores' centroids so dual color-coded wires converge without crossing.
            // - Single-Core Pods fan cleanly outward around their owning Core.
            let mut by_core: HashMap<String, Vec<String>> = HashMap::new();
            let mut shared_pods: Vec<(String, Vec<Vec2>)> = Vec::new();
            for pid in &pod_order {
                let owners = self
                    .pods
                    .get(pid)
                    .map(|p| self.pod_owning_cores(p, &cores))
                    .unwrap_or_default();
                if owners.len() >= 2 {
                    let pts: Vec<Vec2> = owners
                        .iter()
                        .filter_map(|(ck, _)| {
                            cores.iter().find(|(k, _, _)| k == ck).map(|(_, pos, _)| *pos)
                        })
                        .collect();
                    if pts.len() >= 2 {
                        shared_pods.push((pid.clone(), pts));
                        continue;
                    }
                }
                let matched_key = owners
                    .first()
                    .map(|(ck, _)| ck.clone())
                    .unwrap_or_else(|| cores[0].0.clone());
                by_core.entry(matched_key).or_default().push(pid.clone());
            }

            // Place shared pods midway between their owning Cores, staggered vertically
            for (sidx, (pid, pts)) in shared_pods.into_iter().enumerate() {
                let mut sum = Vec2::ZERO;
                for pt in &pts {
                    sum += *pt;
                }
                let centroid = sum / (pts.len() as f32);
                let axis = (pts[1] - pts[0]).normalized();
                let perp = if axis.length() > 0.1 {
                    vec2(-axis.y, axis.x)
                } else {
                    vec2(0.0, -1.0)
                };
                let sign = if sidx.is_multiple_of(2) { -1.0 } else { 1.0 };
                let band = (sidx / 2) as f32;
                let dist = 192.0 + band * 168.0;
                if let Some(pod) = self.pods.get_mut(&pid) {
                    pod.target_pos = centroid + perp * (sign * dist) + pod.user_offset;
                }
            }

            // Compute cluster centroid so single-Core pods fan outward away from sibling Cores
            let mut cluster_center = Vec2::ZERO;
            for (_, cp, _) in &cores {
                cluster_center += *cp;
            }
            cluster_center = cluster_center / (cores.len() as f32);

            for (core_key, core_pos, _) in &cores {
                let Some(group) = by_core.get(core_key) else {
                    continue;
                };
                let k = group.len();
                let out_vec = *core_pos - cluster_center;
                let base_ang = if out_vec.length() > 1.0 {
                    out_vec.y.atan2(out_vec.x)
                } else {
                    0.0
                };
                let r = RING1_BASE_RADIUS + 36.0 + ((k as f32 - 3.0).max(0.0) * 26.0).min(120.0);
                let spread = if k <= 2 { 0.92 } else { 0.72 };
                for (i, pid) in group.iter().enumerate() {
                    let offset_idx = i as f32 - (k.saturating_sub(1) as f32) * 0.5;
                    let ang = base_ang + offset_idx * spread;
                    if let Some(pod) = self.pods.get_mut(pid) {
                        pod.target_pos =
                            *core_pos + vec2(ang.cos(), ang.sin()) * r + pod.user_offset;
                    }
                }
            }
        }

        let mut by_parent_pod: HashMap<String, Vec<String>> = HashMap::new();
        let mut by_parent_petal: HashMap<String, Vec<String>> = HashMap::new();
        for petal in self.ordered_petals() {
            match &petal.parent {
                PetalParent::Pod(ep) => {
                    by_parent_pod
                        .entry(ep.clone())
                        .or_default()
                        .push(petal.request_id.clone());
                }
                PetalParent::Petal(pr) => {
                    by_parent_petal
                        .entry(pr.clone())
                        .or_default()
                        .push(petal.request_id.clone());
                }
            }
        }

        for (parent_ep, children) in &by_parent_pod {
            let parent_pos = self
                .pods
                .get(parent_ep)
                .map(|p| p.target_pos)
                .unwrap_or(Vec2::ZERO);
            let base_ang = if parent_pos.length() > 1.0 {
                parent_pos.y.atan2(parent_pos.x)
            } else {
                0.0
            };
            let k = children.len();
            let spread = 0.56_f32;
            for (i, req_id) in children.iter().enumerate() {
                let offset_idx = i as f32 - (k.saturating_sub(1) as f32) * 0.5;
                let ang = base_ang + offset_idx * spread;
                if let Some(petal) = self.petals.get_mut(req_id) {
                    petal.target_pos = parent_pos
                        + vec2(ang.cos(), ang.sin()) * RING2_OFFSET_RADIUS
                        + petal.user_offset;
                }
            }
        }

        for (parent_req, children) in &by_parent_petal {
            let parent_pos = self
                .petals
                .get(parent_req)
                .map(|p| p.target_pos)
                .unwrap_or(vec2(RING1_BASE_RADIUS, 0.0));
            let base_ang = if parent_pos.length() > 1.0 {
                parent_pos.y.atan2(parent_pos.x)
            } else {
                0.0
            };
            let k = children.len();
            let spread = 0.52_f32;
            for (i, req_id) in children.iter().enumerate() {
                let offset_idx = i as f32 - (k.saturating_sub(1) as f32) * 0.5;
                let ang = base_ang + offset_idx * spread;
                if let Some(petal) = self.petals.get_mut(req_id) {
                    petal.target_pos = parent_pos
                        + vec2(ang.cos(), ang.sin()) * (RING2_OFFSET_RADIUS * 0.92)
                        + petal.user_offset;
                }
            }
        }

        // Context-anchored Tool & Verify Sparks placed cleanly outside their exact owning Core/Pod/Petal
        let spark_order: Vec<(String, SparkAnchor)> = self
            .ordered_sparks()
            .into_iter()
            .map(|s| (s.id.clone(), s.anchor.clone()))
            .collect();
        let mut core_spark_counts: HashMap<String, usize> = HashMap::new();
        let mut pod_spark_counts: HashMap<String, usize> = HashMap::new();
        for (sid, anchor) in spark_order {
            let desired = match &anchor {
                SparkAnchor::Core(core_key) => {
                    let core_pos = self.core_pos_for_key(core_key);
                    let cnt = core_spark_counts.entry(core_key.clone()).or_insert(0);
                    let slot = *cnt;
                    *cnt += 1;
                    let side = if slot.is_multiple_of(2) { -1.0 } else { 1.0 };
                    let shift_x = ((slot / 2) as f32) * 116.0;
                    core_pos + vec2(shift_x, side * (CORE_SIZE.y * 0.5 + 34.0))
                }
                SparkAnchor::Pod(ep_id) => {
                    let c = self.pods.get(ep_id).map(|p| p.target_pos).unwrap_or(Vec2::ZERO);
                    let cnt = pod_spark_counts.entry(ep_id.clone()).or_insert(0);
                    let slot = *cnt;
                    *cnt += 1;
                    let sign_y = if c.y <= 0.0 { -1.0 } else { 1.0 };
                    let off_x = if slot == 0 {
                        0.0
                    } else if slot % 2 == 1 {
                        -64.0
                    } else {
                        64.0
                    };
                    vec2(c.x + off_x, c.y + sign_y * (POD_SIZE.y * 0.5 + 30.0))
                }
                SparkAnchor::Petal(req_id) => {
                    let c = self
                        .petals
                        .get(req_id)
                        .map(|p| p.target_pos)
                        .unwrap_or(Vec2::ZERO);
                    let sign_y = if c.y <= 0.0 { -1.0 } else { 1.0 };
                    vec2(c.x, c.y + sign_y * (PETAL_SIZE.y * 0.5 + 26.0))
                }
            };
            if let Some(sp) = self.sparks.get_mut(&sid) {
                sp.target_pos = desired;
            }
        }
    }

    fn resolve_layout_overlaps(&mut self, use_target: bool, pinned_key: Option<&str>) {
        struct Body {
            is_pod: bool,
            raw_id: String,
            pos: Vec2,
            size: Vec2,
            pinned: bool,
        }

        let mut bodies: Vec<Body> = Vec::with_capacity(self.pods.len() + self.petals.len());
        for pod in self.ordered_pods() {
            let key = format!("pod:{}", pod.id);
            bodies.push(Body {
                pinned: pinned_key == Some(key.as_str()),
                is_pod: true,
                raw_id: pod.id.clone(),
                pos: if use_target { pod.target_pos } else { pod.pos },
                size: POD_SIZE,
            });
        }
        for petal in self.ordered_petals() {
            let key = format!("petal:{}", petal.request_id);
            bodies.push(Body {
                pinned: pinned_key == Some(key.as_str()),
                is_pod: false,
                raw_id: petal.request_id.clone(),
                pos: if use_target { petal.target_pos } else { petal.pos },
                size: PETAL_SIZE,
            });
        }

        let core_positions: Vec<Vec2> = self
            .active_cores()
            .into_iter()
            .map(|(_, pos, _)| pos)
            .collect();
        let n = bodies.len();
        for _iter in 0..32 {
            let mut any_overlap = false;

            for b in &mut bodies {
                for &core_pos in &core_positions {
                    let req_x = (CORE_SIZE.x + b.size.x) * 0.5 + MIN_CORE_CLEARANCE;
                    let req_y = (CORE_SIZE.y + b.size.y) * 0.5 + MIN_CORE_CLEARANCE;
                    let d = b.pos - core_pos;
                    let ox = req_x - d.x.abs();
                    let oy = req_y - d.y.abs();
                    if ox > 0.0 && oy > 0.0 {
                        any_overlap = true;
                        if d.length() < 1e-3 {
                            b.pos = core_pos + vec2(req_x + 1.0, 0.0);
                        } else if ox < oy {
                            let sign = if d.x >= 0.0 { 1.0 } else { -1.0 };
                            b.pos.x += sign * (ox + 0.5);
                        } else {
                            let sign = if d.y >= 0.0 { 1.0 } else { -1.0 };
                            b.pos.y += sign * (oy + 0.5);
                        }
                    }
                }
            }

            for i in 0..n {
                for j in (i + 1)..n {
                    let req_x = (bodies[i].size.x + bodies[j].size.x) * 0.5 + MIN_NODE_PAD;
                    let req_y = (bodies[i].size.y + bodies[j].size.y) * 0.5 + MIN_NODE_PAD;
                    let d = bodies[j].pos - bodies[i].pos;
                    let ox = req_x - d.x.abs();
                    let oy = req_y - d.y.abs();
                    if ox > 0.0 && oy > 0.0 {
                        any_overlap = true;
                        let push = if d.length() < 1e-3 {
                            let ang = (i as f32 * 2.39996) + (j as f32 * 0.71);
                            vec2(ang.cos() * (ox + 1.0), ang.sin() * (oy + 1.0))
                        } else if ox < oy {
                            let sign = if d.x >= 0.0 { 1.0 } else { -1.0 };
                            vec2(sign * (ox + 0.5), 0.0)
                        } else {
                            let sign = if d.y >= 0.0 { 1.0 } else { -1.0 };
                            vec2(0.0, sign * (oy + 0.5))
                        };

                        match (bodies[i].pinned, bodies[j].pinned) {
                            (true, false) => bodies[j].pos += push,
                            (false, true) => bodies[i].pos -= push,
                            _ => {
                                bodies[i].pos -= push * 0.5;
                                bodies[j].pos += push * 0.5;
                            }
                        }
                    }
                }
            }

            if !any_overlap {
                break;
            }
        }

        // Write back solved pod/petal positions
        let mut solid_obstacles: Vec<(Vec2, Vec2)> =
            Vec::with_capacity(bodies.len() + core_positions.len());
        for &core_pos in &core_positions {
            solid_obstacles.push((core_pos, CORE_SIZE));
        }
        for b in bodies {
            solid_obstacles.push((b.pos, b.size));
            if b.is_pod {
                if let Some(pod) = self.pods.get_mut(&b.raw_id) {
                    if use_target {
                        pod.target_pos = b.pos;
                    } else {
                        pod.pos = b.pos;
                    }
                }
            } else if let Some(petal) = self.petals.get_mut(&b.raw_id) {
                if use_target {
                    petal.target_pos = b.pos;
                } else {
                    petal.pos = b.pos;
                }
            }
        }

        // Separate Tool/Verify sparks cleanly from Core, Pods, Petals, and each other
        let mut spark_bodies: Vec<(String, Vec2)> = self
            .ordered_sparks()
            .into_iter()
            .map(|s| (s.id.clone(), if use_target { s.target_pos } else { s.pos }))
            .collect();

        for _ in 0..16 {
            let mut moved = false;
            for (_, spos) in &mut spark_bodies {
                for &(obs_pos, obs_size) in &solid_obstacles {
                    let req_x = (obs_size.x + SPARK_SIZE.x) * 0.5 + MIN_SPARK_PAD;
                    let req_y = (obs_size.y + SPARK_SIZE.y) * 0.5 + MIN_SPARK_PAD;
                    let d = *spos - obs_pos;
                    let ox = req_x - d.x.abs();
                    let oy = req_y - d.y.abs();
                    if ox > 0.0 && oy > 0.0 {
                        moved = true;
                        if oy <= ox {
                            let sy = if d.y >= 0.0 { 1.0 } else { -1.0 };
                            spos.y += sy * (oy + 0.5);
                        } else {
                            let sx = if d.x >= 0.0 { 1.0 } else { -1.0 };
                            spos.x += sx * (ox + 0.5);
                        }
                    }
                }
            }
            let sn = spark_bodies.len();
            for i in 0..sn {
                for j in (i + 1)..sn {
                    let req_x = SPARK_SIZE.x + MIN_SPARK_PAD;
                    let req_y = SPARK_SIZE.y + MIN_SPARK_PAD;
                    let d = spark_bodies[j].1 - spark_bodies[i].1;
                    let ox = req_x - d.x.abs();
                    let oy = req_y - d.y.abs();
                    if ox > 0.0 && oy > 0.0 {
                        moved = true;
                        if oy <= ox {
                            let sy = if d.y >= 0.0 { 1.0 } else { -1.0 };
                            let push = sy * (oy + 0.5) * 0.5;
                            spark_bodies[i].1.y -= push;
                            spark_bodies[j].1.y += push;
                        } else {
                            let sx = if d.x >= 0.0 { 1.0 } else { -1.0 };
                            let push = sx * (ox + 0.5) * 0.5;
                            spark_bodies[i].1.x -= push;
                            spark_bodies[j].1.x += push;
                        }
                    }
                }
            }
            if !moved {
                break;
            }
        }

        for (sid, pos) in spark_bodies {
            if let Some(sp) = self.sparks.get_mut(&sid) {
                if use_target {
                    sp.target_pos = pos;
                } else {
                    sp.pos = pos;
                }
            }
        }
    }

    fn solve_layout_immediate(&mut self, pinned_key: Option<&str>) {
        self.compute_desired_targets();
        self.resolve_layout_overlaps(true, pinned_key);
        for pod in self.pods.values_mut() {
            pod.pos = pod.target_pos;
        }
        for petal in self.petals.values_mut() {
            petal.pos = petal.target_pos;
        }
        for spark in self.sparks.values_mut() {
            spark.pos = spark.target_pos;
        }
    }

    fn seed_initial_particles_for_all_wires(&mut self) {
        let items: Vec<(String, SwarmPhase, f64, usize)> = self
            .pods
            .values()
            .map(|p| {
                let (active_threads, combined_tps, active_phase) = self.pod_endpoint_stats(p);
                let visible_threads = self.pod_visible_thread_count(p);
                let phase = if active_threads > 0 {
                    active_phase
                } else {
                    self.runs
                        .get(&p.primary_run_id)
                        .map(|r| r.phase)
                        .unwrap_or(SwarmPhase::Done)
                };
                let tps = if combined_tps > 0.0 {
                    combined_tps
                } else {
                    self.runs
                        .get(&p.primary_run_id)
                        .map(SwarmRun::effective_tps)
                        .unwrap_or(0.0)
                };
                (p.primary_run_id.clone(), phase, tps, visible_threads)
            })
            .chain(self.petals.values().map(|pt| {
                let (ph, tps) = self
                    .runs
                    .get(&pt.request_id)
                    .map(|r| (r.phase, r.effective_tps()))
                    .unwrap_or((SwarmPhase::Done, 0.0));
                (pt.request_id.clone(), ph, tps, 1usize)
            }))
            .collect();

        for (rid, phase, eff_tps, threads) in items {
            let wire = self.wire_anims.entry(rid).or_default();
            wire.particles.clear();
            if phase.is_terminal() {
                continue;
            }
            let (_, speed, size, cap) = tps_particle_kinematics(phase, eff_tps);
            let strands = threads.clamp(1, 5);
            let count = (cap / 2 + strands).clamp(4, 12);
            for i in 0..count {
                let frac = (i as f32 + 0.35) / (count as f32);
                let is_ret = !matches!(phase, SwarmPhase::Prompting) && i % 3 == 2;
                wire.particles.push(WireParticle {
                    t: frac.clamp(0.05, 0.95),
                    speed: if is_ret { speed * 1.05 } else { speed },
                    dir: if is_ret { -1.0 } else { 1.0 },
                    size: if is_ret { size * 0.88 } else { size },
                    phase_offset: i as f32 * 0.9,
                    strand: (i % strands) as u8,
                });
            }
        }
    }

    fn aggregate_metrics(&self) -> FleetAggregate {
        let mut agg = FleetAggregate {
            active_routes: 0,
            total_routes: self.runs.len(),
            aggregate_tps: 0.0,
            total_prompt_tokens: 0,
            total_completion_tokens: 0,
            total_reasoning_tokens: 0,
            error_count: 0,
            completed_count: 0,
        };
        for run in self.runs.values() {
            if !run.phase.is_terminal() {
                agg.active_routes += 1;
                let tps = run.effective_tps();
                if tps > 0.0 {
                    agg.aggregate_tps += tps;
                }
            } else if run.phase == SwarmPhase::Error {
                agg.error_count += 1;
            } else {
                agg.completed_count += 1;
            }
            agg.total_prompt_tokens = agg.total_prompt_tokens.saturating_add(run.prompt_tokens);
            agg.total_completion_tokens = agg
                .total_completion_tokens
                .saturating_add(run.effective_completion_tokens());
            agg.total_reasoning_tokens = agg
                .total_reasoning_tokens
                .saturating_add(run.reasoning_tokens);
        }
        agg
    }

    fn wire_endpoints_world(&self, req_id: &str) -> Option<(Vec2, Vec2, Vec2, Vec2, bool)> {
        if let Some(petal) = self.petals.get(req_id) {
            let (from_center, from_size) = match &petal.parent {
                PetalParent::Pod(ep) => (
                    self.pods.get(ep).map(|p| p.pos).unwrap_or(Vec2::ZERO),
                    POD_SIZE,
                ),
                PetalParent::Petal(pr) => (
                    self.petals.get(pr).map(|p| p.pos).unwrap_or(Vec2::ZERO),
                    PETAL_SIZE,
                ),
            };
            return Some((from_center, from_size, petal.pos, PETAL_SIZE, true));
        }
        for pod in self.pods.values() {
            if pod.primary_run_id == req_id || pod.run_ids.iter().any(|r| r == req_id) {
                let orch_name = self
                    .runs
                    .get(req_id)
                    .map(|r| r.orchestrator.as_str())
                    .unwrap_or("");
                let core_pos = self.core_pos_for_orchestrator(orch_name);
                return Some((core_pos, CORE_SIZE, pod.pos, POD_SIZE, false));
            }
        }
        None
    }

    fn wire_midpoint_world(&self, req_id: &str) -> Option<Vec2> {
        let (fc, fs, tc, ts, is_ring2) = self.wire_endpoints_world(req_id)?;
        let (p0, p1, p2, p3) = compute_wire_bezier_world(fc, fs, tc, ts, is_ring2, 0.0);
        Some(cubic_bezier(p0, p1, p2, p3, 0.5))
    }

    #[allow(clippy::too_many_arguments)]
    fn tick(
        &mut self,
        dt: f32,
        anim_time: f32,
        exit_speed_scale: f32,
        pinned_key: Option<&str>,
        hovered: &HitTarget,
        selection: &mut Option<SwarmSelection>,
        focused_core_key: &mut Option<String>,
    ) -> bool {
        let mut needs_fast_repaint = false;

        self.compute_desired_targets();
        self.resolve_layout_overlaps(true, pinned_key);

        let pos_k = 1.0 - (-dt * 11.5).exp();
        let spawn_step = dt * 4.4;
        let flash_decay = dt * 1.45;

        // 0. Advance real-event Core dispatch/heartbeat shockwave ring + ballistic flint-and-steel sparks
        if let Some((ref mut t, _)) = self.core_pulse {
            *t += dt / 0.68;
            if *t >= 1.0 {
                self.core_pulse = None;
            } else {
                needs_fast_repaint = true;
            }
        }

        if !self.flint_flashes.is_empty() {
            for fl in &mut self.flint_flashes {
                fl.age += dt;
            }
            self.flint_flashes.retain(|fl| fl.age < fl.duration);
            if !self.flint_flashes.is_empty() {
                needs_fast_repaint = true;
            }
        }
        if !self.flint_particles.is_empty() {
            let drag = (-dt * 1.95).exp();
            let mut crackles: Vec<FlintParticle> = Vec::new();
            for fp in &mut self.flint_particles {
                fp.prev_pos = fp.pos;
                fp.age += dt;
                fp.vel.y += 285.0 * dt;
                fp.vel = fp.vel * drag;
                fp.pos += fp.vel * dt;

                // Secondary ferrocerium crackle split on energetic sparks
                if !fp.split_done
                    && fp.lifetime > 0.68
                    && fp.age > fp.lifetime * 0.44
                    && crackles.len() < 8
                {
                    fp.split_done = true;
                    let base_ang = fp.vel.y.atan2(fp.vel.x);
                    let spd = fp.vel.length().max(40.0) * 0.72;
                    for sign in [-1.0_f32, 1.0_f32] {
                        let a = base_ang + sign * 0.58;
                        let v = vec2(a.cos(), a.sin()) * spd;
                        crackles.push(FlintParticle {
                            pos: fp.pos,
                            prev_pos: fp.pos - v * 0.012,
                            vel: v,
                            age: 0.0,
                            lifetime: 0.26,
                            size: (fp.size * 0.68).max(1.1),
                            accent: fp.accent,
                            split_done: true,
                        });
                    }
                }
            }
            self.flint_particles.retain(|fp| fp.age < fp.lifetime);
            if !crackles.is_empty() && self.flint_particles.len() < 240 {
                self.flint_particles.extend(crackles);
            }
            if !self.flint_particles.is_empty() {
                needs_fast_repaint = true;
            }
        }

        // 1. Advance traveling route beams (`travel_t: 0..1`) & flying Liquid Glass Prompt Capsules
        let mut arrived_rids: Vec<String> = Vec::new();
        for (rid, wire) in &mut self.wire_anims {
            if wire.travel_t < 1.0 {
                wire.travel_t = (wire.travel_t + dt / 0.38).min(1.0);
                needs_fast_repaint = true;
            }
            if !wire.impact_triggered && wire.travel_t >= 0.95 {
                wire.impact_triggered = true;
                wire.flash_t = wire.flash_t.max(0.88);
                arrived_rids.push(rid.clone());
                needs_fast_repaint = true;
            }
            if let Some(ref mut pkt) = wire.prompt_packet {
                pkt.t += pkt.speed * dt;
                needs_fast_repaint = true;
                if pkt.t >= 1.0 {
                    wire.flash_t = 1.0;
                    arrived_rids.push(rid.clone());
                    wire.prompt_packet = None;
                }
            }
        }
        for rid in arrived_rids {
            if let Some(petal) = self.petals.get_mut(&rid) {
                petal.flash_t = 1.0;
            }
            if let Some(ep_id) = self.runs.get(&rid).map(|r| r.endpoint_id.clone())
                && let Some(pod) = self.pods.get_mut(&ep_id)
            {
                pod.flash_t = 1.0;
            }
        }

        // 2. Smoothly spring positions & bloom pods, petals, and sparks
        for pod in self.pods.values_mut() {
            let wire_travel = self
                .wire_anims
                .get(&pod.primary_run_id)
                .map(|w| w.travel_t)
                .unwrap_or(1.0);
            if wire_travel >= 0.72 && pod.spawn_t < 1.0 {
                pod.spawn_t = (pod.spawn_t + spawn_step).min(1.0);
                needs_fast_repaint = true;
            } else if pod.spawn_t < 1.0 {
                needs_fast_repaint = true;
            }
            if pod.flash_t > 0.0 {
                pod.flash_t = (pod.flash_t - flash_decay).max(0.0);
                needs_fast_repaint = true;
            }
            let diff = pod.target_pos - pod.pos;
            if diff.length() > 0.15 {
                pod.pos += diff * pos_k;
                needs_fast_repaint = true;
            } else {
                pod.pos = pod.target_pos;
            }
        }
        for petal in self.petals.values_mut() {
            let wire_travel = self
                .wire_anims
                .get(&petal.request_id)
                .map(|w| w.travel_t)
                .unwrap_or(1.0);
            if wire_travel >= 0.72 && petal.spawn_t < 1.0 {
                petal.spawn_t = (petal.spawn_t + spawn_step).min(1.0);
                needs_fast_repaint = true;
            } else if petal.spawn_t < 1.0 {
                needs_fast_repaint = true;
            }
            if petal.flash_t > 0.0 {
                petal.flash_t = (petal.flash_t - flash_decay).max(0.0);
                needs_fast_repaint = true;
            }
            let diff = petal.target_pos - petal.pos;
            if diff.length() > 0.15 {
                petal.pos += diff * pos_k;
                needs_fast_repaint = true;
            } else {
                petal.pos = petal.target_pos;
            }
        }
        for sp in self.sparks.values_mut() {
            if sp.spawn_t < 1.0 {
                sp.spawn_t = (sp.spawn_t + spawn_step).min(1.0);
                needs_fast_repaint = true;
            }
            let diff = sp.target_pos - sp.pos;
            if diff.length() > 0.15 {
                sp.pos += diff * pos_k;
                needs_fast_repaint = true;
            } else {
                sp.pos = sp.target_pos;
            }
        }

        self.resolve_layout_overlaps(false, pinned_key);

        // 3. True-to-life entry/exit & hover/selection fade-pause for petals, pods, and sparks
        let is_petal_pinned = |rid: &str, sel: Option<&SwarmSelection>| {
            matches!(hovered, HitTarget::Petal(id) | HitTarget::Wire(id) if id == rid)
                || matches!(sel, Some(SwarmSelection::Petal(id) | SwarmSelection::Wire(id)) if id == rid)
        };

        let mut expired_petals: Vec<String> = Vec::new();
        let petal_ids: Vec<String> = self.petals.keys().cloned().collect();
        for rid in petal_ids {
            let run_phase = self.runs.get(&rid).map(|r| r.phase);
            let is_terminal = run_phase.is_none_or(SwarmPhase::is_terminal);
            let is_err = run_phase == Some(SwarmPhase::Error);
            let pinned = is_petal_pinned(&rid, selection.as_ref());
            if let Some(petal) = self.petals.get_mut(&rid) {
                if !is_terminal {
                    petal.cooldown_elapsed = 0.0;
                    petal.fade_t = 1.0;
                    needs_fast_repaint = true;
                } else if pinned || exit_speed_scale <= 0.0 {
                    if petal.fade_t < 1.0 {
                        petal.fade_t = (petal.fade_t + dt * 4.5).min(1.0);
                        needs_fast_repaint = true;
                    }
                } else {
                    let (hold_s, total_s) = if is_err {
                        (LIVE_ERROR_HOLD_SECS, LIVE_ERROR_EXIT_SECS)
                    } else {
                        (LIVE_EXIT_HOLD_SECS, LIVE_EXIT_FADE_SECS)
                    };
                    let fade_span = (total_s - hold_s).max(0.2);
                    petal.cooldown_elapsed += dt * exit_speed_scale;
                    if petal.cooldown_elapsed >= total_s {
                        expired_petals.push(rid);
                        needs_fast_repaint = true;
                    } else if petal.cooldown_elapsed >= hold_s {
                        let rem = (total_s - petal.cooldown_elapsed).clamp(0.0, fade_span);
                        petal.fade_t = (rem / fade_span).clamp(0.0, 1.0);
                        needs_fast_repaint = true;
                    } else {
                        petal.fade_t = 1.0;
                        needs_fast_repaint = true;
                    }
                }
            }
        }
        for rid in expired_petals {
            self.petals.remove(&rid);
            self.wire_anims.remove(&rid);
            if matches!(selection.as_ref(), Some(SwarmSelection::Petal(id) | SwarmSelection::Wire(id)) if id == &rid)
            {
                *selection = None;
            }
        }

        let mut expired_pods: Vec<String> = Vec::new();
        let pod_ids: Vec<(String, String)> = self
            .pods
            .values()
            .map(|p| (p.id.clone(), p.primary_run_id.clone()))
            .collect();
        for (pid, primary_rid) in pod_ids {
            let has_live_petal = self.petals.values().any(|pt| {
                pt.endpoint_id == pid
                    || matches!(&pt.parent, PetalParent::Pod(ep) if ep == &pid)
            });
            let (all_pod_runs_terminal, any_error) = self
                .pods
                .get(&pid)
                .map(|pod| {
                    let all_term = pod
                        .run_ids
                        .iter()
                        .all(|rid| self.runs.get(rid).is_none_or(|r| r.phase.is_terminal()));
                    let err = self
                        .runs
                        .get(&pod.primary_run_id)
                        .is_some_and(|r| r.phase == SwarmPhase::Error);
                    (all_term, err)
                })
                .unwrap_or((true, false));
            let sel_ref = selection.as_ref();
            let direct_pinned = matches!(hovered, HitTarget::Pod(id) if id == &pid)
                || matches!(hovered, HitTarget::Wire(rid) if rid == &primary_rid)
                || matches!(sel_ref, Some(SwarmSelection::Pod(id)) if id == &pid)
                || matches!(sel_ref, Some(SwarmSelection::Wire(rid)) if rid == &primary_rid)
                || self.petals.values().any(|pt| {
                    (pt.endpoint_id == pid
                        || matches!(&pt.parent, PetalParent::Pod(ep) if ep == &pid))
                        && is_petal_pinned(&pt.request_id, sel_ref)
                });

            if let Some(pod) = self.pods.get_mut(&pid) {
                if !all_pod_runs_terminal || has_live_petal {
                    pod.cooldown_elapsed = 0.0;
                    pod.fade_t = 1.0;
                    if !all_pod_runs_terminal {
                        needs_fast_repaint = true;
                    }
                } else if direct_pinned || exit_speed_scale <= 0.0 {
                    if pod.fade_t < 1.0 {
                        pod.fade_t = (pod.fade_t + dt * 4.5).min(1.0);
                        needs_fast_repaint = true;
                    }
                } else {
                    let (hold_s, total_s) = if any_error {
                        (LIVE_ERROR_HOLD_SECS, LIVE_ERROR_EXIT_SECS)
                    } else {
                        (LIVE_EXIT_HOLD_SECS, LIVE_EXIT_FADE_SECS)
                    };
                    let fade_span = (total_s - hold_s).max(0.2);
                    pod.cooldown_elapsed += dt * exit_speed_scale;
                    if pod.cooldown_elapsed >= total_s {
                        expired_pods.push(pid);
                        needs_fast_repaint = true;
                    } else if pod.cooldown_elapsed >= hold_s {
                        let rem = (total_s - pod.cooldown_elapsed).clamp(0.0, fade_span);
                        pod.fade_t = (rem / fade_span).clamp(0.0, 1.0);
                        needs_fast_repaint = true;
                    } else {
                        pod.fade_t = 1.0;
                        needs_fast_repaint = true;
                    }
                }
            }
        }
        for pid in expired_pods {
            if let Some(removed) = self.pods.remove(&pid) {
                self.wire_anims.remove(&removed.primary_run_id);
                if matches!(selection.as_ref(), Some(SwarmSelection::Pod(id)) if id == &pid)
                    || matches!(selection.as_ref(), Some(SwarmSelection::Wire(rid)) if rid == &removed.primary_run_id)
                {
                    *selection = None;
                }
            }
        }

        // Tool & Verify Sparks 4.0s max auto-fade (paused while hovered or selected)
        let active_core_keys: HashSet<String> = self
            .active_cores()
            .into_iter()
            .map(|(k, _, _)| k)
            .collect();
        let mut expired_sparks: Vec<String> = Vec::new();
        let spark_ids: Vec<String> = self.sparks.keys().cloned().collect();
        for sid in spark_ids {
            let pinned = matches!(hovered, HitTarget::Spark(id) if id == &sid)
                || matches!(selection.as_ref(), Some(SwarmSelection::Spark(id)) if id == &sid);
            if let Some(sp) = self.sparks.get_mut(&sid) {
                // Drop orphaned pod/petal/core sparks if their anchor disappeared
                let anchor_alive = match &sp.anchor {
                    SparkAnchor::Core(ck) => {
                        active_core_keys.len() <= 1 || active_core_keys.contains(ck)
                    }
                    SparkAnchor::Pod(ep) => self.pods.contains_key(ep),
                    SparkAnchor::Petal(rid) => self.petals.contains_key(rid),
                };
                if !anchor_alive {
                    expired_sparks.push(sid);
                    continue;
                }
                if pinned {
                    if sp.fade_t < 1.0 {
                        sp.fade_t = (sp.fade_t + dt * 4.0).min(1.0);
                        needs_fast_repaint = true;
                    }
                } else {
                    sp.cooldown_elapsed += dt;
                    let fade_start = SPARK_COOLDOWN_SECS - SPARK_FADE_SECS;
                    if sp.cooldown_elapsed >= SPARK_COOLDOWN_SECS {
                        expired_sparks.push(sid);
                        needs_fast_repaint = true;
                    } else if sp.cooldown_elapsed >= fade_start {
                        let rem = (SPARK_COOLDOWN_SECS - sp.cooldown_elapsed)
                            .clamp(0.0, SPARK_FADE_SECS);
                        sp.fade_t = (rem / SPARK_FADE_SECS).clamp(0.0, 1.0);
                        needs_fast_repaint = true;
                    } else {
                        sp.fade_t = 1.0;
                    }
                }
            }
        }
        for sid in expired_sparks {
            self.sparks.remove(&sid);
            if matches!(selection.as_ref(), Some(SwarmSelection::Spark(id)) if id == &sid) {
                *selection = None;
            }
        }

        // 3B. True-to-life smooth exit for idle secondary Project Cores (keeps at least 1 Core alive)
        let orch_keys: Vec<String> = self.orchestrators.keys().cloned().collect();
        let most_recent_key = self
            .orchestrators
            .iter()
            .max_by_key(|(_, st)| st.updated_at_ms)
            .map(|(k, _)| k.clone());
        let active_core_set: HashSet<String> = self
            .orchestrators
            .iter()
            .filter(|(k, st)| {
                !matches!(
                    st.status.trim().to_ascii_lowercase().as_str(),
                    "" | "idle" | "done" | "ready" | "standby"
                ) || self.runs.values().any(|r| {
                    !r.phase.is_terminal() && Self::normalize_orch_key(&r.orchestrator) == **k
                })
            })
            .map(|(k, _)| k.clone())
            .collect();
        let mut retract_cores: Vec<String> = Vec::new();
        for ck in orch_keys {
            let has_live_run = self.runs.values().any(|r| {
                !r.phase.is_terminal() && Self::normalize_orch_key(&r.orchestrator) == ck
            });
            let has_live_pod = self.pods.values().any(|pod| {
                pod.run_ids.iter().any(|rid| {
                    self.runs
                        .get(rid)
                        .is_some_and(|r| Self::normalize_orch_key(&r.orchestrator) == ck)
                })
            });
            if has_live_run || has_live_pod {
                self.core_quiet_secs.insert(ck.clone(), 0.0);
                self.core_cooldowns.insert(ck.clone(), 0.0);
                let fade = self.core_fade.entry(ck).or_insert(1.0);
                if *fade < 1.0 {
                    *fade = (*fade + dt * 4.5).min(1.0);
                    needs_fast_repaint = true;
                }
                continue;
            }

            let is_idle_status = self
                .orchestrators
                .get(&ck)
                .is_none_or(|st| {
                    matches!(
                        st.status.trim().to_ascii_lowercase().as_str(),
                        "" | "idle" | "done" | "ready" | "standby"
                    )
                });
            if !is_idle_status {
                let quiet = self.core_quiet_secs.entry(ck.clone()).or_insert(0.0);
                *quiet += dt;
                if *quiet >= ORCH_STALE_IDLE_SECS
                    && let Some(st) = self.orchestrators.get_mut(&ck)
                {
                    st.status = "idle".to_string();
                    st.active_task = None;
                    st.detail = None;
                } else {
                    self.core_cooldowns.insert(ck.clone(), 0.0);
                    let fade = self.core_fade.entry(ck).or_insert(1.0);
                    if *fade < 1.0 {
                        *fade = (*fade + dt * 4.5).min(1.0);
                        needs_fast_repaint = true;
                    }
                    continue;
                }
            }

            let other_core_active = active_core_set.iter().any(|k| k != &ck);
            let pinned = self.orchestrators.len() <= 1
                || matches!(hovered, HitTarget::Core(k) if k == &ck)
                || matches!(selection.as_ref(), Some(SwarmSelection::Core(k)) if k == &ck)
                || focused_core_key.as_deref() == Some(ck.as_str())
                || (!other_core_active && most_recent_key.as_deref() == Some(ck.as_str()));

            if pinned || exit_speed_scale <= 0.0 {
                self.core_cooldowns.insert(ck.clone(), 0.0);
                let fade = self.core_fade.entry(ck).or_insert(1.0);
                if *fade < 1.0 {
                    *fade = (*fade + dt * 4.5).min(1.0);
                    needs_fast_repaint = true;
                }
            } else {
                let elapsed = self.core_cooldowns.entry(ck.clone()).or_insert(0.0);
                *elapsed += dt * exit_speed_scale;
                let fade_start = (CORE_IDLE_EXIT_SECS - CORE_EXIT_FADE_SECS).max(0.0);
                if *elapsed >= CORE_IDLE_EXIT_SECS {
                    retract_cores.push(ck);
                    needs_fast_repaint = true;
                } else if *elapsed >= fade_start {
                    let rem = (CORE_IDLE_EXIT_SECS - *elapsed).clamp(0.0, CORE_EXIT_FADE_SECS);
                    self.core_fade
                        .insert(ck, (rem / CORE_EXIT_FADE_SECS).clamp(0.0, 1.0));
                    needs_fast_repaint = true;
                } else {
                    self.core_fade.insert(ck, 1.0);
                    needs_fast_repaint = true;
                }
            }
        }
        for ck in retract_cores {
            if self.orchestrators.len() > 1 {
                self.orchestrators.remove(&ck);
                self.core_cooldowns.remove(&ck);
                self.core_fade.remove(&ck);
                self.core_quiet_secs.remove(&ck);
                self.core_user_offsets.remove(&ck);
                if matches!(selection.as_ref(), Some(SwarmSelection::Core(k)) if k == &ck) {
                    *selection = None;
                }
                if focused_core_key.as_deref() == Some(ck.as_str()) {
                    *focused_core_key = None;
                }
            }
        }

        // 4. Tick TPS-proportional kinetic particles & flashes
        let wire_targets: Vec<(String, SwarmPhase, f64, usize)> = self
            .pods
            .values()
            .map(|p| {
                let (active_threads, combined_tps, active_phase) = self.pod_endpoint_stats(p);
                let visible_threads = self.pod_visible_thread_count(p);
                let phase = if active_threads > 0 {
                    active_phase
                } else {
                    self.runs
                        .get(&p.primary_run_id)
                        .map(|r| r.phase)
                        .unwrap_or(SwarmPhase::Done)
                };
                let tps = if combined_tps > 0.0 {
                    combined_tps
                } else {
                    self.runs
                        .get(&p.primary_run_id)
                        .map(SwarmRun::effective_tps)
                        .unwrap_or(0.0)
                };
                (p.primary_run_id.clone(), phase, tps, visible_threads)
            })
            .chain(self.petals.values().map(|pt| {
                let (ph, tps) = self
                    .runs
                    .get(&pt.request_id)
                    .map(|r| (r.phase, r.effective_tps()))
                    .unwrap_or((SwarmPhase::Done, 0.0));
                (pt.request_id.clone(), ph, tps, 1usize)
            }))
            .collect();

        for (rid, phase, eff_tps, threads) in wire_targets {
            let wire = self.wire_anims.entry(rid).or_default();
            if wire.flash_t > 0.0 {
                wire.flash_t = (wire.flash_t - dt * 1.35).max(0.0);
                needs_fast_repaint = true;
            }
            wire.shimmer_phase = (wire.shimmer_phase + dt * 2.8) % TAU;

            for p in &mut wire.particles {
                p.t += p.dir * p.speed * dt;
            }
            wire.particles.retain(|p| p.t >= 0.0 && p.t <= 1.0);

            if !phase.is_terminal() && wire.travel_t >= 0.96 {
                needs_fast_repaint = true;
                let (base_rate, speed, size, base_cap) = tps_particle_kinematics(phase, eff_tps);
                let strand_count = threads.clamp(1, 5);
                let mult = 1.0 + (strand_count.saturating_sub(1) as f32) * 0.35;
                let desired_rate = base_rate * mult;
                let max_particles = ((base_cap as f32 * mult).round() as usize).clamp(5, 22);

                wire.spawn_accum += dt * desired_rate;
                while wire.spawn_accum >= 1.0 && wire.particles.len() < max_particles {
                    wire.spawn_accum -= 1.0;
                    wire.spawn_seq = wire.spawn_seq.wrapping_add(1);

                    let is_return_streak = !matches!(phase, SwarmPhase::Prompting)
                        && wire.spawn_seq.is_multiple_of(3);
                    let dir = if is_return_streak { -1.0 } else { 1.0 };
                    let start_t = if dir > 0.0 { 0.01 } else { 0.99 };
                    let p_speed = if is_return_streak {
                        (speed * 1.06).min(4.8)
                    } else {
                        speed
                    };
                    let p_size = if is_return_streak { size * 0.88 } else { size };
                    let strand = (wire.spawn_seq as usize % strand_count) as u8;

                    wire.particles.push(WireParticle {
                        t: start_t,
                        speed: p_speed,
                        dir,
                        size: p_size,
                        phase_offset: anim_time * 3.1 + wire.spawn_seq as f32 * 0.7,
                        strand,
                    });
                }
            } else if !wire.particles.is_empty() {
                needs_fast_repaint = true;
            }
        }

        // 5. Sample real-time ECG throughput sparkline curves for fleet & every visible pod
        self.tps_sample_accum += dt;
        let has_active_runs = self.runs.values().any(|r| !r.phase.is_terminal());
        if has_active_runs {
            self.orch_quiet_secs = 0.0;
        } else if !self.orchestrator.status.eq_ignore_ascii_case("idle") {
            self.orch_quiet_secs += dt;
            if self.orch_quiet_secs >= ORCH_STALE_IDLE_SECS {
                self.orchestrator.status = "idle".to_string();
                self.orchestrator.active_task = None;
                self.orchestrator.detail = None;
            }
        }
        let should_sample = self.tps_sample_accum >= TPS_SPARKLINE_SAMPLE_DT
            || (has_active_runs && self.fleet_tps_history.is_empty());
        if should_sample {
            if self.tps_sample_accum >= TPS_SPARKLINE_SAMPLE_DT {
                self.tps_sample_accum = (self.tps_sample_accum - TPS_SPARKLINE_SAMPLE_DT)
                    .min(TPS_SPARKLINE_SAMPLE_DT);
            }
            let pod_samples: Vec<(String, f32)> = self
                .pods
                .values()
                .map(|p| {
                    let (active_threads, combined_tps, _) = self.pod_endpoint_stats(p);
                    let v = if active_threads > 0 {
                        combined_tps as f32
                    } else {
                        0.0
                    };
                    (p.id.clone(), v.max(0.0))
                })
                .collect();
            for (pid, sample) in pod_samples {
                if let Some(pod) = self.pods.get_mut(&pid) {
                    if pod.tps_history.len() >= TPS_SPARKLINE_CAP {
                        pod.tps_history.pop_front();
                    }
                    pod.tps_history.push_back(sample);
                }
            }
            let fleet_tps: f32 = self
                .runs
                .values()
                .filter(|r| !r.phase.is_terminal())
                .map(|r| r.effective_tps() as f32)
                .sum::<f32>()
                .max(0.0);
            if has_active_runs || !self.fleet_tps_history.is_empty() {
                if self.fleet_tps_history.len() >= TPS_SPARKLINE_CAP {
                    self.fleet_tps_history.pop_front();
                }
                self.fleet_tps_history.push_back(fleet_tps);
            }
        }

        needs_fast_repaint
    }

    fn build_wire_geometries(
        &self,
        camera: SwarmCamera,
        viewport_center: Vec2,
        selection: &Option<SwarmSelection>,
        hovered: &HitTarget,
        hovered_dock_node: Option<&str>,
        focused_core: Option<&str>,
    ) -> Vec<ComputedWireGeom> {
        let mut out = Vec::new();
        let zoom = camera.zoom;
        let cores = self.active_cores();

        // Collect all node & spark screen rects so mid-wire pills never overlap ANY entity.
        let mut obstacles: Vec<Rect> = Vec::new();
        for &(_, core_pos, _) in &cores {
            obstacles.push(
                camera
                    .world_rect_to_screen(core_pos, CORE_SIZE, viewport_center)
                    .expand(2.0),
            );
        }
        for pod in self.pods.values() {
            if pod.fade_t > 0.05 {
                let sc = ease_out_cubic(pod.spawn_t).max(0.2);
                obstacles.push(
                    camera
                        .world_rect_to_screen(pod.pos, POD_SIZE * sc, viewport_center)
                        .expand(2.0),
                );
            }
        }
        for petal in self.petals.values() {
            if petal.fade_t > 0.05 {
                let sc = ease_out_cubic(petal.spawn_t).max(0.2);
                obstacles.push(
                    camera
                        .world_rect_to_screen(petal.pos, PETAL_SIZE * sc, viewport_center)
                        .expand(2.0),
                );
            }
        }
        for sp in self.sparks.values() {
            if sp.fade_t > 0.05 {
                let sc = ease_out_cubic(sp.spawn_t).max(0.2);
                obstacles.push(
                    camera
                        .world_rect_to_screen(sp.pos, SPARK_SIZE * sc, viewport_center)
                        .expand(2.0),
                );
            }
        }

        let mut placed_pills: Vec<Rect> = Vec::new();
        let find_clear_pill = |p0: Vec2,
                               p1: Vec2,
                               p2: Vec2,
                               p3: Vec2,
                               size: Vec2,
                               obs: &[Rect],
                               pills: &[Rect]|
         -> Rect {
            let chord = p3 - p0;
            let len = chord.length().max(1.0);
            let normal = vec2(-chord.y / len, chord.x / len);
            for offset in [0.0f32, 16.0, -16.0, 28.0, -28.0] {
                for t in [0.50f32, 0.42, 0.58, 0.34, 0.66] {
                    let c = cubic_bezier(p0, p1, p2, p3, t) + normal * offset;
                    let cand = Rect::from_center_size(c, size);
                    let hits_node = obs.iter().any(|o| cand.intersects(o));
                    let hits_pill = pills.iter().any(|p| cand.expand(2.0).intersects(p));
                    if !hits_node && !hits_pill {
                        return cand;
                    }
                }
            }
            Rect::default()
        };

        // Ring 1 wires: Owning Orchestrator Core(s) -> Endpoint Pods
        // Shared Endpoint Pods hit by 2+ Project Cores get dual color-coded wires!
        for (idx, pod) in self.ordered_pods().into_iter().enumerate() {
            let owners = self.pod_owning_cores(pod, &cores);
            let is_shared = owners.len() >= 2;
            let (active_threads, combined_tps, active_phase) = self.pod_endpoint_stats(pod);
            let visible_threads = self.pod_visible_thread_count(pod);
            let dock_linked = hovered_dock_node
                .is_some_and(|k| k == pod.node.trim().to_ascii_lowercase());

            for (oidx, (owner_core_key, rep_req_id)) in owners.into_iter().enumerate() {
                let sway = if (idx + oidx) % 2 == 0 { 1.0 } else { -1.0 };
                let core_pos = self.core_pos_for_key(&owner_core_key);
                let run = self
                    .runs
                    .get(&rep_req_id)
                    .or_else(|| self.runs.get(&pod.primary_run_id));
                let (p0w, p1w, p2w, p3w) =
                    compute_wire_bezier_world(core_pos, CORE_SIZE, pod.pos, POD_SIZE, false, sway);
                let p0 = camera.world_to_screen(p0w, viewport_center);
                let p1 = camera.world_to_screen(p1w, viewport_center);
                let p2 = camera.world_to_screen(p2w, viewport_center);
                let p3 = camera.world_to_screen(p3w, viewport_center);

                let phase = if is_shared {
                    run.map(|r| r.phase).unwrap_or(active_phase)
                } else if active_threads > 0 {
                    active_phase
                } else {
                    run.map(|r| r.phase).unwrap_or(SwarmPhase::Done)
                };
                let label = if is_shared {
                    let ws_tag = run
                        .and_then(|r| split_orchestrator_id(&r.orchestrator).1)
                        .map(|w| truncate_chars(&w, 10));
                    let spd = run
                        .map(SwarmRun::effective_tps)
                        .filter(|&v| v > 0.0)
                        .map(format_compact_tps);
                    match (ws_tag, spd) {
                        (Some(w), Some(s)) => format!("{w} · {s}"),
                        (Some(w), None) => w,
                        (None, _) => format_wire_pill_label(run),
                    }
                } else if visible_threads >= 2 && combined_tps > 0.0 {
                    format!("{visible_threads}× · {}", format_compact_tps(combined_tps))
                } else if visible_threads >= 2 {
                    format!("{visible_threads} threads")
                } else {
                    format_wire_pill_label(run)
                };
                let pill_w = ((label.chars().count() as f32 * 6.4) + 26.0).clamp(62.0, 162.0)
                    * zoom.clamp(0.75, 1.15);
                let pill_h = 21.0 * zoom.clamp(0.78, 1.12);
                let pill_rect =
                    find_clear_pill(p0, p1, p2, p3, vec2(pill_w, pill_h), &obstacles, &placed_pills);
                if pill_rect.is_positive() {
                    placed_pills.push(pill_rect);
                }
                let travel_t = self
                    .wire_anims
                    .get(&rep_req_id)
                    .or_else(|| self.wire_anims.get(&pod.primary_run_id))
                    .map(|w| w.travel_t)
                    .unwrap_or(1.0);
                let focus_dim = focused_core
                    .map(|fk| if fk == owner_core_key { 1.0 } else { 0.16 })
                    .unwrap_or(1.0);
                let alpha = ((travel_t * 4.0).clamp(0.25, 1.0).max(ease_out_cubic(pod.spawn_t))
                    * pod.fade_t
                    * focus_dim)
                    .clamp(0.0, 1.0);
                let wire_color = if is_shared {
                    self.core_rim_color(&owner_core_key, &cores)
                        .lerp(pod.color, 0.25)
                } else {
                    pod.color
                };
                out.push(ComputedWireGeom {
                    wire_key: format!("r1::{owner_core_key}::{rep_req_id}"),
                    request_id: rep_req_id.clone(),
                    owner_core_key,
                    is_ring2: false,
                    thread_count: if is_shared { 1 } else { visible_threads },
                    node_color: wire_color,
                    p0_screen: p0,
                    p1_screen: p1,
                    p2_screen: p2,
                    p3_screen: p3,
                    pill_rect,
                    pill_label: label,
                    alpha,
                    phase,
                    is_selected: matches!(selection.as_ref(), Some(SwarmSelection::Wire(id)) if id == &rep_req_id),
                    is_hovered: matches!(hovered, HitTarget::Wire(id) if id == &rep_req_id)
                        || matches!(hovered, HitTarget::Pod(id) if id == &pod.id)
                        || dock_linked,
                });
            }
        }

        // Ring 2 wires: Parent Pod/Petal -> Subagent Petals
        for (idx, petal) in self.ordered_petals().into_iter().enumerate() {
            let (from_c, from_s) = match &petal.parent {
                PetalParent::Pod(ep) => (
                    self.pods.get(ep).map(|p| p.pos).unwrap_or(Vec2::ZERO),
                    POD_SIZE,
                ),
                PetalParent::Petal(pr) => (
                    self.petals.get(pr).map(|p| p.pos).unwrap_or(Vec2::ZERO),
                    PETAL_SIZE,
                ),
            };
            let sway = if idx % 2 == 0 { 0.85 } else { -0.85 };
            let (p0w, p1w, p2w, p3w) =
                compute_wire_bezier_world(from_c, from_s, petal.pos, PETAL_SIZE, true, sway);
            let p0 = camera.world_to_screen(p0w, viewport_center);
            let p1 = camera.world_to_screen(p1w, viewport_center);
            let p2 = camera.world_to_screen(p2w, viewport_center);
            let p3 = camera.world_to_screen(p3w, viewport_center);
            let run = self.runs.get(&petal.request_id);
            let owner_core_key = run
                .map(|r| Self::normalize_orch_key(&r.orchestrator))
                .unwrap_or_default();
            let phase = run.map(|r| r.phase).unwrap_or(SwarmPhase::Done);
            let label = format_wire_pill_label(run);
            let pill_w = ((label.chars().count() as f32 * 6.0) + 22.0).clamp(54.0, 126.0)
                * zoom.clamp(0.75, 1.12);
            let pill_h = 19.0 * zoom.clamp(0.78, 1.10);
            let pill_rect =
                find_clear_pill(p0, p1, p2, p3, vec2(pill_w, pill_h), &obstacles, &placed_pills);
            if pill_rect.is_positive() {
                placed_pills.push(pill_rect);
            }
            let travel_t = self
                .wire_anims
                .get(&petal.request_id)
                .map(|w| w.travel_t)
                .unwrap_or(1.0);
            let focus_dim = focused_core
                .map(|fk| if fk == owner_core_key { 1.0 } else { 0.16 })
                .unwrap_or(1.0);
            let alpha = ((travel_t * 4.0).clamp(0.25, 1.0).max(ease_out_cubic(petal.spawn_t))
                * petal.fade_t
                * focus_dim)
                .clamp(0.0, 1.0);
            let node_color = self
                .pods
                .get(&petal.endpoint_id)
                .map(|p| p.color)
                .or_else(|| run.map(|r| self.lookup_node_color(&r.node, &r.model, r.backend)))
                .unwrap_or(SEMANTIC_PURPLE);
            out.push(ComputedWireGeom {
                wire_key: format!("r2::{}", petal.request_id),
                request_id: petal.request_id.clone(),
                owner_core_key,
                is_ring2: true,
                thread_count: 1,
                node_color,
                p0_screen: p0,
                p1_screen: p1,
                p2_screen: p2,
                p3_screen: p3,
                pill_rect,
                pill_label: label,
                alpha,
                phase,
                is_selected: matches!(selection.as_ref(), Some(SwarmSelection::Wire(id)) if id == &petal.request_id),
                is_hovered: matches!(hovered, HitTarget::Wire(id) if id == &petal.request_id)
                    || matches!(hovered, HitTarget::Petal(id) if id == &petal.request_id),
            });
        }

        out
    }

    fn hit_test(
        &self,
        camera: SwarmCamera,
        pointer_screen: Vec2,
        viewport_center: Vec2,
        wires: &[ComputedWireGeom],
    ) -> HitTarget {
        // 1. Context-anchored Tool & Verify Sparks
        for sp in self.ordered_sparks().into_iter().rev() {
            if sp.fade_t <= 0.1 {
                continue;
            }
            let sc = ease_out_cubic(sp.spawn_t).max(0.25);
            let r = camera.world_rect_to_screen(sp.pos, SPARK_SIZE * sc, viewport_center);
            if r.expand(2.0).contains(pointer_screen) {
                return HitTarget::Spark(sp.id.clone());
            }
        }
        // 2. Mid-wire pills
        for w in wires.iter().rev() {
            if w.alpha > 0.15
                && w.pill_rect.is_positive()
                && w.pill_rect.expand(2.0).contains(pointer_screen)
            {
                return HitTarget::Wire(w.request_id.clone());
            }
        }
        // 3. Ring 2 Subagent Petals
        for petal in self.ordered_petals().into_iter().rev() {
            if petal.fade_t <= 0.1 {
                continue;
            }
            let sc = ease_out_cubic(petal.spawn_t).max(0.2);
            let r = camera.world_rect_to_screen(petal.pos, PETAL_SIZE * sc, viewport_center);
            if r.contains(pointer_screen) {
                return HitTarget::Petal(petal.request_id.clone());
            }
        }
        // 4. Ring 1 Endpoint Pods
        for pod in self.ordered_pods().into_iter().rev() {
            if pod.fade_t <= 0.1 {
                continue;
            }
            let sc = ease_out_cubic(pod.spawn_t).max(0.2);
            let r = camera.world_rect_to_screen(pod.pos, POD_SIZE * sc, viewport_center);
            if r.contains(pointer_screen) {
                return HitTarget::Pod(pod.id.clone());
            }
        }
        // 5. Center Core(s) — reverse iteration so topmost Core wins hit-test
        for (core_key, core_pos, _) in self.active_cores().into_iter().rev() {
            let core_rect = camera.world_rect_to_screen(core_pos, CORE_SIZE, viewport_center);
            if core_rect.contains(pointer_screen) {
                return HitTarget::Core(core_key);
            }
        }
        // 6. Cubic Bezier wire curves
        let mut best_wire: Option<(f32, String)> = None;
        for w in wires {
            if w.alpha <= 0.15 {
                continue;
            }
            let dist = point_to_cubic_bezier_dist(
                pointer_screen,
                w.p0_screen,
                w.p1_screen,
                w.p2_screen,
                w.p3_screen,
                20,
            );
            if dist <= WIRE_HIT_THRESHOLD_PT
                && best_wire.as_ref().is_none_or(|(bd, _)| dist < *bd)
            {
                best_wire = Some((dist, w.request_id.clone()));
            }
        }
        if let Some((_, rid)) = best_wire {
            return HitTarget::Wire(rid);
        }
        HitTarget::Background
    }
}

// ---------------------------------------------------------------------------
// Main Public State Struct
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct SwarmCanvasState {
    mode: SwarmMode,
    live_graph: SwarmGraph,
    replay_graph: SwarmGraph,
    replay: ReplayState,

    last_seen_seq: u64,
    last_hydration_gen: u64,
    /// Tracks latest ingested `updated_at_ms` per Core key so naturally faded idle Cores
    /// are never resurrected until a newer pulse/dispatch genuinely arrives.
    last_ingested_orch_ts: HashMap<String, i64>,

    camera: SwarmCamera,
    selection: Option<SwarmSelection>,
    last_drawn_selection: Option<SwarmSelection>,
    focused_core_key: Option<String>,
    hovered: HitTarget,
    hovered_dock_node: Option<String>,
    drag: Option<DragSession>,
    inspector_stream_filter: InspectorStreamFilter,

    pub auto_fit: bool,
    auto_focus: bool,
    pending_fit_all: bool,

    anim_time: f32,
    last_frame: Option<Instant>,
    last_viewport_size: Vec2,
    demo_sim: DemoSimState,
}

impl Default for SwarmCanvasState {
    fn default() -> Self {
        Self {
            mode: SwarmMode::Live,
            live_graph: SwarmGraph::default(),
            replay_graph: SwarmGraph::default(),
            replay: ReplayState::default(),
            last_seen_seq: 0,
            last_hydration_gen: 0,
            last_ingested_orch_ts: HashMap::new(),
            camera: SwarmCamera::default(),
            selection: None,
            last_drawn_selection: None,
            focused_core_key: None,
            hovered: HitTarget::Background,
            hovered_dock_node: None,
            drag: None,
            inspector_stream_filter: InspectorStreamFilter::Split,
            auto_fit: true,
            auto_focus: false,
            pending_fit_all: false,
            anim_time: 0.0,
            last_frame: None,
            last_viewport_size: vec2(1280.0, 800.0),
            demo_sim: DemoSimState::default(),
        }
    }
}

impl SwarmCanvasState {
    fn active_graph(&self) -> &SwarmGraph {
        match self.mode {
            SwarmMode::Live => &self.live_graph,
            SwarmMode::Replay => &self.replay_graph,
        }
    }

    fn active_graph_mut(&mut self) -> &mut SwarmGraph {
        match self.mode {
            SwarmMode::Live => &mut self.live_graph,
            SwarmMode::Replay => &mut self.replay_graph,
        }
    }

    /// Triggers a realistic multi-node, multi-brand + 4-thread local GPU animated simulation
    /// with distinct emblems, flying prompt capsule, and Tool/Verify sparks (zero LLM cost).
    pub fn seed_demo_burst(&mut self) {
        self.mode = SwarmMode::Live;
        self.clear_active_topology();
        self.demo_sim.burst_id += 1;
        let bid = self.demo_sim.burst_id;
        let base_ts = chrono::Utc::now().timestamp_millis();

        let pod1_req = format!("demo-{bid}-r1-local");
        let petal1a_req = format!("demo-{bid}-r2-sub-verify");
        let petal1b_req = format!("demo-{bid}-r2-sub-lint");
        let petal1c_req = format!("demo-{bid}-r2-sub-bench");
        let pod2_req = format!("demo-{bid}-r1-gpu-rig");
        let petal2a_req = format!("demo-{bid}-r2-sub-audit");
        let pod3_req = format!("demo-{bid}-r1-kimi");
        let pod4_req = format!("demo-{bid}-r1-claude");

        self.live_graph.ingest_event(
            &SwarmEvent::OrchestratorPulse {
                ts_ms: base_ts,
                orchestrator: "Antigravity".to_string(),
                goal: Some(
                    "Orchestrate multi-brand fleet synthesis, GPU audit & 4-thread verification"
                        .to_string(),
                ),
                status: "active".to_string(),
                active_task: Some("Parallel dispatch across local GPU, remote rig, Kimi & Claude".to_string()),
                detail: Some("Live Swarm synthetic telemetry pulse".to_string()),
                session_id: Some(format!("swarm-sim-{bid:03}")),
            },
            None,
        );

        // Ring 1 Pod 1 ([LOCAL] GPU chip emblem, Apple Emerald) — 4 concurrent live threads!
        self.live_graph.ingest_event(
            &SwarmEvent::Dispatch {
                ts_ms: base_ts,
                request_id: pod1_req.clone(),
                correlation_id: Some(format!("corr-{pod1_req}")),
                parent_request_id: None,
                orchestrator: "Antigravity".to_string(),
                agent_name: Some("lead-coder".to_string()),
                node: "local".to_string(),
                backend: BackendKind::Unsloth,
                model: "Coder-32B-Instruct".to_string(),
                asked_model: "local/Coder-32B-Instruct".to_string(),
                task_type: Some("code".to_string()),
                route_reason: Some("Lowest TTFT on local GPU with warm KV slot".to_string()),
                attempt: Some(1),
                prompt_preview: "Implement non-overlapping AABB repulsion solver for radial 2-ring node graphs with spring damping and hit-testing.".to_string(),
                system_preview: Some("You are a senior systems Rust engineer. Enforce #![forbid(unsafe_code)] and clean modular math.".to_string()),
                stream: true,
                trace_id: Some(format!("demo-trace-{bid}-1")),
                span_id: Some("span-local-1".to_string()),
            },
            None,
        );
        self.live_graph.ingest_event(
            &SwarmEvent::Token {
                ts_ms: base_ts + 90,
                request_id: pod1_req.clone(),
                correlation_id: None,
                node: "local".to_string(),
                model: "Coder-32B-Instruct".to_string(),
                token_kind: SwarmTokenKind::Thinking,
                text: "Checking pairwise half-extents + 28pt padding.\nSeparating along minimum penetration axis keeps layout stable.".to_string(),
                decode_tps: 118.4,
            },
            None,
        );
        self.live_graph.ingest_event(
            &SwarmEvent::Token {
                ts_ms: base_ts + 210,
                request_id: pod1_req.clone(),
                correlation_id: None,
                node: "local".to_string(),
                model: "Coder-32B-Instruct".to_string(),
                token_kind: SwarmTokenKind::Output,
                text: "pub fn solve_repulsion(nodes: &mut [NodeBox], pad: f32) {\n    for _ in 0..24 {\n        for i in 0..nodes.len() { /* push min axis */ }\n    }\n}".to_string(),
                decode_tps: 126.8,
            },
            None,
        );

        // Ring 2 Petal 1A (child verifier)
        self.live_graph.ingest_event(
            &SwarmEvent::Dispatch {
                ts_ms: base_ts + 120,
                request_id: petal1a_req.clone(),
                correlation_id: Some(format!("corr-{petal1a_req}")),
                parent_request_id: Some(pod1_req.clone()),
                orchestrator: "Antigravity".to_string(),
                agent_name: Some("verifier-1".to_string()),
                node: "local".to_string(),
                backend: BackendKind::Unsloth,
                model: "Coder-32B-Instruct".to_string(),
                asked_model: "local/Coder-32B-Instruct".to_string(),
                task_type: Some("test".to_string()),
                route_reason: Some("Spawned child verifier on parent endpoint".to_string()),
                attempt: Some(1),
                prompt_preview: "Generate boundary unit tests verifying zero AABB overlaps across 10 simultaneous nodes.".to_string(),
                system_preview: None,
                stream: true,
                trace_id: Some(format!("demo-trace-{bid}-1a")),
                span_id: Some("span-local-1a".to_string()),
            },
            None,
        );
        self.live_graph.ingest_event(
            &SwarmEvent::Token {
                ts_ms: base_ts + 240,
                request_id: petal1a_req.clone(),
                correlation_id: None,
                node: "local".to_string(),
                model: "Coder-32B-Instruct".to_string(),
                token_kind: SwarmTokenKind::Thinking,
                text: "Testing worst-case cluster: pods + petals + sparks starting coincident.\nVerifying core clearance >= 32pt and pair pad >= 28pt.".to_string(),
                decode_tps: 82.4,
            },
            None,
        );

        // Ring 2 Petal 1B (concurrent lint-pass)
        self.live_graph.ingest_event(
            &SwarmEvent::Dispatch {
                ts_ms: base_ts + 150,
                request_id: petal1b_req.clone(),
                correlation_id: Some(format!("corr-{petal1b_req}")),
                parent_request_id: None,
                orchestrator: "Antigravity".to_string(),
                agent_name: Some("lint-pass".to_string()),
                node: "local".to_string(),
                backend: BackendKind::Unsloth,
                model: "Coder-32B-Instruct".to_string(),
                asked_model: "local/Coder-32B-Instruct".to_string(),
                task_type: Some("review".to_string()),
                route_reason: Some("Concurrent batch slot on local endpoint".to_string()),
                attempt: Some(1),
                prompt_preview: "Audit UTF-8 slicing boundaries and clippy warnings across canvas renderer.".to_string(),
                system_preview: None,
                stream: true,
                trace_id: Some(format!("demo-trace-{bid}-1b")),
                span_id: Some("span-local-1b".to_string()),
            },
            None,
        );
        self.live_graph.ingest_event(
            &SwarmEvent::Token {
                ts_ms: base_ts + 270,
                request_id: petal1b_req.clone(),
                correlation_id: None,
                node: "local".to_string(),
                model: "Coder-32B-Instruct".to_string(),
                token_kind: SwarmTokenKind::Output,
                text: "Checked char_indices truncation guards.\nZero unsafe blocks detected; all clips bounded.".to_string(),
                decode_tps: 96.5,
            },
            None,
        );

        // Ring 2 Petal 1C (4th concurrent local thread: bench-runner)
        self.live_graph.ingest_event(
            &SwarmEvent::Dispatch {
                ts_ms: base_ts + 175,
                request_id: petal1c_req.clone(),
                correlation_id: Some(format!("corr-{petal1c_req}")),
                parent_request_id: None,
                orchestrator: "Antigravity".to_string(),
                agent_name: Some("bench-runner".to_string()),
                node: "local".to_string(),
                backend: BackendKind::Unsloth,
                model: "Coder-32B-Instruct".to_string(),
                asked_model: "local/Coder-32B-Instruct".to_string(),
                task_type: Some("bench".to_string()),
                route_reason: Some("4th parallel slot saturating local KV batching".to_string()),
                attempt: Some(1),
                prompt_preview: "Benchmark 60fps Bezier particle draw budget at 14 concurrent comets across 4 braided strands.".to_string(),
                system_preview: None,
                stream: true,
                trace_id: Some(format!("demo-trace-{bid}-1c")),
                span_id: Some("span-local-1c".to_string()),
            },
            None,
        );
        self.live_graph.ingest_event(
            &SwarmEvent::Token {
                ts_ms: base_ts + 295,
                request_id: petal1c_req.clone(),
                correlation_id: None,
                node: "local".to_string(),
                model: "Coder-32B-Instruct".to_string(),
                token_kind: SwarmTokenKind::Output,
                text: "bench_frame(strands=4, comets=42)\n=> frame_ms=1.84ms (540fps headroom)".to_string(),
                decode_tps: 93.5,
            },
            None,
        );

        // Ring 1 Pod 2 ([GPU-RIG] peer GPU in distinct Apple Purple) — Deep Thinking
        self.live_graph.ingest_event(
            &SwarmEvent::Dispatch {
                ts_ms: base_ts + 40,
                request_id: pod2_req.clone(),
                correlation_id: Some(format!("corr-{pod2_req}")),
                parent_request_id: None,
                orchestrator: "Antigravity".to_string(),
                agent_name: Some("architect".to_string()),
                node: "gpu-rig".to_string(),
                backend: BackendKind::Strata,
                model: "Reasoner-70B-MoE".to_string(),
                asked_model: "gpu-rig/Reasoner-70B-MoE".to_string(),
                task_type: Some("plan".to_string()),
                route_reason: Some("Highest reasoning pass@1 on remote GPU cluster".to_string()),
                attempt: Some(1),
                prompt_preview: "Design refracting Liquid Glass paint order so glowing Bezier packets visibly bend behind frosted node rims.".to_string(),
                system_preview: Some("Evaluate shader compositing order, backdrop refraction depth, and OLED contrast.".to_string()),
                stream: true,
                trace_id: Some(format!("demo-trace-{bid}-2")),
                span_id: Some("span-rig-1".to_string()),
            },
            None,
        );
        self.live_graph.ingest_event(
            &SwarmEvent::Token {
                ts_ms: base_ts + 180,
                request_id: pod2_req.clone(),
                correlation_id: None,
                node: "gpu-rig".to_string(),
                model: "Reasoner-70B-MoE".to_string(),
                token_kind: SwarmTokenKind::Thinking,
                text: "1. Paint OLED dot-grid + radial ambient halo first.\n2. Paint braided Bezier wires + comets on same layer.\n3. Submit Glass::new().glow(entry_port, intensity) over conduits.".to_string(),
                decode_tps: 58.6,
            },
            None,
        );

        // Ring 2 Petal 2A (child subagent under gpu-rig)
        self.live_graph.ingest_event(
            &SwarmEvent::Dispatch {
                ts_ms: base_ts + 190,
                request_id: petal2a_req.clone(),
                correlation_id: Some(format!("corr-{petal2a_req}")),
                parent_request_id: Some(pod2_req.clone()),
                orchestrator: "Antigravity".to_string(),
                agent_name: Some("shader-audit".to_string()),
                node: "gpu-rig".to_string(),
                backend: BackendKind::Strata,
                model: "Reasoner-70B-MoE".to_string(),
                asked_model: "gpu-rig/Reasoner-70B-MoE".to_string(),
                task_type: Some("audit".to_string()),
                route_reason: Some("Delegated WGSL refraction verification".to_string()),
                attempt: Some(1),
                prompt_preview: "Verify GlassInst glow_pos and rim_width scaling at 2x HiDPI.".to_string(),
                system_preview: None,
                stream: true,
                trace_id: Some(format!("demo-trace-{bid}-2a")),
                span_id: Some("span-rig-2a".to_string()),
            },
            None,
        );
        self.live_graph.ingest_event(
            &SwarmEvent::Token {
                ts_ms: base_ts + 290,
                request_id: petal2a_req.clone(),
                correlation_id: None,
                node: "gpu-rig".to_string(),
                model: "Reasoner-70B-MoE".to_string(),
                token_kind: SwarmTokenKind::ToolCall,
                text: "inspect_shader(pass=\"glass_refract\", hidpi=2.0)\n=> rim_width OK".to_string(),
                decode_tps: 44.1,
            },
            None,
        );

        // Ring 1 Pod 3 ([KIMI] crescent emblem in #38BDF8) — Prompting with flying PromptPacket!
        self.live_graph.ingest_event(
            &SwarmEvent::Dispatch {
                ts_ms: base_ts + 80,
                request_id: pod3_req.clone(),
                correlation_id: Some(format!("corr-{pod3_req}")),
                parent_request_id: None,
                orchestrator: "Antigravity".to_string(),
                agent_name: Some("doc-synth".to_string()),
                node: "kimi".to_string(),
                backend: BackendKind::Remote,
                model: "kimi-k2.5".to_string(),
                asked_model: "kimi/kimi-k2.5".to_string(),
                task_type: Some("review".to_string()),
                route_reason: Some("Long-context cloud BYOK synthesis route".to_string()),
                attempt: Some(1),
                prompt_preview: "Summarize live endpoint latency percentiles and highlight any prompt anomalies across the fleet.".to_string(),
                system_preview: Some("Output concise engineering bullet points.".to_string()),
                stream: true,
                trace_id: Some(format!("demo-trace-{bid}-3")),
                span_id: Some("span-kimi-1".to_string()),
            },
            None,
        );

        // Ring 1 Pod 4 ([CLAUDE] terracotta 8-ray starburst #D97757) — Done
        self.live_graph.ingest_event(
            &SwarmEvent::Dispatch {
                ts_ms: base_ts - 640,
                request_id: pod4_req.clone(),
                correlation_id: Some(format!("corr-{pod4_req}")),
                parent_request_id: None,
                orchestrator: "Antigravity".to_string(),
                agent_name: Some("spec-review".to_string()),
                node: "claude".to_string(),
                backend: BackendKind::Remote,
                model: "claude-sonnet-4".to_string(),
                asked_model: "anthropic/claude-sonnet-4".to_string(),
                task_type: Some("plan".to_string()),
                route_reason: Some("Architecture critique via cloud BYOK".to_string()),
                attempt: Some(1),
                prompt_preview: "Review replay idle-gap compression bounds and verify zero UI clutter in Live mode.".to_string(),
                system_preview: None,
                stream: true,
                trace_id: Some(format!("demo-trace-{bid}-4")),
                span_id: Some("span-claude-1".to_string()),
            },
            None,
        );
        self.live_graph.ingest_event(
            &SwarmEvent::Token {
                ts_ms: base_ts - 480,
                request_id: pod4_req.clone(),
                correlation_id: None,
                node: "claude".to_string(),
                model: "claude-sonnet-4".to_string(),
                token_kind: SwarmTokenKind::Output,
                text: "Replay compression approved: gaps >2.5s collapse to 0.5s.\nLive mode retains 0px bottom chrome.".to_string(),
                decode_tps: 148.0,
            },
            None,
        );
        self.live_graph.ingest_event(
            &SwarmEvent::Complete {
                ts_ms: base_ts - 110,
                request_id: pod4_req.clone(),
                correlation_id: None,
                node: "claude".to_string(),
                model: "claude-sonnet-4".to_string(),
                ok: true,
                status_code: 200,
                latency_ms: 530.0,
                ttft_ms: Some(46.0),
                decode_tps: 148.0,
                prompt_tokens: 312,
                completion_tokens: 94,
                reasoning_tokens: 0,
                error: None,
                trace_id: Some(format!("demo-trace-{bid}-4")),
            },
            None,
        );

        // Clean demo sparks: Core edit spark (tethered to Antigravity Core) + Local Pod verify PASS spark
        // Plus real flint-and-steel ballistic spark burst stepped ~0.12s forward for instant visual strike!
        self.live_graph.sparks.clear();
        self.live_graph.flint_particles.clear();
        self.live_graph.flint_flashes.clear();
        let agy_key = SwarmGraph::normalize_orch_key("Antigravity");
        self.live_graph.spawn_or_refresh_spark(
            SparkAnchor::Core(agy_key),
            SparkKind::Tool,
            "✎ swarm.rs".to_string(),
            "edit_file: crates/murmur-gui/src/tabs/swarm.rs — full-color logos, flint sparks & draggable Cores".to_string(),
            base_ts + 250,
        );
        let local_ep = endpoint_key("local", "Coder-32B-Instruct");
        self.live_graph.spawn_or_refresh_spark(
            SparkAnchor::Pod(local_ep),
            SparkKind::VerifyPass,
            "✓ cargo test".to_string(),
            "Attempt 1 PASSED: cargo test -p murmur-gui --lib (all unit tests green)".to_string(),
            base_ts + 310,
        );

        let mut demo_pod_curves: Vec<(String, f32, bool)> = Vec::new();
        for pod in self.live_graph.pods.values() {
            let (active_threads, combined_tps, _) = self.live_graph.pod_endpoint_stats(pod);
            let peak = if combined_tps > 0.0 {
                combined_tps as f32
            } else {
                self.live_graph
                    .runs
                    .get(&pod.primary_run_id)
                    .map(|r| r.effective_tps() as f32)
                    .unwrap_or(0.0)
            };
            demo_pod_curves.push((pod.id.clone(), peak, active_threads > 0));
        }
        const DEMO_ACTIVE_SHAPE: [f32; 16] = [
            0.18, 0.34, 0.56, 0.72, 0.85, 0.91, 0.88, 0.95, 1.00, 0.94, 0.97, 0.92, 0.99, 0.96,
            1.02, 1.00,
        ];
        const DEMO_DONE_SHAPE: [f32; 16] = [
            0.15, 0.45, 0.82, 0.98, 1.00, 0.94, 0.96, 0.89, 0.76, 0.42, 0.12, 0.0, 0.0, 0.0, 0.0,
            0.0,
        ];
        for (pid, peak, is_active) in demo_pod_curves {
            if let Some(pod) = self.live_graph.pods.get_mut(&pid) {
                pod.spawn_t = 1.0;
                pod.fade_t = 1.0;
                pod.flash_t = 0.85;
                pod.tps_history.clear();
                if peak > 1.0 {
                    let shape = if is_active {
                        &DEMO_ACTIVE_SHAPE
                    } else {
                        &DEMO_DONE_SHAPE
                    };
                    for &m in shape {
                        pod.tps_history.push_back(peak * m);
                    }
                }
            }
        }
        let demo_fleet_peak: f32 = self
            .live_graph
            .runs
            .values()
            .filter(|r| !r.phase.is_terminal())
            .map(|r| r.effective_tps() as f32)
            .sum();
        self.live_graph.fleet_tps_history.clear();
        if demo_fleet_peak > 1.0 {
            for &m in &DEMO_ACTIVE_SHAPE {
                self.live_graph.fleet_tps_history.push_back(demo_fleet_peak * m);
            }
        }
        for petal in self.live_graph.petals.values_mut() {
            petal.spawn_t = 1.0;
            petal.fade_t = 1.0;
            petal.flash_t = 0.85;
        }
        for sp in self.live_graph.sparks.values_mut() {
            sp.spawn_t = 1.0;
            sp.fade_t = 1.0;
        }
        for wire in self.live_graph.wire_anims.values_mut() {
            wire.travel_t = 1.0;
            wire.impact_triggered = true;
            wire.prompt_packet = None;
        }
        if let Some(kimi_wire) = self.live_graph.wire_anims.get_mut(&pod3_req) {
            kimi_wire.prompt_packet = Some(PromptPacket {
                t: 0.55,
                speed: 0.95,
                snippet: "Summarize latency…".to_string(),
            });
        }

        self.live_graph.solve_layout_immediate(None);
        self.live_graph.seed_initial_particles_for_all_wires();
        self.pending_fit_all = true;

        self.demo_sim = DemoSimState {
            active: true,
            elapsed: 0.0,
            step_accum: 0.0,
            burst_id: bid,
            token_cursor: 0,
            spawned_followup: false,
            pod1_req,
            petal1a_req,
            petal1b_req,
            petal1c_req,
            pod2_req,
            petal2a_req,
            pod3_req,
        };
    }

    /// Enters Replay mode for headless screenshot verification (using `live.swarm_replay_spans`
    /// when present, or a realistic multi-brand overnight synthetic span trace when offline).
    pub fn enter_replay_mode_for_demo(&mut self, live: &LiveDataState) {
        self.mode = SwarmMode::Replay;
        self.selection = None;
        self.replay.window_idx = 1; // 6H
        self.replay.speed_idx = 1; // 30×
        self.replay.playing = true;

        if !live.swarm_replay_spans.is_empty() {
            self.replay.demo_synthetic = false;
            self.replay.last_replay_gen = live.swarm_replay_gen;
            self.replay.schedule = ReplaySchedule::build(&live.swarm_replay_spans);
        } else {
            self.replay.demo_synthetic = true;
            let synth = build_demo_replay_spans();
            self.replay.schedule = ReplaySchedule::build(&synth);
        }

        let target_s = (self.replay.schedule.total_compressed_s * 0.52).max(0.4);
        self.seek_replay(target_s, live.snapshot.as_ref());
        self.pending_fit_all = true;
    }

    /// Selects the primary Orchestrator Core (opens the Core Inspector).
    pub fn select_core(&mut self) {
        let key = self
            .active_graph()
            .active_cores()
            .into_iter()
            .next()
            .map(|(k, _, _)| k)
            .unwrap_or_else(|| SwarmGraph::normalize_orch_key(&self.active_graph().orchestrator.name));
        self.selection = Some(SwarmSelection::Core(key));
        self.last_drawn_selection = self.selection.clone();
        self.camera.inspector_open_t = 1.0;
    }

    /// Selects the first visible Ring-1 wire (opens the Wire Route & Dispatch Inspector).
    pub fn select_first_wire(&mut self) {
        if let Some(pod) = self.active_graph().ordered_pods().into_iter().next() {
            self.selection = Some(SwarmSelection::Wire(pod.primary_run_id.clone()));
            self.last_drawn_selection = self.selection.clone();
            self.camera.inspector_open_t = 1.0;
        }
    }

    /// Selects the first visible Ring-1 Endpoint Pod (opens the Endpoint Stream Inspector).
    pub fn select_first_pod(&mut self) {
        if let Some(pod) = self.active_graph().ordered_pods().into_iter().next() {
            self.selection = Some(SwarmSelection::Pod(pod.id.clone()));
            self.last_drawn_selection = self.selection.clone();
            self.camera.inspector_open_t = 1.0;
        }
    }

    fn clear_active_topology(&mut self) {
        self.active_graph_mut().clear();
        self.selection = None;
        self.focused_core_key = None;
        self.hovered = HitTarget::Background;
        self.drag = None;
        if self.mode == SwarmMode::Live {
            self.demo_sim.active = false;
        }
    }

    fn dragged_entity_key(&self) -> Option<String> {
        let d = self.drag.as_ref()?;
        if !d.moved {
            return None;
        }
        match &d.target {
            HitTarget::Pod(id) => Some(format!("pod:{id}")),
            HitTarget::Petal(id) => Some(format!("petal:{id}")),
            _ => None,
        }
    }

    // -----------------------------------------------------------------------
    // Live Data Ingestion & Replay Sync
    // -----------------------------------------------------------------------

    fn upsert_live_orchestrator_if_newer(
        &mut self,
        orch: &SwarmOrchestratorState,
        force: bool,
    ) {
        let clean = orch.name.trim();
        if clean.is_empty() {
            return;
        }
        let key = SwarmGraph::normalize_orch_key(clean);
        let prev = self
            .last_ingested_orch_ts
            .get(&key)
            .copied()
            .unwrap_or(i64::MIN);
        if force || orch.updated_at_ms > prev {
            self.last_ingested_orch_ts
                .insert(key, orch.updated_at_ms.max(prev));
            self.live_graph.upsert_orchestrator(orch);
        }
    }

    fn ingest_live(&mut self, live: &LiveDataState) {
        let snap = live.snapshot.as_ref();
        self.live_graph.refresh_pod_brands_from_snapshot(snap);

        if live.swarm_hydration_gen != self.last_hydration_gen {
            self.last_hydration_gen = live.swarm_hydration_gen;
            for orch in &live.swarm_orchestrators {
                self.upsert_live_orchestrator_if_newer(orch, true);
            }
            if live.swarm_orchestrator.updated_at_ms > 0 || !live.swarm_hydrated_runs.is_empty() {
                self.demo_sim.active = false;
                if live.swarm_orchestrator.updated_at_ms
                    >= self.live_graph.orchestrator.updated_at_ms
                {
                    self.live_graph.orchestrator = live.swarm_orchestrator.clone();
                    if live.swarm_orchestrators.is_empty() {
                        self.upsert_live_orchestrator_if_newer(&live.swarm_orchestrator, true);
                    }
                }
                self.live_graph
                    .hydrate_from_summaries(&live.swarm_hydrated_runs, snap);
            }
        } else {
            for orch in &live.swarm_orchestrators {
                self.upsert_live_orchestrator_if_newer(orch, false);
            }
            if live.swarm_orchestrator.updated_at_ms > self.live_graph.orchestrator.updated_at_ms {
                self.live_graph.orchestrator = live.swarm_orchestrator.clone();
            }
        }

        if live.swarm_last_seq < self.last_seen_seq {
            self.last_seen_seq = 0;
        }

        let mut ingested_any = false;
        for seq_ev in &live.swarm_events {
            if seq_ev.seq > self.last_seen_seq {
                self.last_seen_seq = seq_ev.seq;
                if !ingested_any && self.demo_sim.active {
                    self.live_graph.clear();
                    self.demo_sim.active = false;
                }
                self.live_graph.ingest_event(&seq_ev.event, snap);
                ingested_any = true;
            }
        }

        // Sync Replay schedule when fresh spans arrive from SQLite
        if live.swarm_replay_gen != self.replay.last_replay_gen {
            self.replay.last_replay_gen = live.swarm_replay_gen;
            self.replay.demo_synthetic = false;
            self.replay.schedule = ReplaySchedule::build(&live.swarm_replay_spans);
            if self.mode == SwarmMode::Replay {
                self.replay.playhead_s = 0.0;
                self.replay.playing = !self.replay.schedule.items.is_empty();
                self.seek_replay(0.0, snap);
                self.pending_fit_all = true;
            }
        }
    }

    fn seek_replay(&mut self, target_s: f32, snapshot: Option<&DashboardSnapshot>) {
        let total = self.replay.schedule.total_compressed_s.max(0.0);
        let clamped = target_s.clamp(0.0, total);
        self.replay.playhead_s = clamped;
        self.replay.emitted_dispatches.clear();
        self.replay.emitted_tokens.clear();
        self.replay.emitted_completes.clear();
        self.replay_graph.clear();

        self.replay_graph.orchestrator = SwarmOrchestratorState {
            name: "Replay Timelapse".to_string(),
            goal: Some(format!(
                "{} spans across {} compressed timeline",
                self.replay.schedule.items.len(),
                REPLAY_WINDOW_LABELS[self.replay.window_idx]
            )),
            status: if self.replay.playing {
                "active".to_string()
            } else {
                "paused".to_string()
            },
            active_task: None,
            detail: None,
            session_id: Some("sqlite-replay".to_string()),
            updated_at_ms: self.replay.schedule.wall_ms_at(clamped).unwrap_or(0),
            ..Default::default()
        };

        // Process recent & active events in strict chronological order (Complete before Dispatch
        // on equal timestamps) so sequential calls NEVER overlap into fake Ring-2 petals.
        let items = self.replay.schedule.items.clone();
        let mut events: Vec<(f32, u8, usize)> = Vec::new();
        for (idx, item) in items.iter().enumerate() {
            if item.comp_start_s > clamped {
                continue;
            }
            let completed_ago = clamped - item.comp_end_s;
            if completed_ago > 18.0 {
                self.replay
                    .emitted_dispatches
                    .insert(item.span.span_id.clone());
                self.replay
                    .emitted_tokens
                    .insert(item.span.span_id.clone());
                self.replay
                    .emitted_completes
                    .insert(item.span.span_id.clone());
                continue;
            }
            events.push((item.comp_start_s, 1, idx));
            if item.comp_token_s <= clamped {
                events.push((item.comp_token_s, 2, idx));
            }
            if item.comp_end_s <= clamped {
                events.push((item.comp_end_s, 0, idx));
            }
        }
        events.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)).then_with(|| a.2.cmp(&b.2)));

        for (_, kind, idx) in events {
            let item = &items[idx];
            let sid = &item.span.span_id;
            match kind {
                0 => {
                    self.replay.emitted_completes.insert(sid.clone());
                    self.replay_graph
                        .ingest_event(&span_to_complete_event(&item.span), snapshot);
                }
                1 => {
                    self.replay.emitted_dispatches.insert(sid.clone());
                    self.replay_graph
                        .ingest_event(&span_to_dispatch_event(&item.span), snapshot);
                }
                _ => {
                    self.replay.emitted_tokens.insert(sid.clone());
                    self.replay_graph
                        .ingest_event(&span_to_token_event(&item.span), snapshot);
                }
            }
        }

        // Prune stale historical petals that already completed well before the seek head
        // (keep active petals, petals completed within 2.5s, and recent error petals within 5.0s).
        let stale_petals: Vec<String> = items
            .iter()
            .filter(|it| {
                let ago = clamped - it.comp_end_s;
                let max_trail = if !it.span.status_ok { 5.0 } else { 2.5 };
                ago > max_trail && self.replay_graph.petals.contains_key(&it.span.span_id)
            })
            .map(|it| it.span.span_id.clone())
            .collect();
        for sid in stale_petals {
            self.replay_graph.petals.remove(&sid);
            self.replay_graph.wire_anims.remove(&sid);
        }

        for item in &items {
            if item.comp_start_s > clamped {
                continue;
            }
            if let Some(w) = self.replay_graph.wire_anims.get_mut(&item.span.span_id) {
                if item.comp_end_s <= clamped {
                    w.travel_t = 1.0;
                    w.impact_triggered = true;
                    w.prompt_packet = None;
                } else {
                    let flight = clamped - item.comp_start_s;
                    w.travel_t = (flight / 0.35).clamp(0.35, 1.0);
                    w.impact_triggered = w.travel_t >= 0.95;
                    if flight < 0.95 {
                        w.prompt_packet = Some(PromptPacket {
                            t: (flight / 0.95).clamp(0.12, 0.88),
                            speed: 0.95,
                            snippet: truncate_chars(
                                &collapse_whitespace(&item.span.input_preview),
                                20,
                            ),
                        });
                    } else {
                        w.prompt_packet = None;
                    }
                }
            }
        }

        for pod in self.replay_graph.pods.values_mut() {
            pod.spawn_t = 1.0;
        }
        for petal in self.replay_graph.petals.values_mut() {
            petal.spawn_t = 1.0;
        }
        for sp in self.replay_graph.sparks.values_mut() {
            sp.spawn_t = 1.0;
        }
        self.replay_graph.solve_layout_immediate(None);
        self.replay_graph.seed_initial_particles_for_all_wires();
    }

    fn advance_replay(&mut self, dt: f32, snapshot: Option<&DashboardSnapshot>) -> bool {
        if self.mode != SwarmMode::Replay
            || !self.replay.playing
            || self.replay.scrub_dragging
            || self.replay.schedule.items.is_empty()
        {
            return false;
        }
        let speed_rate = REPLAY_SPEEDS[self.replay.speed_idx];
        self.replay.playhead_s += dt * speed_rate;
        let total = self.replay.schedule.total_compressed_s;
        if self.replay.playhead_s >= total {
            self.replay.playhead_s = total;
            self.replay.playing = false;
        }

        let head = self.replay.playhead_s;
        let items = self.replay.schedule.items.clone();
        // Sort all due events chronologically (Complete=0 before Dispatch=1 before Token=2)
        // so high-speed frame steps faithfully preserve true wall-clock concurrency.
        let mut due: Vec<(f32, u8, usize)> = Vec::new();
        for (idx, item) in items.iter().enumerate() {
            let sid = &item.span.span_id;
            if item.comp_start_s <= head && !self.replay.emitted_dispatches.contains(sid) {
                due.push((item.comp_start_s, 1, idx));
            }
            if item.comp_token_s <= head && !self.replay.emitted_tokens.contains(sid) {
                due.push((item.comp_token_s, 2, idx));
            }
            if item.comp_end_s <= head && !self.replay.emitted_completes.contains(sid) {
                due.push((item.comp_end_s, 0, idx));
            }
        }
        due.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)).then_with(|| a.2.cmp(&b.2)));

        for (_, kind, idx) in due {
            let item = &items[idx];
            let sid = &item.span.span_id;
            match kind {
                0 => {
                    self.replay.emitted_completes.insert(sid.clone());
                    self.replay_graph
                        .ingest_event(&span_to_complete_event(&item.span), snapshot);
                }
                1 => {
                    self.replay.emitted_dispatches.insert(sid.clone());
                    self.replay_graph
                        .ingest_event(&span_to_dispatch_event(&item.span), snapshot);
                }
                _ => {
                    self.replay.emitted_tokens.insert(sid.clone());
                    self.replay_graph
                        .ingest_event(&span_to_token_event(&item.span), snapshot);
                }
            }
        }
        self.replay_graph.orchestrator.updated_at_ms =
            self.replay.schedule.wall_ms_at(head).unwrap_or(0);
        true
    }

    // -----------------------------------------------------------------------
    // Synthetic Demo Burst Simulation (~10s multi-node live token stream)
    // -----------------------------------------------------------------------

    fn tick_demo_sim(&mut self, dt: f32) {
        if self.mode != SwarmMode::Live || !self.demo_sim.active {
            return;
        }
        self.demo_sim.elapsed += dt;
        self.demo_sim.step_accum += dt;

        const STEP_INTERVAL: f32 = 0.28;
        if self.demo_sim.step_accum < STEP_INTERVAL {
            return;
        }
        self.demo_sim.step_accum -= STEP_INTERVAL;
        self.demo_sim.token_cursor += 1;
        let step = self.demo_sim.token_cursor;
        let ts = chrono::Utc::now().timestamp_millis();

        const LOCAL_CODE_CHUNKS: &[&str] = &[
            "\n    let min_x = (a.size.x + b.size.x) * 0.5 + pad;",
            "\n    let min_y = (a.size.y + b.size.y) * 0.5 + pad;",
            "\n    let ox = min_x - dx.abs(); let oy = min_y - dy.abs();",
            "\n    if ox > 0.0 && oy > 0.0 { separate_axis(a, b, ox, oy); }",
            "\n    // Verified: zero overlaps across pods, petals & sparks",
        ];
        const VERIFIER_THINK_CHUNKS: &[&str] = &[
            "\nAsserting pairwise clearance >= 28.0pt across 10 nodes...",
            "\nCore clearance check: min dist = 36.4pt >= 32.0pt OK.",
            "\nChecking hover-pin freeze during cooldown fade...",
            "\nAll invariants passed deterministically.",
        ];
        const NYX_THINK_CHUNKS: &[&str] = &[
            "\nEvaluating Bezier tangent stiffness: k = (dist * 0.36).clamp(38, 140).",
            "\nEntry port glow feeds Glass::glow(port_px, 0.85) for real rim caustic.",
            "\nSubagent petal fan angle 0.56 rad prevents arc crossover.",
            "\nSwitching from reasoning to final architecture spec...",
        ];
        const NYX_OUT_CHUNKS: &[&str] = &[
            "Refracting Glass Pipeline Ready:\n",
            "- Pass 1: OLED #000000 dot-grid + radial Core aura\n",
            "- Pass 2: Braided Bezier conduits & kinetic comets\n",
            "- Pass 3: Liquid Glass nodes with brand medallions\n",
        ];
        const KIMI_OUT_CHUNKS: &[&str] = &[
            "Fleet Latency Summary:\n",
            "- [LOCAL] Coder-32B: 4 threads · 391 tok/s combined\n",
            "- [NYX] Reasoner-70B: deep reasoning 61 tok/s\n",
            "- [KIMI] kimi-k2.5: cloud BYOK stream nominal\n",
        ];

        if self.demo_sim.elapsed < 7.8 {
            let chunk = LOCAL_CODE_CHUNKS[step % LOCAL_CODE_CHUNKS.len()];
            let req = self.demo_sim.pod1_req.clone();
            self.live_graph.ingest_event(
                &SwarmEvent::Token {
                    ts_ms: ts,
                    request_id: req,
                    correlation_id: None,
                    node: "local".to_string(),
                    model: "Coder-32B-Instruct".to_string(),
                    token_kind: SwarmTokenKind::Output,
                    text: chunk.to_string(),
                    decode_tps: 122.0 + ((step % 5) as f64) * 3.1,
                },
                None,
            );
        } else if self
            .live_graph
            .runs
            .get(&self.demo_sim.pod1_req)
            .is_some_and(|r| !r.phase.is_terminal())
        {
            let req = self.demo_sim.pod1_req.clone();
            self.live_graph.ingest_event(
                &SwarmEvent::Complete {
                    ts_ms: ts,
                    request_id: req,
                    correlation_id: None,
                    node: "local".to_string(),
                    model: "Coder-32B-Instruct".to_string(),
                    ok: true,
                    status_code: 200,
                    latency_ms: 7820.0,
                    ttft_ms: Some(42.0),
                    decode_tps: 128.4,
                    prompt_tokens: 684,
                    completion_tokens: 412,
                    reasoning_tokens: 128,
                    error: None,
                    trace_id: None,
                },
                None,
            );
        }

        if self.demo_sim.elapsed < 3.6 {
            let chunk = VERIFIER_THINK_CHUNKS[step % VERIFIER_THINK_CHUNKS.len()];
            let req = self.demo_sim.petal1a_req.clone();
            self.live_graph.ingest_event(
                &SwarmEvent::Token {
                    ts_ms: ts,
                    request_id: req,
                    correlation_id: None,
                    node: "local".to_string(),
                    model: "Coder-32B-Instruct".to_string(),
                    token_kind: SwarmTokenKind::Thinking,
                    text: chunk.to_string(),
                    decode_tps: 76.0 + (step % 4) as f64 * 2.0,
                },
                None,
            );
        } else if self.demo_sim.elapsed < 5.8 {
            let req = self.demo_sim.petal1a_req.clone();
            self.live_graph.ingest_event(
                &SwarmEvent::Token {
                    ts_ms: ts,
                    request_id: req,
                    correlation_id: None,
                    node: "local".to_string(),
                    model: "Coder-32B-Instruct".to_string(),
                    token_kind: SwarmTokenKind::Output,
                    text: format!("\ntest swarm_case_{step} ... ok"),
                    decode_tps: 108.5,
                },
                None,
            );
        } else if self
            .live_graph
            .runs
            .get(&self.demo_sim.petal1a_req)
            .is_some_and(|r| !r.phase.is_terminal())
        {
            let req = self.demo_sim.petal1a_req.clone();
            self.live_graph.ingest_event(
                &SwarmEvent::Complete {
                    ts_ms: ts,
                    request_id: req,
                    correlation_id: None,
                    node: "local".to_string(),
                    model: "Coder-32B-Instruct".to_string(),
                    ok: true,
                    status_code: 200,
                    latency_ms: 5810.0,
                    ttft_ms: Some(64.0),
                    decode_tps: 104.2,
                    prompt_tokens: 248,
                    completion_tokens: 186,
                    reasoning_tokens: 92,
                    error: None,
                    trace_id: None,
                },
                None,
            );
        }

        if self.demo_sim.elapsed >= 4.6
            && self
                .live_graph
                .runs
                .get(&self.demo_sim.petal1b_req)
                .is_some_and(|r| !r.phase.is_terminal())
        {
            let req = self.demo_sim.petal1b_req.clone();
            self.live_graph.ingest_event(
                &SwarmEvent::Complete {
                    ts_ms: ts,
                    request_id: req,
                    correlation_id: None,
                    node: "local".to_string(),
                    model: "Coder-32B-Instruct".to_string(),
                    ok: true,
                    status_code: 200,
                    latency_ms: 4610.0,
                    ttft_ms: Some(58.0),
                    decode_tps: 98.1,
                    prompt_tokens: 196,
                    completion_tokens: 118,
                    reasoning_tokens: 0,
                    error: None,
                    trace_id: None,
                },
                None,
            );
        }

        if self.demo_sim.elapsed < 6.9 {
            let req = self.demo_sim.petal1c_req.clone();
            let kind = if self.demo_sim.elapsed < 3.4 {
                SwarmTokenKind::ToolCall
            } else {
                SwarmTokenKind::Output
            };
            let txt = if kind == SwarmTokenKind::ToolCall {
                format!("\nsample_gpu_pass({step}) => p99=2.1ms")
            } else {
                format!(
                    "\nThread #4 throughput: {:.1} tok/s",
                    92.0 + (step % 4) as f64 * 2.6
                )
            };
            self.live_graph.ingest_event(
                &SwarmEvent::Token {
                    ts_ms: ts,
                    request_id: req,
                    correlation_id: None,
                    node: "local".to_string(),
                    model: "Coder-32B-Instruct".to_string(),
                    token_kind: kind,
                    text: txt,
                    decode_tps: 92.0 + (step % 4) as f64 * 2.6,
                },
                None,
            );
        } else if self
            .live_graph
            .runs
            .get(&self.demo_sim.petal1c_req)
            .is_some_and(|r| !r.phase.is_terminal())
        {
            let req = self.demo_sim.petal1c_req.clone();
            self.live_graph.ingest_event(
                &SwarmEvent::Complete {
                    ts_ms: ts,
                    request_id: req,
                    correlation_id: None,
                    node: "local".to_string(),
                    model: "Coder-32B-Instruct".to_string(),
                    ok: true,
                    status_code: 200,
                    latency_ms: 6910.0,
                    ttft_ms: Some(52.0),
                    decode_tps: 96.4,
                    prompt_tokens: 224,
                    completion_tokens: 172,
                    reasoning_tokens: 0,
                    error: None,
                    trace_id: None,
                },
                None,
            );
        }

        if self.demo_sim.elapsed < 4.5 {
            let chunk = NYX_THINK_CHUNKS[step % NYX_THINK_CHUNKS.len()];
            let req = self.demo_sim.pod2_req.clone();
            self.live_graph.ingest_event(
                &SwarmEvent::Token {
                    ts_ms: ts,
                    request_id: req,
                    correlation_id: None,
                    node: "NYX".to_string(),
                    model: "Reasoner-70B-MoE".to_string(),
                    token_kind: SwarmTokenKind::Thinking,
                    text: chunk.to_string(),
                    decode_tps: 58.0 + (step % 4) as f64 * 1.8,
                },
                None,
            );
        } else if self.demo_sim.elapsed < 9.2 {
            let chunk = NYX_OUT_CHUNKS[step % NYX_OUT_CHUNKS.len()];
            let req = self.demo_sim.pod2_req.clone();
            self.live_graph.ingest_event(
                &SwarmEvent::Token {
                    ts_ms: ts,
                    request_id: req,
                    correlation_id: None,
                    node: "NYX".to_string(),
                    model: "Reasoner-70B-MoE".to_string(),
                    token_kind: SwarmTokenKind::Output,
                    text: chunk.to_string(),
                    decode_tps: 64.5,
                },
                None,
            );
        } else if self
            .live_graph
            .runs
            .get(&self.demo_sim.pod2_req)
            .is_some_and(|r| !r.phase.is_terminal())
        {
            let req = self.demo_sim.pod2_req.clone();
            self.live_graph.ingest_event(
                &SwarmEvent::Complete {
                    ts_ms: ts,
                    request_id: req,
                    correlation_id: None,
                    node: "NYX".to_string(),
                    model: "Reasoner-70B-MoE".to_string(),
                    ok: true,
                    status_code: 200,
                    latency_ms: 9210.0,
                    ttft_ms: Some(112.0),
                    decode_tps: 62.3,
                    prompt_tokens: 940,
                    completion_tokens: 340,
                    reasoning_tokens: 260,
                    error: None,
                    trace_id: None,
                },
                None,
            );
        }

        if self.demo_sim.elapsed >= 6.5
            && self
                .live_graph
                .runs
                .get(&self.demo_sim.petal2a_req)
                .is_some_and(|r| !r.phase.is_terminal())
        {
            let req = self.demo_sim.petal2a_req.clone();
            self.live_graph.ingest_event(
                &SwarmEvent::Complete {
                    ts_ms: ts,
                    request_id: req,
                    correlation_id: None,
                    node: "NYX".to_string(),
                    model: "Reasoner-70B-MoE".to_string(),
                    ok: true,
                    status_code: 200,
                    latency_ms: 6520.0,
                    ttft_ms: Some(88.0),
                    decode_tps: 46.8,
                    prompt_tokens: 310,
                    completion_tokens: 144,
                    reasoning_tokens: 36,
                    error: None,
                    trace_id: None,
                },
                None,
            );
        }

        if self.demo_sim.elapsed >= 2.2 && self.demo_sim.elapsed < 8.4 {
            let chunk = KIMI_OUT_CHUNKS[step % KIMI_OUT_CHUNKS.len()];
            let req = self.demo_sim.pod3_req.clone();
            self.live_graph.ingest_event(
                &SwarmEvent::Token {
                    ts_ms: ts,
                    request_id: req,
                    correlation_id: None,
                    node: "kimi".to_string(),
                    model: "kimi-k2.5".to_string(),
                    token_kind: SwarmTokenKind::Output,
                    text: chunk.to_string(),
                    decode_tps: 168.0 + (step % 3) as f64 * 6.5,
                },
                None,
            );
        } else if self.demo_sim.elapsed >= 8.4
            && self
                .live_graph
                .runs
                .get(&self.demo_sim.pod3_req)
                .is_some_and(|r| !r.phase.is_terminal())
        {
            let req = self.demo_sim.pod3_req.clone();
            self.live_graph.ingest_event(
                &SwarmEvent::Complete {
                    ts_ms: ts,
                    request_id: req,
                    correlation_id: None,
                    node: "kimi".to_string(),
                    model: "kimi-k2.5".to_string(),
                    ok: true,
                    status_code: 200,
                    latency_ms: 8410.0,
                    ttft_ms: Some(184.0),
                    decode_tps: 174.5,
                    prompt_tokens: 418,
                    completion_tokens: 288,
                    reasoning_tokens: 0,
                    error: None,
                    trace_id: None,
                },
                None,
            );
        }

        if !self.demo_sim.spawned_followup && self.demo_sim.elapsed >= 1.4 {
            self.demo_sim.spawned_followup = true;
            let bid = self.demo_sim.burst_id;
            let req = format!("demo-{bid}-r2-sub-spec");
            let parent = self.demo_sim.pod2_req.clone();
            self.live_graph.ingest_event(
                &SwarmEvent::Dispatch {
                    ts_ms: ts,
                    request_id: req,
                    correlation_id: None,
                    parent_request_id: Some(parent),
                    orchestrator: "Antigravity".to_string(),
                    agent_name: Some("spec-check".to_string()),
                    node: "NYX".to_string(),
                    backend: BackendKind::Strata,
                    model: "Reasoner-70B-MoE".to_string(),
                    asked_model: "NYX/Reasoner-70B-MoE".to_string(),
                    task_type: Some("verify".to_string()),
                    route_reason: Some("Live dynamic child route deployment".to_string()),
                    attempt: Some(1),
                    prompt_preview: "Cross-check token ratio rings against live telemetry".to_string(),
                    system_preview: None,
                    stream: true,
                    trace_id: Some(format!("demo-trace-{bid}-2b")),
                    span_id: None,
                },
                None,
            );
        }

        if self.demo_sim.elapsed >= 10.0 {
            self.demo_sim.active = false;
            self.live_graph.orchestrator.status = "idle".to_string();
        }
    }

    fn tick(&mut self, dt: f32, snapshot: Option<&DashboardSnapshot>) -> bool {
        self.anim_time += dt;
        self.tick_demo_sim(dt);
        let replay_advanced = self.advance_replay(dt, snapshot);

        let pinned_key = self.dragged_entity_key();
        let hovered = self.hovered.clone();
        let anim_time = self.anim_time;
        let mut sel = self.selection.clone();
        let mut focused_core = self.focused_core_key.clone();

        let replay_exit_scale = if !self.replay.playing {
            0.0
        } else {
            let speed = REPLAY_SPEEDS[self.replay.speed_idx];
            (speed / 10.0).powf(0.45).clamp(1.0, 3.2)
        };

        let graph_moving = match self.mode {
            SwarmMode::Live => self.live_graph.tick(
                dt,
                anim_time,
                1.0,
                pinned_key.as_deref(),
                &hovered,
                &mut sel,
                &mut focused_core,
            ),
            SwarmMode::Replay => self.replay_graph.tick(
                dt,
                anim_time,
                replay_exit_scale,
                pinned_key.as_deref(),
                &hovered,
                &mut sel,
                &mut focused_core,
            ),
        };
        self.selection = sel;
        self.focused_core_key = focused_core;

        let mut needs_fast_repaint = graph_moving || replay_advanced || self.demo_sim.active;

        // Smooth camera pan momentum, spring zoom & inspector slide-in
        let is_panning = self.drag.as_ref().is_some_and(|d| {
            d.moved
                && matches!(
                    d.target,
                    HitTarget::Background | HitTarget::Wire(_) | HitTarget::Spark(_)
                )
        });
        if !is_panning && self.camera.pan_vel.length() > 1.5 {
            self.camera.target_pan += self.camera.pan_vel * dt;
            self.camera.pan_vel = self.camera.pan_vel * (-dt * 7.5).exp();
            needs_fast_repaint = true;
        } else if !is_panning {
            self.camera.pan_vel = Vec2::ZERO;
        }

        let cam_k = 1.0 - (-dt * 11.0).exp();
        let pan_diff = self.camera.target_pan - self.camera.pan;
        if pan_diff.length() > 0.2 {
            self.camera.pan += pan_diff * cam_k;
            needs_fast_repaint = true;
        } else {
            self.camera.pan = self.camera.target_pan;
        }

        let zoom_diff = self.camera.target_zoom - self.camera.zoom;
        if zoom_diff.abs() > 0.0015 {
            self.camera.zoom += zoom_diff * cam_k;
            needs_fast_repaint = true;
        } else {
            self.camera.zoom = self.camera.target_zoom;
        }

        let insp_target = if self.selection.is_some() { 1.0 } else { 0.0 };
        let insp_k = 1.0 - (-dt * 12.5).exp();
        if (insp_target - self.camera.inspector_open_t).abs() > 0.002 {
            self.camera.inspector_open_t += (insp_target - self.camera.inspector_open_t) * insp_k;
            needs_fast_repaint = true;
        } else {
            self.camera.inspector_open_t = insp_target;
            if self.selection.is_none() {
                self.last_drawn_selection = None;
            }
        }

        if self.selection.is_some() {
            self.last_drawn_selection = self.selection.clone();
        }

        needs_fast_repaint
    }

    fn auto_arrange(&mut self) {
        let g = self.active_graph_mut();
        g.core_user_offsets.clear();
        for pod in g.pods.values_mut() {
            pod.user_offset = Vec2::ZERO;
        }
        for petal in g.petals.values_mut() {
            petal.user_offset = Vec2::ZERO;
        }
        g.compute_desired_targets();
        g.resolve_layout_overlaps(true, None);
    }

    /// Seeds a 2-Project Same-Harness Multi-Core + Shared Endpoint Pod + Chained Sub-Orchestrator demo:
    /// - Core 1: `Antigravity · Local-AI-Dash` (`2 chats` badge) -> shared `[LOCAL] Qwen3-Coder-32B` & `[NOUS] Hermes-4-70B`
    /// - Core 2: `Antigravity · FuzzerLLM` -> shared `[LOCAL] Qwen3-Coder-32B` (dual color-coded wires!), `[COLAB] Ornith-1.5-122B`, & `[KIMI] kimi-k2.5` -> chained `[GEMINI] gemini-2.5-pro`
    /// - Both Cores strike fresh flint-and-steel command sparks tethered to their exact owning Core rims!
    pub fn seed_multicore_demo(&mut self) {
        self.mode = SwarmMode::Live;
        self.clear_active_topology();
        let ts = chrono::Utc::now().timestamp_millis();

        // Core 1: Antigravity · Local-AI-Dash (2 concurrent chat tabs merged into 1 Project Core!)
        self.live_graph.ingest_event(
            &SwarmEvent::OrchestratorPulse {
                ts_ms: ts,
                orchestrator: "Antigravity · Local-AI-Dash".to_string(),
                goal: Some("Multi-project Swarm UI, full-color logos & flint sparks".to_string()),
                status: "active".to_string(),
                active_task: Some("edit_file swarm.rs".to_string()),
                detail: Some("Upgrading multi-project Cores and flint-and-steel command sparks".to_string()),
                session_id: Some("agy-dash-chat-1".to_string()),
            },
            None,
        );
        self.live_graph.ingest_event(
            &SwarmEvent::OrchestratorPulse {
                ts_ms: ts + 5,
                orchestrator: "Antigravity · Local-AI-Dash".to_string(),
                goal: Some("Multi-project Swarm UI, full-color logos & flint sparks".to_string()),
                status: "active".to_string(),
                active_task: Some("edit_file swarm.rs".to_string()),
                detail: Some("Second chat tab verifying headless screenshots".to_string()),
                session_id: Some("agy-dash-chat-2".to_string()),
            },
            None,
        );
        self.live_graph.ingest_event(
            &SwarmEvent::Dispatch {
                ts_ms: ts + 10,
                request_id: "mc-agy-local".to_string(),
                correlation_id: Some("mc-agy-local".to_string()),
                parent_request_id: None,
                orchestrator: "Antigravity · Local-AI-Dash".to_string(),
                agent_name: Some("rust-worker".to_string()),
                node: "local".to_string(),
                backend: BackendKind::LlamaServer,
                model: "Qwen3-Coder-32B".to_string(),
                asked_model: "local/Qwen3-Coder-32B".to_string(),
                task_type: Some("code".to_string()),
                route_reason: Some("Warm local llama.cpp slot shared across projects".to_string()),
                attempt: Some(1),
                prompt_preview: "Implement zero-copy SSE stream parser for OpenAI & Anthropic chunks.".to_string(),
                system_preview: None,
                stream: true,
                trace_id: Some("mc-trace-1".to_string()),
                span_id: None,
            },
            None,
        );
        self.live_graph.ingest_event(
            &SwarmEvent::Token {
                ts_ms: ts + 80,
                request_id: "mc-agy-local".to_string(),
                correlation_id: None,
                node: "local".to_string(),
                model: "Qwen3-Coder-32B".to_string(),
                token_kind: SwarmTokenKind::Output,
                text: "pub fn parse_sse_frame(buf: &[u8]) -> Option<Frame> { ... }".to_string(),
                decode_tps: 112.4,
            },
            None,
        );
        self.live_graph.ingest_event(
            &SwarmEvent::Dispatch {
                ts_ms: ts + 20,
                request_id: "mc-agy-nous".to_string(),
                correlation_id: Some("mc-agy-nous".to_string()),
                parent_request_id: None,
                orchestrator: "Antigravity · Local-AI-Dash".to_string(),
                agent_name: Some("nous-architect".to_string()),
                node: "nous".to_string(),
                backend: BackendKind::Remote,
                model: "Hermes-4-70B".to_string(),
                asked_model: "nous/Hermes-4-70B".to_string(),
                task_type: Some("plan".to_string()),
                route_reason: Some("BYOK Nous Research reasoning endpoint".to_string()),
                attempt: Some(1),
                prompt_preview: "Audit loopback + Origin CSRF security invariants across local admin APIs.".to_string(),
                system_preview: None,
                stream: true,
                trace_id: Some("mc-trace-2".to_string()),
                span_id: None,
            },
            None,
        );
        self.live_graph.ingest_event(
            &SwarmEvent::Token {
                ts_ms: ts + 95,
                request_id: "mc-agy-nous".to_string(),
                correlation_id: None,
                node: "nous".to_string(),
                model: "Hermes-4-70B".to_string(),
                token_kind: SwarmTokenKind::Thinking,
                text: "Checking peer IP loopback guard + strict Origin allowlist on /api/v1/secrets.".to_string(),
                decode_tps: 74.2,
            },
            None,
        );

        // Core 2: Antigravity · FuzzerLLM (hits the SAME local GPU + Colab + Kimi -> Gemini!)
        self.live_graph.ingest_event(
            &SwarmEvent::OrchestratorPulse {
                ts_ms: ts + 30,
                orchestrator: "Antigravity · FuzzerLLM".to_string(),
                goal: Some("Fuzz harness synthesis across shared local GPU, Colab & Kimi".to_string()),
                status: "active".to_string(),
                active_task: Some("pytest harnesses".to_string()),
                detail: Some("Running Atheris grammar validation suite".to_string()),
                session_id: Some("agy-fuzz-chat-1".to_string()),
            },
            None,
        );
        // Contention on the SAME local GPU pod -> dual color-coded wires converge into ONE shared pod!
        self.live_graph.ingest_event(
            &SwarmEvent::Dispatch {
                ts_ms: ts + 35,
                request_id: "mc-fuzz-local-shared".to_string(),
                correlation_id: Some("mc-fuzz-local-shared".to_string()),
                parent_request_id: None,
                orchestrator: "Antigravity · FuzzerLLM".to_string(),
                agent_name: Some("fuzz-mutator".to_string()),
                node: "local".to_string(),
                backend: BackendKind::LlamaServer,
                model: "Qwen3-Coder-32B".to_string(),
                asked_model: "local/Qwen3-Coder-32B".to_string(),
                task_type: Some("fuzz".to_string()),
                route_reason: Some("Shared local GPU concurrent KV slot".to_string()),
                attempt: Some(1),
                prompt_preview: "Mutate AST harness grammar to maximize branch coverage.".to_string(),
                system_preview: None,
                stream: true,
                trace_id: Some("mc-trace-shared".to_string()),
                span_id: None,
            },
            None,
        );
        self.live_graph.ingest_event(
            &SwarmEvent::Token {
                ts_ms: ts + 98,
                request_id: "mc-fuzz-local-shared".to_string(),
                correlation_id: None,
                node: "local".to_string(),
                model: "Qwen3-Coder-32B".to_string(),
                token_kind: SwarmTokenKind::Output,
                text: "def mutate_fdp(data): return fdp.ConsumeBytes(64)".to_string(),
                decode_tps: 94.6,
            },
            None,
        );
        self.live_graph.ingest_event(
            &SwarmEvent::Dispatch {
                ts_ms: ts + 38,
                request_id: "mc-fuzz-colab".to_string(),
                correlation_id: Some("mc-fuzz-colab".to_string()),
                parent_request_id: None,
                orchestrator: "Antigravity · FuzzerLLM".to_string(),
                agent_name: Some("colab-triage".to_string()),
                node: "colab".to_string(),
                backend: BackendKind::Remote,
                model: "Ornith-1.5-122B".to_string(),
                asked_model: "colab/Ornith-1.5-122B".to_string(),
                task_type: Some("triage".to_string()),
                route_reason: Some("Ephemeral Google Colab Ultra GPU via :8000".to_string()),
                attempt: Some(1),
                prompt_preview: "Cluster sanitizer stack traces and rank exploitable root causes.".to_string(),
                system_preview: None,
                stream: true,
                trace_id: Some("mc-trace-colab".to_string()),
                span_id: None,
            },
            None,
        );
        self.live_graph.ingest_event(
            &SwarmEvent::Token {
                ts_ms: ts + 104,
                request_id: "mc-fuzz-colab".to_string(),
                correlation_id: None,
                node: "colab".to_string(),
                model: "Ornith-1.5-122B".to_string(),
                token_kind: SwarmTokenKind::Output,
                text: "Cluster #1: heap-buffer-overflow in decode_varint (high)".to_string(),
                decode_tps: 44.8,
            },
            None,
        );
        self.live_graph.ingest_event(
            &SwarmEvent::Dispatch {
                ts_ms: ts + 40,
                request_id: "mc-cc-kimi".to_string(),
                correlation_id: Some("mc-cc-kimi".to_string()),
                parent_request_id: None,
                orchestrator: "Antigravity · FuzzerLLM".to_string(),
                agent_name: Some("kimi-lead".to_string()),
                node: "kimi".to_string(),
                backend: BackendKind::Remote,
                model: "kimi-k2.5".to_string(),
                asked_model: "kimi/kimi-k2.5".to_string(),
                task_type: Some("orchestrate".to_string()),
                route_reason: Some("Long-context sub-orchestrator delegated by FuzzerLLM".to_string()),
                attempt: Some(1),
                prompt_preview: "Synthesize workspace test coverage and dispatch Gemini to verify docs.".to_string(),
                system_preview: None,
                stream: true,
                trace_id: Some("mc-trace-3".to_string()),
                span_id: None,
            },
            None,
        );
        self.live_graph.ingest_event(
            &SwarmEvent::Token {
                ts_ms: ts + 110,
                request_id: "mc-cc-kimi".to_string(),
                correlation_id: None,
                node: "kimi".to_string(),
                model: "kimi-k2.5".to_string(),
                token_kind: SwarmTokenKind::Output,
                text: "Dispatching child verification pass to Gemini 2.5 Pro...".to_string(),
                decode_tps: 88.6,
            },
            None,
        );
        self.live_graph.ingest_event(
            &SwarmEvent::Dispatch {
                ts_ms: ts + 130,
                request_id: "mc-kimi-gemini-child".to_string(),
                correlation_id: Some("mc-kimi-gemini-child".to_string()),
                parent_request_id: Some("mc-cc-kimi".to_string()),
                orchestrator: "Antigravity · FuzzerLLM".to_string(),
                agent_name: Some("gemini-check".to_string()),
                node: "gemini".to_string(),
                backend: BackendKind::Remote,
                model: "gemini-2.5-pro".to_string(),
                asked_model: "gemini/gemini-2.5-pro".to_string(),
                task_type: Some("verify".to_string()),
                route_reason: Some("Child subagent spawned by Kimi sub-orchestrator".to_string()),
                attempt: Some(1),
                prompt_preview: "Verify README install commands and MCP endpoint JSON schemas.".to_string(),
                system_preview: None,
                stream: true,
                trace_id: Some("mc-trace-3".to_string()),
                span_id: None,
            },
            None,
        );
        self.live_graph.ingest_event(
            &SwarmEvent::Token {
                ts_ms: ts + 190,
                request_id: "mc-kimi-gemini-child".to_string(),
                correlation_id: None,
                node: "gemini".to_string(),
                model: "gemini-2.5-pro".to_string(),
                token_kind: SwarmTokenKind::Output,
                text: "All 4 MCP tool schemas and install URLs verified.".to_string(),
                decode_tps: 104.2,
            },
            None,
        );

        self.live_graph.solve_layout_immediate(None);
        for pod in self.live_graph.pods.values_mut() {
            pod.spawn_t = 1.0;
            pod.fade_t = 1.0;
        }
        for petal in self.live_graph.petals.values_mut() {
            petal.spawn_t = 1.0;
            petal.fade_t = 1.0;
        }
        for sp in self.live_graph.sparks.values_mut() {
            sp.spawn_t = 1.0;
            sp.fade_t = 1.0;
        }
        for wire in self.live_graph.wire_anims.values_mut() {
            wire.travel_t = 1.0;
            wire.impact_triggered = true;
            wire.prompt_packet = None;
        }
        // Re-strike flint bursts from final solved Core positions so spark streaks shoot directly off each Core rim!
        self.live_graph.flint_particles.clear();
        self.live_graph.flint_flashes.clear();
        let spark_bursts: Vec<(SparkAnchor, Vec2, SparkKind, u64)> = self
            .live_graph
            .sparks
            .values()
            .map(|s| (s.anchor.clone(), s.pos, s.kind, s.order_idx))
            .collect();
        for (anchor, tpos, kind, seed) in spark_bursts {
            self.live_graph.emit_flint_burst(&anchor, tpos, kind, seed);
        }
        self.live_graph.seed_initial_particles_for_all_wires();
        self.pending_fit_all = true;
    }

    fn fit_all(&mut self, viewport_size: Vec2) {
        let g = self.active_graph();
        let cores = g.active_cores();
        let focused = self.focused_core_key.as_deref();
        let first_core = focused
            .and_then(|fk| cores.iter().find(|(k, _, _)| k == fk).map(|(_, p, _)| *p))
            .or_else(|| cores.first().map(|(_, p, _)| *p))
            .unwrap_or(Vec2::ZERO);
        let mut bounds = Rect::from_center_size(first_core, CORE_SIZE);
        for (ck, core_pos, _) in &cores {
            if focused.is_none_or(|fk| fk == ck) {
                bounds = bounds.union(Rect::from_center_size(*core_pos, CORE_SIZE));
            }
        }
        for pod in g.pods.values() {
            let matches_focus = focused.is_none_or(|fk| {
                g.pod_owning_cores(pod, &cores).iter().any(|(ck, _)| ck == fk)
            });
            if matches_focus {
                bounds = bounds.union(Rect::from_center_size(pod.target_pos, POD_SIZE));
            }
        }
        for petal in g.petals.values() {
            let matches_focus = focused.is_none_or(|fk| {
                g.runs
                    .get(&petal.request_id)
                    .is_some_and(|r| SwarmGraph::normalize_orch_key(&r.orchestrator) == fk)
            });
            if matches_focus {
                bounds = bounds.union(Rect::from_center_size(petal.target_pos, PETAL_SIZE));
            }
        }
        for sp in g.sparks.values() {
            let matches_focus = focused.is_none_or(|fk| match &sp.anchor {
                SparkAnchor::Core(ck) => ck == fk,
                SparkAnchor::Pod(ep) => g
                    .pods
                    .get(ep)
                    .is_some_and(|p| g.pod_owning_cores(p, &cores).iter().any(|(ck, _)| ck == fk)),
                SparkAnchor::Petal(rid) => g
                    .runs
                    .get(rid)
                    .is_some_and(|r| SwarmGraph::normalize_orch_key(&r.orchestrator) == fk),
            });
            if matches_focus {
                bounds = bounds.union(Rect::from_center_size(sp.target_pos, SPARK_SIZE));
            }
        }
        let pad = 96.0;
        let bw = (bounds.width() + pad * 2.0).max(260.0);
        let bh = (bounds.height() + pad * 2.0).max(260.0);
        let vw = viewport_size.x.max(320.0);
        let vh = viewport_size.y.max(240.0);
        let zoom = (vw / bw).min(vh / bh).clamp(MIN_ZOOM, 1.15);
        self.camera.target_pan = bounds.center();
        self.camera.target_zoom = zoom;
        self.camera.pan_vel = Vec2::ZERO;
    }

    fn focus_entity(&mut self, target: &SwarmSelection) {
        let g = self.active_graph();
        match target {
            SwarmSelection::Core(core_key) => {
                self.camera.target_pan = g.core_pos_for_key(core_key);
                self.camera.target_zoom = 1.18;
            }
            SwarmSelection::Pod(ep_id) => {
                if let Some(pod) = g.pods.get(ep_id) {
                    self.camera.target_pan = pod.pos;
                    self.camera.target_zoom = 1.24;
                }
            }
            SwarmSelection::Petal(req_id) => {
                if let Some(petal) = g.petals.get(req_id) {
                    self.camera.target_pan = petal.pos;
                    self.camera.target_zoom = 1.38;
                }
            }
            SwarmSelection::Wire(req_id) => {
                if let Some(mid) = g.wire_midpoint_world(req_id) {
                    self.camera.target_pan = mid;
                    self.camera.target_zoom = 1.22;
                }
            }
            SwarmSelection::Spark(sid) => {
                if let Some(sp) = g.sparks.get(sid) {
                    self.camera.target_pan = sp.pos;
                    self.camera.target_zoom = 1.35;
                }
            }
        }
        self.camera.pan_vel = Vec2::ZERO;
    }
}

// ---------------------------------------------------------------------------
// Public Entry Point
// ---------------------------------------------------------------------------

/// Renders the full-viewport 60fps Liquid Glass Swarm canvas (`Order::Content`)
/// with brand emblems, refracting braided conduits, context-anchored Tool/Verify sparks,
/// floating top HUD (`Live | Replay`), bottom Quick-Timelapse Scrubber in Replay mode,
/// and click-everywhere slide-out Liquid Glass Inspectors (`Order::Bar`).
#[allow(clippy::too_many_arguments)]
pub fn show_swarm_fullscreen(
    ctx: &mut Context,
    area: Rect,
    glass_mat: Material,
    accent: AccentPreset,
    brands: &BrandTextureAtlas,
    state: &mut SwarmCanvasState,
    live: &LiveDataState,
) -> SwarmAction {
    state.ingest_live(live);

    let now = Instant::now();
    let wall_dt = state
        .last_frame
        .map(|prev| now.saturating_duration_since(prev).as_secs_f32())
        .unwrap_or(0.0);
    state.last_frame = Some(now);
    let dt = wall_dt.max(ctx.dt).clamp(0.001, 0.05);

    let hud_h = 46.0;
    let inset_x = 14.0;
    let hud_rect = Rect::from_min_size(
        vec2(area.min.x + inset_x, area.min.y + 10.0),
        vec2((area.width() - inset_x * 2.0).max(260.0), hud_h),
    );

    let inspector_w = (area.width() * 0.34)
        .clamp(310.0, 392.0)
        .min((area.width() - 280.0).max(0.0));
    let can_show_inspector = inspector_w >= 260.0;

    let needs_fast_repaint = state.tick(dt, live.snapshot.as_ref());

    let inspector_slide = if can_show_inspector {
        state.camera.inspector_open_t
    } else {
        0.0
    };
    let usable_w = (area.width() - (inspector_w + 14.0) * inspector_slide).max(220.0);
    let canvas_top_clear = hud_rect.max.y + 6.0;
    let bottom_reserve = if state.mode == SwarmMode::Replay {
        52.0
    } else if !state.active_graph().pods.is_empty()
        || live
            .snapshot
            .as_ref()
            .is_some_and(|s| !s.remote_nodes.is_empty() || !s.host.hostname.is_empty())
    {
        44.0
    } else {
        0.0
    };
    let usable_h = (area.max.y - canvas_top_clear - bottom_reserve).max(160.0);
    state.last_viewport_size = vec2(usable_w, usable_h);

    if state.pending_fit_all {
        state.pending_fit_all = false;
        state.fit_all(state.last_viewport_size);
        state.camera.pan = state.camera.target_pan;
        state.camera.zoom = state.camera.target_zoom;
    } else if state.auto_fit
        && state.drag.is_none()
        && !(state.auto_focus && state.selection.is_some())
    {
        state.fit_all(state.last_viewport_size);
    }

    let viewport_center = vec2(
        area.min.x + usable_w * 0.5,
        canvas_top_clear + usable_h * 0.5,
    );

    let mut action = SwarmAction::None;
    let no_mods = !ctx.input.modifiers.ctrl && !ctx.input.modifiers.alt && !ctx.input.modifiers.command;

    if ctx.input.take_key(Key::Escape) {
        if state.selection.is_some() {
            state.selection = None;
            ctx.request_repaint();
        } else if state.focused_core_key.is_some() {
            state.focused_core_key = None;
            state.pending_fit_all = true;
            ctx.request_repaint();
        }
    }
    if no_mods && ctx.input.take_key(Key::Char('0')) {
        state.auto_fit = true;
        state.fit_all(state.last_viewport_size);
        ctx.request_repaint();
    }
    if no_mods && ctx.input.take_key(Key::Char('f')) {
        state.auto_fit = !state.auto_fit;
        if state.auto_fit {
            state.fit_all(state.last_viewport_size);
        }
        ctx.request_repaint();
    }
    if no_mods && ctx.input.take_key(Key::Char('r')) {
        state.selection = None;
        state.mode = match state.mode {
            SwarmMode::Live => SwarmMode::Replay,
            SwarmMode::Replay => SwarmMode::Live,
        };
        if state.mode == SwarmMode::Replay {
            let since_ms = compute_replay_since_ms(state.replay.window_idx);
            action = SwarmAction::FetchReplayTraces { since_ms };
            if !live.swarm_replay_spans.is_empty() && state.replay.schedule.items.is_empty() {
                state.replay.schedule = ReplaySchedule::build(&live.swarm_replay_spans);
                state.seek_replay(0.0, live.snapshot.as_ref());
            }
        }
        state.pending_fit_all = true;
        ctx.request_repaint();
    }
    if no_mods && state.mode == SwarmMode::Replay {
        if ctx.input.take_key(Key::Space) {
            if state.replay.playhead_s >= state.replay.schedule.total_compressed_s - 0.01 {
                state.seek_replay(0.0, live.snapshot.as_ref());
                state.replay.playing = true;
            } else {
                state.replay.playing = !state.replay.playing;
            }
            ctx.request_repaint();
        }
        let step_s = (REPLAY_SPEEDS[state.replay.speed_idx] * 2.0)
            .min((state.replay.schedule.total_compressed_s * 0.15).max(1.5))
            .max(1.5);
        if ctx.input.take_key(Key::Left) {
            let target = (state.replay.playhead_s - step_s).max(0.0);
            state.seek_replay(target, live.snapshot.as_ref());
            ctx.request_repaint();
        }
        if ctx.input.take_key(Key::Right) {
            let target = (state.replay.playhead_s + step_s)
                .min(state.replay.schedule.total_compressed_s);
            state.seek_replay(target, live.snapshot.as_ref());
            ctx.request_repaint();
        }
    }
    if no_mods && ctx.input.take_key(Key::Tab) {
        let reverse = ctx.input.modifiers.shift;
        if let Some(next_sel) = cycle_swarm_selection(
            state.active_graph(),
            state.selection.as_ref(),
            reverse,
        ) {
            state.selection = Some(next_sel.clone());
            if state.auto_focus {
                state.focus_entity(&next_sel);
            }
            ctx.request_repaint();
        }
    }

    // If focused_core_key no longer exists in active_cores, auto-clear it cleanly
    if let Some(ref fk) = state.focused_core_key {
        let still_exists = state
            .active_graph()
            .active_cores()
            .iter()
            .any(|(k, _, _)| k == fk);
        if !still_exists {
            state.focused_core_key = None;
        }
    }

    let wires = state.active_graph().build_wire_geometries(
        state.camera,
        viewport_center,
        &state.selection,
        &state.hovered,
        state.hovered_dock_node.as_deref(),
        state.focused_core_key.as_deref(),
    );
    let agg = state.active_graph().aggregate_metrics();

    // 5. Full-screen OLED Interactive Canvas (Order::Content)
    region(ctx, "swarm_canvas", area, |ui| {
        let clip = area.intersect(ui.clip);
        let canvas_id = ui.make_id("swarm_canvas_interact");
        let scroll_id = ui.make_id("swarm_canvas_zoom");

        let canvas_resp = ui.interact(canvas_id, area, Sense::Drag);
        let wheel = ui.scroll_wheel(scroll_id, area, true, true);

        if wheel.y.abs() > 0.01
            && let Some(ptr) = ui.ctx.input.pointer
        {
            let factor = (1.0 + wheel.y * 0.0022).clamp(0.75, 1.35);
            let old_target = state.camera.target_zoom;
            let new_target = (old_target * factor).clamp(MIN_ZOOM, MAX_ZOOM);
            if (new_target - old_target).abs() > 1e-4 {
                let world_before = state.camera.screen_to_world(ptr, viewport_center);
                state.auto_fit = false;
                state.camera.target_zoom = new_target;
                state.camera.target_pan = world_before - (ptr - viewport_center) / new_target;
                state.camera.pan_vel = Vec2::ZERO;
                ui.ctx.request_repaint();
            }
        }

        if canvas_resp.hovered
            && let Some(ptr) = canvas_resp.pointer
        {
            state.hovered =
                state
                    .active_graph()
                    .hit_test(state.camera, ptr, viewport_center, &wires);
            ui.ctx.cursor = match &state.hovered {
                HitTarget::Background => {
                    if canvas_resp.held {
                        Cursor::Grab
                    } else {
                        Cursor::Default
                    }
                }
                HitTarget::Core(_) | HitTarget::Pod(_) | HitTarget::Petal(_) => {
                    if canvas_resp.held {
                        Cursor::Grab
                    } else {
                        Cursor::Pointer
                    }
                }
                HitTarget::Wire(_) | HitTarget::Spark(_) => Cursor::Pointer,
            };
        } else if !canvas_resp.held {
            state.hovered = HitTarget::Background;
        }

        if canvas_resp.pressed
            && let Some(ptr) = canvas_resp.pointer
        {
            let hit = state
                .active_graph()
                .hit_test(state.camera, ptr, viewport_center, &wires);
            if canvas_resp.double_clicked {
                match &hit {
                    HitTarget::Core(key) => {
                        state.auto_fit = false;
                        let sel = SwarmSelection::Core(key.clone());
                        state.selection = Some(sel.clone());
                        state.focus_entity(&sel);
                    }
                    HitTarget::Pod(id) => {
                        state.auto_fit = false;
                        let sel = SwarmSelection::Pod(id.clone());
                        state.selection = Some(sel.clone());
                        state.focus_entity(&sel);
                    }
                    HitTarget::Petal(id) => {
                        state.auto_fit = false;
                        let sel = SwarmSelection::Petal(id.clone());
                        state.selection = Some(sel.clone());
                        state.focus_entity(&sel);
                    }
                    HitTarget::Wire(id) => {
                        state.auto_fit = false;
                        let sel = SwarmSelection::Wire(id.clone());
                        state.selection = Some(sel.clone());
                        state.focus_entity(&sel);
                    }
                    HitTarget::Spark(id) => {
                        state.auto_fit = false;
                        let sel = SwarmSelection::Spark(id.clone());
                        state.selection = Some(sel.clone());
                        state.focus_entity(&sel);
                    }
                    HitTarget::Background => {
                        state.auto_fit = true;
                        state.fit_all(state.last_viewport_size);
                    }
                }
                state.drag = None;
                ui.ctx.request_repaint();
            } else {
                state.drag = Some(DragSession {
                    target: hit,
                    origin_screen: ptr,
                    moved: false,
                });
            }
        }

        if canvas_resp.held
            && let Some(ptr) = canvas_resp.pointer
            && let Some(ref mut drag) = state.drag
        {
            if !drag.moved && (ptr - drag.origin_screen).length() >= DRAG_THRESHOLD_PT {
                drag.moved = true;
            }
            if drag.moved {
                let delta_world = canvas_resp.delta / state.camera.zoom.max(0.05);
                let target_clone = drag.target.clone();
                match target_clone {
                    HitTarget::Core(core_key) => {
                        let g = state.active_graph_mut();
                        let entry = g
                            .core_user_offsets
                            .entry(core_key)
                            .or_insert(Vec2::ZERO);
                        *entry += delta_world;
                        ui.ctx.cursor = Cursor::Grab;
                    }
                    HitTarget::Pod(ep_id) => {
                        if let Some(pod) = state.active_graph_mut().pods.get_mut(&ep_id) {
                            pod.user_offset += delta_world;
                            pod.pos += delta_world;
                            pod.target_pos += delta_world;
                        }
                        ui.ctx.cursor = Cursor::Grab;
                    }
                    HitTarget::Petal(req_id) => {
                        if let Some(petal) = state.active_graph_mut().petals.get_mut(&req_id) {
                            petal.user_offset += delta_world;
                            petal.pos += delta_world;
                            petal.target_pos += delta_world;
                        }
                        ui.ctx.cursor = Cursor::Grab;
                    }
                    HitTarget::Background | HitTarget::Wire(_) | HitTarget::Spark(_) => {
                        state.auto_fit = false;
                        state.camera.target_pan -= delta_world;
                        state.camera.pan = state.camera.target_pan;
                        state.camera.pan_vel = -delta_world / dt.max(0.008);
                        ui.ctx.cursor = Cursor::Grab;
                    }
                }
                ui.ctx.request_repaint();
            }
        }

        if canvas_resp.released
            && let Some(drag) = state.drag.take()
            && !drag.moved
        {
            let new_sel = match drag.target {
                HitTarget::Core(key) => Some(SwarmSelection::Core(key)),
                HitTarget::Pod(id) => Some(SwarmSelection::Pod(id)),
                HitTarget::Petal(id) => Some(SwarmSelection::Petal(id)),
                HitTarget::Wire(id) => Some(SwarmSelection::Wire(id)),
                HitTarget::Spark(id) => Some(SwarmSelection::Spark(id)),
                HitTarget::Background => None,
            };
            state.selection = new_sel.clone();
            if state.auto_focus
                && let Some(ref sel) = new_sel
            {
                state.focus_entity(sel);
            }
            ui.ctx.request_repaint();
        }

        let graph = state.active_graph();

        // ---------------- PAINT ORDER (CRITICAL FOR GLASS REFRACTION) ----------------
        // Pass 1: Pure #000000 OLED canvas + OLED dot-grid + subtle Core aura
        {
            let mut p = ui.ctx.painter(ui.layer, clip);
            draw_oled_dot_grid(
                &mut p,
                area,
                viewport_center,
                state.camera,
                accent,
                agg.active_routes > 0,
                state.anim_time,
            );
        }

        // Pass 2: Braided Bezier conduits, traveling route beams, comet trails & spark tethers
        {
            let mut p = ui.ctx.painter(ui.layer, clip);
            draw_all_conduits(
                &mut p,
                &wires,
                &graph.wire_anims,
                state.camera.zoom,
                accent,
                state.anim_time,
            );
            draw_spark_tethers(&mut p, graph, state.camera, viewport_center);
        }

        // Pass 3 + 4: Refracting Liquid Glass Core, Endpoint Pods (with full-color brand logos & GPU micro-footer),
        // Subagent Petals, and Context-Anchored Tool/Verify Sparks ON TOP of conduits!
        let card_mat = swarm_card_glass_material(glass_mat, accent, ui.ctx.theme.reduce_transparency);

        draw_center_core(
            ui,
            clip,
            viewport_center,
            card_mat,
            accent,
            brands,
            state,
            graph,
            live,
            agg,
        );

        draw_endpoint_pods(
            ui,
            clip,
            viewport_center,
            card_mat,
            accent,
            brands,
            state,
            graph,
            live,
            &wires,
        );

        draw_subagent_petals(
            ui,
            clip,
            viewport_center,
            card_mat,
            accent,
            brands,
            state,
            graph,
            &wires,
        );

        draw_tool_sparks(
            ui,
            clip,
            viewport_center,
            glass_mat,
            state,
            graph,
        );

        // Pass 4E: Real Flint-and-Steel Ballistic Spark Bursts & Hot Impact Flashes on Core/Pod rims!
        if !graph.flint_particles.is_empty() || !graph.flint_flashes.is_empty() {
            let mut p = ui.ctx.painter(ui.layer, clip);
            draw_flint_particles(&mut p, graph, state.camera, viewport_center);
        }

        // Pass 5: Clickable mid-wire glass pills
        draw_wire_pills(
            ui,
            clip,
            glass_mat,
            accent,
            &wires,
            &graph.wire_anims,
            state.camera.zoom,
        );

        // Pass 5B: Traveling mini Liquid Glass Prompt Capsules gliding Orchestrator -> Endpoint
        draw_traveling_prompt_capsules(
            ui,
            clip,
            glass_mat,
            &wires,
            &graph.wire_anims,
            state.camera.zoom,
        );
    });

    // 6. Floating Top Liquid Glass HUD Bar (`Live | Replay`)
    let hud_action = draw_floating_hud_bar(ctx, hud_rect, glass_mat, accent, state, live, agg);
    if hud_action != SwarmAction::None {
        action = hud_action;
    }

    // 6B. Bottom Floating Bar:
    //   - Replay mode: Slim 38pt Floating Quick-Timelapse Scrubber
    //   - Live mode: Compact centered Apple Dark Liquid Glass Fleet Legend & Quick-Jump Dock
    let mut hovered_dock: Option<(FleetDockEntry, Rect)> = None;
    if state.mode == SwarmMode::Replay {
        let scrub_w = (usable_w - 36.0).clamp(430.0, 740.0).min(area.width() - 28.0);
        let scrub_h = 38.0;
        let scrub_x = (area.min.x + (usable_w - scrub_w) * 0.5)
            .clamp(area.min.x + 14.0, (area.max.x - 14.0 - scrub_w).max(area.min.x + 14.0));
        let scrub_y = area.max.y - scrub_h - 12.0;
        let scrub_rect = Rect::from_min_size(vec2(scrub_x, scrub_y), vec2(scrub_w, scrub_h));

        let scrub_action = draw_replay_scrubber_bar(ctx, area, scrub_rect, glass_mat, accent, state, live);
        if scrub_action != SwarmAction::None {
            action = scrub_action;
        }
        state.hovered_dock_node = None;
    } else {
        hovered_dock = draw_live_fleet_dock(ctx, area, usable_w, glass_mat, brands, state, live);
        let next_dock = hovered_dock.as_ref().map(|(e, _)| e.node_key.clone());
        if state.hovered_dock_node != next_dock {
            state.hovered_dock_node = next_dock;
            ctx.request_repaint();
        }
    }

    // 6C. Transient Zoom-Level / Return-to-Fit Pill (0px chrome while Auto-Fit is ON!)
    if !state.auto_fit && usable_w >= 260.0 {
        draw_manual_zoom_pill(ctx, area, usable_w, hud_rect.max.y + 10.0, glass_mat, state);
    }

    // 7. Right-Side Slide-Out Liquid Glass Inspector (Order::Bar, strictly below HUD bar)
    if can_show_inspector && inspector_slide > 0.02 {
        let target_x = area.max.x - inset_x - inspector_w;
        let slide_x = lerp(area.max.x + 28.0, target_x, ease_out_cubic(inspector_slide));
        let insp_top = hud_rect.max.y + 10.0;
        let insp_h = (area.max.y - insp_top - 12.0).max(160.0);
        let inspector_rect = Rect::from_min_size(vec2(slide_x, insp_top), vec2(inspector_w, insp_h));

        let insp_action = draw_right_inspector_panel(
            ctx,
            inspector_rect,
            glass_mat,
            accent,
            brands,
            state,
            live,
            agg,
        );
        if insp_action != SwarmAction::None {
            action = insp_action;
        }
    }

    // 7B. Floating Apple Dark Liquid Glass Hover Tooltip (Order::Tooltip, non-blocking)
    if state.drag.is_none() && !state.replay.scrub_dragging {
        draw_swarm_hover_tooltip(
            ctx,
            area,
            glass_mat,
            accent,
            state,
            live,
            hovered_dock.as_ref(),
        );
    }

    // 8. 60fps repaint during activity/motion/replay, ~20fps breathing at idle
    if needs_fast_repaint || state.drag.is_some() || state.replay.scrub_dragging {
        ctx.request_repaint();
    } else if !ctx.theme.reduce_motion {
        ctx.request_repaint_after(Duration::from_millis(50));
    }

    action
}

// ---------------------------------------------------------------------------
// Pass 1: Pure #000000 OLED Canvas + Moving Dot-Grid + Core Ambient Halo
// ---------------------------------------------------------------------------

fn draw_oled_dot_grid(
    p: &mut Painter<'_>,
    area: Rect,
    viewport_center: Vec2,
    camera: SwarmCamera,
    accent: AccentPreset,
    has_active: bool,
    time: f32,
) {
    let corner = Corner::Radius(16.0);
    p.fill(area, corner, BG_BLACK);
    p.stroke(area, corner, 1.0, BORDER);

    let base_spacing = 36.0_f32;
    let screen_step = base_spacing * camera.zoom;
    if screen_step >= 12.0 {
        let dot_alpha = ((screen_step - 12.0) / 22.0).clamp(0.0, 1.0) * SWARM_DOT_GRID.a;
        let dot_col = Color::white(dot_alpha);
        let dot_size = (1.7 * camera.zoom.sqrt()).clamp(1.2, 2.4);

        let top_left_w = camera.screen_to_world(area.min, viewport_center);
        let bot_right_w = camera.screen_to_world(area.max, viewport_center);

        let start_gx = (top_left_w.x / base_spacing).floor() as i32;
        let end_gx = (bot_right_w.x / base_spacing).ceil() as i32;
        let start_gy = (top_left_w.y / base_spacing).floor() as i32;
        let end_gy = (bot_right_w.y / base_spacing).ceil() as i32;

        let count_x = (end_gx - start_gx).max(0);
        let count_y = (end_gy - start_gy).max(0);
        let stride = if count_x * count_y > 1800 { 2 } else { 1 };

        let mut gy = start_gy;
        while gy <= end_gy {
            let wy = gy as f32 * base_spacing;
            let sy = viewport_center.y + (wy - camera.pan.y) * camera.zoom;
            if sy >= area.min.y + 4.0 && sy <= area.max.y - 4.0 {
                let mut gx = start_gx;
                while gx <= end_gx {
                    let wx = gx as f32 * base_spacing;
                    let sx = viewport_center.x + (wx - camera.pan.x) * camera.zoom;
                    if sx >= area.min.x + 4.0 && sx <= area.max.x - 4.0 {
                        p.fill(
                            Rect::from_center_size(vec2(sx, sy), Vec2::splat(dot_size)),
                            Corner::Capsule,
                            dot_col,
                        );
                    }
                    gx += stride;
                }
            }
            gy += stride;
        }
    }

    let core_screen = camera.world_to_screen(Vec2::ZERO, viewport_center);
    let breathe = 0.5 + 0.5 * (time * 1.4).sin();
    let aura_r = (140.0 + breathe * 18.0) * camera.zoom;
    let aura_col = if has_active {
        phase_primary_color(SwarmPhase::Streaming, accent)
            .lerp(accent.accent_color(), 0.45)
            .alpha(0.11 + breathe * 0.04)
    } else if accent.is_monochrome() {
        Color::white(0.055 + breathe * 0.02)
    } else {
        accent.accent_color().alpha(0.08 + breathe * 0.03)
    };
    p.shadow(
        Rect::from_center_size(core_screen, Vec2::splat(aura_r)),
        Corner::Capsule,
        92.0 * camera.zoom.clamp(0.5, 1.5),
        aura_col,
    );
}

// ---------------------------------------------------------------------------
// Pass 2: Braided Bi-Directional Conduits, Traveling Beams & Spark Tethers
// ---------------------------------------------------------------------------

fn draw_all_conduits(
    p: &mut Painter<'_>,
    wires: &[ComputedWireGeom],
    anims: &HashMap<String, WireAnimState>,
    zoom: f32,
    accent: AccentPreset,
    time: f32,
) {
    for w in wires {
        if w.alpha <= 0.02 {
            continue;
        }
        let anim = anims.get(&w.request_id);
        let travel_t = anim.map(|a| a.travel_t).unwrap_or(1.0).clamp(0.0, 1.0);
        let end_t = ease_out_cubic(travel_t).clamp(0.02, 1.0);
        let is_deploying = travel_t < 0.995;
        let flash = anim.map(|a| a.flash_t).unwrap_or(0.0);
        let flash_err = anim.is_some_and(|a| a.flash_is_error);

        let phase_col = phase_primary_color(w.phase, accent);
        let base_col = match w.phase {
            SwarmPhase::Error => DOT_BAD,
            SwarmPhase::Thinking => w.node_color.lerp(SEMANTIC_PURPLE, 0.42),
            SwarmPhase::Done => w.node_color.lerp(DOT_OK, 0.40),
            _ => w.node_color.lerp(phase_col, 0.16),
        };
        let wire_col = if flash > 0.01 {
            let target = if flash_err { DOT_BAD } else { DOT_OK };
            base_col.lerp(target, (flash * 0.80).clamp(0.0, 1.0))
        } else {
            base_col
        };

        let emphasis = if w.is_selected {
            1.35
        } else if w.is_hovered {
            1.18
        } else if w.phase.is_terminal() {
            0.55
        } else {
            1.0
        };

        let strands = if !w.is_ring2 && w.thread_count >= 2 {
            w.thread_count.min(5)
        } else {
            1
        };

        let chord = w.p3_screen - w.p0_screen;
        let chord_dir = chord.normalized();
        let perp = vec2(-chord_dir.y, chord_dir.x);
        let braid_spread = (15.0 * zoom.clamp(0.55, 1.35)).max(8.0);

        let strand_controls = |s: usize| -> (Vec2, Vec2) {
            if strands <= 1 {
                return (w.p1_screen, w.p2_screen);
            }
            let rel = s as f32 - (strands as f32 - 1.0) * 0.5;
            let weave = (time * 1.9 + s as f32 * 1.15).sin() * 2.2 * zoom.clamp(0.6, 1.2);
            let p1 = w.p1_screen + perp * (rel * braid_spread + weave);
            let p2 = w.p2_screen + perp * (rel * braid_spread * 0.88 - weave * 0.7);
            (p1, p2)
        };

        let thickness_scale = if w.is_ring2 { 0.82 } else { 1.0 } * zoom.clamp(0.55, 1.5);
        let strand_width_mul = if strands >= 2 { 0.78 } else { 1.0 };
        let glow_w = 8.4 * thickness_scale * emphasis * strand_width_mul;
        let core_w = 2.25 * thickness_scale * emphasis * strand_width_mul;
        let filament_w = 0.92 * thickness_scale;

        let glow_alpha =
            ((if strands >= 2 { 0.12 } else { 0.16 }) * emphasis + flash * 0.22) * w.alpha;
        let core_alpha = (0.62 * emphasis + flash * 0.28).clamp(0.0, 0.96) * w.alpha;
        let fil_alpha = (0.44 * emphasis + flash * 0.34).clamp(0.0, 0.92) * w.alpha;

        for s in 0..strands {
            let (p1_s, p2_s) = strand_controls(s);
            let mut pts = [Vec2::ZERO; BEZIER_SEGMENTS + 1];
            for (i, slot) in pts.iter_mut().enumerate() {
                let t = (i as f32 / BEZIER_SEGMENTS as f32) * end_t;
                *slot = cubic_bezier(w.p0_screen, p1_s, p2_s, w.p3_screen, t);
            }

            let strand_col = if strands >= 2 {
                match s % 4 {
                    0 => wire_col,
                    1 => wire_col.lerp(Color::WHITE, 0.22),
                    2 => wire_col.lerp(SEMANTIC_TEAL, 0.24),
                    _ => wire_col.lerp(SEMANTIC_PURPLE, 0.22),
                }
            } else {
                wire_col
            };

            for seg in pts.windows(2) {
                p.line(seg[0], seg[1], glow_w, strand_col.alpha(glow_alpha));
            }

            let wave_speed = 3.6 + (s as f32) * 0.55;
            for (idx, seg) in pts.windows(2).enumerate() {
                let seg_t = idx as f32 / BEZIER_SEGMENTS as f32;
                let shimmer = if w.phase == SwarmPhase::Thinking {
                    0.72 + 0.38
                        * ((seg_t * 10.5 - time * wave_speed + s as f32 * 1.4).sin() * 0.5 + 0.5)
                } else if strands >= 2 && !w.phase.is_terminal() {
                    0.78 + 0.28
                        * ((seg_t * 9.0 - time * (wave_speed + 1.2) + s as f32 * 1.7).sin() * 0.5
                            + 0.5)
                } else {
                    1.0
                };
                p.line(
                    seg[0],
                    seg[1],
                    core_w,
                    strand_col.alpha((core_alpha * shimmer).clamp(0.0, 0.98)),
                );
            }

            for seg in pts.windows(2) {
                p.line(
                    seg[0],
                    seg[1],
                    filament_w,
                    strand_col.lerp(Color::WHITE, 0.58).alpha(fil_alpha),
                );
            }
        }

        if is_deploying {
            let (p1_0, p2_0) = strand_controls(0);
            let tip = cubic_bezier(w.p0_screen, p1_0, p2_0, w.p3_screen, end_t);
            let spark_r = (7.2 * thickness_scale).clamp(3.6, 13.0);
            p.shadow(
                Rect::from_center_size(tip, Vec2::splat(spark_r * 2.6)),
                Corner::Capsule,
                spark_r * 3.0,
                wire_col.alpha(0.88 * w.alpha),
            );
            p.fill(
                Rect::from_center_size(tip, Vec2::splat(spark_r * 1.45)),
                Corner::Capsule,
                wire_col.lerp(Color::WHITE, 0.82).alpha(0.98 * w.alpha),
            );
        }

        let port_r = (6.8 * thickness_scale * if strands >= 2 { 1.15 } else { 1.0 }).clamp(3.2, 13.0);
        let port_glow = wire_col.alpha((0.60 + flash * 0.34).min(0.96) * w.alpha);
        let draw_port = |p: &mut Painter<'_>, endpoint: Vec2| {
            p.shadow(
                Rect::from_center_size(endpoint, Vec2::splat(port_r * 2.1)),
                Corner::Capsule,
                port_r * 2.6,
                port_glow,
            );
            p.fill(
                Rect::from_center_size(endpoint, Vec2::splat(port_r * 0.95)),
                Corner::Capsule,
                wire_col.lerp(Color::WHITE, 0.68).alpha(0.88 * w.alpha),
            );
        };
        draw_port(p, w.p0_screen);
        if end_t >= 0.92 {
            draw_port(p, w.p3_screen);
        }

        if !is_deploying
            && let Some(anim) = anim
        {
            const TRAIL_SEGS: usize = 6;
            for pt in &anim.particles {
                let (p1_s, p2_s) = strand_controls((pt.strand as usize) % strands);
                let pos = cubic_bezier(w.p0_screen, p1_s, p2_s, w.p3_screen, pt.t);
                let edge_fade = (pt.t.min(1.0 - pt.t) * 9.0).clamp(0.18, 1.0) * w.alpha;
                let pulse = 1.0 + 0.14 * (time * 6.5 + pt.phase_offset).sin();
                let pr = pt.size * pulse * zoom.clamp(0.55, 1.45);

                let p_col = if w.phase == SwarmPhase::Error {
                    DOT_BAD
                } else if pt.dir < 0.0 {
                    if w.phase == SwarmPhase::Thinking {
                        SWARM_THINK_INK.lerp(Color::WHITE, 0.30)
                    } else {
                        DOT_OK.lerp(Color::WHITE, 0.38)
                    }
                } else if w.phase == SwarmPhase::Thinking {
                    w.node_color.lerp(SWARM_THINK_INK, 0.38)
                } else {
                    w.node_color.lerp(Color::WHITE, 0.16)
                };

                let tail_span = (0.048 + pt.speed * 0.036).clamp(0.06, 0.23);
                let mut prev = pos;
                for seg_idx in 1..=TRAIL_SEGS {
                    let frac_back = seg_idx as f32 / TRAIL_SEGS as f32;
                    let fade = (1.0 - frac_back).powf(1.55);
                    let sample_t = (pt.t - pt.dir * tail_span * frac_back).clamp(0.0, 1.0);
                    let next = cubic_bezier(w.p0_screen, p1_s, p2_s, w.p3_screen, sample_t);
                    p.line(
                        prev,
                        next,
                        pr * (0.45 + fade * 1.25),
                        p_col.alpha(0.28 * fade * edge_fade),
                    );
                    p.line(
                        prev,
                        next,
                        pr * (0.20 + fade * 0.68),
                        p_col
                            .lerp(Color::WHITE, 0.45 * fade)
                            .alpha(0.74 * fade * edge_fade),
                    );
                    prev = next;
                }

                p.shadow(
                    Rect::from_center_size(pos, Vec2::splat(pr * 2.2)),
                    Corner::Capsule,
                    pr * 2.8,
                    p_col.alpha(0.68 * edge_fade),
                );
                p.fill(
                    Rect::from_center_size(pos, Vec2::splat(pr * 1.45)),
                    Corner::Capsule,
                    p_col.lerp(Color::WHITE, 0.78).alpha(0.98 * edge_fade),
                );
            }
        }
    }
}

fn draw_spark_tethers(
    p: &mut Painter<'_>,
    graph: &SwarmGraph,
    camera: SwarmCamera,
    viewport_center: Vec2,
) {
    let z = camera.zoom;
    for sp in graph.ordered_sparks() {
        let alpha = (ease_out_cubic(sp.spawn_t) * sp.fade_t).clamp(0.0, 1.0);
        if alpha <= 0.04 {
            continue;
        }
        let anchor_c = graph.spark_anchor_pos(&sp.anchor);
        let anchor_s = graph.spark_anchor_size(&sp.anchor);
        let (a_port_w, n0) = rect_rim_port(anchor_c, anchor_s, sp.pos);
        let (s_port_w, n1) = rect_rim_port(sp.pos, SPARK_SIZE, anchor_c);

        let p0 = camera.world_to_screen(a_port_w, viewport_center);
        let p3 = camera.world_to_screen(s_port_w, viewport_center);
        let span = (p3 - p0).length();
        let ctrl_len = (span * 0.35).clamp(8.0, 36.0);
        let p1 = p0 + n0 * ctrl_len;
        let p2 = p3 + n1 * ctrl_len;

        let hot = (1.0 - sp.cooldown_elapsed / 1.4).clamp(0.0, 1.0);
        let col = sp
            .kind
            .accent_color()
            .lerp(Color::hex(0xFDE047), hot * 0.55)
            .alpha((0.46 + hot * 0.36) * alpha);
        let mut prev = p0;
        for i in 1..=10 {
            let t = i as f32 / 10.0;
            let next = cubic_bezier(p0, p1, p2, p3, t);
            p.line(prev, next, ((1.25 + hot * 0.65) * z).clamp(0.8, 2.2), col);
            prev = next;
        }
        // Crisp hot anchor pin right on the owning Core/Pod rim so attachment is unmistakable
        let pin_r = (3.4 * z).clamp(2.0, 4.8);
        p.fill(
            Rect::from_center_size(p0, Vec2::splat(pin_r * 2.0)),
            Corner::Capsule,
            sp.kind.accent_color().lerp(Color::WHITE, 0.45 + hot * 0.4).alpha(0.90 * alpha),
        );
    }
}

/// Renders ballistic flint-and-steel ember streaks + incandescent impact flashes at exact Core/Pod rims.
fn draw_flint_particles(
    p: &mut Painter<'_>,
    graph: &SwarmGraph,
    camera: SwarmCamera,
    viewport_center: Vec2,
) {
    let z = camera.zoom.clamp(0.45, 1.8);

    // 1. Hot flint strike impact flare & mini expanding spark-ring
    for fl in &graph.flint_flashes {
        let t = (fl.age / fl.duration.max(0.01)).clamp(0.0, 1.0);
        let fade = (1.0 - t).powi(2);
        if fade <= 0.02 {
            continue;
        }
        let sc = camera.world_to_screen(fl.pos, viewport_center);
        let ring_r = (5.0 + ease_out_cubic(t) * 24.0) * z;
        p.arc(
            sc,
            ring_r,
            (2.2 * z * fade).max(0.8),
            0.0,
            TAU,
            fl.color.lerp(Color::WHITE, 0.45).alpha(0.75 * fade),
            Color::hex(0xFB923C).alpha(0.55 * fade),
        );
        // Incandescent 4-point flint strike glint
        let arm = (11.0 * (1.0 - t * 0.55)) * z;
        let glint = Color::hex(0xFFFBEB).alpha(0.95 * fade);
        p.line(sc - vec2(arm, 0.0), sc + vec2(arm, 0.0), (1.8 * z).max(1.0), glint);
        p.line(sc - vec2(0.0, arm), sc + vec2(0.0, arm), (1.8 * z).max(1.0), glint);
        p.shadow(
            Rect::from_center_size(sc, Vec2::splat(10.0 * z)),
            Corner::Capsule,
            14.0 * z,
            Color::hex(0xFDE047).alpha(0.72 * fade),
        );
        p.fill(
            Rect::from_center_size(sc, Vec2::splat((6.5 * fade * z).max(2.0))),
            Corner::Capsule,
            Color::WHITE.alpha(0.98 * fade),
        );
    }

    // 2. Incandescent velocity-streaked flint-and-steel embers (white-gold -> orange -> crimson)
    for fp in &graph.flint_particles {
        let heat = (1.0 - fp.age / fp.lifetime.max(0.01)).clamp(0.0, 1.0);
        if heat <= 0.02 {
            continue;
        }
        let head = camera.world_to_screen(fp.pos, viewport_center);
        // Stretch streak along velocity vector so fast sparks look like authentic flying hot metal
        let tail_world = fp.pos - fp.vel * 0.044;
        let tail = camera.world_to_screen(tail_world, viewport_center);
        let ember_col = if heat > 0.72 {
            let k = (heat - 0.72) / 0.28;
            Color::hex(0xFDE047).lerp(Color::hex(0xFFFBEB), k)
        } else if heat > 0.34 {
            let k = (heat - 0.34) / 0.38;
            Color::hex(0xF97316).lerp(Color::hex(0xFDE047), k)
        } else {
            let k = heat / 0.34;
            Color::hex(0xDC2626).lerp(Color::hex(0xF97316), k)
        };
        let col = ember_col.lerp(fp.accent, 0.16);
        let w = (fp.size * z * (0.45 + 0.55 * heat)).clamp(0.9, 4.2);

        // Soft warm outer bloom streak
        p.line(tail, head, w * 2.5, col.alpha(0.28 * heat));
        // Razor-crisp molten core streak
        p.line(
            tail.lerp(head, 0.22),
            head,
            w,
            col.lerp(Color::WHITE, (heat * 0.65).clamp(0.0, 0.85))
                .alpha(0.95 * heat),
        );
        // White-hot leading spark tip
        if heat > 0.35 {
            p.fill(
                Rect::from_center_size(head, Vec2::splat((w * 1.15).max(1.6))),
                Corner::Capsule,
                Color::hex(0xFFFBEB).alpha(0.96 * heat),
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Pass 3 + 4A: Center Orchestrator Core (Real Fleet Share Segmented Ring)
// ---------------------------------------------------------------------------

fn orchestrator_status_presentation(
    raw_status: &str,
    active_routes: usize,
    mode: SwarmMode,
    replay_playing: bool,
) -> (&'static str, Color, bool) {
    if mode == SwarmMode::Replay {
        return if replay_playing {
            ("REPLAYING", SEMANTIC_TEAL, true)
        } else {
            ("PAUSED", SEMANTIC_TEAL, false)
        };
    }
    let st = raw_status.trim().to_ascii_lowercase();
    match st.as_str() {
        "verifying" | "testing" | "validating" | "verify" => ("VERIFYING", SEMANTIC_TEAL, true),
        "planning" | "thinking" | "reasoning" | "plan" => ("PLANNING", SEMANTIC_PURPLE, true),
        "triage" | "auditing" | "reviewing" | "audit" => ("TRIAGE", SEMANTIC_AMBER, true),
        "error" | "failed" | "blocked" => ("ERROR", DOT_BAD, true),
        "" | "idle" | "done" | "ready" | "standby" => {
            if active_routes > 0 {
                ("ORCHESTRATING", DOT_OK, true)
            } else {
                ("IDLE", DOT_IDLE, false)
            }
        }
        _ => ("ORCHESTRATING", DOT_OK, true),
    }
}

fn format_core_orchestrator_title(raw: &str) -> (String, Option<String>) {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return ("Orchestrator".to_string(), None);
    }
    if let Some((head, tail)) = trimmed.split_once(" · ") {
        let h = head.trim();
        let t = tail.trim();
        if !h.is_empty() && !t.is_empty() {
            return (truncate_chars(h, 16), Some(truncate_chars(t, 16)));
        }
    }
    (truncate_chars(trimmed, 16), None)
}

#[allow(clippy::too_many_arguments)]
fn draw_center_core(
    ui: &mut Ui,
    clip: Rect,
    viewport_center: Vec2,
    card_mat: Material,
    accent: AccentPreset,
    brands: &BrandTextureAtlas,
    state: &SwarmCanvasState,
    graph: &SwarmGraph,
    live: &LiveDataState,
    agg: FleetAggregate,
) {
    let z = state.camera.zoom;
    let cores = graph.active_cores();
    let multi_core = cores.len() > 1;
    let online_nodes = count_online_nodes(live.snapshot.as_ref(), live.connected);
    let breathe = 0.5 + 0.5 * (state.anim_time * 1.5).sin();
    let corner = Corner::Radius((42.0 * z).clamp(16.0, 56.0));

    for (core_idx, (core_key, core_pos, core_orch)) in cores.iter().enumerate() {
        let core_rect = state
            .camera
            .world_rect_to_screen(*core_pos, CORE_SIZE, viewport_center);
        if !core_rect.expand(48.0).intersects(&clip) {
            continue;
        }

        let core_fade = graph.core_fade.get(core_key).copied().unwrap_or(1.0);
        let focus_alpha = (state
            .focused_core_key
            .as_deref()
            .map(|fk| if fk == core_key { 1.0 } else { 0.22 })
            .unwrap_or(1.0)
            * core_fade)
            .clamp(0.0, 1.0);
        if focus_alpha <= 0.02 {
            continue;
        }

        let (core_brand, _) = infer_orchestrator_brand(&core_orch.name);
        let core_rim_col = graph.core_rim_color(core_key, &cores);
        let core_brand_tex = brands.image_for(&core_orch.name, "", None, None);

        let mut active_shares: Vec<(Color, f32)> = Vec::new();
        let mut core_active_routes = 0usize;
        let mut core_total_routes = 0usize;
        let mut core_tps = 0.0f64;

        if multi_core {
            for run in graph.runs.values() {
                if SwarmGraph::normalize_orch_key(&run.orchestrator) == *core_key {
                    core_total_routes += 1;
                    if !run.phase.is_terminal() {
                        core_active_routes += 1;
                        core_tps += run.effective_tps();
                    }
                }
            }
            for pod in graph.ordered_pods() {
                let belongs = graph
                    .pod_owning_cores(pod, &cores)
                    .iter()
                    .any(|(ck, _)| ck == core_key);
                if !belongs {
                    continue;
                }
                let (threads, combined_tps, _) = graph.pod_endpoint_stats(pod);
                if threads > 0 {
                    let weight = if combined_tps > 0.0 {
                        combined_tps as f32
                    } else {
                        threads as f32 * 25.0
                    };
                    active_shares.push((pod.color, weight.max(1.0)));
                }
            }
        } else {
            core_active_routes = agg.active_routes;
            core_total_routes = agg.total_routes;
            core_tps = agg.aggregate_tps;
            for pod in graph.ordered_pods() {
                let (threads, combined_tps, _) = graph.pod_endpoint_stats(pod);
                if threads > 0 {
                    let weight = if combined_tps > 0.0 {
                        combined_tps as f32
                    } else {
                        threads as f32 * 25.0
                    };
                    active_shares.push((pod.color, weight.max(1.0)));
                }
            }
        }

        let (status_text, status_col, is_active) = orchestrator_status_presentation(
            &core_orch.status,
            core_active_routes,
            state.mode,
            state.replay.playing,
        );
        let is_selected = matches!(&state.selection, Some(SwarmSelection::Core(k)) if k == core_key);
        let is_hovered = matches!(&state.hovered, HitTarget::Core(k) if k == core_key);

        let core_id = ui.make_id(("swarm_core_glass", core_idx, core_key.as_str()));
        let mut g = Glass::new(core_rect, corner, card_mat).presence(focus_alpha);
        if is_active || is_selected || is_hovered {
            let strength = if is_selected {
                0.62
            } else if is_active {
                0.26 + breathe * 0.14
            } else {
                0.24
            };
            g = g.glow(core_rect.center(), strength * focus_alpha);
        }
        ui.ctx.prepare_glass(core_id, &mut g, false);

        let standby_colors: Vec<Color> = if active_shares.is_empty() {
            collect_fleet_dock_entries(graph, live.snapshot.as_ref(), None)
                .into_iter()
                .filter(|e| e.online)
                .take(8)
                .map(|e| e.color)
                .collect()
        } else {
            Vec::new()
        };

        {
            let mut p = ui.ctx.painter(ui.layer, clip);
            p.opacity = focus_alpha;
            p.glass(&g);

            let c = core_rect.center();
            let ring_r = core_rect.width() * 0.52 + 6.5 * z;
            let ring_w = (2.8 * z).max(1.4);
            let is_antigravity_core = core_brand == EndpointBrand::Antigravity;

            if is_antigravity_core {
                let wave_speed = if is_active || !active_shares.is_empty() {
                    0.85
                } else {
                    0.35
                };
                let wave_phase = -FRAC_PI_2 + state.anim_time * wave_speed + core_idx as f32 * 0.9;
                let wave_alpha = if is_active || is_selected {
                    0.96
                } else {
                    0.68 + breathe * 0.18
                };
                let wave_r = if !active_shares.is_empty() {
                    ring_r - 2.6 * z
                } else {
                    ring_r
                };
                draw_google_wave_ring(
                    &mut p,
                    c,
                    wave_r,
                    (2.3 * z).clamp(1.3, 3.4),
                    wave_phase,
                    wave_alpha,
                );
            } else {
                p.arc(
                    c,
                    ring_r,
                    (1.2 * z).max(0.8),
                    0.0,
                    TAU,
                    core_rim_col.alpha(if multi_core { 0.22 } else { 0.07 }),
                    core_rim_col.alpha(if multi_core { 0.22 } else { 0.07 }),
                );
            }

            if !active_shares.is_empty() {
                let share_r = if is_antigravity_core {
                    ring_r + 3.4 * z
                } else {
                    ring_r
                };
                let total_w: f32 = active_shares.iter().map(|(_, w)| *w).sum();
                let gap = if active_shares.len() > 1 { 0.075 } else { 0.0 };
                let usable_tau = (TAU - gap * active_shares.len() as f32).max(0.2);
                let mut cursor = -FRAC_PI_2;
                for &(col, w) in &active_shares {
                    let sweep = ((w / total_w.max(1e-3)) * usable_tau).max(0.08);
                    p.arc(
                        c,
                        share_r,
                        ring_w,
                        cursor,
                        sweep,
                        col.lerp(Color::WHITE, 0.16).alpha(0.92),
                        col.alpha(0.86),
                    );
                    cursor += sweep + gap;
                }
            } else if !is_antigravity_core {
                let idle_alpha = if is_active {
                    0.44 + breathe * 0.24
                } else {
                    0.32 + breathe * 0.18
                };
                let tick_count = if !standby_colors.is_empty() {
                    standby_colors.len()
                } else {
                    online_nodes.clamp(1, 8)
                };
                let tick_step = TAU / tick_count as f32;
                let tick_sweep = (0.24_f32).min(tick_step * 0.38);
                for i in 0..tick_count {
                    let start = -FRAC_PI_2 + i as f32 * tick_step - tick_sweep * 0.5;
                    let tick_col = if is_active {
                        status_col.alpha(idle_alpha)
                    } else if let Some(&c) = standby_colors.get(i) {
                        c.alpha(idle_alpha)
                    } else if accent.is_monochrome() {
                        core_rim_col.alpha(idle_alpha)
                    } else {
                        accent.accent_color().alpha(idle_alpha)
                    };
                    p.arc(
                        c,
                        ring_r,
                        (2.2 * z).max(1.2),
                        start,
                        tick_sweep,
                        tick_col,
                        tick_col,
                    );
                }
            }

            if core_idx == 0
                && let Some((pulse_t, pulse_col)) = graph.core_pulse
            {
                let t = pulse_t.clamp(0.0, 1.0);
                let wave_r = ring_r + ease_out_cubic(t) * 34.0 * z;
                let fade = (1.0 - t).powi(2);
                if fade > 0.02 {
                    p.arc(
                        c,
                        wave_r,
                        (3.6 * z).max(1.4),
                        0.0,
                        TAU,
                        pulse_col.alpha(0.18 * fade),
                        pulse_col.alpha(0.18 * fade),
                    );
                    p.arc(
                        c,
                        wave_r,
                        (1.3 * z).max(0.8),
                        0.0,
                        TAU,
                        pulse_col.lerp(Color::WHITE, 0.35).alpha(0.58 * fade),
                        pulse_col.lerp(Color::WHITE, 0.35).alpha(0.58 * fade),
                    );
                }
            }

            let border_col = if is_selected {
                core_rim_col.lerp(TEXT_PRIMARY, 0.30).alpha(0.95)
            } else if is_hovered {
                core_rim_col.lerp(TEXT_PRIMARY, 0.45).alpha(0.80)
            } else if multi_core {
                core_rim_col.alpha(if is_active { 0.72 } else { 0.46 })
            } else if is_active {
                core_rim_col.lerp(Color::WHITE, 0.40).alpha(0.52)
            } else {
                BORDER
            };
            p.stroke(
                core_rect,
                corner,
                if is_selected {
                    2.0
                } else if multi_core {
                    1.45
                } else {
                    1.1
                },
                border_col,
            );
        }

        let inner_clip = core_rect.shrink((8.0 * z).max(4.0)).intersect(clip);
        if !inner_clip.is_positive() || core_rect.width() < 54.0 {
            continue;
        }

        let (parsed_harness, parsed_ws) = split_orchestrator_id(&core_orch.name);
        let ws_opt = core_orch.workspace.clone().or(parsed_ws);
        let has_project_ws = ws_opt.is_some();

        // Always promote Project Folder (`FuzzerLLM`, `Local-AI-Dash`) to bold hero title
        // with the harness (`Antigravity`) as the clean badge underneath so titles stay
        // consistent whether 1 or 2+ project tabs are awake (and never duplicate `Antigravity`
        // under `Antigravity`).
        let (name_text, orch_tag) = if let Some(ref ws) = ws_opt {
            (
                truncate_chars(ws, 14),
                Some(truncate_chars(&parsed_harness, 14)),
            )
        } else {
            format_core_orchestrator_title(&core_orch.name)
        };
        let chat_count = core_orch.active_sessions.len();
        let meta_badge: Option<String> = match (has_project_ws.then_some(parsed_harness.as_str()), chat_count >= 2) {
            (Some(h), true) => Some(format!("{} · {chat_count} chats", truncate_chars(h, 11))),
            (Some(h), false) => Some(truncate_chars(h, 16)),
            (None, true) => Some(format!("{chat_count} chats")),
            (None, false) => None,
        };

        let peer_count = live.swarm_connected_peers.len();
        let sub_line = if let Some(ref goal) = core_orch.goal
            && !goal.trim().is_empty()
            && (is_active || state.mode == SwarmMode::Replay)
        {
            truncate_chars(goal.trim(), 34)
        } else if peer_count > 0 && !multi_core {
            format!(
                "{online_nodes} nodes online · {peer_count} peer{}",
                if peer_count == 1 { "" } else { "s" }
            )
        } else if let Some(tag) = orch_tag
            && !has_project_ws
        {
            format!(
                "{tag} · {online_nodes} node{}",
                if online_nodes == 1 { "" } else { "s" }
            )
        } else {
            format!(
                "{online_nodes} node{} online",
                if online_nodes == 1 { "" } else { "s" }
            )
        };

        let footer_text = if core_active_routes > 0 {
            format!(
                "{core_active_routes} route{} · {}",
                if core_active_routes == 1 { "" } else { "s" },
                format_compact_tps(core_tps)
            )
        } else if core_total_routes > 0 {
            format!("{core_total_routes} recent · ready")
        } else {
            "Listening on fleet".to_string()
        };

        let status_st = TextStyle::new((9.0 * z).clamp(7.5, 13.0))
            .weight(Weight::Semibold)
            .mono();
        let name_st = TextStyle::new((13.4 * z).clamp(9.2, 20.0)).weight(Weight::Bold);
        let badge_st = TextStyle::new((8.2 * z).clamp(6.8, 11.2))
            .weight(Weight::Semibold)
            .mono();
        let sub_st = TextStyle::new((9.4 * z).clamp(7.5, 13.0))
            .wrap((core_rect.width() - 26.0 * z).max(40.0))
            .align(TextAlign::Center);
        let foot_st = TextStyle::new((9.0 * z).clamp(6.4, 13.0))
            .weight(Weight::Semibold)
            .mono();

        let status_lay = ui.layout_text(status_text, &status_st);
        let name_lay = ui.layout_text(&name_text, &name_st);
        let meta_lay = meta_badge.as_deref().map(|m| ui.layout_text(m, &badge_st));
        let sub_lay = ui.layout_text(&sub_line, &sub_st);
        let mut foot_lay = ui.layout_text(&footer_text, &foot_st);
        let max_foot_w = (core_rect.width() * 0.76).max(32.0);
        if foot_lay.size.x > max_foot_w && core_active_routes > 0 {
            let compact_foot = format!(
                "{core_active_routes} · {}",
                format_compact_tps(core_tps)
            );
            foot_lay = ui.layout_text(&compact_foot, &foot_st);
        }
        let mono_ch: String = core_orch
            .name
            .chars()
            .next()
            .unwrap_or('O')
            .to_ascii_uppercase()
            .to_string();
        let mono_lay = (core_brand == EndpointBrand::Generic && core_brand_tex.is_none()).then(|| {
            ui.layout_text(
                &mono_ch,
                &TextStyle::new((9.0 * z).clamp(7.0, 12.0)).weight(Weight::Bold),
            )
        });

        let mut p = ui.ctx.painter(ui.layer, inner_clip);
        p.opacity = focus_alpha;
        let cx = core_rect.center().x;

        let pill_w = status_lay.size.x + 20.0 * z;
        let pill_h = (17.0 * z).clamp(12.0, 22.0);
        let pill_y = core_rect.min.y + 15.0 * z;
        let pill_rect =
            Rect::from_center_size(vec2(cx, pill_y + pill_h * 0.5), vec2(pill_w, pill_h));
        p.fill(pill_rect, Corner::Capsule, BG_BLACK.alpha(0.76));
        p.stroke(pill_rect, Corner::Capsule, 1.0, status_col.alpha(0.45));
        let dot_r = (3.0 * z).clamp(2.0, 4.5);
        let dot_pos = vec2(pill_rect.min.x + 8.0 * z, pill_rect.center().y);
        p.fill(
            Rect::from_center_size(dot_pos, Vec2::splat(dot_r * 2.0)),
            Corner::Capsule,
            status_col,
        );
        p.text(
            vec2(
                dot_pos.x + 5.5 * z,
                pill_rect.center().y - status_lay.size.y * 0.5,
            ),
            &status_lay,
            if is_active { TEXT_PRIMARY } else { TEXT_SECONDARY },
        );

        // Real full-color harness logo medallion + Hero Title centered cleanly
        let emb_r = (8.8 * z).clamp(5.4, 12.0);
        let max_row_w = (core_rect.width() - 22.0 * z).max(40.0);
        let row_w = (emb_r * 2.0 + 5.5 * z + name_lay.size.x).min(max_row_w);
        let name_y = pill_rect.max.y + 8.0 * z;
        let row_cy = name_y + name_lay.size.y * 0.5;
        let start_x = cx - row_w * 0.5;
        draw_brand_emblem(
            &mut p,
            vec2(start_x + emb_r, row_cy),
            emb_r,
            core_brand,
            core_brand_tex,
            core_rim_col,
            mono_lay.as_ref(),
        );
        p.text(
            vec2(start_x + emb_r * 2.0 + 5.5 * z, name_y),
            &name_lay,
            TEXT_PRIMARY,
        );

        let mut cursor_y = name_y + name_lay.size.y + 4.5 * z;
        if let Some(ref ml) = meta_lay {
            let mh = (14.5 * z).clamp(11.0, 19.0);
            let mw = (ml.size.x + 12.0 * z).min(core_rect.width() - 26.0 * z);
            let mr = Rect::from_center_size(vec2(cx, cursor_y + mh * 0.5), vec2(mw, mh));
            p.fill(mr, Corner::Capsule, BG_BLACK.lerp(core_rim_col, 0.16).alpha(0.84));
            p.stroke(mr, Corner::Capsule, 0.9, core_rim_col.alpha(0.62));
            p.text_centered(mr, ml, core_rim_col.lerp(TEXT_PRIMARY, 0.45), 1.0);
            cursor_y = mr.max.y + 4.0 * z;
        }

        let foot_y = core_rect.max.y - 24.0 * z - foot_lay.size.y * 0.5;
        let foot_col = if core_active_routes > 0 {
            DOT_OK
        } else {
            TEXT_MUTED
        };

        let sub_max_y = foot_y - 4.0 * z;
        if sub_max_y - cursor_y >= 10.0 {
            let old_clip = p.clip;
            p.clip = Rect {
                min: vec2(inner_clip.min.x, cursor_y),
                max: vec2(inner_clip.max.x, sub_max_y),
            }
            .intersect(inner_clip);
            p.text(
                vec2(cx - sub_lay.size.x * 0.5, cursor_y),
                &sub_lay,
                TEXT_SECONDARY,
            );
            p.clip = old_clip;
        }

        p.text(vec2(cx - foot_lay.size.x * 0.5, foot_y), &foot_lay, foot_col);
    }
}

// ---------------------------------------------------------------------------
// Pass 3 + 4B: Ring 1 Endpoint Pods (Brand Emblems + Thermal Micro-Footer)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn draw_endpoint_pods(
    ui: &mut Ui,
    clip: Rect,
    viewport_center: Vec2,
    card_mat: Material,
    accent: AccentPreset,
    brands: &BrandTextureAtlas,
    state: &SwarmCanvasState,
    graph: &SwarmGraph,
    live: &LiveDataState,
    wires: &[ComputedWireGeom],
) {
    let z = state.camera.zoom;
    let cores = graph.active_cores();

    for pod in graph.ordered_pods() {
        let owners = graph.pod_owning_cores(pod, &cores);
        let focus_dim = state
            .focused_core_key
            .as_deref()
            .map(|fk| {
                if owners.iter().any(|(ck, _)| ck == fk) {
                    1.0
                } else {
                    0.18
                }
            })
            .unwrap_or(1.0);
        let presence = (ease_out_cubic(pod.spawn_t) * pod.fade_t * focus_dim).clamp(0.0, 1.0);
        if presence <= 0.02 {
            continue;
        }
        let scale = lerp(0.84, 1.0, ease_out_cubic(pod.spawn_t));
        let pod_rect = state
            .camera
            .world_rect_to_screen(pod.pos, POD_SIZE * scale, viewport_center);
        if !pod_rect.expand(28.0).intersects(&clip) {
            continue;
        }

        let run = graph.runs.get(&pod.primary_run_id);
        let (active_threads, combined_tps, active_phase) = graph.pod_endpoint_stats(pod);
        let phase = if active_threads > 0 {
            active_phase
        } else {
            run.map(|r| r.phase).unwrap_or(SwarmPhase::Done)
        };
        let tps = if combined_tps > 0.0 {
            combined_tps
        } else {
            run.map(SwarmRun::effective_tps).unwrap_or(0.0)
        };
        let tokens = run
            .map(|r| r.effective_completion_tokens().max(r.reasoning_tokens))
            .unwrap_or(0);
        let node_col = pod.color;
        let phase_col = phase_primary_color(phase, accent);
        let arc_col = match phase {
            SwarmPhase::Error => DOT_BAD,
            SwarmPhase::Thinking => node_col.lerp(SEMANTIC_PURPLE, 0.45),
            SwarmPhase::Done => DOT_OK.lerp(node_col, 0.25),
            _ => node_col,
        };

        let (footer_str, thermal_warn) =
            pod_micro_footer(&pod.node, pod.brand, live.snapshot.as_ref());

        let is_selected = matches!(&state.selection, Some(SwarmSelection::Pod(id)) if id == &pod.id);
        let dock_linked = state
            .hovered_dock_node
            .as_deref()
            .is_some_and(|k| k == pod.node.trim().to_ascii_lowercase());
        let is_hovered =
            matches!(&state.hovered, HitTarget::Pod(id) if id == &pod.id) || dock_linked;

        let petal_count = graph
            .petals
            .values()
            .filter(|pt| {
                pt.endpoint_id == pod.id
                    || matches!(&pt.parent, PetalParent::Pod(ep) if ep == &pod.id)
            })
            .count();

        let entry_port = wires
            .iter()
            .find(|w| w.request_id == pod.primary_run_id)
            .map(|w| w.p3_screen)
            .unwrap_or_else(|| pod_rect.center());

        let corner = Corner::Radius((16.0 * z).clamp(8.0, 22.0));
        let pod_id = ui.make_id(("swarm_pod_glass", &pod.id));
        let glow_strength = if is_selected {
            0.78
        } else if dock_linked {
            0.70
        } else if !phase.is_terminal() {
            0.52 + pod.flash_t * 0.34
        } else {
            0.16 + pod.flash_t * 0.40
        };

        let mut pod_mat = card_mat;
        if !ui.ctx.theme.reduce_transparency {
            let tint_col = pod.brand.card_glass_tint(node_col);
            pod_mat.tint = Some(tint_col.alpha(if pod.brand == EndpointBrand::Kimi {
                0.86
            } else {
                0.78
            }));
        }

        let mut g = Glass::new(pod_rect, corner, pod_mat)
            .presence(presence)
            .glow(entry_port, glow_strength);
        ui.ctx.prepare_glass(pod_id, &mut g, false);

        {
            let mut p = ui.ctx.painter(ui.layer, clip);
            p.opacity = presence;
            p.glass(&g);

            let rim_tint = if thermal_warn { DOT_WARN } else { node_col };
            let hi_tint = if thermal_warn {
                DOT_WARN
            } else {
                pod.brand.highlight_color(node_col)
            };

            // Subtle outer vendor halo so Kimi (cobalt black-blue), Claude (orange), and
            // Local hardware nodes (emerald/orchid/coral/lime) are immediately unmistakable.
            if !phase.is_terminal() || is_selected || is_hovered {
                p.stroke(
                    pod_rect.expand((1.3 * z).clamp(0.8, 2.0)),
                    corner,
                    (2.8 * z).clamp(1.6, 3.6),
                    rim_tint.alpha(if is_selected { 0.30 } else { 0.20 }),
                );
            }

            let bar_inset = (14.0 * z).clamp(6.0, 20.0);
            if pod_rect.width() > bar_inset * 2.0 + 16.0 {
                let top_y = pod_rect.min.y + 1.4;
                let bar_w = (2.2 * z).clamp(1.3, 2.8);
                let bar_alpha = if !phase.is_terminal() || is_selected || thermal_warn {
                    0.94
                } else {
                    0.54
                };
                if !thermal_warn
                    && matches!(pod.brand, EndpointBrand::Gemini | EndpointBrand::Antigravity)
                {
                    draw_google_wave_bar(
                        &mut p,
                        pod_rect.min.x + bar_inset,
                        pod_rect.max.x - bar_inset,
                        top_y,
                        bar_w,
                        state.anim_time * 0.25,
                        bar_alpha,
                    );
                } else {
                    // Dual-tone vendor highlight sheen across the top glass edge
                    let x0 = pod_rect.min.x + bar_inset;
                    let x1 = pod_rect.max.x - bar_inset;
                    let xm = (x0 + x1) * 0.5;
                    p.line(vec2(x0, top_y), vec2(xm, top_y), bar_w, rim_tint.alpha(bar_alpha));
                    p.line(vec2(xm, top_y), vec2(x1, top_y), bar_w, hi_tint.alpha(bar_alpha));
                }
            }

            let stroke_col = if thermal_warn {
                DOT_WARN.alpha(0.92)
            } else if is_selected {
                hi_tint.lerp(TEXT_PRIMARY, 0.22).alpha(0.98)
            } else if is_hovered {
                hi_tint.alpha(0.90)
            } else if phase == SwarmPhase::Error {
                DOT_BAD.alpha(0.76)
            } else if !phase.is_terminal() {
                node_col.lerp(hi_tint, 0.20).alpha(0.82 + pod.flash_t * 0.16)
            } else {
                node_col.alpha(0.50)
            };
            p.stroke(
                pod_rect,
                corner,
                if is_selected || thermal_warn {
                    2.0
                } else if !phase.is_terminal() {
                    1.55
                } else {
                    1.25
                },
                stroke_col,
            );
        }

        let pad = (10.0 * z).clamp(4.0, 14.0);
        let inner = pod_rect.shrink(pad);
        let inner_clip = inner.intersect(clip);
        if !inner_clip.is_positive() || inner.width() < 56.0 {
            continue;
        }

        let node_badge = format!("[{}]", truncate_chars(&pod.node.to_ascii_uppercase(), 8));
        let model_label = truncate_chars(&pod.model, 15);
        let phase_label = phase.label();
        let tps_label = if tps > 0.0 {
            format_compact_tps(tps)
        } else if phase == SwarmPhase::Prompting {
            "prefill".to_string()
        } else {
            "—".to_string()
        };
        let tok_label = if tokens > 0 {
            format!("{tokens}t")
        } else {
            String::new()
        };
        let has_cross_endpoint_child = graph.petals.values().any(|pt| {
            matches!(&pt.parent, PetalParent::Pod(ep) if ep == &pod.id) && pt.endpoint_id != pod.id
        });
        let sub_badge = if owners.len() >= 2 {
            format!("SHARED · {}", owners.len())
        } else if has_cross_endpoint_child {
            format!("SUB-ORCH · +{petal_count}")
        } else if petal_count > 0 {
            format!("+{petal_count} sub")
        } else {
            String::new()
        };

        let prev_font_sz = (9.2 * z).clamp(7.5, 12.2);
        let prev_cols = (((inner.width() - 12.0 * z) / (prev_font_sz * 0.62)).floor() as usize)
            .clamp(12, 32);
        let (preview_lines, preview_col) = run_rolling_preview(run, 3, prev_cols);

        let badge_st = TextStyle::new((8.8 * z).clamp(7.0, 11.8))
            .weight(Weight::Semibold)
            .mono();
        let title_st = TextStyle::new((11.2 * z).clamp(8.5, 15.5)).weight(Weight::Semibold);
        let phase_st = TextStyle::new((8.6 * z).clamp(7.0, 11.2))
            .weight(Weight::Semibold)
            .mono();
        let meta_st = TextStyle::new((9.0 * z).clamp(7.4, 12.0))
            .weight(Weight::Medium)
            .mono();
        let prev_st = TextStyle::new(prev_font_sz).mono();
        let foot_st = TextStyle::new((8.4 * z).clamp(6.8, 11.2))
            .weight(Weight::Medium)
            .mono();
        let mono_char_st = TextStyle::new((8.4 * z).clamp(6.8, 11.0)).weight(Weight::Bold);

        let node_lay = ui.layout_text(&node_badge, &badge_st);
        let model_lay = ui.layout_text(&model_label, &title_st);
        let phase_lay = ui.layout_text(phase_label, &phase_st);
        let tps_lay = ui.layout_text(&tps_label, &meta_st);
        let tok_lay = (!tok_label.is_empty()).then(|| ui.layout_text(&tok_label, &meta_st));
        let sub_lay = (!sub_badge.is_empty()).then(|| ui.layout_text(&sub_badge, &badge_st));
        let foot_lay = ui.layout_text(&footer_str, &foot_st);
        let monogram_str: String = pod
            .node
            .chars()
            .next()
            .unwrap_or('E')
            .to_ascii_uppercase()
            .to_string();
        let mono_lay = (pod.brand == EndpointBrand::Generic)
            .then(|| ui.layout_text(&monogram_str, &mono_char_st));

        let arc_txt = if phase == SwarmPhase::Prompting {
            let secs = run
                .map(|r| r.started_instant.elapsed().as_secs_f32())
                .unwrap_or(0.0);
            format!("{secs:.1}s")
        } else if tps >= 1.0 {
            format!("{tps:.0}")
        } else {
            String::new()
        };
        let arc_font_sz = if arc_txt.len() >= 3 {
            (6.8 * z).clamp(5.8, 9.6)
        } else {
            (7.8 * z).clamp(6.5, 11.0)
        };
        let arc_num_fit_st = TextStyle::new(arc_font_sz).weight(Weight::Bold).mono();
        let arc_lay = (!arc_txt.is_empty()).then(|| ui.layout_text(&arc_txt, &arc_num_fit_st));
        let prev_lays: Vec<_> = preview_lines
            .iter()
            .map(|l| ui.layout_text(l, &prev_st))
            .collect();

        let pod_elapsed_s = run
            .map(|r| r.started_instant.elapsed().as_secs_f32())
            .unwrap_or(0.0);
        let pod_think_ratio = run
            .map(|r| {
                let th = r.reasoning_tokens as f32;
                let tot = r.effective_completion_tokens().max(r.reasoning_tokens) as f32;
                if tot > 0.0 {
                    (th / tot).clamp(0.0, 1.0)
                } else if r.phase == SwarmPhase::Thinking {
                    1.0
                } else {
                    0.0
                }
            })
            .unwrap_or(0.0);
        let pod_exit_dur = if phase == SwarmPhase::Error {
            LIVE_ERROR_EXIT_SECS
        } else {
            LIVE_EXIT_FADE_SECS
        };
        let pod_cooldown_rem = (1.0 - pod.cooldown_elapsed / pod_exit_dur).clamp(0.0, 1.0);

        let mut p = ui.ctx.painter(ui.layer, inner_clip);
        p.opacity = presence;

        // Top row: Brand Emblem Medallion + [node] badge + model name + GPU TPS Ring
        let arc_r = (13.3 * z).clamp(8.2, 18.5);
        let arc_center = vec2(inner.max.x - arc_r - 1.0, inner.min.y + arc_r + 1.0);

        let remote_url = live.snapshot.as_ref().and_then(|s| {
            s.remote_nodes
                .iter()
                .find(|rn| rn.name.eq_ignore_ascii_case(&pod.node))
                .map(|rn| rn.url.as_str())
        });
        let pod_brand_tex = brands.image_for(&pod.node, &pod.model, remote_url, Some(pod.backend));
        let emb_r = (8.8 * z).clamp(5.8, 12.2);
        let emb_center = vec2(inner.min.x + emb_r, inner.min.y + emb_r + 1.0);
        draw_brand_emblem(
            &mut p,
            emb_center,
            emb_r,
            pod.brand,
            pod_brand_tex,
            node_col,
            mono_lay.as_ref(),
        );

        let nb_w = node_lay.size.x + 7.0 * z;
        let nb_h = (16.0 * z).clamp(11.0, 21.0);
        let nb_rect = Rect::from_min_size(
            vec2(emb_center.x + emb_r + 4.5 * z, emb_center.y - nb_h * 0.5),
            vec2(nb_w, nb_h),
        );
        p.fill(
            nb_rect,
            Corner::Radius(4.5 * z),
            BG_BLACK.lerp(node_col, 0.14).alpha(0.84),
        );
        p.stroke(nb_rect, Corner::Radius(4.5 * z), 1.0, node_col.alpha(0.75));
        p.text_centered(nb_rect, &node_lay, node_col.lerp(TEXT_PRIMARY, 0.38), 1.0);

        let model_x = nb_rect.max.x + 5.0 * z;
        let model_max_x = arc_center.x - arc_r - 5.0 * z;
        if model_max_x > model_x + 14.0 {
            let model_clip = Rect {
                min: vec2(model_x, inner.min.y),
                max: vec2(model_max_x, inner.min.y + 22.0 * z),
            }
            .intersect(inner_clip);
            let old_clip = p.clip;
            p.clip = model_clip;
            p.text(
                vec2(model_x, nb_rect.center().y - model_lay.size.y * 0.5),
                &model_lay,
                TEXT_PRIMARY,
            );
            p.clip = old_clip;
        }

        draw_tps_phase_arc(
            &mut p,
            arc_center,
            arc_r,
            (2.6 * z).clamp(1.5, 3.6),
            phase,
            tps,
            pod_elapsed_s,
            pod_think_ratio,
            pod_cooldown_rem,
            arc_col,
            arc_lay.as_ref(),
        );

        // Status row
        let row2_y = inner.min.y + (26.0 * z).max(nb_h + 6.0 * z);
        let ph_h = (16.0 * z).clamp(11.5, 20.5);
        let ph_w = phase_lay.size.x + 15.0 * z;
        let ph_rect = Rect::from_min_size(vec2(inner.min.x, row2_y), vec2(ph_w, ph_h));
        p.fill(ph_rect, Corner::Capsule, BG_BLACK.alpha(0.75));
        p.stroke(ph_rect, Corner::Capsule, 1.0, phase_col.alpha(0.55));
        let dot_c = vec2(ph_rect.min.x + 6.5 * z, ph_rect.center().y);
        p.fill(
            Rect::from_center_size(dot_c, Vec2::splat((4.8 * z).clamp(3.0, 6.2))),
            Corner::Capsule,
            phase_col,
        );
        p.text(
            vec2(
                dot_c.x + 4.5 * z,
                ph_rect.center().y - phase_lay.size.y * 0.5,
            ),
            &phase_lay,
            TEXT_PRIMARY,
        );

        let sub_reserved = sub_lay
            .as_ref()
            .map(|sl| sl.size.x + 13.0 * z)
            .unwrap_or(0.0);
        let row2_right_limit = inner.max.x - sub_reserved;
        let mut sx = ph_rect.max.x + 5.5 * z;
        let cy2 = ph_rect.center().y;
        if sx + tps_lay.size.x <= row2_right_limit + 2.0 {
            p.text(
                vec2(sx, cy2 - tps_lay.size.y * 0.5),
                &tps_lay,
                if tps > 0.0 { DOT_OK } else { TEXT_MUTED },
            );
            sx += tps_lay.size.x + 5.0 * z;
            if let Some(ref tl) = tok_lay
                && sx + tl.size.x <= row2_right_limit
            {
                p.text(vec2(sx, cy2 - tl.size.y * 0.5), tl, TEXT_MUTED);
            }
        }
        if let Some(ref sl) = sub_lay {
            let sw = sl.size.x + 10.0 * z;
            let sx_pill = inner.max.x - sw;
            // Guard against overlapping the phase pill (`STREAMING` / `THINKING`) when zoomed out!
            if sx_pill >= ph_rect.max.x + 3.0 {
                let sr = Rect::from_min_size(vec2(sx_pill, row2_y), vec2(sw, ph_h));
                p.fill(sr, Corner::Capsule, node_col.alpha(0.20));
                p.stroke(sr, Corner::Capsule, 1.0, node_col.alpha(0.68));
                p.text_centered(sr, sl, node_col.lerp(TEXT_PRIMARY, 0.55), 1.0);
            }
        }

        // Micro-footer reserved strictly at bottom (ZERO overlap with rolling preview!)
        let foot_h = (foot_lay.size.y + 4.0 * z).clamp(11.0, 18.0);
        let foot_y = inner.max.y - foot_lay.size.y;
        let prev_top = ph_rect.max.y + 5.5 * z;
        let prev_bottom = (inner.max.y - foot_h - 3.5 * z).max(prev_top);
        let prev_rect = Rect {
            min: vec2(inner.min.x, prev_top),
            max: vec2(inner.max.x, prev_bottom),
        };
        if prev_rect.height() >= 14.0 {
            p.fill(prev_rect, Corner::Radius(6.5 * z), BG_BLACK.alpha(0.56));
            p.stroke(prev_rect, Corner::Radius(6.5 * z), 1.0, BORDER_SUBTLE);

            let text_clip = prev_rect.shrink((4.0 * z).max(2.0)).intersect(inner_clip);
            if text_clip.is_positive() {
                let old_clip = p.clip;
                p.clip = text_clip;
                let line_step = (12.2 * z).clamp(9.2, 16.0);
                let mut ly = text_clip.min.y + 0.5;
                for lay in &prev_lays {
                    if ly + 6.0 > text_clip.max.y {
                        break;
                    }
                    p.text(vec2(text_clip.min.x + 2.0, ly), lay, preview_col);
                    ly += line_step;
                }
                p.clip = old_clip;
            }
        }

        // Bottom 1-line GPU Thermal / Power / VRAM / Remote / CLOUD · BYOK micro-footer
        let foot_col = if thermal_warn {
            DOT_WARN
        } else if pod.brand.is_cloud_vendor() {
            node_col.lerp(TEXT_SECONDARY, 0.45)
        } else {
            TEXT_MUTED
        };
        let foot_dot_r = (2.2 * z).clamp(1.5, 3.0);
        let foot_dot_c = vec2(inner.min.x + foot_dot_r + 1.0, foot_y + foot_lay.size.y * 0.5);
        p.fill(
            Rect::from_center_size(foot_dot_c, Vec2::splat(foot_dot_r * 2.0)),
            Corner::Capsule,
            if thermal_warn {
                DOT_WARN
            } else {
                node_col.alpha(0.75)
            },
        );
        let foot_text_x = foot_dot_c.x + foot_dot_r + 4.5 * z;
        p.text(vec2(foot_text_x, foot_y), &foot_lay, foot_col);

        // Right-aligned live per-endpoint ECG throughput sparkline (strictly bounded to free space)
        let spark_avail = inner.max.x - (foot_text_x + foot_lay.size.x + 8.0 * z);
        if spark_avail >= 26.0 * z && pod.tps_history.len() >= 2 {
            let sw = spark_avail.clamp(26.0 * z, 54.0 * z);
            let sh = (10.5 * z).clamp(7.0, 13.0);
            let spark_rect = Rect::from_min_size(
                vec2(inner.max.x - sw, foot_y + foot_lay.size.y * 0.5 - sh * 0.5),
                vec2(sw, sh),
            );
            draw_tps_sparkline(
                &mut p,
                spark_rect,
                &pod.tps_history,
                arc_col,
                !phase.is_terminal(),
            );
        }
    }
}

/// Pure-vector Apple Dark OLED ECG throughput sparkline (`tok/s` history).
/// Draws a subtle baseline, translucent area stems, soft bloom stroke, crisp bright line,
/// and a glowing live endpoint marker when active.
fn draw_tps_sparkline(
    p: &mut Painter<'_>,
    rect: Rect,
    samples: &VecDeque<f32>,
    color: Color,
    active: bool,
) {
    if rect.width() < 10.0 || rect.height() < 5.0 || samples.len() < 2 {
        return;
    }
    let max_val = samples
        .iter()
        .copied()
        .fold(0.0_f32, f32::max);
    let baseline_y = rect.max.y - 1.0;
    p.line(
        vec2(rect.min.x, baseline_y),
        vec2(rect.max.x, baseline_y),
        0.75,
        color.alpha(0.16),
    );
    if max_val <= 0.5 {
        return;
    }

    let scale_max = (max_val * 1.12).max(20.0);
    let n = samples.len();
    let step_x = rect.width() / (n - 1) as f32;
    let usable_h = (rect.height() - 2.5).max(2.0);
    let mut prev_pt: Option<Vec2> = None;
    let mut last_pt = vec2(rect.min.x, baseline_y);

    for (i, &val) in samples.iter().enumerate() {
        let frac_x = i as f32 / (n - 1) as f32;
        let norm = (val.max(0.0) / scale_max).clamp(0.0, 1.0);
        let pt = vec2(
            rect.min.x + i as f32 * step_x,
            baseline_y - norm * usable_h,
        );
        // Gentle tail fade on oldest samples so waveform dissolves cleanly into dark glass
        let tail_fade = (0.35 + 0.65 * frac_x).clamp(0.35, 1.0);

        if norm > 0.03 {
            p.line(
                pt,
                vec2(pt.x, baseline_y),
                (step_x * 0.85).clamp(1.0, 3.0),
                color.alpha(0.11 * tail_fade),
            );
        }
        if let Some(a) = prev_pt {
            p.line(a, pt, 2.4, color.alpha(0.24 * tail_fade));
            p.line(
                a,
                pt,
                1.2,
                color.lerp(TEXT_PRIMARY, 0.28).alpha(0.90 * tail_fade),
            );
        }
        prev_pt = Some(pt);
        last_pt = pt;
    }

    if active {
        p.fill(
            Rect::from_center_size(last_pt, Vec2::splat(5.0)),
            Corner::Capsule,
            color.alpha(0.30),
        );
        p.fill(
            Rect::from_center_size(last_pt, Vec2::splat(2.6)),
            Corner::Capsule,
            color.lerp(Color::WHITE, 0.45),
        );
    }
}

// ---------------------------------------------------------------------------
// Pass 3 + 4C: Ring 2 Branching Subagent / Worker Petals
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn draw_subagent_petals(
    ui: &mut Ui,
    clip: Rect,
    viewport_center: Vec2,
    card_mat: Material,
    accent: AccentPreset,
    brands: &BrandTextureAtlas,
    state: &SwarmCanvasState,
    graph: &SwarmGraph,
    wires: &[ComputedWireGeom],
) {
    let z = state.camera.zoom;

    for petal in graph.ordered_petals() {
        let run = graph.runs.get(&petal.request_id);
        let focus_dim = state
            .focused_core_key
            .as_deref()
            .map(|fk| {
                if run.is_some_and(|r| SwarmGraph::normalize_orch_key(&r.orchestrator) == fk) {
                    1.0
                } else {
                    0.18
                }
            })
            .unwrap_or(1.0);
        let presence = (ease_out_cubic(petal.spawn_t) * petal.fade_t * focus_dim).clamp(0.0, 1.0);
        if presence <= 0.02 {
            continue;
        }
        let scale = lerp(0.80, 1.0, ease_out_cubic(petal.spawn_t));
        let petal_rect = state
            .camera
            .world_rect_to_screen(petal.pos, PETAL_SIZE * scale, viewport_center);
        if !petal_rect.expand(24.0).intersects(&clip) {
            continue;
        }

        let phase = run.map(|r| r.phase).unwrap_or(SwarmPhase::Done);
        let tps = run.map(SwarmRun::effective_tps).unwrap_or(0.0);
        let phase_col = phase_primary_color(phase, accent);
        let parent_col = graph
            .pods
            .get(&petal.endpoint_id)
            .map(|p| p.color)
            .or_else(|| run.map(|r| graph.lookup_node_color(&r.node, &r.model, r.backend)))
            .unwrap_or(phase_col);
        let petal_accent = if phase == SwarmPhase::Error {
            DOT_BAD
        } else {
            parent_col
        };

        let is_selected =
            matches!(&state.selection, Some(SwarmSelection::Petal(id)) if id == &petal.request_id);
        let is_hovered =
            matches!(&state.hovered, HitTarget::Petal(id) if id == &petal.request_id);

        let entry_port = wires
            .iter()
            .find(|w| w.request_id == petal.request_id)
            .map(|w| w.p3_screen)
            .unwrap_or_else(|| petal_rect.center());

        let corner = Corner::Radius((13.0 * z).clamp(7.0, 18.0));
        let glass_id = ui.make_id(("swarm_petal_glass", &petal.request_id));
        let glow_strength = if is_selected {
            0.72
        } else if !phase.is_terminal() {
            0.46 + petal.flash_t * 0.30
        } else {
            0.14 + petal.flash_t * 0.32
        };

        let petal_brand_early = run
            .map(|r| infer_endpoint_brand(&r.node, &r.model, r.backend, None, None))
            .or_else(|| graph.pods.get(&petal.endpoint_id).map(|p| p.brand))
            .unwrap_or(EndpointBrand::Generic);
        let petal_hi = petal_brand_early.highlight_color(petal_accent);
        let mut petal_mat = card_mat;
        if !ui.ctx.theme.reduce_transparency {
            let tint = petal_brand_early.card_glass_tint(petal_accent);
            petal_mat.tint = Some(tint.alpha(if petal_brand_early == EndpointBrand::Kimi {
                0.86
            } else {
                0.78
            }));
        }

        let mut g = Glass::new(petal_rect, corner, petal_mat)
            .presence(presence)
            .glow(entry_port, glow_strength);
        ui.ctx.prepare_glass(glass_id, &mut g, false);

        {
            let mut p = ui.ctx.painter(ui.layer, clip);
            p.opacity = presence;
            p.glass(&g);

            if !phase.is_terminal() || is_selected || is_hovered {
                p.stroke(
                    petal_rect.expand((1.1 * z).clamp(0.7, 1.8)),
                    corner,
                    (2.3 * z).clamp(1.4, 3.0),
                    petal_accent.alpha(if is_selected { 0.28 } else { 0.18 }),
                );
            }

            let bar_inset = (12.0 * z).clamp(5.0, 16.0);
            if petal_rect.width() > bar_inset * 2.0 + 12.0 {
                let top_y = petal_rect.min.y + 1.2;
                let bar_w = (1.8 * z).clamp(1.1, 2.4);
                let bar_a = if !phase.is_terminal() || is_selected {
                    0.88
                } else {
                    0.46
                };
                let x0 = petal_rect.min.x + bar_inset;
                let x1 = petal_rect.max.x - bar_inset;
                let xm = (x0 + x1) * 0.5;
                p.line(vec2(x0, top_y), vec2(xm, top_y), bar_w, petal_accent.alpha(bar_a));
                p.line(vec2(xm, top_y), vec2(x1, top_y), bar_w, petal_hi.alpha(bar_a));
            }

            let stroke_col = if is_selected {
                petal_hi.lerp(TEXT_PRIMARY, 0.25).alpha(0.98)
            } else if is_hovered {
                petal_hi.alpha(0.88)
            } else if !phase.is_terminal() {
                petal_accent.lerp(petal_hi, 0.18).alpha(0.76)
            } else {
                petal_accent.alpha(0.46)
            };
            p.stroke(
                petal_rect,
                corner,
                if is_selected {
                    1.8
                } else if !phase.is_terminal() {
                    1.4
                } else {
                    1.15
                },
                stroke_col,
            );
        }

        let pad = (8.0 * z).clamp(4.0, 12.0);
        let inner = petal_rect.shrink(pad);
        let inner_clip = inner.intersect(clip);
        if !inner_clip.is_positive() || inner.width() < 44.0 {
            continue;
        }

        let task_tag = run
            .and_then(|r| r.task_type.as_deref())
            .map(|t| truncate_chars(t, 10));
        let tps_str = if tps > 0.0 {
            format_compact_tps(tps)
        } else {
            phase.label().to_ascii_lowercase()
        };
        let prev_font_sz = (8.8 * z).clamp(7.2, 11.5);
        let prev_cols = (((inner.width() - 10.0 * z) / (prev_font_sz * 0.62)).floor() as usize)
            .clamp(10, 26);
        let (preview_lines, preview_col) = run_rolling_preview(run, 2, prev_cols);

        let lbl_st = TextStyle::new((10.5 * z).clamp(8.0, 14.0)).weight(Weight::Semibold);
        let tag_st = TextStyle::new((8.5 * z).clamp(7.0, 11.5))
            .weight(Weight::Medium)
            .mono();
        let prev_st = TextStyle::new(prev_font_sz).mono();

        let badge_lay = ui.layout_text(&petal.badge_label, &lbl_st);
        let task_lay = task_tag.as_deref().map(|t| ui.layout_text(t, &tag_st));
        let tps_lay = ui.layout_text(&tps_str, &tag_st);
        let prev_lays: Vec<_> = preview_lines
            .iter()
            .map(|l| ui.layout_text(l, &prev_st))
            .collect();

        let petal_elapsed_s = run
            .map(|r| r.started_instant.elapsed().as_secs_f32())
            .unwrap_or(0.0);
        let petal_think_ratio = run
            .map(|r| {
                let th = r.reasoning_tokens as f32;
                let tot = r.effective_completion_tokens().max(r.reasoning_tokens) as f32;
                if tot > 0.0 {
                    (th / tot).clamp(0.0, 1.0)
                } else if r.phase == SwarmPhase::Thinking {
                    1.0
                } else {
                    0.0
                }
            })
            .unwrap_or(0.0);
        let petal_exit_dur = if phase == SwarmPhase::Error {
            LIVE_ERROR_EXIT_SECS
        } else {
            LIVE_EXIT_FADE_SECS
        };
        let petal_cooldown_rem = (1.0 - petal.cooldown_elapsed / petal_exit_dur).clamp(0.0, 1.0);

        let petal_brand = run
            .map(|r| infer_endpoint_brand(&r.node, &r.model, r.backend, None, None))
            .or_else(|| graph.pods.get(&petal.endpoint_id).map(|p| p.brand))
            .unwrap_or(EndpointBrand::Generic);
        let petal_brand_col = petal_brand.vendor_color().unwrap_or(petal_accent);
        let petal_mono_ch: String = run
            .map(|r| r.node.as_str())
            .unwrap_or(&petal.badge_label)
            .chars()
            .next()
            .unwrap_or('S')
            .to_ascii_uppercase()
            .to_string();
        let petal_mono_lay = (petal_brand == EndpointBrand::Generic).then(|| {
            ui.layout_text(
                &petal_mono_ch,
                &TextStyle::new((8.0 * z).clamp(6.5, 11.0)).weight(Weight::Bold),
            )
        });

        let mut p = ui.ctx.painter(ui.layer, inner_clip);
        p.opacity = presence;

        let mini_r = (8.0 * z).clamp(5.5, 11.0);
        let mini_c = vec2(inner.max.x - mini_r - 1.0, inner.min.y + mini_r + 1.0);
        draw_tps_phase_arc(
            &mut p,
            mini_c,
            mini_r,
            (2.0 * z).clamp(1.2, 2.8),
            phase,
            tps,
            petal_elapsed_s,
            petal_think_ratio,
            petal_cooldown_rem,
            petal_brand_col,
            None,
        );

        let petal_brand_tex = run.and_then(|r| {
            brands.image_for(&r.node, &r.model, None, Some(r.backend))
        });
        let row1_cy = mini_c.y;
        let emb_r = (7.6 * z).clamp(5.0, 10.0);
        let emb_c = vec2(inner.min.x + emb_r, row1_cy);
        draw_brand_emblem(
            &mut p,
            emb_c,
            emb_r,
            petal_brand,
            petal_brand_tex,
            if phase == SwarmPhase::Error {
                DOT_BAD
            } else {
                petal_brand_col
            },
            petal_mono_lay.as_ref(),
        );
        let name_x = emb_c.x + emb_r + 4.5 * z;
        let name_max_x = (mini_c.x - mini_r - 4.0 * z).max(name_x + 12.0);
        {
            let old_clip = p.clip;
            p.clip = Rect {
                min: vec2(name_x, inner.min.y),
                max: vec2(name_max_x, inner.max.y),
            }
            .intersect(inner_clip);
            p.text(
                vec2(name_x, row1_cy - badge_lay.size.y * 0.5),
                &badge_lay,
                TEXT_PRIMARY,
            );
            p.clip = old_clip;
        }

        let row2_y = inner.min.y + (19.0 * z).max(mini_r * 2.0 + 3.0 * z);
        let mut mx = inner.min.x;
        if let Some(ref tl) = task_lay {
            p.text(vec2(mx, row2_y), tl, petal_accent.lerp(TEXT_PRIMARY, 0.45));
            mx += tl.size.x + 6.0 * z;
        }
        p.text(
            vec2(mx, row2_y),
            &tps_lay,
            if tps > 0.0 { DOT_OK } else { TEXT_SECONDARY },
        );

        let prev_top = row2_y + tps_lay.size.y + 4.0 * z;
        let prev_rect = Rect {
            min: vec2(inner.min.x, prev_top),
            max: inner.max,
        };
        if prev_rect.height() >= 12.0 {
            p.fill(prev_rect, Corner::Radius(5.5 * z), BG_BLACK.alpha(0.54));
            let text_clip = prev_rect.shrink((3.0 * z).max(1.5)).intersect(inner_clip);
            if text_clip.is_positive() {
                p.clip = text_clip;
                let step = (11.5 * z).clamp(8.5, 14.5);
                let mut ly = text_clip.min.y + 0.5;
                for lay in &prev_lays {
                    if ly + 5.0 > text_clip.max.y {
                        break;
                    }
                    p.text(vec2(text_clip.min.x + 1.5, ly), lay, preview_col);
                    ly += step;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Pass 4D: Context-Anchored Tool & Verify Sparks (~106×24pt Liquid Glass Pills)
// ---------------------------------------------------------------------------

fn draw_tool_sparks(
    ui: &mut Ui,
    clip: Rect,
    viewport_center: Vec2,
    glass_mat: Material,
    state: &SwarmCanvasState,
    graph: &SwarmGraph,
) {
    let z = state.camera.zoom;
    if z < 0.44 {
        return;
    }
    let pill_mat = swarm_pill_glass_material(glass_mat, ui.ctx.theme.reduce_transparency);
    let font_sz = (9.2 * z.clamp(0.76, 1.12)).clamp(7.5, 11.2);
    let st = TextStyle::new(font_sz).weight(Weight::Semibold).mono();

    let cores = graph.active_cores();
    for sp in graph.ordered_sparks() {
        let focus_dim = state
            .focused_core_key
            .as_deref()
            .map(|fk| match &sp.anchor {
                SparkAnchor::Core(ck) => {
                    if ck == fk { 1.0 } else { 0.18 }
                }
                SparkAnchor::Pod(ep) => {
                    if graph
                        .pods
                        .get(ep)
                        .is_some_and(|p| graph.pod_owning_cores(p, &cores).iter().any(|(ck, _)| ck == fk))
                    {
                        1.0
                    } else {
                        0.18
                    }
                }
                SparkAnchor::Petal(rid) => {
                    if graph
                        .runs
                        .get(rid)
                        .is_some_and(|r| SwarmGraph::normalize_orch_key(&r.orchestrator) == fk)
                    {
                        1.0
                    } else {
                        0.18
                    }
                }
            })
            .unwrap_or(1.0);
        let presence = (ease_out_cubic(sp.spawn_t) * sp.fade_t * focus_dim).clamp(0.0, 1.0);
        if presence <= 0.05 {
            continue;
        }
        let sc = lerp(0.84, 1.0, ease_out_cubic(sp.spawn_t));
        let sp_rect = state
            .camera
            .world_rect_to_screen(sp.pos, SPARK_SIZE * sc, viewport_center);
        if !sp_rect.expand(14.0).intersects(&clip) {
            continue;
        }

        let is_selected = matches!(&state.selection, Some(SwarmSelection::Spark(id)) if id == &sp.id);
        let is_hovered = matches!(&state.hovered, HitTarget::Spark(id) if id == &sp.id);
        let col = sp.kind.accent_color();
        let lay = ui.layout_text(&sp.label, &st);

        let mut mat = pill_mat;
        if !ui.ctx.theme.reduce_transparency {
            mat.tint = Some(BG_SURFACE.lerp(col, 0.14).alpha(0.84));
        }
        let id = ui.make_id(("swarm_spark_glass", &sp.id));
        let mut g = Glass::new(sp_rect, Corner::Capsule, mat).presence(presence);
        if is_selected || is_hovered {
            g = g.glow(sp_rect.center(), 0.65);
        }
        ui.ctx.prepare_glass(id, &mut g, false);

        let mut p = ui.ctx.painter(ui.layer, clip);
        p.opacity = presence;
        p.glass(&g);

        let stroke = if is_selected {
            col.lerp(TEXT_PRIMARY, 0.35).alpha(0.96)
        } else if is_hovered {
            BORDER_STRONG
        } else {
            col.alpha(0.58)
        };
        p.stroke(
            sp_rect,
            Corner::Capsule,
            if is_selected { 1.45 } else { 1.0 },
            stroke,
        );

        let dot_r = (2.6 * z.clamp(0.75, 1.15)).clamp(1.8, 3.4);
        let dot_x = sp_rect.min.x + 8.5 * z.clamp(0.75, 1.12);
        let cy = sp_rect.center().y;
        p.fill(
            Rect::from_center_size(vec2(dot_x, cy), Vec2::splat(dot_r * 2.0)),
            Corner::Capsule,
            col,
        );
        let tx = dot_x + dot_r + 4.5;
        let lbl_clip = Rect {
            min: vec2(tx, sp_rect.min.y),
            max: vec2(sp_rect.max.x - 5.0, sp_rect.max.y),
        }
        .intersect(clip);
        if lbl_clip.is_positive() {
            p.clip = lbl_clip;
            p.text(
                vec2(tx, cy - lay.size.y * 0.5),
                &lay,
                if is_selected || is_hovered {
                    TEXT_PRIMARY
                } else {
                    col.lerp(TEXT_PRIMARY, 0.55)
                },
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Pass 5: Clickable Mid-Wire Glass Pills
// ---------------------------------------------------------------------------

fn draw_wire_pills(
    ui: &mut Ui,
    clip: Rect,
    glass_mat: Material,
    accent: AccentPreset,
    wires: &[ComputedWireGeom],
    anims: &HashMap<String, WireAnimState>,
    zoom: f32,
) {
    if zoom < 0.48 {
        return;
    }
    let pill_mat = swarm_pill_glass_material(glass_mat, ui.ctx.theme.reduce_transparency);
    let font_sz = (9.5 * zoom.clamp(0.76, 1.12)).clamp(7.8, 11.5);
    let st = TextStyle::new(font_sz).weight(Weight::Semibold).mono();

    for w in wires {
        if w.alpha <= 0.12 || !w.pill_rect.is_positive() || !w.pill_rect.intersects(&clip) {
            continue;
        }
        let packet_in_flight = anims
            .get(&w.request_id)
            .and_then(|a| a.prompt_packet.as_ref())
            .is_some();
        let wire_still_deploying = anims
            .get(&w.request_id)
            .is_some_and(|a| a.travel_t < 0.92);
        if packet_in_flight || wire_still_deploying {
            continue;
        }
        let col = if w.phase == SwarmPhase::Error {
            DOT_BAD
        } else {
            w.node_color.lerp(phase_primary_color(w.phase, accent), 0.25)
        };
        let lay = ui.layout_text(&w.pill_label, &st);
        let id = ui.make_id(("swarm_wire_pill", &w.wire_key));
        let mut g = Glass::new(w.pill_rect, Corner::Capsule, pill_mat).presence(w.alpha);
        if w.is_selected || w.is_hovered {
            g = g.glow(w.pill_rect.center(), 0.62);
        }
        ui.ctx.prepare_glass(id, &mut g, false);

        let mut p = ui.ctx.painter(ui.layer, clip);
        p.opacity = w.alpha;
        p.glass(&g);

        let stroke = if w.is_selected {
            col.lerp(TEXT_PRIMARY, 0.40).alpha(0.96)
        } else if w.is_hovered {
            BORDER_STRONG
        } else {
            col.alpha(0.56)
        };
        p.stroke(
            w.pill_rect,
            Corner::Capsule,
            if w.is_selected { 1.45 } else { 1.0 },
            stroke,
        );

        let dot_r = (2.8 * zoom.clamp(0.75, 1.15)).clamp(2.0, 3.6);
        let dot_x = w.pill_rect.min.x + 9.0 * zoom.clamp(0.78, 1.1);
        let cy = w.pill_rect.center().y;
        p.fill(
            Rect::from_center_size(vec2(dot_x, cy), Vec2::splat(dot_r * 2.0)),
            Corner::Capsule,
            col,
        );
        let tx = dot_x + dot_r + 4.5;
        let label_clip = Rect {
            min: vec2(tx, w.pill_rect.min.y),
            max: vec2(w.pill_rect.max.x - 5.0, w.pill_rect.max.y),
        }
        .intersect(clip);
        if label_clip.is_positive() {
            p.clip = label_clip;
            p.text(
                vec2(tx, cy - lay.size.y * 0.5),
                &lay,
                if w.is_selected || w.is_hovered {
                    TEXT_PRIMARY
                } else {
                    SWARM_OUTPUT_INK
                },
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Pass 5B: Traveling Mini Liquid Glass Prompt Capsules (Orchestrator -> Endpoint)
// ---------------------------------------------------------------------------

fn draw_traveling_prompt_capsules(
    ui: &mut Ui,
    clip: Rect,
    glass_mat: Material,
    wires: &[ComputedWireGeom],
    anims: &HashMap<String, WireAnimState>,
    zoom: f32,
) {
    if zoom < 0.45 {
        return;
    }
    let font_sz = (9.2 * zoom.clamp(0.76, 1.12)).clamp(7.5, 11.2);
    let st = TextStyle::new(font_sz).weight(Weight::Semibold).mono();
    let reduce = ui.ctx.theme.reduce_transparency;

    for w in wires {
        if w.alpha <= 0.10 {
            continue;
        }
        let Some(pkt) = anims.get(&w.request_id).and_then(|a| a.prompt_packet.as_ref()) else {
            continue;
        };
        let raw_t = pkt.t.clamp(0.0, 1.0);
        // Keep the capsule centered cleanly along the wire interior so it launches outside
        // the Core rim and docks cleanly ahead of the Pod border without overlapping either frame.
        let t = 0.18 + raw_t * 0.60;
        let pos = cubic_bezier(w.p0_screen, w.p1_screen, w.p2_screen, w.p3_screen, t);
        let edge_fade = (raw_t.min(1.0 - raw_t) * 6.5).clamp(0.18, 1.0) * w.alpha;
        let text = format!("→ {}", pkt.snippet);
        let lay = ui.layout_text(&text, &st);
        let cap_w = (lay.size.x + 18.0 * zoom.clamp(0.8, 1.15)).clamp(58.0, 178.0);
        let cap_h = (22.0 * zoom.clamp(0.8, 1.12)).clamp(16.0, 26.0);
        let cap_rect = Rect::from_center_size(pos, vec2(cap_w, cap_h));
        if !cap_rect.expand(24.0).intersects(&clip) {
            continue;
        }

        let col = if w.phase == SwarmPhase::Error {
            DOT_BAD
        } else {
            w.node_color.lerp(SEMANTIC_TEAL, 0.22)
        };

        {
            let mut p = ui.ctx.painter(ui.layer, clip);
            p.opacity = edge_fade;
            const WAKE_SEGS: usize = 5;
            let wake_span = 0.11_f32;
            let mut prev = pos;
            for i in 1..=WAKE_SEGS {
                let frac = i as f32 / WAKE_SEGS as f32;
                let fade = (1.0 - frac).powf(1.5);
                let sample_t = (t - wake_span * frac).max(0.0);
                let next = cubic_bezier(w.p0_screen, w.p1_screen, w.p2_screen, w.p3_screen, sample_t);
                p.line(
                    prev,
                    next,
                    (6.8 * zoom.clamp(0.6, 1.3)) * (0.35 + fade * 0.85),
                    col.alpha(0.32 * fade),
                );
                p.line(
                    prev,
                    next,
                    (2.4 * zoom.clamp(0.6, 1.3)) * (0.25 + fade * 0.75),
                    col.lerp(Color::WHITE, 0.65).alpha(0.82 * fade),
                );
                prev = next;
            }
            p.shadow(
                cap_rect.expand(2.0),
                Corner::Capsule,
                12.0 * zoom.clamp(0.6, 1.3),
                col.alpha(0.42),
            );
        }

        let mut cap_mat = swarm_pill_glass_material(glass_mat, reduce);
        if !reduce {
            cap_mat.tint = Some(BG_SURFACE.lerp(col, 0.22).alpha(0.84));
            cap_mat.rim = 0.66;
        }
        let id = ui.make_id(("swarm_prompt_capsule", &w.wire_key));
        let mut g = Glass::new(cap_rect, Corner::Capsule, cap_mat)
            .presence(edge_fade)
            .glow(pos, 0.78);
        ui.ctx.prepare_glass(id, &mut g, false);

        let mut p = ui.ctx.painter(ui.layer, clip);
        p.opacity = edge_fade;
        p.glass(&g);
        p.stroke(
            cap_rect,
            Corner::Capsule,
            1.25,
            col.lerp(Color::WHITE, 0.35).alpha(0.92),
        );

        let inner_clip = cap_rect.shrink2(vec2(7.0, 2.0)).intersect(clip);
        if inner_clip.is_positive() {
            p.clip = inner_clip;
            p.text_centered(cap_rect, &lay, TEXT_PRIMARY, 1.0);
        }
    }
}

// ---------------------------------------------------------------------------
// Pass 6: Floating Top Liquid Glass HUD Bar (`Live | Replay`)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn draw_floating_hud_bar(
    ctx: &mut Context,
    hud_rect: Rect,
    glass_mat: Material,
    accent: AccentPreset,
    state: &mut SwarmCanvasState,
    live: &LiveDataState,
    agg: FleetAggregate,
) -> SwarmAction {
    let mut action = SwarmAction::None;
    let mut switched_mode: Option<SwarmMode> = None;
    let mut trigger_connect = false;
    let mut trigger_pulse = false;
    let mut toggle_auto_fit = false;
    let mut toggle_auto_focus = false;
    let mut trigger_arrange = false;
    let mut trigger_clear = false;
    let mut clear_focus_core = false;

    let peer_count = live.swarm_connected_peers.len();
    let active_pods_len = state.active_graph().pods.len();
    let active_runs_len = state.active_graph().runs.len();
    let focused_core_label: Option<String> = state.focused_core_key.as_deref().map(|fk| {
        state
            .active_graph()
            .active_cores()
            .into_iter()
            .find(|(k, _, _)| k == fk)
            .map(|(_, _, st)| {
                let (h, ws) = split_orchestrator_id(&st.name);
                ws.unwrap_or(h)
            })
            .unwrap_or_else(|| fk.to_string())
    });

    Panel::new("swarm_hud_glass", hud_rect)
        .corner(Corner::Radius(14.0))
        .material(glass_mat)
        .padding(0.0)
        .order(Order::Bar)
        .show(ctx, |ui| {
            let avail = ui.available();
            let side_pad = 12.0;
            let row_h = 30.0;
            let row_y = avail.center().y - row_h * 0.5;

            let conn_w = 78.0;
            let pulse_w = 86.0;
            let fit_w = 74.0;
            let af_w = 82.0;
            let arr_w = 90.0;
            let clr_w = 48.0;
            let gap = 6.0;
            let show_arrange = avail.width() >= 820.0;
            let show_autofocus = avail.width() >= 720.0;

            let mut right_w = conn_w + gap + pulse_w + gap + fit_w + gap + clr_w;
            if show_autofocus {
                right_w += af_w + gap;
            }
            if show_arrange {
                right_w += arr_w + gap;
            }

            let right_x = (avail.max.x - side_pad - right_w).max(avail.min.x + side_pad);
            let right_rect = rect(right_x, row_y, right_w, row_h);
            let left_w = (right_x - (avail.min.x + side_pad) - 10.0).max(120.0);
            let left_rect = rect(avail.min.x + side_pad, row_y, left_w, row_h);

            // Left: `Live | Replay` segmented toggle + status/peer pills
            ui.row_in_rect("swarm_hud_left", left_rect, |ui| {
                ui.spacing = 0.0;
                if let Some(next) = draw_live_replay_toggle(ui, state.mode, accent) {
                    switched_mode = Some(next);
                }
                ui.space(10.0);

                if ui.available_width() > 96.0 {
                    if state.mode == SwarmMode::Replay {
                        let txt = if live.swarm_replay_loading {
                            "Loading spans…".to_string()
                        } else {
                            format!(
                                "{} spans · {}",
                                state.replay.schedule.items.len(),
                                REPLAY_WINDOW_LABELS[state.replay.window_idx]
                            )
                        };
                        draw_rfc_pill(ui, &txt, Some(SEMANTIC_TEAL), true);
                    } else if agg.active_routes > 0 {
                        let txt = format!(
                            "{} active · {}",
                            agg.active_routes,
                            format_compact_tps(agg.aggregate_tps)
                        );
                        draw_rfc_pill(ui, &txt, Some(DOT_OK), true);
                    } else if active_pods_len == 0 {
                        draw_rfc_pill(ui, "IDLE", Some(DOT_IDLE), false);
                    } else {
                        draw_rfc_pill(
                            ui,
                            &format!(
                                "{active_pods_len} node{}",
                                if active_pods_len == 1 { "" } else { "s" }
                            ),
                            Some(DOT_OK),
                            false,
                        );
                    }
                    ui.space(6.0);
                }

                // Live fleet-wide ECG throughput oscilloscope pill beside the status badge
                let fleet_hist = &state.active_graph().fleet_tps_history;
                if fleet_hist.len() >= 2
                    && fleet_hist.iter().any(|&v| v > 0.5)
                    && ui.available_width() > 68.0
                {
                    let spark_pill = ui.allocate(vec2(60.0, 22.0));
                    let sp_col = if state.mode == SwarmMode::Replay {
                        SEMANTIC_TEAL
                    } else if agg.active_routes > 0 {
                        DOT_OK
                    } else {
                        TEXT_MUTED
                    };
                    let mut p = ui.painter();
                    p.fill(spark_pill, Corner::Capsule, BG_BLACK.alpha(0.62));
                    p.stroke(
                        spark_pill,
                        Corner::Capsule,
                        1.0,
                        if agg.active_routes > 0 {
                            sp_col.alpha(0.36)
                        } else {
                            BORDER_SUBTLE
                        },
                    );
                    let wave_rect = spark_pill.shrink2(vec2(8.0, 4.5));
                    draw_tps_sparkline(
                        &mut p,
                        wave_rect,
                        fleet_hist,
                        sp_col,
                        agg.active_routes > 0,
                    );
                    ui.space(6.0);
                }

                if state.mode == SwarmMode::Live && peer_count > 0 && ui.available_width() > 74.0 {
                    draw_rfc_pill(
                        ui,
                        &format!("{peer_count} peer{}", if peer_count == 1 { "" } else { "s" }),
                        Some(SEMANTIC_TEAL),
                        false,
                    );
                    ui.space(6.0);
                }

                if let Some(ref f_lbl) = focused_core_label
                    && ui.available_width() > 96.0
                {
                    let txt = format!("Focus: {} ×", truncate_chars(f_lbl, 14));
                    let w = (ui
                        .layout_text(&txt, &TextStyle::new(10.5).weight(Weight::Semibold).mono())
                        .size
                        .x
                        + 24.0)
                        .clamp(84.0, 172.0);
                    if swarm_compact_pill_btn(ui, &txt, w, true, Some(SEMANTIC_AMBER)) {
                        clear_focus_core = true;
                    }
                }
            });

            // Right: Connect, Test Pulse, Auto-Fit, Auto-Focus, Cooldown, Auto-Arrange, Clear
            ui.row_in_rect("swarm_hud_right", right_rect, |ui| {
                ui.spacing = 0.0;
                if swarm_hud_button(ui, "Connect", Some(SEMANTIC_TEAL), conn_w, true, false) {
                    trigger_connect = true;
                }
                ui.space(gap);

                let pulse_dot = if accent.is_monochrome() {
                    DOT_OK
                } else {
                    accent.accent_color()
                };
                if swarm_hud_button(
                    ui,
                    "Test Pulse",
                    Some(pulse_dot),
                    pulse_w,
                    true,
                    state.mode == SwarmMode::Live && state.demo_sim.active,
                ) {
                    trigger_pulse = true;
                }
                ui.space(gap);

                if swarm_hud_button(
                    ui,
                    "Auto-Fit",
                    if state.auto_fit { Some(DOT_OK) } else { None },
                    fit_w,
                    true,
                    state.auto_fit,
                ) {
                    toggle_auto_fit = true;
                }
                ui.space(gap);

                if show_autofocus {
                    if swarm_hud_button(
                        ui,
                        "Auto-Focus",
                        if state.auto_focus { Some(DOT_OK) } else { None },
                        af_w,
                        true,
                        state.auto_focus,
                    ) {
                        toggle_auto_focus = true;
                    }
                    ui.space(gap);
                }

                if show_arrange {
                    if swarm_hud_button(
                        ui,
                        "Auto-Arrange",
                        None,
                        arr_w,
                        active_pods_len > 0,
                        false,
                    ) {
                        trigger_arrange = true;
                    }
                    ui.space(gap);
                }

                let can_clear = active_pods_len > 0 || active_runs_len > 0;
                if swarm_hud_button(ui, "Clear", None, clr_w, can_clear, false) {
                    trigger_clear = true;
                }
            });
        });

    if let Some(next_mode) = switched_mode {
        state.selection = None;
        state.mode = next_mode;
        if next_mode == SwarmMode::Replay {
            let since_ms = compute_replay_since_ms(state.replay.window_idx);
            action = SwarmAction::FetchReplayTraces { since_ms };
            if !live.swarm_replay_spans.is_empty() && state.replay.schedule.items.is_empty() {
                state.replay.schedule = ReplaySchedule::build(&live.swarm_replay_spans);
                state.seek_replay(0.0, live.snapshot.as_ref());
            }
            state.pending_fit_all = true;
        } else {
            state.pending_fit_all = true;
        }
        ctx.request_repaint();
    }
    if trigger_connect {
        action = SwarmAction::OpenWizard;
    }
    if trigger_pulse {
        state.seed_demo_burst();
        ctx.request_repaint();
    }
    if toggle_auto_fit {
        state.auto_fit = !state.auto_fit;
        if state.auto_fit {
            state.fit_all(state.last_viewport_size);
        }
        ctx.request_repaint();
    }
    if toggle_auto_focus {
        state.auto_focus = !state.auto_focus;
        if state.auto_focus
            && let Some(ref sel) = state.selection.clone()
        {
            state.focus_entity(sel);
        }
        ctx.request_repaint();
    }
    if trigger_arrange {
        state.auto_arrange();
        ctx.request_repaint();
    }
    if trigger_clear {
        state.clear_active_topology();
        ctx.request_repaint();
    }
    if clear_focus_core {
        state.focused_core_key = None;
        state.pending_fit_all = true;
        ctx.request_repaint();
    }

    action
}

// ---------------------------------------------------------------------------
// Pass 6B-Live: Floating Color-Coded Fleet Legend & Quick-Jump Dock
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct FleetDockEntry {
    node_key: String,
    display_name: String,
    color: Color,
    active_threads: usize,
    live_tps: f64,
    online: bool,
    ephemeral: bool,
    primary_pod_id: Option<String>,
    primary_pod_pos: Option<Vec2>,
    is_selected: bool,
    order_idx: u64,
}

fn collect_fleet_dock_entries(
    graph: &SwarmGraph,
    snapshot: Option<&DashboardSnapshot>,
    selection: Option<&SwarmSelection>,
) -> Vec<FleetDockEntry> {
    let mut by_key: HashMap<String, FleetDockEntry> = HashMap::new();
    let local_host = snapshot
        .map(|s| s.host.hostname.trim())
        .filter(|h| !h.is_empty());

    let selected_node_key: Option<String> = match selection {
        Some(SwarmSelection::Pod(ep_id)) => graph
            .pods
            .get(ep_id)
            .map(|p| p.node.trim().to_ascii_lowercase()),
        Some(SwarmSelection::Petal(req_id) | SwarmSelection::Wire(req_id)) => graph
            .runs
            .get(req_id)
            .map(|r| r.node.trim().to_ascii_lowercase()),
        _ => None,
    };

    // 1. Aggregate every live/recent EndpointPod on the canvas with its exact assigned Swarm color
    for pod in graph.pods.values() {
        let key = pod.node.trim().to_ascii_lowercase();
        let (threads, combined_tps, _) = graph.pod_endpoint_stats(pod);
        let disp = if key == "local" {
            local_host
                .map(|h| truncate_chars(&h.to_ascii_uppercase(), 9))
                .unwrap_or_else(|| "LOCAL".to_string())
        } else {
            truncate_chars(&pod.node.trim().to_ascii_uppercase(), 9)
        };
        let entry = by_key.entry(key.clone()).or_insert_with(|| FleetDockEntry {
            node_key: key.clone(),
            display_name: disp,
            color: pod.color,
            active_threads: 0,
            live_tps: 0.0,
            online: true,
            ephemeral: false,
            primary_pod_id: Some(pod.id.clone()),
            primary_pod_pos: Some(pod.pos),
            is_selected: selected_node_key.as_deref() == Some(key.as_str()),
            order_idx: pod.order_idx,
        });
        entry.active_threads = entry.active_threads.saturating_add(threads);
        entry.live_tps += combined_tps;
        if threads > 0 && combined_tps >= entry.live_tps * 0.5 {
            entry.primary_pod_id = Some(pod.id.clone());
            entry.primary_pod_pos = Some(pod.pos);
        }
        entry.order_idx = entry.order_idx.min(pod.order_idx);
    }

    // 2. Merge standby nodes from live telemetry snapshot (`local` + `remote_nodes`),
    //    assigning collision-free distinct signature colors even when all endpoints are idle.
    let mut used_hex: HashSet<u32> = by_key.values().map(|e| e.color.to_hex()).collect();
    let pick_distinct_standby = |key: &str, brand: EndpointBrand, used: &mut HashSet<u32>| -> Color {
        if let Some(vc) = brand.vendor_color() {
            used.insert(vc.to_hex());
            return vc;
        }
        if let Some(&mapped) = graph.node_color_map.get(key) {
            used.insert(mapped.to_hex());
            return mapped;
        }
        let start = fnv1a_index(key, DISTINCT_NODE_PALETTE.len());
        let chosen = (0..DISTINCT_NODE_PALETTE.len())
            .map(|off| DISTINCT_NODE_PALETTE[(start + off) % DISTINCT_NODE_PALETTE.len()])
            .find(|c| !used.contains(&c.to_hex()))
            .unwrap_or(DISTINCT_NODE_PALETTE[start]);
        used.insert(chosen.to_hex());
        chosen
    };

    if let Some(snap) = snapshot {
        let local_key = "local".to_string();
        by_key.entry(local_key.clone()).or_insert_with(|| {
            let disp = local_host
                .map(|h| truncate_chars(&h.to_ascii_uppercase(), 9))
                .unwrap_or_else(|| "LOCAL".to_string());
            let col = pick_distinct_standby(&local_key, EndpointBrand::LocalGpu, &mut used_hex);
            FleetDockEntry {
                node_key: local_key.clone(),
                display_name: disp,
                color: col,
                active_threads: 0,
                live_tps: 0.0,
                online: true,
                ephemeral: false,
                primary_pod_id: None,
                primary_pod_pos: None,
                is_selected: false,
                order_idx: u64::MAX - 2,
            }
        });

        for rn in &snap.remote_nodes {
            let key = rn.name.trim().to_ascii_lowercase();
            if key.is_empty() {
                continue;
            }
            if let Some(existing) = by_key.get_mut(&key) {
                existing.online = existing.online || rn.online;
                existing.ephemeral = rn.ephemeral;
                continue;
            }
            let first_model = rn.models.first().map(String::as_str).unwrap_or("");
            let brand = infer_endpoint_brand(
                &rn.name,
                first_model,
                BackendKind::Remote,
                Some(&rn.url),
                local_host,
            );
            let col = pick_distinct_standby(&key, brand, &mut used_hex);
            by_key.insert(
                key.clone(),
                FleetDockEntry {
                    node_key: key,
                    display_name: truncate_chars(&rn.name.trim().to_ascii_uppercase(), 9),
                    color: col,
                    active_threads: 0,
                    live_tps: 0.0,
                    online: rn.online,
                    ephemeral: rn.ephemeral,
                    primary_pod_id: None,
                    primary_pod_pos: None,
                    is_selected: false,
                    order_idx: u64::MAX,
                },
            );
        }
    }

    let mut list: Vec<FleetDockEntry> = by_key.into_values().collect();
    list.sort_by(|a, b| {
        let rank = |e: &FleetDockEntry| -> u8 {
            if e.active_threads > 0 {
                0
            } else if e.primary_pod_id.is_some() {
                1
            } else if e.online && e.node_key == "local" {
                2
            } else if e.online {
                3
            } else {
                4
            }
        };
        rank(a)
            .cmp(&rank(b))
            .then_with(|| {
                b.live_tps
                    .partial_cmp(&a.live_tps)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .then_with(|| a.order_idx.cmp(&b.order_idx))
            .then_with(|| a.display_name.cmp(&b.display_name))
    });
    list
}

fn draw_live_fleet_dock(
    ctx: &mut Context,
    area: Rect,
    usable_w: f32,
    glass_mat: Material,
    brands: &BrandTextureAtlas,
    state: &mut SwarmCanvasState,
    live: &LiveDataState,
) -> Option<(FleetDockEntry, Rect)> {
    let entries = collect_fleet_dock_entries(
        &state.live_graph,
        live.snapshot.as_ref(),
        state.selection.as_ref(),
    );
    if entries.is_empty() {
        return None;
    }

    let max_dock_w = (usable_w - 68.0).min(area.width() - 68.0);
    if max_dock_w < 150.0 {
        return None;
    }

    let name_st = TextStyle::new(9.2).weight(Weight::Semibold).mono();
    let meta_st = TextStyle::new(8.8).weight(Weight::Medium).mono();
    let chip_h = 22.0;
    let chip_gap = 6.0;
    let dock_pad_x = 10.0;

    // Pre-measure every pill so the dock hugs its exact content width without clipping
    struct MeasuredChip {
        entry: FleetDockEntry,
        brand_img: Option<ImageId>,
        meta_text: String,
        width: f32,
    }
    let mut visible: Vec<MeasuredChip> = Vec::new();
    let mut total_chips_w = 0.0_f32;
    let avail_inner_w = (max_dock_w - dock_pad_x * 2.0).max(0.0);

    for entry in entries {
        let meta_text = if entry.active_threads > 1 && entry.live_tps >= 1.0 {
            format!("{}× {}", entry.active_threads, format_compact_tps(entry.live_tps))
        } else if entry.active_threads > 1 {
            format!("{}× live", entry.active_threads)
        } else if entry.active_threads == 1 && entry.live_tps >= 1.0 {
            format_compact_tps(entry.live_tps)
        } else if entry.active_threads == 1 {
            "prefill".to_string()
        } else if entry.primary_pod_id.is_some() {
            "done".to_string()
        } else if entry.online {
            "ready".to_string()
        } else if entry.ephemeral {
            "idle".to_string()
        } else {
            "offline".to_string()
        };
        let pod_model = entry
            .primary_pod_id
            .as_deref()
            .and_then(|pid| state.live_graph.pods.get(pid))
            .map(|p| (p.model.as_str(), Some(p.backend)));
        let brand_img = brands.image_for_provider(
            &entry.node_key,
            pod_model.map(|(m, _)| m).unwrap_or(""),
            None,
            pod_model.and_then(|(_, b)| b),
        );
        let nw = ctx.text.layout(&entry.display_name, &name_st).size.x;
        let mw = ctx.text.layout(&meta_text, &meta_st).size.x;
        let logo_extra = if brand_img.is_some() { 15.0 } else { 0.0 };
        let w = (19.0 + logo_extra + nw + 6.0 + mw + 10.0).clamp(68.0, 200.0);
        let next_w = if visible.is_empty() {
            w
        } else {
            total_chips_w + chip_gap + w
        };
        if next_w > avail_inner_w {
            break;
        }
        total_chips_w = next_w;
        visible.push(MeasuredChip {
            entry,
            brand_img,
            meta_text,
            width: w,
        });
    }

    if visible.is_empty() {
        return None;
    }

    let dock_w = (total_chips_w + dock_pad_x * 2.0).min(max_dock_w);
    let dock_h = 32.0;
    let dock_x = (area.min.x + (usable_w - dock_w) * 0.5)
        .clamp(area.min.x + 28.0, (area.max.x - 28.0 - dock_w).max(area.min.x + 28.0));
    let dock_y = area.max.y - dock_h - 12.0;
    let dock_rect = Rect::from_min_size(vec2(dock_x, dock_y), vec2(dock_w, dock_h));

    let mut clicked_pod: Option<(String, Option<Vec2>)> = None;
    let mut hovered_chip: Option<(FleetDockEntry, Rect)> = None;
    let canvas_hovered_node: Option<String> = match &state.hovered {
        HitTarget::Pod(ep_id) => state
            .live_graph
            .pods
            .get(ep_id)
            .map(|p| p.node.trim().to_ascii_lowercase()),
        HitTarget::Petal(req_id) | HitTarget::Wire(req_id) => state
            .live_graph
            .runs
            .get(req_id)
            .map(|r| r.node.trim().to_ascii_lowercase()),
        _ => None,
    };

    Panel::new("swarm_live_fleet_dock", dock_rect)
        .corner(Corner::Capsule)
        .material(glass_mat)
        .padding(0.0)
        .order(Order::Bar)
        .show(ctx, |ui| {
            let avail = ui.available();
            let row_y = avail.center().y - chip_h * 0.5;
            let mut x = avail.min.x + dock_pad_x;

            for chip in &visible {
                let r = Rect::from_min_size(vec2(x, row_y), vec2(chip.width, chip_h));
                let id = ui.make_id(("swarm_dock_chip", &chip.entry.node_key));
                let clickable = chip.entry.primary_pod_id.is_some();
                let resp = ui.interact(
                    id,
                    r,
                    if clickable { Sense::Click } else { Sense::Hover },
                );
                if resp.hovered {
                    hovered_chip = Some((chip.entry.clone(), r));
                    if clickable {
                        ui.ctx.cursor = Cursor::Pointer;
                    }
                }
                if resp.clicked
                    && let Some(ref pid) = chip.entry.primary_pod_id
                {
                    clicked_pod = Some((pid.clone(), chip.entry.primary_pod_pos));
                }

                let col = chip.entry.color;
                let active = chip.entry.active_threads > 0;
                let sel = chip.entry.is_selected;
                let canvas_linked = canvas_hovered_node.as_deref()
                    == Some(chip.entry.node_key.as_str());
                let persistent_down =
                    !chip.entry.online && !chip.entry.ephemeral && chip.entry.primary_pod_id.is_none();

                let fill_col = if sel || canvas_linked {
                    BG_BLACK.lerp(col, if sel { 0.24 } else { 0.20 }).alpha(0.90)
                } else if active {
                    BG_BLACK.lerp(col, 0.14).alpha(0.84)
                } else if persistent_down {
                    BG_BLACK.lerp(DOT_BAD, 0.10).alpha(0.76)
                } else if resp.hovered && clickable {
                    BG_ELEVATED.alpha(0.88)
                } else {
                    BG_BLACK.alpha(0.56)
                };
                let stroke_col = if sel {
                    col.alpha(0.92)
                } else if canvas_linked {
                    col.alpha(0.84)
                } else if active {
                    col.alpha(if resp.hovered { 0.80 } else { 0.52 })
                } else if chip.entry.primary_pod_id.is_some() {
                    col.alpha(if resp.hovered { 0.65 } else { 0.34 })
                } else if persistent_down {
                    DOT_BAD.alpha(0.52)
                } else if chip.entry.online {
                    BORDER
                } else {
                    BORDER_SUBTLE
                };

                let name_lay = ui.layout_text(&chip.entry.display_name, &name_st);
                let meta_lay = ui.layout_text(&chip.meta_text, &meta_st);

                let mut p = ui.painter();
                p.fill(r, Corner::Capsule, fill_col);
                p.stroke(r, Corner::Capsule, if sel { 1.3 } else { 1.0 }, stroke_col);

                let dot_c = vec2(r.min.x + 11.0, r.center().y);
                let dot_col = if active || chip.entry.primary_pod_id.is_some() {
                    col
                } else if persistent_down {
                    DOT_BAD
                } else if chip.entry.online {
                    col.alpha(0.72)
                } else {
                    DOT_IDLE
                };
                if active {
                    p.fill(
                        Rect::from_center_size(dot_c, Vec2::splat(9.5)),
                        Corner::Capsule,
                        col.alpha(0.28),
                    );
                }
                p.fill(
                    Rect::from_center_size(dot_c, Vec2::splat(5.0)),
                    Corner::Capsule,
                    dot_col,
                );

                let mut name_x = r.min.x + 19.0;
                if let Some(img) = chip.brand_img {
                    let ir = Rect::from_center_size(vec2(name_x + 5.5, r.center().y), Vec2::splat(12.0));
                    p.image(ir, Corner::Radius(2.0), img, rect(0.0, 0.0, 1.0, 1.0), Color::WHITE);
                    name_x += 15.0;
                }
                let name_col = if active || sel {
                    col.lerp(TEXT_PRIMARY, 0.45)
                } else if persistent_down || chip.entry.online || chip.entry.primary_pod_id.is_some()
                {
                    TEXT_SECONDARY
                } else {
                    TEXT_MUTED
                };
                p.text(
                    vec2(name_x, r.center().y - name_lay.size.y * 0.5),
                    &name_lay,
                    name_col,
                );

                let meta_x = name_x + name_lay.size.x + 6.0;
                let meta_col = if active {
                    TEXT_PRIMARY
                } else if persistent_down {
                    DOT_BAD.lerp(TEXT_PRIMARY, 0.25)
                } else {
                    TEXT_MUTED
                };
                p.text(
                    vec2(meta_x, r.center().y - meta_lay.size.y * 0.5),
                    &meta_lay,
                    meta_col,
                );

                x += chip.width + chip_gap;
            }
        });

    if let Some((pod_id, pod_pos)) = clicked_pod {
        let already_selected =
            matches!(&state.selection, Some(SwarmSelection::Pod(id)) if id == &pod_id);
        if already_selected {
            state.selection = None;
        } else {
            state.selection = Some(SwarmSelection::Pod(pod_id));
            if !state.auto_fit
                && let Some(pos) = pod_pos
            {
                state.camera.target_pan = pos;
            }
        }
        ctx.request_repaint();
    }
    hovered_chip
}

// ---------------------------------------------------------------------------
// Pass 7B: Floating Apple Dark Liquid Glass Hover Tooltip (Order::Tooltip)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct SwarmTooltipContent {
    color: Color,
    tag: String,
    title: String,
    subtitle: String,
    detail: Option<String>,
    hint: Option<&'static str>,
}

#[allow(clippy::too_many_arguments)]
fn build_swarm_hover_tooltip(
    graph: &SwarmGraph,
    hovered: &HitTarget,
    selection: Option<&SwarmSelection>,
    snapshot: Option<&DashboardSnapshot>,
    hovered_dock: Option<&FleetDockEntry>,
    accent: AccentPreset,
    mode: SwarmMode,
    replay_playing: bool,
    connected: bool,
) -> Option<SwarmTooltipContent> {
    if let Some(dock) = hovered_dock {
        let mut status_parts: Vec<String> = Vec::new();
        let mut model_detail: Option<String> = None;

        if dock.node_key == "local" {
            status_parts.push(if dock.active_threads > 0 {
                format!("ACTIVE · {} thread{}", dock.active_threads, if dock.active_threads == 1 { "" } else { "s" })
            } else {
                "LOCAL · READY".to_string()
            });
            if dock.live_tps >= 1.0 {
                status_parts.push(format_compact_tps(dock.live_tps));
            }
            if let Some(snap) = snapshot {
                let mut hw: Vec<String> = Vec::new();
                if let Some(t) = snap.hardware.gpu_temp_c {
                    hw.push(format!("{t:.0}°C"));
                }
                if let Some(w) = snap.hardware.gpu_power_w {
                    hw.push(format!("{w:.0}W"));
                }
                let (used, total) = local_gpu_memory_gb(snap);
                if total > 0.05 {
                    hw.push(format!("{used:.1}/{total:.0}G"));
                }
                if !hw.is_empty() {
                    model_detail = Some(hw.join(" · "));
                }
            }
        } else if let Some(rn) = snapshot
            .and_then(|s| s.remote_nodes.iter().find(|r| r.name.eq_ignore_ascii_case(&dock.node_key)))
        {
            let kind = if rn.ephemeral { "EPHEMERAL" } else { "REMOTE" };
            if rn.online {
                let ping = if rn.latency_ms > 0.0 {
                    format!("{:.0}ms", rn.latency_ms)
                } else {
                    "online".to_string()
                };
                status_parts.push(format!(
                    "{kind} · {ping} · {} model{}",
                    rn.models.len(),
                    if rn.models.len() == 1 { "" } else { "s" }
                ));
            } else {
                status_parts.push(format!("{kind} · OFFLINE"));
            }
            if dock.active_threads > 0 && dock.live_tps >= 1.0 {
                status_parts.push(format_compact_tps(dock.live_tps));
            }
            if !rn.models.is_empty() {
                let preview: Vec<String> = rn
                    .models
                    .iter()
                    .take(2)
                    .map(|m| truncate_chars(m, 34))
                    .collect();
                let suffix = if rn.models.len() > 2 {
                    format!(" +{}", rn.models.len() - 2)
                } else {
                    String::new()
                };
                model_detail = Some(format!("{}{suffix}", preview.join(", ")));
            }
        } else {
            status_parts.push(if dock.active_threads > 0 {
                format!("{} active · {}", dock.active_threads, format_compact_tps(dock.live_tps))
            } else {
                "ENDPOINT".to_string()
            });
        }

        let persistent_down = !dock.online && !dock.ephemeral && dock.primary_pod_id.is_none();
        let tip_col = if persistent_down {
            DOT_BAD
        } else if !dock.online && dock.ephemeral && dock.primary_pod_id.is_none() {
            DOT_IDLE
        } else {
            dock.color
        };
        return Some(SwarmTooltipContent {
            color: tip_col,
            tag: if dock.active_threads > 0 {
                "LIVE NODE".to_string()
            } else if dock.online {
                "STANDBY".to_string()
            } else if dock.ephemeral {
                "EPHEMERAL IDLE".to_string()
            } else {
                "OFFLINE".to_string()
            },
            title: dock.display_name.clone(),
            subtitle: status_parts.join(" · "),
            detail: model_detail,
            hint: dock.primary_pod_id.is_some().then_some("Click to focus pod"),
        });
    }

    match hovered {
        HitTarget::Core(core_key) => {
            if matches!(selection, Some(SwarmSelection::Core(k)) if k == core_key) {
                return None;
            }
            let cores = graph.active_cores();
            let multi_core = cores.len() > 1;
            let orch = cores
                .iter()
                .find(|(k, _, _)| k == core_key)
                .map(|(_, _, st)| st.clone())
                .unwrap_or_else(|| graph.orchestrator.clone());
            let (core_active, core_total, core_tps) = if multi_core {
                let mut a = 0usize;
                let mut t = 0usize;
                let mut s = 0.0f64;
                for run in graph.runs.values() {
                    if SwarmGraph::normalize_orch_key(&run.orchestrator) == *core_key {
                        t += 1;
                        if !run.phase.is_terminal() {
                            a += 1;
                            s += run.effective_tps();
                        }
                    }
                }
                (a, t, s)
            } else {
                let agg = graph.aggregate_metrics();
                (agg.active_routes, agg.total_routes, agg.aggregate_tps)
            };
            let (status_tag, status_col, is_active) = orchestrator_status_presentation(
                &orch.status,
                core_active,
                mode,
                replay_playing,
            );
            let online_nodes = count_online_nodes(snapshot, connected);
            let chats_suffix = if orch.active_sessions.len() >= 2 {
                format!(" · {} chats", orch.active_sessions.len())
            } else {
                String::new()
            };
            let subtitle = if core_active > 0 {
                format!(
                    "{} active route{} · {} · {online_nodes} nodes online{chats_suffix}",
                    core_active,
                    if core_active == 1 { "" } else { "s" },
                    format_compact_tps(core_tps),
                )
            } else {
                format!(
                    "{online_nodes} node{} online · {} recent route{}{chats_suffix}",
                    if online_nodes == 1 { "" } else { "s" },
                    core_total,
                    if core_total == 1 { "" } else { "s" },
                )
            };
            let detail = orch
                .active_task
                .as_deref()
                .or(orch.goal.as_deref())
                .map(str::trim)
                .filter(|s| !s.is_empty() && (is_active || mode == SwarmMode::Replay))
                .map(|s| truncate_chars(s, 96));
            let hint = if mode == SwarmMode::Live && core_active == 0 {
                Some("Click for fleet stats & 6H replay · Drag to move")
            } else {
                Some("Click to inspect orchestrator · Drag to move")
            };
            Some(SwarmTooltipContent {
                color: status_col,
                tag: status_tag.to_string(),
                title: truncate_chars(orch.name.trim(), 42),
                subtitle,
                detail,
                hint,
            })
        }
        HitTarget::Spark(sid) => {
            if matches!(selection, Some(SwarmSelection::Spark(id)) if id == sid) {
                return None;
            }
            let sp = graph.sparks.get(sid)?;
            let (col, tag) = match sp.kind {
                SparkKind::VerifyPass => (DOT_OK, "VERIFY PASS"),
                SparkKind::VerifyFail => (DOT_BAD, "VERIFY FAIL"),
                SparkKind::Tool => (SEMANTIC_TEAL, "TOOL EVENT"),
            };
            let detail = (!sp.detail.trim().is_empty())
                .then(|| truncate_chars(sp.detail.trim(), 160));
            let cores = graph.active_cores();
            Some(SwarmTooltipContent {
                color: col,
                tag: tag.to_string(),
                title: sp.label.clone(),
                subtitle: match &sp.anchor {
                    SparkAnchor::Core(ck) => {
                        let name = cores
                            .iter()
                            .find(|(k, _, _)| k == ck)
                            .map(|(_, _, st)| st.name.as_str())
                            .unwrap_or("Orchestrator Core");
                        format!("Anchored to {}", truncate_chars(name, 32))
                    }
                    SparkAnchor::Pod(ep) => format!("Anchored to {}", truncate_chars(ep, 32)),
                    SparkAnchor::Petal(rid) => format!("Anchored to {}", truncate_chars(rid, 32)),
                },
                detail,
                hint: Some("Click to inspect"),
            })
        }
        HitTarget::Petal(rid) => {
            if matches!(selection, Some(SwarmSelection::Petal(id)) if id == rid) {
                return None;
            }
            let run = graph.runs.get(rid)?;
            let col = graph.lookup_node_color(&run.node, &run.model, run.backend);
            let title = run
                .agent_name
                .as_deref()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or(&run.model);
            let tps = run.effective_tps();
            let toks = run.effective_completion_tokens().max(run.reasoning_tokens);
            let mut parts = vec![run.phase.label().to_string()];
            if tps >= 1.0 {
                parts.push(format_compact_tps(tps));
            }
            if let Some(ttft) = run.ttft_ms {
                parts.push(format!("TTFT {:.0}ms", ttft));
            }
            if toks > 0 {
                parts.push(format!("{toks} tok"));
            }
            if let Some(att) = run.attempt {
                parts.push(format!("try #{att}"));
            }
            let prompt_snip = {
                let c = collapse_whitespace(&run.prompt_preview);
                (!c.is_empty()).then(|| format!("→ {}", truncate_chars(&c, 92)))
            };
            Some(SwarmTooltipContent {
                color: col,
                tag: format!("[{}]", truncate_chars(&run.node.to_ascii_uppercase(), 10)),
                title: truncate_chars(title, 42),
                subtitle: format!("{} · {}", truncate_chars(&run.model, 28), parts.join(" · ")),
                detail: prompt_snip,
                hint: Some("Click to inspect thread"),
            })
        }
        HitTarget::Wire(rid) => {
            if matches!(selection, Some(SwarmSelection::Wire(id)) if id == rid) {
                return None;
            }
            let run = graph.runs.get(rid)?;
            let col = if run.phase == SwarmPhase::Error {
                DOT_BAD
            } else {
                graph.lookup_node_color(&run.node, &run.model, run.backend)
            };
            let tps = run.effective_tps();
            let mut stats = vec![run.phase.label().to_string()];
            if tps >= 1.0 {
                stats.push(format_compact_tps(tps));
            }
            if let Some(ttft) = run.ttft_ms {
                stats.push(format!("TTFT {:.0}ms", ttft));
            } else {
                stats.push(format!("{:.1}s", run.effective_latency_ms() / 1000.0));
            }
            let toks = run.effective_completion_tokens().max(run.reasoning_tokens);
            if toks > 0 {
                stats.push(format!("{toks} tok"));
            }
            let detail = run
                .route_reason
                .as_deref()
                .filter(|s| !s.trim().is_empty())
                .map(|r| format!("Route: {}", truncate_chars(r.trim(), 88)))
                .or_else(|| {
                    let c = collapse_whitespace(&run.prompt_preview);
                    (!c.is_empty()).then(|| format!("→ {}", truncate_chars(&c, 92)))
                });
            Some(SwarmTooltipContent {
                color: if col == Color::TRANSPARENT {
                    phase_primary_color(run.phase, accent)
                } else {
                    col
                },
                tag: "ROUTE".to_string(),
                title: format!(
                    "[{}] {}",
                    truncate_chars(&run.node.to_ascii_uppercase(), 9),
                    truncate_chars(&run.model, 28)
                ),
                subtitle: stats.join(" · "),
                detail,
                hint: Some("Click wire to inspect route"),
            })
        }
        _ => None,
    }
}

fn draw_swarm_hover_tooltip(
    ctx: &mut Context,
    area: Rect,
    glass_mat: Material,
    accent: AccentPreset,
    state: &SwarmCanvasState,
    live: &LiveDataState,
    hovered_dock: Option<&(FleetDockEntry, Rect)>,
) {
    let Some(tip) = build_swarm_hover_tooltip(
        state.active_graph(),
        &state.hovered,
        state.selection.as_ref(),
        live.snapshot.as_ref(),
        hovered_dock.map(|(e, _)| e),
        accent,
        state.mode,
        state.replay.playing,
        live.connected,
    ) else {
        return;
    };

    let max_text_w = 276.0;
    let tag_st = TextStyle::new(8.2).weight(Weight::Semibold).mono();
    let title_st = TextStyle::new(11.0).weight(Weight::Semibold);
    let sub_st = TextStyle::new(9.2).weight(Weight::Medium).mono().wrap(max_text_w);
    let det_st = TextStyle::new(9.2).mono().wrap(max_text_w);
    let hint_st = TextStyle::new(8.2).mono();

    let tag_lay = ctx.text.layout(&tip.tag, &tag_st);
    let title_lay = ctx.text.layout(&tip.title, &title_st);
    let sub_lay = ctx.text.layout(&tip.subtitle, &sub_st);
    let det_lay = tip.detail.as_deref().map(|d| ctx.text.layout(d, &det_st));
    let hint_lay = tip.hint.map(|h| ctx.text.layout(h, &hint_st));

    let pad_x = 11.0;
    let pad_y = 8.0;
    let top_row_w = 10.0 + tag_lay.size.x + 8.0 + title_lay.size.x;
    let content_w = top_row_w
        .max(sub_lay.size.x)
        .max(det_lay.as_ref().map(|l| l.size.x).unwrap_or(0.0))
        .max(hint_lay.as_ref().map(|l| l.size.x).unwrap_or(0.0))
        .clamp(140.0, max_text_w);

    let mut content_h = title_lay.size.y.max(tag_lay.size.y) + 4.0 + sub_lay.size.y;
    if let Some(ref dl) = det_lay {
        content_h += 5.0 + dl.size.y.min(44.0);
    }
    if let Some(ref hl) = hint_lay {
        content_h += 5.0 + hl.size.y;
    }

    let tip_w = content_w + pad_x * 2.0;
    let tip_h = content_h + pad_y * 2.0;

    // Anchor cleanly above the hovered dock chip, or near the pointer (never off-screen)
    let raw_pos = if let Some((_, chip_rect)) = hovered_dock {
        vec2(
            chip_rect.center().x - tip_w * 0.5,
            chip_rect.min.y - tip_h - 10.0,
        )
    } else if let Some(ptr) = ctx.input.pointer {
        let prefer_right = ptr.x + 16.0 + tip_w <= area.max.x - 14.0;
        let x = if prefer_right {
            ptr.x + 16.0
        } else {
            ptr.x - tip_w - 14.0
        };
        let prefer_above = ptr.y - tip_h - 14.0 >= area.min.y + 60.0;
        let y = if prefer_above {
            ptr.y - tip_h - 14.0
        } else {
            ptr.y + 18.0
        };
        vec2(x, y)
    } else {
        return;
    };

    let clamped_x = raw_pos
        .x
        .clamp(area.min.x + 12.0, (area.max.x - 12.0 - tip_w).max(area.min.x + 12.0));
    let clamped_y = raw_pos
        .y
        .clamp(area.min.y + 12.0, (area.max.y - 12.0 - tip_h).max(area.min.y + 12.0));
    let tip_rect = Rect::from_min_size(vec2(clamped_x, clamped_y), vec2(tip_w, tip_h));

    let mut mat = swarm_pill_glass_material(glass_mat, ctx.theme.reduce_transparency);
    if !ctx.theme.reduce_transparency {
        mat.tint = Some(BG_BLACK.lerp(tip.color, 0.08).alpha(0.90));
        mat.rim = 0.52;
    }

    Panel::new("swarm_hover_tooltip", tip_rect)
        .corner(Corner::Radius(11.0))
        .material(mat)
        .padding(0.0)
        .order(Order::Tooltip)
        .show(ctx, |ui| {
            let r = ui.available();
            let mut p = ui.painter();
            p.stroke(r, Corner::Radius(11.0), 1.0, tip.color.alpha(0.55));

            let x = r.min.x + pad_x;
            let mut y = r.min.y + pad_y;
            let row_h = title_lay.size.y.max(tag_lay.size.y);

            let dot_c = vec2(x + 3.0, y + row_h * 0.5);
            p.fill(
                Rect::from_center_size(dot_c, Vec2::splat(6.0)),
                Corner::Capsule,
                tip.color,
            );
            p.text(
                vec2(x + 10.0, y + (row_h - tag_lay.size.y) * 0.5),
                &tag_lay,
                tip.color.lerp(TEXT_PRIMARY, 0.35),
            );
            let title_x = x + 10.0 + tag_lay.size.x + 8.0;
            let old_clip = p.clip;
            p.clip = Rect {
                min: vec2(title_x, y),
                max: vec2(r.max.x - pad_x, y + row_h + 2.0),
            }
            .intersect(old_clip);
            p.text(
                vec2(title_x, y + (row_h - title_lay.size.y) * 0.5),
                &title_lay,
                TEXT_PRIMARY,
            );
            p.clip = old_clip;
            y += row_h + 4.0;

            p.text(vec2(x, y), &sub_lay, TEXT_SECONDARY);
            y += sub_lay.size.y;

            if let Some(ref dl) = det_lay {
                y += 5.0;
                let det_clip = Rect {
                    min: vec2(x, y),
                    max: vec2(r.max.x - pad_x, (y + 44.0).min(r.max.y - pad_y)),
                }
                .intersect(old_clip);
                p.clip = det_clip;
                p.text(vec2(x, y), dl, TEXT_PRIMARY.alpha(0.88));
                p.clip = old_clip;
                y += dl.size.y.min(44.0);
            }
            if let Some(ref hl) = hint_lay {
                y += 5.0;
                p.text(vec2(x, y), hl, TEXT_MUTED);
            }
        });
}

fn draw_manual_zoom_pill(
    ctx: &mut Context,
    area: Rect,
    usable_w: f32,
    top_y: f32,
    glass_mat: Material,
    state: &mut SwarmCanvasState,
) {
    let pct = (state.camera.zoom * 100.0).round().clamp(10.0, 400.0) as u32;
    let label = format!("{pct}% · Fit [0]");
    let st = TextStyle::new(9.2).weight(Weight::Semibold).mono();
    let lay = ctx.text.layout(&label, &st);
    let pill_w = (lay.size.x + 22.0).clamp(88.0, 146.0);
    let pill_h = 24.0;
    let pill_x = (area.min.x + usable_w - pill_w - 14.0).max(area.min.x + 14.0);
    let pill_rect = Rect::from_min_size(vec2(pill_x, top_y), vec2(pill_w, pill_h));

    let mut reenable_fit = false;
    Panel::new("swarm_manual_zoom_pill", pill_rect)
        .corner(Corner::Capsule)
        .material(swarm_pill_glass_material(
            glass_mat,
            ctx.theme.reduce_transparency,
        ))
        .padding(0.0)
        .order(Order::Bar)
        .show(ctx, |ui| {
            let r = ui.available();
            let resp = ui.interact(ui.make_id("swarm_zoom_fit_btn"), r, Sense::Click);
            if resp.hovered {
                ui.ctx.cursor = Cursor::Pointer;
            }
            if resp.clicked {
                reenable_fit = true;
            }
            let mut p = ui.painter();
            if resp.hovered {
                p.fill(r, Corner::Capsule, BG_ELEVATED.alpha(0.65));
            }
            p.stroke(
                r,
                Corner::Capsule,
                1.0,
                if resp.hovered {
                    DOT_OK.alpha(0.75)
                } else {
                    BORDER
                },
            );
            p.text_centered(
                r,
                &lay,
                if resp.hovered {
                    TEXT_PRIMARY
                } else {
                    TEXT_SECONDARY
                },
                1.0,
            );
        });

    if reenable_fit {
        state.auto_fit = true;
        state.fit_all(state.last_viewport_size);
        ctx.request_repaint();
    }
}

// ---------------------------------------------------------------------------
// Pass 6B: Slim 38pt Floating Liquid Glass Quick-Timelapse Scrubber (Replay Only)
// ---------------------------------------------------------------------------

fn draw_replay_scrubber_bar(
    ctx: &mut Context,
    area: Rect,
    scrub_rect: Rect,
    glass_mat: Material,
    accent: AccentPreset,
    state: &mut SwarmCanvasState,
    live: &LiveDataState,
) -> SwarmAction {
    let mut action = SwarmAction::None;
    let mut switch_window: Option<usize> = None;
    let mut toggle_play = false;
    let mut cycle_speed = false;
    let mut jump_next_err = false;
    let mut seek_frac: Option<f32> = None;
    let mut exit_to_live = false;
    let mut hovered_scrub: Option<(f32, f32)> = None;

    let total = state.replay.schedule.total_compressed_s.max(0.001);
    let cur_frac = (state.replay.playhead_s / total).clamp(0.0, 1.0);
    let err_count = state.replay.schedule.error_count();
    let time_label = if live.swarm_replay_loading {
        "Loading…".to_string()
    } else if state.replay.schedule.items.is_empty() {
        "No spans".to_string()
    } else if let Some(ms) = state.replay.schedule.wall_ms_at(state.replay.playhead_s) {
        format_hh_mm_ss(ms)
    } else {
        "--:--:--".to_string()
    };

    let speed_lbl = REPLAY_SPEED_LABELS[state.replay.speed_idx];
    let ticks = state.replay.schedule.density_ticks.clone();
    let is_playing = state.replay.playing;
    let cur_win = state.replay.window_idx;

    Panel::new("swarm_replay_scrubber", scrub_rect)
        .corner(Corner::Capsule)
        .material(glass_mat)
        .padding(0.0)
        .order(Order::Bar)
        .show(ctx, |ui| {
            let avail = ui.available();
            let pad = 10.0;
            let row_h = 26.0;
            let row_y = avail.center().y - row_h * 0.5;
            let inner = rect(
                avail.min.x + pad,
                row_y,
                (avail.width() - pad * 2.0).max(200.0),
                row_h,
            );

            ui.row_in_rect("swarm_replay_row", inner, |ui| {
                ui.spacing = 0.0;

                // 1H | 6H | 24H window selector pills
                for (idx, lbl) in REPLAY_WINDOW_LABELS.iter().enumerate() {
                    let active = cur_win == idx;
                    if swarm_compact_pill_btn(ui, lbl, 30.0, active, None) && !active {
                        switch_window = Some(idx);
                    }
                    ui.space(3.0);
                }
                ui.space(5.0);

                // Play / Pause icon button
                if swarm_play_pause_btn(ui, is_playing) {
                    toggle_play = true;
                }
                ui.space(4.0);

                // Speed cycle pill (10× / 30× / 60× / 120×)
                if swarm_compact_pill_btn(ui, speed_lbl, 40.0, false, None) {
                    cycle_speed = true;
                }
                ui.space(4.0);

                // Conditional 1-click jump-to-next-error pill (0px chrome when error-free!)
                if err_count > 0 {
                    let err_lbl = if err_count > 99 {
                        "99+ err".to_string()
                    } else {
                        format!("{err_count} err")
                    };
                    if swarm_compact_pill_btn(ui, &err_lbl, 52.0, true, Some(DOT_BAD)) {
                        jump_next_err = true;
                    }
                    ui.space(6.0);
                } else {
                    ui.space(4.0);
                }

                // Right-side fixed reserve: clock readout (58pt) + gap (6) + Live exit pill (52pt)
                let right_reserve = 58.0 + 6.0 + 52.0;
                let track_w = (ui.available_width() - right_reserve - 8.0).max(72.0);
                let track_resp = ui.allocate_response(vec2(track_w, row_h), Sense::Drag);
                if track_resp.hovered || track_resp.held {
                    ui.ctx.cursor = Cursor::Pointer;
                }
                if (track_resp.pressed || track_resp.held)
                    && let Some(ptr) = track_resp.pointer
                {
                    let frac = ((ptr.x - track_resp.rect.min.x) / track_resp.rect.width().max(1.0))
                        .clamp(0.0, 1.0);
                    seek_frac = Some(frac);
                    state.replay.scrub_dragging = track_resp.held;
                } else if track_resp.released {
                    state.replay.scrub_dragging = false;
                }

                if track_resp.hovered
                    && let Some(ptr) = track_resp.pointer
                {
                    let tr = track_resp.rect;
                    let hf = ((ptr.x - tr.min.x) / tr.width().max(1.0)).clamp(0.0, 1.0);
                    let hx = tr.min.x + hf * tr.width();
                    hovered_scrub = Some((hf, hx));
                }

                // Paint slim scrub bar + vertical burst/error density ticks + hover guide + playhead
                {
                    let mut p = ui.painter();
                    let tr = track_resp.rect;
                    let cy = tr.center().y;
                    let rail = Rect::from_min_size(vec2(tr.min.x, cy - 2.0), vec2(tr.width(), 4.0));
                    p.fill(rail, Corner::Capsule, Color::white(0.12));

                    // Vertical burst density histogram ticks (coral-red for errors, teal/silver for OK)
                    for tick in &ticks {
                        let tx = tr.min.x + tick.pos_frac * tr.width();
                        let h = if tick.is_error {
                            (10.0 + tick.intensity * 6.0).clamp(11.0, 16.0)
                        } else {
                            (5.5 + tick.intensity * 8.5).clamp(6.0, 14.0)
                        };
                        let w = if tick.is_error { 2.2 } else { 1.8 };
                        let tick_r = Rect::from_center_size(vec2(tx, cy), vec2(w, h));
                        let col = if tick.is_error {
                            DOT_BAD.alpha(if tick.pos_frac <= cur_frac { 0.96 } else { 0.74 })
                        } else if tick.pos_frac <= cur_frac {
                            SEMANTIC_TEAL.alpha(0.55 + tick.intensity * 0.40)
                        } else {
                            Color::white(0.22 + tick.intensity * 0.24)
                        };
                        p.fill(tick_r, Corner::Capsule, col);
                    }

                    // Active elapsed accent rail
                    let fill_w = (tr.width() * cur_frac).max(0.0);
                    if fill_w > 1.0 {
                        let fill_col = if accent.is_monochrome() {
                            SEMANTIC_TEAL
                        } else {
                            accent.accent_color()
                        };
                        p.fill(
                            Rect::from_min_size(rail.min, vec2(fill_w, 4.0)),
                            Corner::Capsule,
                            fill_col.alpha(0.92),
                        );
                    }

                    // Subtle glowing ghost hairline at hovered scrub position
                    if let Some((_, hx)) = hovered_scrub {
                        let guide = Rect::from_center_size(vec2(hx, cy), vec2(1.6, 16.0));
                        p.fill(guide, Corner::Capsule, Color::white(0.65));
                    }

                    // Crisp playhead thumb
                    let thumb_x = tr.min.x + tr.width() * cur_frac;
                    let thumb_c = vec2(thumb_x, cy);
                    p.shadow(
                        Rect::from_center_size(thumb_c, Vec2::splat(13.0)),
                        Corner::Capsule,
                        8.0,
                        SEMANTIC_TEAL.alpha(0.55),
                    );
                    p.fill(
                        Rect::from_center_size(thumb_c, Vec2::splat(10.0)),
                        Corner::Capsule,
                        TEXT_PRIMARY,
                    );
                }

                ui.space(8.0);

                // Current replayed clock HH:MM:SS
                let clk_r = ui.allocate(vec2(58.0, row_h));
                let clk_lay = ui.layout_text(
                    &time_label,
                    &TextStyle::new(10.5).weight(Weight::Semibold).mono(),
                );
                ui.painter().text_centered(clk_r, &clk_lay, SWARM_OUTPUT_INK, 1.0);
                ui.space(6.0);

                // 1-click Live exit pill
                if swarm_compact_pill_btn(ui, "Live", 52.0, true, Some(DOT_OK)) {
                    exit_to_live = true;
                }
            });
        });

    // Floating Apple Dark Liquid Glass scrubber hover preview directly above the timeline track
    if let Some((hf, hx)) = hovered_scrub
        && !state.replay.schedule.items.is_empty()
    {
        let comp_s = hf * total;
        let hover_clock = state
            .replay
            .schedule
            .wall_ms_at(comp_s)
            .map(format_hh_mm_ss)
            .unwrap_or_else(|| "--:--:--".to_string());
        if let Some(item) = state.replay.schedule.nearest_item_at(comp_s) {
            let sp = &item.span;
            let is_err = !sp.status_ok;
            let dot_col = if is_err {
                DOT_BAD
            } else {
                state.replay_graph.lookup_node_color(
                    &sp.node,
                    &sp.model,
                    BackendKind::Remote,
                )
            };
            let head_str = format!(
                "{hover_clock}  [{}] {}",
                truncate_chars(&sp.node.to_ascii_uppercase(), 9),
                truncate_chars(&sp.model, 24)
            );
            let mut meta_parts: Vec<String> = Vec::new();
            if is_err {
                meta_parts.push(match sp.status_code {
                    Some(code) => format!("ERR {code}"),
                    None => "ERROR".to_string(),
                });
            } else if let Some(tps) = sp.decode_tps.filter(|&v| v >= 1.0) {
                meta_parts.push(format_compact_tps(tps));
            }
            meta_parts.push(format!("{:.1}s", (sp.latency_ms / 1000.0).max(0.0)));
            if sp.completion_tokens > 0 {
                meta_parts.push(format!("{} tok", sp.completion_tokens));
            }
            let sub_str = meta_parts.join(" · ");

            let head_st = TextStyle::new(9.6).weight(Weight::Semibold).mono();
            let sub_st = TextStyle::new(8.8).weight(Weight::Medium).mono();
            let head_lay = ctx.text.layout(&head_str, &head_st);
            let sub_lay = ctx.text.layout(&sub_str, &sub_st);

            let tip_w = (head_lay.size.x.max(sub_lay.size.x) + 28.0).clamp(150.0, 290.0);
            let tip_h = head_lay.size.y + sub_lay.size.y + 18.0;
            let tip_x = (hx - tip_w * 0.5).clamp(
                area.min.x + 14.0,
                (area.max.x - 14.0 - tip_w).max(area.min.x + 14.0),
            );
            let tip_y = (scrub_rect.min.y - tip_h - 10.0).max(area.min.y + 60.0);
            let tip_rect = Rect::from_min_size(vec2(tip_x, tip_y), vec2(tip_w, tip_h));

            let mut mat = swarm_pill_glass_material(glass_mat, ctx.theme.reduce_transparency);
            if !ctx.theme.reduce_transparency {
                mat.tint = Some(BG_BLACK.lerp(dot_col, 0.10).alpha(0.90));
                mat.rim = 0.54;
            }
            Panel::new("swarm_replay_scrub_tip", tip_rect)
                .corner(Corner::Radius(10.0))
                .material(mat)
                .padding(0.0)
                .order(Order::Tooltip)
                .show(ctx, |ui| {
                    let r = ui.available();
                    let mut p = ui.painter();
                    p.stroke(r, Corner::Radius(10.0), 1.0, dot_col.alpha(0.58));
                    let x = r.min.x + 10.0;
                    let y = r.min.y + 7.0;
                    p.fill(
                        Rect::from_center_size(vec2(x + 3.0, y + head_lay.size.y * 0.5), Vec2::splat(5.5)),
                        Corner::Capsule,
                        dot_col,
                    );
                    p.text(vec2(x + 10.0, y), &head_lay, TEXT_PRIMARY);
                    p.text(
                        vec2(x + 10.0, y + head_lay.size.y + 3.0),
                        &sub_lay,
                        if is_err {
                            DOT_BAD.lerp(TEXT_PRIMARY, 0.20)
                        } else {
                            TEXT_SECONDARY
                        },
                    );
                });
        }
    }

    if let Some(win_idx) = switch_window {
        state.replay.window_idx = win_idx;
        state.replay.demo_synthetic = false;
        let since_ms = compute_replay_since_ms(win_idx);
        action = SwarmAction::FetchReplayTraces { since_ms };
        ctx.request_repaint();
    }
    if toggle_play {
        if !state.replay.playing
            && state.replay.playhead_s >= state.replay.schedule.total_compressed_s - 0.05
        {
            state.seek_replay(0.0, live.snapshot.as_ref());
        }
        state.replay.playing = !state.replay.playing;
        ctx.request_repaint();
    }
    if cycle_speed {
        state.replay.speed_idx = (state.replay.speed_idx + 1) % REPLAY_SPEEDS.len();
        ctx.request_repaint();
    }
    if jump_next_err
        && let Some(err_item) = state
            .replay
            .schedule
            .next_error_after(state.replay.playhead_s)
            .cloned()
    {
        let target_s = err_item.comp_end_s.min(state.replay.schedule.total_compressed_s);
        state.replay.playing = false;
        state.seek_replay(target_s, live.snapshot.as_ref());
        let rid = err_item.span.span_id.clone();
        if state.replay_graph.runs.contains_key(&rid) {
            state.selection = Some(SwarmSelection::Wire(rid));
        }
        ctx.request_repaint();
    }
    if let Some(frac) = seek_frac {
        let target_s = frac * state.replay.schedule.total_compressed_s;
        state.seek_replay(target_s, live.snapshot.as_ref());
        ctx.request_repaint();
    }
    if exit_to_live {
        state.mode = SwarmMode::Live;
        state.selection = None;
        state.replay.scrub_dragging = false;
        state.pending_fit_all = true;
        ctx.request_repaint();
    }

    action
}

// ---------------------------------------------------------------------------
// Pass 7: Slide-Out Liquid Glass Inspectors (Core, Wire, Endpoint/Subagent, Spark)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn draw_right_inspector_panel(
    ctx: &mut Context,
    rect_area: Rect,
    glass_mat: Material,
    accent: AccentPreset,
    brands: &BrandTextureAtlas,
    state: &mut SwarmCanvasState,
    live: &LiveDataState,
    agg: FleetAggregate,
) -> SwarmAction {
    let Some(active_sel) = state
        .selection
        .clone()
        .or_else(|| state.last_drawn_selection.clone())
    else {
        return SwarmAction::None;
    };

    let mut action = SwarmAction::None;
    let mut close_clicked = false;
    let mut focus_clicked = false;
    let mut next_selection: Option<SwarmSelection> = None;
    let mut toggle_focus_core: Option<Option<String>> = None;
    let mut copy_payload: Option<String> = None;
    let mut enter_replay_6h = false;
    let mut pod_run_override: Option<(String, String)> = None;
    let mut next_stream_filter: Option<InspectorStreamFilter> = None;

    let mut panel_mat = glass_mat;
    panel_mat.tint = Some(BG_SURFACE.alpha(if ctx.theme.reduce_transparency {
        0.96
    } else {
        0.82
    }));

    Panel::new("swarm_inspector_glass", rect_area)
        .corner(Corner::Radius(16.0))
        .material(panel_mat)
        .padding(14.0)
        .order(Order::Bar)
        .show(ctx, |ui| {
            let (eyebrow, badge_col) = match &active_sel {
                SwarmSelection::Core(_) => ("ORCHESTRATOR", accent.accent_color()),
                SwarmSelection::Wire(_) => ("ROUTE CONDUIT", SEMANTIC_TEAL),
                SwarmSelection::Pod(_) => ("ENDPOINT NODE", DOT_OK),
                SwarmSelection::Petal(_) => ("SUBAGENT WORKER", SEMANTIC_PURPLE),
                SwarmSelection::Spark(_) => ("TOOL & VERIFY", SWARM_TOOL_INK),
            };

            let hdr_w = ui.available_width();
            let hdr_rect = ui.allocate(vec2(hdr_w, 28.0));
            ui.row_in_rect("swarm_insp_hdr", hdr_rect, |ui| {
                ui.spacing = 0.0;
                draw_rfc_pill(ui, eyebrow, Some(badge_col), true);

                let btns_w = 60.0 + 6.0 + 28.0;
                let spacer = (ui.available_width() - btns_w).max(4.0);
                ui.space(spacer);

                if swarm_hud_button(ui, "Focus", None, 60.0, true, false) {
                    focus_clicked = true;
                }
                ui.space(6.0);
                if swarm_icon_close_button(ui) {
                    close_clicked = true;
                }
            });

            ui.space(8.0);
            ui.separator();
            ui.space(8.0);

            let graph = state.active_graph();

            ScrollArea::new()
                .id("swarm_inspector_scroll")
                .fade(10.0, 10.0)
                .show(ui, |ui| match &active_sel {
                    SwarmSelection::Core(core_key) => {
                        draw_core_inspector_body(
                            ui,
                            core_key,
                            state.focused_core_key.as_deref(),
                            brands,
                            graph,
                            live,
                            agg,
                            state.mode,
                            state.replay.playing,
                            &mut next_selection,
                            &mut toggle_focus_core,
                            &mut enter_replay_6h,
                            &mut action,
                        );
                    }
                    SwarmSelection::Wire(req_id) => {
                        draw_wire_inspector_body(
                            ui,
                            req_id,
                            accent,
                            brands,
                            graph,
                            &mut next_selection,
                            &mut copy_payload,
                            &mut action,
                        );
                    }
                    SwarmSelection::Pod(ep_id) => {
                        draw_endpoint_inspector_body(
                            ui,
                            ep_id,
                            None,
                            accent,
                            brands,
                            state.inspector_stream_filter,
                            graph,
                            live,
                            &mut next_selection,
                            &mut pod_run_override,
                            &mut next_stream_filter,
                            &mut copy_payload,
                            &mut action,
                        );
                    }
                    SwarmSelection::Petal(req_id) => {
                        let ep_id = graph
                            .petals
                            .get(req_id)
                            .map(|p| p.endpoint_id.clone())
                            .or_else(|| graph.runs.get(req_id).map(|r| r.endpoint_id.clone()))
                            .unwrap_or_default();
                        draw_endpoint_inspector_body(
                            ui,
                            &ep_id,
                            Some(req_id.as_str()),
                            accent,
                            brands,
                            state.inspector_stream_filter,
                            graph,
                            live,
                            &mut next_selection,
                            &mut pod_run_override,
                            &mut next_stream_filter,
                            &mut copy_payload,
                            &mut action,
                        );
                    }
                    SwarmSelection::Spark(spark_id) => {
                        draw_spark_inspector_body(
                            ui,
                            spark_id,
                            graph,
                            &mut next_selection,
                            &mut copy_payload,
                        );
                    }
                });
        });

    if let Some(next_focus) = toggle_focus_core {
        state.focused_core_key = next_focus;
        state.pending_fit_all = true;
        ctx.request_repaint();
    }
    if let Some((ep, rid)) = pod_run_override
        && let Some(pod) = state.active_graph_mut().pods.get_mut(&ep)
    {
        pod.selected_run_override = Some(rid);
    }
    if let Some(sf) = next_stream_filter {
        state.inspector_stream_filter = sf;
    }
    if let Some(text) = copy_payload {
        ctx.copy_text(text);
        ctx.toast(Some(Icon::Copy), "Copied to clipboard");
    }
    if let Some(sel) = next_selection {
        state.selection = Some(sel.clone());
        if state.auto_focus {
            state.focus_entity(&sel);
        }
        ctx.request_repaint();
    } else if focus_clicked {
        state.auto_fit = false;
        state.focus_entity(&active_sel);
        ctx.request_repaint();
    }
    if close_clicked {
        state.selection = None;
        ctx.request_repaint();
    }
    if enter_replay_6h {
        state.selection = None;
        state.mode = SwarmMode::Replay;
        state.replay.window_idx = 1; // 6H overnight window
        state.replay.demo_synthetic = false;
        let since_ms = compute_replay_since_ms(1);
        action = SwarmAction::FetchReplayTraces { since_ms };
        state.pending_fit_all = true;
        ctx.request_repaint();
    }

    action
}

#[allow(clippy::too_many_arguments)]
fn draw_core_inspector_body(
    ui: &mut Ui,
    core_key: &str,
    focused_core_key: Option<&str>,
    brands: &BrandTextureAtlas,
    graph: &SwarmGraph,
    live: &LiveDataState,
    agg: FleetAggregate,
    mode: SwarmMode,
    replay_playing: bool,
    next_selection: &mut Option<SwarmSelection>,
    toggle_focus_core: &mut Option<Option<String>>,
    enter_replay_6h: &mut bool,
    action: &mut SwarmAction,
) {
    let cores = graph.active_cores();
    let multi_core = cores.len() > 1;
    let orch = cores
        .iter()
        .find(|(k, _, _)| k == core_key)
        .map(|(_, _, st)| st.clone())
        .or_else(|| cores.first().map(|(_, _, st)| st.clone()))
        .unwrap_or_else(|| graph.orchestrator.clone());
    let resolved_key = cores
        .iter()
        .find(|(k, _, _)| k == core_key)
        .map(|(k, _, _)| k.clone())
        .unwrap_or_else(|| SwarmGraph::normalize_orch_key(&orch.name));

    // Per-Core metrics when 2+ Cores are active (shows strictly the clicked Core!)
    let core_runs: Vec<&SwarmRun> = if multi_core {
        graph
            .runs
            .values()
            .filter(|r| SwarmGraph::normalize_orch_key(&r.orchestrator) == resolved_key)
            .collect()
    } else {
        graph.runs.values().collect()
    };
    let core_agg = if multi_core {
        let mut a = FleetAggregate {
            active_routes: 0,
            total_routes: core_runs.len(),
            aggregate_tps: 0.0,
            total_prompt_tokens: 0,
            total_completion_tokens: 0,
            total_reasoning_tokens: 0,
            error_count: 0,
            completed_count: 0,
        };
        for r in &core_runs {
            if !r.phase.is_terminal() {
                a.active_routes += 1;
                a.aggregate_tps += r.effective_tps();
            } else if r.phase == SwarmPhase::Error {
                a.error_count += 1;
            } else {
                a.completed_count += 1;
            }
            a.total_prompt_tokens = a.total_prompt_tokens.saturating_add(r.prompt_tokens);
            a.total_completion_tokens = a
                .total_completion_tokens
                .saturating_add(r.effective_completion_tokens());
            a.total_reasoning_tokens = a
                .total_reasoning_tokens
                .saturating_add(r.reasoning_tokens);
        }
        a
    } else {
        agg
    };

    let (status_lbl, status_col, is_active) = orchestrator_status_presentation(
        &orch.status,
        core_agg.active_routes,
        mode,
        replay_playing,
    );
    let (core_brand, _) = infer_orchestrator_brand(&orch.name);
    let core_rim_col = graph.core_rim_color(&resolved_key, &cores);
    let core_brand_tex = brands.image_for(&orch.name, "", None, None);

    // Core Hero Title with Full-Color Brand Medallion (shows ONLY the clicked Core — zero picker clutter)
    {
        let title_w = ui.available_width();
        let title_r = ui.allocate(vec2(title_w, 26.0));
        let title_lay = ui.layout_text(
            &truncate_chars(&orch.name, 28),
            &TextStyle::new(16.0).weight(Weight::Bold),
        );
        let mono_ch: String = orch
            .name
            .chars()
            .next()
            .unwrap_or('O')
            .to_ascii_uppercase()
            .to_string();
        let mono_lay = (core_brand == EndpointBrand::Generic && core_brand_tex.is_none())
            .then(|| ui.layout_text(&mono_ch, &TextStyle::new(10.0).weight(Weight::Bold)));
        let mut p = ui.painter();
        draw_brand_emblem(
            &mut p,
            vec2(title_r.min.x + 12.0, title_r.center().y),
            11.0,
            core_brand,
            core_brand_tex,
            core_rim_col,
            mono_lay.as_ref(),
        );
        let title_clip = Rect {
            min: vec2(title_r.min.x + 30.0, title_r.min.y),
            max: title_r.max,
        }
        .intersect(p.clip);
        if title_clip.is_positive() {
            p.clip = title_clip;
            p.text(
                vec2(
                    title_r.min.x + 30.0,
                    title_r.center().y - title_lay.size.y * 0.5,
                ),
                &title_lay,
                TEXT_PRIMARY,
            );
        }
    }
    ui.space(6.0);

    ui.horizontal(|ui| {
        ui.spacing = 6.0;
        draw_rfc_pill(ui, status_lbl, Some(status_col), is_active);
        if orch.active_sessions.len() >= 2 {
            draw_rfc_pill(
                ui,
                &format!("{} chats", orch.active_sessions.len()),
                Some(core_rim_col),
                true,
            );
        } else if let Some(ref sid) = orch.session_id {
            draw_rfc_pill(ui, &truncate_chars(sid, 14), None, false);
        }
        if multi_core || focused_core_key.is_some() {
            let is_focused = focused_core_key == Some(resolved_key.as_str());
            let focus_lbl = if is_focused { "All Cores" } else { "Focus" };
            let focus_w = if is_focused { 76.0 } else { 58.0 };
            if swarm_compact_pill_btn(
                ui,
                focus_lbl,
                focus_w,
                is_focused,
                Some(if is_focused {
                    SEMANTIC_AMBER
                } else {
                    SEMANTIC_TEAL
                }),
            ) {
                *toggle_focus_core = Some(if is_focused {
                    None
                } else {
                    Some(resolved_key.clone())
                });
            }
        }
    });

    if orch.goal.is_some() || orch.active_task.is_some() || orch.detail.is_some() {
        ui.space(10.0);
        draw_recessed_card(ui, |ui| {
            if let Some(ref goal) = orch.goal {
                ui.styled_text(
                    "CURRENT GOAL",
                    TextStyle::new(9.5).weight(Weight::Semibold).mono(),
                    TEXT_MUTED,
                );
                ui.space(3.0);
                ui.styled_text(goal, TextStyle::new(12.0), TEXT_PRIMARY);
            }
            if let Some(ref task) = orch.active_task {
                ui.space(6.0);
                ui.styled_text(
                    "ACTIVE TASK",
                    TextStyle::new(9.5).weight(Weight::Semibold).mono(),
                    TEXT_MUTED,
                );
                ui.space(2.0);
                ui.styled_text(task, TextStyle::new(11.5).mono(), SWARM_OUTPUT_INK);
            }
            if let Some(ref detail) = orch.detail {
                ui.space(4.0);
                ui.styled_text(detail, TextStyle::new(11.0), TEXT_SECONDARY);
            }
        });
    }

    ui.space(10.0);
    let online_nodes = count_online_nodes(live.snapshot.as_ref(), live.connected);
    ui.horizontal(|ui| {
        ui.spacing = 6.0;
        draw_rfc_pill(
            ui,
            &format!(
                "{online_nodes} node{} online",
                if online_nodes == 1 { "" } else { "s" }
            ),
            Some(if online_nodes > 0 { DOT_OK } else { DOT_IDLE }),
            false,
        );
        for peer in live.swarm_connected_peers.iter().take(3) {
            draw_rfc_pill(
                ui,
                &format!("WS {}", truncate_chars(peer, 12)),
                Some(SEMANTIC_TEAL),
                false,
            );
        }
    });

    // 4 Compact Liquid Glass KPI Tiles
    ui.space(12.0);
    let total_tok_str = format!(
        "{}/{}/{}",
        format_compact_count(core_agg.total_prompt_tokens),
        format_compact_count(core_agg.total_completion_tokens),
        format_compact_count(core_agg.total_reasoning_tokens),
    );
    let err_pct = core_agg.error_rate_pct();
    let err_str = format!("{err_pct:.1}%");

    ui.grid(2, 8.0, |ui, col| match col {
        0 => draw_inspector_kpi_tile(
            ui,
            "ACTIVE ROUTES",
            &format!("{} / {}", core_agg.active_routes, core_agg.total_routes),
            if core_agg.active_routes > 0 {
                DOT_OK
            } else {
                TEXT_PRIMARY
            },
        ),
        _ => draw_inspector_kpi_tile(
            ui,
            if multi_core { "CORE SPEED" } else { "FLEET SPEED" },
            &format_tps(core_agg.aggregate_tps),
            if core_agg.aggregate_tps > 0.0 {
                DOT_OK
            } else {
                TEXT_SECONDARY
            },
        ),
    });
    ui.space(8.0);
    ui.grid(2, 8.0, |ui, col| match col {
        0 => draw_inspector_kpi_tile(ui, "TOKENS (IN/OUT/THK)", &total_tok_str, SWARM_OUTPUT_INK),
        _ => draw_inspector_kpi_tile(
            ui,
            "ERROR RATE",
            &err_str,
            if core_agg.error_count > 0 { DOT_BAD } else { DOT_OK },
        ),
    });

    // 24H Saved SQLite Telemetry & Cloud Spend Saved Scorecard
    if let Some(ref analytics) = live.trace_analytics
        && analytics.total_calls > 0
    {
        ui.space(10.0);
        draw_saved_analytics_card(ui, analytics);
    }

    // Live Fleet Throughput Oscilloscope Waveform (real sampled tok/s history)
    if graph.fleet_tps_history.len() >= 2
        && graph.fleet_tps_history.iter().any(|&v| v > 0.5)
    {
        let peak_tps = graph
            .fleet_tps_history
            .iter()
            .copied()
            .fold(0.0_f32, f32::max);
        let cur_tps = agg.aggregate_tps as f32;
        ui.space(10.0);
        draw_recessed_card(ui, |ui| {
            let hdr_w = ui.available_width();
            let hdr_r = ui.allocate(vec2(hdr_w, 14.0));
            let title_lay = ui.layout_text(
                "FLEET THROUGHPUT WAVEFORM",
                &TextStyle::new(9.2).weight(Weight::Semibold).mono(),
            );
            let stat_str = format!(
                "Now {} · Peak {}",
                format_compact_tps(cur_tps as f64),
                format_compact_tps(peak_tps as f64)
            );
            let stat_lay = ui.layout_text(
                &stat_str,
                &TextStyle::new(9.2).weight(Weight::Semibold).mono(),
            );
            {
                let mut p = ui.painter();
                p.text(hdr_r.min, &title_lay, TEXT_MUTED);
                p.text(
                    vec2(hdr_r.max.x - stat_lay.size.x, hdr_r.min.y),
                    &stat_lay,
                    if agg.active_routes > 0 { DOT_OK } else { TEXT_SECONDARY },
                );
            }
            ui.space(6.0);
            let wave_w = ui.available_width();
            let wave_r = ui.allocate(vec2(wave_w, 34.0));
            let mut p = ui.painter();
            p.fill(wave_r, 6.0, BG_BLACK.alpha(0.60));
            p.stroke(wave_r, 6.0, 1.0, BORDER_SUBTLE);
            draw_tps_sparkline(
                &mut p,
                wave_r.shrink2(vec2(6.0, 4.0)),
                &graph.fleet_tps_history,
                if agg.active_routes > 0 { DOT_OK } else { SEMANTIC_TEAL },
                agg.active_routes > 0,
            );
        });
    }

    // Fleet Threads & Speed Breakdown (collision-free per-node color bars; click to inspect pod)
    struct NodeFleetRow {
        node_name: String,
        active_n: usize,
        total_n: usize,
        node_tps: f64,
        sig_col: Color,
        pod_id: Option<String>,
    }
    let mut node_buckets: BTreeMap<String, NodeFleetRow> = BTreeMap::new();
    for run in &core_runs {
        let key = run.node.trim().to_ascii_lowercase();
        let pod_opt = graph.pods.get(&run.endpoint_id);
        let col = pod_opt
            .map(|p| p.color)
            .unwrap_or_else(|| graph.lookup_node_color(&run.node, &run.model, run.backend));
        let pod_id = pod_opt.map(|p| p.id.clone());
        let entry = node_buckets.entry(key).or_insert_with(|| NodeFleetRow {
            node_name: run.node.clone(),
            active_n: 0,
            total_n: 0,
            node_tps: 0.0,
            sig_col: col,
            pod_id: pod_id.clone(),
        });
        if entry.pod_id.is_none() && pod_id.is_some() {
            entry.pod_id = pod_id;
        }
        entry.total_n += 1;
        if !run.phase.is_terminal() {
            entry.active_n += 1;
            entry.node_tps += run.effective_tps();
        }
    }
    if !node_buckets.is_empty() {
        let mut rows: Vec<NodeFleetRow> = node_buckets.into_values().collect();
        rows.sort_by(|a, b| {
            b.node_tps
                .partial_cmp(&a.node_tps)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| b.active_n.cmp(&a.active_n))
                .then_with(|| a.node_name.cmp(&b.node_name))
        });
        let max_tps = rows.iter().map(|r| r.node_tps).fold(1.0_f64, f64::max);

        ui.space(12.0);
        draw_recessed_card(ui, |ui| {
            ui.styled_text(
                "FLEET THREADS & SPEED",
                TextStyle::new(9.5).weight(Weight::Semibold).mono(),
                TEXT_MUTED,
            );
            ui.space(6.0);
            for (idx, row) in rows.iter().take(6).enumerate() {
                let NodeFleetRow {
                    node_name,
                    active_n,
                    total_n,
                    node_tps,
                    sig_col,
                    pod_id,
                } = row;
                if idx > 0 {
                    ui.space(6.0);
                }
                let row_w = ui.available_width();
                let r = ui.allocate(vec2(row_w, 28.0));
                let row_id = ui.make_id(("core_fleet_row", node_name));
                let clickable = pod_id.is_some();
                let resp = ui.interact(
                    row_id,
                    r.expand2(vec2(4.0, 2.0)),
                    if clickable { Sense::Click } else { Sense::Hover },
                );
                if resp.hovered && clickable {
                    ui.ctx.cursor = Cursor::Pointer;
                }
                if resp.clicked
                    && let Some(pid) = pod_id
                {
                    *next_selection = Some(SwarmSelection::Pod(pid.clone()));
                }

                let node_txt = format!("[{}]", truncate_chars(&node_name.to_ascii_uppercase(), 10));
                let threads_txt = if *active_n > 0 {
                    format!("{active_n} thread{}", if *active_n == 1 { "" } else { "s" })
                } else {
                    format!("{total_n} recent")
                };
                let tps_txt = if *node_tps > 0.0 {
                    format_compact_tps(*node_tps)
                } else {
                    "idle".to_string()
                };

                let n_lay =
                    ui.layout_text(&node_txt, &TextStyle::new(9.5).weight(Weight::Semibold).mono());
                let th_lay = ui.layout_text(
                    &threads_txt,
                    &TextStyle::new(10.0).weight(Weight::Medium).mono(),
                );
                let sp_lay =
                    ui.layout_text(&tps_txt, &TextStyle::new(10.5).weight(Weight::Bold).mono());

                let mut p = ui.painter();
                if resp.hovered && clickable {
                    p.fill(
                        r.expand2(vec2(4.0, 2.0)),
                        6.0,
                        sig_col.alpha(0.08),
                    );
                }
                let nb_w = n_lay.size.x + 10.0;
                let nb_rect = Rect::from_min_size(r.min, vec2(nb_w, 17.0));
                p.fill(nb_rect, 4.5, BG_BLACK.lerp(*sig_col, 0.16).alpha(0.85));
                p.stroke(
                    nb_rect,
                    4.5,
                    1.0,
                    sig_col.alpha(if resp.hovered && clickable { 0.95 } else { 0.72 }),
                );
                p.text_centered(nb_rect, &n_lay, sig_col.lerp(TEXT_PRIMARY, 0.35), 1.0);

                p.text(
                    vec2(nb_rect.max.x + 7.0, nb_rect.center().y - th_lay.size.y * 0.5),
                    &th_lay,
                    if *active_n > 0 { TEXT_PRIMARY } else { TEXT_MUTED },
                );
                p.text(
                    vec2(r.max.x - sp_lay.size.x, nb_rect.center().y - sp_lay.size.y * 0.5),
                    &sp_lay,
                    if *node_tps > 0.0 {
                        sig_col.lerp(TEXT_PRIMARY, 0.25)
                    } else {
                        TEXT_MUTED
                    },
                );

                let bar_rect =
                    Rect::from_min_size(vec2(r.min.x, r.min.y + 22.0), vec2(r.width(), 4.5));
                p.fill(bar_rect, Corner::Capsule, BG_BLACK.alpha(0.68));
                let frac = if *node_tps > 0.0 {
                    (*node_tps / max_tps).clamp(0.08, 1.0) as f32
                } else if *active_n > 0 {
                    0.18
                } else {
                    0.0
                };
                if frac > 0.0 {
                    let fill_rect = Rect::from_min_size(
                        bar_rect.min,
                        vec2((bar_rect.width() * frac).max(6.0), bar_rect.height()),
                    );
                    p.fill(fill_rect, Corner::Capsule, sig_col.alpha(0.92));
                }
            }
        });
    }

    // Live Dispatch Feed
    ui.space(12.0);
    ui.styled_text(
        "LIVE DISPATCH FEED",
        TextStyle::new(10.0).weight(Weight::Semibold).mono(),
        TEXT_MUTED,
    );
    ui.space(6.0);

    let mut recent: Vec<&SwarmRun> = core_runs;
    recent.sort_by_key(|r| std::cmp::Reverse(r.order_idx));

    let mut showed_replay_cta = false;
    if recent.is_empty() {
        draw_recessed_card(ui, |ui| {
            ui.styled_text(
                "No live routes in flight. Stream requests, click Test Pulse, or inspect saved traces below.",
                TextStyle::new(11.2),
                TEXT_MUTED,
            );
            if mode == SwarmMode::Live {
                ui.space(8.0);
                let bw = ui.available_width();
                if swarm_hud_button(ui, "Replay Last 6H", Some(SEMANTIC_TEAL), bw, true, true) {
                    *enter_replay_6h = true;
                }
                showed_replay_cta = true;
            }
        });
    } else {
        for run in recent.into_iter().take(8) {
            let w = ui.available_width();
            let row_h = 54.0;
            let resp = ui.allocate_response(vec2(w, row_h), Sense::Click);
            if resp.hovered {
                ui.ctx.cursor = Cursor::Pointer;
            }
            let ph_col = phase_primary_color(run.phase, AccentPreset::ProMonochrome);
            let node_col = graph
                .pods
                .get(&run.endpoint_id)
                .map(|p| p.color)
                .unwrap_or_else(|| graph.lookup_node_color(&run.node, &run.model, run.backend));
            let head = format!(
                "[{}] {}",
                truncate_chars(&run.node, 10),
                truncate_chars(&run.model, 22)
            );
            let meta = format!(
                "{} · {}",
                run.phase.label(),
                if run.effective_tps() > 0.0 {
                    format_compact_tps(run.effective_tps())
                } else {
                    format!("{:.0}ms", run.effective_latency_ms())
                }
            );
            let snippet = if !run.prompt_preview.trim().is_empty() {
                truncate_chars(&collapse_whitespace(&run.prompt_preview), 44)
            } else if let Some(ref task) = run.task_type {
                format!("task: {task}")
            } else {
                run.request_id.clone()
            };

            let head_lay = ui.layout_text(&head, &TextStyle::new(11.5).weight(Weight::Semibold));
            let meta_lay =
                ui.layout_text(&meta, &TextStyle::new(10.0).weight(Weight::Medium).mono());
            let snip_lay = ui.layout_text(&snippet, &TextStyle::new(10.5));

            {
                let mut p = ui.painter();
                draw_glass_card_frame(&mut p, resp.rect, 10.0, resp.hovered);
                let dot_c = vec2(resp.rect.min.x + 12.0, resp.rect.min.y + 15.0);
                p.fill(
                    Rect::from_center_size(dot_c, Vec2::splat(6.0)),
                    Corner::Capsule,
                    if run.phase == SwarmPhase::Error {
                        DOT_BAD
                    } else {
                        ph_col.lerp(node_col, 0.35)
                    },
                );
                let head_clip = Rect {
                    min: vec2(resp.rect.min.x + 21.0, resp.rect.min.y + 6.0),
                    max: vec2(
                        (resp.rect.max.x - 14.0 - meta_lay.size.x).max(resp.rect.min.x + 48.0),
                        resp.rect.min.y + 26.0,
                    ),
                }
                .intersect(p.clip);
                if head_clip.is_positive() {
                    let old_clip = p.clip;
                    p.clip = head_clip;
                    p.text(
                        vec2(resp.rect.min.x + 21.0, resp.rect.min.y + 8.0),
                        &head_lay,
                        TEXT_PRIMARY,
                    );
                    p.clip = old_clip;
                }
                p.text(
                    vec2(
                        resp.rect.max.x - 10.0 - meta_lay.size.x,
                        resp.rect.min.y + 9.0,
                    ),
                    &meta_lay,
                    if run.phase == SwarmPhase::Error {
                        DOT_BAD
                    } else {
                        TEXT_SECONDARY
                    },
                );
                let snip_clip = Rect {
                    min: vec2(resp.rect.min.x + 12.0, resp.rect.min.y + 28.0),
                    max: vec2(resp.rect.max.x - 10.0, resp.rect.max.y - 4.0),
                }
                .intersect(p.clip);
                if snip_clip.is_positive() {
                    let old_clip = p.clip;
                    p.clip = snip_clip;
                    p.text(
                        vec2(resp.rect.min.x + 12.0, resp.rect.min.y + 30.0),
                        &snip_lay,
                        TEXT_MUTED,
                    );
                    p.clip = old_clip;
                }
            }

            if resp.clicked() {
                let wire_exists = graph.petals.contains_key(&run.request_id)
                    || graph.pods.values().any(|p| p.primary_run_id == run.request_id);
                if wire_exists {
                    *next_selection = Some(SwarmSelection::Wire(run.request_id.clone()));
                } else if graph.pods.contains_key(&run.endpoint_id) {
                    *next_selection = Some(SwarmSelection::Pod(run.endpoint_id.clone()));
                }
            }
            ui.space(6.0);
        }
    }

    // Saved SQLite Traces (1-click jump straight into Traces Waterfall + Hardware Context)
    if let Some(ref tl) = live.traces_list
        && !tl.spans.is_empty()
    {
        let (_, parsed_ws) = split_orchestrator_id(&orch.name);
        let ws_filter = orch.workspace.clone().or(parsed_ws);
        let matched_ws: Vec<&LlmSpanSummary> = ws_filter
            .as_deref()
            .map(|ws| {
                let wsl = ws.trim().to_ascii_lowercase();
                if wsl.is_empty() {
                    Vec::new()
                } else {
                    tl.spans
                        .iter()
                        .filter(|sp| {
                            sp.project_name.to_ascii_lowercase().contains(&wsl)
                                || sp.span_name.to_ascii_lowercase().contains(&wsl)
                                || sp.input_preview.to_ascii_lowercase().contains(&wsl)
                        })
                        .collect()
                }
            })
            .unwrap_or_default();

        let (section_lbl, spans_to_show): (String, Vec<&LlmSpanSummary>) = if !matched_ws.is_empty()
        {
            let ws_name = ws_filter.as_deref().unwrap_or("PROJECT");
            (
                format!(
                    "SAVED TRACES · {} ({})",
                    truncate_chars(&ws_name.to_ascii_uppercase(), 14),
                    matched_ws.len()
                ),
                matched_ws,
            )
        } else {
            (
                format!("SAVED TRACES · SQLITE ({})", tl.total.max(tl.spans.len())),
                tl.spans.iter().collect(),
            )
        };

        ui.space(10.0);
        ui.styled_text(
            &section_lbl,
            TextStyle::new(10.0).weight(Weight::Semibold).mono(),
            TEXT_MUTED,
        );
        ui.space(6.0);

        for sp in spans_to_show.into_iter().take(8) {
            let n_col = graph.lookup_node_color(
                &sp.node,
                &sp.model,
                backend_from_provider_str(&sp.provider),
            );
            if draw_saved_trace_card(ui, sp, n_col) {
                *action = SwarmAction::JumpToTrace {
                    trace_id: sp.trace_id.clone(),
                };
            }
            ui.space(6.0);
        }

        if mode == SwarmMode::Live && !showed_replay_cta {
            ui.space(4.0);
            let bw = ui.available_width();
            if swarm_hud_button(ui, "Replay Last 6H", Some(SEMANTIC_TEAL), bw, true, false) {
                *enter_replay_6h = true;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_wire_inspector_body(
    ui: &mut Ui,
    req_id: &str,
    accent: AccentPreset,
    brands: &BrandTextureAtlas,
    graph: &SwarmGraph,
    next_selection: &mut Option<SwarmSelection>,
    copy_payload: &mut Option<String>,
    action: &mut SwarmAction,
) {
    let Some(run) = graph.runs.get(req_id) else {
        ui.styled_text("Route has expired.", TextStyle::new(12.0), TEXT_MUTED);
        return;
    };

    let ph_col = phase_primary_color(run.phase, accent);
    let pod_info = graph.pods.get(&run.endpoint_id);
    let brand = pod_info
        .map(|p| p.brand)
        .unwrap_or_else(|| infer_endpoint_brand(&run.node, &run.model, run.backend, None, None));
    let node_col = pod_info
        .map(|p| p.color)
        .unwrap_or_else(|| graph.lookup_node_color(&run.node, &run.model, run.backend));

    // Visual Breadcrumb with Brand Emblem
    let mut crumb = format!(
        "{}  →  [{}] {}",
        truncate_chars(&run.orchestrator, 14),
        run.node,
        truncate_chars(&run.model, 24)
    );
    if run.is_petal {
        let sub = run
            .agent_name
            .as_deref()
            .filter(|s| !s.is_empty())
            .unwrap_or("subagent");
        crumb.push_str(&format!("  →  {sub}"));
    }
    draw_recessed_card(ui, |ui| {
        let row_w = ui.available_width();
        let hdr_r = ui.allocate(vec2(row_w, 20.0));
        let lbl_lay = ui.layout_text(
            "ROUTE BREADCRUMB",
            &TextStyle::new(9.5).weight(Weight::Semibold).mono(),
        );
        let br_lay = ui.layout_text(
            brand.display_label(),
            &TextStyle::new(9.5).weight(Weight::Semibold).mono(),
        );
        let mono_ch: String = run
            .node
            .chars()
            .next()
            .unwrap_or('E')
            .to_ascii_uppercase()
            .to_string();
        let mono_lay = (brand == EndpointBrand::Generic)
            .then(|| ui.layout_text(&mono_ch, &TextStyle::new(9.0).weight(Weight::Bold)));
        let wire_brand_tex = brands.image_for(&run.node, &run.model, None, Some(run.backend));
        {
            let mut p = ui.painter();
            let emb_c = vec2(hdr_r.min.x + 9.0, hdr_r.center().y);
            draw_brand_emblem(
                &mut p,
                emb_c,
                8.5,
                brand,
                wire_brand_tex,
                node_col,
                mono_lay.as_ref(),
            );
            p.text(
                vec2(hdr_r.min.x + 24.0, hdr_r.center().y - lbl_lay.size.y * 0.5),
                &lbl_lay,
                TEXT_MUTED,
            );
            p.text(
                vec2(
                    hdr_r.max.x - br_lay.size.x,
                    hdr_r.center().y - br_lay.size.y * 0.5,
                ),
                &br_lay,
                node_col.lerp(TEXT_PRIMARY, 0.35),
            );
        }
        ui.space(5.0);
        ui.styled_text(
            &crumb,
            TextStyle::new(12.0).weight(Weight::Semibold),
            TEXT_PRIMARY,
        );
        if !run.asked_model.is_empty() && run.asked_model != run.model {
            ui.space(3.0);
            ui.styled_text(
                &format!("Asked: {}", truncate_chars(&run.asked_model, 36)),
                TextStyle::new(10.0).mono(),
                TEXT_MUTED,
            );
        }
        if let Some(ref parent_id) = run.parent_request_id {
            ui.space(2.0);
            ui.styled_text(
                &format!("Parent: {}", truncate_chars(parent_id, 28)),
                TextStyle::new(10.0).mono(),
                SWARM_THINK_INK.alpha(0.85),
            );
        }
    });

    ui.space(8.0);
    ui.horizontal(|ui| {
        ui.spacing = 6.0;
        draw_rfc_pill(ui, run.phase.label(), Some(ph_col), true);
        if let Some(ref tt) = run.task_type {
            draw_rfc_pill(ui, tt, Some(SEMANTIC_PURPLE), false);
        }
        if let Some(att) = run.attempt {
            draw_rfc_pill(ui, &format!("try #{att}"), None, false);
        }
    });

    if let Some(ref reason) = run.route_reason {
        ui.space(8.0);
        draw_recessed_card(ui, |ui| {
            ui.styled_text(
                "ROUTING REASON",
                TextStyle::new(9.5).weight(Weight::Semibold).mono(),
                TEXT_MUTED,
            );
            ui.space(3.0);
            ui.styled_text(reason, TextStyle::new(11.5), SWARM_OUTPUT_INK);
        });
    }

    // Live Metrics 2x2 Grid
    ui.space(10.0);
    let ttft_str = run
        .ttft_ms
        .map(|v| format!("{v:.0} ms"))
        .unwrap_or_else(|| "—".to_string());
    let lat_str = format!("{:.0} ms", run.effective_latency_ms());
    let tok_str = format!(
        "{} in · {} out",
        run.prompt_tokens,
        run.effective_completion_tokens()
    );

    ui.grid(2, 8.0, |ui, col| match col {
        0 => draw_inspector_kpi_tile(
            ui,
            "DECODE SPEED",
            &format_tps(run.effective_tps()),
            if run.effective_tps() > 0.0 {
                DOT_OK
            } else {
                TEXT_SECONDARY
            },
        ),
        _ => draw_inspector_kpi_tile(ui, "TTFT", &ttft_str, SWARM_TOOL_INK),
    });
    ui.space(8.0);
    ui.grid(2, 8.0, |ui, col| match col {
        0 => draw_inspector_kpi_tile(ui, "LATENCY", &lat_str, TEXT_PRIMARY),
        _ => draw_inspector_kpi_tile(ui, "TOKENS", &tok_str, SWARM_OUTPUT_INK),
    });

    // Clean Timing & Flow Breakdown (TTFT vs Decode stacked bar — NO $ saved ticker!)
    ui.space(10.0);
    let ttft_ms = run.ttft_ms.unwrap_or(0.0).max(0.0);
    let total_ms = run.effective_latency_ms().max(ttft_ms).max(1.0);
    let decode_ms = (total_ms - ttft_ms).max(0.0);
    let ttft_frac = if run.ttft_ms.is_some() {
        (ttft_ms / total_ms).clamp(0.04, 0.96) as f32
    } else if run.phase == SwarmPhase::Prompting {
        1.0
    } else {
        0.12
    };

    draw_recessed_card(ui, |ui| {
        ui.styled_text(
            "TIMING & FLOW BREAKDOWN",
            TextStyle::new(9.5).weight(Weight::Semibold).mono(),
            TEXT_MUTED,
        );
        ui.space(6.0);

        let bar_w = ui.available_width();
        let bar_rect = ui.allocate(vec2(bar_w, 8.0));
        {
            let mut p = ui.painter();
            p.fill(bar_rect, Corner::Capsule, BG_BLACK.alpha(0.75));
            let ttft_w = (bar_rect.width() * ttft_frac).clamp(4.0, bar_rect.width());
            let ttft_rect = Rect::from_min_size(bar_rect.min, vec2(ttft_w, bar_rect.height()));
            p.fill(ttft_rect, Corner::Capsule, SEMANTIC_TEAL.alpha(0.92));
            let dec_w = (bar_rect.width() - ttft_w - 2.0).max(0.0);
            if dec_w >= 3.0 && run.phase != SwarmPhase::Prompting {
                let dec_rect = Rect::from_min_size(
                    vec2(bar_rect.min.x + ttft_w + 2.0, bar_rect.min.y),
                    vec2(dec_w, bar_rect.height()),
                );
                p.fill(
                    dec_rect,
                    Corner::Capsule,
                    node_col.lerp(DOT_OK, 0.35).alpha(0.92),
                );
            }
        }

        ui.space(6.0);
        let timing_line = format!(
            "TTFT {:.0}ms  ·  Decode {:.0}ms  ·  Total {:.0}ms",
            ttft_ms, decode_ms, total_ms
        );
        ui.styled_text(&timing_line, TextStyle::new(10.5).mono(), TEXT_SECONDARY);
    });

    if let Some(ref err) = run.error {
        ui.space(10.0);
        draw_tinted_card(ui, DOT_BAD, |ui| {
            ui.styled_text(
                &format!("ERROR (HTTP {})", run.status_code),
                TextStyle::new(10.0).weight(Weight::Bold).mono(),
                DOT_BAD,
            );
            ui.space(3.0);
            ui.styled_text(err, TextStyle::new(11.5).mono(), TEXT_PRIMARY);
        });
    }

    // Dispatched Prompt Card
    ui.space(12.0);
    let full_prompt_for_copy = match &run.system_preview {
        Some(sys) if !sys.is_empty() => {
            format!("[SYSTEM]\n{sys}\n\n[PROMPT]\n{}", run.prompt_preview)
        }
        _ => run.prompt_preview.clone(),
    };
    let is_truncated = run.prompt_preview.len() >= 8100;

    draw_recessed_card(ui, |ui| {
        let row_w = ui.available_width();
        let hdr_r = ui.allocate(vec2(row_w, 24.0));
        ui.row_in_rect("wire_prompt_hdr", hdr_r, |ui| {
            ui.spacing = 0.0;
            ui.styled_text(
                "DISPATCHED PROMPT",
                TextStyle::new(10.0).weight(Weight::Semibold).mono(),
                TEXT_MUTED,
            );
            let curl_w = 72.0;
            let copy_w = 50.0;
            let right_w = curl_w + 5.0 + copy_w;
            let sp = (ui.available_width() - right_w).max(4.0);
            ui.space(sp);
            if swarm_hud_button(ui, "Copy curl", Some(SEMANTIC_TEAL), curl_w, true, false) {
                *copy_payload = Some(build_replay_curl_command(run));
            }
            ui.space(5.0);
            if swarm_hud_button(
                ui,
                "Copy",
                None,
                copy_w,
                !full_prompt_for_copy.is_empty(),
                false,
            ) {
                *copy_payload = Some(full_prompt_for_copy.clone());
            }
        });

        if let Some(ref sys) = run.system_preview
            && !sys.trim().is_empty()
        {
            ui.space(6.0);
            ui.styled_text(
                "SYSTEM",
                TextStyle::new(9.0).weight(Weight::Semibold).mono(),
                SWARM_THINK_INK,
            );
            ui.space(2.0);
            ui.styled_text(
                &truncate_chars(sys.trim(), 900),
                TextStyle::new(11.0).mono(),
                TEXT_SECONDARY,
            );
            ui.space(6.0);
            ui.separator();
        }

        ui.space(6.0);
        if run.prompt_preview.trim().is_empty() {
            ui.styled_text(
                "(Prompt preview unavailable — joined mid-stream)",
                TextStyle::new(11.0),
                TEXT_MUTED,
            );
        } else {
            ui.styled_text(
                &truncate_chars(run.prompt_preview.trim(), 3200),
                TextStyle::new(11.5).mono(),
                SWARM_OUTPUT_INK,
            );
        }

        if is_truncated {
            ui.space(6.0);
            ui.styled_text(
                "Truncated at 8 KiB wire preview limit — open Trace for full payload.",
                TextStyle::new(10.0),
                DOT_WARN,
            );
        }
    });

    ui.space(12.0);
    let btn_w = ((ui.available_width() - 8.0) * 0.5).max(100.0);
    ui.horizontal(|ui| {
        ui.spacing = 8.0;
        let target_label = if run.is_petal {
            "Inspect Subagent"
        } else {
            "Inspect Endpoint"
        };
        if swarm_hud_button(ui, target_label, Some(DOT_OK), btn_w, true, false) {
            if run.is_petal && graph.petals.contains_key(req_id) {
                *next_selection = Some(SwarmSelection::Petal(req_id.to_string()));
            } else if graph.pods.contains_key(&run.endpoint_id) {
                *next_selection = Some(SwarmSelection::Pod(run.endpoint_id.clone()));
            }
        }
        let has_trace = run.trace_id.is_some();
        if swarm_hud_button(
            ui,
            "View in Traces",
            Some(SEMANTIC_BLUE),
            btn_w,
            has_trace,
            has_trace,
        ) && let Some(ref tid) = run.trace_id
        {
            *action = SwarmAction::JumpToTrace {
                trace_id: tid.clone(),
            };
        }
    });
}

fn cycle_swarm_selection(
    graph: &SwarmGraph,
    current: Option<&SwarmSelection>,
    reverse: bool,
) -> Option<SwarmSelection> {
    let cores = graph.active_cores();
    let mut order: Vec<SwarmSelection> = Vec::with_capacity(cores.len() + graph.pods.len());
    for (ck, _, _) in cores {
        order.push(SwarmSelection::Core(ck));
    }
    for pod in graph.ordered_pods() {
        order.push(SwarmSelection::Pod(pod.id.clone()));
    }
    if order.len() <= 1 && current == order.first() {
        return None;
    }
    let idx = current
        .and_then(|c| order.iter().position(|o| o == c))
        .unwrap_or(if reverse { 0 } else { order.len() - 1 });
    let next = if reverse {
        (idx + order.len() - 1) % order.len()
    } else {
        (idx + 1) % order.len()
    };
    Some(order[next].clone())
}

fn endpoint_inspector_copy_text(run: &SwarmRun, filter: InspectorStreamFilter) -> Option<String> {
    let text = match filter {
        InspectorStreamFilter::Thinking => run.thinking_buf.trim().to_string(),
        InspectorStreamFilter::Output => run.output_buf.trim().to_string(),
        InspectorStreamFilter::Split => {
            let th = run.thinking_buf.trim();
            let out = run.output_buf.trim();
            match (th.is_empty(), out.is_empty()) {
                (false, false) => format!("<think>\n{th}\n</think>\n\n{out}"),
                (false, true) => th.to_string(),
                (true, false) => out.to_string(),
                (true, true) => String::new(),
            }
        }
    };
    (!text.is_empty()).then_some(text)
}

#[allow(clippy::too_many_arguments)]
fn draw_endpoint_inspector_body(
    ui: &mut Ui,
    ep_id: &str,
    forced_run_id: Option<&str>,
    accent: AccentPreset,
    brands: &BrandTextureAtlas,
    stream_filter: InspectorStreamFilter,
    graph: &SwarmGraph,
    live: &LiveDataState,
    next_selection: &mut Option<SwarmSelection>,
    pod_run_override: &mut Option<(String, String)>,
    next_stream_filter: &mut Option<InspectorStreamFilter>,
    copy_payload: &mut Option<String>,
    action: &mut SwarmAction,
) {
    let pod = graph.pods.get(ep_id);
    let active_req_id = if let Some(forced) = forced_run_id {
        forced.to_string()
    } else if let Some(p) = pod {
        p.selected_run_override
            .as_ref()
            .filter(|rid| graph.runs.contains_key(*rid))
            .cloned()
            .unwrap_or_else(|| p.primary_run_id.clone())
    } else {
        String::new()
    };

    let Some(run) = graph.runs.get(&active_req_id) else {
        ui.styled_text(
            "No active run on this endpoint.",
            TextStyle::new(12.0),
            TEXT_MUTED,
        );
        return;
    };

    let ph_col = phase_primary_color(run.phase, accent);
    let brand = pod
        .map(|p| p.brand)
        .unwrap_or_else(|| infer_endpoint_brand(&run.node, &run.model, run.backend, None, None));
    let node_col = pod
        .map(|p| p.color)
        .unwrap_or_else(|| graph.lookup_node_color(&run.node, &run.model, run.backend));
    let node_ping = lookup_node_health_summary(&run.node, brand, live.snapshot.as_ref(), live.connected);

    // Header: Brand Medallion + [node] + backend + live status
    ui.horizontal(|ui| {
        ui.spacing = 6.0;
        draw_rfc_pill(ui, &format!("[{}]", run.node), Some(node_col), true);
        draw_rfc_pill(
            ui,
            backend_short_label(run.backend),
            Some(backend_badge_color(run.backend)),
            false,
        );
        draw_rfc_pill(ui, &node_ping.0, Some(node_ping.1), false);
    });

    ui.space(8.0);
    // Model title row with crisp vector Brand Emblem medallion
    {
        let title_w = ui.available_width();
        let title_r = ui.allocate(vec2(title_w, 24.0));
        let title_lay = ui.layout_text(
            &truncate_chars(&run.model, 30),
            &TextStyle::new(15.0).weight(Weight::Bold),
        );
        let mono_ch: String = run
            .node
            .chars()
            .next()
            .unwrap_or('E')
            .to_ascii_uppercase()
            .to_string();
        let mono_lay = (brand == EndpointBrand::Generic)
            .then(|| ui.layout_text(&mono_ch, &TextStyle::new(10.0).weight(Weight::Bold)));
        let ep_brand_tex = brands.image_for(&run.node, &run.model, None, Some(run.backend));
        let mut p = ui.painter();
        let emb_c = vec2(title_r.min.x + 11.0, title_r.center().y);
        draw_brand_emblem(
            &mut p,
            emb_c,
            10.5,
            brand,
            ep_brand_tex,
            node_col,
            mono_lay.as_ref(),
        );
        p.text(
            vec2(
                title_r.min.x + 28.0,
                title_r.center().y - title_lay.size.y * 0.5,
            ),
            &title_lay,
            TEXT_PRIMARY,
        );
    }

    if let Some(ref ag) = run.agent_name {
        ui.space(2.0);
        ui.styled_text(
            &format!("Agent: {ag}"),
            TextStyle::new(11.0).mono(),
            node_col.lerp(TEXT_PRIMARY, 0.35),
        );
    }

    // Live Local GPU Thermal / Power / VRAM Card when inspecting a local GPU pod
    if let Some(snap) = live.snapshot.as_ref()
        && is_local_gpu_node(&run.node, snap)
    {
        ui.space(8.0);
        let hw = &snap.hardware;
        let hr = &snap.headroom;
        let temp_txt = hw
            .gpu_temp_c
            .map(|t| format!("{t:.0}°C"))
            .unwrap_or_else(|| "—".to_string());
        let pwr_txt = hw
            .gpu_power_w
            .map(|w| format!("{w:.0}W"))
            .unwrap_or_else(|| "—".to_string());
        let busy_txt = hw
            .gpu_busy_pct
            .map(|b| format!("{b:.0}%"))
            .unwrap_or_else(|| "—".to_string());
        let (v_used, v_tot) = local_gpu_memory_gb(snap);
        let mem_txt = if v_tot > 0.0 {
            format!("{v_used:.1}/{v_tot:.0}G")
        } else {
            "—".to_string()
        };
        let hot = hw.gpu_temp_c.is_some_and(|t| t >= 85.0)
            || (hr.total_gpu_pool_gb > 0.0
                && (hr.total_gpu_pool_gb - hr.available_gpu_pool_gb) / hr.total_gpu_pool_gb
                    >= 0.90);

        let card_tint = if hot { DOT_WARN } else { node_col };
        draw_tinted_card(ui, card_tint, |ui| {
            ui.styled_text(
                if hot {
                    "LOCAL GPU TELEMETRY · THERMAL/MEM HIGH"
                } else {
                    "LOCAL GPU TELEMETRY"
                },
                TextStyle::new(9.0).weight(Weight::Semibold).mono(),
                if hot { DOT_WARN } else { TEXT_MUTED },
            );
            ui.space(4.0);
            let line = format!("Temp {temp_txt}  ·  Power {pwr_txt}  ·  GPU {busy_txt}  ·  Mem {mem_txt}");
            ui.styled_text(
                &line,
                TextStyle::new(10.8).weight(Weight::Semibold).mono(),
                if hot { DOT_WARN } else { SWARM_OUTPUT_INK },
            );
        });
    }

    // Combined Endpoint Speed Banner, Live Waveform & 2-Column Concurrent Thread Selector
    if let Some(p) = pod {
        let (active_threads, combined_tps, _) = graph.pod_endpoint_stats(p);
        let has_wave = p.tps_history.len() >= 2 && p.tps_history.iter().any(|&v| v > 0.5);
        if p.run_ids.len() > 1 || active_threads > 1 || has_wave {
            ui.space(8.0);
            let banner_txt = if p.run_ids.len() > 1 || active_threads > 1 {
                format!(
                    "{} active thread{} · {} combined",
                    active_threads,
                    if active_threads == 1 { "" } else { "s" },
                    format_compact_tps(combined_tps)
                )
            } else {
                format_compact_tps(combined_tps.max(run.effective_tps()))
            };
            let title_lbl = if p.run_ids.len() > 1 || active_threads > 1 {
                "COMBINED ENDPOINT THROUGHPUT"
            } else {
                "ENDPOINT THROUGHPUT"
            };
            let peak_tps = p.tps_history.iter().copied().fold(0.0_f32, f32::max);
            draw_tinted_card(ui, node_col, |ui| {
                let hdr_w = ui.available_width();
                let hdr_r = ui.allocate(vec2(hdr_w, 13.0));
                let t_lay = ui.layout_text(
                    title_lbl,
                    &TextStyle::new(9.0).weight(Weight::Semibold).mono(),
                );
                let pk_lay = (peak_tps > 1.0).then(|| {
                    ui.layout_text(
                        &format!("Peak {}", format_compact_tps(peak_tps as f64)),
                        &TextStyle::new(9.0).weight(Weight::Semibold).mono(),
                    )
                });
                {
                    let mut painter = ui.painter();
                    painter.text(hdr_r.min, &t_lay, TEXT_MUTED);
                    if let Some(ref pl) = pk_lay {
                        painter.text(
                            vec2(hdr_r.max.x - pl.size.x, hdr_r.min.y),
                            pl,
                            node_col.lerp(TEXT_PRIMARY, 0.35),
                        );
                    }
                }
                ui.space(3.0);
                ui.styled_text(
                    &banner_txt,
                    TextStyle::new(12.5).weight(Weight::Bold).mono(),
                    node_col.lerp(TEXT_PRIMARY, 0.30),
                );
                if has_wave {
                    ui.space(6.0);
                    let w = ui.available_width();
                    let wr = ui.allocate(vec2(w, 28.0));
                    let mut painter = ui.painter();
                    painter.fill(wr, 5.5, BG_BLACK.alpha(0.56));
                    painter.stroke(wr, 5.5, 1.0, node_col.alpha(0.24));
                    draw_tps_sparkline(
                        &mut painter,
                        wr.shrink2(vec2(5.0, 3.5)),
                        &p.tps_history,
                        node_col,
                        active_threads > 0,
                    );
                }
            });
        }

        if p.run_ids.len() > 1 && forced_run_id.is_none() {
            ui.space(8.0);
            ui.styled_text(
                "CONCURRENT THREADS ON ENDPOINT",
                TextStyle::new(9.5).weight(Weight::Semibold).mono(),
                TEXT_MUTED,
            );
            ui.space(5.0);
            let thread_ids: Vec<&String> = p.run_ids.iter().take(6).collect();
            for chunk in thread_ids.chunks(2) {
                let row_idx_base = p
                    .run_ids
                    .iter()
                    .position(|id| id == chunk[0])
                    .unwrap_or(0);
                ui.grid(2, 6.0, |ui, col| {
                    if let Some(&rid) = chunk.get(col) {
                        let num = row_idx_base + col + 1;
                        let name = graph
                            .runs
                            .get(rid)
                            .and_then(|r| r.agent_name.as_deref())
                            .filter(|s| !s.is_empty())
                            .map(|s| short_agent_badge(s, 12))
                            .unwrap_or_else(|| "worker".to_string());
                        let lbl = format!("#{num} {name}");
                        let is_cur = *rid == active_req_id;
                        let r_dot = graph
                            .runs
                            .get(rid)
                            .map(|r| phase_primary_color(r.phase, accent));
                        let pw = ui.available_width();
                        if swarm_hud_button(ui, &lbl, r_dot, pw, true, is_cur) {
                            *pod_run_override = Some((ep_id.to_string(), rid.clone()));
                        }
                    }
                });
                ui.space(6.0);
            }
        }
    }

    ui.space(8.0);
    ui.grid(2, 8.0, |ui, col| match col {
        0 => draw_inspector_kpi_tile(
            ui,
            "THREAD PHASE & SPEED",
            &format!(
                "{} · {}",
                run.phase.label(),
                format_compact_tps(run.effective_tps())
            ),
            ph_col,
        ),
        _ => draw_inspector_kpi_tile(
            ui,
            "TOKENS (OUT / THK)",
            &format!(
                "{} / {}",
                run.effective_completion_tokens(),
                run.reasoning_tokens
            ),
            SWARM_OUTPUT_INK,
        ),
    });

    if run.phase == SwarmPhase::Error {
        ui.space(8.0);
        draw_tinted_card(ui, DOT_BAD, |ui| {
            let hdr = if run.status_code > 0 {
                format!("ERROR DIAGNOSTIC · HTTP {}", run.status_code)
            } else {
                "ERROR DIAGNOSTIC".to_string()
            };
            ui.styled_text(
                &hdr,
                TextStyle::new(9.5).weight(Weight::Semibold).mono(),
                DOT_BAD.lerp(TEXT_PRIMARY, 0.25),
            );
            ui.space(4.0);
            ui.styled_text(
                run.error
                    .as_deref()
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or("Upstream request failed."),
                TextStyle::new(11.2).mono(),
                TEXT_PRIMARY,
            );
        });
    }

    // Best-of-breed TTFT vs Decode Timing Breakdown + Causal Lineage & Prompt preview
    ui.space(8.0);
    {
        let ttft_ms = run.ttft_ms.unwrap_or(0.0).max(0.0);
        let total_ms = run.effective_latency_ms().max(ttft_ms).max(1.0);
        let decode_ms = (total_ms - ttft_ms).max(0.0);
        let ttft_frac = if run.ttft_ms.is_some() {
            (ttft_ms / total_ms).clamp(0.04, 0.96) as f32
        } else if run.phase == SwarmPhase::Prompting {
            1.0
        } else {
            0.14
        };
        draw_recessed_card(ui, |ui| {
            let lineage = if let Some(ref parent_id) = run.parent_request_id {
                format!(
                    "{} → {} → {}",
                    truncate_chars(&run.orchestrator, 14),
                    truncate_chars(parent_id, 14),
                    truncate_chars(&run.model, 18)
                )
            } else {
                format!(
                    "{} → [{}] {}",
                    truncate_chars(&run.orchestrator, 14),
                    run.node,
                    truncate_chars(&run.model, 18)
                )
            };
            ui.styled_text(
                &lineage,
                TextStyle::new(9.8).weight(Weight::Semibold).mono(),
                TEXT_SECONDARY,
            );
            ui.space(5.0);
            let bar_w = ui.available_width();
            let bar_rect = ui.allocate(vec2(bar_w, 7.0));
            {
                let mut p = ui.painter();
                p.fill(bar_rect, Corner::Capsule, BG_BLACK.alpha(0.76));
                let ttft_w = (bar_rect.width() * ttft_frac).clamp(4.0, bar_rect.width());
                p.fill(
                    Rect::from_min_size(bar_rect.min, vec2(ttft_w, bar_rect.height())),
                    Corner::Capsule,
                    SEMANTIC_TEAL.alpha(0.92),
                );
                let dec_w = (bar_rect.width() - ttft_w - 2.0).max(0.0);
                if dec_w >= 3.0 && run.phase != SwarmPhase::Prompting {
                    p.fill(
                        Rect::from_min_size(
                            vec2(bar_rect.min.x + ttft_w + 2.0, bar_rect.min.y),
                            vec2(dec_w, bar_rect.height()),
                        ),
                        Corner::Capsule,
                        node_col.lerp(DOT_OK, 0.35).alpha(0.92),
                    );
                }
            }
            ui.space(4.0);
            ui.styled_text(
                &format!("TTFT {ttft_ms:.0}ms · Decode {decode_ms:.0}ms · Total {total_ms:.0}ms"),
                TextStyle::new(9.8).mono(),
                TEXT_MUTED,
            );
            if !run.prompt_preview.trim().is_empty() {
                ui.space(5.0);
                ui.styled_text(
                    &format!(
                        "Prompt: {}",
                        truncate_chars(&collapse_whitespace(&run.prompt_preview), 140)
                    ),
                    TextStyle::new(10.5),
                    TEXT_SECONDARY,
                );
            }
        });
    }

    // Real-World Coding Reliability & Speed Benchmark Scorecard for this Endpoint's Model
    if let Some((eval_opt, bench_opt)) =
        match_model_eval_and_bench(&run.model, &live.coding_evals, &live.benchmarks)
    {
        ui.space(8.0);
        draw_endpoint_reliability_scorecard(ui, eval_opt, bench_opt, node_col);
    }

    // Generous Scannable <think> & Live Output Reader (replaces retired standalone Reader tab!)
    let copyable_output = endpoint_inspector_copy_text(run, stream_filter);
    ui.space(10.0);
    let filt_w = ui.available_width();
    let filt_rect = ui.allocate(vec2(filt_w, 28.0));
    ui.row_in_rect("pod_stream_filter_row", filt_rect, |ui| {
        ui.spacing = 6.0;
        if swarm_hud_button(
            ui,
            "Split",
            None,
            58.0,
            true,
            stream_filter == InspectorStreamFilter::Split,
        ) {
            *next_stream_filter = Some(InspectorStreamFilter::Split);
        }
        if swarm_hud_button(
            ui,
            "<think>",
            Some(SEMANTIC_PURPLE),
            74.0,
            true,
            stream_filter == InspectorStreamFilter::Thinking,
        ) {
            *next_stream_filter = Some(InspectorStreamFilter::Thinking);
        }
        if swarm_hud_button(
            ui,
            "Output",
            Some(DOT_OK),
            70.0,
            true,
            stream_filter == InspectorStreamFilter::Output,
        ) {
            *next_stream_filter = Some(InspectorStreamFilter::Output);
        }
        let copy_w = 50.0;
        let spacer = (ui.available_width() - copy_w).max(0.0);
        if spacer > 0.0 {
            ui.space(spacer);
        }
        if swarm_hud_button(
            ui,
            "Copy",
            None,
            copy_w,
            copyable_output.is_some(),
            false,
        ) && let Some(ref txt) = copyable_output
        {
            *copy_payload = Some(txt.clone());
        }
    });

    let show_think = matches!(
        stream_filter,
        InspectorStreamFilter::Split | InspectorStreamFilter::Thinking
    );
    let show_out = matches!(
        stream_filter,
        InspectorStreamFilter::Split | InspectorStreamFilter::Output
    );

    if show_think
        && (!run.thinking_buf.is_empty() || stream_filter == InspectorStreamFilter::Thinking)
    {
        ui.space(8.0);
        draw_tinted_card(ui, SEMANTIC_PURPLE, |ui| {
            ui.styled_text(
                "<think> REASONING",
                TextStyle::new(9.5).weight(Weight::Semibold).mono(),
                SWARM_THINK_INK,
            );
            ui.space(5.0);
            if run.thinking_buf.trim().is_empty() {
                ui.styled_text(
                    "No reasoning tokens emitted yet.",
                    TextStyle::new(11.0),
                    TEXT_MUTED,
                );
            } else {
                ui.styled_text(
                    tail_str(&run.thinking_buf, 3600),
                    TextStyle::new(11.4).mono(),
                    SWARM_THINK_INK.lerp(TEXT_PRIMARY, 0.28),
                );
            }
        });
    }

    if !run.tool_buf.trim().is_empty() {
        ui.space(8.0);
        draw_tinted_card(ui, SEMANTIC_TEAL, |ui| {
            ui.styled_text(
                "TOOL CALL STREAM",
                TextStyle::new(9.5).weight(Weight::Semibold).mono(),
                SWARM_TOOL_INK,
            );
            ui.space(4.0);
            ui.styled_text(
                tail_str(&run.tool_buf, 1800),
                TextStyle::new(11.2).mono(),
                SWARM_TOOL_INK,
            );
        });
    }

    if show_out {
        ui.space(8.0);
        draw_recessed_card(ui, |ui| {
            ui.styled_text(
                "LIVE OUTPUT STREAM",
                TextStyle::new(9.5).weight(Weight::Semibold).mono(),
                DOT_OK,
            );
            ui.space(5.0);
            if run.output_buf.trim().is_empty() {
                let placeholder = match run.phase {
                    SwarmPhase::Prompting => "Prefilling dispatched prompt…",
                    SwarmPhase::Thinking => "Reasoning in <think> phase…",
                    SwarmPhase::ToolCalling => "Executing tool call…",
                    SwarmPhase::Error => run.error.as_deref().unwrap_or("Request failed."),
                    _ => "Waiting for output tokens…",
                };
                ui.styled_text(placeholder, TextStyle::new(11.5), TEXT_MUTED);
            } else {
                ui.styled_text(
                    tail_str(&run.output_buf, 4800),
                    TextStyle::new(11.6).mono(),
                    SWARM_OUTPUT_INK,
                );
            }
        });
    }

    // Saved SQLite Traces on this Endpoint (1-click jump straight into Traces Waterfall)
    if let Some(ref tl) = live.traces_list
        && !tl.spans.is_empty()
    {
        let model_tail = normalize_model_tail(&run.model);
        let mut endpoint_spans: Vec<&LlmSpanSummary> = tl
            .spans
            .iter()
            .filter(|sp| {
                let sp_tail = normalize_model_tail(&sp.model);
                let node_match = sp.node.eq_ignore_ascii_case(&run.node);
                let model_match = !model_tail.is_empty()
                    && (sp_tail == model_tail
                        || (model_tail.len() >= 5 && sp_tail.contains(&model_tail))
                        || (sp_tail.len() >= 5 && model_tail.contains(&sp_tail)));
                node_match || model_match
            })
            .collect();
        endpoint_spans.sort_by(|a, b| {
            let a_exact = a.node.eq_ignore_ascii_case(&run.node)
                && normalize_model_tail(&a.model) == model_tail;
            let b_exact = b.node.eq_ignore_ascii_case(&run.node)
                && normalize_model_tail(&b.model) == model_tail;
            b_exact
                .cmp(&a_exact)
                .then_with(|| b.started_at_ms.cmp(&a.started_at_ms))
        });

        if !endpoint_spans.is_empty() {
            ui.space(10.0);
            ui.styled_text(
                &format!("SAVED TRACES ON ENDPOINT ({})", endpoint_spans.len()),
                TextStyle::new(9.5).weight(Weight::Semibold).mono(),
                TEXT_MUTED,
            );
            ui.space(6.0);
            for sp in endpoint_spans.into_iter().take(5) {
                if draw_saved_trace_card(ui, sp, node_col) {
                    *action = SwarmAction::JumpToTrace {
                        trace_id: sp.trace_id.clone(),
                    };
                }
                ui.space(6.0);
            }
        }
    }

    ui.space(10.0);
    let full_w = ui.available_width();
    let half_w = ((full_w - 6.0) * 0.5).max(80.0);
    ui.horizontal(|ui| {
        ui.spacing = 6.0;
        if swarm_hud_button(ui, "Inspect Wire", Some(SEMANTIC_TEAL), half_w, true, false) {
            *next_selection = Some(SwarmSelection::Wire(run.request_id.clone()));
        }
        let has_trace = run.trace_id.is_some();
        if swarm_hud_button(
            ui,
            "View in Traces",
            Some(SEMANTIC_BLUE),
            half_w,
            has_trace,
            has_trace,
        ) && let Some(ref tid) = run.trace_id
        {
            *action = SwarmAction::JumpToTrace {
                trace_id: tid.clone(),
            };
        }
    });
}

fn draw_spark_inspector_body(
    ui: &mut Ui,
    spark_id: &str,
    graph: &SwarmGraph,
    next_selection: &mut Option<SwarmSelection>,
    copy_payload: &mut Option<String>,
) {
    let Some(sp) = graph.sparks.get(spark_id) else {
        ui.styled_text("Spark has faded out.", TextStyle::new(12.0), TEXT_MUTED);
        return;
    };

    let col = sp.kind.accent_color();
    ui.styled_text(
        &sp.label,
        TextStyle::new(17.0).weight(Weight::Bold),
        TEXT_PRIMARY,
    );
    ui.space(6.0);

    let cores = graph.active_cores();
    let anchor_desc = match &sp.anchor {
        SparkAnchor::Core(ck) => cores
            .iter()
            .find(|(k, _, _)| k == ck)
            .map(|(_, _, st)| st.name.clone())
            .unwrap_or_else(|| graph.orchestrator.name.clone()),
        SparkAnchor::Pod(ep_id) => graph
            .pods
            .get(ep_id)
            .map(|p| format!("[{}] {}", p.node, p.model))
            .unwrap_or_else(|| ep_id.clone()),
        SparkAnchor::Petal(rid) => graph
            .petals
            .get(rid)
            .map(|pt| format!("Subagent {}", pt.badge_label))
            .unwrap_or_else(|| rid.clone()),
    };

    ui.horizontal(|ui| {
        ui.spacing = 6.0;
        draw_rfc_pill(ui, sp.kind.status_label(), Some(col), true);
        if sp.ts_ms > 0 {
            draw_rfc_pill(ui, &format_hh_mm_ss(sp.ts_ms), None, false);
        }
    });

    ui.space(10.0);
    draw_recessed_card(ui, |ui| {
        ui.styled_text(
            "ANCHOR NODE",
            TextStyle::new(9.5).weight(Weight::Semibold).mono(),
            TEXT_MUTED,
        );
        ui.space(3.0);
        ui.styled_text(
            &anchor_desc,
            TextStyle::new(12.0).weight(Weight::Semibold),
            TEXT_PRIMARY,
        );
    });

    ui.space(10.0);
    draw_tinted_card(ui, col, |ui| {
        ui.styled_text(
            "COMMAND & VERIFY DETAIL",
            TextStyle::new(9.5).weight(Weight::Semibold).mono(),
            col.lerp(TEXT_PRIMARY, 0.30),
        );
        ui.space(5.0);
        ui.styled_text(
            if sp.detail.trim().is_empty() {
                sp.label.as_str()
            } else {
                sp.detail.as_str()
            },
            TextStyle::new(11.5).mono(),
            SWARM_OUTPUT_INK,
        );
    });

    ui.space(12.0);
    let full_w = ui.available_width();
    let copy_w = 88.0;
    let anchor_w = (full_w - copy_w - 6.0).max(100.0);
    let detail_text = if sp.detail.trim().is_empty() {
        sp.label.clone()
    } else {
        sp.detail.clone()
    };
    ui.horizontal(|ui| {
        ui.spacing = 6.0;
        if swarm_hud_button(ui, "Inspect Anchor Node", Some(col), anchor_w, true, false) {
            *next_selection = Some(match &sp.anchor {
                SparkAnchor::Core(ck) => SwarmSelection::Core(ck.clone()),
                SparkAnchor::Pod(ep) => SwarmSelection::Pod(ep.clone()),
                SparkAnchor::Petal(rid) => SwarmSelection::Petal(rid.clone()),
            });
        }
        if swarm_hud_button(ui, "Copy Detail", None, copy_w, true, false) {
            *copy_payload = Some(detail_text.clone());
        }
    });
}

// ---------------------------------------------------------------------------
// Custom Vector Brand Emblems (`draw_brand_emblem`)
// ---------------------------------------------------------------------------

fn draw_brand_emblem(
    p: &mut Painter<'_>,
    center: Vec2,
    radius: f32,
    brand: EndpointBrand,
    texture: Option<ImageId>,
    color: Color,
    monogram: Option<&Rc<TextLayout>>,
) {
    if let Some(img) = texture {
        draw_brand_texture_medallion(p, center, radius, img, color);
        return;
    }
    let r = radius.max(5.0);
    let med_rect = Rect::from_center_size(center, Vec2::splat(r * 2.0));
    p.fill(med_rect, Corner::Capsule, BG_BLACK.lerp(color, 0.18).alpha(0.88));
    p.stroke(med_rect, Corner::Capsule, 1.0, color.alpha(0.76));

    let fg = color.lerp(Color::WHITE, 0.28);
    let stroke = (r * 0.17).clamp(1.0, 2.0);

    match brand {
        EndpointBrand::Antigravity => {
            // Sharp twin upward prism chevrons + apex dot
            let apex = center + vec2(0.0, -r * 0.56);
            let bl = center + vec2(-r * 0.50, r * 0.40);
            let br = center + vec2(r * 0.50, r * 0.40);
            p.line(bl, apex, stroke * 1.15, fg);
            p.line(apex, br, stroke * 1.15, fg);
            let mid = center + vec2(0.0, -r * 0.08);
            p.line(center + vec2(-r * 0.28, r * 0.42), mid, stroke * 0.9, color);
            p.line(mid, center + vec2(r * 0.28, r * 0.42), stroke * 0.9, color);
            p.fill(
                Rect::from_center_size(apex, Vec2::splat((r * 0.24).max(1.8))),
                Corner::Capsule,
                Color::WHITE,
            );
        }
        EndpointBrand::Nous => {
            // Golden orbital ring + radiant center nucleus
            p.arc(center, r * 0.52, stroke, 0.25, PI * 1.55, fg, color);
            p.arc(center, r * 0.30, stroke * 0.9, PI * 0.9, PI * 1.3, color, fg);
            p.fill(
                Rect::from_center_size(center, Vec2::splat((r * 0.28).max(2.0))),
                Corner::Capsule,
                Color::WHITE,
            );
        }
        EndpointBrand::OpenRouter => {
            // Forked routing branches splitting from origin to twin endpoints
            let left = center + vec2(-r * 0.50, 0.0);
            let top_r = center + vec2(r * 0.44, -r * 0.36);
            let bot_r = center + vec2(r * 0.44, r * 0.36);
            p.line(left, top_r, stroke * 1.05, fg);
            p.line(left, bot_r, stroke * 1.05, color);
            for pt in [left, top_r, bot_r] {
                p.fill(
                    Rect::from_center_size(pt, Vec2::splat((r * 0.24).max(1.8))),
                    Corner::Capsule,
                    Color::WHITE,
                );
            }
        }
        EndpointBrand::Kimi => {
            // Crescent moon arc + crisp star dot
            p.arc(center, r * 0.50, stroke * 1.15, 0.65, 4.35, fg, color);
            let star = center + vec2(r * 0.34, -r * 0.30);
            p.fill(
                Rect::from_center_size(star, Vec2::splat((r * 0.28).max(2.0))),
                Corner::Capsule,
                Color::WHITE,
            );
        }
        EndpointBrand::Anthropic => {
            // 8-ray geometric starburst
            let d1 = r * 0.54;
            let d2 = r * 0.42;
            p.line(center - vec2(d1, 0.0), center + vec2(d1, 0.0), stroke, fg);
            p.line(center - vec2(0.0, d1), center + vec2(0.0, d1), stroke, fg);
            p.line(center - vec2(d2, d2), center + vec2(d2, d2), stroke * 0.9, fg);
            p.line(center + vec2(-d2, d2), center + vec2(d2, -d2), stroke * 0.9, fg);
            p.fill(
                Rect::from_center_size(center, Vec2::splat((r * 0.24).max(1.8))),
                Corner::Capsule,
                Color::WHITE,
            );
        }
        EndpointBrand::Gemini => {
            // 4-point diamond star + bright center flare
            let tip = r * 0.58;
            let shoulder = r * 0.18;
            let pts = [
                center + vec2(0.0, -tip),
                center + vec2(shoulder, -shoulder),
                center + vec2(tip, 0.0),
                center + vec2(shoulder, shoulder),
                center + vec2(0.0, tip),
                center + vec2(-shoulder, shoulder),
                center + vec2(-tip, 0.0),
                center + vec2(-shoulder, -shoulder),
            ];
            for i in 0..pts.len() {
                p.line(pts[i], pts[(i + 1) % pts.len()], stroke * 0.95, fg);
            }
            p.fill(
                Rect::from_center_size(center, Vec2::splat((r * 0.30).max(2.0))),
                Corner::Capsule,
                Color::WHITE,
            );
        }
        EndpointBrand::OpenAi => {
            // Hexagonal geometric ring + inner knot
            let hr = r * 0.54;
            let mut hex = [Vec2::ZERO; 6];
            for (i, slot) in hex.iter_mut().enumerate() {
                let ang = -FRAC_PI_2 + i as f32 * (TAU / 6.0);
                *slot = center + vec2(ang.cos() * hr, ang.sin() * hr);
            }
            for i in 0..6 {
                p.line(hex[i], hex[(i + 1) % 6], stroke, fg);
            }
            for i in 0..3 {
                p.line(hex[i * 2], hex[(i * 2 + 2) % 6], stroke * 0.72, color.alpha(0.85));
            }
        }
        EndpointBrand::Copilot => {
            // Sleek twin-wing visor mark
            let lens_w = r * 0.48;
            let lens_h = r * 0.36;
            let l_rect = Rect::from_center_size(center + vec2(-r * 0.27, 0.0), vec2(lens_w, lens_h));
            let r_rect = Rect::from_center_size(center + vec2(r * 0.27, 0.0), vec2(lens_w, lens_h));
            p.stroke(l_rect, Corner::Capsule, stroke, fg);
            p.stroke(r_rect, Corner::Capsule, stroke, fg);
            p.line(
                center + vec2(-r * 0.06, -r * 0.08),
                center + vec2(r * 0.06, -r * 0.08),
                stroke,
                Color::WHITE,
            );
        }
        EndpointBrand::DeepSeek => {
            // Twin ocean-wave arcs
            p.arc(center + vec2(0.0, r * 0.10), r * 0.46, stroke, PI * 1.12, PI * 0.76, fg, color);
            p.arc(center + vec2(0.0, r * 0.36), r * 0.36, stroke, PI * 1.15, PI * 0.70, color, fg);
        }
        EndpointBrand::Xai => {
            // Sharp diagonal slash + counter-tick
            let d = r * 0.48;
            p.line(
                center + vec2(-d, d),
                center + vec2(d, -d),
                stroke * 1.35,
                Color::WHITE,
            );
            p.line(
                center + vec2(-d * 0.65, -d * 0.65),
                center + vec2(-d * 0.12, -d * 0.12),
                stroke,
                fg,
            );
            p.line(
                center + vec2(d * 0.12, d * 0.12),
                center + vec2(d * 0.65, d * 0.65),
                stroke,
                fg,
            );
        }
        EndpointBrand::Mistral => {
            // 3 crisp stepped bars
            let bh = (r * 0.20).max(1.5);
            let bw = r * 0.76;
            for (row, (x_off, w_mul)) in [(-0.18, 0.78), (0.0, 0.96), (0.18, 0.78)]
                .into_iter()
                .enumerate()
            {
                let y = center.y + (row as f32 - 1.0) * (bh * 1.65);
                let rect_b = Rect::from_center_size(
                    vec2(center.x + x_off * r * 0.45, y),
                    vec2(bw * w_mul, bh),
                );
                p.fill(rect_b, Corner::Radius(1.2), if row == 1 { Color::WHITE } else { fg });
            }
        }
        EndpointBrand::LocalGpu => {
            // Sleek chip square with subtle pins
            let body = Rect::from_center_size(center, Vec2::splat(r * 0.86));
            p.stroke(body, Corner::Radius(r * 0.18), stroke, fg);
            p.fill(
                Rect::from_center_size(center, Vec2::splat(r * 0.38)),
                Corner::Radius(r * 0.08),
                color.lerp(Color::WHITE, 0.35),
            );
            let pin_in = r * 0.44;
            let pin_out = r * 0.68;
            for off in [-r * 0.18, r * 0.18] {
                p.line(center + vec2(off, -pin_in), center + vec2(off, -pin_out), stroke * 0.8, fg);
                p.line(center + vec2(off, pin_in), center + vec2(off, pin_out), stroke * 0.8, fg);
                p.line(center + vec2(-pin_in, off), center + vec2(-pin_out, off), stroke * 0.8, fg);
                p.line(center + vec2(pin_in, off), center + vec2(pin_out, off), stroke * 0.8, fg);
            }
        }
        EndpointBrand::CloudTunnel => {
            // Subtle dual uplink arcs + base node dot
            let base = center + vec2(0.0, r * 0.34);
            p.arc(base, r * 0.36, stroke, PI * 1.18, PI * 0.64, fg, fg);
            p.arc(base, r * 0.62, stroke * 0.9, PI * 1.22, PI * 0.56, color, color);
            p.fill(
                Rect::from_center_size(base, Vec2::splat((r * 0.24).max(1.8))),
                Corner::Capsule,
                Color::WHITE,
            );
        }
        EndpointBrand::Generic => {
            if let Some(lay) = monogram {
                p.text_centered(med_rect, lay, fg, 1.0);
            } else {
                p.fill(
                    Rect::from_center_size(center, Vec2::splat(r * 0.45)),
                    Corner::Capsule,
                    fg,
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Reusable Glass & HUD Primitives
// ---------------------------------------------------------------------------

fn draw_live_replay_toggle(
    ui: &mut Ui,
    current: SwarmMode,
    accent: AccentPreset,
) -> Option<SwarmMode> {
    let w = 128.0;
    let h = 28.0;
    let container = ui.allocate(vec2(w, h));
    let pad = 3.0;
    let half_w = (w - pad * 2.0 - 2.0) * 0.5;
    let live_rect = rect(container.min.x + pad, container.min.y + pad, half_w, h - pad * 2.0);
    let replay_rect = rect(
        live_rect.max.x + 2.0,
        container.min.y + pad,
        half_w,
        h - pad * 2.0,
    );

    let live_resp = ui.interact(ui.make_id("swarm_toggle_live"), live_rect, Sense::Click);
    let replay_resp = ui.interact(ui.make_id("swarm_toggle_replay"), replay_rect, Sense::Click);
    if live_resp.hovered || replay_resp.hovered {
        ui.ctx.cursor = Cursor::Pointer;
    }

    let live_active = current == SwarmMode::Live;
    let live_lay = ui.layout_text(
        "Live",
        &TextStyle::new(11.5).weight(if live_active {
            Weight::Semibold
        } else {
            Weight::Medium
        }),
    );
    let replay_lay = ui.layout_text(
        "Replay",
        &TextStyle::new(11.5).weight(if !live_active {
            Weight::Semibold
        } else {
            Weight::Medium
        }),
    );

    let mut p = ui.painter();
    p.fill(container, 8.0, BG_BLACK);
    p.stroke(container, 8.0, 1.0, BORDER);

    let active_fill = if accent.is_monochrome() {
        BG_ACTIVE
    } else {
        BG_ACTIVE.lerp(accent.accent_color(), 0.16)
    };
    let active_stroke = if accent.is_monochrome() {
        BORDER_STRONG
    } else {
        accent.accent_color().alpha(0.65)
    };

    if live_active {
        p.fill(live_rect, 6.0, active_fill);
        p.stroke(live_rect, 6.0, 1.0, active_stroke);
        if replay_resp.hovered {
            p.fill(replay_rect, 6.0, Color::white(0.06));
        }
    } else {
        p.fill(replay_rect, 6.0, active_fill);
        p.stroke(replay_rect, 6.0, 1.0, active_stroke);
        if live_resp.hovered {
            p.fill(live_rect, 6.0, Color::white(0.06));
        }
    }

    p.text_centered(
        live_rect,
        &live_lay,
        if live_active || live_resp.hovered {
            TEXT_PRIMARY
        } else {
            TEXT_SECONDARY
        },
        1.0,
    );
    p.text_centered(
        replay_rect,
        &replay_lay,
        if !live_active || replay_resp.hovered {
            TEXT_PRIMARY
        } else {
            TEXT_SECONDARY
        },
        1.0,
    );

    if live_resp.clicked() && current != SwarmMode::Live {
        Some(SwarmMode::Live)
    } else if replay_resp.clicked() && current != SwarmMode::Replay {
        Some(SwarmMode::Replay)
    } else {
        None
    }
}

fn swarm_compact_pill_btn(
    ui: &mut Ui,
    label: &str,
    width: f32,
    active: bool,
    dot: Option<Color>,
) -> bool {
    let resp = ui.allocate_response(vec2(width, 24.0), Sense::Click);
    if resp.hovered {
        ui.ctx.cursor = Cursor::Pointer;
    }
    let st = TextStyle::new(10.5)
        .weight(if active { Weight::Semibold } else { Weight::Medium })
        .mono();
    let lay = ui.layout_text(label, &st);
    let mut p = ui.painter();
    let bg = if active {
        BG_ACTIVE
    } else if resp.hovered {
        BG_ELEVATED
    } else {
        BG_BLACK.alpha(0.72)
    };
    let border = if active || resp.hovered {
        BORDER_STRONG
    } else {
        BORDER
    };
    p.fill(resp.rect, Corner::Capsule, bg);
    p.stroke(resp.rect, Corner::Capsule, 1.0, border);
    let dot_w = if dot.is_some() { 9.0 } else { 0.0 };
    let mut tx = resp.rect.center().x - (dot_w + lay.size.x) * 0.5;
    let cy = resp.rect.center().y;
    if let Some(dc) = dot {
        p.fill(
            Rect::from_center_size(vec2(tx + 3.0, cy), Vec2::splat(5.0)),
            Corner::Capsule,
            dc,
        );
        tx += 9.0;
    }
    p.text(
        vec2(tx, cy - lay.size.y * 0.5),
        &lay,
        if active || resp.hovered {
            TEXT_PRIMARY
        } else {
            TEXT_SECONDARY
        },
    );
    resp.clicked()
}

fn swarm_play_pause_btn(ui: &mut Ui, playing: bool) -> bool {
    let resp = ui.allocate_response(vec2(26.0, 24.0), Sense::Click);
    if resp.hovered {
        ui.ctx.cursor = Cursor::Pointer;
    }
    let mut p = ui.painter();
    p.fill(
        resp.rect,
        Corner::Capsule,
        if resp.hovered { BG_ACTIVE } else { BG_ELEVATED },
    );
    p.stroke(
        resp.rect,
        Corner::Capsule,
        1.0,
        if resp.hovered { BORDER_STRONG } else { BORDER },
    );
    p.icon(
        resp.rect.center(),
        11.0,
        if playing { Icon::Pause } else { Icon::Play },
        TEXT_PRIMARY,
    );
    resp.clicked()
}

fn swarm_hud_button(
    ui: &mut Ui,
    label: &str,
    dot: Option<Color>,
    width: f32,
    enabled: bool,
    primary: bool,
) -> bool {
    let sense = if enabled { Sense::Click } else { Sense::Hover };
    let resp = ui.allocate_response(vec2(width, 28.0), sense);
    if enabled && resp.hovered {
        ui.ctx.cursor = Cursor::Pointer;
    }
    let hov = if enabled {
        ui.ctx
            .animate_bool(resp.id.with("hov"), resp.hovered, Tuning::SNAP)
    } else {
        0.0
    };
    let st = TextStyle::new(11.0).weight(if primary {
        Weight::Semibold
    } else {
        Weight::Medium
    });
    let lay = ui.layout_text(label, &st);
    let dot_w = if dot.is_some() { 10.0 } else { 0.0 };
    let total_cw = dot_w + lay.size.x;
    let start_x = resp.rect.center().x - total_cw * 0.5;
    let cy = resp.rect.center().y;

    let bg = if !enabled {
        BG_SURFACE
    } else if primary {
        BG_ACTIVE
    } else {
        BG_ELEVATED.lerp(BG_ACTIVE, hov)
    };
    let border = if !enabled {
        BORDER_SUBTLE
    } else if primary || hov > 0.3 {
        BORDER_STRONG
    } else {
        BORDER
    };
    let fg = if !enabled {
        TEXT_MUTED.alpha(0.55)
    } else if primary || hov > 0.3 {
        TEXT_PRIMARY
    } else {
        TEXT_SECONDARY
    };

    let mut p = ui.painter();
    p.fill(resp.rect, 6.0, bg);
    p.stroke(resp.rect, 6.0, 1.0, border);
    let mut tx = start_x;
    if let Some(dc) = dot {
        let dot_col = if enabled { dc } else { dc.alpha(0.4) };
        p.fill(
            Rect::from_center_size(vec2(tx + 3.0, cy), Vec2::splat(5.5)),
            Corner::Capsule,
            dot_col,
        );
        tx += 10.0;
    }
    p.text(vec2(tx, cy - lay.size.y * 0.5), &lay, fg);
    enabled && resp.clicked()
}

fn swarm_icon_close_button(ui: &mut Ui) -> bool {
    let resp = ui.allocate_response(vec2(28.0, 28.0), Sense::Click);
    if resp.hovered {
        ui.ctx.cursor = Cursor::Pointer;
    }
    let mut p = ui.painter();
    let bg = if resp.hovered { BG_ACTIVE } else { BG_ELEVATED };
    p.fill(resp.rect, 6.0, bg);
    p.stroke(
        resp.rect,
        6.0,
        1.0,
        if resp.hovered { BORDER_STRONG } else { BORDER },
    );
    p.icon(
        resp.rect.center(),
        12.0,
        Icon::Close,
        if resp.hovered { TEXT_PRIMARY } else { TEXT_SECONDARY },
    );
    resp.clicked()
}

fn draw_inspector_kpi_tile(ui: &mut Ui, label: &str, value: &str, value_color: Color) {
    let w = ui.available_width();
    let r = ui.allocate(vec2(w, 48.0));
    let l_lay = ui.layout_text(label, &TextStyle::new(9.0).weight(Weight::Semibold).mono());
    let v_lay = ui.layout_text(value, &TextStyle::new(13.0).weight(Weight::Bold).mono());

    let mut p = ui.painter();
    draw_glass_card_frame(&mut p, r, 10.0, false);
    let lx = r.min.x + 10.0;
    p.text(vec2(lx, r.min.y + 8.0), &l_lay, TEXT_MUTED);
    p.text(vec2(lx, r.min.y + 24.0), &v_lay, value_color);
}

fn draw_recessed_card(ui: &mut Ui, f: impl FnOnce(&mut Ui)) {
    let id = ui.next_id();
    let w = ui.available_width();
    let prev_h = ui.ctx.try_get::<f32>(id.with("h")).unwrap_or(52.0);
    let start = ui.next_pos();
    let bg_rect = Rect::from_min_size(start, vec2(w, prev_h));
    {
        let mut p = ui.painter();
        draw_glass_card_frame(&mut p, bg_rect, 11.0, false);
    }
    ui.padded(vec2(10.0, 9.0), |ui| {
        f(ui);
    });
    let actual_h = (ui.used().max.y - start.y).max(32.0);
    if (actual_h - prev_h).abs() > 0.5 {
        ui.ctx.set(id.with("h"), actual_h);
        ui.ctx.request_repaint();
    }
}

fn draw_tinted_card(ui: &mut Ui, tint: Color, f: impl FnOnce(&mut Ui)) {
    let id = ui.next_id();
    let w = ui.available_width();
    let prev_h = ui.ctx.try_get::<f32>(id.with("h")).unwrap_or(52.0);
    let start = ui.next_pos();
    let bg_rect = Rect::from_min_size(start, vec2(w, prev_h));
    {
        let mut m = card_glass_material(false);
        m.tint = Some(BG_SURFACE.lerp(tint, 0.14).alpha(0.78));
        m.rim = 0.48;
        let corner = Corner::Radius(11.0);
        let glass = Glass::new(bg_rect, corner, m).darkness(1.0);
        let mut p = ui.painter();
        p.glass(&glass);
        p.stroke(bg_rect, corner, 1.0, tint.alpha(0.46));
    }
    ui.padded(vec2(10.0, 9.0), |ui| {
        f(ui);
    });
    let actual_h = (ui.used().max.y - start.y).max(32.0);
    if (actual_h - prev_h).abs() > 0.5 {
        ui.ctx.set(id.with("h"), actual_h);
        ui.ctx.request_repaint();
    }
}

fn format_usd_saved(usd: f64) -> String {
    if !usd.is_finite() || usd <= 0.0 {
        "$0.00".to_string()
    } else if usd >= 100.0 {
        format!("${usd:.0}")
    } else if usd >= 1.0 {
        format!("${usd:.2}")
    } else {
        format!("${usd:.3}")
    }
}

fn normalize_model_tail(raw: &str) -> String {
    let trimmed = raw.trim().to_ascii_lowercase();
    let tail = trimmed.rsplit('/').next().unwrap_or(&trimmed);
    tail.split(':').next().unwrap_or(tail).trim().to_string()
}

fn match_model_eval_and_bench<'a>(
    model: &str,
    evals: &'a [CodingEvalSummary],
    benchmarks: &'a [BenchmarkRecord],
) -> Option<(Option<&'a CodingEvalSummary>, Option<&'a BenchmarkRecord>)> {
    let target_full = model.trim().to_ascii_lowercase();
    let target_tail = normalize_model_tail(model);
    if target_tail.is_empty() {
        return None;
    }

    let matches_str = |cand: &str| -> bool {
        let cf = cand.trim().to_ascii_lowercase();
        if cf.is_empty() {
            return false;
        }
        let ct = normalize_model_tail(&cf);
        cf == target_full
            || ct == target_tail
            || (target_tail.len() >= 5 && ct.contains(&target_tail))
            || (ct.len() >= 5 && target_tail.contains(&ct))
    };

    let matched_eval = evals.iter().find(|e| {
        (e.runs > 0 || !e.best_tasks.is_empty())
            && (matches_str(&e.model_id)
                || matches_str(&e.display_name)
                || e.aliases.iter().any(|a| matches_str(a)))
    });
    let matched_bench = benchmarks.iter().find(|b| {
        b.decode_tok_s > 0.0 && (matches_str(&b.model_id) || matches_str(&b.display_name))
    });

    if matched_eval.is_some() || matched_bench.is_some() {
        Some((matched_eval, matched_bench))
    } else {
        None
    }
}

fn draw_saved_analytics_card(ui: &mut Ui, analytics: &TraceAnalyticsResponse) {
    let saved_est = analytics
        .cloud_savings
        .iter()
        .find(|s| s.tier_id.eq_ignore_ascii_case("sonnet"))
        .or_else(|| analytics.cloud_savings.iter().find(|s| s.estimated_usd > 0.0));

    draw_tinted_card(ui, SEMANTIC_TEAL, |ui| {
        let hdr_w = ui.available_width();
        let hdr_r = ui.allocate(vec2(hdr_w, 18.0));
        let title_lay = ui.layout_text(
            "24H SAVED ANALYTICS · SQLITE",
            &TextStyle::new(9.0).weight(Weight::Semibold).mono(),
        );
        let saved_str = saved_est
            .filter(|s| s.estimated_usd > 0.0)
            .map(|s| format!("Saved {}", format_usd_saved(s.estimated_usd)));
        let saved_lay = saved_str.as_deref().map(|s| {
            ui.layout_text(s, &TextStyle::new(9.2).weight(Weight::Bold).mono())
        });
        {
            let mut p = ui.painter();
            p.text(
                vec2(hdr_r.min.x, hdr_r.center().y - title_lay.size.y * 0.5),
                &title_lay,
                TEXT_MUTED,
            );
            if let Some(ref sl) = saved_lay {
                let pw = sl.size.x + 12.0;
                let pr = Rect::from_min_size(
                    vec2(hdr_r.max.x - pw, hdr_r.min.y),
                    vec2(pw, 18.0),
                );
                p.fill(pr, Corner::Capsule, BG_BLACK.lerp(DOT_OK, 0.22).alpha(0.88));
                p.stroke(pr, Corner::Capsule, 1.0, DOT_OK.alpha(0.68));
                p.text_centered(pr, sl, DOT_OK.lerp(TEXT_PRIMARY, 0.28), 1.0);
            }
        }

        ui.space(6.0);
        let calls_val = if analytics.error_calls > 0 {
            format!("{} ({}e)", analytics.total_calls, analytics.error_calls)
        } else {
            analytics.total_calls.to_string()
        };
        let ttft_val = if analytics.p50_ttft_ms > 0.0 {
            format!("{:.0}ms", analytics.p50_ttft_ms)
        } else {
            "—".to_string()
        };
        let speed_val = if analytics.avg_decode_tps > 0.0 {
            format_compact_tps(analytics.avg_decode_tps)
        } else {
            "—".to_string()
        };

        let row_w = ui.available_width();
        let metrics_r = ui.allocate(vec2(row_w, 28.0));
        let col_w = (metrics_r.width() / 3.0).max(52.0);
        let cols = [
            ("CALLS", calls_val.as_str(), TEXT_PRIMARY),
            ("P50 TTFT", ttft_val.as_str(), SWARM_TOOL_INK),
            (
                "AVG SPEED",
                speed_val.as_str(),
                if analytics.avg_decode_tps > 0.0 {
                    DOT_OK
                } else {
                    TEXT_SECONDARY
                },
            ),
        ];
        let lbl_st = TextStyle::new(8.2).weight(Weight::Semibold).mono();
        let val_st = TextStyle::new(11.4).weight(Weight::Bold).mono();
        let laid: Vec<_> = cols
            .iter()
            .map(|(l, v, c)| (ui.layout_text(l, &lbl_st), ui.layout_text(v, &val_st), *c))
            .collect();
        {
            let mut p = ui.painter();
            for (idx, (ll, vl, vc)) in laid.iter().enumerate() {
                let x = metrics_r.min.x + idx as f32 * col_w;
                p.text(vec2(x, metrics_r.min.y), ll, TEXT_MUTED);
                p.text(vec2(x, metrics_r.min.y + 13.0), vl, *vc);
            }
        }

        ui.space(4.0);
        let tok_line = format!(
            "{} in · {} out · {} thk · P95 {:.1}s",
            format_compact_count(analytics.prompt_tokens),
            format_compact_count(analytics.completion_tokens),
            format_compact_count(analytics.reasoning_tokens),
            (analytics.p95_latency_ms / 1000.0).max(0.0),
        );
        ui.styled_text(&tok_line, TextStyle::new(9.6).mono(), TEXT_SECONDARY);
    });
}

fn draw_endpoint_reliability_scorecard(
    ui: &mut Ui,
    eval_opt: Option<&CodingEvalSummary>,
    bench_opt: Option<&BenchmarkRecord>,
    node_col: Color,
) {
    draw_tinted_card(ui, node_col.lerp(SEMANTIC_BLUE, 0.35), |ui| {
        let hdr_w = ui.available_width();
        let hdr_r = ui.allocate(vec2(hdr_w, 16.0));
        let title_lay = ui.layout_text(
            "RELIABILITY & BENCHMARK",
            &TextStyle::new(9.0).weight(Weight::Semibold).mono(),
        );
        let badge_txt = match (eval_opt, bench_opt) {
            (Some(ev), _) if ev.runs > 0 => format!("{} runs", ev.runs),
            (_, Some(_)) => "BENCHMARKED".to_string(),
            _ => "PROFILE".to_string(),
        };
        let badge_lay = ui.layout_text(
            &badge_txt,
            &TextStyle::new(8.8).weight(Weight::Semibold).mono(),
        );
        {
            let mut p = ui.painter();
            p.text(hdr_r.min, &title_lay, TEXT_MUTED);
            p.text(
                vec2(hdr_r.max.x - badge_lay.size.x, hdr_r.min.y),
                &badge_lay,
                node_col.lerp(TEXT_PRIMARY, 0.35),
            );
        }

        if let Some(ev) = eval_opt {
            if ev.runs > 0 {
                ui.space(5.0);
                let p1 = (ev.attempt_1_pass_rate * 100.0).round();
                let pf = (ev.final_pass_rate * 100.0).round();
                let rel_col = if p1 >= 75.0 {
                    DOT_OK
                } else if p1 >= 50.0 {
                    SEMANTIC_AMBER
                } else {
                    DOT_BAD
                };
                let line = format!(
                    "Pass@1 {p1:.0}%  ·  Final {pf:.0}%  ·  Avg {:.1} tries",
                    ev.avg_attempts.max(1.0)
                );
                ui.styled_text(
                    &line,
                    TextStyle::new(11.0).weight(Weight::Bold).mono(),
                    rel_col,
                );
            }
            if !ev.best_tasks.is_empty() {
                ui.space(4.0);
                ui.styled_text(
                    &format!("Best at: {}", ev.best_tasks.join(", ")),
                    TextStyle::new(10.0).mono(),
                    SWARM_OUTPUT_INK,
                );
            }
        }

        if let Some(b) = bench_opt {
            ui.space(4.0);
            let mut parts = vec![format!("Bench {}", format_compact_tps(b.decode_tok_s))];
            if b.ttft_ms > 0.0 {
                parts.push(format!("TTFT {:.0}ms", b.ttft_ms));
            }
            if b.tok_per_w > 0.0 {
                parts.push(format!("{:.2} t/W", b.tok_per_w));
            }
            ui.styled_text(&parts.join(" · "), TextStyle::new(10.0).mono(), TEXT_SECONDARY);
        }
    });
}

/// Clickable Liquid Glass Saved Trace row card (returns `true` when clicked to open Traces tab).
fn draw_saved_trace_card(ui: &mut Ui, sp: &LlmSpanSummary, node_col: Color) -> bool {
    let w = ui.available_width();
    let row_h = 56.0;
    let resp = ui.allocate_response(vec2(w, row_h), Sense::Click);
    if resp.hovered {
        ui.ctx.cursor = Cursor::Pointer;
    }

    let dot_col = if sp.status_ok {
        DOT_OK.lerp(node_col, 0.30)
    } else {
        DOT_BAD
    };
    let head = format!(
        "[{}] {}",
        truncate_chars(&sp.node, 10),
        truncate_chars(&sp.model, 22)
    );
    let clock = format_hh_mm_ss(sp.started_at_ms);
    let short_clock = clock.get(..5).unwrap_or(&clock);
    let metric = if !sp.status_ok {
        match sp.status_code {
            Some(c) => format!("ERR {c}"),
            None => "ERR".to_string(),
        }
    } else if let Some(tps) = sp.decode_tps.filter(|&v| v >= 1.0) {
        format_compact_tps(tps)
    } else {
        format!("{:.1}s", (sp.latency_ms / 1000.0).max(0.0))
    };
    let meta = format!("{short_clock} · {metric}");
    let tok_str = if sp.total_tokens > 0 {
        format!("{}t", format_compact_count(sp.total_tokens))
    } else if sp.completion_tokens > 0 {
        format!("{}t", format_compact_count(sp.completion_tokens))
    } else {
        String::new()
    };
    let raw_snip = if !sp.input_preview.trim().is_empty() {
        collapse_whitespace(&sp.input_preview)
    } else if !sp.output_preview.trim().is_empty() {
        collapse_whitespace(&sp.output_preview)
    } else {
        sp.span_name.clone()
    };
    let snippet = truncate_chars(&raw_snip, 52);

    let head_lay = ui.layout_text(&head, &TextStyle::new(11.2).weight(Weight::Semibold));
    let meta_lay = ui.layout_text(&meta, &TextStyle::new(9.6).weight(Weight::Medium).mono());
    let snip_lay = ui.layout_text(&snippet, &TextStyle::new(10.2));
    let tok_lay = (!tok_str.is_empty())
        .then(|| ui.layout_text(&tok_str, &TextStyle::new(9.4).weight(Weight::Medium).mono()));

    {
        let mut p = ui.painter();
        draw_glass_card_frame(&mut p, resp.rect, 10.0, resp.hovered);
        if resp.hovered {
            p.stroke(resp.rect, 10.0, 1.0, node_col.alpha(0.55));
        }

        let dot_c = vec2(resp.rect.min.x + 12.0, resp.rect.min.y + 15.0);
        p.fill(
            Rect::from_center_size(dot_c, Vec2::splat(6.0)),
            Corner::Capsule,
            dot_col,
        );

        let head_max_x = (resp.rect.max.x - 14.0 - meta_lay.size.x).max(resp.rect.min.x + 48.0);
        let head_clip = Rect {
            min: vec2(resp.rect.min.x + 21.0, resp.rect.min.y + 6.0),
            max: vec2(head_max_x, resp.rect.min.y + 26.0),
        }
        .intersect(p.clip);
        if head_clip.is_positive() {
            let old = p.clip;
            p.clip = head_clip;
            p.text(
                vec2(resp.rect.min.x + 21.0, resp.rect.min.y + 8.0),
                &head_lay,
                TEXT_PRIMARY,
            );
            p.clip = old;
        }
        p.text(
            vec2(
                resp.rect.max.x - 10.0 - meta_lay.size.x,
                resp.rect.min.y + 9.0,
            ),
            &meta_lay,
            if sp.status_ok { TEXT_SECONDARY } else { DOT_BAD },
        );

        let tok_w = tok_lay.as_ref().map(|t| t.size.x + 8.0).unwrap_or(0.0);
        let snip_max_x = (resp.rect.max.x - 10.0 - tok_w).max(resp.rect.min.x + 40.0);
        let snip_clip = Rect {
            min: vec2(resp.rect.min.x + 12.0, resp.rect.min.y + 29.0),
            max: vec2(snip_max_x, resp.rect.max.y - 4.0),
        }
        .intersect(p.clip);
        if snip_clip.is_positive() {
            let old = p.clip;
            p.clip = snip_clip;
            p.text(
                vec2(resp.rect.min.x + 12.0, resp.rect.min.y + 31.0),
                &snip_lay,
                if resp.hovered { TEXT_SECONDARY } else { TEXT_MUTED },
            );
            p.clip = old;
        }
        if let Some(ref tl) = tok_lay {
            p.text(
                vec2(
                    resp.rect.max.x - 10.0 - tl.size.x,
                    resp.rect.min.y + 32.0,
                ),
                tl,
                if resp.hovered {
                    SEMANTIC_TEAL
                } else {
                    TEXT_MUTED
                },
            );
        }
    }

    resp.clicked()
}

/// Honest, data-driven circular gauge anchored cleanly at 12 o'clock (`-FRAC_PI_2`) — zero fake spinning!
#[allow(clippy::too_many_arguments)]
fn draw_tps_phase_arc(
    p: &mut Painter<'_>,
    center: Vec2,
    radius: f32,
    width: f32,
    phase: SwarmPhase,
    tps: f64,
    elapsed_s: f32,
    think_ratio: f32,
    cooldown_remaining: f32,
    color: Color,
    center_text: Option<&Rc<TextLayout>>,
) {
    p.arc(
        center,
        radius,
        width,
        0.0,
        TAU,
        Color::white(0.09),
        Color::white(0.09),
    );

    match phase {
        SwarmPhase::Prompting => {
            let fill = (elapsed_s / 5.0).clamp(0.08, 0.96);
            p.arc(
                center,
                radius,
                width,
                -FRAC_PI_2,
                fill * TAU,
                color.lerp(Color::WHITE, 0.25),
                color,
            );
        }
        SwarmPhase::Thinking | SwarmPhase::Streaming | SwarmPhase::ToolCalling => {
            let total_frac = (tps as f32 / 180.0).clamp(0.10, 1.0);
            let total_sweep = total_frac * TAU;
            let tr = think_ratio.clamp(0.0, 1.0);
            let think_sweep = total_sweep * tr;
            let out_sweep = total_sweep - think_sweep;

            if think_sweep > 0.04 {
                p.arc(
                    center,
                    radius,
                    width,
                    -FRAC_PI_2,
                    think_sweep,
                    SEMANTIC_PURPLE.lerp(Color::WHITE, 0.18),
                    SEMANTIC_PURPLE,
                );
            }
            if out_sweep > 0.04 {
                let start = -FRAC_PI_2 + think_sweep;
                p.arc(
                    center,
                    radius,
                    width,
                    start,
                    out_sweep,
                    color.lerp(Color::WHITE, 0.18),
                    color,
                );
            }
        }
        SwarmPhase::Done => {
            let rem = cooldown_remaining.clamp(0.0, 1.0);
            if rem > 0.01 {
                p.arc(
                    center,
                    radius,
                    width,
                    -FRAC_PI_2,
                    rem * TAU,
                    DOT_OK.alpha(0.75),
                    color.lerp(DOT_OK, 0.55).alpha(0.72),
                );
            }
        }
        SwarmPhase::Error => {
            p.arc(
                center,
                radius,
                width,
                -FRAC_PI_2,
                TAU,
                DOT_BAD.alpha(0.92),
                DOT_BAD.alpha(0.92),
            );
        }
    }

    if let Some(lay) = center_text {
        p.text(
            vec2(center.x - lay.size.x * 0.5, center.y - lay.size.y * 0.5),
            lay,
            TEXT_PRIMARY,
        );
    } else if !phase.is_terminal() {
        p.fill(
            Rect::from_center_size(center, Vec2::splat((radius * 0.34).max(2.2))),
            Corner::Capsule,
            color,
        );
    }
}

// ---------------------------------------------------------------------------
// Brand Inference, Telemetry, Replay Conversion & Geometry Helpers
// ---------------------------------------------------------------------------

fn fnv1a_index(key: &str, len: usize) -> usize {
    if len == 0 {
        return 0;
    }
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for b in key.bytes() {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    ((hash ^ (hash >> 32)) as usize) % len
}

fn build_replay_curl_command(run: &SwarmRun) -> String {
    let model = if !run.asked_model.trim().is_empty() {
        run.asked_model.trim()
    } else if !run.node.trim().is_empty() && !run.node.eq_ignore_ascii_case("local") {
        // Use `<node>/<model>` routing syntax
        &run.model
    } else {
        &run.model
    };
    let model_id = if !run.asked_model.trim().is_empty() {
        model.to_string()
    } else if !run.node.trim().is_empty() && !run.node.eq_ignore_ascii_case("local") {
        format!("{}/{}", run.node.trim(), run.model.trim())
    } else {
        run.model.trim().to_string()
    };
    let mut messages = Vec::new();
    if let Some(ref sys) = run.system_preview
        && !sys.trim().is_empty()
    {
        messages.push(serde_json::json!({
            "role": "system",
            "content": truncate_chars(sys.trim(), 600),
        }));
    }
    let user_prompt = if run.prompt_preview.trim().is_empty() {
        "Hello"
    } else {
        run.prompt_preview.trim()
    };
    messages.push(serde_json::json!({
        "role": "user",
        "content": truncate_chars(user_prompt, 1200),
    }));
    let payload = serde_json::json!({
        "model": model_id,
        "stream": true,
        "messages": messages,
    });
    let json_body = serde_json::to_string_pretty(&payload).unwrap_or_else(|_| "{}".to_string());
    let single_escaped = json_body.replace('\'', "'\\''");
    format!(
        "curl -N http://127.0.0.1:11435/v1/chat/completions \\\n  -H 'Content-Type: application/json' \\\n  -d '{single_escaped}'"
    )
}

fn infer_orchestrator_brand(name: &str) -> (EndpointBrand, Color) {
    let lower = name.trim().to_ascii_lowercase();
    let brand = if lower.contains("antigravity") {
        EndpointBrand::Antigravity
    } else if lower.contains("claude") || lower.contains("anthropic") {
        EndpointBrand::Anthropic
    } else if lower.contains("gemini") {
        EndpointBrand::Gemini
    } else if lower.contains("kimi") || lower.contains("moonshot") {
        EndpointBrand::Kimi
    } else if lower.contains("nous") || lower.contains("hermes") {
        EndpointBrand::Nous
    } else if lower.contains("openrouter") {
        EndpointBrand::OpenRouter
    } else if lower.contains("chatgpt") || lower.contains("codex") || lower.contains("openai") {
        EndpointBrand::OpenAi
    } else if lower.contains("copilot") || lower.contains("cursor") {
        EndpointBrand::Copilot
    } else if lower.contains("deepseek") {
        EndpointBrand::DeepSeek
    } else if lower.contains("grok") || lower.contains("xai") {
        EndpointBrand::Xai
    } else if lower.contains("mistral") {
        EndpointBrand::Mistral
    } else {
        EndpointBrand::Generic
    };
    let color = brand.vendor_color().unwrap_or(SEMANTIC_TEAL);
    (brand, color)
}

fn infer_endpoint_brand(
    node: &str,
    model: &str,
    backend: BackendKind,
    remote_url: Option<&str>,
    local_hostname: Option<&str>,
) -> EndpointBrand {
    let n = node.trim().to_ascii_lowercase();
    let m = model.trim().to_ascii_lowercase();
    let u = remote_url.unwrap_or("").trim().to_ascii_lowercase();
    let tail = m.rsplit('/').next().unwrap_or(&m);
    let is_ide_copilot = n.contains("copilot") || u.contains("githubcopilot");

    // 1. Model family first: calling Claude/DeepSeek/OpenAI/Grok/Mistral/Gemini/Kimi via
    //    multi-model aggregators like Nous or OpenRouter gets that model's true vendor brand!
    if m.contains("anthropic") || m.contains("claude") {
        return EndpointBrand::Anthropic;
    }
    if m.contains("gemini") {
        return EndpointBrand::Gemini;
    }
    if m.contains("kimi") || m.contains("moonshot") {
        return EndpointBrand::Kimi;
    }
    if m.contains("deepseek") {
        return EndpointBrand::DeepSeek;
    }
    if m.contains("x-ai/") || m.contains("xai/") || m.contains("grok") {
        return EndpointBrand::Xai;
    }
    if m.contains("mistral")
        || m.contains("mixtral")
        || m.contains("codestral")
        || m.contains("devstral")
        || m.contains("pixtral")
    {
        return EndpointBrand::Mistral;
    }
    if m.contains("nous") || m.contains("hermes-3") || m.contains("hermes-4") {
        return EndpointBrand::Nous;
    }
    if !is_ide_copilot
        && (m.contains("openai")
            || m.contains("codex")
            || m.contains("chatgpt")
            || tail.starts_with("gpt-")
            || tail.starts_with("o1")
            || tail.starts_with("o3")
            || tail.starts_with("o4"))
    {
        return EndpointBrand::OpenAi;
    }

    // 2. Provider / Node / URL fallback
    let hay = format!("{n} {u}");
    if hay.contains("antigravity") {
        return EndpointBrand::Antigravity;
    }
    if is_ide_copilot {
        return EndpointBrand::Copilot;
    }
    if hay.contains("kimi") || hay.contains("moonshot") {
        return EndpointBrand::Kimi;
    }
    if hay.contains("anthropic") || hay.contains("claude") {
        return EndpointBrand::Anthropic;
    }
    if hay.contains("gemini") || hay.contains("generativelanguage.googleapis") {
        return EndpointBrand::Gemini;
    }
    if hay.contains("deepseek") {
        return EndpointBrand::DeepSeek;
    }
    if hay.contains("xai") || hay.contains("x.ai") || hay.contains("grok") {
        return EndpointBrand::Xai;
    }
    if hay.contains("mistral") {
        return EndpointBrand::Mistral;
    }
    if hay.contains("nous") {
        return EndpointBrand::Nous;
    }
    if hay.contains("openrouter") {
        return EndpointBrand::OpenRouter;
    }
    if hay.contains("openai") || hay.contains("codex") || hay.contains("chatgpt") {
        return EndpointBrand::OpenAi;
    }
    if n == "local"
        || local_hostname.is_some_and(|h| !h.is_empty() && n == h.trim().to_ascii_lowercase())
    {
        return EndpointBrand::LocalGpu;
    }
    if n.contains("colab")
        || n.contains("runpod")
        || n.contains("tunnel")
        || n.contains("cloud")
        || u.starts_with("https://")
    {
        return EndpointBrand::CloudTunnel;
    }
    if matches!(
        backend,
        BackendKind::Unsloth
            | BackendKind::Strata
            | BackendKind::Ollama
            | BackendKind::LlamaServer
            | BackendKind::LmStudio
            | BackendKind::Vllm
            | BackendKind::Sglang
            | BackendKind::Mlx
    ) {
        return EndpointBrand::LocalGpu;
    }
    EndpointBrand::Generic
}

fn is_local_gpu_node(node: &str, snap: &DashboardSnapshot) -> bool {
    node.eq_ignore_ascii_case("local")
        || (!snap.host.hostname.is_empty() && node.eq_ignore_ascii_case(&snap.host.hostname))
}

fn local_gpu_memory_gb(snap: &DashboardSnapshot) -> (f64, f64) {
    let total = snap.headroom.total_gpu_pool_gb;
    if total > 0.0 {
        let used = (total - snap.headroom.available_gpu_pool_gb).max(0.0);
        return (used, total);
    }
    let vram_tot = snap.hardware.vram_total_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    let vram_used = snap.hardware.vram_used_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    (vram_used, vram_tot)
}

/// Computes the crisp 1-line micro-footer for each Endpoint Pod + whether thermal/memory
/// pressure should tint the pod's outer rim warm Apple Amber.
fn pod_micro_footer(
    node: &str,
    brand: EndpointBrand,
    snapshot: Option<&DashboardSnapshot>,
) -> (String, bool) {
    if let Some(snap) = snapshot {
        if is_local_gpu_node(node, snap) {
            let mut parts: Vec<String> = Vec::new();
            let temp_warn = snap.hardware.gpu_temp_c.is_some_and(|t| t >= 85.0);
            if let Some(t) = snap.hardware.gpu_temp_c {
                parts.push(format!("{t:.0}°C"));
            }
            if let Some(w) = snap.hardware.gpu_power_w {
                parts.push(format!("{w:.0}W"));
            }
            let (used, total) = local_gpu_memory_gb(snap);
            let mem_warn = total > 0.0 && (used / total) >= 0.90;
            if total > 0.0 {
                parts.push(format!("{used:.0}/{total:.0}G"));
            }
            let text = if parts.is_empty() {
                "LOCAL GPU".to_string()
            } else {
                parts.join(" · ")
            };
            return (text, temp_warn || mem_warn);
        }

        if let Some(rn) = snap
            .remote_nodes
            .iter()
            .find(|r| r.name.eq_ignore_ascii_case(node))
        {
            if brand.is_cloud_vendor() || rn.url.trim().to_ascii_lowercase().starts_with("https://")
            {
                return ("CLOUD".to_string(), false);
            }
            let kind = if rn.ephemeral { "EPHEMERAL" } else { "REMOTE" };
            if rn.latency_ms > 0.0 {
                return (format!("{:.0}ms · {kind}", rn.latency_ms), false);
            }
            return (kind.to_string(), false);
        }
    }

    if brand.is_cloud_vendor() {
        return ("CLOUD".to_string(), false);
    }
    if node.eq_ignore_ascii_case("local") {
        return ("LOCAL GPU".to_string(), false);
    }
    if brand == EndpointBrand::CloudTunnel {
        return ("EPHEMERAL".to_string(), false);
    }
    ("REMOTE GPU".to_string(), false)
}

fn tps_particle_kinematics(phase: SwarmPhase, effective_tps: f64) -> (f32, f32, f32, usize) {
    let tps = effective_tps.max(0.0) as f32;
    let speed = (0.75 + (tps / 32.0).powf(0.82)).clamp(0.85, 4.6);
    let norm = ((speed - 0.85) / (4.6 - 0.85)).clamp(0.0, 1.0);
    match phase {
        SwarmPhase::Prompting => {
            let p_speed = speed.max(1.65);
            (4.8 + norm * 4.2, p_speed, 4.6 + norm * 0.8, 9)
        }
        SwarmPhase::Thinking | SwarmPhase::Streaming | SwarmPhase::ToolCalling => {
            let rate = 3.2 + norm * 8.8;
            let size = 4.0 + norm * 1.1;
            let cap = (5.0 + norm * 9.0).round() as usize;
            (rate, speed, size, cap.clamp(5, 14))
        }
        SwarmPhase::Done | SwarmPhase::Error => (0.0, 0.85, 3.5, 0),
    }
}

fn compute_replay_since_ms(window_idx: usize) -> i64 {
    let secs = REPLAY_WINDOWS_SECS
        .get(window_idx)
        .copied()
        .unwrap_or(21_600);
    chrono::Utc::now().timestamp_millis() - secs * 1000
}

fn format_hh_mm_ss(ts_ms: i64) -> String {
    chrono::DateTime::<chrono::Utc>::from_timestamp_millis(ts_ms)
        .map(|dt| {
            let local: chrono::DateTime<chrono::Local> = dt.into();
            local.format("%H:%M:%S").to_string()
        })
        .unwrap_or_else(|| "--:--:--".to_string())
}

fn backend_from_provider_str(provider: &str) -> BackendKind {
    match provider.trim().to_ascii_lowercase().as_str() {
        "unsloth" => BackendKind::Unsloth,
        "strata" => BackendKind::Strata,
        "ollama" => BackendKind::Ollama,
        "llama-server" | "llama.cpp" | "llamacpp" => BackendKind::LlamaServer,
        _ => BackendKind::Remote,
    }
}

fn span_to_dispatch_event(s: &LlmSpanSummary) -> SwarmEvent {
    let node = if s.node.trim().is_empty() {
        "local".to_string()
    } else {
        s.node.clone()
    };
    let model = if s.model.trim().is_empty() {
        s.asked_model.clone()
    } else {
        s.model.clone()
    };
    SwarmEvent::Dispatch {
        ts_ms: s.started_at_ms,
        request_id: s.span_id.clone(),
        correlation_id: None,
        parent_request_id: s.parent_span_id.clone(),
        orchestrator: if s.project_name.trim().is_empty() {
            "Replay".to_string()
        } else {
            s.project_name.clone()
        },
        agent_name: (!s.span_name.trim().is_empty()).then(|| s.span_name.clone()),
        node,
        backend: backend_from_provider_str(&s.provider),
        model,
        asked_model: s.asked_model.clone(),
        task_type: (!s.span_kind.trim().is_empty()).then(|| s.span_kind.clone()),
        route_reason: Some(format!("Replayed span from {}", s.source)),
        attempt: Some(1),
        prompt_preview: s.input_preview.clone(),
        system_preview: None,
        stream: true,
        trace_id: Some(s.trace_id.clone()),
        span_id: Some(s.span_id.clone()),
    }
}

fn span_to_token_event(s: &LlmSpanSummary) -> SwarmEvent {
    let kind = if s.has_tool_calls {
        SwarmTokenKind::ToolCall
    } else if s.has_reasoning && s.output_preview.trim().is_empty() {
        SwarmTokenKind::Thinking
    } else {
        SwarmTokenKind::Output
    };
    let text = if !s.output_preview.trim().is_empty() {
        s.output_preview.clone()
    } else if s.has_reasoning {
        "Reasoning tokens recorded in trace…".to_string()
    } else {
        "Streaming completion…".to_string()
    };
    SwarmEvent::Token {
        ts_ms: (s.started_at_ms + s.ended_at_ms) / 2,
        request_id: s.span_id.clone(),
        correlation_id: None,
        node: if s.node.trim().is_empty() {
            "local".to_string()
        } else {
            s.node.clone()
        },
        model: s.model.clone(),
        token_kind: kind,
        text,
        decode_tps: s.decode_tps.unwrap_or(68.0),
    }
}

fn span_to_complete_event(s: &LlmSpanSummary) -> SwarmEvent {
    SwarmEvent::Complete {
        ts_ms: s.ended_at_ms,
        request_id: s.span_id.clone(),
        correlation_id: None,
        node: if s.node.trim().is_empty() {
            "local".to_string()
        } else {
            s.node.clone()
        },
        model: s.model.clone(),
        ok: s.status_ok,
        status_code: s.status_code.unwrap_or(if s.status_ok { 200 } else { 500 }),
        latency_ms: s.latency_ms,
        ttft_ms: s.ttft_ms,
        decode_tps: s.decode_tps.unwrap_or(0.0),
        prompt_tokens: s.prompt_tokens,
        completion_tokens: s.completion_tokens,
        reasoning_tokens: s.reasoning_tokens,
        error: s.error_message.clone(),
        trace_id: Some(s.trace_id.clone()),
    }
}

fn build_demo_replay_spans() -> Vec<LlmSpanSummary> {
    let now = chrono::Utc::now().timestamp_millis();
    let t0 = now - 3 * 3_600_000; // 3 hours ago
    vec![
        LlmSpanSummary {
            span_id: "rep-1".to_string(),
            trace_id: "rep-trace-1".to_string(),
            span_name: "architect".to_string(),
            span_kind: "plan".to_string(),
            project_name: "Antigravity".to_string(),
            started_at_ms: t0,
            ended_at_ms: t0 + 4200,
            latency_ms: 4200.0,
            ttft_ms: Some(92.0),
            decode_tps: Some(64.0),
            node: "NYX".to_string(),
            provider: "strata".to_string(),
            model: "Reasoner-70B-MoE".to_string(),
            asked_model: "NYX/Reasoner-70B-MoE".to_string(),
            status_code: Some(200),
            status_ok: true,
            prompt_tokens: 820,
            completion_tokens: 280,
            reasoning_tokens: 190,
            total_tokens: 1290,
            has_reasoning: true,
            source: "sqlite".to_string(),
            input_preview: "Plan multi-node shader refraction architecture for OLED canvas".to_string(),
            output_preview: "Pass 1 dot-grid -> Pass 2 braided conduits -> Pass 3 Liquid Glass".to_string(),
            ..Default::default()
        },
        // 42-minute overnight silent gap -> compressed to 0.5s!
        LlmSpanSummary {
            span_id: "rep-2".to_string(),
            trace_id: "rep-trace-2".to_string(),
            span_name: "lead-coder".to_string(),
            span_kind: "code".to_string(),
            project_name: "Antigravity".to_string(),
            started_at_ms: t0 + 2_520_000,
            ended_at_ms: t0 + 2_525_800,
            latency_ms: 5800.0,
            ttft_ms: Some(44.0),
            decode_tps: Some(128.4),
            node: "local".to_string(),
            provider: "unsloth".to_string(),
            model: "Coder-32B-Instruct".to_string(),
            asked_model: "local/Coder-32B-Instruct".to_string(),
            status_code: Some(200),
            status_ok: true,
            prompt_tokens: 610,
            completion_tokens: 420,
            total_tokens: 1030,
            source: "sqlite".to_string(),
            input_preview: "Implement compressed ReplaySchedule with idle-gap collapsing".to_string(),
            output_preview: "pub fn build(spans: &[LlmSpanSummary]) -> ReplaySchedule { ... }".to_string(),
            ..Default::default()
        },
        LlmSpanSummary {
            span_id: "rep-3".to_string(),
            trace_id: "rep-trace-2".to_string(),
            parent_span_id: Some("rep-2".to_string()),
            span_name: "verifier-1".to_string(),
            span_kind: "test".to_string(),
            project_name: "Antigravity".to_string(),
            started_at_ms: t0 + 2_520_600,
            ended_at_ms: t0 + 2_524_900,
            latency_ms: 4300.0,
            ttft_ms: Some(58.0),
            decode_tps: Some(96.0),
            node: "local".to_string(),
            provider: "unsloth".to_string(),
            model: "Coder-32B-Instruct".to_string(),
            asked_model: "local/Coder-32B-Instruct".to_string(),
            status_code: Some(200),
            status_ok: true,
            prompt_tokens: 340,
            completion_tokens: 210,
            total_tokens: 550,
            source: "sqlite".to_string(),
            input_preview: "Verify zero overlap across pods, petals, sparks & pills".to_string(),
            output_preview: "All layout & hit-test assertions passed cleanly.".to_string(),
            ..Default::default()
        },
        LlmSpanSummary {
            span_id: "rep-4".to_string(),
            trace_id: "rep-trace-3".to_string(),
            span_name: "doc-synth".to_string(),
            span_kind: "review".to_string(),
            project_name: "Antigravity".to_string(),
            started_at_ms: t0 + 2_521_100,
            ended_at_ms: t0 + 2_526_200,
            latency_ms: 5100.0,
            ttft_ms: Some(140.0),
            decode_tps: Some(152.0),
            node: "kimi".to_string(),
            provider: "remote".to_string(),
            model: "kimi-k2.5".to_string(),
            asked_model: "kimi/kimi-k2.5".to_string(),
            status_code: Some(200),
            status_ok: true,
            prompt_tokens: 920,
            completion_tokens: 310,
            total_tokens: 1230,
            source: "sqlite".to_string(),
            input_preview: "Audit overnight fleet metrics across local & cloud endpoints".to_string(),
            output_preview: "Zero dropped spans; peak throughput 391 tok/s on local GPU.".to_string(),
            ..Default::default()
        },
        // Another 90-minute gap -> compressed to 0.5s!
        LlmSpanSummary {
            span_id: "rep-5".to_string(),
            trace_id: "rep-trace-4".to_string(),
            span_name: "spec-review".to_string(),
            span_kind: "plan".to_string(),
            project_name: "Antigravity".to_string(),
            started_at_ms: t0 + 7_920_000,
            ended_at_ms: t0 + 7_923_500,
            latency_ms: 3500.0,
            ttft_ms: Some(86.0),
            decode_tps: Some(118.0),
            node: "gemini".to_string(),
            provider: "remote".to_string(),
            model: "gemini-2.5-pro".to_string(),
            asked_model: "google/gemini-2.5-pro".to_string(),
            status_code: Some(200),
            status_ok: true,
            prompt_tokens: 510,
            completion_tokens: 240,
            total_tokens: 750,
            source: "sqlite".to_string(),
            input_preview: "Validate vector emblem geometry at 1x and 2x HiDPI".to_string(),
            output_preview: "All 11 vector emblems stay sharp at 1x and 2x scale.".to_string(),
            ..Default::default()
        },
    ]
}

fn draw_google_wave_ring(
    p: &mut Painter<'_>,
    center: Vec2,
    radius: f32,
    width: f32,
    phase_rad: f32,
    alpha: f32,
) {
    let seg = TAU * 0.25;
    for i in 0..4 {
        let start = phase_rad + i as f32 * seg;
        let c0 = GOOGLE_WAVE_COLORS[i];
        let c1 = GOOGLE_WAVE_COLORS[(i + 1) % 4];
        p.arc(
            center,
            radius,
            width * 2.3,
            start,
            seg + 0.02,
            c0.alpha(0.18 * alpha),
            c1.alpha(0.18 * alpha),
        );
        p.arc(
            center,
            radius,
            width,
            start,
            seg + 0.015,
            c0.lerp(Color::WHITE, 0.10).alpha(0.92 * alpha),
            c1.lerp(Color::WHITE, 0.10).alpha(0.92 * alpha),
        );
    }
}

fn draw_google_wave_bar(
    p: &mut Painter<'_>,
    x0: f32,
    x1: f32,
    y: f32,
    width: f32,
    phase: f32,
    alpha: f32,
) {
    let span = (x1 - x0).max(1.0);
    let steps = 12usize;
    let step_w = span / steps as f32;
    for i in 0..steps {
        let t = ((i as f32 / steps as f32) + phase) % 1.0;
        let f = t * 4.0;
        let idx = (f.floor() as usize) % 4;
        let frac = f - f.floor();
        let col = GOOGLE_WAVE_COLORS[idx]
            .lerp(GOOGLE_WAVE_COLORS[(idx + 1) % 4], frac)
            .alpha(alpha);
        let sx = x0 + i as f32 * step_w;
        p.line(vec2(sx, y), vec2(sx + step_w + 0.6, y), width, col);
    }
}

/// Extracts a real tool/function name from a streaming or non-streaming `ToolCall` chunk
/// while ignoring continuation JSON argument fragments (like `"{\"path\":"` or `"\"foo\"}"`).
fn extract_new_tool_call_name(text: &str, buf_was_empty: bool) -> Option<String> {
    let first = text.trim().lines().next()?.trim();
    if first.is_empty() {
        return None;
    }
    let candidate = if let Some((before, _)) = first.split_once('(') {
        before.trim()
    } else if buf_was_empty {
        first.split_whitespace().next().unwrap_or("")
    } else {
        return None;
    };
    if candidate.is_empty() {
        return None;
    }
    let mut chars = candidate.chars();
    let first_ch = chars.next()?;
    if !(first_ch.is_ascii_alphabetic() || first_ch == '_') {
        return None;
    }
    if !chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.' | ':')) {
        return None;
    }
    Some(truncate_chars(candidate, 13))
}

fn format_tool_spark_label(fn_name: &str) -> String {
    let lower = fn_name.to_ascii_lowercase();
    let sym = if lower.contains("read")
        || lower.contains("grep")
        || lower.contains("search")
        || lower.contains("find")
        || lower.contains("list")
    {
        '⌕'
    } else if lower.contains("edit") || lower.contains("write") || lower.contains("patch") {
        '✎'
    } else if lower.contains("bash")
        || lower.contains("shell")
        || lower.contains("cmd")
        || lower.contains("command")
        || lower.contains("exec")
        || lower.contains("run")
        || lower.contains("test")
        || lower.contains("build")
    {
        '⌘'
    } else {
        '⚙'
    };
    format!("{sym} {}", truncate_chars(fn_name, 13))
}

fn swarm_card_glass_material(
    base: Material,
    accent: AccentPreset,
    reduce_transparency: bool,
) -> Material {
    let mut m = base;
    m.refraction = 19.0;
    m.depth = 15.0;
    m.outer_refraction = 3.2;
    m.outer_depth = 4.0;
    m.shadow = 0.44;
    m.shadow_radius = 22.0;
    m.shadow_y = 8.0;
    m.inner_glow = 0.20;
    m.light_spill = 0.26;
    if reduce_transparency {
        m.dispersion = 0.0;
        m.tint = Some(BG_SURFACE.alpha(0.95));
    } else {
        m.blur = base.blur.clamp(13.0, 26.0);
        m.rim = 0.62;
        m.rim_width = 0.95;
        m.rim_base = 0.34;
        m.dispersion = if accent.is_monochrome() { 0.035 } else { 0.065 };
        m.tint = Some(BG_SURFACE.alpha(if accent.is_monochrome() {
            0.75
        } else {
            0.70
        }));
    }
    m
}

fn swarm_pill_glass_material(base: Material, reduce_transparency: bool) -> Material {
    let mut m = base;
    m.refraction = 12.5;
    m.depth = 8.5;
    m.shadow = 0.34;
    m.shadow_radius = 11.0;
    m.shadow_y = 3.5;
    m.rim = 0.58;
    m.rim_width = 0.9;
    m.rim_base = 0.32;
    if reduce_transparency {
        m.dispersion = 0.0;
        m.tint = Some(BG_ELEVATED.alpha(0.95));
    } else {
        m.blur = 11.0;
        m.dispersion = 0.03;
        m.tint = Some(BG_ELEVATED.alpha(0.78));
    }
    m
}

fn phase_primary_color(phase: SwarmPhase, accent: AccentPreset) -> Color {
    match phase {
        SwarmPhase::Prompting => match accent {
            AccentPreset::ProMonochrome => SEMANTIC_TEAL,
            AccentPreset::AppleBlue => SEMANTIC_BLUE.lerp(SEMANTIC_TEAL, 0.45),
            AccentPreset::NocturnalAmber => SEMANTIC_AMBER,
            AccentPreset::NocturnalCrimson => DOT_WARN,
        },
        SwarmPhase::Thinking => SEMANTIC_PURPLE,
        SwarmPhase::Streaming => DOT_OK,
        SwarmPhase::ToolCalling => SEMANTIC_TEAL,
        SwarmPhase::Done => DOT_OK.alpha(0.75),
        SwarmPhase::Error => DOT_BAD,
    }
}

fn endpoint_key(node: &str, model: &str) -> String {
    format!("{}::{}", node.trim().to_ascii_lowercase(), model.trim())
}

fn ring1_angle(index: usize, count: usize) -> f32 {
    // Keep Pod 0 anchored stably in the upper-right quadrant across 1 -> 2 -> 3 -> 4+ pods
    // so adding a second endpoint never flips Pod 0 (or its petals) 180 deg across the Core.
    match count {
        0 | 1 => -0.22,
        2 => {
            if index == 0 {
                -0.18
            } else {
                PI - 0.18
            }
        }
        3 => match index {
            0 => -PI / 6.0,
            1 => -5.0 * PI / 6.0,
            _ => FRAC_PI_2,
        },
        _ => -FRAC_PI_2 + (PI / count as f32) + (index as f32) * (TAU / count as f32),
    }
}

fn ease_out_cubic(t: f32) -> f32 {
    let u = 1.0 - t.clamp(0.0, 1.0);
    1.0 - u * u * u
}

fn rect_rim_port(center: Vec2, size: Vec2, target: Vec2) -> (Vec2, Vec2) {
    let d = target - center;
    let half = size * 0.5;
    if d.length() < 1e-4 {
        return (center + vec2(half.x, 0.0), vec2(1.0, 0.0));
    }
    let tx = if d.x.abs() > 1e-5 {
        half.x / d.x.abs()
    } else {
        f32::MAX
    };
    let ty = if d.y.abs() > 1e-5 {
        half.y / d.y.abs()
    } else {
        f32::MAX
    };
    let t = tx.min(ty);
    let pt = center + d * t;
    let normal = if tx < ty {
        vec2(d.x.signum(), 0.0)
    } else {
        vec2(0.0, d.y.signum())
    };
    let blended = (normal * 0.55 + d.normalized() * 0.45).normalized();
    (pt, blended)
}

fn compute_wire_bezier_world(
    from_center: Vec2,
    from_size: Vec2,
    to_center: Vec2,
    to_size: Vec2,
    is_ring2: bool,
    sway_sign: f32,
) -> (Vec2, Vec2, Vec2, Vec2) {
    let (p0, n0) = rect_rim_port(from_center, from_size, to_center);
    let (p3, n3) = rect_rim_port(to_center, to_size, from_center);
    let span = (p3 - p0).length();
    let tangent = if is_ring2 {
        (span * 0.38).clamp(28.0, 96.0)
    } else {
        (span * 0.36).clamp(40.0, 136.0)
    };
    let dir = (p3 - p0).normalized();
    let perp = vec2(-dir.y, dir.x);
    let sway = (span * 0.065).clamp(6.0, 18.0) * sway_sign;

    let p1 = p0 + n0 * tangent + perp * sway;
    let p2 = p3 + n3 * tangent + perp * sway;
    (p0, p1, p2, p3)
}

fn cubic_bezier(p0: Vec2, p1: Vec2, p2: Vec2, p3: Vec2, t: f32) -> Vec2 {
    let u = 1.0 - t;
    let tt = t * t;
    let uu = u * u;
    let uuu = uu * u;
    let ttt = tt * t;
    p0 * uuu + p1 * (3.0 * uu * t) + p2 * (3.0 * u * tt) + p3 * ttt
}

fn point_to_segment_dist(p: Vec2, a: Vec2, b: Vec2) -> f32 {
    let ab = b - a;
    let len_sq = ab.dot(ab);
    if len_sq < 1e-6 {
        return (p - a).length();
    }
    let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    (p - (a + ab * t)).length()
}

fn point_to_cubic_bezier_dist(
    p: Vec2,
    p0: Vec2,
    p1: Vec2,
    p2: Vec2,
    p3: Vec2,
    samples: usize,
) -> f32 {
    let n = samples.max(4);
    let mut prev = p0;
    let mut best = f32::MAX;
    for i in 1..=n {
        let t = i as f32 / n as f32;
        let cur = cubic_bezier(p0, p1, p2, p3, t);
        best = best.min(point_to_segment_dist(p, prev, cur));
        prev = cur;
    }
    best
}

fn format_wire_pill_label(run: Option<&SwarmRun>) -> String {
    let Some(r) = run else {
        return "idle".to_string();
    };
    let prefix = r
        .task_type
        .as_deref()
        .filter(|s| !s.is_empty())
        .map(|s| truncate_chars(s, 8));

    match r.phase {
        SwarmPhase::Prompting => match prefix {
            Some(p) => format!("{p} · prompt…"),
            None => "prompting…".to_string(),
        },
        SwarmPhase::Thinking => match prefix {
            Some(p) if r.effective_tps() > 0.0 => format!("{p} · think {:.0}", r.effective_tps()),
            Some(p) => format!("{p} · think…"),
            None => "thinking…".to_string(),
        },
        SwarmPhase::Streaming => {
            let spd = format_compact_tps(r.effective_tps());
            match prefix {
                Some(p) => format!("{p} · {spd}"),
                None => spd,
            }
        }
        SwarmPhase::ToolCalling => match prefix {
            Some(p) => format!("{p} · tool"),
            None => "tool call".to_string(),
        },
        SwarmPhase::Done => {
            let secs = r.effective_latency_ms() / 1000.0;
            if secs >= 0.1 {
                format!("done · {secs:.1}s")
            } else {
                "done".to_string()
            }
        }
        SwarmPhase::Error => {
            if r.status_code > 0 {
                format!("err {}", r.status_code)
            } else {
                "error".to_string()
            }
        }
    }
}

fn format_compact_tps(tps: f64) -> String {
    if tps <= 0.0 || !tps.is_finite() {
        "—".to_string()
    } else if tps >= 100.0 {
        format!("{tps:.0} t/s")
    } else {
        format!("{tps:.1} t/s")
    }
}

fn format_compact_count(n: u64) -> String {
    if n >= 1_000_000 {
        format!("{:.1}M", n as f64 / 1_000_000.0)
    } else if n >= 1_000 {
        format!("{:.1}k", n as f64 / 1_000.0)
    } else {
        n.to_string()
    }
}

fn count_online_nodes(snapshot: Option<&DashboardSnapshot>, connected: bool) -> usize {
    let Some(snap) = snapshot else {
        return usize::from(connected);
    };
    let local = usize::from(connected || snap.backends.values().any(|b| b.online));
    let remotes = snap.remote_nodes.iter().filter(|n| n.online).count();
    local + remotes
}

fn lookup_node_health_summary(
    node: &str,
    brand: EndpointBrand,
    snapshot: Option<&DashboardSnapshot>,
    connected: bool,
) -> (String, Color) {
    if let Some(snap) = snapshot {
        if is_local_gpu_node(node, snap) {
            let online = connected || snap.backends.values().any(|b| b.online);
            let (used, total) = local_gpu_memory_gb(snap);
            if online && total > 0.0 {
                return (format!("ONLINE · {used:.0}/{total:.0}G"), DOT_OK);
            }
            return (
                if online { "ONLINE" } else { "OFFLINE" }.to_string(),
                if online { DOT_OK } else { DOT_IDLE },
            );
        }
        if let Some(rn) = snap
            .remote_nodes
            .iter()
            .find(|r| r.name.eq_ignore_ascii_case(node))
        {
            if brand.is_cloud_vendor() || rn.url.trim().to_ascii_lowercase().starts_with("https://")
            {
                return ("CLOUD".to_string(), brand.vendor_color().unwrap_or(SEMANTIC_TEAL));
            }
            if rn.online {
                let ping = if rn.latency_ms > 0.0 {
                    format!("ONLINE · {:.0}ms", rn.latency_ms)
                } else {
                    "ONLINE".to_string()
                };
                return (ping, DOT_OK);
            }
            return ("OFFLINE".to_string(), DOT_BAD);
        }
    }
    if brand.is_cloud_vendor() {
        return (
            "CLOUD".to_string(),
            brand.vendor_color().unwrap_or(SEMANTIC_TEAL),
        );
    }
    ("LIVE".to_string(), SEMANTIC_TEAL)
}

fn append_bounded_tail(buf: &mut String, addition: &str, max_bytes: usize) {
    buf.push_str(addition);
    if buf.len() <= max_bytes {
        return;
    }
    let excess = buf.len() - max_bytes;
    let mut cut = excess;
    while cut < buf.len() && !buf.is_char_boundary(cut) {
        cut += 1;
    }
    if let Some(rel_nl) = buf[cut..].bytes().take(192).position(|b| b == b'\n') {
        cut += rel_nl + 1;
    }
    buf.drain(..cut);
}

fn tail_str(text: &str, max_bytes: usize) -> &str {
    if text.len() <= max_bytes {
        return text;
    }
    let mut start = text.len() - max_bytes;
    while start < text.len() && !text.is_char_boundary(start) {
        start += 1;
    }
    &text[start..]
}

fn collapse_whitespace(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn run_rolling_preview(
    run: Option<&SwarmRun>,
    max_lines: usize,
    max_chars_per_line: usize,
) -> (Vec<String>, Color) {
    let Some(r) = run else {
        return (vec!["Idle".to_string()], TEXT_MUTED);
    };
    if let Some(ref err) = r.error
        && !err.trim().is_empty()
    {
        return (
            extract_rolling_lines(err, max_lines, max_chars_per_line, false),
            DOT_BAD,
        );
    }
    match r.phase {
        SwarmPhase::Thinking => {
            if !r.thinking_buf.trim().is_empty() {
                return (
                    extract_rolling_lines(&r.thinking_buf, max_lines, max_chars_per_line, true),
                    SWARM_THINK_INK,
                );
            }
        }
        SwarmPhase::ToolCalling => {
            if !r.tool_buf.trim().is_empty() {
                return (
                    extract_rolling_lines(&r.tool_buf, max_lines, max_chars_per_line, true),
                    SWARM_TOOL_INK,
                );
            }
        }
        SwarmPhase::Prompting => {
            if !r.prompt_preview.trim().is_empty() {
                return (
                    extract_rolling_lines(&r.prompt_preview, max_lines, max_chars_per_line, false),
                    TEXT_SECONDARY,
                );
            }
            return (vec!["Dispatching prompt…".to_string()], TEXT_SECONDARY);
        }
        SwarmPhase::Streaming | SwarmPhase::Done | SwarmPhase::Error => {}
    }

    if !r.output_buf.trim().is_empty() {
        return (
            extract_rolling_lines(&r.output_buf, max_lines, max_chars_per_line, true),
            SWARM_OUTPUT_INK,
        );
    }
    if !r.thinking_buf.trim().is_empty() {
        return (
            extract_rolling_lines(&r.thinking_buf, max_lines, max_chars_per_line, true),
            SWARM_THINK_INK,
        );
    }
    if !r.tool_buf.trim().is_empty() {
        return (
            extract_rolling_lines(&r.tool_buf, max_lines, max_chars_per_line, true),
            SWARM_TOOL_INK,
        );
    }
    if !r.prompt_preview.trim().is_empty() {
        return (
            extract_rolling_lines(&r.prompt_preview, max_lines, max_chars_per_line, false),
            TEXT_SECONDARY,
        );
    }
    (vec![truncate_utf8(r.phase.label(), 24)], TEXT_MUTED)
}

/// Word-boundary-aware line extractor for live pod & petal preview boxes.
/// Avoids chopping short words mid-letter (e.g. `"passed i" / "n 0.03s."`), snapping cleanly
/// on whitespace while only hard-breaking single tokens wider than `max_chars`.
fn extract_rolling_lines(
    text: &str,
    max_lines: usize,
    max_chars: usize,
    from_tail: bool,
) -> Vec<String> {
    if max_lines == 0 || max_chars == 0 {
        return Vec::new();
    }
    let slice = if from_tail {
        let raw_tail = tail_str(text, 1024);
        // If `tail_str` cut mid-word on a very long buffer, advance to the next clean boundary.
        if raw_tail.len() < text.len() {
            if let Some(pos) = raw_tail.find(|c: char| c.is_whitespace()) {
                raw_tail[pos..].trim_start()
            } else {
                raw_tail
            }
        } else {
            raw_tail
        }
    } else {
        let end = text.len().min(1024);
        let mut safe_end = end;
        while safe_end > 0 && !text.is_char_boundary(safe_end) {
            safe_end -= 1;
        }
        &text[..safe_end]
    };

    let mut wrapped: Vec<String> = Vec::new();
    for raw in slice.lines() {
        let trimmed = raw.trim_end_matches('\r');
        if trimmed.trim().is_empty() {
            continue;
        }
        let indent_len = trimmed.chars().take_while(|c| *c == ' ').count().min(2);
        let mut cur = " ".repeat(indent_len);
        let mut cur_len = indent_len;

        for word in trimmed.split_whitespace() {
            let wlen = word.chars().count();
            if cur_len > indent_len && cur_len + 1 + wlen <= max_chars {
                cur.push(' ');
                cur.push_str(word);
                cur_len += 1 + wlen;
            } else if cur_len == indent_len && cur_len + wlen <= max_chars {
                cur.push_str(word);
                cur_len += wlen;
            } else {
                if cur_len > indent_len {
                    wrapped.push(std::mem::take(&mut cur));
                    cur_len = 0;
                }
                if wlen <= max_chars {
                    cur.push_str(word);
                    cur_len = wlen;
                } else {
                    // Only hard-break single tokens longer than the entire box width.
                    for ch in word.chars() {
                        if cur_len >= max_chars {
                            wrapped.push(std::mem::take(&mut cur));
                            cur_len = 0;
                        }
                        cur.push(ch);
                        cur_len += 1;
                    }
                }
            }
        }
        if !cur.trim().is_empty() {
            wrapped.push(cur);
        }
    }

    if wrapped.is_empty() {
        vec!["…".to_string()]
    } else if from_tail && wrapped.len() > max_lines {
        wrapped.split_off(wrapped.len() - max_lines)
    } else {
        wrapped.truncate(max_lines);
        wrapped
    }
}

/// Extracts a concise human-readable subagent/thread badge from colon- or path-delimited
/// agent identifiers (e.g. `"local-coder:code:test_crash_clusterer.py"` -> `"test_crash_cl…"`).
fn short_agent_badge(raw: &str, max_chars: usize) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let tail = trimmed
        .rsplit(':')
        .find(|seg| !seg.trim().is_empty())
        .unwrap_or(trimmed)
        .trim();
    let basename = tail
        .rsplit(['/', '\\'])
        .find(|seg| !seg.trim().is_empty())
        .unwrap_or(tail)
        .trim();
    truncate_chars(basename, max_chars)
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_dispatch(
        req_id: &str,
        node: &str,
        model: &str,
        parent: Option<&str>,
        agent: Option<&str>,
    ) -> SwarmEvent {
        SwarmEvent::Dispatch {
            ts_ms: 1_700_000_000_000,
            request_id: req_id.to_string(),
            correlation_id: None,
            parent_request_id: parent.map(str::to_string),
            orchestrator: "Antigravity".to_string(),
            agent_name: agent.map(str::to_string),
            node: node.to_string(),
            backend: BackendKind::Unsloth,
            model: model.to_string(),
            asked_model: format!("{node}/{model}"),
            task_type: Some("code".to_string()),
            route_reason: Some("test route".to_string()),
            attempt: Some(1),
            prompt_preview: format!("Prompt for {req_id}"),
            system_preview: Some("System instructions".to_string()),
            stream: true,
            trace_id: Some(format!("trace-{req_id}")),
            span_id: None,
        }
    }

    #[test]
    fn ingests_full_swarm_event_lifecycle_ok_and_error() {
        let mut state = SwarmCanvasState::default();

        state.live_graph.ingest_event(
            &SwarmEvent::OrchestratorPulse {
                ts_ms: 100,
                orchestrator: "Claude Code".to_string(),
                goal: Some("Verify telemetry".to_string()),
                status: "active".to_string(),
                active_task: Some("swarm.rs".to_string()),
                detail: None,
                session_id: Some("sess-1".to_string()),
            },
            None,
        );
        assert_eq!(state.live_graph.orchestrator.name, "Claude Code");

        state
            .live_graph
            .ingest_event(&sample_dispatch("r1", "local", "ModelA", None, None), None);
        assert_eq!(state.live_graph.pods.len(), 1);
        assert_eq!(state.live_graph.runs["r1"].phase, SwarmPhase::Prompting);

        state.live_graph.ingest_event(
            &SwarmEvent::Token {
                ts_ms: 140,
                request_id: "r1".to_string(),
                correlation_id: None,
                node: "local".to_string(),
                model: "ModelA".to_string(),
                token_kind: SwarmTokenKind::Thinking,
                text: "analyzing edges...".to_string(),
                decode_tps: 64.0,
            },
            None,
        );
        assert_eq!(state.live_graph.runs["r1"].phase, SwarmPhase::Thinking);

        state.live_graph.ingest_event(
            &SwarmEvent::Token {
                ts_ms: 190,
                request_id: "r1".to_string(),
                correlation_id: None,
                node: "local".to_string(),
                model: "ModelA".to_string(),
                token_kind: SwarmTokenKind::Output,
                text: "fn ok() {}".to_string(),
                decode_tps: 112.5,
            },
            None,
        );
        assert_eq!(state.live_graph.runs["r1"].phase, SwarmPhase::Streaming);

        state.live_graph.ingest_event(
            &SwarmEvent::Complete {
                ts_ms: 400,
                request_id: "r1".to_string(),
                correlation_id: None,
                node: "local".to_string(),
                model: "ModelA".to_string(),
                ok: true,
                status_code: 200,
                latency_ms: 300.0,
                ttft_ms: Some(40.0),
                decode_tps: 112.5,
                prompt_tokens: 120,
                completion_tokens: 45,
                reasoning_tokens: 20,
                error: None,
                trace_id: Some("trace-r1".to_string()),
            },
            None,
        );
        assert_eq!(state.live_graph.runs["r1"].phase, SwarmPhase::Done);

        state
            .live_graph
            .ingest_event(&sample_dispatch("r2", "NYX", "ModelB", None, None), None);
        state.live_graph.ingest_event(
            &SwarmEvent::Complete {
                ts_ms: 500,
                request_id: "r2".to_string(),
                correlation_id: None,
                node: "NYX".to_string(),
                model: "ModelB".to_string(),
                ok: false,
                status_code: 503,
                latency_ms: 80.0,
                ttft_ms: None,
                decode_tps: 0.0,
                prompt_tokens: 50,
                completion_tokens: 0,
                reasoning_tokens: 0,
                error: Some("backend overloaded".to_string()),
                trace_id: None,
            },
            None,
        );
        assert_eq!(state.live_graph.runs["r2"].phase, SwarmPhase::Error);
        let agg = state.live_graph.aggregate_metrics();
        assert_eq!(agg.error_count, 1);
        assert_eq!(agg.completed_count, 1);
    }

    #[test]
    fn brand_inference_and_collision_free_distinct_colors_across_seven_endpoints() {
        let mut graph = SwarmGraph::default();
        let specs = [
            ("local", "Coder-32B", BackendKind::Unsloth, EndpointBrand::LocalGpu),
            ("NYX", "Reasoner-70B", BackendKind::Strata, EndpointBrand::LocalGpu),
            ("colab", "Draft-14B", BackendKind::Remote, EndpointBrand::CloudTunnel),
            ("kimi", "kimi-k2.5", BackendKind::Remote, EndpointBrand::Kimi),
            ("claude", "claude-sonnet-4", BackendKind::Remote, EndpointBrand::Anthropic),
            ("gemini", "gemini-2.5-pro", BackendKind::Remote, EndpointBrand::Gemini),
            ("copilot", "gpt-4o", BackendKind::Remote, EndpointBrand::Copilot),
        ];

        let mut assigned_hexes: HashSet<u32> = HashSet::new();
        for (idx, &(node, model, backend, expected_brand)) in specs.iter().enumerate() {
            let inferred = infer_endpoint_brand(node, model, backend, None, None);
            assert_eq!(inferred, expected_brand, "brand mismatch for {node}/{model}");

            let mut ev = sample_dispatch(&format!("b-{idx}"), node, model, None, None);
            if let SwarmEvent::Dispatch {
                backend: ref mut b, ..
            } = ev
            {
                *b = backend;
            }
            graph.ingest_event(&ev, None);
            let pod = &graph.pods[&endpoint_key(node, model)];
            assert_eq!(pod.brand, expected_brand);
            assert!(
                assigned_hexes.insert(pod.color.to_hex()),
                "collision detected: {node} reused color #{:06X}",
                pod.color.to_hex()
            );
        }
        assert_eq!(assigned_hexes.len(), specs.len());
    }

    #[test]
    fn replay_schedule_compresses_idle_gaps_and_isolates_replay_from_live() {
        let base = 1_700_000_000_000_i64;
        let spans = vec![
            LlmSpanSummary {
                span_id: "s1".to_string(),
                trace_id: "t1".to_string(),
                started_at_ms: base,
                ended_at_ms: base + 2000,
                latency_ms: 2000.0,
                decode_tps: Some(90.0),
                node: "local".to_string(),
                provider: "unsloth".to_string(),
                model: "Coder-32B".to_string(),
                status_ok: true,
                input_preview: "first burst".to_string(),
                output_preview: "first out".to_string(),
                ..Default::default()
            },
            // 2-hour silent gap (7_200_000 ms) must collapse to 0.5s compressed!
            LlmSpanSummary {
                span_id: "s2".to_string(),
                trace_id: "t2".to_string(),
                started_at_ms: base + 7_200_000,
                ended_at_ms: base + 7_202_000,
                latency_ms: 2000.0,
                decode_tps: Some(120.0),
                node: "kimi".to_string(),
                provider: "remote".to_string(),
                model: "kimi-k2.5".to_string(),
                status_ok: true,
                input_preview: "second burst".to_string(),
                output_preview: "second out".to_string(),
                ..Default::default()
            },
        ];

        let sched = ReplaySchedule::build(&spans);
        assert_eq!(sched.items.len(), 2);
        let gap_comp = sched.items[1].comp_start_s - sched.items[0].comp_end_s;
        assert!(
            (0.40..=0.65).contains(&gap_comp),
            "expected ~0.5s compressed gap, got {gap_comp}"
        );
        assert!(sched.total_compressed_s < 10.0);

        // Playing replay populates replay_graph while leaving live_graph completely untouched!
        let mut state = SwarmCanvasState::default();
        state
            .live_graph
            .ingest_event(&sample_dispatch("live-only", "NYX", "ModelLive", None, None), None);
        let live = LiveDataState {
            swarm_replay_spans: spans,
            swarm_replay_gen: 1,
            ..Default::default()
        };
        state.enter_replay_mode_for_demo(&live);
        assert_eq!(state.mode, SwarmMode::Replay);
        assert!(!state.replay_graph.pods.is_empty());
        assert_eq!(state.live_graph.pods.len(), 1);
        assert!(state.live_graph.runs.contains_key("live-only"));
        assert!(!state.live_graph.runs.contains_key("s1"));
    }

    #[test]
    fn tool_and_verify_sparks_spawn_hit_test_and_expire_with_hover_pause() {
        let mut state = SwarmCanvasState::default();
        state.live_graph.ingest_event(
            &sample_dispatch("r1", "local", "Coder-32B", None, None),
            None,
        );
        // Tool pulse -> Core spark
        state.live_graph.ingest_event(
            &SwarmEvent::OrchestratorPulse {
                ts_ms: 1000,
                orchestrator: "Antigravity".to_string(),
                goal: None,
                status: "active".to_string(),
                active_task: Some("edit_file swarm.rs".to_string()),
                detail: Some("Updating sparks".to_string()),
                session_id: None,
            },
            None,
        );
        // Verify PASS pulse -> anchored to local Pod
        state.live_graph.ingest_event(
            &SwarmEvent::OrchestratorPulse {
                ts_ms: 1100,
                orchestrator: "Antigravity".to_string(),
                goal: None,
                status: "active".to_string(),
                active_task: Some("cargo test".to_string()),
                detail: Some("Attempt 1 PASSED on local".to_string()),
                session_id: None,
            },
            None,
        );
        assert_eq!(state.live_graph.sparks.len(), 2);
        assert!(
            state
                .live_graph
                .sparks
                .values()
                .any(|s| matches!(s.anchor, SparkAnchor::Core(_)) && s.kind == SparkKind::Tool)
        );
        assert!(
            state
                .live_graph
                .sparks
                .values()
                .any(|s| matches!(s.anchor, SparkAnchor::Pod(_)) && s.kind == SparkKind::VerifyPass)
        );
        assert!(
            !state.live_graph.flint_particles.is_empty(),
            "spawning command/verify sparks must ignite flint-and-steel ember particles"
        );
        assert!(
            !state.live_graph.flint_flashes.is_empty(),
            "spawning sparks must create a rim strike flash"
        );

        for sp in state.live_graph.sparks.values_mut() {
            sp.spawn_t = 1.0;
        }
        state.live_graph.solve_layout_immediate(None);

        // Hit-test spark directly
        let vp = vec2(640.0, 400.0);
        let wires = state.live_graph.build_wire_geometries(
            state.camera,
            vp,
            &state.selection,
            &state.hovered,
            None,
            None,
        );
        let first_spark = state.live_graph.ordered_sparks()[0].clone();
        let sp_screen = state.camera.world_to_screen(first_spark.pos, vp);
        assert_eq!(
            state.live_graph.hit_test(state.camera, sp_screen, vp, &wires),
            HitTarget::Spark(first_spark.id.clone())
        );

        // Hovering pauses 4s spark cooldown; unhovering expires after 4s max
        state.hovered = HitTarget::Spark(first_spark.id.clone());
        for _ in 0..100 {
            state.tick(0.05, None);
        }
        assert!(
            state.live_graph.sparks.contains_key(&first_spark.id),
            "hovered spark must not expire"
        );
        state.hovered = HitTarget::Background;
        for _ in 0..86 {
            state.tick(0.05, None);
        }
        assert!(
            !state.live_graph.sparks.contains_key(&first_spark.id),
            "unhovered spark should expire within 4.0s max"
        );
    }

    #[test]
    fn zero_overlaps_across_pods_petals_sparks_and_mid_wire_pills() {
        let mut state = SwarmCanvasState::default();
        state.seed_demo_burst();

        let vp = vec2(640.0, 400.0);
        state.camera.zoom = 0.85;
        let wires = state.live_graph.build_wire_geometries(
            state.camera,
            vp,
            &state.selection,
            &state.hovered,
            None,
            None,
        );

        let core_r = Rect::from_center_size(Vec2::ZERO, CORE_SIZE);
        let mut solid_rects: Vec<(String, Rect)> = vec![("core".to_string(), core_r)];
        for pod in state.live_graph.pods.values() {
            solid_rects.push((format!("pod:{}", pod.id), Rect::from_center_size(pod.pos, POD_SIZE)));
        }
        for pt in state.live_graph.petals.values() {
            solid_rects.push((
                format!("petal:{}", pt.request_id),
                Rect::from_center_size(pt.pos, PETAL_SIZE),
            ));
        }
        for sp in state.live_graph.sparks.values() {
            solid_rects.push((
                format!("spark:{}", sp.id),
                Rect::from_center_size(sp.pos, SPARK_SIZE),
            ));
        }

        // Zero pairwise intersections among Core, Pods, Petals, and Sparks!
        for i in 0..solid_rects.len() {
            for j in (i + 1)..solid_rects.len() {
                assert!(
                    !solid_rects[i].1.intersects(&solid_rects[j].1),
                    "overlap between {} and {}",
                    solid_rects[i].0,
                    solid_rects[j].0
                );
            }
        }

        // Every placed mid-wire pill has zero overlap with any node or spark!
        let screen_solids: Vec<Rect> = solid_rects
            .iter()
            .map(|(_, r)| state.camera.world_rect_to_screen(r.center(), r.size(), vp))
            .collect();
        for w in &wires {
            if w.pill_rect.is_positive() {
                for sr in &screen_solids {
                    assert!(
                        !w.pill_rect.intersects(sr),
                        "wire pill {} intersects node/spark rect",
                        w.request_id
                    );
                }
            }
        }
    }

    #[test]
    fn effective_tps_particle_speed_strictly_increases_across_all_active_phases() {
        for phase in [SwarmPhase::Thinking, SwarmPhase::Streaming, SwarmPhase::ToolCalling] {
            let (_, s20, _, _) = tps_particle_kinematics(phase, 20.0);
            let (_, s50, _, _) = tps_particle_kinematics(phase, 50.0);
            let (_, s100, _, _) = tps_particle_kinematics(phase, 100.0);
            let (_, s180, _, _) = tps_particle_kinematics(phase, 180.0);
            assert!(s20 < s50 && s50 < s100 && s100 < s180);
            assert!(s180 <= 4.61 && s20 >= 1.2);
        }
    }

    #[test]
    fn four_concurrent_calls_on_same_endpoint_spawn_one_pod_and_three_petals_even_after_first_finishes() {
        let mut state = SwarmCanvasState::default();
        for i in 1..=4 {
            state.live_graph.ingest_event(
                &sample_dispatch(
                    &format!("ornith-{i}"),
                    "local",
                    "Ornith-35B",
                    None,
                    Some(&format!("thread-{i}")),
                ),
                None,
            );
        }
        assert_eq!(state.live_graph.pods.len(), 1);
        assert_eq!(state.live_graph.petals.len(), 3);

        state.live_graph.ingest_event(
            &SwarmEvent::Complete {
                ts_ms: 999,
                request_id: "ornith-1".to_string(),
                correlation_id: None,
                node: "local".to_string(),
                model: "Ornith-35B".to_string(),
                ok: true,
                status_code: 200,
                latency_ms: 400.0,
                ttft_ms: Some(40.0),
                decode_tps: 110.0,
                prompt_tokens: 100,
                completion_tokens: 60,
                reasoning_tokens: 0,
                error: None,
                trace_id: None,
            },
            None,
        );
        state.live_graph.ingest_event(
            &sample_dispatch("ornith-5", "local", "Ornith-35B", None, Some("thread-5")),
            None,
        );
        assert_eq!(state.live_graph.pods.len(), 1);
        assert_eq!(state.live_graph.petals.len(), 4);
    }

    #[test]
    fn renders_live_replay_and_all_five_inspectors_without_panic() {
        let mut ctx = Context::new();
        let brands = BrandTextureAtlas::load(&mut ctx);
        let mut state = SwarmCanvasState::default();
        let live = LiveDataState::default();
        let area = rect(18.0, 76.0, 1244.0, 712.0);
        let mat = Material::THICK;

        // Live demo burst across all 5 inspector modes (Core, Wire, Pod, Petal, Spark)
        state.seed_demo_burst();
        let first_petal = state.live_graph.ordered_petals()[0].request_id.clone();
        let first_spark = state.live_graph.ordered_sparks()[0].id.clone();
        for i in 0..5 {
            match i {
                0 => state.select_core(),
                1 => state.select_first_wire(),
                2 => state.select_first_pod(),
                3 => state.selection = Some(SwarmSelection::Petal(first_petal.clone())),
                _ => state.selection = Some(SwarmSelection::Spark(first_spark.clone())),
            }
            ctx.begin_frame(vec2(1280.0, 800.0), 1.0, i as f64 / 30.0, &[]);
            let act = show_swarm_fullscreen(
                &mut ctx,
                area,
                mat,
                AccentPreset::ProMonochrome,
                &brands,
                &mut state,
                &live,
            );
            ctx.end_frame();
            assert_eq!(act, SwarmAction::None);
        }

        // Replay mode with Quick-Timelapse Scrubber
        state.enter_replay_mode_for_demo(&live);
        ctx.begin_frame(vec2(1280.0, 800.0), 1.0, 0.5, &[]);
        let act = show_swarm_fullscreen(
            &mut ctx,
            area,
            mat,
            AccentPreset::AppleBlue,
            &brands,
            &mut state,
            &live,
        );
        ctx.end_frame();
        assert_eq!(act, SwarmAction::None);
    }

    #[test]
    fn true_to_life_nodes_and_secondary_cores_exit_smoothly_and_auto_fit_defaults_on() {
        let mut state = SwarmCanvasState::default();
        assert!(state.auto_fit, "auto_fit should default to true");

        state
            .live_graph
            .ingest_event(&sample_dispatch("flow-1", "local", "ModelF", None, None), None);
        state.live_graph.ingest_event(
            &SwarmEvent::Complete {
                ts_ms: 200,
                request_id: "flow-1".to_string(),
                correlation_id: None,
                node: "local".to_string(),
                model: "ModelF".to_string(),
                ok: true,
                status_code: 200,
                latency_ms: 140.0,
                ttft_ms: Some(30.0),
                decode_tps: 95.0,
                prompt_tokens: 20,
                completion_tokens: 30,
                reasoning_tokens: 0,
                error: None,
                trace_id: None,
            },
            None,
        );
        let ep_id = endpoint_key("local", "ModelF");

        // Advance 1.1s -> inside true-to-life exit fade window (0.45s..1.80s)
        for _ in 0..22 {
            state.tick(0.05, None);
        }
        assert!(state.live_graph.pods.contains_key(&ep_id));
        let mid_fade = state.live_graph.pods[&ep_id].fade_t;
        assert!(
            mid_fade > 0.25 && mid_fade < 0.75,
            "expected smooth mid-exit fade, got {mid_fade}"
        );

        // Hover pauses exit and restores full opacity
        state.hovered = HitTarget::Pod(ep_id.clone());
        for _ in 0..30 {
            state.tick(0.05, None);
        }
        assert!(state.live_graph.pods.contains_key(&ep_id));
        assert!((state.live_graph.pods[&ep_id].fade_t - 1.0).abs() < 1e-3);

        // Unhover -> finishes remaining ~0.7s and exits cleanly
        state.hovered = HitTarget::Background;
        for _ in 0..20 {
            state.tick(0.05, None);
        }
        assert!(!state.live_graph.pods.contains_key(&ep_id));

        // Secondary idle Project Core fades out smoothly over 4.0s while keeping primary Core alive
        state.live_graph.ingest_event(
            &SwarmEvent::OrchestratorPulse {
                ts_ms: 1000,
                orchestrator: "Antigravity · Local-AI-Dash".to_string(),
                goal: None,
                status: "active".to_string(),
                active_task: Some("Working".to_string()),
                detail: None,
                session_id: Some("s1".to_string()),
            },
            None,
        );
        state.live_graph.ingest_event(
            &SwarmEvent::OrchestratorPulse {
                ts_ms: 1050,
                orchestrator: "Antigravity · FuzzerLLM".to_string(),
                goal: None,
                status: "idle".to_string(),
                active_task: None,
                detail: None,
                session_id: Some("s2".to_string()),
            },
            None,
        );
        assert_eq!(state.live_graph.orchestrators.len(), 2);
        // Advance 3.3s -> FuzzerLLM Core should be fading smoothly
        for _ in 0..66 {
            state.tick(0.05, None);
        }
        let fuzz_key = SwarmGraph::normalize_orch_key("Antigravity · FuzzerLLM");
        let fuzz_fade = state
            .live_graph
            .core_fade
            .get(&fuzz_key)
            .copied()
            .unwrap_or(1.0);
        assert!(
            fuzz_fade < 0.7,
            "expected idle secondary Core to fade smoothly, got {fuzz_fade}"
        );
        // Advance another 1.0s -> FuzzerLLM Core exits cleanly, primary Core stays!
        for _ in 0..20 {
            state.tick(0.05, None);
        }
        assert_eq!(state.live_graph.orchestrators.len(), 1);
        assert!(
            state
                .live_graph
                .orchestrators
                .contains_key(&SwarmGraph::normalize_orch_key(
                    "Antigravity · Local-AI-Dash"
                ))
        );
    }

    #[test]
    fn short_agent_badge_extracts_meaningful_tail_from_delimited_names() {
        assert_eq!(short_agent_badge("local-coder:code:app.py", 14), "app.py");
        assert_eq!(
            short_agent_badge("local-coder:fix:src/cli/monitor_cmd.py", 14),
            "monitor_cmd.py"
        );
        assert_eq!(short_agent_badge("lead-coder", 14), "lead-coder");
        let long = short_agent_badge("local-coder:code:test_crash_clusterer.py", 14);
        assert!(long.starts_with("test_crash_c"), "got {long}");
    }

    #[test]
    fn tps_sparkline_samples_fleet_and_pods_and_bounds_history() {
        let mut state = SwarmCanvasState::default();
        state
            .live_graph
            .ingest_event(&sample_dispatch("sp-1", "colab", "Qwen3.8-27B", None, None), None);
        state.live_graph.ingest_event(
            &SwarmEvent::Token {
                ts_ms: 150,
                request_id: "sp-1".to_string(),
                correlation_id: None,
                node: "colab".to_string(),
                model: "Qwen3.8-27B".to_string(),
                token_kind: SwarmTokenKind::Output,
                text: "def fast(): pass".to_string(),
                decode_tps: 128.0,
            },
            None,
        );

        // Tick across >20s (50 steps of 0.5s) -> history must populate and remain capped at TPS_SPARKLINE_CAP.
        for _ in 0..50 {
            state.tick(0.5, None);
        }
        let ep_id = endpoint_key("colab", "Qwen3.8-27B");
        let pod_hist = &state.live_graph.pods[&ep_id].tps_history;
        assert!(pod_hist.len() >= 10 && pod_hist.len() <= TPS_SPARKLINE_CAP);
        assert!(pod_hist.back().copied().unwrap_or(0.0) > 100.0);
        assert!(
            state.live_graph.fleet_tps_history.len() >= 10
                && state.live_graph.fleet_tps_history.len() <= TPS_SPARKLINE_CAP
        );

        state.live_graph.clear();
        assert!(state.live_graph.fleet_tps_history.is_empty());
    }

    #[test]
    fn fleet_dock_collects_active_and_standby_nodes_with_consistent_colors() {
        let mut state = SwarmCanvasState::default();
        state.seed_demo_burst();
        let entries = collect_fleet_dock_entries(&state.live_graph, None, None);
        assert_eq!(entries.len(), 4, "demo burst has 4 distinct endpoint nodes");
        // Active streaming endpoints sort ahead of terminal/standby nodes by live TPS desc
        assert!(entries[0].active_threads > 0);
        assert!(entries[0].live_tps >= entries[1].live_tps);
        for e in &entries {
            assert!(e.primary_pod_id.is_some());
            let pod = &state.live_graph.pods[e.primary_pod_id.as_ref().unwrap()];
            assert_eq!(
                e.color.to_hex(),
                pod.color.to_hex(),
                "dock chip color for {} must match endpoint pod color",
                e.display_name
            );
        }
    }

    #[test]
    fn hover_tooltip_builds_rich_summaries_for_spark_petal_wire_and_dock() {
        let mut state = SwarmCanvasState::default();
        state.seed_demo_burst();

        // 1. Spark tooltip
        let spark_id = state.live_graph.sparks.keys().next().unwrap().clone();
        let spark_tip = build_swarm_hover_tooltip(
            &state.live_graph,
            &HitTarget::Spark(spark_id.clone()),
            None,
            None,
            None,
            AccentPreset::AppleBlue,
            SwarmMode::Live,
            false,
            true,
        )
        .expect("spark tooltip should build");
        assert!(!spark_tip.title.is_empty());
        assert!(spark_tip.detail.is_some());
        // Suppressed when already selected in Inspector
        assert!(
            build_swarm_hover_tooltip(
                &state.live_graph,
                &HitTarget::Spark(spark_id.clone()),
                Some(&SwarmSelection::Spark(spark_id)),
                None,
                None,
                AccentPreset::AppleBlue,
                SwarmMode::Live,
                false,
                true,
            )
            .is_none()
        );

        // 2. Petal tooltip
        let petal_id = state.live_graph.petals.keys().next().unwrap().clone();
        let petal_tip = build_swarm_hover_tooltip(
            &state.live_graph,
            &HitTarget::Petal(petal_id.clone()),
            None,
            None,
            None,
            AccentPreset::AppleBlue,
            SwarmMode::Live,
            false,
            true,
        )
        .expect("petal tooltip should build");
        assert!(!petal_tip.subtitle.is_empty());

        // 3. Wire tooltip
        let wire_tip = build_swarm_hover_tooltip(
            &state.live_graph,
            &HitTarget::Wire(petal_id),
            None,
            None,
            None,
            AccentPreset::AppleBlue,
            SwarmMode::Live,
            false,
            true,
        )
        .expect("wire tooltip should build");
        assert_eq!(wire_tip.tag, "ROUTE");

        // 4. Fleet Dock chip tooltip
        let dock_entries = collect_fleet_dock_entries(&state.live_graph, None, None);
        let dock_tip = build_swarm_hover_tooltip(
            &state.live_graph,
            &HitTarget::Background,
            None,
            None,
            dock_entries.first(),
            AccentPreset::AppleBlue,
            SwarmMode::Live,
            false,
            true,
        )
        .expect("dock tooltip should build");
        assert_eq!(dock_tip.tag, "LIVE NODE");
        assert_eq!(dock_tip.hint, Some("Click to focus pod"));
    }

    #[test]
    fn ring1_angle_never_flips_existing_pod_across_core_on_growth() {
        let angles: Vec<f32> = (1..=4).map(|n| ring1_angle(0, n)).collect();
        for (i, &a) in angles.iter().enumerate() {
            assert!(
                a.cos() > 0.5,
                "pod 0 at count={} should stay in right half-plane, got rad={a}",
                i + 1
            );
        }
        for w in angles.windows(2) {
            let delta = (w[1] - w[0]).abs();
            assert!(
                delta < 0.8,
                "pod 0 moved too far ({delta:.2} rad) across growth step"
            );
        }
        // Pod 1 stays on the left half-plane from count=2 -> count=3
        assert!(ring1_angle(1, 2).cos() < -0.5);
        assert!(ring1_angle(1, 3).cos() < -0.5);
    }

    #[test]
    fn orchestrator_status_and_core_pulse_reflect_real_lifecycle_events() {
        assert_eq!(
            orchestrator_status_presentation("verifying", 0, SwarmMode::Live, false),
            ("VERIFYING", SEMANTIC_TEAL, true)
        );
        assert_eq!(
            orchestrator_status_presentation("planning", 0, SwarmMode::Live, false),
            ("PLANNING", SEMANTIC_PURPLE, true)
        );
        assert_eq!(
            orchestrator_status_presentation("triage", 0, SwarmMode::Live, false),
            ("TRIAGE", SEMANTIC_AMBER, true)
        );
        assert_eq!(
            orchestrator_status_presentation("error", 0, SwarmMode::Live, false),
            ("ERROR", DOT_BAD, true)
        );
        assert_eq!(
            orchestrator_status_presentation("idle", 0, SwarmMode::Live, false),
            ("IDLE", DOT_IDLE, false)
        );
        assert_eq!(
            orchestrator_status_presentation("idle", 2, SwarmMode::Live, false),
            ("ORCHESTRATING", DOT_OK, true)
        );

        let mut state = SwarmCanvasState::default();
        assert!(state.live_graph.core_pulse.is_none());
        state.live_graph.ingest_event(
            &SwarmEvent::OrchestratorPulse {
                ts_ms: 100,
                orchestrator: "Antigravity".to_string(),
                goal: Some("Verify tests".to_string()),
                status: "verifying".to_string(),
                active_task: Some("pytest".to_string()),
                detail: None,
                session_id: None,
            },
            None,
        );
        assert!(state.live_graph.core_pulse.is_some());
        for _ in 0..20 {
            state.tick(0.05, None);
        }
        assert!(
            state.live_graph.core_pulse.is_none(),
            "core pulse shockwave should decay cleanly after 0.68s"
        );

        // Stale active orchestrator status auto-decays back to idle after 90s with 0 active runs
        for _ in 0..95 {
            state.tick(1.0, None);
        }
        assert_eq!(state.live_graph.orchestrator.status, "idle");
        assert!(state.live_graph.orchestrator.active_task.is_none());
    }

    #[test]
    fn keyboard_cycle_selection_and_copy_payload_cover_all_inspector_views() {
        let mut state = SwarmCanvasState::default();
        state.seed_demo_burst();

        // Tab cycles Core -> Pod 0 -> Pod 1 -> ... -> wraps cleanly
        let first = cycle_swarm_selection(&state.live_graph, None, false);
        assert!(matches!(first, Some(SwarmSelection::Core(_))));
        let second = cycle_swarm_selection(&state.live_graph, first.as_ref(), false);
        assert!(matches!(second, Some(SwarmSelection::Pod(_))));
        let back = cycle_swarm_selection(&state.live_graph, second.as_ref(), true);
        assert_eq!(back, first);

        // Copy helper respects Split / <think> / Output filters
        let run = state
            .live_graph
            .runs
            .values()
            .find(|r| !r.thinking_buf.is_empty() && !r.output_buf.is_empty())
            .expect("demo burst has a run with both thinking and output");
        let th = endpoint_inspector_copy_text(run, InspectorStreamFilter::Thinking).unwrap();
        let out = endpoint_inspector_copy_text(run, InspectorStreamFilter::Output).unwrap();
        let split = endpoint_inspector_copy_text(run, InspectorStreamFilter::Split).unwrap();
        assert!(split.contains("<think>") && split.contains(&th) && split.contains(&out));
    }

    #[test]
    fn extract_rolling_lines_wraps_on_word_boundaries_without_splitting_short_words() {
        let lines = extract_rolling_lines("All 32 unit tests passed in 0.03s.", 2, 24, true);
        assert_eq!(lines, vec!["All 32 unit tests passed", "in 0.03s."]);

        // Prompting head mode shows opening words cleanly instead of chopping tail fragments
        let head = extract_rolling_lines(
            "Summarize latency metrics across all endpoints and highlight any prompt anomalies.",
            2,
            26,
            false,
        );
        assert_eq!(
            head,
            vec!["Summarize latency metrics", "across all endpoints and"]
        );
    }

    #[test]
    fn replay_schedule_marks_error_ticks_and_finds_nearest_span_at_scrub() {
        let ok_span = LlmSpanSummary {
            span_id: "s-ok".to_string(),
            trace_id: "t-1".to_string(),
            started_at_ms: 1_700_000_000_000,
            ended_at_ms: 1_700_000_002_000,
            latency_ms: 2000.0,
            node: "colab".to_string(),
            model: "Qwen3.8".to_string(),
            status_ok: true,
            status_code: Some(200),
            decode_tps: Some(115.0),
            completion_tokens: 230,
            ..Default::default()
        };
        let err_span = LlmSpanSummary {
            span_id: "s-err".to_string(),
            trace_id: "t-2".to_string(),
            started_at_ms: 1_700_000_060_000,
            ended_at_ms: 1_700_000_061_000,
            latency_ms: 1000.0,
            node: "NYX".to_string(),
            model: "gemma-4".to_string(),
            status_ok: false,
            status_code: Some(502),
            ..Default::default()
        };
        let sched = ReplaySchedule::build(&[ok_span, err_span]);
        assert_eq!(sched.density_ticks.len(), 2);
        assert!(!sched.density_ticks[0].is_error, "first span should be OK tick");
        assert!(sched.density_ticks[1].is_error, "second span should be flagged error tick");

        let near_start = sched.nearest_item_at(sched.items[0].comp_start_s + 0.1).unwrap();
        assert_eq!(near_start.span.span_id, "s-ok");
        let near_err = sched.nearest_item_at(sched.items[1].comp_start_s + 0.1).unwrap();
        assert_eq!(near_err.span.span_id, "s-err");

        // Large overnight runs (>64 spans) downsample into <=96 histogram buckets preserving errors.
        let mut many = Vec::new();
        for i in 0..300i64 {
            many.push(LlmSpanSummary {
                span_id: format!("bulk-{i}"),
                trace_id: format!("tr-{i}"),
                started_at_ms: 1_700_000_000_000 + i * 5000,
                ended_at_ms: 1_700_000_000_000 + i * 5000 + 800,
                latency_ms: 800.0,
                node: "local".to_string(),
                model: "Ornith".to_string(),
                status_ok: i != 150,
                status_code: Some(if i == 150 { 502 } else { 200 }),
                ..Default::default()
            });
        }
        let big = ReplaySchedule::build(&many);
        assert!(big.density_ticks.len() <= 96 && big.density_ticks.len() >= 10);
        assert!(big.density_ticks.iter().any(|t| t.is_error));
        assert_eq!(big.error_count(), 1);
        let first_err = big.next_error_after(0.0).expect("should find error at idx 150");
        assert_eq!(first_err.span.span_id, "bulk-150");
        let wrapped = big
            .next_error_after(first_err.comp_end_s + 1.0)
            .expect("should wrap back to first error");
        assert_eq!(wrapped.span.span_id, "bulk-150");
    }

    #[test]
    fn core_title_splits_compound_orchestrator_names_and_builds_core_tooltip_and_wire_link() {
        assert_eq!(
            format_core_orchestrator_title("Antigravity · fleet"),
            ("Antigravity".to_string(), Some("fleet".to_string()))
        );
        assert_eq!(
            format_core_orchestrator_title("Antigravity"),
            ("Antigravity".to_string(), None)
        );
        assert_eq!(
            format_core_orchestrator_title("   "),
            ("Orchestrator".to_string(), None)
        );

        let mut state = SwarmCanvasState::default();
        state.live_graph.orchestrator.name = "Antigravity · fleet".to_string();
        let fleet_key = SwarmGraph::normalize_orch_key("Antigravity · fleet");
        let tip = build_swarm_hover_tooltip(
            &state.live_graph,
            &HitTarget::Core(fleet_key),
            None,
            None,
            None,
            AccentPreset::default(),
            SwarmMode::Live,
            false,
            true,
        )
        .expect("hovering unselected Core should build a tooltip");
        assert_eq!(tip.tag, "IDLE");
        assert_eq!(tip.title, "Antigravity · fleet");
        assert_eq!(
            tip.hint,
            Some("Click for fleet stats & 6H replay · Drag to move")
        );

        // Hovering a Fleet Dock chip cross-highlights the connecting Core -> Pod wire too
        state.seed_demo_burst();
        let wires = state.live_graph.build_wire_geometries(
            SwarmCamera::default(),
            vec2(640.0, 400.0),
            &None,
            &HitTarget::Background,
            Some("gpu-rig"),
            None,
        );
        let rig_wire = wires
            .iter()
            .find(|w| !w.is_ring2 && w.request_id.contains("gpu-rig"))
            .expect("demo burst has gpu-rig Ring-1 wire");
        assert!(rig_wire.is_hovered, "dock hover should illuminate connecting wire");
        let local_wire = wires
            .iter()
            .find(|w| !w.is_ring2 && w.request_id.contains("local"))
            .expect("demo burst has local Ring-1 wire");
        assert!(!local_wire.is_hovered, "unrelated wires should stay unhovered");

        // Multi-core topology: 2 simultaneous project Cores + Shared Pod dual wires + anchored Core sparks!
        state.seed_multicore_demo();
        let cores = state.live_graph.active_cores();
        assert_eq!(cores.len(), 2, "must create 2 independent Project Cores");
        assert!((cores[0].1.x - cores[1].1.x).abs() >= 400.0);
        assert!(
            !state.live_graph.petals.is_empty(),
            "chained Kimi -> Gemini child petal must exist"
        );
    }

    #[test]
    fn multicore_draggable_cores_shared_pod_dual_wires_and_anchored_flint_sparks() {
        let mut state = SwarmCanvasState::default();
        state.seed_multicore_demo();
        let cores = state.live_graph.active_cores();
        assert_eq!(cores.len(), 2);

        let (k0, p0, st0) = &cores[0];
        let (k1, p1, st1) = &cores[1];
        assert_ne!(k0, k1);

        // Distinct project rim hues for same-harness sibling projects
        let c0 = state.live_graph.core_rim_color(k0, &cores);
        let c1 = state.live_graph.core_rim_color(k1, &cores);
        assert_ne!(
            c0.to_hex(),
            c1.to_hex(),
            "same-harness sibling projects must get distinct rim colors"
        );

        // Local-AI-Dash merged 2 concurrent chats into 1 Core
        let dash_core = [st0, st1]
            .into_iter()
            .find(|s| s.name.contains("Local-AI-Dash"))
            .expect("Local-AI-Dash core present");
        assert_eq!(dash_core.active_sessions.len(), 2);

        // Clicking Core 0 vs Core 1 hit-tests distinct Core keys!
        let vp = vec2(640.0, 400.0);
        let wires = state.live_graph.build_wire_geometries(
            state.camera,
            vp,
            &state.selection,
            &state.hovered,
            None,
            None,
        );
        let s0 = state.camera.world_to_screen(*p0, vp);
        let s1 = state.camera.world_to_screen(*p1, vp);
        assert_eq!(
            state.live_graph.hit_test(state.camera, s0, vp, &wires),
            HitTarget::Core(k0.clone())
        );
        assert_eq!(
            state.live_graph.hit_test(state.camera, s1, vp, &wires),
            HitTarget::Core(k1.clone())
        );

        // Shared GPU pod (`local::Qwen3-Coder-32B`) must have 2 distinct Ring-1 wires from both Cores!
        let local_ep = endpoint_key("local", "Qwen3-Coder-32B");
        let shared_pod = state.live_graph.pods.get(&local_ep).expect("shared local pod");
        let owners = state.live_graph.pod_owning_cores(shared_pod, &cores);
        assert_eq!(owners.len(), 2, "shared pod must be owned by both project Cores");
        let r1_wires_to_shared: Vec<&ComputedWireGeom> = wires
            .iter()
            .filter(|w| {
                !w.is_ring2
                    && state
                        .live_graph
                        .runs
                        .get(&w.request_id)
                        .is_some_and(|r| r.endpoint_id == local_ep)
            })
            .collect();
        assert_eq!(
            r1_wires_to_shared.len(),
            2,
            "shared pod must emit dual wires (one from each Project Core)"
        );

        // Core command sparks MUST anchor directly to their exact owning Core (NOT Vec2::ZERO!)
        for sp in state.live_graph.sparks.values() {
            if let SparkAnchor::Core(ref ck) = sp.anchor {
                let owner_pos = state.live_graph.core_pos_for_key(ck);
                assert!(
                    (sp.pos - owner_pos).length() < 260.0,
                    "Core spark '{}' for '{}' detached from owner Core at {:?} (spark at {:?})",
                    sp.label,
                    ck,
                    owner_pos,
                    sp.pos
                );
            }
        }
        assert!(
            state.live_graph.flint_particles.len() >= 16,
            "flint-and-steel burst must emit ballistic ember particles"
        );

        // Dragging a Core shifts its position and Auto-Arrange cleanly resets it
        let before_pos = state.live_graph.core_pos_for_key(k0);
        *state
            .live_graph
            .core_user_offsets
            .entry(k0.clone())
            .or_insert(Vec2::ZERO) += vec2(85.0, -40.0);
        let dragged_pos = state.live_graph.core_pos_for_key(k0);
        assert!((dragged_pos - (before_pos + vec2(85.0, -40.0))).length() < 0.01);
        state.auto_arrange();
        let reset_pos = state.live_graph.core_pos_for_key(k0);
        assert!((reset_pos - before_pos).length() < 0.01);

        // Focus Core filter dims non-focused wires cleanly
        let focused_wires = state.live_graph.build_wire_geometries(
            state.camera,
            vp,
            &state.selection,
            &state.hovered,
            None,
            Some(k0.as_str()),
        );
        assert!(focused_wires.iter().any(|w| w.owner_core_key == *k0 && w.alpha > 0.8));
        assert!(focused_wires.iter().any(|w| w.owner_core_key == *k1 && w.alpha < 0.3));
    }

    #[test]
    fn replay_preserves_true_wall_clock_concurrency_without_fake_petal_explosion() {
        // 120 sequential back-to-back ChatCompletions over 60 minutes (0.5s gap < 2.5s merge
        // threshold!) plus ONE genuine 3-way parallel burst at the end.
        let base = 1_700_000_000_000_i64;
        let mut spans = Vec::new();
        let mut cursor = base;
        for i in 0..120i64 {
            let dur = 29_500_i64; // 29.5s each, 0.5s gap -> 60 minutes in 1 continuous burst
            spans.push(LlmSpanSummary {
                span_id: format!("seq-{i}"),
                trace_id: format!("tr-{i}"),
                started_at_ms: cursor,
                ended_at_ms: cursor + dur,
                latency_ms: dur as f64,
                node: "local".to_string(),
                model: "Ornith-1.5-35B-A3B".to_string(),
                status_ok: true,
                status_code: Some(200),
                decode_tps: Some(95.0),
                completion_tokens: 400,
                ..Default::default()
            });
            cursor += dur + 500;
        }
        let seq_end_wall = cursor;

        // Genuine 3-way parallel burst on the same endpoint (1 Pod + 2 Petals)
        for p in 0..3i64 {
            spans.push(LlmSpanSummary {
                span_id: format!("par-{p}"),
                trace_id: format!("tr-par-{p}"),
                started_at_ms: seq_end_wall + 5_000 + p * 400,
                ended_at_ms: seq_end_wall + 25_000 + p * 400,
                latency_ms: 20_000.0,
                node: "local".to_string(),
                model: "Ornith-1.5-35B-A3B".to_string(),
                status_ok: true,
                status_code: Some(200),
                decode_tps: Some(42.0),
                completion_tokens: 300,
                ..Default::default()
            });
        }

        let mut state = SwarmCanvasState {
            mode: SwarmMode::Replay,
            ..Default::default()
        };
        state.replay.speed_idx = 3; // 120× fastest speed
        state.replay.playing = true;
        state.replay.schedule = ReplaySchedule::build(&spans);
        let par_start_s = state.replay.schedule.items[120].comp_start_s;

        // Every sequential span must strictly end BEFORE the next sequential span starts
        for i in 0..119 {
            assert!(
                state.replay.schedule.items[i].comp_end_s
                    < state.replay.schedule.items[i + 1].comp_start_s,
                "sequential spans {i} and {} must not overlap in compressed time",
                i + 1
            );
        }

        // Step across the entire 60-minute sequential run at 120× speed: ZERO fake petals!
        state.seek_replay(0.0, None);
        let mut max_petals_during_seq = 0usize;
        while state.replay.playhead_s < par_start_s - 0.1 && state.replay.playing {
            state.tick(0.05, None);
            if state.replay.playhead_s < par_start_s {
                max_petals_during_seq = max_petals_during_seq.max(state.replay_graph.petals.len());
            }
        }
        assert_eq!(
            max_petals_during_seq, 0,
            "120 back-to-back sequential ChatCompletions must produce 0 fake petals"
        );

        // Scrubbing into the middle of the sequential run must also show 1 Pod and 0 Petals
        state.seek_replay(par_start_s * 0.5, None);
        assert_eq!(state.replay_graph.pods.len(), 1);
        assert_eq!(state.replay_graph.petals.len(), 0);

        // Scrubbing into the genuine 3-way parallel burst MUST show 1 Pod + 2 Petals!
        state.seek_replay(par_start_s + 5.0, None);
        assert_eq!(state.replay_graph.pods.len(), 1);
        assert_eq!(
            state.replay_graph.petals.len(),
            2,
            "genuine 3-way parallel requests must show 1 Pod + 2 Ring-2 Petals"
        );
    }

    #[test]
    fn vendor_outlines_separate_kimi_claude_and_local_and_subagent_sparks_anchor_cleanly() {
        let mut graph = SwarmGraph::default();
        let kimi_col = graph.assign_endpoint_color("kimi", "k3.1-pro", EndpointBrand::Kimi);
        let claude_col =
            graph.assign_endpoint_color("anthropic", "claude-sonnet-4", EndpointBrand::Anthropic);
        let local_col =
            graph.assign_endpoint_color("local", "Qwen3-Coder-32B", EndpointBrand::LocalGpu);
        let nyx_col =
            graph.assign_endpoint_color("NYX", "Ornith-1.5-35B-A3B", EndpointBrand::LocalGpu);

        assert_ne!(kimi_col.to_hex(), local_col.to_hex());
        assert_ne!(kimi_col.to_hex(), nyx_col.to_hex());
        assert_ne!(claude_col.to_hex(), local_col.to_hex());
        assert_ne!(claude_col.to_hex(), kimi_col.to_hex());
        assert_eq!(kimi_col.to_hex(), 0x2563EB);
        assert_eq!(claude_col.to_hex(), 0xEA723D);

        // Dispatch a Kimi subagent run, stream a native tool call split across chunks,
        // and verify chunk 1 sparks `⌕ read_file` on Kimi's Pod while JSON argument chunks
        // refresh detail without spawning garbage sparks!
        let t0 = 5_000_000_i64;
        graph.ingest_event(
            &SwarmEvent::Dispatch {
                ts_ms: t0,
                request_id: "kimi/k3.1-pro#1".to_string(),
                correlation_id: None,
                parent_request_id: None,
                orchestrator: "Antigravity · FuzzerLLM".to_string(),
                agent_name: Some("coder".to_string()),
                node: "kimi".to_string(),
                backend: BackendKind::Remote,
                model: "k3.1-pro".to_string(),
                asked_model: "kimi/k3.1-pro".to_string(),
                task_type: Some("fix".to_string()),
                route_reason: None,
                attempt: Some(1),
                prompt_preview: "Fix OverviewView.tsx".to_string(),
                system_preview: None,
                stream: true,
                trace_id: None,
                span_id: None,
            },
            None,
        );
        graph.ingest_event(
            &SwarmEvent::Token {
                ts_ms: t0 + 100,
                request_id: "kimi/k3.1-pro#1".to_string(),
                correlation_id: None,
                node: "kimi".to_string(),
                model: "k3.1-pro".to_string(),
                token_kind: SwarmTokenKind::ToolCall,
                text: "read_file(".to_string(),
                decode_tps: 42.0,
            },
            None,
        );
        graph.ingest_event(
            &SwarmEvent::Token {
                ts_ms: t0 + 150,
                request_id: "kimi/k3.1-pro#1".to_string(),
                correlation_id: None,
                node: "kimi".to_string(),
                model: "k3.1-pro".to_string(),
                token_kind: SwarmTokenKind::ToolCall,
                text: "{\"path\":\"arena/web/src/OverviewView.tsx\"}".to_string(),
                decode_tps: 45.0,
            },
            None,
        );
        let pod_sparks: Vec<&ToolSpark> = graph
            .sparks
            .values()
            .filter(|s| matches!(s.anchor, SparkAnchor::Pod(_)))
            .collect();
        assert_eq!(
            pod_sparks.len(),
            1,
            "JSON continuation chunks must NOT spawn extra garbage sparks: {:?}",
            pod_sparks.iter().map(|s| &s.label).collect::<Vec<_>>()
        );
        assert_eq!(pod_sparks[0].label, "⌕ read_file");
        assert!(pod_sparks[0].detail.contains("OverviewView.tsx"));

        // Subagent verify command pulse (`verify:kimi:k3.1-pro` running `esbuild`) must also
        // anchor a `⌘ esbuild` spark straight onto Kimi's Pod!
        graph.ingest_event(
            &SwarmEvent::OrchestratorPulse {
                ts_ms: t0 + 300,
                orchestrator: "Antigravity · FuzzerLLM".to_string(),
                goal: Some("Fix OverviewView.tsx".to_string()),
                status: "verifying".to_string(),
                active_task: Some("verify:kimi:k3.1-pro".to_string()),
                detail: Some(
                    "verifying · OverviewView.tsx via `esbuild arena/web/src/OverviewView.tsx` on kimi/k3.1-pro"
                        .to_string(),
                ),
                session_id: None,
            },
            None,
        );
        assert!(
            graph.sparks.values().any(|s| {
                matches!(s.anchor, SparkAnchor::Pod(_)) && s.label == "⌘ esbuild"
            }),
            "expected `⌘ esbuild` spark anchored to Kimi's Pod, got: {:?}",
            graph
                .sparks
                .values()
                .map(|s| (&s.anchor, &s.label))
                .collect::<Vec<_>>()
        );

        // Bare `"Antigravity"` Core arriving BEFORE OR AFTER workspace-qualified Cores
        // (`Local-AI-Dash`, `FuzzerLLM`) must NEVER spawn a 3rd bare `"Antigravity"` Core!
        let mut g2 = SwarmGraph::default();
        g2.ingest_event(
            &SwarmEvent::Dispatch {
                ts_ms: t0,
                request_id: "local/Ornith#1".to_string(),
                correlation_id: None,
                parent_request_id: None,
                orchestrator: "Antigravity".to_string(),
                agent_name: None,
                node: "local".to_string(),
                backend: BackendKind::Unsloth,
                model: "Ornith-1.5-35B-A3B".to_string(),
                asked_model: "Ornith-1.5-35B-A3B".to_string(),
                task_type: None,
                route_reason: None,
                attempt: None,
                prompt_preview: "fix".to_string(),
                system_preview: None,
                stream: true,
                trace_id: None,
                span_id: None,
            },
            None,
        );
        g2.ingest_event(
            &SwarmEvent::OrchestratorPulse {
                ts_ms: t0 + 50,
                orchestrator: "Antigravity · FuzzerLLM".to_string(),
                goal: Some("Fuzz".to_string()),
                status: "active".to_string(),
                active_task: None,
                detail: None,
                session_id: Some("s1".to_string()),
            },
            None,
        );
        g2.ingest_event(
            &SwarmEvent::OrchestratorPulse {
                ts_ms: t0 + 60,
                orchestrator: "Antigravity · Local-AI-Dash".to_string(),
                goal: Some("Dash".to_string()),
                status: "active".to_string(),
                active_task: None,
                detail: None,
                session_id: Some("s2".to_string()),
            },
            None,
        );
        // Another bare `"Antigravity"` dispatch arriving AFTER workspace Cores exist:
        g2.ingest_event(
            &SwarmEvent::Dispatch {
                ts_ms: t0 + 100,
                request_id: "nous/qwen#2".to_string(),
                correlation_id: None,
                parent_request_id: None,
                orchestrator: "Antigravity".to_string(),
                agent_name: None,
                node: "nous".to_string(),
                backend: BackendKind::Remote,
                model: "qwen".to_string(),
                asked_model: "nous/qwen".to_string(),
                task_type: None,
                route_reason: None,
                attempt: None,
                prompt_preview: "code".to_string(),
                system_preview: None,
                stream: true,
                trace_id: None,
                span_id: None,
            },
            None,
        );
        let cores = g2.active_cores();
        assert_eq!(
            cores.len(),
            2,
            "bare Antigravity must NEVER coexist as a 3rd Core: {:?}",
            cores.iter().map(|(_, _, o)| &o.name).collect::<Vec<_>>()
        );
        assert!(cores.iter().all(|(_, _, o)| o.workspace.is_some()));
    }
}
