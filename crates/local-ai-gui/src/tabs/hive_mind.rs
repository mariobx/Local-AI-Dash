#![forbid(unsafe_code)]

use std::collections::{BTreeMap, HashMap, HashSet};
use std::f32::consts::{FRAC_PI_2, PI, TAU};
use std::time::{Duration, Instant};

use local_ai_core::{
    BackendKind, DashboardSnapshot, HiveEvent, HiveOrchestratorState, HivePhase, HiveRunSummary,
    HiveTokenKind, truncate_utf8,
};
use rust_glass::Painter;
use rust_glass::context::Cursor;
use rust_glass::geometry::lerp;
use rust_glass::input::Key;
use rust_glass::prelude::*;

use crate::client::LiveDataState;
use crate::theme::{
    AccentPreset, BG_ACTIVE, BG_BLACK, BG_CODE, BG_ELEVATED, BG_SURFACE, BORDER, BORDER_STRONG,
    BORDER_SUBTLE, DOT_BAD, DOT_IDLE, DOT_OK, DOT_WARN, SEMANTIC_AMBER, SEMANTIC_BLUE,
    SEMANTIC_PURPLE, SEMANTIC_TEAL, TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY, backend_badge_color,
    backend_short_label, draw_rfc_pill, format_tps, truncate_chars,
};

// ---------------------------------------------------------------------------
// Geometry, Physics & OLED Palette Constants
// ---------------------------------------------------------------------------

const CORE_SIZE: Vec2 = vec2(176.0, 176.0);
const POD_SIZE: Vec2 = vec2(216.0, 128.0);
const PETAL_SIZE: Vec2 = vec2(172.0, 94.0);

const RING1_BASE_RADIUS: f32 = 306.0;
const RING2_OFFSET_RADIUS: f32 = 200.0;

const MIN_NODE_PAD: f32 = 28.0;
const MIN_CORE_CLEARANCE: f32 = 34.0;

const MIN_ZOOM: f32 = 0.38;
const MAX_ZOOM: f32 = 2.20;
const DRAG_THRESHOLD_PT: f32 = 5.0;
const WIRE_HIT_THRESHOLD_PT: f32 = 13.0;
const BEZIER_SEGMENTS: usize = 26;

const FADE_OUT_SECS: f32 = 3.0;
const COOLDOWN_SECS: [Option<f32>; 4] = [Some(10.0), Some(20.0), Some(60.0), None];
const COOLDOWN_LABELS: [&str; 4] = ["10s", "20s", "60s", "Keep"];

const MAX_STREAM_BUF_BYTES: usize = 16_384;
const MAX_RETAINED_RUNS: usize = 64;

const HIVE_OUTPUT_INK: Color = Color::hex(0xE8E8ED);
const HIVE_THINK_INK: Color = Color::hex(0xC4B5FD);
const HIVE_TOOL_INK: Color = Color::hex(0x7DD3FC);
const HIVE_DOT_GRID: Color = Color::white(0.042);

// ---------------------------------------------------------------------------
// Public API Types
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HiveAction {
    None,
    /// User clicked "Reader" mode toggle or "Open Full Reader" inside an endpoint/subagent inspector.
    SwitchToReader { pinned_stream: Option<String> },
    /// User clicked "View in Traces" inside a wire/endpoint inspector.
    JumpToTrace { trace_id: String },
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum HiveSelection {
    Core,
    Pod(String),
    Petal(String),
    Wire(String),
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
enum HitTarget {
    Background,
    Core,
    Pod(String),
    Petal(String),
    Wire(String),
}

// ---------------------------------------------------------------------------
// Internal Topology & Animation State
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct HiveRun {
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
    phase: HivePhase,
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

impl HiveRun {
    fn effective_completion_tokens(&self) -> u64 {
        if self.completion_tokens > 0 {
            self.completion_tokens
        } else {
            self.streamed_chunks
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
}

#[derive(Debug, Clone)]
struct EndpointPod {
    id: String,
    node: String,
    model: String,
    backend: BackendKind,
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

#[derive(Debug, Clone, Copy)]
struct WireParticle {
    /// 0.0 = parent/core anchor, 1.0 = pod/petal anchor.
    t: f32,
    speed: f32,
    /// +1.0 moves outward (Core -> Pod), -1.0 moves inward (Pod -> Core).
    dir: f32,
    size: f32,
    phase_offset: f32,
}

#[derive(Debug, Clone, Default)]
struct WireAnimState {
    particles: Vec<WireParticle>,
    spawn_accum: f32,
    flash_t: f32,
    flash_is_error: bool,
    shimmer_phase: f32,
}

#[derive(Debug, Clone, Copy)]
struct HiveCamera {
    pan: Vec2,
    target_pan: Vec2,
    pan_vel: Vec2,
    zoom: f32,
    target_zoom: f32,
    inspector_open_t: f32,
}

impl Default for HiveCamera {
    fn default() -> Self {
        Self {
            pan: Vec2::ZERO,
            target_pan: Vec2::ZERO,
            pan_vel: Vec2::ZERO,
            zoom: 0.92,
            target_zoom: 0.92,
            inspector_open_t: 0.0,
        }
    }
}

impl HiveCamera {
    fn world_to_screen(&self, world: Vec2, viewport_center: Vec2) -> Vec2 {
        viewport_center + (world - self.pan) * self.zoom
    }

    fn screen_to_world(&self, screen: Vec2, viewport_center: Vec2) -> Vec2 {
        self.pan + (screen - viewport_center) / self.zoom.max(0.01)
    }

    fn world_rect_to_screen(&self, center_world: Vec2, size_world: Vec2, viewport_center: Vec2) -> Rect {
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
    pod1_req: String,
    petal1a_req: String,
    petal1b_req: String,
    pod2_req: String,
    petal2a_req: String,
    pod3_req: String,
}

#[derive(Debug, Clone)]
struct ComputedWireGeom {
    request_id: String,
    is_ring2: bool,
    p0_screen: Vec2,
    p1_screen: Vec2,
    p2_screen: Vec2,
    p3_screen: Vec2,
    pill_rect: Rect,
    pill_label: String,
    alpha: f32,
    phase: HivePhase,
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
// Main State Struct
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct HiveMindState {
    orchestrator: HiveOrchestratorState,
    runs: HashMap<String, HiveRun>,
    corr_to_req: HashMap<String, String>,
    req_alias: HashMap<String, String>,
    pods: BTreeMap<String, EndpointPod>,
    petals: BTreeMap<String, SubagentPetal>,
    wire_anims: HashMap<String, WireAnimState>,
    next_order_idx: u64,

    last_seen_seq: u64,
    last_hydration_gen: u64,

    camera: HiveCamera,
    selection: Option<HiveSelection>,
    last_drawn_selection: Option<HiveSelection>,
    hovered: HitTarget,
    drag: Option<DragSession>,
    inspector_stream_filter: InspectorStreamFilter,

    cooldown_idx: usize,
    auto_focus: bool,
    pending_fit_all: bool,

    anim_time: f32,
    last_frame: Option<Instant>,
    last_viewport_size: Vec2,
    demo_sim: DemoSimState,
}

impl Default for HiveMindState {
    fn default() -> Self {
        Self {
            orchestrator: HiveOrchestratorState::default(),
            runs: HashMap::new(),
            corr_to_req: HashMap::new(),
            req_alias: HashMap::new(),
            pods: BTreeMap::new(),
            petals: BTreeMap::new(),
            wire_anims: HashMap::new(),
            next_order_idx: 1,
            last_seen_seq: 0,
            last_hydration_gen: 0,
            camera: HiveCamera::default(),
            selection: None,
            last_drawn_selection: None,
            hovered: HitTarget::Background,
            drag: None,
            inspector_stream_filter: InspectorStreamFilter::Split,
            cooldown_idx: 1, // 20s default
            auto_focus: false,
            pending_fit_all: false,
            anim_time: 0.0,
            last_frame: None,
            last_viewport_size: vec2(1280.0, 800.0),
            demo_sim: DemoSimState::default(),
        }
    }
}

impl HiveMindState {
    /// Triggers a realistic multi-node + branching subagent animated simulation with
    /// synthetic prompt, thinking, tool-call, and output tokens over ~10 seconds (zero LLM cost).
    /// Also called by `DashApp::with_demo_data` for headless GPU visual inspection.
    pub fn seed_demo_burst(&mut self) {
        self.clear_topology();
        self.demo_sim.burst_id += 1;
        let bid = self.demo_sim.burst_id;
        let base_ts = chrono::Utc::now().timestamp_millis();

        let pod1_req = format!("demo-{bid}-r1-local");
        let petal1a_req = format!("demo-{bid}-r2-sub-verify");
        let petal1b_req = format!("demo-{bid}-r2-sub-lint");
        let pod2_req = format!("demo-{bid}-r1-nyx");
        let petal2a_req = format!("demo-{bid}-r2-sub-audit");
        let pod3_req = format!("demo-{bid}-r1-colab");
        let pod4_req = format!("demo-{bid}-r1-done");

        self.ingest_event(&HiveEvent::OrchestratorPulse {
            ts_ms: base_ts,
            orchestrator: "Antigravity".to_string(),
            goal: Some("Orchestrate multi-node code synthesis, GPU shader audit & test verification".to_string()),
            status: "active".to_string(),
            active_task: Some("Parallel fleet dispatch across 4 endpoints + 3 subagents".to_string()),
            detail: Some("Live Hive Mind synthetic telemetry pulse".to_string()),
            session_id: Some(format!("hive-sim-{bid:03}")),
        });

        // Ring 1 Pod 1 (local) — Streaming fast code output
        self.ingest_event(&HiveEvent::Dispatch {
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
        });
        self.ingest_event(&HiveEvent::Token {
            ts_ms: base_ts + 90,
            request_id: pod1_req.clone(),
            correlation_id: None,
            node: "local".to_string(),
            model: "Coder-32B-Instruct".to_string(),
            token_kind: HiveTokenKind::Thinking,
            text: "Checking pairwise half-extents + 28pt padding.\nSeparating along minimum penetration axis keeps layout stable while dragging.".to_string(),
            decode_tps: 118.4,
        });
        self.ingest_event(&HiveEvent::Token {
            ts_ms: base_ts + 210,
            request_id: pod1_req.clone(),
            correlation_id: None,
            node: "local".to_string(),
            model: "Coder-32B-Instruct".to_string(),
            token_kind: HiveTokenKind::Output,
            text: "pub fn solve_repulsion(nodes: &mut [NodeBox], pad: f32) {\n    for _ in 0..24 {\n        let mut moved = false;\n        for i in 0..nodes.len() { /* push along min overlap */ }\n    }\n}".to_string(),
            decode_tps: 126.8,
        });

        // Ring 2 Petal 1A — Explicit child subagent via parent_request_id
        self.ingest_event(&HiveEvent::Dispatch {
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
            prompt_preview: "Generate boundary unit tests verifying zero AABB overlaps across 8 simultaneous nodes.".to_string(),
            system_preview: None,
            stream: true,
            trace_id: Some(format!("demo-trace-{bid}-1a")),
            span_id: Some("span-local-1a".to_string()),
        });
        self.ingest_event(&HiveEvent::Token {
            ts_ms: base_ts + 240,
            request_id: petal1a_req.clone(),
            correlation_id: None,
            node: "local".to_string(),
            model: "Coder-32B-Instruct".to_string(),
            token_kind: HiveTokenKind::Thinking,
            text: "Testing worst-case cluster: 6 Ring-1 pods + 3 Ring-2 petals starting coincident.\nVerifying core clearance >= 32pt and pair pad >= 28pt.".to_string(),
            decode_tps: 74.2,
        });

        // Ring 2 Petal 1B — Concurrent worker hitting the SAME endpoint (no parent_request_id)
        self.ingest_event(&HiveEvent::Dispatch {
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
        });
        self.ingest_event(&HiveEvent::Token {
            ts_ms: base_ts + 270,
            request_id: petal1b_req.clone(),
            correlation_id: None,
            node: "local".to_string(),
            model: "Coder-32B-Instruct".to_string(),
            token_kind: HiveTokenKind::Output,
            text: "Checked char_indices truncation guards.\nZero unsafe blocks detected; all clips bounded.".to_string(),
            decode_tps: 96.5,
        });

        // Ring 1 Pod 2 (NYX) — Deep Thinking reasoning trace
        self.ingest_event(&HiveEvent::Dispatch {
            ts_ms: base_ts + 40,
            request_id: pod2_req.clone(),
            correlation_id: Some(format!("corr-{pod2_req}")),
            parent_request_id: None,
            orchestrator: "Antigravity".to_string(),
            agent_name: Some("architect".to_string()),
            node: "NYX".to_string(),
            backend: BackendKind::Strata,
            model: "Reasoner-70B-MoE".to_string(),
            asked_model: "NYX/Reasoner-70B-MoE".to_string(),
            task_type: Some("plan".to_string()),
            route_reason: Some("Highest reasoning pass@1 on remote GPU cluster".to_string()),
            attempt: Some(1),
            prompt_preview: "Design refracting Liquid Glass paint order so glowing Bezier packets visibly bend behind frosted node rims.".to_string(),
            system_preview: Some("Evaluate shader compositing order, backdrop refraction depth, and OLED contrast.".to_string()),
            stream: true,
            trace_id: Some(format!("demo-trace-{bid}-2")),
            span_id: Some("span-nyx-1".to_string()),
        });
        self.ingest_event(&HiveEvent::Token {
            ts_ms: base_ts + 180,
            request_id: pod2_req.clone(),
            correlation_id: None,
            node: "NYX".to_string(),
            model: "Reasoner-70B-MoE".to_string(),
            token_kind: HiveTokenKind::Thinking,
            text: "1. Paint OLED dot-grid + radial ambient halo first.\n2. Paint Bezier wires + glowing particle comets on same layer.\n3. Submit Glass::new().glow(entry_port, intensity) over conduits so rim caustics refract light.".to_string(),
            decode_tps: 58.6,
        });

        // Ring 2 Petal 2A — Child tool-calling subagent under NYX
        self.ingest_event(&HiveEvent::Dispatch {
            ts_ms: base_ts + 190,
            request_id: petal2a_req.clone(),
            correlation_id: Some(format!("corr-{petal2a_req}")),
            parent_request_id: Some(pod2_req.clone()),
            orchestrator: "Antigravity".to_string(),
            agent_name: Some("shader-audit".to_string()),
            node: "NYX".to_string(),
            backend: BackendKind::Strata,
            model: "Reasoner-70B-MoE".to_string(),
            asked_model: "NYX/Reasoner-70B-MoE".to_string(),
            task_type: Some("audit".to_string()),
            route_reason: Some("Delegated WGSL refraction verification".to_string()),
            attempt: Some(1),
            prompt_preview: "Verify GlassInst glow_pos and rim_width scaling at 2x HiDPI.".to_string(),
            system_preview: None,
            stream: true,
            trace_id: Some(format!("demo-trace-{bid}-2a")),
            span_id: Some("span-nyx-2a".to_string()),
        });
        self.ingest_event(&HiveEvent::Token {
            ts_ms: base_ts + 290,
            request_id: petal2a_req.clone(),
            correlation_id: None,
            node: "NYX".to_string(),
            model: "Reasoner-70B-MoE".to_string(),
            token_kind: HiveTokenKind::ToolCall,
            text: "inspect_shader(pass=\"glass_refract\", hidpi=2.0)\n=> rim_width OK, glow_radius clamped [22..70]pt".to_string(),
            decode_tps: 44.1,
        });

        // Ring 1 Pod 3 (colab) — Prompting (bright cyan bursts rocketing outward!)
        self.ingest_event(&HiveEvent::Dispatch {
            ts_ms: base_ts + 80,
            request_id: pod3_req.clone(),
            correlation_id: Some(format!("corr-{pod3_req}")),
            parent_request_id: None,
            orchestrator: "Antigravity".to_string(),
            agent_name: Some("doc-synth".to_string()),
            node: "colab".to_string(),
            backend: BackendKind::Remote,
            model: "Draft-14B-Turbo".to_string(),
            asked_model: "colab/Draft-14B-Turbo".to_string(),
            task_type: Some("fix".to_string()),
            route_reason: Some("Ephemeral tunnel online with 18ms RTT".to_string()),
            attempt: Some(1),
            prompt_preview: "Summarize live endpoint latency percentiles and highlight any prompt token anomalies across the fleet.".to_string(),
            system_preview: Some("Output concise engineering bullet points.".to_string()),
            stream: true,
            trace_id: Some(format!("demo-trace-{bid}-3")),
            span_id: Some("span-colab-1".to_string()),
        });

        // Ring 1 Pod 4 (edge) — Recently Completed (emerald calm completion shimmer)
        self.ingest_event(&HiveEvent::Dispatch {
            ts_ms: base_ts - 640,
            request_id: pod4_req.clone(),
            correlation_id: Some(format!("corr-{pod4_req}")),
            parent_request_id: None,
            orchestrator: "Antigravity".to_string(),
            agent_name: Some("router-eval".to_string()),
            node: "edge".to_string(),
            backend: BackendKind::LlamaServer,
            model: "Fast-Router-9B".to_string(),
            asked_model: "edge/Fast-Router-9B".to_string(),
            task_type: Some("route".to_string()),
            route_reason: Some("Fastest prefill for intent classification".to_string()),
            attempt: Some(1),
            prompt_preview: "Classify incoming agent task batch and assign optimal VRAM residency weights.".to_string(),
            system_preview: None,
            stream: true,
            trace_id: Some(format!("demo-trace-{bid}-4")),
            span_id: Some("span-edge-1".to_string()),
        });
        self.ingest_event(&HiveEvent::Token {
            ts_ms: base_ts - 480,
            request_id: pod4_req.clone(),
            correlation_id: None,
            node: "edge".to_string(),
            model: "Fast-Router-9B".to_string(),
            token_kind: HiveTokenKind::Output,
            text: "{\"route\":\"multi_node\",\"parallel\":3,\"confidence\":0.98}\nAll endpoints balanced with zero VRAM contention.".to_string(),
            decode_tps: 184.2,
        });
        self.ingest_event(&HiveEvent::Complete {
            ts_ms: base_ts - 110,
            request_id: pod4_req.clone(),
            correlation_id: None,
            node: "edge".to_string(),
            model: "Fast-Router-9B".to_string(),
            ok: true,
            status_code: 200,
            latency_ms: 530.0,
            ttft_ms: Some(46.0),
            decode_tps: 184.2,
            prompt_tokens: 312,
            completion_tokens: 94,
            reasoning_tokens: 0,
            error: None,
            trace_id: Some(format!("demo-trace-{bid}-4")),
        });

        // Snap initial demo pods/petals to full visibility & pre-solved positions so frame 1
        // (including headless GPU screenshots) is immediately crisp, centered, and non-overlapping.
        for pod in self.pods.values_mut() {
            pod.spawn_t = 1.0;
            pod.fade_t = 1.0;
            pod.flash_t = 0.85;
        }
        for petal in self.petals.values_mut() {
            petal.spawn_t = 1.0;
            petal.fade_t = 1.0;
            petal.flash_t = 0.85;
        }
        self.solve_layout_immediate();
        self.seed_initial_particles_for_all_wires();
        self.pending_fit_all = true;

        self.demo_sim = DemoSimState {
            active: true,
            elapsed: 0.0,
            step_accum: 0.0,
            burst_id: bid,
            token_cursor: 0,
            pod1_req,
            petal1a_req,
            petal1b_req,
            pod2_req,
            petal2a_req,
            pod3_req,
        };
    }

    /// Selects the Center Orchestrator Core (opens the Core Inspector).
    pub fn select_core(&mut self) {
        self.selection = Some(HiveSelection::Core);
        self.last_drawn_selection = self.selection.clone();
        self.camera.inspector_open_t = 1.0;
    }

    /// Selects the first visible Ring-1 wire (opens the Wire Route & Dispatch Inspector).
    pub fn select_first_wire(&mut self) {
        if let Some(pod) = self.ordered_pods().into_iter().next() {
            self.selection = Some(HiveSelection::Wire(pod.primary_run_id.clone()));
            self.last_drawn_selection = self.selection.clone();
            self.camera.inspector_open_t = 1.0;
        }
    }

    /// Selects the first visible Ring-1 Endpoint Pod (opens the Endpoint Stream Inspector).
    pub fn select_first_pod(&mut self) {
        if let Some(pod) = self.ordered_pods().into_iter().next() {
            self.selection = Some(HiveSelection::Pod(pod.id.clone()));
            self.last_drawn_selection = self.selection.clone();
            self.camera.inspector_open_t = 1.0;
        }
    }

    fn clear_topology(&mut self) {
        self.runs.clear();
        self.corr_to_req.clear();
        self.req_alias.clear();
        self.pods.clear();
        self.petals.clear();
        self.wire_anims.clear();
        self.selection = None;
        self.hovered = HitTarget::Background;
        self.drag = None;
        self.demo_sim.active = false;
    }

    fn cooldown_limit(&self) -> Option<f32> {
        COOLDOWN_SECS.get(self.cooldown_idx).copied().flatten()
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

    fn alloc_order(&mut self) -> u64 {
        let id = self.next_order_idx;
        self.next_order_idx += 1;
        id
    }

    // -----------------------------------------------------------------------
    // Live Data Ingestion & Hydration
    // -----------------------------------------------------------------------

    fn ingest_live(&mut self, live: &LiveDataState) {
        if live.hive_hydration_gen != self.last_hydration_gen {
            self.last_hydration_gen = live.hive_hydration_gen;
            if live.hive_orchestrator.updated_at_ms > 0
                || !live.hive_hydrated_runs.is_empty()
            {
                self.demo_sim.active = false;
                if live.hive_orchestrator.updated_at_ms >= self.orchestrator.updated_at_ms {
                    self.orchestrator = live.hive_orchestrator.clone();
                }
                self.hydrate_from_summaries(&live.hive_hydrated_runs);
            }
        } else if live.hive_orchestrator.updated_at_ms > self.orchestrator.updated_at_ms {
            self.orchestrator = live.hive_orchestrator.clone();
        }

        if live.hive_last_seq < self.last_seen_seq {
            self.last_seen_seq = 0;
        }

        let mut ingested_any = false;
        for seq_ev in &live.hive_events {
            if seq_ev.seq > self.last_seen_seq {
                self.last_seen_seq = seq_ev.seq;
                if !ingested_any && self.demo_sim.active {
                    self.clear_topology();
                }
                self.ingest_event(&seq_ev.event);
                ingested_any = true;
            }
        }
    }

    fn hydrate_from_summaries(&mut self, summaries: &[HiveRunSummary]) {
        for s in summaries {
            let ev = HiveEvent::Dispatch {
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
            self.ingest_event(&ev);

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
                run.status_code = s.status_code;
                run.error = s.error.clone();
            }
        }
        self.solve_layout_immediate();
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

    fn ingest_event(&mut self, event: &HiveEvent) {
        let now = Instant::now();
        match event {
            HiveEvent::OrchestratorPulse {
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
            }
            HiveEvent::Dispatch {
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
                if !orchestrator.trim().is_empty()
                    && (self.orchestrator.name == "Orchestrator" || self.orchestrator.updated_at_ms == 0)
                {
                    self.orchestrator.name = orchestrator.trim().to_string();
                }

                // Cross-host correlation deduplication
                let canon_id =
                    self.resolve_canonical_req_id(request_id, correlation_id.as_deref());
                if canon_id != *request_id {
                    self.req_alias.insert(request_id.clone(), canon_id.clone());
                }
                if let Some(cid) = correlation_id {
                    self.corr_to_req.entry(cid.clone()).or_insert_with(|| canon_id.clone());
                }

                if let Some(existing) = self.runs.get_mut(&canon_id) {
                    // Upgrade generic "local" node to specific peer node if rewritten by peer WS.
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

                // Determine whether this dispatch spawns/updates a Ring 1 Pod or buds a Ring 2 Petal.
                let resolved_parent = parent_request_id.as_deref().map(|pid| {
                    self.resolve_canonical_req_id(pid, None)
                });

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

                // Check if endpoint already has a live (non-terminal) pod run -> concurrent Ring 2 petal!
                let pod_has_active_primary = self.pods.get(&ep_id).is_some_and(|pod| {
                    self.runs
                        .get(&pod.primary_run_id)
                        .is_some_and(|r| !r.phase.is_terminal())
                });

                let spawn_as_petal = parent_anchor.is_some()
                    || (resolved_parent.is_some() && self.pods.contains_key(&ep_id))
                    || pod_has_active_primary;

                let run = HiveRun {
                    request_id: canon_id.clone(),
                    correlation_id: correlation_id.clone(),
                    parent_request_id: resolved_parent.clone(),
                    orchestrator: orchestrator.clone(),
                    agent_name: agent_name.clone(),
                    node: clean_node.clone(),
                    backend: *backend,
                    model: clean_model.clone(),
                    asked_model: asked_model.clone(),
                    task_type: task_type.clone(),
                    route_reason: route_reason.clone(),
                    attempt: *attempt,
                    phase: HivePhase::Prompting,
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
                    let effective_parent = parent_anchor.unwrap_or_else(|| {
                        if self.pods.contains_key(&ep_id) {
                            PetalParent::Pod(ep_id.clone())
                        } else {
                            // Ensure host endpoint pod exists if parent wasn't found yet
                            PetalParent::Pod(ep_id.clone())
                        }
                    });

                    // Register run under endpoint pod if that pod exists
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

                    // Also ensure parent pod stays awake if child is attached to another pod
                    if let PetalParent::Pod(ref parent_ep) = effective_parent
                        && let Some(parent_pod) = self.pods.get_mut(parent_ep)
                    {
                        parent_pod.cooldown_elapsed = 0.0;
                        parent_pod.fade_t = 1.0;
                    }

                    let parent_pos = match &effective_parent {
                        PetalParent::Pod(pid) => self.pods.get(pid).map(|p| p.pos).unwrap_or(Vec2::ZERO),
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
                        .map(|s| truncate_chars(s, 14))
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
                    // Reuse existing cooled/terminal Ring 1 pod without duplicating!
                    pod.primary_run_id = canon_id.clone();
                    if !pod.run_ids.contains(&canon_id) {
                        pod.run_ids.push(canon_id.clone());
                    }
                    pod.backend = *backend;
                    pod.cooldown_elapsed = 0.0;
                    pod.fade_t = 1.0;
                    pod.flash_t = 1.0;
                } else {
                    // Spawn brand-new Ring 1 Endpoint Pod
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
                        },
                    );
                }

                // Seed initial outward prompting burst particles on the wire
                let wire = self.wire_anims.entry(canon_id).or_default();
                wire.flash_t = 0.7;
                wire.flash_is_error = false;
                if wire.particles.is_empty() {
                    for k in 0..3 {
                        wire.particles.push(WireParticle {
                            t: (k as f32) * 0.24,
                            speed: 1.15,
                            dir: 1.0,
                            size: 4.5,
                            phase_offset: k as f32 * 1.1,
                        });
                    }
                }

                self.prune_old_runs();
            }
            HiveEvent::Token {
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
                    // Mid-stream join: synthesize a Dispatch so live tokens immediately appear.
                    self.ingest_event(&HiveEvent::Dispatch {
                        ts_ms: *ts_ms,
                        request_id: canon_id.clone(),
                        correlation_id: correlation_id.clone(),
                        parent_request_id: None,
                        orchestrator: self.orchestrator.name.clone(),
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
                    });
                }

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
                    let chunk_est = (text.chars().count().div_ceil(4)).max(1) as u64;
                    run.streamed_chunks = run.streamed_chunks.saturating_add(chunk_est);

                    match token_kind {
                        HiveTokenKind::Thinking => {
                            run.phase = HivePhase::Thinking;
                            append_bounded_tail(&mut run.thinking_buf, text, MAX_STREAM_BUF_BYTES);
                            run.reasoning_tokens = run.reasoning_tokens.saturating_add(chunk_est);
                        }
                        HiveTokenKind::Output => {
                            run.phase = HivePhase::Streaming;
                            append_bounded_tail(&mut run.output_buf, text, MAX_STREAM_BUF_BYTES);
                        }
                        HiveTokenKind::ToolCall => {
                            run.phase = HivePhase::ToolCalling;
                            append_bounded_tail(&mut run.tool_buf, text, MAX_STREAM_BUF_BYTES);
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
            }
            HiveEvent::Complete {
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
                run.phase = if *ok {
                    HivePhase::Done
                } else {
                    HivePhase::Error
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
                wire.flash_t = 1.0;
                wire.flash_is_error = !*ok;

                if let Some(petal) = self.petals.get_mut(&canon_id) {
                    petal.flash_t = 1.0;
                    petal.cooldown_elapsed = 0.0;
                }
                if let Some(pod) = self.pods.get_mut(&ep_id) {
                    pod.flash_t = 1.0;
                }
            }
        }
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

    // -----------------------------------------------------------------------
    // Synthetic Demo Burst Simulation (~10s multi-node live token stream)
    // -----------------------------------------------------------------------

    fn tick_demo_sim(&mut self, dt: f32) {
        if !self.demo_sim.active {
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
            "\n    // Verified: zero overlaps across Ring-1 + Ring-2 petals",
        ];
        const VERIFIER_THINK_CHUNKS: &[&str] = &[
            "\nAsserting pairwise clearance >= 28.0pt across 8 nodes...",
            "\nCore clearance check: min dist = 36.4pt >= 32.0pt OK.",
            "\nChecking hover-pin freeze during cooldown fade...",
            "\nAll 7 invariants passed deterministically.",
        ];
        const NYX_THINK_CHUNKS: &[&str] = &[
            "\nEvaluating Bezier tangent stiffness: k = (dist * 0.36).clamp(38, 140).",
            "\nEntry port glow feeds Glass::glow(port_px, 0.85) for real rim caustic.",
            "\nSubagent petal fan angle 0.54 rad prevents arc crossover.",
            "\nSwitching from reasoning to final architecture spec...",
        ];
        const NYX_OUT_CHUNKS: &[&str] = &[
            "Refracting Glass Pipeline Ready:\n",
            "- Pass 1: OLED #000000 dot-grid + radial Core aura\n",
            "- Pass 2: Cubic Bezier conduits & velocity-scaled packets\n",
            "- Pass 3: Liquid Glass nodes refracting glowing conduits\n",
        ];
        const COLAB_OUT_CHUNKS: &[&str] = &[
            "Fleet Latency Summary:\n",
            "- [local] Coder-32B: TTFT 42ms, 128 tok/s steady\n",
            "- [NYX] Reasoner-70B: deep reasoning 61 tok/s\n",
            "- [colab] Draft-14B: tunnel RTT 18ms, zero drops\n",
        ];

        // Stream local pod1 code tokens until t=7.8s
        if self.demo_sim.elapsed < 7.8 {
            let chunk = LOCAL_CODE_CHUNKS[step % LOCAL_CODE_CHUNKS.len()];
            let req = self.demo_sim.pod1_req.clone();
            self.ingest_event(&HiveEvent::Token {
                ts_ms: ts,
                request_id: req,
                correlation_id: None,
                node: "local".to_string(),
                model: "Coder-32B-Instruct".to_string(),
                token_kind: HiveTokenKind::Output,
                text: chunk.to_string(),
                decode_tps: 122.0 + ((step % 5) as f64) * 3.1,
            });
        } else if self
            .runs
            .get(&self.demo_sim.pod1_req)
            .is_some_and(|r| !r.phase.is_terminal())
        {
            let req = self.demo_sim.pod1_req.clone();
            self.ingest_event(&HiveEvent::Complete {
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
            });
        }

        // Petal 1A transitions Thinking -> Streaming -> Done at 5.8s
        if self.demo_sim.elapsed < 3.6 {
            let chunk = VERIFIER_THINK_CHUNKS[step % VERIFIER_THINK_CHUNKS.len()];
            let req = self.demo_sim.petal1a_req.clone();
            self.ingest_event(&HiveEvent::Token {
                ts_ms: ts,
                request_id: req,
                correlation_id: None,
                node: "local".to_string(),
                model: "Coder-32B-Instruct".to_string(),
                token_kind: HiveTokenKind::Thinking,
                text: chunk.to_string(),
                decode_tps: 76.0 + (step % 4) as f64 * 2.0,
            });
        } else if self.demo_sim.elapsed < 5.8 {
            let req = self.demo_sim.petal1a_req.clone();
            self.ingest_event(&HiveEvent::Token {
                ts_ms: ts,
                request_id: req,
                correlation_id: None,
                node: "local".to_string(),
                model: "Coder-32B-Instruct".to_string(),
                token_kind: HiveTokenKind::Output,
                text: format!("\ntest hive_case_{step} ... ok"),
                decode_tps: 108.5,
            });
        } else if self
            .runs
            .get(&self.demo_sim.petal1a_req)
            .is_some_and(|r| !r.phase.is_terminal())
        {
            let req = self.demo_sim.petal1a_req.clone();
            self.ingest_event(&HiveEvent::Complete {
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
            });
        }

        // Petal 1B completes cleanly at 4.6s
        if self.demo_sim.elapsed >= 4.6
            && self
                .runs
                .get(&self.demo_sim.petal1b_req)
                .is_some_and(|r| !r.phase.is_terminal())
        {
            let req = self.demo_sim.petal1b_req.clone();
            self.ingest_event(&HiveEvent::Complete {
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
            });
        }

        // NYX Pod 2 transitions Thinking -> Streaming -> Done at 9.2s
        if self.demo_sim.elapsed < 4.5 {
            let chunk = NYX_THINK_CHUNKS[step % NYX_THINK_CHUNKS.len()];
            let req = self.demo_sim.pod2_req.clone();
            self.ingest_event(&HiveEvent::Token {
                ts_ms: ts,
                request_id: req,
                correlation_id: None,
                node: "NYX".to_string(),
                model: "Reasoner-70B-MoE".to_string(),
                token_kind: HiveTokenKind::Thinking,
                text: chunk.to_string(),
                decode_tps: 58.0 + (step % 4) as f64 * 1.8,
            });
        } else if self.demo_sim.elapsed < 9.2 {
            let chunk = NYX_OUT_CHUNKS[step % NYX_OUT_CHUNKS.len()];
            let req = self.demo_sim.pod2_req.clone();
            self.ingest_event(&HiveEvent::Token {
                ts_ms: ts,
                request_id: req,
                correlation_id: None,
                node: "NYX".to_string(),
                model: "Reasoner-70B-MoE".to_string(),
                token_kind: HiveTokenKind::Output,
                text: chunk.to_string(),
                decode_tps: 64.5,
            });
        } else if self
            .runs
            .get(&self.demo_sim.pod2_req)
            .is_some_and(|r| !r.phase.is_terminal())
        {
            let req = self.demo_sim.pod2_req.clone();
            self.ingest_event(&HiveEvent::Complete {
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
            });
        }

        // NYX Child Petal 2A finishes tool call at 6.5s
        if self.demo_sim.elapsed >= 6.5
            && self
                .runs
                .get(&self.demo_sim.petal2a_req)
                .is_some_and(|r| !r.phase.is_terminal())
        {
            let req = self.demo_sim.petal2a_req.clone();
            self.ingest_event(&HiveEvent::Complete {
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
            });
        }

        // Colab Pod 3 starts Prompting (0..2.2s) -> Streaming (2.2..8.4s) -> Done
        if self.demo_sim.elapsed >= 2.2 && self.demo_sim.elapsed < 8.4 {
            let chunk = COLAB_OUT_CHUNKS[step % COLAB_OUT_CHUNKS.len()];
            let req = self.demo_sim.pod3_req.clone();
            self.ingest_event(&HiveEvent::Token {
                ts_ms: ts,
                request_id: req,
                correlation_id: None,
                node: "colab".to_string(),
                model: "Draft-14B-Turbo".to_string(),
                token_kind: HiveTokenKind::Output,
                text: chunk.to_string(),
                decode_tps: 168.0 + (step % 3) as f64 * 6.5,
            });
        } else if self.demo_sim.elapsed >= 8.4
            && self
                .runs
                .get(&self.demo_sim.pod3_req)
                .is_some_and(|r| !r.phase.is_terminal())
        {
            let req = self.demo_sim.pod3_req.clone();
            self.ingest_event(&HiveEvent::Complete {
                ts_ms: ts,
                request_id: req,
                correlation_id: None,
                node: "colab".to_string(),
                model: "Draft-14B-Turbo".to_string(),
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
            });
        }

        if self.demo_sim.elapsed >= 10.0 {
            self.demo_sim.active = false;
            self.orchestrator.status = "idle".to_string();
        }
    }

    // -----------------------------------------------------------------------
    // Layout Physics, Collision Repulsion & Lifecycle Tick
    // -----------------------------------------------------------------------

    fn compute_desired_targets(&mut self) {
        let pod_order: Vec<String> = self
            .ordered_pods()
            .into_iter()
            .map(|p| p.id.clone())
            .collect();
        let pod_count = pod_order.len();
        let ring1_r = RING1_BASE_RADIUS + ((pod_count as f32 - 4.0).max(0.0) * 28.0).min(150.0);

        for (idx, pid) in pod_order.iter().enumerate() {
            if let Some(pod) = self.pods.get_mut(pid) {
                let ang = ring1_angle(idx, pod_count);
                pod.target_pos = vec2(ang.cos(), ang.sin()) * ring1_r + pod.user_offset;
            }
        }

        // Group Ring 2 petals by parent anchor so sibling petals fan out cleanly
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
            let spread = 0.54_f32;
            for (i, req_id) in children.iter().enumerate() {
                let offset_idx = i as f32 - (k.saturating_sub(1) as f32) * 0.5;
                let ang = base_ang + offset_idx * spread;
                if let Some(petal) = self.petals.get_mut(req_id) {
                    petal.target_pos =
                        parent_pos + vec2(ang.cos(), ang.sin()) * RING2_OFFSET_RADIUS + petal.user_offset;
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
    }

    fn solve_layout_immediate(&mut self) {
        self.compute_desired_targets();
        let dragged = self.dragged_entity_key();
        self.resolve_layout_overlaps(true, dragged.as_deref());
        for pod in self.pods.values_mut() {
            pod.pos = pod.target_pos;
        }
        for petal in self.petals.values_mut() {
            petal.pos = petal.target_pos;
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

    /// Iterative bounding-box repulsion pass guaranteeing >= `MIN_NODE_PAD` separation
    /// between every pair of pods/petals and >= `MIN_CORE_CLEARANCE` from Center Core.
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

        let n = bodies.len();
        if n == 0 {
            return;
        }

        for _iter in 0..32 {
            let mut any_overlap = false;

            // 1. Enforce Core clearance (>= MIN_CORE_CLEARANCE around CORE_SIZE)
            for b in &mut bodies {
                let req_x = (CORE_SIZE.x + b.size.x) * 0.5 + MIN_CORE_CLEARANCE;
                let req_y = (CORE_SIZE.y + b.size.y) * 0.5 + MIN_CORE_CLEARANCE;
                let ox = req_x - b.pos.x.abs();
                let oy = req_y - b.pos.y.abs();
                if ox > 0.0 && oy > 0.0 {
                    any_overlap = true;
                    if b.pos.length() < 1e-3 {
                        b.pos = vec2(req_x + 1.0, 0.0);
                    } else if ox < oy {
                        let sign = if b.pos.x >= 0.0 { 1.0 } else { -1.0 };
                        b.pos.x += sign * (ox + 0.5);
                    } else {
                        let sign = if b.pos.y >= 0.0 { 1.0 } else { -1.0 };
                        b.pos.y += sign * (oy + 0.5);
                    }
                }
            }

            // 2. Enforce pairwise bounding-box separation (>= MIN_NODE_PAD)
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
                            (true, false) => {
                                bodies[j].pos += push;
                            }
                            (false, true) => {
                                bodies[i].pos -= push;
                            }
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

        for b in bodies {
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
    }

    fn is_petal_pinned(&self, req_id: &str) -> bool {
        matches!(&self.hovered, HitTarget::Petal(id) | HitTarget::Wire(id) if id == req_id)
            || matches!(&self.selection, Some(HiveSelection::Petal(id) | HiveSelection::Wire(id)) if id == req_id)
    }

    fn is_pod_pinned(&self, pod_id: &str, primary_run_id: &str) -> bool {
        let direct_hover = matches!(&self.hovered, HitTarget::Pod(id) if id == pod_id)
            || matches!(&self.hovered, HitTarget::Wire(rid) if rid == primary_run_id);
        let direct_sel = matches!(&self.selection, Some(HiveSelection::Pod(id)) if id == pod_id)
            || matches!(&self.selection, Some(HiveSelection::Wire(rid)) if rid == primary_run_id);
        if direct_hover || direct_sel {
            return true;
        }
        // Keep parent pod alive while any child petal is hovered or selected!
        self.petals.values().any(|p| {
            let belongs = p.endpoint_id == pod_id
                || matches!(&p.parent, PetalParent::Pod(pid) if pid == pod_id);
            belongs && self.is_petal_pinned(&p.request_id)
        })
    }

    fn tick(&mut self, dt: f32) -> bool {
        self.anim_time += dt;
        self.tick_demo_sim(dt);

        let mut needs_fast_repaint = self.demo_sim.active;

        // 1. Update target positions & resolve non-overlapping repulsion
        self.compute_desired_targets();
        let dragged = self.dragged_entity_key();
        self.resolve_layout_overlaps(true, dragged.as_deref());

        let pos_k = 1.0 - (-dt * 11.5).exp();
        let spawn_step = dt * 3.8;
        let flash_decay = dt * 1.45;

        for pod in self.pods.values_mut() {
            if pod.spawn_t < 1.0 {
                pod.spawn_t = (pod.spawn_t + spawn_step).min(1.0);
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
            if petal.spawn_t < 1.0 {
                petal.spawn_t = (petal.spawn_t + spawn_step).min(1.0);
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

        // Enforce non-overlapping on rendered positions every frame as well!
        self.resolve_layout_overlaps(false, dragged.as_deref());

        // 2. Cooldown expiration & hover/selection fade-pause
        let limit = self.cooldown_limit();
        let mut expired_petals: Vec<String> = Vec::new();
        let petal_ids: Vec<String> = self.petals.keys().cloned().collect();
        for rid in petal_ids {
            let is_terminal = self
                .runs
                .get(&rid)
                .is_none_or(|r| r.phase.is_terminal());
            let pinned = self.is_petal_pinned(&rid);
            if let Some(petal) = self.petals.get_mut(&rid) {
                if !is_terminal {
                    petal.cooldown_elapsed = 0.0;
                    petal.fade_t = 1.0;
                    needs_fast_repaint = true;
                } else if pinned || limit.is_none() {
                    // Hover or selection pauses cooldown and restores full opacity cleanly.
                    if petal.fade_t < 1.0 {
                        petal.fade_t = (petal.fade_t + dt * 4.0).min(1.0);
                        needs_fast_repaint = true;
                    }
                } else if let Some(max_s) = limit {
                    petal.cooldown_elapsed += dt;
                    let fade_start = (max_s - FADE_OUT_SECS).max(0.0);
                    if petal.cooldown_elapsed >= max_s {
                        expired_petals.push(rid);
                        needs_fast_repaint = true;
                    } else if petal.cooldown_elapsed >= fade_start {
                        let rem = (max_s - petal.cooldown_elapsed).clamp(0.0, FADE_OUT_SECS);
                        petal.fade_t = (rem / FADE_OUT_SECS).clamp(0.0, 1.0);
                        needs_fast_repaint = true;
                    } else {
                        petal.fade_t = 1.0;
                    }
                }
            }
        }
        for rid in expired_petals {
            self.petals.remove(&rid);
            self.wire_anims.remove(&rid);
            if matches!(&self.selection, Some(HiveSelection::Petal(id) | HiveSelection::Wire(id)) if id == &rid) {
                self.selection = None;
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
            let primary_terminal = self
                .runs
                .get(&primary_rid)
                .is_none_or(|r| r.phase.is_terminal());
            let all_pod_runs_terminal = self
                .pods
                .get(&pid)
                .map(|pod| {
                    pod.run_ids
                        .iter()
                        .all(|rid| self.runs.get(rid).is_none_or(|r| r.phase.is_terminal()))
                })
                .unwrap_or(true);
            let pinned = self.is_pod_pinned(&pid, &primary_rid);

            if let Some(pod) = self.pods.get_mut(&pid) {
                if !primary_terminal || !all_pod_runs_terminal || has_live_petal {
                    pod.cooldown_elapsed = 0.0;
                    pod.fade_t = 1.0;
                    if !primary_terminal || !all_pod_runs_terminal {
                        needs_fast_repaint = true;
                    }
                } else if pinned || limit.is_none() {
                    if pod.fade_t < 1.0 {
                        pod.fade_t = (pod.fade_t + dt * 4.0).min(1.0);
                        needs_fast_repaint = true;
                    }
                } else if let Some(max_s) = limit {
                    pod.cooldown_elapsed += dt;
                    let fade_start = (max_s - FADE_OUT_SECS).max(0.0);
                    if pod.cooldown_elapsed >= max_s {
                        expired_pods.push(pid);
                        needs_fast_repaint = true;
                    } else if pod.cooldown_elapsed >= fade_start {
                        let rem = (max_s - pod.cooldown_elapsed).clamp(0.0, FADE_OUT_SECS);
                        pod.fade_t = (rem / FADE_OUT_SECS).clamp(0.0, 1.0);
                        needs_fast_repaint = true;
                    } else {
                        pod.fade_t = 1.0;
                    }
                }
            }
        }
        for pid in expired_pods {
            if let Some(removed) = self.pods.remove(&pid) {
                self.wire_anims.remove(&removed.primary_run_id);
                if matches!(&self.selection, Some(HiveSelection::Pod(id)) if id == &pid)
                    || matches!(&self.selection, Some(HiveSelection::Wire(rid)) if rid == &removed.primary_run_id)
                {
                    self.selection = None;
                }
            }
        }

        // 3. Tick animated bi-directional wire particles & flashes
        let wire_targets: Vec<(String, HivePhase, f64)> = self
            .pods
            .values()
            .map(|p| {
                let (ph, tps) = self
                    .runs
                    .get(&p.primary_run_id)
                    .map(|r| (r.phase, r.decode_tps))
                    .unwrap_or((HivePhase::Done, 0.0));
                (p.primary_run_id.clone(), ph, tps)
            })
            .chain(self.petals.values().map(|pt| {
                let (ph, tps) = self
                    .runs
                    .get(&pt.request_id)
                    .map(|r| (r.phase, r.decode_tps))
                    .unwrap_or((HivePhase::Done, 0.0));
                (pt.request_id.clone(), ph, tps)
            }))
            .collect();

        for (rid, phase, tps) in wire_targets {
            let wire = self.wire_anims.entry(rid).or_default();
            if wire.flash_t > 0.0 {
                wire.flash_t = (wire.flash_t - dt * 1.35).max(0.0);
                needs_fast_repaint = true;
            }
            wire.shimmer_phase = (wire.shimmer_phase + dt * 2.4) % TAU;

            // Advance existing particles
            for p in &mut wire.particles {
                p.t += p.dir * p.speed * dt;
            }
            wire.particles.retain(|p| p.t >= 0.0 && p.t <= 1.0);

            if !phase.is_terminal() {
                needs_fast_repaint = true;
                let (desired_rate, dir, speed, size, max_particles) = match phase {
                    HivePhase::Prompting => (4.2_f32, 1.0_f32, 1.18_f32, 4.6_f32, 7usize),
                    HivePhase::Thinking => (1.85_f32, -1.0_f32, 0.44_f32, 4.0_f32, 4usize),
                    HivePhase::Streaming | HivePhase::ToolCalling => {
                        let norm = (tps as f32 / 110.0).clamp(0.15, 1.85);
                        let rate = 2.4 + norm * 4.8;
                        let spd = 0.58 + norm * 0.92;
                        let cap = (4.0 + norm * 4.5).round() as usize;
                        (rate, -1.0_f32, spd, 3.8 + norm * 0.6, cap.clamp(3, 10))
                    }
                    HivePhase::Done | HivePhase::Error => (0.0, -1.0, 0.5, 3.5, 0),
                };

                wire.spawn_accum += dt * desired_rate;
                while wire.spawn_accum >= 1.0 && wire.particles.len() < max_particles {
                    wire.spawn_accum -= 1.0;
                    let start_t = if dir > 0.0 { 0.01 } else { 0.99 };
                    wire.particles.push(WireParticle {
                        t: start_t,
                        speed,
                        dir,
                        size,
                        phase_offset: self.anim_time * 3.1,
                    });
                }
            } else if !wire.particles.is_empty() {
                needs_fast_repaint = true;
            }
        }

        // 4. Smooth camera pan momentum, spring zoom & inspector slide-in
        let is_panning = self.drag.as_ref().is_some_and(|d| {
            d.moved && matches!(d.target, HitTarget::Background | HitTarget::Core | HitTarget::Wire(_))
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

    fn seed_initial_particles_for_all_wires(&mut self) {
        let items: Vec<(String, HivePhase, f64)> = self
            .pods
            .values()
            .map(|p| {
                let (ph, tps) = self
                    .runs
                    .get(&p.primary_run_id)
                    .map(|r| (r.phase, r.decode_tps))
                    .unwrap_or((HivePhase::Done, 0.0));
                (p.primary_run_id.clone(), ph, tps)
            })
            .chain(self.petals.values().map(|pt| {
                let (ph, tps) = self
                    .runs
                    .get(&pt.request_id)
                    .map(|r| (r.phase, r.decode_tps))
                    .unwrap_or((HivePhase::Done, 0.0));
                (pt.request_id.clone(), ph, tps)
            }))
            .collect();

        for (rid, phase, tps) in items {
            let wire = self.wire_anims.entry(rid).or_default();
            wire.particles.clear();
            let (count, dir, speed, size) = match phase {
                HivePhase::Prompting => (4, 1.0, 1.15, 4.6),
                HivePhase::Thinking => (3, -1.0, 0.44, 4.0),
                HivePhase::Streaming | HivePhase::ToolCalling => {
                    let norm = (tps as f32 / 110.0).clamp(0.25, 1.6);
                    (5, -1.0, 0.65 + norm * 0.75, 4.2)
                }
                HivePhase::Done | HivePhase::Error => (0, -1.0, 0.5, 3.5),
            };
            for i in 0..count {
                let frac = (i as f32 + 0.5) / (count as f32);
                wire.particles.push(WireParticle {
                    t: frac,
                    speed,
                    dir,
                    size,
                    phase_offset: i as f32 * 0.9,
                });
            }
        }
    }

    fn auto_arrange(&mut self) {
        for pod in self.pods.values_mut() {
            pod.user_offset = Vec2::ZERO;
        }
        for petal in self.petals.values_mut() {
            petal.user_offset = Vec2::ZERO;
        }
        self.compute_desired_targets();
        self.resolve_layout_overlaps(true, None);
    }

    fn fit_all(&mut self, viewport_size: Vec2) {
        let mut bounds = Rect::from_center_size(Vec2::ZERO, CORE_SIZE);
        for pod in self.pods.values() {
            bounds = bounds.union(Rect::from_center_size(pod.target_pos, POD_SIZE));
        }
        for petal in self.petals.values() {
            bounds = bounds.union(Rect::from_center_size(petal.target_pos, PETAL_SIZE));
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

    fn focus_entity(&mut self, target: &HiveSelection) {
        match target {
            HiveSelection::Core => {
                self.camera.target_pan = Vec2::ZERO;
                self.camera.target_zoom = 1.18;
            }
            HiveSelection::Pod(ep_id) => {
                if let Some(pod) = self.pods.get(ep_id) {
                    self.camera.target_pan = pod.pos;
                    self.camera.target_zoom = 1.24;
                }
            }
            HiveSelection::Petal(req_id) => {
                if let Some(petal) = self.petals.get(req_id) {
                    self.camera.target_pan = petal.pos;
                    self.camera.target_zoom = 1.38;
                }
            }
            HiveSelection::Wire(req_id) => {
                if let Some(mid) = self.wire_midpoint_world(req_id) {
                    self.camera.target_pan = mid;
                    self.camera.target_zoom = 1.22;
                }
            }
        }
        self.camera.pan_vel = Vec2::ZERO;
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
            if pod.primary_run_id == req_id {
                return Some((Vec2::ZERO, CORE_SIZE, pod.pos, POD_SIZE, false));
            }
        }
        None
    }

    fn wire_midpoint_world(&self, req_id: &str) -> Option<Vec2> {
        let (fc, fs, tc, ts, is_ring2) = self.wire_endpoints_world(req_id)?;
        let (p0, p1, p2, p3) = compute_wire_bezier_world(fc, fs, tc, ts, is_ring2, 0.0);
        Some(cubic_bezier(p0, p1, p2, p3, 0.5))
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
                if run.decode_tps > 0.0 {
                    agg.aggregate_tps += run.decode_tps;
                }
            } else if run.phase == HivePhase::Error {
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

    fn build_wire_geometries(&self, viewport_center: Vec2) -> Vec<ComputedWireGeom> {
        let mut out = Vec::new();
        let zoom = self.camera.zoom;

        // Collect all node screen rects so mid-wire pills never overlap Core, Pods, Petals, or each other.
        let mut obstacles: Vec<Rect> = Vec::new();
        obstacles.push(
            self.camera
                .world_rect_to_screen(Vec2::ZERO, CORE_SIZE, viewport_center)
                .expand(1.5),
        );
        for pod in self.pods.values() {
            if pod.fade_t > 0.05 {
                let sc = ease_out_cubic(pod.spawn_t).max(0.2);
                obstacles.push(
                    self.camera
                        .world_rect_to_screen(pod.pos, POD_SIZE * sc, viewport_center)
                        .expand(1.5),
                );
            }
        }
        for petal in self.petals.values() {
            if petal.fade_t > 0.05 {
                let sc = ease_out_cubic(petal.spawn_t).max(0.2);
                obstacles.push(
                    self.camera
                        .world_rect_to_screen(petal.pos, PETAL_SIZE * sc, viewport_center)
                        .expand(1.5),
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

        // Ring 1 wires: Core -> Endpoint Pods
        for (idx, pod) in self.ordered_pods().into_iter().enumerate() {
            let sway = if idx % 2 == 0 { 1.0 } else { -1.0 };
            let (p0w, p1w, p2w, p3w) =
                compute_wire_bezier_world(Vec2::ZERO, CORE_SIZE, pod.pos, POD_SIZE, false, sway);
            let p0 = self.camera.world_to_screen(p0w, viewport_center);
            let p1 = self.camera.world_to_screen(p1w, viewport_center);
            let p2 = self.camera.world_to_screen(p2w, viewport_center);
            let p3 = self.camera.world_to_screen(p3w, viewport_center);
            let run = self.runs.get(&pod.primary_run_id);
            let phase = run.map(|r| r.phase).unwrap_or(HivePhase::Done);
            let label = format_wire_pill_label(run);
            let pill_w = ((label.chars().count() as f32 * 6.4) + 26.0).clamp(62.0, 148.0)
                * zoom.clamp(0.75, 1.15);
            let pill_h = 21.0 * zoom.clamp(0.78, 1.12);
            let pill_rect =
                find_clear_pill(p0, p1, p2, p3, vec2(pill_w, pill_h), &obstacles, &placed_pills);
            if pill_rect.is_positive() {
                placed_pills.push(pill_rect);
            }
            let alpha = (ease_out_cubic(pod.spawn_t) * pod.fade_t).clamp(0.0, 1.0);
            out.push(ComputedWireGeom {
                request_id: pod.primary_run_id.clone(),
                is_ring2: false,
                p0_screen: p0,
                p1_screen: p1,
                p2_screen: p2,
                p3_screen: p3,
                pill_rect,
                pill_label: label,
                alpha,
                phase,
                is_selected: matches!(&self.selection, Some(HiveSelection::Wire(id)) if id == &pod.primary_run_id),
                is_hovered: matches!(&self.hovered, HitTarget::Wire(id) if id == &pod.primary_run_id),
            });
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
            let p0 = self.camera.world_to_screen(p0w, viewport_center);
            let p1 = self.camera.world_to_screen(p1w, viewport_center);
            let p2 = self.camera.world_to_screen(p2w, viewport_center);
            let p3 = self.camera.world_to_screen(p3w, viewport_center);
            let run = self.runs.get(&petal.request_id);
            let phase = run.map(|r| r.phase).unwrap_or(HivePhase::Done);
            let label = format_wire_pill_label(run);
            let pill_w = ((label.chars().count() as f32 * 6.0) + 22.0).clamp(54.0, 126.0)
                * zoom.clamp(0.75, 1.12);
            let pill_h = 19.0 * zoom.clamp(0.78, 1.10);
            let pill_rect =
                find_clear_pill(p0, p1, p2, p3, vec2(pill_w, pill_h), &obstacles, &placed_pills);
            if pill_rect.is_positive() {
                placed_pills.push(pill_rect);
            }
            let alpha = (ease_out_cubic(petal.spawn_t) * petal.fade_t).clamp(0.0, 1.0);
            out.push(ComputedWireGeom {
                request_id: petal.request_id.clone(),
                is_ring2: true,
                p0_screen: p0,
                p1_screen: p1,
                p2_screen: p2,
                p3_screen: p3,
                pill_rect,
                pill_label: label,
                alpha,
                phase,
                is_selected: matches!(&self.selection, Some(HiveSelection::Wire(id)) if id == &petal.request_id),
                is_hovered: matches!(&self.hovered, HitTarget::Wire(id) if id == &petal.request_id),
            });
        }

        out
    }

    fn hit_test(
        &self,
        pointer_screen: Vec2,
        viewport_center: Vec2,
        wires: &[ComputedWireGeom],
    ) -> HitTarget {
        // 1. Mid-wire pills (topmost compact click targets)
        for w in wires.iter().rev() {
            if w.alpha > 0.15
                && w.pill_rect.is_positive()
                && w.pill_rect.expand(2.0).contains(pointer_screen)
            {
                return HitTarget::Wire(w.request_id.clone());
            }
        }
        // 2. Ring 2 Subagent Petals
        for petal in self.ordered_petals().into_iter().rev() {
            if petal.fade_t <= 0.1 {
                continue;
            }
            let sc = ease_out_cubic(petal.spawn_t).max(0.2);
            let r = self
                .camera
                .world_rect_to_screen(petal.pos, PETAL_SIZE * sc, viewport_center);
            if r.contains(pointer_screen) {
                return HitTarget::Petal(petal.request_id.clone());
            }
        }
        // 3. Ring 1 Endpoint Pods
        for pod in self.ordered_pods().into_iter().rev() {
            if pod.fade_t <= 0.1 {
                continue;
            }
            let sc = ease_out_cubic(pod.spawn_t).max(0.2);
            let r = self
                .camera
                .world_rect_to_screen(pod.pos, POD_SIZE * sc, viewport_center);
            if r.contains(pointer_screen) {
                return HitTarget::Pod(pod.id.clone());
            }
        }
        // 4. Center Core
        let core_rect = self
            .camera
            .world_rect_to_screen(Vec2::ZERO, CORE_SIZE, viewport_center);
        if core_rect.contains(pointer_screen) {
            return HitTarget::Core;
        }
        // 5. Cubic Bezier wire curves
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
// Public Entry Point
// ---------------------------------------------------------------------------

/// Renders the full-viewport 60fps Liquid Glass Hive Mind canvas (`Order::Content`)
/// with refracting bi-directional conduits, floating top HUD glass bar (`Order::Bar`),
/// and click-everywhere slide-out Liquid Glass Inspector (`Order::Bar`).
pub fn show_hive_mind_fullscreen(
    ctx: &mut Context,
    area: Rect,
    glass_mat: Material,
    accent: AccentPreset,
    state: &mut HiveMindState,
    live: &LiveDataState,
) -> HiveAction {
    // 1. Ingest live Hive events & hydration updates
    state.ingest_live(live);

    // 2. Compute smooth clamped delta time from Instant::now() (falling back to ctx.dt for headless)
    let now = Instant::now();
    let wall_dt = state
        .last_frame
        .map(|prev| now.saturating_duration_since(prev).as_secs_f32())
        .unwrap_or(0.0);
    state.last_frame = Some(now);
    let dt = wall_dt.max(ctx.dt).clamp(0.001, 0.05);

    // 3. Layout geometry for floating HUD & slide-out right Inspector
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

    // 4. Advance physics, cooldowns, demo sim & animations
    let needs_fast_repaint = state.tick(dt);

    let inspector_slide = if can_show_inspector {
        state.camera.inspector_open_t
    } else {
        0.0
    };
    let usable_w = (area.width() - (inspector_w + 14.0) * inspector_slide).max(220.0);
    let canvas_top_clear = hud_rect.max.y + 6.0;
    let usable_h = (area.max.y - canvas_top_clear).max(160.0);
    state.last_viewport_size = vec2(usable_w, usable_h);

    if state.pending_fit_all {
        state.pending_fit_all = false;
        state.fit_all(state.last_viewport_size);
        state.camera.pan = state.camera.target_pan;
        state.camera.zoom = state.camera.target_zoom;
    }

    let viewport_center = vec2(
        area.min.x + usable_w * 0.5,
        canvas_top_clear + usable_h * 0.5,
    );

    // Keyboard shortcuts: Esc closes Inspector, '0' fits all
    if ctx.input.take_key(Key::Escape) && state.selection.is_some() {
        state.selection = None;
        ctx.request_repaint();
    }
    if ctx.input.take_key(Key::Char('0')) {
        state.fit_all(state.last_viewport_size);
        ctx.request_repaint();
    }

    let wires = state.build_wire_geometries(viewport_center);
    let agg = state.aggregate_metrics();
    let mut action = HiveAction::None;

    // 5. Full-screen OLED Interactive Canvas (Order::Content)
    region(ctx, "hive_mind_canvas", area, |ui| {
        let clip = area.intersect(ui.clip);
        let canvas_id = ui.make_id("hive_canvas_interact");
        let scroll_id = ui.make_id("hive_canvas_zoom");

        // Register canvas drag/click & scroll targets on Order::Content.
        // Floating Order::Bar Panels (HUD + Inspector) automatically intercept input above this.
        let canvas_resp = ui.interact(canvas_id, area, Sense::Drag);
        let wheel = ui.scroll_wheel(scroll_id, area, true, true);

        // Cursor-centered smooth zoom via scroll wheel
        if wheel.y.abs() > 0.01
            && let Some(ptr) = ui.ctx.input.pointer
        {
            let factor = (1.0 + wheel.y * 0.0022).clamp(0.75, 1.35);
            let old_target = state.camera.target_zoom;
            let new_target = (old_target * factor).clamp(MIN_ZOOM, MAX_ZOOM);
            if (new_target - old_target).abs() > 1e-4 {
                let world_before = state.camera.screen_to_world(ptr, viewport_center);
                state.camera.target_zoom = new_target;
                // Keep world point stationary under cursor
                let world_after_pan = world_before - (ptr - viewport_center) / new_target;
                state.camera.target_pan = world_after_pan;
                state.camera.pan_vel = Vec2::ZERO;
                ui.ctx.request_repaint();
            }
        }

        // Hover hit-testing when pointer is over the unobstructed canvas
        if canvas_resp.hovered
            && let Some(ptr) = canvas_resp.pointer
        {
            state.hovered = state.hit_test(ptr, viewport_center, &wires);
            ui.ctx.cursor = match &state.hovered {
                HitTarget::Background => {
                    if canvas_resp.held {
                        Cursor::Grab
                    } else {
                        Cursor::Default
                    }
                }
                HitTarget::Pod(_) | HitTarget::Petal(_) => {
                    if canvas_resp.held {
                        Cursor::Grab
                    } else {
                        Cursor::Pointer
                    }
                }
                HitTarget::Core | HitTarget::Wire(_) => Cursor::Pointer,
            };
        } else if !canvas_resp.held {
            state.hovered = HitTarget::Background;
        }

        // Press / Double-Click handling
        if canvas_resp.pressed
            && let Some(ptr) = canvas_resp.pointer
        {
            let hit = state.hit_test(ptr, viewport_center, &wires);
            if canvas_resp.double_clicked {
                match &hit {
                    HitTarget::Core => {
                        state.selection = Some(HiveSelection::Core);
                        state.focus_entity(&HiveSelection::Core);
                    }
                    HitTarget::Pod(id) => {
                        let sel = HiveSelection::Pod(id.clone());
                        state.selection = Some(sel.clone());
                        state.focus_entity(&sel);
                    }
                    HitTarget::Petal(id) => {
                        let sel = HiveSelection::Petal(id.clone());
                        state.selection = Some(sel.clone());
                        state.focus_entity(&sel);
                    }
                    HitTarget::Wire(id) => {
                        let sel = HiveSelection::Wire(id.clone());
                        state.selection = Some(sel.clone());
                        state.focus_entity(&sel);
                    }
                    HitTarget::Background => {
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

        // Drag handling (distinguished from click by DRAG_THRESHOLD_PT = 5.0pt)
        if canvas_resp.held
            && let Some(ptr) = canvas_resp.pointer
            && let Some(ref mut drag) = state.drag
        {
            if !drag.moved && (ptr - drag.origin_screen).length() >= DRAG_THRESHOLD_PT {
                drag.moved = true;
            }
            if drag.moved {
                let delta_world = canvas_resp.delta / state.camera.zoom.max(0.05);
                match &drag.target {
                    HitTarget::Pod(ep_id) => {
                        if let Some(pod) = state.pods.get_mut(ep_id) {
                            pod.user_offset += delta_world;
                            pod.pos += delta_world;
                            pod.target_pos += delta_world;
                        }
                        ui.ctx.cursor = Cursor::Grab;
                    }
                    HitTarget::Petal(req_id) => {
                        if let Some(petal) = state.petals.get_mut(req_id) {
                            petal.user_offset += delta_world;
                            petal.pos += delta_world;
                            petal.target_pos += delta_world;
                        }
                        ui.ctx.cursor = Cursor::Grab;
                    }
                    HitTarget::Background | HitTarget::Core | HitTarget::Wire(_) => {
                        state.camera.target_pan -= delta_world;
                        state.camera.pan = state.camera.target_pan;
                        state.camera.pan_vel = -delta_world / dt.max(0.008);
                        ui.ctx.cursor = Cursor::Grab;
                    }
                }
                ui.ctx.request_repaint();
            }
        }

        // Release handling (single-click selection when drag distance < 5.0pt)
        if canvas_resp.released
            && let Some(drag) = state.drag.take()
            && !drag.moved
        {
            let new_sel = match drag.target {
                HitTarget::Core => Some(HiveSelection::Core),
                HitTarget::Pod(id) => Some(HiveSelection::Pod(id)),
                HitTarget::Petal(id) => Some(HiveSelection::Petal(id)),
                HitTarget::Wire(id) => Some(HiveSelection::Wire(id)),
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

        // Pass 2: Bi-directional cubic Bezier conduits, glow halos, particles & port caustics
        {
            let mut p = ui.ctx.painter(ui.layer, clip);
            draw_all_conduits(&mut p, &wires, &state.wire_anims, state.camera.zoom, accent, state.anim_time);
        }

        // Pass 3 + 4: Refracting Liquid Glass Core, Endpoint Pods, & Subagent Petals ON TOP
        // of conduits (so glowing wires & packets refract through frosted glass rims!)
        let card_mat = hive_card_glass_material(glass_mat, accent, ui.ctx.theme.reduce_transparency);

        draw_center_core(
            ui,
            clip,
            viewport_center,
            card_mat,
            accent,
            state,
            live,
            agg,
        );

        draw_endpoint_pods(
            ui,
            clip,
            viewport_center,
            card_mat,
            accent,
            state,
            &wires,
        );

        draw_subagent_petals(
            ui,
            clip,
            viewport_center,
            card_mat,
            accent,
            state,
            &wires,
        );

        // Pass 5: Clickable mid-wire glass pills riding at t = 0.5 along every active curve
        draw_wire_pills(ui, clip, glass_mat, accent, &wires, state.camera.zoom);
    });

    // 6. Floating Top Liquid Glass HUD Bar (Order::Bar)
    let hud_action = draw_floating_hud_bar(
        ctx,
        hud_rect,
        glass_mat,
        accent,
        state,
        live,
        agg,
    );
    if hud_action != HiveAction::None {
        action = hud_action;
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
            state,
            live,
            agg,
        );
        if insp_action != HiveAction::None {
            action = insp_action;
        }
    }

    // 8. Schedule smooth 60fps repaint during activity/motion, ~20fps breathing at idle
    if needs_fast_repaint || state.drag.is_some() {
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
    camera: HiveCamera,
    accent: AccentPreset,
    has_active: bool,
    time: f32,
) {
    let corner = Corner::Radius(16.0);
    p.fill(area, corner, BG_BLACK);
    p.stroke(area, corner, 1.0, BORDER);

    // OLED dot grid tracking camera pan and zoom
    let base_spacing = 36.0_f32;
    let screen_step = base_spacing * camera.zoom;
    if screen_step >= 12.0 {
        let dot_alpha = ((screen_step - 12.0) / 22.0).clamp(0.0, 1.0) * HIVE_DOT_GRID.a;
        let dot_col = Color::white(dot_alpha);
        let dot_size = (1.7 * camera.zoom.sqrt()).clamp(1.2, 2.4);

        let top_left_w = camera.screen_to_world(area.min, viewport_center);
        let bot_right_w = camera.screen_to_world(area.max, viewport_center);

        let start_gx = (top_left_w.x / base_spacing).floor() as i32;
        let end_gx = (bot_right_w.x / base_spacing).ceil() as i32;
        let start_gy = (top_left_w.y / base_spacing).floor() as i32;
        let end_gy = (bot_right_w.y / base_spacing).ceil() as i32;

        // Guard dot count on ultra-wide viewports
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

    // Restrained radial glow directly behind Center Core so its glass rim catches light
    let core_screen = camera.world_to_screen(Vec2::ZERO, viewport_center);
    let breathe = 0.5 + 0.5 * (time * 1.4).sin();
    let aura_r = (140.0 + breathe * 18.0) * camera.zoom;
    let aura_col = if has_active {
        phase_primary_color(HivePhase::Streaming, accent)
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
// Pass 2: Bi-Directional Cubic Bezier Conduits & Glowing Light Packets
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
        let flash = anim.map(|a| a.flash_t).unwrap_or(0.0);
        let flash_err = anim.is_some_and(|a| a.flash_is_error);

        let base_col = phase_primary_color(w.phase, accent);
        let wire_col = if flash > 0.01 {
            let target = if flash_err { DOT_BAD } else { DOT_OK };
            base_col.lerp(target, (flash * 0.85).clamp(0.0, 1.0))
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

        let thickness_scale = if w.is_ring2 { 0.82 } else { 1.0 } * zoom.clamp(0.55, 1.5);
        let glow_w = 8.0 * thickness_scale * emphasis;
        let core_w = 2.2 * thickness_scale * emphasis;
        let filament_w = 0.9 * thickness_scale;

        let glow_alpha = (0.14 * emphasis + flash * 0.22) * w.alpha;
        let core_alpha = (0.58 * emphasis + flash * 0.30).clamp(0.0, 0.96) * w.alpha;
        let fil_alpha = (0.40 * emphasis + flash * 0.35).clamp(0.0, 0.90) * w.alpha;

        // Pre-sample cubic Bezier curve
        let mut pts = [Vec2::ZERO; BEZIER_SEGMENTS + 1];
        for (i, slot) in pts.iter_mut().enumerate() {
            let t = i as f32 / BEZIER_SEGMENTS as f32;
            *slot = cubic_bezier(w.p0_screen, w.p1_screen, w.p2_screen, w.p3_screen, t);
        }

        // Layer A: wide soft neon halo
        for seg in pts.windows(2) {
            p.line(seg[0], seg[1], glow_w, wire_col.alpha(glow_alpha));
        }

        // Layer B: crisp core conduit (with subtle violet harmonic shimmer when Thinking)
        for (idx, seg) in pts.windows(2).enumerate() {
            let seg_t = idx as f32 / BEZIER_SEGMENTS as f32;
            let shimmer = if w.phase == HivePhase::Thinking {
                0.75 + 0.35 * ((seg_t * 10.0 - time * 3.8).sin() * 0.5 + 0.5)
            } else {
                1.0
            };
            p.line(
                seg[0],
                seg[1],
                core_w,
                wire_col.alpha((core_alpha * shimmer).clamp(0.0, 0.98)),
            );
        }

        // Layer C: specular inner filament
        for seg in pts.windows(2) {
            p.line(
                seg[0],
                seg[1],
                filament_w,
                wire_col.lerp(Color::WHITE, 0.55).alpha(fil_alpha),
            );
        }

        // Port caustics right beneath the glass rims (so glass bends bright entry highlights!)
        let port_r = (6.5 * thickness_scale).clamp(3.0, 12.0);
        let port_glow = wire_col.alpha((0.55 + flash * 0.35).min(0.95) * w.alpha);
        for endpoint in [w.p0_screen, w.p3_screen] {
            p.shadow(
                Rect::from_center_size(endpoint, Vec2::splat(port_r * 2.0)),
                Corner::Capsule,
                port_r * 2.4,
                port_glow,
            );
            p.fill(
                Rect::from_center_size(endpoint, Vec2::splat(port_r * 0.95)),
                Corner::Capsule,
                wire_col.lerp(Color::WHITE, 0.65).alpha(0.85 * w.alpha),
            );
        }

        // Animated bi-directional glowing packets + comet tails
        if let Some(anim) = anim {
            for pt in &anim.particles {
                let pos = cubic_bezier(w.p0_screen, w.p1_screen, w.p2_screen, w.p3_screen, pt.t);
                let tail_t = (pt.t - pt.dir * 0.045).clamp(0.0, 1.0);
                let tail_pos =
                    cubic_bezier(w.p0_screen, w.p1_screen, w.p2_screen, w.p3_screen, tail_t);
                let edge_fade = (pt.t.min(1.0 - pt.t) * 8.0).clamp(0.15, 1.0) * w.alpha;
                let pulse = 1.0 + 0.14 * (time * 6.0 + pt.phase_offset).sin();
                let pr = pt.size * pulse * zoom.clamp(0.55, 1.45);
                let p_col = packet_color(w.phase, accent);

                // Soft comet tail
                p.line(tail_pos, pos, pr * 0.95, p_col.alpha(0.50 * edge_fade));
                // Bloom halo
                p.shadow(
                    Rect::from_center_size(pos, Vec2::splat(pr * 2.1)),
                    Corner::Capsule,
                    pr * 2.6,
                    p_col.alpha(0.62 * edge_fade),
                );
                // White-hot packet core
                p.fill(
                    Rect::from_center_size(pos, Vec2::splat(pr * 1.35)),
                    Corner::Capsule,
                    p_col.lerp(Color::WHITE, 0.72).alpha(0.96 * edge_fade),
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Pass 3 + 4A: Center Orchestrator Core (Liquid Glass Orb + Orbital Rings)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn draw_center_core(
    ui: &mut Ui,
    clip: Rect,
    viewport_center: Vec2,
    card_mat: Material,
    accent: AccentPreset,
    state: &HiveMindState,
    live: &LiveDataState,
    agg: FleetAggregate,
) {
    let z = state.camera.zoom;
    let core_rect = state
        .camera
        .world_rect_to_screen(Vec2::ZERO, CORE_SIZE, viewport_center);
    if !core_rect.expand(48.0).intersects(&clip) {
        return;
    }

    let is_active = agg.active_routes > 0
        || state.orchestrator.status.eq_ignore_ascii_case("active")
        || state.orchestrator.status.eq_ignore_ascii_case("orchestrating");
    let is_selected = state.selection == Some(HiveSelection::Core);
    let is_hovered = state.hovered == HitTarget::Core;

    let breathe = 0.5 + 0.5 * (state.anim_time * 1.5).sin();
    let corner = Corner::Radius((42.0 * z).clamp(16.0, 56.0));
    let core_id = ui.make_id("hive_core_glass");

    // Refracting Liquid Glass Core
    let mut g = Glass::new(core_rect, corner, card_mat).presence(1.0);
    if is_active || is_selected || is_hovered {
        let glow_pt = core_rect.center()
            + vec2(
                (state.anim_time * 0.8).cos() * core_rect.width() * 0.28,
                (state.anim_time * 0.8).sin() * core_rect.height() * 0.28,
            );
        let strength = if is_selected {
            0.55
        } else if is_active {
            0.28 + breathe * 0.14
        } else {
            0.22
        };
        g = g.glow(glow_pt, strength);
    }
    ui.ctx.prepare_glass(core_id, &mut g, false);
    {
        let mut p = ui.ctx.painter(ui.layer, clip);
        p.glass(&g);

        // Concentric breathing orbital shimmer rings via Painter::arc
        let c = core_rect.center();
        let base_r = core_rect.width() * 0.52;
        let ring_col = if is_active {
            phase_primary_color(HivePhase::Streaming, accent)
        } else {
            accent.accent_color()
        };
        let ring_sec = if accent.is_monochrome() {
            Color::hex(0x64D2FF)
        } else {
            accent.secondary_glow()
        };

        // Subtle full orbital track
        p.arc(
            c,
            base_r + 6.0 * z,
            (1.1 * z).max(0.75),
            0.0,
            TAU,
            Color::white(0.06),
            Color::white(0.06),
        );
        // Primary rotating shimmer arc
        let speed1 = if is_active { 0.85 } else { 0.34 };
        let start1 = (state.anim_time * speed1) % TAU;
        p.arc(
            c,
            base_r + 6.0 * z,
            (2.2 * z).max(1.2),
            start1,
            if is_active { 2.4 } else { 1.75 },
            ring_col.alpha(if is_active { 0.82 } else { 0.38 }),
            ring_col.alpha(0.02),
        );
        // Counter-rotating inner accent sweep
        let start2 = (TAU - (state.anim_time * (speed1 * 1.35)) % TAU) % TAU;
        p.arc(
            c,
            base_r + 12.0 * z,
            (1.4 * z).max(0.85),
            start2,
            1.45,
            ring_sec.alpha(if is_active { 0.58 } else { 0.22 }),
            ring_sec.alpha(0.01),
        );

        // Crisp border stroke
        let border_col = if is_selected {
            if accent.is_monochrome() {
                TEXT_PRIMARY.alpha(0.85)
            } else {
                accent.accent_color().alpha(0.90)
            }
        } else if is_hovered {
            BORDER_STRONG
        } else if is_active {
            ring_col.alpha(0.45)
        } else {
            BORDER
        };
        p.stroke(
            core_rect,
            corner,
            if is_selected { 1.8 } else { 1.1 },
            border_col,
        );
    }

    // Core Typography (clipped inside core bounds)
    let inner_clip = core_rect.shrink((8.0 * z).max(4.0)).intersect(clip);
    if !inner_clip.is_positive() || core_rect.width() < 54.0 {
        return;
    }

    let status_text = if is_active { "ORCHESTRATING" } else { "IDLE" };
    let status_col = if is_active { DOT_OK } else { DOT_IDLE };
    let name_text = truncate_chars(&state.orchestrator.name, 16);

    let online_nodes = count_online_nodes(live.snapshot.as_ref(), live.connected);
    let peer_count = live.hive_connected_peers.len();

    let sub_line = if let Some(ref goal) = state.orchestrator.goal
        && !goal.trim().is_empty()
        && is_active
    {
        truncate_chars(goal.trim(), 38)
    } else if peer_count > 0 {
        format!("{online_nodes} nodes online · {peer_count} peer{}", if peer_count == 1 { "" } else { "s" })
    } else {
        format!("{online_nodes} node{} online", if online_nodes == 1 { "" } else { "s" })
    };

    let footer_text = if agg.active_routes > 0 {
        format!(
            "{} route{} · {}",
            agg.active_routes,
            if agg.active_routes == 1 { "" } else { "s" },
            format_compact_tps(agg.aggregate_tps)
        )
    } else if agg.total_routes > 0 {
        format!("{} recent · ready", agg.total_routes)
    } else {
        "Listening on fleet".to_string()
    };

    let status_st = TextStyle::new((9.0 * z).clamp(7.5, 13.0))
        .weight(Weight::Semibold)
        .mono();
    let name_st = TextStyle::new((14.5 * z).clamp(10.0, 22.0)).weight(Weight::Bold);
    let sub_st = TextStyle::new((10.0 * z).clamp(8.0, 14.0))
        .wrap((core_rect.width() - 26.0 * z).max(40.0))
        .align(TextAlign::Center);
    let foot_st = TextStyle::new((10.0 * z).clamp(8.0, 14.0))
        .weight(Weight::Semibold)
        .mono();

    let status_lay = ui.layout_text(status_text, &status_st);
    let name_lay = ui.layout_text(&name_text, &name_st);
    let sub_lay = ui.layout_text(&sub_line, &sub_st);
    let foot_lay = ui.layout_text(&footer_text, &foot_st);

    let mut p = ui.ctx.painter(ui.layer, inner_clip);
    let cx = core_rect.center().x;

    // Status pill at top of Core
    let pill_w = status_lay.size.x + 20.0 * z;
    let pill_h = (18.0 * z).clamp(13.0, 24.0);
    let pill_y = core_rect.min.y + 18.0 * z;
    let pill_rect = Rect::from_center_size(vec2(cx, pill_y + pill_h * 0.5), vec2(pill_w, pill_h));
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
        vec2(dot_pos.x + 5.5 * z, pill_rect.center().y - status_lay.size.y * 0.5),
        &status_lay,
        if is_active { TEXT_PRIMARY } else { TEXT_SECONDARY },
    );

    // Orchestrator Name
    let name_y = pill_rect.max.y + 10.0 * z;
    p.text(vec2(cx - name_lay.size.x * 0.5, name_y), &name_lay, TEXT_PRIMARY);

    // Bottom metric readout (reserved strictly before goal snippet to guarantee zero overlap)
    let foot_y = core_rect.max.y - 22.0 * z - foot_lay.size.y * 0.5;
    let foot_col = if agg.active_routes > 0 {
        DOT_OK
    } else {
        TEXT_MUTED
    };

    // Goal snippet or quiet fleet heartbeat (clipped strictly above footer)
    let sub_y = name_y + name_lay.size.y + 5.0 * z;
    let sub_max_y = foot_y - 5.0 * z;
    if sub_max_y - sub_y >= 10.0 {
        let old_clip = p.clip;
        p.clip = Rect {
            min: vec2(inner_clip.min.x, sub_y),
            max: vec2(inner_clip.max.x, sub_max_y),
        }
        .intersect(inner_clip);
        p.text(vec2(cx - sub_lay.size.x * 0.5, sub_y), &sub_lay, TEXT_SECONDARY);
        p.clip = old_clip;
    }

    p.text(vec2(cx - foot_lay.size.x * 0.5, foot_y), &foot_lay, foot_col);
}

// ---------------------------------------------------------------------------
// Pass 3 + 4B: Ring 1 Endpoint Pods (Liquid Glass Cards + TPS Arc + Rolling Preview)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn draw_endpoint_pods(
    ui: &mut Ui,
    clip: Rect,
    viewport_center: Vec2,
    card_mat: Material,
    accent: AccentPreset,
    state: &HiveMindState,
    wires: &[ComputedWireGeom],
) {
    let z = state.camera.zoom;

    for pod in state.ordered_pods() {
        let presence = (ease_out_cubic(pod.spawn_t) * pod.fade_t).clamp(0.0, 1.0);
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

        let run = state.runs.get(&pod.primary_run_id);
        let phase = run.map(|r| r.phase).unwrap_or(HivePhase::Done);
        let tps = run.map(|r| r.decode_tps).unwrap_or(0.0);
        let tokens = run
            .map(|r| r.effective_completion_tokens() + r.reasoning_tokens)
            .unwrap_or(0);
        let phase_col = phase_primary_color(phase, accent);

        let is_selected = matches!(&state.selection, Some(HiveSelection::Pod(id)) if id == &pod.id);
        let is_hovered = matches!(&state.hovered, HitTarget::Pod(id) if id == &pod.id);

        // Count active/visible child petals budded from this endpoint pod
        let petal_count = state
            .petals
            .values()
            .filter(|pt| {
                pt.endpoint_id == pod.id
                    || matches!(&pt.parent, PetalParent::Pod(ep) if ep == &pod.id)
            })
            .count();

        // Entry port from Ring 1 wire drives the real Glass rim caustic glow!
        let entry_port = wires
            .iter()
            .find(|w| w.request_id == pod.primary_run_id)
            .map(|w| w.p3_screen)
            .unwrap_or_else(|| pod_rect.center());

        let corner = Corner::Radius((16.0 * z).clamp(8.0, 22.0));
        let pod_id = ui.make_id(("hive_pod_glass", &pod.id));
        let glow_strength = if is_selected {
            0.72
        } else if !phase.is_terminal() {
            0.46 + pod.flash_t * 0.35
        } else {
            0.14 + pod.flash_t * 0.40
        };

        let mut g = Glass::new(pod_rect, corner, card_mat)
            .presence(presence)
            .glow(entry_port, glow_strength);
        ui.ctx.prepare_glass(pod_id, &mut g, false);

        {
            let mut p = ui.ctx.painter(ui.layer, clip);
            p.opacity = presence;
            p.glass(&g);

            let stroke_col = if is_selected {
                if accent.is_monochrome() {
                    TEXT_PRIMARY.alpha(0.88)
                } else {
                    accent.accent_color().alpha(0.92)
                }
            } else if is_hovered {
                BORDER_STRONG
            } else if !phase.is_terminal() {
                phase_col.alpha(0.42 + pod.flash_t * 0.32)
            } else if phase == HivePhase::Error {
                DOT_BAD.alpha(0.55)
            } else {
                BORDER
            };
            p.stroke(
                pod_rect,
                corner,
                if is_selected { 1.75 } else { 1.05 },
                stroke_col,
            );
        }

        // Inner card content (clipped to pod bounds)
        let pad = (10.0 * z).clamp(4.0, 14.0);
        let inner = pod_rect.shrink(pad);
        let inner_clip = inner.intersect(clip);
        if !inner_clip.is_positive() || inner.width() < 56.0 {
            continue;
        }

        let node_badge = format!("[{}]", truncate_chars(&pod.node.to_ascii_uppercase(), 9));
        let model_label = truncate_chars(&pod.model, 17);
        let phase_label = phase.label();
        let tps_label = if tps > 0.0 {
            format_compact_tps(tps)
        } else if phase == HivePhase::Prompting {
            "prefill".to_string()
        } else {
            "—".to_string()
        };
        let tok_label = if tokens > 0 {
            format!("{tokens}t")
        } else {
            String::new()
        };
        let sub_badge = if petal_count > 0 {
            format!("+{petal_count} sub")
        } else {
            String::new()
        };

        let prev_font_sz = (9.4 * z).clamp(7.5, 12.5);
        let prev_cols = (((inner.width() - 12.0 * z) / (prev_font_sz * 0.62)).floor() as usize)
            .clamp(12, 32);
        let (preview_lines, preview_col) = run_rolling_preview(run, 3, prev_cols);

        let badge_st = TextStyle::new((9.0 * z).clamp(7.0, 12.0))
            .weight(Weight::Semibold)
            .mono();
        let title_st = TextStyle::new((11.5 * z).clamp(8.5, 16.0)).weight(Weight::Semibold);
        let phase_st = TextStyle::new((8.8 * z).clamp(7.0, 11.5))
            .weight(Weight::Semibold)
            .mono();
        let meta_st = TextStyle::new((9.2 * z).clamp(7.5, 12.5))
            .weight(Weight::Medium)
            .mono();
        let prev_st = TextStyle::new(prev_font_sz).mono();
        let arc_num_st = TextStyle::new((7.8 * z).clamp(6.5, 11.0))
            .weight(Weight::Bold)
            .mono();

        let node_lay = ui.layout_text(&node_badge, &badge_st);
        let model_lay = ui.layout_text(&model_label, &title_st);
        let phase_lay = ui.layout_text(phase_label, &phase_st);
        let tps_lay = ui.layout_text(&tps_label, &meta_st);
        let tok_lay = (!tok_label.is_empty()).then(|| ui.layout_text(&tok_label, &meta_st));
        let sub_lay = (!sub_badge.is_empty()).then(|| ui.layout_text(&sub_badge, &badge_st));
        let arc_txt = if tps >= 1.0 {
            format!("{tps:.0}")
        } else {
            String::new()
        };
        let arc_lay = (!arc_txt.is_empty()).then(|| ui.layout_text(&arc_txt, &arc_num_st));
        let prev_lays: Vec<_> = preview_lines
            .iter()
            .map(|l| ui.layout_text(l, &prev_st))
            .collect();

        let mut p = ui.ctx.painter(ui.layer, inner_clip);
        p.opacity = presence;

        // Top row: [node] badge + model name + GPU circular TPS/Phase Arc Ring on right
        let arc_r = (13.0 * z).clamp(8.0, 18.0);
        let arc_center = vec2(inner.max.x - arc_r - 1.0, inner.min.y + arc_r + 1.0);

        let nb_w = node_lay.size.x + 8.0 * z;
        let nb_h = (16.0 * z).clamp(11.0, 21.0);
        let nb_rect = Rect::from_min_size(vec2(inner.min.x, inner.min.y + 1.0), vec2(nb_w, nb_h));
        let b_col = backend_badge_color(pod.backend);
        p.fill(nb_rect, Corner::Radius(4.5 * z), BG_BLACK.alpha(0.75));
        p.stroke(nb_rect, Corner::Radius(4.5 * z), 1.0, b_col.alpha(0.55));
        p.text_centered(nb_rect, &node_lay, b_col.lerp(TEXT_PRIMARY, 0.45), 1.0);

        let model_x = nb_rect.max.x + 6.0 * z;
        let model_max_x = arc_center.x - arc_r - 6.0 * z;
        if model_max_x > model_x + 16.0 {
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

        // Circular GPU TPS / Phase Arc Ring
        draw_tps_phase_arc(
            &mut p,
            arc_center,
            arc_r,
            (2.6 * z).clamp(1.5, 3.6),
            phase,
            tps,
            phase_col,
            state.anim_time,
            arc_lay.as_ref(),
        );

        // Status row: phase pill + tok/s + token count + optional +N sub badge
        let row2_y = inner.min.y + (26.0 * z).max(nb_h + 6.0 * z);
        let ph_h = (16.5 * z).clamp(12.0, 21.0);
        let ph_w = phase_lay.size.x + 16.0 * z;
        let ph_rect = Rect::from_min_size(vec2(inner.min.x, row2_y), vec2(ph_w, ph_h));
        p.fill(ph_rect, Corner::Capsule, BG_BLACK.alpha(0.75));
        p.stroke(ph_rect, Corner::Capsule, 1.0, phase_col.alpha(0.55));
        let dot_c = vec2(ph_rect.min.x + 6.5 * z, ph_rect.center().y);
        p.fill(
            Rect::from_center_size(dot_c, Vec2::splat((5.0 * z).clamp(3.0, 6.5))),
            Corner::Capsule,
            phase_col,
        );
        p.text(
            vec2(dot_c.x + 4.8 * z, ph_rect.center().y - phase_lay.size.y * 0.5),
            &phase_lay,
            TEXT_PRIMARY,
        );

        let sub_reserved = sub_lay
            .as_ref()
            .map(|sl| sl.size.x + 14.0 * z)
            .unwrap_or(0.0);
        let row2_right_limit = inner.max.x - sub_reserved;
        let mut sx = ph_rect.max.x + 6.0 * z;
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
            let sr = Rect::from_min_size(vec2(inner.max.x - sw, row2_y), vec2(sw, ph_h));
            p.fill(sr, Corner::Capsule, SEMANTIC_PURPLE.alpha(0.24));
            p.stroke(sr, Corner::Capsule, 1.0, SEMANTIC_PURPLE.alpha(0.62));
            p.text_centered(sr, sl, HIVE_THINK_INK, 1.0);
        }

        // Rolling live preview panel (3-4 crisp lines)
        let prev_top = ph_rect.max.y + 6.0 * z;
        let prev_rect = Rect {
            min: vec2(inner.min.x, prev_top),
            max: inner.max,
        };
        if prev_rect.height() >= 16.0 {
            p.fill(prev_rect, Corner::Radius(7.0 * z), BG_CODE.alpha(0.72));
            p.stroke(prev_rect, Corner::Radius(7.0 * z), 1.0, BORDER_SUBTLE);

            let text_clip = prev_rect.shrink((4.0 * z).max(2.0)).intersect(inner_clip);
            if text_clip.is_positive() {
                p.clip = text_clip;
                let line_step = (12.6 * z).clamp(9.5, 16.5);
                let mut ly = text_clip.min.y + 1.0;
                for lay in &prev_lays {
                    if ly + 6.0 > text_clip.max.y {
                        break;
                    }
                    p.text(vec2(text_clip.min.x + 2.0, ly), lay, preview_col);
                    ly += line_step;
                }
            }
        }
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
    state: &HiveMindState,
    wires: &[ComputedWireGeom],
) {
    let z = state.camera.zoom;

    for petal in state.ordered_petals() {
        let presence = (ease_out_cubic(petal.spawn_t) * petal.fade_t).clamp(0.0, 1.0);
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

        let run = state.runs.get(&petal.request_id);
        let phase = run.map(|r| r.phase).unwrap_or(HivePhase::Done);
        let tps = run.map(|r| r.decode_tps).unwrap_or(0.0);
        let phase_col = phase_primary_color(phase, accent);

        let is_selected =
            matches!(&state.selection, Some(HiveSelection::Petal(id)) if id == &petal.request_id);
        let is_hovered =
            matches!(&state.hovered, HitTarget::Petal(id) if id == &petal.request_id);

        let entry_port = wires
            .iter()
            .find(|w| w.request_id == petal.request_id)
            .map(|w| w.p3_screen)
            .unwrap_or_else(|| petal_rect.center());

        let corner = Corner::Radius((13.0 * z).clamp(7.0, 18.0));
        let glass_id = ui.make_id(("hive_petal_glass", &petal.request_id));
        let glow_strength = if is_selected {
            0.68
        } else if !phase.is_terminal() {
            0.40 + petal.flash_t * 0.30
        } else {
            0.12 + petal.flash_t * 0.32
        };

        let mut g = Glass::new(petal_rect, corner, card_mat)
            .presence(presence)
            .glow(entry_port, glow_strength);
        ui.ctx.prepare_glass(glass_id, &mut g, false);

        {
            let mut p = ui.ctx.painter(ui.layer, clip);
            p.opacity = presence;
            p.glass(&g);

            let stroke_col = if is_selected {
                if accent.is_monochrome() {
                    TEXT_PRIMARY.alpha(0.88)
                } else {
                    accent.accent_color().alpha(0.92)
                }
            } else if is_hovered {
                BORDER_STRONG
            } else if !phase.is_terminal() {
                phase_col.alpha(0.46)
            } else {
                BORDER
            };
            p.stroke(
                petal_rect,
                corner,
                if is_selected { 1.6 } else { 1.0 },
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

        let mut p = ui.ctx.painter(ui.layer, inner_clip);
        p.opacity = presence;

        // Top row: phase dot + subagent badge + task tag + mini arc ring
        let mini_r = (8.0 * z).clamp(5.5, 11.0);
        let mini_c = vec2(inner.max.x - mini_r - 1.0, inner.min.y + mini_r + 1.0);
        draw_tps_phase_arc(
            &mut p,
            mini_c,
            mini_r,
            (2.0 * z).clamp(1.2, 2.8),
            phase,
            tps,
            phase_col,
            state.anim_time,
            None,
        );

        let row1_cy = mini_c.y;
        let dot_c = vec2(inner.min.x + 4.0 * z, row1_cy);
        p.fill(
            Rect::from_center_size(dot_c, Vec2::splat((5.5 * z).clamp(3.5, 7.0))),
            Corner::Capsule,
            phase_col,
        );
        let name_x = dot_c.x + 6.0 * z;
        p.text(
            vec2(name_x, row1_cy - badge_lay.size.y * 0.5),
            &badge_lay,
            TEXT_PRIMARY,
        );

        // Mid row: task tag + phase/tps
        let row2_y = inner.min.y + (19.0 * z).max(mini_r * 2.0 + 3.0 * z);
        let mut mx = inner.min.x;
        if let Some(ref tl) = task_lay {
            p.text(vec2(mx, row2_y), tl, HIVE_THINK_INK.alpha(0.9));
            mx += tl.size.x + 6.0 * z;
        }
        p.text(
            vec2(mx, row2_y),
            &tps_lay,
            if tps > 0.0 { DOT_OK } else { TEXT_SECONDARY },
        );

        // Bottom 2-line rolling preview
        let prev_top = row2_y + tps_lay.size.y + 4.0 * z;
        let prev_rect = Rect {
            min: vec2(inner.min.x, prev_top),
            max: inner.max,
        };
        if prev_rect.height() >= 12.0 {
            p.fill(prev_rect, Corner::Radius(5.5 * z), BG_CODE.alpha(0.70));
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
// Pass 5: Clickable Mid-Wire Glass Pills
// ---------------------------------------------------------------------------

fn draw_wire_pills(
    ui: &mut Ui,
    clip: Rect,
    glass_mat: Material,
    accent: AccentPreset,
    wires: &[ComputedWireGeom],
    zoom: f32,
) {
    if zoom < 0.48 {
        return;
    }
    let pill_mat = hive_pill_glass_material(glass_mat, ui.ctx.theme.reduce_transparency);
    let font_sz = (9.5 * zoom.clamp(0.76, 1.12)).clamp(7.8, 11.5);
    let st = TextStyle::new(font_sz).weight(Weight::Semibold).mono();

    for w in wires {
        if w.alpha <= 0.12 || !w.pill_rect.is_positive() || !w.pill_rect.intersects(&clip) {
            continue;
        }
        let col = phase_primary_color(w.phase, accent);
        let lay = ui.layout_text(&w.pill_label, &st);
        let id = ui.make_id(("hive_wire_pill", &w.request_id));
        let mut g = Glass::new(w.pill_rect, Corner::Capsule, pill_mat).presence(w.alpha);
        if w.is_selected || w.is_hovered {
            g = g.glow(w.pill_rect.center(), 0.55);
        }
        ui.ctx.prepare_glass(id, &mut g, false);

        let mut p = ui.ctx.painter(ui.layer, clip);
        p.opacity = w.alpha;
        p.glass(&g);

        let stroke = if w.is_selected {
            if accent.is_monochrome() {
                TEXT_PRIMARY.alpha(0.92)
            } else {
                accent.accent_color().alpha(0.95)
            }
        } else if w.is_hovered {
            BORDER_STRONG
        } else {
            col.alpha(0.45)
        };
        p.stroke(
            w.pill_rect,
            Corner::Capsule,
            if w.is_selected { 1.4 } else { 0.95 },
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
                    HIVE_OUTPUT_INK
                },
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Pass 6: Floating Top Liquid Glass HUD Bar (Order::Bar)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn draw_floating_hud_bar(
    ctx: &mut Context,
    hud_rect: Rect,
    glass_mat: Material,
    accent: AccentPreset,
    state: &mut HiveMindState,
    live: &LiveDataState,
    agg: FleetAggregate,
) -> HiveAction {
    let mut action = HiveAction::None;
    let mut trigger_pulse = false;
    let mut toggle_auto_focus = false;
    let mut cycle_cooldown = false;
    let mut trigger_fit = false;
    let mut trigger_arrange = false;
    let mut trigger_clear = false;

    let cd_label = format!("CD: {}", COOLDOWN_LABELS[state.cooldown_idx]);
    let peer_count = live.hive_connected_peers.len();

    Panel::new("hive_hud_glass", hud_rect)
        .corner(Corner::Radius(14.0))
        .material(glass_mat)
        .padding(0.0)
        .order(Order::Bar)
        .show(ctx, |ui| {
            let avail = ui.available();
            let side_pad = 12.0;
            let row_h = 30.0;
            let row_y = avail.center().y - row_h * 0.5;

            // Fixed-width right button strip so buttons never wrap or collide
            let pulse_w = 88.0;
            let af_w = 84.0;
            let cd_w = 72.0;
            let fit_w = 56.0;
            let arr_w = 92.0;
            let clr_w = 50.0;
            let gap = 6.0;
            let show_arrange = avail.width() >= 760.0;
            let show_autofocus = avail.width() >= 660.0;

            let mut right_w = pulse_w + gap + cd_w + gap + fit_w + gap + clr_w;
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

            // Left: Hive | Reader segmented toggle + live routes & peer badges
            ui.row_in_rect("hive_hud_left", left_rect, |ui| {
                ui.spacing = 0.0;
                if draw_hive_reader_toggle(ui, accent) {
                    action = HiveAction::SwitchToReader {
                        pinned_stream: None,
                    };
                }
                ui.space(10.0);

                if ui.available_width() > 96.0 {
                    if agg.active_routes > 0 {
                        let txt = format!(
                            "{} active · {}",
                            agg.active_routes,
                            format_compact_tps(agg.aggregate_tps)
                        );
                        draw_rfc_pill(ui, &txt, Some(DOT_OK), true);
                    } else if state.pods.is_empty() {
                        draw_rfc_pill(ui, "IDLE", Some(DOT_IDLE), false);
                    } else {
                        draw_rfc_pill(
                            ui,
                            &format!("{} node{}", state.pods.len(), if state.pods.len() == 1 { "" } else { "s" }),
                            Some(DOT_OK),
                            false,
                        );
                    }
                    ui.space(6.0);
                }

                if peer_count > 0 && ui.available_width() > 74.0 {
                    draw_rfc_pill(
                        ui,
                        &format!("{peer_count} peer{}", if peer_count == 1 { "" } else { "s" }),
                        Some(SEMANTIC_TEAL),
                        false,
                    );
                }
            });

            // Right: Test Pulse, Auto-Focus, Cooldown, Fit All, Auto-Arrange, Clear
            ui.row_in_rect("hive_hud_right", right_rect, |ui| {
                ui.spacing = 0.0;
                let pulse_dot = if accent.is_monochrome() {
                    DOT_OK
                } else {
                    accent.accent_color()
                };
                if hive_hud_button(
                    ui,
                    "Test Pulse",
                    Some(pulse_dot),
                    pulse_w,
                    true,
                    state.demo_sim.active,
                ) {
                    trigger_pulse = true;
                }
                ui.space(gap);

                if show_autofocus {
                    if hive_hud_button(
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

                if hive_hud_button(ui, &cd_label, None, cd_w, true, false) {
                    cycle_cooldown = true;
                }
                ui.space(gap);

                if hive_hud_button(ui, "Fit All", None, fit_w, true, false) {
                    trigger_fit = true;
                }
                ui.space(gap);

                if show_arrange {
                    if hive_hud_button(ui, "Auto-Arrange", None, arr_w, !state.pods.is_empty(), false)
                    {
                        trigger_arrange = true;
                    }
                    ui.space(gap);
                }

                let can_clear = !state.pods.is_empty() || !state.runs.is_empty();
                if hive_hud_button(ui, "Clear", None, clr_w, can_clear, false) {
                    trigger_clear = true;
                }
            });
        });

    if trigger_pulse {
        state.seed_demo_burst();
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
    if cycle_cooldown {
        state.cooldown_idx = (state.cooldown_idx + 1) % COOLDOWN_SECS.len();
        ctx.request_repaint();
    }
    if trigger_fit {
        state.fit_all(state.last_viewport_size);
        ctx.request_repaint();
    }
    if trigger_arrange {
        state.auto_arrange();
        ctx.request_repaint();
    }
    if trigger_clear {
        state.clear_topology();
        ctx.request_repaint();
    }

    action
}

// ---------------------------------------------------------------------------
// Pass 7: Three Rich Right-Side Liquid Glass Inspectors (Order::Bar)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn draw_right_inspector_panel(
    ctx: &mut Context,
    rect_area: Rect,
    glass_mat: Material,
    accent: AccentPreset,
    state: &mut HiveMindState,
    live: &LiveDataState,
    agg: FleetAggregate,
) -> HiveAction {
    let Some(active_sel) = state
        .selection
        .clone()
        .or_else(|| state.last_drawn_selection.clone())
    else {
        return HiveAction::None;
    };

    let mut action = HiveAction::None;
    let mut close_clicked = false;
    let mut focus_clicked = false;
    let mut next_selection: Option<HiveSelection> = None;
    let mut copy_payload: Option<String> = None;
    let mut pod_run_override: Option<(String, String)> = None;
    let mut next_stream_filter: Option<InspectorStreamFilter> = None;

    let mut panel_mat = glass_mat;
    panel_mat.tint = Some(BG_SURFACE.alpha(if ctx.theme.reduce_transparency {
        0.96
    } else {
        0.82
    }));

    Panel::new("hive_inspector_glass", rect_area)
        .corner(Corner::Radius(16.0))
        .material(panel_mat)
        .padding(14.0)
        .order(Order::Bar)
        .show(ctx, |ui| {
            // Common Inspector Header Row
            let (eyebrow, badge_col) = match &active_sel {
                HiveSelection::Core => ("ORCHESTRATOR", accent.accent_color()),
                HiveSelection::Wire(_) => ("ROUTE CONDUIT", SEMANTIC_TEAL),
                HiveSelection::Pod(_) => ("ENDPOINT NODE", DOT_OK),
                HiveSelection::Petal(_) => ("SUBAGENT WORKER", SEMANTIC_PURPLE),
            };

            let hdr_w = ui.available_width();
            let hdr_rect = ui.allocate(vec2(hdr_w, 28.0));
            ui.row_in_rect("hive_insp_hdr", hdr_rect, |ui| {
                ui.spacing = 0.0;
                draw_rfc_pill(ui, eyebrow, Some(badge_col), true);

                let btns_w = 60.0 + 6.0 + 28.0;
                let spacer = (ui.available_width() - btns_w).max(4.0);
                ui.space(spacer);

                if hive_hud_button(ui, "Focus", None, 60.0, true, false) {
                    focus_clicked = true;
                }
                ui.space(6.0);
                if hive_icon_close_button(ui) {
                    close_clicked = true;
                }
            });

            ui.space(8.0);
            ui.separator();
            ui.space(8.0);

            // Scrollable Inspector Body
            ScrollArea::new()
                .id("hive_inspector_scroll")
                .fade(10.0, 10.0)
                .show(ui, |ui| match &active_sel {
                    HiveSelection::Core => {
                        draw_core_inspector_body(
                            ui,
                            state,
                            live,
                            agg,
                            &mut next_selection,
                        );
                    }
                    HiveSelection::Wire(req_id) => {
                        draw_wire_inspector_body(
                            ui,
                            req_id,
                            accent,
                            state,
                            &mut next_selection,
                            &mut copy_payload,
                            &mut action,
                        );
                    }
                    HiveSelection::Pod(ep_id) => {
                        draw_endpoint_inspector_body(
                            ui,
                            ep_id,
                            None,
                            accent,
                            state,
                            live,
                            &mut next_selection,
                            &mut pod_run_override,
                            &mut next_stream_filter,
                            &mut focus_clicked,
                            &mut action,
                        );
                    }
                    HiveSelection::Petal(req_id) => {
                        let ep_id = state
                            .petals
                            .get(req_id)
                            .map(|p| p.endpoint_id.clone())
                            .or_else(|| state.runs.get(req_id).map(|r| r.endpoint_id.clone()))
                            .unwrap_or_default();
                        draw_endpoint_inspector_body(
                            ui,
                            &ep_id,
                            Some(req_id.as_str()),
                            accent,
                            state,
                            live,
                            &mut next_selection,
                            &mut pod_run_override,
                            &mut next_stream_filter,
                            &mut focus_clicked,
                            &mut action,
                        );
                    }
                });
        });

    if let Some((ep, rid)) = pod_run_override
        && let Some(pod) = state.pods.get_mut(&ep)
    {
        pod.selected_run_override = Some(rid);
    }
    if let Some(sf) = next_stream_filter {
        state.inspector_stream_filter = sf;
    }
    if let Some(text) = copy_payload {
        ctx.copy_text(text);
        ctx.toast(Some(Icon::Copy), "Copied dispatched prompt");
    }
    if let Some(sel) = next_selection {
        state.selection = Some(sel.clone());
        if state.auto_focus {
            state.focus_entity(&sel);
        }
        ctx.request_repaint();
    } else if focus_clicked {
        state.focus_entity(&active_sel);
        ctx.request_repaint();
    }
    if close_clicked {
        state.selection = None;
        ctx.request_repaint();
    }

    action
}

fn draw_core_inspector_body(
    ui: &mut Ui,
    state: &HiveMindState,
    live: &LiveDataState,
    agg: FleetAggregate,
    next_selection: &mut Option<HiveSelection>,
) {
    let is_active = agg.active_routes > 0
        || state.orchestrator.status.eq_ignore_ascii_case("active");

    ui.styled_text(
        &state.orchestrator.name,
        TextStyle::new(18.0).weight(Weight::Bold),
        TEXT_PRIMARY,
    );
    ui.space(6.0);

    ui.horizontal(|ui| {
        ui.spacing = 6.0;
        draw_rfc_pill(
            ui,
            if is_active { "ORCHESTRATING" } else { "IDLE" },
            Some(if is_active { DOT_OK } else { DOT_IDLE }),
            is_active,
        );
        if let Some(ref sid) = state.orchestrator.session_id {
            draw_rfc_pill(ui, &truncate_chars(sid, 18), None, false);
        }
    });

    if state.orchestrator.goal.is_some()
        || state.orchestrator.active_task.is_some()
        || state.orchestrator.detail.is_some()
    {
        ui.space(10.0);
        draw_recessed_card(ui, |ui| {
            if let Some(ref goal) = state.orchestrator.goal {
                ui.styled_text(
                    "CURRENT GOAL",
                    TextStyle::new(9.5).weight(Weight::Semibold).mono(),
                    TEXT_MUTED,
                );
                ui.space(3.0);
                ui.styled_text(goal, TextStyle::new(12.0), TEXT_PRIMARY);
            }
            if let Some(ref task) = state.orchestrator.active_task {
                ui.space(6.0);
                ui.styled_text(
                    "ACTIVE TASK",
                    TextStyle::new(9.5).weight(Weight::Semibold).mono(),
                    TEXT_MUTED,
                );
                ui.space(2.0);
                ui.styled_text(task, TextStyle::new(11.5).mono(), HIVE_OUTPUT_INK);
            }
            if let Some(ref detail) = state.orchestrator.detail {
                ui.space(4.0);
                ui.styled_text(detail, TextStyle::new(11.0), TEXT_SECONDARY);
            }
        });
    }

    // Connected Peer WS Badges + Online Fleet Nodes
    ui.space(10.0);
    let online_nodes = count_online_nodes(live.snapshot.as_ref(), live.connected);
    ui.horizontal(|ui| {
        ui.spacing = 6.0;
        draw_rfc_pill(
            ui,
            &format!("{online_nodes} node{} online", if online_nodes == 1 { "" } else { "s" }),
            Some(if online_nodes > 0 { DOT_OK } else { DOT_IDLE }),
            false,
        );
        for peer in live.hive_connected_peers.iter().take(3) {
            draw_rfc_pill(
                ui,
                &format!("WS {}", truncate_chars(peer, 12)),
                Some(SEMANTIC_TEAL),
                false,
            );
        }
    });

    // 4 Compact KPI Tiles (2x2 Grid)
    ui.space(12.0);
    let total_tok_str = format!(
        "{}/{}/{}",
        format_compact_count(agg.total_prompt_tokens),
        format_compact_count(agg.total_completion_tokens),
        format_compact_count(agg.total_reasoning_tokens),
    );
    let err_pct = agg.error_rate_pct();
    let err_str = format!("{err_pct:.1}%");

    ui.grid(2, 8.0, |ui, col| match col {
        0 => draw_inspector_kpi_tile(
            ui,
            "ACTIVE ROUTES",
            &format!("{} / {}", agg.active_routes, agg.total_routes),
            if agg.active_routes > 0 { DOT_OK } else { TEXT_PRIMARY },
        ),
        _ => draw_inspector_kpi_tile(
            ui,
            "FLEET SPEED",
            &format_tps(agg.aggregate_tps),
            if agg.aggregate_tps > 0.0 { DOT_OK } else { TEXT_SECONDARY },
        ),
    });
    ui.space(8.0);
    ui.grid(2, 8.0, |ui, col| match col {
        0 => draw_inspector_kpi_tile(ui, "TOKENS (IN/OUT/THK)", &total_tok_str, HIVE_OUTPUT_INK),
        _ => draw_inspector_kpi_tile(
            ui,
            "ERROR RATE",
            &err_str,
            if agg.error_count > 0 { DOT_BAD } else { DOT_OK },
        ),
    });

    // Scrollable Live Dispatch Feed
    ui.space(14.0);
    ui.styled_text(
        "LIVE DISPATCH FEED",
        TextStyle::new(10.0).weight(Weight::Semibold).mono(),
        TEXT_MUTED,
    );
    ui.space(6.0);

    let mut recent: Vec<&HiveRun> = state.runs.values().collect();
    recent.sort_by_key(|r| std::cmp::Reverse(r.order_idx));

    if recent.is_empty() {
        draw_recessed_card(ui, |ui| {
            ui.styled_text(
                "No routes dispatched yet. Stream requests through the daemon or click Test Pulse to preview.",
                TextStyle::new(11.5),
                TEXT_MUTED,
            );
        });
        return;
    }

    for run in recent.into_iter().take(16) {
        let w = ui.available_width();
        let row_h = 54.0;
        let resp = ui.allocate_response(vec2(w, row_h), Sense::Click);
        if resp.hovered {
            ui.ctx.cursor = Cursor::Pointer;
        }
        let ph_col = phase_primary_color(run.phase, AccentPreset::ProMonochrome);
        let head = format!(
            "[{}] {}",
            truncate_chars(&run.node, 10),
            truncate_chars(&run.model, 22)
        );
        let meta = format!(
            "{} · {}",
            run.phase.label(),
            if run.decode_tps > 0.0 {
                format_compact_tps(run.decode_tps)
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
        let meta_lay = ui.layout_text(&meta, &TextStyle::new(10.0).weight(Weight::Medium).mono());
        let snip_lay = ui.layout_text(&snippet, &TextStyle::new(10.5));

        {
            let mut p = ui.painter();
            let bg = if resp.hovered { BG_ACTIVE } else { BG_CODE.alpha(0.82) };
            let border = if resp.hovered { BORDER_STRONG } else { BORDER_SUBTLE };
            p.fill(resp.rect, 9.0, bg);
            p.stroke(resp.rect, 9.0, 1.0, border);
            let dot_c = vec2(resp.rect.min.x + 12.0, resp.rect.min.y + 15.0);
            p.fill(
                Rect::from_center_size(dot_c, Vec2::splat(6.0)),
                Corner::Capsule,
                ph_col,
            );
            p.text(vec2(resp.rect.min.x + 21.0, resp.rect.min.y + 8.0), &head_lay, TEXT_PRIMARY);
            p.text(
                vec2(resp.rect.max.x - 10.0 - meta_lay.size.x, resp.rect.min.y + 9.0),
                &meta_lay,
                if run.phase == HivePhase::Error {
                    DOT_BAD
                } else {
                    TEXT_SECONDARY
                },
            );
            p.text(
                vec2(resp.rect.min.x + 12.0, resp.rect.min.y + 30.0),
                &snip_lay,
                TEXT_MUTED,
            );
        }

        if resp.clicked() {
            // Select Wire if visible, else Pod
            let wire_exists = state.petals.contains_key(&run.request_id)
                || state.pods.values().any(|p| p.primary_run_id == run.request_id);
            if wire_exists {
                *next_selection = Some(HiveSelection::Wire(run.request_id.clone()));
            } else if state.pods.contains_key(&run.endpoint_id) {
                *next_selection = Some(HiveSelection::Pod(run.endpoint_id.clone()));
            }
        }
        ui.space(6.0);
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_wire_inspector_body(
    ui: &mut Ui,
    req_id: &str,
    accent: AccentPreset,
    state: &HiveMindState,
    next_selection: &mut Option<HiveSelection>,
    copy_payload: &mut Option<String>,
    action: &mut HiveAction,
) {
    let Some(run) = state.runs.get(req_id) else {
        ui.styled_text("Route has expired.", TextStyle::new(12.0), TEXT_MUTED);
        return;
    };

    let ph_col = phase_primary_color(run.phase, accent);

    // Visual Breadcrumb: Orchestrator -> [node] model (-> Subagent if Ring 2)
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
        ui.styled_text(
            "ROUTE BREADCRUMB",
            TextStyle::new(9.5).weight(Weight::Semibold).mono(),
            TEXT_MUTED,
        );
        ui.space(4.0);
        ui.styled_text(&crumb, TextStyle::new(12.0).weight(Weight::Semibold), TEXT_PRIMARY);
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
                HIVE_THINK_INK.alpha(0.85),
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
            ui.styled_text(reason, TextStyle::new(11.5), HIVE_OUTPUT_INK);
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
            &format_tps(run.decode_tps),
            if run.decode_tps > 0.0 { DOT_OK } else { TEXT_SECONDARY },
        ),
        _ => draw_inspector_kpi_tile(ui, "TTFT", &ttft_str, HIVE_TOOL_INK),
    });
    ui.space(8.0);
    ui.grid(2, 8.0, |ui, col| match col {
        0 => draw_inspector_kpi_tile(ui, "LATENCY", &lat_str, TEXT_PRIMARY),
        _ => draw_inspector_kpi_tile(ui, "TOKENS", &tok_str, HIVE_OUTPUT_INK),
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

    // Dispatched Prompt Card (System + User Prompt)
    ui.space(12.0);
    let full_prompt_for_copy = match &run.system_preview {
        Some(sys) if !sys.is_empty() => format!("[SYSTEM]\n{sys}\n\n[PROMPT]\n{}", run.prompt_preview),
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
            let right_w = 56.0;
            let sp = (ui.available_width() - right_w).max(4.0);
            ui.space(sp);
            if hive_hud_button(
                ui,
                "Copy",
                None,
                right_w,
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
                HIVE_THINK_INK,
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
                HIVE_OUTPUT_INK,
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

    // Footer actions: Inspect Target Pod/Petal + View in Traces
    ui.space(12.0);
    let btn_w = ((ui.available_width() - 8.0) * 0.5).max(100.0);
    ui.horizontal(|ui| {
        ui.spacing = 8.0;
        let target_label = if run.is_petal {
            "Inspect Subagent"
        } else {
            "Inspect Endpoint"
        };
        if hive_hud_button(ui, target_label, Some(DOT_OK), btn_w, true, false) {
            if run.is_petal && state.petals.contains_key(req_id) {
                *next_selection = Some(HiveSelection::Petal(req_id.to_string()));
            } else if state.pods.contains_key(&run.endpoint_id) {
                *next_selection = Some(HiveSelection::Pod(run.endpoint_id.clone()));
            }
        }
        let has_trace = run.trace_id.is_some();
        if hive_hud_button(ui, "View in Traces", Some(SEMANTIC_BLUE), btn_w, has_trace, has_trace)
            && let Some(ref tid) = run.trace_id
        {
            *action = HiveAction::JumpToTrace {
                trace_id: tid.clone(),
            };
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn draw_endpoint_inspector_body(
    ui: &mut Ui,
    ep_id: &str,
    forced_run_id: Option<&str>,
    accent: AccentPreset,
    state: &HiveMindState,
    live: &LiveDataState,
    next_selection: &mut Option<HiveSelection>,
    pod_run_override: &mut Option<(String, String)>,
    next_stream_filter: &mut Option<InspectorStreamFilter>,
    focus_clicked: &mut bool,
    action: &mut HiveAction,
) {
    let pod = state.pods.get(ep_id);
    let active_req_id = if let Some(forced) = forced_run_id {
        forced.to_string()
    } else if let Some(p) = pod {
        p.selected_run_override
            .as_ref()
            .filter(|rid| state.runs.contains_key(*rid))
            .cloned()
            .unwrap_or_else(|| p.primary_run_id.clone())
    } else {
        String::new()
    };

    let Some(run) = state.runs.get(&active_req_id) else {
        ui.styled_text("No active run on this endpoint.", TextStyle::new(12.0), TEXT_MUTED);
        return;
    };

    let ph_col = phase_primary_color(run.phase, accent);
    let node_ping = lookup_node_health_summary(&run.node, live.snapshot.as_ref(), live.connected);

    // Header: [node] badge + backend + live node ping/status
    ui.horizontal(|ui| {
        ui.spacing = 6.0;
        draw_rfc_pill(
            ui,
            &format!("[{}]", run.node),
            Some(backend_badge_color(run.backend)),
            true,
        );
        draw_rfc_pill(ui, backend_short_label(run.backend), None, false);
        draw_rfc_pill(ui, &node_ping.0, Some(node_ping.1), false);
    });

    ui.space(8.0);
    ui.styled_text(
        &run.model,
        TextStyle::new(15.5).weight(Weight::Bold),
        TEXT_PRIMARY,
    );
    if let Some(ref ag) = run.agent_name {
        ui.space(2.0);
        ui.styled_text(
            &format!("Agent: {ag}"),
            TextStyle::new(11.0).mono(),
            HIVE_THINK_INK,
        );
    }

    // Concurrent Run Selector Pills (when multiple runs share this endpoint)
    if let Some(p) = pod
        && p.run_ids.len() > 1
        && forced_run_id.is_none()
    {
        ui.space(8.0);
        ui.styled_text(
            "CONCURRENT RUNS ON ENDPOINT",
            TextStyle::new(9.5).weight(Weight::Semibold).mono(),
            TEXT_MUTED,
        );
        ui.space(4.0);
        ui.horizontal(|ui| {
            ui.spacing = 6.0;
            for (idx, rid) in p.run_ids.iter().rev().take(4).enumerate() {
                let lbl = state
                    .runs
                    .get(rid)
                    .and_then(|r| r.agent_name.as_deref())
                    .map(|s| truncate_chars(s, 10))
                    .unwrap_or_else(|| format!("#{}", p.run_ids.len() - idx));
                let is_cur = *rid == active_req_id;
                let r_dot = state
                    .runs
                    .get(rid)
                    .map(|r| phase_primary_color(r.phase, accent));
                let pw = ((lbl.chars().count() as f32) * 7.0 + 24.0).clamp(48.0, 96.0);
                if hive_hud_button(ui, &lbl, r_dot, pw, true, is_cur) {
                    *pod_run_override = Some((ep_id.to_string(), rid.clone()));
                }
            }
        });
    }

    // Phase & Live Speed/Tokens Summary
    ui.space(10.0);
    ui.grid(2, 8.0, |ui, col| match col {
        0 => draw_inspector_kpi_tile(
            ui,
            "PHASE & SPEED",
            &format!("{} · {}", run.phase.label(), format_compact_tps(run.decode_tps)),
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
            HIVE_OUTPUT_INK,
        ),
    });

    // Stream Mode Filter Tabs (Split | <think> | Output)
    ui.space(10.0);
    ui.horizontal(|ui| {
        ui.spacing = 6.0;
        let cur = state.inspector_stream_filter;
        if hive_hud_button(ui, "Split", None, 62.0, true, cur == InspectorStreamFilter::Split) {
            *next_stream_filter = Some(InspectorStreamFilter::Split);
        }
        if hive_hud_button(
            ui,
            "<think>",
            Some(SEMANTIC_PURPLE),
            78.0,
            true,
            cur == InspectorStreamFilter::Thinking,
        ) {
            *next_stream_filter = Some(InspectorStreamFilter::Thinking);
        }
        if hive_hud_button(
            ui,
            "Output",
            Some(DOT_OK),
            74.0,
            true,
            cur == InspectorStreamFilter::Output,
        ) {
            *next_stream_filter = Some(InspectorStreamFilter::Output);
        }
    });

    let show_think = matches!(
        state.inspector_stream_filter,
        InspectorStreamFilter::Split | InspectorStreamFilter::Thinking
    );
    let show_out = matches!(
        state.inspector_stream_filter,
        InspectorStreamFilter::Split | InspectorStreamFilter::Output
    );

    // Live <think> Reasoning Reader Card
    if show_think && (!run.thinking_buf.is_empty() || state.inspector_stream_filter == InspectorStreamFilter::Thinking) {
        ui.space(8.0);
        draw_tinted_card(ui, SEMANTIC_PURPLE, |ui| {
            ui.styled_text(
                "<think> REASONING",
                TextStyle::new(9.5).weight(Weight::Semibold).mono(),
                HIVE_THINK_INK,
            );
            ui.space(4.0);
            if run.thinking_buf.trim().is_empty() {
                ui.styled_text("No reasoning tokens emitted yet.", TextStyle::new(11.0), TEXT_MUTED);
            } else {
                ui.styled_text(
                    tail_str(&run.thinking_buf, 2200),
                    TextStyle::new(11.2).mono(),
                    HIVE_THINK_INK.lerp(TEXT_PRIMARY, 0.25),
                );
            }
        });
    }

    // Live Tool Calls Card (shown whenever tool tokens exist)
    if !run.tool_buf.trim().is_empty() {
        ui.space(8.0);
        draw_tinted_card(ui, SEMANTIC_TEAL, |ui| {
            ui.styled_text(
                "TOOL CALL STREAM",
                TextStyle::new(9.5).weight(Weight::Semibold).mono(),
                HIVE_TOOL_INK,
            );
            ui.space(4.0);
            ui.styled_text(
                tail_str(&run.tool_buf, 1200),
                TextStyle::new(11.0).mono(),
                HIVE_TOOL_INK,
            );
        });
    }

    // Live Output Reader Card
    if show_out {
        ui.space(8.0);
        draw_recessed_card(ui, |ui| {
            ui.styled_text(
                "LIVE OUTPUT STREAM",
                TextStyle::new(9.5).weight(Weight::Semibold).mono(),
                DOT_OK,
            );
            ui.space(4.0);
            if run.output_buf.trim().is_empty() {
                let placeholder = match run.phase {
                    HivePhase::Prompting => "Prefilling dispatched prompt…",
                    HivePhase::Thinking => "Reasoning in <think> phase…",
                    HivePhase::ToolCalling => "Executing tool call…",
                    HivePhase::Error => run.error.as_deref().unwrap_or("Request failed."),
                    _ => "Waiting for output tokens…",
                };
                ui.styled_text(placeholder, TextStyle::new(11.5), TEXT_MUTED);
            } else {
                ui.styled_text(
                    tail_str(&run.output_buf, 2800),
                    TextStyle::new(11.5).mono(),
                    HIVE_OUTPUT_INK,
                );
            }
        });
    }

    // Footer Action Buttons: Open Full Reader + Inspect Wire + Focus Node
    ui.space(12.0);
    let full_w = ui.available_width();
    if hive_hud_button(ui, "Open Full Reader", Some(DOT_OK), full_w, true, true) {
        *action = HiveAction::SwitchToReader {
            pinned_stream: Some(run.request_id.clone()),
        };
    }
    ui.space(6.0);
    let half_w = ((full_w - 6.0) * 0.5).max(80.0);
    ui.horizontal(|ui| {
        ui.spacing = 6.0;
        if hive_hud_button(ui, "Inspect Wire", Some(SEMANTIC_TEAL), half_w, true, false) {
            *next_selection = Some(HiveSelection::Wire(run.request_id.clone()));
        }
        if hive_hud_button(ui, "Focus Node", None, half_w, true, false) {
            *focus_clicked = true;
        }
    });
}

// ---------------------------------------------------------------------------
// Reusable Glass & Inspector UI Primitives
// ---------------------------------------------------------------------------

fn draw_hive_reader_toggle(ui: &mut Ui, accent: AccentPreset) -> bool {
    let w = 128.0;
    let h = 28.0;
    let container = ui.allocate(vec2(w, h));
    let pad = 3.0;
    let half_w = (w - pad * 2.0 - 2.0) * 0.5;
    let hive_rect = rect(container.min.x + pad, container.min.y + pad, half_w, h - pad * 2.0);
    let reader_rect = rect(hive_rect.max.x + 2.0, container.min.y + pad, half_w, h - pad * 2.0);

    let reader_id = ui.make_id("hive_toggle_reader");
    let reader_resp = ui.interact(reader_id, reader_rect, Sense::Click);
    if reader_resp.hovered {
        ui.ctx.cursor = Cursor::Pointer;
    }

    let hive_lay = ui.layout_text("Hive", &TextStyle::new(11.5).weight(Weight::Semibold));
    let reader_lay = ui.layout_text("Reader", &TextStyle::new(11.5).weight(Weight::Medium));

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
    p.fill(hive_rect, 6.0, active_fill);
    p.stroke(hive_rect, 6.0, 1.0, active_stroke);
    p.text_centered(hive_rect, &hive_lay, TEXT_PRIMARY, 1.0);

    if reader_resp.hovered {
        p.fill(reader_rect, 6.0, Color::white(0.06));
    }
    p.text_centered(
        reader_rect,
        &reader_lay,
        if reader_resp.hovered {
            TEXT_PRIMARY
        } else {
            TEXT_SECONDARY
        },
        1.0,
    );

    reader_resp.clicked()
}

fn hive_hud_button(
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

fn hive_icon_close_button(ui: &mut Ui) -> bool {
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
    p.fill(r, 9.0, BG_CODE.alpha(0.84));
    p.stroke(r, 9.0, 1.0, BORDER_SUBTLE);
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
        p.fill(bg_rect, 10.0, BG_CODE.alpha(0.84));
        p.stroke(bg_rect, 10.0, 1.0, BORDER_SUBTLE);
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
        let mut p = ui.painter();
        p.fill(bg_rect, 10.0, BG_CODE.lerp(tint, 0.08).alpha(0.88));
        p.stroke(bg_rect, 10.0, 1.0, tint.alpha(0.36));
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

#[allow(clippy::too_many_arguments)]
fn draw_tps_phase_arc(
    p: &mut Painter<'_>,
    center: Vec2,
    radius: f32,
    width: f32,
    phase: HivePhase,
    tps: f64,
    color: Color,
    time: f32,
    center_text: Option<&std::rc::Rc<rust_glass::text::TextLayout>>,
) {
    // Background track
    p.arc(
        center,
        radius,
        width,
        0.0,
        TAU,
        Color::white(0.08),
        Color::white(0.08),
    );

    match phase {
        HivePhase::Prompting => {
            let start = (time * 3.4) % TAU;
            p.arc(center, radius, width, start, 1.9, color, color.alpha(0.15));
        }
        HivePhase::Thinking => {
            let start = (time * 1.9) % TAU;
            p.arc(
                center,
                radius,
                width,
                start,
                2.5,
                color,
                HIVE_THINK_INK.alpha(0.25),
            );
        }
        HivePhase::Streaming | HivePhase::ToolCalling => {
            let frac = (tps as f32 / 160.0).clamp(0.20, 1.0);
            let start = -FRAC_PI_2;
            let sweep = frac * TAU;
            p.arc(
                center,
                radius,
                width,
                start,
                sweep,
                color.lerp(Color::WHITE, 0.2),
                color,
            );
        }
        HivePhase::Done => {
            p.arc(
                center,
                radius,
                width,
                -FRAC_PI_2,
                TAU,
                DOT_OK.alpha(0.65),
                DOT_OK.alpha(0.65),
            );
        }
        HivePhase::Error => {
            p.arc(
                center,
                radius,
                width,
                -FRAC_PI_2,
                TAU,
                DOT_BAD.alpha(0.85),
                DOT_BAD.alpha(0.85),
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
            Rect::from_center_size(center, Vec2::splat((radius * 0.36).max(2.4))),
            Corner::Capsule,
            color,
        );
    }
}

// ---------------------------------------------------------------------------
// Geometry, Color, Material & Text Helpers
// ---------------------------------------------------------------------------

fn hive_card_glass_material(
    base: Material,
    accent: AccentPreset,
    reduce_transparency: bool,
) -> Material {
    let mut m = base;
    m.refraction = 16.0;
    m.depth = 13.0;
    m.outer_refraction = 2.5;
    m.outer_depth = 3.5;
    m.shadow = 0.42;
    m.shadow_radius = 20.0;
    m.shadow_y = 8.0;
    m.inner_glow = 0.16;
    m.light_spill = 0.22;
    if reduce_transparency {
        m.tint = Some(BG_SURFACE.alpha(0.95));
    } else {
        m.blur = base.blur.clamp(12.0, 26.0);
        m.rim = 0.52;
        m.rim_base = 0.30;
        m.tint = Some(BG_SURFACE.alpha(if accent.is_monochrome() {
            0.76
        } else {
            0.70
        }));
    }
    m
}

fn hive_pill_glass_material(base: Material, reduce_transparency: bool) -> Material {
    let mut m = base;
    m.refraction = 10.0;
    m.depth = 7.0;
    m.shadow = 0.32;
    m.shadow_radius = 10.0;
    m.shadow_y = 3.0;
    m.rim = 0.48;
    m.rim_base = 0.28;
    if reduce_transparency {
        m.tint = Some(BG_ELEVATED.alpha(0.95));
    } else {
        m.blur = 10.0;
        m.tint = Some(BG_ELEVATED.alpha(0.80));
    }
    m
}

fn phase_primary_color(phase: HivePhase, accent: AccentPreset) -> Color {
    match phase {
        HivePhase::Prompting => match accent {
            AccentPreset::ProMonochrome => SEMANTIC_TEAL,
            AccentPreset::AppleBlue => SEMANTIC_BLUE.lerp(SEMANTIC_TEAL, 0.45),
            AccentPreset::NocturnalAmber => SEMANTIC_AMBER,
            AccentPreset::NocturnalCrimson => DOT_WARN,
        },
        HivePhase::Thinking => SEMANTIC_PURPLE,
        HivePhase::Streaming => DOT_OK,
        HivePhase::ToolCalling => SEMANTIC_TEAL,
        HivePhase::Done => DOT_OK.alpha(0.75),
        HivePhase::Error => DOT_BAD,
    }
}

fn packet_color(phase: HivePhase, accent: AccentPreset) -> Color {
    match phase {
        HivePhase::Prompting => phase_primary_color(phase, accent).lerp(Color::WHITE, 0.2),
        HivePhase::Thinking => HIVE_THINK_INK,
        HivePhase::Streaming => DOT_OK.lerp(Color::WHITE, 0.25),
        HivePhase::ToolCalling => HIVE_TOOL_INK,
        HivePhase::Done => DOT_OK,
        HivePhase::Error => DOT_BAD,
    }
}

fn endpoint_key(node: &str, model: &str) -> String {
    format!(
        "{}::{}",
        node.trim().to_ascii_lowercase(),
        model.trim()
    )
}

fn ring1_angle(index: usize, count: usize) -> f32 {
    match count {
        0 | 1 => -0.22,
        2 => if index == 0 { PI } else { 0.0 },
        3 => -FRAC_PI_2 + (index as f32) * (TAU / 3.0),
        _ => -FRAC_PI_2 + (PI / count as f32) + (index as f32) * (TAU / count as f32),
    }
}

fn ease_out_cubic(t: f32) -> f32 {
    let u = 1.0 - t.clamp(0.0, 1.0);
    1.0 - u * u * u
}

/// Computes exact ray-boundary intersection point and outward normal on a card rect.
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
    // Blend box normal with radial direction for silky organic curve departure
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

fn format_wire_pill_label(run: Option<&HiveRun>) -> String {
    let Some(r) = run else {
        return "idle".to_string();
    };
    let prefix = r
        .task_type
        .as_deref()
        .filter(|s| !s.is_empty())
        .map(|s| truncate_chars(s, 8));

    match r.phase {
        HivePhase::Prompting => match prefix {
            Some(p) => format!("{p} · prompt…"),
            None => "prompting…".to_string(),
        },
        HivePhase::Thinking => match prefix {
            Some(p) if r.decode_tps > 0.0 => format!("{p} · think {:.0}", r.decode_tps),
            Some(p) => format!("{p} · think…"),
            None => "thinking…".to_string(),
        },
        HivePhase::Streaming => {
            let spd = format_compact_tps(r.decode_tps);
            match prefix {
                Some(p) => format!("{p} · {spd}"),
                None => spd,
            }
        }
        HivePhase::ToolCalling => match prefix {
            Some(p) => format!("{p} · tool"),
            None => "tool call".to_string(),
        },
        HivePhase::Done => {
            let secs = r.effective_latency_ms() / 1000.0;
            if secs >= 0.1 {
                format!("done · {secs:.1}s")
            } else {
                "done".to_string()
            }
        }
        HivePhase::Error => {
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
    snapshot: Option<&DashboardSnapshot>,
    connected: bool,
) -> (String, Color) {
    if let Some(snap) = snapshot {
        if node.eq_ignore_ascii_case("local") {
            let online = connected || snap.backends.values().any(|b| b.online);
            let total = snap.headroom.total_gpu_pool_gb;
            let used = (total - snap.headroom.available_gpu_pool_gb).max(0.0);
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
    run: Option<&HiveRun>,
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
            extract_rolling_lines(err, max_lines, max_chars_per_line),
            DOT_BAD,
        );
    }
    match r.phase {
        HivePhase::Thinking => {
            if !r.thinking_buf.trim().is_empty() {
                return (
                    extract_rolling_lines(&r.thinking_buf, max_lines, max_chars_per_line),
                    HIVE_THINK_INK,
                );
            }
        }
        HivePhase::ToolCalling => {
            if !r.tool_buf.trim().is_empty() {
                return (
                    extract_rolling_lines(&r.tool_buf, max_lines, max_chars_per_line),
                    HIVE_TOOL_INK,
                );
            }
        }
        HivePhase::Prompting => {
            if !r.prompt_preview.trim().is_empty() {
                return (
                    extract_rolling_lines(&r.prompt_preview, max_lines, max_chars_per_line),
                    TEXT_SECONDARY,
                );
            }
            return (vec!["Dispatching prompt…".to_string()], TEXT_SECONDARY);
        }
        HivePhase::Streaming | HivePhase::Done | HivePhase::Error => {}
    }

    if !r.output_buf.trim().is_empty() {
        return (
            extract_rolling_lines(&r.output_buf, max_lines, max_chars_per_line),
            HIVE_OUTPUT_INK,
        );
    }
    if !r.thinking_buf.trim().is_empty() {
        return (
            extract_rolling_lines(&r.thinking_buf, max_lines, max_chars_per_line),
            HIVE_THINK_INK,
        );
    }
    if !r.tool_buf.trim().is_empty() {
        return (
            extract_rolling_lines(&r.tool_buf, max_lines, max_chars_per_line),
            HIVE_TOOL_INK,
        );
    }
    if !r.prompt_preview.trim().is_empty() {
        return (
            extract_rolling_lines(&r.prompt_preview, max_lines, max_chars_per_line),
            TEXT_SECONDARY,
        );
    }
    (vec![truncate_utf8(r.phase.label(), 24)], TEXT_MUTED)
}

fn extract_rolling_lines(text: &str, max_lines: usize, max_chars: usize) -> Vec<String> {
    if max_lines == 0 || max_chars == 0 {
        return Vec::new();
    }
    let tail = tail_str(text, 1024);
    let mut wrapped: Vec<String> = Vec::new();

    for raw in tail.lines() {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut cur = String::new();
        let mut cur_len = 0usize;
        for word in trimmed.split_whitespace() {
            let wlen = word.chars().count();
            if cur_len > 0 && cur_len + 1 + wlen <= max_chars {
                cur.push(' ');
                cur.push_str(word);
                cur_len += 1 + wlen;
            } else if cur_len == 0 && wlen <= max_chars {
                cur.push_str(word);
                cur_len = wlen;
            } else {
                if !cur.is_empty() {
                    wrapped.push(std::mem::take(&mut cur));
                    cur_len = 0;
                }
                if wlen <= max_chars {
                    cur.push_str(word);
                    cur_len = wlen;
                } else {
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
        if !cur.is_empty() {
            wrapped.push(cur);
        }
    }

    if wrapped.len() > max_lines {
        wrapped.split_off(wrapped.len() - max_lines)
    } else if wrapped.is_empty() {
        vec!["…".to_string()]
    } else {
        wrapped
    }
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
    ) -> HiveEvent {
        HiveEvent::Dispatch {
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
    fn ingests_full_hive_event_lifecycle_ok_and_error() {
        let mut state = HiveMindState::default();

        state.ingest_event(&HiveEvent::OrchestratorPulse {
            ts_ms: 100,
            orchestrator: "Claude Code".to_string(),
            goal: Some("Verify telemetry".to_string()),
            status: "active".to_string(),
            active_task: Some("hive_mind.rs".to_string()),
            detail: None,
            session_id: Some("sess-1".to_string()),
        });
        assert_eq!(state.orchestrator.name, "Claude Code");
        assert_eq!(state.orchestrator.goal.as_deref(), Some("Verify telemetry"));

        // Run 1: Dispatch -> Thinking -> Output -> Complete(ok)
        state.ingest_event(&sample_dispatch("r1", "local", "ModelA", None, None));
        assert_eq!(state.pods.len(), 1);
        assert_eq!(state.runs["r1"].phase, HivePhase::Prompting);

        state.ingest_event(&HiveEvent::Token {
            ts_ms: 140,
            request_id: "r1".to_string(),
            correlation_id: None,
            node: "local".to_string(),
            model: "ModelA".to_string(),
            token_kind: HiveTokenKind::Thinking,
            text: "analyzing edges...".to_string(),
            decode_tps: 64.0,
        });
        assert_eq!(state.runs["r1"].phase, HivePhase::Thinking);
        assert!(state.runs["r1"].thinking_buf.contains("analyzing edges"));

        state.ingest_event(&HiveEvent::Token {
            ts_ms: 190,
            request_id: "r1".to_string(),
            correlation_id: None,
            node: "local".to_string(),
            model: "ModelA".to_string(),
            token_kind: HiveTokenKind::Output,
            text: "fn ok() {}".to_string(),
            decode_tps: 112.5,
        });
        assert_eq!(state.runs["r1"].phase, HivePhase::Streaming);
        assert!(state.runs["r1"].output_buf.contains("fn ok()"));

        state.ingest_event(&HiveEvent::Complete {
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
        });
        assert_eq!(state.runs["r1"].phase, HivePhase::Done);
        assert_eq!(state.runs["r1"].completion_tokens, 45);

        // Run 2: Dispatch -> Complete(error)
        state.ingest_event(&sample_dispatch("r2", "NYX", "ModelB", None, None));
        state.ingest_event(&HiveEvent::Complete {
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
        });
        assert_eq!(state.runs["r2"].phase, HivePhase::Error);
        assert_eq!(state.runs["r2"].status_code, 503);
        assert_eq!(state.runs["r2"].error.as_deref(), Some("backend overloaded"));
        let agg = state.aggregate_metrics();
        assert_eq!(agg.error_count, 1);
        assert_eq!(agg.completed_count, 1);
    }

    #[test]
    fn two_ring_hierarchy_spawns_petals_for_concurrent_and_child_dispatches_without_duplicate_pods() {
        let mut state = HiveMindState::default();

        // Primary Ring-1 dispatch
        state.ingest_event(&sample_dispatch("req-root", "local", "ModelX", None, Some("lead")));
        assert_eq!(state.pods.len(), 1);
        assert_eq!(state.petals.len(), 0);

        // Second concurrent dispatch to SAME endpoint (no parent_request_id) -> Ring-2 petal!
        state.ingest_event(&sample_dispatch("req-conc", "local", "ModelX", None, None));
        assert_eq!(state.pods.len(), 1, "must not duplicate Ring-1 pod");
        assert_eq!(state.petals.len(), 1);
        assert!(state.petals.contains_key("req-conc"));
        assert_eq!(state.petals["req-conc"].badge_label, "#2");

        // Explicit child dispatch via parent_request_id -> Ring-2 petal!
        state.ingest_event(&sample_dispatch(
            "req-child",
            "local",
            "ModelX",
            Some("req-root"),
            Some("verifier"),
        ));
        assert_eq!(state.pods.len(), 1, "still exactly one Ring-1 pod");
        assert_eq!(state.petals.len(), 2);
        assert_eq!(state.petals["req-child"].badge_label, "verifier");

        // Recursive grandchild dispatch whose parent is a Ring-2 petal -> chained Ring-2 petal!
        state.ingest_event(&sample_dispatch(
            "req-grandchild",
            "NYX",
            "ModelY",
            Some("req-child"),
            Some("sub-audit"),
        ));
        assert_eq!(state.petals.len(), 3);
        assert_eq!(
            state.petals["req-grandchild"].parent,
            PetalParent::Petal("req-child".to_string())
        );
    }

    #[test]
    fn repulsion_guarantees_zero_overlaps_across_many_pods_and_petals() {
        let mut state = HiveMindState::default();

        // Spawn 6 distinct Ring-1 endpoint pods
        for i in 0..6 {
            state.ingest_event(&sample_dispatch(
                &format!("pod-{i}"),
                &format!("node-{i}"),
                &format!("Model-{i}"),
                None,
                None,
            ));
        }
        // Spawn 4 Ring-2 subagent petals across different parents
        for i in 0..4 {
            state.ingest_event(&sample_dispatch(
                &format!("petal-{i}"),
                &format!("node-{i}"),
                &format!("Model-{i}"),
                Some(&format!("pod-{i}")),
                Some(&format!("sub-{i}")),
            ));
        }

        // Deliberately collapse every node onto the origin to stress-test the solver!
        for pod in state.pods.values_mut() {
            pod.pos = Vec2::ZERO;
            pod.target_pos = Vec2::ZERO;
            pod.user_offset = Vec2::ZERO;
        }
        for petal in state.petals.values_mut() {
            petal.pos = Vec2::ZERO;
            petal.target_pos = Vec2::ZERO;
        }

        state.solve_layout_immediate();

        let core_expanded = Rect::from_center_size(Vec2::ZERO, CORE_SIZE).expand(MIN_CORE_CLEARANCE - 0.5);
        let mut rects: Vec<(String, Rect)> = Vec::new();
        for pod in state.pods.values() {
            let r = Rect::from_center_size(pod.pos, POD_SIZE);
            assert!(
                !r.intersects(&core_expanded),
                "pod {} violates core clearance: {:?}",
                pod.id,
                r
            );
            rects.push((format!("pod:{}", pod.id), r));
        }
        for petal in state.petals.values() {
            let r = Rect::from_center_size(petal.pos, PETAL_SIZE);
            assert!(
                !r.intersects(&core_expanded),
                "petal {} violates core clearance: {:?}",
                petal.request_id,
                r
            );
            rects.push((format!("petal:{}", petal.request_id), r));
        }

        let half_pad = (MIN_NODE_PAD - 0.5) * 0.5;
        for i in 0..rects.len() {
            for j in (i + 1)..rects.len() {
                let a = rects[i].1.expand(half_pad);
                let b = rects[j].1.expand(half_pad);
                assert!(
                    !a.intersects(&b),
                    "overlap between {} ({:?}) and {} ({:?})",
                    rects[i].0,
                    rects[i].1,
                    rects[j].0,
                    rects[j].1
                );
            }
        }
    }

    #[test]
    fn cooldown_expires_cleanly_and_hover_or_selection_pauses_fade() {
        let mut state = HiveMindState {
            cooldown_idx: 0, // 10s cooldown
            ..Default::default()
        };

        state.ingest_event(&sample_dispatch("r1", "local", "ModelA", None, None));
        state.ingest_event(&HiveEvent::Complete {
            ts_ms: 200,
            request_id: "r1".to_string(),
            correlation_id: None,
            node: "local".to_string(),
            model: "ModelA".to_string(),
            ok: true,
            status_code: 200,
            latency_ms: 150.0,
            ttft_ms: Some(30.0),
            decode_tps: 90.0,
            prompt_tokens: 10,
            completion_tokens: 20,
            reasoning_tokens: 0,
            error: None,
            trace_id: None,
        });

        let ep_id = endpoint_key("local", "ModelA");

        // Advance 8.0s -> inside final 3.0s fade window
        for _ in 0..160 {
            state.tick(0.05);
        }
        assert!(state.pods.contains_key(&ep_id));
        let mid_fade = state.pods[&ep_id].fade_t;
        assert!(mid_fade < 0.9 && mid_fade > 0.4, "expected partial fade, got {mid_fade}");

        // Hover pauses cooldown and restores opacity!
        state.hovered = HitTarget::Pod(ep_id.clone());
        let elapsed_before = state.pods[&ep_id].cooldown_elapsed;
        for _ in 0..100 {
            state.tick(0.05);
        }
        assert!(state.pods.contains_key(&ep_id), "hovered pod must never expire");
        assert!((state.pods[&ep_id].cooldown_elapsed - elapsed_before).abs() < 1e-4);
        assert!((state.pods[&ep_id].fade_t - 1.0).abs() < 1e-3);

        // Unhover, then select the pod's wire -> still paused!
        state.hovered = HitTarget::Background;
        state.selection = Some(HiveSelection::Wire("r1".to_string()));
        for _ in 0..100 {
            state.tick(0.05);
        }
        assert!(state.pods.contains_key(&ep_id), "selected wire must keep pod alive");

        // Clear selection and tick remaining 3.0s -> pod expires cleanly!
        state.selection = None;
        for _ in 0..80 {
            state.tick(0.05);
        }
        assert!(!state.pods.contains_key(&ep_id), "unpinned pod should retract after cooldown");
    }

    #[test]
    fn seed_demo_burst_populates_core_multi_node_pods_petals_and_particles() {
        let mut state = HiveMindState::default();
        state.seed_demo_burst();

        assert_eq!(state.orchestrator.name, "Antigravity");
        assert!(state.pods.len() >= 4, "expected >=4 Ring-1 demo pods");
        assert!(state.petals.len() >= 3, "expected >=3 Ring-2 demo petals");
        assert!(state.demo_sim.active);

        let total_particles: usize = state.wire_anims.values().map(|w| w.particles.len()).sum();
        assert!(total_particles > 0, "demo burst must pre-seed animated wire particles");

        // Selection helpers work cleanly for headless screenshots
        state.select_core();
        assert_eq!(state.selection, Some(HiveSelection::Core));
        state.select_first_wire();
        assert!(matches!(state.selection, Some(HiveSelection::Wire(_))));
        state.select_first_pod();
        assert!(matches!(state.selection, Some(HiveSelection::Pod(_))));
    }

    #[test]
    fn hit_testing_and_camera_world_screen_round_trip() {
        let mut state = HiveMindState::default();
        state.seed_demo_burst();

        let vp = vec2(640.0, 400.0);
        state.camera.pan = vec2(24.0, -18.0);
        state.camera.zoom = 1.15;

        // World <-> Screen exact inverse
        let sample_w = vec2(142.5, -88.25);
        let sample_s = state.camera.world_to_screen(sample_w, vp);
        let round_w = state.camera.screen_to_world(sample_s, vp);
        assert!((round_w - sample_w).length() < 1e-3);

        let wires = state.build_wire_geometries(vp);

        // Hit Core center
        let core_s = state.camera.world_to_screen(Vec2::ZERO, vp);
        assert_eq!(state.hit_test(core_s, vp, &wires), HitTarget::Core);

        // Hit Pod center
        let first_pod = state.ordered_pods()[0].clone();
        let pod_s = state.camera.world_to_screen(first_pod.pos, vp);
        assert_eq!(
            state.hit_test(pod_s, vp, &wires),
            HitTarget::Pod(first_pod.id.clone())
        );

        // Hit Petal center
        let first_petal = state.ordered_petals()[0].clone();
        let petal_s = state.camera.world_to_screen(first_petal.pos, vp);
        assert_eq!(
            state.hit_test(petal_s, vp, &wires),
            HitTarget::Petal(first_petal.request_id.clone())
        );

        // Hit Wire mid-wire pill
        let first_wire = &wires[0];
        assert_eq!(
            state.hit_test(first_wire.pill_rect.center(), vp, &wires),
            HitTarget::Wire(first_wire.request_id.clone())
        );

        // Hit empty background far away
        assert_eq!(
            state.hit_test(vec2(-5000.0, -5000.0), vp, &wires),
            HitTarget::Background
        );
    }

    #[test]
    fn renders_fullscreen_canvas_and_all_inspectors_without_panic() {
        let mut ctx = Context::new();
        let mut state = HiveMindState::default();
        let live = LiveDataState::default();
        let area = rect(18.0, 76.0, 1244.0, 712.0);
        let mat = Material::THICK;

        // Frame 0: idle canvas
        ctx.begin_frame(vec2(1280.0, 800.0), 1.0, 0.0, &[]);
        let act = show_hive_mind_fullscreen(
            &mut ctx,
            area,
            mat,
            AccentPreset::ProMonochrome,
            &mut state,
            &live,
        );
        ctx.end_frame();
        assert_eq!(act, HiveAction::None);

        // Seed demo burst and render Core, Wire, Pod, and Petal inspectors
        state.seed_demo_burst();
        let first_petal = state.ordered_petals()[0].request_id.clone();

        for i in 0..4 {
            match i {
                0 => state.select_core(),
                1 => state.select_first_wire(),
                2 => state.select_first_pod(),
                _ => state.selection = Some(HiveSelection::Petal(first_petal.clone())),
            }
            let t = (i + 1) as f64 / 30.0;
            ctx.begin_frame(vec2(1280.0, 800.0), 1.0, t, &[]);
            let act = show_hive_mind_fullscreen(
                &mut ctx,
                area,
                mat,
                AccentPreset::AppleBlue,
                &mut state,
                &live,
            );
            ctx.end_frame();
            assert_eq!(act, HiveAction::None);
        }
    }
}
