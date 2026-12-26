#![forbid(unsafe_code)]

use std::rc::Rc;
use std::time::Duration;
use web_time::Instant;

use rust_glass::context::Cursor;
use rust_glass::prelude::*;
use rust_glass::text::TextLayout;

use crate::client::LiveDataState;
use crate::fleet_strip::draw_fleet_strip;
use crate::theme::{
    BG_ACTIVE, BG_CODE, BG_ELEVATED, BG_SURFACE, BORDER, BORDER_STRONG, BORDER_SUBTLE, DOT_IDLE,
    DOT_OK, DOT_WARN, SEMANTIC_TEAL, TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY, draw_rfc_pill,
    format_tps, truncate_chars,
};

// Soft off-white prevents halation on OLED black overnight while staying 100% legible.
const PEEK_INK: Color = Color::hex(0xE8E8ED);
const PEEK_HEADING: Color = Color::hex(0xF5F5F7);
const PEEK_INLINE_CODE: Color = Color::hex(0xBAE6FD);
const PEEK_CODE_BG: Color = Color::hex(0x0D0D12);
const PEEK_CODE_HDR_BG: Color = Color::hex(0x13131A);

// Calm nocturnal syntax-highlighting palette (easy on eyes overnight).
const SYN_DEFAULT: Color = Color::hex(0xE4E4E7);
const SYN_KEYWORD: Color = Color::hex(0xC4B5FD);
const SYN_STRING: Color = Color::hex(0x86EFAC);
const SYN_COMMENT: Color = Color::hex(0x71717A);
const SYN_NUMBER: Color = Color::hex(0xFCD34D);
const SYN_TYPE: Color = Color::hex(0x7DD3FC);
const SYN_PUNCT: Color = Color::hex(0xA1A1AA);

const AUTO_INTERVALS_SECS: [u64; 4] = [5, 10, 20, 30];
const AUTO_INTERVAL_LABELS: [&str; 4] = ["5s", "10s", "20s", "30s"];

#[derive(Debug, Clone)]
pub struct TokenPeekTabState {
    /// 0 = Auto (timed round-robin across live streams), 1..N = pinned stream/model.
    pub selected_source_idx: usize,
    pub selected_source_model: Option<String>,
    /// Index into `AUTO_INTERVALS_SECS` (`5s`, `10s`, `20s`, `30s`).
    pub auto_interval_idx: usize,
    /// Sticky stream currently shown while in Auto mode (prevents back-and-forth spam).
    pub auto_current_model: Option<String>,
    pub auto_switched_at: Instant,
    pub paused: bool,
    pub frozen_buffer: String,
    pub frozen_model: String,
    pub clear_peek_requested: Option<Option<String>>,
    /// Optional Fleet Strip node filter (`Some("local")` or `Some("colab")`, etc.).
    pub selected_node_filter: Option<String>,
    /// Distance scrolled up from the live bottom frontier (`0.0` = pinned to latest output).
    pub scroll_from_bottom: f32,
    pub scroll_grab_offset: f32,
    /// Set to `true` when the user clicks the `Hive` segment in the Reader toolbar.
    pub switch_to_swarm_requested: bool,
}

impl Default for TokenPeekTabState {
    fn default() -> Self {
        Self {
            selected_source_idx: 0,
            selected_source_model: None,
            auto_interval_idx: 1, // 10s default dwell
            auto_current_model: None,
            auto_switched_at: Instant::now(),
            paused: false,
            frozen_buffer: String::new(),
            frozen_model: String::new(),
            clear_peek_requested: None,
            selected_node_filter: None,
            scroll_from_bottom: 0.0,
            scroll_grab_offset: 0.0,
            switch_to_swarm_requested: false,
        }
    }
}

impl TokenPeekTabState {
    fn auto_dwell(&self) -> Duration {
        let secs = AUTO_INTERVALS_SECS
            .get(self.auto_interval_idx)
            .copied()
            .unwrap_or(10);
        Duration::from_secs(secs)
    }
}

/// Formats a Token Peek stream label with an explicit `[node]` badge when streaming from
/// a remote or ephemeral GPU node, without duplicating an existing `[node]` prefix.
pub(crate) fn format_peek_source_display(
    id: &str,
    label: Option<&str>,
    node: Option<&str>,
) -> String {
    let base = label.filter(|s| !s.is_empty()).unwrap_or(id).trim();
    if let Some(n) = node.map(str::trim).filter(|s| !s.is_empty()) {
        let bracket = format!("[{n}]");
        if base.starts_with(&bracket) {
            return base.to_string();
        }
        let slash = format!("{n}/");
        if let Some(rest) = base.strip_prefix(&slash) {
            return format!("[{n}] {rest}");
        }
        return format!("[{n}] {base}");
    }
    base.to_string()
}

pub(crate) fn stream_matches_node_filter(
    id: &str,
    stream_node: Option<&str>,
    filter: Option<&str>,
) -> bool {
    let Some(f) = filter.map(str::trim).filter(|s| !s.is_empty()) else {
        return true;
    };
    if f.eq_ignore_ascii_case("local") {
        return stream_node.is_none();
    }
    if stream_node.is_some_and(|n| n.eq_ignore_ascii_case(f)) {
        return true;
    }
    let prefix = format!("{}/", f.to_ascii_lowercase());
    id.to_ascii_lowercase().starts_with(&prefix)
}

/// Renders the full-viewport Token Peek canvas (`Order::Content`) with an interactive Fleet Strip
/// and floating dark Liquid Glass control bar (`Order::Bar`) that blurs and refracts rising text.
pub fn show_token_peek_fullscreen(
    ctx: &mut Context,
    area: Rect,
    glass_mat: Material,
    state: &mut TokenPeekTabState,
    live: &LiveDataState,
) {
    // 0. Interactive Fleet Strip at top of Peek — clicking a node pill filters/pins its streams.
    let strip_h = 38.0;
    let strip_rect = Rect::from_min_size(area.min, vec2(area.width(), strip_h));
    let mut filter_changed = false;
    region(ctx, "peek_fleet_strip", strip_rect, |ui| {
        filter_changed = draw_fleet_strip(
            ui,
            live.snapshot.as_ref(),
            live,
            Some(&mut state.selected_node_filter),
        );
    });
    if filter_changed {
        state.selected_source_model = None;
        state.selected_source_idx = 0;
        state.auto_current_model = None;
        state.auto_switched_at = Instant::now();
        state.scroll_from_bottom = 0.0;
        if state.paused {
            state.paused = false;
            state.frozen_buffer.clear();
            state.frozen_model.clear();
        }
    }

    let canvas_area = Rect::from_min_size(
        vec2(area.min.x, area.min.y + strip_h + 6.0),
        vec2(area.width(), (area.height() - strip_h - 6.0).max(160.0)),
    );

    let node_filter_owned = state.selected_node_filter.clone();
    let node_filter = node_filter_owned.as_deref();

    // Build selectable stream sources: Auto (timed cycle) + filtered live/buffered models + slots.
    let mut source_ids: Vec<Option<String>> = vec![None];
    let mut source_labels: Vec<String> = vec![match node_filter {
        Some(nf) => format!("Auto ({})", truncate_chars(nf, 12)),
        None => "Auto".to_string(),
    }];
    let mut push_source = |id: &str, slot_node: Option<&str>, tag: Option<&str>| {
        if id.is_empty() || source_ids.iter().any(|x| x.as_deref() == Some(id)) {
            return;
        }
        let eff_node = live.peek_nodes.get(id).map(String::as_str).or(slot_node);
        if !stream_matches_node_filter(id, eff_node, node_filter) {
            return;
        }
        source_ids.push(Some(id.to_string()));
        let display_name = format_peek_source_display(
            id,
            live.peek_labels.get(id).map(String::as_str),
            eff_node,
        );
        let label = match tag {
            Some(t) => format!("{} · {t}", truncate_chars(&display_name, 26)),
            None => truncate_chars(&display_name, 30),
        };
        source_labels.push(label);
    };

    let mut live_models: Vec<String> = Vec::new();
    for (id, &tps) in &live.peek_model_tps {
        let eff_node = live.peek_nodes.get(id).map(String::as_str);
        if tps > 0.0
            && !id.is_empty()
            && stream_matches_node_filter(id, eff_node, node_filter)
        {
            live_models.push(id.clone());
            push_source(id, eff_node, Some("live"));
        }
    }
    for id in live.peek_buffers.keys() {
        let eff_node = live.peek_nodes.get(id).map(String::as_str);
        push_source(id, eff_node, None);
    }
    if let Some(snap) = live.snapshot.as_ref() {
        for s in &snap.slots {
            push_source(&s.id, s.node.as_deref(), Some("slot"));
        }
    }

    if let Some(ref pinned) = state.selected_source_model {
        if let Some(pos) = source_ids
            .iter()
            .position(|x| x.as_deref() == Some(pinned.as_str()))
        {
            state.selected_source_idx = pos;
        } else {
            state.selected_source_idx = 0;
            state.selected_source_model = None;
        }
    } else {
        state.selected_source_idx = 0;
    }

    let is_auto = state.selected_source_model.is_none();
    let active_model_owned = if state.paused && !state.frozen_model.is_empty() {
        state.frozen_model.clone()
    } else if let Some(ref pinned) = state.selected_source_model {
        pinned.clone()
    } else if node_filter.is_some() {
        if !live_models.is_empty() {
            resolve_auto_model(state, &live_models, live, Instant::now())
        } else {
            source_ids
                .iter()
                .flatten()
                .find(|id| live.peek_buffers.get(*id).is_some_and(|b| !b.is_empty()))
                .cloned()
                .unwrap_or_default()
        }
    } else {
        resolve_auto_model(state, &live_models, live, Instant::now())
    };

    let active_model = active_model_owned.as_str();
    let active_node = live.peek_nodes.get(active_model).map(String::as_str);
    let active_display_label = format_peek_source_display(
        active_model,
        live.peek_labels.get(active_model).map(String::as_str),
        active_node,
    );
    let active_buffer = if active_model.is_empty() {
        if node_filter.is_some() {
            ""
        } else {
            live.peek_buffer.as_str()
        }
    } else {
        live.peek_buffers
            .get(active_model)
            .map(String::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| {
                if node_filter.is_none() && live.peek_model == active_model {
                    live.peek_buffer.as_str()
                } else {
                    ""
                }
            })
    };
    let active_tps = if active_model.is_empty() {
        if node_filter.is_some() { 0.0 } else { live.peek_tps }
    } else {
        live.peek_model_tps
            .get(active_model)
            .copied()
            .unwrap_or_else(|| {
                if node_filter.is_none() && live.peek_model == active_model {
                    live.peek_tps
                } else {
                    0.0
                }
            })
    };

    let live_count = live_models.len();
    let display_text = if state.paused {
        state.frozen_buffer.as_str()
    } else {
        active_buffer
    };
    let show_cursor = !state.paused && active_tps > 0.0;

    // Floating dark Liquid Glass control bar geometry (overlaid on top of canvas).
    let toolbar_h = 46.0;
    let toolbar_inset_x = 14.0;
    let toolbar_rect = Rect::from_min_size(
        vec2(canvas_area.min.x + toolbar_inset_x, canvas_area.min.y + 10.0),
        vec2((canvas_area.width() - toolbar_inset_x * 2.0).max(240.0), toolbar_h),
    );

    // 1. Full-screen OLED canvas (Order::Content) — streaming Markdown glides up behind glass bar.
    region(ctx, "peek_fullscreen", canvas_area, |ui| {
        let clip = canvas_area.intersect(ui.clip);
        draw_dark_canvas_frame(&mut ui.ctx.painter(ui.layer, clip), canvas_area, state.paused);

        let body_rect = Rect::from_min_size(
            vec2(canvas_area.min.x + 28.0, canvas_area.min.y + 12.0),
            vec2(
                (canvas_area.width() - 56.0).max(180.0),
                (canvas_area.height() - 34.0).max(100.0),
            ),
        );
        let clear_top_y = toolbar_rect.max.y + 16.0;

        if display_text.trim().is_empty() {
            let msg_owned = if let Some(nf) = node_filter {
                format!("Waiting for live tokens from [{nf}]… Click the node pill again to show all nodes.")
            } else if !is_auto {
                "Waiting for tokens from the selected model…".to_string()
            } else {
                "Waiting for live tokens. Send a prompt from Slots or stream via :11435.".to_string()
            };
            let st = TextStyle::new(16.0).wrap(body_rect.width().clamp(200.0, 680.0));
            let lay = ui.layout_text(&msg_owned, &st);
            let center_y = (clear_top_y + body_rect.max.y) * 0.5;
            let mut p = ui.ctx.painter(ui.layer, body_rect.intersect(ui.clip));
            p.text(
                vec2(body_rect.center().x - lay.size.x * 0.5, center_y - lay.size.y * 0.5),
                &lay,
                TEXT_MUTED,
            );
        } else {
            draw_markdown_stage(
                ui,
                canvas_area,
                body_rect,
                clear_top_y,
                display_text,
                show_cursor,
                &mut state.scroll_from_bottom,
                &mut state.scroll_grab_offset,
            );
        }
    });

    // 2. Floating dark-mode Liquid Glass control bar (Order::Bar) refracting content behind it.
    let label_refs: Vec<&str> = source_labels.iter().map(String::as_str).collect();
    let mut toggle_pause = false;
    let mut clear_now = false;
    let mut source_changed = false;

    Panel::new("peek_toolbar_glass", toolbar_rect)
        .corner(Corner::Radius(14.0))
        .material(glass_mat)
        .padding(0.0)
        .show(ctx, |ui| {
            let avail = ui.available();
            let side_pad = 12.0;
            let row_h = 32.0;
            let row_y = avail.center().y - row_h * 0.5;

            // Fixed-width right controls — guaranteed flush right, impossible to clip Clear.
            let pause_w = 70.0;
            let clear_w = 54.0;
            let right_w = pause_w + 8.0 + clear_w; // 132.0
            let right_x = (avail.max.x - side_pad - right_w).max(avail.min.x + side_pad);
            let right_rect = rect(right_x, row_y, right_w, row_h);

            let left_w = (right_x - (avail.min.x + side_pad) - 12.0).max(120.0);
            let left_rect = rect(avail.min.x + side_pad, row_y, left_w, row_h);

            ui.row_in_rect("peek_glass_left", left_rect, |ui| {
                ui.spacing = 0.0;
                let mut mode_idx: usize = 1; // 0 = Hive, 1 = Reader
                if ui.add(
                    Segmented::new(&mut mode_idx, &["Swarm", "Reader"])
                        .width(114.0)
                        .scale(0.84),
                ).changed() && mode_idx == 0
                {
                    state.switch_to_swarm_requested = true;
                }
                ui.space(10.0);

                if ComboBox::new(&mut state.selected_source_idx, &label_refs)
                    .width(if is_auto { 94.0 } else { 188.0 })
                    .show(ui)
                {
                    source_changed = true;
                }
                ui.space(8.0);

                if is_auto {
                    ui.add(
                        Segmented::new(&mut state.auto_interval_idx, &AUTO_INTERVAL_LABELS)
                            .width(156.0)
                            .scale(0.84),
                    );
                    ui.space(8.0);
                    if !active_display_label.is_empty() && ui.available_width() > 140.0 {
                        let node_dot = active_node.map(|_| SEMANTIC_TEAL);
                        draw_rfc_pill(
                            ui,
                            &truncate_chars(&active_display_label, 34),
                            node_dot,
                            active_node.is_some(),
                        );
                        ui.space(6.0);
                    }
                } else if let Some(node_name) = active_node
                    && ui.available_width() > 96.0
                {
                    draw_rfc_pill(
                        ui,
                        &format!("[{}]", truncate_chars(node_name, 16)),
                        Some(SEMANTIC_TEAL),
                        true,
                    );
                    ui.space(6.0);
                }

                if ui.available_width() > 74.0 {
                    if state.paused {
                        draw_rfc_pill(ui, "PAUSED", Some(DOT_WARN), true);
                    } else if active_tps > 0.0 {
                        draw_rfc_pill(ui, &format_tps(active_tps), Some(DOT_OK), true);
                    } else {
                        draw_rfc_pill(ui, "IDLE", Some(DOT_IDLE), false);
                    }
                }
                if live_count > 1 && ui.available_width() > 64.0 {
                    ui.space(6.0);
                    draw_rfc_pill(ui, &format!("{live_count} live"), Some(DOT_OK), false);
                }
            });

            ui.row_in_rect("peek_glass_right", right_rect, |ui| {
                ui.spacing = 0.0;
                let pause_label = if state.paused { "Resume" } else { "Pause" };
                let pause_dot = if state.paused { DOT_OK } else { DOT_WARN };
                if rfc_action_button(ui, pause_label, Some(pause_dot), pause_w, true, state.paused)
                {
                    toggle_pause = true;
                }
                ui.space(8.0);

                let can_clear = !active_buffer.is_empty() || !state.frozen_buffer.is_empty();
                if rfc_action_button(ui, "Clear", None, clear_w, can_clear, false) {
                    clear_now = true;
                }
            });
        });

    if source_changed {
        state.selected_source_model = source_ids
            .get(state.selected_source_idx)
            .cloned()
            .flatten();
        state.auto_switched_at = Instant::now();
        state.scroll_from_bottom = 0.0;
        if state.paused {
            state.frozen_buffer.clear();
            state.frozen_model.clear();
            state.paused = false;
        }
    }
    if toggle_pause {
        if state.paused {
            state.paused = false;
            state.frozen_buffer.clear();
            state.frozen_model.clear();
            state.scroll_from_bottom = 0.0;
        } else {
            state.frozen_buffer = active_buffer.to_string();
            state.frozen_model = active_model.to_string();
            state.paused = true;
        }
    }
    if clear_now {
        let target = if let Some(ref pinned) = state.selected_source_model {
            Some(pinned.clone())
        } else if !active_model.is_empty() {
            Some(active_model.to_string())
        } else {
            None
        };
        state.clear_peek_requested = Some(target);
        state.frozen_buffer.clear();
        state.frozen_model.clear();
        state.paused = false;
        state.scroll_from_bottom = 0.0;
    }
}

/// Resolves which model `Auto` mode should display using a sticky dwell timer so
/// concurrent models rotate calmly every N seconds instead of spamming back and forth.
fn resolve_auto_model(
    state: &mut TokenPeekTabState,
    live_models: &[String],
    live: &LiveDataState,
    now: Instant,
) -> String {
    let dwell = state.auto_dwell();
    if live_models.len() >= 2 {
        if let Some(ref cur) = state.auto_current_model
            && let Some(pos) = live_models.iter().position(|m| m == cur)
        {
            if now.saturating_duration_since(state.auto_switched_at) >= dwell {
                let next = live_models[(pos + 1) % live_models.len()].clone();
                state.auto_current_model = Some(next.clone());
                state.auto_switched_at = now;
                return next;
            }
            return cur.clone();
        }
        let first = if !live.peek_model.is_empty()
            && live_models.iter().any(|m| m == &live.peek_model)
        {
            live.peek_model.clone()
        } else {
            live_models[0].clone()
        };
        state.auto_current_model = Some(first.clone());
        state.auto_switched_at = now;
        return first;
    }

    if live_models.len() == 1 {
        let only = &live_models[0];
        if state.auto_current_model.as_deref() != Some(only.as_str()) {
            state.auto_current_model = Some(only.clone());
            state.auto_switched_at = now;
        }
        return only.clone();
    }

    // All models idle: stay on the last shown model if it still has buffered text.
    if let Some(ref cur) = state.auto_current_model
        && live.peek_buffers.get(cur).is_some_and(|b| !b.is_empty())
    {
        return cur.clone();
    }
    if !live.peek_model.is_empty()
        && live
            .peek_buffers
            .get(&live.peek_model)
            .is_some_and(|b| !b.is_empty())
    {
        state.auto_current_model = Some(live.peek_model.clone());
        return live.peek_model.clone();
    }
    if let Some((k, _)) = live.peek_buffers.iter().find(|(_, b)| !b.is_empty()) {
        state.auto_current_model = Some(k.clone());
        return k.clone();
    }
    live.peek_model.clone()
}

/// Paints the deep OLED full-viewport canvas frame behind the floating Liquid Glass bar.
fn draw_dark_canvas_frame(p: &mut rust_glass::Painter<'_>, stage_rect: Rect, paused: bool) {
    let corner = Corner::Radius(16.0);
    p.fill(stage_rect, corner, BG_CODE.alpha(0.96));
    p.stroke(
        stage_rect,
        corner,
        1.0,
        if paused { BORDER_STRONG } else { BORDER },
    );
}

// ---------------------------------------------------------------------------
// Streaming-safe Markdown Parser & Full-Screen Renderer (`Flow` mode)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
enum MdBlock {
    Code {
        lang: Option<String>,
        lines: Vec<String>,
    },
    Heading {
        level: u8,
        text: String,
    },
    ListItem {
        indent: usize,
        marker: String,
        text: String,
    },
    Quote {
        text: String,
    },
    Thinking {
        text: String,
    },
    Rule,
    Paragraph {
        text: String,
    },
    Spacer,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InlineKind {
    Plain,
    Bold,
    Italic,
    Code,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct InlineSpan {
    kind: InlineKind,
    text: String,
}

/// Parses a Markdown fence line (` ```python `, ```` ````rust ````, `~~~c++ title="a"`).
/// Returns `(fence_char, fence_len, optional_lang_label, has_info_string)`.
fn parse_fence_line(trimmed_start: &str) -> Option<(char, usize, Option<String>, bool)> {
    let first = trimmed_start.chars().next()?;
    if first != '`' && first != '~' {
        return None;
    }
    let fence_len = trimmed_start.chars().take_while(|&c| c == first).count();
    if fence_len < 3 {
        return None;
    }
    let rest = trimmed_start[fence_len..].trim();
    if rest.is_empty() {
        return Some((first, fence_len, None, false));
    }
    // Extract language token before whitespace, comma, colon, or opening brace.
    let lang_tok: String = rest
        .chars()
        .take_while(|c| !c.is_whitespace() && !matches!(c, ',' | ':' | '{' | '`'))
        .collect();
    let valid_lang = !lang_tok.is_empty()
        && lang_tok.len() <= 24
        && lang_tok
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '+' | '#' | '.'));
    let lang = if valid_lang {
        Some(lang_tok)
    } else {
        None
    };
    // Any non-empty info string after an opening fence (not containing stray backticks matching
    // inline code) marks an explicit opening fence rather than a closing fence.
    let has_info = valid_lang || (rest.len() <= 48 && !rest.contains('`'));
    Some((first, fence_len, lang, has_info))
}

fn is_turn_separator(trimmed: &str) -> bool {
    trimmed.len() >= 3 && trimmed.chars().all(|c| c == '─' || c == ' ') && trimmed.contains('─')
}

/// Inspects code fence lines in the FIRST turn segment of a potentially front-truncated
/// streaming buffer to determine whether the buffer starts already inside a code block
/// (so a leading closing ```` ``` ```` never inverts all subsequent code and prose).
fn starts_inside_code_block(raw_lines: &[&str]) -> bool {
    let first_turn_end = raw_lines
        .iter()
        .position(|l| is_turn_separator(l.trim()))
        .unwrap_or(raw_lines.len());
    let turn_lines = &raw_lines[..first_turn_end];

    let mut fences: Vec<(usize, bool)> = Vec::new();
    for (idx, &line) in turn_lines.iter().enumerate() {
        if let Some((_ch, _len, _lang, has_info)) = parse_fence_line(line.trim_start()) {
            fences.push((idx, has_info));
        }
    }
    if fences.is_empty() {
        return false;
    }

    // Count bare fences before the first explicitly tagged opening fence (```python, ```rust...).
    if let Some(first_tagged_pos) = fences.iter().position(|&(_, has_info)| has_info) {
        return first_tagged_pos % 2 == 1;
    }

    // Only bare ``` fences exist. If there's an odd number (e.g. 1 closing fence),
    // check whether the lines before the first fence look like code rather than prose.
    if fences.len() % 2 == 1 {
        let first_idx = fences[0].0;
        let before = &turn_lines[..first_idx];
        let after = &turn_lines[(first_idx + 1).min(turn_lines.len())..];
        let before_code = code_likeness_score(before);
        let after_code = code_likeness_score(after);
        return before_code > after_code && before_code >= 2;
    }

    false
}

fn code_likeness_score(lines: &[&str]) -> i32 {
    let mut score = 0;
    for &l in lines.iter().take(12) {
        let t = l.trim();
        if t.is_empty() {
            continue;
        }
        if l.starts_with("    ") || l.starts_with('\t') {
            score += 2;
        }
        if t.contains("return ")
            || t.contains("def ")
            || t.contains("fn ")
            || t.contains("import ")
            || t.contains("let ")
            || t.ends_with(';')
            || t.ends_with('{')
            || t.ends_with('}')
            || t.contains(" = ")
            || t.contains("+=")
            || t.contains("->")
        {
            score += 2;
        }
    }
    score
}

fn parse_markdown_blocks(text: &str) -> Vec<MdBlock> {
    let raw_lines: Vec<&str> = text.lines().collect();
    let mut blocks: Vec<MdBlock> = Vec::new();
    let mut in_code = starts_inside_code_block(&raw_lines);
    let mut fence_char = '`';
    let mut fence_len = 3usize;
    let mut code_lang: Option<String> = None;
    let mut code_lines: Vec<String> = Vec::new();
    let mut in_think = false;

    for &raw_line in &raw_lines {
        let trimmed_start = raw_line.trim_start();
        let trimmed = raw_line.trim();

        // Unambiguous turn separator inserted by client on `done: true`.
        // Resets any unclosed code fence or `<think>` block so a truncated turn
        // can NEVER poison Markdown rendering for subsequent turns.
        if is_turn_separator(trimmed) {
            if in_code && (!code_lines.is_empty() || code_lang.is_some()) {
                blocks.push(MdBlock::Code {
                    lang: code_lang.take(),
                    lines: std::mem::take(&mut code_lines),
                });
            }
            in_code = false;
            code_lang = None;
            fence_char = '`';
            fence_len = 3;
            in_think = false;
            blocks.push(MdBlock::Rule);
            continue;
        }

        // Fenced code blocks (3+ backticks or 3+ tildes, with optional attributes).
        if let Some((f_ch, f_len, f_lang, has_info)) = parse_fence_line(trimmed_start) {
            if in_code {
                let closes_current = !has_info && f_ch == fence_char && f_len >= fence_len;
                let closes_front_truncated = !has_info && code_lang.is_none();
                if closes_current || closes_front_truncated {
                    if !code_lines.is_empty() {
                        blocks.push(MdBlock::Code {
                            lang: code_lang.take(),
                            lines: std::mem::take(&mut code_lines),
                        });
                    }
                    in_code = false;
                    code_lang = None;
                    fence_char = '`';
                    fence_len = 3;
                    continue;
                }
                if has_info && f_len == fence_len && f_ch == fence_char {
                    // Explicit new opening fence right after an unclosed block: flush and reopen.
                    if !code_lines.is_empty() {
                        blocks.push(MdBlock::Code {
                            lang: code_lang.take(),
                            lines: std::mem::take(&mut code_lines),
                        });
                    }
                    code_lang = f_lang;
                    in_code = true;
                    continue;
                }
                // Inner fence inside a longer outer fence (e.g. ``` inside ````): treat as code.
                code_lines.push(raw_line.replace('\t', "    "));
                continue;
            } else {
                in_code = true;
                fence_char = f_ch;
                fence_len = f_len;
                code_lang = f_lang;
                continue;
            }
        }

        if in_code {
            // Preserve exact leading whitespace (expand tabs to 4 spaces).
            code_lines.push(raw_line.replace('\t', "    "));
            continue;
        }

        // Reasoning tags (<think> ... </think>), including inline start/end on same line.
        if trimmed == "<think>" {
            in_think = true;
            continue;
        }
        if trimmed == "</think>" {
            in_think = false;
            continue;
        }
        if let Some(after_open) = trimmed.strip_prefix("<think>") {
            in_think = true;
            let content = after_open.trim();
            if let Some(before_close) = content.strip_suffix("</think>") {
                let inner = before_close.trim();
                if !inner.is_empty() {
                    blocks.push(MdBlock::Thinking {
                        text: inner.to_string(),
                    });
                }
                in_think = false;
            } else if !content.is_empty() {
                blocks.push(MdBlock::Thinking {
                    text: content.to_string(),
                });
            }
            continue;
        }
        if let Some(before_close) = trimmed.strip_suffix("</think>") {
            let inner = before_close.trim();
            if !inner.is_empty() {
                blocks.push(MdBlock::Thinking {
                    text: inner.to_string(),
                });
            }
            in_think = false;
            continue;
        }
        if in_think {
            if trimmed.is_empty() {
                blocks.push(MdBlock::Spacer);
            } else {
                blocks.push(MdBlock::Thinking {
                    text: trimmed.to_string(),
                });
            }
            continue;
        }

        if trimmed.is_empty() {
            if !matches!(blocks.last(), Some(MdBlock::Spacer)) && !blocks.is_empty() {
                blocks.push(MdBlock::Spacer);
            }
            continue;
        }

        // Horizontal rules (---, ***, ___)
        if trimmed.len() >= 3
            && (trimmed.chars().all(|c| c == '-' || c == ' ')
                && trimmed.chars().filter(|&c| c == '-').count() >= 3
                || trimmed.chars().all(|c| c == '*' || c == ' ')
                    && trimmed.chars().filter(|&c| c == '*').count() >= 3
                || trimmed.chars().all(|c| c == '_' || c == ' ')
                    && trimmed.chars().filter(|&c| c == '_').count() >= 3)
        {
            blocks.push(MdBlock::Rule);
            continue;
        }

        // Headings (# .. ####)
        let hash_count = trimmed_start.bytes().take_while(|&b| b == b'#').count();
        if (1..=4).contains(&hash_count) && trimmed_start.as_bytes().get(hash_count) == Some(&b' ')
        {
            let title = trimmed_start[hash_count + 1..].trim().to_string();
            if !title.is_empty() {
                blocks.push(MdBlock::Heading {
                    level: hash_count as u8,
                    text: title,
                });
                continue;
            }
        }

        // Blockquotes (> ...)
        if let Some(q) = trimmed_start
            .strip_prefix("> ")
            .or_else(|| (trimmed == ">").then_some(""))
        {
            blocks.push(MdBlock::Quote {
                text: q.trim().to_string(),
            });
            continue;
        }

        // Unordered list items (- , * , + )
        let leading_spaces = raw_line
            .chars()
            .take_while(|c| *c == ' ' || *c == '\t')
            .map(|c| if c == '\t' { 4 } else { 1 })
            .sum::<usize>();
        if let Some(rest) = trimmed_start
            .strip_prefix("- ")
            .or_else(|| trimmed_start.strip_prefix("* "))
            .or_else(|| trimmed_start.strip_prefix("+ "))
        {
            blocks.push(MdBlock::ListItem {
                indent: (leading_spaces / 2).min(4),
                marker: "•".to_string(),
                text: rest.trim().to_string(),
            });
            continue;
        }

        // Ordered list items (1. , 2. )
        let digit_count = trimmed_start.bytes().take_while(|b| b.is_ascii_digit()).count();
        if (1..=3).contains(&digit_count)
            && trimmed_start[digit_count..].starts_with(". ")
        {
            let marker = format!("{}.", &trimmed_start[..digit_count]);
            let rest = trimmed_start[digit_count + 2..].trim().to_string();
            blocks.push(MdBlock::ListItem {
                indent: (leading_spaces / 2).min(4),
                marker,
                text: rest,
            });
            continue;
        }

        blocks.push(MdBlock::Paragraph {
            text: trimmed.to_string(),
        });
    }

    // Flush unclosed mid-stream code block.
    if in_code && (!code_lines.is_empty() || code_lang.is_some()) {
        blocks.push(MdBlock::Code {
            lang: code_lang,
            lines: code_lines,
        });
    }

    blocks
}

/// Streaming-safe inline Markdown parser (`**bold**`, `` `code` ``, `*italic*`).
/// Handles unclosed markers gracefully while tokens are still arriving.
fn parse_inline_spans(input: &str) -> Vec<InlineSpan> {
    let chars: Vec<char> = input.chars().collect();
    let mut out: Vec<InlineSpan> = Vec::new();
    let mut cur = String::new();
    let mut i = 0usize;

    let flush_plain = |out: &mut Vec<InlineSpan>, cur: &mut String| {
        if !cur.is_empty() {
            out.push(InlineSpan {
                kind: InlineKind::Plain,
                text: std::mem::take(cur),
            });
        }
    };

    while i < chars.len() {
        // Inline code: `...`
        if chars[i] == '`' {
            flush_plain(&mut out, &mut cur);
            i += 1;
            let mut code = String::new();
            while i < chars.len() && chars[i] != '`' {
                code.push(chars[i]);
                i += 1;
            }
            if i < chars.len() && chars[i] == '`' {
                i += 1;
            }
            if !code.is_empty() {
                out.push(InlineSpan {
                    kind: InlineKind::Code,
                    text: code,
                });
            }
            continue;
        }

        // Bold: **...**
        if i + 1 < chars.len() && chars[i] == '*' && chars[i + 1] == '*' {
            flush_plain(&mut out, &mut cur);
            i += 2;
            let mut bold = String::new();
            while i < chars.len() {
                if i + 1 < chars.len() && chars[i] == '*' && chars[i + 1] == '*' {
                    i += 2;
                    break;
                }
                bold.push(chars[i]);
                i += 1;
            }
            if !bold.is_empty() {
                out.push(InlineSpan {
                    kind: InlineKind::Bold,
                    text: bold,
                });
            }
            continue;
        }

        // Italic: *...* (only when followed by a non-space char)
        if chars[i] == '*'
            && i + 1 < chars.len()
            && !chars[i + 1].is_whitespace()
            && let Some(end_rel) = chars[i + 1..].iter().position(|&c| c == '*')
        {
            flush_plain(&mut out, &mut cur);
            let ital: String = chars[i + 1..i + 1 + end_rel].iter().collect();
            i += end_rel + 2;
            if !ital.is_empty() {
                out.push(InlineSpan {
                    kind: InlineKind::Italic,
                    text: ital,
                });
            }
            continue;
        }

        cur.push(chars[i]);
        i += 1;
    }

    flush_plain(&mut out, &mut cur);
    out
}

// ---------------------------------------------------------------------------
// Laid-out Visual Lines & Painting
// ---------------------------------------------------------------------------

struct DrawnRun {
    x: f32,
    layout: Rc<TextLayout>,
    color: Color,
    pill_bg: Option<Color>,
}

enum VisualRow {
    Text {
        y: f32,
        height: f32,
        runs: Vec<DrawnRun>,
        left_rail: Option<Color>,
        left_rail_x: f32,
        end_x: f32,
        cursor_h: f32,
    },
    CodeBox {
        y: f32,
        height: f32,
        lang: Option<Rc<TextLayout>>,
        header_h: f32,
        code_rows: Vec<CodeVisualRow>,
    },
    Rule {
        y: f32,
        height: f32,
    },
}

struct CodeVisualRow {
    y: f32,
    height: f32,
    runs: Vec<(f32, Rc<TextLayout>, Color)>,
    end_x: f32,
}

/// Renders full-screen streaming Markdown with syntax highlighting, wheel scrolling,
/// and a sleek dark-mode scrollbar thumb when content overflows.
#[allow(clippy::too_many_arguments)]
fn draw_markdown_stage(
    ui: &mut Ui,
    stage_area: Rect,
    body: Rect,
    clear_top_y: f32,
    text: &str,
    show_cursor: bool,
    scroll_from_bottom: &mut f32,
    scroll_grab_offset: &mut f32,
) {
    let measure = (body.width() - 40.0).clamp(240.0, 1520.0);
    let left_x = body.center().x - measure * 0.5;
    let blocks = parse_markdown_blocks(text);

    let mut rows: Vec<VisualRow> = Vec::new();
    let mut y = 0.0f32;

    let prose_size = 17.0;
    let prose_lh = 27.0;
    let code_size = 14.5;
    let code_lh = 22.0;

    for block in &blocks {
        match block {
            MdBlock::Spacer => {
                y += 10.0;
            }
            MdBlock::Rule => {
                y += 6.0;
                rows.push(VisualRow::Rule { y, height: 14.0 });
                y += 20.0;
            }
            MdBlock::Heading { level, text } => {
                if y > 0.0 {
                    y += 10.0;
                }
                let (h_size, h_lh, weight) = match level {
                    1 => (25.0, 35.0, Weight::Bold),
                    2 => (21.0, 30.0, Weight::Semibold),
                    _ => (18.5, 27.0, Weight::Semibold),
                };
                layout_styled_prose_lines(
                    ui,
                    text,
                    measure,
                    0.0,
                    h_size,
                    h_lh,
                    weight,
                    PEEK_HEADING,
                    None,
                    0.0,
                    &mut y,
                    &mut rows,
                );
                y += 4.0;
            }
            MdBlock::Paragraph { text } => {
                layout_styled_prose_lines(
                    ui,
                    text,
                    measure,
                    0.0,
                    prose_size,
                    prose_lh,
                    Weight::Regular,
                    PEEK_INK,
                    None,
                    0.0,
                    &mut y,
                    &mut rows,
                );
            }
            MdBlock::Quote { text } => {
                layout_styled_prose_lines(
                    ui,
                    text,
                    measure - 18.0,
                    18.0,
                    prose_size - 0.5,
                    prose_lh,
                    Weight::Regular,
                    Color::hex(0xD4D4D8),
                    Some(BORDER_STRONG),
                    4.0,
                    &mut y,
                    &mut rows,
                );
            }
            MdBlock::Thinking { text } => {
                layout_styled_prose_lines(
                    ui,
                    text,
                    measure - 18.0,
                    18.0,
                    15.5,
                    24.0,
                    Weight::Regular,
                    TEXT_SECONDARY,
                    Some(BORDER),
                    4.0,
                    &mut y,
                    &mut rows,
                );
            }
            MdBlock::ListItem {
                indent,
                marker,
                text,
            } => {
                let indent_px = *indent as f32 * 22.0;
                let marker_st = TextStyle::new(prose_size).weight(Weight::Semibold);
                let marker_lay = ui.layout_text(marker, &marker_st);
                let marker_gap = (marker_lay.size.x + 10.0).max(20.0);
                let start_row = rows.len();
                layout_styled_prose_lines(
                    ui,
                    text,
                    (measure - indent_px - marker_gap).max(120.0),
                    indent_px + marker_gap,
                    prose_size,
                    prose_lh,
                    Weight::Regular,
                    PEEK_INK,
                    None,
                    0.0,
                    &mut y,
                    &mut rows,
                );
                if let Some(VisualRow::Text { runs, .. }) = rows.get_mut(start_row) {
                    runs.insert(
                        0,
                        DrawnRun {
                            x: indent_px + 2.0,
                            layout: marker_lay,
                            color: TEXT_SECONDARY,
                            pill_bg: None,
                        },
                    );
                }
            }
            MdBlock::Code { lang, lines } => {
                if y > 0.0 {
                    y += 8.0;
                }
                let box_start_y = y;
                let pad_x = 16.0;
                let code_inner_w = (measure - pad_x * 2.0).max(140.0);
                let lang_lay = lang.as_ref().map(|l| {
                    let st = TextStyle::new(11.0).weight(Weight::Semibold).mono();
                    ui.layout_text(&l.to_ascii_uppercase(), &st)
                });
                let header_h = if lang_lay.is_some() { 28.0 } else { 0.0 };
                let mut cy = box_start_y + header_h + 10.0;
                let mut code_rows: Vec<CodeVisualRow> = Vec::new();

                let mono_st = TextStyle::new(code_size).mono();
                let char_w = ui.layout_text("M", &mono_st).size.x.max(code_size * 0.6);

                for raw_code_line in lines {
                    let wrapped = wrap_code_line(raw_code_line, code_inner_w, char_w);
                    for (seg_indent_spaces, seg_content) in wrapped {
                        let indent_x = pad_x + seg_indent_spaces as f32 * char_w;
                        let tokens = tokenize_code_line(&seg_content);
                        let mut rx = indent_x;
                        let mut runs = Vec::with_capacity(tokens.len());
                        for (tok_text, color) in tokens {
                            let lay = ui.layout_text(&tok_text, &mono_st);
                            let w = if tok_text.chars().all(char::is_whitespace) {
                                // Guarantee monospace spacing never collapses in cosmic-text.
                                tok_text.chars().count() as f32 * char_w
                            } else {
                                lay.size.x
                            };
                            runs.push((rx, lay, color));
                            rx += w;
                        }
                        code_rows.push(CodeVisualRow {
                            y: cy,
                            height: code_lh,
                            runs,
                            end_x: rx,
                        });
                        cy += code_lh;
                    }
                }

                if code_rows.is_empty() {
                    code_rows.push(CodeVisualRow {
                        y: cy,
                        height: code_lh,
                        runs: Vec::new(),
                        end_x: pad_x,
                    });
                    cy += code_lh;
                }

                let box_h = (cy + 10.0) - box_start_y;
                rows.push(VisualRow::CodeBox {
                    y: box_start_y,
                    height: box_h,
                    lang: lang_lay,
                    header_h,
                    code_rows,
                });
                y = box_start_y + box_h + 8.0;
            }
        }
    }

    let total_h = y.max(1.0);
    let visible_below_bar = (body.max.y - clear_top_y).max(80.0);

    // Vertically center short streams; bottom-anchor full streams at a steady frontier.
    let base_offset_y = if total_h < visible_below_bar * 0.60 {
        clear_top_y + (visible_below_bar - total_h) * 0.45
    } else {
        body.max.y - total_h
    };
    let fade_band = (visible_below_bar * 0.16).clamp(48.0, 96.0);
    let clip_rect = body.intersect(ui.clip);
    let view_h = visible_below_bar;
    let fade_start_y = clear_top_y + fade_band;
    let fade_end_y = body.min.y + 8.0;
    let fade_floor = 0.14;
    let track_top = clear_top_y;
    let track_bottom = body.max.y - 2.0;

    // Scroll handling (mouse wheel + draggable thumb) when content exceeds the visible viewport.
    let max_scroll = (total_h - view_h).max(0.0);
    *scroll_from_bottom = scroll_from_bottom.clamp(0.0, max_scroll);
    if max_scroll > 1.0 {
        let scroll_id = ui.make_id("peek_scroll");
        let wheel = ui.ctx.scroll_area_axes(scroll_id, clip_rect, ui.layer, false, true);
        if wheel.y.abs() > 0.01 {
            let next = (*scroll_from_bottom + wheel.y).clamp(0.0, max_scroll);
            if (next - *scroll_from_bottom).abs() > 0.01 {
                *scroll_from_bottom = next;
                ui.ctx.request_repaint();
            }
        }
    }
    let offset_y = base_offset_y + *scroll_from_bottom;

    let alpha_for_y = |screen_y: f32| -> f32 {
        if screen_y >= fade_start_y {
            0.96
        } else if screen_y <= fade_end_y {
            fade_floor
        } else {
            let t = ((screen_y - fade_end_y) / (fade_start_y - fade_end_y).max(1.0)).clamp(0.0, 1.0);
            fade_floor + (0.96 - fade_floor) * t.powf(0.85)
        }
    };

    let clip = clip_rect;
    let mut p = ui.ctx.painter(ui.layer, clip);
    let mut cursor_pos: Option<(Vec2, f32)> = None;

    for row in &rows {
        match row {
            VisualRow::Rule { y, height } => {
                let sy = offset_y + *y + height * 0.5;
                if sy < clip.min.y - 20.0 || sy > clip.max.y + 20.0 {
                    continue;
                }
                let a = alpha_for_y(sy);
                p.line(
                    vec2(left_x, sy),
                    vec2(left_x + measure, sy),
                    1.0,
                    BORDER.fade(a * 0.85),
                );
            }
            VisualRow::Text {
                y,
                height,
                runs,
                left_rail,
                left_rail_x,
                end_x,
                cursor_h,
            } => {
                let sy = offset_y + *y;
                if sy + *height < clip.min.y - 10.0 || sy > clip.max.y + 10.0 {
                    continue;
                }
                let row_alpha = alpha_for_y(sy + height * 0.5);
                if let Some(rail_col) = *left_rail {
                    p.fill(
                        Rect::from_min_size(
                            vec2(left_x + *left_rail_x, sy + 3.0),
                            vec2(2.5, (*height - 6.0).max(8.0)),
                        ),
                        Corner::Capsule,
                        rail_col.fade(row_alpha),
                    );
                }

                // On lines inside the leaving top fade band, gently ramp left-to-right so
                // older words exit one by one as new text streams in below.
                let in_exit_zone = sy + height * 0.5 < fade_start_y && runs.len() > 1;
                let run_count = runs.len().max(1);
                for (ri, run) in runs.iter().enumerate() {
                    let word_exit = if in_exit_zone {
                        let frac = ri as f32 / (run_count - 1).max(1) as f32;
                        0.72 + 0.28 * frac
                    } else {
                        1.0
                    };
                    let a = (row_alpha * word_exit).clamp(0.12, 0.96);
                    let ty = sy + (*height - run.layout.size.y) * 0.5;
                    if let Some(bg) = run.pill_bg {
                        let pill_r = Rect::from_min_size(
                            vec2(left_x + run.x - 5.0, ty - 2.0),
                            vec2(run.layout.size.x + 10.0, run.layout.size.y + 4.0),
                        );
                        p.fill(pill_r, 5.0, bg.fade(a));
                        p.stroke(pill_r, 5.0, 1.0, BORDER.fade(a * 0.75));
                    }
                    p.text(vec2(left_x + run.x, ty), &run.layout, run.color.fade(a));
                }
                cursor_pos = Some((vec2(left_x + *end_x, sy + *height * 0.5), *cursor_h));
            }
            VisualRow::CodeBox {
                y,
                height,
                lang,
                header_h,
                code_rows,
            } => {
                let sy = offset_y + *y;
                if sy + *height < clip.min.y - 10.0 || sy > clip.max.y + 10.0 {
                    continue;
                }
                let box_rect = Rect::from_min_size(vec2(left_x, sy), vec2(measure, *height));
                let box_alpha = alpha_for_y(sy + (*height).min(120.0) * 0.5).max(0.45);
                p.fill(box_rect, Corner::Radius(10.0), PEEK_CODE_BG.fade(box_alpha));
                p.stroke(
                    box_rect,
                    Corner::Radius(10.0),
                    1.0,
                    BORDER.fade(box_alpha * 0.85),
                );

                if let Some(lang_lay) = lang {
                    let hdr_a = alpha_for_y(sy + *header_h * 0.5);
                    let hdr_top = Rect::from_min_size(
                        vec2(left_x + 1.0, sy + 1.0),
                        vec2(measure - 2.0, (*header_h - 1.0).max(8.0)),
                    );
                    p.fill(
                        hdr_top,
                        Corner::Radius(9.0),
                        PEEK_CODE_HDR_BG.fade(hdr_a * 0.92),
                    );
                    let hdr_flat = Rect::from_min_size(
                        vec2(left_x + 1.0, sy + *header_h - 9.0),
                        vec2(measure - 2.0, 9.0),
                    );
                    p.fill(hdr_flat, 0.0, PEEK_CODE_HDR_BG.fade(hdr_a * 0.92));
                    p.line(
                        vec2(left_x + 1.0, sy + *header_h),
                        vec2(left_x + measure - 1.0, sy + *header_h),
                        1.0,
                        BORDER_SUBTLE.fade(hdr_a),
                    );
                    p.text(
                        vec2(left_x + 14.0, sy + (*header_h - lang_lay.size.y) * 0.5),
                        lang_lay,
                        TEXT_MUTED.fade(hdr_a),
                    );
                }

                for cr in code_rows {
                    let rsy = offset_y + cr.y;
                    if rsy + cr.height < clip.min.y - 10.0 || rsy > clip.max.y + 10.0 {
                        continue;
                    }
                    let ra = alpha_for_y(rsy + cr.height * 0.5);
                    for (rx, lay, col) in &cr.runs {
                        let ty = rsy + (cr.height - lay.size.y) * 0.5;
                        p.text(vec2(left_x + *rx, ty), lay, col.fade(ra));
                    }
                    cursor_pos = Some((vec2(left_x + cr.end_x, rsy + cr.height * 0.5), 15.0));
                }
            }
        }
    }

    if show_cursor && let Some((pos, ch)) = cursor_pos {
        let cursor_rect = Rect::from_center_size(
            vec2((pos.x + 7.0).min(left_x + measure - 2.0), pos.y),
            vec2(3.5, ch),
        );
        p.fill(cursor_rect, Corner::Capsule, DOT_OK.alpha(0.95));
    }

    let _ = p;

    if max_scroll > 1.0 && track_bottom - track_top > 24.0 {
        draw_peek_scrollbar(
            ui,
            stage_area,
            track_top,
            track_bottom,
            view_h,
            total_h,
            max_scroll,
            scroll_from_bottom,
            scroll_grab_offset,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_peek_scrollbar(
    ui: &mut Ui,
    stage_area: Rect,
    track_top: f32,
    track_bottom: f32,
    view_h: f32,
    total_h: f32,
    max_scroll: f32,
    scroll_from_bottom: &mut f32,
    scroll_grab_offset: &mut f32,
) {
    let track_h = (track_bottom - track_top).max(24.0);
    let bar_x_right = stage_area.max.x - 9.0;
    let thumb_len = ((view_h / total_h) * track_h).clamp(32.0f32.min(track_h), track_h);
    let usable_travel = (track_h - thumb_len).max(1.0);

    // `top_frac = 0.0` at oldest top content, `1.0` at live bottom frontier.
    let top_frac = (1.0 - (*scroll_from_bottom / max_scroll)).clamp(0.0, 1.0);
    let thumb_y = track_top + usable_travel * top_frac;

    let hit_rect = Rect::from_min_size(
        vec2(bar_x_right - 12.0, track_top),
        vec2(16.0, track_h),
    );
    let bar_id = ui.make_id("peek_scrollbar_track");
    let resp = ui.interact(bar_id, hit_rect, Sense::Drag);
    if resp.hovered || resp.held {
        ui.ctx.cursor = Cursor::Pointer;
    }

    if resp.pressed {
        let py = ui.ctx.input.press_origin.y;
        if py >= thumb_y && py <= thumb_y + thumb_len {
            *scroll_grab_offset = py - thumb_y;
        } else {
            // Clicking directly on the track centers the thumb under the cursor.
            *scroll_grab_offset = thumb_len * 0.5;
            let new_top = ((py - *scroll_grab_offset - track_top) / usable_travel).clamp(0.0, 1.0);
            *scroll_from_bottom = ((1.0 - new_top) * max_scroll).clamp(0.0, max_scroll);
            ui.ctx.request_repaint();
        }
    }
    if resp.held
        && let Some(ptr) = resp.pointer
    {
        let new_top = ((ptr.y - *scroll_grab_offset - track_top) / usable_travel).clamp(0.0, 1.0);
        let next = ((1.0 - new_top) * max_scroll).clamp(0.0, max_scroll);
        if (next - *scroll_from_bottom).abs() > 0.01 {
            *scroll_from_bottom = next;
            ui.ctx.request_repaint();
        }
    }

    let hot = ui
        .ctx
        .animate_bool(bar_id.with("hot"), resp.hovered || resp.held, Tuning::SNAP);
    let bw = 4.0 + 2.5 * hot;
    let track_rect = Rect::from_min_size(
        vec2(bar_x_right - 4.0, track_top),
        vec2(4.0, track_h),
    );
    let recomputed_top = (1.0 - (*scroll_from_bottom / max_scroll)).clamp(0.0, 1.0);
    let drawn_thumb_y = track_top + usable_travel * recomputed_top;
    let thumb_rect = Rect::from_min_size(
        vec2(bar_x_right - bw, drawn_thumb_y),
        vec2(bw, thumb_len),
    );

    {
        let mut p = ui.ctx.painter(ui.layer, stage_area.intersect(ui.clip));
        p.fill(track_rect, Corner::Capsule, Color::white(0.07 + 0.04 * hot));
        p.fill(thumb_rect, Corner::Capsule, Color::white(0.30 + 0.28 * hot));
    }

    // Subtle "↓ Live" pill when scrolled away from the bottom frontier.
    if *scroll_from_bottom > 24.0 {
        let st = TextStyle::new(11.0).weight(Weight::Semibold);
        let lay = ui.layout_text("↓ Live", &st);
        let pill_w = lay.size.x + 18.0;
        let pill_h = 24.0;
        let pill_rect = Rect::from_min_size(
            vec2(bar_x_right - 16.0 - pill_w, track_bottom - pill_h - 4.0),
            vec2(pill_w, pill_h),
        );
        let live_btn = ui.interact(ui.make_id("peek_jump_live"), pill_rect, Sense::Click);
        if live_btn.hovered {
            ui.ctx.cursor = Cursor::Pointer;
        }
        let lhov = ui
            .ctx
            .animate_bool(live_btn.id.with("hov"), live_btn.hovered, Tuning::SNAP);
        let mut p = ui.ctx.painter(ui.layer, stage_area.intersect(ui.clip));
        p.fill(pill_rect, Corner::Capsule, BG_ELEVATED.lerp(BG_ACTIVE, lhov));
        p.stroke(
            pill_rect,
            Corner::Capsule,
            1.0,
            BORDER.lerp(BORDER_STRONG, lhov),
        );
        p.text(
            vec2(
                pill_rect.center().x - lay.size.x * 0.5,
                pill_rect.center().y - lay.size.y * 0.5,
            ),
            &lay,
            TEXT_PRIMARY,
        );
        if live_btn.clicked() {
            *scroll_from_bottom = 0.0;
            ui.ctx.request_repaint();
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn layout_styled_prose_lines(
    ui: &mut Ui,
    text: &str,
    max_w: f32,
    x_offset: f32,
    font_size: f32,
    line_h: f32,
    base_weight: Weight,
    base_color: Color,
    left_rail: Option<Color>,
    left_rail_x: f32,
    y: &mut f32,
    rows: &mut Vec<VisualRow>,
) {
    let spans = parse_inline_spans(text);
    let plain_st = TextStyle::new(font_size).weight(base_weight);
    let bold_st = TextStyle::new(font_size).weight(Weight::Semibold);
    let code_st = TextStyle::new((font_size - 1.5).max(12.0)).mono();
    let space_w = ui.layout_text(" ", &plain_st).size.x.max(font_size * 0.28);

    let mut cur_runs: Vec<DrawnRun> = Vec::new();
    let mut cur_w = 0.0f32;

    let flush_line = |rows: &mut Vec<VisualRow>,
                      cur_runs: &mut Vec<DrawnRun>,
                      cur_w: &mut f32,
                      y: &mut f32| {
        let runs = std::mem::take(cur_runs);
        let end_x = x_offset + *cur_w;
        rows.push(VisualRow::Text {
            y: *y,
            height: line_h,
            runs,
            left_rail,
            left_rail_x,
            end_x,
            cursor_h: font_size * 0.92,
        });
        *y += line_h;
        *cur_w = 0.0;
    };

    for span in spans {
        match span.kind {
            InlineKind::Code => {
                let lay = ui.layout_text(&span.text, &code_st);
                let pill_w = lay.size.x + 8.0;
                let lead = if cur_runs.is_empty() { 4.0 } else { space_w + 4.0 };
                if !cur_runs.is_empty() && cur_w + lead + pill_w > max_w {
                    flush_line(rows, &mut cur_runs, &mut cur_w, y);
                }
                let x_start = if cur_runs.is_empty() {
                    cur_w + 4.0
                } else {
                    cur_w + space_w + 4.0
                };
                cur_runs.push(DrawnRun {
                    x: x_offset + x_start,
                    layout: lay.clone(),
                    color: PEEK_INLINE_CODE,
                    pill_bg: Some(BG_ELEVATED),
                });
                cur_w = x_start + lay.size.x + 4.0;
            }
            InlineKind::Plain | InlineKind::Bold | InlineKind::Italic => {
                let (st, col) = match span.kind {
                    InlineKind::Bold => (bold_st, PEEK_HEADING),
                    InlineKind::Italic => (plain_st, Color::hex(0xD4D4D8)),
                    _ => (plain_st, base_color),
                };
                for word in span.text.split_whitespace() {
                    let lay = ui.layout_text(word, &st);
                    let w = lay.size.x;
                    let gap = if cur_runs.is_empty() { 0.0 } else { space_w };
                    if !cur_runs.is_empty() && cur_w + gap + w > max_w {
                        flush_line(rows, &mut cur_runs, &mut cur_w, y);
                    }
                    let x_start = if cur_runs.is_empty() { 0.0 } else { cur_w + space_w };
                    cur_runs.push(DrawnRun {
                        x: x_offset + x_start,
                        layout: lay,
                        color: col,
                        pill_bg: None,
                    });
                    cur_w = x_start + w;
                }
            }
        }
    }

    if !cur_runs.is_empty() {
        flush_line(rows, &mut cur_runs, &mut cur_w, y);
    }
}

/// Wraps a single code line at `max_w` while preserving its exact leading indentation.
fn wrap_code_line(line: &str, max_w: f32, char_w: f32) -> Vec<(usize, String)> {
    let leading_spaces = line.chars().take_while(|&c| c == ' ').count();
    let content = &line[leading_spaces..];
    if content.is_empty() {
        return vec![(0, String::new())];
    }

    let max_cols = ((max_w / char_w).floor() as usize).max(20);
    let effective_indent = leading_spaces.min(max_cols.saturating_sub(12));
    let avail_cols = max_cols.saturating_sub(effective_indent).max(12);

    let chars: Vec<char> = content.chars().collect();
    if chars.len() <= avail_cols {
        return vec![(effective_indent, content.to_string())];
    }

    let mut out = Vec::new();
    let mut start = 0usize;
    let mut cur_indent = effective_indent;
    let mut cur_avail = avail_cols;

    while start < chars.len() {
        let remaining = chars.len() - start;
        if remaining <= cur_avail {
            out.push((cur_indent, chars[start..].iter().collect()));
            break;
        }
        let end = start + cur_avail;
        // Prefer breaking on a space or punctuation boundary.
        let split_at = (start + (cur_avail / 2)..end)
            .rev()
            .find(|&idx| matches!(chars[idx], ' ' | ',' | '(' | '.' | '/'))
            .map(|idx| idx + 1)
            .unwrap_or(end);
        let slice: String = chars[start..split_at].iter().collect();
        out.push((cur_indent, slice.trim_end().to_string()));
        start = split_at;
        while start < chars.len() && chars[start] == ' ' {
            start += 1;
        }
        cur_indent = (effective_indent + 4).min(max_cols.saturating_sub(12));
        cur_avail = max_cols.saturating_sub(cur_indent).max(12);
    }
    out
}

/// Lightweight nocturnal syntax tokenizer for Python / Rust / JS / TS / JSON / Bash.
fn tokenize_code_line(line: &str) -> Vec<(String, Color)> {
    let chars: Vec<char> = line.chars().collect();
    let mut out: Vec<(String, Color)> = Vec::new();
    let mut i = 0usize;

    while i < chars.len() {
        let ch = chars[i];

        // Line comments: # or //
        if ch == '#' || (ch == '/' && chars.get(i + 1) == Some(&'/')) {
            out.push((chars[i..].iter().collect(), SYN_COMMENT));
            break;
        }

        // String literals (including Python prefixes f"...", r"...", b"...")
        let is_prefixed_str = matches!(ch, 'f' | 'r' | 'b' | 'u')
            && matches!(chars.get(i + 1), Some('"' | '\''));
        if ch == '"' || ch == '\'' || is_prefixed_str {
            let start = i;
            let quote = if is_prefixed_str {
                i += 1;
                chars[i]
            } else {
                ch
            };
            i += 1;
            while i < chars.len() {
                if chars[i] == '\\' && i + 1 < chars.len() {
                    i += 2;
                    continue;
                }
                if chars[i] == quote {
                    i += 1;
                    break;
                }
                i += 1;
            }
            out.push((chars[start..i].iter().collect(), SYN_STRING));
            continue;
        }

        // Numeric literals
        if ch.is_ascii_digit() {
            let start = i;
            i += 1;
            while i < chars.len()
                && (chars[i].is_ascii_alphanumeric() || chars[i] == '.' || chars[i] == '_')
            {
                i += 1;
            }
            out.push((chars[start..i].iter().collect(), SYN_NUMBER));
            continue;
        }

        // Identifiers / keywords / types
        if ch.is_ascii_alphabetic() || ch == '_' {
            let start = i;
            i += 1;
            while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                i += 1;
            }
            let ident: String = chars[start..i].iter().collect();
            let color = if is_code_keyword(&ident) {
                SYN_KEYWORD
            } else if is_code_type(&ident) {
                SYN_TYPE
            } else {
                SYN_DEFAULT
            };
            out.push((ident, color));
            continue;
        }

        // Whitespace run
        if ch.is_whitespace() {
            let start = i;
            while i < chars.len() && chars[i].is_whitespace() {
                i += 1;
            }
            out.push((chars[start..i].iter().collect(), SYN_DEFAULT));
            continue;
        }

        // Punctuation / operators
        let start = i;
        while i < chars.len()
            && !chars[i].is_ascii_alphanumeric()
            && !chars[i].is_whitespace()
            && !matches!(chars[i], '_' | '"' | '\'' | '#')
            && !(chars[i] == '/' && chars.get(i + 1) == Some(&'/'))
        {
            i += 1;
        }
        out.push((chars[start..i].iter().collect(), SYN_PUNCT));
    }

    out
}

fn is_code_keyword(word: &str) -> bool {
    matches!(
        word,
        "def"
            | "class"
            | "return"
            | "import"
            | "from"
            | "as"
            | "try"
            | "except"
            | "finally"
            | "raise"
            | "with"
            | "if"
            | "elif"
            | "else"
            | "for"
            | "while"
            | "break"
            | "continue"
            | "pass"
            | "in"
            | "not"
            | "and"
            | "or"
            | "is"
            | "lambda"
            | "yield"
            | "async"
            | "await"
            | "True"
            | "False"
            | "None"
            | "fn"
            | "let"
            | "mut"
            | "pub"
            | "struct"
            | "enum"
            | "impl"
            | "trait"
            | "match"
            | "use"
            | "mod"
            | "const"
            | "static"
            | "where"
            | "loop"
            | "true"
            | "false"
            | "null"
            | "function"
            | "export"
            | "default"
            | "interface"
            | "type"
            | "self"
            | "Self"
    )
}

fn is_code_type(word: &str) -> bool {
    if matches!(
        word,
        "dict"
            | "list"
            | "set"
            | "tuple"
            | "str"
            | "int"
            | "float"
            | "bool"
            | "bytes"
            | "usize"
            | "isize"
            | "u8"
            | "u16"
            | "u32"
            | "u64"
            | "i32"
            | "i64"
            | "f32"
            | "f64"
    ) {
        return true;
    }
    let mut chars = word.chars();
    matches!(chars.next(), Some(c) if c.is_ascii_uppercase())
        && chars.any(|c| c.is_ascii_lowercase())
}

fn rfc_action_button(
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
    let st = TextStyle::new(11.5).weight(if primary {
        Weight::Semibold
    } else {
        Weight::Medium
    });
    let lay = ui.layout_text(label, &st);
    let dot_w = if dot.is_some() { 11.0 } else { 0.0 };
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
            Rect::from_center_size(vec2(tx + 3.0, cy), Vec2::splat(6.0)),
            Corner::Capsule,
            dot_col,
        );
        tx += 11.0;
    }
    p.text(vec2(tx, cy - lay.size.y * 0.5), &lay, fg);
    enabled && resp.clicked()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn truncated_leading_code_block_recovers_fences_and_indentation() {
        let sample = "\
    extra = sorted(live - expected)
    return {\"ok\": ok}
```

New:
```python
def _check_atheris() -> dict[str, Any]:
    try:
        import atheris
    except ImportError as exc:
        return {\"ok\": False}";

        let blocks = parse_markdown_blocks(sample);
        assert!(matches!(blocks.first(), Some(MdBlock::Code { lang: None, .. })));
        assert!(blocks.iter().any(|b| matches!(b, MdBlock::Paragraph { text } if text == "New:")));
        let py_block = blocks.iter().find_map(|b| match b {
            MdBlock::Code {
                lang: Some(l),
                lines,
            } if l == "python" => Some(lines),
            _ => None,
        });
        let lines = py_block.expect("python code block parsed");
        assert_eq!(lines[0], "def _check_atheris() -> dict[str, Any]:");
        assert_eq!(lines[1], "    try:");
        assert_eq!(lines[2], "        import atheris");
    }

    #[test]
    fn inline_markdown_handles_streaming_unclosed_tokens() {
        let spans = parse_inline_spans("Use **strict `check()` and **unclosed");
        assert!(spans.iter().any(|s| s.kind == InlineKind::Bold));
        let unclosed_code = parse_inline_spans("Calling `check_atheris");
        assert_eq!(unclosed_code.len(), 2);
        assert_eq!(unclosed_code[1].kind, InlineKind::Code);
        assert_eq!(unclosed_code[1].text, "check_atheris");
    }

    #[test]
    fn auto_cycle_holds_model_for_dwell_then_rotates() {
        let mut state = TokenPeekTabState {
            auto_interval_idx: 0, // 5s dwell
            ..Default::default()
        };
        let t0 = Instant::now();
        let live_models = vec!["ornith".to_string(), "qwen4".to_string()];
        let live = LiveDataState::default();

        let first = resolve_auto_model(&mut state, &live_models, &live, t0);
        assert_eq!(first, "ornith");

        // Before 5s elapsed: stays locked (no back-and-forth spam).
        let still_first =
            resolve_auto_model(&mut state, &live_models, &live, t0 + Duration::from_secs(3));
        assert_eq!(still_first, "ornith");

        // At 5s elapsed: rotates cleanly to next live model.
        let rotated =
            resolve_auto_model(&mut state, &live_models, &live, t0 + Duration::from_secs(5));
        assert_eq!(rotated, "qwen4");

        // Another 5s later: rotates back cleanly.
        let back =
            resolve_auto_model(&mut state, &live_models, &live, t0 + Duration::from_secs(10));
        assert_eq!(back, "ornith");
    }

    #[test]
    fn markdown_and_code_helpers_handle_multibyte_and_malformed_streams() {
        let nasty = "\
# Heading — with **bold** and `code — 🚀`
> quote with “curly” quotes • and arrows →
1. First item — `fn foo()`
   - Nested bullet — 日本語
<think>
Reasoning — with *unclosed italic and `unclosed code
</think>
---
~~~python
# comment — UTF-8 🚀
msg = f\"value={123} — ok\"
very_long_line = \"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\"
";
        let blocks = parse_markdown_blocks(nasty);
        assert!(blocks.iter().any(|b| matches!(b, MdBlock::Heading { level: 1, .. })));
        assert!(blocks.iter().any(|b| matches!(b, MdBlock::Quote { .. })));
        assert!(blocks.iter().any(|b| matches!(b, MdBlock::Thinking { .. })));
        assert!(blocks.iter().any(|b| matches!(b, MdBlock::Rule)));
        assert!(blocks.iter().any(|b| matches!(b, MdBlock::Code { lang: Some(l), .. } if l == "python")));

        let wrapped = wrap_code_line(
            "        msg = \"hello — world • 日本語 🚀 foo bar baz qux quux corge\"",
            240.0,
            8.0,
        );
        assert!(wrapped.len() >= 2);
        assert_eq!(wrapped[0].0, 8);
        assert!(wrapped[1].0 >= 8);

        let toks = tokenize_code_line("def f(): return \"—🚀\" # comment •");
        assert!(toks.iter().any(|(t, c)| t == "def" && *c == SYN_KEYWORD));
        assert!(toks.iter().any(|(t, c)| t == "\"—🚀\"" && *c == SYN_STRING));
        assert!(toks.iter().any(|(t, c)| t.starts_with('#') && *c == SYN_COMMENT));
    }

    #[test]
    fn auto_cycle_handles_dropouts_and_idle_models() {
        let mut state = TokenPeekTabState {
            auto_interval_idx: 0, // 5s
            ..Default::default()
        };
        let t0 = Instant::now();
        let mut live = LiveDataState::default();
        live.peek_buffers.insert("ornith".into(), "text".into());

        // Starts on both live models.
        let active = vec!["ornith".to_string(), "qwen4".to_string()];
        assert_eq!(resolve_auto_model(&mut state, &active, &live, t0), "ornith");

        // Second model finishes -> stays on ornith without error.
        let only_one = vec!["ornith".to_string()];
        assert_eq!(
            resolve_auto_model(&mut state, &only_one, &live, t0 + Duration::from_secs(2)),
            "ornith"
        );

        // All models go idle -> retains last shown model that still has buffered text.
        assert_eq!(
            resolve_auto_model(&mut state, &[], &live, t0 + Duration::from_secs(12)),
            "ornith"
        );
    }

    #[test]
    fn turn_separator_resets_unclosed_code_and_think_blocks() {
        let stream = "\
```python title=\"broken.py\"
def cut_off():
    x = 1

───

## Next Turn Heading
Prose after truncated code **must** render normally.
<think>inline reasoning</think>
````markdown
```rust
fn nested() {}
```
````
Done!";
        let blocks = parse_markdown_blocks(stream);
        assert!(matches!(
            blocks.first(),
            Some(MdBlock::Code { lang: Some(l), .. }) if l == "python"
        ));
        assert!(blocks.iter().any(|b| matches!(b, MdBlock::Rule)));
        assert!(blocks.iter().any(|b| matches!(b, MdBlock::Heading { level: 2, text } if text == "Next Turn Heading")));
        assert!(blocks.iter().any(|b| matches!(b, MdBlock::Paragraph { text } if text.contains("must"))));
        assert!(blocks.iter().any(|b| matches!(b, MdBlock::Thinking { text } if text == "inline reasoning")));
        let md_block = blocks.iter().find_map(|b| match b {
            MdBlock::Code { lang: Some(l), lines } if l == "markdown" => Some(lines),
            _ => None,
        });
        let nested_lines = md_block.expect("4-backtick outer fence preserves inner ```rust");
        assert!(nested_lines.iter().any(|l| l == "```rust"));
        assert!(blocks.iter().any(|b| matches!(b, MdBlock::Paragraph { text } if text == "Done!")));
    }

    #[test]
    fn peek_source_display_tags_remote_nodes_without_duplicating_prefix() {
        assert_eq!(
            format_peek_source_display(
                "colab/ornith-ai/Ornith-1.5-122B",
                None,
                Some("colab")
            ),
            "[colab] ornith-ai/Ornith-1.5-122B"
        );
        assert_eq!(
            format_peek_source_display(
                "nyx/gemma-4-26B-A4B-it",
                Some("gemma-4-26B-A4B-it"),
                Some("nyx")
            ),
            "[nyx] gemma-4-26B-A4B-it"
        );
        assert_eq!(
            format_peek_source_display(
                "req-1",
                Some("[colab] ornith-ai/Ornith-1.5-122B · #1"),
                Some("colab")
            ),
            "[colab] ornith-ai/Ornith-1.5-122B · #1"
        );
        assert_eq!(
            format_peek_source_display("qwen4", Some("qwen4 · #2"), None),
            "qwen4 · #2"
        );
    }

    #[test]
    fn fleet_strip_node_filter_matches_local_and_remote_streams() {
        assert!(stream_matches_node_filter("qwen4#1", None, None));
        assert!(stream_matches_node_filter("qwen4#1", None, Some("local")));
        assert!(!stream_matches_node_filter(
            "colab/model#2",
            Some("colab"),
            Some("local")
        ));
        assert!(stream_matches_node_filter(
            "colab/model#2",
            Some("colab"),
            Some("COLAB")
        ));
        assert!(stream_matches_node_filter(
            "nyx/gemma-4#3",
            None,
            Some("NYX")
        ));
        assert!(!stream_matches_node_filter(
            "nyx/gemma-4#3",
            Some("nyx"),
            Some("colab")
        ));
    }
}
