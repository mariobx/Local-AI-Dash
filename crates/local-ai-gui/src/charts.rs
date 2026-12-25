#![forbid(unsafe_code)]

use local_ai_core::DashboardSnapshot;
use rust_glass::accessibility::Role;
use rust_glass::context::Cursor;
use rust_glass::paint::Feather;
use rust_glass::prelude::*;

use crate::theme::draw_glass_card_frame;

const BYTES_PER_GIB: f64 = 1024.0 * 1024.0 * 1024.0;

// RFC-LLM OLED Dark Mode surface & border tokens.
const OLED_SURFACE: Color = Color::hex(0x121214);
const OLED_ELEVATED: Color = Color::hex(0x18181B);
const OLED_ACTIVE: Color = Color::hex(0x242428);
const OLED_WELL: Color = Color::hex(0x070709);
const OLED_TEXT: Color = Color::hex(0xF5F5F7);
const OLED_TEXT_SECONDARY: Color = Color::hex(0xA1A1AA);
const OLED_TEXT_MUTED: Color = Color::hex(0x71717A);

// Refined memory composition segment tones.
const MEM_AI_MODELS: Color = Color::hex(0xD4D4D8);
const MEM_SYSTEM_OS: Color = Color::hex(0x5B7380);
const MEM_ZFS_ARC: Color = Color::hex(0xC89B3C);
const MEM_CACHED: Color = Color::hex(0x3F3F46);

#[derive(Debug, Clone)]
pub struct ChartSeries {
    pub label: String,
    pub unit: String,
    pub avg: Vec<f64>,
    pub max: Vec<f64>,
    pub accent: Color,
}

#[derive(Debug, Clone)]
pub struct MetricCardData {
    pub id: String,
    pub title: String,
    pub value: String,
    pub subtitle: String,
    pub points: Vec<f64>,
    pub accent: Color,
}

struct CardPalette {
    fill: Color,
    elevated: Color,
    active: Color,
    well: Color,
    border: Color,
    border_subtle: Color,
    border_strong: Color,
    grid: Color,
    grid_base: Color,
    text: Color,
    secondary: Color,
    muted: Color,
    pill_border: Color,
}

impl CardPalette {
    fn for_surface(surface: Surface) -> Self {
        if surface.darkness() > 0.5 {
            Self {
                fill: OLED_SURFACE,
                elevated: OLED_ELEVATED,
                active: OLED_ACTIVE,
                well: OLED_WELL,
                border: Color::white(0.14),
                border_subtle: Color::white(0.08),
                border_strong: Color::white(0.36),
                grid: Color::white(0.08),
                grid_base: Color::white(0.14),
                text: OLED_TEXT,
                secondary: OLED_TEXT_SECONDARY,
                muted: OLED_TEXT_MUTED,
                pill_border: Color::white(0.16),
            }
        } else {
            Self {
                fill: Color::rgba(1.0, 1.0, 1.0, 0.92),
                elevated: Color::hex(0xF4F4F5),
                active: Color::hex(0xE4E4E7),
                well: Color::hex(0xFAFAFA),
                border: Color::black(0.12),
                border_subtle: Color::black(0.08),
                border_strong: Color::black(0.32),
                grid: Color::black(0.07),
                grid_base: Color::black(0.14),
                text: Color::hex(0x18181B),
                secondary: Color::hex(0x52525B),
                muted: Color::hex(0x71717A),
                pill_border: Color::black(0.14),
            }
        }
    }
}

fn safe_non_neg(value: f64) -> f64 {
    if value.is_finite() {
        value.max(0.0)
    } else {
        0.0
    }
}

fn sanitize_series(points: &[f64]) -> Vec<f64> {
    points.iter().map(|&v| safe_non_neg(v)).collect()
}

fn nice_ceil(value: f64) -> f64 {
    if !value.is_finite() || value <= 0.0 {
        return 1.0;
    }
    let exp = value.log10().floor();
    let base = 10.0_f64.powf(exp);
    let frac = value / base;
    let nice = if frac <= 1.0 {
        1.0
    } else if frac <= 1.5 {
        1.5
    } else if frac <= 2.0 {
        2.0
    } else if frac <= 2.5 {
        2.5
    } else if frac <= 5.0 {
        5.0
    } else if frac <= 7.5 {
        7.5
    } else {
        10.0
    };
    nice * base
}

fn chart_bounds(unit: &str, avg: &[f64], max: &[f64]) -> (f64, f64) {
    let mut hi = 0.0_f64;
    for &v in avg.iter().chain(max.iter()) {
        if v.is_finite() && v > hi {
            hi = v;
        }
    }
    if unit == "%" {
        return (0.0, 100.0_f64.max(nice_ceil(hi)));
    }
    if hi <= 0.0 {
        let fallback = match unit {
            "W" => 100.0,
            "°C" | "C" => 100.0,
            "MHz" => 1000.0,
            "RPM" => 3000.0,
            "GiB" | "GB" => 16.0,
            "tok/s" => 50.0,
            "MB/s" => 100.0,
            _ => 10.0,
        };
        return (0.0, fallback);
    }
    (0.0, nice_ceil(hi * 1.12).max(1.0))
}

fn format_value(value: f64, unit: &str) -> String {
    if !value.is_finite() {
        return if unit.is_empty() {
            "--".to_string()
        } else {
            format!("-- {unit}")
        };
    }
    let num = match unit {
        "%" => format!("{value:.1}"),
        "MHz" | "RPM" | "mV" => format!("{value:.0}"),
        "°C" | "C" => format!("{value:.1}"),
        "W" => {
            if value >= 100.0 {
                format!("{value:.0}")
            } else {
                format!("{value:.1}")
            }
        }
        "GiB" | "GB" => format!("{value:.1}"),
        "tok/s" | "MB/s" => {
            if value >= 100.0 {
                format!("{value:.0}")
            } else {
                format!("{value:.1}")
            }
        }
        _ => {
            if value.abs() >= 100.0 {
                format!("{value:.0}")
            } else if value.abs() >= 10.0 {
                format!("{value:.1}")
            } else {
                format!("{value:.2}")
            }
        }
    };
    if unit.is_empty() {
        num
    } else if unit == "%" || unit == "°C" {
        format!("{num}{unit}")
    } else {
        format!("{num} {unit}")
    }
}

fn format_axis(value: f64, unit: &str) -> String {
    if !value.is_finite() {
        return "--".to_string();
    }
    let num = if value >= 10.0 || value == 0.0 || value.fract().abs() < 0.05 {
        format!("{value:.0}")
    } else {
        format!("{value:.1}")
    };
    if unit == "%" || unit == "°C" {
        format!("{num}{unit}")
    } else if unit.is_empty() {
        num
    } else {
        format!("{num} {unit}")
    }
}

fn sample_at(samples: &[f64], t: f32) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    if samples.len() == 1 {
        return samples[0];
    }
    let pos = (t.clamp(0.0, 1.0)) * (samples.len() - 1) as f32;
    let i0 = pos.floor() as usize;
    let i1 = (i0 + 1).min(samples.len() - 1);
    let frac = (pos - i0 as f32) as f64;
    samples[i0] + (samples[i1] - samples[i0]) * frac
}

fn map_point(idx: usize, count: usize, value: f64, min_v: f64, max_v: f64, plot: Rect) -> Vec2 {
    let x = if count <= 1 {
        plot.right()
    } else {
        plot.left() + (idx as f32 / (count - 1) as f32) * plot.width()
    };
    let span = (max_v - min_v).max(1e-6);
    let norm = ((value - min_v) / span).clamp(0.0, 1.0) as f32;
    let y = plot.bottom() - norm * plot.height();
    vec2(x, y)
}

pub fn draw_area_chart(
    ui: &mut Ui,
    title: &str,
    unit: &str,
    avg_points: &[f64],
    max_points: &[f64],
    accent: Color,
    height: f32,
) {
    let w = ui.available_width().max(200.0);
    let h = height.max(112.0);
    let card = ui.allocate(vec2(w, h));
    let dark = ui.surface.darkness() > 0.5;
    let pal = CardPalette::for_surface(ui.surface);

    let avg = sanitize_series(avg_points);
    let max_s = sanitize_series(max_points);
    let has_data = !avg_points.is_empty() && avg_points.iter().any(|v| v.is_finite());

    let (min_v, max_v) = chart_bounds(unit, &avg, &max_s);
    let current = avg.last().copied();
    let peak = avg
        .iter()
        .chain(max_s.iter())
        .copied()
        .fold(None::<f64>, |acc, v| Some(acc.map_or(v, |a| a.max(v))));

    // Pre-layout text before borrowing Painter.
    let title_layout = ui.layout_text(title, &TextStyle::new(13.0).weight(Weight::Semibold));
    let live_str = if has_data {
        format_value(current.unwrap_or(0.0), unit)
    } else {
        "--".to_string()
    };
    let live_layout = ui.layout_text(&live_str, &TextStyle::new(13.5).weight(Weight::Semibold).mono());
    let peak_str = if has_data {
        format!("Peak {}", format_value(peak.unwrap_or(0.0), unit))
    } else {
        "No data".to_string()
    };
    let peak_layout = ui.layout_text(&peak_str, &TextStyle::new(10.5).weight(Weight::Medium).mono());

    let axis_style = TextStyle::new(10.0).mono();
    let top_axis = ui.layout_text(&format_axis(max_v, unit), &axis_style);
    let mid_axis = ui.layout_text(&format_axis((min_v + max_v) * 0.5, unit), &axis_style);
    let min_axis = ui.layout_text(&format_axis(min_v, unit), &axis_style);
    let empty_layout = ui.layout_text(
        "Waiting for telemetry samples...",
        &TextStyle::new(11.5).weight(Weight::Medium),
    );

    let gutter_w = top_axis
        .size
        .x
        .max(mid_axis.size.x)
        .max(min_axis.size.x)
        .clamp(42.0, 74.0)
        + 10.0;

    let well = Rect {
        min: vec2(card.left() + 14.0 + gutter_w, card.top() + 40.0),
        max: vec2(card.right() - 14.0, card.bottom() - 12.0),
    };
    let plot = Rect {
        min: vec2(well.left() + 8.0, well.top() + 10.0),
        max: vec2(well.right() - 8.0, well.bottom() - 10.0),
    };

    let mut p = ui.painter();

    // Frosted OLED Liquid Glass card frame with crisp 1pt specular rim.
    if dark {
        draw_glass_card_frame(&mut p, card, 12.0, false);
    } else {
        p.fill(card, 12.0, pal.fill);
        p.stroke(card, 12.0, 1.0, pal.border);
    }

    // Header row: restrained 6px dot + title left, live readout + monochrome peak pill right.
    let header_cy = card.top() + 21.0;
    let dot_c = vec2(card.left() + 17.0, header_cy);
    p.fill(
        Rect::from_center_size(dot_c, Vec2::splat(6.0)),
        Corner::Capsule,
        if has_data { accent } else { pal.muted },
    );
    p.text(
        vec2(card.left() + 27.0, header_cy - title_layout.size.y * 0.5),
        &title_layout,
        pal.text,
    );

    let pill_w = peak_layout.size.x + 16.0;
    let pill_h = 20.0;
    let pill_rect = Rect::from_min_size(
        vec2(card.right() - 14.0 - pill_w, header_cy - pill_h * 0.5),
        vec2(pill_w, pill_h),
    );
    p.fill(pill_rect, Corner::Capsule, pal.elevated);
    p.stroke(pill_rect, Corner::Capsule, 1.0, pal.pill_border);
    p.text_centered(pill_rect, &peak_layout, pal.secondary, 1.0);

    let live_x = pill_rect.left() - 10.0 - live_layout.size.x;
    if live_x > card.left() + 36.0 + title_layout.size.x {
        p.text(
            vec2(live_x, header_cy - live_layout.size.y * 0.5),
            &live_layout,
            if has_data { pal.text } else { pal.muted },
        );
    }

    if plot.width() < 24.0 || plot.height() < 24.0 {
        return;
    }

    // Recessed #070709 plot well with subtle 1pt hairline border.
    p.fill(well, 8.0, pal.well);
    p.stroke(well, 8.0, 1.0, pal.border_subtle);

    // Subtle horizontal gridlines inside well at 0%, 25%, 50%, 75%, 100%.
    for step in 0..=4 {
        let frac = step as f32 / 4.0;
        let y = plot.bottom() - frac * plot.height();
        let line_color = if step == 0 { pal.grid_base } else { pal.grid };
        p.line(vec2(plot.left(), y), vec2(plot.right(), y), 0.75, line_color);
    }

    // Right-aligned Y-axis labels in left gutter.
    let label_right = well.left() - 8.0;
    p.text(
        vec2(label_right - top_axis.size.x, plot.top() - top_axis.size.y * 0.5),
        &top_axis,
        pal.muted,
    );
    p.text(
        vec2(
            label_right - mid_axis.size.x,
            plot.center().y - mid_axis.size.y * 0.5,
        ),
        &mid_axis,
        pal.muted,
    );
    p.text(
        vec2(label_right - min_axis.size.x, plot.bottom() - min_axis.size.y * 0.5),
        &min_axis,
        pal.muted,
    );

    if !has_data {
        p.text_centered(well, &empty_layout, pal.muted, 1.0);
        return;
    }

    let span = (max_v - min_v).max(1e-6);

    // Subtle area fill beneath the avg curve (alpha 0.16 -> 0.01).
    if avg.len() >= 2 {
        let step_px = (plot.width() / 180.0).max(2.0);
        let mut x = plot.left();
        while x < plot.right() {
            let x1 = (x + step_px).min(plot.right());
            let xm = (x + x1) * 0.5;
            let t = (xm - plot.left()) / plot.width();
            let v = sample_at(&avg, t);
            let norm = ((v - min_v) / span).clamp(0.0, 1.0) as f32;
            let col_h = norm * plot.height();
            if col_h > 0.75 {
                let col_rect = Rect {
                    min: vec2(x, plot.bottom() - col_h),
                    max: vec2(x1 + 0.35, plot.bottom()),
                };
                let top_alpha = 0.06 + 0.10 * norm;
                p.gradient(
                    col_rect,
                    0.0,
                    accent.fade(top_alpha),
                    accent.fade(0.01),
                    vec2(0.0, 1.0),
                );
            }
            x = x1;
        }
    }

    // Optional peak (max) line at restrained 1.0pt.
    if max_s.len() >= 2 {
        for i in 0..(max_s.len() - 1) {
            let a = map_point(i, max_s.len(), max_s[i], min_v, max_v, plot);
            let b = map_point(i + 1, max_s.len(), max_s[i + 1], min_v, max_v, plot);
            p.line(a, b, 1.0, accent.fade(0.32));
        }
    }

    // Primary avg polyline at crisp 1.8pt.
    if avg.len() >= 2 {
        for i in 0..(avg.len() - 1) {
            let a = map_point(i, avg.len(), avg[i], min_v, max_v, plot);
            let b = map_point(i + 1, avg.len(), avg[i + 1], min_v, max_v, plot);
            p.line(a, b, 1.8, accent);
        }
    } else if let Some(&only) = avg.first() {
        let pt = map_point(0, 1, only, min_v, max_v, plot);
        p.line(vec2(plot.left(), pt.y), pt, 1.8, accent.fade(0.65));
    }

    // Subtle live endpoint dot with faint ring.
    if let Some(&last_v) = avg.last() {
        let end_pt = map_point(avg.len().saturating_sub(1), avg.len(), last_v, min_v, max_v, plot);
        let ring = Rect::from_center_size(end_pt, Vec2::splat(11.0));
        p.fill(ring, Corner::Capsule, accent.fade(0.16));
        p.stroke(ring, Corner::Capsule, 1.0, accent.fade(0.28));
        p.fill(
            Rect::from_center_size(end_pt, Vec2::splat(5.5)),
            Corner::Capsule,
            accent,
        );
        p.fill(
            Rect::from_center_size(end_pt, Vec2::splat(2.0)),
            Corner::Capsule,
            pal.text,
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub fn draw_sparkline_card(
    ui: &mut Ui,
    id: &str,
    title: &str,
    value_str: &str,
    subtitle: &str,
    points: &[f64],
    accent: Color,
    selected: bool,
) -> Response {
    let w = ui.available_width().clamp(200.0, 280.0);
    let h = 76.0;
    let rect = ui.allocate(vec2(w, h));
    let widget_id = ui.make_id(("sparkline_card", id));
    let res = ui.interact(widget_id, rect, Sense::Click);
    if res.hovered {
        ui.ctx.cursor = Cursor::Pointer;
    }
    if let Some(node) = ui.access(res.id, Role::Button, rect) {
        node.label(format!("{title}: {value_str}")).selected(selected);
    }

    let dark = ui.surface.darkness() > 0.5;
    let pal = CardPalette::for_surface(ui.surface);

    // Pre-layout text before painting.
    let title_layout = ui.layout_text(title, &TextStyle::new(11.5).weight(Weight::Medium));
    let value_layout = ui.layout_text(value_str, &TextStyle::new(16.5).weight(Weight::Semibold).mono());
    let sub_layout = ui.layout_text(subtitle, &TextStyle::new(10.5));

    let clean = sanitize_series(points);
    let has_data = !points.is_empty() && points.iter().any(|v| v.is_finite());

    let spark_w = (rect.width() * 0.34).clamp(64.0, 90.0);
    let spark_h = 34.0;
    let spark_rect = Rect::from_min_size(
        vec2(rect.right() - 12.0 - spark_w, rect.bottom() - 13.0 - spark_h),
        vec2(spark_w, spark_h),
    );

    let mut p = ui.painter();
    if dark {
        draw_glass_card_frame(&mut p, rect, 10.0, selected);
        if res.hovered && !selected {
            p.fill(rect, 10.0, Color::white(0.035));
            p.stroke(rect, 10.0, 1.0, Color::white(0.24));
        }
    } else {
        // Matches RFC-LLM think.html .file-item / .file-item.active.
        let fill = if selected {
            pal.active
        } else if res.hovered {
            pal.elevated
        } else {
            pal.fill
        };
        let border = if selected {
            pal.border_strong
        } else if res.hovered {
            pal.border
        } else {
            pal.border_subtle
        };
        p.fill(rect, 10.0, fill);
        p.stroke(rect, 10.0, 1.0, border);
    }

    let text_x = rect.left() + 12.0;
    let title_y = rect.top() + 10.0;
    let dot_c = vec2(text_x + 3.0, title_y + title_layout.size.y * 0.5);
    p.fill(
        Rect::from_center_size(dot_c, Vec2::splat(6.0)),
        Corner::Capsule,
        if has_data || selected { accent } else { pal.muted },
    );
    p.text(
        vec2(text_x + 12.0, title_y),
        &title_layout,
        if selected { pal.text } else { pal.secondary },
    );
    p.text(vec2(text_x, rect.top() + 28.0), &value_layout, pal.text);
    p.text(
        vec2(text_x, rect.bottom() - 11.0 - sub_layout.size.y),
        &sub_layout,
        pal.muted,
    );

    // Clean thin sparkline plot.
    if has_data && clean.len() >= 2 {
        let hi = clean.iter().copied().fold(0.0_f64, f64::max).max(1.0);
        let lo = 0.0;
        let top_bound = hi * 1.12;
        let span = (top_bound - lo).max(1e-6);

        let step_px = (spark_rect.width() / 36.0).max(2.0);
        let mut x = spark_rect.left();
        while x < spark_rect.right() {
            let x1 = (x + step_px).min(spark_rect.right());
            let xm = (x + x1) * 0.5;
            let t = (xm - spark_rect.left()) / spark_rect.width();
            let v = sample_at(&clean, t);
            let norm = ((v - lo) / span).clamp(0.0, 1.0) as f32;
            let col_h = norm * spark_rect.height();
            if col_h > 0.75 {
                let col_rect = Rect {
                    min: vec2(x, spark_rect.bottom() - col_h),
                    max: vec2(x1 + 0.3, spark_rect.bottom()),
                };
                p.gradient(
                    col_rect,
                    0.0,
                    accent.fade(if selected { 0.14 } else { 0.09 }),
                    accent.fade(0.005),
                    vec2(0.0, 1.0),
                );
            }
            x = x1;
        }

        let line_color = accent.fade(if selected { 0.96 } else { 0.76 });
        for i in 0..(clean.len() - 1) {
            let a = map_point(i, clean.len(), clean[i], lo, top_bound, spark_rect);
            let b = map_point(i + 1, clean.len(), clean[i + 1], lo, top_bound, spark_rect);
            p.line(a, b, 1.25, line_color);
        }

        if let Some(&last_v) = clean.last() {
            let end_pt = map_point(clean.len() - 1, clean.len(), last_v, lo, top_bound, spark_rect);
            if selected {
                p.fill(
                    Rect::from_center_size(end_pt, Vec2::splat(6.5)),
                    Corner::Capsule,
                    accent.fade(0.22),
                );
            }
            p.fill(
                Rect::from_center_size(end_pt, Vec2::splat(3.5)),
                Corner::Capsule,
                line_color,
            );
        }
    } else {
        // Subtle idle baseline.
        let y = spark_rect.bottom() - 2.0;
        p.line(
            vec2(spark_rect.left(), y),
            vec2(spark_rect.right(), y),
            0.75,
            pal.grid,
        );
    }

    res
}

pub fn draw_memory_composition_bar(ui: &mut Ui, snap: &DashboardSnapshot) {
    let hw = &snap.hardware;
    let total_gb = (hw.mem_total_bytes as f64 / BYTES_PER_GIB).max(0.001);
    let ai_gb = safe_non_neg(snap.inference.ai_mem_gb).min(total_gb);
    let zfs_opt_gb = hw
        .zfs_arc
        .as_ref()
        .map(|z| safe_non_neg(z.size_bytes as f64 / BYTES_PER_GIB));
    let zfs_val = zfs_opt_gb
        .unwrap_or(0.0)
        .min((total_gb - ai_gb).max(0.0));
    let mem_used_gb = safe_non_neg(hw.mem_used_bytes as f64 / BYTES_PER_GIB);
    let sys_gb = (mem_used_gb - ai_gb - zfs_val)
        .max(0.0)
        .min((total_gb - ai_gb - zfs_val).max(0.0));
    let cached_gb = safe_non_neg(hw.cached_bytes as f64 / BYTES_PER_GIB)
        .min((total_gb - ai_gb - zfs_val - sys_gb).max(0.0));
    let free_gb = (total_gb - ai_gb - zfs_val - sys_gb - cached_gb).max(0.0);
    let committed_gb = (ai_gb + sys_gb + zfs_val).min(total_gb);

    let is_uma = snap.host.gtt_total_bytes >= snap.host.total_ram_bytes / 4 && snap.host.total_ram_bytes > 0;
    let heading = if is_uma {
        "Unified Memory Composition"
    } else {
        "System Memory Composition"
    };

    let dark = ui.surface.darkness() > 0.5;
    let pal = CardPalette::for_surface(ui.surface);

    let color_ai = MEM_AI_MODELS;
    let color_sys = MEM_SYSTEM_OS;
    let color_zfs = MEM_ZFS_ARC;
    let color_cached = MEM_CACHED;
    let color_free = pal.well;

    let mut legend: Vec<(&str, f64, Color, bool)> = vec![
        ("AI Models", ai_gb, color_ai, false),
        ("System OS", sys_gb, color_sys, false),
    ];
    if zfs_opt_gb.is_some() {
        legend.push(("ZFS ARC", zfs_val, color_zfs, false));
    }
    legend.push(("Cached", cached_gb, color_cached, false));
    legend.push(("Free", free_gb, color_free, true));

    let show_pool = hw.vram_total_bytes > 0 || hw.gtt_total_bytes > 0;
    let w = ui.available_width().max(240.0);

    // Pre-layout text before creating Painter and allocating card height so wrapping is exact.
    let title_layout = ui.layout_text(heading, &TextStyle::new(13.0).weight(Weight::Semibold));
    let total_str = format!("{committed_gb:.1} / {total_gb:.1} GiB");
    let total_layout = ui.layout_text(&total_str, &TextStyle::new(12.5).weight(Weight::Semibold).mono());

    let label_style = TextStyle::new(11.0).weight(Weight::Medium);
    let val_style = TextStyle::new(11.0).mono();
    let legend_layouts: Vec<_> = legend
        .iter()
        .map(|(name, gb, color, outlined)| {
            let nl = ui.layout_text(name, &label_style);
            let vl = ui.layout_text(&format!("{gb:.1} GiB"), &val_style);
            (nl, vl, *color, *outlined)
        })
        .collect();

    let avail_legend_w = (w - 32.0).max(120.0);
    let mut legend_rows = 1_usize;
    let mut cursor_w = 0.0_f32;
    for (nl, vl, _, _) in &legend_layouts {
        let item_w = 12.0 + nl.size.x + 5.0 + vl.size.x + 16.0;
        if cursor_w > 0.0 && cursor_w + item_w - 16.0 > avail_legend_w {
            legend_rows += 1;
            cursor_w = item_w;
        } else {
            cursor_w += item_w;
        }
    }

    let extra_pool_h = if show_pool { 22.0 } else { 0.0 };
    let h = 74.0 + legend_rows as f32 * 20.0 + extra_pool_h;
    let card = ui.allocate(vec2(w, h));

    let pool_layout = if show_pool {
        let vram_used = safe_non_neg(hw.vram_used_bytes as f64 / BYTES_PER_GIB);
        let vram_total = safe_non_neg(hw.vram_total_bytes as f64 / BYTES_PER_GIB);
        let gtt_used = safe_non_neg(hw.gtt_used_bytes as f64 / BYTES_PER_GIB);
        let gtt_total = safe_non_neg(hw.gtt_total_bytes as f64 / BYTES_PER_GIB);
        let headroom = safe_non_neg(snap.headroom.available_gpu_pool_gb);
        let pool_text = if hw.gtt_total_bytes > 0 {
            format!(
                "VRAM {vram_used:.1}/{vram_total:.1} GiB  ·  GTT {gtt_used:.1}/{gtt_total:.1} GiB  ·  GPU Headroom {headroom:.1} GiB"
            )
        } else {
            format!(
                "VRAM {vram_used:.1}/{vram_total:.1} GiB  ·  GPU Headroom {headroom:.1} GiB"
            )
        };
        Some(ui.layout_text(&pool_text, &TextStyle::new(10.5).mono()))
    } else {
        None
    };

    let mut p = ui.painter();
    if dark {
        draw_glass_card_frame(&mut p, card, 12.0, false);
    } else {
        p.fill(card, 12.0, pal.fill);
        p.stroke(card, 12.0, 1.0, pal.border);
    }

    // Title row.
    let header_cy = card.top() + 21.0;
    p.text(
        vec2(card.left() + 16.0, header_cy - title_layout.size.y * 0.5),
        &title_layout,
        pal.text,
    );
    p.text(
        vec2(card.right() - 16.0 - total_layout.size.x, header_cy - total_layout.size.y * 0.5),
        &total_layout,
        pal.secondary,
    );

    // Recessed #070709 capsule track with stacked segments.
    let bar_rect = Rect::from_min_size(
        vec2(card.left() + 16.0, card.top() + 40.0),
        vec2((card.width() - 32.0).max(40.0), 16.0),
    );
    p.fill(bar_rect, Corner::Capsule, pal.well);

    let segments: Vec<(f64, Color)> = if zfs_opt_gb.is_some() {
        vec![
            (ai_gb, color_ai),
            (sys_gb, color_sys),
            (zfs_val, color_zfs),
            (cached_gb, color_cached),
        ]
    } else {
        vec![
            (ai_gb, color_ai),
            (sys_gb, color_sys),
            (cached_gb, color_cached),
        ]
    };

    let mask = p.add_mask(bar_rect, Corner::Capsule, false, Feather::default());
    p.with_mask(mask, |p| {
        let mut x = bar_rect.left();
        let gap = 1.5;
        for (gb, color) in segments {
            let seg_w = ((gb / total_gb) as f32 * bar_rect.width()).max(0.0);
            if seg_w < 1.5 {
                continue;
            }
            let draw_w = (seg_w - gap).max(1.5).min(bar_rect.right() - x);
            if draw_w <= 0.0 {
                break;
            }
            let seg = Rect::from_min_size(vec2(x, bar_rect.top()), vec2(draw_w, bar_rect.height()));
            p.fill(seg, 2.0, color);
            x += seg_w;
            if x >= bar_rect.right() {
                break;
            }
        }
    });
    p.stroke(bar_rect, Corner::Capsule, 1.0, pal.border_subtle);

    // Legend row(s) with crisp 6px dots and exact GiB values.
    let mut lx = card.left() + 16.0;
    let mut ly = bar_rect.bottom() + 13.0;
    let max_x = card.right() - 16.0;
    for (nl, vl, color, outlined) in legend_layouts {
        let item_w = 12.0 + nl.size.x + 5.0 + vl.size.x + 16.0;
        if lx + item_w - 16.0 > max_x && lx > card.left() + 17.0 {
            lx = card.left() + 16.0;
            ly += 20.0;
        }
        let dot_c = vec2(lx + 3.0, ly + nl.size.y * 0.5);
        let dot_rect = Rect::from_center_size(dot_c, Vec2::splat(6.0));
        p.fill(dot_rect, Corner::Capsule, color);
        if outlined {
            p.stroke(dot_rect, Corner::Capsule, 0.85, Color::white(0.24));
        }
        p.text(vec2(lx + 12.0, ly), &nl, pal.secondary);
        p.text(vec2(lx + 12.0 + nl.size.x + 5.0, ly), &vl, pal.text);
        lx += item_w;
    }

    if let Some(pl) = pool_layout {
        p.text(vec2(card.left() + 16.0, card.bottom() - 11.0 - pl.size.y), &pl, pal.muted);
    }
}
