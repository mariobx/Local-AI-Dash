#![forbid(unsafe_code)]

use local_ai_core::{
    BatteryStatus, DashboardSnapshot, HistoryBucket, SensorKind, SensorReading, TelemetrySample,
};
use rust_glass::paint::Feather;
use rust_glass::prelude::*;

use crate::charts::{draw_area_chart, draw_memory_composition_bar, draw_sparkline_card};
use crate::client::LiveDataState;
use crate::fleet_strip::draw_fleet_strip;
use crate::theme::draw_glass_card_frame;

const WINDOWS: &[&str] = &["1m", "5m", "15m", "1h", "6h", "24h"];
const BYTES_PER_GIB: f64 = 1024.0 * 1024.0 * 1024.0;
const RAIL_WIDTH: f32 = 244.0;
const PANE_GAP: f32 = 16.0;
const MAX_SENSORS_PER_GROUP: usize = 5;

// RFC-LLM OLED surface & typography tokens.
const OLED_ELEVATED: Color = Color::hex(0x18181B);
const OLED_TEXT: Color = Color::hex(0xF5F5F7);
const OLED_TEXT_SECONDARY: Color = Color::hex(0xA1A1AA);
const OLED_TEXT_MUTED: Color = Color::hex(0x71717A);

// Restrained muted telemetry line tones (Apple Dark Mode OLED).
const ACCENT_GPU: Color = Color::hex(0xE4E4E7);
const ACCENT_MEM: Color = Color::hex(0x7DA2D6);
const ACCENT_CPU: Color = Color::hex(0x30D158);
const ACCENT_PWR: Color = Color::hex(0xE5A93C);
const ACCENT_TPS: Color = Color::hex(0xA8A3C7);
const ACCENT_ZFS: Color = Color::hex(0xD4A14E);
const ACCENT_TEAL: Color = Color::hex(0x6FA3B0);
const ACCENT_CORAL: Color = Color::hex(0xE06C65);

#[derive(Debug, Clone, Default)]
pub struct PerfTabState {
    pub selected_metric: usize,
    pub selected_window: usize,
}

fn safe_finite(value: f64) -> f64 {
    if value.is_finite() { value } else { 0.0 }
}

fn extract_pair(
    history: &[HistoryBucket],
    f: impl Fn(&TelemetrySample) -> f64,
) -> (Vec<f64>, Vec<f64>) {
    let mut avg = Vec::with_capacity(history.len());
    let mut max = Vec::with_capacity(history.len());
    for b in history {
        avg.push(safe_finite(f(&b.avg)));
        max.push(safe_finite(f(&b.max)));
    }
    (avg, max)
}

fn draw_battery_pill(ui: &mut Ui, bat: &BatteryStatus) {
    let dark = ui.surface.darkness() > 0.5;
    let pct_str = bat
        .capacity_pct
        .map(|p| format!("{p}%"))
        .unwrap_or_else(|| "--".to_string());
    let status_tag = match (bat.ac_online, bat.status.as_deref()) {
        (Some(true), Some(s)) if s.eq_ignore_ascii_case("Full") => "AC Full",
        (Some(true), _) => "AC",
        (_, Some(s)) if s.eq_ignore_ascii_case("Charging") => "Charging",
        (_, Some(s)) if s.eq_ignore_ascii_case("Discharging") => "Battery",
        (Some(false), _) => "Battery",
        _ => "",
    };
    let text = if status_tag.is_empty() {
        format!("{} {pct_str}", bat.name)
    } else {
        format!("{} {pct_str} · {status_tag}", bat.name)
    };
    let dot_color = match (bat.ac_online, bat.capacity_pct) {
        (Some(true), _) => ACCENT_CPU,
        (_, Some(p)) if p <= 20 => ACCENT_CORAL,
        (_, Some(p)) if p <= 40 => ACCENT_PWR,
        _ => ACCENT_TEAL,
    };

    let layout = ui.layout_text(&text, &TextStyle::new(11.0).weight(Weight::Medium).mono());
    let size = vec2(layout.size.x + 26.0, 24.0);
    let pill = ui.allocate(size);

    let bg = if dark { OLED_ELEVATED } else { Color::hex(0xF4F4F5) };
    let border = if dark {
        Color::white(0.14)
    } else {
        Color::black(0.12)
    };
    let text_c = if dark { OLED_TEXT_SECONDARY } else { Color::hex(0x3F3F46) };

    let mut p = ui.painter();
    p.fill(pill, Corner::Capsule, bg);
    p.stroke(pill, Corner::Capsule, 1.0, border);
    let dot_c = vec2(pill.left() + 11.0, pill.center().y);
    p.fill(Rect::from_center_size(dot_c, Vec2::splat(6.0)), Corner::Capsule, dot_color);
    p.text(
        vec2(pill.left() + 19.0, pill.center().y - layout.size.y * 0.5),
        &layout,
        text_c,
    );
}

fn format_sensor_value(s: &SensorReading) -> String {
    if !s.value.is_finite() {
        return "--".to_string();
    }
    match s.kind {
        SensorKind::TemperatureC => format!("{:.1}°C", s.value),
        SensorKind::PowerW => format!("{:.1} W", s.value),
        SensorKind::FanRpm => format!("{:.0} RPM", s.value),
        SensorKind::VoltageMv => format!("{:.0} mV", s.value),
        SensorKind::FrequencyMhz => format!("{:.0} MHz", s.value),
        SensorKind::CurrentMa => format!("{:.0} mA", s.value),
    }
}

fn draw_sensor_group_card(
    ui: &mut Ui,
    title: &str,
    accent: Color,
    items: &[&SensorReading],
    max_items: usize,
) {
    let dark = ui.surface.darkness() > 0.5;
    let divider = if dark {
        Color::white(0.08)
    } else {
        Color::black(0.08)
    };
    let text_primary = if dark { OLED_TEXT } else { Color::hex(0x18181B) };
    let text_secondary = if dark {
        OLED_TEXT_SECONDARY
    } else {
        Color::hex(0x52525B)
    };
    let text_muted = if dark {
        OLED_TEXT_MUTED
    } else {
        Color::hex(0x71717A)
    };

    let shown = items.len().min(max_items);
    let hidden = items.len().saturating_sub(shown);
    let header_h = 30.0;
    let row_h = 21.0;
    let extra_h = if hidden > 0 { 18.0 } else { 0.0 };
    let h = header_h + 8.0 + shown as f32 * row_h + extra_h + 6.0;
    let w = ui.available_width().max(160.0);
    let card = ui.allocate(vec2(w, h));

    let title_l = ui.layout_text(title, &TextStyle::new(11.5).weight(Weight::Semibold));
    let mut row_layouts = Vec::with_capacity(shown);
    for s in &items[..shown] {
        let lbl = if s.label.trim().is_empty() {
            s.chip.as_str()
        } else {
            s.label.as_str()
        };
        let short_lbl = if lbl.chars().count() > 22 {
            let cut: String = lbl.chars().take(21).collect();
            format!("{cut}…")
        } else {
            lbl.to_string()
        };
        let ll = ui.layout_text(&short_lbl, &TextStyle::new(11.0));
        let vl = ui.layout_text(&format_sensor_value(s), &TextStyle::new(11.0).weight(Weight::Medium).mono());
        row_layouts.push((ll, vl));
    }
    let more_l = if hidden > 0 {
        Some(ui.layout_text(&format!("+{hidden} more"), &TextStyle::new(10.0)))
    } else {
        None
    };

    let mut p = ui.painter();
    let header_rect = Rect::from_min_size(card.min, vec2(card.width(), header_h));
    if dark {
        draw_glass_card_frame(&mut p, card, 12.0, false);
        // Frosted header tint clipped cleanly inside the 1pt specular glass rim.
        let mask = p.add_mask(card.shrink(1.0), 11.0, false, Feather::default());
        p.with_mask(mask, |p| {
            p.fill(header_rect, 0.0, Color::white(0.045));
            p.line(
                vec2(card.left(), card.top() + header_h),
                vec2(card.right(), card.top() + header_h),
                1.0,
                divider,
            );
        });
    } else {
        p.fill(card, 12.0, Color::rgba(1.0, 1.0, 1.0, 0.92));

        // Elevated header strip clipped cleanly to the card's top rounded corners (RFC-LLM .step-card).
        let mask = p.add_mask(card, 12.0, false, Feather::default());
        p.with_mask(mask, |p| {
            p.fill(header_rect, 0.0, Color::hex(0xF4F4F5));
            p.line(
                vec2(card.left(), card.top() + header_h),
                vec2(card.right(), card.top() + header_h),
                1.0,
                divider,
            );
        });
        p.stroke(card, 12.0, 1.0, Color::black(0.12));
    }

    let dot_c = vec2(card.left() + 14.0, card.top() + header_h * 0.5);
    p.fill(Rect::from_center_size(dot_c, Vec2::splat(6.0)), Corner::Capsule, accent);
    p.text(
        vec2(card.left() + 24.0, card.top() + header_h * 0.5 - title_l.size.y * 0.5),
        &title_l,
        text_primary,
    );

    let mut ry = card.top() + header_h + 8.0;
    for (ll, vl) in row_layouts {
        p.text(vec2(card.left() + 12.0, ry), &ll, text_secondary);
        p.text(
            vec2(card.right() - 12.0 - vl.size.x, ry),
            &vl,
            text_primary,
        );
        ry += row_h;
    }

    if let Some(ml) = more_l {
        p.text(vec2(card.left() + 12.0, ry + 1.0), &ml, text_muted);
    }
}

fn draw_sensor_grid(ui: &mut Ui, snap: &DashboardSnapshot) {
    let sensors = &snap.hardware.sensors;
    if sensors.is_empty() {
        return;
    }

    let mut temps = Vec::new();
    let mut fans = Vec::new();
    let mut power = Vec::new();
    let mut volts = Vec::new();
    for s in sensors {
        match s.kind {
            SensorKind::TemperatureC => temps.push(s),
            SensorKind::FanRpm => fans.push(s),
            SensorKind::PowerW => power.push(s),
            SensorKind::VoltageMv => volts.push(s),
            SensorKind::FrequencyMhz | SensorKind::CurrentMa => {}
        }
    }

    let mut groups: Vec<(&str, Color, Vec<&SensorReading>)> = Vec::new();
    if !temps.is_empty() {
        groups.push(("Temperatures", ACCENT_CORAL, temps));
    }
    if !fans.is_empty() {
        groups.push(("Cooling Fans", ACCENT_TEAL, fans));
    }
    if !power.is_empty() {
        groups.push(("Power Rails", ACCENT_PWR, power));
    }
    if !volts.is_empty() {
        groups.push(("Voltages", ACCENT_ZFS, volts));
    }

    if groups.is_empty() {
        return;
    }

    ui.space(2.0);
    let cols = if ui.available_width() >= 680.0 {
        groups.len().min(4)
    } else if ui.available_width() >= 420.0 {
        groups.len().min(2)
    } else {
        1
    };

    for chunk in groups.chunks(cols) {
        let gap = 10.0;
        let n = chunk.len();
        let avail = ui.available_width();
        let col_w = ((avail - gap * (n.saturating_sub(1) as f32)) / n as f32).max(160.0);
        let origin = ui.next_pos();
        let mut max_h = 0.0_f32;
        for (i, (title, accent, items)) in chunk.iter().enumerate() {
            let rect = Rect::from_min_size(
                vec2(origin.x + i as f32 * (col_w + gap), origin.y),
                vec2(col_w, 220.0),
            );
            let (_, used) = ui.in_rect_sized(("sensor_grp", *title), rect, |ui| {
                draw_sensor_group_card(ui, title, *accent, items, MAX_SENSORS_PER_GROUP);
            });
            max_h = max_h.max(used.y);
        }
        ui.allocate(vec2(avail, max_h));
    }
}

fn render_left_rail(
    ui: &mut Ui,
    state: &mut PerfTabState,
    snapshot: Option<&DashboardSnapshot>,
    history: &[HistoryBucket],
    has_zfs: bool,
) {
    ui.spacing = 8.0;

    // Pre-extract compact sparkline series.
    let (gpu_avg, gpu_max) = extract_pair(history, |s| s.gpu_busy);
    let (sclk_avg, _) = extract_pair(history, |s| s.sclk_mhz);
    let (mem_avg, _) = extract_pair(history, |s| {
        let pool = safe_finite(s.vram_used_gb) + safe_finite(s.gtt_used_gb);
        if pool > 0.0 {
            pool
        } else {
            safe_finite(s.ai_mem_gb) + safe_finite(s.system_mem_gb)
        }
    });
    let (cpu_avg, _) = extract_pair(history, |s| s.cpu_busy);
    let (pwr_avg, _) = extract_pair(history, |s| s.power_w);
    let (tps_avg, _) = extract_pair(history, |s| s.decode_tps);
    let (zfs_avg, _) = extract_pair(history, |s| s.zfs_arc_gb);

    // 0: GPU Utilization & SCLK
    let gpu_val = snapshot
        .and_then(|s| s.hardware.gpu_busy_pct)
        .filter(|v| v.is_finite())
        .or_else(|| gpu_avg.last().copied().filter(|v| v.is_finite()))
        .map(|v| format!("{v:.1}%"))
        .unwrap_or_else(|| "--".to_string());
    let sclk_sub = snapshot
        .and_then(|s| s.hardware.sclk_mhz)
        .filter(|v| v.is_finite())
        .or_else(|| sclk_avg.last().copied().filter(|&v| v.is_finite() && v > 0.0))
        .map(|v| format!("SCLK {v:.0} MHz"))
        .unwrap_or_else(|| "SCLK --".to_string());
    if draw_sparkline_card(
        ui,
        "gpu",
        "GPU Utilization",
        &gpu_val,
        &sclk_sub,
        &gpu_avg,
        ACCENT_GPU,
        state.selected_metric == 0,
    )
    .clicked()
    {
        state.selected_metric = 0;
    }

    // 1: UMA / VRAM Memory
    let (mem_val, mem_sub) = if let Some(s) = snapshot {
        let hw = &s.hardware;
        let ai_gb = safe_finite(s.inference.ai_mem_gb).max(0.0);
        let pool_used = (hw.vram_used_bytes + hw.gtt_used_bytes) as f64 / BYTES_PER_GIB;
        let pool_total = (hw.vram_total_bytes + hw.gtt_total_bytes) as f64 / BYTES_PER_GIB;
        if pool_total > 0.0 {
            (
                format!("{pool_used:.1} GiB"),
                format!("of {pool_total:.0} GiB · AI {ai_gb:.1}G"),
            )
        } else {
            let total = hw.mem_total_bytes as f64 / BYTES_PER_GIB;
            let used = hw.mem_used_bytes as f64 / BYTES_PER_GIB;
            (
                format!("{used:.1} GiB"),
                format!("of {total:.0} GiB · AI {ai_gb:.1}G"),
            )
        }
    } else if let Some(&v) = mem_avg.last() {
        (format!("{v:.1} GiB"), "GPU / Unified pool".to_string())
    } else {
        ("--".to_string(), "Memory residency".to_string())
    };
    let mem_title = if snapshot.is_some_and(|s| s.host.gtt_total_bytes >= s.host.total_ram_bytes / 4 && s.host.total_ram_bytes > 0) {
        "UMA / VRAM Memory"
    } else {
        "VRAM / Memory"
    };
    if draw_sparkline_card(
        ui,
        "memory",
        mem_title,
        &mem_val,
        &mem_sub,
        &mem_avg,
        ACCENT_MEM,
        state.selected_metric == 1,
    )
    .clicked()
    {
        state.selected_metric = 1;
    }

    // 2: CPU Utilization & Load
    let cpu_val = snapshot
        .map(|s| s.hardware.cpu_busy_pct)
        .filter(|v| v.is_finite())
        .or_else(|| cpu_avg.last().copied().filter(|v| v.is_finite()))
        .map(|v| format!("{v:.1}%"))
        .unwrap_or_else(|| "--".to_string());
    let cpu_sub = snapshot
        .map(|s| {
            let load = safe_finite(s.hardware.load_1m).max(0.0);
            format!("Load {load:.2} · {} cores", s.host.cpu_cores)
        })
        .unwrap_or_else(|| "Load --".to_string());
    if draw_sparkline_card(
        ui,
        "cpu",
        "CPU Utilization",
        &cpu_val,
        &cpu_sub,
        &cpu_avg,
        ACCENT_CPU,
        state.selected_metric == 2,
    )
    .clicked()
    {
        state.selected_metric = 2;
    }

    // 3: Power & Thermals
    let pwr_val = snapshot
        .and_then(|s| s.hardware.gpu_power_w)
        .filter(|v| v.is_finite())
        .or_else(|| pwr_avg.last().copied().filter(|&v| v.is_finite() && v > 0.0))
        .map(|v| format!("{v:.1} W"))
        .unwrap_or_else(|| "--".to_string());
    let pwr_sub = snapshot
        .and_then(|s| {
            s.hardware
                .gpu_temp_c
                .filter(|t| t.is_finite())
                .map(|t| format!("GPU {t:.1}°C"))
                .or_else(|| {
                    s.hardware
                        .cpu_temp_c
                        .filter(|t| t.is_finite())
                        .map(|t| format!("CPU {t:.1}°C"))
                })
        })
        .unwrap_or_else(|| "Thermals --".to_string());
    if draw_sparkline_card(
        ui,
        "power",
        "Power & Thermals",
        &pwr_val,
        &pwr_sub,
        &pwr_avg,
        ACCENT_PWR,
        state.selected_metric == 3,
    )
    .clicked()
    {
        state.selected_metric = 3;
    }

    // 4: Decode Throughput
    let tps_val = snapshot
        .map(|s| s.inference.decode_tps)
        .filter(|v| v.is_finite())
        .or_else(|| tps_avg.last().copied().filter(|v| v.is_finite()))
        .map(|v| format!("{v:.1} tok/s"))
        .unwrap_or_else(|| "--".to_string());
    let tps_sub = snapshot
        .map(|s| {
            if s.inference.prefill_tps.is_finite() && s.inference.prefill_tps > 0.0 {
                format!("Prefill {:.0} tok/s", s.inference.prefill_tps)
            } else if let Some(&peak) = gpu_max.iter().max_by(|a, b| a.total_cmp(b)) {
                format!("GPU Peak {peak:.0}%")
            } else {
                "Inference velocity".to_string()
            }
        })
        .unwrap_or_else(|| "Inference velocity".to_string());
    if draw_sparkline_card(
        ui,
        "decode",
        "Decode Throughput",
        &tps_val,
        &tps_sub,
        &tps_avg,
        ACCENT_TPS,
        state.selected_metric == 4,
    )
    .clicked()
    {
        state.selected_metric = 4;
    }

    // 5: ZFS ARC (strictly conditional — hidden on hosts without ZFS)
    if has_zfs && let Some(arc) = snapshot.and_then(|s| s.hardware.zfs_arc.as_ref()) {
        let arc_gb = safe_finite(arc.size_bytes as f64 / BYTES_PER_GIB).max(0.0);
        let arc_max_gb = safe_finite(arc.c_max_bytes as f64 / BYTES_PER_GIB).max(0.0);
        let hit_pct = safe_finite(arc.hit_ratio_pct).clamp(0.0, 100.0);
        let arc_val = format!("{arc_gb:.1} GiB");
        let arc_sub = format!("Hit {hit_pct:.1}% · cap {arc_max_gb:.0}G");
        if draw_sparkline_card(
            ui,
            "zfs_arc",
            "ZFS ARC",
            &arc_val,
            &arc_sub,
            &zfs_avg,
            ACCENT_ZFS,
            state.selected_metric == 5,
        )
        .clicked()
        {
            state.selected_metric = 5;
        }
    }
}

fn render_right_pane(
    ui: &mut Ui,
    state: &mut PerfTabState,
    snapshot: Option<&DashboardSnapshot>,
    history: &[HistoryBucket],
    on_window_change: &mut Option<String>,
) {
    ui.spacing = 12.0;

    let dark = ui.surface.darkness() > 0.5;
    let host_color = if dark { OLED_TEXT } else { ui.surface.text_color() };

    // Top bar: host summary + optional BAT1 pill on left, Segmented time-window picker on right.
    let bar_w = ui.available_width();
    let bar_origin = ui.next_pos();
    let picker_w = 276.0_f32.min((bar_w * 0.62).max(180.0));
    let left_w = (bar_w - picker_w - 12.0).max(80.0);

    let (_, left_sz) = ui.in_rect_sized(
        "perf_header_left",
        Rect::from_min_size(bar_origin, vec2(left_w, 36.0)),
        |ui| {
            ui.horizontal(|ui| {
                ui.spacing = 10.0;
                if let Some(snap) = snapshot {
                    let host_text = snap.host.hostname.to_uppercase();
                    ui.styled_text(
                        &host_text,
                        TextStyle::new(15.0).weight(Weight::Semibold),
                        host_color,
                    );
                    if let Some(bat) = snap.hardware.battery.as_ref() {
                        draw_battery_pill(ui, bat);
                    }
                } else {
                    ui.styled_text(
                        "Telemetry",
                        TextStyle::new(15.0).weight(Weight::Semibold),
                        host_color,
                    );
                }
            });
        },
    );

    let picker_origin = vec2(bar_origin.x + bar_w - picker_w, bar_origin.y);
    let (_, picker_sz) = ui.in_rect_sized(
        "perf_header_picker",
        Rect::from_min_size(picker_origin, vec2(picker_w, 36.0)),
        |ui| {
            let seg = Segmented::new(&mut state.selected_window, WINDOWS)
                .width(picker_w)
                .scale(0.88)
                .fit();
            if ui.add(seg).changed() {
                let idx = state.selected_window.min(WINDOWS.len() - 1);
                *on_window_change = Some(WINDOWS[idx].to_string());
            }
        },
    );
    ui.allocate(vec2(bar_w, left_sz.y.max(picker_sz.y).max(32.0)));

    // Primary and secondary companion charts matched to selected metric.
    match state.selected_metric {
        0 => {
            let (gpu_avg, gpu_max) = extract_pair(history, |s| s.gpu_busy);
            let (sclk_avg, sclk_max) = extract_pair(history, |s| s.sclk_mhz);
            draw_area_chart(ui, "GPU Utilization", "%", &gpu_avg, &gpu_max, ACCENT_GPU, 220.0);
            draw_area_chart(ui, "GPU Core Clock (SCLK)", "MHz", &sclk_avg, &sclk_max, ACCENT_TEAL, 140.0);
        }
        1 => {
            let (mem_avg, mem_max) = extract_pair(history, |s| {
                let pool = safe_finite(s.vram_used_gb) + safe_finite(s.gtt_used_gb);
                if pool > 0.0 {
                    pool
                } else {
                    safe_finite(s.ai_mem_gb) + safe_finite(s.system_mem_gb)
                }
            });
            let (ai_avg, ai_max) = extract_pair(history, |s| s.ai_mem_gb);
            draw_area_chart(ui, "UMA / VRAM Used", "GiB", &mem_avg, &mem_max, ACCENT_MEM, 220.0);
            draw_area_chart(ui, "AI Model Residency", "GiB", &ai_avg, &ai_max, ACCENT_TPS, 140.0);
        }
        2 => {
            let (cpu_avg, cpu_max) = extract_pair(history, |s| s.cpu_busy);
            let (load_avg, load_max) = extract_pair(history, |s| s.load_1m);
            draw_area_chart(ui, "CPU Utilization", "%", &cpu_avg, &cpu_max, ACCENT_CPU, 220.0);
            draw_area_chart(ui, "System Load (1m)", "", &load_avg, &load_max, ACCENT_TEAL, 140.0);
        }
        3 => {
            let (pwr_avg, pwr_max) = extract_pair(history, |s| s.power_w);
            let (temp_avg, temp_max) = extract_pair(history, |s| s.gpu_temp);
            draw_area_chart(ui, "GPU / Package Power", "W", &pwr_avg, &pwr_max, ACCENT_PWR, 220.0);
            draw_area_chart(ui, "GPU Temperature", "°C", &temp_avg, &temp_max, ACCENT_CORAL, 140.0);
        }
        4 => {
            let (dec_avg, dec_max) = extract_pair(history, |s| s.decode_tps);
            let (pre_avg, pre_max) = extract_pair(history, |s| s.prefill_tps);
            draw_area_chart(ui, "Decode Throughput", "tok/s", &dec_avg, &dec_max, ACCENT_TPS, 220.0);
            draw_area_chart(ui, "Prefill Throughput", "tok/s", &pre_avg, &pre_max, ACCENT_GPU, 140.0);
        }
        5 => {
            let (arc_avg, arc_max) = extract_pair(history, |s| s.zfs_arc_gb);
            let (read_avg, read_max) = extract_pair(history, |s| s.disk_read_mb_s);
            draw_area_chart(ui, "ZFS ARC Cache Size", "GiB", &arc_avg, &arc_max, ACCENT_ZFS, 220.0);
            draw_area_chart(ui, "Disk Read Throughput", "MB/s", &read_avg, &read_max, ACCENT_TEAL, 140.0);
        }
        _ => {}
    }

    if let Some(snap) = snapshot {
        draw_memory_composition_bar(ui, snap);
        draw_sensor_grid(ui, snap);
    }
}

pub fn show_performance_tab(
    ui: &mut Ui,
    state: &mut PerfTabState,
    live: &LiveDataState,
    on_window_change: &mut Option<String>,
) {
    let snapshot = live.snapshot.as_ref();
    let history = &live.history;

    draw_fleet_strip(ui, snapshot, live, None);
    ui.space(8.0);

    let has_zfs = snapshot.is_some_and(|s| s.hardware.zfs_arc.is_some());
    let metric_count = if has_zfs { 6 } else { 5 };
    if state.selected_metric >= metric_count {
        state.selected_metric = 0;
    }
    state.selected_window = state.selected_window.min(WINDOWS.len() - 1);

    let total_w = ui.available_width().max(260.0);
    if total_w < 680.0 {
        // Narrow viewport fallback: stack cleanly.
        render_left_rail(ui, state, snapshot, history, has_zfs);
        ui.space(12.0);
        render_right_pane(ui, state, snapshot, history, on_window_change);
        return;
    }

    let right_w = (total_w - RAIL_WIDTH - PANE_GAP).max(320.0);
    let origin = ui.next_pos();
    let max_h = ui.available_height().max(720.0);

    let (_, rail_size) = ui.in_rect_sized(
        "perf_left_rail",
        Rect::from_min_size(origin, vec2(RAIL_WIDTH, max_h)),
        |ui| {
            render_left_rail(ui, state, snapshot, history, has_zfs);
        },
    );

    let (_, right_size) = ui.in_rect_sized(
        "perf_right_pane",
        Rect::from_min_size(origin + vec2(RAIL_WIDTH + PANE_GAP, 0.0), vec2(right_w, max_h)),
        |ui| {
            render_right_pane(ui, state, snapshot, history, on_window_change);
        },
    );

    ui.allocate(vec2(total_w, rail_size.y.max(right_size.y)));
}
