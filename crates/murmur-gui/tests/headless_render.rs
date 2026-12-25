#![forbid(unsafe_code)]

use std::fs::{self, File};
use std::io::BufWriter;
use std::path::{Path, PathBuf};

use murmur_gui::{AccentPreset, MurmurApp};
use rust_glass::headless::Headless;
use rust_glass::input::Event;
use rust_glass::prelude::{App, Context, FrameInfo, Icon, TextStyle, Weight, rect, region, vec2};
use tempfile::TempDir;

struct RenderStats {
    width: u32,
    height: u32,
    luma_mean: f64,
    luma_std: f64,
    luma_min: u8,
    luma_max: u8,
    distinct_colors: usize,
    wants_repaint_after_settle: bool,
    ui_ms: f32,
    gpu_ms: f32,
}

fn screenshot_output_dir() -> (PathBuf, Option<TempDir>) {
    if let Ok(val) = std::env::var("MURMUR_SCREENSHOT_DIR")
        && !val.trim().is_empty()
    {
        return (PathBuf::from(val), None);
    }
    let dir = tempfile::tempdir().expect("create temporary screenshot directory");
    let path = dir.path().to_path_buf();
    (path, Some(dir))
}

fn pixel_luma(px: &[u8]) -> f64 {
    0.2126 * px[0] as f64 + 0.7152 * px[1] as f64 + 0.0722 * px[2] as f64
}

fn save_and_verify_png(
    path: &Path,
    width: u32,
    height: u32,
    rgba: &[u8],
) -> (f64, f64, u8, u8, usize) {
    assert_eq!(rgba.len(), (width as usize) * (height as usize) * 4);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create screenshot dir");
    }

    let file = File::create(path).expect("create png");
    let writer = BufWriter::new(file);
    let mut encoder = png::Encoder::new(writer, width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut png_writer = encoder.write_header().expect("write png header");
    png_writer.write_image_data(rgba).expect("write png data");
    drop(png_writer);

    // Decode back via png crate to guarantee integrity.
    let decoder = png::Decoder::new(std::io::BufReader::new(File::open(path).expect("reopen png")));
    let mut reader = decoder.read_info().expect("read png info");
    let mut decoded = vec![0u8; reader.output_buffer_size().expect("buf size")];
    let info = reader.next_frame(&mut decoded).expect("decode png");
    assert_eq!(info.width, width);
    assert_eq!(info.height, height);
    let bytes = &decoded[..info.buffer_size()];
    assert_eq!(bytes.len(), rgba.len());

    let n = (width as usize) * (height as usize);
    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut min_l = 255u8;
    let mut max_l = 0u8;
    let mut seen = std::collections::HashSet::<u32>::new();

    for px in bytes.as_chunks::<4>().0 {
        let luma = pixel_luma(px);
        sum += luma;
        sum_sq += luma * luma;
        let lu = luma.round().clamp(0.0, 255.0) as u8;
        if lu < min_l {
            min_l = lu;
        }
        if lu > max_l {
            max_l = lu;
        }
        if seen.len() < 4096 {
            let key = ((px[0] as u32) << 16) | ((px[1] as u32) << 8) | (px[2] as u32);
            seen.insert(key);
        }
    }

    let mean = sum / n as f64;
    let var = (sum_sq / n as f64 - mean * mean).max(0.0);
    let std = var.sqrt();

    assert!(
        std > 5.0 && max_l.saturating_sub(min_l) > 40 && seen.len() > 32,
        "Rendered PNG {} looks blank/uniform: mean={mean:.2}, std={std:.2}, range=[{min_l},{max_l}], distinct={}",
        path.display(),
        seen.len()
    );

    (mean, std, min_l, max_l, seen.len())
}

fn render_case(
    out_dir: &Path,
    name: &str,
    tab: usize,
    preset: AccentPreset,
    width: u32,
    height: u32,
) -> (PathBuf, RenderStats, Vec<u8>) {
    let mut h = Headless::new(width, height, 1.0).expect("headless GPU host");
    let mut app = MurmurApp::with_demo_data(tab);
    app.set_accent_preset(preset);
    app.setup(&mut h.ctx);
    h.settle(&mut app, 2.0);
    let wants_repaint = h.ctx.wants_repaint();
    let rgba = h.pixels();
    let out_path = out_dir.join(name);
    let (luma_mean, luma_std, luma_min, luma_max, distinct_colors) =
        save_and_verify_png(&out_path, width, height, &rgba);
    let gpu_ms = h.info.gpu.gpu_ms_last.unwrap_or(-1.0);
    println!(
        "RENDERED {name} ({width}x{height}): mean={luma_mean:.2} std={luma_std:.2} range=[{luma_min},{luma_max}] distinct>={distinct_colors} wants_repaint={wants_repaint} ui_ms={:.2} gpu_ms={gpu_ms:.2} gpu={}",
        h.info.ui_ms,
        h.describe()
    );
    (
        out_path,
        RenderStats {
            width,
            height,
            luma_mean,
            luma_std,
            luma_min,
            luma_max,
            distinct_colors,
            wants_repaint_after_settle: wants_repaint,
            ui_ms: h.info.ui_ms,
            gpu_ms,
        },
        rgba,
    )
}

fn assert_oled_black_gutters(name: &str, rgba: &[u8], width: u32, height: u32) {
    let samples = [
        (3u32, height - 4),
        (width - 4, height - 4),
        (3u32, height / 2),
        (width - 4, height / 2),
    ];
    for (x, y) in samples {
        let idx = ((y * width + x) * 4) as usize;
        let luma = pixel_luma(&rgba[idx..idx + 4]);
        assert!(
            luma < 10.0,
            "{name}: expected pure OLED dark gutter at ({x},{y}), got luma={luma:.2} rgb={:?}",
            &rgba[idx..idx + 3]
        );
    }
}

fn diff_fraction(a: &[u8], b: &[u8]) -> f64 {
    assert_eq!(a.len(), b.len());
    let total = a.len() / 4;
    let mut changed = 0usize;
    for (pa, pb) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0.iter()) {
        let dr = pa[0].abs_diff(pb[0]);
        let dg = pa[1].abs_diff(pb[1]);
        let db = pa[2].abs_diff(pb[2]);
        if dr > 8 || dg > 8 || db > 8 {
            changed += 1;
        }
    }
    changed as f64 / total as f64
}

fn band_activity(rgba: &[u8], width: u32, y_start: u32, y_end: u32, x_start: u32, x_end: u32) -> f64 {
    let mut bright = 0usize;
    let mut total = 0usize;
    for y in y_start..y_end {
        for x in x_start..x_end {
            let idx = ((y * width + x) * 4) as usize;
            if pixel_luma(&rgba[idx..idx + 4]) > 24.0 {
                bright += 1;
            }
            total += 1;
        }
    }
    bright as f64 / total.max(1) as f64
}

/// Measures the exact top-tab button rectangles using the same `TextStyle`s
/// and padding as `draw_top_tab_bar` in `murmur_gui::theme`.
struct MeasureTabsApp {
    measured: bool,
    bar_width: f32,
    btn_ranges: [(f32, f32); 6],
}

impl Default for MeasureTabsApp {
    fn default() -> Self {
        Self {
            measured: false,
            bar_width: 0.0,
            btn_ranges: [(0.0, 0.0); 6],
        }
    }
}

impl App for MeasureTabsApp {
    fn update(&mut self, ctx: &mut Context, _info: &FrameInfo) {
        if self.measured {
            return;
        }
        let tabs: [(Icon, &str, Option<usize>); 6] = [
            (Icon::Flash, "Slots", Some(4)),
            (Icon::Eye, "Swarm", None),
            (Icon::Sliders, "Performance", None),
            (Icon::Layers, "Models", Some(9)),
            (Icon::Star, "Benchmarks", Some(7)),
            (Icon::Search, "Traces", Some(42)),
        ];
        region(ctx, "measure_tabs", rect(0.0, 0.0, 1280.0, 800.0), |ui| {
            let active_st = TextStyle::new(12.0).weight(Weight::Semibold);
            let count_st = TextStyle::new(10.5).weight(Weight::Medium).mono();
            let pad_outer = 3.0;
            let gap = 3.0;
            let mut x = pad_outer;
            for (idx, (_, label, count)) in tabs.iter().enumerate() {
                let l_lay = ui.layout_text(label, &active_st);
                let mut bw = 11.0 + 13.0 + 6.0 + l_lay.size.x + 11.0;
                if let Some(n) = count {
                    let c_lay = ui.layout_text(&n.to_string(), &count_st);
                    bw += 6.0 + c_lay.size.x;
                }
                self.btn_ranges[idx] = (x, x + bw);
                x += bw + gap;
            }
            self.bar_width = x - gap + pad_outer;
        });
        self.measured = true;
    }
}

#[test]
fn render_all_tabs_themes_and_compact_size() {
    let (out_dir, _tmp_guard) = screenshot_output_dir();
    let cases = [
        ("tab_0_slots.png", 0, AccentPreset::ProMonochrome, 1280, 800),
        (
            "tab_2_performance.png",
            2,
            AccentPreset::ProMonochrome,
            1280,
            800,
        ),
        (
            "tab_3_models_settings.png",
            3,
            AccentPreset::ProMonochrome,
            1280,
            800,
        ),
        (
            "tab_4_benchmarks.png",
            4,
            AccentPreset::ProMonochrome,
            1280,
            800,
        ),
        (
            "tab_5_traces.png",
            5,
            AccentPreset::ProMonochrome,
            1280,
            800,
        ),
        (
            "tab_5_traces_960x640.png",
            5,
            AccentPreset::ProMonochrome,
            960,
            640,
        ),
        (
            "tab_2_performance_amber.png",
            2,
            AccentPreset::NocturnalAmber,
            1280,
            800,
        ),
        (
            "tab_2_performance_960x640.png",
            2,
            AccentPreset::ProMonochrome,
            960,
            640,
        ),
    ];

    let mut repaint_stuck = Vec::new();
    for (name, tab, preset, w, h) in cases {
        let (_path, stats, rgba) = render_case(&out_dir, name, tab, preset, w, h);
        assert_eq!(stats.width, w);
        assert_eq!(stats.height, h);
        assert!(stats.luma_std > 5.0);
        if preset.is_monochrome() {
            assert_oled_black_gutters(name, &rgba, w, h);
        }
        if name == "tab_2_performance_960x640.png" {
            let row1 = band_activity(&rgba, w, 18, 52, 24, w - 24);
            let row2 = band_activity(&rgba, w, 63, 97, 180, w - 180);
            println!(
                "COMPACT_HEADER 960x640: row1_activity={row1:.3} row2_activity={row2:.3}"
            );
            assert!(
                row1 > 0.08 && row2 > 0.08,
                "Expected 2-row top header bar at 960x640 (row1={row1:.3}, row2={row2:.3})"
            );
        }
        if stats.wants_repaint_after_settle {
            repaint_stuck.push(name);
        }
        assert!(stats.distinct_colors > 32);
        let _ = (
            stats.luma_mean,
            stats.luma_min,
            stats.luma_max,
            stats.ui_ms,
            stats.gpu_ms,
        );
    }

    assert!(
        repaint_stuck.is_empty(),
        "Runaway repaint detected after settle(2.0) on: {repaint_stuck:?}"
    );
}

#[test]
fn render_tab_2_settings_scrolled() {
    let (out_dir, _tmp_guard) = screenshot_output_dir();
    let (width, height) = (1280, 800);
    let mut h = Headless::new(width, height, 1.0).expect("headless GPU host");
    let mut app = MurmurApp::with_demo_data(3);
    app.set_accent_preset(AccentPreset::ProMonochrome);
    app.setup(&mut h.ctx);
    h.settle(&mut app, 2.0);

    // Move pointer into the scroll view and scroll down toward the settings decks.
    h.step(
        &mut app,
        1.0 / 60.0,
        &[Event::PointerMoved(vec2(640.0, 400.0))],
    );
    for _ in 0..8 {
        h.step(
            &mut app,
            1.0 / 60.0,
            &[Event::Scroll(vec2(0.0, -400.0))],
        );
    }
    h.settle(&mut app, 2.0);
    let wants_repaint = h.ctx.wants_repaint();
    let rgba = h.pixels();
    assert_oled_black_gutters("tab_2_settings_scrolled.png", &rgba, width, height);
    let out_path = out_dir.join("tab_2_settings_scrolled.png");
    let (luma_mean, luma_std, luma_min, luma_max, distinct_colors) =
        save_and_verify_png(&out_path, width, height, &rgba);
    println!(
        "RENDERED tab_2_settings_scrolled.png ({width}x{height}): mean={luma_mean:.2} std={luma_std:.2} range=[{luma_min},{luma_max}] distinct>={distinct_colors} wants_repaint={wants_repaint} ui_ms={:.2} gpu_ms={:.2} gpu={}",
        h.info.ui_ms,
        h.info.gpu.gpu_ms_last.unwrap_or(-1.0),
        h.describe()
    );
    assert!(
        !wants_repaint,
        "Runaway repaint detected on tab_2_settings_scrolled.png"
    );
}

#[test]
fn interactive_top_tab_bar_switching_and_no_bottom_bar() {
    let (width, height) = (1280u32, 800u32);

    // Capture reference frames for each tab via direct MurmurApp initialization.
    // Put Swarm (tab 1) in calm idle mode so cross-tab pixel diffs stay deterministic.
    let mut refs: Vec<Vec<u8>> = Vec::with_capacity(6);
    for tab in 0..6 {
        let mut h = Headless::new(width, height, 1.0).expect("headless GPU host");
        let mut app = MurmurApp::with_demo_data(tab);
        app.swarm_reset_idle();
        app.set_accent_preset(AccentPreset::ProMonochrome);
        app.setup(&mut h.ctx);
        h.settle(&mut app, 2.0);
        refs.push(h.pixels());
    }

    // Measure exact tab bar button geometry using rust-glass text layout metrics.
    let mut measure_host = Headless::new(width, height, 1.0).expect("headless measure host");
    let mut measurer = MeasureTabsApp::default();
    measure_host.step(&mut measurer, 1.0 / 60.0, &[]);
    assert!(measurer.measured);

    // Compute exact tab bar x matching app.rs clamp logic (`left_rect.max.x + 12.0` .. `right_rect.min.x - 12.0`).
    let ideal_bar_left = (width as f32) * 0.5 - measurer.bar_width * 0.5;
    let tab_center_y = 39.0f32;
    let tab_centers: [f32; 6] = std::array::from_fn(|i| {
        let (x0, x1) = measurer.btn_ranges[i];
        ideal_bar_left + (x0 + x1) * 0.5
    });
    println!(
        "TOP_TAB_BAR (1280x800): bar_width={:.1} ideal_left={:.1} centers={tab_centers:?} y={tab_center_y}",
        measurer.bar_width, ideal_bar_left
    );

    let mut h = Headless::new(width, height, 1.0).expect("headless GPU host");
    let mut app = MurmurApp::with_demo_data(0);
    app.swarm_reset_idle();
    app.set_accent_preset(AccentPreset::ProMonochrome);
    app.setup(&mut h.ctx);
    h.settle(&mut app, 2.0);
    assert!(
        diff_fraction(&h.pixels(), &refs[0]) < 0.01,
        "Initial frame should match tab 0 (Slots)"
    );

    let click_tab = |h: &mut Headless, app: &mut MurmurApp, x: f32, y: f32| -> Vec<u8> {
        let pos = vec2(x, y);
        h.step(app, 1.0 / 60.0, &[Event::PointerMoved(pos)]);
        h.step(app, 1.0 / 60.0, &[Event::PointerDown]);
        h.step(app, 1.0 / 60.0, &[Event::PointerUp]);
        // Park pointer in neutral corner so hover state does not skew pixel diff.
        h.step(app, 1.0 / 60.0, &[Event::PointerMoved(vec2(4.0, 4.0))]);
        h.settle(app, 2.0);
        h.pixels()
    };

    let sequence = [
        (1usize, "Swarm", 0usize),
        (2usize, "Performance", 1usize),
        (3usize, "Models", 2usize),
        (4usize, "Benchmarks", 3usize),
        (5usize, "Traces", 4usize),
    ];

    for (target, label, prev) in sequence {
        let frame = click_tab(&mut h, &mut app, tab_centers[target], tab_center_y);
        let d_target = diff_fraction(&frame, &refs[target]);
        let d_prev = diff_fraction(&frame, &refs[prev]);
        println!(
            "CLICK_TOP_TAB {label} ({:.1},{tab_center_y:.1}): diff_vs_target={d_target:.4} diff_vs_prev={d_prev:.4}",
            tab_centers[target]
        );
        if d_target >= 0.02 {
            let mut min_x = width;
            let mut max_x = 0u32;
            let mut min_y = height;
            let mut max_y = 0u32;
            let mut count = 0usize;
            for y in 0..height {
                for x in 0..width {
                    let i = ((y * width + x) * 4) as usize;
                    let pa = &frame[i..i + 4];
                    let pb = &refs[target][i..i + 4];
                    if pa[0].abs_diff(pb[0]) > 8 || pa[1].abs_diff(pb[1]) > 8 || pa[2].abs_diff(pb[2]) > 8 {
                        min_x = min_x.min(x);
                        max_x = max_x.max(x);
                        min_y = min_y.min(y);
                        max_y = max_y.max(y);
                        count += 1;
                    }
                }
            }
            let d_vs_all: Vec<f64> = (0..6).map(|t| diff_fraction(&frame, &refs[t])).collect();
            println!(
                "DIFF_DIAG {label}: count={count} bbox=({min_x},{min_y})..({max_x},{max_y}) diff_vs_tabs={d_vs_all:.4?} last_partial={} wants_repaint={}",
                h.last_frame_partial(),
                h.ctx.wants_repaint()
            );
        }
        assert!(
            d_target < 0.02,
            "Clicking top tab '{label}' at ({:.1},{tab_center_y}) did not match tab {target} reference (diff={d_target:.4})",
            tab_centers[target]
        );
        assert!(
            d_prev > 0.05,
            "Clicking top tab '{label}' did not substantially change frame from tab {prev} (diff={d_prev:.4})"
        );
    }

    // Probe the bottom edge where a bottom tab bar used to live: clicks must NOT switch tabs.
    for x in [320.0f32, 520.0, 720.0, 920.0] {
        let frame = click_tab(&mut h, &mut app, x, (height - 28) as f32);
        let d_traces = diff_fraction(&frame, &refs[5]);
        assert!(
            d_traces < 0.02,
            "Bottom click at ({x}, {}) unexpectedly altered Traces view (diff={d_traces:.4}) — bottom tab bar may still exist!",
            height - 28
        );
    }
    println!("NO_BOTTOM_BAR_CHECK: 4 bottom-edge clicks left Traces view unchanged");

    // Click back to Slots (tab 0) via the top tab bar.
    let frame_slots = click_tab(&mut h, &mut app, tab_centers[0], tab_center_y);
    let d_slots = diff_fraction(&frame_slots, &refs[0]);
    let d_traces = diff_fraction(&frame_slots, &refs[5]);
    println!(
        "CLICK_TOP_TAB Slots ({:.1},{tab_center_y:.1}): diff_vs_target={d_slots:.4} diff_vs_prev={d_traces:.4}",
        tab_centers[0]
    );
    assert!(
        d_slots < 0.02 && d_traces > 0.05,
        "Clicking top tab 'Slots' did not return to tab 0 (d_slots={d_slots:.4}, d_traces={d_traces:.4})"
    );
    assert!(
        !h.ctx.wants_repaint(),
        "Runaway repaint detected after interactive top-tab switching"
    );
}

#[test]
fn render_benchmarks_expanded_task_drawer() {
    let (out_dir, _tmp_guard) = screenshot_output_dir();
    let (width, height) = (1280u32, 800u32);
    let mut h = Headless::new(width, height, 1.0).expect("headless GPU host");
    let mut app = MurmurApp::with_demo_data(4);
    app.set_accent_preset(AccentPreset::ProMonochrome);
    app.setup(&mut h.ctx);
    h.settle(&mut app, 2.0);
    let before = h.pixels();

    // Click the Remote-122B row (row 5, y ~= 542) to expand its per-task breakdown drawer.
    let click_pos = vec2(260.0, 542.0);
    h.step(&mut app, 1.0 / 60.0, &[Event::PointerMoved(click_pos)]);
    h.step(&mut app, 1.0 / 60.0, &[Event::PointerDown]);
    h.step(&mut app, 1.0 / 60.0, &[Event::PointerUp]);
    h.step(&mut app, 1.0 / 60.0, &[Event::PointerMoved(vec2(4.0, 4.0))]);
    h.settle(&mut app, 2.0);

    let wants_repaint = h.ctx.wants_repaint();
    let after = h.pixels();
    let changed = diff_fraction(&before, &after);
    assert!(
        changed > 0.01,
        "Expected clicking a benchmark row to expand per-task breakdown drawer (diff={changed:.4})"
    );
    assert_oled_black_gutters("tab_4_benchmarks_drawer.png", &after, width, height);
    let out_path = out_dir.join("tab_4_benchmarks_drawer.png");
    let (luma_mean, luma_std, luma_min, luma_max, distinct_colors) =
        save_and_verify_png(&out_path, width, height, &after);
    println!(
        "RENDERED tab_4_benchmarks_drawer.png ({width}x{height}): diff={changed:.3} mean={luma_mean:.2} std={luma_std:.2} range=[{luma_min},{luma_max}] distinct>={distinct_colors} wants_repaint={wants_repaint}"
    );
    assert!(
        !wants_repaint,
        "Runaway repaint detected on tab_4_benchmarks_drawer.png"
    );
}

#[test]
fn render_swarm_all_states_and_inspectors() {
    let (out_dir, _tmp_guard) = screenshot_output_dir();

    // 1. Active multi-node + 4-thread filaments + brand emblems + flying prompt + sparks at 1280x800 & 960x640
    for (name, w, h) in [
        ("swarm_active_1280x800.png", 1280u32, 800u32),
        ("swarm_active_960x640.png", 960u32, 640u32),
    ] {
        let mut host = Headless::new(w, h, 1.0).expect("headless GPU host");
        let mut app = MurmurApp::with_demo_data(1);
        app.set_accent_preset(AccentPreset::ProMonochrome);
        app.setup(&mut host.ctx);
        for _ in 0..24 {
            host.step(&mut app, 1.0 / 60.0, &[]);
        }
        let rgba = host.pixels();
        assert_oled_black_gutters(name, &rgba, w, h);
        let out_path = out_dir.join(name);
        let (mean, std, min_l, max_l, distinct) = save_and_verify_png(&out_path, w, h, &rgba);
        println!(
            "RENDERED {name} ({w}x{h}): mean={mean:.2} std={std:.2} range=[{min_l},{max_l}] distinct>={distinct}"
        );
    }

    // 2. Idle living breathing Liquid Glass Core
    {
        let (w, h) = (1280u32, 800u32);
        let mut host = Headless::new(w, h, 1.0).expect("headless GPU host");
        let mut app = MurmurApp::with_demo_data(1);
        app.swarm_reset_idle();
        app.set_accent_preset(AccentPreset::ProMonochrome);
        app.setup(&mut host.ctx);
        for _ in 0..16 {
            host.step(&mut app, 1.0 / 60.0, &[]);
        }
        let rgba = host.pixels();
        assert_oled_black_gutters("swarm_idle_core.png", &rgba, w, h);
        let out_path = out_dir.join("swarm_idle_core.png");
        let (mean, std, min_l, max_l, distinct) = save_and_verify_png(&out_path, w, h, &rgba);
        println!(
            "RENDERED swarm_idle_core.png ({w}x{h}): mean={mean:.2} std={std:.2} range=[{min_l},{max_l}] distinct>={distinct}"
        );
    }

    // 3. Quick-Timelapse Replay mode with slim 38pt floating Liquid Glass scrubber
    {
        let (w, h) = (1280u32, 800u32);
        let mut host = Headless::new(w, h, 1.0).expect("headless GPU host");
        let mut app = MurmurApp::with_demo_data(1);
        app.swarm_enter_replay_demo();
        app.set_accent_preset(AccentPreset::ProMonochrome);
        app.setup(&mut host.ctx);
        for _ in 0..28 {
            host.step(&mut app, 1.0 / 60.0, &[]);
        }
        let rgba = host.pixels();
        assert_oled_black_gutters("swarm_replay_scrubber.png", &rgba, w, h);
        let out_path = out_dir.join("swarm_replay_scrubber.png");
        let (mean, std, min_l, max_l, distinct) = save_and_verify_png(&out_path, w, h, &rgba);
        println!(
            "RENDERED swarm_replay_scrubber.png ({w}x{h}): mean={mean:.2} std={std:.2} range=[{min_l},{max_l}] distinct>={distinct}"
        );
    }

    // 4. All 3 Click-Everywhere Right-Side Liquid Glass Inspectors (Core, Wire, Pod)
    type SelectFn = fn(&mut MurmurApp);
    let inspector_cases: [(&str, SelectFn); 3] = [
        ("swarm_inspector_core.png", MurmurApp::swarm_select_core),
        ("swarm_inspector_wire.png", MurmurApp::swarm_select_first_wire),
        ("swarm_inspector_pod.png", MurmurApp::swarm_select_first_pod),
    ];
    let mut prev_pixels: Option<Vec<u8>> = None;
    for (name, select_fn) in inspector_cases {
        let (w, h) = (1280u32, 800u32);
        let mut host = Headless::new(w, h, 1.0).expect("headless GPU host");
        let mut app = MurmurApp::with_demo_data(1);
        select_fn(&mut app);
        app.set_accent_preset(AccentPreset::ProMonochrome);
        app.setup(&mut host.ctx);
        for _ in 0..30 {
            host.step(&mut app, 1.0 / 60.0, &[]);
        }
        let rgba = host.pixels();
        assert_oled_black_gutters(name, &rgba, w, h);
        let out_path = out_dir.join(name);
        let (mean, std, min_l, max_l, distinct) = save_and_verify_png(&out_path, w, h, &rgba);
        println!(
            "RENDERED {name} ({w}x{h}): mean={mean:.2} std={std:.2} range=[{min_l},{max_l}] distinct>={distinct}"
        );
        if let Some(ref prev) = prev_pixels {
            let d = diff_fraction(prev, &rgba);
            assert!(
                d > 0.01,
                "Expected distinct inspector content on {name} (diff={d:.4})"
            );
        }
        prev_pixels = Some(rgba);
    }

    // 5. Interactive pan & zoom camera check on Swarm canvas (verifies Auto-Fit yields on manual zoom)
    {
        let (w, h) = (1280u32, 800u32);
        let mut host = Headless::new(w, h, 1.0).expect("headless GPU host");
        let mut app = MurmurApp::with_demo_data(1);
        app.set_accent_preset(AccentPreset::ProMonochrome);
        app.setup(&mut host.ctx);
        for _ in 0..16 {
            host.step(&mut app, 1.0 / 60.0, &[]);
        }
        let before = host.pixels();
        host.step(&mut app, 1.0 / 60.0, &[Event::PointerMoved(vec2(640.0, 440.0))]);
        for _ in 0..4 {
            host.step(&mut app, 1.0 / 60.0, &[Event::Scroll(vec2(0.0, 120.0))]);
        }
        for _ in 0..16 {
            host.step(&mut app, 1.0 / 60.0, &[]);
        }
        let after = host.pixels();
        let d = diff_fraction(&before, &after);
        assert!(
            d > 0.02,
            "Expected scroll zoom on Swarm canvas to visibly transform graph (diff={d:.4})"
        );
    }

    // 6. Elastic Multi-Core + Chained Sub-Orchestrator (`Antigravity` + `Claude Code` -> `Kimi` -> `Gemini`)
    {
        let (w, h) = (1280u32, 800u32);
        let mut host = Headless::new(w, h, 1.0).expect("headless GPU host");
        let mut app = MurmurApp::with_demo_data(1);
        app.swarm_seed_multicore_demo();
        app.set_accent_preset(AccentPreset::ProMonochrome);
        app.setup(&mut host.ctx);
        for _ in 0..24 {
            host.step(&mut app, 1.0 / 60.0, &[]);
        }
        let rgba = host.pixels();
        assert_oled_black_gutters("swarm_multicore.png", &rgba, w, h);
        let out_path = out_dir.join("swarm_multicore.png");
        let (mean, std, min_l, max_l, distinct) = save_and_verify_png(&out_path, w, h, &rgba);
        println!(
            "RENDERED swarm_multicore.png ({w}x{h}): mean={mean:.2} std={std:.2} range=[{min_l},{max_l}] distinct>={distinct}"
        );
    }

    // 7. First-Run 3-Step Apple Dark Liquid Glass Setup Wizard (all 3 steps visually verified)
    for (step, name) in [
        (0usize, "wizard_step1_local_engines.png"),
        (1usize, "wizard_step2_cloud_byok.png"),
        (2usize, "wizard_step3_orchestrator.png"),
    ] {
        let (w, h) = (1280u32, 800u32);
        let mut host = Headless::new(w, h, 1.0).expect("headless GPU host");
        let mut app = MurmurApp::with_demo_data(1);
        app.open_wizard_for_demo(step);
        app.set_accent_preset(AccentPreset::ProMonochrome);
        app.setup(&mut host.ctx);
        for _ in 0..16 {
            host.step(&mut app, 1.0 / 60.0, &[]);
        }
        let rgba = host.pixels();
        let out_path = out_dir.join(name);
        let (mean, std, min_l, max_l, distinct) = save_and_verify_png(&out_path, w, h, &rgba);
        println!(
            "RENDERED {name} ({w}x{h}): mean={mean:.2} std={std:.2} range=[{min_l},{max_l}] distinct>={distinct}"
        );
    }
}
