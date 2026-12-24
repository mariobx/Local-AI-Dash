#![forbid(unsafe_code)]

use std::cmp::Ordering;

use local_ai_core::{BackendKind, BenchmarkRecord};
use rust_glass::prelude::*;
use rust_glass::context::Cursor;

use crate::client::{ClientCommand, LiveDataState};
use crate::theme::{
    BG_ACTIVE, BG_ELEVATED, BG_SURFACE, BORDER, BORDER_STRONG, BORDER_SUBTLE, DOT_BAD, DOT_IDLE,
    DOT_OK, DOT_WARN, TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY, draw_rfc_pill, draw_rfc_pill_at,
    format_gb, truncate_chars,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BenchSortCol {
    Model,
    #[default]
    Decode,
    Prefill,
    Ttft,
    PeakMem,
    Power,
    Efficiency,
}

#[derive(Debug, Clone)]
pub struct BenchTabState {
    pub sort_col: BenchSortCol,
    pub sort_asc: bool,
    pub selected_model_idx: usize,
    pub max_tokens_idx: usize,
}

impl Default for BenchTabState {
    fn default() -> Self {
        Self {
            sort_col: BenchSortCol::Decode,
            sort_asc: false,
            selected_model_idx: 0,
            max_tokens_idx: 1,
        }
    }
}

pub fn show_benchmarks_tab(
    ui: &mut Ui,
    state: &mut BenchTabState,
    live: &LiveDataState,
    pending_cmds: &mut Vec<ClientCommand>,
) {
    // 1. Run Benchmark Action Card
    rfc_card(ui, |ui| {
        ui.horizontal(|ui| {
            ui.styled_text(
                "Run Benchmark",
                TextStyle::new(13.5).weight(Weight::Semibold),
                TEXT_PRIMARY,
            );
            if live.benchmark_running {
                ui.space(6.0);
                ui.spinner();
                if let Some((ref model, ref stage, _)) = live.benchmark_progress {
                    ui.styled_text(
                        &format!("{model} · {stage}"),
                        TextStyle::new(11.5).mono(),
                        TEXT_MUTED,
                    );
                }
            }
        });

        let mut model_choices: Vec<(String, Option<BackendKind>)> = Vec::new();
        if let Some(snap) = live.snapshot.as_ref() {
            for s in &snap.slots {
                if !model_choices.iter().any(|(id, _)| id == &s.id) {
                    model_choices.push((s.id.clone(), Some(s.backend)));
                }
            }
            for m in &snap.models {
                if (m.available || m.loaded) && !model_choices.iter().any(|(id, _)| id == &m.id) {
                    model_choices.push((m.id.clone(), Some(m.backend)));
                }
            }
        }
        if model_choices.is_empty() {
            model_choices.push(("qwen4".to_string(), Some(BackendKind::Unsloth)));
        }
        if state.selected_model_idx >= model_choices.len() {
            state.selected_model_idx = 0;
        }
        let labels: Vec<&str> = model_choices.iter().map(|(id, _)| id.as_str()).collect();
        let token_opts = ["128 tok", "256 tok", "512 tok"];
        let token_vals = [128u32, 256, 512];

        ui.horizontal(|ui| {
            ui.styled_text("Model", TextStyle::new(11.5).weight(Weight::Medium), TEXT_MUTED);
            ComboBox::new(&mut state.selected_model_idx, &labels)
                .width(240.0)
                .show(ui);
            ui.space(8.0);
            ui.styled_text("Tokens", TextStyle::new(11.5).weight(Weight::Medium), TEXT_MUTED);
            ui.add(Segmented::new(&mut state.max_tokens_idx, &token_opts).fit());
            ui.space(10.0);
            if rfc_run_button(ui, "Run Benchmark", !live.benchmark_running) {
                let (model, backend) = model_choices[state.selected_model_idx].clone();
                let max_tokens = token_vals[state.max_tokens_idx.min(2)];
                pending_cmds.push(ClientCommand::RunBenchmark {
                    model,
                    backend,
                    max_tokens,
                });
            }
        });

        if live.benchmark_running
            && let Some((_, _, progress)) = live.benchmark_progress
        {
            ui.space(4.0);
            ui.add(ProgressBar::new(progress).height(4.0).tint(Color::white(0.82)));
        }
    });

    ui.space(6.0);

    // 2. Sortable Leaderboard Card
    rfc_card(ui, |ui| {
        ui.horizontal(|ui| {
            ui.styled_text(
                "Model Benchmark Leaderboard",
                TextStyle::new(13.5).weight(Weight::Semibold),
                TEXT_PRIMARY,
            );
            ui.space(6.0);
            let cnt = format!(
                "{} run{}",
                live.benchmarks.len(),
                if live.benchmarks.len() == 1 { "" } else { "s" }
            );
            draw_rfc_pill(ui, &cnt, None, false);
        });
        ui.styled_text(
            "Click any column header to sort. Relative decode bars scale against the fastest recorded run.",
            TextStyle::new(11.5),
            TEXT_MUTED,
        );
        ui.space(6.0);

        let mut records: Vec<&BenchmarkRecord> = live.benchmarks.iter().collect();
        records.sort_by(|a, b| {
            let ord = match state.sort_col {
                BenchSortCol::Model => a
                    .display_label()
                    .to_ascii_lowercase()
                    .cmp(&b.display_label().to_ascii_lowercase()),
                BenchSortCol::Decode => cmp_f64(a.decode_tok_s, b.decode_tok_s),
                BenchSortCol::Prefill => cmp_f64(a.prefill_tok_s, b.prefill_tok_s),
                BenchSortCol::Ttft => cmp_f64(a.ttft_ms, b.ttft_ms),
                BenchSortCol::PeakMem => cmp_f64(a.peak_mem_gb, b.peak_mem_gb),
                BenchSortCol::Power => cmp_f64(a.avg_power_w, b.avg_power_w),
                BenchSortCol::Efficiency => cmp_f64(a.tok_per_w, b.tok_per_w),
            };
            if state.sort_asc { ord } else { ord.reverse() }
        });

        let max_decode = records
            .iter()
            .map(|r| r.decode_tok_s)
            .fold(0.0_f64, f64::max)
            .max(1.0);

        let total_w = ui.available_width();
        let col_model = total_w * 0.21;
        let col_backend = total_w * 0.10;
        let col_decode = total_w * 0.17;
        let col_prefill = total_w * 0.085;
        let col_ttft = total_w * 0.075;
        let col_ram = total_w * 0.075;
        let col_power = total_w * 0.07;
        let col_tokw = total_w * 0.065;
        let col_jtok = total_w * 0.06;
        let col_status = (total_w
            - col_model
            - col_backend
            - col_decode
            - col_prefill
            - col_ttft
            - col_ram
            - col_power
            - col_tokw
            - col_jtok)
            .max(76.0);

        let hdr_rect = ui.allocate(vec2(total_w, 26.0));
        let cols: [(&str, f32, f32, Option<BenchSortCol>); 10] = [
            ("MODEL", 0.0, col_model, Some(BenchSortCol::Model)),
            ("ENGINE", col_model, col_backend, None),
            ("DECODE", col_model + col_backend, col_decode, Some(BenchSortCol::Decode)),
            (
                "PREFILL",
                col_model + col_backend + col_decode,
                col_prefill,
                Some(BenchSortCol::Prefill),
            ),
            (
                "TTFT",
                col_model + col_backend + col_decode + col_prefill,
                col_ttft,
                Some(BenchSortCol::Ttft),
            ),
            (
                "PEAK",
                col_model + col_backend + col_decode + col_prefill + col_ttft,
                col_ram,
                Some(BenchSortCol::PeakMem),
            ),
            (
                "AVG W",
                col_model + col_backend + col_decode + col_prefill + col_ttft + col_ram,
                col_power,
                Some(BenchSortCol::Power),
            ),
            (
                "TOK/W",
                col_model + col_backend + col_decode + col_prefill + col_ttft + col_ram + col_power,
                col_tokw,
                Some(BenchSortCol::Efficiency),
            ),
            (
                "J/TOK",
                col_model
                    + col_backend
                    + col_decode
                    + col_prefill
                    + col_ttft
                    + col_ram
                    + col_power
                    + col_tokw,
                col_jtok,
                None,
            ),
            (
                "STATUS",
                col_model
                    + col_backend
                    + col_decode
                    + col_prefill
                    + col_ttft
                    + col_ram
                    + col_power
                    + col_tokw
                    + col_jtok,
                col_status,
                None,
            ),
        ];

        for (label, off, w, sort_opt) in cols {
            let r = Rect::from_min_size(vec2(hdr_rect.min.x + off, hdr_rect.min.y), vec2(w, 26.0));
            let active = sort_opt.is_some() && sort_opt == Some(state.sort_col);
            let txt = if active {
                format!("{} {}", label, if state.sort_asc { "▲" } else { "▼" })
            } else {
                label.to_string()
            };
            let mut hovered = false;
            if let Some(kind) = sort_opt {
                let id = ui.make_id(("bench_sort", label));
                let resp = ui.interact(id, r, Sense::Click);
                hovered = resp.hovered;
                if hovered {
                    ui.ctx.cursor = Cursor::Pointer;
                }
                if resp.clicked() {
                    if active {
                        state.sort_asc = !state.sort_asc;
                    } else {
                        state.sort_col = kind;
                        state.sort_asc = matches!(kind, BenchSortCol::Model | BenchSortCol::Ttft);
                    }
                }
            }
            let st = TextStyle::new(10.5).weight(Weight::Semibold);
            let lay = ui.layout_text(&txt, &st);
            let fg = if active {
                TEXT_PRIMARY
            } else if hovered {
                TEXT_SECONDARY
            } else {
                TEXT_MUTED
            };
            ui.painter()
                .text(vec2(r.min.x, r.center().y - lay.size.y * 0.5), &lay, fg);
        }
        draw_rfc_divider(ui);

        if records.is_empty() {
            ui.space(10.0);
            ui.styled_text(
                "No benchmarks recorded yet. Select a model above and click Run Benchmark.",
                TextStyle::new(12.5),
                TEXT_SECONDARY,
            );
            ui.space(4.0);
        } else {
            let old_spacing = ui.spacing;
            ui.spacing = 0.0;
            for (idx, rec) in records.iter().enumerate() {
                let row_h = 48.0;
                let row_rect = ui.allocate(vec2(total_w, row_h));
                let row_id = ui.make_id(("bench_row", idx, rec.model_id.as_str()));
                let resp = ui.interact(row_id, row_rect, Sense::Hover);
                let hov = ui.ctx.animate_bool(row_id.with("h"), resp.hovered, Tuning::SNAP);

                let name_st = TextStyle::new(12.5).weight(Weight::Semibold);
                let sub_st = TextStyle::new(10.0).mono();
                let val_st = TextStyle::new(11.5).weight(Weight::Medium).mono();
                let badge_st = TextStyle::new(10.0).weight(Weight::Medium).mono();

                let display = truncate_chars(rec.display_label(), 24);
                let quant_meta = if rec.status.eq_ignore_ascii_case("ERROR")
                    && !rec.error.trim().is_empty()
                {
                    truncate_chars(rec.error.trim(), 32)
                } else if !rec.quant.is_empty()
                    && rec.quant.eq_ignore_ascii_case("IMAGE-GEN")
                    && rec.elapsed_s > 0.0
                {
                    format!("IMAGE-GEN · {:.1}s / img", rec.elapsed_s)
                } else if !rec.quant.is_empty() && rec.draft_accept_pct > 0.0 {
                    format!("{} · {:.0}% MTP", rec.quant, rec.draft_accept_pct)
                } else if !rec.quant.is_empty() && rec.context_tested >= 1024 {
                    format!("{} · {}K ctx", rec.quant, rec.context_tested / 1024)
                } else if !rec.quant.is_empty() && rec.context_tested > 0 {
                    format!("{} · {} tok", rec.quant, rec.context_tested)
                } else if !rec.quant.is_empty() {
                    rec.quant.clone()
                } else {
                    truncate_chars(&rec.model_id, 26)
                };
                let eng_txt = rec.engine.to_ascii_uppercase();
                let dec_txt = if rec.decode_tok_s > 0.0 {
                    format!("{:.1} tok/s", rec.decode_tok_s)
                } else {
                    "—".to_string()
                };
                let pre_txt = if rec.prefill_tok_s > 0.0 {
                    format!("{:.0}", rec.prefill_tok_s)
                } else {
                    "—".to_string()
                };
                let ttft_txt = if rec.ttft_ms > 0.0 {
                    format!("{:.0} ms", rec.ttft_ms)
                } else {
                    "—".to_string()
                };
                let ram_txt = if rec.peak_mem_gb > 0.0 {
                    format_gb(rec.peak_mem_gb)
                } else {
                    "—".to_string()
                };
                let pwr_txt = if rec.avg_power_w > 0.0 {
                    format!("{:.0} W", rec.avg_power_w)
                } else {
                    "—".to_string()
                };
                let tokw_txt = if rec.tok_per_w > 0.0 {
                    format!("{:.2}", rec.tok_per_w)
                } else {
                    "—".to_string()
                };
                let jtok_txt = if rec.joules_per_tok > 0.0 {
                    format!("{:.2}", rec.joules_per_tok)
                } else {
                    "—".to_string()
                };
                let status_label = if rec.status.trim().is_empty() {
                    "UNKNOWN".to_string()
                } else {
                    rec.status.trim().to_ascii_uppercase()
                };

                let name_lay = ui.layout_text(&display, &name_st);
                let sub_lay = ui.layout_text(&quant_meta, &sub_st);
                let eng_lay = ui.layout_text(&eng_txt, &badge_st);
                let dec_lay = ui.layout_text(&dec_txt, &val_st);
                let pre_lay = ui.layout_text(&pre_txt, &val_st);
                let ttft_lay = ui.layout_text(&ttft_txt, &val_st);
                let ram_lay = ui.layout_text(&ram_txt, &val_st);
                let pwr_lay = ui.layout_text(&pwr_txt, &val_st);
                let tokw_lay = ui.layout_text(&tokw_txt, &val_st);
                let jtok_lay = ui.layout_text(&jtok_txt, &val_st);
                let status_lay = ui.layout_text(&status_label, &badge_st);

                let (st_dot, st_strong) = bench_status_dot(&status_label);
                let frac = (rec.decode_tok_s / max_decode).clamp(0.0, 1.0) as f32;
                let is_top = frac >= 0.995 && st_strong;

                {
                    let mut p = ui.painter();
                    if hov > 0.01 {
                        p.fill(
                            row_rect.expand2(vec2(6.0, -1.0)),
                            6.0,
                            Color::white(0.035 * hov),
                        );
                    }
                    let x0 = row_rect.min.x;
                    let cy = row_rect.center().y;
                    p.text(vec2(x0, row_rect.min.y + 8.0), &name_lay, TEXT_PRIMARY);
                    p.text(vec2(x0, row_rect.min.y + 26.0), &sub_lay, TEXT_MUTED);

                    let e_rect = Rect::from_min_size(
                        vec2(x0 + col_model, cy - 10.5),
                        vec2((eng_lay.size.x + 14.0).min(col_backend - 8.0), 21.0),
                    );
                    draw_rfc_pill_at(&mut p, e_rect, &eng_lay, None, false);

                    // Decode value + sleek monochrome relative bar
                    let dx = x0 + col_model + col_backend;
                    p.text(
                        vec2(dx, row_rect.min.y + 9.0),
                        &dec_lay,
                        if rec.decode_tok_s > 0.0 {
                            TEXT_PRIMARY
                        } else {
                            TEXT_MUTED
                        },
                    );
                    let bar_w = (col_decode - 16.0).max(40.0);
                    let track = Rect::from_min_size(vec2(dx, row_rect.min.y + 30.0), vec2(bar_w, 4.5));
                    p.fill(track, Corner::Capsule, Color::white(0.08));
                    if frac > 0.005 {
                        let fill_color = if is_top {
                            Color::white(0.95)
                        } else if st_strong {
                            Color::white(0.78)
                        } else {
                            DOT_IDLE
                        };
                        let fw = (bar_w * frac).max(4.5);
                        p.fill(
                            Rect::from_min_size(track.min, vec2(fw, 4.5)),
                            Corner::Capsule,
                            fill_color,
                        );
                    }

                    let mut cx = dx + col_decode;
                    p.text(
                        vec2(cx, cy - pre_lay.size.y * 0.5),
                        &pre_lay,
                        if rec.prefill_tok_s > 0.0 {
                            TEXT_SECONDARY
                        } else {
                            TEXT_MUTED
                        },
                    );
                    cx += col_prefill;
                    p.text(
                        vec2(cx, cy - ttft_lay.size.y * 0.5),
                        &ttft_lay,
                        if rec.ttft_ms > 0.0 {
                            TEXT_SECONDARY
                        } else {
                            TEXT_MUTED
                        },
                    );
                    cx += col_ttft;
                    p.text(
                        vec2(cx, cy - ram_lay.size.y * 0.5),
                        &ram_lay,
                        if rec.peak_mem_gb > 0.0 {
                            TEXT_SECONDARY
                        } else {
                            TEXT_MUTED
                        },
                    );
                    cx += col_ram;
                    p.text(
                        vec2(cx, cy - pwr_lay.size.y * 0.5),
                        &pwr_lay,
                        if rec.avg_power_w > 0.0 {
                            TEXT_SECONDARY
                        } else {
                            TEXT_MUTED
                        },
                    );
                    cx += col_power;
                    p.text(
                        vec2(cx, cy - tokw_lay.size.y * 0.5),
                        &tokw_lay,
                        if rec.tok_per_w > 0.0 {
                            TEXT_PRIMARY
                        } else {
                            TEXT_MUTED
                        },
                    );
                    cx += col_tokw;
                    p.text(
                        vec2(cx, cy - jtok_lay.size.y * 0.5),
                        &jtok_lay,
                        if rec.joules_per_tok > 0.0 {
                            TEXT_SECONDARY
                        } else {
                            TEXT_MUTED
                        },
                    );
                    cx += col_jtok;

                    let s_rect = Rect::from_min_size(
                        vec2(cx, cy - 10.5),
                        vec2((status_lay.size.x + 26.0).min(total_w - (cx - x0)), 21.0),
                    );
                    draw_rfc_pill_at(&mut p, s_rect, &status_lay, Some(st_dot), st_strong);
                }

                if idx + 1 < records.len() {
                    draw_rfc_divider(ui);
                }
            }
            ui.spacing = old_spacing;
        }
    });
}

fn bench_status_dot(status: &str) -> (Color, bool) {
    match status.trim().to_ascii_uppercase().as_str() {
        "PASSED" | "OK" | "SUCCESS" => (DOT_OK, true),
        "RUNNING" | "PARTIAL" | "WARM" | "SKIPPED" => (DOT_WARN, false),
        "FAILED" | "ERROR" | "TIMEOUT" | "OOM" => (DOT_BAD, false),
        _ => (DOT_IDLE, false),
    }
}

fn rfc_card<R>(ui: &mut Ui, f: impl FnOnce(&mut Ui) -> R) -> R {
    let id = ui.next_id();
    let w = ui.available_width();
    let start = ui.next_pos();
    let h_id = id.with("rfc_card_h");
    let prev_h: f32 = ui.ctx.get(h_id);
    let pad_x = 16.0;
    let pad_y = 14.0;
    if prev_h > 0.0 {
        let card_rect = Rect::from_min_size(start, vec2(w, prev_h));
        let mut p = ui.painter();
        p.fill(card_rect, 12.0, BG_SURFACE);
        p.stroke(card_rect, 12.0, 1.0, BORDER);
    }
    let inner = Rect {
        min: start + vec2(pad_x, pad_y),
        max: vec2(start.x + w - pad_x, ui.max_rect.max.y),
    };
    let (out, used_size) = ui.in_rect_sized(id, inner, f);
    let used_h = used_size.y + pad_y * 2.0;
    if (used_h - prev_h).abs() > 0.5 {
        ui.ctx.set(h_id, used_h);
        ui.ctx.request_relayout();
    }
    ui.allocate(vec2(w, used_h));
    out
}

fn draw_rfc_divider(ui: &mut Ui) {
    let w = ui.available_width();
    let r = ui.allocate(vec2(w, 1.0));
    ui.painter().fill(r, 0.0, BORDER_SUBTLE);
}

fn rfc_run_button(ui: &mut Ui, label: &str, enabled: bool) -> bool {
    let sense = if enabled { Sense::Click } else { Sense::Hover };
    let resp = ui.allocate_response(vec2(130.0, 30.0), sense);
    if enabled && resp.hovered {
        ui.ctx.cursor = Cursor::Pointer;
    }
    let hov = if enabled {
        ui.ctx.animate_bool(resp.id.with("hov"), resp.hovered, Tuning::SNAP)
    } else {
        0.0
    };
    let st = TextStyle::new(12.0).weight(Weight::Semibold);
    let lay = ui.layout_text(label, &st);
    let total_cw = 18.0 + lay.size.x;
    let start_x = resp.rect.center().x - total_cw * 0.5;
    let cy = resp.rect.center().y;

    let bg = if !enabled {
        BG_SURFACE
    } else {
        BG_ACTIVE.lerp(BG_ELEVATED, (1.0 - hov) * 0.35)
    };
    let border = if !enabled {
        BORDER_SUBTLE
    } else {
        BORDER_STRONG
    };
    let fg = if !enabled {
        TEXT_MUTED.alpha(0.55)
    } else {
        TEXT_PRIMARY
    };

    let mut p = ui.painter();
    p.fill(resp.rect, 7.0, bg);
    p.stroke(resp.rect, 7.0, 1.0, border);
    p.icon(vec2(start_x + 6.0, cy), 13.0, Icon::Play, fg);
    p.text(vec2(start_x + 18.0, cy - lay.size.y * 0.5), &lay, fg);
    enabled && resp.clicked()
}

trait BenchmarkDisplayExt {
    fn display_label(&self) -> &str;
}

impl BenchmarkDisplayExt for BenchmarkRecord {
    fn display_label(&self) -> &str {
        if self.display_name.trim().is_empty() {
            &self.model_id
        } else {
            &self.display_name
        }
    }
}

fn cmp_f64(a: f64, b: f64) -> Ordering {
    a.partial_cmp(&b).unwrap_or(Ordering::Equal)
}
