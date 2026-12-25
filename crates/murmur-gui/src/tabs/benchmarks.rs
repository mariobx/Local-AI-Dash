#![forbid(unsafe_code)]

use std::cmp::Ordering;

use murmur_core::{
    BackendKind, BenchmarkRecord, CodingEvalSummary, CodingTaskBreakdown, normalize_eval_model_key,
};
use rust_glass::context::Cursor;
use rust_glass::prelude::*;

use crate::client::{ClientCommand, LiveDataState};
use crate::theme::{
    BG_ACTIVE, BG_ELEVATED, BG_SURFACE, BORDER_STRONG, BORDER_SUBTLE, DOT_BAD, DOT_IDLE, DOT_OK,
    DOT_WARN, SEMANTIC_TEAL, TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY, draw_glass_card_frame,
    draw_rfc_pill, draw_rfc_pill_at, format_gb, truncate_chars,
};

const CANONICAL_TASKS: [(&str, &str); 6] = [
    ("code", "CODE"),
    ("fix", "FIX"),
    ("test", "TEST"),
    ("markdown", "DOCS"),
    ("architecture", "ARCH"),
    ("security", "SEC"),
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BenchSortCol {
    Model,
    PassAt1,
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
    pub expanded_row_key: Option<String>,
}

impl Default for BenchTabState {
    fn default() -> Self {
        Self {
            sort_col: BenchSortCol::Decode,
            sort_asc: false,
            selected_model_idx: 0,
            max_tokens_idx: 1,
            expanded_row_key: None,
        }
    }
}

struct BenchRow<'a> {
    row_key: String,
    bench: Option<&'a BenchmarkRecord>,
    eval: Option<&'a CodingEvalSummary>,
}

impl<'a> BenchRow<'a> {
    fn display_label(&self) -> &str {
        if let Some(b) = self.bench {
            b.display_label()
        } else if let Some(ev) = self.eval {
            if !ev.display_name.trim().is_empty() {
                &ev.display_name
            } else {
                &ev.model_id
            }
        } else {
            "—"
        }
    }

    fn engine_label(&self) -> String {
        if let Some(b) = self.bench {
            if let Some(node) = b.engine.strip_prefix("remote:") {
                truncate_chars(&node.to_ascii_uppercase(), 10)
            } else {
                b.engine.to_ascii_uppercase()
            }
        } else if let Some(ev) = self.eval {
            if ev.runs > 0 {
                "CODING".to_string()
            } else {
                "PROFILE".to_string()
            }
        } else {
            "—".to_string()
        }
    }

    fn decode_tok_s(&self) -> f64 {
        self.bench.map(|b| b.decode_tok_s).unwrap_or(0.0)
    }

    fn prefill_tok_s(&self) -> f64 {
        self.bench.map(|b| b.prefill_tok_s).unwrap_or(0.0)
    }

    fn ttft_ms(&self) -> f64 {
        self.bench.map(|b| b.ttft_ms).unwrap_or(0.0)
    }

    fn peak_mem_gb(&self) -> f64 {
        self.bench.map(|b| b.peak_mem_gb).unwrap_or(0.0)
    }

    fn avg_power_w(&self) -> f64 {
        self.bench.map(|b| b.avg_power_w).unwrap_or(0.0)
    }

    fn tok_per_w(&self) -> f64 {
        self.bench.map(|b| b.tok_per_w).unwrap_or(0.0)
    }

    fn pass_sort_key(&self) -> (u8, f64, usize) {
        if let Some(ev) = self.eval {
            if ev.runs > 0 {
                return (2, ev.attempt_1_pass_rate, ev.runs);
            }
            if let Some(avg) = avg_profile_score(ev) {
                return (1, avg, 0);
            }
        }
        (0, -1.0, 0)
    }
}

pub fn show_benchmarks_tab(
    ui: &mut Ui,
    state: &mut BenchTabState,
    live: &LiveDataState,
    pending_cmds: &mut Vec<ClientCommand>,
) {
    // 1. Run Benchmark Action Card (supports local AND online remote/ephemeral `<node>/<model>`)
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
                if m.backend == BackendKind::Remote {
                    if m.online.unwrap_or(m.backend_online)
                        && !model_choices.iter().any(|(id, _)| id == &m.id)
                    {
                        model_choices.push((m.id.clone(), None));
                    }
                } else if (m.available || m.loaded)
                    && !model_choices.iter().any(|(id, _)| id == &m.id)
                {
                    model_choices.push((m.id.clone(), Some(m.backend)));
                }
            }
        }
        let has_models = !model_choices.is_empty();
        if !has_models {
            model_choices.push(("(no models online)".to_string(), None));
        }
        if state.selected_model_idx >= model_choices.len() {
            state.selected_model_idx = 0;
        }
        let labels: Vec<&str> = model_choices.iter().map(|(id, _)| id.as_str()).collect();
        let token_opts = ["128 tok", "256 tok", "512 tok"];
        let token_vals = [128u32, 256, 512];

        ui.horizontal(|ui| {
            ui.styled_text(
                "Model",
                TextStyle::new(11.5).weight(Weight::Medium),
                TEXT_MUTED,
            );
            ComboBox::new(&mut state.selected_model_idx, &labels)
                .width(268.0)
                .show(ui);
            ui.space(8.0);
            ui.styled_text(
                "Tokens",
                TextStyle::new(11.5).weight(Weight::Medium),
                TEXT_MUTED,
            );
            ui.add(Segmented::new(&mut state.max_tokens_idx, &token_opts).fit());
            ui.space(10.0);
            if rfc_run_button(ui, "Run Benchmark", has_models && !live.benchmark_running) {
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

    // 2. Sortable Leaderboard Card (Speed + Power + Real Coding Reliability & Per-Task Drawer)
    rfc_card(ui, |ui| {
        ui.horizontal(|ui| {
            ui.styled_text(
                "Model Benchmark & Coding Reliability",
                TextStyle::new(13.5).weight(Weight::Semibold),
                TEXT_PRIMARY,
            );
            ui.space(6.0);
            let cnt = format!(
                "{} speed",
                live.benchmarks.len(),
            );
            draw_rfc_pill(ui, &cnt, None, false);
            if live.coding_evals_total > 0 {
                ui.space(4.0);
                let ev_cnt = format!(
                    "{} coding eval{}",
                    live.coding_evals_total,
                    if live.coding_evals_total == 1 { "" } else { "s" }
                );
                draw_rfc_pill(ui, &ev_cnt, Some(DOT_OK), false);
            } else if !live.coding_evals.is_empty() {
                ui.space(4.0);
                let pr_cnt = format!("{} profiles", live.coding_evals.len());
                draw_rfc_pill(ui, &pr_cnt, Some(SEMANTIC_TEAL), false);
            }
        });
        ui.styled_text(
            "Click headers to sort by Pass@1 or speed. Click any evaluated row to expand its per-task breakdown.",
            TextStyle::new(11.5),
            TEXT_MUTED,
        );
        ui.space(6.0);

        // Pair speed benchmarks with real-world CodingEvalSummary records, and surface
        // any evaluated/profiled models that have not yet been speed-benchmarked.
        let mut matched_eval_indices = vec![false; live.coding_evals.len()];
        let mut rows: Vec<BenchRow<'_>> = Vec::with_capacity(live.benchmarks.len() + 4);
        for rec in &live.benchmarks {
            let eval_idx = find_coding_eval_index(rec, &live.coding_evals);
            let eval = eval_idx.map(|i| {
                matched_eval_indices[i] = true;
                &live.coding_evals[i]
            });
            rows.push(BenchRow {
                row_key: rec.key(),
                bench: Some(rec),
                eval,
            });
        }
        for (i, ev) in live.coding_evals.iter().enumerate() {
            if !matched_eval_indices[i] && (ev.runs > 0 || !ev.by_task.is_empty()) {
                rows.push(BenchRow {
                    row_key: format!("eval:{}", ev.model_id),
                    bench: None,
                    eval: Some(ev),
                });
            }
        }

        rows.sort_by(|a, b| {
            let ord = match state.sort_col {
                BenchSortCol::Model => a
                    .display_label()
                    .to_ascii_lowercase()
                    .cmp(&b.display_label().to_ascii_lowercase()),
                BenchSortCol::PassAt1 => {
                    let (ta, va, ra) = a.pass_sort_key();
                    let (tb, vb, rb) = b.pass_sort_key();
                    ta.cmp(&tb)
                        .then_with(|| cmp_f64(va, vb))
                        .then_with(|| ra.cmp(&rb))
                }
                BenchSortCol::Decode => cmp_f64(a.decode_tok_s(), b.decode_tok_s()),
                BenchSortCol::Prefill => cmp_f64(a.prefill_tok_s(), b.prefill_tok_s()),
                BenchSortCol::Ttft => cmp_f64(a.ttft_ms(), b.ttft_ms()),
                BenchSortCol::PeakMem => cmp_f64(a.peak_mem_gb(), b.peak_mem_gb()),
                BenchSortCol::Power => cmp_f64(a.avg_power_w(), b.avg_power_w()),
                BenchSortCol::Efficiency => cmp_f64(a.tok_per_w(), b.tok_per_w()),
            };
            if state.sort_asc { ord } else { ord.reverse() }
        });

        let max_decode = rows
            .iter()
            .map(BenchRow::decode_tok_s)
            .fold(0.0_f64, f64::max)
            .max(1.0);

        let total_w = ui.available_width();
        let col_model = total_w * 0.21;
        let col_engine = total_w * 0.095;
        let col_pass = total_w * 0.185;
        let col_decode = total_w * 0.135;
        let col_prefill = total_w * 0.065;
        let col_ttft = total_w * 0.065;
        let col_ram = total_w * 0.065;
        let col_power = total_w * 0.055;
        let col_tokw = total_w * 0.050;
        let col_status = (total_w
            - col_model
            - col_engine
            - col_pass
            - col_decode
            - col_prefill
            - col_ttft
            - col_ram
            - col_power
            - col_tokw)
            .max(74.0);

        let hdr_rect = ui.allocate(vec2(total_w, 26.0));
        let cols: [(&str, f32, f32, Option<BenchSortCol>); 10] = [
            ("MODEL", 0.0, col_model, Some(BenchSortCol::Model)),
            ("ENGINE", col_model, col_engine, None),
            (
                "PASS@1",
                col_model + col_engine,
                col_pass,
                Some(BenchSortCol::PassAt1),
            ),
            (
                "DECODE",
                col_model + col_engine + col_pass,
                col_decode,
                Some(BenchSortCol::Decode),
            ),
            (
                "PREFILL",
                col_model + col_engine + col_pass + col_decode,
                col_prefill,
                Some(BenchSortCol::Prefill),
            ),
            (
                "TTFT",
                col_model + col_engine + col_pass + col_decode + col_prefill,
                col_ttft,
                Some(BenchSortCol::Ttft),
            ),
            (
                "PEAK",
                col_model + col_engine + col_pass + col_decode + col_prefill + col_ttft,
                col_ram,
                Some(BenchSortCol::PeakMem),
            ),
            (
                "AVG W",
                col_model + col_engine + col_pass + col_decode + col_prefill + col_ttft + col_ram,
                col_power,
                Some(BenchSortCol::Power),
            ),
            (
                "TOK/W",
                col_model
                    + col_engine
                    + col_pass
                    + col_decode
                    + col_prefill
                    + col_ttft
                    + col_ram
                    + col_power,
                col_tokw,
                Some(BenchSortCol::Efficiency),
            ),
            (
                "STATUS",
                col_model
                    + col_engine
                    + col_pass
                    + col_decode
                    + col_prefill
                    + col_ttft
                    + col_ram
                    + col_power
                    + col_tokw,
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

        if rows.is_empty() {
            ui.space(10.0);
            ui.styled_text(
                "No benchmarks or coding evals recorded yet. Select a model above and click Run Benchmark.",
                TextStyle::new(12.5),
                TEXT_SECONDARY,
            );
            ui.space(4.0);
        } else {
            let old_spacing = ui.spacing;
            ui.spacing = 0.0;
            for (idx, row) in rows.iter().enumerate() {
                let has_drawer = row.eval.is_some();
                let is_expanded =
                    has_drawer && state.expanded_row_key.as_deref() == Some(row.row_key.as_str());

                let row_h = 52.0;
                let row_rect = ui.allocate(vec2(total_w, row_h));
                let row_id = ui.make_id(("bench_row", idx, row.row_key.as_str()));
                let sense = if has_drawer {
                    Sense::Click
                } else {
                    Sense::Hover
                };
                let resp = ui.interact(row_id, row_rect, sense);
                if has_drawer && resp.hovered {
                    ui.ctx.cursor = Cursor::Pointer;
                }
                if has_drawer && resp.clicked() {
                    if is_expanded {
                        state.expanded_row_key = None;
                    } else {
                        state.expanded_row_key = Some(row.row_key.clone());
                    }
                }
                if let Some(ev) = row.eval {
                    let tip = build_coding_hover_tooltip(ev);
                    let _ = resp.on_hover_text(ui, &tip);
                }

                let hov = ui.ctx.animate_bool(row_id.with("h"), resp.hovered, Tuning::SNAP);

                let name_st = TextStyle::new(12.5).weight(Weight::Semibold);
                let sub_st = TextStyle::new(10.0).mono();
                let val_st = TextStyle::new(11.5).weight(Weight::Medium).mono();
                let pass_st = TextStyle::new(11.0).weight(Weight::Semibold).mono();
                let badge_st = TextStyle::new(10.0).weight(Weight::Medium).mono();

                let chev = if has_drawer {
                    if is_expanded { "▾ " } else { "▸ " }
                } else {
                    ""
                };
                let display = format!("{chev}{}", truncate_chars(row.display_label(), 23));
                let quant_meta = row
                    .bench
                    .map(format_bench_submeta)
                    .unwrap_or_else(|| {
                        row.eval
                            .and_then(|e| e.last_run.as_deref())
                            .map(|ts| format!("last eval {}", truncate_chars(ts, 16)))
                            .unwrap_or_else(|| "learned task profile".to_string())
                    });
                let eng_txt = row.engine_label();
                let is_remote_engine = row
                    .bench
                    .is_some_and(|b| b.engine.starts_with("remote:"));

                let (pass_line1, pass_line2, pass_dot) = format_pass_cells(row.eval);

                let dec_val = row.decode_tok_s();
                let dec_txt = if dec_val > 0.0 {
                    format!("{dec_val:.1} tok/s")
                } else {
                    "—".to_string()
                };
                let pre_val = row.prefill_tok_s();
                let pre_txt = if pre_val > 0.0 {
                    format!("{pre_val:.0}")
                } else {
                    "—".to_string()
                };
                let ttft_val = row.ttft_ms();
                let ttft_txt = if ttft_val > 0.0 {
                    format!("{ttft_val:.0} ms")
                } else {
                    "—".to_string()
                };
                let ram_val = row.peak_mem_gb();
                let ram_txt = if ram_val > 0.0 {
                    format_gb(ram_val)
                } else {
                    "—".to_string()
                };
                let pwr_val = row.avg_power_w();
                let pwr_txt = if pwr_val > 0.0 {
                    format!("{pwr_val:.0} W")
                } else {
                    "—".to_string()
                };
                let tokw_val = row.tok_per_w();
                let tokw_txt = if tokw_val > 0.0 {
                    format!("{tokw_val:.2}")
                } else {
                    "—".to_string()
                };
                let status_label = if let Some(b) = row.bench {
                    if b.status.trim().is_empty() {
                        "UNKNOWN".to_string()
                    } else {
                        b.status.trim().to_ascii_uppercase()
                    }
                } else if row.eval.is_some_and(|e| e.runs > 0) {
                    "EVALS".to_string()
                } else {
                    "PROFILE".to_string()
                };

                let name_lay = ui.layout_text(&display, &name_st);
                let sub_lay = ui.layout_text(&quant_meta, &sub_st);
                let eng_lay = ui.layout_text(&eng_txt, &badge_st);
                let pass1_lay = ui.layout_text(&pass_line1, &pass_st);
                let pass2_lay = pass_line2.as_deref().map(|s| ui.layout_text(s, &sub_st));
                let dec_lay = ui.layout_text(&dec_txt, &val_st);
                let pre_lay = ui.layout_text(&pre_txt, &val_st);
                let ttft_lay = ui.layout_text(&ttft_txt, &val_st);
                let ram_lay = ui.layout_text(&ram_txt, &val_st);
                let pwr_lay = ui.layout_text(&pwr_txt, &val_st);
                let tokw_lay = ui.layout_text(&tokw_txt, &val_st);
                let status_lay = ui.layout_text(&status_label, &badge_st);

                let (st_dot, st_strong) = bench_status_dot(&status_label);
                let frac = (dec_val / max_decode).clamp(0.0, 1.0) as f32;
                let is_top = frac >= 0.995 && st_strong && dec_val > 0.0;

                {
                    let mut p = ui.painter();
                    if is_expanded {
                        p.fill(
                            row_rect.expand2(vec2(6.0, -1.0)),
                            6.0,
                            Color::white(0.045),
                        );
                    } else if hov > 0.01 {
                        p.fill(
                            row_rect.expand2(vec2(6.0, -1.0)),
                            6.0,
                            Color::white(0.035 * hov),
                        );
                    }
                    let x0 = row_rect.min.x;
                    let cy = row_rect.center().y;
                    p.text(vec2(x0, row_rect.min.y + 9.0), &name_lay, TEXT_PRIMARY);
                    p.text(vec2(x0, row_rect.min.y + 29.0), &sub_lay, TEXT_MUTED);

                    let e_extra = if is_remote_engine { 22.0 } else { 14.0 };
                    let e_rect = Rect::from_min_size(
                        vec2(x0 + col_model, cy - 10.5),
                        vec2((eng_lay.size.x + e_extra).min(col_engine - 8.0), 21.0),
                    );
                    draw_rfc_pill_at(
                        &mut p,
                        e_rect,
                        &eng_lay,
                        if is_remote_engine {
                            Some(SEMANTIC_TEAL)
                        } else {
                            None
                        },
                        false,
                    );

                    // PASS@1 reliability column
                    let px = x0 + col_model + col_engine;
                    if let Some(dot_c) = pass_dot {
                        p.fill(
                            Rect::from_center_size(vec2(px + 3.5, row_rect.min.y + 16.0), Vec2::splat(6.0)),
                            Corner::Capsule,
                            dot_c,
                        );
                        p.text(
                            vec2(px + 11.0, row_rect.min.y + 9.0),
                            &pass1_lay,
                            TEXT_PRIMARY,
                        );
                    } else {
                        p.text(
                            vec2(px, row_rect.min.y + 16.0),
                            &pass1_lay,
                            TEXT_MUTED,
                        );
                    }
                    if let Some(ref p2) = pass2_lay {
                        p.text(
                            vec2(px + if pass_dot.is_some() { 11.0 } else { 0.0 }, row_rect.min.y + 29.0),
                            p2,
                            TEXT_MUTED,
                        );
                    }

                    // Decode value + sleek monochrome relative bar
                    let dx = px + col_pass;
                    p.text(
                        vec2(dx, row_rect.min.y + 10.0),
                        &dec_lay,
                        if dec_val > 0.0 {
                            TEXT_PRIMARY
                        } else {
                            TEXT_MUTED
                        },
                    );
                    let bar_w = (col_decode - 16.0).max(36.0);
                    let track =
                        Rect::from_min_size(vec2(dx, row_rect.min.y + 32.0), vec2(bar_w, 4.5));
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
                        if pre_val > 0.0 {
                            TEXT_SECONDARY
                        } else {
                            TEXT_MUTED
                        },
                    );
                    cx += col_prefill;
                    p.text(
                        vec2(cx, cy - ttft_lay.size.y * 0.5),
                        &ttft_lay,
                        if ttft_val > 0.0 {
                            TEXT_SECONDARY
                        } else {
                            TEXT_MUTED
                        },
                    );
                    cx += col_ttft;
                    p.text(
                        vec2(cx, cy - ram_lay.size.y * 0.5),
                        &ram_lay,
                        if ram_val > 0.0 {
                            TEXT_SECONDARY
                        } else {
                            TEXT_MUTED
                        },
                    );
                    cx += col_ram;
                    p.text(
                        vec2(cx, cy - pwr_lay.size.y * 0.5),
                        &pwr_lay,
                        if pwr_val > 0.0 {
                            TEXT_SECONDARY
                        } else {
                            TEXT_MUTED
                        },
                    );
                    cx += col_power;
                    p.text(
                        vec2(cx, cy - tokw_lay.size.y * 0.5),
                        &tokw_lay,
                        if tokw_val > 0.0 {
                            TEXT_PRIMARY
                        } else {
                            TEXT_MUTED
                        },
                    );
                    cx += col_tokw;

                    let s_rect = Rect::from_min_size(
                        vec2(cx, cy - 10.5),
                        vec2((status_lay.size.x + 26.0).min(total_w - (cx - x0)), 21.0),
                    );
                    draw_rfc_pill_at(&mut p, s_rect, &status_lay, Some(st_dot), st_strong);
                }

                // Inline Per-Task Breakdown Drawer when row is expanded
                if is_expanded
                    && let Some(ev) = row.eval
                {
                    draw_task_breakdown_drawer(ui, total_w, ev, row.bench);
                }

                if idx + 1 < rows.len() {
                    draw_rfc_divider(ui);
                }
            }
            ui.spacing = old_spacing;
        }
    });
}

fn draw_task_breakdown_drawer(
    ui: &mut Ui,
    total_w: f32,
    ev: &CodingEvalSummary,
    bench: Option<&BenchmarkRecord>,
) {
    let has_notes = ev
        .profile_notes
        .as_deref()
        .is_some_and(|n| !n.trim().is_empty());
    let drawer_h = if has_notes { 126.0 } else { 102.0 };
    let outer = ui.allocate(vec2(total_w, drawer_h));
    let card = Rect::from_min_size(
        vec2(outer.min.x + 4.0, outer.min.y + 4.0),
        vec2((total_w - 8.0).max(200.0), drawer_h - 10.0),
    );

    let sum_st = TextStyle::new(10.5).weight(Weight::Medium).mono();
    let task_hdr_st = TextStyle::new(9.5).weight(Weight::Semibold).mono();
    let task_val_st = TextStyle::new(11.5).weight(Weight::Semibold).mono();
    let task_sub_st = TextStyle::new(9.5).mono();
    let notes_st = TextStyle::new(10.5);

    let mut summary_parts = Vec::new();
    if ev.runs > 0 {
        summary_parts.push(format!(
            "Pass@1: {:.0}% ({} run{})",
            ev.attempt_1_pass_rate * 100.0,
            ev.runs,
            if ev.runs == 1 { "" } else { "s" }
        ));
        summary_parts.push(format!("Final: {:.0}%", ev.final_pass_rate * 100.0));
        summary_parts.push(format!("Avg tries: {:.2}", ev.avg_attempts));
        if ev.avg_effective_tok_s > 0.0 {
            summary_parts.push(format!("Eff: {:.1} tok/s", ev.avg_effective_tok_s));
        }
        if ev.total_output_tokens > 0 {
            let tok_str = if ev.total_output_tokens >= 1000 {
                format!("{:.1}K tok", ev.total_output_tokens as f64 / 1000.0)
            } else {
                format!("{} tok", ev.total_output_tokens)
            };
            summary_parts.push(format!("Out: {tok_str}"));
        }
    } else if let Some(avg) = avg_profile_score(ev) {
        summary_parts.push(format!("Learned prior: {:.0}% (no runs yet)", avg * 100.0));
    }
    if let Some(b) = bench
        && b.joules_per_tok > 0.0
    {
        summary_parts.push(format!("{:.2} J/tok", b.joules_per_tok));
    }
    if let Some(ref src) = ev.profile_source
        && !src.trim().is_empty()
    {
        summary_parts.push(format!("Profile: {src}"));
    }
    if ev.prefer_no_think == Some(true) {
        summary_parts.push("no_think preferred".to_string());
    }
    let summary_text = summary_parts.join(" · ");
    let summary_lay = ui.layout_text(&truncate_chars(&summary_text, 130), &sum_st);

    struct TaskCell<'a> {
        breakdown: Option<&'a CodingTaskBreakdown>,
        hdr_lay: std::rc::Rc<rust_glass::text::TextLayout>,
        val_lay: std::rc::Rc<rust_glass::text::TextLayout>,
        sub_lay: std::rc::Rc<rust_glass::text::TextLayout>,
    }
    let mut task_cells: Vec<TaskCell<'_>> = Vec::with_capacity(CANONICAL_TASKS.len());
    for (task_key, task_label) in CANONICAL_TASKS {
        let tb = ev.by_task.get(task_key);
        let hdr_lay = ui.layout_text(task_label, &task_hdr_st);
        let (val_txt, sub_txt) = match tb {
            Some(t) if t.runs > 0 => (
                format!("{:.0}%", t.attempt_1_pass_rate * 100.0),
                format!(
                    "{}r · Fin {:.0}%",
                    t.runs,
                    t.final_pass_rate * 100.0
                ),
            ),
            Some(t) if t.profile_score.is_some() => (
                format!("{:.0}%", t.profile_score.unwrap_or(0.0) * 100.0),
                "prior".to_string(),
            ),
            _ => ("—".to_string(), "no data".to_string()),
        };
        let val_lay = ui.layout_text(&val_txt, &task_val_st);
        let sub_lay = ui.layout_text(&sub_txt, &task_sub_st);
        task_cells.push(TaskCell {
            breakdown: tb,
            hdr_lay,
            val_lay,
            sub_lay,
        });
    }

    let notes_lay = ev
        .profile_notes
        .as_deref()
        .filter(|n| !n.trim().is_empty())
        .map(|n| ui.layout_text(&truncate_chars(n.trim(), 125), &notes_st));

    let mut p = ui.painter();
    p.fill(card, 8.0, BG_ELEVATED);
    p.stroke(card, 8.0, 1.0, BORDER_SUBTLE);

    let inner_x = card.min.x + 12.0;
    let inner_w = (card.width() - 24.0).max(160.0);
    p.text(vec2(inner_x, card.min.y + 9.0), &summary_lay, TEXT_SECONDARY);

    let gap = 8.0;
    let n_cols = task_cells.len() as f32;
    let cell_w = ((inner_w - gap * (n_cols - 1.0)) / n_cols).max(60.0);
    let cell_y = card.min.y + 30.0;
    let cell_h = 54.0;

    for (i, cell) in task_cells.iter().enumerate() {
        let cx = inner_x + (i as f32) * (cell_w + gap);
        let cell_r = Rect::from_min_size(vec2(cx, cell_y), vec2(cell_w, cell_h));
        p.fill(cell_r, 6.0, BG_SURFACE);
        p.stroke(cell_r, 6.0, 1.0, BORDER_SUBTLE);

        p.text(vec2(cx + 8.0, cell_y + 6.0), &cell.hdr_lay, TEXT_MUTED);

        let (rate_opt, is_emp) = match cell.breakdown {
            Some(t) if t.runs > 0 => (Some(t.attempt_1_pass_rate), true),
            Some(t) => (t.profile_score, false),
            None => (None, false),
        };
        let val_fg = match (rate_opt, is_emp) {
            (Some(r), true) => pass_rate_color(r),
            (Some(_), false) => TEXT_SECONDARY,
            (None, _) => TEXT_MUTED,
        };
        p.text(vec2(cx + 8.0, cell_y + 20.0), &cell.val_lay, val_fg);
        p.text(vec2(cx + 8.0, cell_y + 37.0), &cell.sub_lay, TEXT_MUTED);

        // Mini horizontal reliability bar on right side of header row
        let bar_w = (cell_w - 60.0).clamp(24.0, 68.0);
        let bar_x = cell_r.max.x - 8.0 - bar_w;
        let track = Rect::from_min_size(vec2(bar_x, cell_y + 10.0), vec2(bar_w, 3.5));
        p.fill(track, Corner::Capsule, Color::white(0.08));
        if let Some(r) = rate_opt {
            let f = r.clamp(0.0, 1.0) as f32;
            if f > 0.01 {
                let col = if is_emp {
                    pass_rate_color(r)
                } else {
                    SEMANTIC_TEAL.alpha(0.65)
                };
                p.fill(
                    Rect::from_min_size(track.min, vec2((bar_w * f).max(3.5), 3.5)),
                    Corner::Capsule,
                    col,
                );
            }
        }
    }

    if let Some(ref nl) = notes_lay {
        p.text(vec2(inner_x, cell_y + cell_h + 7.0), nl, TEXT_MUTED);
    }
}

fn format_bench_submeta(rec: &BenchmarkRecord) -> String {
    if rec.status.eq_ignore_ascii_case("ERROR") && !rec.error.trim().is_empty() {
        truncate_chars(rec.error.trim(), 30)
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
    }
}

fn format_pass_cells(eval: Option<&CodingEvalSummary>) -> (String, Option<String>, Option<Color>) {
    let Some(ev) = eval else {
        return ("—".to_string(), None, None);
    };
    if ev.runs > 0 {
        let p1 = (ev.attempt_1_pass_rate * 100.0).round();
        let fin = (ev.final_pass_rate * 100.0).round();
        let line1 = format!("{p1:.0}% ({}) · Fin {fin:.0}%", ev.runs);
        let line2 = if !ev.best_tasks.is_empty() {
            Some(format!(
                "Best: {}",
                truncate_chars(&ev.best_tasks.join(", "), 22)
            ))
        } else {
            Some(format!("Avg {:.2} tries", ev.avg_attempts))
        };
        (line1, line2, Some(pass_rate_color(ev.attempt_1_pass_rate)))
    } else if let Some(avg) = avg_profile_score(ev) {
        let line1 = format!("Prior {:.0}% (0 runs)", avg * 100.0);
        let line2 = if !ev.best_tasks.is_empty() {
            Some(format!(
                "Best: {}",
                truncate_chars(&ev.best_tasks.join(", "), 22)
            ))
        } else {
            None
        };
        (line1, line2, Some(SEMANTIC_TEAL))
    } else {
        ("—".to_string(), None, None)
    }
}

fn build_coding_hover_tooltip(ev: &CodingEvalSummary) -> String {
    let mut lines = Vec::new();
    if ev.runs > 0 {
        lines.push(format!(
            "Pass@1: {:.0}% ({} runs) · Final: {:.0}%",
            ev.attempt_1_pass_rate * 100.0,
            ev.runs,
            ev.final_pass_rate * 100.0
        ));
    } else if let Some(avg) = avg_profile_score(ev) {
        lines.push(format!("Learned prior: {:.0}% (0 empirical runs)", avg * 100.0));
    }
    if !ev.best_tasks.is_empty() {
        lines.push(format!("Best at: {}", ev.best_tasks.join(", ")));
    }
    lines.push("Click row for per-task breakdown".to_string());
    lines.join("\n")
}

fn avg_profile_score(ev: &CodingEvalSummary) -> Option<f64> {
    let mut sum = 0.0;
    let mut n = 0usize;
    for tb in ev.by_task.values() {
        if let Some(sc) = tb.profile_score {
            sum += sc;
            n += 1;
        }
    }
    if n > 0 { Some(sum / n as f64) } else { None }
}

fn pass_rate_color(rate: f64) -> Color {
    if rate >= 0.80 {
        DOT_OK
    } else if rate >= 0.60 {
        DOT_WARN
    } else {
        DOT_BAD
    }
}

fn canonical_match_key(raw: &str) -> String {
    normalize_eval_model_key(raw)
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

fn find_coding_eval_index(
    rec: &BenchmarkRecord,
    evals: &[CodingEvalSummary],
) -> Option<usize> {
    let mut candidates = vec![canonical_match_key(&rec.model_id)];
    if !rec.display_name.trim().is_empty() {
        candidates.push(canonical_match_key(&rec.display_name));
    }
    if let Some((_, tail)) = rec.model_id.split_once('/') {
        candidates.push(canonical_match_key(tail));
    }
    candidates.retain(|c| !c.is_empty());

    for (idx, ev) in evals.iter().enumerate() {
        let ev_keys = std::iter::once(canonical_match_key(&ev.model_id))
            .chain(std::iter::once(canonical_match_key(&ev.display_name)))
            .chain(ev.aliases.iter().map(|a| canonical_match_key(a)));
        for ek in ev_keys {
            if !ek.is_empty() && candidates.iter().any(|c| c == &ek) {
                return Some(idx);
            }
        }
    }
    None
}

fn bench_status_dot(status: &str) -> (Color, bool) {
    match status.trim().to_ascii_uppercase().as_str() {
        "PASSED" | "OK" | "SUCCESS" => (DOT_OK, true),
        "EVALS" => (DOT_OK, false),
        "PROFILE" => (SEMANTIC_TEAL, false),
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
        draw_glass_card_frame(&mut p, card_rect, 12.0, false);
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
