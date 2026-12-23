#![forbid(unsafe_code)]

use local_ai_core::{ModelSlotInfo, SlotResidencyStatus};
use rust_glass::prelude::*;
use rust_glass::context::Cursor;

use crate::client::{ClientCommand, LiveDataState};
use crate::theme::{
    BG_ACTIVE, BG_CODE, BG_ELEVATED, BG_SURFACE, BORDER, BORDER_STRONG, BORDER_SUBTLE, DOT_BAD,
    DOT_IDLE, DOT_LIVE, DOT_OK, DOT_WARN, TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY,
    backend_short_label, draw_rfc_pill, draw_rfc_pill_at, format_gb, format_tps,
    slot_status_label, truncate_chars,
};

#[derive(Debug, Clone, Default)]
pub struct SlotsTabState {
    pub prompt_text: String,
    pub selected_model_idx: usize,
    pub clear_peek_requested: bool,
}

pub fn show_slots_tab(
    ui: &mut Ui,
    state: &mut SlotsTabState,
    live: &LiveDataState,
    pending_cmds: &mut Vec<ClientCommand>,
) {
    let snap = live.snapshot.as_ref();
    let slots: &[ModelSlotInfo] = snap.map(|s| s.slots.as_slice()).unwrap_or(&[]);

    // Summary KPI strip: monochrome bordered pills with subtle 6px semantic dots
    ui.horizontal(|ui| {
        let hot_count = slots
            .iter()
            .filter(|s| s.status == SlotResidencyStatus::Hot)
            .count();
        let warm_count = slots
            .iter()
            .filter(|s| s.status == SlotResidencyStatus::Warm)
            .count();
        let active_tps = snap.map(|s| s.inference.decode_tps).unwrap_or(0.0);
        let avail_gb = snap.map(|s| s.headroom.available_gpu_pool_gb).unwrap_or(0.0);
        let total_gb = snap.map(|s| s.headroom.total_gpu_pool_gb).unwrap_or(0.0);

        draw_rfc_kpi_pill(
            ui,
            "HOT SLOTS",
            &hot_count.to_string(),
            Some(if hot_count > 0 { DOT_OK } else { DOT_IDLE }),
            hot_count > 0,
        );
        draw_rfc_kpi_pill(
            ui,
            "WARM SLOTS",
            &warm_count.to_string(),
            Some(if warm_count > 0 { DOT_WARN } else { DOT_IDLE }),
            warm_count > 0,
        );
        draw_rfc_kpi_pill(
            ui,
            "LIVE DECODE",
            &format_tps(active_tps),
            Some(if active_tps > 0.0 { DOT_LIVE } else { DOT_IDLE }),
            active_tps > 0.0,
        );
        draw_rfc_kpi_pill(
            ui,
            "GPU POOL FREE",
            &if total_gb > 0.0 {
                format!("{avail_gb:.1} / {total_gb:.0} GiB")
            } else {
                "—".to_string()
            },
            Some(DOT_IDLE),
            false,
        );
    });

    ui.space(6.0);

    // Unified Residency Slots Table Card
    rfc_card(ui, |ui| {
        ui.horizontal(|ui| {
            ui.styled_text(
                "Unified Residency Slots",
                TextStyle::new(13.5).weight(Weight::Semibold),
                TEXT_PRIMARY,
            );
            ui.space(6.0);
            let count_label = format!(
                "{} slot{}",
                slots.len(),
                if slots.len() == 1 { "" } else { "s" }
            );
            draw_rfc_pill(ui, &count_label, None, false);
        });
        ui.styled_text(
            "Real residency reported by daemon backends — zero synthetic or guessed slots.",
            TextStyle::new(11.5),
            TEXT_MUTED,
        );
        ui.space(6.0);

        let total_w = ui.available_width();
        let col_model = total_w * 0.29;
        let col_backend = total_w * 0.12;
        let col_status = total_w * 0.11;
        let col_vram = total_w * 0.14;
        let col_ctx = total_w * 0.10;
        let col_tps = total_w * 0.12;
        let col_action = (total_w - col_model - col_backend - col_status - col_vram - col_ctx - col_tps).max(84.0);

        let header_st = TextStyle::new(10.5).weight(Weight::Semibold);
        let hr = ui.allocate(vec2(total_w, 24.0));
        {
            let headers = [
                ("MODEL", 0.0),
                ("BACKEND", col_model),
                ("STATUS", col_model + col_backend),
                ("VRAM / SIZE", col_model + col_backend + col_status),
                ("CONTEXT", col_model + col_backend + col_status + col_vram),
                ("DECODE", col_model + col_backend + col_status + col_vram + col_ctx),
                ("ACTION", col_model + col_backend + col_status + col_vram + col_ctx + col_tps),
            ];
            let lays: Vec<_> = headers
                .iter()
                .map(|(t, _)| ui.layout_text(t, &header_st))
                .collect();
            let mut p = ui.painter();
            for ((_, off), lay) in headers.iter().zip(lays.iter()) {
                p.text(
                    vec2(hr.min.x + *off, hr.center().y - lay.size.y * 0.5),
                    lay,
                    TEXT_MUTED,
                );
            }
        }
        draw_rfc_divider(ui);

        if slots.is_empty() {
            ui.space(10.0);
            let msg = if live.connected {
                "No models are currently loaded. Load a model from the Models tab."
            } else {
                live.last_error
                    .as_deref()
                    .unwrap_or("Waiting for daemon connection…")
            };
            ui.styled_text(msg, TextStyle::new(12.5), TEXT_SECONDARY);
            ui.space(6.0);
        } else {
            let old_spacing = ui.spacing;
            ui.spacing = 0.0;
            for (idx, slot) in slots.iter().enumerate() {
                let row_h = 46.0;
                let row_rect = ui.allocate(vec2(total_w, row_h));
                let row_id = ui.make_id(("slot_row", idx, slot.id.as_str()));
                let resp = ui.interact(row_id, row_rect, Sense::Hover);
                let hov = ui.ctx.animate_bool(row_id.with("hov"), resp.hovered, Tuning::SNAP);

                let name_st = TextStyle::new(13.0).weight(Weight::Semibold);
                let sub_st = TextStyle::new(10.5).mono();
                let mono_st = TextStyle::new(12.0).weight(Weight::Medium).mono();
                let badge_st = TextStyle::new(10.5).weight(Weight::Medium).mono();

                let display = if slot.display_name.is_empty() {
                    truncate_chars(&slot.id, 30)
                } else {
                    truncate_chars(&slot.display_name, 30)
                };
                let sub_id = truncate_chars(&slot.id, 34);
                let b_label = backend_short_label(slot.backend);
                let s_label = slot_status_label(slot.status);
                let vram_text = if slot.vram_gb > 0.0 && slot.size_gb > 0.0 {
                    format!("{} / {}", format_gb(slot.vram_gb), format_gb(slot.size_gb))
                } else if slot.vram_gb > 0.0 {
                    format_gb(slot.vram_gb)
                } else {
                    format_gb(slot.size_gb)
                };
                let ctx_text = slot
                    .context_length
                    .map(|c| {
                        if c >= 1024 {
                            format!("{}K", c / 1024)
                        } else {
                            c.to_string()
                        }
                    })
                    .unwrap_or_else(|| "—".to_string());
                let tps_text = format_tps(slot.decode_tps);

                let name_lay = ui.layout_text(&display, &name_st);
                let sub_lay = ui.layout_text(&sub_id, &sub_st);
                let b_lay = ui.layout_text(b_label, &badge_st);
                let s_lay = ui.layout_text(s_label, &badge_st);
                let vram_lay = ui.layout_text(&vram_text, &mono_st);
                let ctx_lay = ui.layout_text(&ctx_text, &mono_st);
                let tps_lay = ui.layout_text(&tps_text, &mono_st);

                let (s_dot, s_strong) = match slot.status {
                    SlotResidencyStatus::Hot => (DOT_OK, true),
                    SlotResidencyStatus::Warm => (DOT_WARN, false),
                    SlotResidencyStatus::Idle => (DOT_IDLE, false),
                };

                {
                    let mut p = ui.painter();
                    if hov > 0.01 {
                        p.fill(
                            row_rect.expand2(vec2(6.0, -1.0)),
                            6.0,
                            Color::white(0.035 * hov),
                        );
                    }
                    let cy = row_rect.center().y;
                    let x0 = row_rect.min.x;
                    p.text(vec2(x0, row_rect.min.y + 7.0), &name_lay, TEXT_PRIMARY);
                    p.text(vec2(x0, row_rect.min.y + 25.0), &sub_lay, TEXT_MUTED);

                    let b_rect = Rect::from_min_size(
                        vec2(x0 + col_model, cy - 11.0),
                        vec2((b_lay.size.x + 16.0).min(col_backend - 8.0), 22.0),
                    );
                    draw_rfc_pill_at(&mut p, b_rect, &b_lay, None, false);

                    let s_rect = Rect::from_min_size(
                        vec2(x0 + col_model + col_backend, cy - 11.0),
                        vec2((s_lay.size.x + 28.0).min(col_status - 8.0), 22.0),
                    );
                    draw_rfc_pill_at(&mut p, s_rect, &s_lay, Some(s_dot), s_strong);

                    p.text(
                        vec2(x0 + col_model + col_backend + col_status, cy - vram_lay.size.y * 0.5),
                        &vram_lay,
                        TEXT_SECONDARY,
                    );
                    p.text(
                        vec2(
                            x0 + col_model + col_backend + col_status + col_vram,
                            cy - ctx_lay.size.y * 0.5,
                        ),
                        &ctx_lay,
                        TEXT_SECONDARY,
                    );
                    p.text(
                        vec2(
                            x0 + col_model + col_backend + col_status + col_vram + col_ctx,
                            cy - tps_lay.size.y * 0.5,
                        ),
                        &tps_lay,
                        if slot.decode_tps > 0.0 {
                            TEXT_PRIMARY
                        } else {
                            TEXT_MUTED
                        },
                    );
                }

                // Refined monochrome bordered Load / Unload action button
                let act_w = col_action.min(84.0);
                let act_rect = Rect::from_min_size(
                    vec2(
                        row_rect.min.x
                            + col_model
                            + col_backend
                            + col_status
                            + col_vram
                            + col_ctx
                            + col_tps,
                        row_rect.center().y - 13.0,
                    ),
                    vec2(act_w, 26.0),
                );
                let is_loaded = slot.status != SlotResidencyStatus::Idle;
                ui.in_rect(("slot_act", idx), act_rect, |ui| {
                    let clicked = if is_loaded {
                        rfc_action_button(ui, "Unload", Some(DOT_BAD), act_w, true, false)
                    } else {
                        rfc_action_button(ui, "Load", Some(DOT_OK), act_w, true, true)
                    };
                    if clicked {
                        if is_loaded {
                            pending_cmds.push(ClientCommand::UnloadModel {
                                model: slot.id.clone(),
                                backend: Some(slot.backend),
                            });
                        } else {
                            pending_cmds.push(ClientCommand::LoadModel {
                                model: slot.id.clone(),
                                backend: Some(slot.backend),
                            });
                        }
                    }
                });

                if idx + 1 < slots.len() {
                    draw_rfc_divider(ui);
                }
            }
            ui.spacing = old_spacing;
        }
    });

    ui.space(6.0);

    // Bottom 2-column split: Token Peek + Quick Test Prompt
    let wide = ui.available_width() >= 860.0;
    if wide {
        ui.grid(2, 14.0, |ui, col| {
            if col == 0 {
                draw_token_peek_card(ui, state, live);
            } else {
                draw_quick_prompt_card(ui, state, live, pending_cmds);
            }
        });
    } else {
        draw_token_peek_card(ui, state, live);
        ui.space(8.0);
        draw_quick_prompt_card(ui, state, live, pending_cmds);
    }
}

fn draw_token_peek_card(ui: &mut Ui, state: &mut SlotsTabState, live: &LiveDataState) {
    rfc_card(ui, |ui| {
        ui.horizontal(|ui| {
            ui.styled_text(
                "Live Token Peek",
                TextStyle::new(13.5).weight(Weight::Semibold),
                TEXT_PRIMARY,
            );
            ui.space(6.0);
            if !live.peek_model.is_empty() {
                draw_rfc_pill(ui, &truncate_chars(&live.peek_model, 22), None, false);
            }
            if live.peek_tps > 0.0 {
                draw_rfc_pill(ui, &format_tps(live.peek_tps), Some(DOT_LIVE), true);
            }
        });
        ui.horizontal(|ui| {
            ui.styled_text(
                "Rolling tail of the latest streamed tokens (not persisted or logged).",
                TextStyle::new(11.5),
                TEXT_MUTED,
            );
            if !live.peek_buffer.is_empty() {
                ui.space(6.0);
                if rfc_action_button(ui, "Clear", None, 54.0, true, false) {
                    state.clear_peek_requested = true;
                }
            }
        });

        ui.space(4.0);
        let w = ui.available_width();
        let box_h = 196.0;
        let box_rect = ui.allocate(vec2(w, box_h));
        {
            let mut p = ui.painter();
            p.fill(box_rect, 8.0, BG_CODE);
            p.stroke(box_rect, 8.0, 1.0, BORDER);
        }

        let inner = box_rect.shrink2(vec2(14.0, 12.0));
        ui.in_rect("peek_text", inner, |ui| {
            if live.peek_buffer.is_empty() {
                ui.styled_text(
                    "No active token stream. Send a quick prompt or trigger inference against the daemon.",
                    TextStyle::new(12.0).mono().wrap(inner.width().max(120.0)),
                    TEXT_MUTED,
                );
            } else {
                let tail = tail_chars(&live.peek_buffer, 650);
                let st = TextStyle::new(12.0).mono().wrap(inner.width().max(120.0));
                ui.styled_text(tail, st, TEXT_PRIMARY);
            }
        });
    });
}

fn draw_quick_prompt_card(
    ui: &mut Ui,
    state: &mut SlotsTabState,
    live: &LiveDataState,
    pending_cmds: &mut Vec<ClientCommand>,
) {
    rfc_card(ui, |ui| {
        ui.horizontal(|ui| {
            ui.styled_text(
                "Quick Test Prompt",
                TextStyle::new(13.5).weight(Weight::Semibold),
                TEXT_PRIMARY,
            );
            if live.quick_prompt_running {
                ui.space(6.0);
                ui.spinner();
                ui.styled_text("Streaming…", TextStyle::new(11.5), TEXT_MUTED);
            }
        });

        let mut model_choices: Vec<String> = Vec::new();
        if let Some(snap) = live.snapshot.as_ref() {
            for s in &snap.slots {
                if !model_choices.contains(&s.id) {
                    model_choices.push(s.id.clone());
                }
            }
            for m in &snap.models {
                if !model_choices.contains(&m.id) {
                    model_choices.push(m.id.clone());
                }
            }
        }
        if model_choices.is_empty() {
            model_choices.push("qwen4".to_string());
        }
        if state.selected_model_idx >= model_choices.len() {
            state.selected_model_idx = 0;
        }
        let refs: Vec<&str> = model_choices.iter().map(String::as_str).collect();

        ui.horizontal(|ui| {
            ui.styled_text("Model", TextStyle::new(11.5).weight(Weight::Medium), TEXT_MUTED);
            ComboBox::new(&mut state.selected_model_idx, &refs)
                .width((ui.available_width() - 126.0).clamp(150.0, 280.0))
                .show(ui);
            let can_send = !live.quick_prompt_running && !state.prompt_text.trim().is_empty();
            if rfc_action_button(
                ui,
                "Send",
                Some(if can_send { DOT_LIVE } else { DOT_IDLE }),
                72.0,
                can_send,
                can_send,
            ) {
                let chosen = model_choices[state.selected_model_idx].clone();
                let prompt = state.prompt_text.trim().to_string();
                pending_cmds.push(ClientCommand::SendQuickPrompt {
                    model: chosen,
                    prompt,
                });
            }
        });

        let field_w = ui.available_width();
        ui.add(
            TextEdit::new(&mut state.prompt_text)
                .hint("Enter a short test prompt to verify latency and tok/s…")
                .rows(3)
                .width(field_w),
        );

        let out_h = 86.0;
        let out_rect = ui.allocate(vec2(ui.available_width(), out_h));
        {
            let mut p = ui.painter();
            p.fill(out_rect, 8.0, BG_CODE);
            p.stroke(out_rect, 8.0, 1.0, BORDER);
        }
        let inner = out_rect.shrink2(vec2(12.0, 10.0));
        ui.in_rect("quick_out", inner, |ui| {
            if live.quick_prompt_output.is_empty() {
                ui.styled_text(
                    "Response preview will appear here while streaming.",
                    TextStyle::new(11.5).mono().wrap(inner.width().max(120.0)),
                    TEXT_MUTED,
                );
            } else {
                let tail = tail_chars(&live.quick_prompt_output, 320);
                let st = TextStyle::new(11.5).mono().wrap(inner.width().max(120.0));
                ui.styled_text(tail, st, TEXT_PRIMARY);
            }
        });
    });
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

fn draw_rfc_kpi_pill(
    ui: &mut Ui,
    label: &str,
    value: &str,
    dot: Option<Color>,
    strong: bool,
) {
    let label_st = TextStyle::new(9.5).weight(Weight::Medium);
    let val_st = TextStyle::new(12.0).weight(Weight::Semibold).mono();
    let l_lay = ui.layout_text(label, &label_st);
    let v_lay = ui.layout_text(value, &val_st);
    let dot_pad = if dot.is_some() { 11.0 } else { 0.0 };
    let content_w = l_lay.size.x.max(v_lay.size.x + dot_pad);
    let w = (content_w + 22.0).max(76.0);
    let r = ui.allocate(vec2(w, 36.0));
    let mut p = ui.painter();
    p.fill(r, 8.0, BG_SURFACE);
    p.stroke(r, 8.0, 1.0, if strong { BORDER_STRONG } else { BORDER });
    let lx = r.min.x + 11.0;
    p.text(vec2(lx, r.min.y + 4.5), &l_lay, TEXT_MUTED);
    let mut vx = lx;
    if let Some(dc) = dot {
        let dot_cy = r.min.y + 24.0;
        p.fill(
            Rect::from_center_size(vec2(vx + 3.0, dot_cy), Vec2::splat(6.0)),
            Corner::Capsule,
            dc,
        );
        vx += 11.0;
    }
    p.text(
        vec2(vx, r.min.y + 17.5),
        &v_lay,
        if strong { TEXT_PRIMARY } else { TEXT_SECONDARY },
    );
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
    let resp = ui.allocate_response(vec2(width, 26.0), sense);
    if enabled && resp.hovered {
        ui.ctx.cursor = Cursor::Pointer;
    }
    let hov = if enabled {
        ui.ctx.animate_bool(resp.id.with("hov"), resp.hovered, Tuning::SNAP)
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

fn tail_chars(s: &str, max_chars: usize) -> &str {
    let count = s.chars().count();
    if count <= max_chars {
        return s;
    }
    let skip = count - max_chars;
    s.char_indices().nth(skip).map(|(i, _)| &s[i..]).unwrap_or(s)
}
