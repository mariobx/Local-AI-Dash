#![forbid(unsafe_code)]

use std::cmp::Ordering;

use local_ai_core::{
    AppConfig, BackendKind, DashboardSnapshot, MemoryFitStatus, ModelType, RemoteNodeStatus,
    UnifiedModelInfo, WakeLockMode, evaluate_model_fit,
};
use rust_glass::prelude::*;
use rust_glass::context::Cursor;

use crate::client::{ClientCommand, NodeTarget};
use crate::theme::{
    AccentPreset, BG_ACTIVE, BG_ELEVATED, BG_SURFACE, BORDER, BORDER_STRONG, BORDER_SUBTLE,
    DOT_BAD, DOT_IDLE, DOT_LIVE, DOT_OK, DOT_WARN, SEMANTIC_TEAL, TEXT_MUTED, TEXT_PRIMARY,
    TEXT_SECONDARY, backend_short_label, draw_rfc_pill, draw_rfc_pill_at, format_gb,
    truncate_chars,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ModelSortCol {
    #[default]
    Name,
    Backend,
    Size,
    Fit,
    Status,
}

#[derive(Debug, Clone)]
pub struct UiAppearanceState {
    pub accent_preset: AccentPreset,
    pub glass_tint: f32,
    pub reduce_transparency: bool,
    pub reduce_motion: bool,
}

impl Default for UiAppearanceState {
    fn default() -> Self {
        Self {
            accent_preset: AccentPreset::default(),
            glass_tint: 0.35,
            reduce_transparency: false,
            reduce_motion: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ModelsSettingsState {
    pub search_query: String,
    pub backend_filter: usize,
    pub sort_col: ModelSortCol,
    pub sort_asc: bool,
    pub wake_lock_idx: usize,
    pub new_node_name: String,
    pub new_node_url: String,
    pub new_node_ephemeral: bool,
    pub node_action: Option<NodeEditAction>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NodeEditAction {
    Add {
        name: String,
        url: String,
        ephemeral: bool,
    },
    Remove(String),
}

impl Default for ModelsSettingsState {
    fn default() -> Self {
        Self {
            search_query: String::new(),
            backend_filter: 0,
            sort_col: ModelSortCol::Name,
            sort_asc: true,
            wake_lock_idx: 0,
            new_node_name: String::new(),
            new_node_url: String::new(),
            new_node_ephemeral: false,
            node_action: None,
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn show_models_settings_tab(
    ui: &mut Ui,
    state: &mut ModelsSettingsState,
    appearance: &mut UiAppearanceState,
    config: &AppConfig,
    nodes: &[NodeTarget],
    snapshot: Option<&DashboardSnapshot>,
    pending_cmds: &mut Vec<ClientCommand>,
) {
    // 1. Model Catalog Card
    rfc_card(ui, |ui| {
        ui.horizontal(|ui| {
            ui.styled_text(
                "Model Catalog & Fit Check",
                TextStyle::new(13.5).weight(Weight::Semibold),
                TEXT_PRIMARY,
            );
            if let Some(snap) = snapshot {
                ui.space(6.0);
                let pool_txt = format!(
                    "Pool {:.1} / {:.0} GiB Free",
                    snap.headroom.available_gpu_pool_gb, snap.headroom.total_gpu_pool_gb
                );
                draw_rfc_pill(ui, &pool_txt, Some(DOT_LIVE), false);
            }
        });

        let search_w = (ui.available_width() * 0.40).clamp(180.0, 340.0);
        ui.horizontal(|ui| {
            ui.add(
                TextEdit::new(&mut state.search_query)
                    .hint("Search alias, folder, or description…")
                    .search()
                    .width(search_w),
            );
            ui.space(8.0);
            let filters = ["All", "Unsloth", "Strata", "Ollama", "llama.cpp", "Remote"];
            ui.add(Segmented::new(&mut state.backend_filter, &filters).fit());
        });

        ui.space(6.0);

        let mut catalog_models: Vec<UnifiedModelInfo> = snapshot
            .map(|s| s.models.clone())
            .unwrap_or_default();
        if let Some(snap) = snapshot {
            for rn in &snap.remote_nodes {
                if rn.ephemeral
                    && rn.models.is_empty()
                    && !catalog_models.iter().any(|m| {
                        m.node
                            .as_deref()
                            .is_some_and(|n| n.eq_ignore_ascii_case(&rn.name))
                    })
                {
                    catalog_models.push(UnifiedModelInfo {
                        id: format!("{} / (no active model)", rn.name),
                        object: "model".to_string(),
                        created: snap.ts_epoch as i64,
                        owned_by: BackendKind::Remote,
                        backend: BackendKind::Remote,
                        backend_online: rn.online,
                        loaded: false,
                        available: false,
                        upstream_id: String::new(),
                        folder: None,
                        size_gb: 0.0,
                        aliases: Vec::new(),
                        description: format!("Ephemeral remote node ({}) · idle", rn.url),
                        model_type: ModelType::Chat,
                        node: Some(rn.name.clone()),
                        ephemeral: true,
                        online: Some(rn.online),
                    });
                }
            }
        }
        let models: &[UnifiedModelInfo] = catalog_models.as_slice();
        let query = state.search_query.trim().to_ascii_lowercase();
        let mut rows: Vec<(&UnifiedModelInfo, MemoryFitStatus)> = models
            .iter()
            .filter(|m| match state.backend_filter {
                1 => m.backend == BackendKind::Unsloth,
                2 => m.backend == BackendKind::Strata,
                3 => m.backend == BackendKind::Ollama,
                4 => m.backend == BackendKind::LlamaServer,
                5 => m.backend == BackendKind::Remote,
                _ => true,
            })
            .filter(|m| {
                if query.is_empty() {
                    return true;
                }
                m.id.to_ascii_lowercase().contains(&query)
                    || m.description.to_ascii_lowercase().contains(&query)
                    || m.aliases
                        .iter()
                        .any(|a| a.to_ascii_lowercase().contains(&query))
                    || m.folder
                        .as_deref()
                        .is_some_and(|f| f.to_ascii_lowercase().contains(&query))
                    || m.node
                        .as_deref()
                        .is_some_and(|n| n.to_ascii_lowercase().contains(&query))
            })
            .map(|m| {
                let status = if m.backend == BackendKind::Remote {
                    MemoryFitStatus::Unknown
                } else if let Some(snap) = snapshot {
                    evaluate_model_fit(m.size_gb, m.loaded, &snap.headroom).status
                } else if m.loaded {
                    MemoryFitStatus::Loaded
                } else {
                    MemoryFitStatus::Unknown
                };
                (m, status)
            })
            .collect();

        rows.sort_by(|(a, fa), (b, fb)| {
            let ord = match state.sort_col {
                ModelSortCol::Name => a.id.to_ascii_lowercase().cmp(&b.id.to_ascii_lowercase()),
                ModelSortCol::Backend => {
                    backend_short_label(a.backend).cmp(backend_short_label(b.backend))
                }
                ModelSortCol::Size => a
                    .size_gb
                    .partial_cmp(&b.size_gb)
                    .unwrap_or(Ordering::Equal),
                ModelSortCol::Fit => fit_rank(*fa).cmp(&fit_rank(*fb)),
                ModelSortCol::Status => b.loaded.cmp(&a.loaded).then(b.available.cmp(&a.available)),
            };
            if state.sort_asc { ord } else { ord.reverse() }
        });

        let total_w = ui.available_width();
        let col_name = total_w * 0.34;
        let col_backend = total_w * 0.13;
        let col_size = total_w * 0.11;
        let col_fit = total_w * 0.18;
        let col_status = total_w * 0.12;
        let col_action = (total_w - col_name - col_backend - col_size - col_fit - col_status).max(82.0);

        // Sortable header bar
        let hdr_rect = ui.allocate(vec2(total_w, 26.0));
        let cols = [
            ("MODEL / ALIASES", 0.0, col_name, ModelSortCol::Name),
            ("BACKEND", col_name, col_backend, ModelSortCol::Backend),
            ("SIZE", col_name + col_backend, col_size, ModelSortCol::Size),
            ("FIT CHECK", col_name + col_backend + col_size, col_fit, ModelSortCol::Fit),
            ("STATE", col_name + col_backend + col_size + col_fit, col_status, ModelSortCol::Status),
        ];
        for (label, off, w, col_kind) in cols {
            let r = Rect::from_min_size(vec2(hdr_rect.min.x + off, hdr_rect.min.y), vec2(w, 26.0));
            let active = state.sort_col == col_kind;
            let txt = if active {
                format!("{} {}", label, if state.sort_asc { "▲" } else { "▼" })
            } else {
                label.to_string()
            };
            let id = ui.make_id(("model_sort", label));
            let resp = ui.interact(id, r, Sense::Click);
            if resp.hovered {
                ui.ctx.cursor = Cursor::Pointer;
            }
            if resp.clicked() {
                if active {
                    state.sort_asc = !state.sort_asc;
                } else {
                    state.sort_col = col_kind;
                    state.sort_asc = true;
                }
            }
            let st = TextStyle::new(10.5).weight(Weight::Semibold);
            let lay = ui.layout_text(&txt, &st);
            let fg = if active {
                TEXT_PRIMARY
            } else if resp.hovered {
                TEXT_SECONDARY
            } else {
                TEXT_MUTED
            };
            ui.painter()
                .text(vec2(r.min.x, r.center().y - lay.size.y * 0.5), &lay, fg);
        }
        draw_rfc_divider(ui);

        if rows.is_empty() {
            ui.space(8.0);
            ui.styled_text(
                if models.is_empty() {
                    "No model catalog data available yet."
                } else {
                    "No models match the current search or backend filter."
                },
                TextStyle::new(12.5),
                TEXT_SECONDARY,
            );
            ui.space(4.0);
        } else {
            let old_spacing = ui.spacing;
            ui.spacing = 0.0;
            for (idx, (model, fit_status)) in rows.iter().enumerate() {
                let row_h = 48.0;
                let row_rect = ui.allocate(vec2(total_w, row_h));
                let row_id = ui.make_id(("cat_row", idx, model.id.as_str()));
                let resp = ui.interact(row_id, row_rect, Sense::Hover);
                let hov = ui.ctx.animate_bool(row_id.with("h"), resp.hovered, Tuning::SNAP);

                let name_st = TextStyle::new(13.0).weight(Weight::Semibold);
                let sub_st = TextStyle::new(10.5);
                let val_st = TextStyle::new(12.0).weight(Weight::Medium).mono();
                let badge_st = TextStyle::new(10.5).weight(Weight::Medium).mono();

                let is_remote = model.backend == BackendKind::Remote;
                let is_idle_ephemeral =
                    is_remote && model.ephemeral && !model.online.unwrap_or(model.backend_online);
                let name_txt = truncate_chars(&model.id, 34);
                let meta_txt = if !model.aliases.is_empty() {
                    truncate_chars(&format!("aliases: {}", model.aliases.join(", ")), 42)
                } else {
                    truncate_chars(&model.description, 42)
                };
                let b_txt = if is_remote {
                    model
                        .node
                        .as_deref()
                        .map(|n| truncate_chars(n, 11))
                        .unwrap_or_else(|| "Remote".to_string())
                } else {
                    backend_short_label(model.backend).to_string()
                };
                let size_txt = if model.size_gb > 0.0 {
                    format_gb(model.size_gb)
                } else {
                    "—".to_string()
                };
                let fit_txt = if is_remote {
                    if model.ephemeral {
                        "EPHEMERAL".to_string()
                    } else {
                        "REMOTE GPU".to_string()
                    }
                } else {
                    fit_status.to_string()
                };
                let state_txt = if is_remote {
                    if model.online.unwrap_or(model.backend_online) {
                        "ONLINE"
                    } else if model.ephemeral {
                        "IDLE"
                    } else {
                        "OFFLINE"
                    }
                } else if model.loaded {
                    "LOADED"
                } else if model.available {
                    "READY"
                } else if model.backend_online {
                    "MISSING"
                } else {
                    "OFFLINE"
                };

                let name_lay = ui.layout_text(&name_txt, &name_st);
                let meta_lay = ui.layout_text(&meta_txt, &sub_st);
                let b_lay = ui.layout_text(&b_txt, &badge_st);
                let size_lay = ui.layout_text(&size_txt, &val_st);
                let fit_lay = if fit_txt.is_empty() {
                    None
                } else {
                    Some(ui.layout_text(&fit_txt, &badge_st))
                };
                let state_lay = ui.layout_text(state_txt, &badge_st);

                let (f_dot, f_strong) = if is_idle_ephemeral {
                    (DOT_IDLE, false)
                } else if is_remote {
                    (SEMANTIC_TEAL, false)
                } else {
                    match fit_status {
                        MemoryFitStatus::Fits => (DOT_OK, false),
                        MemoryFitStatus::Tight => (DOT_WARN, false),
                        MemoryFitStatus::UnloadFirst => (DOT_BAD, false),
                        MemoryFitStatus::Loaded => (DOT_LIVE, true),
                        MemoryFitStatus::Unknown => (DOT_IDLE, false),
                    }
                };
                let (s_dot, s_strong) = if is_remote {
                    if model.online.unwrap_or(model.backend_online) {
                        (DOT_OK, true)
                    } else if model.ephemeral {
                        (DOT_IDLE, false)
                    } else {
                        (DOT_BAD, false)
                    }
                } else if model.loaded {
                    (DOT_LIVE, true)
                } else if model.available {
                    (DOT_OK, false)
                } else if !model.backend_online {
                    (DOT_BAD, false)
                } else {
                    (DOT_IDLE, false)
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
                    let x0 = row_rect.min.x;
                    let cy = row_rect.center().y;
                    p.text(
                        vec2(x0, row_rect.min.y + 8.0),
                        &name_lay,
                        if is_idle_ephemeral {
                            TEXT_SECONDARY
                        } else {
                            TEXT_PRIMARY
                        },
                    );
                    p.text(vec2(x0, row_rect.min.y + 26.0), &meta_lay, TEXT_MUTED);

                    let b_extra = if is_remote { 24.0 } else { 16.0 };
                    let b_rect = Rect::from_min_size(
                        vec2(x0 + col_name, cy - 11.0),
                        vec2((b_lay.size.x + b_extra).min(col_backend - 8.0), 22.0),
                    );
                    draw_rfc_pill_at(
                        &mut p,
                        b_rect,
                        &b_lay,
                        if is_idle_ephemeral {
                            Some(DOT_IDLE)
                        } else if is_remote {
                            Some(SEMANTIC_TEAL)
                        } else {
                            None
                        },
                        false,
                    );

                    p.text(
                        vec2(x0 + col_name + col_backend, cy - size_lay.size.y * 0.5),
                        &size_lay,
                        TEXT_SECONDARY,
                    );

                    if let Some(fl) = fit_lay.as_ref() {
                        let f_rect = Rect::from_min_size(
                            vec2(x0 + col_name + col_backend + col_size, cy - 11.0),
                            vec2((fl.size.x + 28.0).min(col_fit - 8.0), 22.0),
                        );
                        draw_rfc_pill_at(&mut p, f_rect, fl, Some(f_dot), f_strong);
                    }

                    let s_rect = Rect::from_min_size(
                        vec2(x0 + col_name + col_backend + col_size + col_fit, cy - 11.0),
                        vec2((state_lay.size.x + 28.0).min(col_status - 8.0), 22.0),
                    );
                    draw_rfc_pill_at(&mut p, s_rect, &state_lay, Some(s_dot), s_strong);
                }

                let act_w = col_action.min(82.0);
                let act_rect = Rect::from_min_size(
                    vec2(
                        row_rect.min.x
                            + col_name
                            + col_backend
                            + col_size
                            + col_fit
                            + col_status,
                        row_rect.center().y - 13.0,
                    ),
                    vec2(act_w, 26.0),
                );
                ui.in_rect(("cat_act", idx), act_rect, |ui| {
                    if is_idle_ephemeral {
                        rfc_action_button(ui, "Idle", Some(DOT_IDLE), act_w, false, false);
                    } else if is_remote {
                        rfc_action_button(ui, "Remote", Some(SEMANTIC_TEAL), act_w, false, false);
                    } else if model.loaded {
                        if rfc_action_button(ui, "Unload", Some(DOT_BAD), act_w, true, false) {
                            pending_cmds.push(ClientCommand::UnloadModel {
                                model: model.id.clone(),
                                backend: Some(model.backend),
                            });
                        }
                    } else if model.available && model.backend_online {
                        if rfc_action_button(ui, "Load", Some(DOT_OK), act_w, true, true) {
                            pending_cmds.push(ClientCommand::LoadModel {
                                model: model.id.clone(),
                                backend: Some(model.backend),
                            });
                        }
                    } else {
                        rfc_action_button(ui, "Load", Some(DOT_IDLE), act_w, false, false);
                    }
                });

                if idx + 1 < rows.len() {
                    draw_rfc_divider(ui);
                }
            }
            ui.spacing = old_spacing;
        }
    });

    ui.space(6.0);

    // 2. Settings Deck (Appearance & Glass + Daemon/Backends/Nodes)
    let wide = ui.available_width() >= 960.0;
    if wide {
        ui.grid(2, 14.0, |ui, col| {
            if col == 0 {
                draw_appearance_section(ui, appearance);
            } else {
                draw_daemon_section(ui, state, config, nodes, snapshot);
            }
        });
    } else {
        draw_appearance_section(ui, appearance);
        ui.space(8.0);
        draw_daemon_section(ui, state, config, nodes, snapshot);
    }
}

fn draw_setting_control_row(
    ui: &mut Ui,
    id_salt: &str,
    icon: Icon,
    icon_fg: Color,
    title: &str,
    control_w: f32,
    trailing: impl FnOnce(&mut Ui),
) {
    let w = ui.available_width();
    let r = ui.allocate(vec2(w, 42.0));
    let st = TextStyle::new(13.0).weight(Weight::Medium);
    let l = ui.layout_text(title, &st);
    let x = r.min.x;
    {
        let mut p = ui.painter();
        let b = Rect::from_center_size(vec2(x + 14.0, r.center().y), Vec2::splat(26.0));
        p.fill(b, 6.0, BG_ELEVATED);
        p.stroke(b, 6.0, 1.0, BORDER);
        p.icon(b.center(), 15.0, icon, icon_fg);
        p.text(vec2(x + 38.0, r.center().y - l.size.y * 0.5), &l, TEXT_PRIMARY);
    }
    let left = x + 38.0 + l.size.x + 12.0;
    let max_ctrl = (r.max.x - left).max(60.0);
    let cw = control_w.min(max_ctrl);
    let tr = Rect::from_min_size(vec2(r.max.x - cw, r.min.y), vec2(cw, r.height()));
    ui.row_in_rect(id_salt, tr, trailing);
}

fn draw_appearance_section(ui: &mut Ui, appearance: &mut UiAppearanceState) {
    rfc_section(ui, "Appearance & Liquid Glass", |ui| {
        draw_setting_control_row(
            ui,
            "accent_preset_row",
            Icon::Palette,
            appearance.accent_preset.accent_color(),
            "Accent Preset",
            280.0,
            |ui| {
                let mut idx = appearance.accent_preset.index();
                if ui
                    .add(Segmented::new(&mut idx, &AccentPreset::LABELS).width(276.0))
                    .changed()
                {
                    appearance.accent_preset = AccentPreset::from_index(idx);
                }
            },
        );
        draw_rfc_divider(ui);

        draw_setting_control_row(
            ui,
            "glass_tint_row",
            Icon::Drop,
            TEXT_SECONDARY,
            "Glass Tint",
            204.0,
            |ui| {
                let pct = format!("{:>3.0}%", appearance.glass_tint * 100.0);
                let pct_lay = ui.layout_text(&pct, &TextStyle::new(11.5).weight(Weight::Medium).mono());
                let pct_r = ui.allocate(vec2(40.0, 20.0));
                ui.painter().text(
                    vec2(
                        pct_r.max.x - pct_lay.size.x,
                        pct_r.center().y - pct_lay.size.y * 0.5,
                    ),
                    &pct_lay,
                    TEXT_SECONDARY,
                );
                ui.add(Slider::new(&mut appearance.glass_tint, 0.0..=1.0).width(150.0));
            },
        );
        draw_rfc_divider(ui);

        draw_setting_control_row(
            ui,
            "reduce_transparency_row",
            Icon::Eye,
            TEXT_SECONDARY,
            "Reduce Transparency",
            56.0,
            |ui| {
                ui.add(Toggle::new(&mut appearance.reduce_transparency));
            },
        );
        draw_rfc_divider(ui);

        draw_setting_control_row(
            ui,
            "reduce_motion_row",
            Icon::Sliders,
            TEXT_SECONDARY,
            "Reduce Motion",
            56.0,
            |ui| {
                ui.add(Toggle::new(&mut appearance.reduce_motion));
            },
        );
    });
}

fn draw_daemon_section(
    ui: &mut Ui,
    state: &mut ModelsSettingsState,
    config: &AppConfig,
    nodes: &[NodeTarget],
    snapshot: Option<&DashboardSnapshot>,
) {
    rfc_section(ui, "Wake-Lock, Backends & Nodes", |ui| {
        let wl_active = snapshot.map(|s| s.wake_lock.active).unwrap_or(false);
        let wl_mode_str = snapshot
            .map(|s| s.wake_lock.mode)
            .or(config.wake_lock)
            .unwrap_or(WakeLockMode::OnInference);
        state.wake_lock_idx = match wl_mode_str {
            WakeLockMode::OnInference => 0,
            WakeLockMode::Always => 1,
            WakeLockMode::Off => 2,
        };
        let badge = if wl_active { "ACTIVE" } else { "RELEASED" };
        let wl_dot = if wl_active { DOT_OK } else { DOT_IDLE };
        draw_setting_control_row(
            ui,
            "daemon_wakelock_row",
            Icon::Flash,
            if wl_active { DOT_OK } else { TEXT_SECONDARY },
            "Wake-Lock",
            326.0,
            |ui| {
                draw_rfc_pill(ui, badge, Some(wl_dot), wl_active);
                ui.space(4.0);
                let wl_labels = ["On Infer", "Always", "Off"];
                let seg_w = (ui.available_width()).clamp(150.0, 224.0);
                ui.add_enabled(false, |ui| {
                    ui.add(Segmented::new(&mut state.wake_lock_idx, &wl_labels).width(seg_w));
                });
            },
        );
        draw_rfc_divider(ui);

        let backend_entries = [
            ("Unsloth Studio", "unsloth", config.backends.unsloth_url.as_str()),
            ("llama.cpp", "llama-server", config.backends.llama_server_url.as_str()),
            ("Strata Engine", "strata", config.backends.strata_url.as_str()),
            ("Ollama", "ollama", config.backends.ollama_url.as_str()),
        ];
        for (idx, (title, key, url)) in backend_entries.iter().enumerate() {
            let online = snapshot
                .and_then(|s| s.backends.get(*key))
                .map(|b| b.online)
                .unwrap_or(false);
            let url_short = truncate_chars(url, 32);
            let url_w = ui.layout_text(&url_short, &TextStyle::new(11.0).mono()).size.x + 28.0;
            draw_setting_control_row(
                ui,
                title,
                Icon::Layers,
                TEXT_SECONDARY,
                title,
                url_w.max(120.0),
                |ui| {
                    ui.styled_text(&url_short, TextStyle::new(11.0).mono(), TEXT_MUTED);
                    let dot_r = ui.allocate(vec2(10.0, 14.0));
                    ui.painter().fill(
                        Rect::from_center_size(dot_r.center(), Vec2::splat(6.0)),
                        Corner::Capsule,
                        if online { DOT_OK } else { DOT_BAD },
                    );
                },
            );
            if idx + 1 < backend_entries.len() {
                draw_rfc_divider(ui);
            }
        }
        draw_rfc_divider(ui);

        // Live Remote & Ephemeral Nodes section (config.toml + auto-merged local-orch nodes.json)
        let mut display_nodes: Vec<RemoteNodeStatus> = snapshot
            .map(|s| s.remote_nodes.clone())
            .unwrap_or_default();
        for rn in &config.remote_nodes {
            if !display_nodes
                .iter()
                .any(|d| d.name.eq_ignore_ascii_case(&rn.name))
            {
                display_nodes.push(RemoteNodeStatus {
                    name: rn.name.clone(),
                    url: rn.url.clone(),
                    ephemeral: rn.ephemeral,
                    dynamic: false,
                    online: false,
                    latency_ms: 0.0,
                    models: Vec::new(),
                    active_requests: 0,
                    decode_tps: 0.0,
                    error: None,
                });
            }
        }
        let _ = nodes;

        let online_count = display_nodes.iter().filter(|n| n.online).count();
        let node_count_label = if display_nodes.is_empty() {
            "0 nodes".to_string()
        } else {
            format!("{online_count}/{} online", display_nodes.len())
        };
        let hdr_w = ui.available_width();
        let hdr_r = ui.allocate(vec2(hdr_w, 34.0));
        {
            let st = TextStyle::new(13.0).weight(Weight::Medium);
            let l = ui.layout_text("Remote & Ephemeral Nodes", &st);
            let mut p = ui.painter();
            let b = Rect::from_center_size(
                vec2(hdr_r.min.x + 14.0, hdr_r.center().y),
                Vec2::splat(26.0),
            );
            p.fill(b, 6.0, BG_ELEVATED);
            p.stroke(b, 6.0, 1.0, BORDER);
            p.icon(b.center(), 15.0, Icon::Link, TEXT_SECONDARY);
            p.text(
                vec2(hdr_r.min.x + 38.0, hdr_r.center().y - l.size.y * 0.5),
                &l,
                TEXT_PRIMARY,
            );
        }
        let pill_w = 136.0;
        let pill_area =
            Rect::from_min_size(vec2(hdr_r.max.x - pill_w, hdr_r.min.y), vec2(pill_w, 34.0));
        ui.row_in_rect("nodes_count", pill_area, |ui| {
            let dot = if online_count > 0 { DOT_OK } else { DOT_IDLE };
            let txt_w = ui
                .layout_text(&node_count_label, &TextStyle::new(11.0).weight(Weight::Medium).mono())
                .size
                .x
                + 26.0;
            let rem = (ui.available_width() - txt_w).max(0.0);
            if rem > 0.0 {
                ui.space(rem);
            }
            draw_rfc_pill(ui, &node_count_label, Some(dot), online_count > 0);
        });

        if display_nodes.is_empty() {
            ui.styled_text(
                "No remote or ephemeral GPU nodes configured.",
                TextStyle::new(11.5),
                TEXT_MUTED,
            );
        } else {
            for (idx, rn) in display_nodes.iter().enumerate() {
                let row_r = ui.allocate(vec2(ui.available_width(), 44.0));
                let can_remove = !rn.dynamic
                    && config
                        .remote_nodes
                        .iter()
                        .any(|c| c.name.eq_ignore_ascii_case(&rn.name));
                let remove_reserve = if can_remove { 64.0 } else { 0.0 };

                let name_st = TextStyle::new(12.0).weight(Weight::Semibold);
                let tag_st = TextStyle::new(9.5).weight(Weight::Medium).mono();
                let status_st = TextStyle::new(10.0).weight(Weight::Medium).mono();
                let sub_st = TextStyle::new(10.5).mono();

                let name_lay = ui.layout_text(&truncate_chars(&rn.name, 18), &name_st);
                let (status_txt, status_dot, status_strong) = format_remote_node_status(rn);
                let status_lay = ui.layout_text(&status_txt, &status_st);
                let dyn_lay = rn.dynamic.then(|| ui.layout_text("auto", &tag_st));
                let has_key = config.remote_nodes.iter().any(|c| {
                    c.name.eq_ignore_ascii_case(&rn.name)
                        && c.api_key_env.as_deref().is_some_and(|s| !s.trim().is_empty())
                });
                let key_lay = has_key.then(|| ui.layout_text("auth", &tag_st));

                let url_short = truncate_chars(&rn.url, 30);
                let url_lay = ui.layout_text(&url_short, &sub_st);
                let models_summary = if rn.online && !rn.models.is_empty() {
                    if rn.models.len() == 1 {
                        format!("serving {}", truncate_chars(&rn.models[0], 28))
                    } else {
                        format!(
                            "serving {} (+{})",
                            truncate_chars(&rn.models[0], 20),
                            rn.models.len() - 1
                        )
                    }
                } else if !rn.online && rn.ephemeral {
                    "idle · offline is normal".to_string()
                } else if rn.online {
                    "connected · 0 models".to_string()
                } else {
                    "unreachable".to_string()
                };
                let models_lay = ui.layout_text(&models_summary, &sub_st);

                {
                    let mut p = ui.painter();
                    let line1_y = row_r.min.y + 12.0;
                    let line2_y = row_r.min.y + 31.0;

                    // Line 1: status dot + node name + optional auto/auth tags + right status pill
                    let dot_x = row_r.min.x + 8.0;
                    p.fill(
                        Rect::from_center_size(vec2(dot_x, line1_y), Vec2::splat(6.5)),
                        Corner::Capsule,
                        status_dot,
                    );
                    let mut lx = row_r.min.x + 19.0;
                    let name_fg = if rn.online {
                        TEXT_PRIMARY
                    } else {
                        TEXT_SECONDARY
                    };
                    p.text(vec2(lx, line1_y - name_lay.size.y * 0.5), &name_lay, name_fg);
                    lx += name_lay.size.x + 6.0;

                    if let Some(ref dl) = dyn_lay {
                        let r = Rect::from_min_size(
                            vec2(lx, line1_y - 8.5),
                            vec2(dl.size.x + 10.0, 17.0),
                        );
                        p.fill(r, 4.0, BG_ELEVATED);
                        p.stroke(r, 4.0, 1.0, BORDER_SUBTLE);
                        p.text_centered(r, dl, TEXT_MUTED, 1.0);
                        lx += r.width() + 5.0;
                    }
                    if let Some(ref kl) = key_lay {
                        let r = Rect::from_min_size(
                            vec2(lx, line1_y - 8.5),
                            vec2(kl.size.x + 10.0, 17.0),
                        );
                        p.fill(r, 4.0, BG_ELEVATED);
                        p.stroke(r, 4.0, 1.0, BORDER_SUBTLE);
                        p.text_centered(r, kl, SEMANTIC_TEAL, 1.0);
                    }

                    let st_w = (status_lay.size.x + 24.0).min(210.0);
                    let st_rect = Rect::from_min_size(
                        vec2(row_r.max.x - remove_reserve - st_w, line1_y - 10.0),
                        vec2(st_w, 20.0),
                    );
                    draw_rfc_pill_at(&mut p, st_rect, &status_lay, Some(status_dot), status_strong);

                    // Line 2: URL left + served model(s) right
                    p.text(
                        vec2(row_r.min.x + 19.0, line2_y - url_lay.size.y * 0.5),
                        &url_lay,
                        TEXT_MUTED,
                    );
                    let models_x = (row_r.max.x - models_lay.size.x)
                        .max(row_r.min.x + 19.0 + url_lay.size.x + 10.0);
                    if models_x + 20.0 < row_r.max.x {
                        p.text(
                            vec2(models_x, line2_y - models_lay.size.y * 0.5),
                            &models_lay,
                            if rn.online && !rn.models.is_empty() {
                                TEXT_SECONDARY
                            } else {
                                TEXT_MUTED
                            },
                        );
                    }
                }

                if can_remove {
                    let rm_rect = Rect::from_min_size(
                        vec2(row_r.max.x - 58.0, row_r.min.y + 2.0),
                        vec2(58.0, 20.0),
                    );
                    ui.in_rect(("rm_node", idx), rm_rect, |ui| {
                        let resp = ui.allocate_response(vec2(58.0, 20.0), Sense::Click);
                        if resp.hovered {
                            ui.ctx.cursor = Cursor::Pointer;
                        }
                        let st = TextStyle::new(10.0).weight(Weight::Medium);
                        let lay = ui.layout_text("Remove", &st);
                        let mut p = ui.painter();
                        p.fill(
                            resp.rect,
                            5.0,
                            if resp.hovered { BG_ACTIVE } else { BG_ELEVATED },
                        );
                        p.stroke(
                            resp.rect,
                            5.0,
                            1.0,
                            if resp.hovered { BORDER_STRONG } else { BORDER },
                        );
                        p.text_centered(
                            resp.rect,
                            &lay,
                            if resp.hovered { TEXT_PRIMARY } else { TEXT_SECONDARY },
                            1.0,
                        );
                        if resp.clicked() {
                            state.node_action = Some(NodeEditAction::Remove(rn.name.clone()));
                        }
                    });
                }

                if idx + 1 < display_nodes.len() {
                    draw_rfc_divider(ui);
                }
            }
        }

        ui.space(6.0);
        draw_rfc_divider(ui);
        ui.space(4.0);
        ui.styled_text(
            "Add Remote Node",
            TextStyle::new(11.0).weight(Weight::Semibold),
            TEXT_MUTED,
        );
        ui.horizontal(|ui| {
            let total_w = ui.available_width();
            let add_w = 54.0;
            let eph_w = 84.0;
            let gap = 6.0;
            let rem = (total_w - add_w - eph_w - gap * 3.0).max(160.0);
            let name_w = (rem * 0.34).clamp(68.0, 118.0);
            let url_w = (rem - name_w).max(96.0);
            ui.add(
                TextEdit::new(&mut state.new_node_name)
                    .hint("Name")
                    .width(name_w),
            );
            ui.add(
                TextEdit::new(&mut state.new_node_url)
                    .hint("http://host:8000/v1")
                    .width(url_w),
            );
            if rfc_action_button(
                ui,
                "Ephemeral",
                Some(if state.new_node_ephemeral {
                    SEMANTIC_TEAL
                } else {
                    DOT_IDLE
                }),
                eph_w,
                true,
                state.new_node_ephemeral,
            ) {
                state.new_node_ephemeral = !state.new_node_ephemeral;
            }
            let can_add = !state.new_node_name.trim().is_empty()
                && !state.new_node_url.trim().is_empty();
            if rfc_action_button(ui, "Add", Some(DOT_OK), add_w, can_add, can_add) {
                let name = state.new_node_name.trim().to_string();
                let url = state.new_node_url.trim().trim_end_matches('/').to_string();
                state.node_action = Some(NodeEditAction::Add {
                    name,
                    url,
                    ephemeral: state.new_node_ephemeral,
                });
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

fn rfc_section(ui: &mut Ui, title: &str, f: impl FnOnce(&mut Ui)) {
    rfc_card(ui, |ui| {
        ui.styled_text(
            title,
            TextStyle::new(13.5).weight(Weight::Semibold),
            TEXT_PRIMARY,
        );
        ui.space(2.0);
        f(ui);
    });
}

fn draw_rfc_divider(ui: &mut Ui) {
    let w = ui.available_width();
    let r = ui.allocate(vec2(w, 1.0));
    ui.painter().fill(r, 0.0, BORDER_SUBTLE);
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

fn format_remote_node_status(rn: &RemoteNodeStatus) -> (String, Color, bool) {
    if rn.online {
        let mut parts = vec!["ONLINE".to_string()];
        if rn.latency_ms > 0.0 {
            parts.push(format!("{:.0}ms", rn.latency_ms));
        }
        let n = rn.models.len();
        if n == 1 {
            parts.push("1 model".to_string());
        } else if n > 1 {
            parts.push(format!("{n} models"));
        }
        (parts.join(" · "), DOT_OK, true)
    } else if rn.ephemeral {
        ("OFFLINE (ephemeral)".to_string(), DOT_IDLE, false)
    } else {
        ("OFFLINE".to_string(), DOT_BAD, false)
    }
}

fn fit_rank(status: MemoryFitStatus) -> u8 {
    match status {
        MemoryFitStatus::Loaded => 0,
        MemoryFitStatus::Fits => 1,
        MemoryFitStatus::Tight => 2,
        MemoryFitStatus::UnloadFirst => 3,
        MemoryFitStatus::Unknown => 4,
    }
}
