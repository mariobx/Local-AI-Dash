use std::collections::HashSet;
use std::fmt;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

const MIN_WEIGHT_BYTES: u64 = 50 * 1024 * 1024;
const BYTES_PER_GIB: f64 = 1024.0 * 1024.0 * 1024.0;
const PROVIDER_PREFIXES: &[&str] = &["local/", "unsloth/", "llama-server/", "strata/", "ollama/"];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum BackendKind {
    Unsloth,
    LlamaServer,
    Strata,
    Ollama,
}

impl fmt::Display for BackendKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            Self::Unsloth => "unsloth",
            Self::LlamaServer => "llama-server",
            Self::Strata => "strata",
            Self::Ollama => "ollama",
        };
        f.write_str(s)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum ModelType {
    #[default]
    Chat,
    Image,
    Embedding,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelRegistryEntry {
    pub alias: String,
    pub folder: String,
    pub backend: BackendKind,
    #[serde(default)]
    pub extra_aliases: Vec<String>,
    #[serde(default)]
    pub description: String,
    #[serde(default, rename = "type")]
    pub model_type: ModelType,
}

impl ModelRegistryEntry {
    fn new(
        alias: &str,
        folder: &str,
        backend: BackendKind,
        extra_aliases: &[&str],
        description: &str,
        model_type: ModelType,
    ) -> Self {
        Self {
            alias: alias.to_string(),
            folder: folder.to_string(),
            backend,
            extra_aliases: extra_aliases.iter().map(|s| (*s).to_string()).collect(),
            description: description.to_string(),
            model_type,
        }
    }
}

pub fn default_registry() -> Vec<ModelRegistryEntry> {
    vec![
        ModelRegistryEntry::new(
            "qwen4",
            "Qwen4-35B-A3B",
            BackendKind::Unsloth,
            &["qwen4-35b", "qwen4-gguf"],
            "Qwen4 35B-A3B MoE (Unsloth UD-Q4_K_XL, vision+MTP)",
            ModelType::Chat,
        ),
        ModelRegistryEntry::new(
            "nemochonk",
            "NemoChonk-Nano-95B-A7B-Preview",
            BackendKind::Unsloth,
            &["mistral", "nemo", "nemochonk-95b"],
            "Mistral 5 Nano 95B-A7B MoE (UD-Q8_K_XL, 1M ctx, vision+MTP)",
            ModelType::Chat,
        ),
        ModelRegistryEntry::new(
            "muse",
            "Muse-Glimmer-1.5-30B",
            BackendKind::Unsloth,
            &["muse-glimmer", "glimmer"],
            "Meta Muse Glimmer 1.5 30B dense (UD-Q4_K_XL, vision+DFlash)",
            ModelType::Chat,
        ),
        ModelRegistryEntry::new(
            "inkling",
            "Inkling-2-Mini",
            BackendKind::Unsloth,
            &["inkling-2", "inkling-mini"],
            "Inkling 2 Mini (UD-Q4_K_XL, vision+DSpark)",
            ModelType::Chat,
        ),
        ModelRegistryEntry::new(
            "cascade",
            "Nemotron-Labs-Cascade-3-30B-A3B",
            BackendKind::Unsloth,
            &["nemotron", "cascade-3"],
            "NVIDIA Nemotron Cascade 3 30B-A3B (Q8_0, SWE+cyber)",
            ModelType::Chat,
        ),
        ModelRegistryEntry::new(
            "loyal",
            "loyal-6gb",
            BackendKind::Unsloth,
            &["loyal-6gb"],
            "Loyal AI 26.9B ternary (262K ctx)",
            ModelType::Chat,
        ),
        ModelRegistryEntry::new(
            "pups",
            "Pack-of-Pups",
            BackendKind::Unsloth,
            &["pack-of-pups"],
            "Loyal AI 35B ternary MoE",
            ModelType::Chat,
        ),
        ModelRegistryEntry::new(
            "swarm",
            "SmolSwarm-9B",
            BackendKind::Unsloth,
            &["smolswarm"],
            "HuggingFaceSwarms 9B (Q8_0)",
            ModelType::Chat,
        ),
        ModelRegistryEntry::new(
            "ornith",
            "Ornith-1.5-35B-A3B",
            BackendKind::Unsloth,
            &["ornith-1.5"],
            "Ornith 1.5 35B-A3B MoE (Q4_K_M, vision)",
            ModelType::Chat,
        ),
        ModelRegistryEntry::new(
            "flint",
            "flint-v1.1",
            BackendKind::Unsloth,
            &["flint-1.1"],
            "RecursiveSI Flint v1.1 MoE (UD-Q4_K_XL)",
            ModelType::Chat,
        ),
        ModelRegistryEntry::new(
            "sabi",
            "sabi-noema-1.5",
            BackendKind::Unsloth,
            &["sabi-noema"],
            "Sabi Noema 1.5 (Q8_0, vision)",
            ModelType::Chat,
        ),
        ModelRegistryEntry::new(
            "edama",
            "edama-petit-0.1-31b-a3b",
            BackendKind::Unsloth,
            &["edama-petit"],
            "Third Intelligence Edama Petit 31B-A3B (Q8_0)",
            ModelType::Chat,
        ),
        ModelRegistryEntry::new(
            "relic",
            "Relic-Y2K-20B-Chat",
            BackendKind::Unsloth,
            &["relic-y2k"],
            "GeneralReasoning Relic Y2K 20B (Q8_0, pre-2000 cutoff)",
            ModelType::Chat,
        ),
        ModelRegistryEntry::new(
            "qwen-image",
            "Qwen-Image-2.1-Turbo",
            BackendKind::Unsloth,
            &["image", "qwen-img"],
            "Qwen-Image 2.1 Turbo 8-step image generation",
            ModelType::Image,
        ),
        ModelRegistryEntry::new(
            "qwen4-strata",
            "Strata-Qwen4-35B-A3B",
            BackendKind::Strata,
            &["strata-qwen4"],
            "Qwen4 35B-A3B Ultra (.strata pack)",
            ModelType::Chat,
        ),
        ModelRegistryEntry::new(
            "ling",
            "Strata-Ling-3.2-Air",
            BackendKind::Strata,
            &["ling-3.2", "ling-3.2-air", "strata-ling"],
            "Ling 3.2 Air 124B-A5.5B (.strata pack, MTP+vision)",
            ModelType::Chat,
        ),
        ModelRegistryEntry::new(
            "hy4",
            "Strata-Hy4-Flash-SQ96",
            BackendKind::Strata,
            &["hy4-flash", "strata-hy4"],
            "Tencent Hy4-Flash 220B-A12B SQ-96 (.strata pack, 1M ctx)",
            ModelType::Chat,
        ),
    ]
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct BackendProbeState {
    pub online: bool,
    pub models: Vec<String>,
    pub loaded_models: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct BackendProbes {
    pub unsloth: BackendProbeState,
    pub llama_server: BackendProbeState,
    pub strata: BackendProbeState,
    pub ollama: BackendProbeState,
}

impl BackendProbes {
    pub fn get(&self, kind: BackendKind) -> &BackendProbeState {
        match kind {
            BackendKind::Unsloth => &self.unsloth,
            BackendKind::LlamaServer => &self.llama_server,
            BackendKind::Strata => &self.strata,
            BackendKind::Ollama => &self.ollama,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RouteDecision {
    Matched {
        backend: BackendKind,
        target_model: String,
        registry_alias: Option<String>,
        backend_online: bool,
    },
    NotFound {
        requested: String,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UnifiedModelInfo {
    pub id: String,
    pub object: String,
    pub created: i64,
    pub owned_by: BackendKind,
    pub backend: BackendKind,
    pub backend_online: bool,
    pub loaded: bool,
    pub available: bool,
    pub upstream_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub folder: Option<String>,
    pub size_gb: f64,
    pub aliases: Vec<String>,
    pub description: String,
    #[serde(rename = "type")]
    pub model_type: ModelType,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FolderReadiness {
    pub ready: bool,
    pub size_bytes: u64,
    pub size_gb: f64,
    pub has_incomplete: bool,
}

fn is_strata_part_name(name_lower: &str) -> bool {
    if let Some((_, suffix)) = name_lower.rsplit_once(".strata.part-") {
        suffix.len() == 2 && suffix.bytes().all(|b| b.is_ascii_lowercase())
    } else {
        false
    }
}

fn has_nonempty_incomplete_download(dir: &Path) -> bool {
    let Ok(entries) = fs::read_dir(dir) else {
        return false;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        if meta.is_dir() {
            if has_nonempty_incomplete_download(&path) {
                return true;
            }
        } else if meta.is_file() {
            let name_l = entry.file_name().to_string_lossy().to_ascii_lowercase();
            if name_l.ends_with(".incomplete") && meta.len() > 0 {
                return true;
            }
        }
    }
    false
}

fn scan_weights_recursive(
    dir: &Path,
    min_weight_bytes: u64,
    total_bytes: &mut u64,
    has_weight: &mut bool,
) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        if name == ".cache" {
            continue;
        }
        let path = entry.path();
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        if meta.is_dir() {
            scan_weights_recursive(&path, min_weight_bytes, total_bytes, has_weight);
            continue;
        }
        if !meta.is_file() {
            continue;
        }
        let name_l = name.to_string_lossy().to_ascii_lowercase();
        if name_l.ends_with(".incomplete") || name_l.ends_with(".lock") {
            continue;
        }
        let sz = meta.len();
        *total_bytes = total_bytes.saturating_add(sz);
        if sz > min_weight_bytes
            && (name_l.ends_with(".gguf")
                || name_l.ends_with(".strata")
                || name_l.ends_with(".safetensors")
                || is_strata_part_name(&name_l))
        {
            *has_weight = true;
        }
    }
}

pub fn scan_folder_readiness(models_dir: &Path, folder_name: &str) -> FolderReadiness {
    scan_folder_readiness_with_threshold(models_dir, folder_name, MIN_WEIGHT_BYTES)
}

pub fn scan_folder_readiness_with_threshold(
    models_dir: &Path,
    folder_name: &str,
    min_weight_bytes: u64,
) -> FolderReadiness {
    let dir = models_dir.join(folder_name);
    if !dir.is_dir() {
        return FolderReadiness {
            ready: false,
            size_bytes: 0,
            size_gb: 0.0,
            has_incomplete: false,
        };
    }

    let cache_dl = dir.join(".cache").join("huggingface").join("download");
    if cache_dl.is_dir() && has_nonempty_incomplete_download(&cache_dl) {
        return FolderReadiness {
            ready: false,
            size_bytes: 0,
            size_gb: 0.0,
            has_incomplete: true,
        };
    }

    let mut total_bytes = 0u64;
    let mut has_weight = false;
    scan_weights_recursive(&dir, min_weight_bytes, &mut total_bytes, &mut has_weight);
    let size_gb = ((total_bytes as f64 / BYTES_PER_GIB) * 100.0).round() / 100.0;
    FolderReadiness {
        ready: has_weight,
        size_bytes: total_bytes,
        size_gb,
        has_incomplete: false,
    }
}

#[derive(Debug, Clone)]
pub struct ModelRegistry {
    entries: Vec<ModelRegistryEntry>,
}

impl Default for ModelRegistry {
    fn default() -> Self {
        Self::with_defaults()
    }
}

impl ModelRegistry {
    pub fn with_defaults() -> Self {
        Self {
            entries: default_registry(),
        }
    }

    pub fn new(entries: Vec<ModelRegistryEntry>) -> Self {
        Self { entries }
    }

    pub fn with_custom_entries(custom: Vec<ModelRegistryEntry>) -> Self {
        let mut entries = default_registry();
        for item in custom {
            if let Some(existing) = entries
                .iter_mut()
                .find(|e| e.alias.eq_ignore_ascii_case(&item.alias))
            {
                *existing = item;
            } else {
                entries.push(item);
            }
        }
        Self { entries }
    }

    pub fn entries(&self) -> &[ModelRegistryEntry] {
        &self.entries
    }

    pub fn strip_provider_prefix(raw: &str) -> &str {
        let q = raw.trim();
        let ql = q.to_ascii_lowercase();
        for pfx in PROVIDER_PREFIXES {
            if ql.starts_with(pfx) {
                return &q[pfx.len()..];
            }
        }
        q
    }

    pub fn is_auxiliary_artifact(id: &str) -> bool {
        let lower = id.trim().to_ascii_lowercase();
        lower.ends_with("/vae") || lower.ends_with("/tokenizer") || lower.ends_with("/mmproj")
    }

    /// Looks up a model using exact case-insensitive matches first and then
    /// exact `folder/` prefix matches. Never performs unanchored substring
    /// matching (so `ling` can never collide with `Inkling-2-Mini`).
    pub fn lookup(&self, raw_name: &str) -> Option<&ModelRegistryEntry> {
        let clean = Self::strip_provider_prefix(raw_name).to_ascii_lowercase();
        if clean.is_empty() {
            return None;
        }

        // Pass 1: exact alias, folder, or extra alias match.
        for entry in &self.entries {
            if clean == entry.alias.to_ascii_lowercase()
                || clean == entry.folder.to_ascii_lowercase()
                || entry
                    .extra_aliases
                    .iter()
                    .any(|extra| clean == extra.to_ascii_lowercase())
            {
                return Some(entry);
            }
        }

        // Pass 2: exact `folder/` prefix match for quantized variants.
        for entry in &self.entries {
            let folder_prefix = format!("{}/", entry.folder.to_ascii_lowercase());
            if clean.starts_with(&folder_prefix) {
                return Some(entry);
            }
        }

        None
    }

    pub fn match_upstream_id(asked: &str, folder: &str, live_ids: &[String]) -> Option<String> {
        if live_ids.is_empty() {
            return None;
        }
        let asked_l = Self::strip_provider_prefix(asked).to_ascii_lowercase();
        let folder_l = folder.to_ascii_lowercase();

        for mid in live_ids {
            if Self::is_auxiliary_artifact(mid) {
                continue;
            }
            let ml = mid.to_ascii_lowercase();
            if (!asked_l.is_empty() && ml == asked_l) || (!folder_l.is_empty() && ml == folder_l) {
                return Some(mid.clone());
            }
        }

        if !folder_l.is_empty() {
            let prefix = format!("{folder_l}/");
            let suffix = format!("/{folder_l}");
            for mid in live_ids {
                if Self::is_auxiliary_artifact(mid) {
                    continue;
                }
                let ml = mid.to_ascii_lowercase();
                if ml.starts_with(&prefix) || ml.ends_with(&suffix) {
                    return Some(mid.clone());
                }
            }
        }

        None
    }

    pub fn resolve_route(
        &self,
        asked_model: &str,
        is_image_req: bool,
        probes: &BackendProbes,
    ) -> RouteDecision {
        if is_image_req {
            let clean_img = Self::strip_provider_prefix(asked_model);
            let clean_l = clean_img.to_ascii_lowercase();
            let target = if clean_img.is_empty()
                || matches!(
                    clean_l.as_str(),
                    "qwen-image" | "image" | "qwen-img" | "qwen-image-2.1-turbo"
                ) {
                "Qwen-Image-2.1-Turbo/qwen-image-2.1-turbo-Q8_0".to_string()
            } else {
                clean_img.to_string()
            };
            if probes.unsloth.online || !probes.strata.online {
                return RouteDecision::Matched {
                    backend: BackendKind::Unsloth,
                    target_model: target,
                    registry_alias: Some("qwen-image".to_string()),
                    backend_online: probes.unsloth.online,
                };
            }
            return RouteDecision::Matched {
                backend: BackendKind::Strata,
                target_model: target,
                registry_alias: Some("qwen-image".to_string()),
                backend_online: probes.strata.online,
            };
        }

        if let Some(entry) = self.lookup(asked_model) {
            if entry.backend == BackendKind::Strata {
                let strata_target =
                    Self::match_upstream_id(&entry.alias, &entry.folder, &probes.strata.models)
                        .unwrap_or_else(|| entry.alias.clone());
                if probes.strata.online {
                    return RouteDecision::Matched {
                        backend: BackendKind::Strata,
                        target_model: strata_target,
                        registry_alias: Some(entry.alias.clone()),
                        backend_online: true,
                    };
                }
                // Only fall back to Unsloth for the exact Strata-Qwen4 -> Qwen4-35B-A3B pairing.
                if probes.unsloth.online
                    && entry.folder == "Strata-Qwen4-35B-A3B"
                    && let Some(mu) = Self::match_upstream_id(
                        "Qwen4-35B-A3B",
                        "Qwen4-35B-A3B",
                        &probes.unsloth.models,
                    )
                {
                    return RouteDecision::Matched {
                        backend: BackendKind::Unsloth,
                        target_model: mu,
                        registry_alias: Some(entry.alias.clone()),
                        backend_online: true,
                    };
                }
                return RouteDecision::Matched {
                    backend: BackendKind::Strata,
                    target_model: strata_target,
                    registry_alias: Some(entry.alias.clone()),
                    backend_online: false,
                };
            }

            // Strict backend priority order: unsloth > llama-server > ollama.
            for backend in [
                BackendKind::Unsloth,
                BackendKind::LlamaServer,
                BackendKind::Ollama,
            ] {
                let state = probes.get(backend);
                if state.online
                    && let Some(matched) =
                        Self::match_upstream_id(asked_model, &entry.folder, &state.models)
                {
                    return RouteDecision::Matched {
                        backend,
                        target_model: matched,
                        registry_alias: Some(entry.alias.clone()),
                        backend_online: true,
                    };
                }
            }

            let preferred_state = probes.get(entry.backend);
            let target_model =
                Self::match_upstream_id(asked_model, &entry.folder, &preferred_state.models)
                    .unwrap_or_else(|| entry.folder.clone());
            return RouteDecision::Matched {
                backend: entry.backend,
                target_model,
                registry_alias: Some(entry.alias.clone()),
                backend_online: preferred_state.online,
            };
        }

        // Dynamic exact/prefix lookup across online backends (never route unknown models).
        let clean = Self::strip_provider_prefix(asked_model);
        if clean.is_empty() {
            return RouteDecision::NotFound {
                requested: asked_model.to_string(),
            };
        }
        for backend in [
            BackendKind::Unsloth,
            BackendKind::LlamaServer,
            BackendKind::Strata,
            BackendKind::Ollama,
        ] {
            let state = probes.get(backend);
            if state.online
                && let Some(matched) = Self::match_upstream_id(clean, clean, &state.models)
            {
                return RouteDecision::Matched {
                    backend,
                    target_model: matched,
                    registry_alias: None,
                    backend_online: true,
                };
            }
        }

        RouteDecision::NotFound {
            requested: clean.to_string(),
        }
    }

    pub fn build_unified_model_list(
        &self,
        models_dir: Option<&Path>,
        probes: &BackendProbes,
        now_epoch: i64,
    ) -> Vec<UnifiedModelInfo> {
        let mut items = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();

        for entry in &self.entries {
            let readiness = models_dir
                .map(|dir| scan_folder_readiness(dir, &entry.folder))
                .unwrap_or(FolderReadiness {
                    ready: false,
                    size_bytes: 0,
                    size_gb: 0.0,
                    has_incomplete: false,
                });

            let state = probes.get(entry.backend);
            let live_match = Self::match_upstream_id(&entry.alias, &entry.folder, &state.models);
            if !readiness.ready && live_match.is_none() {
                continue;
            }

            let loaded = Self::match_upstream_id(&entry.alias, &entry.folder, &state.loaded_models)
                .is_some();
            let upstream_id = live_match.clone().unwrap_or_else(|| entry.folder.clone());
            let available = live_match.is_some() || readiness.ready;

            items.push(UnifiedModelInfo {
                id: entry.alias.clone(),
                object: "model".to_string(),
                created: now_epoch,
                owned_by: entry.backend,
                backend: entry.backend,
                backend_online: state.online,
                loaded,
                available,
                upstream_id,
                folder: Some(entry.folder.clone()),
                size_gb: readiness.size_gb,
                aliases: entry.extra_aliases.clone(),
                description: entry.description.clone(),
                model_type: entry.model_type,
            });

            seen.insert(entry.alias.to_ascii_lowercase());
            if let Some(lm) = live_match {
                seen.insert(lm.to_ascii_lowercase());
            }
        }

        for backend in [
            BackendKind::Unsloth,
            BackendKind::LlamaServer,
            BackendKind::Strata,
            BackendKind::Ollama,
        ] {
            let state = probes.get(backend);
            for mid in &state.models {
                if Self::is_auxiliary_artifact(mid) {
                    continue;
                }
                let ml = mid.to_ascii_lowercase();
                if seen.contains(&ml) {
                    continue;
                }
                let loaded = Self::match_upstream_id(mid, mid, &state.loaded_models).is_some();
                let model_type = if ml.contains("embed") {
                    ModelType::Embedding
                } else {
                    ModelType::Chat
                };
                items.push(UnifiedModelInfo {
                    id: mid.clone(),
                    object: "model".to_string(),
                    created: now_epoch,
                    owned_by: backend,
                    backend,
                    backend_online: state.online,
                    loaded,
                    available: true,
                    upstream_id: mid.clone(),
                    folder: None,
                    size_gb: 0.0,
                    aliases: Vec::new(),
                    description: format!("Live {backend} model"),
                    model_type,
                });
                seen.insert(ml);
            }
        }

        items
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_multi_backend_probes(strata_online: bool) -> BackendProbes {
        BackendProbes {
            unsloth: BackendProbeState {
                online: true,
                models: vec![
                    "Qwen4-35B-A3B/UD-Q4_K_XL".to_string(),
                    "Qwen4-35B-A3B/mmproj".to_string(),
                    "Inkling-2-Mini/UD-Q4_K_XL".to_string(),
                    "Inkling-2-Mini/vae".to_string(),
                    "Inkling-2-Mini/tokenizer".to_string(),
                ],
                loaded_models: vec!["Qwen4-35B-A3B/UD-Q4_K_XL".to_string()],
            },
            strata: BackendProbeState {
                online: strata_online,
                models: if strata_online {
                    vec!["Strata-Ling-3.2-Air/SQ-96".to_string()]
                } else {
                    Vec::new()
                },
                loaded_models: Vec::new(),
            },
            ollama: BackendProbeState {
                online: true,
                models: vec![
                    "Qwen4-35B-A3B".to_string(),
                    "qwen3:14b".to_string(),
                    "custom/qwen3-14b-sft:latest".to_string(),
                ],
                loaded_models: vec!["qwen3:14b".to_string()],
            },
            llama_server: BackendProbeState::default(),
        }
    }

    #[test]
    fn ling_never_collides_with_inkling() {
        let reg = ModelRegistry::with_defaults();
        let probes = sample_multi_backend_probes(false);

        let route = reg.resolve_route("ling", false, &probes);
        assert_eq!(
            route,
            RouteDecision::Matched {
                backend: BackendKind::Strata,
                target_model: "ling".to_string(),
                registry_alias: Some("ling".to_string()),
                backend_online: false,
            }
        );

        let inkling_route = reg.resolve_route("inkling", false, &probes);
        assert_eq!(
            inkling_route,
            RouteDecision::Matched {
                backend: BackendKind::Unsloth,
                target_model: "Inkling-2-Mini/UD-Q4_K_XL".to_string(),
                registry_alias: Some("inkling".to_string()),
                backend_online: true,
            }
        );
    }

    #[test]
    fn unknown_model_returns_not_found() {
        let reg = ModelRegistry::with_defaults();
        let probes = sample_multi_backend_probes(false);

        assert_eq!(
            reg.resolve_route("nonexistent-qa-model-xyz", false, &probes),
            RouteDecision::NotFound {
                requested: "nonexistent-qa-model-xyz".to_string(),
            }
        );
        assert_eq!(
            reg.resolve_route("   ", false, &probes),
            RouteDecision::NotFound {
                requested: "   ".to_string(),
            }
        );
    }

    #[test]
    fn exact_prefix_provider_strip_and_priority() {
        let reg = ModelRegistry::with_defaults();
        let mut probes = sample_multi_backend_probes(false);

        // Unsloth wins over Ollama when both serve Qwen4-35B-A3B.
        assert_eq!(
            reg.resolve_route("local/Qwen4-35B-A3B/UD-Q4_K_XL", false, &probes),
            RouteDecision::Matched {
                backend: BackendKind::Unsloth,
                target_model: "Qwen4-35B-A3B/UD-Q4_K_XL".to_string(),
                registry_alias: Some("qwen4".to_string()),
                backend_online: true,
            }
        );

        // qwen4-strata falls back to exact Qwen4-35B-A3B on Unsloth when Strata is offline.
        assert_eq!(
            reg.resolve_route("qwen4-strata", false, &probes),
            RouteDecision::Matched {
                backend: BackendKind::Unsloth,
                target_model: "Qwen4-35B-A3B/UD-Q4_K_XL".to_string(),
                registry_alias: Some("qwen4-strata".to_string()),
                backend_online: true,
            }
        );

        // hy4 has no Unsloth fallback -> stays Strata offline.
        assert_eq!(
            reg.resolve_route("hy4", false, &probes),
            RouteDecision::Matched {
                backend: BackendKind::Strata,
                target_model: "hy4".to_string(),
                registry_alias: Some("hy4".to_string()),
                backend_online: false,
            }
        );

        // Priority: unsloth > llama-server > ollama.
        probes.unsloth.models.clear();
        probes.llama_server.online = true;
        probes
            .llama_server
            .models
            .push("Qwen4-35B-A3B/Q4_K_M".to_string());
        assert_eq!(
            reg.resolve_route("qwen4", false, &probes),
            RouteDecision::Matched {
                backend: BackendKind::LlamaServer,
                target_model: "Qwen4-35B-A3B/Q4_K_M".to_string(),
                registry_alias: Some("qwen4".to_string()),
                backend_online: true,
            }
        );

        // Dynamic Ollama models resolve directly.
        assert_eq!(
            reg.resolve_route("ollama/custom/qwen3-14b-sft:latest", false, &probes),
            RouteDecision::Matched {
                backend: BackendKind::Ollama,
                target_model: "custom/qwen3-14b-sft:latest".to_string(),
                registry_alias: None,
                backend_online: true,
            }
        );
    }

    #[test]
    fn unified_model_list_propagates_real_loaded_and_filters_aux() {
        let reg = ModelRegistry::with_defaults();
        let probes = sample_multi_backend_probes(false);
        let list = reg.build_unified_model_list(None, &probes, 1_700_000_000);

        let qwen4 = list.iter().find(|m| m.id == "qwen4").unwrap();
        assert!(qwen4.loaded);
        assert!(qwen4.available);
        assert_eq!(qwen4.backend, BackendKind::Unsloth);

        let inkling = list.iter().find(|m| m.id == "inkling").unwrap();
        assert!(!inkling.loaded);
        assert!(inkling.available);

        let qwen3_14b = list.iter().find(|m| m.id == "qwen3:14b").unwrap();
        assert!(qwen3_14b.loaded);
        assert_eq!(qwen3_14b.backend, BackendKind::Ollama);

        assert!(list.iter().all(|m| !m.id.ends_with("/vae")
            && !m.id.ends_with("/tokenizer")
            && !m.id.ends_with("/mmproj")));
    }

    #[test]
    fn folder_readiness_detects_weights_and_blocks_incomplete() {
        let dir = tempfile::tempdir().unwrap();
        let ready_dir = dir.path().join("ReadyModel");
        fs::create_dir_all(&ready_dir).unwrap();
        fs::write(ready_dir.join("model.gguf"), vec![0u8; 2048]).unwrap();

        let ready = scan_folder_readiness_with_threshold(dir.path(), "ReadyModel", 1024);
        assert!(ready.ready);
        assert!(!ready.has_incomplete);
        assert_eq!(ready.size_bytes, 2048);

        let part_dir = dir.path().join("StrataPart");
        fs::create_dir_all(&part_dir).unwrap();
        fs::write(part_dir.join("Ling.strata.part-aa"), vec![0u8; 2048]).unwrap();
        let part = scan_folder_readiness_with_threshold(dir.path(), "StrataPart", 1024);
        assert!(part.ready);

        let inc_dir = dir.path().join("DownloadingModel");
        let cache = inc_dir.join(".cache").join("huggingface").join("download");
        fs::create_dir_all(&cache).unwrap();
        fs::write(inc_dir.join("partial.gguf"), vec![0u8; 2048]).unwrap();
        fs::write(cache.join("weights.incomplete"), vec![1u8; 64]).unwrap();

        let inc = scan_folder_readiness_with_threshold(dir.path(), "DownloadingModel", 1024);
        assert!(!inc.ready);
        assert!(inc.has_incomplete);
        assert_eq!(inc.size_bytes, 0);
    }

    #[test]
    fn custom_aliases_override_or_append() {
        let custom = vec![
            ModelRegistryEntry::new(
                "qwen4",
                "Custom-Qwen4",
                BackendKind::Ollama,
                &[],
                "Overridden",
                ModelType::Chat,
            ),
            ModelRegistryEntry::new(
                "cpsa",
                "custom/qwen3-14b-sft",
                BackendKind::Ollama,
                &["qwen3-cpsa"],
                "Custom fine-tune",
                ModelType::Chat,
            ),
        ];
        let reg = ModelRegistry::with_custom_entries(custom);
        assert_eq!(reg.lookup("qwen4").unwrap().folder, "Custom-Qwen4");
        assert_eq!(reg.lookup("qwen3-cpsa").unwrap().alias, "cpsa");
        assert_eq!(default_registry().len(), 17);
    }
}
