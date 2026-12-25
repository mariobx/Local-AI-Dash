#![forbid(unsafe_code)]

//! Live route selection for the Murmur orchestrator.

use murmur_core::{
    CodingEvalSummary, ModelCapabilityPrior, RouteCandidate, RouteRecommendationResponse,
    RoutingScope, TaskKind, canonical_model_key,
};
use std::cmp::Ordering;
use std::collections::HashSet;

const DEFAULT_PRIOR_SCORE: f64 = 0.48;
const LOADED_LOCAL_BONUS: f64 = 0.08;
const EMPIRICAL_CEILING: f64 = 0.85;
const BAYES_PRIOR_RUNS: f64 = 3.0;

const AUXILIARY_MARKERS: &[&str] = &[
    "embed",
    "embedding",
    "rerank",
    "whisper",
    "tts",
    "image",
    "flux",
    "vae",
    "nano-banana",
    ":batch",
];

/// A live model offer from a node.
#[derive(Debug, Clone)]
pub struct LiveModelOffer {
    /// Node identifier (`"local"`, `"NYX"`, `"colab"`, `"nous"`, `"kimi"`, `"claude-cli"`, `"codex-cli"`, etc.)
    pub node: String,
    /// Raw model ID on that node.
    pub model: String,
    /// Model ID to pass to Murmur `/v1/chat/completions`.
    pub asked_model: String,
    /// `true` for external HTTPS cloud APIs.
    pub is_cloud: bool,
    /// Whether the node is ephemeral.
    pub ephemeral: bool,
    /// Whether the model is currently loaded.
    pub loaded: bool,
    /// Benchmark tokens per second, if available.
    pub bench_tok_s: Option<f64>,
}

/// Returns `true` if the model is an auxiliary non‑coding model.
fn is_auxiliary_model(model: &str) -> bool {
    let lower = model.to_ascii_lowercase();
    AUXILIARY_MARKERS.iter().any(|&m| lower.contains(m))
}

/// Returns `true` if the offer matches the given routing scope.
fn scope_matches(scope: RoutingScope, offer: &LiveModelOffer) -> bool {
    match scope {
        RoutingScope::LocalOnly => !offer.is_cloud,
        RoutingScope::CloudOnly => offer.is_cloud,
        RoutingScope::All => true,
    }
}

/// Normalizes a pass rate that may be stored as a percentage (0‑100) or a fraction (0‑1).
fn normalize_rate(v: f64) -> f64 {
    let v = if v > 1.0 { v / 100.0 } else { v };
    v.clamp(0.0, 1.0)
}

/// Finds a matching prior by canonical model key.
pub fn find_matching_prior<'a>(
    priors: &'a [ModelCapabilityPrior],
    model_id: &str,
) -> Option<&'a ModelCapabilityPrior> {
    let key = canonical_model_key(model_id);
    if key.is_empty() {
        return None;
    }
    priors.iter().find(|p| {
        canonical_model_key(&p.model_key) == key
            || p.aliases.iter().any(|a| canonical_model_key(a) == key)
    })
}

/// Finds a matching evaluation by canonical model key.
pub fn find_matching_eval<'a>(
    evals: &'a [CodingEvalSummary],
    model_id: &str,
) -> Option<&'a CodingEvalSummary> {
    let key = canonical_model_key(model_id);
    if key.is_empty() {
        return None;
    }
    evals.iter().find(|e| canonical_model_key(&e.model_id) == key)
}

/// Returns `true` if the offer matches the preferred node filter.
fn node_matches(offer: &LiveModelOffer, node_filter: &str) -> bool {
    offer.node.to_ascii_lowercase().contains(node_filter)
}

/// Returns `true` if the offer matches the preferred model filter.
fn model_matches(offer: &LiveModelOffer, model_filter: &str, exact: bool) -> bool {
    let needle = model_filter.to_ascii_lowercase();
    let asked = offer.asked_model.to_ascii_lowercase();
    let model = offer.model.to_ascii_lowercase();
    let node_model = format!("{}/{}", offer.node, offer.model).to_ascii_lowercase();
    let asked_key = canonical_model_key(&offer.asked_model).to_ascii_lowercase();
    let model_key = canonical_model_key(&offer.model).to_ascii_lowercase();
    if exact {
        asked == needle
            || model == needle
            || node_model == needle
            || asked_key == needle
            || model_key == needle
    } else {
        asked.contains(&needle)
            || model.contains(&needle)
            || (needle.contains('/') && node_model.contains(&needle))
            || asked_key.contains(&needle)
            || model_key.contains(&needle)
    }
}

/// Recommends routes for a given task.
pub fn recommend_routes(
    offers: &[LiveModelOffer],
    priors: &[ModelCapabilityPrior],
    evals: &[CodingEvalSummary],
    task_type: TaskKind,
    routing_scope: RoutingScope,
    preferred_node: Option<&str>,
    preferred_model: Option<&str>,
) -> RouteRecommendationResponse {
    let mut candidates: Vec<RouteCandidate> = Vec::new();
    let mut unprofiled: Vec<String> = Vec::new();

    let node_filter = preferred_node
        .map(str::trim)
        .filter(|n| !n.is_empty() && !n.eq_ignore_ascii_case("auto"))
        .map(|n| n.to_ascii_lowercase());

    let model_filter = preferred_model
        .map(str::trim)
        .filter(|m| !m.is_empty() && !m.eq_ignore_ascii_case("auto"))
        .map(|m| m.to_ascii_lowercase());

    // Determine if any offer matches the model filter exactly.
    let model_exact = model_filter.as_ref().map(|m| {
        offers.iter().any(|o| model_matches(o, m, true))
    }).unwrap_or(false);

    for offer in offers {
        if !scope_matches(routing_scope, offer) {
            continue;
        }
        if is_auxiliary_model(&offer.model) || is_auxiliary_model(&offer.asked_model) {
            continue;
        }
        if let Some(node) = &node_filter
            && !node_matches(offer, node)
        {
            continue;
        }
        if let Some(model) = &model_filter
            && !model_matches(offer, model, model_exact)
        {
            continue;
        }

        // Prior score
        let prior = find_matching_prior(priors, &offer.asked_model)
            .or_else(|| find_matching_prior(priors, &offer.model));
        let prior_score = match prior {
            Some(p) => p.score_for(task_type),
            None => {
                unprofiled.push(offer.asked_model.clone());
                DEFAULT_PRIOR_SCORE
            }
        };
        let prefer_no_think = prior.map(|p| p.prefer_no_think).unwrap_or(false);

        // Empirical score
        let eval = find_matching_eval(evals, &offer.asked_model)
            .or_else(|| find_matching_eval(evals, &offer.model));
        let (empirical_score, runs, first_try_rate, final_rate) = match eval {
            Some(e) => {
                let task_eval = e.by_task.get(task_type.as_str());
                let (runs, first, final_) = match task_eval {
                    Some(t) if t.runs >= 2 => (t.runs, t.attempt_1_pass_rate, t.final_pass_rate),
                    _ => (e.runs, e.attempt_1_pass_rate, e.final_pass_rate),
                };
                let first_norm = normalize_rate(first);
                let final_norm = normalize_rate(final_);
                let emp = (0.65 * first_norm + 0.35 * final_norm).clamp(0.0, 1.0);
                (Some(emp), runs, first_norm, final_norm)
            }
            None => (None, 0, 0.0, 0.0),
        };

        // Bayesian blend
        let w_emp = (runs as f64 / (runs as f64 + BAYES_PRIOR_RUNS)).min(EMPIRICAL_CEILING);
        let base = match empirical_score {
            Some(emp) if runs > 0 => (1.0 - w_emp) * prior_score + w_emp * emp,
            _ => prior_score,
        };
        let is_local_loaded = offer.node.eq_ignore_ascii_case("local") && offer.loaded;
        let blended = (base
            + if is_local_loaded {
                LOADED_LOCAL_BONUS
            } else {
                0.0
            })
        .clamp(0.0, 1.0);

        // Route reason
        let mut route_reason = String::new();
        if is_local_loaded {
            route_reason.push_str("local loaded · ");
        }
        route_reason.push_str(&format!("prior {:.2}", prior_score));
        if runs > 0 {
            route_reason.push_str(&format!(
                " + {} runs ({}% 1st-try)",
                runs,
                (first_try_rate * 100.0).round() as u32
            ));
        } else {
            route_reason.push_str(" (untested)");
        }

        let candidate = RouteCandidate {
            node: offer.node.clone(),
            model: offer.model.clone(),
            asked_model: offer.asked_model.clone(),
            is_cloud: offer.is_cloud,
            ephemeral: offer.ephemeral,
            loaded: offer.loaded,
            prior_score,
            empirical_score,
            blended_score: blended,
            first_try_pass_rate: if runs > 0 { Some(first_try_rate) } else { None },
            final_pass_rate: if runs > 0 { Some(final_rate) } else { None },
            runs,
            prefer_no_think,
            avg_tok_s: offer.bench_tok_s,
            route_reason,
        };
        candidates.push(candidate);
    }

    // Deduplicate unprofiled models while preserving order.
    unprofiled.dedup();

    // Sort candidates.
    candidates.sort_by(|a, b| {
        b.blended_score
            .partial_cmp(&a.blended_score)
            .unwrap_or(Ordering::Equal)
            .then(b.loaded.cmp(&a.loaded))
            .then(b.runs.cmp(&a.runs))
            .then(a.asked_model.cmp(&b.asked_model))
    });

    let recommended = candidates.first().cloned();

    RouteRecommendationResponse {
        task_type,
        routing_scope,
        recommended,
        candidates,
        unprofiled_models: unprofiled,
    }
}

/// Returns at most one highest‑scoring candidate per physical node.
pub fn select_anti_thrash_per_node(candidates: &[RouteCandidate]) -> Vec<RouteCandidate> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for c in candidates {
        let key = c.node.to_ascii_lowercase();
        if seen.insert(key) {
            out.push(c.clone());
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use murmur_core::{
        CodingEvalSummary, CodingTaskBreakdown, ModelCapabilityPrior, RoutingScope, TaskKind,
    };
    use std::collections::BTreeMap;

    // Helper to create a minimal CodingEvalSummary.
    fn make_eval(
        model_id: &str,
        runs: usize,
        attempt_1_pass_rate: f64,
        final_pass_rate: f64,
        by_task: BTreeMap<String, CodingTaskBreakdown>,
    ) -> CodingEvalSummary {
        CodingEvalSummary {
            model_id: model_id.to_string(),
            runs,
            attempt_1_pass_rate,
            final_pass_rate,
            by_task,
            ..Default::default()
        }
    }

    // Helper to create a minimal ModelCapabilityPrior.
    fn make_prior(
        model_key: &str,
        aliases: Vec<String>,
        scores: BTreeMap<String, f64>,
        prefer_no_think: bool,
    ) -> ModelCapabilityPrior {
        ModelCapabilityPrior {
            model_key: model_key.to_string(),
            aliases,
            scores,
            prefer_no_think,
            notes: String::new(),
            source: String::new(),
            updated_at_ms: 0,
        }
    }

    #[test]
    fn test_scope_filtering() {
        let offers = vec![
            LiveModelOffer {
                node: "local".to_string(),
                model: "model1".to_string(),
                asked_model: "model1".to_string(),
                is_cloud: false,
                ephemeral: false,
                loaded: false,
                bench_tok_s: None,
            },
            LiveModelOffer {
                node: "nous".to_string(),
                model: "model2".to_string(),
                asked_model: "model2".to_string(),
                is_cloud: true,
                ephemeral: false,
                loaded: false,
                bench_tok_s: None,
            },
        ];
        let priors = vec![];
        let evals = vec![];

        // LocalOnly
        let resp = recommend_routes(
            &offers,
            &priors,
            &evals,
            TaskKind::Code,
            RoutingScope::LocalOnly,
            None,
            None,
        );
        assert_eq!(resp.candidates.len(), 1);
        assert_eq!(resp.candidates[0].node, "local");

        // CloudOnly
        let resp = recommend_routes(
            &offers,
            &priors,
            &evals,
            TaskKind::Code,
            RoutingScope::CloudOnly,
            None,
            None,
        );
        assert_eq!(resp.candidates.len(), 1);
        assert_eq!(resp.candidates[0].node, "nous");

        // All
        let resp = recommend_routes(
            &offers,
            &priors,
            &evals,
            TaskKind::Code,
            RoutingScope::All,
            None,
            None,
        );
        assert_eq!(resp.candidates.len(), 2);
    }

    #[test]
    fn test_auxiliary_model_filtering() {
        let offers = vec![
            LiveModelOffer {
                node: "local".to_string(),
                model: "embed-001".to_string(),
                asked_model: "embed-001".to_string(),
                is_cloud: false,
                ephemeral: false,
                loaded: false,
                bench_tok_s: None,
            },
            LiveModelOffer {
                node: "local".to_string(),
                model: "image-generator".to_string(),
                asked_model: "image-generator".to_string(),
                is_cloud: false,
                ephemeral: false,
                loaded: false,
                bench_tok_s: None,
            },
            LiveModelOffer {
                node: "local".to_string(),
                model: "code-model".to_string(),
                asked_model: "code-model".to_string(),
                is_cloud: false,
                ephemeral: false,
                loaded: false,
                bench_tok_s: None,
            },
        ];
        let priors = vec![];
        let evals = vec![];

        let resp = recommend_routes(
            &offers,
            &priors,
            &evals,
            TaskKind::Code,
            RoutingScope::All,
            None,
            None,
        );
        assert_eq!(resp.candidates.len(), 1);
        assert_eq!(resp.candidates[0].model, "code-model");
    }

    #[test]
    fn test_bayesian_weighting() {
        let offers = vec![LiveModelOffer {
            node: "local".to_string(),
            model: "test-model".to_string(),
            asked_model: "test-model".to_string(),
            is_cloud: false,
            ephemeral: false,
            loaded: false,
            bench_tok_s: None,
        }];

        // Prior with inflated score.
        let mut scores = BTreeMap::new();
        scores.insert("code".to_string(), 0.95);
        let priors = vec![make_prior(
            "test-model",
            vec![],
            scores,
            false,
        )];

        // Eval with moderate performance, many runs.
        let mut by_task = BTreeMap::new();
        by_task.insert(
            "code".to_string(),
            CodingTaskBreakdown {
                runs: 15,
                attempt_1_pass_rate: 0.6,
                final_pass_rate: 0.8,
                avg_effective_tok_s: 0.0,
                avg_attempts: 1.4,
                profile_score: None,
            },
        );
        let evals = vec![make_eval("test-model", 15, 0.6, 0.8, by_task)];

        let resp = recommend_routes(
            &offers,
            &priors,
            &evals,
            TaskKind::Code,
            RoutingScope::LocalOnly,
            None,
            None,
        );
        assert_eq!(resp.candidates.len(), 1);
        let cand = &resp.candidates[0];
        // With many runs, empirical weight should dominate and pull score down.
        assert!(cand.blended_score < 0.95);
        assert!(cand.blended_score > 0.0);
    }

    #[test]
    fn test_select_anti_thrash_per_node() {
        let candidates = vec![
            RouteCandidate {
                node: "local".to_string(),
                model: "model-a".to_string(),
                asked_model: "model-a".to_string(),
                is_cloud: false,
                ephemeral: false,
                loaded: false,
                prior_score: 0.9,
                empirical_score: None,
                blended_score: 0.9,
                first_try_pass_rate: None,
                final_pass_rate: None,
                runs: 0,
                prefer_no_think: false,
                avg_tok_s: None,
                route_reason: "".to_string(),
            },
            RouteCandidate {
                node: "local".to_string(),
                model: "model-b".to_string(),
                asked_model: "model-b".to_string(),
                is_cloud: false,
                ephemeral: false,
                loaded: true,
                prior_score: 0.8,
                empirical_score: None,
                blended_score: 0.8,
                first_try_pass_rate: None,
                final_pass_rate: None,
                runs: 0,
                prefer_no_think: false,
                avg_tok_s: None,
                route_reason: "".to_string(),
            },
            RouteCandidate {
                node: "NYX".to_string(),
                model: "model-c".to_string(),
                asked_model: "model-c".to_string(),
                is_cloud: false,
                ephemeral: false,
                loaded: false,
                prior_score: 0.7,
                empirical_score: None,
                blended_score: 0.7,
                first_try_pass_rate: None,
                final_pass_rate: None,
                runs: 0,
                prefer_no_think: false,
                avg_tok_s: None,
                route_reason: "".to_string(),
            },
        ];

        let selected = select_anti_thrash_per_node(&candidates);
        assert_eq!(selected.len(), 2); // one per unique node (local, NYX)
        assert_eq!(selected[0].node, "local"); // highest score per node
        assert_eq!(selected[1].node, "NYX");
    }

    #[test]
    fn test_preferred_node_and_model() {
        let offers = vec![
            LiveModelOffer {
                node: "local".to_string(),
                model: "model-a".to_string(),
                asked_model: "model-a".to_string(),
                is_cloud: false,
                ephemeral: false,
                loaded: false,
                bench_tok_s: None,
            },
            LiveModelOffer {
                node: "NYX".to_string(),
                model: "model-b".to_string(),
                asked_model: "model-b".to_string(),
                is_cloud: false,
                ephemeral: false,
                loaded: false,
                bench_tok_s: None,
            },
            LiveModelOffer {
                node: "colab".to_string(),
                model: "model-c".to_string(),
                asked_model: "model-c".to_string(),
                is_cloud: false,
                ephemeral: true,
                loaded: false,
                bench_tok_s: None,
            },
        ];
        let priors = vec![];
        let evals = vec![];

        // Preferred node "NYX"
        let resp = recommend_routes(
            &offers,
            &priors,
            &evals,
            TaskKind::Code,
            RoutingScope::All,
            Some("NYX"),
            None,
        );
        assert_eq!(resp.candidates.len(), 1);
        assert_eq!(resp.candidates[0].node, "NYX");

        // Preferred model substring "c"
        let resp = recommend_routes(
            &offers,
            &priors,
            &evals,
            TaskKind::Code,
            RoutingScope::All,
            None,
            Some("c"),
        );
        assert_eq!(resp.candidates.len(), 1);
        assert!(resp.candidates[0].model.contains("c"));
    }

    #[test]
    fn test_model_matches_node_prefix() {
        let offers = vec![LiveModelOffer {
            node: "nous".to_string(),
            model: "deepseek/deepseek-v4-flash".to_string(),
            asked_model: "deepseek/deepseek-v4-flash".to_string(),
            is_cloud: true,
            ephemeral: false,
            loaded: true,
            bench_tok_s: None,
        }];

        let by_prefixed = recommend_routes(
            &offers,
            &[],
            &[],
            TaskKind::Code,
            RoutingScope::All,
            None,
            Some("nous/deepseek/deepseek-v4-flash"),
        );
        assert_eq!(by_prefixed.candidates.len(), 1);
        assert_eq!(by_prefixed.candidates[0].node, "nous");

        let by_raw = recommend_routes(
            &offers,
            &[],
            &[],
            TaskKind::Code,
            RoutingScope::All,
            None,
            Some("deepseek/deepseek-v4-flash"),
        );
        assert_eq!(by_raw.candidates.len(), 1);
        assert_eq!(by_raw.candidates[0].node, "nous");
    }

    #[test]
    fn test_local_loaded_priority_bonus() {
        let offers = vec![
            LiveModelOffer {
                node: "NYX".to_string(),
                model: "same-model".to_string(),
                asked_model: "same-model".to_string(),
                is_cloud: false,
                ephemeral: false,
                loaded: true,
                bench_tok_s: None,
            },
            LiveModelOffer {
                node: "local".to_string(),
                model: "same-model".to_string(),
                asked_model: "same-model".to_string(),
                is_cloud: false,
                ephemeral: false,
                loaded: true,
                bench_tok_s: None,
            },
        ];

        let resp = recommend_routes(
            &offers,
            &[],
            &[],
            TaskKind::Code,
            RoutingScope::All,
            None,
            None,
        );
        assert_eq!(resp.candidates.len(), 2);
        assert_eq!(resp.candidates[0].node, "local");
        let diff = resp.candidates[0].blended_score - resp.candidates[1].blended_score;
        assert!((diff - LOADED_LOCAL_BONUS).abs() < 1e-6);
    }
}
