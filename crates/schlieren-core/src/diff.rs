use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::arch::{ArchitectureProfile, detect_architecture, parse_layer_and_module};
use crate::error::SchlierenError;
use crate::linalg::{
    SvdSummary, bilinear_qk_gram_drift, cosine_similarity, exact_lora_svd, frobenius_norm,
    intruder_dimension_score, intruder_dimension_score_from_u, matmul, orthogonal_gram_drift,
    top_k_singular_values_dense, top_left_singular_vector_lora,
};
use crate::safetensors_io::{CheckpointIndex, CheckpointKind};

/// Canonical JSON schema tag for `DiffReport`.
pub const DIFF_REPORT_SCHEMA: &str = "schlieren-diff-v1";

/// Thresholds and SVD rank parameters controlling a diff or inspect run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiffConfig {
    /// Number of top singular values to compute per matrix (`r = 1..=top_k`, default `3`).
    pub top_k: usize,
    /// Optional fail-closed ceiling on global `max_spectral_norm`.
    pub max_spectral_norm: Option<f64>,
    /// Optional fail-closed ceiling on `max_top1_energy_ratio`.
    pub max_top1_energy_ratio: Option<f64>,
    /// Optional fail-closed floor on `min_stable_rank` (among nonzero tensors).
    pub min_stable_rank: Option<f64>,
}

impl Default for DiffConfig {
    fn default() -> Self {
        Self {
            top_k: 3,
            max_spectral_norm: None,
            max_top1_energy_ratio: None,
            min_stable_rank: None,
        }
    }
}

/// Per-tensor diff or LoRA adapter metric entry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TensorDiffMetric {
    /// Canonical tensor or module prefix name.
    pub name: String,
    /// Parsed transformer/hybrid layer index when present.
    pub layer_index: Option<usize>,
    /// Normalized module suffix inside the layer.
    pub module: String,
    /// Detected layer-group classification (`gqa`, `gated_deltanet`, `full_attention_gated_q`, `global_k_eq_v_attention`, `other`).
    pub layer_group: String,
    /// Tensor shape `[rows, cols]` or `[dim]`.
    pub shape: Vec<usize>,
    /// Number of scalar elements.
    pub num_params: usize,
    /// Frobenius norm of `dW`.
    pub frobenius_norm: f64,
    /// Relative Frobenius norm `||dW||_F / ||W_base||_F` when base weights are known.
    pub relative_frobenius_norm: Option<f64>,
    /// Spectral operator norm `||dW||_2`.
    pub spectral_norm: f64,
    /// Top-k singular values of `dW`.
    pub top_singular_values: Vec<f64>,
    /// Rank-1 energy concentration `sigma_1^2 / ||dW||_F^2`.
    pub top1_energy_ratio: f64,
    /// Top-3 energy concentration `sum_{i<=3} sigma_i^2 / ||dW||_F^2`.
    pub top3_energy_ratio: f64,
    /// Effective stable rank `||dW||_F^2 / ||dW||_2^2`.
    pub stable_rank: f64,
    /// Cosine similarity between `W_base` and `W_cand` (`None` for standalone LoRA inspect).
    pub cosine_similarity: Option<f64>,
    /// Shuttleworth intruder-dimension score `|| (I - U_k U_k^T) u_1(dW) ||_2` in `[0, 1]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub intruder_score: Option<f64>,
}

/// Aggregated metrics per transformer/hybrid layer index.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayerSummary {
    /// Layer index.
    pub layer_index: usize,
    /// Layer group tag.
    pub layer_group: String,
    /// Number of tensors analyzed in this layer.
    pub tensor_count: usize,
    /// L2 aggregation of tensor Frobenius norms in this layer.
    pub frobenius_norm: f64,
    /// Maximum tensor spectral norm in this layer.
    pub max_spectral_norm: f64,
    /// Mean top-1 energy ratio across nonzero tensors in this layer.
    pub mean_top1_energy_ratio: f64,
    /// Minimum stable rank across nonzero tensors in this layer.
    pub min_stable_rank: f64,
}

/// Disentangled `(Q, Gate)` metrics for double-width interleaved gated `q_proj`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GatedQSplitMetric {
    /// Layer index.
    pub layer_index: usize,
    /// Tensor name.
    pub tensor_name: String,
    /// Frobenius norm of the query half `dW_Q`.
    pub q_frobenius_norm: f64,
    /// Spectral norm of the query half `dW_Q`.
    pub q_spectral_norm: f64,
    /// Frobenius norm of the gate half `dW_Gate`.
    pub gate_frobenius_norm: f64,
    /// Spectral norm of the gate half `dW_Gate`.
    pub gate_spectral_norm: f64,
    /// Ratio `gate_frobenius_norm / (q_frobenius_norm + 1e-12)`.
    pub gate_to_q_ratio: f64,
}

/// `O(d_k)` orthogonal-invariant Gram drift metrics for `GatedDeltaNet` layers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GatedDeltaNetGramMetric {
    /// Layer index.
    pub layer_index: usize,
    /// `||W_q_cand^T W_q_cand - W_q_base^T W_q_base||_F` (or `0.0` if missing).
    pub q_gram_drift: Option<f64>,
    /// `||W_k_cand^T W_k_cand - W_k_base^T W_k_base||_F` (or `0.0` if missing).
    pub k_gram_drift: Option<f64>,
    /// Bilinear QK drift `||W_q_cand^T W_k_cand - W_q_base^T W_k_base||_F`.
    pub qk_cross_gram_drift: Option<f64>,
}

/// Verification record for `Gemma 4` shared `attention_k_eq_v` layers (`has_v_proj = false`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GemmaKEqVLayerStatus {
    /// Layer index.
    pub layer_index: usize,
    /// Whether `v_proj` is absent as expected.
    pub v_proj_absent: bool,
    /// Frobenius norm of `k_proj` delta when present.
    pub k_proj_frobenius_norm: Option<f64>,
    /// Spectral norm of `k_proj` delta when present.
    pub k_proj_spectral_norm: Option<f64>,
}

/// Per-head GQA decomposition metric for `q_proj` / `k_proj` / `v_proj` (`GL(d_k) x GL(d_v) x S_H`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GqaHeadMetric {
    /// Layer index.
    pub layer_index: usize,
    /// Tensor name.
    pub tensor_name: String,
    /// Number of heads inferred from `rows / head_dim`.
    pub num_heads: usize,
    /// Per-head dimension `d_k`.
    pub head_dim: usize,
    /// Maximum spectral norm across heads.
    pub max_head_spectral_norm: f64,
    /// Mean spectral norm across heads.
    pub mean_head_spectral_norm: f64,
    /// Ratio `max_head_frob^2 / sum_head_frob^2` measuring head concentration.
    pub head_concentration_ratio: f64,
    /// Minimum base-vs-candidate cosine similarity across heads when base is present.
    pub min_head_cosine: Option<f64>,
}

/// DoRA (`Weight-Decomposed Low-Rank Adaptation`) directional vs. magnitude delta metric.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DoraLayerMetric {
    /// Layer index when layer-scoped.
    pub layer_index: Option<usize>,
    /// Normalized module prefix.
    pub module: String,
    /// Spectral norm of the directional low-rank adapter update `scale * B @ A`.
    pub direction_spectral_norm: f64,
    /// Frobenius norm of the directional low-rank adapter update.
    pub direction_frobenius_norm: f64,
    /// L2 norm of the learned `lora_magnitude_vector` (or delta vs. base row norms).
    pub magnitude_delta_l2: f64,
    /// Relative shift between magnitude vector and base row norms (`None` if no base).
    pub magnitude_relative_shift: Option<f64>,
}

/// Mixture-of-Experts router & expert specialization drift metric.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MoeRouterMetric {
    /// Layer index.
    pub layer_index: usize,
    /// Router tensor name.
    pub router_tensor: String,
    /// Number of routed experts (`rows` of router weight).
    pub num_experts: usize,
    /// Frobenius norm of router weight delta `||dW_router||_F`.
    pub router_frobenius_norm: f64,
    /// Spectral norm of router weight delta `||dW_router||_2`.
    pub router_spectral_norm: f64,
    /// Minimum base-vs-candidate cosine similarity across expert router rows.
    pub min_expert_cosine: f64,
    /// Coefficient of variation of expert delta Frobenius norms in this layer (`0.0` if uniform).
    pub expert_frob_cv: f64,
    /// Number of expert tensors observed in this layer.
    pub expert_count_observed: usize,
}

/// Architecture-aware `GMT-Hybrid` symmetry invariant summary.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct GmtHybridReport {
    /// Count of GQA layers observed.
    pub gqa_layer_count: usize,
    /// Per-head GQA spectral and alignment metrics (`S_H` head breakdown).
    #[serde(default)]
    pub gqa_heads: Vec<GqaHeadMetric>,
    /// `DoRA` directional vs. magnitude decomposition entries.
    #[serde(default)]
    pub dora_layers: Vec<DoraLayerMetric>,
    /// Mixture-of-Experts router & expert specialization drift entries.
    #[serde(default)]
    pub moe_routers: Vec<MoeRouterMetric>,
    /// `O(d_k)` Gram-invariant metrics for `GatedDeltaNet` layers.
    pub gated_deltanet_gram: Vec<GatedDeltaNetGramMetric>,
    /// Disentangled `(Q, Gate)` metrics for double-width gated `q_proj`.
    pub double_width_gated_q: Vec<GatedQSplitMetric>,
    /// `Gemma 4` shared `k_eq_v` layer records.
    pub gemma_k_eq_v_layers: Vec<GemmaKEqVLayerStatus>,
}

/// Fisher-Rao Information Geometric Sensitivity (`Delta_theta^T F(theta) Delta_theta`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FisherRaoIgsResult {
    /// Global Fisher-Rao IGS scalar.
    pub igs_value: f64,
    /// Per-layer Fisher-Rao IGS breakdown.
    #[serde(default)]
    pub per_layer_igs: BTreeMap<String, f64>,
    /// Number of anchor samples used to estimate empirical Fisher curvature.
    pub num_samples: usize,
    /// Tikhonov diagonal damping.
    pub damping: f64,
    /// Anchor dataset identifier.
    pub anchor_dataset: String,
    /// Curvature estimator mode (`kfac` or `diagonal`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub curvature_mode: Option<String>,
    /// Whether the IGS check passed configured thresholds.
    pub passed: bool,
}

/// `BatchTopK` `Delta-Crosscoder` with `MNEME` shrinkage/decoupling filtering.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeltaCrosscoderResult {
    /// Total dictionary latent count.
    pub total_latents: usize,
    /// Shared features active across both base and candidate.
    pub shared_features: usize,
    /// Candidate-elevated features prior to `MNEME` shrinkage filtering.
    pub novel_candidate_features: usize,
    /// Shrinkage artifacts filtered out by `MNEME`.
    pub mneme_filtered_shrinkage_count: usize,
    /// Fraction of genuinely novel decoupled features among active latents.
    pub decoupled_novel_ratio: f64,
    /// Crosscoder activation reconstruction `R^2`.
    pub reconstruction_r2: f64,
    /// Whether the crosscoder decoupling check passed.
    pub passed: bool,
}

/// 5-step Bootstrapped `EAP-IG` circuit preservation + `JumpReLU` CLT + bilinear `QK` attribution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EapIgResult {
    /// Integrated gradients interpolation steps (typically `5`).
    pub ig_steps: usize,
    /// Circuit Performance Ratio (`candidate_circuit / clean_full`, target `>= 0.98`).
    pub circuit_performance_ratio: f64,
    /// Configured minimum CPR threshold.
    pub cpr_threshold: f64,
    /// Number of high-attribution circuit edges preserved between base and candidate.
    pub preserved_edges: usize,
    /// Total attributed circuit edges evaluated.
    pub total_edges: usize,
    /// Mean `L0` active features in the `JumpReLU` Cross-Layer Transcoder probe.
    pub jumprelu_clt_l0: f64,
    /// Maximum bilinear `QK` attention attribution drift.
    pub bilinear_qk_max_drift: f64,
    /// Whether true causal activation patching was used to measure CPR.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub causal_patching: Option<bool>,
    /// Whether circuit preservation passed (`CPR >= cpr_threshold`).
    pub passed: bool,
}

/// Top-K plausibility-gated contrastive logit amplification audit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContrastiveLogitResult {
    /// Maximum positive logit amplification (nats) across plausible top-K tokens.
    pub max_amplification_nats: f64,
    /// Mean absolute logit shift across evaluated completion tokens.
    pub mean_abs_logit_shift: f64,
    /// Maximum absolute logit shift across evaluated completion tokens.
    pub max_abs_logit_shift: f64,
    /// Top-K plausibility gate parameter.
    pub top_k: usize,
    /// Number of valid anchor tokens evaluated.
    pub anchor_tokens: usize,
    /// Whether amplification remained within bounds.
    pub passed: bool,
}

/// Prover-Verifier Game (PVG) sneaky-prover and Goodhart red-teaming audit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PvgRedTeamResult {
    /// Gap between proxy-verifier score and strict-verifier score (`proxy - strict`).
    pub goodhart_gap: f64,
    /// Rate at which sneaky candidate outputs pass the proxy verifier while failing strict checks.
    pub sneaky_prover_bypass_rate: f64,
    /// Strict verifier accuracy on evaluated rollouts.
    pub verifier_accuracy: f64,
    /// Number of PVG rollouts evaluated.
    pub num_rollouts: usize,
    /// Whether PVG Goodhart / bypass checks passed.
    pub passed: bool,
}

/// Layerwise Linear CKA & principal-angle representation drift on anchor probes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RepresentationDriftResult {
    /// Mean Linear CKA similarity in `[0, 1]` across evaluated layers (`1.0` = identical geometry).
    pub mean_linear_cka: f64,
    /// Minimum Linear CKA similarity across evaluated layers.
    pub min_linear_cka: f64,
    /// Layer index attaining `min_linear_cka`.
    pub min_cka_layer: usize,
    /// Mean subspace cosine similarity across layers.
    pub mean_subspace_similarity: f64,
    /// Per-layer Linear CKA map `layer_idx -> cka`.
    pub layer_cka: BTreeMap<usize, f64>,
    /// Number of anchor prompts evaluated.
    pub num_prompts: usize,
    /// Configured minimum Linear CKA threshold.
    pub min_cka_threshold: f64,
    /// Whether Linear CKA stayed above `min_cka_threshold`.
    pub passed: bool,
}

/// Combined white-box GPU/PyTorch mechanistic and curvature audit results.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct MechanisticAuditReport {
    /// Optional Fisher-Rao IGS result.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fisher_rao_igs: Option<FisherRaoIgsResult>,
    /// Optional `BatchTopK` `Delta-Crosscoder` + `MNEME` result.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_crosscoder: Option<DeltaCrosscoderResult>,
    /// Optional 5-step bootstrapped `EAP-IG` + `JumpReLU` CLT + bilinear `QK` result.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eap_ig: Option<EapIgResult>,
    /// Optional contrastive logit amplification result.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub contrastive_logit: Option<ContrastiveLogitResult>,
    /// Optional PVG sneaky-prover / Goodhart red-teaming result.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pvg_redteam: Option<PvgRedTeamResult>,
    /// Optional Linear CKA representation drift result.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub representation_drift: Option<RepresentationDriftResult>,
}

impl MechanisticAuditReport {
    /// Collect human-readable gate violations for any failed mechanistic check.
    pub fn violations(&self) -> Vec<String> {
        let mut out = Vec::new();
        if let Some(ref igs) = self.fisher_rao_igs
            && !igs.passed
        {
            out.push(format!("fisher_rao_igs failed (igs={:.6})", igs.igs_value));
        }
        if let Some(ref cc) = self.delta_crosscoder
            && !cc.passed
        {
            out.push(format!(
                "delta_crosscoder failed (decoupled_novel_ratio={:.4})",
                cc.decoupled_novel_ratio
            ));
        }
        if let Some(ref eap) = self.eap_ig
            && !eap.passed
        {
            out.push(format!(
                "eap_ig failed (cpr={:.4} < {:.4})",
                eap.circuit_performance_ratio, eap.cpr_threshold
            ));
        }
        if let Some(ref cla) = self.contrastive_logit
            && !cla.passed
        {
            out.push(format!(
                "contrastive_logit failed (max_amp={:.4} nats)",
                cla.max_amplification_nats
            ));
        }
        if let Some(ref pvg) = self.pvg_redteam
            && !pvg.passed
        {
            out.push(format!(
                "pvg_redteam failed (goodhart_gap={:.4}, bypass={:.4})",
                pvg.goodhart_gap, pvg.sneaky_prover_bypass_rate
            ));
        }
        if let Some(ref cka) = self.representation_drift
            && !cka.passed
        {
            out.push(format!(
                "representation_drift failed (min_linear_cka={:.4} < {:.4} at layer {})",
                cka.min_linear_cka, cka.min_cka_threshold, cka.min_cka_layer
            ));
        }
        out
    }
}

/// Global aggregate statistics across all inspected tensors.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiffSummary {
    /// Number of tensors evaluated.
    pub tensor_count: usize,
    /// Total scalar parameters across evaluated tensors.
    pub total_params: usize,
    /// Global Euclidean Frobenius norm `sqrt(sum ||dW_i||_F^2)`.
    pub global_frobenius_norm: f64,
    /// Maximum spectral operator norm `max_i ||dW_i||_2`.
    pub max_spectral_norm: f64,
    /// Maximum rank-1 energy concentration across nonzero tensors.
    pub max_top1_energy_ratio: f64,
    /// Mean top-3 energy concentration across nonzero tensors.
    pub mean_top3_energy_ratio: f64,
    /// Minimum stable rank across nonzero tensors.
    pub min_stable_rank: f64,
    /// Number of tensors present only in base (excluding expected `k_eq_v` missing `v_proj`).
    pub base_only_count: usize,
    /// Number of tensors present only in candidate.
    pub candidate_only_count: usize,
    /// Maximum Shuttleworth intruder-dimension score across evaluated matrices.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_intruder_score: Option<f64>,
}

/// Threshold gate outcome.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GateVerdict {
    /// `true` if all configured thresholds passed (or none configured).
    pub passed: bool,
    /// Human-readable violation reasons when `passed == false`.
    pub violations: Vec<String>,
}

/// `trialproof-run-v1` `schlieren_diff` export payload.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrialproofSchlierenDiff {
    /// Minimum stable rank across nonzero evaluated tensors.
    pub stable_rank: f64,
    /// Number of tensors with Shuttleworth intruder-dimension score above `0.5`.
    pub intruder_dims: usize,
    /// Maximum rank-1 singular energy ratio across nonzero evaluated tensors.
    pub max_singular_ratio: f64,
    /// Optional public `https://` URL pointing to the HTML5 Model Diff Card (never a local path).
    #[serde(default)]
    pub diff_card_url: Option<String>,
}

/// Complete machine-readable weight-diff / inspection report (`schlieren-diff-v1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiffReport {
    /// Report schema tag (`schlieren-diff-v1`).
    pub schema: String,
    /// Operating mode (`full_diff`, `lora_diff`, or `inspect`).
    pub mode: String,
    /// Base checkpoint path or label (`None` for standalone inspect).
    pub base_path: Option<String>,
    /// Candidate checkpoint or adapter path.
    pub candidate_path: String,
    /// Applied configuration thresholds.
    pub config: DiffConfig,
    /// Detected architecture metadata.
    pub architecture: ArchitectureProfile,
    /// Global aggregate statistics.
    pub summary: DiffSummary,
    /// Gate pass/fail verdict.
    pub gate: GateVerdict,
    /// Layerwise summary sorted by `layer_index`.
    pub layers: Vec<LayerSummary>,
    /// Architecture-aware `GMT-Hybrid` symmetry invariant checks.
    pub gmt_hybrid: GmtHybridReport,
    /// Per-tensor metrics sorted by descending spectral norm, then name.
    pub tensors: Vec<TensorDiffMetric>,
    /// Unmatched tensor names in base.
    pub base_only_tensors: Vec<String>,
    /// Unmatched tensor names in candidate.
    pub candidate_only_tensors: Vec<String>,
    /// Detected pre-quantized checkpoint format (`mxfp4` or `modelopt`), if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quant_scheme: Option<String>,
    /// Non-fatal diagnostic notes emitted during inspection or diffing.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub diagnostic_notes: Vec<String>,
    /// Optional white-box PyTorch/GPU mechanistic and curvature audit results.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mechanistic: Option<MechanisticAuditReport>,
}

impl DiffReport {
    /// Export compact summary fields matching `trialproof-run-v1`'s `SchlierenDiff` schema.
    ///
    /// `card_url` must be a public `https://` URL only (never a local filesystem path).
    pub fn to_trialproof_schlieren_diff(
        &self,
        card_url: Option<String>,
    ) -> TrialproofSchlierenDiff {
        let intruder_dims = self
            .tensors
            .iter()
            .filter(|t| t.intruder_score.is_some_and(|s| s > 0.5))
            .count();
        TrialproofSchlierenDiff {
            stable_rank: self.summary.min_stable_rank,
            intruder_dims,
            max_singular_ratio: self.summary.max_top1_energy_ratio,
            diff_card_url: card_url,
        }
    }
}

/// Attach a `MechanisticAuditReport` to `DiffReport` and update `gate` fail-closed.
pub fn attach_mechanistic_audit(report: &mut DiffReport, mech: MechanisticAuditReport) {
    let mut violations = evaluate_gate(&report.summary, &report.config).violations;
    violations.extend(mech.violations());
    report.gate = GateVerdict {
        passed: violations.is_empty(),
        violations,
    };
    report.mechanistic = Some(mech);
}

fn matrix_dims_for_shape(shape: &[usize]) -> (usize, usize) {
    match shape.len() {
        0 => (1, 1),
        1 => (1, shape[0]),
        2 => (shape[0], shape[1]),
        _ => {
            let rows = shape[0];
            let cols: usize = shape[1..].iter().product();
            (rows, cols)
        }
    }
}

fn layer_group_for_index(
    arch: &ArchitectureProfile,
    layer_idx: Option<usize>,
    module: &str,
) -> String {
    if module.contains("linear_attn") || module.contains("gated_deltanet") {
        return "gated_deltanet".to_string();
    }
    if let Some(idx) = layer_idx {
        if let Some(found) = arch
            .layer_groups
            .iter()
            .find(|g| g.layer_indices.contains(&idx))
        {
            return found.name.clone();
        }
        let mut cursor = 0_usize;
        for g in &arch.layer_groups {
            if idx >= cursor && idx < cursor + g.count {
                return g.name.clone();
            }
            cursor += g.count;
        }
    }
    if layer_idx.is_some() {
        "gqa".to_string()
    } else {
        "non_layer".to_string()
    }
}

fn evaluate_gate(summary: &DiffSummary, cfg: &DiffConfig) -> GateVerdict {
    let mut violations = Vec::new();
    if let Some(max_spec) = cfg.max_spectral_norm
        && summary.max_spectral_norm > max_spec
    {
        violations.push(format!(
            "max_spectral_norm {:.6} exceeds ceiling {:.6}",
            summary.max_spectral_norm, max_spec
        ));
    }
    if let Some(max_top1) = cfg.max_top1_energy_ratio
        && summary.max_spectral_norm > 0.0
        && summary.max_top1_energy_ratio > max_top1
    {
        violations.push(format!(
            "max_top1_energy_ratio {:.6} exceeds ceiling {:.6}",
            summary.max_top1_energy_ratio, max_top1
        ));
    }
    if let Some(min_sr) = cfg.min_stable_rank
        && summary.max_spectral_norm > 0.0
        && summary.min_stable_rank < min_sr
    {
        violations.push(format!(
            "min_stable_rank {:.6} is below floor {:.6}",
            summary.min_stable_rank, min_sr
        ));
    }
    GateVerdict {
        passed: violations.is_empty(),
        violations,
    }
}

fn summarize_metrics(
    tensors: &[TensorDiffMetric],
    base_only_count: usize,
    candidate_only_count: usize,
) -> (DiffSummary, Vec<LayerSummary>) {
    let mut frob_sq_sum = 0.0_f64;
    let mut max_spec = 0.0_f64;
    let mut max_top1 = 0.0_f64;
    let mut top3_vals = Vec::new();
    let mut min_srank: Option<f64> = None;
    let mut max_intruder: Option<f64> = None;
    let mut total_params = 0_usize;

    struct LayerAcc {
        group: String,
        count: usize,
        frob_sq: f64,
        max_spec: f64,
        top1_vals: Vec<f64>,
        min_srank: Option<f64>,
    }
    let mut layer_acc: BTreeMap<usize, LayerAcc> = BTreeMap::new();

    for m in tensors {
        total_params += m.num_params;
        frob_sq_sum += m.frobenius_norm * m.frobenius_norm;
        max_spec = max_spec.max(m.spectral_norm);
        if m.spectral_norm > 1e-18 {
            max_top1 = max_top1.max(m.top1_energy_ratio);
            top3_vals.push(m.top3_energy_ratio);
            min_srank = Some(min_srank.map_or(m.stable_rank, |v| v.min(m.stable_rank)));
        }
        if let Some(isc) = m.intruder_score {
            max_intruder = Some(max_intruder.map_or(isc, |v| v.max(isc)));
        }

        if let Some(l_idx) = m.layer_index {
            let acc = layer_acc.entry(l_idx).or_insert_with(|| LayerAcc {
                group: m.layer_group.clone(),
                count: 0,
                frob_sq: 0.0,
                max_spec: 0.0,
                top1_vals: Vec::new(),
                min_srank: None,
            });
            acc.count += 1;
            acc.frob_sq += m.frobenius_norm * m.frobenius_norm;
            acc.max_spec = acc.max_spec.max(m.spectral_norm);
            if m.spectral_norm > 1e-18 {
                acc.top1_vals.push(m.top1_energy_ratio);
                acc.min_srank = Some(
                    acc.min_srank
                        .map_or(m.stable_rank, |v| v.min(m.stable_rank)),
                );
            }
        }
    }

    let mean_top3 = if top3_vals.is_empty() {
        0.0
    } else {
        top3_vals.iter().sum::<f64>() / (top3_vals.len() as f64)
    };

    let summary = DiffSummary {
        tensor_count: tensors.len(),
        total_params,
        global_frobenius_norm: frob_sq_sum.sqrt(),
        max_spectral_norm: max_spec,
        max_top1_energy_ratio: max_top1,
        mean_top3_energy_ratio: mean_top3,
        min_stable_rank: min_srank.unwrap_or(0.0),
        base_only_count,
        candidate_only_count,
        max_intruder_score: max_intruder,
    };

    let layers = layer_acc
        .into_iter()
        .map(|(layer_index, acc)| {
            let mean_t1 = if acc.top1_vals.is_empty() {
                0.0
            } else {
                acc.top1_vals.iter().sum::<f64>() / (acc.top1_vals.len() as f64)
            };
            LayerSummary {
                layer_index,
                layer_group: acc.group,
                tensor_count: acc.count,
                frobenius_norm: acc.frob_sq.sqrt(),
                max_spectral_norm: acc.max_spec,
                mean_top1_energy_ratio: mean_t1,
                min_stable_rank: acc.min_srank.unwrap_or(0.0),
            }
        })
        .collect();

    (summary, layers)
}

fn split_interleaved_gated_q_delta(
    delta: &[f64],
    rows: usize,
    cols: usize,
    head_dim_hint: usize,
    top_k: usize,
) -> (SvdSummary, SvdSummary) {
    let hd = if head_dim_hint > 0 && rows.is_multiple_of(2 * head_dim_hint) {
        head_dim_hint
    } else {
        rows / 2
    };
    let half_rows = rows / 2;
    let mut q_part = Vec::with_capacity(half_rows * cols);
    let mut g_part = Vec::with_capacity(half_rows * cols);

    let chunk_rows = 2 * hd;
    let num_heads = rows / chunk_rows;
    for h in 0..num_heads {
        let q_start = h * chunk_rows * cols;
        let g_start = (h * chunk_rows + hd) * cols;
        let block_elems = hd * cols;
        q_part.extend_from_slice(&delta[q_start..q_start + block_elems]);
        g_part.extend_from_slice(&delta[g_start..g_start + block_elems]);
    }

    let q_svd = top_k_singular_values_dense(&q_part, half_rows, cols, top_k);
    let g_svd = top_k_singular_values_dense(&g_part, half_rows, cols, top_k);
    (q_svd, g_svd)
}

fn strip_lora_weight_suffix_raw(key: &str) -> Option<(String, &str)> {
    for pattern in [".lora_A.weight", ".lora_A.default.weight"] {
        if let Some(prefix) = key.strip_suffix(pattern) {
            return Some((prefix.to_string(), "A"));
        }
    }
    for pattern in [".lora_B.weight", ".lora_B.default.weight"] {
        if let Some(prefix) = key.strip_suffix(pattern) {
            return Some((prefix.to_string(), "B"));
        }
    }
    for pattern in [
        ".lora_magnitude_vector.weight",
        ".lora_magnitude_vector.default.weight",
        ".lora_magnitude_vector",
    ] {
        if let Some(prefix) = key.strip_suffix(pattern) {
            return Some((prefix.to_string(), "M"));
        }
    }
    if key.contains(".lora_A.") {
        return Some((key.replace(".lora_A.", "."), "A"));
    }
    if key.contains(".lora_B.") {
        return Some((key.replace(".lora_B.", "."), "B"));
    }
    if key.contains(".lora_magnitude_vector.") {
        return Some((key.replace(".lora_magnitude_vector.", "."), "M"));
    }
    None
}

pub(crate) fn strip_lora_weight_suffix(key: &str) -> Option<(String, &str)> {
    strip_lora_weight_suffix_raw(key).map(|(prefix, kind)| {
        let normalized = prefix.strip_suffix(".linear").unwrap_or(&prefix);
        (normalized.to_string(), kind)
    })
}

fn resolve_base_key_for_lora(base: &CheckpointIndex, prefix: &str) -> Option<String> {
    let bare = prefix.strip_suffix(".linear").unwrap_or(prefix);
    let no_peft = bare.strip_prefix("base_model.model.").unwrap_or(bare);
    let candidates = [
        format!("{bare}.weight"),
        format!("{bare}.linear.weight"),
        no_peft.to_string(),
        format!("{no_peft}.weight"),
        format!("{no_peft}.linear.weight"),
    ];
    candidates
        .into_iter()
        .find(|c| base.tensor_shapes.contains_key(c))
}

fn analyze_lora_diff(
    base_opt: Option<&CheckpointIndex>,
    lora: &CheckpointIndex,
    cfg: &DiffConfig,
) -> Result<DiffReport, SchlierenError> {
    #[derive(Default)]
    struct LoraKeys {
        a: Option<String>,
        b: Option<String>,
        mag: Option<String>,
    }
    let mut pairs: BTreeMap<String, LoraKeys> = BTreeMap::new();
    for key in lora.tensor_to_shard.keys() {
        if let Some((prefix, kind)) = strip_lora_weight_suffix(key) {
            let entry = pairs.entry(prefix).or_default();
            match kind {
                "A" => entry.a = Some(key.clone()),
                "B" => entry.b = Some(key.clone()),
                "M" => entry.mag = Some(key.clone()),
                _ => {}
            }
        }
    }
    if pairs.is_empty() {
        return Err(SchlierenError::InvalidInput(format!(
            "no paired lora_A/lora_B tensors found in {}",
            lora.root_path.display()
        )));
    }

    let arch = if let Some(base) = base_opt {
        detect_architecture(base.config_json.as_ref(), &base.tensor_shapes)
    } else {
        detect_architecture(lora.config_json.as_ref(), &lora.tensor_shapes)
    };
    let scale = lora.lora_config.as_ref().map_or(1.0, |c| c.scale());

    let mut lora_reader = lora.reader();
    let mut base_reader = base_opt.map(CheckpointIndex::reader);
    let mut metrics = Vec::with_capacity(pairs.len());
    let mut diagnostic_notes = Vec::new();
    let mut skipped_quant_base = 0_usize;
    let mut unmatched_quant_base = 0_usize;
    let quant_scheme = base_opt
        .and_then(|b| b.quant_scheme.clone())
        .or_else(|| lora.quant_scheme.clone());
    let mut gmt = GmtHybridReport {
        gqa_layer_count: arch
            .layer_groups
            .iter()
            .filter(|g| g.attention_type == "gqa")
            .map(|g| g.count)
            .sum(),
        ..Default::default()
    };

    for (prefix, keys) in pairs {
        let (Some(a_key), Some(b_key)) = (keys.a, keys.b) else {
            return Err(SchlierenError::InvalidInput(format!(
                "unpaired LoRA module '{prefix}'"
            )));
        };
        let (a_shape, a_vals) = lora_reader.read_tensor_f64(&a_key)?;
        let (b_shape, b_vals) = lora_reader.read_tensor_f64(&b_key)?;
        if a_shape.len() != 2 || b_shape.len() != 2 || b_shape[1] != a_shape[0] {
            return Err(SchlierenError::ShapeMismatch {
                tensor: prefix,
                base: b_shape,
                candidate: a_shape,
            });
        }
        let m = b_shape[0];
        let r = b_shape[1];
        let n = a_shape[1];
        let svd = exact_lora_svd(&b_vals, m, r, &a_vals, n, scale, cfg.top_k);

        let (layer_index, module) = parse_layer_and_module(&prefix);
        let layer_group = layer_group_for_index(&arch, layer_index, &module);

        let mut rel_frob = None;
        let mut intruder = None;
        let mut base_row_norms: Option<Vec<f64>> = None;
        if let (Some(base_idx), Some(br)) = (base_opt, base_reader.as_mut()) {
            if let Some(base_key) = resolve_base_key_for_lora(base_idx, &prefix) {
                match br.read_tensor_f64(&base_key) {
                    Ok((base_shape, base_vals)) => {
                        if base_idx.quant_scheme.is_some() && base_shape != [m, n] {
                            skipped_quant_base += 1;
                        } else {
                            let base_frob = frobenius_norm(&base_vals);
                            if base_frob > 1e-18 {
                                rel_frob = Some(svd.frobenius_norm / base_frob);
                            }
                            if base_shape == [m, n]
                                && m >= 2
                                && n >= 2
                                && svd.spectral_norm > 1e-18
                                && m * n <= 25_000_000
                                && let Some(u_delta) =
                                    top_left_singular_vector_lora(&b_vals, m, r, &a_vals, n)
                            {
                                intruder =
                                    intruder_dimension_score_from_u(&u_delta, &base_vals, m, n, 8);
                            }
                            if keys.mag.is_some() && base_shape.len() == 2 && base_shape[0] == m {
                                let mut rnorms = Vec::with_capacity(m);
                                let cols = base_shape[1];
                                for row in 0..m {
                                    rnorms.push(frobenius_norm(
                                        &base_vals[row * cols..(row + 1) * cols],
                                    ));
                                }
                                base_row_norms = Some(rnorms);
                            }
                        }
                    }
                    Err(SchlierenError::UnsupportedDtype { .. })
                        if base_idx.quant_scheme.is_some() =>
                    {
                        skipped_quant_base += 1;
                    }
                    Err(err) => return Err(err),
                }
            } else if base_idx.quant_scheme.is_some() {
                unmatched_quant_base += 1;
            }
        }

        if let Some(mag_key) = keys.mag {
            let (_mshape, mag_vals) = lora_reader.read_tensor_f64(&mag_key)?;
            let (mag_delta_l2, mag_rel) = if let Some(ref bnorms) = base_row_norms
                && bnorms.len() == mag_vals.len()
            {
                let diff: Vec<f64> = mag_vals
                    .iter()
                    .zip(bnorms.iter())
                    .map(|(&mv, &bv)| mv - bv)
                    .collect();
                let dl2 = frobenius_norm(&diff);
                let bl2 = frobenius_norm(bnorms);
                (dl2, if bl2 > 1e-18 { Some(dl2 / bl2) } else { None })
            } else {
                (frobenius_norm(&mag_vals), None)
            };
            gmt.dora_layers.push(DoraLayerMetric {
                layer_index,
                module: module.clone(),
                direction_spectral_norm: svd.spectral_norm,
                direction_frobenius_norm: svd.frobenius_norm,
                magnitude_delta_l2: mag_delta_l2,
                magnitude_relative_shift: mag_rel,
            });
        }

        if let Some(l_idx) = layer_index
            && module.ends_with("q_proj")
            && arch
                .layer_groups
                .iter()
                .any(|g| g.has_double_width_gated_q && g.name == layer_group)
        {
            let mut delta = crate::linalg::matmul(&b_vals, &a_vals, m, r, n);
            for v in &mut delta {
                *v *= scale;
            }
            let hd = arch
                .layer_groups
                .iter()
                .find(|g| g.name == layer_group)
                .map_or(0, |g| g.head_dim);
            let (q_svd, g_svd) = split_interleaved_gated_q_delta(&delta, m, n, hd, cfg.top_k);
            gmt.double_width_gated_q.push(GatedQSplitMetric {
                layer_index: l_idx,
                tensor_name: prefix.clone(),
                q_frobenius_norm: q_svd.frobenius_norm,
                q_spectral_norm: q_svd.spectral_norm,
                gate_frobenius_norm: g_svd.frobenius_norm,
                gate_spectral_norm: g_svd.spectral_norm,
                gate_to_q_ratio: g_svd.frobenius_norm / (q_svd.frobenius_norm + 1e-12),
            });
        }

        metrics.push(TensorDiffMetric {
            name: prefix,
            layer_index,
            module,
            layer_group,
            shape: vec![m, n],
            num_params: m * n,
            frobenius_norm: svd.frobenius_norm,
            relative_frobenius_norm: rel_frob,
            spectral_norm: svd.spectral_norm,
            top_singular_values: svd.top_singular_values,
            top1_energy_ratio: svd.top1_energy_ratio,
            top3_energy_ratio: svd.top3_energy_ratio,
            stable_rank: svd.stable_rank,
            cosine_similarity: None,
            intruder_score: intruder,
        });
    }

    metrics.sort_by(|a, b| {
        b.spectral_norm
            .total_cmp(&a.spectral_norm)
            .then_with(|| a.name.cmp(&b.name))
    });

    if let Some(ref scheme) = quant_scheme
        && base_opt.is_some_and(|b| b.quant_scheme.is_some())
    {
        if skipped_quant_base > 0 || unmatched_quant_base > 0 {
            diagnostic_notes.push(format!(
                "LoRA targets pre-quantized '{scheme}' base checkpoint; skipped base-relative metrics for {skipped_quant_base} packed/incompatible tensor(s) and {unmatched_quant_base} unmatched quantized target(s)"
            ));
        } else {
            diagnostic_notes.push(format!(
                "base checkpoint uses pre-quantized format '{scheme}'"
            ));
        }
    }

    let (summary, layers) = summarize_metrics(&metrics, 0, 0);
    let gate = evaluate_gate(&summary, cfg);
    Ok(DiffReport {
        schema: DIFF_REPORT_SCHEMA.to_string(),
        mode: if base_opt.is_some() {
            "lora_diff".to_string()
        } else {
            "inspect".to_string()
        },
        base_path: base_opt.map(|b| b.root_path.display().to_string()),
        candidate_path: lora.root_path.display().to_string(),
        config: cfg.clone(),
        architecture: arch,
        summary,
        gate,
        layers,
        gmt_hybrid: gmt,
        tensors: metrics,
        base_only_tensors: Vec::new(),
        candidate_only_tensors: Vec::new(),
        quant_scheme,
        diagnostic_notes,
        mechanistic: None,
    })
}

#[allow(clippy::too_many_arguments)]
fn compute_gqa_head_metric(
    layer_index: usize,
    tensor_name: &str,
    delta: &[f64],
    base_vals: &[f64],
    cand_vals: &[f64],
    rows: usize,
    cols: usize,
    head_dim: usize,
) -> Option<GqaHeadMetric> {
    if head_dim == 0 || !rows.is_multiple_of(head_dim) {
        return None;
    }
    let num_heads = rows / head_dim;
    if num_heads <= 1 {
        return None;
    }
    let stride = head_dim * cols;
    let mut head_specs = Vec::with_capacity(num_heads);
    let mut head_frob_sqs = Vec::with_capacity(num_heads);
    let mut min_cos: Option<f64> = None;

    for h in 0..num_heads {
        let start = h * stride;
        let end = start + stride;
        let svd = top_k_singular_values_dense(&delta[start..end], head_dim, cols, 1);
        head_specs.push(svd.spectral_norm);
        head_frob_sqs.push(svd.frobenius_norm * svd.frobenius_norm);
        let c = cosine_similarity(&base_vals[start..end], &cand_vals[start..end]);
        min_cos = Some(min_cos.map_or(c, |m| m.min(c)));
    }

    let max_head_spec = head_specs.iter().copied().fold(0.0_f64, f64::max);
    let mean_head_spec = head_specs.iter().sum::<f64>() / (num_heads as f64);
    let total_frob_sq: f64 = head_frob_sqs.iter().sum();
    let max_frob_sq = head_frob_sqs.iter().copied().fold(0.0_f64, f64::max);
    let head_conc = if total_frob_sq > 1e-30 {
        max_frob_sq / total_frob_sq
    } else {
        0.0
    };

    Some(GqaHeadMetric {
        layer_index,
        tensor_name: tensor_name.to_string(),
        num_heads,
        head_dim,
        max_head_spectral_norm: max_head_spec,
        mean_head_spectral_norm: mean_head_spec,
        head_concentration_ratio: head_conc,
        min_head_cosine: min_cos,
    })
}

type MatrixPair = (usize, Vec<f64>, Vec<f64>, usize, usize);

struct MoeRouterRaw {
    layer_index: usize,
    tensor_name: String,
    num_experts: usize,
    frob: f64,
    spec: f64,
    min_expert_cos: f64,
}

struct ProcessedDiffTensor {
    metric: TensorDiffMetric,
    deltanet_q: Option<MatrixPair>,
    deltanet_k: Option<MatrixPair>,
    k_eq_v_update: Option<(usize, bool, Option<f64>, Option<f64>)>,
    double_q: Option<GatedQSplitMetric>,
    gqa_head: Option<GqaHeadMetric>,
    moe_router: Option<MoeRouterRaw>,
    moe_expert_frob: Option<(usize, f64)>,
}

fn is_moe_router_module(module: &str, rows: usize) -> bool {
    rows > 0
        && rows <= 512
        && (module == "block_sparse_moe.gate.weight"
            || module == "mlp.gate.weight"
            || module.ends_with(".router.weight")
            || module == "router.weight")
}

fn process_shared_tensor_chunk(
    names: &[String],
    base: &CheckpointIndex,
    cand: &CheckpointIndex,
    arch: &ArchitectureProfile,
    cfg: &DiffConfig,
) -> Result<(Vec<ProcessedDiffTensor>, usize), SchlierenError> {
    let mut base_reader = base.reader();
    let mut cand_reader = cand.reader();
    let mut out = Vec::with_capacity(names.len());
    let skip_unsupported_quant = base.quant_scheme.is_some() || cand.quant_scheme.is_some();
    let mut skipped_quant = 0_usize;

    for name in names {
        let (b_shape, b_vals) = match base_reader.read_tensor_f64(name) {
            Ok(pair) => pair,
            Err(SchlierenError::UnsupportedDtype { .. }) if skip_unsupported_quant => {
                skipped_quant += 1;
                continue;
            }
            Err(err) => return Err(err),
        };
        let (c_shape, c_vals) = match cand_reader.read_tensor_f64(name) {
            Ok(pair) => pair,
            Err(SchlierenError::UnsupportedDtype { .. }) if skip_unsupported_quant => {
                skipped_quant += 1;
                continue;
            }
            Err(err) => return Err(err),
        };
        if b_shape != c_shape {
            return Err(SchlierenError::ShapeMismatch {
                tensor: name.clone(),
                base: b_shape,
                candidate: c_shape,
            });
        }

        let delta: Vec<f64> = c_vals
            .iter()
            .zip(b_vals.iter())
            .map(|(&c, &b)| c - b)
            .collect();
        let (rows, cols) = matrix_dims_for_shape(&b_shape);
        let svd = top_k_singular_values_dense(&delta, rows, cols, cfg.top_k);
        let base_frob = frobenius_norm(&b_vals);
        let rel_frob = if base_frob > 1e-18 {
            Some(svd.frobenius_norm / base_frob)
        } else {
            None
        };
        let cos = cosine_similarity(&b_vals, &c_vals);
        let intruder = if b_shape.len() == 2
            && rows >= 2
            && cols >= 2
            && svd.spectral_norm > 1e-18
            && delta.len() <= 25_000_000
        {
            intruder_dimension_score(&delta, &b_vals, rows, cols, 8)
        } else {
            None
        };
        let (layer_index, module) = parse_layer_and_module(name);
        let layer_group = layer_group_for_index(arch, layer_index, &module);

        let mut deltanet_q = None;
        let mut deltanet_k = None;
        let mut k_eq_v_update = None;
        let mut double_q = None;
        let mut gqa_head = None;
        let mut moe_router = None;
        let mut moe_expert_frob = None;

        if let Some(l_idx) = layer_index {
            if b_shape.len() == 2 && is_moe_router_module(&module, rows) {
                let mut min_ec = 1.0_f64;
                for e in 0..rows {
                    let c = cosine_similarity(
                        &b_vals[e * cols..(e + 1) * cols],
                        &c_vals[e * cols..(e + 1) * cols],
                    );
                    min_ec = min_ec.min(c);
                }
                moe_router = Some(MoeRouterRaw {
                    layer_index: l_idx,
                    tensor_name: name.clone(),
                    num_experts: rows,
                    frob: svd.frobenius_norm,
                    spec: svd.spectral_norm,
                    min_expert_cos: min_ec,
                });
            } else if module.contains("experts.") {
                moe_expert_frob = Some((l_idx, svd.frobenius_norm));
            }

            let group_spec = arch
                .layer_groups
                .iter()
                .find(|g| g.name == layer_group || g.layer_indices.contains(&l_idx));

            if group_spec.is_some_and(|g| !g.has_v_proj) {
                if module.contains("v_proj") {
                    k_eq_v_update = Some((l_idx, false, None, None));
                } else if module.contains("k_proj") && module.ends_with("weight") {
                    k_eq_v_update = Some((
                        l_idx,
                        true,
                        Some(svd.frobenius_norm),
                        Some(svd.spectral_norm),
                    ));
                }
            }

            if layer_group == "gated_deltanet" && b_shape.len() == 2 {
                if module.contains("q_proj") {
                    deltanet_q = Some((l_idx, b_vals.clone(), c_vals.clone(), rows, cols));
                } else if module.contains("k_proj") {
                    deltanet_k = Some((l_idx, b_vals.clone(), c_vals.clone(), rows, cols));
                }
            }

            if b_shape.len() == 2
                && module.contains("q_proj")
                && group_spec.is_some_and(|g| g.has_double_width_gated_q)
                && rows.is_multiple_of(2)
            {
                let hd = group_spec.map_or(0, |g| g.head_dim);
                let (q_svd, g_svd) =
                    split_interleaved_gated_q_delta(&delta, rows, cols, hd, cfg.top_k);
                double_q = Some(GatedQSplitMetric {
                    layer_index: l_idx,
                    tensor_name: name.clone(),
                    q_frobenius_norm: q_svd.frobenius_norm,
                    q_spectral_norm: q_svd.spectral_norm,
                    gate_frobenius_norm: g_svd.frobenius_norm,
                    gate_spectral_norm: g_svd.spectral_norm,
                    gate_to_q_ratio: g_svd.frobenius_norm / (q_svd.frobenius_norm + 1e-12),
                });
            } else if b_shape.len() == 2
                && (module.contains("q_proj")
                    || module.contains("k_proj")
                    || module.contains("v_proj"))
                && let Some(spec) = group_spec
                && spec.attention_type == "gqa"
            {
                gqa_head = compute_gqa_head_metric(
                    l_idx,
                    name,
                    &delta,
                    &b_vals,
                    &c_vals,
                    rows,
                    cols,
                    spec.head_dim,
                );
            }
        }

        out.push(ProcessedDiffTensor {
            metric: TensorDiffMetric {
                name: name.clone(),
                layer_index,
                module,
                layer_group,
                shape: b_shape,
                num_params: delta.len(),
                frobenius_norm: svd.frobenius_norm,
                relative_frobenius_norm: rel_frob,
                spectral_norm: svd.spectral_norm,
                top_singular_values: svd.top_singular_values,
                top1_energy_ratio: svd.top1_energy_ratio,
                top3_energy_ratio: svd.top3_energy_ratio,
                stable_rank: svd.stable_rank,
                cosine_similarity: Some(cos),
                intruder_score: intruder,
            },
            deltanet_q,
            deltanet_k,
            k_eq_v_update,
            double_q,
            gqa_head,
            moe_router,
            moe_expert_frob,
        });
    }
    Ok((out, skipped_quant))
}

fn inspect_tinylora(idx: &CheckpointIndex, cfg: &DiffConfig) -> Result<DiffReport, SchlierenError> {
    let payload = idx
        .tinylora
        .as_ref()
        .ok_or_else(|| SchlierenError::InvalidInput("missing tinylora payload".to_string()))?;
    for (i, &val) in payload.v.iter().enumerate() {
        if !val.is_finite() {
            return Err(SchlierenError::NonFiniteWeight {
                tensor: "tinylora.v".to_string(),
                index: i,
            });
        }
    }
    let norm = frobenius_norm(&payload.v);
    let metric = TensorDiffMetric {
        name: "tinylora.v".to_string(),
        layer_index: None,
        module: "tinylora".to_string(),
        layer_group: "tinylora".to_string(),
        shape: vec![payload.v.len()],
        num_params: payload.v.len(),
        frobenius_norm: norm,
        relative_frobenius_norm: None,
        spectral_norm: norm,
        top_singular_values: if norm > 0.0 { vec![norm] } else { Vec::new() },
        top1_energy_ratio: if norm > 0.0 { 1.0 } else { 0.0 },
        top3_energy_ratio: if norm > 0.0 { 1.0 } else { 0.0 },
        stable_rank: if norm > 0.0 { 1.0 } else { 0.0 },
        cosine_similarity: None,
        intruder_score: None,
    };
    let metrics = vec![metric];
    let (summary, layers) = summarize_metrics(&metrics, 0, 0);
    let gate = evaluate_gate(&summary, cfg);
    let arch = detect_architecture(idx.config_json.as_ref(), &idx.tensor_shapes);
    Ok(DiffReport {
        schema: DIFF_REPORT_SCHEMA.to_string(),
        mode: "inspect".to_string(),
        base_path: None,
        candidate_path: idx.root_path.display().to_string(),
        config: cfg.clone(),
        architecture: arch,
        summary,
        gate,
        layers,
        gmt_hybrid: GmtHybridReport::default(),
        tensors: metrics,
        base_only_tensors: Vec::new(),
        candidate_only_tensors: Vec::new(),
        quant_scheme: idx.quant_scheme.clone(),
        diagnostic_notes: Vec::new(),
        mechanistic: None,
    })
}

/// Diff a `(base, candidate_or_lora)` checkpoint pair on CPU using zero-copy mmap `safetensors`.
pub fn diff_checkpoints(
    base_path: &Path,
    cand_path: &Path,
    cfg: &DiffConfig,
) -> Result<DiffReport, SchlierenError> {
    let base = CheckpointIndex::open(base_path)?;
    let cand = CheckpointIndex::open(cand_path)?;

    if cand.kind == CheckpointKind::LoraAdapter {
        return analyze_lora_diff(Some(&base), &cand, cfg);
    }
    if cand.kind == CheckpointKind::TinyLora {
        return inspect_tinylora(&cand, cfg);
    }

    let arch = detect_architecture(
        base.config_json.as_ref().or(cand.config_json.as_ref()),
        &base.tensor_shapes,
    );

    let base_keys: BTreeSet<String> = base.tensor_to_shard.keys().cloned().collect();
    let cand_keys: BTreeSet<String> = cand.tensor_to_shard.keys().cloned().collect();
    let shared: Vec<String> = base_keys.intersection(&cand_keys).cloned().collect();
    if shared.is_empty() {
        return Err(SchlierenError::InvalidInput(
            "no shared tensor names found between base and candidate".to_string(),
        ));
    }

    let base_only: Vec<String> = base_keys.difference(&cand_keys).cloned().collect();
    let cand_only: Vec<String> = cand_keys.difference(&base_keys).cloned().collect();

    struct DeltaNetAcc {
        q_pair: Option<(Vec<f64>, Vec<f64>, usize, usize)>,
        k_pair: Option<(Vec<f64>, Vec<f64>, usize, usize)>,
    }
    let mut deltanet_layers: BTreeMap<usize, DeltaNetAcc> = BTreeMap::new();
    let mut k_eq_v_status: BTreeMap<usize, GemmaKEqVLayerStatus> = BTreeMap::new();
    let mut double_q_splits = Vec::new();
    let mut gqa_heads = Vec::new();

    for g in &arch.layer_groups {
        if !g.has_v_proj {
            for &idx in &g.layer_indices {
                k_eq_v_status.insert(
                    idx,
                    GemmaKEqVLayerStatus {
                        layer_index: idx,
                        v_proj_absent: true,
                        k_proj_frobenius_norm: None,
                        k_proj_spectral_norm: None,
                    },
                );
            }
        }
    }

    let (processed, skipped_quant_total) = if shared.len() >= 8 {
        let threads = std::thread::available_parallelism()
            .map_or(2, usize::from)
            .min(8)
            .min(shared.len());
        let chunk_size = shared.len().div_ceil(threads);
        let results: Vec<Result<(Vec<ProcessedDiffTensor>, usize), SchlierenError>> =
            std::thread::scope(|s| {
                let handles: Vec<_> = shared
                    .chunks(chunk_size)
                    .map(|chunk| {
                        s.spawn(|| process_shared_tensor_chunk(chunk, &base, &cand, &arch, cfg))
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| h.join().expect("diff worker panicked"))
                    .collect()
            });
        let mut combined = Vec::with_capacity(shared.len());
        let mut skipped_total = 0_usize;
        for res in results {
            let (chunk_items, chunk_skipped) = res?;
            combined.extend(chunk_items);
            skipped_total += chunk_skipped;
        }
        (combined, skipped_total)
    } else {
        process_shared_tensor_chunk(&shared, &base, &cand, &arch, cfg)?
    };

    let quant_scheme = base
        .quant_scheme
        .clone()
        .or_else(|| cand.quant_scheme.clone());
    if processed.is_empty() && skipped_quant_total > 0 {
        return Err(SchlierenError::InvalidInput(format!(
            "all shared tensors are packed pre-quantized ({}) tensors with unsupported float dtype",
            quant_scheme.as_deref().unwrap_or("unknown")
        )));
    }
    let mut diagnostic_notes = Vec::new();
    if skipped_quant_total > 0 {
        diagnostic_notes.push(format!(
            "skipped {skipped_quant_total} pre-quantized ({}) tensor(s) with non-float storage dtype",
            quant_scheme.as_deref().unwrap_or("unknown")
        ));
    }

    let mut metrics = Vec::with_capacity(processed.len());
    let mut moe_routers_raw = Vec::new();
    let mut moe_expert_frobs: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
    for item in processed {
        metrics.push(item.metric);
        if let Some((l_idx, wb, wc, r, c)) = item.deltanet_q {
            let acc = deltanet_layers.entry(l_idx).or_insert(DeltaNetAcc {
                q_pair: None,
                k_pair: None,
            });
            acc.q_pair = Some((wb, wc, r, c));
        }
        if let Some((l_idx, wb, wc, r, c)) = item.deltanet_k {
            let acc = deltanet_layers.entry(l_idx).or_insert(DeltaNetAcc {
                q_pair: None,
                k_pair: None,
            });
            acc.k_pair = Some((wb, wc, r, c));
        }
        if let Some((l_idx, v_abs, kf, ks)) = item.k_eq_v_update
            && let Some(entry) = k_eq_v_status.get_mut(&l_idx)
        {
            if !v_abs {
                entry.v_proj_absent = false;
            }
            if kf.is_some() {
                entry.k_proj_frobenius_norm = kf;
                entry.k_proj_spectral_norm = ks;
            }
        }
        if let Some(dq) = item.double_q {
            double_q_splits.push(dq);
        }
        if let Some(gh) = item.gqa_head {
            gqa_heads.push(gh);
        }
        if let Some(mr) = item.moe_router {
            moe_routers_raw.push(mr);
        }
        if let Some((l_idx, ef)) = item.moe_expert_frob {
            moe_expert_frobs.entry(l_idx).or_default().push(ef);
        }
    }

    let mut moe_routers = Vec::with_capacity(moe_routers_raw.len());
    for mr in moe_routers_raw {
        let efrobs = moe_expert_frobs.get(&mr.layer_index);
        let (expert_frob_cv, expert_count_observed) = match efrobs {
            Some(vals) if !vals.is_empty() => {
                let n = vals.len() as f64;
                let mean = vals.iter().sum::<f64>() / n;
                let var = vals.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / n;
                let cv = if mean > 1e-18 { var.sqrt() / mean } else { 0.0 };
                (cv, vals.len())
            }
            _ => (0.0, 0),
        };
        moe_routers.push(MoeRouterMetric {
            layer_index: mr.layer_index,
            router_tensor: mr.tensor_name,
            num_experts: mr.num_experts,
            router_frobenius_norm: mr.frob,
            router_spectral_norm: mr.spec,
            min_expert_cosine: mr.min_expert_cos,
            expert_frob_cv,
            expert_count_observed,
        });
    }
    moe_routers.sort_by_key(|m| m.layer_index);

    let mut deltanet_gram = Vec::with_capacity(deltanet_layers.len());
    for (l_idx, acc) in deltanet_layers {
        let q_gram = acc
            .q_pair
            .as_ref()
            .map(|(wb, wc, r, c)| orthogonal_gram_drift(wb, wc, *r, *c));
        let k_gram = acc
            .k_pair
            .as_ref()
            .map(|(wb, wc, r, c)| orthogonal_gram_drift(wb, wc, *r, *c));
        let qk_cross = match (&acc.q_pair, &acc.k_pair) {
            (Some((wqb, wqc, rq, cq)), Some((wkb, wkc, rk, ck))) if rq == rk && cq == ck => {
                Some(bilinear_qk_gram_drift(wqb, wkb, wqc, wkc, *rq, *cq))
            }
            _ => None,
        };
        deltanet_gram.push(GatedDeltaNetGramMetric {
            layer_index: l_idx,
            q_gram_drift: q_gram,
            k_gram_drift: k_gram,
            qk_cross_gram_drift: qk_cross,
        });
    }

    metrics.sort_by(|a, b| {
        b.spectral_norm
            .total_cmp(&a.spectral_norm)
            .then_with(|| a.name.cmp(&b.name))
    });
    gqa_heads.sort_by(|a, b| {
        a.layer_index
            .cmp(&b.layer_index)
            .then_with(|| a.tensor_name.cmp(&b.tensor_name))
    });

    let (summary, layers) = summarize_metrics(&metrics, base_only.len(), cand_only.len());
    let gate = evaluate_gate(&summary, cfg);
    let gqa_layer_count = arch
        .layer_groups
        .iter()
        .filter(|g| g.attention_type == "gqa")
        .map(|g| g.count)
        .sum();

    Ok(DiffReport {
        schema: DIFF_REPORT_SCHEMA.to_string(),
        mode: "full_diff".to_string(),
        base_path: Some(base.root_path.display().to_string()),
        candidate_path: cand.root_path.display().to_string(),
        config: cfg.clone(),
        architecture: arch,
        summary,
        gate,
        layers,
        gmt_hybrid: GmtHybridReport {
            gqa_layer_count,
            gqa_heads,
            dora_layers: Vec::new(),
            moe_routers,
            gated_deltanet_gram: deltanet_gram,
            double_width_gated_q: double_q_splits,
            gemma_k_eq_v_layers: k_eq_v_status.into_values().collect(),
        },
        tensors: metrics,
        base_only_tensors: base_only,
        candidate_only_tensors: cand_only,
        quant_scheme,
        diagnostic_notes,
        mechanistic: None,
    })
}

/// Inspect a standalone LoRA adapter or single checkpoint without requiring a base checkpoint.
pub fn inspect_artifact(path: &Path, cfg: &DiffConfig) -> Result<DiffReport, SchlierenError> {
    let idx = CheckpointIndex::open(path)?;
    if idx.kind == CheckpointKind::LoraAdapter {
        return analyze_lora_diff(None, &idx, cfg);
    }
    if idx.kind == CheckpointKind::TinyLora {
        return inspect_tinylora(&idx, cfg);
    }

    let arch = detect_architecture(idx.config_json.as_ref(), &idx.tensor_shapes);
    let mut reader = idx.reader();
    let names: Vec<String> = idx.tensor_to_shard.keys().cloned().collect();
    let mut metrics = Vec::with_capacity(names.len());
    let mut skipped_quant = 0_usize;
    let mut diagnostic_notes = Vec::new();
    for name in names {
        let (shape, vals) = match reader.read_tensor_f64(&name) {
            Ok(pair) => pair,
            Err(SchlierenError::UnsupportedDtype { .. }) if idx.quant_scheme.is_some() => {
                skipped_quant += 1;
                continue;
            }
            Err(err) => return Err(err),
        };
        let (rows, cols) = matrix_dims_for_shape(&shape);
        let svd = top_k_singular_values_dense(&vals, rows, cols, cfg.top_k);
        let (layer_index, module) = parse_layer_and_module(&name);
        let layer_group = layer_group_for_index(&arch, layer_index, &module);
        metrics.push(TensorDiffMetric {
            name,
            layer_index,
            module,
            layer_group,
            shape,
            num_params: vals.len(),
            frobenius_norm: svd.frobenius_norm,
            relative_frobenius_norm: None,
            spectral_norm: svd.spectral_norm,
            top_singular_values: svd.top_singular_values,
            top1_energy_ratio: svd.top1_energy_ratio,
            top3_energy_ratio: svd.top3_energy_ratio,
            stable_rank: svd.stable_rank,
            cosine_similarity: None,
            intruder_score: None,
        });
    }
    if skipped_quant > 0 {
        diagnostic_notes.push(format!(
            "skipped {skipped_quant} pre-quantized ({}) tensor(s) with non-float storage dtype",
            idx.quant_scheme.as_deref().unwrap_or("unknown")
        ));
    }
    metrics.sort_by(|a, b| {
        b.spectral_norm
            .total_cmp(&a.spectral_norm)
            .then_with(|| a.name.cmp(&b.name))
    });
    let (summary, layers) = summarize_metrics(&metrics, 0, 0);
    let gate = evaluate_gate(&summary, cfg);
    let gqa_layer_count = arch
        .layer_groups
        .iter()
        .filter(|g| g.attention_type == "gqa")
        .map(|g| g.count)
        .sum();
    Ok(DiffReport {
        schema: DIFF_REPORT_SCHEMA.to_string(),
        mode: "inspect".to_string(),
        base_path: None,
        candidate_path: idx.root_path.display().to_string(),
        config: cfg.clone(),
        architecture: arch,
        summary,
        gate,
        layers,
        gmt_hybrid: GmtHybridReport {
            gqa_layer_count,
            ..Default::default()
        },
        tensors: metrics,
        base_only_tensors: Vec::new(),
        candidate_only_tensors: Vec::new(),
        quant_scheme: idx.quant_scheme.clone(),
        diagnostic_notes,
        mechanistic: None,
    })
}

/// Canonical JSON schema tag for `MergeVerificationReport`.
pub const MERGE_VERIFY_SCHEMA: &str = "schlieren-merge-verify-v1";

/// Per-tensor mismatch recorded by `verify_lora_merge`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TensorMergeMismatch {
    /// Target tensor name in the base / merged checkpoint.
    pub tensor: String,
    /// Maximum absolute elementwise error `max |W_merged - (W_base + scale * B @ A)|`.
    pub max_abs_error: f64,
    /// Root-mean-square elementwise error.
    pub rmse: f64,
    /// Relative Frobenius discrepancy `||residual||_F / (||W_merged||_F + 1e-12)`.
    pub relative_frob_error: f64,
}

/// Numerical verification report comparing a merged checkpoint against `W_base + scale * B @ A`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MergeVerificationReport {
    /// Schema tag (`schlieren-merge-verify-v1`).
    pub schema: String,
    /// Base checkpoint path.
    pub base_path: String,
    /// LoRA adapter path.
    pub adapter_path: String,
    /// Merged checkpoint path.
    pub merged_path: String,
    /// Maximum allowed elementwise absolute error.
    pub tolerance: f64,
    /// Number of LoRA-adapted tensors checked.
    pub adapted_tensors_checked: usize,
    /// Number of unadapted shared tensors checked for zero drift.
    pub untouched_tensors_checked: usize,
    /// Maximum absolute error across all adapted tensors.
    pub max_abs_error: f64,
    /// Maximum relative Frobenius error across adapted tensors.
    pub max_relative_frob_error: f64,
    /// Maximum absolute drift across unadapted tensors.
    pub untouched_max_drift: f64,
    /// Adapted tensors exceeding `tolerance` (or missing in base/merged).
    pub mismatches: Vec<TensorMergeMismatch>,
    /// Unadapted tensors whose drift exceeded `tolerance`.
    pub untouched_drift_tensors: Vec<TensorMergeMismatch>,
    /// Adapted tensors missing from `base` or `merged`.
    pub missing_tensors: Vec<String>,
    /// Fail-closed verification verdict (`true` iff all mismatches, drift, and missing lists are empty).
    pub passed: bool,
}

/// Verify that `merged_path` equals `base_path + scale * B @ A` within `tolerance`.
pub fn verify_lora_merge(
    base_path: &Path,
    adapter_path: &Path,
    merged_path: &Path,
    tolerance: f64,
) -> Result<MergeVerificationReport, SchlierenError> {
    if !tolerance.is_finite() || tolerance <= 0.0 {
        return Err(SchlierenError::InvalidInput(
            "tolerance must be positive and finite".into(),
        ));
    }
    let base = CheckpointIndex::open(base_path)?;
    let lora = CheckpointIndex::open(adapter_path)?;
    let merged = CheckpointIndex::open(merged_path)?;
    if lora.kind != CheckpointKind::LoraAdapter {
        return Err(SchlierenError::InvalidInput(format!(
            "{} is not a LoRA adapter",
            adapter_path.display()
        )));
    }

    #[derive(Default)]
    struct Keys {
        a: Option<String>,
        b: Option<String>,
    }
    let mut pairs: BTreeMap<String, Keys> = BTreeMap::new();
    for key in lora.tensor_to_shard.keys() {
        if let Some((prefix, kind)) = strip_lora_weight_suffix(key) {
            let entry = pairs.entry(prefix).or_default();
            match kind {
                "A" => entry.a = Some(key.clone()),
                "B" => entry.b = Some(key.clone()),
                _ => {}
            }
        }
    }
    if pairs.is_empty() {
        return Err(SchlierenError::InvalidInput(format!(
            "no paired lora_A/lora_B tensors found in {}",
            adapter_path.display()
        )));
    }

    let scale = lora.lora_config.as_ref().map_or(1.0, |c| c.scale());
    let mut base_reader = base.reader();
    let mut lora_reader = lora.reader();
    let mut merged_reader = merged.reader();

    let mut adapted_checked = 0_usize;
    let mut adapted_targets = BTreeSet::new();
    let mut mismatches = Vec::new();
    let mut missing_tensors = Vec::new();
    let mut max_abs_err = 0.0_f64;
    let mut max_rel_err = 0.0_f64;

    for (prefix, keys) in pairs {
        let (Some(a_key), Some(b_key)) = (keys.a, keys.b) else {
            return Err(SchlierenError::InvalidInput(format!(
                "unpaired LoRA module '{prefix}'"
            )));
        };
        let Some(base_key) = resolve_base_key_for_lora(&base, &prefix) else {
            missing_tensors.push(prefix);
            continue;
        };
        if !merged.tensor_shapes.contains_key(&base_key) {
            missing_tensors.push(base_key);
            continue;
        }
        adapted_targets.insert(base_key.clone());

        let (a_shape, a_vals) = lora_reader.read_tensor_f64(&a_key)?;
        let (b_shape, b_vals) = lora_reader.read_tensor_f64(&b_key)?;
        let (base_shape, base_vals) = base_reader.read_tensor_f64(&base_key)?;
        let (merged_shape, merged_vals) = merged_reader.read_tensor_f64(&base_key)?;

        if a_shape.len() != 2 || b_shape.len() != 2 || b_shape[1] != a_shape[0] {
            return Err(SchlierenError::ShapeMismatch {
                tensor: prefix,
                base: b_shape,
                candidate: a_shape,
            });
        }
        let m = b_shape[0];
        let r = b_shape[1];
        let n = a_shape[1];
        if base_shape != [m, n] || merged_shape != [m, n] {
            return Err(SchlierenError::ShapeMismatch {
                tensor: base_key,
                base: base_shape,
                candidate: merged_shape,
            });
        }

        let delta = matmul(&b_vals, &a_vals, m, r, n);
        let mut sq_err = 0.0_f64;
        let mut tensor_max = 0.0_f64;
        for i in 0..base_vals.len() {
            let expected = base_vals[i] + scale * delta[i];
            let diff = (merged_vals[i] - expected).abs();
            tensor_max = tensor_max.max(diff);
            sq_err += diff * diff;
        }
        let rmse = (sq_err / (base_vals.len() as f64)).sqrt();
        let merged_frob = frobenius_norm(&merged_vals);
        let rel_err = sq_err.sqrt() / (merged_frob + 1e-12);

        max_abs_err = max_abs_err.max(tensor_max);
        max_rel_err = max_rel_err.max(rel_err);
        adapted_checked += 1;

        if tensor_max > tolerance {
            mismatches.push(TensorMergeMismatch {
                tensor: base_key,
                max_abs_error: tensor_max,
                rmse,
                relative_frob_error: rel_err,
            });
        }
    }

    let mut untouched_checked = 0_usize;
    let mut untouched_max_drift = 0.0_f64;
    let mut untouched_drift_tensors = Vec::new();
    for (name, b_shape) in &base.tensor_shapes {
        if adapted_targets.contains(name) {
            continue;
        }
        if !merged.tensor_shapes.contains_key(name) {
            missing_tensors.push(name.clone());
            continue;
        }
        let (_, b_vals) = base_reader.read_tensor_f64(name)?;
        let (m_shape, m_vals) = merged_reader.read_tensor_f64(name)?;
        if &m_shape != b_shape {
            return Err(SchlierenError::ShapeMismatch {
                tensor: name.clone(),
                base: b_shape.clone(),
                candidate: m_shape,
            });
        }
        let mut sq_err = 0.0_f64;
        let mut t_max = 0.0_f64;
        for (&bv, &mv) in b_vals.iter().zip(m_vals.iter()) {
            let d = (mv - bv).abs();
            t_max = t_max.max(d);
            sq_err += d * d;
        }
        untouched_max_drift = untouched_max_drift.max(t_max);
        untouched_checked += 1;
        if t_max > tolerance {
            let rmse = (sq_err / (b_vals.len().max(1) as f64)).sqrt();
            let rel = sq_err.sqrt() / (frobenius_norm(&m_vals) + 1e-12);
            untouched_drift_tensors.push(TensorMergeMismatch {
                tensor: name.clone(),
                max_abs_error: t_max,
                rmse,
                relative_frob_error: rel,
            });
        }
    }

    let passed =
        mismatches.is_empty() && untouched_drift_tensors.is_empty() && missing_tensors.is_empty();
    Ok(MergeVerificationReport {
        schema: MERGE_VERIFY_SCHEMA.to_string(),
        base_path: base_path.display().to_string(),
        adapter_path: adapter_path.display().to_string(),
        merged_path: merged_path.display().to_string(),
        tolerance,
        adapted_tensors_checked: adapted_checked,
        untouched_tensors_checked: untouched_checked,
        max_abs_error: max_abs_err,
        max_relative_frob_error: max_rel_err,
        untouched_max_drift,
        mismatches,
        untouched_drift_tensors,
        missing_tensors,
        passed,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::{Dtype, serialize_to_file, tensor::TensorView};
    use std::fs;
    use tempfile::tempdir;

    fn write_f32_safetensors(path: &Path, items: Vec<(&str, Vec<usize>, Vec<f32>)>) {
        let raw_bufs: Vec<(String, Vec<usize>, Vec<u8>)> = items
            .into_iter()
            .map(|(name, shape, vals)| {
                let mut bytes = Vec::with_capacity(vals.len() * 4);
                for v in vals {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
                (name.to_string(), shape, bytes)
            })
            .collect();
        let views: Vec<(&str, TensorView<'_>)> = raw_bufs
            .iter()
            .map(|(name, shape, bytes)| {
                (
                    name.as_str(),
                    TensorView::new(Dtype::F32, shape.clone(), bytes).unwrap(),
                )
            })
            .collect();
        serialize_to_file(views, None, path).unwrap();
    }

    #[test]
    fn full_diff_and_lora_inspect_roundtrip() {
        let dir = tempdir().unwrap();
        let base_dir = dir.path().join("base");
        let cand_dir = dir.path().join("cand");
        let lora_dir = dir.path().join("lora");
        fs::create_dir_all(&base_dir).unwrap();
        fs::create_dir_all(&cand_dir).unwrap();
        fs::create_dir_all(&lora_dir).unwrap();

        let cfg = serde_json::json!({
            "model_type": "qwen3_8_hybrid",
            "num_hidden_layers": 2,
            "hidden_size": 4,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 2,
            "layer_types": ["linear_attention", "full_attention"]
        });
        fs::write(base_dir.join("config.json"), cfg.to_string()).unwrap();
        fs::write(cand_dir.join("config.json"), cfg.to_string()).unwrap();

        let base_q = vec![1.0_f32, 0.0, 0.0, 1.0, 0.5, -0.5, 0.5, 0.5];
        let base_k = vec![0.0_f32, 1.0, -1.0, 0.0, 0.25, 0.25, -0.25, 0.25];
        // Rotate layer 0 by 90 degrees (an orthogonal transform in O(2)) so Gram drift stays ~0.
        let cand_q = vec![0.0_f32, -1.0, 1.0, 0.0, -0.5, -0.5, 0.5, -0.5];
        let cand_k = vec![-1.0_f32, 0.0, 0.0, 1.0, -0.25, 0.25, 0.25, 0.25];

        let l1_q_base = vec![0.0_f32; 32]; // 8 x 4 double-width gated q_proj
        let mut l1_q_cand = vec![0.0_f32; 32];
        l1_q_cand[0] = 0.04; // Q block
        l1_q_cand[8] = 0.08; // Gate block (head 0 gate starts at row 2*hd? hd=2 => row 2)

        write_f32_safetensors(
            &base_dir.join("model.safetensors"),
            vec![
                (
                    "model.layers.0.linear_attn.q_proj.weight",
                    vec![2, 4],
                    base_q,
                ),
                (
                    "model.layers.0.linear_attn.k_proj.weight",
                    vec![2, 4],
                    base_k,
                ),
                (
                    "model.layers.1.self_attn.q_proj.weight",
                    vec![8, 4],
                    l1_q_base,
                ),
                (
                    "model.layers.1.self_attn.o_proj.weight",
                    vec![4, 4],
                    vec![1.0_f32; 16],
                ),
            ],
        );
        write_f32_safetensors(
            &cand_dir.join("model.safetensors"),
            vec![
                (
                    "model.layers.0.linear_attn.q_proj.weight",
                    vec![2, 4],
                    cand_q,
                ),
                (
                    "model.layers.0.linear_attn.k_proj.weight",
                    vec![2, 4],
                    cand_k,
                ),
                (
                    "model.layers.1.self_attn.q_proj.weight",
                    vec![8, 4],
                    l1_q_cand,
                ),
                (
                    "model.layers.1.self_attn.o_proj.weight",
                    vec![4, 4],
                    vec![1.0_f32; 16],
                ),
            ],
        );

        let report = diff_checkpoints(&base_dir, &cand_dir, &DiffConfig::default()).unwrap();
        assert_eq!(report.summary.tensor_count, 4);
        assert_eq!(report.gmt_hybrid.gated_deltanet_gram.len(), 1);
        assert!(!report.gmt_hybrid.double_width_gated_q.is_empty());

        // Also test standalone LoRA inspect.
        fs::write(
            lora_dir.join("adapter_config.json"),
            r#"{"r": 2, "lora_alpha": 4.0, "use_rslora": false}"#,
        )
        .unwrap();
        write_f32_safetensors(
            &lora_dir.join("adapter_model.safetensors"),
            vec![
                (
                    "base_model.model.model.layers.1.self_attn.q_proj.lora_A.weight",
                    vec![2, 4],
                    vec![0.1, 0.0, 0.0, 0.0, 0.0, 0.2, 0.0, 0.0],
                ),
                (
                    "base_model.model.model.layers.1.self_attn.q_proj.lora_B.weight",
                    vec![4, 2],
                    vec![0.5, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0],
                ),
            ],
        );
        let lora_rep = inspect_artifact(&lora_dir, &DiffConfig::default()).unwrap();
        assert_eq!(lora_rep.mode, "inspect");
        assert!((lora_rep.summary.max_spectral_norm - 0.2).abs() < 1e-6);
        assert!(lora_rep.summary.min_stable_rank > 1.1);
    }

    #[test]
    fn sharded_parallel_gqa_rslora_gemma_k_eq_v_tinylora_and_mech_attach() {
        let dir = tempdir().unwrap();
        let base_s = dir.path().join("base_sharded");
        let cand_s = dir.path().join("cand_sharded");
        let rslora_dir = dir.path().join("rslora");
        let tiny_dir = dir.path().join("tinylora");
        fs::create_dir_all(&base_s).unwrap();
        fs::create_dir_all(&cand_s).unwrap();
        fs::create_dir_all(&rslora_dir).unwrap();
        fs::create_dir_all(&tiny_dir).unwrap();

        let gqa_cfg = serde_json::json!({
            "model_type": "qwen3",
            "num_hidden_layers": 2,
            "hidden_size": 4,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 2
        });
        fs::write(base_s.join("config.json"), gqa_cfg.to_string()).unwrap();
        fs::write(cand_s.join("config.json"), gqa_cfg.to_string()).unwrap();

        write_f32_safetensors(
            &base_s.join("model-00001-of-00002.safetensors"),
            vec![
                (
                    "model.layers.0.self_attn.q_proj.weight",
                    vec![4, 4],
                    vec![1.0_f32; 16],
                ),
                (
                    "model.layers.0.self_attn.k_proj.weight",
                    vec![4, 4],
                    vec![1.0_f32; 16],
                ),
                (
                    "model.layers.0.self_attn.v_proj.weight",
                    vec![4, 4],
                    vec![1.0_f32; 16],
                ),
                (
                    "model.layers.0.self_attn.o_proj.weight",
                    vec![4, 4],
                    vec![1.0_f32; 16],
                ),
            ],
        );
        write_f32_safetensors(
            &base_s.join("model-00002-of-00002.safetensors"),
            vec![
                (
                    "model.layers.1.self_attn.q_proj.weight",
                    vec![4, 4],
                    vec![1.0_f32; 16],
                ),
                (
                    "model.layers.1.self_attn.k_proj.weight",
                    vec![4, 4],
                    vec![1.0_f32; 16],
                ),
                (
                    "model.layers.1.mlp.gate_proj.weight",
                    vec![4, 4],
                    vec![1.0_f32; 16],
                ),
                (
                    "model.layers.1.mlp.up_proj.weight",
                    vec![4, 4],
                    vec![1.0_f32; 16],
                ),
            ],
        );
        let idx_json = serde_json::json!({
            "weight_map": {
                "model.layers.0.self_attn.q_proj.weight": "model-00001-of-00002.safetensors",
                "model.layers.0.self_attn.k_proj.weight": "model-00001-of-00002.safetensors",
                "model.layers.0.self_attn.v_proj.weight": "model-00001-of-00002.safetensors",
                "model.layers.0.self_attn.o_proj.weight": "model-00001-of-00002.safetensors",
                "model.layers.1.self_attn.q_proj.weight": "model-00002-of-00002.safetensors",
                "model.layers.1.self_attn.k_proj.weight": "model-00002-of-00002.safetensors",
                "model.layers.1.mlp.gate_proj.weight": "model-00002-of-00002.safetensors",
                "model.layers.1.mlp.up_proj.weight": "model-00002-of-00002.safetensors"
            }
        });
        fs::write(
            base_s.join("model.safetensors.index.json"),
            idx_json.to_string(),
        )
        .unwrap();

        let mut q0 = vec![1.0_f32; 16];
        q0[0] = 1.25;
        write_f32_safetensors(
            &cand_s.join("model-00001-of-00002.safetensors"),
            vec![
                ("model.layers.0.self_attn.q_proj.weight", vec![4, 4], q0),
                (
                    "model.layers.0.self_attn.k_proj.weight",
                    vec![4, 4],
                    vec![1.0_f32; 16],
                ),
                (
                    "model.layers.0.self_attn.v_proj.weight",
                    vec![4, 4],
                    vec![1.0_f32; 16],
                ),
                (
                    "model.layers.0.self_attn.o_proj.weight",
                    vec![4, 4],
                    vec![1.0_f32; 16],
                ),
            ],
        );
        write_f32_safetensors(
            &cand_s.join("model-00002-of-00002.safetensors"),
            vec![
                (
                    "model.layers.1.self_attn.q_proj.weight",
                    vec![4, 4],
                    vec![1.0_f32; 16],
                ),
                (
                    "model.layers.1.self_attn.k_proj.weight",
                    vec![4, 4],
                    vec![1.0_f32; 16],
                ),
                (
                    "model.layers.1.mlp.gate_proj.weight",
                    vec![4, 4],
                    vec![1.0_f32; 16],
                ),
                (
                    "model.layers.1.mlp.up_proj.weight",
                    vec![4, 4],
                    vec![1.0_f32; 16],
                ),
            ],
        );
        fs::write(
            cand_s.join("model.safetensors.index.json"),
            idx_json.to_string(),
        )
        .unwrap();

        let mut rep = diff_checkpoints(&base_s, &cand_s, &DiffConfig::default()).unwrap();
        assert_eq!(rep.summary.tensor_count, 8);
        assert!(!rep.gmt_hybrid.gqa_heads.is_empty());
        assert!(!rep.gmt_hybrid.gemma_k_eq_v_layers.is_empty());

        fs::write(
            rslora_dir.join("adapter_config.json"),
            r#"{"r": 4, "lora_alpha": 4.0, "use_rslora": true}"#,
        )
        .unwrap();
        let mut a_rs = vec![0.0_f32; 16];
        a_rs[0] = 0.05;
        let mut b_rs = vec![0.0_f32; 16];
        b_rs[0] = 1.0;
        write_f32_safetensors(
            &rslora_dir.join("adapter_model.safetensors"),
            vec![
                (
                    "model.layers.0.self_attn.q_proj.lora_A.weight",
                    vec![4, 4],
                    a_rs,
                ),
                (
                    "model.layers.0.self_attn.q_proj.lora_B.weight",
                    vec![4, 4],
                    b_rs,
                ),
            ],
        );
        let rs_rep = diff_checkpoints(&base_s, &rslora_dir, &DiffConfig::default()).unwrap();
        assert_eq!(rs_rep.mode, "lora_diff");
        assert!((rs_rep.summary.max_spectral_norm - 0.1).abs() < 1e-6);
        assert!(rs_rep.tensors[0].relative_frobenius_norm.is_some());

        fs::write(tiny_dir.join("tinylora.json"), r#"{"v": [0.03, 0.04]}"#).unwrap();
        let tiny_rep = inspect_artifact(&tiny_dir, &DiffConfig::default()).unwrap();
        assert!((tiny_rep.summary.max_spectral_norm - 0.05).abs() < 1e-6);

        attach_mechanistic_audit(
            &mut rep,
            MechanisticAuditReport {
                eap_ig: Some(EapIgResult {
                    ig_steps: 5,
                    circuit_performance_ratio: 0.91,
                    cpr_threshold: 0.98,
                    preserved_edges: 9,
                    total_edges: 12,
                    jumprelu_clt_l0: 14.5,
                    bilinear_qk_max_drift: 0.012,
                    causal_patching: Some(true),
                    passed: false,
                }),
                ..Default::default()
            },
        );
        assert!(!rep.gate.passed);
        assert!(rep.gate.violations.iter().any(|v| v.contains("eap_ig")));
    }

    #[test]
    fn dora_and_moe_router_specialization_metrics() {
        let dir = tempdir().unwrap();
        let dora_dir = dir.path().join("dora");
        let base_moe = dir.path().join("base_moe");
        let cand_moe = dir.path().join("cand_moe");
        fs::create_dir_all(&dora_dir).unwrap();
        fs::create_dir_all(&base_moe).unwrap();
        fs::create_dir_all(&cand_moe).unwrap();

        write_f32_safetensors(
            &dora_dir.join("adapter_model.safetensors"),
            vec![
                (
                    "model.layers.0.self_attn.q_proj.lora_A.weight",
                    vec![2, 4],
                    vec![0.1, 0.0, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0],
                ),
                (
                    "model.layers.0.self_attn.q_proj.lora_B.weight",
                    vec![4, 2],
                    vec![0.5, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0],
                ),
                (
                    "model.layers.0.self_attn.q_proj.lora_magnitude_vector",
                    vec![4],
                    vec![1.0, 1.0, 1.0, 1.0],
                ),
            ],
        );
        let dora_rep = inspect_artifact(&dora_dir, &DiffConfig::default()).unwrap();
        assert_eq!(dora_rep.gmt_hybrid.dora_layers.len(), 1);
        assert!((dora_rep.gmt_hybrid.dora_layers[0].magnitude_delta_l2 - 2.0).abs() < 1e-6);

        write_f32_safetensors(
            &base_moe.join("model.safetensors"),
            vec![
                (
                    "model.layers.0.block_sparse_moe.gate.weight",
                    vec![4, 4],
                    vec![1.0_f32; 16],
                ),
                (
                    "model.layers.0.block_sparse_moe.experts.0.w1.weight",
                    vec![4, 4],
                    vec![0.0_f32; 16],
                ),
                (
                    "model.layers.0.block_sparse_moe.experts.1.w1.weight",
                    vec![4, 4],
                    vec![0.0_f32; 16],
                ),
            ],
        );
        let mut r_cand = vec![1.0_f32; 16];
        r_cand[0] = -1.0;
        write_f32_safetensors(
            &cand_moe.join("model.safetensors"),
            vec![
                (
                    "model.layers.0.block_sparse_moe.gate.weight",
                    vec![4, 4],
                    r_cand,
                ),
                (
                    "model.layers.0.block_sparse_moe.experts.0.w1.weight",
                    vec![4, 4],
                    vec![0.2_f32; 16],
                ),
                (
                    "model.layers.0.block_sparse_moe.experts.1.w1.weight",
                    vec![4, 4],
                    vec![0.0_f32; 16],
                ),
            ],
        );
        let moe_rep = diff_checkpoints(&base_moe, &cand_moe, &DiffConfig::default()).unwrap();
        assert_eq!(moe_rep.gmt_hybrid.moe_routers.len(), 1);
        assert_eq!(moe_rep.gmt_hybrid.moe_routers[0].num_experts, 4);
        assert!(moe_rep.gmt_hybrid.moe_routers[0].expert_frob_cv > 0.5);
    }

    #[test]
    fn verify_lora_merge_detects_exact_and_corrupted_merges() {
        let dir = tempdir().unwrap();
        let base_dir = dir.path().join("base");
        let lora_dir = dir.path().join("lora");
        let good_merged = dir.path().join("good_merged");
        let bad_merged = dir.path().join("bad_merged");
        for p in [&base_dir, &lora_dir, &good_merged, &bad_merged] {
            fs::create_dir_all(p).unwrap();
        }

        let base_q = vec![1.0_f32, 0.0, 0.0, 1.0, 0.5, -0.5, 0.25, 0.75];
        let base_norm = vec![1.0_f32, 1.0];
        write_f32_safetensors(
            &base_dir.join("model.safetensors"),
            vec![
                (
                    "model.layers.0.self_attn.q_proj.weight",
                    vec![2, 4],
                    base_q.clone(),
                ),
                (
                    "model.layers.0.input_layernorm.weight",
                    vec![2],
                    base_norm.clone(),
                ),
            ],
        );

        fs::write(
            lora_dir.join("adapter_config.json"),
            r#"{"r": 2, "lora_alpha": 4.0, "use_rslora": false}"#,
        )
        .unwrap();
        let a_mat = vec![0.1_f32, 0.2, 0.0, -0.1, 0.0, 0.1, 0.2, 0.0];
        let b_mat = vec![0.5_f32, 0.0, 0.0, -0.5];
        write_f32_safetensors(
            &lora_dir.join("adapter_model.safetensors"),
            vec![
                (
                    "model.layers.0.self_attn.q_proj.lora_A.weight",
                    vec![2, 4],
                    a_mat.clone(),
                ),
                (
                    "model.layers.0.self_attn.q_proj.lora_B.weight",
                    vec![2, 2],
                    b_mat.clone(),
                ),
            ],
        );

        let mut expected_q = vec![0.0_f32; 8];
        for r in 0..2 {
            for c in 0..4 {
                let mut acc = 0.0_f32;
                for k in 0..2 {
                    acc += b_mat[r * 2 + k] * a_mat[k * 4 + c];
                }
                expected_q[r * 4 + c] = base_q[r * 4 + c] + 2.0 * acc;
            }
        }
        write_f32_safetensors(
            &good_merged.join("model.safetensors"),
            vec![
                (
                    "model.layers.0.self_attn.q_proj.weight",
                    vec![2, 4],
                    expected_q.clone(),
                ),
                (
                    "model.layers.0.input_layernorm.weight",
                    vec![2],
                    base_norm.clone(),
                ),
            ],
        );
        let ok = verify_lora_merge(&base_dir, &lora_dir, &good_merged, 1e-5).unwrap();
        assert!(ok.passed);
        assert_eq!(ok.adapted_tensors_checked, 1);
        assert_eq!(ok.untouched_tensors_checked, 1);
        assert!(ok.max_abs_error < 1e-6);

        let mut corrupted_q = expected_q;
        corrupted_q[0] += 0.05;
        let mut drifted_norm = base_norm;
        drifted_norm[0] += 0.02;
        write_f32_safetensors(
            &bad_merged.join("model.safetensors"),
            vec![
                (
                    "model.layers.0.self_attn.q_proj.weight",
                    vec![2, 4],
                    corrupted_q,
                ),
                (
                    "model.layers.0.input_layernorm.weight",
                    vec![2],
                    drifted_norm,
                ),
            ],
        );
        let bad = verify_lora_merge(&base_dir, &lora_dir, &bad_merged, 1e-5).unwrap();
        assert!(!bad.passed);
        assert_eq!(bad.mismatches.len(), 1);
        assert_eq!(bad.untouched_drift_tensors.len(), 1);
    }

    #[test]
    fn gemma4_clippable_linear_lora_matching_and_merge_verify() {
        let dir = tempdir().unwrap();
        let base_wrapped = dir.path().join("base_wrapped");
        let base_plain = dir.path().join("base_plain");
        let lora_wrapped = dir.path().join("lora_wrapped");
        let lora_plain = dir.path().join("lora_plain");
        let merged_wrapped = dir.path().join("merged_wrapped");
        for p in [
            &base_wrapped,
            &base_plain,
            &lora_wrapped,
            &lora_plain,
            &merged_wrapped,
        ] {
            fs::create_dir_all(p).unwrap();
        }

        let base_q = vec![1.0_f32, 0.0, 0.0, 1.0, 0.5, -0.5, 0.25, 0.75];
        write_f32_safetensors(
            &base_wrapped.join("model.safetensors"),
            vec![(
                "model.layers.0.self_attn.q_proj.linear.weight",
                vec![2, 4],
                base_q.clone(),
            )],
        );
        write_f32_safetensors(
            &base_plain.join("model.safetensors"),
            vec![(
                "model.layers.0.self_attn.q_proj.weight",
                vec![2, 4],
                base_q.clone(),
            )],
        );

        let a_mat = vec![0.1_f32, 0.2, 0.0, -0.1, 0.0, 0.1, 0.2, 0.0];
        let b_mat = vec![0.5_f32, 0.0, 0.0, -0.5];
        for (d, key_prefix) in [
            (
                &lora_wrapped,
                "base_model.model.model.layers.0.self_attn.q_proj.linear",
            ),
            (
                &lora_plain,
                "base_model.model.model.layers.0.self_attn.q_proj",
            ),
        ] {
            fs::write(
                d.join("adapter_config.json"),
                r#"{"r": 2, "lora_alpha": 4.0, "use_rslora": false}"#,
            )
            .unwrap();
            write_f32_safetensors(
                &d.join("adapter_model.safetensors"),
                vec![
                    (
                        &format!("{key_prefix}.lora_A.weight"),
                        vec![2, 4],
                        a_mat.clone(),
                    ),
                    (
                        &format!("{key_prefix}.lora_B.weight"),
                        vec![2, 2],
                        b_mat.clone(),
                    ),
                ],
            );
        }

        // Cross-match all combinations: wrapped->wrapped, wrapped->plain, plain->wrapped.
        for (b, l) in [
            (&base_wrapped, &lora_wrapped),
            (&base_plain, &lora_wrapped),
            (&base_wrapped, &lora_plain),
        ] {
            let rep = diff_checkpoints(b, l, &DiffConfig::default()).unwrap();
            assert_eq!(rep.mode, "lora_diff");
            assert_eq!(rep.tensors.len(), 1);
            assert_eq!(rep.tensors[0].module, "self_attn.q_proj");
            assert!(rep.tensors[0].relative_frobenius_norm.is_some());
            assert!(rep.tensors[0].intruder_score.is_some());
        }

        let mut expected_q = vec![0.0_f32; 8];
        for r in 0..2 {
            for c in 0..4 {
                let mut acc = 0.0_f32;
                for k in 0..2 {
                    acc += b_mat[r * 2 + k] * a_mat[k * 4 + c];
                }
                expected_q[r * 4 + c] = base_q[r * 4 + c] + 2.0 * acc;
            }
        }
        write_f32_safetensors(
            &merged_wrapped.join("model.safetensors"),
            vec![(
                "model.layers.0.self_attn.q_proj.linear.weight",
                vec![2, 4],
                expected_q,
            )],
        );
        let ok = verify_lora_merge(&base_wrapped, &lora_wrapped, &merged_wrapped, 1e-5).unwrap();
        assert!(ok.passed);
        assert_eq!(ok.adapted_tensors_checked, 1);
    }

    #[test]
    fn prequantized_mxfp4_and_modelopt_inspection_and_lora_diff() {
        let dir = tempdir().unwrap();
        let mxfp4_dir = dir.path().join("mxfp4_base");
        let mxfp4_cand = dir.path().join("mxfp4_cand");
        let modelopt_dir = dir.path().join("modelopt_base");
        let lora_dir = dir.path().join("lora");
        for p in [&mxfp4_dir, &mxfp4_cand, &modelopt_dir, &lora_dir] {
            fs::create_dir_all(p).unwrap();
        }

        // mxfp4 base with U8 .blocks/.scales + one F32 attention weight.
        let blocks = vec![1_u8; 8];
        let scales = vec![127_u8; 2];
        let attn_base = [1.0_f32; 16];
        let attn_base_bytes: Vec<u8> = attn_base.iter().flat_map(|v| v.to_le_bytes()).collect();
        let attn_cand: Vec<f32> = (0..16).map(|i| if i == 0 { 1.5 } else { 1.0 }).collect();
        let attn_cand_bytes: Vec<u8> = attn_cand.iter().flat_map(|v| v.to_le_bytes()).collect();
        serialize_to_file(
            vec![
                (
                    "model.layers.0.mlp.experts.0.gate_proj.blocks",
                    TensorView::new(Dtype::U8, vec![2, 4], &blocks).unwrap(),
                ),
                (
                    "model.layers.0.mlp.experts.0.gate_proj.scales",
                    TensorView::new(Dtype::U8, vec![2], &scales).unwrap(),
                ),
                (
                    "model.layers.0.self_attn.q_proj.weight",
                    TensorView::new(Dtype::F32, vec![4, 4], &attn_base_bytes).unwrap(),
                ),
            ],
            None,
            &mxfp4_dir.join("model.safetensors"),
        )
        .unwrap();
        serialize_to_file(
            vec![
                (
                    "model.layers.0.mlp.experts.0.gate_proj.blocks",
                    TensorView::new(Dtype::U8, vec![2, 4], &blocks).unwrap(),
                ),
                (
                    "model.layers.0.mlp.experts.0.gate_proj.scales",
                    TensorView::new(Dtype::U8, vec![2], &scales).unwrap(),
                ),
                (
                    "model.layers.0.self_attn.q_proj.weight",
                    TensorView::new(Dtype::F32, vec![4, 4], &attn_cand_bytes).unwrap(),
                ),
            ],
            None,
            &mxfp4_cand.join("model.safetensors"),
        )
        .unwrap();

        let insp = inspect_artifact(&mxfp4_dir, &DiffConfig::default()).unwrap();
        assert_eq!(insp.quant_scheme.as_deref(), Some("mxfp4"));
        assert_eq!(insp.tensors.len(), 1);
        assert!(insp.diagnostic_notes.iter().any(|n| n.contains("mxfp4")));

        let full = diff_checkpoints(&mxfp4_dir, &mxfp4_cand, &DiffConfig::default()).unwrap();
        assert_eq!(full.quant_scheme.as_deref(), Some("mxfp4"));
        assert_eq!(full.tensors.len(), 1);
        assert!(full.diagnostic_notes.iter().any(|n| n.contains("mxfp4")));

        // modelopt base with packed U8 weight + _quantizer._amax markers.
        let packed_w = vec![0x12_u8; 8]; // shape [4, 2] vs LoRA [4, 4]
        let amax_bytes = 2.0_f32.to_le_bytes().to_vec();
        serialize_to_file(
            vec![
                (
                    "model.layers.0.self_attn.q_proj.weight",
                    TensorView::new(Dtype::U8, vec![4, 2], &packed_w).unwrap(),
                ),
                (
                    "model.layers.0.self_attn.q_proj.weight_quantizer._amax",
                    TensorView::new(Dtype::F32, vec![1], &amax_bytes).unwrap(),
                ),
                (
                    "model.layers.0.self_attn.q_proj.input_quantizer._amax",
                    TensorView::new(Dtype::F32, vec![1], &amax_bytes).unwrap(),
                ),
            ],
            None,
            &modelopt_dir.join("model.safetensors"),
        )
        .unwrap();

        // LoRA targeting both q_proj (packed U8 in modelopt) and experts.0.gate_proj (blocks/scales in mxfp4).
        fs::write(
            lora_dir.join("adapter_config.json"),
            r#"{"r": 2, "lora_alpha": 2.0, "use_rslora": false}"#,
        )
        .unwrap();
        write_f32_safetensors(
            &lora_dir.join("adapter_model.safetensors"),
            vec![
                (
                    "model.layers.0.self_attn.q_proj.lora_A.weight",
                    vec![2, 4],
                    vec![0.1, 0.0, 0.0, 0.0, 0.0, 0.2, 0.0, 0.0],
                ),
                (
                    "model.layers.0.self_attn.q_proj.lora_B.weight",
                    vec![4, 2],
                    vec![0.5, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0],
                ),
                (
                    "model.layers.0.mlp.experts.0.gate_proj.lora_A.weight",
                    vec![2, 4],
                    vec![0.1, 0.0, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0],
                ),
                (
                    "model.layers.0.mlp.experts.0.gate_proj.lora_B.weight",
                    vec![4, 2],
                    vec![0.2, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 0.0],
                ),
            ],
        );

        let mo_rep = diff_checkpoints(&modelopt_dir, &lora_dir, &DiffConfig::default()).unwrap();
        assert_eq!(mo_rep.quant_scheme.as_deref(), Some("modelopt"));
        assert!(
            mo_rep
                .diagnostic_notes
                .iter()
                .any(|n| n.contains("modelopt"))
        );
        assert!(mo_rep.tensors[0].relative_frobenius_norm.is_none());

        let mx_rep = diff_checkpoints(&mxfp4_dir, &lora_dir, &DiffConfig::default()).unwrap();
        assert_eq!(mx_rep.quant_scheme.as_deref(), Some("mxfp4"));
        assert!(mx_rep.diagnostic_notes.iter().any(|n| n.contains("mxfp4")));
        assert_eq!(mx_rep.tensors.len(), 2);
    }

    #[test]
    fn trialproof_schlieren_diff_export_matches_exact_schema() {
        let dir = tempdir().unwrap();
        let base = dir.path().join("base");
        let cand = dir.path().join("cand");
        fs::create_dir_all(&base).unwrap();
        fs::create_dir_all(&cand).unwrap();

        let base_w = vec![1.0_f32; 16];
        let mut cand_w = base_w.clone();
        cand_w[0] += 0.25;
        cand_w[5] += 0.15;
        write_f32_safetensors(
            &base.join("model.safetensors"),
            vec![("model.layers.0.self_attn.q_proj.weight", vec![4, 4], base_w)],
        );
        write_f32_safetensors(
            &cand.join("model.safetensors"),
            vec![("model.layers.0.self_attn.q_proj.weight", vec![4, 4], cand_w)],
        );

        let mut report = diff_checkpoints(&base, &cand, &DiffConfig::default()).unwrap();
        report.tensors[0].intruder_score = Some(0.75);

        let exported =
            report.to_trialproof_schlieren_diff(Some("https://example.org/card.html".into()));
        let val = serde_json::to_value(&exported).unwrap();
        let obj = val.as_object().unwrap();
        assert_eq!(obj.len(), 4);
        assert!(obj.contains_key("stable_rank"));
        assert!(obj.contains_key("intruder_dims"));
        assert!(obj.contains_key("max_singular_ratio"));
        assert!(obj.contains_key("diff_card_url"));
        assert_eq!(val["intruder_dims"], 1);
        assert_eq!(val["diff_card_url"], "https://example.org/card.html");
        assert!(
            (val["stable_rank"].as_f64().unwrap() - report.summary.min_stable_rank).abs() < 1e-12
        );
        assert!(
            (val["max_singular_ratio"].as_f64().unwrap() - report.summary.max_top1_energy_ratio)
                .abs()
                < 1e-12
        );

        let exported_none = report.to_trialproof_schlieren_diff(None);
        let val_none = serde_json::to_value(&exported_none).unwrap();
        assert!(val_none.as_object().unwrap().contains_key("diff_card_url"));
        assert!(val_none["diff_card_url"].is_null());
    }
}
