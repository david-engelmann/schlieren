use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::arch::{ArchitectureProfile, detect_architecture, parse_layer_and_module};
use crate::error::SchlierenError;
use crate::linalg::{
    SvdSummary, bilinear_qk_gram_drift, cosine_similarity, exact_lora_svd, frobenius_norm,
    orthogonal_gram_drift, top_k_singular_values_dense,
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

/// Architecture-aware `GMT-Hybrid` symmetry invariant summary.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct GmtHybridReport {
    /// Count of GQA layers observed.
    pub gqa_layer_count: usize,
    /// `O(d_k)` Gram-invariant metrics for `GatedDeltaNet` layers.
    pub gated_deltanet_gram: Vec<GatedDeltaNetGramMetric>,
    /// Disentangled `(Q, Gate)` metrics for double-width gated `q_proj`.
    pub double_width_gated_q: Vec<GatedQSplitMetric>,
    /// `Gemma 4` shared `k_eq_v` layer records.
    pub gemma_k_eq_v_layers: Vec<GemmaKEqVLayerStatus>,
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
}

/// Threshold gate outcome.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GateVerdict {
    /// `true` if all configured thresholds passed (or none configured).
    pub passed: bool,
    /// Human-readable violation reasons when `passed == false`.
    pub violations: Vec<String>,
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

fn strip_lora_weight_suffix(key: &str) -> Option<(String, bool)> {
    for pattern in [".lora_A.weight", ".lora_A.default.weight"] {
        if let Some(prefix) = key.strip_suffix(pattern) {
            return Some((prefix.to_string(), true));
        }
    }
    for pattern in [".lora_B.weight", ".lora_B.default.weight"] {
        if let Some(prefix) = key.strip_suffix(pattern) {
            return Some((prefix.to_string(), false));
        }
    }
    if key.contains(".lora_A.") {
        return Some((key.replace(".lora_A.", "."), true));
    }
    if key.contains(".lora_B.") {
        return Some((key.replace(".lora_B.", "."), false));
    }
    None
}

fn resolve_base_key_for_lora(base: &CheckpointIndex, prefix: &str) -> Option<String> {
    let candidates = [
        format!("{prefix}.weight"),
        prefix.trim_start_matches("base_model.model.").to_string(),
        format!("{}.weight", prefix.trim_start_matches("base_model.model.")),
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
    let mut pairs: BTreeMap<String, (Option<String>, Option<String>)> = BTreeMap::new();
    for key in lora.tensor_to_shard.keys() {
        if let Some((prefix, is_a)) = strip_lora_weight_suffix(key) {
            let entry = pairs.entry(prefix).or_insert((None, None));
            if is_a {
                entry.0 = Some(key.clone());
            } else {
                entry.1 = Some(key.clone());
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
    let mut gmt = GmtHybridReport {
        gqa_layer_count: arch
            .layer_groups
            .iter()
            .filter(|g| g.attention_type == "gqa")
            .map(|g| g.count)
            .sum(),
        ..Default::default()
    };

    for (prefix, (a_opt, b_opt)) in pairs {
        let (Some(a_key), Some(b_key)) = (a_opt, b_opt) else {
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
        if let (Some(base_idx), Some(br)) = (base_opt, base_reader.as_mut())
            && let Some(base_key) = resolve_base_key_for_lora(base_idx, &prefix)
        {
            let (_, base_vals) = br.read_tensor_f64(&base_key)?;
            let base_frob = frobenius_norm(&base_vals);
            if base_frob > 1e-18 {
                rel_frob = Some(svd.frobenius_norm / base_frob);
            }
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
        });
    }

    metrics.sort_by(|a, b| {
        b.spectral_norm
            .total_cmp(&a.spectral_norm)
            .then_with(|| a.name.cmp(&b.name))
    });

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

    let mut base_reader = base.reader();
    let mut cand_reader = cand.reader();
    let mut metrics = Vec::with_capacity(shared.len());

    struct DeltaNetAcc {
        q_pair: Option<(Vec<f64>, Vec<f64>, usize, usize)>,
        k_pair: Option<(Vec<f64>, Vec<f64>, usize, usize)>,
    }
    let mut deltanet_layers: BTreeMap<usize, DeltaNetAcc> = BTreeMap::new();
    let mut k_eq_v_status: BTreeMap<usize, GemmaKEqVLayerStatus> = BTreeMap::new();
    let mut double_q_splits = Vec::new();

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

    for name in shared {
        let (b_shape, b_vals) = base_reader.read_tensor_f64(&name)?;
        let (c_shape, c_vals) = cand_reader.read_tensor_f64(&name)?;
        if b_shape != c_shape {
            return Err(SchlierenError::ShapeMismatch {
                tensor: name,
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
        let (layer_index, module) = parse_layer_and_module(&name);
        let layer_group = layer_group_for_index(&arch, layer_index, &module);

        if let Some(l_idx) = layer_index {
            if let Some(entry) = k_eq_v_status.get_mut(&l_idx) {
                if module.contains("v_proj") {
                    entry.v_proj_absent = false;
                } else if module.contains("k_proj") && module.ends_with("weight") {
                    entry.k_proj_frobenius_norm = Some(svd.frobenius_norm);
                    entry.k_proj_spectral_norm = Some(svd.spectral_norm);
                }
            }

            if layer_group == "gated_deltanet" && b_shape.len() == 2 {
                let acc = deltanet_layers.entry(l_idx).or_insert(DeltaNetAcc {
                    q_pair: None,
                    k_pair: None,
                });
                if module.contains("q_proj") {
                    acc.q_pair = Some((b_vals.clone(), c_vals.clone(), rows, cols));
                } else if module.contains("k_proj") {
                    acc.k_pair = Some((b_vals.clone(), c_vals.clone(), rows, cols));
                }
            }

            if b_shape.len() == 2
                && module.contains("q_proj")
                && arch
                    .layer_groups
                    .iter()
                    .any(|g| g.has_double_width_gated_q && g.name == layer_group)
                && rows.is_multiple_of(2)
            {
                let hd = arch
                    .layer_groups
                    .iter()
                    .find(|g| g.name == layer_group)
                    .map_or(0, |g| g.head_dim);
                let (q_svd, g_svd) =
                    split_interleaved_gated_q_delta(&delta, rows, cols, hd, cfg.top_k);
                double_q_splits.push(GatedQSplitMetric {
                    layer_index: l_idx,
                    tensor_name: name.clone(),
                    q_frobenius_norm: q_svd.frobenius_norm,
                    q_spectral_norm: q_svd.spectral_norm,
                    gate_frobenius_norm: g_svd.frobenius_norm,
                    gate_spectral_norm: g_svd.spectral_norm,
                    gate_to_q_ratio: g_svd.frobenius_norm / (q_svd.frobenius_norm + 1e-12),
                });
            }
        }

        metrics.push(TensorDiffMetric {
            name,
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
        });
    }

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
            gated_deltanet_gram: deltanet_gram,
            double_width_gated_q: double_q_splits,
            gemma_k_eq_v_layers: k_eq_v_status.into_values().collect(),
        },
        tensors: metrics,
        base_only_tensors: base_only,
        candidate_only_tensors: cand_only,
    })
}

/// Inspect a standalone LoRA adapter or single checkpoint without requiring a base checkpoint.
pub fn inspect_artifact(path: &Path, cfg: &DiffConfig) -> Result<DiffReport, SchlierenError> {
    let idx = CheckpointIndex::open(path)?;
    if idx.kind == CheckpointKind::LoraAdapter {
        return analyze_lora_diff(None, &idx, cfg);
    }

    let arch = detect_architecture(idx.config_json.as_ref(), &idx.tensor_shapes);
    let mut reader = idx.reader();
    let names: Vec<String> = idx.tensor_to_shard.keys().cloned().collect();
    let mut metrics = Vec::with_capacity(names.len());
    for name in names {
        let (shape, vals) = reader.read_tensor_f64(&name)?;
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
        });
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
}
