use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::arch::ArchitectureProfile;
use crate::diff::{DiffConfig, GateVerdict, diff_checkpoints};
use crate::error::SchlierenError;
use crate::linalg::top_k_singular_values_dense;
use crate::safetensors_io::CheckpointIndex;

/// Canonical JSON schema tag for `TrajectoryReport`.
pub const TRAJECTORY_REPORT_SCHEMA: &str = "schlieren-trajectory-v1";

/// Cumulative and incremental geometry metrics for one post-training step `ckpt[t]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrajectoryStepMetric {
    /// 1-based step index along the ordered checkpoint sequence.
    pub step_index: usize,
    /// Checkpoint path at this step.
    pub checkpoint_path: String,
    /// Cumulative Frobenius drift `||ckpt[t] - ckpt[0]||_F`.
    pub cumulative_frobenius_norm: f64,
    /// Cumulative maximum tensor spectral norm vs `ckpt[0]`.
    pub cumulative_max_spectral_norm: f64,
    /// Minimum nonzero stable rank vs `ckpt[0]`.
    pub cumulative_min_stable_rank: f64,
    /// Maximum Shuttleworth intruder-dimension score vs `ckpt[0]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cumulative_max_intruder_score: Option<f64>,
    /// Incremental step Frobenius norm `||ckpt[t] - ckpt[t-1]||_F`.
    pub step_frobenius_norm: f64,
    /// Incremental step maximum spectral norm `max_i ||W_t - W_{t-1}||_2`.
    pub step_max_spectral_norm: f64,
    /// Cosine alignment between consecutive steps `(ckpt[t] - ckpt[t-1])` and `(ckpt[t-1] - ckpt[t-2])`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step_alignment_cosine: Option<f64>,
    /// Tensor with largest cumulative spectral norm at step `t`.
    pub top_hotspot_tensor: String,
    /// Largest cumulative spectral norm at step `t`.
    pub top_hotspot_spectral_norm: f64,
    /// Optional measured mean total-variation distance from base on anchor prompts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measured_tv: Option<f64>,
    /// Optional measured mean KL divergence (nats) from base on anchor prompts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anchor_kl: Option<f64>,
    /// Optional measured per-round total-variation distance from the previous step.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub round_tv: Option<f64>,
    /// Configured `DiffConfig` gate verdict evaluated on cumulative diff `ckpt[t] - ckpt[0]`.
    pub gate: GateVerdict,
}

/// Multi-checkpoint post-training trajectory geometry report (`schlieren-trajectory-v1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrajectoryReport {
    /// Schema tag (`schlieren-trajectory-v1`).
    pub schema: String,
    /// Base checkpoint path (`checkpoints[0]`).
    pub base_path: String,
    /// All checkpoint paths in trajectory order `[base, step_1, ..., step_N]`.
    pub checkpoint_paths: Vec<String>,
    /// Detected architecture profile.
    pub architecture: ArchitectureProfile,
    /// Number of tensors shared across all trajectory checkpoints.
    pub shared_tensor_count: usize,
    /// Sum of incremental step Frobenius lengths `sum_t ||ckpt[t] - ckpt[t-1]||_F`.
    pub total_path_length: f64,
    /// Final net displacement `||ckpt[N] - ckpt[0]||_F`.
    pub net_displacement: f64,
    /// Trajectory tortuosity `total_path_length / (net_displacement + 1e-12)` (`1.0` = collinear path).
    pub tortuosity: f64,
    /// Mean cosine alignment between consecutive steps (`None` if `< 3` checkpoints).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_step_alignment: Option<f64>,
    /// Per-step metrics for `t = 1..N`.
    pub steps: Vec<TrajectoryStepMetric>,
    /// Per-layer cumulative Frobenius norm curves `layer_idx -> [step_1, ..., step_N]`.
    pub layer_cumulative_frobenius: BTreeMap<usize, Vec<f64>>,
    /// Global top hotspot tensor names ranked by final cumulative spectral norm.
    pub hotspot_tensors: Vec<String>,
    /// Optional per-round TV cap rendered on the TV vs. Pinsker KL chart.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tv_cap: Option<f64>,
    /// Optional cumulative TV cap rendered on the TV vs. Pinsker KL chart.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cumulative_tv_cap: Option<f64>,
    /// Optional symmetric `R x R` pairwise round-delta cosine similarity matrix.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub round_interference_matrix: Option<Vec<Vec<f64>>>,
    /// Optional round labels matching rows/columns of `round_interference_matrix`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub round_interference_labels: Option<Vec<String>>,
    /// `true` iff every step passes configured `DiffConfig` gates.
    pub passed: bool,
}

struct StepDeltaSummary {
    step_frob: f64,
    step_max_spec: f64,
    alignment_cosine: Option<f64>,
}

fn step_matrix_dims(shape: &[usize]) -> (usize, usize) {
    match shape.len() {
        0 => (1, 1),
        1 => (1, shape[0]),
        2 => (shape[0], shape[1]),
        _ => (shape[0], shape[1..].iter().product()),
    }
}

fn compute_step_delta(
    prev2_opt: Option<&CheckpointIndex>,
    prev: &CheckpointIndex,
    curr: &CheckpointIndex,
    shared_names: &[String],
) -> Result<StepDeltaSummary, SchlierenError> {
    let mut prev2_reader = prev2_opt.map(CheckpointIndex::reader);
    let mut prev_reader = prev.reader();
    let mut curr_reader = curr.reader();

    let mut step_frob_sq = 0.0_f64;
    let mut prev_step_frob_sq = 0.0_f64;
    let mut align_dot = 0.0_f64;
    let mut step_max_spec = 0.0_f64;

    for name in shared_names {
        let (p_shape, p_vals) = prev_reader.read_tensor_f64(name)?;
        let (c_shape, c_vals) = curr_reader.read_tensor_f64(name)?;
        if p_shape != c_shape {
            return Err(SchlierenError::ShapeMismatch {
                tensor: name.clone(),
                base: p_shape,
                candidate: c_shape,
            });
        }
        let delta: Vec<f64> = c_vals
            .iter()
            .zip(p_vals.iter())
            .map(|(&c, &p)| c - p)
            .collect();
        let (rows, cols) = step_matrix_dims(&p_shape);
        let svd = top_k_singular_values_dense(&delta, rows, cols, 1);
        step_frob_sq += svd.frobenius_norm * svd.frobenius_norm;
        step_max_spec = step_max_spec.max(svd.spectral_norm);

        if let Some(ref mut p2r) = prev2_reader {
            let (p2_shape, p2_vals) = p2r.read_tensor_f64(name)?;
            if p2_shape != p_shape {
                return Err(SchlierenError::ShapeMismatch {
                    tensor: name.clone(),
                    base: p2_shape,
                    candidate: p_shape,
                });
            }
            for ((&d_curr, &p), &p2) in delta.iter().zip(p_vals.iter()).zip(p2_vals.iter()) {
                let d_prev = p - p2;
                align_dot += d_curr * d_prev;
                prev_step_frob_sq += d_prev * d_prev;
            }
        }
    }

    let step_frob = step_frob_sq.sqrt();
    let alignment_cosine = if prev2_opt.is_some() {
        let denom = step_frob * prev_step_frob_sq.sqrt();
        if denom > 1e-18 {
            Some((align_dot / denom).clamp(-1.0, 1.0))
        } else {
            Some(0.0)
        }
    } else {
        None
    };

    Ok(StepDeltaSummary {
        step_frob,
        step_max_spec,
        alignment_cosine,
    })
}

/// Analyze a sequence of `N >= 2` checkpoints `[base, step_1, ..., step_{N-1}]`.
pub fn analyze_trajectory(
    checkpoints: &[&Path],
    cfg: &DiffConfig,
) -> Result<TrajectoryReport, SchlierenError> {
    if checkpoints.len() < 2 {
        return Err(SchlierenError::InvalidInput(
            "trajectory analysis requires at least 2 checkpoint paths".into(),
        ));
    }

    let mut indices = Vec::with_capacity(checkpoints.len());
    for p in checkpoints {
        indices.push(CheckpointIndex::open(p)?);
    }

    let mut shared_set: BTreeSet<String> = indices[0].tensor_to_shard.keys().cloned().collect();
    for idx in &indices[1..] {
        let keys: BTreeSet<String> = idx.tensor_to_shard.keys().cloned().collect();
        shared_set = shared_set.intersection(&keys).cloned().collect();
    }
    if shared_set.is_empty() {
        return Err(SchlierenError::InvalidInput(
            "no shared tensor names found across trajectory checkpoints".into(),
        ));
    }
    let shared_names: Vec<String> = shared_set.into_iter().collect();

    let mut steps = Vec::with_capacity(checkpoints.len() - 1);
    let mut layer_curves: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
    let mut total_path_length = 0.0_f64;
    let mut alignments = Vec::new();
    let mut final_report = None;

    for t in 1..checkpoints.len() {
        let cum = diff_checkpoints(checkpoints[0], checkpoints[t], cfg)?;
        let prev2 = if t >= 2 { Some(&indices[t - 2]) } else { None };
        let step_delta = compute_step_delta(prev2, &indices[t - 1], &indices[t], &shared_names)?;

        total_path_length += step_delta.step_frob;
        if let Some(cos) = step_delta.alignment_cosine {
            alignments.push(cos);
        }

        for layer in &cum.layers {
            layer_curves
                .entry(layer.layer_index)
                .or_default()
                .push(layer.frobenius_norm);
        }

        let (top_name, top_spec) = cum.tensors.first().map_or_else(
            || ("none".to_string(), 0.0),
            |m| (m.name.clone(), m.spectral_norm),
        );

        steps.push(TrajectoryStepMetric {
            step_index: t,
            checkpoint_path: checkpoints[t].display().to_string(),
            cumulative_frobenius_norm: cum.summary.global_frobenius_norm,
            cumulative_max_spectral_norm: cum.summary.max_spectral_norm,
            cumulative_min_stable_rank: cum.summary.min_stable_rank,
            cumulative_max_intruder_score: cum.summary.max_intruder_score,
            step_frobenius_norm: step_delta.step_frob,
            step_max_spectral_norm: step_delta.step_max_spec,
            step_alignment_cosine: step_delta.alignment_cosine,
            top_hotspot_tensor: top_name,
            top_hotspot_spectral_norm: top_spec,
            measured_tv: None,
            anchor_kl: None,
            round_tv: None,
            gate: cum.gate.clone(),
        });
        final_report = Some(cum);
    }

    let final_cum = final_report.expect("at least 1 trajectory step");
    let net_displacement = steps.last().map_or(0.0, |s| s.cumulative_frobenius_norm);
    let tortuosity = if net_displacement > 1e-18 {
        total_path_length / net_displacement
    } else if total_path_length <= 1e-18 {
        1.0
    } else {
        total_path_length / 1e-12
    };
    let mean_step_alignment = if alignments.is_empty() {
        None
    } else {
        Some(alignments.iter().sum::<f64>() / (alignments.len() as f64))
    };
    let hotspot_tensors = final_cum
        .tensors
        .iter()
        .take(8)
        .map(|t| t.name.clone())
        .collect();
    let passed = steps.iter().all(|s| s.gate.passed);

    Ok(TrajectoryReport {
        schema: TRAJECTORY_REPORT_SCHEMA.to_string(),
        base_path: checkpoints[0].display().to_string(),
        checkpoint_paths: checkpoints
            .iter()
            .map(|p| p.display().to_string())
            .collect(),
        architecture: final_cum.architecture,
        shared_tensor_count: shared_names.len(),
        total_path_length,
        net_displacement,
        tortuosity,
        mean_step_alignment,
        steps,
        layer_cumulative_frobenius: layer_curves,
        hotspot_tensors,
        tv_cap: None,
        cumulative_tv_cap: None,
        round_interference_matrix: None,
        round_interference_labels: None,
        passed,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::{Dtype, serialize_to_file, tensor::TensorView};
    use std::fs;
    use tempfile::tempdir;

    fn write_ckpt(dir: &Path, q_vals: Vec<f32>, o_vals: Vec<f32>) {
        fs::create_dir_all(dir).unwrap();
        let cfg = serde_json::json!({
            "model_type": "llama",
            "num_hidden_layers": 1,
            "hidden_size": 4,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 2
        });
        fs::write(dir.join("config.json"), cfg.to_string()).unwrap();

        let b1: Vec<u8> = q_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let b2: Vec<u8> = o_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let views = vec![
            (
                "model.layers.0.self_attn.q_proj.weight",
                TensorView::new(Dtype::F32, vec![4, 4], &b1).unwrap(),
            ),
            (
                "model.layers.0.self_attn.o_proj.weight",
                TensorView::new(Dtype::F32, vec![4, 4], &b2).unwrap(),
            ),
        ];
        serialize_to_file(views, None, &dir.join("model.safetensors")).unwrap();
    }

    #[test]
    fn linear_and_zigzag_trajectories_distinguish_tortuosity_and_alignment() {
        let dir = tempdir().unwrap();
        let s0 = dir.path().join("s0");
        let s1 = dir.path().join("s1");
        let s2 = dir.path().join("s2");

        let base_w = vec![1.0_f32; 16];
        let mut s1_q = base_w.clone();
        s1_q[0] += 1.0;
        let mut s2_q = base_w.clone();
        s2_q[0] += 2.0;

        write_ckpt(&s0, base_w.clone(), base_w.clone());
        write_ckpt(&s1, s1_q.clone(), base_w.clone());
        write_ckpt(&s2, s2_q, base_w.clone());

        let linear = analyze_trajectory(&[&s0, &s1, &s2], &DiffConfig::default()).unwrap();
        assert!((linear.tortuosity - 1.0).abs() < 1e-9);
        assert!((linear.steps[1].step_alignment_cosine.unwrap() - 1.0).abs() < 1e-9);
        assert!(linear.passed);

        // Orthogonal zig-zag step: s2 moves along element 1 instead of element 0.
        let s2_orth = dir.path().join("s2_orth");
        let mut orth_q = s1_q;
        orth_q[1] += 1.0;
        write_ckpt(&s2_orth, orth_q, base_w);
        let curved = analyze_trajectory(&[&s0, &s1, &s2_orth], &DiffConfig::default()).unwrap();
        assert!((curved.tortuosity - std::f64::consts::SQRT_2).abs() < 1e-6);
        assert!(curved.steps[1].step_alignment_cosine.unwrap().abs() < 1e-9);
    }
}
