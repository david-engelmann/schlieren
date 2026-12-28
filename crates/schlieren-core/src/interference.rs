use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::arch::parse_layer_and_module;
use crate::diff::strip_lora_weight_suffix;
use crate::error::SchlierenError;
use crate::linalg::{
    factorized_frobenius_inner, factorized_left_subspace, projected_factorized_frob_sq,
    subspace_principal_angles,
};
use crate::safetensors_io::{CheckpointIndex, CheckpointKind};

/// Canonical JSON schema tag for `InterferenceReport`.
pub const INTERFERENCE_REPORT_SCHEMA: &str = "schlieren-interference-v1";

/// Optional fail-closed thresholds for multi-round PEFT LoRA chain interference checks.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct InterferenceConfig {
    /// Optional minimum allowed global round-delta cosine `cos(Delta_r, Delta_{r-1})`.
    pub min_round_cosine: Option<f64>,
    /// Optional maximum allowed parent `undone_share` (`max(0, -<Delta_r, C_{r-1}> / ||C_{r-1}||_F^2)`).
    pub max_undone_share: Option<f64>,
}

/// Per-module interference diagnostics for transition `r-1 -> r`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModuleInterferenceMetric {
    /// Normalized module prefix (matching PEFT adapter keys without `.lora_A`/`.lora_B`).
    pub module: String,
    /// Parsed transformer/hybrid layer index when present.
    pub layer_index: Option<usize>,
    /// Effective matrix shape `[out_features, in_features]`.
    pub shape: Vec<usize>,
    /// Incremental round delta Frobenius norm `||Delta_r||_F = ||C_r - C_{r-1}||_F`.
    pub delta_frobenius_norm: f64,
    /// Parent cumulative delta Frobenius norm `||C_{r-1}||_F`.
    pub parent_frobenius_norm: f64,
    /// Candidate cumulative delta Frobenius norm `||C_r||_F`.
    pub cumulative_frobenius_norm: f64,
    /// Cosine alignment `cos(Delta_r, Delta_{r-1})` between consecutive round updates.
    pub round_delta_cosine: f64,
    /// Cosine alignment `cos(Delta_r, C_{r-1})` matching Durer `round_interference`.
    pub parent_cosine: f64,
    /// Fraction of parent delta removed along its own direction (`max(0, -dot / ||C_{r-1}||_F^2)`).
    pub undone_share: f64,
    /// Share of `Delta_r` energy lying inside the parent's output (left singular) subspace.
    pub output_overlap: f64,
    /// Expected `output_overlap` for an isotropic random update (`rank(C_{r-1}) / out_features`).
    pub chance_overlap: f64,
    /// Normalized projection overlap between `Delta_r` and `Delta_{r-1}` left subspaces.
    pub subspace_overlap_ratio: f64,
    /// Smallest principal angle (degrees) between `Delta_r` and `Delta_{r-1}` left subspaces.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_principal_angle_deg: Option<f64>,
    /// Mean principal angle (degrees) between `Delta_r` and `Delta_{r-1}` left subspaces.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_principal_angle_deg: Option<f64>,
    /// Largest principal angle (degrees) between `Delta_r` and `Delta_{r-1}` left subspaces.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_principal_angle_deg: Option<f64>,
}

/// Aggregated interference diagnostics for one round transition `r-1 -> r`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RoundTransitionMetric {
    /// 1-based candidate round index (`2..=R`).
    pub round_index: usize,
    /// Parent adapter path (`adapter[r-2]`).
    pub parent_adapter: String,
    /// Candidate adapter path (`adapter[r-1]`).
    pub candidate_adapter: String,
    /// Global cosine alignment `cos(Delta_r, Delta_{r-1})` across all adapted modules.
    pub round_delta_cosine: f64,
    /// Global cosine alignment `cos(Delta_r, C_{r-1})` (Durer `round_interference` parity).
    pub parent_cosine: f64,
    /// Global fraction of parent delta undone (`max(0, -<Delta_r, C_{r-1}> / ||C_{r-1}||_F^2)`).
    pub undone_share: f64,
    /// Energy-weighted share of `Delta_r` inside parent output subspaces.
    pub output_overlap: f64,
    /// Energy-weighted isotropic random overlap baseline.
    pub chance_overlap: f64,
    /// Relative step size `||Delta_r||_F / ||C_{r-1}||_F`.
    pub update_to_parent_norm: f64,
    /// Global incremental round delta Frobenius norm `||Delta_r||_F`.
    pub round_delta_frobenius_norm: f64,
    /// Global parent cumulative delta Frobenius norm `||C_{r-1}||_F`.
    pub parent_frobenius_norm: f64,
    /// Global candidate cumulative delta Frobenius norm `||C_r||_F`.
    pub cumulative_frobenius_norm: f64,
    /// Energy-weighted mean projection overlap between `Delta_r` and `Delta_{r-1}` left subspaces.
    pub mean_subspace_overlap_ratio: f64,
    /// Energy-weighted mean of module-level smallest principal angles (degrees).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_principal_angle_deg: Option<f64>,
    /// Energy-weighted mean of module-level mean principal angles (degrees).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_principal_angle_deg: Option<f64>,
    /// Energy-weighted mean of module-level largest principal angles (degrees).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_principal_angle_deg: Option<f64>,
    /// Per-module interference breakdown sorted by module name.
    pub modules: BTreeMap<String, ModuleInterferenceMetric>,
}

/// Complete multi-round PEFT LoRA chain interference report (`schlieren-interference-v1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InterferenceReport {
    /// Schema tag (`schlieren-interference-v1`).
    pub schema: String,
    /// Ordered adapter paths `[r1, r2, ..., rR]`.
    pub adapter_paths: Vec<String>,
    /// Number of adapted linear modules shared across the chain.
    pub module_count: usize,
    /// Per-round incremental Frobenius norms `[||Delta_1||_F, ..., ||Delta_R||_F]`.
    pub round_frobenius_norms: Vec<f64>,
    /// Per-round cumulative Frobenius norms `[||C_1||_F, ..., ||C_R||_F]`.
    pub cumulative_frobenius_norms: Vec<f64>,
    /// Sum of incremental round lengths `sum_{r=1}^R ||Delta_r||_F`.
    pub path_length: f64,
    /// Final cumulative displacement `||C_R||_F`.
    pub net_displacement: f64,
    /// Drift efficiency `net_displacement / path_length` in `[0, 1]` (`1.0` = collinear compounding).
    pub drift_efficiency: f64,
    /// Path tortuosity `path_length / net_displacement` (`1.0` = collinear compounding).
    pub tortuosity: f64,
    /// Mean consecutive round-delta cosine `cos(Delta_r, Delta_{r-1})`.
    pub mean_round_delta_cosine: f64,
    /// Minimum consecutive round-delta cosine across transitions.
    pub min_round_delta_cosine: f64,
    /// Symmetric `R x R` matrix where `[i][j] = cos(Delta_{i+1}, Delta_{j+1})`.
    pub pairwise_round_cosine: Vec<Vec<f64>>,
    /// Per-layer cumulative Frobenius drift curves `layer_idx -> [||C_1||_F, ..., ||C_R||_F]`.
    pub layer_cumulative_frobenius: BTreeMap<usize, Vec<f64>>,
    /// Per-layer incremental round Frobenius drift curves `layer_idx -> [||Delta_1||_F, ..., ||Delta_R||_F]`.
    pub layer_round_frobenius: BTreeMap<usize, Vec<f64>>,
    /// Per-transition diagnostics (`R - 1` entries).
    pub transitions: Vec<RoundTransitionMetric>,
    /// `true` iff all configured `InterferenceConfig` thresholds passed.
    pub passed: bool,
    /// Human-readable threshold violation messages.
    pub violations: Vec<String>,
}

struct ModuleFactors {
    b_scaled: Vec<f64>,
    a: Vec<f64>,
    m: usize,
    r: usize,
    n: usize,
}

struct AdapterPairMap {
    pairs: BTreeMap<String, (String, String)>,
    scale: f64,
}

fn index_lora_pairs(idx: &CheckpointIndex) -> Result<AdapterPairMap, SchlierenError> {
    if idx.kind != CheckpointKind::LoraAdapter {
        return Err(SchlierenError::InvalidInput(format!(
            "expected PEFT LoRA adapter at {}, got {:?}",
            idx.root_path.display(),
            idx.kind
        )));
    }
    let mut raw: BTreeMap<String, (Option<String>, Option<String>, bool)> = BTreeMap::new();
    for key in idx.tensor_to_shard.keys() {
        let Some((prefix, kind)) = strip_lora_weight_suffix(key) else {
            return Err(SchlierenError::InvalidInput(format!(
                "unexpected non-LoRA tensor '{key}' in {}",
                idx.root_path.display()
            )));
        };
        let entry = raw.entry(prefix).or_insert((None, None, false));
        match kind {
            "A" => entry.0 = Some(key.clone()),
            "B" => entry.1 = Some(key.clone()),
            "M" => entry.2 = true,
            _ => {}
        }
    }
    if raw.is_empty() {
        return Err(SchlierenError::InvalidInput(format!(
            "no paired lora_A/lora_B tensors found in {}",
            idx.root_path.display()
        )));
    }

    let mut pairs = BTreeMap::new();
    for (prefix, (a_opt, b_opt, has_mag)) in raw {
        if has_mag {
            return Err(SchlierenError::InvalidInput(format!(
                "DoRA magnitude vector on '{prefix}' in {} is unsupported by factorized interference diagnostics",
                idx.root_path.display()
            )));
        }
        let (Some(a_key), Some(b_key)) = (a_opt, b_opt) else {
            return Err(SchlierenError::InvalidInput(format!(
                "unpaired LoRA module '{prefix}' in {}",
                idx.root_path.display()
            )));
        };
        pairs.insert(prefix, (a_key, b_key));
    }
    let scale = idx.lora_config.as_ref().map_or(1.0, |c| c.scale());
    Ok(AdapterPairMap { pairs, scale })
}

/// Concatenate two factorized matrices as `C - P = [B_c, -B_p] @ [A_c; A_p]`.
fn concat_diff_factors(
    cand: &ModuleFactors,
    parent: &ModuleFactors,
) -> (Vec<f64>, usize, Vec<f64>) {
    let r_tot = cand.r + parent.r;
    let m = cand.m;
    let n = cand.n;
    let mut b_cat = Vec::with_capacity(m * r_tot);
    for i in 0..m {
        let c_row = &cand.b_scaled[i * cand.r..(i + 1) * cand.r];
        let p_row = &parent.b_scaled[i * parent.r..(i + 1) * parent.r];
        b_cat.extend_from_slice(c_row);
        for &v in p_row {
            b_cat.push(-v);
        }
    }
    let mut a_cat = Vec::with_capacity(r_tot * n);
    a_cat.extend_from_slice(&cand.a);
    a_cat.extend_from_slice(&parent.a);
    (b_cat, r_tot, a_cat)
}

fn safe_cosine(dot: f64, norm_a_sq: f64, norm_b_sq: f64) -> f64 {
    let denom = (norm_a_sq * norm_b_sq).sqrt();
    if denom <= 1e-30 {
        0.0
    } else {
        (dot / denom).clamp(-1.0, 1.0)
    }
}

/// Analyze exact factorized interference across a chain of `R >= 2` compounded PEFT LoRA adapters.
///
/// For each round `r` (1-based) with cumulative delta `C_r = scale_r * B_r @ A_r`, the round's own
/// update is `Delta_1 = C_1` and `Delta_r = C_r - C_{r-1}` for `r >= 2`. All inner products,
/// Frobenius norms, left-subspace projections, and principal angles are computed directly on
/// low-rank factors without materializing dense `m x n` matrices when `m, n >= r_eff`.
pub fn analyze_lora_interference(
    adapter_paths: &[&Path],
    config: &InterferenceConfig,
) -> Result<InterferenceReport, SchlierenError> {
    let r_count = adapter_paths.len();
    if r_count < 2 {
        return Err(SchlierenError::InvalidInput(
            "interference analysis requires at least 2 PEFT LoRA adapter paths".to_string(),
        ));
    }

    let mut indices = Vec::with_capacity(r_count);
    let mut pair_maps = Vec::with_capacity(r_count);
    let mut base_ids = BTreeSet::new();
    for &p in adapter_paths {
        let idx = CheckpointIndex::open(p)?;
        if let Some(ref lc) = idx.lora_config
            && let Some(ref base_id) = lc.base_model_name_or_path
            && !base_id.is_empty()
        {
            base_ids.insert(base_id.clone());
        }
        let pm = index_lora_pairs(&idx)?;
        indices.push(idx);
        pair_maps.push(pm);
    }
    if base_ids.len() > 1 {
        let names: Vec<String> = base_ids.into_iter().collect();
        return Err(SchlierenError::InvalidInput(format!(
            "adapters come from different base models: {names:?}"
        )));
    }

    let module_keys: Vec<String> = pair_maps[0].pairs.keys().cloned().collect();
    for (i, pm) in pair_maps.iter().enumerate().skip(1) {
        if pm.pairs.len() != module_keys.len()
            || !module_keys.iter().all(|k| pm.pairs.contains_key(k))
        {
            return Err(SchlierenError::InvalidInput(format!(
                "adapter {} targets different modules than {}",
                adapter_paths[i].display(),
                adapter_paths[0].display()
            )));
        }
    }

    let t_count = r_count - 1;
    let mut readers: Vec<_> = indices.iter().map(CheckpointIndex::reader).collect();

    // Global accumulators streamed module-by-module to avoid retaining all layers in RAM.
    let mut delta_dot = vec![vec![0.0_f64; r_count]; r_count];
    let mut cum_sq = vec![0.0_f64; r_count];
    let mut delta_sq = vec![0.0_f64; r_count];
    let mut parent_dot = vec![0.0_f64; t_count];
    let mut parent_in_sq = vec![0.0_f64; t_count];
    let mut parent_chance_sq = vec![0.0_f64; t_count];
    let mut overlap_w_sum = vec![0.0_f64; t_count];
    let mut angle_w_sum = vec![0.0_f64; t_count];
    let mut angle_min_acc = vec![0.0_f64; t_count];
    let mut angle_mean_acc = vec![0.0_f64; t_count];
    let mut angle_max_acc = vec![0.0_f64; t_count];
    let mut transition_modules: Vec<BTreeMap<String, ModuleInterferenceMetric>> =
        (0..t_count).map(|_| BTreeMap::new()).collect();
    let mut layer_cum_sq: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
    let mut layer_delta_sq: BTreeMap<usize, Vec<f64>> = BTreeMap::new();

    for mod_name in &module_keys {
        let mut factors: Vec<ModuleFactors> = Vec::with_capacity(r_count);
        for r_idx in 0..r_count {
            let (ref a_key, ref b_key) = pair_maps[r_idx].pairs[mod_name];
            let (a_shape, a_vals) = readers[r_idx].read_tensor_f64(a_key)?;
            let (b_shape, mut b_vals) = readers[r_idx].read_tensor_f64(b_key)?;
            if a_shape.len() != 2 || b_shape.len() != 2 || b_shape[1] != a_shape[0] {
                return Err(SchlierenError::ShapeMismatch {
                    tensor: mod_name.clone(),
                    base: b_shape,
                    candidate: a_shape,
                });
            }
            let scale = pair_maps[r_idx].scale;
            for v in &mut b_vals {
                *v *= scale;
            }
            let m = b_shape[0];
            let r = b_shape[1];
            let n = a_shape[1];
            if r_idx > 0 && (m != factors[0].m || n != factors[0].n) {
                return Err(SchlierenError::ShapeMismatch {
                    tensor: mod_name.clone(),
                    base: vec![factors[0].m, factors[0].n],
                    candidate: vec![m, n],
                });
            }
            factors.push(ModuleFactors {
                b_scaled: b_vals,
                a: a_vals,
                m,
                r,
                n,
            });
        }

        let m = factors[0].m;
        let n = factors[0].n;
        let (layer_index, _) = parse_layer_and_module(mod_name);

        // Build factored representation for each round delta Delta_r.
        let mut d_factors: Vec<(Vec<f64>, usize, Vec<f64>)> = Vec::with_capacity(r_count);
        d_factors.push((
            factors[0].b_scaled.clone(),
            factors[0].r,
            factors[0].a.clone(),
        ));
        for r_idx in 1..r_count {
            d_factors.push(concat_diff_factors(&factors[r_idx], &factors[r_idx - 1]));
        }

        // Exact factorized cumulative norms and R x R round-delta Gram inner products.
        let mut mod_cum_sq = vec![0.0_f64; r_count];
        let mut mod_delta_sq = vec![0.0_f64; r_count];
        for r_idx in 0..r_count {
            let f = &factors[r_idx];
            let c_sub = factorized_left_subspace(&f.b_scaled, m, f.r, &f.a, n, Some(f.r));
            let cs = c_sub.frobenius_norm * c_sub.frobenius_norm;
            mod_cum_sq[r_idx] = cs;
            cum_sq[r_idx] += cs;

            let (ref db, dr, ref da) = d_factors[r_idx];
            let d_sub = factorized_left_subspace(db, m, dr, da, n, None);
            let ds = d_sub.frobenius_norm * d_sub.frobenius_norm;
            mod_delta_sq[r_idx] = ds;
            delta_sq[r_idx] += ds;
            delta_dot[r_idx][r_idx] += ds;
        }

        if let Some(l_idx) = layer_index {
            let lc = layer_cum_sq
                .entry(l_idx)
                .or_insert_with(|| vec![0.0_f64; r_count]);
            let ld = layer_delta_sq
                .entry(l_idx)
                .or_insert_with(|| vec![0.0_f64; r_count]);
            for r_idx in 0..r_count {
                lc[r_idx] += mod_cum_sq[r_idx];
                ld[r_idx] += mod_delta_sq[r_idx];
            }
        }

        for i in 0..r_count {
            let (ref bi, ri, ref ai) = d_factors[i];
            for j in (i + 1)..r_count {
                let (ref bj, rj, ref aj) = d_factors[j];
                let ip = factorized_frobenius_inner(bi, ri, ai, bj, rj, aj, m, n);
                delta_dot[i][j] += ip;
                delta_dot[j][i] += ip;
            }
        }

        // Precompute left singular bases for Delta_r and cumulative parents C_{r-1}.
        let mut delta_subspaces = Vec::with_capacity(r_count);
        for (db, dr, da) in &d_factors {
            delta_subspaces.push(factorized_left_subspace(db, m, *dr, da, n, None));
        }

        for t_idx in 0..t_count {
            let p_idx = t_idx;
            let c_idx = t_idx + 1;
            let pf = &factors[p_idx];
            let p_sub = factorized_left_subspace(&pf.b_scaled, m, pf.r, &pf.a, n, Some(pf.r));
            let (ref ub, ur, ref ua) = d_factors[c_idx];

            let dot_up = factorized_frobenius_inner(ub, ur, ua, &pf.b_scaled, pf.r, &pf.a, m, n);
            let (ref prev_db, prev_dr, ref prev_da) = d_factors[p_idx];
            let dot_dd = factorized_frobenius_inner(ub, ur, ua, prev_db, prev_dr, prev_da, m, n);

            let p_sq = mod_cum_sq[p_idx];
            let u_sq = mod_delta_sq[c_idx];
            let d_prev_sq = mod_delta_sq[p_idx];
            let c_sq = mod_cum_sq[c_idx];

            let in_sq =
                projected_factorized_frob_sq(&p_sub.left_basis, p_sub.rank, ub, ur, ua, m, n);
            let chance = (p_sub.rank as f64) / (m as f64);
            let output_overlap = if u_sq > 1e-30 {
                (in_sq / u_sq).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let undone_share = if p_sq > 1e-30 {
                (-dot_up / p_sq).max(0.0)
            } else {
                0.0
            };
            let round_cos = safe_cosine(dot_dd, u_sq, d_prev_sq);
            let parent_cos = safe_cosine(dot_up, u_sq, p_sq);

            let prev_dsub = &delta_subspaces[p_idx];
            let curr_dsub = &delta_subspaces[c_idx];
            let pa = subspace_principal_angles(
                &prev_dsub.left_basis,
                prev_dsub.rank,
                &curr_dsub.left_basis,
                curr_dsub.rank,
                m,
            );
            let (sub_overlap, min_deg, mean_deg, max_deg) = match pa {
                Some(ref summary) => (
                    summary.overlap_ratio,
                    Some(summary.min_angle_deg),
                    Some(summary.mean_angle_deg),
                    Some(summary.max_angle_deg),
                ),
                None => (0.0, None, None, None),
            };

            parent_dot[t_idx] += dot_up;
            parent_in_sq[t_idx] += in_sq;
            parent_chance_sq[t_idx] += chance * u_sq;
            overlap_w_sum[t_idx] += sub_overlap * u_sq;
            if let (Some(mn), Some(av), Some(mx)) = (min_deg, mean_deg, max_deg) {
                angle_w_sum[t_idx] += u_sq;
                angle_min_acc[t_idx] += mn * u_sq;
                angle_mean_acc[t_idx] += av * u_sq;
                angle_max_acc[t_idx] += mx * u_sq;
            }

            transition_modules[t_idx].insert(
                mod_name.clone(),
                ModuleInterferenceMetric {
                    module: mod_name.clone(),
                    layer_index,
                    shape: vec![m, n],
                    delta_frobenius_norm: u_sq.sqrt(),
                    parent_frobenius_norm: p_sq.sqrt(),
                    cumulative_frobenius_norm: c_sq.sqrt(),
                    round_delta_cosine: round_cos,
                    parent_cosine: parent_cos,
                    undone_share,
                    output_overlap,
                    chance_overlap: chance,
                    subspace_overlap_ratio: sub_overlap,
                    min_principal_angle_deg: min_deg,
                    mean_principal_angle_deg: mean_deg,
                    max_principal_angle_deg: max_deg,
                },
            );
        }
    }

    let round_frobenius_norms: Vec<f64> = delta_sq.iter().map(|v| v.sqrt()).collect();
    let cumulative_frobenius_norms: Vec<f64> = cum_sq.iter().map(|v| v.sqrt()).collect();
    let path_length: f64 = round_frobenius_norms.iter().sum();
    let net_displacement = cumulative_frobenius_norms.last().copied().unwrap_or(0.0);
    let drift_efficiency = if path_length > 1e-18 {
        (net_displacement / path_length).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let tortuosity = if net_displacement > 1e-18 {
        path_length / net_displacement
    } else if path_length <= 1e-18 {
        1.0
    } else {
        path_length / 1e-12
    };

    let mut pairwise_round_cosine = vec![vec![0.0_f64; r_count]; r_count];
    for i in 0..r_count {
        for j in 0..r_count {
            pairwise_round_cosine[i][j] = if i == j {
                if delta_sq[i] > 1e-30 { 1.0 } else { 0.0 }
            } else {
                safe_cosine(delta_dot[i][j], delta_sq[i], delta_sq[j])
            };
        }
    }

    let mut transitions = Vec::with_capacity(t_count);
    let mut violations = Vec::new();
    for t_idx in 0..t_count {
        let p_sq = cum_sq[t_idx];
        let u_sq = delta_sq[t_idx + 1];
        let c_sq = cum_sq[t_idx + 1];
        let round_cos = pairwise_round_cosine[t_idx][t_idx + 1];
        let parent_cos = safe_cosine(parent_dot[t_idx], u_sq, p_sq);
        let undone_share = if p_sq > 1e-30 {
            (-parent_dot[t_idx] / p_sq).max(0.0)
        } else {
            0.0
        };
        let output_overlap = if u_sq > 1e-30 {
            (parent_in_sq[t_idx] / u_sq).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let chance_overlap = if u_sq > 1e-30 {
            (parent_chance_sq[t_idx] / u_sq).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let update_to_parent_norm = if p_sq > 1e-30 {
            (u_sq / p_sq).sqrt()
        } else {
            0.0
        };
        let mean_subspace_overlap_ratio = if u_sq > 1e-30 {
            (overlap_w_sum[t_idx] / u_sq).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let (min_ang, mean_ang, max_ang) = if angle_w_sum[t_idx] > 1e-30 {
            let w = angle_w_sum[t_idx];
            (
                Some(angle_min_acc[t_idx] / w),
                Some(angle_mean_acc[t_idx] / w),
                Some(angle_max_acc[t_idx] / w),
            )
        } else {
            (None, None, None)
        };

        if let Some(min_c) = config.min_round_cosine
            && round_cos < min_c
        {
            violations.push(format!(
                "round {} round_delta_cosine {:.6} below floor {:.6}",
                t_idx + 2,
                round_cos,
                min_c
            ));
        }
        if let Some(max_u) = config.max_undone_share
            && undone_share > max_u
        {
            violations.push(format!(
                "round {} undone_share {:.6} exceeds ceiling {:.6}",
                t_idx + 2,
                undone_share,
                max_u
            ));
        }

        transitions.push(RoundTransitionMetric {
            round_index: t_idx + 2,
            parent_adapter: adapter_paths[t_idx].display().to_string(),
            candidate_adapter: adapter_paths[t_idx + 1].display().to_string(),
            round_delta_cosine: round_cos,
            parent_cosine: parent_cos,
            undone_share,
            output_overlap,
            chance_overlap,
            update_to_parent_norm,
            round_delta_frobenius_norm: u_sq.sqrt(),
            parent_frobenius_norm: p_sq.sqrt(),
            cumulative_frobenius_norm: c_sq.sqrt(),
            mean_subspace_overlap_ratio,
            min_principal_angle_deg: min_ang,
            mean_principal_angle_deg: mean_ang,
            max_principal_angle_deg: max_ang,
            modules: std::mem::take(&mut transition_modules[t_idx]),
        });
    }

    let mean_round_delta_cosine = transitions
        .iter()
        .map(|t| t.round_delta_cosine)
        .sum::<f64>()
        / (transitions.len() as f64);
    let min_round_delta_cosine = transitions
        .iter()
        .map(|t| t.round_delta_cosine)
        .fold(f64::INFINITY, f64::min);

    let layer_cumulative_frobenius = layer_cum_sq
        .into_iter()
        .map(|(k, v)| (k, v.into_iter().map(f64::sqrt).collect()))
        .collect();
    let layer_round_frobenius = layer_delta_sq
        .into_iter()
        .map(|(k, v)| (k, v.into_iter().map(f64::sqrt).collect()))
        .collect();

    Ok(InterferenceReport {
        schema: INTERFERENCE_REPORT_SCHEMA.to_string(),
        adapter_paths: adapter_paths
            .iter()
            .map(|p| p.display().to_string())
            .collect(),
        module_count: module_keys.len(),
        round_frobenius_norms,
        cumulative_frobenius_norms,
        path_length,
        net_displacement,
        drift_efficiency,
        tortuosity,
        mean_round_delta_cosine,
        min_round_delta_cosine,
        pairwise_round_cosine,
        layer_cumulative_frobenius,
        layer_round_frobenius,
        passed: violations.is_empty(),
        violations,
        transitions,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::{Dtype, serialize_to_file, tensor::TensorView};
    use std::fs;
    use tempfile::tempdir;

    fn write_lora(dir: &Path, r: usize, alpha: f64, a_vals: Vec<f32>, b_vals: Vec<f32>) {
        fs::create_dir_all(dir).unwrap();
        let cfg = serde_json::json!({
            "r": r,
            "lora_alpha": alpha,
            "use_rslora": false,
            "base_model_name_or_path": "Qwen/Qwen3-0.6B"
        });
        fs::write(dir.join("adapter_config.json"), cfg.to_string()).unwrap();
        let m = b_vals.len() / r;
        let n = a_vals.len() / r;
        let a_bytes: Vec<u8> = a_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let b_bytes: Vec<u8> = b_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let views = vec![
            (
                "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
                TensorView::new(Dtype::F32, vec![r, n], &a_bytes).unwrap(),
            ),
            (
                "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight",
                TensorView::new(Dtype::F32, vec![m, r], &b_bytes).unwrap(),
            ),
        ];
        serialize_to_file(views, None, &dir.join("adapter_model.safetensors")).unwrap();
    }

    #[test]
    fn constructive_orthogonal_and_undoing_chains_match_exact_geometry() {
        let dir = tempdir().unwrap();
        let r1 = dir.path().join("r1");
        let r2_pos = dir.path().join("r2_pos");
        let r3_undo = dir.path().join("r3_undo");

        // m=8, n=6, r=2, scale=1.0
        let mut a1 = vec![0.0_f32; 2 * 6];
        a1[0] = 1.0; // row 0 -> e_0
        let mut b1 = vec![0.0_f32; 8 * 2];
        b1[0] = 1.0; // col 0 -> e_0 (so C1 = E_{0,0})

        // C2 = 2 * E_{0,0} => Delta_2 = +E_{0,0}, cos(Delta_2, Delta_1) = +1.0
        let mut b2 = b1.clone();
        b2[0] = 2.0;

        // C3 = 1 * E_{0,0} => Delta_3 = -E_{0,0}, cos(Delta_3, Delta_2) = -1.0, undone_share = 0.5
        let b3 = b1.clone();

        write_lora(&r1, 2, 2.0, a1.clone(), b1);
        write_lora(&r2_pos, 2, 2.0, a1.clone(), b2);
        write_lora(&r3_undo, 2, 2.0, a1, b3);

        let rep =
            analyze_lora_interference(&[&r1, &r2_pos, &r3_undo], &InterferenceConfig::default())
                .unwrap();
        assert_eq!(rep.schema, INTERFERENCE_REPORT_SCHEMA);
        assert_eq!(rep.module_count, 1);
        assert!((rep.path_length - 3.0).abs() < 1e-6);
        assert!((rep.net_displacement - 1.0).abs() < 1e-6);
        assert!((rep.drift_efficiency - (1.0 / 3.0)).abs() < 1e-6);
        assert!((rep.tortuosity - 3.0).abs() < 1e-6);
        assert!((rep.transitions[0].round_delta_cosine - 1.0).abs() < 1e-6);
        assert!((rep.transitions[0].output_overlap - 1.0).abs() < 1e-6);
        assert!((rep.transitions[0].chance_overlap - (1.0 / 8.0)).abs() < 1e-6);
        assert!((rep.transitions[1].round_delta_cosine + 1.0).abs() < 1e-6);
        assert!((rep.transitions[1].parent_cosine + 1.0).abs() < 1e-6);
        assert!((rep.transitions[1].undone_share - 0.5).abs() < 1e-6);
        assert!((rep.pairwise_round_cosine[0][2] + 1.0).abs() < 1e-6);
        assert!(rep.passed);

        let strict = analyze_lora_interference(
            &[&r1, &r2_pos, &r3_undo],
            &InterferenceConfig {
                min_round_cosine: Some(0.0),
                max_undone_share: Some(0.2),
            },
        )
        .unwrap();
        assert!(!strict.passed);
        assert_eq!(strict.violations.len(), 2);

        // Orthogonal round update: C2_orth = E_{0,0} + E_{1,1} => Delta_2 = E_{1,1}
        let r2_orth = dir.path().join("r2_orth");
        let mut a_orth = vec![0.0_f32; 2 * 6];
        a_orth[0] = 1.0;
        a_orth[6 + 1] = 1.0;
        let mut b_orth = vec![0.0_f32; 8 * 2];
        b_orth[0] = 1.0;
        b_orth[2 + 1] = 1.0;
        write_lora(&r2_orth, 2, 2.0, a_orth, b_orth);
        let orth_rep =
            analyze_lora_interference(&[&r1, &r2_orth], &InterferenceConfig::default()).unwrap();
        assert!(orth_rep.transitions[0].round_delta_cosine.abs() < 1e-6);
        assert!(orth_rep.transitions[0].output_overlap.abs() < 1e-6);
        assert!((orth_rep.transitions[0].min_principal_angle_deg.unwrap() - 90.0).abs() < 1e-4);
        assert!((orth_rep.drift_efficiency - (2.0_f64.sqrt() / 2.0)).abs() < 1e-6);
    }

    #[test]
    fn mixed_clippable_linear_and_plain_lora_keys_align() {
        let dir = tempdir().unwrap();
        let r1 = dir.path().join("r1");
        let r2 = dir.path().join("r2");
        fs::create_dir_all(&r1).unwrap();
        fs::create_dir_all(&r2).unwrap();

        let cfg = serde_json::json!({
            "r": 2,
            "lora_alpha": 2.0,
            "use_rslora": false,
            "base_model_name_or_path": "google/gemma-4-31B-it"
        });
        fs::write(r1.join("adapter_config.json"), cfg.to_string()).unwrap();
        fs::write(r2.join("adapter_config.json"), cfg.to_string()).unwrap();

        let mut a = [0.0_f32; 2 * 4];
        a[0] = 1.0;
        let mut b1 = vec![0.0_f32; 4 * 2];
        b1[0] = 1.0;
        let mut b2 = b1.clone();
        b2[0] = 2.0;
        let a_bytes: Vec<u8> = a.iter().flat_map(|v| v.to_le_bytes()).collect();
        let b1_bytes: Vec<u8> = b1.iter().flat_map(|v| v.to_le_bytes()).collect();
        let b2_bytes: Vec<u8> = b2.iter().flat_map(|v| v.to_le_bytes()).collect();

        serialize_to_file(
            vec![
                (
                    "base_model.model.model.layers.0.self_attn.q_proj.linear.lora_A.weight",
                    TensorView::new(Dtype::F32, vec![2, 4], &a_bytes).unwrap(),
                ),
                (
                    "base_model.model.model.layers.0.self_attn.q_proj.linear.lora_B.weight",
                    TensorView::new(Dtype::F32, vec![4, 2], &b1_bytes).unwrap(),
                ),
            ],
            None,
            &r1.join("adapter_model.safetensors"),
        )
        .unwrap();
        serialize_to_file(
            vec![
                (
                    "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
                    TensorView::new(Dtype::F32, vec![2, 4], &a_bytes).unwrap(),
                ),
                (
                    "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight",
                    TensorView::new(Dtype::F32, vec![4, 2], &b2_bytes).unwrap(),
                ),
            ],
            None,
            &r2.join("adapter_model.safetensors"),
        )
        .unwrap();

        let rep = analyze_lora_interference(&[&r1, &r2], &InterferenceConfig::default()).unwrap();
        assert_eq!(rep.module_count, 1);
        assert!((rep.transitions[0].round_delta_cosine - 1.0).abs() < 1e-6);
    }
}
