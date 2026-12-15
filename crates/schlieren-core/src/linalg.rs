use serde::{Deserialize, Serialize};

/// Spectral and norm summary for a weight matrix or delta tensor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SvdSummary {
    /// Frobenius norm `||W||_F`.
    pub frobenius_norm: f64,
    /// Spectral operator norm `||W||_2 = sigma_1`.
    pub spectral_norm: f64,
    /// Top-k singular values sorted descending (`sigma_1 >= sigma_2 >= ...`).
    pub top_singular_values: Vec<f64>,
    /// Rank-1 energy concentration `sigma_1^2 / ||W||_F^2`.
    pub top1_energy_ratio: f64,
    /// Top-3 energy concentration `sum_{i<=3} sigma_i^2 / ||W||_F^2`.
    pub top3_energy_ratio: f64,
    /// Effective stable rank `||W||_F^2 / ||W||_2^2`.
    pub stable_rank: f64,
}

impl SvdSummary {
    fn zero() -> Self {
        Self {
            frobenius_norm: 0.0,
            spectral_norm: 0.0,
            top_singular_values: Vec::new(),
            top1_energy_ratio: 0.0,
            top3_energy_ratio: 0.0,
            stable_rank: 0.0,
        }
    }

    fn from_singular_values(frob_sq: f64, mut svals: Vec<f64>, k: usize) -> Self {
        svals.sort_by(|a, b| b.total_cmp(a));
        svals.truncate(k);
        let frobenius_norm = frob_sq.sqrt();
        let spectral_norm = svals.first().copied().unwrap_or(0.0);
        if frob_sq <= 1e-30 || spectral_norm <= 1e-18 {
            return Self {
                frobenius_norm,
                spectral_norm: 0.0,
                top_singular_values: svals,
                top1_energy_ratio: 0.0,
                top3_energy_ratio: 0.0,
                stable_rank: 0.0,
            };
        }
        let s1_sq = spectral_norm * spectral_norm;
        let top1_energy_ratio = (s1_sq / frob_sq).min(1.0);
        let top3_sq: f64 = svals.iter().take(3).map(|&s| s * s).sum();
        let top3_energy_ratio = (top3_sq / frob_sq).min(1.0);
        let stable_rank = (frob_sq / s1_sq).max(1.0);
        Self {
            frobenius_norm,
            spectral_norm,
            top_singular_values: svals,
            top1_energy_ratio,
            top3_energy_ratio,
            stable_rank,
        }
    }
}

/// Compute the Frobenius norm `sqrt(sum_i x_i^2)` of a slice.
pub fn frobenius_norm(vals: &[f64]) -> f64 {
    vals.iter().map(|&v| v * v).sum::<f64>().sqrt()
}

/// Compute cosine similarity between two flattened weight tensors.
pub fn cosine_similarity(a: &[f64], b: &[f64]) -> f64 {
    let mut dot = 0.0_f64;
    let mut na_sq = 0.0_f64;
    let mut nb_sq = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na_sq += x * x;
        nb_sq += y * y;
    }
    let denom = na_sq.sqrt() * nb_sq.sqrt();
    if denom <= 1e-30 {
        0.0
    } else {
        (dot / denom).clamp(-1.0, 1.0)
    }
}

/// Dense row-major matrix multiplication `C (m x n) = A (m x k) * B (k x n)`.
pub fn matmul(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut c = vec![0.0_f64; m * n];
    for i in 0..m {
        let a_row = &a[i * k..(i + 1) * k];
        let c_row = &mut c[i * n..(i + 1) * n];
        for p in 0..k {
            let a_ip = a_row[p];
            if a_ip == 0.0 {
                continue;
            }
            let b_row = &b[p * n..(p + 1) * n];
            for j in 0..n {
                c_row[j] += a_ip * b_row[j];
            }
        }
    }
    c
}

/// Compute `C (m x n) = A (m x k) * B^T (k x n)` where `B` is stored as `(n x k)`.
pub fn matmul_at_bt(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut c = vec![0.0_f64; m * n];
    for i in 0..m {
        let a_row = &a[i * k..(i + 1) * k];
        for j in 0..n {
            let b_row = &b[j * k..(j + 1) * k];
            let mut sum = 0.0_f64;
            for p in 0..k {
                sum += a_row[p] * b_row[p];
            }
            c[i * n + j] = sum;
        }
    }
    c
}

/// Compute `C (m x n) = A^T (m x k) * B (k x n)` where `A` is stored as `(k x m)`.
pub fn matmul_ta_b(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut c = vec![0.0_f64; m * n];
    for p in 0..k {
        let a_row = &a[p * m..(p + 1) * m];
        let b_row = &b[p * n..(p + 1) * n];
        for i in 0..m {
            let a_pi = a_row[i];
            if a_pi == 0.0 {
                continue;
            }
            let c_row = &mut c[i * n..(i + 1) * n];
            for j in 0..n {
                c_row[j] += a_pi * b_row[j];
            }
        }
    }
    c
}

/// Transpose a row-major `rows x cols` matrix into `cols x rows`.
pub fn transpose(mat: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; rows * cols];
    for i in 0..rows {
        for j in 0..cols {
            out[j * rows + i] = mat[i * cols + j];
        }
    }
    out
}

/// Thin QR factorization `(Q, R)` of `mat (rows x cols)` with `rows >= cols` via
/// re-orthogonalized Modified Gram-Schmidt.
pub fn thin_qr(mat: &[f64], rows: usize, cols: usize) -> (Vec<f64>, Vec<f64>) {
    assert!(rows >= cols, "thin_qr requires rows >= cols");
    let mut q = vec![0.0_f64; rows * cols];
    let mut r = vec![0.0_f64; cols * cols];

    for j in 0..cols {
        let mut v = vec![0.0_f64; rows];
        for i in 0..rows {
            v[i] = mat[i * cols + j];
        }

        // Two-pass Modified Gram-Schmidt for numerical orthogonality.
        for _ in 0..2 {
            for i in 0..j {
                let mut dot = 0.0_f64;
                for row in 0..rows {
                    dot += q[row * cols + i] * v[row];
                }
                r[i * cols + j] += dot;
                for row in 0..rows {
                    v[row] -= dot * q[row * cols + i];
                }
            }
        }

        let norm = v.iter().map(|&x| x * x).sum::<f64>().sqrt();
        r[j * cols + j] = norm;
        if norm > 1e-14 {
            let inv = 1.0 / norm;
            for row in 0..rows {
                q[row * cols + j] = v[row] * inv;
            }
        }
    }
    (q, r)
}

/// Symmetric cyclic Jacobi eigensolver returning eigenvalues sorted descending (clamped `>= 0.0`).
pub fn jacobi_symmetric_eigenvalues(sym: &mut [f64], n: usize) -> Vec<f64> {
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![sym[0].max(0.0)];
    }

    let trace_abs: f64 = (0..n).map(|i| sym[i * n + i].abs()).sum();
    let tol = (trace_abs / (n as f64)).max(1.0) * 1e-13;

    for _sweep in 0..64 {
        let mut max_off = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let a_pq = sym[p * n + q];
                let abs_pq = a_pq.abs();
                if abs_pq > max_off {
                    max_off = abs_pq;
                }
                if abs_pq <= tol {
                    continue;
                }
                let a_pp = sym[p * n + p];
                let a_qq = sym[q * n + q];
                let tau = (a_qq - a_pp) / (2.0 * a_pq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                sym[p * n + p] = a_pp - t * a_pq;
                sym[q * n + q] = a_qq + t * a_pq;
                sym[p * n + q] = 0.0;
                sym[q * n + p] = 0.0;

                for k in 0..n {
                    if k == p || k == q {
                        continue;
                    }
                    let a_kp = sym[k * n + p];
                    let a_kq = sym[k * n + q];
                    let new_kp = c * a_kp - s * a_kq;
                    let new_kq = s * a_kp + c * a_kq;
                    sym[k * n + p] = new_kp;
                    sym[p * n + k] = new_kp;
                    sym[k * n + q] = new_kq;
                    sym[q * n + k] = new_kq;
                }
            }
        }
        if max_off <= tol {
            break;
        }
    }

    let mut eigs: Vec<f64> = (0..n).map(|i| sym[i * n + i].max(0.0)).collect();
    eigs.sort_by(|a, b| b.total_cmp(a));
    eigs
}

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn deterministic_normal_matrix(rows: usize, cols: usize) -> Vec<f64> {
    let mut state = 0x5343_484C_4945_524E_u64;
    let total = rows * cols;
    let mut out = Vec::with_capacity(total);
    while out.len() < total {
        let u1 = ((splitmix64(&mut state) >> 11) as f64 + 1.0) / ((1_u64 << 53) as f64 + 1.0);
        let u2 = ((splitmix64(&mut state) >> 11) as f64) / ((1_u64 << 53) as f64);
        let mag = (-2.0 * u1.ln()).sqrt();
        let angle = std::f64::consts::TAU * u2;
        out.push(mag * angle.cos());
        if out.len() < total {
            out.push(mag * angle.sin());
        }
    }
    out
}

/// Compute top-k singular values and spectral/Frobenius metrics for a dense `rows x cols` matrix.
pub fn top_k_singular_values_dense(mat: &[f64], rows: usize, cols: usize, k: usize) -> SvdSummary {
    let k_eff = k.max(1);
    if rows == 0 || cols == 0 {
        return SvdSummary::zero();
    }
    let frob_sq: f64 = mat.iter().map(|&x| x * x).sum();
    if frob_sq <= 1e-30 {
        return SvdSummary::zero();
    }
    if rows == 1 || cols == 1 {
        return SvdSummary::from_singular_values(frob_sq, vec![frob_sq.sqrt()], k_eff);
    }

    let min_dim = rows.min(cols);
    if min_dim <= 64 {
        let mut gram = if rows <= cols {
            matmul_at_bt(mat, mat, rows, cols, rows)
        } else {
            matmul_ta_b(mat, mat, cols, rows, cols)
        };
        let eigs = jacobi_symmetric_eigenvalues(&mut gram, min_dim);
        let svals = eigs.into_iter().map(|e| e.sqrt()).collect();
        return SvdSummary::from_singular_values(frob_sq, svals, k_eff);
    }

    // Deterministic Halko-Martinsson-Tropp randomized subspace iteration.
    let ell = (k_eff + 8).min(min_dim);
    let omega = deterministic_normal_matrix(cols, ell);
    let y0 = matmul(mat, &omega, rows, cols, ell);
    let (mut q, _) = thin_qr(&y0, rows, ell);

    for _ in 0..4 {
        let z = matmul_ta_b(mat, &q, cols, rows, ell);
        let (qz, _) = thin_qr(&z, cols, ell);
        let y = matmul(mat, &qz, rows, cols, ell);
        (q, _) = thin_qr(&y, rows, ell);
    }

    // B = Q^T * A (ell x cols), then G = B * B^T (ell x ell).
    let b_proj = matmul_ta_b(&q, mat, ell, rows, cols);
    let mut gram = matmul_at_bt(&b_proj, &b_proj, ell, cols, ell);
    let eigs = jacobi_symmetric_eigenvalues(&mut gram, ell);
    let svals = eigs.into_iter().map(|e| e.sqrt()).collect();
    SvdSummary::from_singular_values(frob_sq, svals, k_eff)
}

/// Compute exact SVD summary of `scale * (B @ A)` where `B` is `(m x r)` and `A` is `(r x n)`
/// without materializing the dense `(m x n)` product when `m >= r && n >= r`.
pub fn exact_lora_svd(
    b: &[f64],
    m: usize,
    r: usize,
    a: &[f64],
    n: usize,
    scale: f64,
    k: usize,
) -> SvdSummary {
    let k_eff = k.max(1);
    if m == 0 || n == 0 || r == 0 || scale.abs() <= 1e-30 {
        return SvdSummary::zero();
    }
    if m < r || n < r {
        let mut dense = matmul(b, a, m, r, n);
        for v in &mut dense {
            *v *= scale;
        }
        return top_k_singular_values_dense(&dense, m, n, k_eff);
    }

    let (_, r_b) = thin_qr(b, m, r);
    let a_t = transpose(a, r, n);
    let (_, r_a) = thin_qr(&a_t, n, r);

    // M = scale * (R_B * R_A^T) has shape (r x r) and identical singular values to scale * (B * A).
    let mut core = matmul_at_bt(&r_b, &r_a, r, r, r);
    for v in &mut core {
        *v *= scale;
    }

    let frob_sq: f64 = core.iter().map(|&x| x * x).sum();
    if frob_sq <= 1e-30 {
        return SvdSummary::zero();
    }
    let mut gram = matmul_ta_b(&core, &core, r, r, r);
    let eigs = jacobi_symmetric_eigenvalues(&mut gram, r);
    let svals = eigs.into_iter().map(|e| e.sqrt()).collect();
    SvdSummary::from_singular_values(frob_sq, svals, k_eff)
}

fn frob_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = x - y;
            d * d
        })
        .sum::<f64>()
        .sqrt()
}

fn hstack_transposed(mats: &[&[f64]], rows: usize, cols: usize) -> Vec<f64> {
    let k = mats.len();
    let total_cols = k * rows;
    let mut out = vec![0.0_f64; cols * total_cols];
    for c in 0..cols {
        for (m_idx, mat) in mats.iter().enumerate() {
            for r in 0..rows {
                out[c * total_cols + m_idx * rows + r] = mat[r * cols + c];
            }
        }
    }
    out
}

fn extract_r_block(
    r_mat: &[f64],
    total_cols: usize,
    start_col: usize,
    block_cols: usize,
) -> Vec<f64> {
    let mut out = vec![0.0_f64; total_cols * block_cols];
    for i in 0..total_cols {
        for j in 0..block_cols {
            out[i * block_cols + j] = r_mat[i * total_cols + start_col + j];
        }
    }
    out
}

/// Exact `O(rows)`-invariant Gram matrix drift `||W_cand^T W_cand - W_base^T W_base||_F`
/// computed without catastrophic cancellation via stacked QR compression.
pub fn orthogonal_gram_drift(w_base: &[f64], w_cand: &[f64], rows: usize, cols: usize) -> f64 {
    if rows == 0 || cols == 0 {
        return 0.0;
    }
    if cols < 2 * rows {
        let g_c = matmul_ta_b(w_cand, w_cand, cols, rows, cols);
        let g_b = matmul_ta_b(w_base, w_base, cols, rows, cols);
        return frob_diff(&g_c, &g_b);
    }
    let total_k = 2 * rows;
    let stacked = hstack_transposed(&[w_cand, w_base], rows, cols);
    let (_, r_all) = thin_qr(&stacked, cols, total_k);
    let r_c = extract_r_block(&r_all, total_k, 0, rows);
    let r_b = extract_r_block(&r_all, total_k, rows, rows);
    let m_c = matmul_at_bt(&r_c, &r_c, total_k, rows, total_k);
    let m_b = matmul_at_bt(&r_b, &r_b, total_k, rows, total_k);
    frob_diff(&m_c, &m_b)
}

/// Exact `O(rows)`-invariant bilinear QK Gram drift
/// `||W_q_cand^T W_k_cand - W_q_base^T W_k_base||_F`.
pub fn bilinear_qk_gram_drift(
    wq_base: &[f64],
    wk_base: &[f64],
    wq_cand: &[f64],
    wk_cand: &[f64],
    rows: usize,
    cols: usize,
) -> f64 {
    if rows == 0 || cols == 0 {
        return 0.0;
    }
    if cols < 4 * rows {
        let g_c = matmul_ta_b(wq_cand, wk_cand, cols, rows, cols);
        let g_b = matmul_ta_b(wq_base, wk_base, cols, rows, cols);
        return frob_diff(&g_c, &g_b);
    }
    let total_k = 4 * rows;
    let stacked = hstack_transposed(&[wq_cand, wq_base, wk_cand, wk_base], rows, cols);
    let (_, r_all) = thin_qr(&stacked, cols, total_k);
    let r_qc = extract_r_block(&r_all, total_k, 0, rows);
    let r_qb = extract_r_block(&r_all, total_k, rows, rows);
    let r_kc = extract_r_block(&r_all, total_k, 2 * rows, rows);
    let r_kb = extract_r_block(&r_all, total_k, 3 * rows, rows);
    let m_c = matmul_at_bt(&r_qc, &r_kc, total_k, rows, total_k);
    let m_b = matmul_at_bt(&r_qb, &r_kb, total_k, rows, total_k);
    frob_diff(&m_c, &m_b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_lora_svd_matches_dense_svd() {
        let m = 24;
        let r = 4;
        let n = 16;
        let scale = 2.5;
        let b = deterministic_normal_matrix(m, r);
        let a = deterministic_normal_matrix(r, n);

        let lora_sum = exact_lora_svd(&b, m, r, &a, n, scale, 3);

        let mut dense = matmul(&b, &a, m, r, n);
        for v in &mut dense {
            *v *= scale;
        }
        let dense_sum = top_k_singular_values_dense(&dense, m, n, 3);

        assert!((lora_sum.frobenius_norm - dense_sum.frobenius_norm).abs() < 1e-10);
        assert!((lora_sum.spectral_norm - dense_sum.spectral_norm).abs() < 1e-10);
        assert!((lora_sum.stable_rank - dense_sum.stable_rank).abs() < 1e-10);
        for (s_l, s_d) in lora_sum
            .top_singular_values
            .iter()
            .zip(dense_sum.top_singular_values.iter())
        {
            assert!((s_l - s_d).abs() < 1e-10);
        }
    }

    #[test]
    fn randomized_svd_recovers_known_spectrum_above_64() {
        let rows = 128;
        let cols = 96;
        let (u, _) = thin_qr(&deterministic_normal_matrix(rows, 5), rows, 5);
        let (v, _) = thin_qr(&deterministic_normal_matrix(cols, 5), cols, 5);
        let target = [9.0_f64, 5.0, 2.5, 1.0, 0.25];
        let mut us = vec![0.0_f64; rows * 5];
        for i in 0..rows {
            for j in 0..5 {
                us[i * 5 + j] = u[i * 5 + j] * target[j];
            }
        }
        let mat = matmul_at_bt(&us, &v, rows, 5, cols);
        let summary = top_k_singular_values_dense(&mat, rows, cols, 3);
        assert!((summary.spectral_norm - 9.0).abs() < 1e-6);
        assert!((summary.top_singular_values[1] - 5.0).abs() < 1e-6);
        assert!((summary.top_singular_values[2] - 2.5).abs() < 1e-6);
        let expected_frob_sq: f64 = target.iter().map(|s| s * s).sum();
        assert!((summary.frobenius_norm - expected_frob_sq.sqrt()).abs() < 1e-8);
    }

    #[test]
    fn gram_drifts_are_invariant_under_orthogonal_gauge() {
        let rows = 8;
        let cols = 12;
        let wq_base = deterministic_normal_matrix(rows, cols);
        let wk_base = deterministic_normal_matrix(rows, cols);
        let (q_orth, _) = thin_qr(&deterministic_normal_matrix(rows, rows), rows, rows);

        let wq_rot = matmul(&q_orth, &wq_base, rows, rows, cols);
        let wk_rot = matmul(&q_orth, &wk_base, rows, rows, cols);

        let naive_diff: f64 = wq_rot
            .iter()
            .zip(wq_base.iter())
            .map(|(&c, &b)| (c - b) * (c - b))
            .sum::<f64>()
            .sqrt();
        assert!(naive_diff > 1.0);

        let self_drift = orthogonal_gram_drift(&wq_base, &wq_rot, rows, cols);
        let qk_drift = bilinear_qk_gram_drift(&wq_base, &wk_base, &wq_rot, &wk_rot, rows, cols);
        assert!(self_drift < 1e-10, "self_drift={self_drift}");
        assert!(qk_drift < 1e-10, "qk_drift={qk_drift}");
    }
}
