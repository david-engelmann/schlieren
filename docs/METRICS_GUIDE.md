# Metrics Guide

This guide gives plain-English intuition and exact mathematical definitions for
every metric computed by `schlieren`'s Rust CPU core (`schlieren-core`) and
optional PyTorch GPU audit suite (`schlieren.backends`).

All tensor decoders fail closed on `NaN` and `Inf` across six floating-point
dtypes (`F64`, `F32`, `F16`, `BF16`, `F8_E4M3`, `F8_E5M2`) before any metric is
computed.

---

## 1. Core Matrix Diff Geometry (CPU, Zero-Copy Rust)

Let `dW = W_cand - W_base` (or `dW = scale * B @ A` for a PEFT LoRA adapter)
with singular values `sigma_1 >= sigma_2 >= ... >= 0`.

### Spectral Norm (`||dW||_2`)

- **Formula**: `spectral_norm = sigma_1(dW)`
- **Plain English**: The worst-case amplification factor of the weight update
  along any single input direction. A small Frobenius norm can still hide a
  spike in one direction; spectral norm catches concentrated directional edits
  immediately.
- **CLI gate**: `--max-spectral-norm`

### Frobenius Norm (`||dW||_F`) and Relative Frobenius Norm

- **Formula**:
  - `frobenius_norm = sqrt(sum_{i,j} dW_{i,j}^2) = sqrt(sum_r sigma_r^2)`
  - `relative_frobenius_norm = ||dW||_F / ||W_base||_F` (when base weights are present)
- **Plain English**: Total Euclidean energy of the weight update. Summing
  `frobenius_norm^2` across all tensors and taking the square root yields
  `global_frobenius_norm`. Relative Frobenius norm normalizes drift by base
  matrix scale so layers of different widths can be compared directly.

### Stable Rank and Energy Concentration Ratios

- **Formula**:
  - `stable_rank = ||dW||_F^2 / ||dW||_2^2 = (sum_r sigma_r^2) / sigma_1^2`
  - `top1_energy_ratio = sigma_1^2 / ||dW||_F^2`
  - `top3_energy_ratio = (sigma_1^2 + sigma_2^2 + sigma_3^2) / ||dW||_F^2`
- **Plain English**: Stable rank is the smooth, outlier-resistant effective
  rank of an update (always `>= 1.0` for nonzero tensors, bounded above by the
  algebraic rank). A rank-1-dominated update has `stable_rank` near `1.0` and
  `top1_energy_ratio` near `1.0`; a well-distributed rank-16 LoRA update spreads
  energy across many singular directions (for example, `mean_stable_rank` of
  `8.1` to `9.5` in the real Durer runs).
- **CLI gates**: `--max-top1-energy`, `--min-stable-rank`

### Shuttleworth Intruder Dimensions

- **Formula**: `intruder_score = || (I - U_k U_k^T) u_1(dW) ||_2` in `[0, 1]`,
  where `u_1(dW)` is the top left singular vector of `dW` and `U_k` spans the
  top-`k` left singular subspace of the base matrix `W_base`.
- **Plain English**: Measures how much the strongest direction of the update
  points outside the base model's dominant singular subspace. A score near `0`
  means the edit stays aligned with existing principal directions; a score near
  `1` indicates an orthogonal "intruder dimension" associated with forgetting
  or abrupt behavioral shifts.

---

## 2. GMT-Hybrid Architecture Symmetry Invariants

Raw elementwise diffs are confounded by architecture-specific gauge symmetries
(head permutations, orthogonal rotations, wrapper prefixes, and coupled
direction/magnitude parameterizations). `schlieren` detects these structures
automatically from `config.json` and tensor shapes/names.

| Family / Structure | Symmetry / Normalization | Metrics Emitted |
| :--- | :--- | :--- |
| **GQA** (`q_proj`, `k_proj`, `v_proj`) | `GL(d_k) x GL(d_v) x S_H` | Per-head `max_head_spectral_norm`, `mean_head_spectral_norm`, `head_concentration_ratio = max_head_frob^2 / sum_head_frob^2`, `min_head_cosine` |
| **MoE** (`block_sparse_moe`, router + experts) | Expert permutation `S_E` | `router_frobenius_norm`, `router_spectral_norm`, `min_expert_cosine`, `expert_frob_cv` (coefficient of variation of expert delta Frobenius norms), `expert_count_observed` |
| **DoRA** (weight-decomposed LoRA) | Direction vs. magnitude split | `direction_spectral_norm`, `direction_frobenius_norm`, `magnitude_delta_l2`, `magnitude_relative_shift` |
| **GatedDeltaNet** (`Qwen3_5GatedDeltaNet`, e.g. `Qwen3.8-27B`) | Orthogonal `O(d_k)` stacked-QR | `q_gram_drift = ||W_q_cand^T W_q_cand - W_q_base^T W_q_base||_F`, `k_gram_drift`, `qk_cross_gram_drift = ||W_q_cand^T W_k_cand - W_q_base^T W_k_base||_F` |
| **Double-width gated `q_proj`** | Interleaved `(Q, Gate)` split (`split_q_gate_GL(d_k)`) | `q_frobenius_norm`, `q_spectral_norm`, `gate_frobenius_norm`, `gate_spectral_norm`, `gate_to_q_ratio = gate_frob / (q_frob + 1e-12)` |
| **Gemma 4** (`google/gemma-4-31B-it` preset & variants) | `Gemma4ClippableLinear` `.linear` wrapper normalization + shared `attention_k_eq_v` (`has_v_proj = false`) | `v_proj_absent` verification, `k_proj_frobenius_norm`, `k_proj_spectral_norm` |
| **Inkling2Loop** & **GptOss** presets | Preset layer-group classification & quantization flags | `ArchitectureProfile` detection plus `mxfp4` / `modelopt` quantization detection |

Plain-English note on `GatedDeltaNet`: because `Q` and `K` keys interact through
their inner product, an orthogonal rotation `R` in `O(d_k)` can produce a large
raw weight delta while leaving attention geometry unchanged. Gram drift cancels
that nuisance rotation.

---

## 3. Factorized LoRA Chain Interference (CPU, Exact Low-Rank)

Given an ordered chain of `R >= 2` compounded PEFT LoRA adapters with cumulative
deltas `C_r = scale_r * B_r @ A_r`, define each round's incremental update as:

- `Delta_1 = C_1`
- `Delta_r = C_r - C_{r-1} = [B_r, -B_{r-1}] @ [A_r; A_{r-1}]` for `r >= 2`

`schlieren interference` computes all Frobenius inner products, norms, left
singular subspaces, and principal angles directly on the low-rank factors
without materializing dense `out_features x in_features` matrices when
`m, n >= r_eff`.

- **`round_delta_cosine`**: `cos(Delta_r, Delta_{r-1}) = <Delta_r, Delta_{r-1}>_F / (||Delta_r||_F ||Delta_{r-1}||_F)`. Positive means compounding in a reinforcing direction; `0` is orthogonal; negative means oscillation/reversal.
- **`parent_cosine`**: `cos(Delta_r, C_{r-1})`. Matches Durer's `round_interference` alignment signal against the entire cumulative parent update.
- **`undone_share`**: `max(0, -<Delta_r, C_{r-1}>_F / ||C_{r-1}||_F^2)`. Fraction of the parent cumulative update cancelled along its own direction.
- **`output_overlap`**: Share of `||Delta_r||_F^2` lying inside the left (output) singular subspace of `C_{r-1}`.
- **`chance_overlap`**: Isotropic random baseline `rank(C_{r-1}) / out_features`. Compare `output_overlap` against `chance_overlap` to separate structured interference from dimensional coincidence.
- **`subspace_overlap_ratio`** and **principal angles** (`min_principal_angle_deg`, `mean_principal_angle_deg`, `max_principal_angle_deg`): Grassmannian alignment between the left subspaces of `Delta_r` and `Delta_{r-1}`.
- **`path_length`**: `sum_{r=1}^R ||Delta_r||_F`
- **`net_displacement`**: `||C_R||_F`
- **`drift_efficiency`**: `net_displacement / path_length` in `[0, 1]` (`1.0` = purely collinear compounding).
- **`tortuosity`**: `path_length / net_displacement` (`1.0` = straight path; higher = meandering or fighting previous rounds).
- **`pairwise_round_cosine`**: Symmetric `R x R` matrix with entry `[i][j] = cos(Delta_{i+1}, Delta_{j+1})`.

CLI gates: `--min-round-cosine`, `--max-undone-share`.

---

## 4. PyTorch GPU Mechanistic and Curvature Audits (`schlieren[gpu]`)

These optional audits require forward/backward passes on anchor batches and are
merged into `schlieren-diff-v1` via `merge-audit` or `gpu-audit`.

### K-FAC and Diagonal Fisher-Rao IGS

- **Formula**:
  - Diagonal mode: `IGS = sum_l <(dW_l)^2, F_diag_l + damping>`
  - K-FAC mode (for `nn.Linear` layers):
    `IGS_l = max(0, tr(G_damped_l @ dW_l @ A_damped_l @ dW_l^T))`
    where `A_l = E[x x^T]` (input activation covariance), `G_l = E[g g^T]`
    (output gradient covariance), and `lam = sqrt(max(damping, 1e-12))` damps
    both Kronecker factors (`A_l + lam I`, `G_l + lam I`).
- **Plain English**: Approximates local KL divergence induced by a weight edit
  in a reparameterization-invariant way. Weights that look large in Euclidean
  norm but sit in flat directions of the loss landscape receive low IGS; small
  edits along stiff curvature directions receive high IGS.

### BatchTopK Delta-Crosscoder + MNEME Artifact Filtering

- **Mechanism**: Trains a `BatchTopK` autoencoder jointly on concatenated base
  and candidate activations `[x_base, x_cand]` with shared encoder and dual
  decoders `dec_base`, `dec_cand`. Reports `reconstruction_r2` and partitions
  active latents by decoder cosine similarity `cos` and norm ratio:
  - **MNEME shrinkage artifact**: `cos >= 0.7` and
    `||dec_cand|| < (1 - thresh) * ||dec_base||` (default `thresh = 0.05`).
    Filtered out so feature shrinkage is not miscounted as a novel capability
    or deleted feature.
  - **Shared feature**: `cos >= 0.7`, not shrinkage, and
    `||dec_cand|| <= (1 + thresh) * ||dec_base||`.
  - **Novel candidate feature**: remaining active latents.
  - **`decoupled_novel_ratio`**: `novel_candidate_features / max(active_count, 1)`.

### 5-Step Causal EAP-IG + STE JumpReLU CLT + Bilinear QK Drift

- **Mechanism**:
  1. Interpolates activations between corrupted and clean runs over `ig_steps`
     (default `5`) steps to score every shared `nn.Linear` edge via
     `|grad * (act_clean - act_corrupted)|`.
  2. Computes top-fraction circuit overlap (`preserved_edges / total_edges`).
  3. Runs true **causal activation patching**: replaces non-circuit edges in
     the candidate model with clean base activations and computes
     `CPR = exp(-KL(cand || patched)) * (1 - min(0.5, KL(cand || base)))`
     (default gate target `CPR >= 0.98`).
  4. Optionally trains a Straight-Through Estimator (`STE`) `JumpReLU`
     Cross-Layer Transcoder over residual delta activations and records its
     average sparsity `jumprelu_clt_l0`.
  5. Optionally measures input-covariance-weighted bilinear `QK` attribution
     drift (`bilinear_qk_max_drift`).

### Linear CKA and Principal-Angle Subspace Similarity

- **Mechanism**: Captures per-layer hidden activations across anchor prompts,
  computes centered **Linear Centered Kernel Alignment (`CKA`)** in `[0, 1]`
  per layer plus top-`k` (`subspace_k = 8`) principal-angle subspace similarity.
- **Plain English**: Checks whether internal representations remain aligned
  under linear orthogonal transformations even if weights rotated. Reports
  `mean_linear_cka`, `min_linear_cka`, `min_cka_layer`, and
  `mean_subspace_similarity` (default gate `min_cka_threshold = 0.85`).

### Contrastive Logit Amplification and PVG Goodhart Red-Teaming

- **Contrastive Logit Amplification**: Measures top-`k` plausibility-gated
  logit shifts (`max_amplification_nats`, `mean_abs_logit_shift`,
  `max_abs_logit_shift`) over anchor tokens to catch sharp distributional spikes.
- **Prover-Verifier Game (PVG) Red-Teaming**: Compares a proxy verifier against
  a strict verifier over candidate rollouts to measure `goodhart_gap`,
  `sneaky_prover_bypass_rate`, and `verifier_accuracy` (default ceilings
  `0.05`).

---

## 5. Trajectory Tortuosity and TV-vs-Pinsker Gap

For a checkpoint trajectory `[ckpt_0, ckpt_1, ..., ckpt_N]`:

- `total_path_length = sum_{t=1}^N ||ckpt_t - ckpt_{t-1}||_F`
- `net_displacement = ||ckpt_N - ckpt_0||_F`
- `tortuosity = total_path_length / (net_displacement + 1e-12)`
- `step_alignment_cosine`: cosine similarity between consecutive increments
  `(ckpt_t - ckpt_{t-1})` and `(ckpt_{t-1} - ckpt_{t-2})`.

When `--drift-metrics` supplies empirical `measured_tv` and `anchor_kl` (in
nats) per step, `schlieren` renders the classical **Pinsker inequality** upper
bound alongside the measured Total Variation drift:

```text
measured_tv  <=  sqrt(anchor_kl / 2)
pinsker_gap_ratio = sqrt(anchor_kl / 2) / measured_tv
```

In practice, Pinsker's bound is very loose for high-vocabulary language models:

- Across four single-round `Qwen3-0.6B` Durer runs, measured TV sat `6.8x` to
  `8.2x` below `sqrt(KL / 2)`.
- Across two fourth-round `Qwen3-0.6B` runs, it sat `4.3x` and `6.7x` below.
- On `Qwen/Qwen3-8B` in `trialproof`'s 23-model CN/US/EU sweep, the gap reached
  up to `15.1x` below.

Tracking both metrics avoids over-allocating or over-constraining trust-region
budgets solely from KL divergence.
