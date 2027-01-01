# Real Checkpoint Case Study: 18 GPU-Trained Durer LoRA Checkpoints

This case study documents real weight-diff geometry extracted on an NVIDIA L4
GPU from 18 LoRA checkpoints across 9 Durer post-training runs. Every number in
this document is copied verbatim from
[`docs/real_diffs/durer_lora_geometry.json`](real_diffs/durer_lora_geometry.json)
(schema `schlieren-real-diffs-summary-v1`, source
`My Drive/durer-runs/schlieren-real-diffs/index.json`, extracted 2026-12-29 on
NVIDIA L4).

You can reproduce all summary tables and segment averages locally with:

```bash
python3 examples/01_inspect_real_durer_geometry.py
```

---

## 1. Full Inventory (18 Checkpoints, 9 Runs)

Each run records two checkpoints: `best_in_budget` and `final`.

| Run Slug | Checkpoint | Modules (`layer_count`) | Global Frobenius | Mean Stable Rank | Max Spectral Norm |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `gemma-4-12b-it-klguard` | `best_in_budget` | 328 | 0.962970 | 9.0350 | 0.032410 |
| `gemma-4-12b-it-klguard` | `final` | 328 | 1.213868 | 9.3609 | 0.038842 |
| `gemma-4-12b-klguard` | `best_in_budget` | 328 | 0.452497 | 9.4853 | 0.014046 |
| `gemma-4-12b-klguard` | `final` | 328 | 0.616153 | 8.9383 | 0.020315 |
| `gemma-4-e4b-it-klguard` | `best_in_budget` | 204 | 1.010232 | 8.1156 | 0.036142 |
| `gemma-4-e4b-it-klguard` | `final` | 204 | 1.010232 | 8.1156 | 0.036142 |
| `gpt-oss-20b-harmony-lr4e4` | `best_in_budget` | 96 | 0.684571 | 8.6586 | 0.042278 |
| `gpt-oss-20b-harmony-lr4e4` | `final` | 96 | 0.875066 | 8.7101 | 0.051844 |
| `inkling-2-mini-base-lr4e4` | `best_in_budget` | 168 | 0.976457 | 9.4909 | 0.038875 |
| `inkling-2-mini-base-lr4e4` | `final` | 168 | 1.187927 | 9.4663 | 0.048278 |
| `ministral-3-3b-lr2e5` | `best_in_budget` | 182 | 0.157575 | 8.1400 | 0.007709 |
| `ministral-3-3b-lr2e5` | `final` | 182 | 0.157575 | 8.1400 | 0.007709 |
| `olmo-3-1025-7b-lr2e5` | `best_in_budget` | 224 | 0.317874 | 9.3573 | 0.009990 |
| `olmo-3-1025-7b-lr2e5` | `final` | 224 | 0.317874 | 9.3573 | 0.009990 |
| `qwen3-8b-klguard` | `best_in_budget` | 252 | 0.545272 | 8.4391 | 0.019801 |
| `qwen3-8b-klguard` | `final` | 252 | 0.731068 | 8.6261 | 0.026527 |
| `qwen3-8b-klguard-v2` | `best_in_budget` | 252 | 0.471558 | 8.2439 | 0.018412 |
| `qwen3-8b-klguard-v2` | `final` | 252 | 0.657878 | 8.4454 | 0.024961 |

Notes on the summary table:

- For `gemma-4-e4b-it-klguard`, `ministral-3-3b-lr2e5`, and
  `olmo-3-1025-7b-lr2e5`, `best_in_budget` and `final` have identical metric
  values, indicating the final checkpoint was also the selected best-in-budget
  checkpoint.
- Across all 18 checkpoints, module-level `mean_stable_rank` stays tightly
  clustered between `8.1156` and `9.4909`, while `global_frobenius_norm` spans
  a `7.7x` range (`0.157575` on `ministral-3-3b-lr2e5` to `1.213868` on
  `gemma-4-12b-it-klguard` `final`) and `max_spectral_norm` spans a `6.7x` range
  (`0.007709` to `0.051844` on `gpt-oss-20b-harmony-lr4e4` `final`).

---

## 2. Spotlight: `Gemma-4-E4B-it` 42-Layer Stable-Rank Phase Shift

The summary JSON includes full per-layer curves (`mean_spec`, `mean_sr`, `frob`)
for five `best_in_budget` checkpoints. The most striking structural pattern in
the dataset appears in `gemma-4-e4b-it-klguard` (`Gemma-4-E4B-it (open-v1)`,
42 layers, 204 adapted modules, `global_frobenius_norm = 1.010232`,
`max_spectral_norm = 0.036142`).

A single scalar summary hides a sharp three-regime depth phase transition:

| Layer Band | Layer Count | Mean `mean_sr` | Mean `mean_spec` | Mean `frob` | Key Extrema |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `L0-11` | 12 | `5.3914` | `0.01249` | `0.14078` | Min `mean_sr = 5.171` at `L8` |
| `L12-17` | 6 | `9.3220` | `0.02239` | `0.14234` | Jump at `L12`: `5.367 -> 9.005` (`mean_sr`), `0.01257 -> 0.02287` (`mean_spec`) |
| `L18-22` | 5 | `9.6500` | `0.02237` | `0.14617` | Transition shelf (`L18` hits `10.408`) |
| `L23-41` | 19 | `10.3417` | `0.02523` | `0.17078` | Peak `mean_sr = 10.975` at `L25`; max `frob = 0.17246` at `L23` and `L31`; max `mean_spec = 0.02635` at `L41` |
| `L18-41` (combined) | 24 | `10.1976` | `0.02463` | `0.16565` | Upper-half plateau |

Three concrete takeaways from the numbers:

1. **Step discontinuity at Layer 12 (`L11 -> L12`)**: `mean_sr` jumps by `+67.8%`
   (`5.367 -> 9.005`) and `mean_spec` jumps by `+81.9%` (`0.01257 -> 0.02287`),
   even though per-layer Frobenius norm barely moves (`0.14079 -> 0.14311`).
   A global Frobenius gate is completely blind to this regime change.
2. **Energy step at Layer 23 (`L22 -> L23`)**: per-layer `frob` jumps from
   `0.14915` to `0.17246` (`+15.6%`) and `mean_spec` jumps from `0.02286` to
   `0.02548` (`+11.5%`), staying elevated through `L41` (`mean_frob = 0.17078`,
   `mean_sr = 10.3417`).
3. **Summary vs. unweighted layer mean**: the JSON summary reports
   `mean_stable_rank = 8.1156` across the 204 modules, whereas the unweighted
   average of the 42 per-layer `mean_sr` values is `8.6993`. Because `204 / 42`
   is not an integer, module counts vary across depth bands (the early low-rank
   layers carry more modules or contribute differently to the module-level
   average). Comparing module-level summaries with per-layer curves is essential
   when interpreting heterogeneous architectures.

Exact boundary layer values around the transitions in `gemma-4-e4b-it-klguard`:

| Layer | `mean_spec` | `mean_sr` | `frob` |
| ---: | ---: | ---: | ---: |
| `L8` (min `mean_sr`) | `0.01282` | `5.171` | `0.14276` |
| `L11` | `0.01257` | `5.367` | `0.14079` |
| `L12` (step 1) | `0.02287` | `9.005` | `0.14311` |
| `L17` | `0.02223` | `9.588` | `0.14346` |
| `L18` | `0.02151` | `10.408` | `0.14596` |
| `L22` | `0.02286` | `9.631` | `0.14915` |
| `L23` (step 2) | `0.02548` | `10.23` | `0.17246` |
| `L25` (peak `mean_sr`) | `0.0244` | `10.975` | `0.17053` |
| `L31` (tied max `frob`) | `0.02567` | `10.219` | `0.17246` |
| `L41` (max `mean_spec`) | `0.02635` | `9.252` | `0.16766` |

---

## 3. Cross-Model Layer-Curve Comparison (`best_in_budget`)

Summary statistics across all five checkpoints with stored per-layer curves in
`docs/real_diffs/durer_lora_geometry.json`:

| Curve Key | Label | Layers | Modules | Global Frob | Summary Mean SR | Unweighted Layer Mean SR | Max Spec (Global) | Min `mean_sr` (Layer) | Max `mean_sr` (Layer) | Max `mean_spec` (Layer) | Max `frob` (Layer) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- | :--- | :--- |
| `qwen3-8b-klguard-v2` | `Qwen3-8B (tpl1-v2)` | 36 | 252 | 0.471558 | 8.2439 | 8.2439 | 0.018412 | `7.273` (`L33`) | `9.533` (`L1`) | `0.01061` (`L28`) | `0.08311` (`L27`) |
| `qwen3-8b-klguard` | `Qwen3-8B (open-v1)` | 36 | 252 | 0.545272 | 8.4391 | 8.4391 | 0.019801 | `7.711` (`L34`) | `9.589` (`L1`) | `0.01149` (`L21`) | `0.09492` (`L0`) |
| `gemma-4-12b-it-klguard` | `Gemma-4-12B-it (open-v1)` | 48 | 328 | 0.962970 | 9.0350 | 9.0338 | 0.032410 | `8.213` (`L42`) | `9.957` (`L12`) | `0.02051` (`L47`) | `0.16226` (`L47`) |
| `gemma-4-e4b-it-klguard` | `Gemma-4-E4B-it (open-v1)` | 42 | 204 | 1.010232 | 8.1156 | 8.6993 | 0.036142 | `5.171` (`L8`) | `10.975` (`L25`) | `0.02635` (`L41`) | `0.17246` (`L23`) |
| `ministral-3-3b-lr2e5` | `Ministral-3-3B (lr=2e-5)` | 26 | 182 | 0.157575 | 8.1400 | 8.1400 | 0.007709 | `6.434` (`L25`) | `9.196` (`L6`) | `0.00471` (`L25`) | `0.0338` (`L25`) |

Notice that for the uniform 7-module-per-layer architectures
(`qwen3-8b-klguard-v2`: `252 = 36 * 7`, `qwen3-8b-klguard`: `252 = 36 * 7`,
`ministral-3-3b-lr2e5`: `182 = 26 * 7`), the summary `mean_stable_rank` and the
unweighted layer-curve mean match identically to four decimal places.

### `Qwen3-8B` `tpl1-v2` (36L) vs. `open-v1` (36L)

- Tighter budget drift on `tpl1-v2`: `global_frobenius_norm` drops from
  `0.545272` (`open-v1`) to `0.471558` (`tpl1-v2`, `-13.5%`), and
  `max_spectral_norm` drops from `0.019801` to `0.018412` (`-7.0%`).
- Both runs show the same smooth depth slope: higher stable rank in early
  layers (`L1` peaks at `9.533` in `tpl1-v2` and `9.589` in `open-v1`), tapering
  down toward deeper layers (`L33` minimum `7.273` in `tpl1-v2`; `L34` minimum
  `7.711` in `open-v1`).
- In `final` checkpoints, `tpl1-v2` reaches `global_frobenius_norm = 0.657878`
  (`max_spectral_norm = 0.024961`) vs. `0.731068` (`0.026527`) for `open-v1`.

### `Gemma-4-12B-it` (48L)

- Uniformly high stable rank across all 48 layers (`mean_sr` ranges from
  `8.213` at `L42` to `9.957` at `L12`), with NO low-rank early-layer regime
  like `Gemma-4-E4B-it`.
- Most concentrated drift lands on the final layer `L47`, which holds both the
  peak `mean_spec = 0.02051` and peak `frob = 0.16226`.
- Note the summary-vs-unweighted difference is tiny (`9.0350` vs. `9.0338`)
  across `328` modules.

### `Ministral-3-3B` (26L)

- Smallest overall perturbation in the suite (`global_frobenius_norm = 0.157575`,
  `max_spectral_norm = 0.007709`, mean layer `frob = 0.03089`).
- Exhibits a pronounced late-layer rank compression: `mean_sr` peaks at `9.196`
  (`L6`) and drops smoothly to `6.434` at `L25`, while `L25` simultaneously hits
  the highest `mean_spec = 0.00471` and `frob = 0.0338`.

---

## 4. Why This Matters for Post-Training Gates

- **Scalar thresholds miss depth structure**: `gemma-4-e4b-it-klguard` and
  `ministral-3-3b-lr2e5` share nearly identical summary `mean_stable_rank`
  (`8.1156` vs. `8.1400`), yet their layerwise geometry is nearly inverted:
  `Gemma-4-E4B-it` concentrates low stable rank in `L0-11` (`5.3914`) and rises
  to `10.3417` in `L23-41`, whereas `Ministral-3-3B` starts high (`9.196` at
  `L6`) and compresses toward `6.434` at `L25`.
- **Inspect interactively**: explore all five curves and the 18-checkpoint
  summary in the live showcase at
  [`https://schlieren.durer.online/#diagnostics`](https://schlieren.durer.online/#diagnostics).
