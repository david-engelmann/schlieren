<p align="center">
  <img src="https://raw.githubusercontent.com/david-engelmann/schlieren/main/docs/assets/schlieren-banner.jpg" alt="schlieren: White-Box Weight-Diff, Mechanistic Circuit Audits, Rust and PyTorch" width="100%"/>
</p>

<h1 align="center">schlieren</h1>

<p align="center">
  <strong>Zero-copy white-box weight-diff, factorized LoRA interference, and Ed25519 MechEval diagnostics for open-weight models.</strong>
</p>

<p align="center">
  <a href="https://github.com/david-engelmann/schlieren/actions/workflows/ci.yml"><img src="https://github.com/david-engelmann/schlieren/actions/workflows/ci.yml/badge.svg" alt="CI"/></a>
  <a href="https://crates.io/crates/schlieren"><img src="https://img.shields.io/crates/v/schlieren.svg" alt="crates.io"/></a>
  <a href="https://pypi.org/project/schlieren/"><img src="https://img.shields.io/pypi/v/schlieren.svg" alt="PyPI"/></a>
  <a href="https://docs.rs/schlieren-core"><img src="https://docs.rs/schlieren-core/badge.svg" alt="docs.rs"/></a>
  <a href="https://github.com/david-engelmann/schlieren/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License: Apache-2.0"/></a>
</p>

<p align="center">
  <a href="https://schlieren.durer.online/"><strong>schlieren.durer.online</strong></a> |
  <a href="https://schlieren.durer.online/#diagnostics">Real-Checkpoint Explorer</a> |
  <a href="https://schlieren.durer.online/demo_card.html">Model Diff Card</a> |
  <a href="https://schlieren.durer.online/trajectory_demo.html">Trajectory Card</a> |
  <a href="https://schlieren.durer.online/interference_demo.html">LoRA Interference Card</a>
</p>

Named after Schlieren optical imaging, which reveals invisible refractive
density gradients, **schlieren** pairs a **zero-copy parallel Rust CPU core**
with optional **PyTorch GPU mechanistic and curvature audits**. It emits
single-file, zero-CDN, strictly ASCII **HTML5 diagnostic cards** and strict
**Ed25519 `MechEval` attestations** for open-weight checkpoints (`Qwen3`,
`Qwen3.5`, `Gemma 4`, `Ministral`, `Apertus`, `gpt-oss`, `Inkling-2-Mini`,
`Llama`, `DeepSeek`, `Mixtral`, `safetensors`, `GGUF` v2/v3, `mxfp4`/`modelopt`
quant detection, PEFT `LoRA`/`rsLoRA`/`DoRA`, and `TinyLoRA`).

---

## Interactive Model Diff Card

<a href="https://schlieren.durer.online/demo_card.html">
  <img src="https://raw.githubusercontent.com/david-engelmann/schlieren/main/docs/assets/money-shot-diff-card.png" alt="schlieren interactive HTML5 Model Diff Card showing GATE PASS and Ed25519 ATTESTED badges, spectral and Frobenius norm charts, stable rank curves, GMT-Hybrid invariants, K-FAC Fisher-Rao IGS, and Linear CKA" width="100%"/>
</a>

<p align="center"><em>Spotlight: in real GPU-trained 42-layer <code>Gemma-4-E4B-it</code> LoRA geometry, stable rank jumps through a three-regime phase shift (<code>5.39 -> 9.32 -> 10.34</code>, peak <code>10.975</code> at L25) that global Frobenius norms miss.</em></p>

## Real Checkpoint Highlight (18 Durer LoRA Checkpoints, 9 Runs)

Selected `best_in_budget` curves extracted verbatim from
[`docs/real_diffs/durer_lora_geometry.json`](docs/real_diffs/durer_lora_geometry.json)
(NVIDIA L4, 2026-12-29):

| Model Curve | Layers | Modules | Global Frob | Mean SR (Summary) | Max Spec | Notable Depth Structure |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `Gemma-4-E4B-it (open-v1)` | 42 | 204 | 1.010232 | 8.1156 | 0.036142 | 3-regime phase shift: `L0-11` (`5.3914`) -> `L12-17` (`9.3220`) -> `L23-41` (`10.3417`), peak `10.975` at `L25` |
| `Qwen3-8B (tpl1-v2)` | 36 | 252 | 0.471558 | 8.2439 | 0.018412 | Smooth slope: `9.533` (`L1`) down to `7.273` (`L33`); `-13.5%` Frob vs. `open-v1` |
| `Gemma-4-12B-it (open-v1)` | 48 | 328 | 0.962970 | 9.0350 | 0.032410 | Uniformly high SR (`8.213`-`9.957`); peak `frob=0.16226` & `spec=0.02051` at `L47` |
| `Ministral-3-3B (lr=2e-5)` | 26 | 182 | 0.157575 | 8.1400 | 0.007709 | Late-layer compression: `9.196` (`L6`) down to `6.434` (`L25`, max `spec=0.00471`) |

Read the complete 18-checkpoint breakdown in
[docs/REAL_CHECKPOINT_CASE_STUDY.md](docs/REAL_CHECKPOINT_CASE_STUDY.md) or run
`python3 examples/01_inspect_real_durer_geometry.py`.

## Trajectory (TV vs. Pinsker KL) &amp; Multi-Round LoRA Interference

<p align="center">
  <a href="https://schlieren.durer.online/trajectory_demo.html">
    <img src="https://raw.githubusercontent.com/david-engelmann/schlieren/main/docs/assets/money-shot-trajectory.png" alt="schlieren Trajectory Card showing Measured Mean TV vs. Pinsker KL Upper Bound sqrt(KL/2) and diverging round-to-round cosine heatmap" width="49%"/>
  </a>
  <a href="https://schlieren.durer.online/interference_demo.html">
    <img src="https://raw.githubusercontent.com/david-engelmann/schlieren/main/docs/assets/money-shot-interference.png" alt="schlieren LoRA Chain Interference Card showing Drift Efficiency, Path Tortuosity, cosine heatmap, per-layer drift curves, and round transition table" width="49%"/>
  </a>
</p>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/david-engelmann/schlieren/main/docs/assets/tv-vs-pinsker-dark.png"/>
  <img src="https://raw.githubusercontent.com/david-engelmann/schlieren/main/docs/assets/tv-vs-pinsker-light.png" alt="Measured total-variation drift runs 6.8x to 8.2x below the Pinsker KL bound sqrt(KL / 2) across four single-round Qwen3-0.6B runs" width="100%"/>
</picture>

Across four single-round `Qwen3-0.6B` runs, measured TV drift sat `6.8x` to
`8.2x` below the Pinsker KL bound `sqrt(KL / 2)` (and `4.3x` / `6.7x` below in
two fourth-round runs; up to **`15.1x` below** on `Qwen/Qwen3-8B` in
`trialproof`'s 23-model CN/US/EU sweep). `schlieren v0.5.1` visualizes that gap
natively alongside **exact factorized LoRA chain interference** without
materializing dense `B @ A` matrices.

## Capabilities at a Glance

| Layer | Highlights |
| :--- | :--- |
| **Rust CPU Core** (`schlieren-core`) | Zero-copy `memmap2` single/sharded `safetensors` and **GGUF v2/v3** (`F32`, `F16`, `BF16`, `Q4_0`, `Q8_0`), parallel `std::thread::scope` diffing, fail-closed `NaN`/`Inf` rejection across 6 dtypes (`F64`, `F32`, `F16`, `BF16`, `F8_E4M3`, `F8_E5M2`), exact factorized QR + Jacobi SVD, **Shuttleworth Intruder Dimension** scores, **Merge Verifier** (`W_merged == W_base + scale * B @ A`), **Trajectory** tortuosity, and **Factorized LoRA Chain Interference**. |
| **GMT-Hybrid Symmetry** | Per-head GQA `S_H` decomposition, `MoE` router drift and expert specialization (`expert_frob_cv`, `min_expert_cosine`), `DoRA` direction vs. magnitude split, `GatedDeltaNet` orthogonal `O(d_k)` stacked-QR self/cross-Gram drift, interleaved gated `q_proj` splitting, `Gemma4ClippableLinear` `.linear` wrapper normalization, `Gemma 4` shared `attention_k_eq_v` layers, `Inkling2Loop` and `GptOss` presets, and `mxfp4`/`modelopt` quantization detection. |
| **PyTorch GPU Audits** (`schlieren.backends`) | `K-FAC` and diagonal **Fisher-Rao IGS**, `BatchTopK` **Delta-Crosscoder + MNEME** artifact filtering, 5-step causal **EAP-IG** (`>= 98%` CPR target) + STE `JumpReLU` CLT + bilinear `QK` drift, **Linear CKA** representation drift, **Contrastive Logit Amplification**, **PVG** Goodhart red-teaming, built-in OOD probe pack, and zero-download remote HF Hub `Range` header inspection. |
| **Reports &amp; Attestations** (`schlieren-report`) | Single-file, zero-CDN, XSS-escaped ASCII HTML5 **Model Diff**, **Trajectory** (TV vs. Pinsker KL + cosine heatmap), and **LoRA Interference** cards; ASCII `--summary` terminal tables; strict Ed25519 attestations (`schlieren-mecheval-v2`, legacy `schlieren-mecheval-v1` verify, native `durer-mech-eval-v1`, and `DURER-COMMIT-V1` witness compatibility). |

## Architecture

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/david-engelmann/schlieren/main/docs/assets/architecture-dark.png"/>
  <img src="https://raw.githubusercontent.com/david-engelmann/schlieren/main/docs/assets/architecture-light.png" alt="schlieren four-stage architecture from open-weight checkpoints through Rust CPU core and PyTorch GPU audits to zero-CDN HTML5 cards and Ed25519 attestations" width="100%"/>
</picture>

| Crate / Module | Role |
| :--- | :--- |
| `schlieren-core` | Pure-Rust zero-copy loaders, SVD/interference geometry, `GMT-Hybrid` invariants, and Ed25519 crypto (zero C/BLAS deps) |
| `schlieren-report` | Single-file zero-CDN HTML5 card renderers, inline SVG charts, and compact terminal summaries |
| `schlieren` (CLI) | Native binary (`diff`, `inspect`, `trajectory`, `interference`, `verify-merge`, `report`, `merge-audit`, `keygen`, `attest`, `verify`, `arch`) |
| `schlieren-py` | PyO3 `abi3` native extension (`schlieren._native`) backing `pip install schlieren` and `python -m schlieren` |
| `schlieren.backends` | Optional PyTorch GPU/Colab mechanistic, curvature, causal patching, and Linear CKA audit suite |

## 60-Second Quickstart

```bash
# Install Rust CLI or Python package (add [gpu] for PyTorch mechanistic audits)
cargo install schlieren
pip install schlieren
# pip install "schlieren[gpu]"
```

### 1. Zero-Download Demo Cards

```bash
python examples/demo_diff.py --out demo_card.html --trajectory-out trajectory_demo.html --interference-out interference_demo.html
```

### 2. Inspect Real GPU-Trained Geometry (Stdlib Only)

```bash
python3 examples/01_inspect_real_durer_geometry.py
```

### 3. CLI Diff, Interference, Trajectory, and Ed25519 Attestation

```bash
# Runnable end-to-end synthetic walkthrough (diff + inspect + keygen + attest + verify)
bash examples/02_cli_diff_and_attest.sh

# Real checkpoint workflows
schlieren diff ./base_model ./candidate_or_lora --json diff.json --html card.html --summary
schlieren interference --adapters ./round_1 ./round_2 ./round_3 --json inter.json --html interference.html
schlieren trajectory ./base ./step_1 ./step_2 --drift-metrics drift.json --interference inter.json --json traj.json --html trajectory.html
schlieren verify-merge --base ./base --adapter ./lora --merged ./merged_model
python -m schlieren hub-inspect Qwen/Qwen3-8B
python -m schlieren gpu-audit ./base_model ./candidate_model --html card.html --attest-key mecheval.sk

# Sign and verify Ed25519 attestations
schlieren keygen --out mecheval.sk
schlieren attest --report diff.json --key mecheval.sk --out attestation.json
schlieren verify --report diff.json --attestation attestation.json
```

### 4. GitHub Action

```yaml
- uses: david-engelmann/schlieren@v0.5.1
  with:
    base: ./base_model
    candidate: ./candidate_or_lora
    max-spectral-norm: "0.05"
    html-out: schlieren-card.html
```

## Documentation &amp; Runnable Examples

| Resource | Description |
| :--- | :--- |
| [docs/GETTING_STARTED.md](docs/GETTING_STARTED.md) | Installation, zero-download demos, remote HF Hub Range inspection, CLI workflows, Ed25519 attestations, and GitHub Action setup |
| [docs/METRICS_GUIDE.md](docs/METRICS_GUIDE.md) | Plain-English and mathematical guide to spectral/Frobenius norms, stable rank, intruder dimensions, GMT-Hybrid, interference, GPU audits, and TV vs. Pinsker |
| [docs/REAL_CHECKPOINT_CASE_STUDY.md](docs/REAL_CHECKPOINT_CASE_STUDY.md) | Verbatim analysis of 18 real GPU-trained Durer LoRA checkpoints across 9 runs and the 42-layer `Gemma-4-E4B-it` phase shift |
| [examples/README.md](examples/README.md) | Index for `demo_diff.py`, `01_inspect_real_durer_geometry.py`, and `02_cli_diff_and_attest.sh` |
| [notebooks/schlieren_colab_gpu_audit.ipynb](notebooks/schlieren_colab_gpu_audit.ipynb) | Turnkey Colab Pro+ GPU audit notebook |
| [docs/assets/README.md](docs/assets/README.md) | Reproducible figure and screenshot generator |

## Ecosystem

| Repository | Version | Site | Role |
| :--- | :--- | :--- | :--- |
| `hardground` | `v1.1.0` | [hardground.durer.online](https://hardground.durer.online/) | Pre-loop verifiable task bundles, 8-world SQL vacuity filtering, adversarial grader fuzzing, DSSE attestations |
| `durer` | `v1.0.0` | [durer.online](https://durer.online/) | Four-ring gated compounding RL, Rust Ring-0 Merkle commit daemon, Lean 4.36.0 measured-TV proofs |
| **`schlieren`** | `v0.5.1` | [schlieren.durer.online](https://schlieren.durer.online/) | Zero-copy weight diffs, factorized LoRA chain interference, TV vs. Pinsker optical cards |
| `drypoint` | `v0.4.0` | [drypoint.durer.online](https://drypoint.durer.online/) | Standalone Lean 4.36.0 theorem library (16 modules, 87 theorems) and 5-kernel paranoid Rust verifier |
| `trialproof` | `suite-v1` (41 runs) | [trialproof.dev](https://trialproof.dev/) | Open-weight model malleability and refinability benchmark across 23 CN/US/EU models (TPL-1 zero-contamination DSL) |

## Security &amp; Hard Invariants

- **Fail-closed numerics**: every tensor decoder rejects `NaN`/`Inf` before metrics run; `durer-mech-eval-v1` rejects non-finite scalars and `overall_pass=false`.
- **Strict cryptography**: `ed25519-dalek` `verify_strict` over domain-separated canonical payloads (`SCHLIEREN-MECHEVAL-V2\0` binding sorted `artifact_digests`, `DURER-MECH-EVAL-V1\0`, `DURER-COMMIT-V1\0`) bound to streaming BLAKE3 digests, with `0600` keyfile enforcement on Unix.
- **Path-traversal guard**: sharded `safetensors` loaders reject absolute paths and `..` traversal components.
- **Zero-CDN XSS-escaped output**: generated HTML5 cards make zero external requests and escape all interpolated strings and embedded JSON payloads.
- **Strict ASCII hygiene**: every source, doc, workflow, script, and HTML file stays 100% ASCII.

See [SECURITY.md](SECURITY.md) for vulnerability reporting and [CONTRIBUTING.md](CONTRIBUTING.md) for local verification commands.

## License

Licensed under **Apache-2.0**. See [LICENSE](LICENSE).
