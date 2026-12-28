<p align="center">
  <img src="https://raw.githubusercontent.com/david-engelmann/schlieren/main/docs/assets/schlieren-banner.jpg" alt="schlieren: White-Box Weight-Diff, Mechanistic Circuit Audits, Rust and PyTorch" width="100%"/>
</p>

<h1 align="center">schlieren</h1>

<p align="center">
  <strong>Make invisible post-training weight drift, intruder dimensions, TV-vs-Pinsker gaps, and multi-round LoRA interference visible.</strong>
</p>

<p align="center">
  <a href="https://github.com/david-engelmann/schlieren/actions/workflows/ci.yml"><img src="https://github.com/david-engelmann/schlieren/actions/workflows/ci.yml/badge.svg" alt="CI"/></a>
  <a href="https://crates.io/crates/schlieren"><img src="https://img.shields.io/crates/v/schlieren.svg" alt="crates.io"/></a>
  <a href="https://pypi.org/project/schlieren/"><img src="https://img.shields.io/pypi/v/schlieren.svg" alt="PyPI"/></a>
  <a href="https://docs.rs/schlieren-core"><img src="https://docs.rs/schlieren-core/badge.svg" alt="docs.rs"/></a>
  <a href="https://github.com/david-engelmann/schlieren/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License: Apache-2.0"/></a>
</p>

<p align="center">
  <a href="https://david-engelmann.github.io/schlieren/"><strong>Interactive Showcase Hub</strong></a> &middot;
  <a href="https://david-engelmann.github.io/schlieren/demo_card.html">Model Diff Card</a> &middot;
  <a href="https://david-engelmann.github.io/schlieren/trajectory_demo.html">Trajectory Card</a> &middot;
  <a href="https://david-engelmann.github.io/schlieren/interference_demo.html">LoRA Interference Card</a>
</p>

Named after Schlieren optical imaging, which exposes invisible refractive density gradients, **schlieren** pairs a **zero-copy parallel Rust CPU core** with optional **PyTorch GPU mechanistic & curvature audits**. It emits single-file, zero-CDN **HTML5 diagnostic cards** and strict **Ed25519 `MechEval` attestations** for open-weight models (`Qwen3`, `Qwen3.5`, `Gemma 4`, `Ministral`, `Apertus`, `gpt-oss`, `Inkling-2-Mini`, `Llama`, `DeepSeek`, `Mixtral`, `safetensors`, `GGUF` v2/v3, `mxfp4`/`modelopt` quant detection, PEFT `LoRA`/`rsLoRA`/`DoRA`, and `TinyLoRA`).

---

## Interactive Model Diff Card

<a href="https://david-engelmann.github.io/schlieren/demo_card.html">
  <img src="https://raw.githubusercontent.com/david-engelmann/schlieren/main/docs/assets/money-shot-diff-card.png" alt="schlieren interactive HTML5 Model Diff Card showing GATE PASS and Ed25519 ATTESTED badges, spectral and Frobenius norm charts, stable rank curves, GMT-Hybrid invariants, K-FAC Fisher-Rao IGS, and Linear CKA" width="100%"/>
</a>

<p align="center"><em>Click to open the live zero-CDN interactive card: filter/sort every tensor, inspect SVD spectra, and export canonical JSON.</em></p>

## Trajectory (TV vs. Pinsker KL) &amp; Multi-Round LoRA Interference

<p align="center">
  <a href="https://david-engelmann.github.io/schlieren/trajectory_demo.html">
    <img src="https://raw.githubusercontent.com/david-engelmann/schlieren/main/docs/assets/money-shot-trajectory.png" alt="schlieren Trajectory Card showing Measured Mean TV vs. Pinsker KL Upper Bound sqrt(KL/2) with 7.51x gap and diverging round-to-round cosine heatmap" width="49%"/>
  </a>
  <a href="https://david-engelmann.github.io/schlieren/interference_demo.html">
    <img src="https://raw.githubusercontent.com/david-engelmann/schlieren/main/docs/assets/money-shot-interference.png" alt="schlieren LoRA Chain Interference Card showing Drift Efficiency, Path Tortuosity, cosine heatmap, per-layer drift curves, and round transition table" width="49%"/>
  </a>
</p>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/david-engelmann/schlieren/main/docs/assets/tv-vs-pinsker-dark.png"/>
  <img src="https://raw.githubusercontent.com/david-engelmann/schlieren/main/docs/assets/tv-vs-pinsker-light.png" alt="Measured total-variation drift runs 7-8x below the Pinsker KL bound sqrt(KL / 2) across Qwen3-0.6B compounding runs" width="100%"/>
</picture>

Across multi-round compounding runs on `Qwen/Qwen3-0.6B`, measured mean total-variation (TV) drift sits **6.8x to 8.2x below** the Pinsker upper bound `sqrt(KL / 2)` (and up to **15.1x below** on `Qwen/Qwen3-8B` in `trialproof`'s 23-model CN/US/EU sweep). `schlieren v0.5` visualizes that gap natively alongside **exact factorized LoRA chain interference** (`cos(Delta_r, Delta_{r-1})`, `parent_cosine`, `undone_share`, `output_overlap`, `chance_overlap`, principal angles, and cumulative vs. path-length `drift_efficiency`) without materializing dense `B @ A` matrices.

## Capabilities at a Glance

| Layer | Highlights |
| :--- | :--- |
| **Rust CPU Core** (`schlieren-core`) | Zero-copy `memmap2` single/sharded `safetensors` & **GGUF v2/v3** (`F32`, `F16`, `BF16`, `Q4_0`, `Q8_0`), parallel `std::thread::scope` diffing, fail-closed `NaN`/`Inf` rejection across 6 dtypes (`F64`, `F32`, `F16`, `BF16`, `F8_E4M3`, `F8_E5M2`), exact factorized QR + Jacobi SVD, **Shuttleworth Intruder Dimension** scores, **Merge Verifier** (`W_merged == W_base + scale * B @ A`), **Trajectory** tortuosity, and **Factorized LoRA Chain Interference**. |
| **GMT-Hybrid Symmetry** | Per-head GQA `S_H` decomposition, `MoE` router drift & expert specialization (`expert_frob_cv`, `min_expert_cosine`), `DoRA` direction vs. magnitude split, `GatedDeltaNet` orthogonal `O(d_k)` stacked-QR self/cross-Gram drift, interleaved gated `q_proj` splitting, `Gemma4ClippableLinear` `.linear` wrapper normalization, `Gemma 4` shared `attention_k_eq_v` layers, `Inkling2Loop` &amp; `GptOss` presets, and `mxfp4`/`modelopt` quantization detection. |
| **PyTorch GPU Audits** (`schlieren.backends`) | `K-FAC` & diagonal **Fisher-Rao IGS**, `BatchTopK` **Delta-Crosscoder + MNEME** artifact filtering, 5-step causal **EAP-IG** (`>= 98%` CPR target) + STE `JumpReLU` CLT + bilinear `QK` drift, **Linear CKA** representation drift, **Contrastive Logit Amplification**, **PVG** Goodhart red-teaming, built-in OOD probe pack, and zero-download remote HF Hub `Range` header inspection. |
| **Reports & Attestations** (`schlieren-report`) | Single-file, zero-CDN, XSS-escaped ASCII HTML5 **Model Diff**, **Trajectory** (TV vs. Pinsker KL + cosine heatmap), and **LoRA Interference** cards; ASCII `--summary` terminal tables; strict Ed25519 attestations (`schlieren-mecheval-v1`, native `durer-mech-eval-v1`, and `DURER-COMMIT-V1` witness compatibility). |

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

## Installation

```bash
# Rust CLI & library crates
cargo install schlieren

# Python CPU core (prebuilt wheels: Linux x86_64/aarch64, macOS arm64, Windows x86_64)
pip install schlieren

# Python + PyTorch GPU/Colab mechanistic & curvature audits
pip install "schlieren[gpu]"

# Homebrew (macOS arm64 / Linux x86_64)
brew install david-engelmann/schlieren/schlieren
```

## Quickstart

### Zero-Download Demos &amp; Remote Hub Inspection

```bash
# Generate all three interactive HTML5 dashboards locally in 1 second
python examples/demo_diff.py --out demo_card.html --trajectory-out trajectory_demo.html --interference-out interference_demo.html

# Inspect a HuggingFace Hub safetensors header & architecture without downloading weights
python -m schlieren hub-inspect Qwen/Qwen3-8B
```

### CLI Workflows

```bash
# Diff two checkpoints (safetensors or GGUF) or a PEFT LoRA/rsLoRA/DoRA adapter
# Add --trialproof-diff-json diff_tp.json [--card-url https://...] for trialproof export
schlieren diff ./base_model ./candidate_or_lora --json diff.json --html card.html --summary

# Diagnose exact factorized interference across a compounded PEFT LoRA adapter chain
schlieren interference --adapters ./round_1 ./round_2 ./round_3 --json inter.json --html interference.html

# Multi-step trajectory card with TV vs. Pinsker KL gap and round cosine heatmap
schlieren trajectory ./base ./step_1 ./step_2 --drift-metrics drift.json --interference inter.json --json traj.json --html trajectory.html

# Verify LoRA merge exactness (W_merged == W_base + scale * B @ A)
schlieren verify-merge --base ./base --adapter ./lora --merged ./merged_model

# Turnkey GPU / Colab audit (Rust geometry + K-FAC Fisher-Rao IGS + Causal EAP-IG + HTML5 + Ed25519)
python -m schlieren gpu-audit ./base_model ./candidate_model --html card.html --attest-key mecheval.sk

# Sign & verify Ed25519 attestations (schlieren-mecheval-v1 or native durer-mech-eval-v1)
schlieren keygen --out mecheval.sk
schlieren attest --report diff.json --key mecheval.sk --out attestation.json
schlieren attest --report diff.json --key mecheval.sk --format durer-mech-v1 --out durer_mech.json
schlieren verify --report diff.json --attestation attestation.json
schlieren verify --attestation durer_mech.json
```

The Python CLI (`python -m schlieren` / `schlieren-py`) mirrors every core subcommand (`diff`, `inspect`, `trajectory`, `interference`, `verify-merge`, `merge-audit`, `attest`, `verify`, `hub-inspect`, `gpu-audit`).

### GitHub Action

```yaml
- uses: david-engelmann/schlieren@v0.5.1
  with:
    base: ./base_model
    candidate: ./candidate_or_lora
    max-spectral-norm: "0.05"
    html-out: schlieren-card.html
```

See [notebooks/schlieren_colab_gpu_audit.ipynb](notebooks/schlieren_colab_gpu_audit.ipynb) for the Colab Pro+ workflow and [docs/assets/README.md](docs/assets/README.md) to regenerate every README figure.

## Open-Weight RSI Ecosystem

| Repository | Version | Role | Live Site |
| :--- | :--- | :--- | :--- |
| [`hardground`](https://github.com/david-engelmann/hardground) | `v1.1.0` | Verifiable task bundles, 8-world SQL vacuity filtering, grader fuzzing, DSSE attestations | - |
| [`durer`](https://github.com/david-engelmann/durer) | `v1.0.0` | Four-ring gated compounding RL &amp; Ring-0 Merkle commit daemon | [GitHub Pages](https://david-engelmann.github.io/durer/) |
| **`schlieren`** | `v0.5.1` | Zero-copy weight diffs, factorized LoRA interference, TV vs. Pinsker cards | [GitHub Pages](https://david-engelmann.github.io/schlieren/) |
| [`drypoint`](https://github.com/david-engelmann/drypoint) | `v0.3.1` | Standalone Lean `4.36.0` theorem library &amp; 5-kernel paranoid verifier | [Drypoint Studio](https://david-engelmann.github.io/drypoint/) |
| [`trialproof`](https://github.com/david-engelmann/trialproof) | `v0.1.0` (`suite-v1`) | Open-weight malleability benchmark &amp; CN/US/EU 23-model leaderboard | [Leaderboard](https://david-engelmann.github.io/trialproof/) |

## Security &amp; Hard Invariants

- **Fail-closed numerics**: Every tensor decoder rejects `NaN`/`Inf` before metrics run; `durer-mech-eval-v1` rejects non-finite scalars and `overall_pass=false`.
- **Strict cryptography**: `ed25519-dalek` `verify_strict` over domain-separated canonical payloads (`SCHLIEREN-MECHEVAL-V1\0`, `DURER-MECH-EVAL-V1\0`, `DURER-COMMIT-V1\0`) bound to streaming BLAKE3 digests, with `0600` keyfile enforcement on Unix.
- **Path-traversal guard**: Sharded safetensors loaders reject absolute paths and `..` traversal components.
- **Zero-CDN XSS-escaped output**: Generated HTML5 cards make zero external requests and escape all interpolated strings and embedded JSON payloads.

See [SECURITY.md](SECURITY.md) for vulnerability reporting and [CONTRIBUTING.md](CONTRIBUTING.md) for local verification commands.

## License

Licensed under **Apache-2.0**. See [LICENSE](LICENSE).
