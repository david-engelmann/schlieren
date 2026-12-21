# schlieren

[![CI](https://github.com/david-engelmann/schlieren/actions/workflows/ci.yml/badge.svg)](https://github.com/david-engelmann/schlieren/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/schlieren.svg)](https://crates.io/crates/schlieren)
[![PyPI](https://img.shields.io/pypi/v/schlieren.svg)](https://pypi.org/project/schlieren/)
[![docs.rs](https://docs.rs/schlieren-core/badge.svg)](https://docs.rs/schlieren-core)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://github.com/david-engelmann/schlieren/blob/main/LICENSE)

**[Live Interactive HTML5 Model Diff Card Demo](https://david-engelmann.github.io/schlieren/demo_card.html)** | **[Live Trajectory Card Demo](https://david-engelmann.github.io/schlieren/trajectory_demo.html)** | **[Live LoRA Interference Card Demo](https://david-engelmann.github.io/schlieren/interference_demo.html)**

Standalone, vendor-neutral **post-train white-box weight-diff, mechanistic circuit audit, and safety workbench** for open-weight models (`Qwen3`, `Qwen3.8`, `Gemma 4`, `Llama`, `DeepSeek`, `Mixtral`, and arbitrary HuggingFace `safetensors`, `GGUF` v2/v3, PEFT LoRA / rsLoRA / DoRA / TinyLoRA checkpoints).

Named after Schlieren optical imaging, which makes invisible density and refractive gradients visible, **schlieren** pairs a **zero-copy parallel Rust CPU core** with a **PyTorch GPU/Colab mechanistic audit backend**, emitting single-file interactive **HTML5 Model Diff & Trajectory Cards** and optional **Ed25519 `MechEval` attestations**.

## Architecture & Capabilities

1. **Zero-Copy Parallel Rust Safetensors & GGUF Geometry (`schlieren-core`, `schlieren`)**:
   - Memory-mapped (`memmap2`) single-file, sharded (`model.safetensors.index.json`), **GGUF v2/v3** (`F32`, `F16`, `BF16`, `Q4_0`, `Q8_0`), PEFT LoRA / `rsLoRA`, `DoRA` (`lora_magnitude_vector`), and `TinyLoRA` loading on CPU with parallel `std::thread::scope` diffing and fail-closed `NaN`/`Inf` rejection across `F64`, `F32`, `F16`, `BF16`, `F8_E4M3`, and `F8_E5M2`.
   - Layerwise Frobenius (`||dW||_F`) and spectral operator norms (`||dW||_2`), multi-rank SVD (`r = 1, 2, 3`), top-k singular energy ratios, stable rank (`||dW||_F^2 / ||dW||_2^2`), cosine similarity, and **Shuttleworth Intruder Dimension orthogonality scores** against the pre-trained top singular subspace.
   - **Multi-Step Trajectory Analysis (`schlieren trajectory`)**: Streaming path-length, net displacement, path tortuosity, step-to-step cosine alignment, and per-layer cumulative drift curves across `[base, step_1, ..., step_N]`, with optional `--drift-metrics` (measured mean TV vs. Pinsker KL upper bound `sqrt(KL / 2)`) and `--interference` cosine heatmap overlays.
   - **Multi-Round LoRA Chain Interference Diagnostics (`schlieren interference`)**: Exact factorized pairwise round-delta cosine `cos(Delta_r, Delta_{r-1})`, Durer `round_interference` parity (`parent_cosine`, `undone_share`, `output_overlap`, `chance_overlap`), principal-angle / subspace-overlap summaries, per-layer Frobenius drift, and cumulative vs. path-length drift efficiency across compounded PEFT LoRA adapters without dense matrix materialization.
   - **LoRA Merge Correctness Verifier (`schlieren verify-merge`)**: Elementwise verification of `W_merged == W_base + scale * B @ A` plus zero-drift checks on unadapted tensors.
   - Exact factorized LoRA SVD via thin QR + Jacobi eigendecomposition without materializing dense `B @ A` matrices.
   - Architecture-aware `GMT-Hybrid` symmetry invariants:
     - Per-head GQA `S_H` spectral & cosine decomposition (`GL(d_k) x GL(d_v) x S_H`)
     - `MoE` router drift & expert specialization (`expert_frob_cv`, `min_expert_cosine`)
     - `DoRA` directional vs. magnitude shift separation
     - `GatedDeltaNet` orthogonal `O(d_k)` stacked-QR self-Gram and QK cross-Gram drift invariants
     - Double-width interleaved gated `q_proj` splitting (`(Q, Gate)` under `split_q_gate_GL(d_k)`)
     - `Gemma 4` shared `attention_k_eq_v` layers (`has_v_proj = false`)
2. **White-Box PyTorch GPU / Colab Mechanistic & Curvature Audits (`schlieren.backends`)**:
   - **Kronecker-Factored (`K-FAC`) & Diagonal Fisher-Rao `IGS`**: Block curvature `tr(G dW A dW^T)` globally and per layer (`per_layer_igs` SVG chart).
   - **`BatchTopK` `Delta-Crosscoder` + `MNEME`**: Shrinkage/decoupling filtering separating shared, shrinkage-artifact, and genuinely novel features.
   - **5-step Bootstrapped Causal `EAP-IG`**: Activation-patching Circuit Performance Ratio (`>= 98%` CPR target) + trained STE `JumpReLU` Cross-Layer Transcoder (`L0`) + empirical input-covariance-weighted bilinear `QK` drift.
   - **Contrastive Logit Amplification** & **PVG Sneaky-Prover / Goodhart Red-Teaming**.
   - **Linear CKA Representation Drift**: Per-layer Linear CKA & principal-angle subspace similarity (`run_representation_drift`, rendered inline in Model Diff Cards).
   - **Built-in OOD Probe Pack & Turnkey CLI**: `python -m schlieren gpu-audit` + zero-download remote HuggingFace Hub HTTP `Range` header inspection (`python -m schlieren hub-inspect`).
3. **Interactive HTML5 Model Diff & Trajectory Cards + Ed25519 Attestations (`schlieren-report`)**:
   - Single-file, zero-CDN HTML5 dashboards with inline SVG charts (layer norms, stable rank, Fisher-Rao IGS, Linear CKA, multi-step trajectory tortuosity, measured TV vs. Pinsker `sqrt(KL / 2)` gap, and round-to-round interference cosine heatmaps), `GMT-Hybrid` + MoE + DoRA + mechanistic audit panels, filterable/sortable tensor tables (including Intruder Score), embedded JSON export, ASCII `--summary` terminal view, and Ed25519 `MechEval` badges (`schlieren-mecheval-v1`, native `durer-mech-eval-v1` via `--format durer-mech-v1`, and optional `DURER-COMMIT-V1` witness compatibility).

## Installation

```bash
# Rust CLI & crates
cargo install schlieren

# Python CPU core (prebuilt wheels for Linux x86_64/aarch64, macOS arm64, Windows x86_64)
pip install schlieren

# Python + PyTorch mechanistic & curvature audits (Colab Pro+ / GPU)
pip install "schlieren[gpu]"
```

## Quickstart

### Zero-Download Demo & Remote Hub Inspection
```bash
# Generate an interactive HTML5 Model Diff Card locally in 1 second
python examples/demo_diff.py --out demo_card.html

# Inspect a HuggingFace Hub safetensors header & architecture without downloading weights
python -m schlieren hub-inspect Qwen/Qwen3-8B
```

### CLI & Turnkey GPU Audit
```bash
# Diff two checkpoints (safetensors or GGUF) or LoRA/rsLoRA/DoRA adapter -> JSON + HTML5 card + summary
schlieren diff ./base_model ./candidate_or_lora --json diff.json --html card.html --summary

# Analyze multi-step post-training trajectory, TV vs. Pinsker KL gap, & cosine heatmap
schlieren trajectory ./base ./step_1 ./step_2 --drift-metrics drift.json --interference inter.json --json traj.json --html trajectory.html

# Diagnose exact factorized interference across a compounded PEFT LoRA adapter chain
schlieren interference --adapters ./round_1 ./round_2 ./round_3 --json inter.json --html interference.html

# Verify LoRA merge exactness (W_merged == W_base + scale * B @ A)
schlieren verify-merge --base ./base --adapter ./lora --merged ./merged_model

# Turnkey GPU / Colab audit (Rust geometry + K-FAC Fisher-Rao IGS + Causal EAP-IG + HTML5 + Ed25519)
python -m schlieren gpu-audit ./base_model ./candidate_model --html card.html --attest-key mecheval.sk

# Ed25519 MechEval attestation & verification (schlieren-mecheval-v1 or native durer-mech-eval-v1)
schlieren keygen --out mecheval.sk
schlieren attest --report diff.json --key mecheval.sk --out attestation.json
schlieren attest --report diff.json --key mecheval.sk --format durer-mech-v1 --out durer_mech.json
schlieren verify --report diff.json --attestation attestation.json
schlieren verify --attestation durer_mech.json
```

### GitHub Action
```yaml
- uses: david-engelmann/schlieren@v0.5.0
  with:
    base: ./base_model
    candidate: ./candidate_or_lora
    max-spectral-norm: "0.05"
    html-out: schlieren-card.html
```

See [notebooks/schlieren_colab_gpu_audit.ipynb](notebooks/schlieren_colab_gpu_audit.ipynb) for the Colab Pro+ workflow.
