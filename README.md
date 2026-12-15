# schlieren

[![CI](https://github.com/david-engelmann/schlieren/actions/workflows/ci.yml/badge.svg)](https://github.com/david-engelmann/schlieren/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/schlieren.svg)](https://crates.io/crates/schlieren)
[![PyPI](https://img.shields.io/pypi/v/schlieren.svg)](https://pypi.org/project/schlieren/)
[![docs.rs](https://docs.rs/schlieren-core/badge.svg)](https://docs.rs/schlieren-core)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://github.com/david-engelmann/schlieren/blob/main/LICENSE)

Standalone, vendor-neutral **post-train white-box weight-diff, mechanistic circuit audit, and safety workbench** for open-weight models (`Qwen3`, `Qwen3.8`, `Gemma 4`, `Llama`, `DeepSeek`, and arbitrary HuggingFace `safetensors` / PEFT LoRA / rsLoRA / TinyLoRA checkpoints).

Named after Schlieren optical imaging, which makes invisible density and refractive gradients visible, **schlieren** pairs a **zero-copy parallel Rust CPU core** with a **PyTorch GPU/Colab mechanistic audit backend**, emitting single-file interactive **HTML5 Model Diff Cards** and optional **Ed25519 `MechEval` attestations**.

## Architecture & Capabilities

1. **Zero-Copy Parallel Rust Safetensors Geometry (`schlieren-core`, `schlieren`)**:
   - Memory-mapped (`memmap2`) single-file, sharded (`model.safetensors.index.json`), PEFT LoRA / `rsLoRA`, and `TinyLoRA` loading on CPU with parallel shard diffing and fail-closed `NaN`/`Inf` rejection across `F64`, `F32`, `F16`, `BF16`, `F8_E4M3`, and `F8_E5M2`.
   - Layerwise Frobenius (`||dW||_F`) and spectral operator norms (`||dW||_2`), multi-rank SVD (`r = 1, 2, 3`), top-k singular energy ratios, stable rank (`||dW||_F^2 / ||dW||_2^2`), and cosine similarity.
   - Exact factorized LoRA SVD via thin QR + Jacobi eigendecomposition without materializing dense `B @ A` matrices.
   - Architecture-aware `GMT-Hybrid` symmetry invariants:
     - Per-head GQA `S_H` spectral & cosine decomposition (`GL(d_k) x GL(d_v) x S_H`)
     - `GatedDeltaNet` orthogonal `O(d_k)` stacked-QR self-Gram and QK cross-Gram drift invariants
     - Double-width interleaved gated `q_proj` splitting (`(Q, Gate)` under `split_q_gate_GL(d_k)`)
     - `Gemma 4` shared `attention_k_eq_v` layers (`has_v_proj = false`)
2. **White-Box PyTorch GPU / Colab Mechanistic & Curvature Audits (`schlieren.backends`)**:
   - **Fisher-Rao `IGS`**: Empirical diagonal Fisher curvature sensitivity (`Delta_theta^T F(theta) Delta_theta`).
   - **`BatchTopK` `Delta-Crosscoder` + `MNEME`**: Shrinkage/decoupling filtering separating shared, shrinkage-artifact, and genuinely novel features.
   - **5-step Bootstrapped `EAP-IG`**: Circuit Performance Ratio (`>= 98%` CPR target) + `JumpReLU` Cross-Layer Transcoder (`L0`) + bilinear `QK` drift.
   - **Contrastive Logit Amplification** & **PVG Sneaky-Prover / Goodhart Red-Teaming**.
3. **Interactive HTML5 Model Diff Cards & Ed25519 Attestations (`schlieren-report`)**:
   - Single-file, zero-CDN HTML5 dashboard with inline SVG charts, `GMT-Hybrid` and mechanistic audit panels, filterable/sortable tensor tables, embedded `schlieren-diff-v1` JSON export, and Ed25519 `MechEval` badge (`schlieren-mecheval-v1` + optional `DURER-COMMIT-V1` witness compatibility).

## Installation

```bash
# Rust CLI & crates
cargo install schlieren

# Python CPU core (Linux x86_64/aarch64 + macOS arm64 prebuilt wheels)
pip install schlieren

# Python + PyTorch mechanistic & curvature audits (Colab Pro+ / GPU)
pip install "schlieren[gpu]"
```

## Quickstart

### Zero-Download Demo
```bash
python examples/demo_diff.py
```

### CLI
```bash
# Diff two checkpoints (or base + LoRA/rsLoRA adapter) -> JSON + HTML5 card
schlieren diff ./base_model ./candidate_or_lora --json diff.json --html card.html

# Inspect a standalone LoRA or TinyLoRA adapter without downloading base weights
schlieren inspect ./lora_adapter --html lora_card.html --max-spectral-norm 0.05

# Attach GPU mechanistic audit results (from Colab/PyTorch) and update gate/HTML card
schlieren merge-audit --report diff.json --mechanistic mech.json --html card.html

# Generate an Ed25519 key (0600), attest a report, verify it, and render card
schlieren keygen --out mecheval.sk
schlieren attest --report diff.json --key mecheval.sk --out attestation.json
schlieren verify --report diff.json --attestation attestation.json
schlieren report diff.json --attestation attestation.json --html card.html
```

### Python + PyTorch
```python
import schlieren
from schlieren.backends import TorchGpuAuditBackend

diff = schlieren.diff_checkpoints("./base_model", "./candidate_model", top_k=3)
backend = TorchGpuAuditBackend(base_model=base_m, cand_model=cand_m, anchor_batches=batches)
mech = backend.run_all()
merged = schlieren.merge_mechanistic_audit(diff, mech)
open("card.html", "w", encoding="utf-8").write(schlieren.render_html_card(merged))
```

See [notebooks/schlieren_colab_gpu_audit.ipynb](notebooks/schlieren_colab_gpu_audit.ipynb) for a ready-to-run Colab Pro+ workflow.
