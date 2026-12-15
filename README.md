# schlieren

Standalone, vendor-neutral **post-train white-box weight-diff, mechanistic circuit audit, and safety workbench** for open-weight models (`Qwen3`, `Qwen3.8`, `Gemma 4`, `Llama`, `DeepSeek`, and arbitrary HuggingFace `safetensors` / PEFT LoRA checkpoints).

Named after Schlieren optical imaging, which makes invisible density and refractive gradients visible, **schlieren** makes post-training parameter shifts, spectral concentration, and symmetry-group drift visible on CPU in seconds while keeping heavy GPU mechanistic audits cleanly decoupled.

Licensed under **Apache-2.0**.

## Core Capabilities

1. **Zero-Copy Rust Safetensors Weight-Diff Geometry (`schlieren-core`, `schlieren`)**:
   - Memory-mapped (`memmap2`) single-file, sharded (`model.safetensors.index.json`), and PEFT LoRA (`adapter_model.safetensors`) inspection on CPU with fail-closed `NaN`/`Inf` rejection.
   - Layerwise Frobenius (`||dW||_F`) and spectral operator norms (`||dW||_2`), multi-rank SVD (`r = 1, 2, 3`), top-k singular energy ratios, stable rank (`||dW||_F^2 / ||dW||_2^2`), and cosine similarity.
   - Exact factorized LoRA SVD via thin QR + Jacobi eigendecomposition without materializing dense `B @ A` matrices.
   - Architecture-aware `GMT-Hybrid` symmetry invariants:
     - Standard GQA (`GL(d_k) x GL(d_v) x S_H`)
     - `GatedDeltaNet` orthogonal `O(d_k)` self-Gram and QK cross-Gram drift invariants
     - Double-width interleaved gated `q_proj` splitting (`(Q, Gate)` under `split_q_gate_GL(d_k)`)
     - `Gemma 4` shared `attention_k_eq_v` layers (`has_v_proj = false`)
2. **Interactive HTML5 Model Diff Cards (`schlieren-report`)**:
   - Single-file, zero-CDN HTML5 dashboard rendered in pure Rust with inline SVG charts, filterable/sortable layer tables, embedded `schlieren-diff-v1` JSON export, and Ed25519 attestation badge.
3. **Open Ed25519 `MechEval` Attestations**:
   - Domain-separated Ed25519 signing and `verify_strict` verification over BLAKE3 report and artifact digests (`schlieren-mecheval-v1`), plus optional `DURER-COMMIT-V1` `MechEval` witness compatibility with zero coupling.
4. **Thin PyO3 + Cloud GPU Audit Interface (`schlieren._native`, `schlieren.backends`)**:
   - Exposes the Rust core directly to Python (`abi3-py311`) alongside typed GPU/Colab audit backend specifications for Fisher-Rao `IGS`, `BatchTopK` `Delta-Crosscoder` (`MNEME`), 5-step bootstrapped `EAP-IG`, Contrastive Logit Amplification, and `PVG` red-teaming.

## Installation

### Rust CLI & Crates
```bash
cargo install schlieren
```

### Python Package
```bash
pip install schlieren
```

## Quickstart

### CLI
```bash
# Diff two checkpoints (or base + LoRA adapter) and emit JSON + interactive HTML5 card
schlieren diff ./base_model ./candidate_or_lora --json diff.json --html card.html

# Inspect a standalone LoRA adapter without downloading the base checkpoint
schlieren inspect ./lora_adapter --html lora_card.html --max-spectral-norm 0.05

# Generate an Ed25519 signing key (0600), attest a report, and verify it
schlieren keygen --out mecheval.sk
schlieren attest --report diff.json --key mecheval.sk --out attestation.json
schlieren verify --report diff.json --attestation attestation.json

# Render an HTML5 card with an attached attestation badge
schlieren report diff.json --attestation attestation.json --html card.html

# Inspect detected architecture metadata from a HuggingFace config.json
schlieren arch --config ./base_model/config.json
```

### Python
```python
import schlieren

report = schlieren.diff_checkpoints("./base_model", "./lora_adapter", top_k=3)
html = schlieren.render_html_card(report)
```

## Development

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo deny check advisories bans licenses sources
```
