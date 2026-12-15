# Changelog

All notable changes to `schlieren` are documented in this file.

## [0.4.0] - 2026-12-15

### Added
- **Pure-Rust GGUF v2/v3 Reader (`gguf_io`)**: Zero-copy memory-mapped parsing and `F32`, `F16`, `BF16`, `Q4_0`, and `Q8_0` dequantization integrated into `CheckpointIndex` / `CheckpointReader`.
- **Intruder Dimension Detection**: Exact Shuttleworth intruder-dimension orthogonality scoring (`intruder_dimension_score` / `intruder_score`) against the pre-trained top singular subspace.
- **LoRA Merge Correctness Verifier (`verify-merge`)**: Elementwise verification of `W_merged == W_base + scale * B @ A` plus zero-drift checks on unadapted tensors (`verify_lora_merge`).
- **Multi-Step Trajectory Geometry (`trajectory`)**: Streaming path-length, net displacement, tortuosity, consecutive step cosine alignment, per-layer drift curves, and interactive HTML5 Trajectory Cards (`render_html_trajectory_card`).
- **Linear CKA Representation Drift**: Layerwise Linear CKA & principal-angle subspace similarity (`run_representation_drift`, `RepresentationDriftSpec`, inline SVG chart in HTML5 Model Diff Cards).
- **Rich Terminal Summary**: Compact ASCII summary table mode (`--summary`, `render_terminal_summary`).

## [0.3.0] - 2026-12-15

### Added
- **Research-Grade PyTorch Curvature & Circuit Audits**:
  - Kronecker-Factored (`K-FAC`) empirical Fisher-Rao IGS (`tr(G dW A dW^T)`) alongside diagonal mode.
  - Causal activation-patching 5-step `EAP-IG` CPR, trained STE `JumpReLU` Cross-Layer Transcoder (`L0`), and empirical activation-covariance-weighted bilinear `QK` drift.
- **Rust Core & Report Expansion**:
  - `DoRA` (`lora_magnitude_vector`) direction vs. magnitude decomposition (`DoraLayerMetric`).
  - `MoE` router drift & expert specialization diagnostics (`MoeRouterMetric`).
  - Per-layer Fisher-Rao IGS inline SVG chart and `MoE` / `DoRA` tables in `schlieren-report`.
- **Turnkey UX, Remote Hub & Distribution**:
  - Zero-download remote HuggingFace Hub HTTP `Range` inspector (`schlieren.inspect_hf_header`, `python -m schlieren hub-inspect`).
  - Built-in versioned OOD/refusal/PVG probe pack (`schlieren.load_anchor_probes`) and turnkey `python -m schlieren gpu-audit`.
  - Live interactive demo card (`docs/demo_card.html`), reusable GitHub Action (`action.yml`), Homebrew formula (`packaging/homebrew/schlieren.rb`), Windows `x86_64` PyPI wheels, and canonical Apache-2.0 `LICENSE`.

## [0.2.0] - 2026-12-15

### Added
- Full 5-audit PyTorch backend (`Fisher-Rao IGS`, `BatchTopK` `Delta-Crosscoder` + `MNEME`, `EAP-IG`, Contrastive Logit Amplification, PVG Red-Team), OCP FP8 (`F8_E4M3` / `F8_E5M2`), parallel CPU diffing, per-head GQA `S_H`, `TinyLoRA`, and macOS `arm64` PyPI wheels.

## [0.1.0] - 2026-12-14

### Added
- Initial standalone release: zero-copy `safetensors` weight diffing, `GMT-Hybrid` invariants, HTML5 Model Diff Card, and Ed25519 `MechEval` attestations.
