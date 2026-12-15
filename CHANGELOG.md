# Changelog

All notable changes to `schlieren` are documented in this file.

## [0.2.0] - 2026-12-15

### Added
- **Full PyTorch Mechanistic & Curvature Backends (`schlieren[torch]` / `schlieren[gpu]`)**:
  - `run_fisher_rao_igs`: empirical diagonal Fisher-Rao Information Geometric Sensitivity.
  - `run_delta_crosscoder`: `BatchTopK` `Delta-Crosscoder` with `MNEME` shrinkage/decoupling filtering.
  - `run_eap_ig`: 5-step bootstrapped `EAP-IG` circuit preservation (`CPR`), `JumpReLU` CLT `L0`, and bilinear `QK` attribution drift.
  - `run_contrastive_logit_audit` & `run_pvg_redteam`: contrastive logit amplification and PVG sneaky-prover / Goodhart red-teaming.
  - `TorchGpuAuditBackend` and `tests/test_torch_audits.py` verified in CI with zero skips.
- **Rust Core & Report Upgrades**:
  - OCP FP8 (`F8_E4M3` and `F8_E5M2`) decoding with fail-closed non-finite checks.
  - Parallel CPU shard diffing via `std::thread::scope`.
  - Per-head GQA `S_H` decomposition (`GqaHeadMetric`) and `TinyLoRA` support.
  - `MechanisticAuditReport` schema, `attach_mechanistic_audit`, `schlieren merge-audit`, `schlieren.merge_mechanistic_audit`, and HTML5 Mechanistic Audit card panels.
- **Launch & Packaging Polish**:
  - Canonical Apache-2.0 `LICENSE`, `SECURITY.md`, `CONTRIBUTING.md`, `examples/demo_diff.py`, `notebooks/schlieren_colab_gpu_audit.ipynb`, `python -m schlieren`, and prebuilt macOS `arm64` PyPI wheels alongside Linux `x86_64`/`aarch64`.

## [0.1.0] - 2026-12-14

### Added
- Initial standalone release: zero-copy `safetensors` weight diffing, `GMT-Hybrid` invariants, HTML5 Model Diff Card, Ed25519 `MechEval` attestations, CLI, and PyO3 bindings.
