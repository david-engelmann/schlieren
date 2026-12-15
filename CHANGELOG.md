# Changelog

All notable changes to `schlieren` are documented in this file.

## [0.1.0] - 2026-12-14

### Added
- `schlieren-core`: zero-copy memory-mapped `safetensors` loader (single-file, sharded index, PEFT LoRA / rsLoRA), pure-Rust FP16/BF16/F32/F64 decoders with fail-closed non-finite checks, exact factorized LoRA SVD and randomized/Jacobi dense SVD, `GMT-Hybrid` symmetry invariants (`GQA`, `GatedDeltaNet` `O(d_k)` Gram drift, double-width gated `q_proj` split, `Gemma 4` `k_eq_v`), and Ed25519 `MechEval` attestations (`schlieren-mecheval-v1` + optional `DURER-COMMIT-V1` interop).
- `schlieren-report`: zero-CDN, single-file interactive HTML5 Model Diff Card renderer with inline SVG charts and embedded JSON.
- `schlieren`: native Rust CLI (`diff`, `inspect`, `report`, `keygen`, `attest`, `verify`, `arch`).
- `schlieren` Python package + PyO3 `schlieren._native` extension (`abi3-py311`) and `schlieren.backends` typed GPU audit interfaces.
