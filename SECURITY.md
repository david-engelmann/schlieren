# Security Policy

## Reporting a Vulnerability

If you discover a security issue in `schlieren` (including `safetensors` memory-map parsing, Ed25519 signature verification, keyfile permissions, or HTML5 Model Diff Card escaping), please report it privately via GitHub Security Advisories (`https://github.com/david-engelmann/schlieren/security/advisories/new`) rather than opening a public issue.

## Security Model & Guarantees

- **Fail-Closed Numerics**: All `F64`, `F32`, `F16`, `BF16`, `F8_E4M3`, `F8_E5M2`, and GGUF (`Q4_0`, `Q8_0`) tensor decoders reject `NaN` and `Inf` weights before downstream metrics are computed. Factorized LoRA interference checks reject mismatched base models, module sets, and unsupported DoRA magnitude vectors.
- **Strict Ed25519 Verification**: `schlieren-core` uses `ed25519-dalek` `verify_strict` over domain-separated canonical payloads (`schlieren-mecheval-v1`, native `durer-mech-eval-v1` / `DURER-MECH-EVAL-V1\0`, and `DURER-COMMIT-V1\0`) bound to streaming BLAKE3 digests, rejects `overall_pass=false` and non-finite metrics in `durer-mech-eval-v1`, and enforces `0600` or stricter private key permissions on Unix.
- **Path-Traversal Guard**: Sharded `model.safetensors.index.json` loaders reject absolute paths and `..` traversal components.
- **Zero-CDN XSS-Escaped HTML5 Cards**: `schlieren-report` escapes all interpolated strings and embedded `<script type="application/json">` payloads and makes zero external network requests.
