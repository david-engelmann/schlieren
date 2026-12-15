# Contributing to schlieren

Thank you for your interest in contributing to `schlieren`!

## Ground Rules

- **License**: All contributions are licensed under **Apache-2.0**.
- **ASCII-only**: Keep source files, docs, and generated HTML/SVG strictly ASCII.
- **Zero C/BLAS dependencies in Rust core**: `schlieren-core` and `schlieren-report` must remain pure Rust.
- **Keep tests fast & synthetic**: Never commit model weights or require multi-GB checkpoint downloads in tests.

## Local Verification

```bash
cargo fmt --all -- --check
cargo fmt --manifest-path crates/schlieren-py/Cargo.toml -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy --manifest-path crates/schlieren-py/Cargo.toml -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
cargo test --workspace
cargo deny check advisories bans licenses sources
ruff check python tests examples
ruff format --check python tests examples
```
