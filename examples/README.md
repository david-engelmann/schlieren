# Runnable Examples

Self-contained scripts demonstrating `schlieren` diagnostics, real GPU-trained
Durer LoRA geometry, and end-to-end Rust CLI attestation.

| Example | Dependencies | What It Does |
| :--- | :--- | :--- |
| [`demo_diff.py`](demo_diff.py) | `schlieren` Python package (no weight downloads) | Generates synthetic interactive HTML5 Model Diff, Trajectory (TV vs. Pinsker KL), and LoRA Chain Interference cards in ~1 second. |
| [`01_inspect_real_durer_geometry.py`](01_inspect_real_durer_geometry.py) | Python stdlib only (no `schlieren` install needed) | Loads [`docs/real_diffs/durer_lora_geometry.json`](../docs/real_diffs/durer_lora_geometry.json), prints a crisp ASCII comparison table of all 18 real GPU-trained checkpoints across 9 Durer runs, and flags the 42-layer `Gemma-4-E4B-it` `L12`/`L23` stable-rank phase shift. |
| [`02_cli_diff_and_attest.sh`](02_cli_diff_and_attest.sh) | `schlieren` CLI binary (or local `cargo build`) + `python3` | End-to-end CLI walkthrough creating temporary synthetic `safetensors` checkpoints and running `diff`, `inspect`, `keygen`, `attest`, and `verify` (exits `0` and cleans up its temp directory). |

## Quick Commands

```bash
# 1. Inspect real Durer LoRA checkpoint geometry (stdlib only)
python3 examples/01_inspect_real_durer_geometry.py

# 2. Run the end-to-end Rust CLI diff + Ed25519 attestation walkthrough
bash examples/02_cli_diff_and_attest.sh

# 3. Generate all three zero-download interactive HTML5 cards (requires pip install schlieren)
python examples/demo_diff.py \
  --out demo_card.html \
  --trajectory-out trajectory_demo.html \
  --interference-out interference_demo.html
```

See [docs/GETTING_STARTED.md](../docs/GETTING_STARTED.md) for full CLI and
Python API workflows, and
[docs/REAL_CHECKPOINT_CASE_STUDY.md](../docs/REAL_CHECKPOINT_CASE_STUDY.md) for
the full write-up of the 18 real checkpoints.
