# Getting Started with schlieren

This guide takes you from installation to generating zero-CDN HTML5 diagnostic
cards, running multi-round LoRA interference checks, verifying merged weights,
and signing strict Ed25519 `MechEval` attestations.

## 1. Installation

Choose the install path that matches your workflow:

```bash
# Native Rust CLI binary (zero C/BLAS dependencies)
cargo install schlieren

# Python CPU core (prebuilt wheels: Linux x86_64/aarch64, macOS arm64, Windows x86_64)
pip install schlieren

# Python + optional PyTorch GPU/Colab mechanistic and curvature audits
pip install "schlieren[gpu]"
```

Notes:

- `pip install "schlieren[torch]"` installs `torch`, `safetensors`, and
  `transformers` without `accelerate`.
- `pip install "schlieren[gpu]"` adds `accelerate` for multi-GPU / Colab runs.
- `python -m schlieren` and `schlieren-py` expose the same core subcommands as
  the Rust `schlieren` CLI, plus `hub-inspect` and `gpu-audit`.

## 2. Zero-Download Demos

Generate all three interactive single-file HTML5 dashboards locally in about
one second without downloading any model weights:

```bash
python examples/demo_diff.py \
  --out demo_card.html \
  --trajectory-out trajectory_demo.html \
  --interference-out interference_demo.html
```

Each generated HTML5 file is self-contained, strictly ASCII, XSS-escaped, and
makes zero external CDN requests.

To inspect the 18 checked-in real GPU-trained Durer LoRA checkpoint metrics
using only the Python standard library:

```bash
python3 examples/01_inspect_real_durer_geometry.py
```

## 3. Remote HuggingFace Hub Header Inspection

Inspect a remote HuggingFace Hub `safetensors` header, tensor inventory, and
detected architecture using HTTP `Range` requests without downloading full
weights:

```bash
python -m schlieren hub-inspect Qwen/Qwen3-8B
python -m schlieren hub-inspect Qwen/Qwen3-8B --filename model.safetensors --revision main --json header.json
```

## 4. Core CLI Workflows

### Diff two checkpoints or a PEFT LoRA / DoRA adapter

`schlieren diff` memory-maps single or sharded `safetensors` and `GGUF` v2/v3
(`F32`, `F16`, `BF16`, `Q4_0`, `Q8_0`) artifacts via `memmap2` and computes
spectral norm, Frobenius norm, stable rank, top-k singular values, Shuttleworth
intruder-dimension scores, and `GMT-Hybrid` symmetry invariants in parallel.

```bash
schlieren diff ./base_model ./candidate_or_lora \
  --json diff.json \
  --html card.html \
  --summary
```

Add fail-closed CI thresholds and optional `trialproof` export:

```bash
schlieren diff ./base_model ./candidate_or_lora \
  --json diff.json \
  --html card.html \
  --max-spectral-norm 0.05 \
  --max-top1-energy 0.60 \
  --min-stable-rank 4.0 \
  --trialproof-diff-json diff_tp.json \
  --card-url https://schlieren.durer.online/demo_card.html
```

Use `inspect` to audit a standalone LoRA adapter, `TinyLoRA`, or checkpoint
without providing a base model:

```bash
schlieren inspect ./lora_adapter --json inspect.json --html inspect_card.html --summary
```

### Multi-round factorized LoRA chain interference

Measure exact round-to-round interference (`Delta_1 = C_1`,
`Delta_r = C_r - C_{r-1}`) across a compounded PEFT LoRA adapter chain without
materializing dense `B @ A` matrices:

```bash
schlieren interference \
  --adapters ./round_1 ./round_2 ./round_3 \
  --json inter.json \
  --html interference.html \
  --min-round-cosine 0.0 \
  --max-undone-share 0.25
```

Note: DoRA magnitude vectors are rejected by `interference` because exact
factorized interference requires pure `scale * B @ A` pairs.

### Multi-step trajectory and TV-vs-Pinsker KL card

Analyze `[base, step_1, ..., step_N]` trajectory tortuosity, step cosine
alignment, and optional measured TV vs. Pinsker KL upper bounds
(`sqrt(KL / 2)`):

```bash
schlieren trajectory ./base ./step_1 ./step_2 ./step_3 \
  --drift-metrics drift.json \
  --interference inter.json \
  --json traj.json \
  --html trajectory.html \
  --max-spectral-norm 0.25
```

### Verify LoRA merge exactness

Confirm mathematically that a merged checkpoint matches
`W_merged == W_base + scale * B @ A` within a strict elementwise tolerance:

```bash
schlieren verify-merge \
  --base ./base_model \
  --adapter ./lora_adapter \
  --merged ./merged_model \
  --tolerance 1e-3 \
  --json verify_merge.json
```

### Turnkey GPU / Colab mechanistic audit

Run Rust CPU geometry alongside PyTorch GPU audits (`K-FAC` Fisher-Rao IGS,
5-step causal EAP-IG, contrastive logit amplification, and Linear CKA), merge
the results, render an HTML5 card, and optionally sign an Ed25519 attestation:

```bash
python -m schlieren gpu-audit ./base_model ./candidate_model \
  --curvature-mode kfac \
  --min-cpr 0.98 \
  --json merged_audit.json \
  --html card.html \
  --attest-key mecheval.sk \
  --attest-out attestation.json
```

To attach a previously computed GPU mechanistic JSON report to an existing CPU
diff report:

```bash
schlieren merge-audit \
  --report diff.json \
  --mechanistic mech.json \
  --out merged_audit.json \
  --html card.html
```

See [notebooks/schlieren_colab_gpu_audit.ipynb](../notebooks/schlieren_colab_gpu_audit.ipynb)
for the Colab Pro+ workflow.

## 5. Ed25519 Keygen, Attest, and Verify

`schlieren` uses `ed25519-dalek` `verify_strict` over domain-separated
canonical payloads bound to streaming BLAKE3 digests, enforcing Unix mode `0600`
on signing keyfiles.

```bash
# Generate a fresh Ed25519 signing key (mode 0600 on Unix)
schlieren keygen --out mecheval.sk

# Sign a standalone schlieren-mecheval-v2 attestation (default)
schlieren attest \
  --report diff.json \
  --key mecheval.sk \
  --out attestation.json

# Sign and bind a specific artifact digest into artifact_digests (v2 only)
schlieren attest \
  --report diff.json \
  --key mecheval.sk \
  --artifact ./candidate_or_lora \
  --out attestation.json

# Emit a Durer-compatible DURER-COMMIT-V1 MechEval witness alongside
schlieren attest \
  --report diff.json \
  --key mecheval.sk \
  --durer-witness \
  --timescale Tau1 \
  --base-weight-version 0 \
  --out attestation.json

# Sign a native durer-mech-eval-v1 attestation
# Requires a complete mechanistic audit (via merge-audit or gpu-audit)
schlieren attest \
  --report merged_audit.json \
  --key mecheval.sk \
  --format durer-mech-v1 \
  --out durer_mech.json

# Strictly verify attestations
schlieren verify --report diff.json --attestation attestation.json
schlieren verify --attestation durer_mech.json

# Re-render an HTML5 card with a strictly verified attestation badge
schlieren report diff.json --html card.html --attestation attestation.json
```

Schema notes:

- `schlieren-mecheval-v2` (default) uses domain separator
  `SCHLIEREN-MECHEVAL-V2\0` and signs sorted `artifact_digests`.
- Legacy `schlieren-mecheval-v1` is accepted on `verify` only when
  `artifact_digests` is empty.
- `durer-mech-eval-v1` uses domain separator `DURER-MECH-EVAL-V1\0` and rejects
  non-finite scalars or `overall_pass=false`.
- `DURER-COMMIT-V1\0` witness fragments support timescales `Tau0`..`Tau5`.

For an executable end-to-end walkthrough of `diff`, `inspect`, `keygen`,
`attest`, and `verify`, run:

```bash
bash examples/02_cli_diff_and_attest.sh
```

## 6. GitHub Action

Gate pull requests or model-promotion pipelines with the composite GitHub
Action defined in [action.yml](../action.yml):

```yaml
- uses: david-engelmann/schlieren@v0.5.1
  with:
    base: ./base_model
    candidate: ./candidate_or_lora
    max-spectral-norm: "0.05"
    max-top1-energy: "0.60"
    min-stable-rank: "4.0"
    json-out: schlieren-diff.json
    html-out: schlieren-card.html
```

Outputs exposed for downstream steps:

- `gate-passed` (`true` or `false`)
- `max-spectral-norm`
- `json-path`
- `html-path`

## Next Steps

- [METRICS_GUIDE.md](METRICS_GUIDE.md): formulas and interpretation for every
  CPU geometry, GMT-Hybrid, interference, GPU mechanistic, and TV-vs-Pinsker
  metric.
- [REAL_CHECKPOINT_CASE_STUDY.md](REAL_CHECKPOINT_CASE_STUDY.md): 18 real
  GPU-trained Durer LoRA checkpoints across 9 runs, including the 42-layer
  `Gemma-4-E4B-it` stable-rank phase shift.
- [../examples/README.md](../examples/README.md): runnable scripts covering
  zero-download cards, real-geometry inspection, and CLI attestation.
