#!/usr/bin/env bash
# End-to-end runnable CLI walkthrough: synthetic safetensors diff, inspect,
# Ed25519 keygen, attest (schlieren-mecheval-v2), and strict verify.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

if command -v schlieren >/dev/null 2>&1; then
  SCHLIEREN_BIN="$(command -v schlieren)"
elif [ -x "${REPO_ROOT}/target/release/schlieren" ]; then
  SCHLIEREN_BIN="${REPO_ROOT}/target/release/schlieren"
elif [ -x "${REPO_ROOT}/target/debug/schlieren" ]; then
  SCHLIEREN_BIN="${REPO_ROOT}/target/debug/schlieren"
else
  echo "Building schlieren CLI binary with cargo..."
  PATH="/Users/david/.cargo/bin:${PATH}" cargo build --manifest-path "${REPO_ROOT}/Cargo.toml" --bin schlieren --locked
  SCHLIEREN_BIN="${REPO_ROOT}/target/debug/schlieren"
fi

WORKDIR="$(mktemp -d "${TMPDIR:-/tmp}/schlieren-demo.XXXXXX")"
cleanup() {
  rm -rf "${WORKDIR}"
}
trap cleanup EXIT

echo "Using binary : ${SCHLIEREN_BIN}"
echo "Temp workdir : ${WORKDIR}"
echo

# 1. Create tiny synthetic base & candidate safetensors checkpoints via stdlib Python.
python3 - "${WORKDIR}" <<'PY'
import json
import struct
import sys
from pathlib import Path

root = Path(sys.argv[1])
base_dir = root / "base_model"
cand_dir = root / "candidate_model"
base_dir.mkdir(parents=True, exist_ok=True)
cand_dir.mkdir(parents=True, exist_ok=True)

cfg = {
    "model_type": "qwen3",
    "num_hidden_layers": 2,
    "hidden_size": 8,
    "num_attention_heads": 2,
    "num_key_value_heads": 2,
    "head_dim": 4,
}
for d in (base_dir, cand_dir):
    (d / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")


def write_f32_safetensors(path: Path, tensors: dict) -> None:
    header = {}
    payload = bytearray()
    for name, (shape, values) in tensors.items():
        start = len(payload)
        payload.extend(struct.pack(f"<{len(values)}f", *values))
        header[name] = {
            "dtype": "F32",
            "shape": shape,
            "data_offsets": [start, len(payload)],
        }
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hb)) + hb + bytes(payload))


base_q0 = [0.10] * 64
cand_q0 = [0.10] * 64
cand_q0[0] = 0.125
cand_q0[9] = 0.112
cand_q0[18] = 0.109

base_tensors = {
    "model.layers.0.self_attn.q_proj.weight": ([8, 8], base_q0),
    "model.layers.0.self_attn.o_proj.weight": ([8, 8], [0.05] * 64),
    "model.layers.1.self_attn.q_proj.weight": ([8, 8], [0.08] * 64),
    "model.layers.1.self_attn.o_proj.weight": ([8, 8], [0.04] * 64),
}
cand_tensors = {
    "model.layers.0.self_attn.q_proj.weight": ([8, 8], cand_q0),
    "model.layers.0.self_attn.o_proj.weight": ([8, 8], [0.052] * 64),
    "model.layers.1.self_attn.q_proj.weight": ([8, 8], [0.084] * 64),
    "model.layers.1.self_attn.o_proj.weight": ([8, 8], [0.041] * 64),
}

write_f32_safetensors(base_dir / "model.safetensors", base_tensors)
write_f32_safetensors(cand_dir / "model.safetensors", cand_tensors)
print("Wrote synthetic base_model and candidate_model checkpoints.")
PY

echo
echo "--- [1/5] schlieren diff --json --html --summary ---"
"${SCHLIEREN_BIN}" diff \
  "${WORKDIR}/base_model" \
  "${WORKDIR}/candidate_model" \
  --json "${WORKDIR}/diff.json" \
  --html "${WORKDIR}/card.html" \
  --max-spectral-norm 0.10 \
  --summary

echo
echo "--- [2/5] schlieren inspect --summary ---"
"${SCHLIEREN_BIN}" inspect \
  "${WORKDIR}/candidate_model" \
  --summary

echo
echo "--- [3/5] schlieren keygen ---"
"${SCHLIEREN_BIN}" keygen --out "${WORKDIR}/mecheval.sk"

echo
echo "--- [4/5] schlieren attest (schlieren-mecheval-v2) ---"
"${SCHLIEREN_BIN}" attest \
  --report "${WORKDIR}/diff.json" \
  --key "${WORKDIR}/mecheval.sk" \
  --artifact "${WORKDIR}/candidate_model" \
  --witness-id "example_mecheval_1" \
  --out "${WORKDIR}/attestation.json"

echo
echo "--- [5/5] schlieren verify ---"
"${SCHLIEREN_BIN}" verify \
  --report "${WORKDIR}/diff.json" \
  --attestation "${WORKDIR}/attestation.json"

echo
echo "End-to-end walkthrough passed."
echo
echo "Additional workflows (not run here):"
echo "  # Zero-download Python dashboards (requires: pip install schlieren)"
echo "  python examples/demo_diff.py --out demo_card.html --trajectory-out trajectory_demo.html --interference-out interference_demo.html"
echo
echo "  # Native Durer MechEval v1 attestation (requires full mechanistic audit via merge-audit or gpu-audit)"
echo "  schlieren attest --report merged_audit.json --key mecheval.sk --format durer-mech-v1 --out durer_mech.json"
echo "  schlieren verify --attestation durer_mech.json"
