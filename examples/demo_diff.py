"""Zero-download demo generating a synthetic hybrid checkpoint diff + HTML5 Model Diff Card."""

from __future__ import annotations

import json
import struct
import tempfile
from pathlib import Path

import schlieren


def _write_f32_safetensors(path: Path, tensors: dict[str, tuple[list[int], list[float]]]) -> None:
    header: dict[str, dict[str, object]] = {}
    payload = bytearray()
    for name, (shape, values) in tensors.items():
        start = len(payload)
        payload.extend(struct.pack(f"<{len(values)}f", *values))
        header[name] = {"dtype": "F32", "shape": shape, "data_offsets": [start, len(payload)]}
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hb)) + hb + bytes(payload))


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        base_dir = root / "base"
        cand_dir = root / "cand"
        base_dir.mkdir()
        cand_dir.mkdir()

        cfg = {
            "model_type": "qwen3_8_hybrid",
            "num_hidden_layers": 2,
            "hidden_size": 8,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 4,
            "layer_types": ["linear_attention", "full_attention"],
        }
        (base_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        (cand_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

        _write_f32_safetensors(
            base_dir / "model.safetensors",
            {
                "model.layers.0.linear_attn.q_proj.weight": ([4, 8], [0.1] * 32),
                "model.layers.0.linear_attn.k_proj.weight": ([4, 8], [0.2] * 32),
                "model.layers.1.self_attn.q_proj.weight": ([16, 8], [0.0] * 128),
                "model.layers.1.self_attn.o_proj.weight": ([8, 8], [0.1] * 64),
            },
        )
        q1_cand = [0.0] * 128
        q1_cand[0] = 0.04
        q1_cand[32] = 0.02
        _write_f32_safetensors(
            cand_dir / "model.safetensors",
            {
                "model.layers.0.linear_attn.q_proj.weight": ([4, 8], [0.105] * 32),
                "model.layers.0.linear_attn.k_proj.weight": ([4, 8], [0.198] * 32),
                "model.layers.1.self_attn.q_proj.weight": ([16, 8], q1_cand),
                "model.layers.1.self_attn.o_proj.weight": ([8, 8], [0.101] * 64),
            },
        )

        report = schlieren.diff_checkpoints(base_dir, cand_dir, max_spectral_norm=0.2)
        sk_hex, _ = schlieren.generate_keypair()
        att = schlieren.sign_attestation(json.dumps(report), sk_hex, witness_id="demo_mech_1")
        out_html = Path("demo_card.html")
        out_html.write_text(schlieren.render_html_card(report, attestation=att), encoding="utf-8")
        max_spec = report["summary"]["max_spectral_norm"]
        print(f"Wrote {out_html.resolve()} (max_spectral_norm={max_spec:.6f})")


if __name__ == "__main__":
    main()
