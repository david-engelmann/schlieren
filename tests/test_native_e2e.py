"""End-to-end tests for `schlieren` Python bindings (`schlieren._native`)."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

import schlieren


def _write_f32_safetensors(path: Path, tensors: dict[str, tuple[list[int], list[float]]]) -> None:
    header: dict[str, dict[str, object]] = {}
    payload = bytearray()
    for name, (shape, values) in tensors.items():
        start = len(payload)
        payload.extend(struct.pack(f"<{len(values)}f", *values))
        end = len(payload)
        header[name] = {
            "dtype": "F32",
            "shape": shape,
            "data_offsets": [start, end],
        }
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes + bytes(payload))


def test_diff_inspect_report_and_attestation_roundtrip(tmp_path: Path) -> None:
    base_dir = tmp_path / "base"
    cand_dir = tmp_path / "cand"
    lora_dir = tmp_path / "lora"
    base_dir.mkdir()
    cand_dir.mkdir()
    lora_dir.mkdir()

    cfg = {
        "model_type": "qwen3",
        "num_hidden_layers": 1,
        "hidden_size": 4,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 2,
    }
    (base_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (cand_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    _write_f32_safetensors(
        base_dir / "model.safetensors",
        {"model.layers.0.self_attn.q_proj.weight": ([4, 4], [0.0] * 16)},
    )
    cand_w = [0.0] * 16
    cand_w[0] = 0.25
    cand_w[5] = 0.15
    _write_f32_safetensors(
        cand_dir / "model.safetensors",
        {"model.layers.0.self_attn.q_proj.weight": ([4, 4], cand_w)},
    )

    rep = schlieren.diff_checkpoints(base_dir, cand_dir, top_k=3, max_spectral_norm=0.5)
    assert rep["schema"] == "schlieren-diff-v1"
    assert rep["gate"]["passed"] is True
    assert abs(rep["summary"]["max_spectral_norm"] - 0.25) < 1e-6

    (lora_dir / "adapter_config.json").write_text(
        json.dumps({"r": 2, "lora_alpha": 4.0, "use_rslora": False}),
        encoding="utf-8",
    )
    _write_f32_safetensors(
        lora_dir / "adapter_model.safetensors",
        {
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": (
                [2, 4],
                [0.1, 0.0, 0.0, 0.0, 0.0, 0.2, 0.0, 0.0],
            ),
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": (
                [4, 2],
                [0.5, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0],
            ),
        },
    )
    lora_rep = schlieren.inspect_artifact(lora_dir, max_spectral_norm=0.5)
    assert lora_rep["mode"] == "inspect"
    assert abs(lora_rep["summary"]["max_spectral_norm"] - 0.2) < 1e-6

    sk_hex, pk_hex = schlieren.generate_keypair()
    rep_json = json.dumps(rep)
    att = schlieren.sign_attestation(rep_json, sk_hex, witness_id="py_mech_1")
    assert schlieren.verify_attestation(rep_json, att, expected_pubkey_hex=pk_hex) is True

    tampered_rep = dict(rep)
    tampered_rep["mode"] = "tampered"
    with pytest.raises(ValueError):
        schlieren.verify_attestation(json.dumps(tampered_rep), att, expected_pubkey_hex=pk_hex)

    html = schlieren.render_html_card(rep, attestation=att)
    assert html.startswith("<!DOCTYPE html>")
    assert html.isascii()
    assert "py_mech_1" in html

    durer_wit = schlieren.sign_durer_witness(
        witness_id="mech_witness_1",
        signing_key_hex=sk_hex,
        timescale="Tau1",
        target_model="Qwen/Qwen3-0.6B",
        base_weight_version=0,
        artifact_digest_hex=schlieren.blake3_hex(b"payload"),
    )
    assert durer_wit["role"] == "MechEval"
    assert len(durer_wit["signature_hex"]) == 128


def test_arch_presets_and_detection() -> None:
    presets = schlieren.list_arch_presets()
    ids = {p["model_id"] for p in presets}
    assert "Qwen/Qwen3.8-27B" in ids
    assert "google/gemma-4-31B-it" in ids

    detected = schlieren.detect_architecture(
        {
            "model_type": "gemma4",
            "num_hidden_layers": 2,
            "hidden_size": 32,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "attention_k_eq_v": True,
        }
    )
    assert detected["model_family"] == "gemma4"
    assert detected["layer_groups"][0]["has_v_proj"] is False
