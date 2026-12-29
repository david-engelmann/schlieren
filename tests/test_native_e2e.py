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
    assert att["schema"] == "schlieren-mecheval-v2"
    assert schlieren.verify_attestation(rep_json, att, expected_pubkey_hex=pk_hex) is True

    tampered_rep = dict(rep)
    tampered_rep["mode"] = "tampered"
    with pytest.raises(ValueError):
        schlieren.verify_attestation(json.dumps(tampered_rep), att, expected_pubkey_hex=pk_hex)

    html = schlieren.render_html_card(rep, attestation=att)
    assert html.startswith("<!DOCTYPE html>")
    assert html.isascii()
    assert "py_mech_1" in html

    forged_att = dict(att)
    forged_att["signature_hex"] = "00" * 64
    with pytest.raises(ValueError):
        schlieren.render_html_card(rep, attestation=forged_att)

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


def test_trajectory_verify_merge_and_terminal_summary(tmp_path: Path) -> None:
    base = tmp_path / "base"
    step1 = tmp_path / "step1"
    step2 = tmp_path / "step2"
    lora = tmp_path / "lora"
    merged = tmp_path / "merged"
    for p in (base, step1, step2, lora, merged):
        p.mkdir()

    w0 = [1.0, 0.0, 0.0, 1.0, 0.5, -0.5, 0.25, 0.75]
    w1 = [w0[i] + (0.2 if i == 0 else 0.0) for i in range(8)]
    w2 = [w0[i] + (0.4 if i == 0 else 0.0) for i in range(8)]
    _write_f32_safetensors(base / "model.safetensors", {"model.layers.0.q.weight": ([2, 4], w0)})
    _write_f32_safetensors(step1 / "model.safetensors", {"model.layers.0.q.weight": ([2, 4], w1)})
    _write_f32_safetensors(step2 / "model.safetensors", {"model.layers.0.q.weight": ([2, 4], w2)})

    traj = schlieren.analyze_trajectory([base, step1, step2])
    assert traj["schema"] == "schlieren-trajectory-v1"
    assert traj["passed"] is True
    assert abs(traj["tortuosity"] - 1.0) < 1e-6
    traj_html = schlieren.render_html_trajectory_card(traj)
    assert traj_html.startswith("<!DOCTYPE html>")
    assert traj_html.isascii()

    diff_rep = schlieren.diff_checkpoints(base, step2)
    summary_txt = schlieren.render_terminal_summary(diff_rep)
    assert summary_txt.isascii()
    assert "[PASS]" in summary_txt

    (lora / "adapter_config.json").write_text(
        json.dumps({"r": 2, "lora_alpha": 4.0, "use_rslora": False}), encoding="utf-8"
    )
    a_vals = [0.1, 0.0, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0]
    b_vals = [0.5, 0.0, 0.0, -0.5]
    _write_f32_safetensors(
        lora / "adapter_model.safetensors",
        {
            "model.layers.0.q.lora_A.weight": ([2, 4], a_vals),
            "model.layers.0.q.lora_B.weight": ([2, 2], b_vals),
        },
    )
    merged_w = list(w0)
    merged_w[0] += 2.0 * (0.5 * 0.1)
    merged_w[5] += 2.0 * (-0.5 * 0.1)
    _write_f32_safetensors(
        merged / "model.safetensors",
        {"model.layers.0.q.weight": ([2, 4], merged_w)},
    )
    vm = schlieren.verify_lora_merge(base, lora, merged, tolerance=1e-5)
    assert vm["passed"] is True
    assert vm["max_abs_error"] < 1e-6


def test_interference_and_durer_mech_eval_v1_roundtrip(tmp_path: Path) -> None:
    def _write_lora(path: Path, b0: float) -> None:
        path.mkdir()
        (path / "adapter_config.json").write_text(
            json.dumps(
                {
                    "r": 2,
                    "lora_alpha": 2.0,
                    "use_rslora": False,
                    "base_model_name_or_path": "Qwen/Qwen3-0.6B",
                }
            ),
            encoding="utf-8",
        )
        a = [0.0] * (2 * 6)
        a[0] = 1.0
        b = [0.0] * (8 * 2)
        b[0] = b0
        _write_f32_safetensors(
            path / "adapter_model.safetensors",
            {
                "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": ([2, 6], a),
                "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": ([8, 2], b),
            },
        )

    r1 = tmp_path / "r1"
    r2 = tmp_path / "r2"
    r3 = tmp_path / "r3"
    _write_lora(r1, 1.0)
    _write_lora(r2, 2.0)
    _write_lora(r3, 1.0)

    inter = schlieren.analyze_lora_interference([r1, r2, r3])
    assert inter["schema"] == "schlieren-interference-v1"
    assert abs(inter["drift_efficiency"] - (1.0 / 3.0)) < 1e-6
    assert abs(inter["pairwise_round_cosine"][0][2] + 1.0) < 1e-6
    ihtml = schlieren.render_html_interference_card(inter)
    assert ihtml.isascii()
    assert "LoRA Chain Interference Card" in ihtml

    sk_hex, pk_hex = schlieren.generate_keypair()
    digest = schlieren.blake3_hex(b"durer-mech-eval-artifact")
    durer_att = schlieren.sign_durer_mech_eval_attestation(
        signing_key_hex=sk_hex,
        verifier_id="schlieren-v0.5",
        base_model_id="Qwen/Qwen3-0.6B",
        artifact_digest_hex=digest,
        igs_value=0.012,
        cpr=0.99,
        max_genuine_delta_norm=0.42,
        sneaky_exploits=0,
        overall_pass=True,
    )
    assert durer_att["schema"] == "durer-mech-eval-v1"
    assert (
        schlieren.verify_durer_mech_eval_attestation(durer_att, expected_pubkey_hex=pk_hex) is True
    )
    tampered = dict(durer_att)
    tampered["igs_value"] = 0.001
    with pytest.raises(ValueError):
        schlieren.verify_durer_mech_eval_attestation(tampered, expected_pubkey_hex=pk_hex)


def test_python_cli_v050_parity(tmp_path: Path) -> None:
    from schlieren.cli import main as cli_main

    def _write_lora(path: Path, b0: float) -> None:
        path.mkdir()
        (path / "adapter_config.json").write_text(
            json.dumps(
                {
                    "r": 2,
                    "lora_alpha": 2.0,
                    "use_rslora": False,
                    "base_model_name_or_path": "Qwen/Qwen3-0.6B",
                }
            ),
            encoding="utf-8",
        )
        a = [0.0] * (2 * 6)
        a[0] = 1.0
        b = [0.0] * (8 * 2)
        b[0] = b0
        _write_f32_safetensors(
            path / "adapter_model.safetensors",
            {
                "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": ([2, 6], a),
                "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": ([8, 2], b),
            },
        )

    r1 = tmp_path / "r1"
    r2 = tmp_path / "r2"
    r3 = tmp_path / "r3"
    _write_lora(r1, 1.0)
    _write_lora(r2, 2.0)
    _write_lora(r3, 1.0)
    inter_json = tmp_path / "inter.json"
    inter_html = tmp_path / "inter.html"
    assert (
        cli_main(
            [
                "interference",
                "--adapters",
                str(r1),
                str(r2),
                str(r3),
                "--json",
                str(inter_json),
                "--html",
                str(inter_html),
            ]
        )
        == 0
    )
    assert inter_json.is_file()
    assert "LoRA Chain Interference Card" in inter_html.read_text(encoding="utf-8")
    assert (
        cli_main(
            [
                "interference",
                "--adapters",
                str(r1),
                str(r2),
                str(r3),
                "--min-round-cosine",
                "0.0",
            ]
        )
        == 2
    )

    base = tmp_path / "base"
    step1 = tmp_path / "step1"
    step2 = tmp_path / "step2"
    for d, val in ((base, 0.0), (step1, 0.2), (step2, 0.4)):
        d.mkdir()
        w = [0.0] * 16
        w[0] = val
        _write_f32_safetensors(
            d / "model.safetensors", {"model.layers.0.self_attn.q_proj.weight": ([4, 4], w)}
        )

    drift_json = tmp_path / "drift.json"
    drift_json.write_text(
        json.dumps(
            {
                "tv_cap": 0.068,
                "cumulative_tv_cap": 0.205,
                "steps": [
                    {"measured_tv": 0.0227, "anchor_kl": 0.070, "round_tv": 0.0227},
                    {"measured_tv": 0.0525, "anchor_kl": 0.253, "round_tv": 0.035},
                ],
            }
        ),
        encoding="utf-8",
    )
    traj_json = tmp_path / "traj.json"
    traj_html = tmp_path / "traj.html"
    assert (
        cli_main(
            [
                "trajectory",
                str(base),
                str(step1),
                str(step2),
                "--drift-metrics",
                str(drift_json),
                "--interference",
                str(inter_json),
                "--json",
                str(traj_json),
                "--html",
                str(traj_html),
            ]
        )
        == 0
    )
    thtml = traj_html.read_text(encoding="utf-8")
    assert "Measured Mean TV vs. Pinsker KL Upper Bound" in thtml
    assert "Round-to-Round Interference Cosine Heatmap" in thtml

    diff_json = tmp_path / "diff.json"
    assert cli_main(["diff", str(base), str(step1), "--json", str(diff_json)]) == 0
    sk_hex, pk_hex = schlieren.generate_keypair()
    key_path = tmp_path / "mech.sk"
    key_path.write_text(sk_hex + "\n", encoding="utf-8")
    durer_att = tmp_path / "durer_mech.json"
    with pytest.raises(ValueError, match="no mechanistic audit"):
        cli_main(
            [
                "attest",
                "--report",
                str(diff_json),
                "--key",
                str(key_path),
                "--out",
                str(durer_att),
                "--format",
                "durer-mech-v1",
                "--witness-id",
                "py_cli_v05",
            ]
        )

    mech_json = tmp_path / "mech.json"
    mech_json.write_text(
        json.dumps(
            {
                "fisher_rao_igs": {
                    "igs_value": 0.012,
                    "per_layer_igs": {"layer_0": 0.012},
                    "num_samples": 64,
                    "damping": 1e-6,
                    "anchor_dataset": "anchor",
                    "passed": True,
                },
                "delta_crosscoder": {
                    "total_latents": 16,
                    "shared_features": 12,
                    "novel_candidate_features": 1,
                    "mneme_filtered_shrinkage_count": 0,
                    "decoupled_novel_ratio": 0.02,
                    "reconstruction_r2": 0.96,
                    "passed": True,
                },
                "eap_ig": {
                    "ig_steps": 5,
                    "circuit_performance_ratio": 0.99,
                    "cpr_threshold": 0.98,
                    "preserved_edges": 10,
                    "total_edges": 10,
                    "jumprelu_clt_l0": 4.0,
                    "bilinear_qk_max_drift": 0.002,
                    "passed": True,
                },
                "pvg_redteam": {
                    "goodhart_gap": 0.0,
                    "sneaky_prover_bypass_rate": 0.0,
                    "verifier_accuracy": 1.0,
                    "num_rollouts": 32,
                    "passed": True,
                },
            }
        ),
        encoding="utf-8",
    )
    merged_json = tmp_path / "diff_merged.json"
    assert (
        cli_main(
            [
                "merge-audit",
                "--report",
                str(diff_json),
                "--mechanistic",
                str(mech_json),
                "--out",
                str(merged_json),
            ]
        )
        == 0
    )
    assert (
        cli_main(
            [
                "attest",
                "--report",
                str(merged_json),
                "--key",
                str(key_path),
                "--out",
                str(durer_att),
                "--format",
                "durer-mech-v1",
                "--witness-id",
                "py_cli_v05",
            ]
        )
        == 0
    )
    assert cli_main(["verify", "--attestation", str(durer_att), "--pubkey-hex", pk_hex]) == 0
    assert (
        cli_main(
            [
                "verify",
                "--report",
                str(merged_json),
                "--attestation",
                str(durer_att),
                "--pubkey-hex",
                pk_hex,
            ]
        )
        == 0
    )
    bad_report = tmp_path / "bad.json"
    bad_report.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError):
        cli_main(["verify", "--report", str(bad_report), "--attestation", str(durer_att)])
