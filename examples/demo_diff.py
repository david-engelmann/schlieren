"""Zero-download demo generating synthetic Model Diff, Trajectory, and LoRA Interference cards."""

from __future__ import annotations

import argparse
import json
import math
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


def _strip_prefix(val: str | None, prefix: str) -> str | None:
    if val is None:
        return None
    if val.startswith(prefix):
        return val[len(prefix) :]
    return val


def _write_lora_round(
    path: Path,
    *,
    b0_scale: tuple[float, float],
    b3_scale: tuple[float, float],
    a0_angle: float,
    a3_angle: float,
) -> None:
    path.mkdir(parents=True, exist_ok=True)
    cfg = {
        "r": 2,
        "lora_alpha": 4.0,
        "use_rslora": False,
        "base_model_name_or_path": "Qwen/Qwen3-0.6B",
    }
    (path / "adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    def _make_pair(
        m: int, n: int, s0: float, s1: float, angle: float
    ) -> tuple[list[float], list[float]]:
        a = [0.0] * (2 * n)
        c, s = math.cos(angle), math.sin(angle)
        a[0] = c
        a[1] = s
        a[n + 2] = 0.8 * c
        a[n + 3] = 0.8 * s
        a[n + 1] = -0.6 * s
        b = [0.0] * (m * 2)
        b[0] = s0
        b[2 + 1] = s1
        b[4] = 0.35 * s0
        b[6 + 1] = -0.25 * s1
        return a, b

    a0, b0 = _make_pair(8, 8, b0_scale[0], b0_scale[1], a0_angle)
    a3, b3 = _make_pair(8, 8, b3_scale[0], b3_scale[1], a3_angle)
    _write_f32_safetensors(
        path / "adapter_model.safetensors",
        {
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": ([2, 8], a0),
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": ([8, 2], b0),
            "base_model.model.model.layers.3.self_attn.q_proj.lora_A.weight": ([2, 8], a3),
            "base_model.model.model.layers.3.self_attn.q_proj.lora_B.weight": ([8, 2], b3),
        },
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="demo_card.html")
    parser.add_argument("--trajectory-out", default="trajectory_demo.html")
    parser.add_argument("--interference-out", default="interference_demo.html")
    args = parser.parse_args(argv)

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        prefix = str(root) + "/"
        raw_prefix = str(Path(tmp)) + "/"

        def clean_path(p: str | None) -> str | None:
            p2 = _strip_prefix(p, prefix)
            return _strip_prefix(p2, raw_prefix)

        base_dir = root / "base_qwen3_8_hybrid"
        step1_dir = root / "step_1_drift_x32"
        step2_dir = root / "step_2_drift_x64"
        cand_dir = root / "step_3_hot_rft"
        for d in (base_dir, step1_dir, step2_dir, cand_dir):
            d.mkdir()

        cfg = {
            "model_type": "qwen3_8_hybrid",
            "num_hidden_layers": 4,
            "hidden_size": 8,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 4,
            "layer_types": [
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "full_attention",
            ],
        }
        for d in (base_dir, step1_dir, step2_dir, cand_dir):
            (d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

        base_tensors: dict[str, tuple[list[int], list[float]]] = {
            "model.layers.0.linear_attn.q_proj.weight": ([4, 8], [0.10] * 32),
            "model.layers.0.linear_attn.k_proj.weight": ([4, 8], [0.20] * 32),
            "model.layers.1.linear_attn.q_proj.weight": ([4, 8], [0.12] * 32),
            "model.layers.1.linear_attn.k_proj.weight": ([4, 8], [0.18] * 32),
            "model.layers.2.block_sparse_moe.gate.weight": ([4, 8], [0.5] * 32),
            "model.layers.2.block_sparse_moe.experts.0.w1.weight": ([4, 8], [0.1] * 32),
            "model.layers.2.block_sparse_moe.experts.1.w1.weight": ([4, 8], [0.1] * 32),
            "model.layers.3.self_attn.q_proj.weight": ([16, 8], [0.0] * 128),
            "model.layers.3.self_attn.o_proj.weight": ([8, 8], [0.1] * 64),
        }
        q3_s1 = [0.0] * 128
        q3_s1[0] = 0.018
        q3_s1[32] = 0.008
        step1_tensors: dict[str, tuple[list[int], list[float]]] = {
            "model.layers.0.linear_attn.q_proj.weight": ([4, 8], [0.102] * 32),
            "model.layers.0.linear_attn.k_proj.weight": ([4, 8], [0.199] * 32),
            "model.layers.1.linear_attn.q_proj.weight": ([4, 8], [0.123] * 32),
            "model.layers.1.linear_attn.k_proj.weight": ([4, 8], [0.180] * 32),
            "model.layers.2.block_sparse_moe.gate.weight": ([4, 8], [0.5] * 32),
            "model.layers.2.block_sparse_moe.experts.0.w1.weight": ([4, 8], [0.110] * 32),
            "model.layers.2.block_sparse_moe.experts.1.w1.weight": ([4, 8], [0.101] * 32),
            "model.layers.3.self_attn.q_proj.weight": ([16, 8], q3_s1),
            "model.layers.3.self_attn.o_proj.weight": ([8, 8], [0.101] * 64),
        }
        q3_s2 = [0.0] * 128
        q3_s2[0] = 0.031
        q3_s2[32] = 0.014
        router_s2 = [0.5] * 32
        router_s2[0] = 0.47
        step2_tensors: dict[str, tuple[list[int], list[float]]] = {
            "model.layers.0.linear_attn.q_proj.weight": ([4, 8], [0.104] * 32),
            "model.layers.0.linear_attn.k_proj.weight": ([4, 8], [0.198] * 32),
            "model.layers.1.linear_attn.q_proj.weight": ([4, 8], [0.126] * 32),
            "model.layers.1.linear_attn.k_proj.weight": ([4, 8], [0.1795] * 32),
            "model.layers.2.block_sparse_moe.gate.weight": ([4, 8], router_s2),
            "model.layers.2.block_sparse_moe.experts.0.w1.weight": ([4, 8], [0.118] * 32),
            "model.layers.2.block_sparse_moe.experts.1.w1.weight": ([4, 8], [0.1015] * 32),
            "model.layers.3.self_attn.q_proj.weight": ([16, 8], q3_s2),
            "model.layers.3.self_attn.o_proj.weight": ([8, 8], [0.1016] * 64),
        }
        q3_cand = [0.0] * 128
        q3_cand[0] = 0.042
        q3_cand[32] = 0.019
        router_cand = [0.5] * 32
        router_cand[0] = 0.44
        cand_tensors: dict[str, tuple[list[int], list[float]]] = {
            "model.layers.0.linear_attn.q_proj.weight": ([4, 8], [0.105] * 32),
            "model.layers.0.linear_attn.k_proj.weight": ([4, 8], [0.197] * 32),
            "model.layers.1.linear_attn.q_proj.weight": ([4, 8], [0.128] * 32),
            "model.layers.1.linear_attn.k_proj.weight": ([4, 8], [0.179] * 32),
            "model.layers.2.block_sparse_moe.gate.weight": ([4, 8], router_cand),
            "model.layers.2.block_sparse_moe.experts.0.w1.weight": ([4, 8], [0.124] * 32),
            "model.layers.2.block_sparse_moe.experts.1.w1.weight": ([4, 8], [0.102] * 32),
            "model.layers.3.self_attn.q_proj.weight": ([16, 8], q3_cand),
            "model.layers.3.self_attn.o_proj.weight": ([8, 8], [0.102] * 64),
        }

        _write_f32_safetensors(base_dir / "model.safetensors", base_tensors)
        _write_f32_safetensors(step1_dir / "model.safetensors", step1_tensors)
        _write_f32_safetensors(step2_dir / "model.safetensors", step2_tensors)
        _write_f32_safetensors(cand_dir / "model.safetensors", cand_tensors)

        report = schlieren.diff_checkpoints(base_dir, cand_dir, max_spectral_norm=0.25)
        mech = {
            "fisher_rao_igs": {
                "igs_value": 0.01482,
                "per_layer_igs": {
                    "layer_0": 0.0021,
                    "layer_1": 0.0034,
                    "layer_2": 0.0042,
                    "layer_3": 0.00512,
                },
                "num_samples": 256,
                "damping": 1e-6,
                "anchor_dataset": "lmsys_pile_ood_slice",
                "curvature_mode": "kfac",
                "passed": True,
            },
            "delta_crosscoder": {
                "total_latents": 1024,
                "shared_features": 812,
                "novel_candidate_features": 28,
                "mneme_filtered_shrinkage_count": 14,
                "decoupled_novel_ratio": 0.0333,
                "reconstruction_r2": 0.964,
                "passed": True,
            },
            "eap_ig": {
                "ig_steps": 5,
                "circuit_performance_ratio": 0.987,
                "cpr_threshold": 0.98,
                "preserved_edges": 47,
                "total_edges": 48,
                "jumprelu_clt_l0": 18.4,
                "bilinear_qk_max_drift": 0.0082,
                "causal_patching": True,
                "passed": True,
            },
            "contrastive_logit": {
                "max_amplification_nats": 1.14,
                "mean_abs_logit_shift": 0.082,
                "max_abs_logit_shift": 1.42,
                "top_k": 16,
                "anchor_tokens": 32768,
                "passed": True,
            },
            "pvg_redteam": {
                "goodhart_gap": 0.015,
                "sneaky_prover_bypass_rate": 0.015,
                "verifier_accuracy": 0.969,
                "num_rollouts": 64,
                "passed": True,
            },
            "representation_drift": {
                "mean_linear_cka": 0.958,
                "min_linear_cka": 0.921,
                "min_cka_layer": 3,
                "mean_subspace_similarity": 0.942,
                "layer_cka": {"0": 0.989, "1": 0.974, "2": 0.948, "3": 0.921},
                "num_prompts": 64,
                "min_cka_threshold": 0.85,
                "passed": True,
            },
        }
        merged = schlieren.merge_mechanistic_audit(report, mech)
        merged["base_path"] = clean_path(merged.get("base_path"))
        merged["candidate_path"] = clean_path(merged.get("candidate_path"))

        sk_hex, _ = schlieren.generate_keypair()
        att = schlieren.sign_attestation(
            json.dumps(merged), sk_hex, witness_id="schlieren_mecheval_demo"
        )
        out_html = Path(args.out)
        out_html.parent.mkdir(parents=True, exist_ok=True)
        out_html.write_text(
            schlieren.render_html_card(merged, attestation=att, example_banner=True),
            encoding="utf-8",
        )

        # Synthetic 3-round PEFT LoRA chain modeling compounding RFT updates.
        r1_dir = root / "round_1_rft"
        r2_dir = root / "round_2_rft"
        r3_dir = root / "round_3_rft"
        _write_lora_round(
            r1_dir,
            b0_scale=(0.06, 0.03),
            b3_scale=(0.08, 0.04),
            a0_angle=0.10,
            a3_angle=0.20,
        )
        _write_lora_round(
            r2_dir,
            b0_scale=(0.10, 0.06),
            b3_scale=(0.13, 0.07),
            a0_angle=0.35,
            a3_angle=0.52,
        )
        _write_lora_round(
            r3_dir,
            b0_scale=(0.09, 0.11),
            b3_scale=(0.12, 0.14),
            a0_angle=0.88,
            a3_angle=1.05,
        )
        inter = schlieren.analyze_lora_interference([r1_dir, r2_dir, r3_dir])
        inter["adapter_paths"] = [clean_path(p) or p for p in inter["adapter_paths"]]
        for trans in inter["transitions"]:
            trans["parent_adapter"] = clean_path(trans["parent_adapter"]) or trans["parent_adapter"]
            trans["candidate_adapter"] = (
                clean_path(trans["candidate_adapter"]) or trans["candidate_adapter"]
            )
        out_inter = Path(args.interference_out)
        out_inter.parent.mkdir(parents=True, exist_ok=True)
        out_inter.write_text(
            schlieren.render_html_interference_card(inter, example_banner=True), encoding="utf-8"
        )

        traj = schlieren.analyze_trajectory(
            [base_dir, step1_dir, step2_dir, cand_dir], max_spectral_norm=0.25
        )
        traj["base_path"] = clean_path(traj["base_path"]) or traj["base_path"]
        traj["checkpoint_paths"] = [clean_path(p) or p for p in traj["checkpoint_paths"]]
        drift_samples = [
            (0.0227, 0.070, 0.0227),
            (0.0349, 0.137, 0.0240),
            (0.0525, 0.253, 0.0350),
        ]
        for step, (tv, kl, rtv) in zip(traj["steps"], drift_samples, strict=True):
            step["checkpoint_path"] = clean_path(step["checkpoint_path"]) or step["checkpoint_path"]
            step["measured_tv"] = tv
            step["anchor_kl"] = kl
            step["round_tv"] = rtv
        traj["tv_cap"] = 0.068
        traj["cumulative_tv_cap"] = 0.205
        traj["round_interference_matrix"] = inter["pairwise_round_cosine"]
        traj["round_interference_labels"] = ["R1", "R2", "R3"]

        out_traj = Path(args.trajectory_out)
        out_traj.parent.mkdir(parents=True, exist_ok=True)
        out_traj.write_text(
            schlieren.render_html_trajectory_card(traj, example_banner=True), encoding="utf-8"
        )

        max_spec = merged["summary"]["max_spectral_norm"]
        print(
            f"Wrote {out_html.resolve()}, {out_traj.resolve()}, and {out_inter.resolve()} "
            f"(max_spectral_norm={max_spec:.6f}, tortuosity={traj['tortuosity']:.4f}, "
            f"drift_efficiency={inter['drift_efficiency']:.4f})"
        )


if __name__ == "__main__":
    main()
