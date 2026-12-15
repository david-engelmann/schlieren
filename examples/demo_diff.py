"""Zero-download demo generating a rich synthetic checkpoint diff + HTML5 Model Diff Card."""

from __future__ import annotations

import argparse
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


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="demo_card.html")
    parser.add_argument("--trajectory-out", default="trajectory_demo.html")
    args = parser.parse_args(argv)

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        base_dir = root / "base_qwen3_8_hybrid"
        mid_dir = root / "step_1_sft"
        cand_dir = root / "post_train_candidate"
        base_dir.mkdir()
        mid_dir.mkdir()
        cand_dir.mkdir()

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
        (base_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        (mid_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        (cand_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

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
        q3_mid = [0.0] * 128
        q3_mid[0] = 0.022
        q3_mid[32] = 0.011
        mid_tensors: dict[str, tuple[list[int], list[float]]] = {
            "model.layers.0.linear_attn.q_proj.weight": ([4, 8], [0.102] * 32),
            "model.layers.0.linear_attn.k_proj.weight": ([4, 8], [0.199] * 32),
            "model.layers.1.linear_attn.q_proj.weight": ([4, 8], [0.124] * 32),
            "model.layers.1.linear_attn.k_proj.weight": ([4, 8], [0.180] * 32),
            "model.layers.2.block_sparse_moe.gate.weight": ([4, 8], [0.5] * 32),
            "model.layers.2.block_sparse_moe.experts.0.w1.weight": ([4, 8], [0.112] * 32),
            "model.layers.2.block_sparse_moe.experts.1.w1.weight": ([4, 8], [0.101] * 32),
            "model.layers.3.self_attn.q_proj.weight": ([16, 8], q3_mid),
            "model.layers.3.self_attn.o_proj.weight": ([8, 8], [0.101] * 64),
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

        _write_f32_st = _write_f32_safetensors
        _write_f32_st(base_dir / "model.safetensors", base_tensors)
        _write_f32_st(mid_dir / "model.safetensors", mid_tensors)
        _write_f32_st(cand_dir / "model.safetensors", cand_tensors)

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
        sk_hex, _ = schlieren.generate_keypair()
        att = schlieren.sign_attestation(
            json.dumps(merged), sk_hex, witness_id="schlieren_mecheval_demo"
        )
        out_html = Path(args.out)
        out_html.parent.mkdir(parents=True, exist_ok=True)
        out_html.write_text(schlieren.render_html_card(merged, attestation=att), encoding="utf-8")

        traj = schlieren.analyze_trajectory([base_dir, mid_dir, cand_dir], max_spectral_norm=0.25)
        out_traj = Path(args.trajectory_out)
        out_traj.parent.mkdir(parents=True, exist_ok=True)
        out_traj.write_text(schlieren.render_html_trajectory_card(traj), encoding="utf-8")

        max_spec = merged["summary"]["max_spectral_norm"]
        print(
            f"Wrote {out_html.resolve()} and {out_traj.resolve()} "
            f"(max_spectral_norm={max_spec:.6f}, tortuosity={traj['tortuosity']:.4f})"
        )


if __name__ == "__main__":
    main()
