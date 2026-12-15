"""Python CLI (`schlieren-py` / `python -m schlieren`) covering CPU diff, Hub inspect, and GPU."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from schlieren import (
    analyze_trajectory,
    diff_checkpoints,
    inspect_artifact,
    inspect_hf_header,
    load_anchor_probes,
    merge_mechanistic_audit,
    render_html_card,
    render_html_trajectory_card,
    render_terminal_summary,
    sign_attestation,
    verify_lora_merge,
)


def _run_gpu_audit_cli(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from schlieren.backends import (
        ContrastiveLogitSpec,
        EapIgSpec,
        FisherRaoIgsSpec,
        TorchGpuAuditBackend,
    )

    diff_rep = diff_checkpoints(
        args.base,
        args.candidate,
        top_k=args.top_k,
        max_spectral_norm=args.max_spectral_norm,
    )
    probes = load_anchor_probes(args.probes)
    tok = AutoTokenizer.from_pretrained(args.base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    base_m = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=dtype, device_map="auto")
    cand_m = AutoModelForCausalLM.from_pretrained(
        args.candidate, torch_dtype=dtype, device_map="auto"
    )

    clean_texts = [p["clean"] for p in probes]
    corr_texts = [p.get("corrupted", p["clean"]) for p in probes]
    enc_clean = tok(clean_texts, return_tensors="pt", padding=True, truncation=True)
    enc_corr = tok(corr_texts, return_tensors="pt", padding=True, truncation=True)
    clean_batches = [
        {
            "input_ids": enc_clean["input_ids"],
            "attention_mask": enc_clean["attention_mask"],
            "labels": enc_clean["input_ids"],
        }
    ]
    corr_batches = [
        {
            "input_ids": enc_corr["input_ids"],
            "attention_mask": enc_corr["attention_mask"],
            "labels": enc_clean["input_ids"],
        }
    ]

    backend = TorchGpuAuditBackend(
        base_model=base_m,
        cand_model=cand_m,
        anchor_batches=clean_batches,
        corrupted_batches=corr_batches,
    )
    mech = backend.run_all(
        igs_spec=FisherRaoIgsSpec(
            num_samples=len(clean_texts),
            curvature_mode=args.curvature_mode,
        ),
        eap_spec=EapIgSpec(ig_steps=5, min_circuit_performance_ratio=args.min_cpr),
        contrastive_spec=ContrastiveLogitSpec(),
    )
    return merge_mechanistic_audit(diff_rep, mech)


def main(argv: list[str] | None = None) -> int:
    """Run the `schlieren-py` CLI entrypoint."""
    parser = argparse.ArgumentParser(
        prog="schlieren-py",
        description="Python workbench for schlieren safetensors diff, Hub inspect, and GPU audits",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_diff = sub.add_parser("diff", help="Diff base and candidate/LoRA checkpoints")
    p_diff.add_argument("base")
    p_diff.add_argument("candidate")
    p_diff.add_argument("--json", dest="json_out")
    p_diff.add_argument("--html", dest="html_out")
    p_diff.add_argument("--top-k", type=int, default=3)
    p_diff.add_argument("--max-spectral-norm", type=float)
    p_diff.add_argument("--summary", action="store_true")

    p_insp = sub.add_parser("inspect", help="Inspect standalone LoRA, TinyLoRA, or checkpoint")
    p_insp.add_argument("path")
    p_insp.add_argument("--json", dest="json_out")
    p_insp.add_argument("--html", dest="html_out")
    p_insp.add_argument("--top-k", type=int, default=3)
    p_insp.add_argument("--max-spectral-norm", type=float)
    p_insp.add_argument("--summary", action="store_true")

    p_traj = sub.add_parser("trajectory", help="Analyze multi-step checkpoint trajectories")
    p_traj.add_argument("checkpoints", nargs="+")
    p_traj.add_argument("--json", dest="json_out")
    p_traj.add_argument("--html", dest="html_out")
    p_traj.add_argument("--top-k", type=int, default=3)
    p_traj.add_argument("--max-spectral-norm", type=float)

    p_vm = sub.add_parser("verify-merge", help="Verify W_merged == W_base + scale * B @ A")
    p_vm.add_argument("--base", required=True)
    p_vm.add_argument("--adapter", required=True)
    p_vm.add_argument("--merged", required=True)
    p_vm.add_argument("--tolerance", type=float, default=1e-3)
    p_vm.add_argument("--json", dest="json_out")

    p_merge = sub.add_parser("merge-audit", help="Attach GPU mechanistic audit JSON to a diff")
    p_merge.add_argument("--report", required=True)
    p_merge.add_argument("--mechanistic", required=True)
    p_merge.add_argument("--out")
    p_merge.add_argument("--html", dest="html_out")

    p_hub = sub.add_parser("hub-inspect", help="Inspect remote HF Hub safetensors header via Range")
    p_hub.add_argument("repo_id")
    p_hub.add_argument("--filename", default="model.safetensors")
    p_hub.add_argument("--revision", default="main")
    p_hub.add_argument("--json", dest="json_out")

    p_gpu = sub.add_parser(
        "gpu-audit", help="Run turnkey Rust diff + PyTorch GPU mechanistic audit"
    )
    p_gpu.add_argument("base")
    p_gpu.add_argument("candidate")
    p_gpu.add_argument("--probes")
    p_gpu.add_argument("--json", dest="json_out")
    p_gpu.add_argument("--html", dest="html_out")
    p_gpu.add_argument("--attest-key")
    p_gpu.add_argument("--attest-out")
    p_gpu.add_argument("--top-k", type=int, default=3)
    p_gpu.add_argument("--max-spectral-norm", type=float)
    p_gpu.add_argument("--curvature-mode", choices=["kfac", "diagonal"], default="kfac")
    p_gpu.add_argument("--min-cpr", type=float, default=0.98)

    args = parser.parse_args(argv)
    if args.cmd == "hub-inspect":
        hub_rep = inspect_hf_header(args.repo_id, filename=args.filename, revision=args.revision)
        txt = json.dumps(hub_rep, indent=2) + "\n"
        if args.json_out:
            Path(args.json_out).write_text(txt, encoding="utf-8")
        else:
            sys.stdout.write(txt)
        return 0

    if args.cmd == "trajectory":
        traj = analyze_trajectory(
            args.checkpoints,
            top_k=args.top_k,
            max_spectral_norm=args.max_spectral_norm,
        )
        txt = json.dumps(traj, indent=2) + "\n"
        if args.json_out:
            Path(args.json_out).write_text(txt, encoding="utf-8")
        if args.html_out:
            Path(args.html_out).write_text(render_html_trajectory_card(traj), encoding="utf-8")
        if not args.json_out:
            sys.stdout.write(txt)
        return 0 if traj["passed"] else 2

    if args.cmd == "verify-merge":
        vm = verify_lora_merge(
            args.base,
            args.adapter,
            args.merged,
            tolerance=args.tolerance,
        )
        txt = json.dumps(vm, indent=2) + "\n"
        if args.json_out:
            Path(args.json_out).write_text(txt, encoding="utf-8")
        else:
            sys.stdout.write(txt)
        return 0 if vm["passed"] else 2

    att: dict[str, Any] | None = None
    if args.cmd == "diff":
        rep = diff_checkpoints(
            args.base,
            args.candidate,
            top_k=args.top_k,
            max_spectral_norm=args.max_spectral_norm,
        )
        json_out = args.json_out
    elif args.cmd == "inspect":
        rep = inspect_artifact(
            args.path,
            top_k=args.top_k,
            max_spectral_norm=args.max_spectral_norm,
        )
        json_out = args.json_out
    elif args.cmd == "merge-audit":
        rep_data = Path(args.report).read_text(encoding="utf-8")
        mech_data = Path(args.mechanistic).read_text(encoding="utf-8")
        rep = merge_mechanistic_audit(rep_data, mech_data)
        json_out = args.out or args.report
    else:
        rep = _run_gpu_audit_cli(args)
        json_out = args.json_out
        if args.attest_key:
            sk_hex = Path(args.attest_key).read_text(encoding="utf-8").strip()
            att = sign_attestation(json.dumps(rep), sk_hex)
            if args.attest_out:
                Path(args.attest_out).write_text(json.dumps(att, indent=2) + "\n", encoding="utf-8")

    rep_text = json.dumps(rep, indent=2) + "\n"
    if json_out:
        Path(json_out).write_text(rep_text, encoding="utf-8")
    if args.html_out:
        Path(args.html_out).write_text(render_html_card(rep, attestation=att), encoding="utf-8")
    if getattr(args, "summary", False):
        sys.stdout.write(render_terminal_summary(rep))
    elif not json_out:
        sys.stdout.write(rep_text)
    return 0 if rep["gate"]["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
