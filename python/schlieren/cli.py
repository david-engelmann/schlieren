"""Thin Python CLI wrapper around `schlieren._native`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from schlieren import diff_checkpoints, inspect_artifact, render_html_card


def main(argv: list[str] | None = None) -> int:
    """Run the `schlieren-py` CLI entrypoint."""
    parser = argparse.ArgumentParser(
        prog="schlieren-py",
        description="Python wrapper for schlieren safetensors diff and HTML5 Model Diff Card",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_diff = sub.add_parser("diff", help="Diff base and candidate/LoRA checkpoints")
    p_diff.add_argument("base")
    p_diff.add_argument("candidate")
    p_diff.add_argument("--json", dest="json_out")
    p_diff.add_argument("--html", dest="html_out")
    p_diff.add_argument("--top-k", type=int, default=3)
    p_diff.add_argument("--max-spectral-norm", type=float)

    p_insp = sub.add_parser("inspect", help="Inspect standalone LoRA or checkpoint")
    p_insp.add_argument("path")
    p_insp.add_argument("--json", dest="json_out")
    p_insp.add_argument("--html", dest="html_out")
    p_insp.add_argument("--top-k", type=int, default=3)
    p_insp.add_argument("--max-spectral-norm", type=float)

    args = parser.parse_args(argv)
    if args.cmd == "diff":
        rep = diff_checkpoints(
            args.base,
            args.candidate,
            top_k=args.top_k,
            max_spectral_norm=args.max_spectral_norm,
        )
    else:
        rep = inspect_artifact(
            args.path,
            top_k=args.top_k,
            max_spectral_norm=args.max_spectral_norm,
        )

    rep_text = json.dumps(rep, indent=2) + "\n"
    if args.json_out:
        Path(args.json_out).write_text(rep_text, encoding="utf-8")
    if args.html_out:
        Path(args.html_out).write_text(render_html_card(rep), encoding="utf-8")
    if not args.json_out:
        sys.stdout.write(rep_text)
    return 0 if rep["gate"]["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
