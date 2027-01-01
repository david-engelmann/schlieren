"""Inspect real GPU-trained Durer LoRA checkpoint geometry using Python stdlib only."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List


def _segment_stats(layers: List[Dict[str, Any]], lo: int, hi: int) -> Dict[str, float]:
    seg = [row for row in layers if lo <= int(row["layer"]) <= hi]
    if not seg:
        raise ValueError(f"No layers found in range L{lo}-L{hi}")
    return {
        "count": float(len(seg)),
        "mean_sr": mean(float(row["mean_sr"]) for row in seg),
        "mean_spec": mean(float(row["mean_spec"]) for row in seg),
        "mean_frob": mean(float(row["frob"]) for row in seg),
    }


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    data_path = repo_root / "docs" / "real_diffs" / "durer_lora_geometry.json"
    if not data_path.is_file():
        print(f"ERROR: missing data file: {data_path}", file=sys.stderr)
        return 1

    payload = json.loads(data_path.read_text(encoding="utf-8"))
    entries = payload["entries"]
    curves = payload["layer_curves"]

    print("schlieren real-checkpoint geometry inspector")
    print("=" * 84)
    print(f"Schema : {payload['schema']}")
    print(f"Source : {payload['source']}")
    print(f"Count  : {payload['count']} checkpoints across {len(entries) // 2} runs")
    print()

    header = (
        f"{'Run Slug':<28} {'Checkpoint':<15} {'Mods':>5} "
        f"{'Global Frob':>12} {'Mean SR':>9} {'Max Spec':>10}"
    )
    print(header)
    print("-" * len(header))
    for entry in entries:
        print(
            f"{entry['run_slug']:<28} "
            f"{entry['checkpoint']:<15} "
            f"{int(entry['layer_count']):>5d} "
            f"{float(entry['global_frobenius_norm']):>12.6f} "
            f"{float(entry['mean_stable_rank']):>9.4f} "
            f"{float(entry['max_spectral_norm']):>10.6f}"
        )

    print()
    print("Layer-Curve Extremes (best_in_budget checkpoints)")
    print("-" * 84)
    c_header = (
        f"{'Model Label':<28} {'L':>3} {'Mods':>5} "
        f"{'Min SR (L)':>13} {'Max SR (L)':>13} {'Max Spec (L)':>14}"
    )
    print(c_header)
    print("-" * len(c_header))
    for lc in curves.values():
        layers = lc["layers"]
        min_sr = min(layers, key=lambda r: float(r["mean_sr"]))
        max_sr = max(layers, key=lambda r: float(r["mean_sr"]))
        max_sp = max(layers, key=lambda r: float(r["mean_spec"]))
        min_sr_s = f"{float(min_sr['mean_sr']):.3f} (L{int(min_sr['layer'])})"
        max_sr_s = f"{float(max_sr['mean_sr']):.3f} (L{int(max_sr['layer'])})"
        max_sp_s = f"{float(max_sp['mean_spec']):.5f} (L{int(max_sp['layer'])})"
        print(
            f"{lc['label']:<28} "
            f"{len(layers):>3d} "
            f"{int(lc['modules']):>5d} "
            f"{min_sr_s:>13} "
            f"{max_sr_s:>13} "
            f"{max_sp_s:>14}"
        )

    e4b = curves["gemma-4-e4b-it-klguard"]
    e4b_layers = e4b["layers"]
    seg_early = _segment_stats(e4b_layers, 0, 11)
    seg_mid = _segment_stats(e4b_layers, 12, 17)
    seg_shelf = _segment_stats(e4b_layers, 18, 22)
    seg_late = _segment_stats(e4b_layers, 23, 41)
    peak_l = max(e4b_layers, key=lambda r: float(r["mean_sr"]))
    l11 = e4b_layers[11]
    l12 = e4b_layers[12]
    l22 = e4b_layers[22]
    l23 = e4b_layers[23]

    sr_jump_12 = float(l12["mean_sr"]) - float(l11["mean_sr"])
    frob_jump_23 = float(l23["frob"]) - float(l22["frob"])

    print()
    print("PHASE SHIFT FLAG: Gemma-4-E4B-it (42L, 204 modules)")
    print("-" * 84)
    print(
        f"  L0-11  (n={int(seg_early['count']):2d}): "
        f"mean_sr={seg_early['mean_sr']:.4f}  "
        f"mean_spec={seg_early['mean_spec']:.5f}  "
        f"mean_frob={seg_early['mean_frob']:.5f}"
    )
    print(
        f"  L12-17 (n={int(seg_mid['count']):2d}): "
        f"mean_sr={seg_mid['mean_sr']:.4f}  "
        f"mean_spec={seg_mid['mean_spec']:.5f}  "
        f"mean_frob={seg_mid['mean_frob']:.5f}"
    )
    print(
        f"  L18-22 (n={int(seg_shelf['count']):2d}): "
        f"mean_sr={seg_shelf['mean_sr']:.4f}  "
        f"mean_spec={seg_shelf['mean_spec']:.5f}  "
        f"mean_frob={seg_shelf['mean_frob']:.5f}"
    )
    print(
        f"  L23-41 (n={int(seg_late['count']):2d}): "
        f"mean_sr={seg_late['mean_sr']:.4f}  "
        f"mean_spec={seg_late['mean_spec']:.5f}  "
        f"mean_frob={seg_late['mean_frob']:.5f}"
    )
    print()
    print(
        f"  [FLAG L12] mean_sr jumps {float(l11['mean_sr']):.3f} -> "
        f"{float(l12['mean_sr']):.3f} (+{sr_jump_12:.3f}) "
        f"while frob stays flat ({float(l11['frob']):.5f} -> {float(l12['frob']):.5f})"
    )
    print(
        f"  [FLAG L23] frob jumps {float(l22['frob']):.5f} -> "
        f"{float(l23['frob']):.5f} (+{frob_jump_23:.5f}) "
        f"entering upper plateau (mean_sr={seg_late['mean_sr']:.4f})"
    )
    print(
        f"  [PEAK]     mean_sr={float(peak_l['mean_sr']):.3f} at L{int(peak_l['layer'])}"
    )
    print(
        f"  [SUMMARY]  module-weighted mean_stable_rank={float(e4b['mean_stable_rank']):.4f} "
        f"vs. unweighted layer mean={mean(float(r['mean_sr']) for r in e4b_layers):.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
