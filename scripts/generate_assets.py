#!/usr/bin/env python3
"""Generate flagship 2x Retina visual assets for schlieren README and GitHub Pages.

Draws dark/light architecture and TV-vs-Pinsker diagrams, captures browser-framed
money shots directly from the live HTML5 demo cards in docs/, and composites the
hero banner with crisp vector typography via headless Google Chrome.

    python3 scripts/generate_assets.py                   # redraw every asset
    python3 scripts/generate_assets.py --only banner     # redraw hero banner
    python3 scripts/generate_assets.py --only diagrams   # redraw dark/light PNGs
    python3 scripts/generate_assets.py --only shots      # redraw dashboard shots
    python3 scripts/generate_assets.py --only social     # redraw 1280x640 OG card
"""

# ruff: noqa: E501

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from html import escape
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = REPO_ROOT / "docs"
ASSETS_DIR = DOCS_DIR / "assets"
DEFAULT_CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

SANS = "-apple-system, BlinkMacSystemFont, 'Segoe UI', 'Helvetica Neue', Arial, sans-serif"
MONO = "ui-monospace, 'SF Mono', SFMono-Regular, Menlo, Consolas, monospace"


@dataclass(frozen=True)
class Theme:
    name: str
    surface: str
    panel: str
    border: str
    ink: str
    ink2: str
    grid: str
    axis: str
    cyan: str
    blue: str
    amber: str
    emerald: str
    violet: str
    rose: str


LIGHT = Theme(
    name="light",
    surface="#ffffff",
    panel="#f6f8fa",
    border="#d0d7de",
    ink="#1f2328",
    ink2="#59636e",
    grid="#eaeef2",
    axis="#afb8c1",
    cyan="#0891b2",
    blue="#2563eb",
    amber="#d97706",
    emerald="#059669",
    violet="#7c3aed",
    rose="#e11d48",
)

DARK = Theme(
    name="dark",
    surface="#0d1117",
    panel="#161b22",
    border="#30363d",
    ink="#e6edf3",
    ink2="#9198a1",
    grid="#21262d",
    axis="#3d444d",
    cyan="#22d3ee",
    blue="#38bdf8",
    amber="#f59e0b",
    emerald="#10b981",
    violet="#a78bfa",
    rose="#f43f5e",
)


# Real measured points from Durer Dec 18-19 compounding campaign (Qwen/Qwen3-0.6B, 512 anchors).
TV_PINSKER_ROWS = [
    ("drift_x32 (seed 0)", 0.070, 0.0227),
    ("drift_x32 (seed 1)", 0.082, 0.0285),
    ("drift_x64 (seed 1)", 0.137, 0.0349),
    ("drift_hot (seed 1)", 0.253, 0.0525),
]


def _render_html_to_png(html: str, out_png: Path, width: int, height: int, chrome: str) -> None:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        page = Path(tmp) / "render.html"
        prof = Path(tmp) / "chrome_profile"
        page.write_text(html, encoding="utf-8")
        out_png.unlink(missing_ok=True)
        subprocess.run(
            [
                chrome,
                "--headless=new",
                "--disable-gpu",
                "--no-first-run",
                "--disable-extensions",
                "--disable-background-networking",
                f"--user-data-dir={prof}",
                "--hide-scrollbars",
                "--allow-file-access-from-files",
                "--force-device-scale-factor=2",
                f"--window-size={width},{height}",
                f"--screenshot={out_png}",
                page.as_uri(),
            ],
            check=True,
            capture_output=True,
            timeout=120,
        )
    if not out_png.exists():
        raise FileNotFoundError(out_png)


def _fallback_optical_svg() -> str:
    """Procedural Schlieren knife-edge interferometer SVG fallback."""
    rings = []
    for r, op, dash in (
        (182, "0.28", ""),
        (164, "0.18", "3 6"),
        (140, "0.34", ""),
        (114, "0.22", "2 5"),
        (86, "0.42", ""),
        (56, "0.30", ""),
    ):
        da = f' stroke-dasharray="{dash}"' if dash else ""
        rings.append(
            f'<circle cx="290" cy="280" r="{r}" fill="none" stroke="#94a3b8" '
            f'stroke-width="1" opacity="{op}"{da}/>'
        )
    ticks = []
    for deg in range(0, 360, 10):
        import math

        rad = math.radians(deg)
        r0 = 172 if deg % 30 == 0 else 177
        r1 = 188 if deg % 30 == 0 else 184
        x0 = 290 + r0 * math.cos(rad)
        y0 = 280 + r0 * math.sin(rad)
        x1 = 290 + r1 * math.cos(rad)
        y1 = 280 + r1 * math.sin(rad)
        op = "0.55" if deg % 30 == 0 else "0.25"
        ticks.append(
            f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" '
            f'stroke="#94a3b8" stroke-width="1" opacity="{op}"/>'
        )
    caustics = []
    for i, (off, col, op) in enumerate(
        (
            (-42, "#22d3ee", "0.55"),
            (-22, "#22d3ee", "0.85"),
            (-6, "#67e8f9", "0.95"),
            (10, "#f59e0b", "0.75"),
            (28, "#f59e0b", "0.42"),
        )
    ):
        y_mid = 280 + off * 1.45
        caustics.append(
            f'<path d="M 88 {280 + off * 0.25:.1f} C 200 {y_mid:.1f}, 380 {280 - off * 1.2:.1f}, '
            f'492 {280 + off * 0.35:.1f}" fill="none" stroke="{col}" '
            f'stroke-width="{1.6 if i == 2 else 1.1}" opacity="{op}"/>'
        )
    return (
        '<svg viewBox="0 0 1600 560" width="1600" height="560" xmlns="http://www.w3.org/2000/svg">'
        "<defs>"
        '<radialGradient id="glow" cx="18%" cy="50%" r="34%">'
        '<stop offset="0%" stop-color="#0e7490" stop-opacity="0.28"/>'
        '<stop offset="55%" stop-color="#0f172a" stop-opacity="0.14"/>'
        '<stop offset="100%" stop-color="#0d1117" stop-opacity="0"/>'
        "</radialGradient>"
        "</defs>"
        '<rect width="1600" height="560" fill="#0d1117"/>'
        '<rect width="1600" height="560" fill="url(#glow)"/>'
        '<line x1="290" y1="68" x2="290" y2="492" stroke="#22d3ee" stroke-width="1" opacity="0.22"/>'
        '<line x1="78" y1="280" x2="502" y2="280" stroke="#94a3b8" stroke-width="0.9" opacity="0.2"/>'
        + "".join(rings)
        + "".join(ticks)
        + "".join(caustics)
        + '<circle cx="290" cy="280" r="6" fill="#22d3ee" opacity="0.9"/>'
        + "</svg>"
    )


def build_banner(chrome: str) -> None:
    optical_path = ASSETS_DIR / "banner-optical.jpg"
    if optical_path.is_file():
        bg_layer = (
            f'<img src="{optical_path.as_uri()}" alt="" '
            'style="position:absolute;left:-8px;top:50%;transform:translateY(-50%);'
            'height:122%;width:auto;display:block;"/>'
            '<div style="position:absolute;inset:0;background:'
            "linear-gradient(90deg, rgba(11,15,20,0) 0%, rgba(11,15,20,0) 29%, "
            'rgba(11,15,20,0.92) 40%, #0b0f14 48%, #0b0f14 100%);"></div>'
        )
    else:
        bg_layer = (
            f'<div style="position:absolute;inset:0;transform:scale(0.5);'
            f'transform-origin:top left;">{_fallback_optical_svg()}</div>'
        )

    html = (
        "<!doctype html><html><head><meta charset='utf-8'><style>"
        f"html,body{{margin:0;padding:0;width:800px;height:280px;overflow:hidden;"
        f"background:#0b0f14;font-family:{SANS};}}"
        ".canvas{position:relative;width:800px;height:280px;overflow:hidden;"
        "background:radial-gradient(circle at 22% 50%, #101924 0%, #0b0f14 54%, #090d12 100%);}"
        ".text{position:absolute;left:308px;right:40px;top:0;bottom:0;"
        "display:flex;flex-direction:column;justify-content:center;}"
        ".kicker{font-size:9px;font-weight:700;letter-spacing:0.20em;text-transform:uppercase;"
        "color:#22d3ee;margin-bottom:8px;}"
        ".title{font-size:60px;font-weight:700;letter-spacing:-0.035em;line-height:0.96;"
        "color:#f0f6fc;margin:0;}"
        ".rule{width:48px;height:2px;background:linear-gradient(90deg,#22d3ee,#f59e0b);"
        "border-radius:2px;margin:13px 0 11px 0;}"
        ".sub{font-size:12.5px;font-weight:400;letter-spacing:0.002em;color:#94a3b8;margin:0;white-space:nowrap;}"
        ".chips{display:flex;flex-wrap:wrap;gap:6px;margin-top:15px;}"
        ".chip{font-family:" + MONO + ";font-size:8.5px;color:#cbd5e1;padding:3px 9px;"
        "border:1px solid #263241;border-radius:999px;background:rgba(15,23,36,0.9);}"
        "</style></head><body>"
        f'<div class="canvas">{bg_layer}'
        '<div class="text">'
        '<div class="kicker">White-Box Post-Train Optical Diagnostics</div>'
        '<h1 class="title">schlieren</h1>'
        '<div class="rule"></div>'
        '<p class="sub">Weight-Diff Geometry &middot; Circuit Audits &middot; Ed25519 Attestations</p>'
        '<div class="chips">'
        '<span class="chip">Zero-Copy Rust Core</span>'
        '<span class="chip">PyTorch K-FAC &amp; EAP-IG</span>'
        '<span class="chip">Zero-CDN HTML5</span>'
        '<span class="chip">Apache-2.0</span>'
        "</div>"
        "</div></div></body></html>"
    )
    tmp_png = ASSETS_DIR / "_banner_tmp.png"
    _render_html_to_png(html, tmp_png, 800, 280, chrome)
    # 800x280 at 2x = crisp 1600x560 PNG; convert to high-quality JPEG via macOS sips.
    out_jpg = ASSETS_DIR / "schlieren-banner.jpg"
    out_jpg.unlink(missing_ok=True)
    subprocess.run(
        [
            "sips",
            "-s",
            "format",
            "jpeg",
            "-s",
            "formatOptions",
            "92",
            str(tmp_png),
            "--out",
            str(out_jpg),
        ],
        check=True,
        capture_output=True,
    )
    tmp_png.unlink(missing_ok=True)
    print(f"wrote docs/assets/{out_jpg.name} (1600x560 JPEG)")


def build_architecture(th: Theme, chrome: str) -> None:
    def stage_box(
        y: int,
        color: str,
        title: str,
        subtitle: str,
        left_title: str,
        left_lines: list[str],
        right_title: str,
        right_lines: list[str],
    ) -> str:
        lt = "".join(
            f'<text x="58" y="{y + 78 + i * 16}" fill="{th.ink2}" font-size="11.5">{escape(line)}</text>'
            for i, line in enumerate(left_lines)
        )
        rt = "".join(
            f'<text x="378" y="{y + 78 + i * 16}" fill="{th.ink2}" font-size="11.5">{escape(line)}</text>'
            for i, line in enumerate(right_lines)
        )
        return (
            f'<rect x="28" y="{y}" width="664" height="114" rx="10" fill="{th.surface}" '
            f'stroke="{color}" stroke-width="1.8"/>'
            f'<text x="46" y="{y + 24}" fill="{th.ink}" font-size="14" font-weight="700">{escape(title)}</text>'
            f'<text x="46" y="{y + 40}" fill="{th.ink2}" font-size="10.5" font-family="{MONO}">{escape(subtitle)}</text>'
            f'<rect x="46" y="{y + 49}" width="308" height="54" rx="6" fill="{th.panel}" stroke="{th.border}" stroke-width="1"/>'
            f'<text x="58" y="{y + 64}" fill="{th.ink}" font-size="11.5" font-weight="600">{escape(left_title)}</text>{lt}'
            f'<rect x="366" y="{y + 49}" width="308" height="54" rx="6" fill="{th.panel}" stroke="{th.border}" stroke-width="1"/>'
            f'<text x="378" y="{y + 64}" fill="{th.ink}" font-size="11.5" font-weight="600">{escape(right_title)}</text>{rt}'
        )

    def arrow(y0: int, y1: int, label: str) -> str:
        ym = (y0 + y1) // 2 + 4
        return (
            f'<line x1="168" y1="{y0}" x2="168" y2="{y1 - 5}" stroke="{th.axis}" stroke-width="1.6"/>'
            f'<polygon points="163,{y1 - 7} 173,{y1 - 7} 168,{y1}" fill="{th.axis}"/>'
            f'<text x="184" y="{ym}" fill="{th.ink2}" font-size="10.5" font-family="{MONO}">{escape(label)}</text>'
        )

    invariants = [
        ("Pure Rust Core", "Zero C/BLAS in core & report"),
        ("Fail-Closed Numerics", "NaN/Inf rejected in all 6 dtypes"),
        ("Strict Ed25519", "verify_strict + mode 0600 keys"),
        ("Zero-CDN XSS Safe", "Escaped single-file HTML5/SVG"),
        ("Zero-Download Probe", "HF Hub Range header inspect"),
    ]
    inv_cards = []
    for idx, (head, desc) in enumerate(invariants):
        iy = 136 + idx * 88
        inv_cards.append(
            f'<rect x="728" y="{iy}" width="208" height="72" rx="7" fill="{th.surface}" '
            f'stroke="{th.border}" stroke-width="1"/>'
            f'<text x="742" y="{iy + 29}" fill="{th.ink}" font-size="12.5" font-weight="700">{escape(head)}</text>'
            f'<text x="742" y="{iy + 49}" fill="{th.ink2}" font-size="10.2">{escape(desc)}</text>'
        )

    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 980 656" width="980" height="656" '
        f'style="font-family:{SANS};background:{th.surface}">'
        f'<rect width="980" height="656" fill="{th.surface}"/>'
        f'<text x="28" y="38" fill="{th.ink}" font-size="22" font-weight="700">'
        "schlieren architecture: zero-copy geometry to signed receipts</text>"
        f'<text x="28" y="59" fill="{th.ink2}" font-size="13">'
        "CPU safetensors/GGUF geometry runs anywhere; optional PyTorch GPU hooks attach curvature and causal audits.</text>"
        + stage_box(
            82,
            th.violet,
            "1. Open-Weight Checkpoint & Adapter Inputs",
            "local disk  -  memmap2  -  zero-download HF Hub HTTP Range",
            "Base & Merged Checkpoints",
            ["safetensors (single & sharded index)", "GGUF v2/v3 (F32, F16, BF16, Q4_0, Q8_0)"],
            "Adapters & Remote Headers",
            ["PEFT LoRA, rsLoRA, DoRA, TinyLoRA", "Qwen3/3.8, Gemma 4 k_eq_v, Llama, MoE"],
        )
        + arrow(196, 224, "std::thread::scope parallel streaming decode")
        + stage_box(
            224,
            th.cyan,
            "2. Zero-Copy Parallel Rust Core (schlieren-core)",
            "CPU-only  -  exact factorized QR + Jacobi eigendecomposition",
            "Spectral, SVD & GMT-Hybrid Invariants",
            ["||dW||_F, ||dW||_2, stable rank, intruder", "GQA S_H, MoE router CV, DeltaNet Gram"],
            "Multi-Round & Trajectory Geometry",
            [
                "Trajectory path tortuosity & alignment",
                "Factorized LoRA interference & verify-merge",
            ],
        )
        + arrow(338, 366, "optional GPU hooks attach MechanisticAuditReport")
        + stage_box(
            366,
            th.amber,
            "3. PyTorch GPU Mechanistic Audits (schlieren.backends)",
            "CUDA / Colab Pro+  -  CPU-testable  -  built-in OOD probe pack",
            "Curvature & Representation Drift",
            [
                "K-FAC & diag Fisher-Rao IGS tr(G dW A dW^T)",
                "Linear CKA & subspace drift per layer",
            ],
            "Causal Circuits & Red-Teaming",
            [
                "5-step EAP-IG CPR >= 0.98 + JumpReLU CLT",
                "Delta-Crosscoder + MNEME, PVG, Logit Amp",
            ],
        )
        + arrow(480, 508, "canonical JSON + streaming BLAKE3 digest")
        + stage_box(
            508,
            th.emerald,
            "4. Verified Artifacts & CI Gates (schlieren-report, schlieren)",
            "single-file outputs  -  fail-closed exit codes  -  Python & Rust CLIs",
            "Interactive Zero-CDN HTML5 Cards",
            [
                "Model Diff, Trajectory & Interference Cards",
                "TV vs. Pinsker KL + round cosine heatmaps",
            ],
            "Ed25519 Attestations & Automation",
            [
                "schlieren-mecheval-v1 & durer-mech-eval-v1",
                "GitHub Action gate, Homebrew, PyPI, crates",
            ],
        )
        # Right sidebar
        + f'<rect x="712" y="82" width="240" height="540" rx="10" fill="{th.panel}" stroke="{th.border}" stroke-width="1.2"/>'
        + f'<text x="728" y="114" fill="{th.ink}" font-size="14" font-weight="700">Hard Invariants</text>'
        + "".join(inv_cards)
        + f'<text x="28" y="642" fill="{th.ink2}" font-size="10.5">'
        "Rust crates: schlieren-core, schlieren-report, schlieren (CLI), schlieren-py (PyO3 abi3). "
        "Apache-2.0 license.</text>" + "</svg>"
    )
    html = (
        "<!doctype html><html><head><meta charset='utf-8'><style>"
        "html,body{margin:0;padding:0;overflow:hidden}svg{display:block}"
        f"</style></head><body>{svg}</body></html>"
    )
    out = ASSETS_DIR / f"architecture-{th.name}.png"
    _render_html_to_png(html, out, 980, 656, chrome)
    print(f"wrote docs/assets/{out.name} (1960x1312)")


def build_tv_vs_pinsker(th: Theme, chrome: str) -> None:
    import math

    w, h = 920, 460
    pad_l, pad_r, pad_t, pad_b = 182, 82, 128, 86
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b
    max_x = 0.40

    def x_for(val: float) -> float:
        return pad_l + (val / max_x) * plot_w

    grid_lines = []
    for tick in (0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40):
        tx = x_for(tick)
        grid_lines.append(
            f'<line x1="{tx:.1f}" y1="{pad_t}" x2="{tx:.1f}" y2="{pad_t + plot_h}" '
            f'stroke="{th.grid}" stroke-width="1"/>'
            f'<text x="{tx:.1f}" y="{pad_t + plot_h + 22}" text-anchor="middle" '
            f'fill="{th.ink2}" font-size="11.5" font-family="{MONO}">{tick:.2f}</text>'
        )

    # Cap reference lines
    caps = []
    for cap_val, cap_lbl, col, dy in (
        (0.068, "per-round cap 0.068", th.rose, -8),
        (0.205, "cumulative cap 0.205", th.cyan, -8),
    ):
        cx = x_for(cap_val)
        caps.append(
            f'<line x1="{cx:.1f}" y1="{pad_t - 4}" x2="{cx:.1f}" y2="{pad_t + plot_h}" '
            f'stroke="{col}" stroke-width="1.5" stroke-dasharray="5 4"/>'
            f'<text x="{cx:.1f}" y="{pad_t + dy}" text-anchor="middle" fill="{col}" '
            f'font-size="10.5" font-weight="600">{escape(cap_lbl)}</text>'
        )

    rows_svg = []
    step_y = plot_h / len(TV_PINSKER_ROWS)
    for idx, (label, kl, tv) in enumerate(TV_PINSKER_ROWS):
        pinsker = math.sqrt(kl / 2.0)
        ratio = pinsker / tv
        cy = pad_t + (idx + 0.5) * step_y
        xtv = x_for(tv)
        xpk = x_for(pinsker)
        mid = (xtv + xpk) * 0.5
        rows_svg.append(
            f'<text x="{pad_l - 16}" y="{cy + 4:.1f}" text-anchor="end" fill="{th.ink}" '
            f'font-size="13" font-weight="600">{escape(label)}</text>'
            f'<text x="{pad_l - 16}" y="{cy + 19:.1f}" text-anchor="end" fill="{th.ink2}" '
            f'font-size="10.5" font-family="{MONO}">KL = {kl:.3f} nats</text>'
            f'<line x1="{xtv:.1f}" y1="{cy:.1f}" x2="{xpk:.1f}" y2="{cy:.1f}" '
            f'stroke="{th.axis}" stroke-width="7" stroke-linecap="round" opacity="0.45"/>'
            f'<rect x="{mid - 22:.1f}" y="{cy - 22:.1f}" width="44" height="17" rx="8.5" '
            f'fill="{th.panel}" stroke="{th.border}" stroke-width="1"/>'
            f'<text x="{mid:.1f}" y="{cy - 10:.1f}" text-anchor="middle" fill="{th.amber}" '
            f'font-size="10.5" font-weight="700">{ratio:.1f}x</text>'
            f'<circle cx="{xtv:.1f}" cy="{cy:.1f}" r="7" fill="{th.emerald}" stroke="{th.surface}" stroke-width="2"/>'
            f'<rect x="{xtv - 24:.1f}" y="{cy + 10:.1f}" width="48" height="15" rx="3" fill="{th.surface}"/>'
            f'<text x="{xtv:.1f}" y="{cy + 21:.1f}" text-anchor="middle" fill="{th.emerald}" '
            f'font-size="10.5" font-family="{MONO}" font-weight="600">{tv:.4f}</text>'
            f'<circle cx="{xpk:.1f}" cy="{cy:.1f}" r="7" fill="{th.amber}" stroke="{th.surface}" stroke-width="2"/>'
            f'<rect x="{xpk - 21:.1f}" y="{cy + 10:.1f}" width="42" height="15" rx="3" fill="{th.surface}"/>'
            f'<text x="{xpk:.1f}" y="{cy + 21:.1f}" text-anchor="middle" fill="{th.amber}" '
            f'font-size="10.5" font-family="{MONO}" font-weight="600">{pinsker:.3f}</text>'
        )

    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'style="font-family:{SANS};background:{th.surface}">'
        f'<rect width="{w}" height="{h}" fill="{th.surface}"/>'
        f'<text x="32" y="42" fill="{th.ink}" font-size="23" font-weight="700">'
        "Measured TV runs 7-8x below the Pinsker KL bound</text>"
        f'<text x="32" y="65" fill="{th.ink2}" font-size="13">'
        "Mean total-variation distance from base vs. Pinsker upper bound sqrt(KL / 2) on 512 fixed anchor prompts.</text>"
        # Legend row
        f'<circle cx="40" cy="96" r="5.5" fill="{th.emerald}"/>'
        f'<text x="52" y="100" fill="{th.ink}" font-size="12" font-weight="500">Measured mean TV</text>'
        f'<circle cx="192" cy="96" r="5.5" fill="{th.amber}"/>'
        f'<text x="204" y="100" fill="{th.ink}" font-size="12" font-weight="500">Pinsker bound sqrt(KL / 2)</text>'
        f'<line x1="398" y1="96" x2="430" y2="96" stroke="{th.axis}" stroke-width="6" stroke-linecap="round" opacity="0.5"/>'
        f'<text x="440" y="100" fill="{th.ink2}" font-size="12">Looseness ratio (Pinsker / TV)</text>'
        + "".join(grid_lines)
        + "".join(caps)
        + "".join(rows_svg)
        + f'<text x="32" y="{h - 28}" fill="{th.ink2}" font-size="11">'
        "Source: Durer Dec 18-19 compounding runs (Qwen/Qwen3-0.6B, text2sql_heldout). "
        "schlieren v0.5 renders this comparison</text>"
        + f'<text x="32" y="{h - 13}" fill="{th.ink2}" font-size="11">'
        "natively inside HTML5 Trajectory Cards via --drift-metrics alongside round-to-round LoRA cosine heatmaps.</text>"
        + "</svg>"
    )
    html = (
        "<!doctype html><html><head><meta charset='utf-8'><style>"
        "html,body{margin:0;padding:0;overflow:hidden}svg{display:block}"
        f"</style></head><body>{svg}</body></html>"
    )
    out = ASSETS_DIR / f"tv-vs-pinsker-{th.name}.png"
    _render_html_to_png(html, out, w, h, chrome)
    print(f"wrote docs/assets/{out.name} ({w * 2}x{h * 2})")


def _capture_framed_dashboard(
    html_file: Path,
    url_label: str,
    out_png: Path,
    win_w: int,
    win_h: int,
    iframe_h: int,
    scroll_y: int,
    chrome: str,
) -> None:
    """Wrap a live HTML5 card in a crisp dark macOS browser frame and capture at 2x Retina."""
    frame_html = (
        "<!doctype html><html><head><meta charset='utf-8'><style>"
        f"html,body{{margin:0;padding:0;width:{win_w}px;height:{win_h}px;overflow:hidden;"
        f"background:radial-gradient(circle at 20% 0%,#0c2340 0%,#050914 60%,#020617 100%);"
        f"font-family:{SANS};}}"
        ".stage{padding:24px;box-sizing:border-box;width:100%;height:100%;}"
        ".win{width:100%;height:100%;border-radius:14px;overflow:hidden;"
        "border:1px solid #1e293b;background:#020617;"
        "box-shadow:0 28px 80px rgba(0,0,0,0.68),0 0 0 1px rgba(56,189,248,0.08);}"
        ".bar{height:40px;background:#0f172a;border-bottom:1px solid #1e293b;"
        "display:flex;align-items:center;padding:0 16px;gap:8px;position:relative;}"
        ".dot{width:11px;height:11px;border-radius:50%;}"
        ".r{background:#f43f5e}.y{background:#f59e0b}.g{background:#10b981}"
        ".pill{position:absolute;left:50%;transform:translateX(-50%);"
        f"font-family:{MONO};font-size:12px;color:#94a3b8;background:#020617;"
        "border:1px solid #1e293b;border-radius:999px;padding:4px 18px;}"
        ".viewport{position:relative;width:100%;height:calc(100% - 40px);overflow:hidden;background:#020617;}"
        f"iframe{{border:0;width:100%;height:{iframe_h}px;"
        f"transform:translateY(-{scroll_y}px);display:block;}}"
        "</style></head><body>"
        '<div class="stage"><div class="win">'
        '<div class="bar"><span class="dot r"></span><span class="dot y"></span>'
        f'<span class="dot g"></span><div class="pill">{escape(url_label)}</div></div>'
        f'<div class="viewport"><iframe src="{html_file.as_uri()}" scrolling="no"></iframe></div>'
        "</div></div></body></html>"
    )
    _render_html_to_png(frame_html, out_png, win_w, win_h, chrome)
    print(f"wrote docs/assets/{out_png.name} ({win_w * 2}x{win_h * 2})")


def build_shots(chrome: str) -> None:
    _capture_framed_dashboard(
        DOCS_DIR / "demo_card.html",
        "david-engelmann.github.io/schlieren/demo_card.html",
        ASSETS_DIR / "money-shot-diff-card.png",
        win_w=1340,
        win_h=1070,
        iframe_h=1020,
        scroll_y=0,
        chrome=chrome,
    )
    _capture_framed_dashboard(
        DOCS_DIR / "trajectory_demo.html",
        "david-engelmann.github.io/schlieren/trajectory_demo.html",
        ASSETS_DIR / "money-shot-trajectory.png",
        win_w=1340,
        win_h=1186,
        iframe_h=1700,
        scroll_y=528,
        chrome=chrome,
    )
    _capture_framed_dashboard(
        DOCS_DIR / "interference_demo.html",
        "david-engelmann.github.io/schlieren/interference_demo.html",
        ASSETS_DIR / "money-shot-interference.png",
        win_w=1340,
        win_h=1186,
        iframe_h=1200,
        scroll_y=0,
        chrome=chrome,
    )


def build_social_preview(chrome: str) -> None:
    optical_path = ASSETS_DIR / "banner-optical.jpg"
    if optical_path.is_file():
        bg_layer = (
            f'<img src="{optical_path.as_uri()}" alt="" '
            'style="position:absolute;left:-24px;top:50%;transform:translateY(-50%);'
            'height:112%;width:auto;display:block;"/>'
            '<div style="position:absolute;inset:0;background:'
            "linear-gradient(90deg, rgba(11,15,20,0) 0%, rgba(11,15,20,0) 32%, "
            'rgba(11,15,20,0.94) 44%, #0b0f14 52%, #0b0f14 100%);"></div>'
        )
    else:
        bg_layer = (
            f'<div style="position:absolute;inset:0;transform:scale(0.8,1.15);'
            f'transform-origin:top left;">{_fallback_optical_svg()}</div>'
        )

    html = (
        "<!doctype html><html><head><meta charset='utf-8'><style>"
        f"html,body{{margin:0;padding:0;width:1280px;height:640px;overflow:hidden;"
        f"background:#0b0f14;font-family:{SANS};}}"
        ".canvas{position:relative;width:1280px;height:640px;overflow:hidden;"
        "background:radial-gradient(circle at 24% 50%, #101924 0%, #0b0f14 56%, #090d12 100%);}"
        ".frame{position:absolute;inset:24px;border:1px solid rgba(51,65,85,0.45);border-radius:18px;pointer-events:none;}"
        ".text{position:absolute;left:516px;right:64px;top:0;bottom:0;"
        "display:flex;flex-direction:column;justify-content:center;}"
        ".kicker{font-size:13px;font-weight:700;letter-spacing:0.20em;text-transform:uppercase;"
        "color:#22d3ee;margin-bottom:14px;}"
        ".title{font-size:92px;font-weight:700;letter-spacing:-0.035em;line-height:0.95;"
        "color:#f0f6fc;margin:0;}"
        ".rule{width:76px;height:3px;background:linear-gradient(90deg,#22d3ee,#f59e0b);"
        "border-radius:3px;margin:22px 0 20px 0;}"
        ".sub{font-size:23px;font-weight:400;line-height:1.42;color:#cbd5e1;margin:0;max-width:640px;}"
        ".chips{display:flex;flex-wrap:wrap;gap:10px;margin-top:28px;}"
        ".chip{font-family:" + MONO + ";font-size:13px;color:#e2e8f0;padding:7px 14px;"
        "border:1px solid #263241;border-radius:999px;background:rgba(15,23,36,0.92);}"
        ".foot{position:absolute;right:64px;bottom:48px;font-family:" + MONO + ";"
        "font-size:13px;color:#64748b;}"
        "</style></head><body>"
        f'<div class="canvas">{bg_layer}<div class="frame"></div>'
        '<div class="text">'
        '<div class="kicker">White-Box Post-Train Optical Diagnostics</div>'
        '<h1 class="title">schlieren</h1>'
        '<div class="rule"></div>'
        '<p class="sub">Make invisible post-training weight drift, intruder dimensions, TV-vs-Pinsker gaps, and LoRA interference visible.</p>'
        '<div class="chips">'
        '<span class="chip">Zero-Copy Rust</span>'
        '<span class="chip">PyTorch K-FAC &amp; EAP-IG</span>'
        '<span class="chip">Zero-CDN HTML5</span>'
        '<span class="chip">Ed25519 Attestations</span>'
        "</div>"
        "</div>"
        '<div class="foot">david-engelmann.github.io/schlieren</div>'
        "</div></body></html>"
    )
    tmp_png = ASSETS_DIR / "_social_tmp.png"
    out_png = ASSETS_DIR / "social-preview.png"
    _render_html_to_png(html, tmp_png, 1280, 640, chrome)
    out_png.unlink(missing_ok=True)
    subprocess.run(
        ["sips", "-z", "640", "1280", str(tmp_png), "--out", str(out_png)],
        check=True,
        capture_output=True,
    )
    tmp_png.unlink(missing_ok=True)
    print(f"wrote docs/assets/{out_png.name} (1280x640 PNG)")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--only",
        choices=("banner", "diagrams", "shots", "social"),
        help="build only one asset group",
    )
    args = ap.parse_args(argv)
    chrome = os.environ.get("CHROME", DEFAULT_CHROME)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    if args.only in (None, "banner"):
        build_banner(chrome)
    if args.only in (None, "diagrams"):
        for th in (LIGHT, DARK):
            build_architecture(th, chrome)
            build_tv_vs_pinsker(th, chrome)
    if args.only in (None, "shots"):
        build_shots(chrome)
    if args.only in (None, "social"):
        build_social_preview(chrome)
    return 0


if __name__ == "__main__":
    sys.exit(main())
