# Visual Assets

Every figure and screenshot in this directory is generated reproducibly by
[`scripts/generate_assets.py`](../../scripts/generate_assets.py) using headless
Google Chrome at 2x Retina resolution (`--force-device-scale-factor=2`).

```bash
python3 scripts/generate_assets.py                # redraw every figure and money shot
python3 scripts/generate_assets.py --only banner  # redraw one asset group
```

| Asset | Purpose | Source |
| :--- | :--- | :--- |
| `schlieren-banner.jpg` | Hero README banner (`1600x560`, dark optical interferometer + vector wordmark) | `docs/assets/banner-optical.jpg` (or procedural SVG fallback) + vector typography |
| `social-preview.png` | GitHub &amp; OpenGraph social preview card (`1280x640` PNG, Retina-downsampled) | `docs/assets/banner-optical.jpg` + vector typography |
| `money-shot-diff-card.png` | Browser-framed 2x capture of the live Model Diff Card | `docs/demo_card.html` |
| `money-shot-trajectory.png` | Browser-framed 2x capture of the Trajectory Card (TV vs. Pinsker KL + cosine heatmap) | `docs/trajectory_demo.html` |
| `money-shot-interference.png` | Browser-framed 2x capture of the LoRA Chain Interference Card | `docs/interference_demo.html` |
| `architecture-{dark,light}.png` | Four-stage pipeline & hard-invariants architecture diagram (GitHub dark/light `<picture>`) | `scripts/generate_assets.py` |
| `tv-vs-pinsker-{dark,light}.png` | Measured mean TV vs. Pinsker KL upper bound (`sqrt(KL / 2)`) across Durer Dec 18-19 runs | `scripts/generate_assets.py` |
