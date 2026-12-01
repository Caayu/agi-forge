"""Side-by-side and per-pixel comparison of two sets of renders with the same view names.

    uv run python tools/pipeline/render_compare.py <approved_dir> <new_dir> <out_dir> [--views a,b,...]

For every view present in both directories: a JPEG with approved | new | difference (|a - b| x 10, so a
1-level difference in 8 bits is visible), and a JSON with, per view, the share of pixels that differ, the largest
channel difference (0-255) and the mean absolute difference.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("approved", type=Path)
    ap.add_argument("new", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--views", default="")
    ap.add_argument("--height", type=int, default=720)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    names = sorted(p.stem for p in a.new.glob("*.png") if (a.approved / p.name).exists())
    if a.views:
        names = [n for n in a.views.split(",") if n in names]
    report = {}
    for n in names:
        A = np.asarray(Image.open(a.approved / f"{n}.png").convert("RGB"), dtype=np.int16)
        B = np.asarray(Image.open(a.new / f"{n}.png").convert("RGB"), dtype=np.int16)
        if A.shape != B.shape:
            report[n] = {"error": f"size {A.shape} vs {B.shape}"}
            continue
        D = np.abs(A - B)
        report[n] = {"size": [int(A.shape[1]), int(A.shape[0])],
                     "pixels_differing_percent": round(float((D.max(2) > 0).mean() * 100), 4),
                     "max_channel_difference": int(D.max()), "mean_abs_difference": round(float(D.mean()), 5)}
        diff = np.clip(D * 10, 0, 255).astype(np.uint8)
        tiles = [Image.fromarray(A.astype(np.uint8)), Image.fromarray(B.astype(np.uint8)), Image.fromarray(diff)]
        w = round(A.shape[1] * a.height / A.shape[0])
        tiles = [t.resize((w, a.height), Image.LANCZOS) for t in tiles]
        sheet = Image.new("RGB", (w * 3, a.height))
        for i, t in enumerate(tiles):
            sheet.paste(t, (i * w, 0))
        sheet.save(a.out / f"{n}.jpg", quality=88)
        print(n, report[n])
    (a.out / "render_compare.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
