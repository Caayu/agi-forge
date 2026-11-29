"""Run the headless Blender inspection and assemble a contact sheet.

  uv run python tools/blender/run_inspection.py FILE.glb OUT_DIR [--blender PATH]

Blender is located via --blender, $BLENDER, PATH, or the default Windows install dir.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
VIEWS = ["front", "three_quarter", "side_left", "back"]


def find_blender(explicit: str | None) -> str:
    candidates = [explicit, os.environ.get("BLENDER"), shutil.which("blender")]
    candidates += sorted(glob.glob(r"C:\Program Files\Blender Foundation\Blender *\blender.exe"), reverse=True)
    for c in candidates:
        if c and Path(c).is_file():
            return c
    sys.exit("Blender not found: pass --blender or set BLENDER")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("glb")
    ap.add_argument("out_dir")
    ap.add_argument("--blender")
    args = ap.parse_args()
    out = Path(args.out_dir)
    blender = find_blender(args.blender)
    proc = subprocess.run(
        [blender, "-b", "--factory-startup", "-P", str(HERE / "inspect_glb.py"), "--", args.glb, str(out)],
        capture_output=True, text=True, errors="replace",
    )
    if proc.returncode != 0 or not (out / "blender_inspection.json").exists():
        sys.stderr.write(proc.stdout[-4000:] + proc.stderr[-4000:])
        return 1
    report = json.loads((out / "blender_inspection.json").read_text(encoding="utf-8"))

    from PIL import Image, ImageDraw

    tiles = [Image.open(out / f"blender_{v}.png").convert("RGB") for v in VIEWS]
    w, h = tiles[0].size
    sheet = Image.new("RGB", (w * len(tiles), h + 40), "white")
    draw = ImageDraw.Draw(sheet)
    for i, (v, tile) in enumerate(zip(VIEWS, tiles)):
        sheet.paste(tile, (i * w, 40))
        draw.text((i * w + 10, 12), v.replace("_", " "), fill="black")
    draw.text((w * len(tiles) - 520, 12),
              f"Blender {report['blender_version']} glTF import - {report['vertex_count']} verts, "
              f"{report['triangle_count']} tris, {report['height_z_m']} m", fill="black")
    sheet.save(out / "blender_contact_sheet.png")
    print(json.dumps({k: report[k] for k in ("blender_version", "vertex_count", "triangle_count", "height_z_m", "orientation")}, indent=2))
    print(out / "blender_contact_sheet.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
