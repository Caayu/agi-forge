"""Comparison grids from the Blender renders of the B2 characters (v0.2B B2).

  uv run python tools/morphology/comparison_sheets.py BLENDER_DIR

BLENDER_DIR holds the output of tools/blender/run_inspection.py --collection for the sets `faces` and
`people` (same orthographic framing, the same Workbench studio light and colour for every character).
Writes JPEG grids that put the SAME view of every character side by side:
- faces_front.jpg, faces_three_quarter.jpg, faces_side.jpg: rows = male/female body, columns = face preset;
- people_bodies.jpg (front, side) and people_faces.jpg (front, three-quarter): one column per person.
Then keeps only the JPEG sheets and the inspection JSON per character (the individual PNG views are removed
to keep the repository small, as for the earlier artifacts).
"""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

PRESETS = ("neutral", "long-angular", "short-round", "sharp-upturned", "heavy-brow", "narrow-delicate", "asymmetric")


def label(img, text):
    d = ImageDraw.Draw(img)
    try:
        f = ImageFont.truetype("arial.ttf", 22)
    except OSError:
        f = ImageFont.load_default()
    d.rectangle([0, 0, img.width, 30], fill=(255, 255, 255))
    d.text((6, 3), text, fill=(0, 0, 0), font=f)
    return img


def grid(rows, scale=0.6):
    """rows: list of lists of (path, caption)."""
    tiles = [[label(Image.open(p).convert("RGB"), c) for p, c in r] for r in rows]
    w, h = tiles[0][0].size
    w2, h2 = int(w * scale), int(h * scale)
    out = Image.new("RGB", (w2 * max(len(r) for r in tiles), h2 * len(tiles)), (255, 255, 255))
    for i, r in enumerate(tiles):
        for j, t in enumerate(r):
            out.paste(t.resize((w2, h2), Image.LANCZOS), (j * w2, i * h2))
    return out


def main(root: str) -> int:
    root = Path(root)
    faces, people = root / "faces", root / "people"
    for view, name in (("face_front", "faces_front"), ("face_three_quarter", "faces_three_quarter"),
                       ("face_side_left", "faces_side")):
        rows = [[(faces / f"cl-d-{sx}35-{p}" / f"blender_{view}.png", f"{sx}35 {p}") for p in PRESETS] for sx in ("m", "f")]
        grid(rows).save(root / f"{name}.jpg", quality=90)
    ids = sorted(d.name for d in people.iterdir() if d.is_dir())
    grid([[(people / i / "blender_front.png", i) for i in ids], [(people / i / "blender_side_left.png", "side") for i in ids]],
         scale=0.45).save(root / "people_bodies.jpg", quality=90)
    grid([[(people / i / "blender_face_front.png", i) for i in ids],
          [(people / i / "blender_face_three_quarter.png", "three-quarter") for i in ids]], scale=0.5).save(root / "people_faces.jpg", quality=90)
    for d in (faces, people):
        for sheet in d.glob("*/blender_contact_sheet.png"):
            Image.open(sheet).convert("RGB").save(sheet.with_suffix(".jpg"), quality=85)
        for png in d.rglob("*.png"):
            png.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
