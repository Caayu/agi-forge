"""Run the headless Blender inspection and assemble contact sheets.

  uv run python tools/blender/run_inspection.py FILE.glb OUT_DIR [--blender PATH] [--ortho-scale M] [--texture]
  uv run python tools/blender/run_inspection.py --collection BATCH_DIR OUT_DIR [--blender PATH] [--texture]

Single file: OUT_DIR/blender_contact_sheet.png (row 1: body views, row 2: face close-ups).
Collection: inspects every <id>/<id>.glb (or <id>.uv-checker.glb with --texture) under
BATCH_DIR with the SAME framing (fixed 2.1 m window, or --ortho-scale M) and writes
OUT_DIR/<id>/... plus OUT_DIR/collection_contact_sheet.png (one row per character).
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
BODY = ["front", "three_quarter", "side_left", "back"]
FACE = ["face_front", "face_three_quarter", "face_side_left", "face_three_quarter_right"]
COLLECTION_ORTHO_M = 2.1


def find_blender(explicit: str | None) -> str:
    candidates = [explicit, os.environ.get("BLENDER"), shutil.which("blender")]
    candidates += sorted(glob.glob(r"C:\Program Files\Blender Foundation\Blender *\blender.exe"), reverse=True)
    for c in candidates:
        if c and Path(c).is_file():
            return c
    sys.exit("Blender not found: pass --blender or set BLENDER")


def inspect(blender: str, glb: Path, out: Path, ortho: float | None, texture: bool) -> dict:
    cmd = [blender, "-b", "--factory-startup", "-P", str(HERE / "inspect_glb.py"), "--", str(glb), str(out)]
    if ortho:
        cmd += ["--ortho-scale", str(ortho)]
    if texture:
        cmd.append("--texture")
    proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    if proc.returncode != 0 or not (out / "blender_inspection.json").exists():
        sys.stderr.write(proc.stdout[-4000:] + proc.stderr[-4000:])
        raise SystemExit(f"Blender inspection failed for {glb}")
    return json.loads((out / "blender_inspection.json").read_text(encoding="utf-8"))


def _font(size: int):
    from PIL import ImageFont

    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def single_sheet(out: Path, report: dict, title: str) -> Path:
    from PIL import Image, ImageDraw

    body = [Image.open(out / f"blender_{v}.png").convert("RGB") for v in BODY]
    face = [Image.open(out / f"blender_{v}.png").convert("RGB") for v in FACE]
    w, h = body[0].size
    fw, fh = face[0].size
    head = 50
    sheet = Image.new("RGB", (w * 4, head + h + 30 + fh), "white")
    draw = ImageDraw.Draw(sheet)
    f = _font(18)
    draw.text((10, 12), title, fill="black", font=f)
    for i, (v, tile) in enumerate(zip(BODY, body)):
        sheet.paste(tile, (i * w, head))
        draw.text((i * w + 10, head + 6), v.replace("_", " "), fill="black", font=f)
    y = head + h + 30
    for i, (v, tile) in enumerate(zip(FACE, face)):
        sheet.paste(tile, (i * w + (w - fw) // 2, y))
        draw.text((i * w + 10, y - 24), v.replace("_", " "), fill="black", font=f)
    path = out / "blender_contact_sheet.png"
    sheet.save(path)
    return path


def collection_sheet(out: Path, rows: list[tuple[str, dict, dict]], window: float = COLLECTION_ORTHO_M) -> Path:
    from PIL import Image, ImageDraw

    cols = ["front", "side_left", "back", "face_front", "face_three_quarter", "face_side_left"]
    tiles = [[Image.open(out / cid / f"blender_{c}.png").convert("RGB") for c in cols] for cid, _, _ in rows]
    tw, th = 300, 450  # body tiles downscaled 2x; face tiles 300 x 300 centred on the render background
    label_w, head = 330, 64
    sheet = Image.new("RGB", (label_w + tw * len(cols), head + th * len(rows)), "white")
    draw = ImageDraw.Draw(sheet)
    f, fs = _font(18), _font(15)
    draw.text((10, 10), f"Blender Workbench, identical light/colour; body window {window} m tall, floor 5 cm above "
                        f"the bottom edge; face window 0.34 m", fill="black", font=fs)
    for j, c in enumerate(cols):
        draw.text((label_w + j * tw + 8, head - 24), c.replace("_", " "), fill="black", font=fs)
    for i, ((cid, rep, info), row) in enumerate(zip(rows, tiles)):
        y = head + i * th
        draw.line([(0, y), (sheet.width, y)], fill=(200, 200, 200))
        lines = [cid] + [f"{k}: {v}" for k, v in info.items()]
        for k, line in enumerate(lines):
            draw.text((10, y + 12 + 22 * k), line, fill="black", font=f if k == 0 else fs)
        for j, tile in enumerate(row):
            if cols[j].startswith("face"):
                bg = Image.new("RGB", (tw, th), tile.getpixel((2, 2)))
                bg.paste(tile.resize((300, 300)), (0, (th - 300) // 2))
                sheet.paste(bg, (label_w + j * tw, y))
            else:
                sheet.paste(tile.resize((tw, th)), (label_w + j * tw, y))
    path = out / "collection_contact_sheet.png"
    sheet.save(path)
    return path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("target", help="GLB file, or BATCH_DIR with --collection")
    ap.add_argument("out_dir")
    ap.add_argument("--blender")
    ap.add_argument("--ortho-scale", type=float)
    ap.add_argument("--texture", action="store_true")
    ap.add_argument("--collection", action="store_true")
    args = ap.parse_args()
    out = Path(args.out_dir)
    blender = find_blender(args.blender)
    if not args.collection:
        report = inspect(blender, Path(args.target), out, args.ortho_scale, args.texture)
        sheet = single_sheet(out, report, f"{Path(args.target).name} - Blender {report['blender_version']} glTF import - "
                                          f"{report['vertex_count']} verts, {report['triangle_count']} tris, {report['height_z_m']} m")
        print(json.dumps({k: report[k] for k in ("blender_version", "vertex_count", "unique_vertex_positions", "triangle_count",
                                                 "uv_layers", "height_z_m", "orientation")}, indent=2))
        print(sheet)
        return 0
    rows = []
    for rec_path in sorted(Path(args.target).glob("*/*.record.json")):
        rec = json.loads(rec_path.read_text(encoding="utf-8"))
        cid = rec["character_id"]
        glb = rec_path.parent / (rec["uv_checker_glb"]["file"] if args.texture else rec["glb"]["file"])
        report = inspect(blender, glb, out / cid, args.ortho_scale or COLLECTION_ORTHO_M, args.texture)
        single_sheet(out / cid, report, f"{cid} - Blender {report['blender_version']} - {report['height_z_m']} m")
        body = rec["spec"]["body"]
        m = rec.get("anthropometry", {}).get("measurements", {})
        info = {
            "age / sex_morph": f"{body['age_years']:g} y / {body['sex_morph']:g}",
            "muscle / weight": f"{body['muscle']:g} / {body['weight']:g}",
            "height / proportions": f"{body['height']:g} / {body['proportions']:g}",
            "stature (model)": f"{m['stature']['value']:.3f} m" if "stature" in m else "-",
            "waist tape (model)": f"{m['waist_circumference_tape']['value']:.3f} m"
            if m.get("waist_circumference_tape", {}).get("value") is not None else "-",
            "volume (model)": f"{m['body_volume']['value'] * 1000:.1f} L" if "body_volume" in m else "-",
        }
        rows.append((cid, report, info))
        print(f"{cid}: {report['vertex_count']} verts, {report['height_z_m']} m, uv {report['uv_layers']}", flush=True)
    print(collection_sheet(out, rows, args.ortho_scale or COLLECTION_ORTHO_M))
    return 0


if __name__ == "__main__":
    sys.exit(main())
