"""Blender contact sheets for A2B fits, with the requested / achieved measurement table.

  uv run python tools/blender/run_fit_inspection.py FIT_ROOT OUT_DIR [--blender PATH]

FIT_ROOT holds one directory per character as written by `agi-forge character fit`
(<id>/<id>.fit.json, and <id>/<id>.glb when the fit met its export criteria). For each
fit this writes OUT_DIR/<id>/fit_contact_sheet.jpg:

- top: Blender Workbench renders of the exported GLB (same fixed 2.1 m body window,
  light and colour as the v0.1B collection sheets), or a notice when no GLB was written;
- bottom: status (numeric, anatomy, export, artistic review kept apart), fitted
  controls, convergence, and one table row per requested measurement with requested,
  achieved, error, relative error, tolerance and whether it is within tolerance.

Also writes OUT_DIR/fit_collection_sheet.png (one row per exported character).
Every number on a sheet is read from the fit report; nothing is recomputed here.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from run_inspection import COLLECTION_ORTHO_M, _font, collection_sheet, find_blender, inspect

BODY = ["front", "three_quarter", "side_left", "back"]
FACE = ["face_front", "face_three_quarter"]
TW, TH = 300, 450
WIDTH = TW * (len(BODY) + len(FACE))
ROW = 21
COLS = [("measurement", 12, "l"), ("requested", 560, "r"), ("achieved", 720, "r"), ("error", 880, "r"),
        ("rel. error", 1030, "r"), ("tolerance", 1180, "r"), ("error / tol", 1340, "r"), ("unit", 1380, "l"),
        ("within tol.", 1480, "l")]
RED, GREEN, GREY = (176, 32, 32), (24, 110, 48), (110, 110, 110)


def _num(v, digits=4) -> str:
    return "-" if v is None else f"{v:.{digits}f}"


def _text_lines(report: dict) -> list[tuple[str, tuple]]:
    st, conv, par, an = report["status"], report["convergence"], report["parameters"], report["anatomy"]
    fixed = par["fixed"]
    lines = [
        (f"numeric: {st['numeric']}   |   anatomy (advisory): {st['anatomy']}   |   export: {st['export']}   |   "
         f"artistic review: {st['artistic_review']}", GREEN if st["numeric"] == "within_tolerance" else RED),
        (f"fixed: age_years {fixed['age_years']:g}, sex_morph {fixed['sex_morph']:g}"
         + "".join(f", {k} {v:g} (locked)" for k, v in par["locked"].items())
         + "   |   fitted: " + ", ".join(f"{k} {v:.6f}" for k, v in par["fitted"].items()), (0, 0, 0)),
        (f"solver: {st['termination']}, {conv['evaluations']} evaluations (limit {conv['max_evaluations']}), "
         f"{len(conv['starts'])} local solve(s), start {conv['chosen_start']}, solve {report['timings_s']['solve_total']:.2f} s, "
         f"{report['timings_s']['evaluation_mean_after_first'] * 1000:.1f} ms per evaluation", (0, 0, 0)),
    ]
    ident = conv["local_identifiability"]
    if ident is not None:
        lines.append((f"local identifiability: {ident['weakly_determined_directions']} weakly determined direction(s) of the "
                      f"free controls; uniqueness not claimed", GREY))
    for f in an["findings"]:
        colour = RED if f["classification"] in ("harmful_geometric_defect", "unclassified") else GREY
        lines.append((f"anatomy finding: {f['area']} - {f['triangle_pairs']} triangle pairs - {f['classification']} "
                      f"({f['backlog']})", colour))
    for c in an["geometry_qc_failed"]:
        lines.append((f"geometry QC failed: {c['name']} = {c['value']} (expected {c['expected']})", RED))
    for hint in report["diagnostics"]:
        lines.append((f"note: {hint}", GREY))
    return lines


def fit_sheet(report: dict, renders: Path | None, blender: dict | None, path: Path) -> Path:
    from PIL import Image, ImageDraw

    f, fs, fb = _font(17), _font(15), _font(20)
    lines = _text_lines(report)
    rows = report["measurements"]
    top = 44 + TH
    height = top + 16 + ROW * (len(lines) + 1) + 14 + ROW * (len(rows) + 1) + 40
    sheet = Image.new("RGB", (WIDTH, height), "white")
    draw = ImageDraw.Draw(sheet)
    title = f"{report['character_id']} - A2B fit ({report['solver']['version']}, {report['solver']['measurement_operator']})"
    if blender is not None:
        title += f" - Blender {blender['blender_version']} glTF import, {blender['vertex_count']} verts, {blender['height_z_m']} m"
    draw.text((12, 10), title, fill="black", font=fb)
    if renders is not None:
        for i, v in enumerate(BODY):
            sheet.paste(Image.open(renders / f"blender_{v}.png").convert("RGB").resize((TW, TH)), (i * TW, 44))
            draw.text((i * TW + 8, 48), v.replace("_", " "), fill="black", font=fs)
        for k, v in enumerate(FACE):
            tile = Image.open(renders / f"blender_{v}.png").convert("RGB")
            x = (len(BODY) + k) * TW
            sheet.paste(Image.new("RGB", (TW, TH), tile.getpixel((2, 2))), (x, 44))
            sheet.paste(tile.resize((TW, TW)), (x, 44 + (TH - TW) // 2))
            draw.text((x + 8, 48), v.replace("_", " "), fill="black", font=fs)
    else:
        draw.rectangle([0, 44, WIDTH, 44 + TH], fill=(238, 238, 238))
        draw.text((40, 44 + TH // 2 - 30), "No GLB was written for this fit, so there is nothing to render.", fill=RED, font=fb)
        draw.text((40, 44 + TH // 2 + 4), f"Reason: {report['export']['reason']}", fill="black", font=f)
    y = top + 16
    for text, colour in lines:
        draw.text((12, y), text[:230], fill=colour, font=fs)
        y += ROW
    y += 14
    for name, x, align in COLS:
        draw.text((x - draw.textlength(name, font=f) if align == "r" else x, y), name, fill="black", font=f)
    draw.line([(8, y + ROW - 2), (WIDTH - 8, y + ROW - 2)], fill=(120, 120, 120))
    for r in rows:
        y += ROW
        ok = r["within_tolerance"]
        cells = [r["name"], _num(r["requested"]), _num(r["achieved"]) if r["achieved"] is not None else "unavailable",
                 "-" if r["error"] is None else f"{r['error']:+.4f}",
                 "-" if r["relative_error"] is None else f"{r['relative_error'] * 100:.3f} %", _num(r["tolerance"]),
                 "-" if r["error_in_tolerances"] is None else f"{r['error_in_tolerances']:+.3f}", r["unit"],
                 "yes" if ok else "NO"]
        for (_, x, align), cell in zip(COLS, cells):
            colour = (GREEN if ok else RED) if cell in ("yes", "NO") else "black"
            draw.text((x - draw.textlength(cell, font=fs) if align == "r" else x, y), cell, fill=colour, font=fs)
    summary = report["summary"]
    draw.text((12, y + ROW + 8), f"{summary['within_tolerance']} of {summary['targets']} requested measurements within tolerance. "
              "Values are B2A measurements of the model geometry in rest A-pose, not calibrated anthropometry of a person.",
              fill=GREY, font=fs)
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, quality=90)
    return path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("fit_root", help="directory with one <id>/<id>.fit.json per character")
    ap.add_argument("out_dir")
    ap.add_argument("--blender")
    args = ap.parse_args()
    out = Path(args.out_dir)
    blender = find_blender(args.blender)
    collection = []
    for fit_path in sorted(Path(args.fit_root).glob("*/*.fit.json")):
        report = json.loads(fit_path.read_text(encoding="utf-8"))
        cid = report["character_id"]
        if report["export"]["glb_written"]:
            info = inspect(blender, fit_path.parent / report["export"]["glb"]["file"], out / cid, COLLECTION_ORTHO_M, False)
            sheet = fit_sheet(report, out / cid, info, out / cid / "fit_contact_sheet.jpg")
            s = report["summary"]
            collection.append((cid, info, {
                "numeric": report["status"]["numeric"],
                "targets within tol.": f"{s['within_tolerance']} / {s['targets']}",
                "max |error| / tol": f"{s['max_abs_error_in_tolerances']:.4f}",
                "evaluations": f"{report['convergence']['evaluations']} ({len(report['convergence']['starts'])} solve(s))",
                "anatomy (advisory)": report["status"]["anatomy"],
                "artistic review": report["status"]["artistic_review"],
            }))
        else:
            sheet = fit_sheet(report, None, None, out / cid / "fit_contact_sheet.jpg")
        print(f"{cid}: {report['status']['numeric']}, {sheet}", flush=True)
    if collection:
        sheet = collection_sheet(out, collection)
        target = out / "fit_collection_sheet.png"
        sheet.replace(target)
        print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
