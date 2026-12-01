"""Control atlas for the targeted anatomical validation (v0.2B B2): every validated identity control at its
validated extremes, rendered in Blender with identical framing and light.

  uv run python tools/morphology/control_atlas.py OUT_DIR

For each validated facial control, the reference body (30 y, sex 0.5, other controls 0.5) is generated at
-1, 0 and +1 (only the validated directions) through the production path (no correctives, so only the
control differs). GLBs are rendered with tools/blender/run_inspection.py --collection, then assembled in one
sheet per region (rows = controls; columns = - / 0 / + in front and side views). The GLBs and individual
PNGs are temporary (reproducible from this tool); only the region sheets and atlas.json are kept.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from agi_forge.character_lab.backends.anny_morphology import binding_data  # noqa: E402
from agi_forge.character_lab.generate import generate_batch  # noqa: E402
from agi_forge.character_lab.morphology import CATALOG, CONTROLS, MORPHOLOGY_SCHEMA, MORPHOLOGY_VERSION  # noqa: E402
from agi_forge.character_lab.spec import parse_spec  # noqa: E402

BODY = {"age_years": 30.0, "sex_morph": 0.5, "muscle": 0.5, "weight": 0.5, "height": 0.5, "proportions": 0.5}


def spec(cid, controls, asym):
    return parse_spec({
        "schema": "agi-forge.character-lab.character-spec", "schema_version": "0.3.0", "character_id": cid, "seed": "1",
        "backend": {"name": "anny", "version": "0.6.2", "rig": "anny", "topology": "anny"}, "body": BODY,
        "body_variation": {"method": "uniform_jitter.v1", "amplitude": 0.0}, "export": {"texcoords": True},
        "correctives": {"profile": "none"},
        "morphology": {"schema": MORPHOLOGY_SCHEMA, "version": MORPHOLOGY_VERSION, "catalog": CATALOG,
                       "scale_normalization": "anatomical_dimension.v1", "controls": controls, "asymmetry": asym,
                       "compensation_sets": []}, "pose": "rest"})


def tile(path, text, size):
    im = Image.open(path).convert("RGB").resize(size, Image.LANCZOS)
    d = ImageDraw.Draw(im)
    try:
        f = ImageFont.truetype("arial.ttf", 16)
    except OSError:
        f = ImageFont.load_default()
    d.rectangle([0, 0, size[0], 22], fill=(255, 255, 255))
    d.text((4, 2), text, fill=(0, 0, 0), font=f)
    return im


def main(out_dir: str) -> int:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    data = binding_data()["controls"]
    work = Path(tempfile.mkdtemp(prefix="agi-forge-atlas-"))
    specs, rows = [spec("atlas-neutral", {}, {})], {}
    for cid, c in CONTROLS.items():
        b = data[cid]
        if c.layer != "identity" or b["status"] != "validated":
            continue
        for sign, v in (("negative", -1.0), ("positive", 1.0)):
            if b["extreme"][sign] == 0:
                continue
            aid = f"atlas-{cid.replace('.', '-').replace('_', '-')}-{'m' if v < 0 else 'p'}"
            asym = {cid: v * (c.asymmetry_limit if c.kind == "antisymmetric" else 1.0)} if c.kind == "antisymmetric" else {}
            ctrl = {} if c.kind == "antisymmetric" else {cid: v}
            specs.append(spec(aid, ctrl, asym))
            rows.setdefault(c.region, {}).setdefault(cid, {})[sign] = aid
    batch = generate_batch(specs, work / "glb")
    failures = batch["failures"]
    subprocess.run([sys.executable, str(REPO / "tools/blender/run_inspection.py"), "--collection", str(work / "glb"),
                    str(work / "blender")], check=True, capture_output=True)
    w, h = 220, 220
    for region, ctrls in sorted(rows.items()):
        sheet = Image.new("RGB", (w * 6, h * len(ctrls)), "white")
        for i, (cid, sides) in enumerate(sorted(ctrls.items())):
            cols = [(sides.get("negative"), f"{cid} -"), ("atlas-neutral", "neutral"), (sides.get("positive"), f"{cid} +")]
            for j, (aid, label) in enumerate(cols):
                for k, view in enumerate(("face_front", "face_side_left")):
                    x = (j * 2 + k) * w
                    if aid and aid not in failures:
                        sheet.paste(tile(work / "blender" / aid / f"blender_{view}.png", label if k == 0 else "", (w, h)), (x, i * h))
        sheet.save(out / f"atlas_{region}.jpg", quality=88)
    report = {"body": BODY, "note": "each control alone at its validated extreme (after the plausibility cap and the "
                                    "region combinations), production path, no correctives; Blender Workbench, identical "
                                    "framing and light", "rows": rows, "failures": failures,
              "extremes": {cid: data[cid]["extreme"] for r in rows.values() for cid in r}}
    (out / "atlas.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    shutil.rmtree(work, ignore_errors=True)
    print(json.dumps({"regions": sorted(rows), "renders": len(specs), "failures": failures}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
