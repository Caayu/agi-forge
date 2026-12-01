"""Contrasting characters of the B2 Morphology Engine (v0.2B B2): specs, GLBs, Blender sheets, metrics.

  uv run python tools/morphology/characters.py [OUT_DIR]

Two authored sets (artistic choices, NOT a population prior; B4 adds seeded sampling):
- faces: several faces on ONE body per sex, so the face is the only difference (facial diversity);
- people: contrasting bodies (sex, age, build) each with its own face and body morphology.
Every request uses only validated controls and directions; the adapter refuses anything else and the
generation fails (no GLB) if the morphology integrity check or the correctives fail. Writes
specs/characters/v0.2B/morphology/<set>/<id>.json, OUT_DIR/<set>/<id>/ (GLB + record) and
OUT_DIR/characters.json with the geometric diversity metrics (head shape distance after similarity
Procrustes). The Blender collection sheets (same framing and light for everyone) are made with
tools/blender/run_inspection.py --collection.
"""

from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "probes"))
import morph_probe_lib as L  # noqa: E402

from agi_forge.character_lab.backends.anny_backend import AnnyBackend  # noqa: E402
from agi_forge.character_lab.backends.anny_morphology import AnnyMorphologyAdapter  # noqa: E402
from agi_forge.character_lab.generate import generate_batch  # noqa: E402
from agi_forge.character_lab.morphology import CATALOG, MORPHOLOGY_SCHEMA, MORPHOLOGY_VERSION  # noqa: E402
from agi_forge.character_lab.spec import parse_spec  # noqa: E402

REPO = L.REPO
SPEC_ROOT = REPO / "specs/characters/v0.2B/morphology"
BACKEND = {"name": "anny", "version": "0.6.2", "rig": "anny", "topology": "anny"}


def spec(cid, seed, body, controls=None, asym=None):
    return {
        "schema": "agi-forge.character-lab.character-spec", "schema_version": "0.3.0", "character_id": cid,
        "seed": str(seed), "backend": BACKEND, "body": body,
        "body_variation": {"method": "uniform_jitter.v1", "amplitude": 0.0}, "export": {"texcoords": True},
        "correctives": {"profile": "agi-forge.correctives.v1"},
        "morphology": {"schema": MORPHOLOGY_SCHEMA, "version": MORPHOLOGY_VERSION, "catalog": CATALOG,
                       "scale_normalization": "anatomical_dimension.v1", "controls": controls or {},
                       "asymmetry": asym or {}, "compensation_sets": []},
        "pose": "rest",
    }


def body(age, sex, muscle=0.5, weight=0.5, height=0.5, proportions=0.5):
    return {"age_years": float(age), "sex_morph": float(sex), "muscle": float(muscle), "weight": float(weight),
            "height": float(height), "proportions": float(proportions)}


# Face presets: only validated controls/directions (see artifacts/v0.2B/morphology/binding_validation.json).
FACES = {
    "long-angular": ({"forehead.height": 1.0, "chin.height": 1.0, "chin.projection": 1.0, "brow.ridge_projection": 1.0,
                      "nose.length": 1.0, "nose.dorsum_convexity": 1.0, "craniofacial.occiput_depth": 0.5,
                      "eyes.canthal_tilt": -1.0, "lips.upper_volume": -1.0, "ears.vertical_position": -0.5}, {}),
    "short-round": ({"forehead.height": -1.0, "chin.height": -1.0, "chin.width": 1.0, "cheeks.malar_volume": 1.0,
                     "nose.tip_rotation": 1.0, "nose.base_width": 1.0, "brow.ridge_projection": -1.0, "eyes.size": 1.0,
                     "lips.cupids_bow": 1.0, "ears.lobe_size": 1.0}, {}),
    "sharp-upturned": ({"nose.tip_rotation": 1.0, "nose.projection": 1.0, "nose.tip_width": -1.0, "chin.width": -1.0,
                        "chin.projection": 1.0, "forehead.projection": 1.0, "eyes.canthal_tilt": 1.0, "brow.angle": 1.0,
                        "ears.protrusion": 1.0, "lips.philtrum_depth": 1.0}, {}),
    "heavy-brow": ({"brow.ridge_projection": 1.0, "forehead.projection": -1.0, "nose.base_width": 1.0, "nose.alar_flare": 1.0,
                    "chin.width": 1.0, "eyes.upper_lid_fold": -1.0, "ears.size": 1.0, "craniofacial.occiput_depth": 1.0,
                    "lips.lower_volume": -0.5}, {}),
    "narrow-delicate": ({"chin.width": -1.0, "nose.base_width": -1.0, "nose.tip_width": -1.0, "eyes.aperture": 1.0,
                         "eyes.size": 1.0, "brow.angle": -1.0, "eyes.epicanthal_fold": 1.0, "lips.upper_volume": -1.0,
                         "lips.lower_volume": -1.0, "ears.vertical_position": 1.0}, {}),
    "asymmetric": ({"forehead.height": 0.5, "nose.dorsum_convexity": 1.0, "chin.projection": 0.5, "ears.protrusion": 0.5},
                   {"asymmetry.nose_deviation": 0.25, "asymmetry.brow_height": 0.25, "ears.protrusion": 0.25,
                    "eyes.size": 0.25}),
}
_F = {k: v[0] for k, v in FACES.items()}
PEOPLE = {
    "cl-p01-m24-tall-athletic": (body(24, 0.0, 0.85, 0.35, 0.7, 0.6), {**_F["sharp-upturned"], "frame.shoulder_breadth": 1.0,
                                 "muscle.shoulder_arm": 1.0, "muscle.chest": 0.8, "muscle.leg": 0.6, "frame.thigh_length": 0.3,
                                 "frame.neck_length": 0.2}, {}),
    "cl-p02-f29-curvy-short": (body(29, 1.0, 0.45, 0.7, 0.2, 0.4), {**_F["short-round"], "frame.pelvis_width": 1.0,
                               "adiposity.upper_limb": 0.5, "adiposity.lower_leg": 0.5, "frame.shank_length": -0.2,
                               "frame.shoulder_breadth": -0.5}, {}),
    "cl-p03-m58-heavy": (body(58, 0.0, 0.5, 0.9, 0.45, 0.4), {**_F["heavy-brow"], "adiposity.submental": 1.0,
                         "muscle.chest": -0.5, "frame.torso_length": 0.3}, {}),
    "cl-p04-f67-slight": (body(67, 1.0, 0.25, 0.2, 0.3, 0.5), {**_F["narrow-delicate"], "frame.neck_length": 0.6,
                          "muscle.shoulder_arm": -1.0, "adiposity.submental": -0.5}, {}),
    "cl-p05-x40-lean": (body(40, 0.5, 0.5, 0.25, 0.65, 0.5), {**_F["long-angular"], "frame.torso_length": -0.5,
                        "frame.thigh_length": 0.8}, {}),
    "cl-p06-m81-short": (body(81, 0.0, 0.3, 0.45, 0.15, 0.3), {**FACES["asymmetric"][0], "frame.neck_length": -0.5,
                         "lips.upper_volume": -0.5}, dict(FACES["asymmetric"][1])),
    "cl-p07-f19-tall": (body(19, 1.0, 0.4, 0.35, 0.85, 0.6), {"eyes.size": 1.0, "eyes.canthal_tilt": 1.0, "nose.tip_rotation": 1.0,
                        "nose.length": -0.0, "chin.width": -1.0, "forehead.height": 0.5, "cheeks.malar_volume": 0.5,
                        "ears.lobe_size": -1.0, "frame.shoulder_breadth": -0.3}, {}),
    "cl-p08-m33-stocky": (body(33, 0.0, 0.75, 0.65, 0.3, 0.35), {**_F["short-round"], "frame.shoulder_breadth": 1.0,
                          "frame.neck_length": -1.0, "muscle.back": 1.0, "muscle.leg": 1.0}, {}),
}


def build_sets():
    sets = {"faces": {}, "people": {}}
    for sex_name, sex in (("m", 0.0), ("f", 1.0)):
        b = body(35, sex, 0.5, 0.45, 0.5)
        sets["faces"][f"cl-d-{sex_name}35-neutral"] = spec(f"cl-d-{sex_name}35-neutral", 5200, b)
        for i, (name, (c, a)) in enumerate(sorted(FACES.items()), start=1):
            cid = f"cl-d-{sex_name}35-{name}"
            sets["faces"][cid] = spec(cid, 5200 + i, b, c, a)
    for cid, (b, c, a) in PEOPLE.items():
        sets["people"][cid] = spec(cid, 5300 + len(sets["people"]), b, c, a)
    return sets


def head_vertices():
    pm = L.ProbeModel()
    return pm.vertex_set("head")[pm.body_mask[pm.vertex_set("head")]]


def main(out_dir: str | None = None) -> int:
    out = Path(out_dir) if out_dir else REPO / "artifacts/v0.2B/morphology/characters"
    sets = build_sets()
    report = {"sets": {}}
    for set_name, specs in sets.items():
        sdir = SPEC_ROOT / set_name
        sdir.mkdir(parents=True, exist_ok=True)
        parsed = []
        for cid, d in specs.items():
            (sdir / f"{cid}.json").write_text(json.dumps(d, indent=2) + "\n", encoding="utf-8", newline="\n")
            parsed.append(parse_spec(d))
        batch = generate_batch(parsed, out / set_name)
        report["sets"][set_name] = {"characters": {e["character_id"]: {k: e[k] for k in ("ok", "error", "geometry_sha256", "glb_sha256")}
                                                   for e in batch["characters"]}, "failures": batch["failures"]}
    # geometric facial diversity on the same body (one value per sex), and across the people set
    head = head_vertices()
    for set_name, groups in (("faces", ("m35", "f35")), ("people", (None,))):
        for g in groups:
            ids = [c for c in sets[set_name] if g is None or f"-{g}-" in c]
            pos = {}
            for cid in ids:
                if cid in report["sets"][set_name]["failures"]:
                    continue
                sp = parse_spec(sets[set_name][cid])  # the same production path, positions of the final mesh
                plan = AnnyMorphologyAdapter().plan(sp.morphology, sp.corrective_profile)
                res = AnnyBackend().generate(sp.backend, sp.body, "rest", corrective_profile=sp.corrective_profile,
                                             morphology=plan.backend_parameters or None)
                pos[cid] = res.mesh.positions.astype(np.float64)
            pairs = {f"{a}|{b}": round(L.procrustes(pos[a][head], pos[b][head])[0] * 1000, 3) for a, b in combinations(sorted(pos), 2)}
            vals = list(pairs.values())
            report["sets"][set_name].setdefault("head_shape_distance_mm", {})[g or "all"] = {
                "pairs": pairs, "mean": round(float(np.mean(vals)), 3) if vals else None,
                "min": round(float(np.min(vals)), 3) if vals else None,
                "note": "geometric metric (similarity Procrustes over head skin vertices); NOT a measure of perceived diversity"}
    (out / "characters.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: {"failures": v["failures"], "head_shape": v.get("head_shape_distance_mm")} for k, v in report["sets"].items()},
                     indent=1)[:4000])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else None))
