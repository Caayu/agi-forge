"""Targeted investigation of eyes.canthal_tilt, eyes.depth, jaw.mandible_width, adiposity.abdominal (v0.2B B2).

  uv run python tools/morphology/priority_controls.py OUT_DIR

For each control, every candidate MPFB2 target (both signs, coefficient +-1) is applied to the reference
body (30 y, sex 0.5, other controls 0.5) and to a male and a female body, and measured with an explicit
anatomical metric on fixed landmarks. Writes OUT_DIR/priority_controls.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import morph_geometry as MG  # noqa: E402
import morph_probe_lib as L  # noqa: E402

BODIES = {"reference": MG.REFERENCE, "male30": dict(age=30.0, sex=0.0), "female30": dict(age=30.0, sex=1.0)}


def r(x, k=3):
    return round(float(x), k)


def main(out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    G = MG.Geometry()
    rep = {}
    rest = {k: G.pm.rest(L.body(**v), production=True) for k, v in BODIES.items()}

    def sweep(labels, metric):
        res = {}
        for lbl in labels:
            row = {}
            for bname, p0 in rest.items():
                m0 = metric(p0)
                row[bname] = {f"{c:+.0f}": {k: r(v - m0[k]) for k, v in metric(p0 + G.label_delta(lbl, c)).items()}
                              for c in (1.0, -1.0)}
                row[bname]["base"] = {k: r(v) for k, v in m0.items()}
            res[lbl] = row
        return res

    # ---------------------------------------------------------------- canthal tilt (left eye)
    ci, co = G.canthus["L"]["inner"], G.canthus["L"]["outer"]

    def canthus(p):
        return {"tilt_deg": np.degrees(np.arctan2(p[co, 1] - p[ci, 1], p[co, 0] - p[ci, 0])),
                "inner_y_mm": p[ci, 1] * 1000, "outer_y_mm": p[co, 1] * 1000,
                "fissure_length_mm": np.linalg.norm(p[co] - p[ci]) * 1000}
    rep["eyes.canthal_tilt"] = {
        "metric": "angle of the line inner -> outer canthus (fixed rim landmarks, left eye) above horizontal; + = outer higher",
        "candidates": sweep(["l-eye-corner1-up", "l-eye-corner2-up", "l-eye-eyefold-angle-up"], canthus)}

    # ---------------------------------------------------------------- eye depth (left eye)
    eb = G.eyeball["L"]
    from scipy.spatial import cKDTree

    ev = G.side(G.region["eyes"], "L")
    d, _ = cKDTree(G.ref[eb]).query(G.ref[ev])
    orbit_rim = ev[(d > 0.008) & (d < 0.016)]  # skin ring 8-16 mm from the eyeball: brow ridge, infraorbital, lateral rim

    def depth(p):
        return {"eyeball_z_mm": p[eb, 2].mean() * 1000, "rim_z_mm": p[orbit_rim, 2].mean() * 1000,
                "lid_z_mm": p[G.rim["L"], 2].mean() * 1000,
                "deep_set_mm": (p[orbit_rim, 2].mean() - p[eb, 2].mean()) * 1000}
    rep["eyes.depth"] = {
        "metric": "deep_set = mean Z of the orbital skin ring (8-16 mm from the eyeball) - mean Z of the eyeball; + = deeper set",
        "candidates": sweep(["l-eye-push1-out", "l-eye-push2-out", "l-eye-bag-out", "l-eye-trans-out"], depth)}

    # ---------------------------------------------------------------- mandible width
    p = G.ref
    hb = G.head[G.body[G.head]]
    cz = p[G.commissure["L"], 2]
    band = hb[(p[hb, 1] > p[G.menton, 1] + 0.005) & (p[hb, 1] < G.stomion_y)]
    gon = band[p[band, 2] < cz - 0.03]  # posterior lower face: mandibular angle area
    chin = band[(p[band, 2] > cz - 0.012) & (p[band, 1] < G.stomion_y - 0.012)]

    def jaw(p):
        return {"bigonial_width_proxy_mm": 2 * np.abs(p[gon, 0]).max() * 1000,
                "chin_width_mm": (p[chin, 0].max() - p[chin, 0].min()) * 1000,
                "chin_projection_mm": p[chin, 2].max() * 1000, "face_height_mm": G.head_height(p) * 1000}
    rep["jaw.mandible_width"] = {
        "metric": "bigonial width proxy = 2 max|x| of head skin between menton+5 mm and the stomion, >= 30 mm behind "
                  "the commissures (mandibular angle area); chin width and projection as side effects",
        "candidates": sweep(["chin-bones-incr", "chin-width-incr", "chin-jaw-drop-incr", "head-scale-horiz-incr",
                             "chin-prognathism-incr"], jaw)}

    # ---------------------------------------------------------------- abdominal adiposity
    trunk = G.pm.vertex_set(r"spine0[1-3]|pelvis\.[LR]")
    navel_y = p[trunk[np.argmax(p[trunk, 2] * (np.abs(p[trunk, 0]) < 0.01))], 1]

    def abdomen(p0, p1):
        d = p1 - p0
        out = {}
        cy = p0[trunk, 1]
        for name, lo, hi in (("pubic", -0.16, -0.08), ("lower_abdomen", -0.08, 0.0), ("upper_abdomen", 0.0, 0.08),
                             ("epigastric", 0.08, 0.14), ("chest", 0.14, 0.30)):
            sel = trunk[(cy - navel_y >= lo) & (cy - navel_y < hi)]
            if not len(sel):
                continue
            q = p0[sel]
            ctr = np.array([0.0, 0.0, q[:, 2].mean()])
            radial = (q - ctr) * np.array([1, 0, 1])
            radial /= np.maximum(np.linalg.norm(radial, axis=1, keepdims=True), 1e-9)
            disp = (d[sel] * radial).sum(1) * 1000
            ang = np.degrees(np.arctan2(q[:, 0], q[:, 2] - ctr[2]))
            sec = {"front": np.abs(ang) < 45, "sides": (np.abs(ang) >= 45) & (np.abs(ang) < 135), "back": np.abs(ang) >= 135}
            out[name] = {k: r(disp[m].mean(), 2) if m.any() else None for k, m in sec.items()}
        return out
    cands = ["stomach-pregnant-incr", "measure-waist-circ-incr", "torso-scale-depth-incr", "stomach-navel-out",
             "measure-hips-circ-incr", "stomach-tone-decr"]
    res = {}
    for lbl in cands:
        name, c = (lbl, 1.0)
        if lbl == "stomach-tone-decr":
            name, c = "stomach-tone-incr", -1.0
        res[lbl] = {b: abdomen(p0, p0 + G.label_delta(name, c)) for b, p0 in rest.items()}
    rep["adiposity.abdominal"] = {
        "metric": "mean outward (horizontal radial) displacement in mm of trunk skin by height band relative to the "
                  "navel and by sector (front |angle|<45, sides 45-135, back >135), coefficient +1",
        "anatomical_expectation": "abdominal (central) adiposity enlarges the abdomen between the lower ribs and the "
                                  "pubis, front and flanks, with little change of the chest and the back (geometric "
                                  "proxy; no population data verified)",
        "candidates": res}
    (out / "priority_controls.json").write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8", newline="\n")
    return rep


if __name__ == "__main__":
    rep = main(sys.argv[1])
    print(json.dumps({k: {c: v["reference"] for c, v in d["candidates"].items()} for k, d in rep.items()}, indent=1))
