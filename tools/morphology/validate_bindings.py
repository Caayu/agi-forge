"""Validate the Forge -> Anny morphology bindings and write the binding data (v0.2B B2).

  uv run python tools/morphology/validate_bindings.py [REPORT_DIR]

For every catalog control (candidate binding: backends/anny_morphology.BINDINGS) this measures, through the
same resolution the backend uses (`anny_morphology.resolve_terms` + `anny_backend.MorphologyTargets`):

- side: a left term moves the character's left (+X);
- region: share of the displacement energy on the allowed part of the body (head for facial controls, not
  the head for body controls, one side for one-sided terms);
- meaning and sign: an explicit anatomical metric on fixed landmarks (morph_geometry), at +1 and -1, on the
  reference, a male and a female body; must move in the declared direction by at least the threshold;
- range: coefficient k in {1, 0.75, 0.5, 0.25} per sign on 10 test bodies (incl. the smallest and largest
  heads and statures of the adult domain), scaled by D(body)/D(reference): no new intersecting pair anywhere
  (exact), no new fold, no new needle triangle (< 2 deg), triangle area ratio in [0.25, 4];
- perceptibility: max displacement and head shape distance (Procrustes RMS) at the validated extreme;
- region combinations: all controls of a region at their extremes (all +, all -, alternating, reversed);
  the region scale is reduced (x0.75, up to 3 times) until every combination passes.
Controls refused by owner decision or by the targeted investigation (priority_controls.py) are recorded with
the reason. Writes REPORT_DIR/binding_validation.json and the package data
src/agi_forge/character_lab/data/morphology/anny-bindings.v1.json (deterministic).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import morph_geometry as MG  # noqa: E402
import morph_probe_lib as L  # noqa: E402

from agi_forge.character_lab import anatomy_qc  # noqa: E402
from agi_forge.character_lab import correctives as C  # noqa: E402
from agi_forge.character_lab.backends import anny_backend as AB  # noqa: E402
from agi_forge.character_lab.backends import anny_morphology as AM  # noqa: E402
from agi_forge.character_lab.morphology import CONTROLS, MorphologySpec  # noqa: E402

DATA_OUT = L.REPO / "src/agi_forge/character_lab/data/morphology/anny-bindings.v1.json"
CATALOG_V1 = "agi-forge.morphology-catalog.v1"
VALIDATOR = "agi-forge.binding-validation.v1"
KS = (1.0, 0.75, 0.5, 0.25, 0.125)
MIN_MM, MIN_DEG = 0.3, 0.5
REGION_SHARE = 0.8
AREA_RATIO = (0.25, 4.0)
NEEDLE_DEG = 2.0
# Eyelid/eyeball contact (backlog CL-B05) exists in every body and is under investigation. New pairs between the
# skin and an eyeball are therefore judged by how much deeper the skin enters the eyeball sphere, not by count.
# Every other new pair (skin/skin, skin/teeth/tongue) is zero-tolerance.
EYELID_DEPTH_INCREASE_MM = 0.3
# Provisional ANATOMICAL PLAUSIBILITY cap (artistic choice, pending the owner's visual approval): the Blender
# review of the first characters showed geometrically valid but implausible faces at the validated extremes
# (cone-like cranium from forehead.height, a supraorbital shelf from brow.ridge_projection, a forehead crease).
# No identity control may move any vertex of the reference body by more than this at its extreme.
IDENTITY_PLAUSIBILITY_CAP_MM = 10.0

TEST_BODIES = {
    "reference": MG.REFERENCE,
    "male30": dict(age=30.0, sex=0.0), "female30": dict(age=30.0, sex=1.0),
    "cl-b05-body": dict(age=79.0, sex=0.0, muscle=0.2, weight=0.3, height=0.18, proportions=0.3),
    "cl-b06-body": dict(age=71.0, sex=1.0, muscle=0.35, weight=0.85, height=0.3, proportions=0.4),
    "cl-b01-body": dict(age=22.0, sex=0.0, muscle=0.7, weight=0.2, height=0.85, proportions=0.6),
    "heavy-male": dict(age=47.0, sex=0.0, muscle=0.6, weight=1.0, height=0.5, proportions=0.4),
    "sex0.5": dict(age=41.0, sex=0.5, muscle=0.56, weight=0.86, height=0.37),
    "smallest": dict(age=18.0, sex=1.0, muscle=0.0, weight=0.0, height=0.0, proportions=0.0),
    "largest": dict(age=50.0, sex=0.0, muscle=1.0, weight=1.0, height=1.0, proportions=1.0),
    # added after the first full run: a thin upper lip at its extreme folded on a male 35 y body that the ten
    # bodies above did not cover (characters.py); the test set is widened before the final run
    "male35": dict(age=35.0, sex=0.0), "male35-lean": dict(age=35.0, sex=0.0, weight=0.45),
    "female35": dict(age=35.0, sex=1.0, weight=0.45), "male65-short": dict(age=65.0, sex=0.0, height=0.3),
    "female50-heavy": dict(age=50.0, sex=1.0, weight=0.85, muscle=0.4),
    "sex0.25-25": dict(age=25.0, sex=0.25, muscle=0.6), "sex0.75-60": dict(age=60.0, sex=0.75, weight=0.6),
    "tall-lean-male": dict(age=28.0, sex=0.0, height=0.95, weight=0.3, muscle=0.7),
    "short-heavy-female": dict(age=40.0, sex=1.0, height=0.05, weight=0.8), "old-male-90": dict(age=90.0, sex=0.0),
}
MEANING_BODIES = ("reference", "male30", "female30")

# Refused before any range test, with the reason (owner decision or targeted investigation).
REFUSED = {
    "adiposity.abdominal": "owner: stomach-pregnant-incr is not abdominal adiposity without anatomical evidence; the "
                           "targeted investigation found no candidate with the central pattern (front and flanks): "
                           "stomach-pregnant is anterior-only, measure-waist-circ also enlarges the back as much as the "
                           "front, torso-scale-depth moves the chest (artifacts/v0.2B/morphology/priority_controls.json)",
    "eyes.depth": "no MPFB2 target moves the eyeball; the candidates move only the eyelids (<= 0.5 mm) and receding "
                  "lids expose more eye, the opposite of deep-set (priority_controls.json)",
    "jaw.mandible_width": "no target widens the mandibular angle alone: chin-bones moves the angle down/back, "
                          "head-scale-horiz widens the whole head (priority_controls.json)",
}


def _plain(o):
    """numpy scalars -> Python scalars for JSON."""
    return o.item() if hasattr(o, "item") else str(o)


def r(x, k=4):
    return None if x is None else round(float(x), k)


class Validator:
    def __init__(self):
        self.G = MG.Geometry()
        G = self.G
        self.pm = G.pm
        self.faces = G.faces
        self.n = G.n
        self.targets_meta = AB.local_change_targets()
        self.rest = {k: self.pm.rest(L.body(**v), production=True) for k, v in TEST_BODIES.items()}
        self.lm = {"crown": G.crown, "menton": G.menton}
        self.ref_dims = AB.body_dimensions(self.rest["reference"], self.lm)
        self.dims = {k: AB.body_dimensions(p, self.lm) for k, p in self.rest.items()}
        files = {}
        self.bindings = {cid: self.candidate(cid, files) for cid in CONTROLS}
        self.files = files
        self.T = AB.MorphologyTargets(G.bmi, files)
        self.base_quality = {k: self.quality(p) for k, p in self.rest.items()}
        ref = self.rest["reference"]
        self.skin_near_eye = {s: np.flatnonzero(G.body & (np.linalg.norm(ref - ref[eb].mean(0), axis=1) < 0.03))
                              for s, eb in G.eyeball.items()}
        self.names, self.tol = L.b2a_targets()
        self.metrics = self.build_metrics()

    # ---------------------------------------------------------------- candidate bindings
    def candidate(self, cid, files):
        c = CONTROLS[cid]
        b = AM.BINDINGS[cid]
        terms = []
        for label, w in b.terms:
            if b.source == "asym_target":
                files[f"asym/{label.format(side='l')}.target.gz"] = AB.read_target(f"asym/{label.format(side='l')}.target.gz")[2]
                files[f"asym/{label.format(side='r')}.target.gz"] = AB.read_target(f"asym/{label.format(side='r')}.target.gz")[2]
            sides = ("l", "r") if "{side}" in label else ("",)
            fs = {}
            for sd in sides:
                lbl = label.format(side=sd) if sd else label
                if b.source == "asym_target":
                    rel = f"asym/{lbl}.target.gz"
                    fs[sd] = [rel, None]
                else:
                    pos, neg = self.targets_meta[lbl]
                    fs[sd] = [pos, neg]
            terms.append({"weight": w, "files": fs})
            for fl in fs.values():
                for rel in fl:
                    if rel:
                        files[rel] = AB.read_target(rel)[2]
        # status "validated" only so resolve_terms accepts it while it is measured; the final status replaces it
        return {"status": "validated", "reason": "under validation", "scale_dimension": c.scale_dimension,
                "extreme": {"positive": 1.0, "negative": 1.0}, "region_scale": 1.0, "terms": terms}

    def delta(self, controls: dict, asym: dict, body: str, bindings=None):
        spec = MorphologySpec(controls=tuple(sorted(controls.items())), asymmetry=tuple(sorted(asym.items())))
        coeffs, blockers = AM.resolve_terms(spec, bindings or self.bindings)
        if blockers:
            raise RuntimeError(blockers)
        d = np.zeros((self.n, 3))
        for dim, fc in coeffs.items():
            scale = self.dims[body][dim] / self.ref_dims[dim]
            d += scale * self.T.delta(fc, self.n)
        return d

    # ---------------------------------------------------------------- integrity
    def quality(self, p):
        fold_pairs, _ = anatomy_qc.folds(p, self.faces)
        ang = anatomy_qc.min_angles_deg(p, self.faces)
        return {"folds": {tuple(x) for x in fold_pairs}, "needles": set(np.flatnonzero(ang < NEEDLE_DEG).tolist()),
                "area": np.linalg.norm(np.cross(p[self.faces[:, 1]] - p[self.faces[:, 0]],
                                                p[self.faces[:, 2]] - p[self.faces[:, 0]]), axis=1)}

    def integrity(self, body, d):
        p0 = self.rest[body]
        p1 = p0 + d
        p1[:, 1] -= p1[:, 1].min() - p0[:, 1].min()  # re-ground (feet controls)
        moved = np.linalg.norm(p1 - p0, axis=1) > 0
        new = C.new_pairs_near(p0, p1, self.faces, moved)
        fc = self.pm.face_comp
        eye_tri = np.isin(fc, [self.pm.comp[self.G.eyeball["L"][0]], self.pm.comp[self.G.eyeball["R"][0]]])
        eyelid = eye_tri[new[:, 0]] ^ eye_tri[new[:, 1]] if len(new) else np.zeros(0, bool)
        other = int((~eyelid).sum())
        depth0, depth1 = self.eyelid_depth(p0), self.eyelid_depth(p1)
        q0, q1 = self.base_quality[body], self.quality(p1)
        touched = moved[self.faces].any(1)
        ratio = q1["area"][touched] / np.maximum(q0["area"][touched], 1e-14)
        out = {"new_pairs": int(len(new)), "new_pairs_skin_or_other": other, "new_pairs_eyelid_eyeball": int(eyelid.sum()),
               "eyelid_depth_increase_mm": r(max(float((depth1[k] - depth0[k]).max()) for k in depth0), 4),
               "new_folds": len(q1["folds"] - q0["folds"]),
               "new_needles": len(q1["needles"] - q0["needles"]),
               "area_ratio": [r(ratio.min()), r(ratio.max())] if len(ratio) else [1.0, 1.0]}
        out["ok"] = (other == 0 and out["eyelid_depth_increase_mm"] <= EYELID_DEPTH_INCREASE_MM
                     and out["new_folds"] == 0 and out["new_needles"] == 0
                     and AREA_RATIO[0] <= out["area_ratio"][0] and out["area_ratio"][1] <= AREA_RATIO[1])
        return out, p1

    def eyelid_depth(self, p):
        """Per-vertex depth (mm, >= 0) of the skin within 30 mm of each eye inside that eyeball's sphere
        (centre = vertex mean, radius = median distance of its vertices)."""
        out = {}
        for s, eb in self.G.eyeball.items():
            c = p[eb].mean(0)
            rad = np.median(np.linalg.norm(p[eb] - c, axis=1))
            out[s] = np.maximum(0.0, rad - np.linalg.norm(p[self.skin_near_eye[s]] - c, axis=1)) * 1000
        return out

    # ---------------------------------------------------------------- metrics
    def build_metrics(self):
        G, p = self.G, self.G.ref
        R = G.region
        hb = G.head[G.body[G.head]]
        side = G.side
        rimL, rimR = G.rim["L"], G.rim["R"]
        ci, co = G.canthus["L"]["inner"], G.canthus["L"]["outer"]
        cl, cr = G.commissure["L"], G.commissure["R"]
        sto = G.stomion_y
        eye_y = p[ci, 1]
        skull = hb[p[hb, 1] > eye_y]
        lower = hb[p[hb, 1] > p[G.menton, 1]]
        brL, brR = side(R["brow"], "L"), side(R["brow"], "R")
        brL_in, brL_out = brL[np.abs(p[brL, 0]) <= np.median(np.abs(p[brL, 0]))], brL[np.abs(p[brL, 0]) > np.median(np.abs(p[brL, 0]))]
        nose = R["nose"]
        tip = G.pronasale
        nmid = nose[(np.abs(p[nose, 0]) < 0.002) & (p[nose, 1] <= p[G.nasion, 1]) & (p[nose, 1] >= p[tip, 1])]
        cy, cx = p[ci, 1], abs(p[ci, 0])
        bridge = nose[(np.abs(p[nose, 1] - cy) < 0.006) & (np.abs(p[nose, 0]) < cx - 0.003) & (p[nose, 2] > p[ci, 2])]
        base = nose[(p[nose, 1] < p[tip, 1]) & (p[nose, 1] > p[tip, 1] - 0.012) & (p[nose, 2] > p[cl, 2])
                    & (np.abs(p[nose, 0]) < 0.025)]
        alar = nose[(np.abs(p[nose, 1] - p[tip, 1]) < 0.008) & (np.abs(p[nose, 0]) > 0.006) & (np.abs(p[nose, 0]) < 0.02)
                    & (p[nose, 2] > 0.15)]
        epic = side(R["eyes"], "L")  # skin over and medial to the inner canthus (in front of it)
        epic = epic[(np.linalg.norm(p[epic] - p[ci], axis=1) < 0.015) & (p[epic, 2] > p[ci, 2]) & (np.abs(p[epic, 0]) < cx + 0.006)]
        tipz = nose[np.linalg.norm(p[nose] - p[tip], axis=1) < 0.008]
        lips = R["lips"]
        front_lips = lips[(np.abs(p[lips, 0]) < 0.02) & (p[lips, 2] > p[cl, 2])]
        upper = front_lips[(p[front_lips, 1] > sto) & (p[front_lips, 1] < sto + 0.012)]
        lower_l = front_lips[(p[front_lips, 1] < sto) & (p[front_lips, 1] > sto - 0.012)]
        phil = front_lips[(p[front_lips, 1] > sto + 0.008) & (p[front_lips, 1] < p[tip, 1] - 0.006)]
        phil_mid, phil_side = phil[np.abs(p[phil, 0]) < 0.0015], phil[(np.abs(p[phil, 0]) > 0.003) & (np.abs(p[phil, 0]) < 0.007)]
        bow = upper[p[upper, 2] > np.percentile(p[upper, 2], 50)]
        bow_mid, bow_side = bow[np.abs(p[bow, 0]) < 0.0015], bow[(np.abs(p[bow, 0]) > 0.003) & (np.abs(p[bow, 0]) < 0.008)]
        cz = p[cl, 2]
        band = hb[(p[hb, 1] > p[G.menton, 1] + 0.005) & (p[hb, 1] < sto)]
        gon = band[p[band, 2] < cz - 0.03]
        chin = band[(p[band, 2] > cz - 0.012) & (p[band, 1] < sto - 0.012)]
        cheekL = side(R["cheeks"], "L")
        earL = side(R["ears"], "L")
        lid_band = side(R["eyes"], "L")  # upper eyelid: above the canthal line +4 mm, between the canthi, in front
        lid_band = lid_band[(p[lid_band, 1] > p[ci, 1] + 0.004) & (p[lid_band, 1] < p[rimL, 1].max() + 0.004) &
                            (np.abs(p[lid_band, 0]) > np.abs(p[ci, 0])) & (np.abs(p[lid_band, 0]) < np.abs(p[co, 0])) &
                            (p[lid_band, 2] > p[ci, 2])]
        rim_mid = rimL[(np.abs(p[rimL, 0]) > np.abs(p[ci, 0]) + 0.008) & (np.abs(p[rimL, 0]) < np.abs(p[co, 0]) - 0.008)]
        normals = L.vertex_normals(p, self.faces)

        def bones(rx, sd=None):
            v = self.pm.vertex_set(rx)
            return v if sd is None else side(v, sd)

        sets = {
            "upperarmL": bones(r"(shoulder01|upperarm0[12])\.L"), "armL": bones(r"(upperarm0[12]|lowerarm0[12])\.L"),
            "legL": bones(r"(upperleg0[12]|lowerleg0[12])\.L"), "lowerlegL": bones(r"lowerleg0[12]\.L"),
            "glute": bones(r"(pelvis|upperleg01)\.[LR]"), "handL": bones(r"(wrist|finger\d-\d|metacarpal\d)\.L"),
            "footL": bones(r"(foot|toe\d-\d)\.L"), "neck": bones(r"neck0\d"),
            "chest": bones(r"spine0[45]|clavicle\.[LR]"), "pelvis": bones(r"pelvis\.[LR]|upperleg01\.[LR]"),
        }
        thorax = bones(r"spine0[1-3]")  # the pectoral and latissimus targets act here (measured)
        tz = p[thorax, 2].mean()
        chest_front = thorax[(p[thorax, 2] > tz) & (np.abs(p[thorax, 0]) < 0.12) & (p[thorax, 1] > 1.3)]
        chest_back = thorax[(p[thorax, 2] < tz) & (np.abs(p[thorax, 0]) > 0.04)]
        outer_ear = earL[p[earL, 0] > 0.07]
        lobe_v = outer_ear[np.argmin(p[outer_ear, 1])]
        neck_front = np.concatenate([sets["neck"][p[sets["neck"], 2] > p[sets["neck"], 2].mean()],
                                     hb[(p[hb, 1] < p[G.menton, 1] + 0.01) & (p[hb, 2] > p[G.menton, 2] - 0.04)]])

        def ext(idx, ax):
            return lambda p0, p1: ((p1[idx, ax].max() - p1[idx, ax].min()) - (p0[idx, ax].max() - p0[idx, ax].min())) * 1000

        def cen(idx, ax, sgn=1.0):
            return lambda p0, p1: sgn * (p1[idx, ax].mean() - p0[idx, ax].mean()) * 1000

        def infl(idx):
            return lambda p0, p1: float(((p1[idx] - p0[idx]) * normals[idx]).sum(1).mean() * 1000)

        def pt(f):
            return lambda p0, p1: (f(p1) - f(p0))

        def tilt(q):
            return np.degrees(np.arctan2(q[co, 1] - q[ci, 1], q[co, 0] - q[ci, 0]))

        def convex(q):
            a, b = q[G.nasion, 1:], q[tip, 1:]
            t = (b - a) / np.linalg.norm(b - a)
            nrm = np.array([-t[1], t[0]])
            if nrm[1] < 0:
                nrm = -nrm
            return float(((q[nmid, 1:] - a) @ nrm).max() * 1000)

        def b2a(name):
            def f(p0, p1):
                return float((self.pm.b2a(p1, [name])[0] - self.pm.b2a(p0, [name])[0]) * 1000)
            return f

        def b2a_diff(a, b):
            def f(p0, p1):
                x0, x1 = self.pm.b2a(p0, [a, b]), self.pm.b2a(p1, [a, b])
                return float(((x1[0] - x1[1]) - (x0[0] - x0[1])) * 1000)
            return f

        M = {
            "craniofacial.head_width": ("mm", ext(lower, 0)), "craniofacial.head_depth": ("mm", ext(skull, 2)),
            "craniofacial.head_height": ("mm", pt(lambda q: (q[G.crown, 1] - q[G.menton, 1]) * 1000)),
            "craniofacial.occiput_depth": ("mm", pt(lambda q: -q[skull, 2].min() * 1000)),
            "forehead.height": ("mm", ext(R["forehead"], 1)), "forehead.projection": ("mm", cen(R["forehead"], 2)),
            "forehead.temple_width": ("mm", ext(R["forehead"], 0)),
            "brow.ridge_projection": ("mm", cen(R["brow"], 2)), "brow.height": ("mm", cen(R["brow"], 1)),
            "brow.angle": ("mm", pt(lambda q: (q[brL_out, 1].mean() - q[brL_in, 1].mean()) * 1000)),
            "eyes.spacing": ("mm", pt(lambda q: (np.abs(q[rimL, 0]).mean() + np.abs(q[rimR, 0]).mean()) * 500)),
            "eyes.size": ("mm", pt(lambda q: (np.ptp(q[rimL, 0]) + np.ptp(q[rimL, 1])) * 1000)),
            "eyes.depth": ("mm", pt(lambda q: (q[brL, 2].mean() - q[G.eyeball["L"], 2].mean()) * 1000)),
            "eyes.canthal_tilt": ("deg", pt(tilt)),
            "eyes.aperture": ("mm", pt(lambda q: np.ptp(q[rim_mid, 1]) * 1000)),
            # crease height: the largest vertical move of the upper-lid skin (the crease is a narrow line)
            "eyes.upper_lid_fold": ("mm", lambda p0, p1: float((lambda dy: dy[np.argmax(np.abs(dy))])(
                (p1[lid_band, 1] - p0[lid_band, 1]) * 1000))),
            "eyes.epicanthal_fold": ("mm", pt(lambda q: (np.abs(q[epic, 0]).mean() + q[epic, 2].mean()) * 1000)),
            "eyes.vertical_position": ("mm", cen(rimL, 1)),
            "nose.length": ("mm", ext(nose[np.linalg.norm(p[nose] - p[tip], axis=1) < 0.03], 1)),
            "nose.projection": ("mm", pt(lambda q: q[tip, 2] * 1000)),
            "nose.dorsum_convexity": ("mm", pt(convex)),
            "nose.bridge_width": ("mm", pt(lambda q: 2 * np.abs(q[bridge, 0]).max() * 1000)),
            "nose.base_width": ("mm", pt(lambda q: 2 * np.abs(q[base, 0]).max() * 1000)),
            "nose.alar_flare": ("mm", pt(lambda q: 2 * np.abs(q[alar, 0]).max() * 1000)),
            "nose.tip_rotation": ("mm", pt(lambda q: q[tip, 1] * 1000)), "nose.tip_width": ("mm", ext(tipz, 0)),
            "lips.mouth_width": ("mm", pt(lambda q: (q[cl, 0] - q[cr, 0]) * 1000)),
            "lips.upper_volume": ("mm", infl(upper)), "lips.lower_volume": ("mm", infl(lower_l)),
            "lips.philtrum_depth": ("mm", pt(lambda q: (q[phil_side, 2].mean() - q[phil_mid, 2].mean()) * 1000)),
            "lips.cupids_bow": ("mm", pt(lambda q: (q[bow_side, 1].max() - q[bow_mid, 1].max()) * 1000)),
            "chin.projection": ("mm", pt(lambda q: q[chin, 2].max() * 1000)),
            "chin.height": ("mm", pt(lambda q: (sto_y(q) - q[G.menton, 1]) * 1000)),
            "chin.width": ("mm", ext(chin, 0)),
            "jaw.mandible_width": ("mm", pt(lambda q: 2 * np.abs(q[gon, 0]).max() * 1000)),
            "jaw.prognathism": ("mm", pt(lambda q: (q[chin, 2].max() - q[G.nasion, 2]) * 1000)),
            "cheeks.zygomatic_prominence": ("mm", infl(cheekL[p[cheekL, 1] > np.median(p[cheekL, 1])])),
            "cheeks.malar_volume": ("mm", infl(cheekL)),
            "ears.size": ("mm", pt(lambda q: (np.ptp(q[earL, 1]) + np.ptp(q[earL, 2])) * 1000)),
            "ears.protrusion": ("mm", pt(lambda q: q[earL, 0].max() * 1000)),
            "ears.lobe_size": ("mm", pt(lambda q: -q[lobe_v, 1] * 1000)),
            "ears.vertical_position": ("mm", cen(earL, 1)),
            "asymmetry.nose_deviation": ("mm", cen(nose, 0)),
            "asymmetry.mouth_tilt": ("mm", pt(lambda q: (q[cl, 1] - q[cr, 1]) * 1000)),
            "asymmetry.jaw_deviation": ("mm", cen(R["chin_jaw"], 0)),
            "asymmetry.brow_height": ("mm", pt(lambda q: (q[brL, 1].mean() - q[brR, 1].mean()) * 1000)),
            "frame.shoulder_breadth": ("mm", b2a("shoulder_joint_breadth")),
            "frame.torso_length": ("mm", b2a_diff("shoulder_joint_height", "hip_joint_height")),
            "frame.neck_length": ("mm", pt(lambda q: (q[G.menton, 1] - q[sets["chest"], 1].max()) * 1000)),
            "frame.pelvis_width": ("mm", ext(sets["pelvis"], 0)),
            "frame.upper_arm_length": ("mm", b2a("upper_arm_length_left")),
            "frame.forearm_length": ("mm", b2a("forearm_length_left")),
            "frame.thigh_length": ("mm", b2a("thigh_length_left")),
            "frame.shank_length": ("mm", b2a("shank_length_left")),
            "frame.hand_size": ("mm", pt(lambda q: np.linalg.norm(q[sets["handL"]] - q[sets["handL"]].mean(0), axis=1).max() * 1000)),
            "frame.foot_size": ("mm", ext(sets["footL"], 2)),
            "muscle.shoulder_arm": ("mm", infl(sets["upperarmL"])), "muscle.chest": ("mm", infl(chest_front)),
            "muscle.back": ("mm", infl(chest_back)), "muscle.leg": ("mm", infl(sets["legL"])),
            "adiposity.abdominal": ("mm", infl(bones(r"spine0[12]"))),
            "adiposity.gluteofemoral": ("mm", infl(sets["glute"])),
            "adiposity.upper_limb": ("mm", infl(sets["armL"])), "adiposity.lower_leg": ("mm", infl(sets["lowerlegL"])),
            "adiposity.submental": ("mm", infl(neck_front)),
        }

        def sto_y(q):
            return q[G.lip_line[np.abs(p[G.lip_line, 0]) < 0.004], 1].mean()
        assert set(M) == set(CONTROLS), set(CONTROLS) ^ set(M)
        self.head_set = np.zeros(self.n, bool)
        self.head_set[G.head] = True
        return M

    def map_antisymmetric_sides(self, cid):
        """MPFB2 '-l'/'-r' asymmetry targets do not share one side convention: the file whose metric is positive
        on the reference body becomes the '+' (character's left) side. Returns the mapping evidence."""
        unit, metric = self.metrics[cid]
        p0 = self.rest["reference"]
        t = self.bindings[cid]["terms"][0]
        f_l, f_r = t["files"]["l"][0], t["files"]["r"][0]
        m = {f: metric(p0, p0 + self.T.delta({f: 1.0}, self.n)) for f in (f_l, f_r)}
        if m[f_r] > m[f_l]:
            t["files"] = {"l": [f_r, None], "r": [f_l, None]}
        return {"metric_of_file_at_weight_1": {f: r(v, 3) for f, v in m.items()}, "positive_side_file": t["files"]["l"][0]}

    # ---------------------------------------------------------------- one control
    def control(self, cid):
        c = CONTROLS[cid]
        unit, metric = self.metrics[cid]
        thr = MIN_DEG if unit == "deg" else MIN_MM
        side_map = self.map_antisymmetric_sides(cid) if c.kind == "antisymmetric" else None
        rep = {"kind": c.kind, "layer": c.layer, "region": c.region, "metric_unit": unit, "candidate_terms":
               [{"weight": t["weight"], "files": t["files"]} for t in self.bindings[cid]["terms"]]}

        def req(v):  # antisymmetric controls live in `asymmetry`; their value 1 means the validated extreme
            return ({}, {cid: v}) if c.kind == "antisymmetric" else ({cid: v}, {})

        # meaning, sign, region, side on the meaning bodies at k = +-1
        mean = {}
        for b in MEANING_BODIES:
            row = {}
            for v in (1.0, -1.0):
                try:
                    d = self.delta(*req(v), body=b)
                except RuntimeError as e:
                    row[f"{v:+.0f}"] = {"error": str(e)}
                    continue
                p0 = self.rest[b]
                p1 = p0 + d
                p1[:, 1] -= p1[:, 1].min() - p0[:, 1].min()
                e = (d ** 2).sum(1)
                tot = max(e.sum(), 1e-30)
                allowed = (self.head_set | ~self.G.body) if c.layer == "identity" else (~self.head_set & self.G.body)
                if cid in ("adiposity.submental", "frame.neck_length", "frame.torso_length"):
                    allowed = np.ones(self.n, bool)
                row[f"{v:+.0f}"] = {"delta_metric": r(metric(p0, p1), 3), "max_displacement_mm": r(np.sqrt(e.max()) * 1000, 3),
                                    "allowed_region_share": r(e[allowed].sum() / tot, 4),
                                    "left_share": r(e[p0[:, 0] > 0].sum() / tot, 4)}
            mean[b] = row
        rep["meaning"] = mean
        pos_ok = all("error" not in mean[b]["+1"] and mean[b]["+1"]["delta_metric"] >= thr for b in MEANING_BODIES)
        neg_ok = all("error" not in mean[b]["-1"] and mean[b]["-1"]["delta_metric"] <= -thr for b in MEANING_BODIES)
        region_ok = all("error" not in mean[b][s] and (mean[b][s]["max_displacement_mm"] == 0 or
                        mean[b][s]["allowed_region_share"] >= REGION_SHARE) for b in MEANING_BODIES for s in ("+1", "-1"))
        if c.kind == "bilateral":
            lim = c.asymmetry_limit
            d = self.delta({cid: lim}, {cid: lim}, body="reference")
            e = (d ** 2).sum(1)
            region_ok = bool(region_ok and (e[self.rest["reference"][:, 0] > 0].sum() / max(e.sum(), 1e-30)) >= 0.95)
        rep["meaning_ok"] = {"positive": pos_ok, "negative": neg_ok, "region": region_ok, "threshold": thr}
        # side check for bilateral: left value only -> left share
        if c.kind == "bilateral":
            lim = c.asymmetry_limit
            d = self.delta({cid: lim}, {cid: lim}, body="reference")  # left = 2 lim, right = 0
            e = (d ** 2).sum(1)
            share = e[self.rest["reference"][:, 0] > 0].sum() / max(e.sum(), 1e-30)
            rep["side_check"] = {"left_only_request_left_share": r(share, 4), "ok": bool(share >= 0.95)}
        if c.kind == "antisymmetric":
            rep["side_check"] = {"mapping": side_map, "positive_metric": mean["reference"]["+1"].get("delta_metric")}
        # range
        ext = {}
        for sign, ok in (("positive", pos_ok), ("negative", neg_ok)):
            ext[sign] = 0.0
            rep.setdefault("range", {})[sign] = {}
            if not (ok and region_ok):
                continue
            for k in KS:
                rows = {}
                for b in TEST_BODIES:
                    v = k if sign == "positive" else -k
                    integ, _ = self.integrity(b, self.delta(*req(v), body=b))
                    rows[b] = integ
                passed = all(x["ok"] for x in rows.values())
                rep["range"][sign][str(k)] = {"ok": passed, "failures": {b: x for b, x in rows.items() if not x["ok"]}}
                if passed:
                    ext[sign] = k
                    break
        rep["extreme"] = ext
        return rep


WORKERS = 8
COMBOS_ONLY = False


def _evaluate(cids):
    V = Validator()
    return {cid: V.control(cid) for cid in cids}


PATTERNS = ("all+", "all-", "alt", "alt-rev")


def _pattern(V, cids, pat):
    ctrl, asym = {}, {}
    for i, cid in enumerate(sorted(cids)):
        sgn = {"all+": 1, "all-": -1, "alt": 1 if i % 2 == 0 else -1, "alt-rev": -1 if i % 2 == 0 else 1}[pat]
        if V.bindings[cid]["extreme"]["positive" if sgn > 0 else "negative"] == 0:
            sgn = -sgn
        if V.bindings[cid]["extreme"]["positive" if sgn > 0 else "negative"] == 0:
            continue
        (asym if CONTROLS[cid].kind == "antisymmetric" else ctrl)[cid] = float(sgn)
    return ctrl, asym


def _combo_worker(args):
    """Region combinations at the validated extremes. On a failure, first look for ONE control whose removal
    fixes every failing (pattern, body): its extreme in that direction is halved (dropped below 0.125); only
    when no single culprit exists is the whole region scaled by 0.75. Up to 8 rounds."""
    g, cids, bindings = args
    V = Validator()
    V.bindings = bindings
    scale = 1.0
    log = []
    for attempt in range(8):
        bnd = {k: dict(b, region_scale=scale if k in cids else b["region_scale"]) for k, b in V.bindings.items()}
        fails = {}
        for pat in PATTERNS:
            ctrl, asym = _pattern(V, cids, pat)
            for b in TEST_BODIES:
                integ, _ = V.integrity(b, V.delta(ctrl, asym, body=b, bindings=bnd))
                if not integ["ok"]:
                    fails[(pat, b)] = integ
        if not fails:
            return g, {"controls": sorted(cids), "region_scale": scale, "failures_at_last_attempt": {}, "attempts": attempt + 1,
                       "reductions": log, "extremes": {c: V.bindings[c]["extreme"] for c in cids}}
        culprit = None
        for drop in sorted(cids):
            ok = True
            for (pat, b) in fails:
                ctrl, asym = _pattern(V, cids, pat)
                ctrl.pop(drop, None)
                asym.pop(drop, None)
                if not V.integrity(b, V.delta(ctrl, asym, body=b, bindings=bnd))[0]["ok"]:
                    ok = False
                    break
            if ok:
                culprit = drop
                break
        if culprit is not None:
            signs = {(_pattern(V, cids, pat)[0].get(culprit) or _pattern(V, cids, pat)[1].get(culprit)) for pat, _ in fails}
            for sgn in sorted(x for x in signs if x):
                key = "positive" if sgn > 0 else "negative"
                old = V.bindings[culprit]["extreme"][key]
                new = old / 2 if old / 2 >= 0.125 else 0.0
                V.bindings[culprit]["extreme"][key] = new
                log.append({"attempt": attempt + 1, "control": culprit, "direction": key, "extreme": [old, new],
                            "failing": sorted(f"{pat}@{b}" for pat, b in fails)})
        else:
            log.append({"attempt": attempt + 1, "region_scale": [scale, round(scale * 0.75, 4)],
                        "failing": sorted(f"{pat}@{b}" for pat, b in fails)})
            scale = round(scale * 0.75, 4)
    return g, {"controls": sorted(cids), "region_scale": scale, "attempts": 8, "reductions": log,
               "failures_at_last_attempt": {f"{pat}@{b}": x for (pat, b), x in fails.items()},
               "extremes": {c: V.bindings[c]["extreme"] for c in cids}}


def main(report_dir: str) -> int:
    out = Path(report_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    V = Validator()
    report = {"validator": VALIDATOR, "thresholds": {"meaning_mm": MIN_MM, "meaning_deg": MIN_DEG, "region_share": REGION_SHARE,
                                                      "area_ratio": AREA_RATIO, "needle_deg": NEEDLE_DEG, "ks": KS},
              "test_bodies": TEST_BODIES, "reference_dimensions": V.ref_dims,
              "scale_factors": {b: {k: r(v / V.ref_dims[k]) for k, v in d.items()} for b, d in V.dims.items()},
              "controls": {}}
    from concurrent.futures import ProcessPoolExecutor

    cids = list(CONTROLS)
    if COMBOS_ONLY:  # per-control results are unchanged: reuse them, recompute only the combinations
        prev = json.loads((out / "binding_validation.json").read_text(encoding="utf-8"))
        reps = prev["controls"]
        for rep in reps.values():
            rep["extreme"] = rep.get("extreme", {"positive": 0.0, "negative": 0.0})
            rep.pop("extreme_after_combinations", None)
        report["per_control_results"] = "reused from the previous run of this validator (combinations recomputed)"
    else:
        chunks = [cids[i::WORKERS] for i in range(WORKERS)]
        reps = {}
        with ProcessPoolExecutor(max_workers=WORKERS) as ex:
            for part in ex.map(_evaluate, chunks):
                reps.update(part)
    for cid in cids:
        rep = reps[cid]
        if CONTROLS[cid].kind == "antisymmetric":  # apply the side mapping measured in the worker
            pos_file = rep["side_check"]["mapping"]["positive_side_file"]
            t = V.bindings[cid]["terms"][0]
            if t["files"]["l"][0] != pos_file:
                t["files"] = {"l": [pos_file, None], "r": [t["files"]["l"][0], None]}
        if cid in REFUSED:
            rep["status"], rep["reason"] = "refused", REFUSED[cid]
        elif rep["extreme"]["positive"] == 0 and rep["extreme"]["negative"] == 0:
            mo = rep["meaning_ok"]
            why = []
            if not (mo["positive"] or mo["negative"]):
                why.append(f"meaning/sign not confirmed by the metric (threshold {mo['threshold']})")
            if not mo["region"]:
                why.append("displacement outside the allowed region")
            if not why:
                why.append("no tested coefficient passes the integrity checks on every test body")
            rep["status"], rep["reason"] = "refused", "; ".join(why)
        else:
            rep["status"], rep["reason"] = "validated", ""
        V.bindings[cid].update(status=rep["status"], reason=rep["reason"], extreme=rep["extreme"])
        report["controls"][cid] = rep
        print(f"{cid:32s} {rep['status']:9s} ext {rep['extreme']}  {rep['reason'][:80]}", flush=True)

    # ---------------------------------------------------------------- plausibility cap (identity controls)
    for cid, b in V.bindings.items():
        if CONTROLS[cid].layer != "identity" or b["status"] != "validated":
            continue
        caps = {}
        for sign in ("positive", "negative"):
            ext = b["extreme"][sign]
            if ext == 0:
                continue
            v = 1.0 if sign == "positive" else -1.0
            kind = CONTROLS[cid].kind
            d = V.delta({} if kind == "antisymmetric" else {cid: v}, {cid: v} if kind == "antisymmetric" else {},
                        body="reference", bindings={cid: dict(b, region_scale=1.0)})
            disp = float(np.linalg.norm(d, axis=1).max() * 1000)
            if disp > IDENTITY_PLAUSIBILITY_CAP_MM:
                new = float(np.floor(ext * IDENTITY_PLAUSIBILITY_CAP_MM / disp * 1000) / 1000)
                caps[sign] = {"extreme": [ext, new], "max_displacement_mm": [r(disp, 3), r(disp * new / ext, 3)]}
                b["extreme"][sign] = new
        if caps:
            report["controls"][cid]["plausibility_cap"] = caps
    report["plausibility_cap_mm"] = IDENTITY_PLAUSIBILITY_CAP_MM

    # ---------------------------------------------------------------- region combinations
    groups = {}
    for cid, c in CONTROLS.items():
        if V.bindings[cid]["status"] == "validated":
            groups.setdefault(c.region if c.layer == "identity" else c.id.split(".")[0], []).append(cid)
    combos = {}
    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        for g, res in ex.map(_combo_worker, [(g, cids, V.bindings) for g, cids in sorted(groups.items())]):
            combos[g] = res
    for g, res in sorted(combos.items()):
        cids = res["controls"]
        if res["failures_at_last_attempt"]:
            for cid in cids:
                V.bindings[cid]["status"] = "refused"
                V.bindings[cid]["reason"] = f"region combination {g} still fails at region scale {res['region_scale']}"
                report["controls"][cid]["status"] = "refused"
                report["controls"][cid]["reason"] = V.bindings[cid]["reason"]
        else:
            for cid in cids:
                V.bindings[cid]["region_scale"] = res["region_scale"]
                V.bindings[cid]["extreme"] = res["extremes"][cid]
                report["controls"][cid]["extreme_after_combinations"] = res["extremes"][cid]
                if res["extremes"][cid]["positive"] == 0 and res["extremes"][cid]["negative"] == 0:
                    V.bindings[cid]["status"] = "refused"
                    V.bindings[cid]["reason"] = f"region combination {g}: both directions reduced to zero"
                    report["controls"][cid]["status"] = "refused"
                    report["controls"][cid]["reason"] = V.bindings[cid]["reason"]
        print(f"combination {g:16s} scale {res['region_scale']} attempts {res['attempts']} "
              f"fails {len(res['failures_at_last_attempt'])}", flush=True)
    report["region_combinations"] = combos

    # ---------------------------------------------------------------- perceptibility at validated extremes
    for cid, rep in report["controls"].items():
        b = V.bindings[cid]
        if b["status"] != "validated":
            continue
        pr = {}
        for sign in ("positive", "negative"):
            if b["extreme"][sign] == 0:
                continue
            v = 1.0 if sign == "positive" else -1.0
            kind = CONTROLS[cid].kind
            d = V.delta({} if kind == "antisymmetric" else {cid: v}, {cid: v} if kind == "antisymmetric" else {}, body="reference")
            p0 = V.rest["reference"]
            hp = V.G.head[V.G.body[V.G.head]]
            pr[sign] = {"max_displacement_mm": r(np.linalg.norm(d, axis=1).max() * 1000, 3),
                        "head_shape_distance_mm": r(L.procrustes(p0[hp], (p0 + d)[hp])[0] * 1000, 3)
                        if CONTROLS[cid].layer == "identity" else None}
        rep["perceptibility_at_extreme"] = pr

    report["summary"] = {"validated": sorted(c for c, b in V.bindings.items() if b["status"] == "validated"),
                         "refused": {c: b["reason"] for c, b in sorted(V.bindings.items()) if b["status"] != "validated"},
                         "seconds": r(time.perf_counter() - t0, 1)}
    (out / "binding_validation.json").write_text(json.dumps(report, indent=1, sort_keys=True, default=_plain) + "\n", encoding="utf-8",
                                                 newline="\n")
    # ---------------------------------------------------------------- package data (deterministic)
    data = {
        "schema": "agi-forge.morphology-bindings", "format_version": "1", "catalog": CATALOG_V1,
        "adapter": AM.ADAPTER_NAME, "validator": VALIDATOR, "backend": {"name": "anny", "version": AB.SUPPORTED_VERSION,
                                                                         "rig": "anny", "topology": "anny"},
        "topology_sha256": C.topology_sha256(V.pm.static["indices"], V.n),
        "landmarks": V.lm, "reference": {"body": MG.REFERENCE, "dimensions": {k: r(v, 9) for k, v in V.ref_dims.items()}},
        "targets": dict(sorted(V.files.items())),
        "license": {"targets": "MakeHuman/MPFB2 targets bundled in anny 0.6.2 (CC0-1.0)",
                    "status": "declared CC0 for the targets; bindings and ranges are AGI Forge data"},
        "controls": {cid: {"status": b["status"], "reason": b["reason"], "scale_dimension": b["scale_dimension"],
                           "extreme": b["extreme"], "region_scale": b["region_scale"], "terms": b["terms"]}
                     for cid, b in sorted(V.bindings.items())},
    }
    DATA_OUT.parent.mkdir(parents=True, exist_ok=True)
    DATA_OUT.write_bytes(C.canonical_bytes(data))
    print(json.dumps({"validated": len(report["summary"]["validated"]), "refused": len(report["summary"]["refused"]),
                      "seconds": report["summary"]["seconds"]}))
    return 0


if __name__ == "__main__":
    COMBOS_ONLY = "--combos-only" in sys.argv[2:]
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else str(L.REPO / "artifacts/v0.2B/morphology")))
