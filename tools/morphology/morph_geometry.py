"""Regions, landmarks and anatomical metrics for validating Forge morphology bindings (v0.2B B2).

Tool code (not imported by generate()). Everything is computed on the production topology from the
model itself and the MPFB2 target files, on a fixed reference body, and then frozen as vertex indices.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "probes"))
import morph_probe_lib as L  # noqa: E402

from agi_forge.character_lab.backends import anny_backend as AB  # noqa: E402

REFERENCE = dict(age=30.0, sex=0.5, muscle=0.5, weight=0.5, height=0.5, proportions=0.5)  # catalog reference body
FAMILIES = {  # facial region = body vertices moved > 0.1 mm by any target of the family (investigation §6.2)
    "nose": ("nose-",), "lips": ("mouth-",), "eyes": ("l-eye-", "r-eye-"), "ears": ("l-ear-", "r-ear-"),
    "chin_jaw": ("chin-",), "cheeks": ("l-cheek-", "r-cheek-"), "forehead": ("forehead-",), "brow": ("eyebrows-",),
    "head": ("head-",),
}


class Geometry:
    def __init__(self, pm: L.ProbeModel | None = None):
        self.pm = pm or L.ProbeModel()
        pm = self.pm
        self.n, self.faces = pm.n, pm.faces
        self.bmi = pm.model.base_mesh_vertex_indices.cpu().numpy()
        self.targets = AB.local_change_targets()
        self.ref = pm.rest(L.body(**REFERENCE), production=True)
        self.body = pm.body_mask
        self.head = pm.vertex_set("head")
        self._delta_cache = {}
        self.region = {}
        for name, prefixes in FAMILIES.items():
            moved = np.zeros(self.n, dtype=bool)
            for lbl, (pos, neg) in self.targets.items():
                if lbl.startswith(prefixes):
                    for rel in (pos, neg):
                        moved |= np.linalg.norm(self.delta(rel), axis=1) > 1e-4
            self.region[name] = np.flatnonzero(moved & self.body)
        # eyeballs: the two small closed components; left = +X
        comps = [c for c in range(pm.comp.max() + 1) if c != pm.body_comp and (pm.comp == c).sum() < 100]
        cx = {c: self.ref[pm.comp == c, 0].mean() for c in comps}
        self.eyeball = {"L": np.flatnonzero(pm.comp == max(cx, key=cx.get)), "R": np.flatnonzero(pm.comp == min(cx, key=cx.get))}
        self._landmarks()

    def delta(self, rel):
        if rel not in self._delta_cache:
            self._delta_cache[rel] = AB.target_delta(rel, self.bmi)[0]
        return self._delta_cache[rel]

    def label_delta(self, label, c):
        pos, neg = self.targets[label]
        return self.delta(pos) * c if c > 0 else self.delta(neg) * (-c) if c < 0 else np.zeros((self.n, 3))

    def side(self, idx, s):
        return idx[self.ref[idx, 0] > 0] if s == "L" else idx[self.ref[idx, 0] < 0]

    def _landmarks(self):
        p, h = self.ref, self.head
        hb = h[self.body[h]]
        self.crown = int(hb[np.argmax(p[hb, 1])])
        mid = hb[(np.abs(p[hb, 0]) < 0.003) & (p[hb, 2] > p[hb, 2].mean())]
        lips = self.region["lips"]
        lip_y = p[lips, 1].mean()
        chin = mid[p[mid, 1] < lip_y - 0.02]
        self.menton = int(chin[np.argmin(p[chin, 1])])
        # eyelid margin: eye-region skin within 2 mm of the eyeball and in front of its centre (the lids over
        # the visible eye); canthi = its extreme |x| vertices
        from scipy.spatial import cKDTree

        self.rim, self.canthus = {}, {}
        for s in ("L", "R"):
            eb = p[self.eyeball[s]]
            ev = self.side(self.region["eyes"], s)
            d, _ = cKDTree(eb).query(p[ev])
            rim = ev[(d < 0.002) & (p[ev, 2] > eb[:, 2].mean())]
            ax = np.abs(p[rim, 0])
            self.rim[s] = rim
            self.canthus[s] = {"inner": int(rim[np.argmin(ax)]), "outer": int(rim[np.argmax(ax)])}
        # lip line = vertices shared by outer-skin and mouth-cavity triangles (Anny's own UV segmentation);
        # commissures = its extreme |x| vertices
        from anny.face_segmentation import get_face_segmentation_mask

        cav = np.asarray(get_face_segmentation_mask(self.pm.model, ["mouth_cavity"]), dtype=bool)
        f = self.faces
        on_cav, on_skin = np.zeros(self.n, bool), np.zeros(self.n, bool)
        on_cav[f[cav].ravel()] = True
        on_skin[f[~cav & self.body[f].all(1)].ravel()] = True
        line = np.flatnonzero(on_cav & on_skin & self.body)
        line = line[np.isin(line, lips)]
        self.lip_line = line
        self.commissure = {s: int(self.side(line, s)[np.argmax(np.abs(p[self.side(line, s), 0]))]) for s in ("L", "R")}
        self.stomion_y = float(p[line[np.abs(p[line, 0]) < 0.004], 1].mean())
        # nasion: deepest midline point between the eyes (inner canthus height -5 mm .. +20 mm)
        cy = p[self.canthus["L"]["inner"], 1]
        between = mid[(p[mid, 1] > cy - 0.005) & (p[mid, 1] < cy + 0.02)]
        self.nasion = int(between[np.argmin(p[between, 2])])
        nose = self.region["nose"]
        self.pronasale = int(nose[np.argmax(p[nose, 2])])

    def head_height(self, pos):
        return float(pos[self.crown, 1] - pos[self.menton, 1])
