"""Geometric integrity of a morphology request (v0.2B B2), backend-neutral.

Compares the final rest mesh (morphology + correctives) with the macro-only body of the same spec,
on what changed. Same policy as the binding validation (tools/morphology/validate_bindings.py):

- every NEW intersecting pair is a failure, except pairs between the skin and an eyeball: the eyelid/
  eyeball contact exists in every body (backlog CL-B05, under investigation), so it is judged by how much
  deeper any skin vertex near the eye enters the eyeball sphere (<= EYELID_DEPTH_INCREASE_MM);
- no new folded edge, no new needle triangle (< NEEDLE_DEG), triangle area ratio within AREA_RATIO.
New pairs are judged on the FINAL mesh (a pair the morphology creates and a corrective removes is not new);
mesh quality (folds, needles, area) is judged on the morphology alone (before the correctives), because the
correctives have their own verification (B1) and their reserve may compress triangles locally.
A failure means the asset is not published (the record keeps the diagnosis).

Cost: generate() already runs the full-mesh detector on the final mesh (anatomy_qc, advisory). Its pairs are
passed in (`final_pairs`): a pair can only be new if it involves a moved triangle, and only those are
re-tested exactly on the base positions. Same result as `new_pairs_near`, without a second detection.
"""

from __future__ import annotations

import numpy as np

from agi_forge.character_lab import anatomy_qc
from agi_forge.character_lab.correctives import new_pairs_near, pairs_intersect

METHOD = "agi-forge.morphology-integrity.v1"
EYELID_DEPTH_INCREASE_MM = 0.3
NEEDLE_DEG = 2.0
AREA_RATIO = (0.25, 4.0)


def eyelid_depths(pos: np.ndarray, eyeballs: dict[str, np.ndarray], skin_near: dict[str, np.ndarray]) -> dict:
    """Per-vertex depth (mm, >= 0) of nearby skin inside each eyeball sphere (vertex mean, median radius)."""
    out = {}
    for s, eb in eyeballs.items():
        c = pos[eb].mean(0)
        rad = np.median(np.linalg.norm(pos[eb] - c, axis=1))
        out[s] = np.maximum(0.0, rad - np.linalg.norm(pos[skin_near[s]] - c, axis=1)) * 1000
    return out


def new_pairs_from(final_pairs: np.ndarray, base: np.ndarray, faces: np.ndarray, moved: np.ndarray) -> np.ndarray:
    """New pairs given ALL intersecting pairs of the final mesh (same float32 positions as the detector)."""
    if len(final_pairs) == 0 or not moved.any():
        return np.zeros((0, 2), dtype=np.int64)
    touched = moved[faces].any(1)
    cand = np.asarray(final_pairs, dtype=np.int64)
    cand = cand[touched[cand[:, 0]] | touched[cand[:, 1]]]
    new = cand[~pairs_intersect(base, faces, cand)]
    return np.unique(np.sort(new, axis=1), axis=0).reshape(-1, 2) if len(new) else np.zeros((0, 2), dtype=np.int64)


def check(base: np.ndarray, final: np.ndarray, faces: np.ndarray, eyeballs: dict[str, np.ndarray],
          skin_near: dict[str, np.ndarray], morphed: np.ndarray | None = None,
          final_pairs: np.ndarray | None = None) -> dict:
    faces = np.asarray(faces, dtype=np.int64)
    moved = np.linalg.norm(final - base, axis=1) > 0
    new = (new_pairs_near(base, final, faces, moved) if final_pairs is None
           else new_pairs_from(final_pairs, base, faces, moved))
    eye_v = np.zeros(len(base), bool)
    for eb in eyeballs.values():
        eye_v[eb] = True
    eye_tri = eye_v[faces].all(1)
    eyelid = (eye_tri[new[:, 0]] ^ eye_tri[new[:, 1]]) if len(new) else np.zeros(0, bool)
    d0, d1 = eyelid_depths(base, eyeballs, skin_near), eyelid_depths(final, eyeballs, skin_near)
    depth_inc = max(float((d1[k] - d0[k]).max()) for k in d0)
    q = final if morphed is None else morphed
    f0, _ = anatomy_qc.folds(base, faces)
    f1, _ = anatomy_qc.folds(q, faces)
    a0, a1 = anatomy_qc.min_angles_deg(base, faces), anatomy_qc.min_angles_deg(q, faces)
    new_folds = len({tuple(x) for x in f1} - {tuple(x) for x in f0})
    new_needles = int(((a1 < NEEDLE_DEG) & ~(a0 < NEEDLE_DEG)).sum())
    touched = (np.linalg.norm(q - base, axis=1) > 0)[faces].any(1)

    def area(p):
        return np.linalg.norm(np.cross(p[faces[:, 1]] - p[faces[:, 0]], p[faces[:, 2]] - p[faces[:, 0]]), axis=1)
    ratio = area(q)[touched] / np.maximum(area(base)[touched], 1e-14)
    rmin, rmax = (float(ratio.min()), float(ratio.max())) if len(ratio) else (1.0, 1.0)
    out = {
        "method": METHOD,
        "moved_vertices": int(moved.sum()),
        "new_pairs_skin_or_other": int((~eyelid).sum()),
        "new_pairs_eyelid_eyeball": int(eyelid.sum()),
        "eyelid_depth_increase_mm": round(depth_inc, 4),
        "eyelid_depth_limit_mm": EYELID_DEPTH_INCREASE_MM,
        "new_folds": new_folds, "new_needles": new_needles,
        "area_ratio": [round(rmin, 4), round(rmax, 4)], "area_ratio_limits": list(AREA_RATIO),
        "quality_judged_on": "morphology before correctives" if morphed is not None else "final mesh",
    }
    out["ok"] = (out["new_pairs_skin_or_other"] == 0 and depth_inc <= EYELID_DEPTH_INCREASE_MM and new_folds == 0
                 and new_needles == 0 and AREA_RATIO[0] <= rmin and rmax <= AREA_RATIO[1])
    return out


def finish(result, final_pairs: np.ndarray | None = None) -> dict:
    """Complete the morphology report of a BackendResult (`result.morphology_state` holds the arrays).
    Pass the final-mesh pairs when they are already known (generate: anatomy_qc)."""
    st = result.morphology_state
    integ = check(st["macro"], st["final"], st["faces"], st["eyeballs"], st["skin_near"], morphed=st["morphed"],
                  final_pairs=final_pairs)
    result.morphology["integrity"] = integ
    return integ
