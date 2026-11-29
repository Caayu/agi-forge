"""Anatomical / surface-quality analysis of a generated mesh (backend-neutral).

- Self-intersections: exact segment-vs-triangle tests between triangles that share
  no vertex, with a uniform-grid broad phase. Pairs are classified by component
  (body / small closed parts such as eyes and tongue) and located by the nearest
  backend keypoint, so a report says *where* the surface interpenetrates.
- Folds: adjacent triangles whose normals point in nearly opposite directions
  (surface folded back onto itself).
- Degenerate triangles: minimum angle, so needle-like triangles are counted.

Pairs that share a vertex are not tested (adjacent triangles always touch); a fold
across a shared vertex is caught by the fold check instead.
"""

from __future__ import annotations

import numpy as np

from agi_forge.character_lab.anthropometry import connected_components

EPS = 1e-10

# Areas and causes established in the v0.1B review (docs/VALIDATION_v0.1B.md, artifacts/v0.1B/qc/).
FINDING_AREAS = {
    ("body_part", "left_eye"): ("left eyeball vs eye socket / eyelids",
                                "anny 0.6.2 base mesh: eyeball helper intersects the socket in every body, incl. v0.1A neutral"),
    ("body_part", "right_eye"): ("right eyeball vs eye socket / eyelids",
                                 "anny 0.6.2 base mesh: eyeball helper intersects the socket in every body, incl. v0.1A neutral"),
    ("body_body", "left_small_toe"): ("left 4th/5th toes interpenetrate", "sex_morph > 0 (female foot targets)"),
    ("body_body", "right_small_toe"): ("right 4th/5th toes interpenetrate", "sex_morph > 0 (female foot targets)"),
    ("body_body", "nose"): ("mouth corners (lip commissures)", "sex_morph 0 with height <= 0.22 (absent from 0.24 up; sampled in 0.02 steps)"),
}


def _candidate_pairs(p: np.ndarray, t: np.ndarray, cell: float) -> np.ndarray:
    tri = p[t]
    lo = np.floor(tri.min(axis=1) / cell).astype(np.int64)
    hi = np.floor(tri.max(axis=1) / cell).astype(np.int64)
    span = hi - lo + 1
    counts = span.prod(axis=1)
    owner = np.repeat(np.arange(len(t)), counts)
    # enumerate every cell of every triangle's AABB
    start = np.repeat(np.cumsum(counts) - counts, counts)
    k = np.arange(counts.sum()) - start
    sx, sy = span[owner, 0], span[owner, 1]
    cx = lo[owner, 0] + k % sx
    cy = lo[owner, 1] + (k // sx) % sy
    cz = lo[owner, 2] + k // (sx * sy)
    key = (cx * 73856093) ^ (cy * 19349663) ^ (cz * 83492791)
    order = np.lexsort((owner, key))
    key, owner = key[order], owner[order]
    pairs = []
    d = 1
    while True:
        same = key[d:] == key[:-d]
        if not same.any():
            break
        a, b = owner[:-d][same], owner[d:][same]
        pairs.append(np.stack([np.minimum(a, b), np.maximum(a, b)], 1))
        d += 1
    if not pairs:
        return np.zeros((0, 2), dtype=np.int64)
    pairs = np.unique(np.concatenate(pairs), axis=0)
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    # exact AABB overlap and no shared vertex
    tmin, tmax = tri.min(axis=1), tri.max(axis=1)
    a, b = pairs[:, 0], pairs[:, 1]
    overlap = np.all((tmin[a] <= tmax[b]) & (tmin[b] <= tmax[a]), axis=1)
    pairs = pairs[overlap]
    ta, tb = t[pairs[:, 0]], t[pairs[:, 1]]
    shared = (ta[:, :, None] == tb[:, None, :]).any(axis=(1, 2))
    return pairs[~shared]


def _segments_hit_triangles(s0, s1, v0, v1, v2) -> np.ndarray:
    """Möller–Trumbore for segments s0->s1 against triangles (v0, v1, v2), strict interior."""
    d = s1 - s0
    e1, e2 = v1 - v0, v2 - v0
    h = np.cross(d, e2)
    a = np.einsum("ij,ij->i", e1, h)
    ok = np.abs(a) > EPS
    f = np.where(ok, 1.0 / np.where(ok, a, 1.0), 0.0)
    s = s0 - v0
    u = f * np.einsum("ij,ij->i", s, h)
    q = np.cross(s, e1)
    v = f * np.einsum("ij,ij->i", d, q)
    w = f * np.einsum("ij,ij->i", e2, q)
    return ok & (u > EPS) & (v > EPS) & (u + v < 1 - EPS) & (w > EPS) & (w < 1 - EPS)


def self_intersections(p: np.ndarray, t: np.ndarray, cell: float | None = None) -> np.ndarray:
    """Return (K, 2) indices of triangle pairs (no shared vertex) whose interiors intersect."""
    p = p.astype(np.float64)
    t = t.astype(np.int64)
    if cell is None:
        e = np.linalg.norm(p[t[:, 1]] - p[t[:, 0]], axis=1)
        cell = float(max(np.median(e) * 2.0, 1e-6))
    pairs = _candidate_pairs(p, t, cell)
    if len(pairs) == 0:
        return pairs
    A, B = p[t[pairs[:, 0]]], p[t[pairs[:, 1]]]
    hit = np.zeros(len(pairs), dtype=bool)
    for X, Y in ((A, B), (B, A)):
        for i in range(3):
            hit |= _segments_hit_triangles(X[:, i], X[:, (i + 1) % 3], Y[:, 0], Y[:, 1], Y[:, 2])
    return pairs[hit]


def folds(p: np.ndarray, t: np.ndarray, dot_max: float = -0.5) -> np.ndarray:
    """Indices of interior edges whose two faces have normals with dot product < dot_max."""
    p = p.astype(np.float64)
    t = t.astype(np.int64)
    n = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    f = np.tile(np.arange(len(t)), 3)
    key = np.sort(e, axis=1)
    order = np.lexsort((key[:, 1], key[:, 0]))
    key, f = key[order], f[order]
    same = (key[1:] == key[:-1]).all(axis=1)
    fa, fb = f[:-1][same], f[1:][same]
    dots = np.einsum("ij,ij->i", n[fa], n[fb])
    return np.stack([fa, fb], 1)[dots < dot_max], dots


def min_angles_deg(p: np.ndarray, t: np.ndarray) -> np.ndarray:
    p = p.astype(np.float64)
    tri = p[t.astype(np.int64)]
    ang = []
    for i in range(3):
        a = tri[:, (i + 1) % 3] - tri[:, i]
        b = tri[:, (i + 2) % 3] - tri[:, i]
        c = np.einsum("ij,ij->i", a, b) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-30)
        ang.append(np.degrees(np.arccos(np.clip(c, -1, 1))))
    return np.min(ang, axis=0)


def analyze(mesh, landmarks: dict | None = None) -> dict:
    p = mesh.positions.astype(np.float64)
    t = mesh.indices.astype(np.int64)
    labels = connected_components(t, len(p))
    face_comp = labels[t[:, 0]]
    vols = np.array([abs(np.einsum("ij,ij->i", p[t[face_comp == c, 0]],
                                   np.cross(p[t[face_comp == c, 1]], p[t[face_comp == c, 2]])).sum())
                     for c in range(labels.max() + 1)])
    body = int(vols.argmax())

    pairs = self_intersections(p, t)
    ca, cb = face_comp[pairs[:, 0]], face_comp[pairs[:, 1]]
    kind = np.where((ca == body) & (cb == body), "body_body", np.where((ca == body) | (cb == body), "body_part", "part_part"))
    by_kind = {k: int((kind == k).sum()) for k in ("body_body", "body_part", "part_part")}
    regions: dict[str, dict] = {}
    if len(pairs) and landmarks and landmarks.get("keypoints"):
        names = list(landmarks["keypoints"])
        kp = np.array([landmarks["keypoints"][n] for n in names])
        cen = (p[t[pairs[:, 0]]].mean(axis=1) + p[t[pairs[:, 1]]].mean(axis=1)) / 2
        nearest = np.linalg.norm(cen[:, None, :] - kp[None], axis=2).argmin(axis=1)
        for k, n in zip(kind, nearest):
            regions.setdefault(k, {}).setdefault(names[n], 0)
            regions[k][names[n]] += 1
        regions = {k: dict(sorted(v.items(), key=lambda x: -x[1])) for k, v in regions.items()}
    fold_pairs, dots = folds(p, t)
    angles = min_angles_deg(p, t)
    findings = []
    for k, regs in regions.items():
        for kp_name, count in regs.items():
            area, known = FINDING_AREAS.get((k, kp_name), (f"near keypoint {kp_name}", None))
            findings.append({"kind": k, "area": area, "triangle_pairs": count, "nearest_keypoint": kp_name,
                             "known_cause": known})
    return {
        "gating": False,
        "note": "advisory: base-model limitations are reported, not used to reject the GLB",
        "findings": findings,
        "self_intersecting_triangle_pairs": int(len(pairs)),
        "self_intersections_by_kind": by_kind,
        "self_intersection_regions_nearest_keypoint": regions,
        "self_intersection_method": "uniform-grid broad phase + exact segment/triangle tests; pairs sharing a vertex excluded",
        "folded_edges_normal_dot_lt_-0.5": int(len(fold_pairs)),
        "min_adjacent_normal_dot": round(float(dots.min()), 4),
        "triangle_min_angle_deg": {"min": round(float(angles.min()), 3), "p1": round(float(np.percentile(angles, 1)), 3),
                                   "count_below_5deg": int((angles < 5).sum()), "count_below_1deg": int((angles < 1).sum())},
        "_pairs": pairs,  # removed before serialization
    }
