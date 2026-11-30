"""CL-B03 (lip commissures) and CL-B04 (4th/5th toes): root cause, depth, expressions, local correctives.

  uv run python tools/probes/defect_correctives.py OUT_DIR

Evaluation only: NOT the Morphology Engine, and nothing here changes generate(), the
specs, the goldens or the strict xfail of CL-B03. Writes OUT_DIR/defect_correctives.json
and three PNGs. What it measures:

1. Toes: intersecting triangle pairs inside each foot, by toe pair, and the penetration
   depth (signed distance of the 5th-toe vertices to the 4th-toe surface and vice versa),
   along sex_morph and on the v0.1B/v0.2A bodies. Because every Anny phenotype enters as a
   product of linear interpolation weights, the rest vertices are exactly affine in
   sex_morph when the other controls are fixed (checked numerically).
2. Lips: intersections inside the mouth region (support of the `mouth-*` local changes),
   pair-plane penetration depth, which surfaces are involved (UV segmentation: outer skin
   vs mouth cavity), an (age x height) map on the cl-b05 body, and the same bodies under
   the facial actions jawOpen / mouthSmile (Face Units, CC0), to test visibility.
3. Correctives: a harmonic (membrane) separation field solved on the affected region only,
   Dirichlet zero on the region boundary, iterated until the same detector reports zero.
   (a) per-body solve; (b) a phenotype-driven corrective blendshape fitted on a few
   training bodies and validated on held-out bodies. Reports displacement, the region
   size and the B2A change in tolerance units.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

sys.path.insert(0, str(Path(__file__).resolve().parent))
import morph_probe_lib as L  # noqa: E402

EPS = 3e-4  # separation margin, m
SIDES = ("L", "R")


# ---------------------------------------------------------------------------- harmonic separation
def laplacian(faces: np.ndarray, n: int) -> sp.csr_matrix:
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    e = np.unique(np.sort(e, axis=1), axis=0)
    a = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    a = ((a + a.T) > 0).astype(float).tocsr()
    return (sp.diags(np.asarray(a.sum(1)).ravel()) - a).tocsr()


def harmonic(lap: sp.csr_matrix, region: np.ndarray, fixed: dict[int, np.ndarray], n: int) -> np.ndarray:
    """Displacement d: d = fixed values on `fixed`, 0 outside `region`, harmonic (uniform Laplacian) elsewhere."""
    d = np.zeros((n, 3))
    cidx = np.array(sorted(fixed), dtype=np.int64)
    if len(cidx):
        d[cidx] = np.array([fixed[i] for i in cidx])
    free = np.setdiff1d(region, cidx)
    if len(free):
        lff = lap[free][:, free].tocsc()
        rhs = -(lap[free] @ d)
        solve = spla.factorized(lff)
        d[free] = np.stack([solve(rhs[:, k]) for k in range(3)], 1)
    return d


# ---------------------------------------------------------------------------- toes
class Toes:
    def __init__(self, pm: L.ProbeModel):
        self.pm = pm
        self.foot = {s: pm.vertex_set(rf"(foot|toe\d-\d)\.{s}") for s in SIDES}
        self.foot_tris = {s: pm.tris_within(self.foot[s]) for s in SIDES}
        self.toe = {(s, k): pm.vertex_set(rf"toe{k}-\d\.{s}") for s in SIDES for k in range(1, 6)}
        self.toe_tris = {key: pm.tris_within(v) for key, v in self.toe.items()}
        self.lap = laplacian(pm.faces, pm.n)

    def pairs(self, pos, side):
        t = self.pm.faces[self.foot_tris[side]]
        pr = L.anatomy_qc.self_intersections(pos.astype(np.float32).astype(np.float64), t)
        return self.foot_tris[side][pr] if len(pr) else np.zeros((0, 2), dtype=np.int64)

    def by_toe_pair(self, pairs):
        out = {}
        for a, b in pairs:
            ba = self.pm.dominant_bone[self.pm.faces[a, 0]].split("-")[0]
            bb = self.pm.dominant_bone[self.pm.faces[b, 0]].split("-")[0]
            k = "/".join(sorted((ba, bb)))
            out[k] = out.get(k, 0) + 1
        return dict(sorted(out.items()))

    def depth(self, pos, side, a=4, b=5):
        """Min signed distance (m) of toe-b vertices to the toe-a surface and vice versa (negative = penetration)."""
        vn = L.vertex_normals(pos, self.pm.faces)
        res = {}
        for x, y in ((b, a), (a, b)):
            p = pos[self.toe[(side, x)]]
            sd, q, _ = L.signed_distance_to_surface(p, pos, self.pm.faces, self.toe_tris[(side, y)], vn)
            near = np.linalg.norm(p - q, axis=1) < 5e-3
            res[f"toe{x}_to_toe{y}_min_signed_distance_mm"] = round(float(sd[near].min() * 1000), 3) if near.any() else None
        return res

    def measure(self, pos):
        out = {}
        for s in SIDES:
            pr = self.pairs(pos, s)
            out[s] = {"pairs": int(len(pr)), "by_toe_pair": self.by_toe_pair(pr), **self.depth(pos, s)}
        return out

    def separate(self, pos, max_iter=12):
        """Per-body harmonic separation of toes 4 and 5 (both feet); horizontal displacement only."""
        pm, total = self.pm, np.zeros_like(pos)
        cur = pos.copy()
        it = 0
        for it in range(1, max_iter + 1):
            if all(len(self.pairs(cur, s)) == 0 for s in SIDES) and it > 1:
                it -= 1
                break
            vn = L.vertex_normals(cur, pm.faces)
            fixed, region = {}, []
            for s in SIDES:
                region.append(np.concatenate([self.toe[(s, 4)], self.toe[(s, 5)]]))
                for x, y in ((5, 4), (4, 5)):
                    vid = self.toe[(s, x)]
                    sd, q, nrm = L.signed_distance_to_surface(cur[vid], cur, pm.faces, self.toe_tris[(s, y)], vn)
                    hit = (sd < EPS) & (np.linalg.norm(cur[vid] - q, axis=1) < 4e-3)
                    for i in np.flatnonzero(hit):
                        v = (EPS - sd[i]) * 0.5 * nrm[i] * 1.2
                        v[1] = 0.0
                        fixed[int(vid[i])] = fixed.get(int(vid[i]), 0) + v
            if not fixed:
                break
            d = harmonic(self.lap, np.concatenate(region), fixed, pm.n)
            cur = cur + d
            total += d
        return total, it


# ---------------------------------------------------------------------------- lips
class Mouth:
    def __init__(self, pm: L.ProbeModel):
        self.pm = pm
        z = pm.ungrounded(L.body())
        moved = np.zeros(pm.n, dtype=bool)
        for lbl in pm.labels:
            if lbl.startswith("mouth-"):
                for sgn in (-1.0, 1.0):
                    moved |= np.linalg.norm(pm.ungrounded(L.body(), lc={lbl: sgn}) - z, axis=1) > 1e-4
        self.verts = np.flatnonzero(moved & pm.body_mask)
        self.tris = pm.tris_within(self.verts)
        from anny.face_segmentation import get_face_segmentation_mask

        self.cavity = get_face_segmentation_mask(pm.model, ["mouth_cavity"])
        self.lap = laplacian(pm.faces, pm.n)

    def pairs(self, pos):
        t = self.pm.faces[self.tris]
        pr = L.anatomy_qc.self_intersections(pos.astype(np.float32).astype(np.float64), t)
        return self.tris[pr] if len(pr) else np.zeros((0, 2), dtype=np.int64)

    def pair_depths(self, pos, pairs):
        """Pair-plane penetration depth: for each pair, min over the two triangles of the deepest vertex behind the other's plane."""
        f = self.pm.faces
        out = []
        for a, b in pairs:
            ds = []
            for x, y in ((a, b), (b, a)):
                ty = pos[f[y]]
                n = np.cross(ty[1] - ty[0], ty[2] - ty[0])
                n /= max(np.linalg.norm(n), 1e-30)
                sd = (pos[f[x]] - ty[0]) @ n
                ds.append(max(0.0, -sd.min()))
            out.append(min(ds))
        return np.array(out)

    def measure(self, pos):
        pr = self.pairs(pos)
        if not len(pr):
            return {"pairs": 0, "max_depth_mm": 0.0, "surfaces": {}}
        dep = self.pair_depths(pos, pr)
        cav = self.cavity[pr]
        kinds = {"skin/skin": int((~cav[:, 0] & ~cav[:, 1]).sum()), "skin/cavity": int((cav[:, 0] ^ cav[:, 1]).sum()),
                 "cavity/cavity": int((cav[:, 0] & cav[:, 1]).sum())}
        cen = pos[self.pm.faces[pr.ravel()]].mean(1)
        return {"pairs": int(len(pr)), "max_depth_mm": round(float(dep.max() * 1000), 3), "surfaces": kinds,
                "x_range_mm": [round(float(cen[:, 0].min() * 1000), 1), round(float(cen[:, 0].max() * 1000), 1)]}

    def separate(self, pos, max_iter=15):
        pm, f = self.pm, self.pm.faces
        cur, total = pos.copy(), np.zeros_like(pos)
        it = 0
        for it in range(1, max_iter + 1):
            pr = self.pairs(cur)
            if not len(pr):
                it -= 1
                break
            push: dict[int, list] = {}
            depth = self.pair_depths(cur, pr)
            for (a, b), dp in zip(pr, depth):
                for x, y in ((a, b), (b, a)):
                    ty = cur[f[y]]
                    n = np.cross(ty[1] - ty[0], ty[2] - ty[0])
                    n /= max(np.linalg.norm(n), 1e-30)
                    sd = (cur[f[x]] - ty[0]) @ n
                    for k in range(3):
                        if sd[k] < 0:  # behind the other triangle's plane: push by half the pair depth + margin
                            push.setdefault(int(f[x, k]), []).append(0.5 * (EPS + dp) * n)
            # one target per vertex: the mean direction, with the largest requested magnitude
            push = {v: (np.mean(vs, 0) / max(np.linalg.norm(np.mean(vs, 0)), 1e-30)) * max(np.linalg.norm(u) for u in vs)
                    for v, vs in push.items()}
            d = harmonic(self.lap, self.verts, push, pm.n)
            cur = cur + d
            total += d
        return total, it


# ---------------------------------------------------------------------------- drivers (Anny's own interpolation weights)
def w_old(age_years):
    a, _ = L.anny_backend.AnnyBackend.age_years_to_anny(age_years)
    return float(np.clip((a - 2 / 3) * 3, 0, 1))


def lip_driver(b: L.Body) -> float:
    """Weight of the male x old x minheight macro targets: (1 - sex) * w_old(age) * (1 - height)."""
    return (1 - b.sex_morph) * w_old(b.age_years) * (1 - b.height)


def b2a_change(pm, names, tol, a, b):
    va, vb = pm.b2a(a, names), pm.b2a(b, names)
    return round(float(np.nanmax(np.abs(vb - va) / tol)), 4)


def fitted_bodies():
    """Controls of the v0.2A authored fits that export a GLB (their resolved specs)."""
    out = {}
    for p in sorted((L.REPO / "artifacts/v0.2A/fits/authored").glob("*/*.spec.json")):
        spec = L.load_spec(p)
        out[spec.character_id] = spec.body
    return out


def main(out_dir: str) -> int:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    pm = L.ProbeModel()
    names, tol = L.b2a_targets()
    rep: dict = {"anny": "0.6.2", "probe_model": {"local_changes": "all", "facial_actions": L.PROBE_FACIAL_ACTIONS,
                                                   "rig": "anny", "topology": "anny"}}
    rep["probe_model"]["rest_bit_identical_to_production_at_zero"] = bool(
        np.array_equal(pm.rest(L.body()), pm.rest(L.body(), production=True)))
    v01b = L.v01b_bodies()
    fits = fitted_bodies()

    # ------------------------------------------------------------------ toes
    toes = Toes(pm)
    t0 = time.perf_counter()
    s_grid = [0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0]
    sweep = {}
    P = {s: pm.rest(L.body(sex=s)) for s in s_grid}
    for s in s_grid:
        sweep[f"{s:.3f}"] = toes.measure(P[s])
    U = {s: pm.ungrounded(L.body(sex=s)) for s in s_grid}  # grounding (min Y) is not affine; test before it
    affine = max(float(np.abs(U[s] - ((1 - s) * U[0.0] + s * U[1.0])).max()) for s in s_grid)
    rep["toes"] = {
        "segmentation": "dominant skinning bone of each vertex (toe4-*, toe5-*, foot.*); detector = anatomy_qc.self_intersections on the foot triangles",
        "toe_vertex_counts": {f"{s}.toe{k}": int(len(toes.toe[(s, k)])) for s in SIDES for k in (3, 4, 5)},
        "sex_morph_sweep_age30_others05": sweep,
        "rest_vertices_affine_in_sex_morph_max_dev_m": affine,
        "bodies": {cid: toes.measure(pm.rest(b)) for cid, b in {**v01b, **fits}.items()},
    }
    # other controls at sex 1
    extra = {}
    for name, b in {"sex1_h0.2": L.body(sex=1, height=0.2), "sex1_h0.8": L.body(sex=1, height=0.8),
                    "sex1_age80": L.body(sex=1, age=80), "sex1_muscle0.1": L.body(sex=1, muscle=0.1),
                    "sex1_muscle0.9": L.body(sex=1, muscle=0.9), "sex1_weight0.1": L.body(sex=1, weight=0.1),
                    "sex1_weight0.9": L.body(sex=1, weight=0.9), "sex0_h0.9_w0.9": L.body(sex=0, height=0.9, weight=0.9)}.items():
        extra[name] = toes.measure(pm.rest(b))
    rep["toes"]["other_controls"] = extra

    # per-body separation
    per_body = {}
    train = {f"sex{s}": L.body(sex=s) for s in (0.25, 0.5, 0.75, 1.0)}
    held = {**{f"sex{s}": L.body(sex=s) for s in (0.125, 0.375, 0.625, 0.875)},
            **{cid: b for cid, b in {**v01b, **fits}.items() if b.sex_morph > 0},
            "sex1_h0.8": L.body(sex=1, height=0.8), "sex1_h0.2": L.body(sex=1, height=0.2),
            "sex1_age80": L.body(sex=1, age=80), "sex1_weight0.9": L.body(sex=1, weight=0.9),
            "sex1_muscle0.9": L.body(sex=1, muscle=0.9)}
    fields = {}
    for name, b in {**train, **{k: v for k, v in held.items() if k in v01b}}.items():
        pos = pm.rest(b)
        d, it = toes.separate(pos)
        after = pos + d
        mag = np.linalg.norm(d, axis=1)
        per_body[name] = {"before": toes.measure(pos), "after": toes.measure(after), "iterations": it,
                          "max_displacement_mm": round(float(mag.max() * 1000), 3),
                          "vertices_moved_gt_0.05mm": int((mag > 5e-5).sum()),
                          "max_b2a_change_in_tolerances": b2a_change(pm, names, tol, pos, after)}
        if name in train:
            fields[b.sex_morph] = d
    # phenotype-driven corrective: D(s) = s*C1 + 4s(1-s)*C2, least squares per coordinate over training sexes
    S = np.array(sorted(fields))
    G = np.stack([S, 4 * S * (1 - S)], 1)
    D = np.stack([fields[s] for s in S])  # (k, n, 3)
    C = np.linalg.lstsq(G, D.reshape(len(S), -1), rcond=None)[0].reshape(2, pm.n, 3)

    def corrective(b):
        s = b.sex_morph
        return s * C[0] + 4 * s * (1 - s) * C[1]

    validated = {}
    for name, b in held.items():
        pos = pm.rest(b)
        after = pos + corrective(b)
        m_after = toes.measure(after)
        validated[name] = {"sex_morph": b.sex_morph, "pairs_before": {s: toes.measure(pos)[s]["pairs"] for s in SIDES},
                           "pairs_after": {s: m_after[s]["pairs"] for s in SIDES},
                           "min_signed_distance_after_mm": {s: m_after[s]["toe5_to_toe4_min_signed_distance_mm"] for s in SIDES},
                           "max_b2a_change_in_tolerances": b2a_change(pm, names, tol, pos, after)}
    male = pm.rest(L.body(sex=0))
    rep["toes"]["corrective"] = {
        "method": "harmonic separation: Dirichlet targets on toe-4/5 vertices closer than 0.3 mm to (or behind) the other toe's "
                  "surface, pushed along that surface's normal, zero Y; uniform Laplacian on toe-4/5 vertices; zero outside",
        "per_body_solve": per_body,
        "fitted_blendshape": {"model": "D(s) = s*C1 + 4*s*(1-s)*C2 (s = sex_morph = Anny female interpolation weight)",
                              "training": sorted(train), "held_out": validated,
                              "max_corrective_mm": round(float(np.linalg.norm(C, axis=2).max() * 1000), 3),
                              "male_body_bit_identical": bool(np.array_equal(male + corrective(L.body(sex=0)), male)),
                              "support_vertices": int((np.linalg.norm(C, axis=2).max(0) > 5e-5).sum())},
    }
    rep["toes"]["seconds"] = round(time.perf_counter() - t0, 1)
    print("toes done", rep["toes"]["seconds"], flush=True)

    # ------------------------------------------------------------------ lips
    t0 = time.perf_counter()
    mouth = Mouth(pm)
    b05 = v01b["cl-b05-m79-short-slight"]
    full = pm.intersections(pm.rest(b05))
    rep["lips"] = {"region": "body vertices moved > 0.1 mm by any mouth-* local change at +-1 (male, 30 y, controls 0.5)",
                   "region_vertices": int(len(mouth.verts)), "region_triangles": int(len(mouth.tris)),
                   "cavity_segmentation": "anny.face_segmentation 'mouth_cavity' (UV map body_parts_segmentation.png)",
                   "check_full_detector_b05_body_body": int(len(pm.body_body(full)))}
    grid = {}
    for age in (30, 50, 65, 79, 90):
        for h in (0.18, 0.24, 0.30, 0.40, 0.50):
            b = L.Body(age_years=age, sex_morph=0.0, muscle=b05.muscle, weight=b05.weight, height=h,
                       proportions=b05.proportions)
            grid[f"age{age}_h{h:.2f}"] = {"driver": round(lip_driver(b), 4), **mouth.measure(pm.rest(b))}
    default = {}
    for age in (30, 79):
        for h in (0.18, 0.22, 0.24, 0.30):
            b = L.body(age=age, height=h)
            default[f"age{age}_h{h:.2f}"] = {"driver": round(lip_driver(b), 4), **mouth.measure(pm.rest(b))}
    for s in (0.5, 1.0):
        b = L.body(sex=s, height=0.18)
        default[f"sex{s}_age30_h0.18"] = {"driver": round(lip_driver(b), 4), **mouth.measure(pm.rest(b))}
    rep["lips"]["b05_body_age_height_map"] = grid
    rep["lips"]["default_body_map"] = default
    present = [v["driver"] for v in {**grid, **default}.values() if v["pairs"] > 0]
    absent = [v["driver"] for v in {**grid, **default}.values() if v["pairs"] == 0]
    rep["lips"]["driver_separation"] = {"min_driver_where_present": min(present) if present else None,
                                        "max_driver_where_absent": max(absent) if absent else None}
    # expressions
    ex = {}
    bodies = {"male30_default": L.body(), "cl-b05": b05,
              "cl-b05_h0.24": L.Body(79.0, 0.0, b05.muscle, b05.weight, 0.24, b05.proportions),
              "cl-b02": v01b["cl-b02-f26-average"]}
    acts = {"rest": None, "jawOpen0.25": {"jawOpen": 0.25}, "jawOpen0.5": {"jawOpen": 0.5}, "jawOpen1.0": {"jawOpen": 1.0},
            "smile0.5": {"mouthSmileLeft": 0.5, "mouthSmileRight": 0.5}, "smile1.0": {"mouthSmileLeft": 1.0, "mouthSmileRight": 1.0}}
    for bn, b in bodies.items():
        ex[bn] = {an: mouth.measure(pm.rest(b, fa=a)) for an, a in acts.items()}
    rep["lips"]["facial_actions"] = ex

    # correctives on the pinned regression bodies
    lip_fix = {}
    fields_l = {}
    for name, b in {"cl-b05": bodies["cl-b05"], "cl-b05_h0.24": bodies["cl-b05_h0.24"]}.items():
        pos = pm.rest(b)
        d, it = mouth.separate(pos)
        after = pos + d
        mag = np.linalg.norm(d, axis=1)
        lip_fix[name] = {"before": mouth.measure(pos), "after": mouth.measure(after), "iterations": it,
                         "full_detector_body_body_after": int(len(pm.body_body(pm.intersections(after)))),
                         "max_displacement_mm": round(float(mag.max() * 1000), 3),
                         "vertices_moved_gt_0.05mm": int((mag > 5e-5).sum()),
                         "max_b2a_change_in_tolerances": b2a_change(pm, names, tol, pos, after),
                         "after_jawOpen0.5": mouth.measure(pm.rest(b, fa={"jawOpen": 0.5}) + d),
                         "after_smile0.5": mouth.measure(pm.rest(b, fa={"mouthSmileLeft": 0.5, "mouthSmileRight": 0.5}) + d)}
        fields_l[name] = (lip_driver(b), d)
    # phenotype-driven corrective: D = g1*C1 + g2*C2, g1 = (1-sex)(1-height), g2 = g1*w_old, fitted on 4 grid bodies
    def gl(b):
        g1 = (1 - b.sex_morph) * (1 - b.height)
        return np.array([g1, g1 * w_old(b.age_years)])

    def b05like(age, h):
        return L.Body(age_years=age, sex_morph=0.0, muscle=b05.muscle, weight=b05.weight, height=h, proportions=b05.proportions)

    train_l = {"age30_h0.18": b05like(30, 0.18), "age65_h0.24": b05like(65, 0.24), "age90_h0.30": b05like(90, 0.30),
               "age79_h0.18": b05like(79, 0.18)}
    Dl, Gl = [], []
    for name, b in train_l.items():
        d, _ = mouth.separate(pm.rest(b))
        Dl.append(d)
        Gl.append(gl(b))
    Cl = np.linalg.lstsq(np.array(Gl), np.stack(Dl).reshape(len(Dl), -1), rcond=None)[0].reshape(2, pm.n, 3)

    def lip_corrective(b):
        g = gl(b)
        return g[0] * Cl[0] + g[1] * Cl[1]

    held_l = {f"age{a}_h{h:.2f}": b05like(a, h) for a in (30, 50, 65, 79, 90) for h in (0.18, 0.24, 0.30, 0.40)
              if f"age{a}_h{h:.2f}" not in train_l}
    held_l.update({"default_age30_h0.22": L.body(age=30, height=0.22), "default_age79_h0.24": L.body(age=79, height=0.24),
                   "male30_default": L.body(), "cl-b02": v01b["cl-b02-f26-average"],
                   "sex0.5_age79_h0.18": L.Body(79.0, 0.5, 0.5, 0.5, 0.18, 0.5),
                   "age90_h0.05": b05like(90, 0.05), "age18_h0.05": b05like(18, 0.05)})
    val = {}
    for name, b in held_l.items():
        pos = pm.rest(b)
        cor = lip_corrective(b)
        val[name] = {"pairs_before": mouth.measure(pos)["pairs"], "pairs_after": mouth.measure(pos + cor)["pairs"],
                     "full_detector_body_body_after": int(len(pm.body_body(pm.intersections(pos + cor)))),
                     "max_corrective_mm": round(float(np.linalg.norm(cor, axis=1).max() * 1000), 3),
                     "jawOpen0.5_pairs_after": mouth.measure(pm.rest(b, fa={"jawOpen": 0.5}) + cor)["pairs"]}
    rep["lips"]["corrective"] = {
        "method": "harmonic separation in the mouth region: vertices behind (or within 0.3 mm of) the other triangle's plane "
                  "pushed along its normal; uniform Laplacian; zero outside the region",
        "per_body_solve": lip_fix,
        "fitted_blendshape": {"model": "D = g1*C1 + g2*C2 with g1 = (1-sex_morph)*(1-height), g2 = g1*w_old(age) "
                                       "(Anny male, min-height and old interpolation weights)",
                              "training": sorted(train_l), "held_out": val,
                              "support_vertices": int((np.linalg.norm(Cl, axis=2).max(0) > 5e-5).sum())},
    }
    rep["lips"]["seconds"] = round(time.perf_counter() - t0, 1)
    rep["seconds_total"] = round(time.perf_counter() - t_all, 1)
    (out / "defect_correctives.json").write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8", newline="\n")
    _figures(pm, toes, mouth, v01b, corrective, lip_corrective, out)
    print(json.dumps({"toes_sweep": {k: (v["L"]["pairs"], v["L"]["toe5_to_toe4_min_signed_distance_mm"]) for k, v in sweep.items()},
                      "toes_held_out": {k: (v["pairs_before"], v["pairs_after"]) for k, v in validated.items()},
                      "lips_fix": {k: (v["before"], v["after"], v["max_displacement_mm"]) for k, v in lip_fix.items()},
                      "lip_val": {k: (v["pairs_before"], v["pairs_after"], v["max_corrective_mm"]) for k, v in val.items()},
                      "seconds": rep["seconds_total"]}, indent=1))
    return 0


def _figures(pm, toes, mouth, v01b, corrective, lip_corrective, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    f = pm.faces
    # toes: b04 (sex 1) from above, before / after fitted corrective
    b = v01b["cl-b04-f36-athletic"]
    pos = pm.rest(b)
    after = pos + corrective(b)
    centre = pos[toes.toe[("L", 5)]].mean(0) * 0.5 + pos[toes.toe[("L", 4)]].mean(0) * 0.5
    fig, ax = plt.subplots(1, 3, figsize=(12, 4.4))
    for a, p, title in ((ax[0], pos, "cl-b04 rest (red: intersecting)"), (ax[1], after, "with fitted corrective")):
        red = np.zeros(len(f), dtype=bool)
        red[toes.pairs(p, "L").ravel()] = True
        L.draw(a, p, f, centre, 0.035, 0, 89, red=red, title=title)
    L.draw(ax[2], after, f, centre, 0.035, 0, 89, scalar=np.linalg.norm(after - pos, axis=1) * 1000, vmax=3.0,
           title="corrective |d| (0-3 mm)")
    fig.suptitle("CL-B04: left 4th/5th toes from above (probe, not a production asset)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "cl-b04_toes_corrective.png", dpi=110)
    plt.close(fig)
    # lips: b05 before / after per-body field, front and below; jawOpen
    b = v01b["cl-b05-m79-short-slight"]
    pos = pm.rest(b)
    d = lip_corrective(b)
    centre = pos[mouth.verts].mean(0)
    fig, ax = plt.subplots(2, 3, figsize=(12, 8.4))
    for j, (p, title) in enumerate(((pos, "cl-b05 rest"), (pos + d, "with fitted corrective"))):
        red = np.zeros(len(f), dtype=bool)
        red[mouth.pairs(p).ravel()] = True
        L.draw(ax[j, 0], p, f, centre, 0.035, 0, 0, red=red, title=f"{title}: front")
        L.draw(ax[j, 1], p, f, centre, 0.035, 35, -35, red=red, title=f"{title}: left, from below")
    for j, (fa, title) in enumerate((({"jawOpen": 0.5}, "jawOpen 0.5"), ({"mouthSmileLeft": 1.0, "mouthSmileRight": 1.0}, "smile 1.0"))):
        p = pm.rest(b, fa=fa)
        red = np.zeros(len(f), dtype=bool)
        red[mouth.pairs(p).ravel()] = True
        L.draw(ax[j, 2], p, f, centre, 0.035, 25, 0, red=red, title=f"cl-b05 {title} (no corrective)")
    fig.suptitle("CL-B03: lip commissures (red: intersecting triangles); probe, not a production asset", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "cl-b03_lips_corrective.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    sys.exit(main(sys.argv[1]))
