"""What the Anny 0.6.2 controls can and cannot do for the Morphology Engine (v0.2B investigation).

  uv run python tools/probes/morphology_capacity.py OUT_DIR

Evaluation only: NOT the Morphology Engine. Writes OUT_DIR/morphology_capacity.json and
two PNGs. Same rig/topology as production; the probe model adds every local change.

1. Face capacity. Head shape distance = RMS vertex residual after similarity Procrustes
   (translation, rotation, scale removed) over the vertices whose dominant bone is `head`,
   in mm. Compared: each macro control at its extremes, the six v0.1B faces pairwise, every
   facial local change at +-1, the three fixed "race" macro blends (phenotypes="all"), and six
   authored facial presets on one body. Plus the rank of the facial local-change basis,
   near-duplicate labels and whether a local change is the same absolute delta on every body.
2. Coupling with B2A. Change of the 26 v0.2A measurements per local change (+-0.5), in
   tolerance units, on two bodies.
3. Same anthropometry, different morphology. A semantic intent (local changes) is applied
   and compensated by a bounded least-squares step over body local changes so that the 26
   measurements stay within tolerance; reports the residual morphology that survives.
4. Asymmetry. Mirror map of the topology, asymmetry of the current bodies, the 31 MPFB2
   `asym-*` targets (CC0, not exposed by Anny) and the left/right local changes.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import lsq_linear

sys.path.insert(0, str(Path(__file__).resolve().parent))
import morph_probe_lib as L  # noqa: E402

FACE_GROUPS = ("nose", "mouth", "eye", "ear", "chin", "cheek", "forehead", "eyebrows")
BODY_PREFIXES = ("torso", "hip", "stomach", "buttocks", "pelvis", "upperarm", "lowerarm", "upperleg", "lowerleg",
                 "leg", "upperlegs", "lowerlegs", "breast", "measure", "hand", "foot", "neck", "bulge", "nipple")

# Authored presets: a capacity demonstration with the existing controls, NOT a population prior.
PRESETS = {
    "p1_long_narrow": {"chin-height-incr": 0.6, "chin-width-incr": -0.5, "l-cheek-bones-incr": -0.3, "r-cheek-bones-incr": -0.3,
                       "nose-scale-vert-incr": 0.5, "forehead-scale-vert-incr": 0.4},
    "p2_broad_jaw": {"chin-width-incr": 0.7, "chin-prominent-incr": 0.6, "l-cheek-bones-incr": 0.4, "r-cheek-bones-incr": 0.4,
                     "nose-width1-incr": 0.3, "eyebrows-angle-up": -0.3},
    "p3_aquiline": {"nose-hump-incr": 0.8, "nose-scale-vert-incr": 0.3, "nose-point-width-incr": -0.4, "nose-trans-forward": 0.3,
                    "l-cheek-volume-incr": -0.4, "r-cheek-volume-incr": -0.4, "chin-prominent-incr": 0.3},
    "p4_deep_set_eyes": {"forehead-trans-forward": 0.5, "eyebrows-trans-forward": 0.5, "l-eye-push1-out": -0.5,
                         "r-eye-push1-out": -0.5, "nose-scale-vert-incr": -0.4, "nose-point-up": 0.4, "chin-prominent-incr": -0.3},
    "p5_full_face": {"head-fat-incr": 0.6, "l-cheek-volume-incr": 0.4, "r-cheek-volume-incr": 0.4, "chin-width-incr": 0.4,
                     "nose-flaring-incr": 0.4, "neck-double-incr": 0.3},
    "p6_ears_wide_nose_thin_lips": {"l-ear-flap-incr": 0.7, "r-ear-flap-incr": 0.7, "l-ear-scale-incr": 0.3, "r-ear-scale-incr": 0.3,
                                    "nose-width2-incr": 0.5, "nose-nostrils-width-incr": 0.4, "mouth-upperlip-height-incr": -0.4,
                                    "mouth-lowerlip-height-incr": -0.4},
}
INTENTS = {
    "upper_body_musculature": {"torso-muscle-pectoral-incr": 0.7, "torso-muscle-dorsi-incr": 0.7, "l-upperarm-muscle-incr": 0.7,
                               "r-upperarm-muscle-incr": 0.7, "l-upperarm-shoulder-muscle-incr": 0.6,
                               "r-upperarm-shoulder-muscle-incr": 0.6, "l-lowerarm-muscle-incr": 0.6, "r-lowerarm-muscle-incr": 0.6},
    "fat_abdominal_to_gluteofemoral": {"stomach-pregnant-incr": -0.5, "buttocks-volume-incr": 0.6, "l-upperleg-fat-incr": 0.6,
                                       "r-upperleg-fat-incr": 0.6, "hip-scale-horiz-incr": 0.3},
}


def group_of(label: str) -> str:
    parts = re.split(r"[-_]", label)
    return parts[1] if parts[0] in ("l", "r") and len(parts) > 1 else parts[0]


def rms_mm(a, b):
    return float(np.sqrt(((a - b) ** 2).sum(1).mean()) * 1000)


def main(out_dir: str) -> int:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    pm = L.ProbeModel()
    names, tol = L.b2a_targets()
    v01b = L.v01b_bodies()
    H = pm.vertex_set("head")
    ref_b = L.body()
    ref = pm.rest(ref_b)
    rep: dict = {"anny": "0.6.2", "head_vertices": int(len(H)),
                 "shape_distance": "RMS residual (mm) after similarity Procrustes over head-dominant vertices; "
                                   "scale = size ratio (centroid size)"}

    def shape(a, b):
        r, s = L.procrustes(a[H], b[H])
        return {"shape_rms_mm": round(r * 1000, 3), "scale": round(s, 4)}

    # ------------------------------------------------------------------ 1. faces
    t0 = time.perf_counter()
    macro = {}
    for ctl, lo, hi in (("sex_morph", 0.0, 1.0), ("age_years", 18.0, 90.0), ("muscle", 0.0, 1.0), ("weight", 0.0, 1.0),
                        ("height", 0.0, 1.0), ("proportions", 0.0, 1.0)):
        key = {"sex_morph": "sex", "age_years": "age"}.get(ctl, ctl)
        a, b = pm.rest(L.body(**{key: lo})), pm.rest(L.body(**{key: hi}))
        sa, sb = pm.b2a(a, ["stature"])[0], pm.b2a(b, ["stature"])[0]
        e = shape(a, b)
        e["stature_ratio"] = round(float(sb / sa), 4)
        # allometry: head size grows as stature^k; k = 1 is isometric scaling of the head
        e["head_to_stature_exponent"] = (round(float(np.log(e["scale"]) / np.log(sb / sa)), 3)
                                         if abs(sb / sa - 1) > 0.02 else None)
        macro[f"{ctl}:{lo}->{hi}"] = e
    rep["face_macro_controls"] = macro
    ids = sorted(v01b)
    P6 = {c: pm.rest(v01b[c]) for c in ids}
    pair = {f"{a}|{b}": shape(P6[a], P6[b])["shape_rms_mm"] for i, a in enumerate(ids) for b in ids[i + 1:]}
    rep["face_v01b_pairwise"] = {"pairs": pair, "min": min(pair.values()), "max": max(pair.values()),
                                 "mean": round(float(np.mean(list(pair.values()))), 3)}

    # facial local changes: effects, support regions, basis rank, redundancy, body independence
    z = pm.ungrounded(ref_b)
    facial = [lbl for lbl in pm.labels if group_of(lbl) in FACE_GROUPS + ("head",)]
    deltas, rows, eff = {}, [], {}
    for lbl in facial:
        e = {}
        for sgn in (-1.0, 1.0):
            d = pm.ungrounded(ref_b, lc={lbl: sgn}) - z
            deltas[(lbl, sgn)] = d
            rows.append(d[H].ravel())
            r, s = L.procrustes(z[H], (z + d)[H])
            e["plus" if sgn > 0 else "minus"] = {"max_mm": round(float(np.linalg.norm(d, axis=1).max() * 1000), 2),
                                                 "shape_rms_mm": round(r * 1000, 3)}
        eff[lbl] = e
    R = np.array(rows)
    sv = np.linalg.svd(R, compute_uv=False)
    en = np.cumsum(sv ** 2) / (sv ** 2).sum()
    Rn = R / np.maximum(np.linalg.norm(R, axis=1, keepdims=True), 1e-30)
    cos = Rn @ Rn.T
    keys = [(lbl, s) for lbl in facial for s in (-1.0, 1.0)]
    dup = []
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            if keys[i][0] != keys[j][0] and abs(cos[i, j]) > 0.95:
                dup.append([f"{keys[i][0]}{'+' if keys[i][1] > 0 else '-'}", f"{keys[j][0]}{'+' if keys[j][1] > 0 else '-'}",
                            round(float(cos[i, j]), 3)])
    # regions from the support of each facial group
    disp = {g: np.zeros(pm.n) for g in FACE_GROUPS}
    for (lbl, _), d in deltas.items():
        g = group_of(lbl)
        if g in disp:
            disp[g] = np.maximum(disp[g], np.linalg.norm(d, axis=1))
    stack = np.stack([disp[g] for g in FACE_GROUPS])
    region = np.where(stack.max(0) > 5e-4, stack.argmax(0), -1)
    regions = {g: np.flatnonzero((region == i) & pm.body_mask) for i, g in enumerate(FACE_GROUPS)}
    # same absolute delta on every body?
    indep = {}
    for lbl in ("nose-scale-horiz-incr", "chin-prominent-incr", "l-ear-flap-incr"):
        ds = [pm.ungrounded(b, lc={lbl: 1.0}) - pm.ungrounded(b) for b in (ref_b, v01b["cl-b05-m79-short-slight"],
                                                                          v01b["cl-b02-f26-average"])]
        indep[lbl] = round(float(max(np.abs(ds[0] - d).max() for d in ds[1:])), 12)
    rep["face_local_changes"] = {
        "labels": len(facial), "groups": {g: sum(group_of(x) == g for x in facial) for g in FACE_GROUPS + ("head",)},
        "effects_at_pm1": eff,
        "basis": {"one_sided_vectors": int(len(R)), "rank_tol_1e-9": int((sv > sv[0] * 1e-9).sum()),
                  "components_for_90_95_99_percent_energy": [int(np.searchsorted(en, q) + 1) for q in (0.9, 0.95, 0.99)]},
        "near_duplicates_abs_cos_gt_0.95": dup,
        "region_vertex_counts": {g: int(len(v)) for g, v in regions.items()},
        "same_absolute_delta_on_every_body_max_dev_m": indep,
    }
    # race macro blends (fixed at 1/3 each in production)
    try:
        pa = L.ProbeModel(phenotypes="all")
        eq = float(np.abs(pa.rest(ref_b, extra={"african": 0.5, "asian": 0.5, "caucasian": 0.5, "cupsize": 0.5, "firmness": 0.5})
                          - ref).max())
        race = {"default_equals_all_at_equal_weights_max_dev_m": eq, "build_s": round(pa.build_s, 2)}
        neutral = pa.rest(ref_b, extra={"african": 0.5, "asian": 0.5, "caucasian": 0.5})
        for k in ("african", "asian", "caucasian"):
            w = {x: (1.0 if x == k else 0.0) for x in ("african", "asian", "caucasian")}
            p = pa.rest(ref_b, extra=w)
            race[f"{k}=1_vs_equal_blend"] = {**shape(neutral, p),
                                             "max_b2a_change_in_tolerances": round(float(np.nanmax(np.abs(
                                                 pa.b2a(p, names) - pa.b2a(neutral, names)) / tol)), 2)}
        rep["face_race_macro_blends"] = race
        del pa
    except Exception as exc:  # recorded, not hidden
        rep["face_race_macro_blends"] = {"error": repr(exc)}

    # authored presets on one body
    base_bb = len(pm.body_body(pm.intersections(ref)))
    pres_pos, pres = {}, {}
    vb = pm.b2a(ref, names)
    for name, lc in PRESETS.items():
        p = pm.rest(ref_b, lc=lc)
        pres_pos[name] = p
        bb = len(pm.body_body(pm.intersections(p)))
        pres[name] = {"controls": lc, **shape(ref, p), "body_body_pairs_delta": bb - base_bb,
                      "max_b2a_change_in_tolerances": round(float(np.nanmax(np.abs(pm.b2a(p, names) - vb) / tol)), 3),
                      "regional_rms_mm_no_alignment": {g: round(rms_mm(ref[v], p[v]), 2) for g, v in regions.items() if len(v)}}
    pn = sorted(pres_pos)
    pp = {f"{a}|{b}": shape(pres_pos[a], pres_pos[b])["shape_rms_mm"] for i, a in enumerate(pn) for b in pn[i + 1:]}
    rep["face_presets_on_male30"] = {"presets": pres, "pairwise": {"min": min(pp.values()), "max": max(pp.values()),
                                                                   "mean": round(float(np.mean(list(pp.values()))), 3)}}
    rep["face_seconds"] = round(time.perf_counter() - t0, 1)
    print("faces", rep["face_seconds"], flush=True)

    # ------------------------------------------------------------------ 2. coupling with B2A
    t0 = time.perf_counter()
    coupling = {}
    for cid in ("cl-b01-m22-lean-tall", "cl-b02-f26-average"):
        b = v01b[cid]
        p0 = pm.rest(b)
        m0 = pm.b2a(p0, names)
        rows = {}
        for lbl in pm.labels:
            e = {}
            for sgn in (-0.5, 0.5):
                r = (pm.b2a(pm.rest(b, lc={lbl: sgn}), names) - m0) / tol
                k = int(np.nanargmax(np.abs(r)))
                e["plus" if sgn > 0 else "minus"] = [round(float(abs(r[k])), 3), names[k]]
            rows[lbl] = e
        coupling[cid] = rows
    summary = {}
    for cid, rows in coupling.items():
        cls = {"neutral_lt_0.1": [], "weak_0.1_to_1": [], "coupled_ge_1": []}
        for lbl, e in rows.items():
            m = max(e["plus"][0], e["minus"][0])
            cls["neutral_lt_0.1" if m < 0.1 else "weak_0.1_to_1" if m < 1 else "coupled_ge_1"].append(lbl)
        summary[cid] = {k: len(v) for k, v in cls.items()}
        summary[cid]["facial_coupled_ge_1"] = sorted(x for x in cls["coupled_ge_1"] if group_of(x) in FACE_GROUPS + ("head",))
        summary[cid]["body_neutral_lt_0.1"] = sorted(x for x in cls["neutral_lt_0.1"] if group_of(x) in BODY_PREFIXES)
    rep["b2a_coupling"] = {"unit": "max over the 26 measurements of |change| / default tolerance, at local change +-0.5",
                           "summary": summary, "per_label": coupling, "seconds": round(time.perf_counter() - t0, 1)}
    print("coupling", rep["b2a_coupling"]["seconds"], flush=True)

    # ------------------------------------------------------------------ 3. same anthropometry, different morphology
    t0 = time.perf_counter()
    body_labels = [x for x in pm.labels if group_of(x) in BODY_PREFIXES and not x.startswith(("nipple", "bulge"))]
    same = {}
    demo_pos = {}
    for cid in ("cl-b02-f26-average", "cl-b03-m47-heavy"):
        b = v01b[cid]
        p0 = pm.rest(b)
        target = pm.b2a(p0, names)
        bb0 = len(pm.body_body(pm.intersections(p0)))
        for iname, intent in INTENTS.items():
            ev = 0
            # one-sided columns: (label, side); intent labels may only keep their own side
            cols = [(x, s) for x in body_labels for s in (1.0, -1.0) if not (x in intent and np.sign(intent[x]) != s)]

            def coeffs(c):
                lc = {}
                for (x, s), v in zip(cols, c):
                    if v > 0:
                        lc[x] = lc.get(x, 0.0) + s * v
                return lc

            c_int = np.array([abs(intent[x]) if x in intent else 0.0 for (x, s) in cols])
            p_int = pm.rest(b, lc=coeffs(c_int))
            r_int = (pm.b2a(p_int, names) - target) / tol
            ev += 1
            h = 0.1
            J = np.zeros((len(names), len(cols)))
            m_int = pm.b2a(p_int, names)
            for j in range(len(cols)):
                c = c_int.copy()
                c[j] += h if c[j] + h <= 1 else -h
                J[:, j] = (pm.b2a(pm.rest(b, lc=coeffs(c)), names) - m_int) / tol / (c[j] - c_int[j])
                ev += 1
            alphas = (30.0, 100.0, 300.0, 1000.0, 3000.0, 1e4, 1e4, 1e4, 1e4, 1e4)
            c = c_int.copy()
            r = r_int.copy()
            hist = []
            ub = np.ones(len(cols))
            sides = {}
            for k, (x, _) in enumerate(cols):
                sides.setdefault(x, []).append(k)
            for it, alpha in enumerate(alphas):
                # minimise ||alpha (r + J dc)||^2 + ||c + dc - c_int||^2, 0 <= c + dc <= ub
                # A label may not use both of its one-sided columns: after a solve, the smaller side of a
                # conflicting label is closed (ub = 0) and the step is solved again before evaluating.
                base_c = c.copy()
                for _ in range(5):
                    A = np.vstack([alpha * J, np.eye(len(cols))])
                    rhs = np.concatenate([-alpha * r, c_int - base_c])
                    lo_b = -base_c
                    hi_b = np.maximum(ub - base_c, lo_b + 1e-12)
                    sol = lsq_linear(A, rhs, bounds=(lo_b, hi_b), method="bvls")
                    c = np.clip(base_c + sol.x, 0, ub)
                    conflict = False
                    for ii in sides.values():
                        if len(ii) == 2 and c[ii[0]] > 1e-9 and c[ii[1]] > 1e-9:
                            small = ii[int(np.argmin(c[ii]))]
                            ub[small] = 0.0
                            conflict = True
                    if not conflict:
                        break
                c = np.minimum(c, ub)
                p = pm.rest(b, lc=coeffs(c))
                r_new = (pm.b2a(p, names) - target) / tol
                ev += 1
                # Broyden rank-1 update: the measurements are mildly nonlinear in the coefficients
                step = c - base_c
                if step @ step > 0:
                    J += np.outer(np.nan_to_num(r_new - r) - J @ step, step) / (step @ step)
                r = r_new
                hist.append(round(float(np.nanmax(np.abs(r))), 3))
                if np.nanmax(np.abs(r)) < 0.5:
                    break
            mag = np.linalg.norm(p - p0, axis=1)
            mag_int = np.linalg.norm(p_int - p0, axis=1)
            dc = c - c_int
            used = sorted(((cols[k][0] + ("+" if cols[k][1] > 0 else "-"), round(float(dc[k]), 3))
                           for k in np.flatnonzero(np.abs(dc) > 0.01)), key=lambda x: -abs(x[1]))
            kept = {x: round(float(sum(c[k] * cols[k][1] for k in range(len(cols)) if cols[k][0] == x)), 3) for x in intent}
            same[f"{cid}:{iname}"] = {
                "intent": intent, "intent_kept_after_compensation": kept,
                "intent_only_max_abs_residual_tol": round(float(np.nanmax(np.abs(r_int))), 3),
                "intent_only_worst_measure": names[int(np.nanargmax(np.abs(r_int)))],
                "compensated_max_abs_residual_tol_by_iteration": hist,
                "final_worst_measures_tol": [[names[k], round(float(r[k]), 3)] for k in np.argsort(-np.abs(np.nan_to_num(r)))[:4]],
                "compensators_used": used[:12], "compensators_count": len(used),
                "displacement_vs_original_mm": {"rms": round(float(np.sqrt((mag ** 2).mean()) * 1000), 2),
                                                "p95": round(float(np.percentile(mag, 95) * 1000), 2),
                                                "max": round(float(mag.max() * 1000), 2),
                                                "vertices_gt_2mm": int((mag > 2e-3).sum())},
                "intent_only_displacement_max_mm": round(float(mag_int.max() * 1000), 2),
                "body_body_pairs": {"original": bb0, "final": int(len(pm.body_body(pm.intersections(p))))},
                "evaluations": ev,
            }
            demo_pos[f"{cid}:{iname}"] = (p0, p)
    rep["same_anthropometry"] = {"method": "one-sided local-change coefficients; finite-difference Jacobian of the 26 B2A "
                                           "measurements (step 0.1, tolerance units) at the intent; bounded least squares "
                                           "(BVLS) keeping the coefficients close to the intent with weight 1 and the residuals with "
                                           "weight 30 -> 1e4 (continuation, then constant; one Gauss-Newton step each with a Broyden update of the Jacobian); macro controls unchanged",
                                 "cases": same, "seconds": round(time.perf_counter() - t0, 1)}
    print("same", rep["same_anthropometry"]["seconds"], flush=True)

    # ------------------------------------------------------------------ 4. asymmetry
    t0 = time.perf_counter()
    mp, err = L.mirror_map(ref, pm.body_mask)
    bm = np.flatnonzero(pm.body_mask)
    asym_bodies = {}
    for cid, p in P6.items():
        a = np.linalg.norm(p[bm] - p[mp[bm]] * np.array([-1, 1, 1]), axis=1)
        asym_bodies[cid] = {"max_mm": round(float(a.max() * 1000), 4), "rms_mm": round(float(np.sqrt((a ** 2).mean()) * 1000), 4)}
    root = Path(L.anny_backend._import_anny()[0].__file__).parent / "data/mpfb2/targets/asym"
    files = sorted(f.name for f in root.glob("*.target.gz"))
    asym = {}
    for fname in files:
        d = pm.target_delta(f"asym/{fname}")
        mag = np.linalg.norm(d, axis=1)
        moved = np.flatnonzero(mag > 1e-4)
        p = ref + d
        bb = len(pm.body_body(pm.intersections(p)))
        bones = {}
        for v in moved:
            bones[pm.dominant_bone[v]] = bones.get(pm.dominant_bone[v], 0) + 1
        dm = np.zeros_like(d)
        dm[bm] = d[mp[bm]] * np.array([-1, 1, 1])
        anti = float(np.linalg.norm((d - dm) / 2) ** 2 / max(np.linalg.norm(d) ** 2, 1e-30))
        asym[fname.replace(".target.gz", "")] = {"max_mm": round(float(mag.max() * 1000), 2), "vertices_moved": int(len(moved)),
                                                 "antisymmetric_energy_fraction": round(anti, 4),
                                                 "mean_x_of_moved_m": round(float(ref[moved, 0].mean()), 4) if len(moved) else None,
                                                 "body_body_pairs_delta_at_1": bb - base_bb,
                                                 "dominant_bones": dict(sorted(bones.items(), key=lambda x: -x[1])[:3])}
    # are -l and -r mirror images?
    mirror_check = {}
    for k in asym:
        if k.endswith("-l") and k[:-2] + "-r" in asym:
            dl = pm.target_delta(f"asym/{k}.target.gz")
            dr = pm.target_delta(f"asym/{k[:-2]}-r.target.gz")
            # mirror dl: vertex v moves like m(v) mirrored
            dlm = np.zeros_like(dl)
            dlm[bm] = dl[mp[bm]] * np.array([-1, 1, 1])
            mirror_check[k[:-2]] = round(float(np.linalg.norm(dlm - dr) / max(np.linalg.norm(dr), 1e-30)), 4)
    lr = [x for x in pm.labels if x.startswith(("l-", "r-"))]
    rep["asymmetry"] = {
        "mirror_map_error_mm": {"max": round(float(np.nanmax(err) * 1000), 4), "p99": round(float(np.nanpercentile(err, 99) * 1000), 4),
                                "share_lt_0.01mm": round(float((err[bm] < 1e-5).mean()), 4)},
        "v01b_bodies_mirror_asymmetry": asym_bodies,
        "mpfb2_asym_targets": {"files": len(files), "per_target": asym,
                               "left_right_mirror_relative_error": mirror_check},
        "left_right_local_changes": {"count": len(lr), "groups": sorted({group_of(x) for x in lr})},
        "seconds": round(time.perf_counter() - t0, 1),
    }
    rep["seconds_total"] = round(time.perf_counter() - t_all, 1)
    (out / "morphology_capacity.json").write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8", newline="\n")
    _figures(pm, P6, ref, pres_pos, demo_pos, out)
    print(json.dumps({k: rep[k] for k in ("face_macro_controls", "face_race_macro_blends")}, indent=1))
    print(json.dumps({"v01b": rep["face_v01b_pairwise"]["mean"], "presets": rep["face_presets_on_male30"]["pairwise"],
                      "basis": rep["face_local_changes"]["basis"], "dups": len(rep["face_local_changes"]["near_duplicates_abs_cos_gt_0.95"]),
                      "indep": rep["face_local_changes"]["same_absolute_delta_on_every_body_max_dev_m"],
                      "coupling": rep["b2a_coupling"]["summary"],
                      "same": {k: {kk: v[kk] for kk in ("intent_only_max_abs_residual_tol", "compensated_max_abs_residual_tol_by_iteration",
                                                        "displacement_vs_original_mm", "body_body_pairs", "compensators_count")}
                               for k, v in same.items()},
                      "asym_bodies": asym_bodies, "mirror": rep["asymmetry"]["mirror_map_error_mm"],
                      "seconds": rep["seconds_total"]}, indent=1))
    return 0


def _figures(pm, P6, ref, pres_pos, demo_pos, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    f = pm.faces
    H = pm.vertex_set("head")
    # faces: v0.1B (top) vs authored presets on one body (bottom), front and three-quarter
    fig, ax = plt.subplots(2, 6, figsize=(15, 6))
    for j, (cid, p) in enumerate(sorted(P6.items())):
        c = p[H].mean(0)
        L.draw(ax[0, j], p, f, c, 0.13, 25, 0, title=cid.replace("cl-", ""))
    for j, (name, p) in enumerate(sorted(pres_pos.items())):
        c = p[H].mean(0)
        L.draw(ax[1, j], p, f, c, 0.13, 25, 0, title=name)
    fig.suptitle("Top: the six v0.1B faces (macro controls only). Bottom: authored local-change presets on one body "
                 "(male, 30 y, controls 0.5). Probe renders, not production assets", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "face_capacity.png", dpi=100)
    plt.close(fig)
    # same anthropometry
    fig, ax = plt.subplots(len(demo_pos), 3, figsize=(10, 4.2 * len(demo_pos)))
    for i, (k, (p0, p)) in enumerate(demo_pos.items()):
        c = p0.mean(0)
        L.draw(ax[i, 0], p0, f, c, 1.0, 0, 0, title=f"{k.split(':')[0]} original")
        L.draw(ax[i, 1], p, f, c, 1.0, 0, 0, title=f"{k.split(':')[1]}, same 26 B2A")
        L.draw(ax[i, 2], p, f, c, 1.0, 90, 0, scalar=np.linalg.norm(p - p0, axis=1) * 1000, vmax=15.0,
               title="side, |displacement| 0-15 mm")
    fig.suptitle("Same anthropometry (26 B2A measurements within tolerance), different morphology. Probe renders", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "same_anthropometry.png", dpi=90)
    plt.close(fig)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    sys.exit(main(sys.argv[1]))
