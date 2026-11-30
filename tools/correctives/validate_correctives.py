"""Validate agi-forge.correctives.v1 on the fixed samples (investigation §7.2 items 3 and 4).

  uv run python tools/correctives/validate_correctives.py OUT_DIR

Runs the PRODUCTION path (`correctives.apply_profile` with the packaged, verified data and the
backend's own gates) on the production rest geometry of every validation body of
tools/correctives/samples.py, and measures per body:

- regional detectors before / after the fields / final, status, reserve use, cumulative displacement;
- new intersecting pairs anywhere on the mesh (exact: every pair that involves a moved triangle),
  split into "inside the corrected regions" and "outside";
- B2A change of the 26 round-trip measurements, in units of each default tolerance;
- lips validation bodies: jawOpen 0.25 / 0.5 / 1.0 with the same corrective delta, mouth pairs and new pairs;
- the full detector (every triangle) on the cases that need it: repository bodies, pinned bodies, grid
  corners and any body that used the reserve or failed.
Then determinism (repeat runs), continuity of the fields (finite differences of the drivers) and the
continuity around reserve activation (natural cases, or a declared stress experiment if none occur).
Writes OUT_DIR/validation.json (deterministic content; timings in validation.timings.json).
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "probes"))
import morph_probe_lib as L  # noqa: E402
import samples as S  # noqa: E402

from agi_forge.character_lab import correctives as C  # noqa: E402
from agi_forge.character_lab.backends.anny_backend import AnnyBackend, corrective_gates  # noqa: E402
from agi_forge.character_lab.morphology import CORRECTIVE_PROFILE_V1  # noqa: E402

B2A_LIMIT = 0.05  # in tolerances (contract max_b2a_change_tolerance)


def r(x, k=4):
    return round(float(x), k)


class Validator:
    def __init__(self):
        self.pm = L.ProbeModel()
        self.backend = AnnyBackend()
        self.data = self.backend.corrective_data(L.REF, self.pm.base, CORRECTIVE_PROFILE_V1)
        self.faces = self.pm.faces
        self.names, self.tol = L.b2a_targets()
        self.region_tris = {f"{f.id}:{k}": v for f in self.data.fields for k, v in f.detect_regions.items()}
        self.in_region = {k: np.isin(np.arange(len(self.faces)), v) for k, v in self.region_tris.items()}
        self.mouth = self.region_tris["lips.commissure_separation:mouth"]

    def rest(self, b):
        return self.pm.rest(b, production=True)

    def outside(self, pairs):
        """Pairs not entirely inside one corrected detection region."""
        keep = np.ones(len(pairs), dtype=bool)
        for m in self.in_region.values():
            keep &= ~(m[pairs[:, 0]] & m[pairs[:, 1]])
        return pairs[keep]

    def body(self, name, b, *, jaw=False, full=False, data=None):
        pos0 = self.rest(b)
        out = C.apply_profile(pos0, self.faces, data or self.data, corrective_gates(b))
        fin = out.positions
        delta = fin - pos0
        moved = np.linalg.norm(delta, axis=1) > 0
        new = C.new_pairs_near(pos0, fin, self.faces, moved)
        b2a = np.abs(self.pm.b2a(fin, self.names) - self.pm.b2a(pos0, self.names)) / self.tol
        rep = {"body": vars(b), "status": out.report["status"], "reserve": out.report["reserve"],
               "regions": out.report["regions"], "total_max_displacement_mm": out.report["total_max_displacement_mm"],
               "fields": {f["id"]: f["max_displacement_mm"] for f in out.report["fields"]},
               "new_pairs_total": int(len(new)), "new_pairs_outside_regions": int(len(self.outside(new))),
               "b2a_max_change_tol": r(np.nanmax(b2a)), "b2a_worst": self.names[int(np.nanargmax(b2a))],
               "moved_vertices": int(moved.sum())}
        if jaw:
            rep["jaw_open"] = {}
            for v in S.JAW_OPEN:
                pj = self.pm.rest(b, fa={"jawOpen": v})
                pjc = pj + delta
                newj = C.new_pairs_near(pj, pjc, self.faces, moved)
                rep["jaw_open"][str(v)] = {"mouth_pairs_without": int(len(C.region_pairs(pj, self.faces, self.mouth))),
                                           "mouth_pairs_with": int(len(C.region_pairs(pjc, self.faces, self.mouth))),
                                           "new_pairs": int(len(newj))}
        if full:
            rep["full_detector"] = {"before": self.full(pos0), "after": self.full(fin)}
        return rep, fin

    def full(self, pos):
        pairs = C.region_pairs(pos, self.faces, np.arange(len(self.faces)))
        c = self.pm.face_comp
        a, bb = c[pairs[:, 0]] == self.pm.body_comp, c[pairs[:, 1]] == self.pm.body_comp
        return {"body_body": int((a & bb).sum()), "body_part": int((a ^ bb).sum()), "part_part": int((~a & ~bb).sum())}


def corners(bodies: dict) -> set:
    """Bodies at the extremes of sex, height and age of a grid (full-detector cases)."""
    if not bodies:
        return set()
    out = set()
    for key in ("sex_morph", "height", "age_years"):
        vals = [getattr(b, key) for b in bodies.values()]
        lo, hi = min(vals), max(vals)
        out |= {n for n, b in bodies.items() if getattr(b, key) in (lo, hi)}
    return {n for n in out if all(getattr(bodies[n], k) in (min(getattr(b, k) for b in bodies.values()),
                                                           max(getattr(b, k) for b in bodies.values()))
                                  for k in ("sex_morph", "height", "age_years"))}


def boundary_jump(V, b, fid, drv, data=None, max_steps=25):
    """Walk from a body that uses the reserve of corrective `fid` along `drv` (both directions) until the
    reserve is off, bisect the switching point to 1e-4 (0.01 year for age) and return the change of the
    corrective delta across it, next to the change over the same distance where it does not switch."""
    step = 1.0 if drv == "age_years" else 0.01
    tol = 0.01 if drv == "age_years" else 1e-4
    lo_dom, hi_dom = (18.0, 90.0) if drv == "age_years" else (0.0, 1.0)

    def state(v):
        bb = replace(b, **{drv: v})
        rep, fin = V.body("boundary", bb, data=data)
        return fid in rep["reserve"]["fields"], fin - V.rest(bb)

    found = {}
    for sgn in (-1, 1):
        v0 = getattr(b, drv)
        on = True
        for k in range(1, max_steps + 1):
            v1 = v0 + sgn * k * step
            if not lo_dom <= v1 <= hi_dom:
                break
            on, _ = state(v1)
            if not on:
                a, c = v0 + sgn * (k - 1) * step, v1
                while abs(c - a) > tol:
                    m = (a + c) / 2
                    if state(m)[0]:
                        a = m
                    else:
                        c = m
                (_, da), (_, dc) = state(a), state(c)
                ref = state(a - sgn * abs(c - a))[1]
                found["+" if sgn > 0 else "-"] = {
                    "switch_between": [r(a, 6), r(c, 6)],
                    "corrective_change_across_switch_mm": r(np.linalg.norm(dc - da, axis=1).max() * 1000),
                    "corrective_change_same_distance_no_switch_mm": r(np.linalg.norm(da - ref, axis=1).max() * 1000)}
                break
        else:
            found["+" if sgn > 0 else "-"] = {"switch_between": None, "note": f"reserve still on after {max_steps} steps"}
    return found


def main(out_dir: str, quick: bool = False, samples: str = "r1") -> int:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    V = Validator()
    timings: dict = {}
    if samples == "r2":
        repo = S.repository_bodies()
        toes_val = {**S.toes_grid_r2(), **repo}
        lips_val = {**S.lips_grid_r2(), **{f"pinned_{k}": v for k, v in S.PINNED_CL_B03.items()}, **repo}
    else:
        toes_val, lips_val = S.toes_validation(), S.lips_validation()
    if quick:  # smoke run of the tool itself, never a validation result
        toes_val = {k: toes_val[k] for k in sorted(toes_val)[::45]}
        lips_val = {k: lips_val[k] for k in sorted(lips_val)[::60]}
    grid_t = {k: v for k, v in toes_val.items() if k.startswith(("toes_grid", "toes2_"))}
    grid_l = {k: v for k, v in lips_val.items() if k.startswith(("lips_grid", "lips2_s"))}
    corner_names = corners(grid_t) | corners(grid_l)
    bodies = {**toes_val, **lips_val}
    results, finals = {}, {}
    t0 = time.perf_counter()
    for name, b in bodies.items():
        full = name.startswith(("repo_", "pinned_")) or name in corner_names
        results[name], finals[name] = V.body(name, b, jaw=name in lips_val, full=full)
        if results[name]["reserve"]["used"] or results[name]["status"] in C.FAILED_STATUSES:
            if "full_detector" not in results[name]:
                results[name]["full_detector"] = {"before": V.full(V.rest(b)), "after": V.full(finals[name])}
    timings["bodies"] = time.perf_counter() - t0

    report = {
        "profile": CORRECTIVE_PROFILE_V1,
        "manifest_sha256": V.data.manifest_sha256,
        "samples": S.SAMPLES_VERSION if samples == "r1" else S.SAMPLES_VERSION_R2,
        "data_revision": V.data.manifest.get("data_revision", "r1"),
        "independence": ("round-1 sets: independent of the r1 training" if samples == "r1" else
                         "round-2 grids: independent of the r2 training and never seen before; repository and pinned "
                         "bodies were already seen in round 1"),
        "method": {"production_path": "correctives.apply_profile + anny_backend.corrective_gates on production rest geometry",
                   "new_pairs": "correctives.new_pairs_near: every pair involving a moved triangle (exact)",
                   "b2a": "26 round-trip measurements, |after - before| / default tolerance",
                   "jaw_open": "probe model (Face Units jawOpen) + the same corrective delta",
                   "full_detector": "anatomy_qc.self_intersections on every triangle, float32 positions"},
        "toes": verdict(results, sorted(toes_val), "toes.lateral_separation"),
        "lips": verdict(results, sorted(lips_val), "lips.commissure_separation", jaw=True),
    }

    # ---------------------------------------------------------------- determinism
    t0 = time.perf_counter()
    det = {}
    for name in sorted(bodies)[::40]:
        _, again = V.body(name, bodies[name])
        det[name] = bool(np.array_equal(again, finals[name]))
    report["determinism"] = {"repeated_bodies": len(det), "bit_identical": all(det.values())}
    timings["determinism"] = time.perf_counter() - t0

    # ---------------------------------------------------------------- male bodies: toe corrective exactly zero
    males = [n for n in toes_val if bodies[n].sex_morph == 0.0]
    feet = np.unique(np.concatenate([f.separation_vertices for f in V.data.fields if f.id.startswith("toes")]))
    report["toes"]["male_feet_bit_identical"] = {
        "bodies": len(males),
        "all": all(np.array_equal(finals[n][feet], V.rest(bodies[n])[feet]) for n in males)}

    # ---------------------------------------------------------------- continuity of the fields
    t0 = time.perf_counter()
    cont = {}
    for fid, drivers, base in (("toes.lateral_separation", ("sex_morph", "height"),
                                S.body(age=42, sex=0.5, height=0.5)),
                               ("lips.commissure_separation", ("sex_morph", "height", "age_years"),
                                S.body(age=66, sex=0.0, height=0.18))):
        f = next(x for x in V.data.fields if x.id == fid)
        res = {}
        for drv in drivers:
            step = 1.0 if drv == "age_years" else 1e-3
            ratios = []
            for k in range(-5, 6):
                b0 = replace(base, **{drv: getattr(base, drv) + k * 10 * step})
                b1 = replace(b0, **{drv: getattr(b0, drv) + step})
                d0 = C.field_displacement(f, corrective_gates(b0)[fid], V.pm.n)
                d1 = C.field_displacement(f, corrective_gates(b1)[fid], V.pm.n)
                d0 = np.zeros((V.pm.n, 3)) if d0 is None else d0
                d1 = np.zeros((V.pm.n, 3)) if d1 is None else d1
                ratios.append(float(np.linalg.norm(d1 - d0, axis=1).max()) * 1000)
            res[drv] = {"step": step, "max_change_mm_per_step": r(max(ratios), 6)}
        cont[fid] = res
    report["field_continuity"] = {"note": "max over vertices of |D(p + step) - D(p)|, 11 points around a base body; "
                                          "the gates are polynomials of Anny's continuous weights", **cont}
    timings["field_continuity"] = time.perf_counter() - t0

    # ---------------------------------------------------------------- continuity around reserve activation
    t0 = time.perf_counter()
    natural = sorted(n for n in bodies if results[n]["reserve"]["used"])
    rc = {"natural_activations": natural}
    rc["boundaries"] = {}
    for fid, drivers in (("toes.lateral_separation", ("sex_morph", "height")),
                         ("lips.commissure_separation", ("sex_morph", "height", "age_years"))):
        users = [n for n in natural if fid in results[n]["reserve"]["fields"]][:6]
        rc["boundaries"][fid] = {n: {drv: boundary_jump(V, bodies[n], fid, drv) for drv in drivers} for n in users}
    if natural:
        jumps = {}
        for n in natural[:10]:
            b = bodies[n]
            row = {}
            for drv, step in (("sex_morph", 0.005), ("height", 0.005), ("age_years", 0.5)):
                for sgn in (-1, 1):
                    v = getattr(b, drv) + sgn * step
                    if drv != "age_years" and not 0 <= v <= 1:
                        continue
                    nb = replace(b, **{drv: v})
                    rn, fn = V.body(n + "_nb", nb)
                    dn, d0 = fn - V.rest(nb), finals[n] - V.rest(b)
                    row[f"{drv}{'+' if sgn > 0 else '-'}"] = {
                        "reserve_used": rn["reserve"]["used"],
                        "max_corrective_change_mm": r(np.linalg.norm(dn - d0, axis=1).max() * 1000)}
            jumps[n] = row
        rc["neighbours"] = jumps
    # Declared stress experiment (always): halve the toe field so the reserve must act along a sex_morph path.
    rc["stress_experiment"] = stress(V)
    report["reserve_continuity"] = rc
    timings["reserve_continuity"] = time.perf_counter() - t0
    timings["total"] = time.perf_counter() - t_all

    (out / "validation.json").write_text(json.dumps({"summary": report, "bodies": results}, indent=1, sort_keys=True)
                                         + "\n", encoding="utf-8", newline="\n")
    (out / "validation.timings.json").write_text(json.dumps({k: r(v, 2) for k, v in timings.items()}, indent=1) + "\n",
                                                 encoding="utf-8", newline="\n")
    print(json.dumps({"toes": report["toes"], "lips": report["lips"], "determinism": report["determinism"],
                      "reserve_continuity": {k: v for k, v in rc.items() if k != "neighbours"},
                      "timings": {k: r(v, 1) for k, v in timings.items()}}, indent=1))
    return 0


def verdict(results, names, region_prefix, jaw=False):
    rs = [results[n] for n in names]
    out = {
        "bodies": len(rs),
        "bodies_with_defect_before": sum(any(v["before"]["pairs"] for k, v in x["regions"].items()
                                             if k.startswith(region_prefix)) for x in rs),
        "max_pairs_before": max(max(v["before"]["pairs"] for k, v in x["regions"].items() if k.startswith(region_prefix))
                                for x in rs),
        "max_depth_before_mm": max(max(v["before"]["max_depth_mm"] for k, v in x["regions"].items()
                                       if k.startswith(region_prefix)) for x in rs),
        "final_pairs_in_region": sum(sum(v["final"]["pairs"] for k, v in x["regions"].items()
                                         if k.startswith(region_prefix)) for x in rs),
        "status": {s: sum(x["status"] == s for x in rs) for s in sorted({x["status"] for x in rs})},
        "reserve_used": sorted(n for n in names if region_prefix in results[n]["reserve"]["fields"]),
        "reserve_used_by_other_corrective": sorted(n for n in names if results[n]["reserve"]["used"]
                                                   and region_prefix not in results[n]["reserve"]["fields"]),
        "max_total_displacement_mm": max(x["total_max_displacement_mm"] for x in rs),
        "max_field_displacement_mm": max(x["fields"][region_prefix] for x in rs),
        "max_b2a_change_tol": max(x["b2a_max_change_tol"] for x in rs),
        "new_pairs_outside_regions": sum(x["new_pairs_outside_regions"] for x in rs),
        "new_pairs_total": sum(x["new_pairs_total"] for x in rs),
    }
    if jaw:
        out["jaw_open"] = {str(v): {"bodies_with_mouth_pairs_with_corrective": sum(x["jaw_open"][str(v)]["mouth_pairs_with"] > 0 for x in rs),
                                    "new_pairs": sum(x["jaw_open"][str(v)]["new_pairs"] for x in rs)} for v in S.JAW_OPEN}
    fulls = {n: results[n]["full_detector"] for n in names if "full_detector" in results[n]}
    out["full_detector"] = {"bodies": len(fulls),
                            "body_body_after_max": max((f["after"]["body_body"] for f in fulls.values()), default=None),
                            "increase_any_kind": sorted(n for n, f in fulls.items()
                                                        if any(f["after"][k] > f["before"][k] for k in f["before"]))}
    out["criteria"] = {
        "zero_pairs_in_target_regions": out["final_pairs_in_region"] == 0,
        "cumulative_displacement_le_1mm": out["max_total_displacement_mm"] <= 1.0,
        "b2a_change_le_0.05_tol": out["max_b2a_change_tol"] <= B2A_LIMIT,
        "no_new_pairs_outside_regions": out["new_pairs_outside_regions"] == 0,
        "no_failed_bodies": not any(s in C.FAILED_STATUSES for s in out["status"]),
        "reserve_not_needed": not out["reserve_used"],
    }
    if jaw:
        out["criteria"]["no_new_pairs_with_jaw_open"] = all(v["new_pairs"] == 0 for v in out["jaw_open"].values())
    # The reserve is allowed (task item 5); its use is reported and does not by itself fail a body.
    out["regional_approval"] = all(v for k, v in out["criteria"].items() if k != "reserve_not_needed")
    return out


def resummarize(out_dir: str) -> int:
    """Recompute the per-corrective verdicts of an existing validation.json from its stored per-body results
    (no geometry is re-run); used to correct a reporting error, which is recorded in the summary."""
    path = Path(out_dir) / "validation.json"
    d = json.loads(path.read_text(encoding="utf-8"))
    names = d["bodies"]
    toes = sorted(n for n in names if n.startswith(("toes_", "repo_")))
    lips = sorted(n for n in names if n.startswith(("lips_", "pinned_", "repo_")))
    d["summary"]["toes"] = {**verdict(d["bodies"], toes, "toes.lateral_separation"),
                            "male_feet_bit_identical": d["summary"]["toes"].get("male_feet_bit_identical")}
    d["summary"]["lips"] = verdict(d["bodies"], lips, "lips.commissure_separation", jaw=True)
    d["summary"]["summary_revision"] = ("2: reserve use reported per corrective (revision 1 listed a body under a "
                                        "corrective whenever any corrective used the reserve); per-body results unchanged")
    path.write_text(json.dumps(d, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: d["summary"][k] for k in ("toes", "lips")}, indent=1))
    return 0


def stress(V) -> dict:
    """NOT a production configuration: the toe field scaled by 0.5, so that the main field alone leaves pairs
    and the per-body reserve has to act. Walks sex_morph at age 30, height 0.5, and measures the change of the
    corrective delta (field + reserve) between successive steps where the reserve switches on/off versus where it does not."""
    toe = next(f for f in V.data.fields if f.id == "toes.lateral_separation")
    half = replace(toe, deltas=toe.deltas * 0.5)
    data = replace(V.data, fields=tuple(half if f.id == toe.id else f for f in V.data.fields))
    path = [round(0.15 + 0.01 * k, 3) for k in range(16)]
    prev, rows = None, []
    for s in path:
        b = S.body(age=30, sex=s, height=0.5)
        rep, fin = V.body(f"stress_s{s}", b, data=data)
        fin = fin - V.rest(b)  # the corrective delta (field + reserve), not the whole geometry
        row = {"sex_morph": s, "reserve_used": rep["reserve"]["used"], "status": rep["status"],
               "total_max_displacement_mm": rep["total_max_displacement_mm"]}
        if prev is not None:
            row["max_corrective_change_from_previous_mm"] = r(np.linalg.norm(fin - prev[1], axis=1).max() * 1000)
            row["reserve_switched"] = rep["reserve"]["used"] != prev[0]
        rows.append(row)
        prev = (rep["reserve"]["used"], fin)
    sw = [x["max_corrective_change_from_previous_mm"] for x in rows[1:] if x["reserve_switched"]]
    st = [x["max_corrective_change_from_previous_mm"] for x in rows[1:] if not x["reserve_switched"]]
    return {"declared": "toe field scaled by 0.5 to force the reserve; not a production configuration",
            "path": "age 30, height 0.5, other controls 0.5, sex_morph 0.15..0.30 step 0.01", "steps": rows,
            "max_change_at_reserve_switch_mm": max(sw) if sw else None,
            "max_change_without_switch_mm": max(st) if st else None}


if __name__ == "__main__":
    if "--resummarize" in sys.argv[2:]:
        sys.exit(resummarize(sys.argv[1]))
    sys.exit(main(sys.argv[1], quick="--quick" in sys.argv[2:], samples="r2" if "--r2" in sys.argv[2:] else "r1"))
