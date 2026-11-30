"""A2B foundation probe: how the B2A measurements respond to the four free body controls.

  uv run python tools/probes/a2b_foundation.py OUT_DIR

Small and directed (about 300 real evaluations, one process, one loaded model), not a
sweep. With age_years and sex_morph fixed, at eight base bodies (the six v0.1B
characters and the male/female reference at 0.5) it records:

- one-sided Jacobians d(measure)/d(control) on both sides of each base point, so the
  slope change at the Anny interpolation anchors (0.5) is visible;
- singular values, condition number and numerical rank of the tolerance-scaled
  Jacobian for the full target set and for typical partial sets;
- pairs of measurements whose Jacobian rows are parallel at every base point
  (redundant as targets);
- curvature along each control inside one interpolation cell;
- micro-roughness of each measurement (deviation from a straight line over a 1e-4
  span of one control), which bounds the resolution of the operator;
- sensitivity of the section girths to the height of the cutting plane;
- cost per evaluation and whether torch autograd reaches the rest vertices.

Writes OUT_DIR/a2b_foundation.json. Values are properties of the parametric model
output measured by `agi-forge.b2a.v1`; they are not anthropometric calibrations.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from agi_forge.character_lab import anthropometry as A  # noqa: E402
from agi_forge.character_lab.anthropometry_goal import FREE_PARAMETERS, TARGETS  # noqa: E402
from agi_forge.character_lab.backends.anny_backend import AnnyBackend  # noqa: E402
from agi_forge.character_lab.spec import BackendRef, Body, load_spec  # noqa: E402

REF = BackendRef("anny", "0.6.2", "anny", "anny")
NAMES = list(TARGETS)
TOL = np.array([TARGETS[n].tolerance for n in NAMES])
H = 1e-3
PARTIAL_SETS = {
    "stature": ["stature"],
    "stature+waist": ["stature", "waist_circumference_tape"],
    "stature+waist+hip": ["stature", "waist_circumference_tape", "hip_circumference_tape"],
    "stature+volume": ["stature", "body_volume"],
    "stature+waist+hip+shoulders": ["stature", "waist_circumference_tape", "hip_circumference_tape", "shoulder_joint_breadth"],
    "girths only": ["waist_circumference_tape", "hip_circumference_tape", "thigh_left_circumference_tape"],
    "lengths only": ["thigh_length_left", "shank_length_left", "upper_arm_length_left", "forearm_length_left"],
}


class Evaluator:
    def __init__(self):
        self.backend = AnnyBackend()
        self.topology = None
        self.count = 0
        self.seconds = 0.0

    def __call__(self, body: Body) -> np.ndarray:
        t0 = time.perf_counter()
        res = self.backend.generate(REF, body, "rest")
        if self.topology is None:
            self.topology = A.MeshTopology.of(res.mesh)
        v = A.measure_values(res.mesh, res.landmarks, NAMES, self.topology)
        self.seconds += time.perf_counter() - t0
        self.count += 1
        return np.array([np.nan if v[n] is None else v[n] for n in NAMES])


def svd_report(J: np.ndarray) -> dict:
    s = np.linalg.svd(J, compute_uv=False)
    s = np.concatenate([s, np.zeros(len(FREE_PARAMETERS) - len(s))])
    rank = int((s > 1.0).sum())  # a unit step along the direction moves the targets by more than one tolerance
    return {"singular_values_tolerance_units_per_control_unit": [round(float(x), 3) for x in s],
            "condition_number": round(float(s[0] / s[-1]), 2) if s[-1] > 0 else None,
            "directions_resolving_more_than_one_tolerance_per_unit": rank,
            "null_space_dimension": int(len(FREE_PARAMETERS) - np.linalg.matrix_rank(J, tol=1e-6 * s[0]))}


def main(out_dir: str) -> int:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ev = Evaluator()
    t_start = time.perf_counter()
    bases = {p.stem: load_spec(p).body for p in sorted((REPO / "specs" / "characters" / "v0.1B").glob("*.json"))}
    bases["reference-male-30"] = Body(30.0, 0.0, 0.5, 0.5, 0.5, 0.5)
    bases["reference-female-30"] = Body(30.0, 1.0, 0.5, 0.5, 0.5, 0.5)
    ev(bases["reference-male-30"])  # warm-up: imports, model load, topology
    ev.count, ev.seconds = 0, 0.0

    result = {"description": __doc__.strip().splitlines()[0], "b2a_method": A.METHOD_VERSION,
              "free_controls": list(FREE_PARAMETERS), "fixed": ["age_years", "sex_morph"],
              "measurements": NAMES, "tolerances": {n: TARGETS[n].tolerance for n in NAMES},
              "finite_difference_step": H, "points": {}}

    # ---- one-sided Jacobians, conditioning, kinks
    cosines = []
    for name, body in bases.items():
        f0 = ev(body)
        jp, jm = np.zeros((len(NAMES), 4)), np.zeros((len(NAMES), 4))
        for j, c in enumerate(FREE_PARAMETERS):
            v = getattr(body, c)
            jp[:, j] = (ev(replace(body, **{c: v + H})) - f0) / H
            jm[:, j] = (f0 - ev(replace(body, **{c: v - H}))) / H
        jc = (jp + jm) / 2
        kink = np.abs(jp - jm) / TOL[:, None]  # slope change across the point, tolerance units per control unit
        scaled = jc / TOL[:, None]
        unit = scaled / np.maximum(np.linalg.norm(scaled, axis=1, keepdims=True), 1e-30)
        cosines.append(unit @ unit.T)
        point = {
            "body": body.__dict__,
            "measured": {n: round(float(x), 6) for n, x in zip(NAMES, f0)},
            "jacobian_central_si_per_control_unit": {n: [round(float(x), 6) for x in row] for n, row in zip(NAMES, jc)},
            "one_sided_slope_change_max_tolerance_units_per_control_unit": {
                c: round(float(np.nanmax(kink[:, j])), 2) for j, c in enumerate(FREE_PARAMETERS)},
            "full_target_set": svd_report(scaled),
            "partial_sets": {k: svd_report(scaled[[NAMES.index(n) for n in names]]) for k, names in PARTIAL_SETS.items()},
        }
        # which control each measurement responds to most, in tolerance units
        point["dominant_control"] = {n: FREE_PARAMETERS[int(np.abs(row).argmax())] for n, row in zip(NAMES, scaled)}
        result["points"][name] = point
    cos = np.stack(cosines)
    redundant = []
    for i in range(len(NAMES)):
        for k in range(i + 1, len(NAMES)):
            lo = float(np.abs(cos[:, i, k]).min())
            if lo > 0.999:
                redundant.append({"a": NAMES[i], "b": NAMES[k], "min_abs_cosine_over_points": round(lo, 6)})
    result["redundant_pairs_parallel_rows_at_every_point"] = redundant

    # ---- curvature inside one cell, and micro-roughness
    result["curvature_within_cell"] = {}
    result["micro_roughness"] = {}
    for name in ("cl-b01-m22-lean-tall", "cl-b02-f26-average"):
        body = bases[name]
        curv, rough = {}, {}
        for c in FREE_PARAMETERS:
            v = getattr(body, c)
            line = np.array([ev(replace(body, **{c: v + k * 0.02})) for k in (-2, -1, 0, 1, 2)])
            if (v - 0.04 - 0.5) * (v + 0.04 - 0.5) < 0:
                curv[c] = "span crosses the 0.5 anchor; skipped"
            else:
                second = np.abs(line[:-2] - 2 * line[1:-1] + line[2:]).max(axis=0)  # deviation from a line over 0.04
                curv[c] = {n: round(float(x), 9) for n, x in zip(NAMES, second)}
            xs = np.arange(-5, 6) * 1e-5
            fine = np.array([ev(replace(body, **{c: v + dx})) for dx in xs])
            fit = np.polyfit(xs, fine, 1)
            dev = np.abs(fine - (np.outer(xs, fit[0]) + fit[1])).max(axis=0)
            rough[c] = {n: float(f"{x:.3g}") for n, x in zip(NAMES, dev)}
        result["curvature_within_cell"][name] = {"note": "max |second difference| over a 0.04 span of one control (SI units)",
                                                 **curv}
        result["micro_roughness"][name] = {"note": "max deviation from a least-squares line over 11 samples spanning 1e-4 "
                                                   "of one control (SI units); float32 vertices and section-plane events",
                                           **rough}
    worst = {n: max(result["micro_roughness"][b][c][n] for b in result["micro_roughness"] for c in FREE_PARAMETERS)
             for n in NAMES}
    result["micro_roughness_worst"] = worst
    result["tolerance_over_worst_roughness"] = {n: round(TARGETS[n].tolerance / worst[n], 1) if worst[n] > 0 else None
                                                for n in NAMES}

    # ---- finite-difference step check on one point
    body = bases["cl-b04-f36-athletic"]
    f0 = ev(body)
    steps = {}
    for h in (1e-2, 1e-3, 1e-4, 1e-5):
        steps[str(h)] = {c: [round(float(x), 6) for x in (ev(replace(body, **{c: getattr(body, c) + h})) - f0) / h]
                         for c in FREE_PARAMETERS}
    ref = np.array([steps["0.001"][c] for c in FREE_PARAMETERS])
    result["forward_difference_step_check"] = {
        "point": "cl-b04-f36-athletic",
        "max_relative_difference_to_step_1e-3": {
            h: round(float(np.nanmax(np.abs(np.array([steps[h][c] for c in FREE_PARAMETERS]) - ref)
                                     / np.maximum(np.abs(ref), 1e-3))), 5) for h in steps},
    }

    # ---- section level sensitivity: how much a girth changes when the cutting plane moves 2 mm
    level = {}
    for name in list(bases)[:6]:
        res = ev.backend.generate(REF, bases[name], "rest")
        full = A.measure(res.mesh, res.landmarks, ev.topology)
        raw = A._evaluate(res.mesh, res.landmarks, ev.topology, A.SECTIONS)
        tb = ev.topology.component_faces[raw["body"]["component"]]
        pb = res.mesh.positions.astype(np.float64)
        row = {}
        for sec_name, sec in full["sections"].items():
            if not sec["ok"]:
                continue
            probe = tuple(sec["probe_xz_m"])
            up = A.section_at(pb, tb, sec["height_m"] + 0.002, probe)
            dn = A.section_at(pb, tb, sec["height_m"] - 0.002, probe)
            if up.get("ok") and dn.get("ok"):
                row[sec_name] = {"tape_m_per_m_of_level": round((up["tape_m"] - dn["tape_m"]) / 0.004, 4),
                                 "contour_m_per_m_of_level": round((up["contour_m"] - dn["contour_m"]) / 0.004, 4)}
        level[name] = row
    result["section_level_sensitivity"] = {
        "note": "d(girth)/d(plane height): a 5 mm error in the level changes the girth by 5 mm times this slope",
        **level}

    # ---- autograd reachability (not adopted; see docs)
    import torch

    model = ev.backend._model(REF)
    b = bases["cl-b01-m22-lean-tall"]
    age, _ = ev.backend.age_years_to_anny(b.age_years)
    theta = torch.tensor([b.muscle, b.weight, b.height, b.proportions], dtype=torch.float64, requires_grad=True)
    kwargs = {"gender": torch.tensor([b.sex_morph], dtype=torch.float64), "age": torch.tensor([age], dtype=torch.float64),
              **{c: theta[i:i + 1] for i, c in enumerate(FREE_PARAMETERS)}}
    try:
        t0 = time.perf_counter()
        z = model(phenotype_kwargs=kwargs)["rest_vertices"][0][:, 2]
        stature = z.max() - z.min()
        (grad,) = torch.autograd.grad(stature, theta)
        fd = result["points"]["cl-b01-m22-lean-tall"]["jacobian_central_si_per_control_unit"]["stature"]
        result["autograd"] = {"reaches_rest_vertices": True, "d_stature_d_controls_autograd": [round(float(g), 6) for g in grad],
                              "d_stature_d_controls_finite_difference": fd,
                              "seconds_forward_plus_one_backward": round(time.perf_counter() - t0, 4)}
    except Exception as e:  # recorded, not hidden
        result["autograd"] = {"reaches_rest_vertices": False, "error": f"{type(e).__name__}: {e}"}

    result["cost"] = {"evaluations": ev.count, "seconds_in_evaluations": round(ev.seconds, 3),
                      "mean_seconds_per_evaluation": round(ev.seconds / ev.count, 4),
                      "probe_wall_seconds": round(time.perf_counter() - t_start, 2),
                      "evaluation": "backend.generate (cached model) + anthropometry.measure_values (cached topology)"}
    (out / "a2b_foundation.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
                                             newline="\n")
    print(json.dumps({"evaluations": ev.count, **result["cost"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "out/analysis"))
