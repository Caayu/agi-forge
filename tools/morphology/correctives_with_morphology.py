"""Re-evaluate agi-forge.correctives.v1 under non-neutral morphology (v0.2B B2).

  uv run python tools/morphology/correctives_with_morphology.py OUT_DIR

The correctives were trained on macro-only bodies. Here the PRODUCTION backend path (morphology deltas ->
correctives -> regional detectors -> reserve -> morphology integrity) runs on:
- lips: the CL-B03 bodies (both pinned cl-b05 bodies and a fixed subset of the round-2 lip grid) with
  mouth-region morphology at the validated extremes (fuller/thinner lips, wide/narrow mouth, chin, tilt);
- toes: the CL-B04 bodies (fixed subset of the round-2 toe grid, incl. the reserve zone) with foot size
  and limb morphology at the validated extremes, symmetric and asymmetric;
- the toe-reserve boundary: sex_morph walked across the zone (height 0.05, age 42) with foot morphology,
  switch located by bisection, change of the corrective delta across it (B1 envelope: 0.15-0.28 mm).
Morphology presets use only validated controls and directions (the adapter refuses anything else).
Writes OUT_DIR/correctives_with_morphology.json.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "correctives"))
sys.path.insert(0, str(HERE.parent / "probes"))
import morph_probe_lib as L  # noqa: E402
import samples as S  # noqa: E402

from agi_forge.character_lab import morphology_qc  # noqa: E402
from agi_forge.character_lab.backends import anny_morphology as AM  # noqa: E402
from agi_forge.character_lab.backends.anny_backend import AnnyBackend  # noqa: E402
from agi_forge.character_lab.morphology import CONTROLS, CORRECTIVE_PROFILE_V1, MorphologySpec  # noqa: E402

REF = L.REF


def presets(region_controls: list[str], data: dict) -> dict[str, MorphologySpec]:
    """All validated controls of a region at their validated extreme, both directions, plus alternating."""
    ok = [c for c in region_controls if data["controls"][c]["status"] == "validated"]
    out = {}
    for name, sgn in (("all_plus", lambda i: 1), ("all_minus", lambda i: -1), ("alternating", lambda i: 1 if i % 2 == 0 else -1)):
        ctrl, asym = {}, {}
        for i, cid in enumerate(ok):
            s = sgn(i)
            e = data["controls"][cid]["extreme"]
            if e["positive" if s > 0 else "negative"] == 0:
                s = -s
            if e["positive" if s > 0 else "negative"] == 0:
                continue
            if CONTROLS[cid].kind == "antisymmetric":
                asym[cid] = 0.25 * s  # the contract's facial asymmetry limit
            else:
                ctrl[cid] = float(s)
        out[name] = MorphologySpec(controls=tuple(sorted(ctrl.items())), asymmetry=tuple(sorted(asym.items())))
    return out


def run(backend, body, spec, adapter):
    plan = adapter.plan(spec, CORRECTIVE_PROFILE_V1)
    if not plan.realizable:
        return {"refused": list(plan.blockers)}
    res = backend.generate(REF, body, "rest", corrective_profile=CORRECTIVE_PROFILE_V1, morphology=plan.backend_parameters or None)
    c = res.correctives
    out = {"status": c["status"], "reserve": c["reserve"], "total_max_displacement_mm": c["total_max_displacement_mm"],
           "regions": {k: (v["before"]["pairs"], v["after_fields"]["pairs"], v["final"]["pairs"]) for k, v in c["regions"].items()}}
    if res.morphology:
        out["morphology_integrity"] = morphology_qc.finish(res)
        out["morphology_max_displacement_mm"] = res.morphology["max_displacement_mm"]
    return out, res


def main(out_dir: str) -> int:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    backend, adapter = AnnyBackend(), AM.AnnyMorphologyAdapter()
    data = AM.binding_data()
    mouth = [c for c in CONTROLS if c.startswith(("lips.", "chin.", "jaw.")) or c == "asymmetry.mouth_tilt"]
    feet = ["frame.foot_size", "frame.shank_length", "muscle.leg", "adiposity.lower_leg"]
    lips_presets, feet_presets = presets(mouth, data), presets(feet, data)
    # frame.foot_size was refused by the binding validation (toe pairs at every tested coefficient)
    feet_presets["limb_asymmetry"] = MorphologySpec(asymmetry=(("frame.shank_length", 0.1), ("muscle.leg", 0.1)))
    lips_bodies = {**{f"pinned_{k}": v for k, v in S.PINNED_CL_B03.items()},
                   **{k: v for k, v in sorted(S.lips_grid_r2().items())[::6]}}
    toe_bodies = {k: v for k, v in sorted(S.toes_grid_r2().items())[::5]}
    toe_bodies.update({f"zone_s{s}_h0.05_age42": S.body(age=42, sex=s, height=0.05) for s in (0.55, 0.625, 0.7)})
    report = {"presets": {"lips": {k: v.to_json_dict() for k, v in lips_presets.items()},
                          "feet": {k: v.to_json_dict() for k, v in feet_presets.items()}}, "lips": {}, "toes": {}}
    for group, bodies, pres in (("lips", lips_bodies, lips_presets), ("toes", toe_bodies, feet_presets)):
        for bn, b in bodies.items():
            for pn, spec in pres.items():
                r = run(backend, b, spec, adapter)
                report[group][f"{bn}|{pn}"] = r[0] if isinstance(r, tuple) else r

    def summary(rows, prefix):
        rs = [x for x in rows.values() if "status" in x]
        return {"cases": len(rows), "refused_by_adapter": sum("refused" in x for x in rows.values()),
                "status": {s: sum(x["status"] == s for x in rs) for s in sorted({x["status"] for x in rs})},
                "final_pairs_in_target_regions": sum(sum(v[2] for k, v in x["regions"].items() if k.startswith(prefix)) for x in rs),
                "reserve_used": {f: sum(f in x["reserve"]["fields"] for x in rs)
                                 for f in ("toes.lateral_separation", "lips.commissure_separation")},
                "max_total_displacement_mm": max(x["total_max_displacement_mm"] for x in rs),
                "morphology_integrity_failures": sum(not x["morphology_integrity"]["ok"] for x in rs if "morphology_integrity" in x),
                "integrity_failures_by_preset": {pn: sum(1 for k, x in rows.items() if k.endswith("|" + pn) and "status" in x
                                                         and not x.get("morphology_integrity", {"ok": True})["ok"])
                                                 for pn in sorted({k.split("|")[1] for k in rows})},
                "integrity_failure_kinds": sorted({k2 for x in rs if not x.get("morphology_integrity", {"ok": True})["ok"]
                                                   for k2, v in x["morphology_integrity"].items()
                                                   if k2 in ("new_pairs_skin_or_other", "new_folds", "new_needles") and v})}
    report["summary"] = {"lips": summary(report["lips"], "lips"), "toes": summary(report["toes"], "toes")}

    # ---------------------------------------------------------------- toe-reserve boundary with foot morphology
    def state(s, spec):
        out = run(backend, S.body(age=42, sex=s, height=0.05), spec, adapter)
        if not isinstance(out, tuple):
            raise RuntimeError(f"preset refused by the adapter: {out}")
        r, res = out
        macro = backend.generate(REF, S.body(age=42, sex=s, height=0.05), "rest",
                                 morphology=adapter.plan(spec, "none").backend_parameters or None).mesh.positions
        return "toes.lateral_separation" in r["reserve"]["fields"], res.mesh.positions.astype(np.float64) - macro.astype(np.float64)

    bounds = {}
    for pn in ("all_plus", "all_minus", "limb_asymmetry"):
        spec = feet_presets[pn]
        prev = None
        for s in np.round(np.arange(0.45, 0.82, 0.01), 3):
            on, _ = state(float(s), spec)
            if prev is not None and on != prev[1]:
                a, c = prev[0], float(s)
                while c - a > 1e-4:
                    m = (a + c) / 2
                    if state(m, spec)[0] == prev[1]:
                        a = m
                    else:
                        c = m
                (_, da), (_, dc) = state(a, spec), state(c, spec)
                bounds.setdefault(pn, []).append({"switch_between": [round(a, 6), round(c, 6)],
                                                  "corrective_change_across_switch_mm": round(float(np.linalg.norm(dc - da, axis=1).max() * 1000), 4)})
            prev = (float(s), on)
    report["reserve_boundary_with_morphology"] = {
        "path": "age 42, height 0.05, other controls 0.5, sex_morph 0.45..0.81 step 0.01, bisection 1e-4",
        "b1_envelope_mm": [0.15, 0.28], "boundaries": bounds,
        "max_jump_mm": max((x["corrective_change_across_switch_mm"] for v in bounds.values() for x in v), default=None),
        "note": "positions are float32 mesh positions, so changes below ~0.0002 mm are rounding"}
    report["seconds"] = round(time.perf_counter() - t0, 1)
    (out / "correctives_with_morphology.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n",
                                                          encoding="utf-8", newline="\n")
    print(json.dumps({"summary": report["summary"], "boundary": report["reserve_boundary_with_morphology"]["max_jump_mm"],
                      "seconds": report["seconds"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
