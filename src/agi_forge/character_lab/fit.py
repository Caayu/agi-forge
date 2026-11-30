"""Anthropometry goal -> A2B solve -> resolved spec -> final generation -> fit report.

The solver (`a2b.solve`) only evaluates geometry and the requested measurements.
Everything final happens once, here, through the ordinary `generate` pipeline on the
resolved spec: full B2A report, anatomical QC, geometry QC, GLB export and GLB QC.
The resolved spec is a plain character spec 0.2.0 with `body_variation.amplitude = 0`,
so no random offset is applied after the fit and `character generate` on it
reproduces the same body.

Three verdicts are kept apart and none implies another:
- numeric: are the requested measurements of the final geometry within tolerance;
- anatomy: what the advisory anatomical QC found on that geometry;
- artistic: never declared here; it needs a human review.
"""

from __future__ import annotations

import datetime as _dt
import importlib.metadata as md
import json
import time
from pathlib import Path

from agi_forge.character_lab import a2b, anthropometry
from agi_forge.character_lab.anthropometry_goal import TARGETS, AnthropometryGoal
from agi_forge.character_lab.generate import GenerationError, _versions, generate
from agi_forge.character_lab.spec import Body, BodyVariation, CharacterSpec, canonical_dumps

FIT_SCHEMA = "agi-forge.character-lab.fit-report"
FIT_VERSION = "0.1.0"
# Fields that legitimately differ between identical runs.
VOLATILE_FIELDS = ("generated_at_utc", "timings_s", "output_dir")
HARMFUL_CLASSIFICATIONS = ("harmful_geometric_defect", "unclassified")
EXPORT_CRITERIA = ("the geometry QC of the final body passes, the written GLB passes the GLB/UV QC, and the numeric "
                   "status is within_tolerance (or export_outside_tolerance was requested)")


def resolved_spec(goal: AnthropometryGoal, body: Body) -> CharacterSpec:
    return CharacterSpec(character_id=goal.character_id, seed=goal.seed, backend=goal.backend, body=body, pose=goal.pose,
                         schema_version="0.2.0", body_variation=BodyVariation("uniform_jitter.v1", 0.0), export=goal.export)


def measurement_rows(goal: AnthropometryGoal, achieved_si: dict, unavailable: dict | None = None) -> list[dict]:
    """Requested vs achieved per target, in the unit the goal used. Errors are None when undefined."""
    rows = []
    for t in goal.targets:
        got = achieved_si.get(t.name)
        row = {"name": t.name, "group": TARGETS[t.name].group, "unit": t.unit, "requested": t.value,
               "tolerance": t.tolerance, "weight": t.weight, "achieved": None, "error": None, "abs_error": None,
               "relative_error": None, "error_in_tolerances": None, "within_tolerance": False,
               "requested_si": t.value_si, "achieved_si": got}
        if got is None:
            row["unavailable"] = (unavailable or {}).get(t.name, "the measurement is not available for this body")
        else:
            err = (got - t.value_si) / t.scale
            row.update(achieved=round(got / t.scale, 9), error=round(err, 9), abs_error=round(abs(err), 9),
                       relative_error=round(abs(err) / t.value, 9), error_in_tolerances=round(err / t.tolerance, 6),
                       within_tolerance=abs(got - t.value_si) <= t.tolerance_si)
        rows.append(row)
    return rows


def _anatomy(record: dict) -> dict:
    geo = record["qc"]["geometry"]
    failed = [c["name"] for c in geo if not c["ok"]]
    an = record["anatomy_qc"]
    findings = [{"area": f["area"], "kind": f["kind"], "triangle_pairs": f["triangle_pairs"],
                 "classification": f["diagnosis"]["classification"], "backlog": f["diagnosis"]["backlog"]}
                for f in an["findings"]]
    harmful = [f for f in findings if f["classification"] in HARMFUL_CLASSIFICATIONS]
    status = "geometry_qc_failed" if failed else "harmful_findings" if harmful else "no_harmful_findings"
    return {
        "status": status,
        "note": "advisory QC of the rest-pose mesh (self-intersections, folds, needle triangles); it does not gate "
                "the export and is not an artistic approval",
        "geometry_qc_ok": not failed,
        "geometry_qc_failed": [c for c in geo if not c["ok"]],
        "harmful_findings": len(harmful),
        "findings": findings,
        "self_intersections_by_kind": an["self_intersections_by_kind"],
        "diagnostic_revision": an["diagnostic_revision"],
    }


def _hints(goal: AnthropometryGoal, result: a2b.SolveResult, rows: list[dict]) -> list[str]:
    hints = []
    groups: dict[str, list[str]] = {}
    for t in goal.targets:
        groups.setdefault(TARGETS[t.name].group, []).append(t.name)
    for group, names in groups.items():
        if len(names) > 1:
            hints.append(f"targets {names} are near-duplicates (group {group!r}): they respond to the controls almost "
                         "identically, so values that are not mutually consistent cannot all be met")
    for c, side in result.active_bounds.items():
        hints.append(f"control {c!r} ended on its {side} bound {list(goal.bounds[c])}")
    if goal.locked_parameters:
        hints.append(f"controls {list(goal.locked_parameters)} are locked; age_years and sex_morph are always fixed")
    missed = [r["name"] for r in rows if not r["within_tolerance"]]
    if missed:
        hints.append(f"outside tolerance: {missed}. A bounded local solver with deterministic multi-start did not find "
                     "a body that meets them; that is not a proof that none exists")
    return hints


def fit(goal: AnthropometryGoal, out_dir: str | Path, *, export_outside_tolerance: bool = False, backend=None) -> dict:
    """Solve the goal and write `<id>.spec.json`, `<id>.record.json`, `<id>.fit.json` and, if the export
    criteria are met, `<id>.glb`. Returns the fit report."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    result = a2b.solve(goal, backend)
    status = a2b.numeric_status(goal, result.measured, result.termination)

    spec = resolved_spec(goal, result.body)
    spec_file = out_dir / f"{goal.character_id}.spec.json"
    spec_file.write_text(json.dumps(spec.to_json_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")

    skip = None
    if status != a2b.STATUS_WITHIN and not export_outside_tolerance:
        skip = f"numeric status {status}: requested measurements not met within tolerance"
    t0 = time.perf_counter()
    try:
        record = generate(spec, out_dir, skip_glb=skip)
        generation_error = None
    except GenerationError as e:
        record, generation_error = e.record, str(e)
    final_seconds = time.perf_counter() - t0

    b2a = record["anthropometry"]["measurements"]
    final_si = {t.name: b2a.get(t.name, {}).get("value") for t in goal.targets}
    unavailable = {n: b2a[f"{n.rsplit('_', 1)[0]}_tape"].get("unavailable") for n in final_si
                   if final_si[n] is None and f"{n.rsplit('_', 1)[0]}_tape" in b2a}
    rows = measurement_rows(goal, final_si, unavailable)
    # The verdict comes from the final geometry's own B2A report, not from the solver's last evaluation.
    status = a2b.numeric_status(goal, final_si, result.termination)
    differences = [abs(final_si[n] - result.measured[n]) for n in final_si
                   if final_si[n] is not None and result.measured[n] is not None]
    same_availability = all((final_si[n] is None) == (result.measured[n] is None) for n in final_si)
    anatomy = _anatomy(record)
    glb = record.get("glb")
    if glb is not None and generation_error is None:
        export = {"glb_written": True, "glb": glb, "profile": record["mesh"]["export"]["profile"]}
    else:
        reason = generation_error or record.get("glb_skipped") or "not exported"
        export = {"glb_written": False, "reason": reason}
        if glb is not None:  # written but failed its own QC: do not present it as a validated asset
            export["glb_failed_qc"] = glb
    errors = [abs(r["error_in_tolerances"]) for r in rows if r["error_in_tolerances"] is not None]

    report = {
        "schema": FIT_SCHEMA,
        "schema_version": FIT_VERSION,
        "character_id": goal.character_id,
        "goal": goal.to_json_dict(),
        "goal_sha256": goal.sha256(),
        "solver": {
            "version": a2b.SOLVER_VERSION,
            "method": "scipy.optimize.least_squares, method trf (bounds), linear loss",
            "jacobian": f"one-sided finite differences, fixed step {a2b.FD_STEP} per control",
            "residual": "weight * (measured - requested) / tolerance per target, plus regularization.weight * "
                        "(control - reference) per free control",
            "tolerances": {"xtol": a2b.XTOL, "ftol": a2b.FTOL, "gtol": a2b.GTOL},
            "parameter_decimals": a2b.PARAMETER_DECIMALS,
            "measurement_operator": anthropometry.METHOD_VERSION,
        },
        "status": {
            "numeric": status,
            "numeric_meaning": a2b.STATUS_MEANING[status],
            "termination": result.termination,
            "termination_detail": result.termination_detail,
            "anatomy": anatomy["status"],
            "export": "glb_written" if export["glb_written"] else "not_exported",
            "artistic_review": "not_declared",
        },
        "parameters": {
            "fitted": result.parameters,
            "locked": {c: goal.reference[c] for c in goal.locked_parameters},
            "fixed": {"age_years": goal.age_years, "sex_morph": goal.sex_morph},
            "active_bounds": result.active_bounds,
            "distance_to_reference": {c: round(result.parameters[c] - goal.reference[c], 6) for c in goal.free_parameters},
            "uniqueness": "not claimed: this is the body a bounded local solver reached; other controls may give "
                          "measurements within the same tolerances",
        },
        "resolved_spec": spec.to_json_dict(),
        "resolved_spec_sha256": spec.sha256(),
        "resolved_spec_file": spec_file.name,
        "measurements": rows,
        "summary": {
            "targets": len(rows),
            "within_tolerance": sum(r["within_tolerance"] for r in rows),
            "max_abs_error_in_tolerances": round(max(errors), 6) if errors else None,
            "unavailable": [r["name"] for r in rows if r["achieved_si"] is None],
        },
        "convergence": {
            "evaluations": result.evaluations,
            "max_evaluations": goal.max_evaluations,
            "jacobian_evaluations": result.jacobian_evaluations,
            "cost_initial": result.cost_initial,
            "cost_final": result.cost_final,
            "optimality": result.optimality,
            "chosen_start": result.chosen_start,
            "starts": result.starts,
            "screening": result.screening,
            "local_identifiability": result.local_identifiability,
        },
        "consistency": {
            "solver_vs_final_geometry_max_abs_difference_si": max(differences) if differences else None,
            "same_availability": same_availability,
            "note": "the solver's last evaluation and the final B2A report measure the same controls with the same "
                    "operator; any difference means the final geometry is not the one the solver evaluated",
        },
        "anatomy": anatomy,
        "export": {"criteria": EXPORT_CRITERIA, **export},
        "diagnostics": _hints(goal, result, rows),
        "geometry_sha256": record["mesh"]["geometry_sha256"],
        "record_file": f"{goal.character_id}.record.json",
        "environment": {**_versions(), "scipy": md.version("scipy")},
        "output_dir": str(out_dir),
        "generated_at_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "timings_s": {
            **{k: round(v, 4) for k, v in result.timings_s.items()},
            "final_generation_and_qc": round(final_seconds, 4),
            "fit_total_in_process": round(time.perf_counter() - t_start, 4),
        },
    }
    (out_dir / f"{goal.character_id}.fit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                                                           encoding="utf-8", newline="\n")
    return report


def canonical_report(report: dict) -> dict:
    return {k: v for k, v in report.items() if k not in VOLATILE_FIELDS}


def compare_reports(a: dict, b: dict) -> dict:
    """Compare two fit reports for reproducibility (same goal, same environment)."""
    ca, cb = canonical_report(a), canonical_report(b)
    diffs = sorted(k for k in set(ca) | set(cb) if canonical_dumps(ca.get(k)) != canonical_dumps(cb.get(k)))
    return {"same_goal": a["goal_sha256"] == b["goal_sha256"],
            "same_parameters": a["parameters"]["fitted"] == b["parameters"]["fitted"],
            "same_geometry": a["geometry_sha256"] == b["geometry_sha256"],
            "same_canonical_report": not diffs, "differing_fields": diffs}

