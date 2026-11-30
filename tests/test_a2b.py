"""A2B solver and `fit` against the real Anny backend (no mocks, no synthetic geometry)."""

import json

import numpy as np
import pytest
from conftest import REPO

pytest.importorskip("anny")
pytestmark = pytest.mark.anny

from agi_forge.character_lab import a2b, anatomy_qc, anthropometry, export_glb  # noqa: E402
from agi_forge.character_lab.anthropometry_goal import FREE_PARAMETERS, TARGETS, load_goal, parse_goal  # noqa: E402
from agi_forge.character_lab.backends import anny_backend, get_backend  # noqa: E402
from agi_forge.character_lab.fit import compare_reports, fit  # noqa: E402
from agi_forge.character_lab.generate import generate  # noqa: E402
from agi_forge.character_lab.spec import load_spec  # noqa: E402
from agi_forge.cli import main  # noqa: E402

RECORDS = REPO / "artifacts" / "v0.1B" / "records" / "diagnosis-r2"
AUTHORED = REPO / "specs" / "goals" / "v0.2A" / "authored"
BACKEND = {"name": "anny", "version": "0.6.2", "rig": "anny", "topology": "anny"}


def goal_dict(targets, *, age=30.0, sex=0.0, cid="t-a2b", **overrides) -> dict:
    d = {"schema": "agi-forge.character-lab.anthropometry-goal", "schema_version": "0.1.0", "character_id": cid,
         "seed": "11", "backend": BACKEND, "measurement_method": "agi-forge.b2a.v1",
         "fixed": {"age_years": age, "sex_morph": sex}, "reference": {c: 0.5 for c in FREE_PARAMETERS},
         "free_parameters": list(FREE_PARAMETERS), "targets": targets, "export": {"texcoords": True}, "pose": "rest"}
    d.update(overrides)
    return d


def roundtrip_goal(character_id: str, **overrides):
    """Every targetable measurement of a committed v0.1B record, with that character's age and sex fixed."""
    rec = json.loads((RECORDS / f"{character_id}.record.json").read_text(encoding="utf-8"))
    m, body = rec["anthropometry"]["measurements"], rec["spec"]["body"]
    targets = {n: {"value": m[n]["value"], "unit": m[n]["unit"]} for n in TARGETS}
    return parse_goal(goal_dict(targets, age=body["age_years"], sex=body["sex_morph"], **overrides)), body


class SpyBackend:
    """The real backend, recording every body it is asked to generate."""

    def __init__(self):
        self.inner = get_backend("anny")
        self.name = self.inner.name
        self.bodies = []

    def generate(self, ref, body, pose):
        self.bodies.append(body)
        return self.inner.generate(ref, body, pose)


def worst(goal, result) -> float:
    return max(abs(result.measured[t.name] - t.value_si) / t.tolerance_si for t in goal.targets)


# ----------------------------------------------------------------------------- reachable goals

@pytest.mark.parametrize("start", [None, (0.2, 0.8, 0.7, 0.2), (0.9, 0.9, 0.2, 0.1)])
def test_reachable_goal_is_met_from_different_starts(start):
    overrides = {} if start is None else {"initial": dict(zip(FREE_PARAMETERS, start))}
    goal, original = roundtrip_goal("cl-b01-m22-lean-tall", **overrides)
    assert all(goal.initial[c] != original[c] for c in FREE_PARAMETERS)  # never started from the answer
    result = a2b.solve(goal)
    assert a2b.numeric_status(goal, result.measured, result.termination) == a2b.STATUS_WITHIN
    assert worst(goal, result) < 0.05  # far inside the tolerances, not just at their edge
    assert result.local_identifiability["weakly_determined_directions"] == 0
    assert result.evaluations <= goal.max_evaluations and result.timings_s["evaluation_mean_after_first"] > 0


def test_goal_that_needs_another_basin_is_found_by_the_deterministic_multistart():
    """From the 0.5 reference, the first local solve for the cl-b05 measurements stops outside tolerance
    (observed: on the wrong side of the muscle anchor). The multi-start then finds a body that meets them."""
    goal, _ = roundtrip_goal("cl-b05-m79-short-slight")
    result = a2b.solve(goal)
    assert result.starts[0]["start"] == "initial" and result.starts[0]["within_tolerance"] is False
    assert result.screening["method"] == "subbox_centres.v1" and sorted(result.screening["order_by_cost"]) == list(range(16))
    assert result.chosen_start.startswith("subbox_centre_") and result.starts[-1]["within_tolerance"] is True
    assert a2b.numeric_status(goal, result.measured, result.termination) == a2b.STATUS_WITHIN
    single, _ = roundtrip_goal("cl-b05-m79-short-slight", solver={"multistart": "none"})
    alone = a2b.solve(single)
    assert a2b.numeric_status(single, alone.measured, alone.termination) == a2b.STATUS_OUTSIDE  # honest, not "impossible"
    assert len(alone.starts) == 1 and alone.screening is None


# ----------------------------------------------------------------------------- partial goals

def test_partial_goal_is_met_and_the_reference_chooses_among_solutions():
    targets = {"stature": {"value": 172.0, "unit": "cm"}, "waist_circumference_tape": {"value": 80.0, "unit": "cm"}}
    results = {}
    for name, ref in (("low", {"muscle": 0.3, "weight": 0.4, "height": 0.4, "proportions": 0.25}),
                      ("high", {"muscle": 0.3, "weight": 0.4, "height": 0.4, "proportions": 0.75})):
        goal = parse_goal(goal_dict(targets, reference=ref))
        r = a2b.solve(goal)
        assert a2b.numeric_status(goal, r.measured, r.termination) == a2b.STATUS_WITHIN
        # two targets cannot pin four controls: at least two directions stay free near the solution
        assert r.local_identifiability["weakly_determined_directions"] >= 2
        results[name] = r
    low, high = results["low"].parameters["proportions"], results["high"].parameters["proportions"]
    assert abs(low - 0.25) < 0.1 and abs(high - 0.75) < 0.1 and high - low > 0.3  # same targets, different bodies
    for r in results.values():
        assert r.measured["stature"] == pytest.approx(1.72, abs=1e-3)
        assert r.measured["waist_circumference_tape"] == pytest.approx(0.80, abs=5e-3)


def test_locked_controls_and_the_fixed_block_never_move():
    spy = SpyBackend()
    reference = {"muscle": 0.31, "weight": 0.5, "height": 0.5, "proportions": 0.62}
    goal = parse_goal(goal_dict({"stature": {"value": 168.0, "unit": "cm"}, "waist_circumference_tape": {"value": 90.0, "unit": "cm"}},
                                age=47.0, sex=0.0, reference=reference, free_parameters=["weight", "height"]))
    result = a2b.solve(goal, spy)
    assert a2b.numeric_status(goal, result.measured, result.termination) == a2b.STATUS_WITHIN
    assert set(result.parameters) == {"weight", "height"}
    assert len(spy.bodies) == result.evaluations
    for body in [*spy.bodies, result.body]:  # every body the solver ever evaluated, not only the last
        assert (body.age_years, body.sex_morph, body.muscle, body.proportions) == (47.0, 0.0, 0.31, 0.62)
    assert result.parameters["weight"] != 0.5 and result.parameters["height"] != 0.5


# ----------------------------------------------------------------------------- limits and failures

# cl-b05 unlimited (recorded): 1 start cost + 46 (initial solve) + 16 (screening) + 39 (2nd solve) + 1 final = 103.
# 55 stops during the multi-start screening; 75 stops inside the second local solve (finite differences included).
@pytest.mark.parametrize("limit", [1, 2, 7, 30, 55, 75])
def test_never_exceeds_the_evaluation_limit(limit):
    spy = SpyBackend()
    goal, _ = roundtrip_goal("cl-b05-m79-short-slight", solver={"max_evaluations": limit})
    result = a2b.solve(goal, spy)
    assert len(spy.bodies) == result.evaluations <= limit  # counted outside the solver
    assert result.termination == ("start_only" if limit == 1 else "evaluation_limit")
    assert a2b.numeric_status(goal, result.measured, result.termination) == a2b.STATUS_LIMIT
    assert set(result.measured) == {t.name for t in goal.targets}  # a body is still reported, with its measurements
    assert result.local_identifiability is None or limit > 7
    if limit == 75:
        assert len(result.starts) >= 2 and result.starts[-1]["outcome"] == "evaluation_limit"


def test_conflicting_near_duplicate_targets_are_reported_not_hidden(tmp_path):
    # left and right thigh lengths are the same quantity for this symmetric model; 40 and 45 cm cannot both hold
    goal = parse_goal(goal_dict({"thigh_length_left": {"value": 40.0, "unit": "cm"}, "thigh_length_right": {"value": 45.0, "unit": "cm"}},
                                cid="t-conflict", solver={"multistart": "none"}))
    report = fit(goal, tmp_path / "a")
    assert report["status"]["numeric"] == a2b.STATUS_OUTSIDE and report["status"]["export"] == "not_exported"
    assert not list((tmp_path / "a").glob("*.glb")) and "glb" not in json.loads(
        (tmp_path / "a" / "t-conflict.record.json").read_text(encoding="utf-8"))
    left, right = report["measurements"]
    assert left["achieved_si"] == pytest.approx(right["achieved_si"], abs=1e-5)  # the compromise sits between the two
    assert left["error"] == pytest.approx(2.5, abs=0.05) and right["error"] == pytest.approx(-2.5, abs=0.05)
    assert left["relative_error"] == pytest.approx(left["abs_error"] / 40.0)
    assert not left["within_tolerance"] and not right["within_tolerance"]
    text = " ".join(report["diagnostics"])
    assert "near-duplicates" in text and "not a proof that none exists" in text
    assert "impossible" not in json.dumps(report).lower()
    # asking for the GLB anyway does not turn the verdict into a success
    forced = fit(goal, tmp_path / "b", export_outside_tolerance=True)
    assert forced["status"]["numeric"] == a2b.STATUS_OUTSIDE and forced["status"]["export"] == "glb_written"
    assert (tmp_path / "b" / "t-conflict.glb").exists()
    assert forced["parameters"]["fitted"] == report["parameters"]["fitted"]


def test_target_outside_the_bounded_domain_stops_on_the_bound():
    goal = parse_goal(goal_dict({"stature": {"value": 2.60, "unit": "m"}}, free_parameters=["height"],
                                solver={"multistart": "none"}))
    result = a2b.solve(goal)
    assert a2b.numeric_status(goal, result.measured, result.termination) == a2b.STATUS_OUTSIDE
    assert result.active_bounds == {"height": "upper"} and result.parameters["height"] == 1.0
    assert 2.3 < result.measured["stature"] < 2.6


def test_numeric_success_is_not_anatomical_approval(tmp_path):
    # a stature the solver reaches but the adult-height geometry QC rejects: met numerically, not exported
    goal = parse_goal(goal_dict({"stature": {"value": 1.30, "unit": "m"}}, sex=1.0, cid="t-short", free_parameters=["height"]))
    report = fit(goal, tmp_path)
    assert report["status"]["numeric"] == a2b.STATUS_WITHIN
    assert report["status"]["anatomy"] == "geometry_qc_failed" and report["status"]["export"] == "not_exported"
    assert [c["name"] for c in report["anatomy"]["geometry_qc_failed"]] == ["scale_meters_adult_height"]
    assert not list(tmp_path.glob("*.glb")) and report["status"]["artistic_review"] == "not_declared"


# ----------------------------------------------------------------------------- reuse, determinism, consistency

@pytest.fixture(scope="module")
def authored(tmp_path_factory):
    goal = load_goal(AUTHORED / "cl-c01-m34-measured.json")
    out = [tmp_path_factory.mktemp(f"fit{i}") for i in range(2)]
    return goal, out, [fit(goal, o) for o in out]


def test_fit_is_deterministic_in_the_declared_environment(authored):
    _, out, (a, b) = authored
    cmp = compare_reports(a, b)
    assert cmp["same_canonical_report"], cmp["differing_fields"]
    assert a["export"]["glb"]["sha256"] == b["export"]["glb"]["sha256"]
    assert (out[0] / "cl-c01-m34-measured.spec.json").read_bytes() == (out[1] / "cl-c01-m34-measured.spec.json").read_bytes()


def test_solver_measurements_equal_those_of_the_final_geometry(authored, tmp_path):
    goal, out, (report, _) = authored
    assert report["consistency"] == {**report["consistency"], "solver_vs_final_geometry_max_abs_difference_si": 0.0,
                                     "same_availability": True}
    # the written spec is an ordinary character spec: generating it again gives the same body and the same numbers
    spec = load_spec(out[0] / report["resolved_spec_file"])
    assert spec.body_variation.amplitude == 0.0 and spec.to_json_dict() == report["resolved_spec"]
    assert {c: getattr(spec.body, c) for c in goal.free_parameters} == report["parameters"]["fitted"]
    record = generate(spec, tmp_path)
    assert record["mesh"]["geometry_sha256"] == report["geometry_sha256"]
    assert record["glb"]["sha256"] == report["export"]["glb"]["sha256"]
    b2a = record["anthropometry"]["measurements"]
    for row in report["measurements"]:
        assert b2a[row["name"]]["value"] == row["achieved_si"]
        assert row["within_tolerance"] and abs(row["achieved_si"] - row["requested_si"]) <= 0.01 * TARGETS[row["name"]].tolerance
    # and the fast path used inside the solver is the same operator as the report, to rounding
    res = get_backend("anny").generate(spec.backend, spec.body, "rest")
    names = [r["name"] for r in report["measurements"]]
    fast = anthropometry.measure_values(res.mesh, res.landmarks, names, anthropometry.MeshTopology.of(res.mesh))
    assert {n: round(v, 6) for n, v in fast.items()} == {r["name"]: r["achieved_si"] for r in report["measurements"]}


def test_solver_reuses_the_loaded_model_and_does_no_export_or_qc_work(authored, monkeypatch):
    goal, _, (report, _) = authored

    def forbidden(*_a, **_k):
        raise AssertionError("not allowed inside the solver loop")

    import anny

    assert len(anny_backend._MODEL_CACHE) == 1
    model = next(iter(anny_backend._MODEL_CACHE.values()))
    monkeypatch.setattr(anny, "Anny", forbidden)  # building a second model would fail the test
    monkeypatch.setattr(export_glb, "write_glb", forbidden)
    monkeypatch.setattr(anatomy_qc, "analyze", forbidden)
    monkeypatch.setattr(anthropometry, "connected_components", forbidden)  # topology comes from the cache below
    topologies = []
    original = anthropometry.MeshTopology.of
    monkeypatch.undo()
    monkeypatch.setattr(anny, "Anny", forbidden)
    monkeypatch.setattr(export_glb, "write_glb", forbidden)
    monkeypatch.setattr(anatomy_qc, "analyze", forbidden)
    monkeypatch.setattr(anthropometry.MeshTopology, "of", classmethod(lambda cls, mesh: topologies.append(1) or original(mesh)))
    result = a2b.solve(goal)
    assert len(topologies) == 1 and result.evaluations > 10  # one topology for all evaluations
    assert next(iter(anny_backend._MODEL_CACHE.values())) is model and len(anny_backend._MODEL_CACHE) == 1
    assert result.parameters == report["parameters"]["fitted"]
    t = result.timings_s
    assert t["backend_model_load_total"] < 0.05 and t["evaluations_total"] <= t["solve_total"]
    assert t["evaluation_mean_after_first"] < 0.5  # recorded cost per evaluation (about 0.03 s on the reference machine)


def test_measure_values_matches_measure_and_checks_the_topology():
    backend = get_backend("anny")
    goal = load_goal(AUTHORED / "cl-c01-m34-measured.json")
    res = backend.generate(goal.backend, goal.body(goal.initial), "rest")
    topology = anthropometry.MeshTopology.of(res.mesh)
    full = anthropometry.measure(res.mesh, res.landmarks)
    assert anthropometry.measure(res.mesh, res.landmarks, topology) == full  # the cache changes nothing
    values = anthropometry.measure_values(res.mesh, res.landmarks, list(TARGETS), topology)
    for n in TARGETS:
        assert round(values[n], 6) == full["measurements"][n]["value"], n
    with pytest.raises(KeyError):
        anthropometry.measure_values(res.mesh, res.landmarks, ["chest_circumference"], topology)
    other = anthropometry.MeshTopology(np.flip(res.mesh.indices, axis=0), topology.labels, topology.component_faces,
                                       topology.component_vertex_counts, topology.component_boundary_edges)
    with pytest.raises(ValueError, match="MeshTopology"):
        anthropometry.measure(res.mesh, res.landmarks, other)


# ----------------------------------------------------------------------------- CLI

def test_cli_fit_exit_codes(tmp_path, capsys):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(goal_dict({"stature": {"value": 175.0, "unit": "kg"}})), encoding="utf-8")
    assert main(["character", "fit", str(bad), "--out", str(tmp_path / "bad")]) == 2
    assert "invalid_input" in capsys.readouterr().err and not (tmp_path / "bad").exists()  # nothing is run or written
    assert main(["character", "fit", str(tmp_path / "missing.json")]) == 2
    capsys.readouterr()

    ok = tmp_path / "ok.json"
    ok.write_text(json.dumps(goal_dict({"stature": {"value": 176.5, "unit": "cm"}}, cid="t-cli-ok", free_parameters=["height"])),
                  encoding="utf-8")
    assert main(["character", "fit", str(ok), "--out", str(tmp_path / "ok")]) == 0
    out = capsys.readouterr().out
    assert "numeric within_tolerance" in out and "artistic review not_declared" in out and "176.5000" in out
    assert {p.name for p in (tmp_path / "ok").iterdir()} == {"t-cli-ok.glb", "t-cli-ok.record.json", "t-cli-ok.fit.json",
                                                             "t-cli-ok.spec.json"}
    far = tmp_path / "far.json"
    far.write_text(json.dumps(goal_dict({"stature": {"value": 260.0, "unit": "cm"}}, cid="t-cli-far", free_parameters=["height"],
                                        solver={"multistart": "none"})), encoding="utf-8")
    assert main(["character", "fit", str(far), "--out", str(tmp_path / "far")]) == 1
    out = capsys.readouterr().out
    assert "converged_outside_tolerance" in out and "glb        not written" in out and "upper bound" in out
