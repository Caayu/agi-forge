"""Anthropometry goal contract (schema 0.1.0): parsing, units, invalid input. No backend needed."""

import copy
import json
import math

import pytest
from conftest import REPO

from agi_forge.character_lab import a2b, anthropometry
from agi_forge.character_lab.anthropometry_goal import (
    DEFAULT_MAX_EVALUATIONS,
    DEFAULT_REGULARIZATION_WEIGHT,
    FREE_PARAMETERS,
    TARGETS,
    UNITS,
    GoalError,
    load_goal,
    parse_goal,
)
from agi_forge.character_lab.spec import SpecError

GOALS = sorted((REPO / "specs" / "goals" / "v0.2A").glob("*/*.json"))
SCHEMA = REPO / "schemas" / "anthropometry-goal-0.1.0.schema.json"


def goal_dict(**overrides) -> dict:
    d = {
        "schema": "agi-forge.character-lab.anthropometry-goal",
        "schema_version": "0.1.0",
        "character_id": "t-goal",
        "seed": "7",
        "backend": {"name": "anny", "version": "0.6.2", "rig": "anny", "topology": "anny"},
        "measurement_method": "agi-forge.b2a.v1",
        "fixed": {"age_years": 30.0, "sex_morph": 0.0},
        "reference": {"muscle": 0.5, "weight": 0.5, "height": 0.5, "proportions": 0.5},
        "free_parameters": ["muscle", "weight", "height", "proportions"],
        "targets": {"stature": {"value": 175.0, "unit": "cm"}},
        "export": {"texcoords": True},
        "pose": "rest",
    }
    d.update(overrides)
    return d


def test_defaults_are_resolved_and_written_out():
    g = parse_goal(goal_dict())
    d = g.to_json_dict()
    assert d["bounds"] == {c: [0.0, 1.0] for c in FREE_PARAMETERS}
    assert d["initial"] == d["reference"]
    assert d["regularization"] == {"weight": DEFAULT_REGULARIZATION_WEIGHT}
    assert d["solver"] == {"max_evaluations": DEFAULT_MAX_EVALUATIONS, "multistart": "subbox_centres.v1"}
    # the default tolerance is expressed in the unit the target used
    assert d["targets"]["stature"] == {"value": 175.0, "unit": "cm", "tolerance": pytest.approx(0.1), "weight": 1.0}
    assert parse_goal(d).to_json_dict() == d and parse_goal(d).sha256() == g.sha256()  # resolved form is a fixed point
    assert g.locked_parameters == ()


def test_units_convert_to_si_and_are_checked_per_dimension():
    g = parse_goal(goal_dict(targets={
        "stature": {"value": 1750.0, "unit": "mm", "tolerance": 2.0},
        "body_volume": {"value": 70.0, "unit": "L"},
        "body_surface_area": {"value": 18500.0, "unit": "cm^2", "weight": 2.0},
        "waist_circumference_tape": {"value": 0.8, "unit": "m"},
    }))
    by = {t.name: t for t in g.targets}
    assert by["stature"].value_si == pytest.approx(1.75) and by["stature"].tolerance_si == pytest.approx(0.002)
    assert by["body_volume"].value_si == pytest.approx(0.070) and by["body_volume"].tolerance_si == pytest.approx(1e-4)
    assert by["body_surface_area"].value_si == pytest.approx(1.85) and by["body_surface_area"].weight == 2.0
    assert by["waist_circumference_tape"].tolerance_si == TARGETS["waist_circumference_tape"].tolerance
    for unit in ("L", "kg", "in", "CM", "", None, 3):
        with pytest.raises(GoalError, match="unit"):
            parse_goal(goal_dict(targets={"stature": {"value": 175.0, "unit": unit}}))
    with pytest.raises(GoalError, match="not a volume unit"):
        parse_goal(goal_dict(targets={"body_volume": {"value": 70.0, "unit": "cm"}}))


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, 0.0, -170.0, "175", None, True])
def test_non_finite_and_non_positive_values_are_invalid_input(bad):
    for field in ("value", "tolerance", "weight"):
        target = {"value": 175.0, "unit": "cm", field: bad}
        with pytest.raises(GoalError):
            parse_goal(goal_dict(targets={"stature": target}))


@pytest.mark.parametrize("text", ["NaN", "Infinity", "-Infinity"])
def test_non_finite_json_constants_are_refused_when_loading(tmp_path, text):
    raw = json.dumps(goal_dict()).replace("175.0", text)
    path = tmp_path / "goal.json"
    path.write_text(raw, encoding="utf-8")
    with pytest.raises(GoalError, match="non-finite"):
        load_goal(path)
    for where in ("fixed", "reference"):
        d = goal_dict()
        d[where][next(iter(d[where]))] = math.nan
        with pytest.raises(GoalError, match="finite"):
            parse_goal(d)


def test_duplicate_keys_and_invalid_json_are_refused_when_loading(tmp_path):
    path = tmp_path / "goal.json"
    raw = json.dumps(goal_dict())
    path.write_text(raw.replace('"targets": {', '"targets": {"stature": {"value": 160.0, "unit": "cm"}, '), encoding="utf-8")
    with pytest.raises(GoalError, match="duplicate JSON keys"):
        load_goal(path)
    path.write_text(raw[:-5], encoding="utf-8")
    with pytest.raises(GoalError, match="invalid JSON"):
        load_goal(path)


def test_unknown_and_unmeasured_targets_are_explained():
    with pytest.raises(GoalError, match="unknown measurement"):
        parse_goal(goal_dict(targets={"neck_circumference": {"value": 38.0, "unit": "cm"}}))
    for name in ("mass", "bmi", "body_fat_percent", "chest_circumference"):
        with pytest.raises(GoalError, match="not measured by agi-forge.b2a.v1"):
            parse_goal(goal_dict(targets={name: {"value": 70.0, "unit": "cm"}}))
    with pytest.raises(GoalError, match="non-empty"):
        parse_goal(goal_dict(targets={}))
    with pytest.raises(GoalError, match="unknown keys"):
        parse_goal(goal_dict(targets={"stature": {"value": 175.0, "unit": "cm", "tol": 1.0}}))


def test_age_and_sex_cannot_be_freed_and_locks_are_explicit():
    for name in ("age_years", "sex_morph"):
        with pytest.raises(GoalError, match="fixed in this version"):
            parse_goal(goal_dict(free_parameters=["height", name]))
    g = parse_goal(goal_dict(free_parameters=["weight", "height"], reference={"muscle": 0.31, "weight": 0.5, "height": 0.5,
                                                                              "proportions": 0.62}))
    assert g.free_parameters == ("weight", "height") and g.locked_parameters == ("muscle", "proportions")
    body = g.body({"weight": 0.9, "height": 0.1})
    assert (body.muscle, body.proportions, body.age_years, body.sex_morph) == (0.31, 0.62, 30.0, 0.0)
    with pytest.raises(ValueError):
        g.body({"weight": 0.9, "height": 0.1, "muscle": 0.4})  # a locked control cannot be passed in
    with pytest.raises(GoalError, match="free parameters only"):
        parse_goal(goal_dict(free_parameters=["height"], bounds={"muscle": [0.2, 0.8]}))
    with pytest.raises(GoalError, match="free parameters only"):
        parse_goal(goal_dict(free_parameters=["height"], initial={"weight": 0.4}))
    for bad in ([], ["height", "height"], "height", ["stature"]):
        with pytest.raises(GoalError):
            parse_goal(goal_dict(free_parameters=bad))


@pytest.mark.parametrize("mutate, match", [
    (lambda d: d.update(bounds={"height": [0.4, 0.405]}), "at least"),
    (lambda d: d.update(bounds={"height": [0.6, 0.4]}), "at least"),
    (lambda d: d.update(bounds={"height": [0.0, 1.5]}), "outside"),
    (lambda d: d.update(bounds={"height": [0.6, 0.9]}), "outside its bounds"),  # default start 0.5 is outside
    (lambda d: d.update(initial={"height": 1.2}), "outside"),
    (lambda d: d.update(solver={"max_evaluations": 0}), "max_evaluations"),
    (lambda d: d.update(solver={"max_evaluations": 2.5}), "max_evaluations"),
    (lambda d: d.update(solver={"max_evaluations": True}), "max_evaluations"),
    (lambda d: d.update(solver={"max_evaluations": 10 ** 6}), "max_evaluations"),
    (lambda d: d.update(solver={"multistart": "random"}), "multistart"),
    (lambda d: d.update(solver={"iterations": 5}), "goal.solver"),
    (lambda d: d.update(regularization={"weight": -1.0}), "regularization"),
    (lambda d: d.update(measurement_method="agi-forge.b2a.v0"), "measurement_method"),
    (lambda d: d.update(schema_version="0.2.0"), "unsupported schema_version"),
    (lambda d: d.update(schema="agi-forge.character-lab.character-spec"), "goal.schema"),
    (lambda d: d.update(character_id="Bad Id"), "character_id"),
    (lambda d: d.update(seed=7), "seed"),
    (lambda d: d.update(pose="t-pose"), "pose"),
    (lambda d: d.update(extra=1), "unknown keys"),
    (lambda d: d.pop("reference"), "missing"),
    (lambda d: d["fixed"].update(age_years=12.0), "age_years"),
    (lambda d: d["fixed"].update(sex_morph=1.5), "sex_morph"),
    (lambda d: d["reference"].update(weight=1.01), "weight"),
    (lambda d: d["reference"].pop("muscle"), "missing"),
    (lambda d: d["export"].update(texcoords="yes"), "texcoords"),
])
def test_invalid_goals_raise_goal_error(mutate, match):
    d = goal_dict()
    mutate(d)
    with pytest.raises(GoalError, match=match) as e:
        parse_goal(d)
    assert isinstance(e.value, SpecError)  # one "invalid input" family for specs and goals


def test_targets_are_measurements_the_b2a_operator_defines():
    produced = (set(anthropometry.PAIRS) | set(anthropometry.JOINT_HEIGHTS) | {"waist_loop_length"}
                | {f"{s}_circumference_{k}" for s in anthropometry.SECTIONS for k in ("tape", "contour")}
                | {"stature", "body_volume", "total_closed_volume", "body_surface_area"})
    assert set(TARGETS) == produced
    assert not set(TARGETS) & set(anthropometry.NOT_MEASURED)
    for kind in TARGETS.values():
        assert kind.dimension in UNITS and kind.tolerance > 0


def test_committed_goals_parse_and_match_the_json_schema():
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    assert len(GOALS) == 10
    for path in GOALS:
        raw = json.loads(path.read_text(encoding="utf-8"))
        jsonschema.validate(raw, schema)
        goal = load_goal(path)
        assert goal.character_id == path.stem
        jsonschema.validate(goal.to_json_dict(), schema)  # the resolved form is a valid goal too
    bad = copy.deepcopy(json.loads(GOALS[0].read_text(encoding="utf-8")))
    for mutate in (lambda d: d["targets"]["stature"].update(unit="L"), lambda d: d["fixed"].update(sex="m"),
                   lambda d: d["free_parameters"].append("age_years"), lambda d: d["targets"].update(mass={"value": 70, "unit": "m"})):
        d = copy.deepcopy(bad)
        mutate(d)
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.validate(d, schema)


def test_numeric_status_separates_the_three_outcomes():
    g = parse_goal(goal_dict(targets={"stature": {"value": 175.0, "unit": "cm"}, "body_volume": {"value": 70.0, "unit": "L"}}))
    ok = {"stature": 1.7504, "body_volume": 0.07005}
    assert a2b.numeric_status(g, ok, "converged") == a2b.STATUS_WITHIN
    assert a2b.numeric_status(g, ok, "evaluation_limit") == a2b.STATUS_WITHIN  # the verdict is about the measurements
    off = {"stature": 1.7520, "body_volume": 0.07005}
    assert a2b.numeric_status(g, off, "converged") == a2b.STATUS_OUTSIDE
    assert a2b.numeric_status(g, off, "evaluation_limit") == a2b.STATUS_LIMIT
    assert a2b.numeric_status(g, off, "start_only") == a2b.STATUS_LIMIT
    assert a2b.numeric_status(g, {"stature": 1.75, "body_volume": None}, "converged") == a2b.STATUS_OUTSIDE  # unavailable
    assert "does not show that the targets are unreachable" in a2b.STATUS_MEANING[a2b.STATUS_OUTSIDE]
    assert "impossible" not in " ".join(a2b.STATUS_MEANING.values())


def test_residuals_are_tolerance_normalized_weighted_and_regularized():
    import numpy as np

    g = parse_goal(goal_dict(targets={"stature": {"value": 175.0, "unit": "cm", "tolerance": 0.5, "weight": 3.0},
                                      "thigh_left_circumference_tape": {"value": 50.0, "unit": "cm"}},
                             free_parameters=["weight", "height"], regularization={"weight": 0.2}))
    r = a2b._residuals(g, np.array([1.76, np.nan]), np.array([0.7, 0.4]))
    assert r[0] == pytest.approx(3.0 * 0.01 / 0.005)  # weight * error / tolerance, dimensionless
    assert r[1] == a2b.UNAVAILABLE_RESIDUAL  # a measurement the operator cannot produce is penalized, never dropped
    assert r[2:] == pytest.approx([0.2 * 0.2, 0.2 * -0.1])  # lambda * (x - reference), free controls only


def test_subbox_centres_are_a_fixed_ordered_set():
    import numpy as np

    c = a2b.subbox_centres(np.array([0.0, 0.2]), np.array([1.0, 0.6]))
    assert c.tolist() == [[0.25, 0.3], [0.25, 0.5], [0.75, 0.3], [0.75, 0.5]]
    assert len(a2b.subbox_centres(np.zeros(4), np.ones(4))) == 16
