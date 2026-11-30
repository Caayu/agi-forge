"""Anthropometry goal, schema `agi-forge.character-lab.anthropometry-goal` (v0.2A).

A goal asks the A2B solver (`a2b.py`) for a body whose B2A measurements
(`anthropometry.py`, method `agi-forge.b2a.v1`) match requested values. It states

- what stays fixed: `fixed.age_years` and `fixed.sex_morph` are never changed by the
  solver in this version;
- the `reference` configuration of the four normalized controls: the centre of the
  regularization, and the value every locked control keeps exactly;
- which controls are `free_parameters` (the others are locked) and their `bounds`;
- the `targets`: value, unit, tolerance and weight per measurement.

Targets are measurements of the parametric model in its rest A-pose, as defined by
the B2A operator. They are not ISO 7250-1 measurements of a person: a target of
"waist 80 cm" means "the B2A waist section of this mesh measures 80 cm".
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from agi_forge.character_lab import anthropometry
from agi_forge.character_lab.spec import (
    ADULT_MAX_YEARS,
    ADULT_MIN_YEARS,
    BackendRef,
    Body,
    ExportOptions,
    SpecError,
    _expect_keys,
    _ID,
    _number,
    _string,
    canonical_dumps,
    load_json_strict,
)
from agi_forge.seeds import format_seed, parse_seed

SCHEMA_ID = "agi-forge.character-lab.anthropometry-goal"
SCHEMA_VERSION = "0.1.0"
SUPPORTED_SCHEMA_VERSIONS = ("0.1.0",)

FREE_PARAMETERS = ("muscle", "weight", "height", "proportions")  # the controls A2B may change
FIXED_PARAMETERS = ("age_years", "sex_morph")  # never changed by the solver in this version

UNITS = {
    "length": {"m": 1.0, "cm": 1e-2, "mm": 1e-3},
    "area": {"m^2": 1.0, "cm^2": 1e-4},
    "volume": {"m^3": 1.0, "L": 1e-3, "cm^3": 1e-6},
}
DEFAULT_REGULARIZATION_WEIGHT = 0.05
DEFAULT_MAX_EVALUATIONS = 1200  # all starts together; about 30 s at the measured 26 ms per evaluation
MAX_EVALUATIONS_LIMIT = 5000
MULTISTART_SUBBOX = "subbox_centres.v1"
MULTISTART_METHODS = (MULTISTART_SUBBOX, "none")
MIN_BOUND_WIDTH = 0.01  # the finite-difference step (1e-3) must fit well inside the bounds
MAX_TARGET_WEIGHT = 1000.0


class GoalError(SpecError):
    """Invalid anthropometry goal (a kind of invalid input, like SpecError)."""


@dataclass(frozen=True)
class TargetKind:
    dimension: str  # key of UNITS
    tolerance: float  # default tolerance, SI unit of the dimension
    group: str  # measurements in one group respond to the controls almost identically (redundant as targets)


def _lengths(names, tolerance, group=None):
    return {n: TargetKind("length", tolerance, group or n) for n in names}


# Measurements of `agi-forge.b2a.v1` that A2B accepts as targets, with default tolerances (SI).
#
# The tolerances are NOT accuracy claims about real anthropometry. They come from two
# properties of the operator, measured in artifacts/v0.2A/analysis/a2b_foundation.json:
# - resolution: every B2A value deviates from a smooth function of the controls by at
#   most about 1e-6 m (float32 vertices, section-plane events), so any tolerance below
#   is at least three orders of magnitude above the numerical floor;
# - reliability: extents, joint-centre distances and integrals depend on no cutting
#   level and get the reading resolution of the analogous instrument (1 mm, 0.1 L,
#   20 cm^2). A horizontal section girth depends on where the plane is put: the waist
#   girth of the v0.1B characters changes by up to 1.65 mm per mm of plane height.
#   With an ASSUMED +-3 mm uncertainty of the level (levels come from regressed joint
#   centres and a vertex loop, not palpated landmarks) that is 5 mm, the girth default.
#   The waist vertex loop is tied to fixed vertices, not to a level: tape resolution, 2 mm.
# Left/right segment pairs, tape/contour of one section and the two volumes respond to
# the controls almost identically (`group`); see docs/ANTHROPOMETRY_ENGINE.md.
TARGETS: dict[str, TargetKind] = {
    "stature": TargetKind("length", 1e-3, "stature"),
    **_lengths(("shoulder_joint_height", "hip_joint_height", "knee_joint_height"), 1e-3),
    **_lengths(("shoulder_joint_breadth", "hip_joint_breadth"), 1e-3),
    **_lengths(("upper_arm_length_left", "upper_arm_length_right"), 1e-3, "upper_arm_length"),
    **_lengths(("forearm_length_left", "forearm_length_right"), 1e-3, "forearm_length"),
    **_lengths(("thigh_length_left", "thigh_length_right"), 1e-3, "thigh_length"),
    **_lengths(("shank_length_left", "shank_length_right"), 1e-3, "shank_length"),
    **_lengths(("waist_circumference_tape", "waist_circumference_contour"), 5e-3, "waist_girth"),
    "waist_loop_length": TargetKind("length", 2e-3, "waist_girth"),
    **_lengths(("hip_circumference_tape", "hip_circumference_contour"), 5e-3, "hip_girth"),
    **_lengths(("thigh_left_circumference_tape", "thigh_left_circumference_contour",
                "thigh_right_circumference_tape", "thigh_right_circumference_contour"), 5e-3, "thigh_girth"),
    "body_volume": TargetKind("volume", 1e-4, "volume"),
    "total_closed_volume": TargetKind("volume", 1e-4, "volume"),
    "body_surface_area": TargetKind("area", 2e-3, "body_surface_area"),
}


@dataclass(frozen=True)
class Target:
    name: str
    value: float  # in `unit`
    unit: str
    tolerance: float  # in `unit`
    weight: float

    @property
    def scale(self) -> float:
        return UNITS[TARGETS[self.name].dimension][self.unit]

    @property
    def value_si(self) -> float:
        return self.value * self.scale

    @property
    def tolerance_si(self) -> float:
        return self.tolerance * self.scale

    def to_json_dict(self) -> dict:
        return {"value": self.value, "unit": self.unit, "tolerance": self.tolerance, "weight": self.weight}


@dataclass(frozen=True)
class AnthropometryGoal:
    character_id: str
    seed: int
    backend: BackendRef
    age_years: float
    sex_morph: float
    reference: dict  # control -> value, all four
    free_parameters: tuple  # ordered like FREE_PARAMETERS
    bounds: dict  # free control -> (lo, hi)
    initial: dict  # free control -> start value
    targets: tuple  # Target, in the order given
    regularization_weight: float
    max_evaluations: int
    multistart: str
    export: ExportOptions
    pose: str = "rest"
    schema_version: str = SCHEMA_VERSION

    @property
    def locked_parameters(self) -> tuple:
        return tuple(c for c in FREE_PARAMETERS if c not in self.free_parameters)

    def body(self, free_values: dict) -> Body:
        """The body for given values of the free controls; locked controls and the fixed block never move."""
        if set(free_values) != set(self.free_parameters):
            raise ValueError("free_values must give exactly the free parameters")
        controls = {**self.reference, **free_values}
        return Body(age_years=self.age_years, sex_morph=self.sex_morph, **controls)

    def to_json_dict(self) -> dict:
        """Resolved goal: every default written out, so the hash covers what was actually solved."""
        return {
            "schema": SCHEMA_ID,
            "schema_version": self.schema_version,
            "character_id": self.character_id,
            "seed": format_seed(self.seed),
            "backend": dict(self.backend.__dict__),
            "measurement_method": anthropometry.METHOD_VERSION,
            "fixed": {"age_years": self.age_years, "sex_morph": self.sex_morph},
            "reference": dict(self.reference),
            "free_parameters": list(self.free_parameters),
            "bounds": {c: list(self.bounds[c]) for c in self.free_parameters},
            "initial": {c: self.initial[c] for c in self.free_parameters},
            "targets": {t.name: t.to_json_dict() for t in self.targets},
            "regularization": {"weight": self.regularization_weight},
            "solver": {"max_evaluations": self.max_evaluations, "multistart": self.multistart},
            "export": {"texcoords": self.export.texcoords},
            "pose": self.pose,
        }

    def sha256(self) -> str:
        import hashlib

        return hashlib.sha256(canonical_dumps(self.to_json_dict()).encode()).hexdigest()


_REQUIRED = {"schema", "schema_version", "character_id", "seed", "backend", "measurement_method", "fixed", "reference",
             "free_parameters", "targets", "export", "pose"}
_OPTIONAL = {"bounds", "initial", "regularization", "solver"}


def _positive(obj: dict, key: str, where: str, hi: float = math.inf) -> float:
    v = _number(obj, key, where, 0.0, hi if math.isfinite(hi) else 1e300)
    if v <= 0.0:
        raise GoalError(f"{where}.{key}: must be > 0")
    return v


def _parse_target(name: str, raw: object) -> Target:
    w = f"goal.targets.{name}"
    if name not in TARGETS:
        if name in anthropometry.NOT_MEASURED:
            raise GoalError(f"{w}: not measured by {anthropometry.METHOD_VERSION} ({anthropometry.NOT_MEASURED[name]})")
        raise GoalError(f"{w}: unknown measurement (targetable: {', '.join(TARGETS)})")
    if not isinstance(raw, dict):
        raise GoalError(f"{w}: expected object")
    extra = raw.keys() - {"value", "unit", "tolerance", "weight"}
    missing = {"value", "unit"} - raw.keys()
    if missing or extra:
        raise GoalError(f"{w}: missing {sorted(missing)}, unknown keys {sorted(extra)}")
    kind = TARGETS[name]
    unit = raw["unit"]
    if not isinstance(unit, str) or unit not in UNITS[kind.dimension]:
        raise GoalError(f"{w}.unit {unit!r} is not a {kind.dimension} unit (accepted: {', '.join(UNITS[kind.dimension])})")
    scale = UNITS[kind.dimension][unit]
    value = _positive(raw, "value", w)
    tolerance = _positive(raw, "tolerance", w) if "tolerance" in raw else kind.tolerance / scale
    weight = _positive(raw, "weight", w, MAX_TARGET_WEIGHT) if "weight" in raw else 1.0
    return Target(name, value, unit, tolerance, weight)


def parse_goal(data: dict) -> AnthropometryGoal:
    try:
        return _parse_goal(data)
    except GoalError:
        raise
    except SpecError as e:  # shared helpers raise SpecError; report every invalid goal as GoalError
        raise GoalError(str(e).replace("spec.", "goal.", 1) if str(e).startswith("spec.") else str(e)) from None


def _parse_goal(data: dict) -> AnthropometryGoal:
    if not isinstance(data, dict):
        raise GoalError("goal: expected object")
    version = data.get("schema_version")
    if version not in SUPPORTED_SCHEMA_VERSIONS:
        raise GoalError(f"unsupported schema_version {version!r} (supported: {', '.join(SUPPORTED_SCHEMA_VERSIONS)})")
    missing, extra = _REQUIRED - data.keys(), data.keys() - _REQUIRED - _OPTIONAL
    if missing or extra:
        raise GoalError(f"goal: missing {sorted(missing)}, unknown keys {sorted(extra)}")
    if data["schema"] != SCHEMA_ID:
        raise GoalError(f"goal.schema must be {SCHEMA_ID!r}")
    cid = _string(data, "character_id", "goal")
    if not _ID.match(cid):
        raise GoalError(f"goal.character_id {cid!r} must match {_ID.pattern}")
    try:
        seed = parse_seed(data["seed"])
    except ValueError as e:
        raise GoalError(f"goal.seed: {e}") from None
    b = _expect_keys(data["backend"], "goal.backend", {"name", "version", "rig", "topology"})
    backend = BackendRef(*(_string(b, k, "goal.backend") for k in ("name", "version", "rig", "topology")))
    if data["measurement_method"] != anthropometry.METHOD_VERSION:
        raise GoalError(f"goal.measurement_method must be {anthropometry.METHOD_VERSION!r}: targets are defined by that operator")

    fixed = _expect_keys(data["fixed"], "goal.fixed", set(FIXED_PARAMETERS))
    age = _number(fixed, "age_years", "goal.fixed", ADULT_MIN_YEARS, ADULT_MAX_YEARS)
    sex = _number(fixed, "sex_morph", "goal.fixed", 0.0, 1.0)
    ref = _expect_keys(data["reference"], "goal.reference", set(FREE_PARAMETERS))
    reference = {c: _number(ref, c, "goal.reference", 0.0, 1.0) for c in FREE_PARAMETERS}

    free = data["free_parameters"]
    if not isinstance(free, list) or not free or any(not isinstance(c, str) for c in free):
        raise GoalError("goal.free_parameters: expected a non-empty list of control names")
    unknown = [c for c in free if c not in FREE_PARAMETERS]
    if unknown:
        hint = " (age_years and sex_morph are fixed in this version)" if set(unknown) & set(FIXED_PARAMETERS) else ""
        raise GoalError(f"goal.free_parameters: {unknown} cannot be freed{hint}; allowed: {list(FREE_PARAMETERS)}")
    if len(set(free)) != len(free):
        raise GoalError("goal.free_parameters: duplicate names")
    free_t = tuple(c for c in FREE_PARAMETERS if c in free)

    raw_bounds = data.get("bounds", {})
    if not isinstance(raw_bounds, dict) or raw_bounds.keys() - set(free_t):
        raise GoalError("goal.bounds: expected an object keyed by free parameters only (locked controls have no bounds)")
    bounds = {}
    for c in free_t:
        pair = raw_bounds.get(c, [0.0, 1.0])
        if not isinstance(pair, list) or len(pair) != 2:
            raise GoalError(f"goal.bounds.{c}: expected [min, max]")
        lo, hi = (_number({"v": v}, "v", f"goal.bounds.{c}", 0.0, 1.0) for v in pair)
        if hi - lo < MIN_BOUND_WIDTH:
            raise GoalError(f"goal.bounds.{c}: max - min must be at least {MIN_BOUND_WIDTH}")
        bounds[c] = (lo, hi)
    raw_initial = data.get("initial", {})
    if not isinstance(raw_initial, dict) or raw_initial.keys() - set(free_t):
        raise GoalError("goal.initial: expected an object keyed by free parameters only")
    initial = {}
    for c in free_t:
        v = _number(raw_initial, c, "goal.initial", 0.0, 1.0) if c in raw_initial else reference[c]
        if not bounds[c][0] <= v <= bounds[c][1]:
            raise GoalError(f"goal.initial.{c}={v} (default: the reference value) outside its bounds {list(bounds[c])}")
        initial[c] = v

    raw_targets = data["targets"]
    if not isinstance(raw_targets, dict) or not raw_targets:
        raise GoalError("goal.targets: expected a non-empty object")
    targets = tuple(_parse_target(name, raw) for name, raw in raw_targets.items())

    reg = _expect_keys(data.get("regularization", {"weight": DEFAULT_REGULARIZATION_WEIGHT}), "goal.regularization", {"weight"})
    reg_weight = _number(reg, "weight", "goal.regularization", 0.0, 1e6)
    solver = data.get("solver", {})
    if not isinstance(solver, dict) or solver.keys() - {"max_evaluations", "multistart"}:
        raise GoalError("goal.solver: expected an object with optional keys max_evaluations, multistart")
    max_ev = solver.get("max_evaluations", DEFAULT_MAX_EVALUATIONS)
    if isinstance(max_ev, bool) or not isinstance(max_ev, int) or not 1 <= max_ev <= MAX_EVALUATIONS_LIMIT:
        raise GoalError(f"goal.solver.max_evaluations: expected an integer in [1, {MAX_EVALUATIONS_LIMIT}]")
    multistart = solver.get("multistart", MULTISTART_SUBBOX)
    if multistart not in MULTISTART_METHODS:
        raise GoalError(f"goal.solver.multistart {multistart!r} not in {list(MULTISTART_METHODS)}")
    ex = _expect_keys(data["export"], "goal.export", {"texcoords"})
    if not isinstance(ex["texcoords"], bool):
        raise GoalError("goal.export.texcoords: expected boolean")
    if data["pose"] != "rest":
        raise GoalError("goal.pose: only 'rest' is supported")
    return AnthropometryGoal(character_id=cid, seed=seed, backend=backend, age_years=age, sex_morph=sex,
                             reference=reference, free_parameters=free_t, bounds=bounds, initial=initial,
                             targets=targets, regularization_weight=reg_weight, max_evaluations=max_ev,
                             multistart=multistart,
                             export=ExportOptions(ex["texcoords"]), schema_version=version)


def load_goal(path: str | Path) -> AnthropometryGoal:
    try:
        return parse_goal(load_json_strict(path, reject_duplicate_keys=True))
    except GoalError:
        raise
    except SpecError as e:
        raise GoalError(str(e)) from None
