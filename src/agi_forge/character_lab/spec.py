"""Character specification, schema `agi-forge.character-lab.character-spec` v0.1.0.

The spec is the domain-level request. It is backend-agnostic except for the
`backend` block, which pins the parametric model used to realize it. The
parameters a backend effectively used are recorded separately in the
generation record (see `generate.py`), never written back into the spec.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from agi_forge.seeds import format_seed, parse_seed

SCHEMA_ID = "agi-forge.character-lab.character-spec"
SCHEMA_VERSION = "0.1.0"
_ID = re.compile(r"^[a-z0-9][a-z0-9-]{0,62}$")

ADULT_MIN_YEARS = 18.0
# Upper bound of what v0.1A accepts; Anny's own age calibration extends further.
ADULT_MAX_YEARS = 90.0


class SpecError(ValueError):
    pass


@dataclass(frozen=True)
class BackendRef:
    name: str
    version: str
    rig: str
    topology: str


@dataclass(frozen=True)
class Body:
    """Body controls.

    `age_years` is in years. The other controls are backend-normalized in
    [0, 1] and are NOT anthropometric units in v0.1A (no A2B calibration yet):
    `sex_morph` 0 = male morph targets, 1 = female morph targets.
    """

    age_years: float
    sex_morph: float
    muscle: float
    weight: float
    height: float
    proportions: float


@dataclass(frozen=True)
class CharacterSpec:
    character_id: str
    seed: int
    backend: BackendRef
    body: Body
    pose: str

    def to_json_dict(self) -> dict:
        return {
            "schema": SCHEMA_ID,
            "schema_version": SCHEMA_VERSION,
            "character_id": self.character_id,
            "seed": format_seed(self.seed),
            "backend": asdict(self.backend),
            "body": asdict(self.body),
            "pose": self.pose,
        }

    def canonical_json(self) -> str:
        return canonical_dumps(self.to_json_dict())

    def sha256(self) -> str:
        return hashlib.sha256(self.canonical_json().encode()).hexdigest()


def canonical_dumps(obj: object) -> str:
    """Deterministic JSON: sorted keys, no whitespace, UTF-8, finite floats only."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _expect_keys(obj: object, where: str, keys: set[str]) -> dict:
    if not isinstance(obj, dict):
        raise SpecError(f"{where}: expected object")
    missing, extra = keys - obj.keys(), obj.keys() - keys
    if missing:
        raise SpecError(f"{where}: missing {sorted(missing)}")
    if extra:
        raise SpecError(f"{where}: unknown keys {sorted(extra)}")
    return obj


def _number(obj: dict, key: str, where: str, lo: float, hi: float) -> float:
    v = obj[key]
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise SpecError(f"{where}.{key}: expected finite number")
    if not lo <= v <= hi:
        raise SpecError(f"{where}.{key}={v} outside [{lo}, {hi}]")
    return float(v)


def _string(obj: dict, key: str, where: str) -> str:
    v = obj[key]
    if not isinstance(v, str) or not v:
        raise SpecError(f"{where}.{key}: expected non-empty string")
    return v


def parse_spec(data: dict) -> CharacterSpec:
    root = _expect_keys(
        data, "spec", {"schema", "schema_version", "character_id", "seed", "backend", "body", "pose"}
    )
    if root["schema"] != SCHEMA_ID:
        raise SpecError(f"spec.schema must be {SCHEMA_ID!r}")
    if root["schema_version"] != SCHEMA_VERSION:
        raise SpecError(f"unsupported schema_version {root['schema_version']!r} (supported: {SCHEMA_VERSION})")
    cid = _string(root, "character_id", "spec")
    if not _ID.match(cid):
        raise SpecError(f"spec.character_id {cid!r} must match {_ID.pattern}")
    try:
        seed = parse_seed(root["seed"])
    except ValueError as e:
        raise SpecError(f"spec.seed: {e}") from None

    b = _expect_keys(root["backend"], "spec.backend", {"name", "version", "rig", "topology"})
    backend = BackendRef(*(_string(b, k, "spec.backend") for k in ("name", "version", "rig", "topology")))

    w = "spec.body"
    body = _expect_keys(root["body"], w, {"age_years", "sex_morph", "muscle", "weight", "height", "proportions"})
    body_v = Body(
        age_years=_number(body, "age_years", w, ADULT_MIN_YEARS, ADULT_MAX_YEARS),
        **{k: _number(body, k, w, 0.0, 1.0) for k in ("sex_morph", "muscle", "weight", "height", "proportions")},
    )
    pose = _string(root, "pose", "spec")
    if pose != "rest":
        raise SpecError("spec.pose: only 'rest' is supported in v0.1A")
    return CharacterSpec(character_id=cid, seed=seed, backend=backend, body=body_v, pose=pose)


def load_spec(path: str | Path) -> CharacterSpec:
    with open(path, encoding="utf-8") as f:
        try:
            data = json.load(f, parse_constant=_reject_constant)
        except json.JSONDecodeError as e:
            raise SpecError(f"{path}: invalid JSON: {e}") from None
    return parse_spec(data)


def _reject_constant(name: str):
    raise SpecError(f"non-finite JSON constant {name} is not allowed")
