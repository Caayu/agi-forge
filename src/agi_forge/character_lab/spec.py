"""Character specification, schema `agi-forge.character-lab.character-spec`.

Supported versions:
- 0.1.0 (v0.1A): body controls only; exported as a static mesh without UVs.
  Parsed and re-serialized byte-for-byte as before, so v0.1A spec hashes and
  GLB bytes are unchanged.
- 0.2.0 (v0.1B): adds `body_variation` (seeded, versioned jitter of the
  normalized body controls) and `export` (`texcoords`: write TEXCOORD_0 with
  seam vertices split).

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
SCHEMA_VERSION = "0.2.0"  # current version, written by new specs
SUPPORTED_SCHEMA_VERSIONS = ("0.1.0", "0.2.0")
_ID = re.compile(r"^[a-z0-9][a-z0-9-]{0,62}$")

ADULT_MIN_YEARS = 18.0
# Upper bound of what v0.1A accepts; Anny's own age calibration extends further.
ADULT_MAX_YEARS = 90.0
VARIATION_METHODS = ("uniform_jitter.v1",)
VARIATION_MAX_AMPLITUDE = 0.1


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
class BodyVariation:
    """Seeded perturbation of the normalized body controls (spec >= 0.2.0).

    `uniform_jitter.v1`: muscle, weight, height and proportions each get an
    offset drawn uniformly from [-amplitude, amplitude] out of the named stream
    `body.variation.uniform_jitter.v1`, then clamped to [0, 1]. Age and
    sex_morph are never perturbed. Amplitude 0 consumes no stream.
    """

    method: str
    amplitude: float


@dataclass(frozen=True)
class ExportOptions:
    texcoords: bool  # write TEXCOORD_0 (seam vertices split); False = v0.1A static export


@dataclass(frozen=True)
class CharacterSpec:
    character_id: str
    seed: int
    backend: BackendRef
    body: Body
    pose: str
    schema_version: str = SCHEMA_VERSION
    body_variation: BodyVariation = BodyVariation("uniform_jitter.v1", 0.0)
    export: ExportOptions = ExportOptions(texcoords=True)

    def to_json_dict(self) -> dict:
        d = {
            "schema": SCHEMA_ID,
            "schema_version": self.schema_version,
            "character_id": self.character_id,
            "seed": format_seed(self.seed),
            "backend": asdict(self.backend),
            "body": asdict(self.body),
        }
        if self.schema_version != "0.1.0":
            d["body_variation"] = asdict(self.body_variation)
            d["export"] = asdict(self.export)
        d["pose"] = self.pose
        return d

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


_KEYS_V010 = {"schema", "schema_version", "character_id", "seed", "backend", "body", "pose"}
_KEYS_V020 = _KEYS_V010 | {"body_variation", "export"}


def parse_spec(data: dict) -> CharacterSpec:
    if not isinstance(data, dict):
        raise SpecError("spec: expected object")
    version = data.get("schema_version")
    if version not in SUPPORTED_SCHEMA_VERSIONS:
        raise SpecError(f"unsupported schema_version {version!r} (supported: {', '.join(SUPPORTED_SCHEMA_VERSIONS)})")
    root = _expect_keys(data, "spec", _KEYS_V010 if version == "0.1.0" else _KEYS_V020)
    if root["schema"] != SCHEMA_ID:
        raise SpecError(f"spec.schema must be {SCHEMA_ID!r}")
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
        raise SpecError("spec.pose: only 'rest' is supported")
    if version == "0.1.0":
        return CharacterSpec(character_id=cid, seed=seed, backend=backend, body=body_v, pose=pose,
                             schema_version="0.1.0", body_variation=BodyVariation("uniform_jitter.v1", 0.0),
                             export=ExportOptions(texcoords=False))

    w = "spec.body_variation"
    bv = _expect_keys(root["body_variation"], w, {"method", "amplitude"})
    method = _string(bv, "method", w)
    if method not in VARIATION_METHODS:
        raise SpecError(f"{w}.method {method!r} not in {list(VARIATION_METHODS)}")
    variation = BodyVariation(method, _number(bv, "amplitude", w, 0.0, VARIATION_MAX_AMPLITUDE))

    ex = _expect_keys(root["export"], "spec.export", {"texcoords"})
    if not isinstance(ex["texcoords"], bool):
        raise SpecError("spec.export.texcoords: expected boolean")
    return CharacterSpec(character_id=cid, seed=seed, backend=backend, body=body_v, pose=pose,
                         schema_version=version, body_variation=variation, export=ExportOptions(ex["texcoords"]))


def load_spec(path: str | Path) -> CharacterSpec:
    return parse_spec(load_json_strict(path))


def load_json_strict(path: str | Path, *, reject_duplicate_keys: bool = False) -> object:
    """Read a JSON contract file: NaN/Infinity constants are refused, optionally duplicate keys too."""
    hook = _reject_duplicates if reject_duplicate_keys else None
    with open(path, encoding="utf-8") as f:
        try:
            return json.load(f, parse_constant=_reject_constant, object_pairs_hook=hook)
        except json.JSONDecodeError as e:
            raise SpecError(f"{path}: invalid JSON: {e}") from None


def _reject_constant(name: str):
    raise SpecError(f"non-finite JSON constant {name} is not allowed")


def _reject_duplicates(pairs: list) -> dict:
    keys = [k for k, _ in pairs]
    dup = sorted({k for k in keys if keys.count(k) > 1})
    if dup:
        raise SpecError(f"duplicate JSON keys {dup}")
    return dict(pairs)
