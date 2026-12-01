"""Character specification, schema `agi-forge.character-lab.character-spec`.

Supported versions:
- 0.1.0 (v0.1A): body controls only; exported as a static mesh without UVs.
  Parsed and re-serialized byte-for-byte as before, so v0.1A spec hashes and
  GLB bytes are unchanged.
- 0.2.0 (v0.1B): adds `body_variation` (seeded, versioned jitter of the
  normalized body controls) and `export` (`texcoords`: write TEXCOORD_0 with
  seam vertices split).
- 0.3.0 (v0.2B, B0): adds the required `correctives` block (`profile`) and the
  optional `morphology` block (`morphology.py`). A 0.3.0 spec with no morphology
  (or a neutral one) and `correctives.profile = "none"` asks for the same geometry
  as the 0.2.0 spec it was migrated from. Older specs are never upgraded on load:
  `migrate_spec` is the only path to 0.3.0, and it is explicit and reported.
- 0.4.0 (NPC-01): 0.3.0 plus the optional `body.ancestry` macro (relative weights
  of the backend's ancestry macros, e.g. Anny african/asian/caucasian). Absent =
  the backend's default mix, i.e. exactly the geometry of the same 0.3.0 spec.
  Kept on `CharacterSpec.ancestry` (not on `Body`), so `Body` and every older
  serialization stay byte-identical.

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
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

from agi_forge.seeds import format_seed, parse_seed

if TYPE_CHECKING:  # morphology imports SpecError from this module
    from agi_forge.character_lab.morphology import MorphologySpec

SCHEMA_ID = "agi-forge.character-lab.character-spec"
SCHEMA_VERSION = "0.4.0"  # current version
SUPPORTED_SCHEMA_VERSIONS = ("0.1.0", "0.2.0", "0.3.0", "0.4.0")
# Versions that carry correctives and the optional morphology block (0.4.0 adds body.ancestry).
MORPHOLOGY_SCHEMA_VERSIONS = ("0.3.0", "0.4.0")
ANCESTRY_KEYS = ("african", "asian", "caucasian")
MIGRATION_METHOD = "agi-forge.spec-migration.v1"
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
class Ancestry:
    """Relative weights of the backend ancestry macros (spec >= 0.4.0). Each in [0, 1], sum > 0.

    Backend-normalized like the other body controls (Anny normalizes the three weights to sum 1);
    NOT a statement about a person's origin, only which macro shapes are blended."""

    african: float
    asian: float
    caucasian: float

    def normalized(self) -> dict[str, float]:
        s = self.african + self.asian + self.caucasian
        return {k: getattr(self, k) / s for k in ANCESTRY_KEYS}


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
    # The factory default stays 0.3.0 (the B0 contract, tested); 0.4.0 is requested explicitly.
    schema_version: str = "0.3.0"
    body_variation: BodyVariation = BodyVariation("uniform_jitter.v1", 0.0)
    export: ExportOptions = ExportOptions(texcoords=True)
    # spec >= 0.3.0 only; older versions must keep the defaults (checked in __post_init__)
    corrective_profile: str = "none"
    morphology: MorphologySpec | None = None
    # spec >= 0.4.0 only (serialized inside "body")
    ancestry: Ancestry | None = None

    def __post_init__(self):
        if self.schema_version not in SUPPORTED_SCHEMA_VERSIONS:
            raise SpecError(f"unsupported schema_version {self.schema_version!r}")
        if self.schema_version not in MORPHOLOGY_SCHEMA_VERSIONS and (
                self.corrective_profile != "none" or self.morphology is not None):
            raise SpecError(f"spec {self.schema_version} has no correctives or morphology; migrate it to 0.3.0")
        if self.schema_version != "0.4.0" and self.ancestry is not None:
            raise SpecError(f"spec {self.schema_version} has no body.ancestry (needs 0.4.0)")

    def to_json_dict(self) -> dict:
        body = asdict(self.body)
        if self.ancestry is not None:
            body["ancestry"] = asdict(self.ancestry)
        d = {
            "schema": SCHEMA_ID,
            "schema_version": self.schema_version,
            "character_id": self.character_id,
            "seed": format_seed(self.seed),
            "backend": asdict(self.backend),
            "body": body,
        }
        if self.schema_version != "0.1.0":
            d["body_variation"] = asdict(self.body_variation)
            d["export"] = asdict(self.export)
        if self.schema_version in MORPHOLOGY_SCHEMA_VERSIONS:
            d["correctives"] = {"profile": self.corrective_profile}
            if self.morphology is not None:
                d["morphology"] = self.morphology.to_json_dict()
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
_KEYS_V030 = _KEYS_V020 | {"correctives"}  # + optional "morphology"


def parse_spec(data: dict) -> CharacterSpec:
    if not isinstance(data, dict):
        raise SpecError("spec: expected object")
    version = data.get("schema_version")
    if version not in SUPPORTED_SCHEMA_VERSIONS:
        raise SpecError(f"unsupported schema_version {version!r} (supported: {', '.join(SUPPORTED_SCHEMA_VERSIONS)})")
    if version in MORPHOLOGY_SCHEMA_VERSIONS:
        keys = _KEYS_V030 | ({"morphology"} if "morphology" in data else set())
    else:
        keys = _KEYS_V010 if version == "0.1.0" else _KEYS_V020
    root = _expect_keys(data, "spec", keys)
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
    body_keys = {"age_years", "sex_morph", "muscle", "weight", "height", "proportions"}
    if version == "0.4.0" and isinstance(root["body"], dict) and "ancestry" in root["body"]:
        body_keys = body_keys | {"ancestry"}
    body = _expect_keys(root["body"], w, body_keys)
    ancestry = None
    if "ancestry" in body:
        an = _expect_keys(body["ancestry"], "spec.body.ancestry", set(ANCESTRY_KEYS))
        ancestry = Ancestry(**{k: _number(an, k, "spec.body.ancestry", 0.0, 1.0) for k in ANCESTRY_KEYS})
        if ancestry.african + ancestry.asian + ancestry.caucasian <= 0.0:
            raise SpecError("spec.body.ancestry: the weights must not all be 0")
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
    extra = {} if ancestry is None else {"ancestry": ancestry}
    if version in MORPHOLOGY_SCHEMA_VERSIONS:
        from agi_forge.character_lab.morphology import CORRECTIVE_PROFILES, parse_morphology

        cor = _expect_keys(root["correctives"], "spec.correctives", {"profile"})
        profile = _string(cor, "profile", "spec.correctives")
        if profile not in CORRECTIVE_PROFILES:
            raise SpecError(f"spec.correctives.profile {profile!r} not in {list(CORRECTIVE_PROFILES)}")
        extra["corrective_profile"] = profile
        if "morphology" in root:
            extra["morphology"] = parse_morphology(root["morphology"])
    return CharacterSpec(character_id=cid, seed=seed, backend=backend, body=body_v, pose=pose,
                         schema_version=version, body_variation=variation, export=ExportOptions(ex["texcoords"]),
                         **extra)


def migrate_spec(spec: CharacterSpec, to_version: str = "0.3.0", *,
                 corrective_profile: str = "none") -> tuple[CharacterSpec, dict]:
    """Explicit, deterministic migration of a 0.1.0/0.2.0 spec to 0.3.0.

    Every field keeps its value. The 0.1.0 defaults that were implicit become explicit
    (`body_variation` amplitude 0, `export.texcoords` false, so the static-v1 export
    profile is kept). No morphology block is added. With `corrective_profile="none"`
    (the default) the migrated spec asks for exactly the same geometry; choosing
    another profile is a geometry change, and the report says so."""
    from agi_forge.character_lab.morphology import CORRECTIVE_PROFILES

    if to_version != "0.3.0":
        raise SpecError(f"migration target {to_version!r} not supported (only '0.3.0')")
    if corrective_profile not in CORRECTIVE_PROFILES:
        raise SpecError(f"corrective profile {corrective_profile!r} not in {list(CORRECTIVE_PROFILES)}")
    if spec.schema_version in MORPHOLOGY_SCHEMA_VERSIONS:
        raise SpecError(f"spec is already {spec.schema_version}; nothing to migrate")
    changes = [{"field": "schema_version", "from": spec.schema_version, "to": "0.3.0"}]
    if spec.schema_version == "0.1.0":
        changes += [
            {"field": "body_variation", "from": "implicit (no variation)", "to": asdict(spec.body_variation)},
            {"field": "export", "from": "implicit (static-v1, no TEXCOORD_0)", "to": asdict(spec.export)},
        ]
    changes.append({"field": "correctives", "from": "absent (no correctives)", "to": {"profile": corrective_profile}})
    migrated = replace(spec, schema_version="0.3.0", corrective_profile=corrective_profile, morphology=None)
    preserving = corrective_profile == "none"
    report = {
        "method": MIGRATION_METHOD,
        "from_version": spec.schema_version,
        "to_version": "0.3.0",
        "source_spec_sha256": spec.sha256(),
        "migrated_spec_sha256": migrated.sha256(),
        "changes": changes,
        "morphology": "not added (absent = neutral)",
        "geometry_preserving": preserving,
        "note": ("same body, variation and export: the generated geometry is unchanged" if preserving else
                 f"corrective profile {corrective_profile!r} changes the geometry of the affected bodies"),
    }
    return migrated, report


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
