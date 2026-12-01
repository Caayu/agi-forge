"""Morphology contract `agi-forge.character-lab.morphology` (spec 0.3.0, v0.2B stage B0).

This module is the domain side of the Morphology Engine. It defines WHAT can be asked
for, in neutral anatomical terms, and how a request is validated, serialized and
reported. It does not deform anything: translating a request into backend parameters
is the job of a `MorphologyAdapter` living in `backends/` (B0 ships only the Anny
draft adapter, which refuses every non-neutral request until stage B2).

Three layers, never mixed (docs/MORPHOLOGY_CONTRACT.md §2):

- `frame` — skeletal proportions (segment lengths, breadths). Their effect is
  anthropometric: they are what B2A measures. Together with the macro `Body`
  controls they form the anthropometric layer.
- `soft_tissue` — regional muscle and adiposity: shape at (approximately) fixed
  skeleton. The body "condition", which may change for the same person.
- `identity` — craniofacial features and explicit asymmetry: what makes a person
  recognizable. Never compensated and never moved by a solver.

Anthropometric MEASUREMENTS are not morphology parameters: they are outputs (B2A) or
targets (anthropometry goal). The precedence between measurements and morphology is
the ordered `PRECEDENCE` below.

Controls are dimensionless, in [-1, 1], neutral 0. +1/-1 mean the catalog's validated
extreme in the direction named by `ControlDef.meaning`, after scale normalization
(`SCALE_NORMALIZATION_METHODS`). The validated extremes are measured in B2; until
then `ControlDef.validated_range` is None and no adapter may realize a non-zero value.
Since B2 the validated ranges are PER BACKEND: each adapter's binding data says which controls and
directions it validated (and refuses the others explicitly); `validated_range` stays None in the domain.

Bilateral controls: the symmetric value `s` goes in `controls`, the antisymmetric
value `a` in `asymmetry`; the character's left side gets `s + a`, the right side
`s - a` (glTF: +X is the character's left). Antisymmetric controls (a deviation of a
midline structure) exist only in `asymmetry`, positive towards the character's left.

No identifier in this module refers to a backend's internal control names, and the
"race" blend axes of any backend are excluded by design (decision 4 of the v0.2B
review): physical identity is described by independent anatomical features only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Protocol

from agi_forge.character_lab.spec import SpecError

MORPHOLOGY_SCHEMA = "agi-forge.character-lab.morphology"
# 0.1.0 (B0): catalog v1-draft.1, never realizable. 0.2.0 (B2): frozen catalog v1. Same block structure.
MORPHOLOGY_VERSION = "0.2.0"
SUPPORTED_MORPHOLOGY_VERSIONS = ("0.1.0", "0.2.0")

# Draft until stage B2 measures validated ranges and freezes it as "...catalog.v1".
# Any change to the draft list before the freeze bumps the draft number.
CATALOG_DRAFT = "agi-forge.morphology-catalog.v1-draft.1"
CATALOG = "agi-forge.morphology-catalog.v1"  # frozen in B2: same 65 controls as the draft
CATALOG_STATUS = "frozen"
CATALOG_STATUSES = {CATALOG_DRAFT: "draft", CATALOG: "frozen"}
CATALOG_OF_VERSION = {"0.1.0": CATALOG_DRAFT, "0.2.0": CATALOG}
SUPPORTED_CATALOGS = (CATALOG_DRAFT, CATALOG)

CONTROL_DOMAIN = (-1.0, 1.0)
NEUTRAL = 0.0
LAYERS = ("frame", "soft_tissue", "identity")
KINDS = ("midline", "bilateral", "antisymmetric")
SIDES = ("left", "right")

# Scale normalization. Backend shape deltas can be absolute (Anny's are: the same
# millimetres on any body), so the same request would mean proportionally more on a
# small head than on a large one. `anatomical_dimension.v1`: the backend coefficient of
# a control is multiplied by D(body) / D(reference) for the control's scale dimension,
# D measured on the macro-only body, reference = the catalog reference body (fixed in
# B2). `none`: no normalization (diagnostic use; the request then means "backend units").
SCALE_NORMALIZATION_METHODS = ("anatomical_dimension.v1", "none")
SCALE_DIMENSIONS = {
    "head_height": "vertex (top of head) to menton, metres, rest pose; measured on the macro-only body",
    "stature": "B2A `stature` of the macro-only body, metres",
}

# Asymmetry amplitude limits (provisional ARTISTIC choices, not population statistics;
# docs/MORPHOLOGY_CONTRACT.md §5). They bound |a| in normalized units.
ASYMMETRY_LIMIT_FACE = 0.25
ASYMMETRY_LIMIT_LIMBS = 0.10

# Terms that may never name a morphology control (decision 4: no ethnic categories as
# geometric parameters). Checked on every key so the refusal is explicit, not "unknown".
EXCLUDED_TERMS = ("race", "ethnic", "african", "asian", "caucasian")


class MorphologyError(SpecError):
    """Invalid morphology block (a kind of invalid spec input)."""


class IncompatibleMorphologyError(MorphologyError):
    """Each value is valid alone, but the combination cannot be honoured as asked."""

    def __init__(self, code: str, message: str):
        if code not in INCOMPATIBILITY_CODES:
            raise ValueError(f"unknown incompatibility code {code!r}")
        super().__init__(f"[{code}] {message}")
        self.code = code


class MorphologyNotRealizable(RuntimeError):
    """A valid request that the selected backend adapter cannot realize (yet). Raised
    before the backend runs, so no geometry is produced."""

    def __init__(self, message: str, blockers: tuple[str, ...]):
        super().__init__(message)
        self.blockers = blockers


INCOMPATIBILITY_CODES = (
    "side_outside_domain",  # |s| + |a| > 1: one side would leave [-1, 1]
    "compensation_overlaps_intent",  # a compensation set contains a control the request sets (or its asymmetry)
)
# Combinations that need an anthropometry goal to detect (a stature target with a
# stature-coupled control, retention below MIN_INTENT_RETENTION) belong to goal 0.2.0 (B3).


@dataclass(frozen=True)
class ControlDef:
    id: str
    layer: str
    region: str
    kind: str
    scale_dimension: str
    meaning: str  # what +1 does; -1 is the opposite
    stature_coupled: bool = False  # changes B2A stature (investigation §2.3): compensated by `height` or blocked when stature is a target
    asymmetry_limit: float = 0.0  # max |a|; 0 for midline controls
    validated_range: tuple[float, float] | None = None  # measured in B2; None = not realizable yet
    notes: str = ""


def _face(id_, region, kind, meaning, **kw):
    lim = ASYMMETRY_LIMIT_FACE if kind in ("bilateral", "antisymmetric") else 0.0
    return ControlDef(id_, "identity", region, kind, "head_height", meaning, asymmetry_limit=kw.pop("asymmetry_limit", lim), **kw)


def _body(id_, layer, region, kind, meaning, **kw):
    lim = ASYMMETRY_LIMIT_LIMBS if kind == "bilateral" else 0.0
    return ControlDef(id_, layer, region, kind, "stature", meaning, asymmetry_limit=kw.pop("asymmetry_limit", lim), **kw)


_CONTROLS = (
    # --- identity: craniofacial proportions
    _face("craniofacial.head_width", "craniofacial", "midline", "wider cranium and face"),
    _face("craniofacial.head_depth", "craniofacial", "midline", "deeper head (front to back)"),
    _face("craniofacial.head_height", "craniofacial", "midline", "taller head", stature_coupled=True),
    _face("craniofacial.occiput_depth", "craniofacial", "midline", "more projecting back of the head"),
    # --- identity: forehead and brow
    _face("forehead.height", "forehead", "midline", "taller forehead", stature_coupled=True),
    _face("forehead.projection", "forehead", "midline", "forehead projected forward"),
    _face("forehead.temple_width", "forehead", "midline", "wider temples"),
    _face("brow.ridge_projection", "brow", "midline", "more prominent supraorbital ridge"),
    _face("brow.height", "brow", "midline", "brows placed higher",
          notes="raises eyeball/eyelid contact (CL-B05): expect a narrow validated range"),
    _face("brow.angle", "brow", "midline", "outer brow raised relative to inner"),
    # --- identity: eyes
    _face("eyes.spacing", "eyes", "midline", "eyes set further apart"),
    _face("eyes.size", "eyes", "bilateral", "larger eye region"),
    _face("eyes.depth", "eyes", "bilateral", "more deep-set eyes"),
    _face("eyes.canthal_tilt", "eyes", "bilateral", "outer canthus higher than inner"),
    _face("eyes.aperture", "eyes", "bilateral", "taller palpebral fissure",
          notes="some backend controls of this region raise eyeball contact (CL-B05)"),
    _face("eyes.upper_lid_fold", "eyes", "bilateral", "upper eyelid crease placed higher (more exposed lid)"),
    _face("eyes.epicanthal_fold", "eyes", "bilateral", "more pronounced epicanthal fold"),
    _face("eyes.vertical_position", "eyes", "bilateral", "eyes placed higher"),
    # --- identity: nose
    _face("nose.length", "nose", "midline", "longer nose (nasion to subnasale)"),
    _face("nose.projection", "nose", "midline", "nose projected further from the face"),
    _face("nose.dorsum_convexity", "nose", "midline", "convex (humped) nasal dorsum; -1 concave",
          notes="two near-duplicate backend controls are merged here (investigation §2.2)"),
    _face("nose.bridge_width", "nose", "midline", "wider nasal bridge"),
    _face("nose.base_width", "nose", "midline", "wider nasal base"),
    _face("nose.alar_flare", "nose", "midline", "more flared alae"),
    _face("nose.tip_rotation", "nose", "midline", "upturned tip"),
    _face("nose.tip_width", "nose", "midline", "broader tip"),
    # --- identity: lips
    _face("lips.mouth_width", "lips", "midline", "wider mouth"),
    _face("lips.upper_volume", "lips", "midline", "fuller upper lip", notes="validate with the mouth regional detector"),
    _face("lips.lower_volume", "lips", "midline", "fuller lower lip", notes="validate with the mouth regional detector"),
    _face("lips.philtrum_depth", "lips", "midline", "deeper philtrum"),
    _face("lips.cupids_bow", "lips", "midline", "more defined Cupid's bow"),
    # --- identity: chin and jaw
    _face("chin.projection", "chin_jaw", "midline", "more projecting chin"),
    _face("chin.height", "chin_jaw", "midline", "taller chin"),
    _face("chin.width", "chin_jaw", "midline", "wider chin"),
    _face("jaw.mandible_width", "chin_jaw", "midline", "wider lower jaw (surface approximation; no gonial angle)"),
    _face("jaw.prognathism", "chin_jaw", "midline", "lower jaw forward relative to the upper face"),
    # --- identity: cheeks and ears
    _face("cheeks.zygomatic_prominence", "cheeks", "bilateral", "more prominent cheekbones"),
    _face("cheeks.malar_volume", "cheeks", "bilateral", "fuller malar soft tissue"),
    _face("ears.size", "ears", "bilateral", "larger ears"),
    _face("ears.protrusion", "ears", "bilateral", "ears stand further from the head"),
    _face("ears.lobe_size", "ears", "bilateral", "larger earlobes"),
    _face("ears.vertical_position", "ears", "bilateral", "ears placed higher"),
    # --- identity: deviations of midline structures (asymmetry only)
    _face("asymmetry.nose_deviation", "nose", "antisymmetric", "nose deviated towards the character's left"),
    _face("asymmetry.mouth_tilt", "lips", "antisymmetric", "mouth line raised on the character's left"),
    _face("asymmetry.jaw_deviation", "chin_jaw", "antisymmetric", "jaw and chin deviated towards the character's left"),
    _face("asymmetry.brow_height", "brow", "antisymmetric", "left brow higher than the right"),
    # --- frame: skeletal proportions (anthropometric layer)
    _body("frame.shoulder_breadth", "frame", "shoulder_girdle", "midline", "broader shoulders"),
    _body("frame.torso_length", "frame", "trunk", "midline", "longer torso", stature_coupled=True),
    _body("frame.neck_length", "frame", "neck", "midline", "longer neck", stature_coupled=True),
    _body("frame.pelvis_width", "frame", "trunk", "midline", "wider pelvis"),
    _body("frame.upper_arm_length", "frame", "upper_limb", "bilateral", "longer upper arms"),
    _body("frame.forearm_length", "frame", "upper_limb", "bilateral", "longer forearms"),
    _body("frame.thigh_length", "frame", "lower_limb", "bilateral", "longer thighs", stature_coupled=True),
    _body("frame.shank_length", "frame", "lower_limb", "bilateral", "longer shanks", stature_coupled=True),
    _body("frame.hand_size", "frame", "hand", "bilateral", "larger hands"),
    _body("frame.foot_size", "frame", "foot", "bilateral", "larger feet"),
    # --- soft tissue: regional muscle and adiposity
    _body("muscle.shoulder_arm", "soft_tissue", "upper_limb", "bilateral", "more deltoid and arm musculature"),
    _body("muscle.chest", "soft_tissue", "trunk", "midline", "more pectoral musculature"),
    _body("muscle.back", "soft_tissue", "trunk", "midline", "more latissimus musculature"),
    _body("muscle.leg", "soft_tissue", "lower_limb", "bilateral", "more thigh and calf musculature"),
    _body("adiposity.abdominal", "soft_tissue", "abdomen", "midline", "more abdominal adiposity"),
    _body("adiposity.gluteofemoral", "soft_tissue", "gluteofemoral", "midline", "more gluteal and thigh adiposity"),
    _body("adiposity.upper_limb", "soft_tissue", "upper_limb", "bilateral", "more arm adiposity"),
    _body("adiposity.lower_leg", "soft_tissue", "lower_limb", "bilateral", "more calf adiposity"),
    _body("adiposity.submental", "soft_tissue", "neck", "midline", "more submental adiposity (double chin)"),
)
CONTROLS: dict[str, ControlDef] = {c.id: c for c in _CONTROLS}

# Facial regions used by the diversity metrics (support of the regional controls).
DIVERSITY_REGIONS = ("nose", "lips", "eyes", "ears", "chin_jaw", "cheeks", "forehead", "brow")


@dataclass(frozen=True)
class CompensationSet:
    """Controls an anthropometric solve may move to absorb the measurement change of a
    morphology intent (investigation §2.4/§6.1). Never contains identity controls."""

    id: str
    members: tuple[str, ...]
    absorbs: tuple[str, ...]  # B2A target groups (anthropometry_goal.TARGETS[*].group)
    rationale: str


_COMPENSATION_SETS = (
    CompensationSet("soft_tissue.adiposity",
                    ("adiposity.abdominal", "adiposity.gluteofemoral", "adiposity.upper_limb", "adiposity.lower_leg",
                     "adiposity.submental"),
                    ("waist_girth", "hip_girth", "thigh_girth", "volume", "body_surface_area"),
                    "body recomposition: muscle added at fixed volume is offset by subcutaneous fat elsewhere"),
    CompensationSet("soft_tissue.muscle",
                    ("muscle.shoulder_arm", "muscle.chest", "muscle.back", "muscle.leg"),
                    ("thigh_girth", "volume", "body_surface_area"),
                    "fat redistributed at fixed volume is offset by regional muscle"),
    CompensationSet("frame.upper_limb", ("frame.upper_arm_length", "frame.forearm_length", "frame.hand_size"),
                    ("upper_arm_length", "forearm_length"),
                    "arm segment lengths are absorbed within the same limb"),
    CompensationSet("frame.lower_limb", ("frame.thigh_length", "frame.shank_length", "frame.foot_size"),
                    ("stature", "hip_joint_height", "knee_joint_height", "thigh_length", "shank_length"),
                    "leg segment lengths and stature are absorbed within the same limb"),
    CompensationSet("frame.trunk", ("frame.torso_length", "frame.neck_length", "frame.shoulder_breadth", "frame.pelvis_width"),
                    ("stature", "shoulder_joint_height", "shoulder_joint_breadth", "hip_joint_breadth"),
                    "trunk lengths and breadths are absorbed within the trunk"),
)
COMPENSATION_SETS: dict[str, CompensationSet] = {s.id: s for s in _COMPENSATION_SETS}

# Ordered precedence between the domain, measurements and morphology (first wins).
PRECEDENCE = (
    ("domain", "values outside the domain or the catalog are rejected when the spec is read; nothing is clamped"),
    ("fixed_body", "age_years and sex_morph are never changed by morphology, compensation or a solver"),
    ("identity", "identity controls and asymmetry are applied exactly as requested; never compensated or solved"),
    ("anthropometric_targets", "with an anthropometry goal, B2A targets within tolerance are hard constraints, met only by "
                               "the goal's free macro controls and the declared compensation sets"),
    ("morphology_intent", "frame and soft-tissue intent is kept at >= MIN_INTENT_RETENTION of the requested value; "
                          "a compensation set never moves a control the request sets"),
    ("incompatible", "if targets and intent cannot both hold, the result is `incompatible_request` with residuals and "
                     "retention reported; neither side is dropped silently"),
)
MIN_INTENT_RETENTION = 0.8  # investigation §7.2 item 7

# Order in which the parts of the geometry are evaluated (linear for a fixed body).
EVALUATION_ORDER = ("macro_body", "morphology", "asymmetry", "correctives", "regional_qc", "anthropometry")


@dataclass(frozen=True)
class CorrectiveDef:
    """An anatomical corrective: a versioned, sparse rest-shape delta driven by macro
    controls only (never by morphology controls), for a documented defect."""

    id: str
    addresses: str  # backlog item
    region: str
    activation: str  # "continuous": smooth gate, never toggled by a detector
    drivers: tuple[str, ...]  # Body fields the gate depends on
    zero_when: str
    max_displacement_mm: float
    max_b2a_change_tolerance: float  # in units of each B2A default tolerance
    runtime_verification: str


_CORRECTIVES_V1 = (
    # Region widened from the 4th/5th toes to all toes of each foot in B1 (round 1 found toe 2/3 contact at
    # sex 1 and very low height; CL-B04 acceptance covers "the toes"). Contract change recorded in B1 docs.
    CorrectiveDef("toes.lateral_separation", "CL-B04", "foot.toes", "continuous", ("sex_morph", "height"),
                  "sex_morph = 0 (male bodies stay bit-identical)", 1.0, 0.05,
                  "regional toe detector; residual pairs -> deterministic per-body separation, recorded"),
    CorrectiveDef("lips.commissure_separation", "CL-B03", "mouth.commissures", "continuous",
                  ("sex_morph", "height", "age_years"),
                  "height = 1 (every gate carries 1 - height); otherwise always applied (decision 1: continuous, "
                  "not detector-triggered)", 1.0, 0.05,
                  "regional mouth detector, also with jaw open; residual pairs -> deterministic per-body separation, "
                  "recorded"),
)
CORRECTIVE_PROFILE_NONE = "none"
CORRECTIVE_PROFILE_V1 = "agi-forge.correctives.v1"
CORRECTIVE_PROFILES: dict[str, tuple[CorrectiveDef, ...]] = {
    CORRECTIVE_PROFILE_NONE: (),
    CORRECTIVE_PROFILE_V1: _CORRECTIVES_V1,
}


@dataclass(frozen=True)
class Criterion:
    id: str
    metric: str
    unit: str
    comparator: str  # ">=", "<=", ">", "==", or "pending"
    value: float | None
    status: str  # "approved" | "provisional" | "pending_B4"
    basis: str


# Acceptance criteria approved in direction by the owner (decision 3). Changing a value
# is an owner decision recorded in docs/MORPHOLOGY_CONTRACT.md, never a test fix.
# Owner, B1 review: the diversity criteria are approved as GEOMETRIC metrics, not as a guarantee
# of perceptual diversity; the asymmetry amplitudes 0.25 (face) and 0.10 (limbs) are approved
# provisionally; the per-region asymmetry index is defined in B4.
DIVERSITY_CRITERIA = (
    Criterion("diversity.collection_size", "faces in the reference collection, all on the same body", "count", ">=", 10,
              "approved", "investigation §7.2 item 6"),
    Criterion("diversity.head_shape_mean", "mean pairwise head shape distance: RMS residual after similarity "
              "Procrustes over the head vertices", "mm", ">=", 3.0, "approved",
              "measured references: 6 authored presets on one body 2.54; 6 v0.1B bodies 2.73"),
    Criterion("diversity.head_shape_min", "minimum pairwise head shape distance (same metric)", "mm", ">=", 1.5,
              "approved", "measured references: presets 1.49; v0.1B 0.13 (CL-B01)"),
    Criterion("diversity.regional_threshold", "regional RMS distance that counts as a regional contribution", "mm",
              ">=", 1.0, "approved", "investigation §7.2 item 6"),
    Criterion("diversity.regional_coverage", "facial regions (DIVERSITY_REGIONS) with a regional contribution in "
              "at least one pair", "regions", ">=", 5, "approved", "investigation §7.2 item 6 (5 of 8)"),
)
ASYMMETRY_CRITERIA = (
    Criterion("asymmetry.control_limit_face", "|a| of facial bilateral and antisymmetric controls", "normalized",
              "<=", ASYMMETRY_LIMIT_FACE, "approved_provisional",
              "artistic choice: at weight 1 the backend's facial asymmetry targets move 0.9-10.5 mm, judged too much "
              "(investigation §6.3)"),
    Criterion("asymmetry.control_limit_limbs", "|a| of limb bilateral controls", "normalized", "<=",
              ASYMMETRY_LIMIT_LIMBS, "approved_provisional",
              "artistic choice: whole-segment differences are visible and affect rig symmetry; trunk asymmetry excluded"),
    Criterion("asymmetry.index_floor", "regional asymmetry index RMS(|p - M(p)|/2), mirror M about X = 0, when any "
              "asymmetry is requested", "mm", ">", 0.01, "provisional",
              "numerical floor: current bodies measure 0.0 (max 0.0026 mm RMS on cl-b04)"),
    Criterion("asymmetry.index_band", "per-region band of the asymmetry index", "mm", "pending", None, "pending_B4",
              "no published range verified; set after the first seeded collection and human review"),
    Criterion("asymmetry.new_intersections", "skin/skin intersection pairs added by asymmetry", "pairs", "==", 0,
              "approved", "investigation §7.2 item 8"),
)


def _finite(v: object, where: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise MorphologyError(f"{where}: expected finite number")
    v = float(v)
    return 0.0 if v == 0.0 else v  # -0.0 -> 0.0: equal requests serialize identically


def _check_name(key: object, where: str) -> str:
    if not isinstance(key, str):
        raise MorphologyError(f"{where}: control names must be strings")
    low = key.lower()
    for term in EXCLUDED_TERMS:
        if term in low:
            raise MorphologyError(f"{where}.{key}: ethnic categories are not geometric parameters; describe the "
                                  "anatomy with independent catalog controls")
    if key not in CONTROLS:
        raise MorphologyError(f"{where}.{key}: not in catalog {CATALOG}")
    return key


@dataclass(frozen=True)
class MorphologySpec:
    """A validated morphology request. Values are stored sorted by control id."""

    version: str = MORPHOLOGY_VERSION
    catalog: str = CATALOG
    scale_normalization: str = "anatomical_dimension.v1"
    controls: tuple[tuple[str, float], ...] = ()
    asymmetry: tuple[tuple[str, float], ...] = ()
    compensation_sets: tuple[str, ...] = ()

    def controls_dict(self) -> dict[str, float]:
        return dict(self.controls)

    def asymmetry_dict(self) -> dict[str, float]:
        return dict(self.asymmetry)

    def is_neutral(self) -> bool:
        return all(v == 0.0 for _, v in self.controls) and all(v == 0.0 for _, v in self.asymmetry)

    def intent(self) -> dict[str, float]:
        """Controls the request moves away from neutral (symmetric or antisymmetric part)."""
        out = {k: v for k, v in self.controls if v != 0.0}
        for k, v in self.asymmetry:
            if v != 0.0:
                out.setdefault(k, 0.0)
        return out

    def sides(self) -> dict[str, dict[str, float]]:
        """Per-side values of every bilateral control the request touches: left = s + a, right = s - a."""
        s, a = self.controls_dict(), self.asymmetry_dict()
        out = {}
        for cid in sorted(set(s) | set(a)):
            if CONTROLS[cid].kind == "bilateral" and (s.get(cid, 0.0) != 0.0 or a.get(cid, 0.0) != 0.0):
                sym, anti = s.get(cid, 0.0), a.get(cid, 0.0)
                out[cid] = {"left": sym + anti, "right": sym - anti}
        return out

    def to_json_dict(self) -> dict:
        return {
            "schema": MORPHOLOGY_SCHEMA,
            "version": self.version,
            "catalog": self.catalog,
            "scale_normalization": self.scale_normalization,
            "controls": dict(self.controls),
            "asymmetry": dict(self.asymmetry),
            "compensation_sets": list(self.compensation_sets),
        }


_REQUIRED = {"schema", "version", "catalog", "scale_normalization"}
_OPTIONAL = {"controls", "asymmetry", "compensation_sets"}


def parse_morphology(obj: object, where: str = "spec.morphology") -> MorphologySpec:
    if not isinstance(obj, dict):
        raise MorphologyError(f"{where}: expected object")
    missing, extra = _REQUIRED - obj.keys(), obj.keys() - _REQUIRED - _OPTIONAL
    if missing:
        raise MorphologyError(f"{where}: missing {sorted(missing)}")
    if extra:
        raise MorphologyError(f"{where}: unknown keys {sorted(extra)}")
    if obj["schema"] != MORPHOLOGY_SCHEMA:
        raise MorphologyError(f"{where}.schema must be {MORPHOLOGY_SCHEMA!r}")
    if obj["version"] not in SUPPORTED_MORPHOLOGY_VERSIONS:
        raise MorphologyError(f"{where}.version {obj['version']!r} not in {list(SUPPORTED_MORPHOLOGY_VERSIONS)}")
    if obj["catalog"] not in SUPPORTED_CATALOGS:
        raise MorphologyError(f"{where}.catalog {obj['catalog']!r} not in {list(SUPPORTED_CATALOGS)}")
    if obj["catalog"] != CATALOG_OF_VERSION[obj["version"]]:
        raise MorphologyError(f"{where}: block version {obj['version']} goes with catalog "
                              f"{CATALOG_OF_VERSION[obj['version']]!r}, not {obj['catalog']!r}")
    if obj["scale_normalization"] not in SCALE_NORMALIZATION_METHODS:
        raise MorphologyError(f"{where}.scale_normalization {obj['scale_normalization']!r} not in "
                              f"{list(SCALE_NORMALIZATION_METHODS)}")

    lo, hi = CONTROL_DOMAIN
    controls = obj.get("controls", {})
    if not isinstance(controls, dict):
        raise MorphologyError(f"{where}.controls: expected object")
    sym: dict[str, float] = {}
    for key, value in controls.items():
        cid = _check_name(key, f"{where}.controls")
        if CONTROLS[cid].kind == "antisymmetric":
            raise MorphologyError(f"{where}.controls.{cid}: antisymmetric control; set it in `asymmetry`")
        v = _finite(value, f"{where}.controls.{cid}")
        if not lo <= v <= hi:
            raise MorphologyError(f"{where}.controls.{cid}={v} outside [{lo}, {hi}]")
        sym[cid] = v

    asym_in = obj.get("asymmetry", {})
    if not isinstance(asym_in, dict):
        raise MorphologyError(f"{where}.asymmetry: expected object")
    anti: dict[str, float] = {}
    for key, value in asym_in.items():
        cid = _check_name(key, f"{where}.asymmetry")
        c = CONTROLS[cid]
        if c.kind == "midline":
            raise MorphologyError(f"{where}.asymmetry.{cid}: midline control has no sides")
        v = _finite(value, f"{where}.asymmetry.{cid}")
        if abs(v) > c.asymmetry_limit:
            raise MorphologyError(f"{where}.asymmetry.{cid}={v} outside [-{c.asymmetry_limit}, {c.asymmetry_limit}]")
        anti[cid] = v
        if c.kind == "bilateral" and abs(sym.get(cid, 0.0)) + abs(v) > hi:
            raise IncompatibleMorphologyError(
                "side_outside_domain",
                f"{where}: {cid} symmetric {sym.get(cid, 0.0)} with asymmetry {v} puts one side outside [{lo}, {hi}]")

    sets_in = obj.get("compensation_sets", [])
    if not isinstance(sets_in, list) or not all(isinstance(s, str) for s in sets_in):
        raise MorphologyError(f"{where}.compensation_sets: expected a list of strings")
    if len(set(sets_in)) != len(sets_in):
        raise MorphologyError(f"{where}.compensation_sets: duplicates")
    for s in sets_in:
        if s not in COMPENSATION_SETS:
            raise MorphologyError(f"{where}.compensation_sets: unknown set {s!r} (known: {sorted(COMPENSATION_SETS)})")

    spec = MorphologySpec(
        version=obj["version"], catalog=obj["catalog"], scale_normalization=obj["scale_normalization"],
        controls=tuple(sorted(sym.items())), asymmetry=tuple(sorted(anti.items())),
        compensation_sets=tuple(sorted(sets_in)),
    )
    intent = spec.intent()
    for s in spec.compensation_sets:
        overlap = sorted(set(COMPENSATION_SETS[s].members) & intent.keys())
        if overlap:
            raise IncompatibleMorphologyError(
                "compensation_overlaps_intent",
                f"{where}: compensation set {s!r} would move {overlap}, which the request sets")
    return spec


# ---------------------------------------------------------------------------------------
# Backend translation contract. Implementations live in `backends/` (only they may know
# backend control names); the domain sees a plan with an opaque parameter payload.


@dataclass(frozen=True)
class MorphologyPlan:
    adapter: str
    adapter_version: str
    backend: str
    catalog: str
    corrective_profile: str
    realizable: bool
    blockers: tuple[str, ...] = ()
    scale_dimensions: tuple[str, ...] = ()  # body dimensions the backend must measure to normalize
    backend_parameters: dict = field(default_factory=dict)  # opaque; recorded under the backend section only

    def to_json_dict(self) -> dict:
        return {
            "adapter": self.adapter, "adapter_version": self.adapter_version, "backend": self.backend,
            "catalog": self.catalog, "corrective_profile": self.corrective_profile, "realizable": self.realizable,
            "blockers": list(self.blockers), "scale_dimensions": list(self.scale_dimensions),
        }


class MorphologyAdapter(Protocol):
    """Translates a Forge morphology request into one backend's parameters."""

    name: str
    version: str
    backend: str

    def supported_catalogs(self) -> tuple[str, ...]: ...

    def supported_corrective_profiles(self) -> tuple[str, ...]: ...

    def plan(self, morphology: MorphologySpec | None, corrective_profile: str) -> MorphologyPlan: ...


def report(morphology: MorphologySpec | None, corrective_profile: str, plan: MorphologyPlan) -> dict:
    """The `morphology` section of a generation record 0.3.0 (diagnostics and traceability)."""
    present = morphology is not None
    neutral = (not present) or morphology.is_neutral()
    requested: dict[str, dict] = {layer: {} for layer in LAYERS}
    if present:
        for cid, v in morphology.controls:
            if v != 0.0:
                requested[CONTROLS[cid].layer][cid] = {"symmetric": v}
        for cid, v in morphology.asymmetry:
            if v != 0.0:
                requested[CONTROLS[cid].layer].setdefault(cid, {})["antisymmetric"] = v
    stature = sorted(cid for layer in requested.values() for cid in layer if CONTROLS[cid].stature_coupled)
    sets = list(morphology.compensation_sets) if present else []
    return {
        "contract": {"schema": MORPHOLOGY_SCHEMA, "version": morphology.version if present else None},
        "present": present,
        "neutral": neutral,
        "catalog": {"id": morphology.catalog if present else None,
                    "status": CATALOG_STATUSES[morphology.catalog] if present else None},
        "scale_normalization": morphology.scale_normalization if present else None,
        "requested": requested,
        "sides": morphology.sides() if present else {},
        "stature_coupled_requested": stature,
        "compensation": {"sets": sets, "active": False,
                         "reason": "no anthropometry goal: compensation only runs inside an A2B solve (B3)" if sets
                         else "no compensation set requested"},
        "correctives": {"profile": corrective_profile,
                        "declared": [c.id for c in CORRECTIVE_PROFILES[corrective_profile]], "applied": []},
        "adapter": plan.to_json_dict(),
        "geometry_effect": ("none" if corrective_profile == CORRECTIVE_PROFILE_NONE else "correctives") if neutral
        else "morphology",
    }
