"""Training and validation samples of the correctives profile agi-forge.correctives.v1 (v0.2B B1).

FIXED BEFORE ANY FIELD WAS BUILT OR EVALUATED (committed on its own, ahead of the data).
Changing a sample after seeing results requires recording why and adding a new,
independent validation sample (docs/CORRECTIVES_v0.2B_B1.md, "Amostras").

- Training: the bodies whose per-body separation fields are fitted. CL-B04 adds height
  (Anny's min/max-height weights) to the investigation's sex_morph training; CL-B03 keeps
  the investigation's four training bodies.
- Validation: investigation §7.2 items 3 and 4, plus every relevant body of the repository.
  No validation body is a training body (asserted below).
"""

from __future__ import annotations

import sys
from itertools import product
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from agi_forge.character_lab.spec import Body, load_spec  # noqa: E402
from agi_forge.character_lab.variation import apply_variation  # noqa: E402

SAMPLES_VERSION = "agi-forge.corrective-samples.v1"


def body(age=30.0, sex=0.0, muscle=0.5, weight=0.5, height=0.5, proportions=0.5) -> Body:
    return Body(age_years=float(age), sex_morph=float(sex), muscle=float(muscle), weight=float(weight),
                height=float(height), proportions=float(proportions))


# The pinned CL-B03 negative-regression bodies (tests/test_v01b_b05_variant.py PINNED_BODIES).
B05 = dict(sex=0.0, muscle=0.2, weight=0.3, proportions=0.3)
PINNED_CL_B03 = {
    "cl-b05-m79-short-slight": body(age=79, height=0.18, **B05),
    "cl-b05-m79-short-slight-h024": body(age=79, height=0.24, **B05),
}

# ------------------------------------------------------------------------------ training
TOES_TRAINING = {f"toes_train_s{s}_h{h}": body(age=30, sex=s, height=h)
                 for s, h in product((0.25, 0.5, 0.75, 1.0), (0.2, 0.5, 0.8))}
# The investigation trained on (79, 0.18) with the cl-b05 body, which IS the pinned regression body
# cl-b05-m79-short-slight. B1 validates on the pinned bodies, so that training body is replaced by
# (79, 0.12) — same age, lower height, not in any validation set — before any evaluation.
LIPS_TRAINING = {f"lips_train_age{a}_h{h:.2f}": body(age=a, height=h, **B05)
                 for a, h in ((30, 0.18), (65, 0.24), (79, 0.12), (90, 0.30))}

# ------------------------------------------------------------------------------ validation
TOES_SEX = tuple(k * 0.125 for k in range(9))  # 0 .. 1 step 0.125
TOES_HEIGHT = (0.05, 0.275, 0.5, 0.725, 0.95)  # five levels in [0.05, 0.95]
TOES_AGE = (18, 42, 66, 90)  # four levels in [18, 90]
LIPS_AGE = (18, 30, 42, 54, 66, 79, 90)
LIPS_HEIGHT = (0.0, 0.05, 0.1, 0.18, 0.24, 0.3, 0.4, 0.5)  # investigation: height 0.0-0.5
LIPS_SEX = (0.0, 0.25, 0.5)
LIPS_EXTREME_BASE = tuple(product((18, 54, 90), (0.0, 0.18, 0.5)))  # (age, height) at sex 0
JAW_OPEN = (0.25, 0.5, 1.0)


def toes_grid() -> dict[str, Body]:
    return {f"toes_grid_s{s:.3f}_h{h}_age{a}": body(age=a, sex=s, height=h)
            for s, h, a in product(TOES_SEX, TOES_HEIGHT, TOES_AGE)}


def lips_grid() -> dict[str, Body]:
    out = {f"lips_grid_s{s}_age{a}_h{h:.2f}": body(age=a, sex=s, height=h)
           for s, a, h in product(LIPS_SEX, LIPS_AGE, LIPS_HEIGHT)}
    for (a, h), (ctrl, v) in product(LIPS_EXTREME_BASE, product(("muscle", "weight", "proportions"), (0.0, 1.0))):
        out[f"lips_extreme_{ctrl}{v:.0f}_age{a}_h{h:.2f}"] = body(age=a, height=h, **{ctrl: v})
    return out


def repository_bodies() -> dict[str, Body]:
    """Effective bodies of every character spec and every resolved v0.2A fit spec in the repository.

    Pinned to the set that existed when the samples were fixed (11ff3ca): the v0.1A/v0.1B character specs
    and the v0.2A fits (18 bodies). Later specs (specs/characters/v0.2B, spec 0.3.0) are NOT added."""
    paths = sorted(p for p in (REPO / "specs" / "characters").rglob("*.json") if "v0.2B" not in p.parts) + \
        sorted((REPO / "artifacts" / "v0.2A" / "fits").rglob("*.spec.json"))
    out = {}
    for p in paths:
        spec = load_spec(p)
        if spec.schema_version not in ("0.1.0", "0.2.0"):
            continue
        b = spec.body if spec.schema_version == "0.1.0" else apply_variation(spec.seed, spec.body, spec.body_variation)[0]
        out[f"repo_{spec.character_id}"] = b
    return out


def toes_validation() -> dict[str, Body]:
    return {**toes_grid(), **repository_bodies()}


def lips_validation() -> dict[str, Body]:
    return {**lips_grid(), **{f"pinned_{k}": v for k, v in PINNED_CL_B03.items()}, **repository_bodies()}


def describe() -> dict:
    """JSON description recorded in the manifest."""
    return {
        "version": SAMPLES_VERSION,
        "toes": {"training": {k: vars(v) for k, v in TOES_TRAINING.items()},
                 "validation": {"grid": {"sex_morph": list(TOES_SEX), "height": list(TOES_HEIGHT), "age_years": list(TOES_AGE),
                                         "other_controls": 0.5, "count": len(toes_grid())},
                                "repository_bodies": sorted(repository_bodies())}},
        "lips": {"training": {k: vars(v) for k, v in LIPS_TRAINING.items()},
                 "validation": {"grid": {"sex_morph": list(LIPS_SEX), "age_years": list(LIPS_AGE), "height": list(LIPS_HEIGHT),
                                         "other_controls": 0.5},
                                "extremes": {"base_age_height_at_sex0": [list(x) for x in LIPS_EXTREME_BASE],
                                             "one_at_a_time": {"muscle": [0, 1], "weight": [0, 1], "proportions": [0, 1]}},
                                "count_grid_and_extremes": len(lips_grid()),
                                "pinned_cl_b03": {k: vars(v) for k, v in PINNED_CL_B03.items()},
                                "repository_bodies": sorted(repository_bodies()),
                                "jaw_open": list(JAW_OPEN)}},
    }


# ============================================================================== revision 2 (data r2)
# Added after round 1 (artifacts/v0.2B/correctives/round1) failed CL-B04 and showed mouth contact in
# female-ish bodies at very low height and old age. Round-1 validation bodies are no longer independent
# for r2: they are re-run as a REGRESSION set. The round-2 sets below were fixed together with the r2
# training, before the r2 data was built or evaluated, and share no body with any r2 training set.
SAMPLES_VERSION_R2 = "agi-forge.corrective-samples.v2"
TOES_TRAINING_R2 = {**{f"toes_r2_age30_s{s}_h{h}": body(age=30, sex=s, height=h)
                       for s, h in product((0.25, 0.5, 0.75, 1.0), (0.0, 0.25, 0.5, 0.75, 1.0))},
                    **{f"toes_r2_age70_s{s}_h{h}": body(age=70, sex=s, height=h)
                       for s, h in product((0.5, 1.0), (0.0, 0.5, 1.0))}}
LIPS_TRAINING_R2 = {**LIPS_TRAINING,
                    "lips_r2_s1_age85_h0.00": body(age=85, sex=1.0, height=0.0),
                    "lips_r2_s1_age90_h0.00": body(age=90, sex=1.0, height=0.0),
                    "lips_r2_s0.75_age79_h0.00": body(age=79, sex=0.75, height=0.0)}
TOES2_SEX = tuple(0.0625 + 0.125 * k for k in range(8)) + (1.0,)
TOES2_HEIGHT = (0.02, 0.15, 0.4, 0.6, 0.85, 0.98)
TOES2_AGE = (25, 55, 80)
LIPS2_SEX = (0.0, 0.125, 0.375, 0.625, 0.875, 1.0)
LIPS2_AGE = (24, 48, 72, 86)
LIPS2_HEIGHT = (0.02, 0.08, 0.14, 0.21, 0.35, 0.45)
LIPS2_EXTREME_BASE = tuple(product((24, 86), (0.02, 0.21)))


def toes_grid_r2() -> dict[str, Body]:
    return {f"toes2_s{s:.4f}_h{h}_age{a}": body(age=a, sex=s, height=h)
            for s, h, a in product(TOES2_SEX, TOES2_HEIGHT, TOES2_AGE)}


def lips_grid_r2() -> dict[str, Body]:
    out = {f"lips2_s{s}_age{a}_h{h:.2f}": body(age=a, sex=s, height=h)
           for s, a, h in product(LIPS2_SEX, LIPS2_AGE, LIPS2_HEIGHT)}
    for (a, h), (ctrl, v) in product(LIPS2_EXTREME_BASE, product(("muscle", "weight", "proportions"), (0.0, 1.0))):
        out[f"lips2_extreme_{ctrl}{v:.0f}_age{a}_h{h:.2f}"] = body(age=a, height=h, **{ctrl: v})
    return out


def describe_r2() -> dict:
    return {
        "version": SAMPLES_VERSION_R2,
        "reason": "round 1 failed CL-B04 (toe 2/3 contact at height 0.05, residual at sex 0.5) and showed mouth "
                  "contact at sex 0.625-1, height 0.05, age 90; r2 changes the training and the gates, so a new "
                  "independent validation sample is required",
        "toes": {"training": {k: vars(v) for k, v in TOES_TRAINING_R2.items()},
                 "validation_independent": {"sex_morph": list(TOES2_SEX), "height": list(TOES2_HEIGHT),
                                            "age_years": list(TOES2_AGE), "other_controls": 0.5,
                                            "count": len(toes_grid_r2())},
                 "regression_seen_in_round_1": "round-1 toe validation set (180 grid + 18 repository bodies)"},
        "lips": {"training": {k: vars(v) for k, v in LIPS_TRAINING_R2.items()},
                 "validation_independent": {"sex_morph": list(LIPS2_SEX), "age_years": list(LIPS2_AGE),
                                            "height": list(LIPS2_HEIGHT), "other_controls": 0.5,
                                            "extremes_at_sex0": {"age_height": [list(x) for x in LIPS2_EXTREME_BASE],
                                                                 "one_at_a_time": ["muscle", "weight", "proportions"]},
                                            "count": len(lips_grid_r2()), "jaw_open": list(JAW_OPEN)},
                 "regression_seen_in_round_1": "round-1 lip validation set, both pinned bodies, repository bodies"},
    }


def _assert_independent():
    """Per corrective: no validation body of a corrective is one of ITS training bodies. (A toe training
    body may appear in the lip grid: the lip corrective never saw it; only lip regions are judged there.)"""
    key = lambda b: tuple(vars(b).values())  # noqa: E731
    for train, val in ((TOES_TRAINING, toes_validation()), (LIPS_TRAINING, lips_validation()),
                       (TOES_TRAINING_R2, toes_grid_r2()), (LIPS_TRAINING_R2, lips_grid_r2())):
        seen = {key(b) for b in train.values()}
        for name, b in val.items():
            assert key(b) not in seen, f"validation body {name} is a training body of the same corrective"


_assert_independent()
