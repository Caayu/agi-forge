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
    """Effective bodies of every character spec and every resolved v0.2A fit spec in the repository."""
    paths = sorted((REPO / "specs" / "characters").rglob("*.json")) + \
        sorted((REPO / "artifacts" / "v0.2A" / "fits").rglob("*.spec.json"))
    out = {}
    for p in paths:
        spec = load_spec(p)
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


def _assert_independent():
    """Per corrective: no validation body of a corrective is one of ITS training bodies. (A toe training
    body may appear in the lip grid: the lip corrective never saw it; only lip regions are judged there.)"""
    key = lambda b: tuple(vars(b).values())  # noqa: E731
    for train, val in ((TOES_TRAINING, toes_validation()), (LIPS_TRAINING, lips_validation())):
        seen = {key(b) for b in train.values()}
        for name, b in val.items():
            assert key(b) not in seen, f"validation body {name} is a training body of the same corrective"


_assert_independent()
