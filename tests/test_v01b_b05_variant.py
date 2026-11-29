"""Regression case: short elderly male (cl-b05) and its height 0.24 variant.

cl-b05 (height 0.18) stays in the collection as a permanent anatomical regression
case. The variant changes ONLY height to 0.24 and shows that raising height does
not remove the mouth-corner intersection for this body: the cause is the
interaction of advanced age with low height (backlog CL-B03). Increasing height
is not an accepted fix; short people must be supported without facial defects.
"""

import hashlib
import json

import pytest
from conftest import GOLDEN, REPO

pytest.importorskip("anny")
pytestmark = pytest.mark.anny

from agi_forge.character_lab import anatomy_qc  # noqa: E402
from agi_forge.character_lab.backends.anny_backend import AnnyBackend  # noqa: E402
from agi_forge.character_lab.generate import compare_records, generate  # noqa: E402
from agi_forge.character_lab.spec import BackendRef, Body, load_spec  # noqa: E402

ORIGINAL = REPO / "specs" / "characters" / "v0.1B" / "cl-b05-m79-short-slight.json"
VARIANT = REPO / "specs" / "characters" / "v0.1B" / "variants" / "cl-b05-m79-short-slight-h024.json"
VID = "cl-b05-m79-short-slight-h024"
GOLD = GOLDEN["v0.1B-variants"][VID]
ART = REPO / "artifacts" / "v0.1B" / "variants" / VID
REF = BackendRef("anny", "0.6.2", "anny", "anny")


def _mouth_pairs(body: Body) -> int:
    res = AnnyBackend().generate(REF, body, "rest")
    a = anatomy_qc.analyze(res.mesh, res.landmarks)
    return a["self_intersection_regions_nearest_keypoint"].get("body_body", {}).get("nose", 0)


def test_original_regression_case_is_preserved():
    spec = load_spec(ORIGINAL)
    assert spec.body.height == 0.18
    gold = GOLDEN["v0.1B-collection"]["cl-b05-m79-short-slight"]
    assert gold["self_intersections_by_kind"]["body_body"] == 16  # mouth corners, kept on purpose


def test_variant_differs_only_in_height():
    a, b = load_spec(ORIGINAL), load_spec(VARIANT)
    da, db = a.body.__dict__, b.body.__dict__
    assert {k for k in da if da[k] != db[k]} == {"height"} and db["height"] == 0.24
    assert (a.body_variation, a.export, a.backend) == (b.body_variation, b.export, b.backend)


def test_variant_matches_golden_and_committed_artifacts(tmp_path):
    rec = generate(load_spec(VARIANT), tmp_path, uv_checker=True)
    assert rec["mesh"]["geometry_sha256"] == GOLD["geometry_sha256"]
    assert rec["glb"]["sha256"] == GOLD["glb_sha256"]
    assert rec["uv_checker_glb"]["sha256"] == GOLD["uv_checker_glb_sha256"]
    committed = json.loads((ART / f"{VID}.record.json").read_text(encoding="utf-8"))
    assert compare_records(rec, committed)["same_canonical_record"]
    assert hashlib.sha256((ART / f"{VID}.glb").read_bytes()).hexdigest() == GOLD["glb_sha256"]
    # Raising height to 0.24 does NOT remove the mouth-corner intersection for this body.
    assert rec["anatomy_qc"]["self_intersections_by_kind"] == GOLD["self_intersections_by_kind"]
    areas = {f["area"]: f["triangle_pairs"] for f in rec["anatomy_qc"]["findings"]}
    assert areas["mouth corners (lip commissures)"] == 16


def test_mouth_intersection_is_age_times_low_height_interaction():
    b05_h024 = load_spec(VARIANT).body
    assert _mouth_pairs(b05_h024) == 16
    young = Body(30.0, b05_h024.sex_morph, b05_h024.muscle, b05_h024.weight, 0.24, b05_h024.proportions)
    assert _mouth_pairs(young) == 0
