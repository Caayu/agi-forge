"""Permanent NEGATIVE regression cases: short elderly male (cl-b05) and its height 0.24 variant.

Both currently show the mouth-corner intersection (backlog CL-B03). They stay as they
are until the future Morphology Engine removes the defect WITHOUT changing their age,
height or proportions: the bodies are pinned below, and the strict xfail turns into a
failure the day the defect disappears, so the fix has to be acknowledged explicitly.
Observed so far (not a general rule, see anatomy_qc._MOUTH): raising height to 0.24
does not remove the intersection for this body; setting age to 30 does.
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
RECORDS_R2 = REPO / "artifacts" / "v0.1B" / "records" / "diagnosis-r2"
PINNED_BODIES = {  # changing these to make the defect disappear is not an accepted fix
    "cl-b05-m79-short-slight": {"age_years": 79.0, "sex_morph": 0.0, "muscle": 0.2, "weight": 0.3, "height": 0.18,
                                "proportions": 0.3},
    VID: {"age_years": 79.0, "sex_morph": 0.0, "muscle": 0.2, "weight": 0.3, "height": 0.24, "proportions": 0.3},
}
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
    committed = json.loads((RECORDS_R2 / f"{VID}.record.json").read_text(encoding="utf-8"))
    assert compare_records(rec, committed)["same_canonical_record"]
    assert hashlib.sha256((ART / f"{VID}.glb").read_bytes()).hexdigest() == GOLD["glb_sha256"]
    # Raising height to 0.24 does NOT remove the mouth-corner intersection for this body.
    assert rec["anatomy_qc"]["self_intersections_by_kind"] == GOLD["self_intersections_by_kind"]
    areas = {f["area"]: f["triangle_pairs"] for f in rec["anatomy_qc"]["findings"]}
    assert areas["mouth corners (lip commissures)"] == 16


def test_observed_b05_body_mouth_present_at_height_024_absent_when_age_30():
    """Two observed conditions behind the r2 diagnosis; not a general rule (see anatomy_qc._MOUTH)."""
    b05_h024 = load_spec(VARIANT).body
    assert _mouth_pairs(b05_h024) == 16
    young = Body(30.0, b05_h024.sex_morph, b05_h024.muscle, b05_h024.weight, 0.24, b05_h024.proportions)
    assert _mouth_pairs(young) == 0


def test_negative_regression_bodies_are_pinned():
    for path in (ORIGINAL, VARIANT):
        spec = load_spec(path)
        assert spec.body.__dict__ == PINNED_BODIES[spec.character_id], spec.character_id
        assert spec.body_variation.amplitude == 0.0


def test_current_diagnosis_of_the_negative_cases():
    for cid in PINNED_BODIES:
        rec = json.loads((RECORDS_R2 / f"{cid}.record.json").read_text(encoding="utf-8"))
        (mouth,) = [f for f in rec["anatomy_qc"]["findings"] if f["area"] == "mouth corners (lip commissures)"]
        assert mouth["triangle_pairs"] == 16
        assert mouth["diagnosis"]["classification"] == "harmful_geometric_defect"
        assert mouth["diagnosis"]["hypothesis_status"].startswith("not generalized")


@pytest.mark.xfail(strict=True, reason="CL-B03 open: the Morphology Engine must remove the lip-commissure "
                                       "intersection of cl-b05 and its h024 variant without changing age, height or "
                                       "proportions. When this XPASSes, record the fix and update the goldens.")
def test_future_fix_removes_mouth_intersection_without_changing_the_body():
    for cid, body in PINNED_BODIES.items():
        assert _mouth_pairs(Body(**body)) == 0, cid
