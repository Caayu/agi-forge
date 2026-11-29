"""Integration tests against the real, installed Anny backend (no mocks)."""

import json

import pytest
from conftest import EXAMPLE_SPEC, GOLDEN

pytest.importorskip("anny")
pytestmark = pytest.mark.anny

from agi_forge.character_lab.backends.anny_backend import AnnyBackend  # noqa: E402
from agi_forge.character_lab.generate import compare_records, generate  # noqa: E402
from agi_forge.character_lab.spec import BackendRef, Body, load_spec  # noqa: E402


@pytest.fixture(scope="module")
def records(tmp_path_factory):
    spec = load_spec(EXAMPLE_SPEC)
    return [generate(spec, tmp_path_factory.mktemp(f"run{i}")) for i in range(2)]


def test_generates_real_adult_human_that_passes_qc(records):
    rec = records[0]
    gold = GOLDEN["cl-adult-neutral-0001"]
    assert rec["mesh"]["vertex_count"] == gold["vertex_count"]
    assert rec["mesh"]["triangle_count"] == gold["triangle_count"]
    assert rec["mesh"]["bone_count"] == 104
    assert all(c["ok"] for group in rec["qc"].values() for c in group)


def test_reproducible_and_matches_golden(records):
    a, b = records
    cmp = compare_records(a, b)
    assert cmp["same_geometry"] and cmp["same_glb_bytes"] and cmp["same_canonical_record"], cmp
    gold = GOLDEN["cl-adult-neutral-0001"]
    assert a["mesh"]["geometry_sha256"] == gold["geometry_sha256"]
    assert a["glb"]["sha256"] == gold["glb_sha256"]


def test_record_is_json_safe_and_keeps_seed_string(records):
    rec = json.loads(json.dumps(records[0], allow_nan=False))
    assert rec["spec"]["seed"] == "11400714819323198485"
    assert rec["backend"]["resolved_parameters"]["phenotype_kwargs"]["gender"] == 0.0


def test_age_years_mapping_uses_anny_calibration():
    to_anny = AnnyBackend.age_years_to_anny
    assert to_anny(18.0, 0.0)[0] == pytest.approx(0.77)
    assert to_anny(64.0, 1.0)[0] == pytest.approx(0.83)
    assert 0.77 < to_anny(30.0, 0.0)[0] < 0.83


@pytest.mark.parametrize("rig,topology", [("anny", "smplx"), ("anny", "smpl"), ("smpl", "anny"), ("makehuman", "anny")])
def test_license_allowlist_refuses_non_cleared_configs(rig, topology):
    with pytest.raises(ValueError, match="allowlist"):
        AnnyBackend().generate(BackendRef("anny", "0.6.2", rig, topology), Body(30, 0, 0.5, 0.5, 0.5, 0.5), "rest")


def test_noncommercial_download_is_blocked():
    import anny.paths

    from agi_forge.character_lab.backends import anny_backend

    anny_backend._import_anny()
    with pytest.raises(RuntimeError, match="non-commercial"):
        anny.paths.download_noncommercial_data()
