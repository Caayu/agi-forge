"""Morphology Engine B2: validated bindings, adapter refusals, production deformation (v0.2B B2)."""

import copy
import json

import numpy as np
import pytest
from conftest import GOLDEN, REPO

from agi_forge.character_lab import morphology as M
from agi_forge.character_lab.backends import anny_morphology as AM
from agi_forge.character_lab.spec import load_spec, migrate_spec, parse_spec

DATA = REPO / "src" / "agi_forge" / "character_lab" / "data" / "morphology" / "anny-bindings.v1.json"
REPORT = REPO / "artifacts" / "v0.2B" / "morphology" / "binding_validation.json"
PROVENANCE = REPO / "provenance" / "anny-0.6.2.manifest.json"


def data():
    return json.loads(DATA.read_text(encoding="utf-8"))


def morph(controls=None, asym=None, version="0.2.0", catalog=M.CATALOG):
    return M.parse_morphology({"schema": M.MORPHOLOGY_SCHEMA, "version": version, "catalog": catalog,
                               "scale_normalization": "anatomical_dimension.v1", "controls": controls or {},
                               "asymmetry": asym or {}})


# --- binding data -----------------------------------------------------------------------


def test_binding_data_covers_the_frozen_catalog():
    d = data()
    assert d["catalog"] == M.CATALOG == "agi-forge.morphology-catalog.v1" and M.CATALOG_STATUS == "frozen"
    assert set(d["controls"]) == set(M.CONTROLS)
    for cid, b in d["controls"].items():
        assert b["status"] in ("validated", "refused"), cid
        if b["status"] == "refused":
            assert b["reason"], cid
        else:
            e = b["extreme"]
            assert 0 <= e["positive"] <= 1 and 0 <= e["negative"] <= 1 and (e["positive"] > 0 or e["negative"] > 0), cid
            assert 0 < b["region_scale"] <= 1, cid
            assert b["scale_dimension"] == M.CONTROLS[cid].scale_dimension
    validated = [c for c, b in d["controls"].items() if b["status"] == "validated"]
    assert len(validated) >= 40  # recorded result: 51 of 65


def test_binding_data_is_the_validated_report():
    d, rep = data(), json.loads(REPORT.read_text(encoding="utf-8"))
    assert sorted(rep["summary"]["validated"]) == sorted(c for c, b in d["controls"].items() if b["status"] == "validated")
    assert set(rep["summary"]["refused"]) == {c for c, b in d["controls"].items() if b["status"] == "refused"}


def test_priority_controls_decisions():
    """Owner priorities: canthal tilt fixed and validated; eye depth, mandible width and abdominal adiposity
    refused with the investigated reason; stomach-pregnant-incr is used by no validated binding."""
    c = data()["controls"]
    tilt = c["eyes.canthal_tilt"]
    assert tilt["status"] == "validated"
    files = {(t["weight"], t["files"]["l"][0]) for t in tilt["terms"]}
    assert (1.0, "eyes/l-eye-corner1-up.target.gz") in files and (-1.0, "eyes/l-eye-corner2-up.target.gz") in files
    for cid in ("eyes.depth", "jaw.mandible_width", "adiposity.abdominal"):
        assert c[cid]["status"] == "refused" and c[cid]["reason"], cid
    assert "stomach-pregnant" in c["adiposity.abdominal"]["reason"]
    for cid, b in c.items():
        if b["status"] == "validated":
            assert not any("stomach-pregnant" in str(f) for t in b["terms"] for f in t["files"].values()), cid


def test_every_target_file_hash_matches_the_provenance_manifest():
    prov = {f["path"]: f for f in json.loads(PROVENANCE.read_text(encoding="utf-8"))["files"]}
    for rel, sha in data()["targets"].items():
        entry = prov[f"data/mpfb2/targets/{rel}"]
        assert entry["sha256"] == sha, rel
        assert entry["license"] == "CC0-1.0", rel


def test_measured_side_mapping_of_asymmetry_targets():
    c = data()["controls"]
    assert c["asymmetry.nose_deviation"]["terms"][0]["files"]["l"][0].endswith("asym-nose-1-l.target.gz")
    assert c["asymmetry.brow_height"]["terms"][0]["files"]["l"][0].endswith("asym-brown-1-r.target.gz")  # MPFB2 "-r"


# --- adapter ------------------------------------------------------------------------------


def test_validated_request_is_planned_deterministically():
    m = morph({"nose.dorsum_convexity": 1.0, "forehead.height": -0.5, "muscle.chest": 0.4}, {"asymmetry.nose_deviation": 0.2})
    a = AM.AnnyMorphologyAdapter()
    p1, p2 = a.plan(m, "none"), a.plan(m, "none")
    assert p1.realizable and p1 == p2
    assert set(p1.backend_parameters["coefficients"]) == {"head_height", "stature"}
    assert p1.backend_parameters["binding_data_sha256"] == AM.binding_data()["_sha256"]


@pytest.mark.parametrize("controls,asym,match", [
    ({"eyes.depth": 0.5}, {}, "eyes.depth: not validated"),
    ({"adiposity.abdominal": 0.5}, {}, "adiposity.abdominal: not validated"),
    ({"lips.upper_volume": 0.5}, {}, "positive direction is not validated"),
    ({"brow.height": -0.5}, {}, "negative direction is not validated"),
    ({}, {"asymmetry.mouth_tilt": 0.1}, "asymmetry.mouth_tilt: not validated"),
])
def test_refused_controls_and_directions_are_explicit(controls, asym, match):
    p = AM.AnnyMorphologyAdapter().plan(morph(controls, asym), "none")
    assert not p.realizable and any(match in b for b in p.blockers)


def test_draft_catalog_specs_stay_readable_but_unrealizable():
    m = morph({"nose.dorsum_convexity": 0.5}, version="0.1.0", catalog=M.CATALOG_DRAFT)
    p = AM.AnnyMorphologyAdapter().plan(m, "none")
    assert not p.realizable and any("never realizable" in b for b in p.blockers)


def test_value_scales_with_validated_extreme_and_region_scale():
    d = AM.binding_data()["controls"]
    b = d["forehead.height"]
    full, _ = AM.resolve_terms(morph({"forehead.height": 1.0}), d)
    half, _ = AM.resolve_terms(morph({"forehead.height": 0.5}), d)
    f, v = next(iter(full["head_height"].items()))
    assert v == pytest.approx(b["extreme"]["positive"] * b["region_scale"] * abs(b["terms"][0]["weight"]))
    assert half["head_height"][f] == pytest.approx(v / 2)


# --- production (Anny) ----------------------------------------------------------------------

anny = pytest.importorskip("anny")
REF_SPEC = REPO / "specs" / "characters" / "v0.1B" / "cl-b05-m79-short-slight.json"


def _spec(controls=None, asym=None, profile="none", src=REF_SPEC, cid=None):
    d = migrate_spec(load_spec(src), corrective_profile=profile)[0].to_json_dict()
    d["morphology"] = {"schema": M.MORPHOLOGY_SCHEMA, "version": "0.2.0", "catalog": M.CATALOG,
                       "scale_normalization": "anatomical_dimension.v1", "controls": controls or {}, "asymmetry": asym or {},
                       "compensation_sets": []}
    if cid:
        d["character_id"] = cid
    return parse_spec(d)


FACE = {"forehead.height": 1.0, "brow.ridge_projection": 1.0, "chin.height": 0.8, "nose.dorsum_convexity": 1.0,
        "ears.protrusion": 0.8, "muscle.chest": 0.6}


@pytest.mark.anny
def test_neutral_morphology_block_keeps_the_golden_geometry(tmp_path):
    from agi_forge.character_lab.generate import generate

    rec = generate(_spec({"nose.length": 0.0}), tmp_path)
    assert rec["mesh"]["geometry_sha256"] == GOLDEN["v0.1B-collection"]["cl-b05-m79-short-slight"]["geometry_sha256"]
    assert "realization" not in rec["morphology"]


@pytest.mark.anny
def test_morphology_generation_is_traceable_deterministic_and_intact(tmp_path):
    from agi_forge.character_lab.generate import generate

    a = generate(_spec(FACE, {"asymmetry.nose_deviation": 0.25}, profile=M.CORRECTIVE_PROFILE_V1), tmp_path / "a")
    b = generate(_spec(FACE, {"asymmetry.nose_deviation": 0.25}, profile=M.CORRECTIVE_PROFILE_V1), tmp_path / "b")
    assert a["mesh"]["geometry_sha256"] == b["mesh"]["geometry_sha256"]
    assert a["mesh"]["geometry_sha256"] != GOLDEN["v0.1B-collection"]["cl-b05-m79-short-slight"]["geometry_sha256"]
    real = a["morphology"]["realization"]
    assert real["integrity"]["ok"] and real["integrity"]["new_pairs_skin_or_other"] == 0
    assert real["binding_data_sha256"] == AM.binding_data()["_sha256"] and real["max_displacement_mm"] > 5
    assert set(real["scale_factors"]) == {"head_height", "stature"}
    assert a["qc"]["morphology"][0]["ok"] and a["morphology"]["geometry_effect"] == "morphology"
    v = a["morphology"]["correctives"]["verification"]
    assert v["regions"]["lips.commissure_separation:mouth"]["final"]["pairs"] == 0  # CL-B03 body, with morphology
    assert a["anatomy_qc"]["self_intersections_by_kind"]["body_body"] == 0
    assert "morphology_target_coefficients" in a["backend"]["resolved_parameters"]  # backend names stay there


@pytest.mark.anny
def test_scale_normalization_follows_head_height():
    from agi_forge.character_lab.backends.anny_backend import AnnyBackend
    from agi_forge.character_lab.spec import BackendRef, Body

    ref = BackendRef("anny", "0.6.2", "anny", "anny")
    plan = AM.AnnyMorphologyAdapter().plan(morph({"forehead.height": 1.0}), "none").backend_parameters
    out = {}
    for name, body in (("small", Body(18.0, 1.0, 0.0, 0.0, 0.0, 0.0)), ("large", Body(50.0, 0.0, 1.0, 1.0, 1.0, 1.0))):
        bk = AnnyBackend()
        r = bk.generate(ref, body, "rest", morphology=plan)
        base = bk.generate(ref, body, "rest").mesh.positions
        disp = np.linalg.norm(r.mesh.positions.astype(np.float64) - base, axis=1).max()
        out[name] = (disp, r.morphology["scale_factors"]["head_height"])
    ratio_disp = out["large"][0] / out["small"][0]
    ratio_scale = out["large"][1] / out["small"][1]
    assert ratio_disp == pytest.approx(ratio_scale, rel=0.02)


@pytest.mark.anny
def test_tampered_target_hash_is_refused(monkeypatch, tmp_path):
    from agi_forge.character_lab.backends import anny_backend
    from agi_forge.character_lab.generate import generate

    d = copy.deepcopy(AM.binding_data())
    f = next(iter(d["controls"]["forehead.height"]["terms"][0]["files"][""]))
    d["targets"][f] = "0" * 64
    monkeypatch.setattr(AM, "binding_data", lambda path=None: d)
    monkeypatch.setattr(anny_backend, "_CORRECTIVE_CACHE", {})
    with pytest.raises(RuntimeError, match="SHA-256"):
        generate(_spec({"forehead.height": 0.5}), tmp_path)


@pytest.mark.anny
def test_integrity_failure_is_reported_and_not_published(monkeypatch, tmp_path):
    """Force the refused fuller-lips direction through doctored binding data: the runtime integrity check
    catches the new skin/skin pairs and no GLB is written."""
    from agi_forge.character_lab.backends import anny_backend
    from agi_forge.character_lab.generate import GenerationError, generate

    d = copy.deepcopy(AM.binding_data())
    d["controls"]["lips.upper_volume"]["extreme"]["positive"] = 1.0
    monkeypatch.setattr(AM, "binding_data", lambda path=None: d)
    monkeypatch.setattr(anny_backend, "_CORRECTIVE_CACHE", {})
    with pytest.raises(GenerationError, match="morphology integrity") as e:
        generate(_spec({"lips.upper_volume": 1.0}, src=REPO / "specs" / "characters" / "cl-adult-neutral-0001.json"), tmp_path)
    rec = e.value.record
    assert rec["morphology"]["realization"]["integrity"]["new_pairs_skin_or_other"] > 0 and "glb" not in rec
    assert not list(tmp_path.glob("*.glb"))
