"""agi-forge.correctives.v1 on the real backend (v0.2B B1).

Positive tests of the pinned CL-B03 bodies on spec 0.3.0 (decision 2: the strict xfail on the
0.2.0 specs in test_v01b_b05_variant.py stays as the historical record), CL-B04, male feet
bit-identical, data verification through the backend, the explicit failure path, and the
byte-identical regeneration of the packaged data.
"""

import json
import shutil
import sys

import numpy as np
import pytest
from conftest import GOLDEN, REPO

pytest.importorskip("anny")
pytestmark = pytest.mark.anny

from agi_forge.character_lab import correctives as C  # noqa: E402
from agi_forge.character_lab.backends import anny_backend  # noqa: E402
from agi_forge.character_lab.backends.anny_backend import AnnyBackend, corrective_gates  # noqa: E402
from agi_forge.character_lab.generate import GenerationError, generate  # noqa: E402
from agi_forge.character_lab.morphology import CORRECTIVE_PROFILE_V1  # noqa: E402
from agi_forge.character_lab.spec import BackendRef, Body, load_spec, migrate_spec  # noqa: E402

REF = BackendRef("anny", "0.6.2", "anny", "anny")
V01B = REPO / "specs" / "characters" / "v0.1B"
PINNED = [V01B / "cl-b05-m79-short-slight.json", V01B / "variants" / "cl-b05-m79-short-slight-h024.json"]
PACKAGED = C.DATA_ROOT / CORRECTIVE_PROFILE_V1


def _v1(path):
    return migrate_spec(load_spec(path), corrective_profile=CORRECTIVE_PROFILE_V1)[0]


@pytest.mark.parametrize("path", PINNED, ids=["cl-b05-h018", "cl-b05-h024"])
def test_pinned_cl_b03_bodies_have_no_lip_intersection_on_030_with_correctives(path, tmp_path):
    src = load_spec(path)
    spec = _v1(path)
    assert spec.body == src.body  # the body is pinned: the fix does not change age, height or proportions
    rec = generate(spec, tmp_path)
    v = rec["morphology"]["correctives"]["verification"]
    mouth = v["regions"]["lips.commissure_separation:mouth"]
    assert mouth["before"]["pairs"] == 16 and mouth["final"]["pairs"] == 0
    assert v["status"] in (C.STATUS_CLEAN, C.STATUS_RESERVE) and v["total_max_displacement_mm"] <= 1.0
    assert rec["anatomy_qc"]["self_intersections_by_kind"]["body_body"] == 0  # full detector: no skin/skin pair left
    assert "lips.commissure_separation" in rec["morphology"]["correctives"]["applied"]
    assert rec["qc"]["correctives"][0]["ok"] and (tmp_path / rec["glb"]["file"]).is_file()
    # the historical strict xfail keeps watching the 0.2.0 specs
    assert "@pytest.mark.xfail(strict=True" in (REPO / "tests" / "test_v01b_b05_variant.py").read_text(encoding="utf-8")


def test_cl_b04_body_has_no_toe_intersection_with_correctives(tmp_path):
    rec = generate(_v1(V01B / "cl-b04-f36-athletic.json"), tmp_path)
    v = rec["morphology"]["correctives"]["verification"]
    feet = [r for k, r in v["regions"].items() if k.startswith("toes")]
    assert sum(r["before"]["pairs"] for r in feet) > 0 and sum(r["final"]["pairs"] for r in feet) == 0
    assert rec["anatomy_qc"]["self_intersections_by_kind"]["body_body"] == 0
    gold = GOLDEN["v0.1B-collection"]["cl-b04-f36-athletic"]["self_intersections_by_kind"]
    assert gold["body_body"] > 0  # the 0.2.0 golden keeps the defect: historical results unchanged


def test_toe_corrective_is_exactly_zero_for_male_bodies():
    b = AnnyBackend()
    for body in (Body(30.0, 0.0, 0.5, 0.5, 0.05, 0.5), Body(79.0, 0.0, 0.2, 0.3, 0.18, 0.3), Body(18.0, 0.0, 1.0, 1.0, 0.95, 1.0)):
        gates = corrective_gates(body)["toes.lateral_separation"]
        assert gates and all(g == 0.0 for g in gates)
        plain = b.generate(REF, body, "rest").mesh.positions
        res = b.generate(REF, body, "rest", corrective_profile=CORRECTIVE_PROFILE_V1)
        toes = next(f for f in res.correctives["fields"] if f["id"] == "toes.lateral_separation")
        assert toes["active"] is False
        data = b.corrective_data(REF, b._model(REF), CORRECTIVE_PROFILE_V1)
        feet = next(f for f in data.fields if f.id == "toes.lateral_separation").separation_vertices
        if not res.correctives["reserve"]["fields"].get("toes.lateral_separation"):
            assert np.array_equal(res.mesh.positions[feet], plain[feet])


def test_profile_gates_are_continuous_in_the_drivers():
    base = Body(66.0, 0.3, 0.5, 0.5, 0.2, 0.5)
    g0 = corrective_gates(base)
    for field, values in corrective_gates(Body(66.0, 0.3 + 1e-9, 0.5, 0.5, 0.2 + 1e-9, 0.5)).items():
        assert np.allclose(values, g0[field], atol=1e-8)
    for field, values in corrective_gates(Body(66.0 + 1e-6, 0.3, 0.5, 0.5, 0.2, 0.5)).items():
        assert np.allclose(values, g0[field], atol=1e-6)


def test_packaged_data_is_verified_against_this_backend():
    b = AnnyBackend()
    data = b.corrective_data(REF, b._model(REF), CORRECTIVE_PROFILE_V1)
    man = json.loads((PACKAGED / "manifest.json").read_text(encoding="utf-8"))
    assert data.manifest["topology_sha256"] == man["topology_sha256"]
    assert b.source_model_sha256(REF, b._model(REF)) == man["source_model_sha256"]


def _tampered_copy(tmp_path, edit):
    copy = tmp_path / CORRECTIVE_PROFILE_V1
    shutil.copytree(PACKAGED, copy)
    man = json.loads((copy / "manifest.json").read_text(encoding="utf-8"))
    edit(copy, man)
    (copy / "manifest.json").write_text(json.dumps(man, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return tmp_path


def test_generate_refuses_data_for_another_topology(tmp_path, monkeypatch):
    root = _tampered_copy(tmp_path / "data", lambda d, m: m.update(topology_sha256="0" * 64))
    monkeypatch.setattr(C, "DATA_ROOT", root)
    monkeypatch.setattr(anny_backend, "_CORRECTIVE_CACHE", {})
    with pytest.raises(C.CorrectiveDataError, match="topology_sha256"):
        generate(_v1(PINNED[0]), tmp_path / "out")
    assert not (tmp_path / "out").exists() or not any((tmp_path / "out").glob("*.glb"))


def test_failed_correction_is_reported_and_not_published(tmp_path, monkeypatch):
    """Valid but too weak data (lip field zeroed, reserve allowed no vertex): the body keeps its pairs,
    the record says so and no GLB is written."""
    def weaken(d, man):
        e = next(x for x in man["fields"] if x["id"] == "lips.commissure_separation")
        doc = json.loads((d / e["file"]).read_bytes())
        doc["deltas"] = C.encode_array(C.decode_array(doc["deltas"], "x") * 0.0)
        doc["separation_vertices"] = C.encode_array(np.zeros(0, dtype=np.int32))
        raw = C.canonical_bytes(doc)
        (d / e["file"]).write_bytes(raw)
        e["sha256"] = C.sha256_bytes(raw)

    monkeypatch.setattr(C, "DATA_ROOT", _tampered_copy(tmp_path / "data", weaken))
    monkeypatch.setattr(anny_backend, "_CORRECTIVE_CACHE", {})
    with pytest.raises(GenerationError, match="corrective verification failed") as e:
        generate(_v1(PINNED[0]), tmp_path / "out")
    rec = e.value.record
    v = rec["morphology"]["correctives"]["verification"]
    assert v["status"] == C.STATUS_FAILED_RESIDUAL and v["regional_approval"] is False
    assert rec["qc"]["correctives"][0]["ok"] is False and "glb" not in rec
    assert not list((tmp_path / "out").glob("*.glb"))
    assert json.loads((tmp_path / "out" / f"{rec['character_id']}.record.json").read_text(encoding="utf-8"))


@pytest.mark.slow
def test_regeneration_is_byte_identical(tmp_path):
    sys.path.insert(0, str(REPO / "tools" / "correctives"))
    import build_correctives

    assert build_correctives.main(str(tmp_path)) == 0
    for f in sorted(PACKAGED.iterdir()):
        assert (tmp_path / f.name).read_bytes() == f.read_bytes(), f.name
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(p.name for p in PACKAGED.iterdir())
