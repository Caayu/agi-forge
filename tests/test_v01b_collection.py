"""The six v0.1B characters: batch generation reproduces the committed artifacts (golden hashes)."""

import json
from pathlib import Path

import pytest
from conftest import GOLDEN, REPO

pytest.importorskip("anny")
pytestmark = pytest.mark.anny

from agi_forge.character_lab.generate import compare_records, generate_batch  # noqa: E402
from agi_forge.character_lab.spec import load_spec  # noqa: E402

SPECS = sorted((REPO / "specs" / "characters" / "v0.1B").glob("*.json"))
GOLD = GOLDEN["v0.1B-collection"]
ARTIFACTS = REPO / "artifacts" / "v0.1B" / "characters"


@pytest.fixture(scope="module")
def batch(tmp_path_factory):
    out = tmp_path_factory.mktemp("collection")
    b = generate_batch([load_spec(s) for s in SPECS], out, uv_checker=True)
    records = {e["character_id"]: json.loads((out / e["record"]).read_text(encoding="utf-8")) for e in b["characters"]}
    return b, records


def test_six_adult_characters_cover_contrasting_bodies():
    specs = [load_spec(s) for s in SPECS]
    assert len(specs) == 6 and {s.character_id for s in specs} == set(GOLD)
    ages = [s.body.age_years for s in specs]
    assert min(ages) >= 18 and max(ages) - min(ages) >= 50
    assert {s.body.sex_morph for s in specs} == {0.0, 1.0}
    assert max(s.body.weight for s in specs) - min(s.body.weight for s in specs) >= 0.6
    assert max(s.body.muscle for s in specs) - min(s.body.muscle for s in specs) >= 0.6
    assert all(s.export.texcoords for s in specs)


def test_batch_matches_golden_and_committed_records(batch):
    b, records = batch
    assert not b["failures"]
    for cid, rec in records.items():
        gold = GOLD[cid]
        assert rec["mesh"]["geometry_sha256"] == gold["geometry_sha256"], cid
        assert rec["glb"]["sha256"] == gold["glb_sha256"], cid
        assert rec["uv_checker_glb"]["sha256"] == gold["uv_checker_glb_sha256"], cid
        assert all(c["ok"] for group in rec["qc"].values() for c in group), cid
        committed = json.loads((ARTIFACTS / cid / f"{cid}.record.json").read_text(encoding="utf-8"))
        cmp = compare_records(rec, committed)
        assert cmp["same_canonical_record"], (cid, cmp["differing_fields"])


def test_measurements_and_anatomy_findings_are_pinned(batch):
    _, records = batch
    for cid, rec in records.items():
        m = rec["anthropometry"]["measurements"]
        assert m["stature"]["value"] == pytest.approx(GOLD[cid]["stature_m"], abs=1e-6)
        assert 1.40 <= m["stature"]["value"] <= 2.20
        assert "mass" not in m and "body_fat_percent" not in m
        assert rec["anatomy_qc"]["self_intersections_by_kind"] == GOLD[cid]["self_intersections_by_kind"], cid
        assert all(f["known_cause"] for f in rec["anatomy_qc"]["findings"]), cid
    stat = {cid: r["anthropometry"]["measurements"]["stature"]["value"] for cid, r in records.items()}
    assert max(stat, key=stat.get) == "cl-b01-m22-lean-tall"
    waist = {cid: r["anthropometry"]["measurements"]["waist_circumference_tape"]["value"] for cid, r in records.items()}
    assert max(waist, key=waist.get) == "cl-b03-m47-heavy"


def test_batch_pays_backend_import_once(batch):
    b, _ = batch
    rest = b["characters"][1:]
    assert all(e["backend_model_load_s"] < 0.05 for e in rest)
    assert all(e["backend_import_and_check_s"] < 0.5 for e in rest)


def test_committed_glbs_match_golden():
    import hashlib

    for cid, gold in GOLD.items():
        d = ARTIFACTS / cid
        assert hashlib.sha256((d / f"{cid}.glb").read_bytes()).hexdigest() == gold["glb_sha256"]
        assert hashlib.sha256((d / f"{cid}.uv-checker.glb").read_bytes()).hexdigest() == gold["uv_checker_glb_sha256"]
        rep = json.loads((d / f"{cid}.khronos-validator.json").read_text(encoding="utf-8"))
        assert rep["issues"]["numErrors"] == 0 and rep["issues"]["numWarnings"] == 0
