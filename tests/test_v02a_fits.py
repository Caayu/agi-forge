"""The ten v0.2A goals: committed fit artifacts match the goldens; one fit is reproduced from its goal."""

import hashlib
import json

import pytest
from conftest import GOLDEN, REPO

GOLD = {k: v for k, v in GOLDEN["v0.2A-fits"].items() if not k.startswith("_")}
GOALS = REPO / "specs" / "goals" / "v0.2A"
ARTIFACTS = REPO / "artifacts" / "v0.2A" / "fits"


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _dir(cid):
    return ARTIFACTS / GOLD[cid]["group"] / cid


def test_every_goal_has_a_committed_fit_and_a_golden():
    goals = {p.stem: p.parent.name for p in GOALS.glob("*/*.json")}
    assert goals == {cid: g["group"] for cid, g in GOLD.items()} and len(goals) == 10


@pytest.mark.parametrize("cid", sorted(GOLD))
def test_committed_fit_artifacts_match_golden(cid):
    gold, d = GOLD[cid], _dir(cid)
    report = json.loads((d / f"{cid}.fit.json").read_text(encoding="utf-8"))
    assert report["geometry_sha256"] == gold["geometry_sha256"]
    assert report["status"]["numeric"] == gold["numeric_status"] and report["status"]["export"] == gold["export"]
    assert report["convergence"]["evaluations"] == gold["evaluations"] <= report["convergence"]["max_evaluations"]
    glb = d / f"{cid}.glb"
    if gold["glb_sha256"] is None:
        assert not glb.exists() and report["export"]["glb_written"] is False
    else:
        assert _sha(glb) == gold["glb_sha256"] == report["export"]["glb"]["sha256"]
        khronos = json.loads((d / f"{cid}.khronos-validator.json").read_text(encoding="utf-8"))
        assert khronos["issues"]["numErrors"] == 0 and khronos["issues"]["numWarnings"] == 0


@pytest.mark.anny
def test_roundtrip_fit_is_reproduced_from_its_goal(tmp_path):
    pytest.importorskip("anny")
    from agi_forge.character_lab.anthropometry_goal import load_goal
    from agi_forge.character_lab.fit import compare_reports, fit

    cid = "cl-rt-b01-m22-lean-tall"
    report = fit(load_goal(GOALS / "roundtrip" / f"{cid}.json"), tmp_path)
    committed = json.loads((_dir(cid) / f"{cid}.fit.json").read_text(encoding="utf-8"))
    assert compare_reports(report, committed)["same_canonical_report"]
    assert _sha(tmp_path / f"{cid}.glb") == GOLD[cid]["glb_sha256"]
