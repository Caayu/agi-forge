"""NPC-01C: the real NPC-01 pipeline (Anny body, appearance bakes, weights, assembly) at a small test resolution:
cold build, warm build (everything reused), and recomputation of cached stages giving identical files.

The full-resolution equivalence with the approved Ulfar (bundle and GLB content) is measured by
tools/pipeline/ulfar_reference.py on the final-profile build; this test keeps the contract in the suite.
"""

from __future__ import annotations

import json

import pytest

from conftest import REPO

from agi_forge.character_lab.pipeline.build_spec import load_build
from agi_forge.character_lab.pipeline.profiles import Profile
from agi_forge.character_lab.pipeline.runner import Builder
from agi_forge.character_lab.pipeline.store import Store

pytest.importorskip("anny")

BUILD = REPO / "specs" / "npc" / "npc-01" / "npc-01.build.json"
REFERENCE = REPO / "artifacts" / "npc-01" / "ulfar-approved.reference.json"
TINY = Profile("test", skin_size=256, skin_size_cap=None, eye_size=128, garment_base=256, export_texture_max=256,
               export_variants=("engine",), pose_qc_frames=0, render_views="preview", render_samples=1)


def outputs(store_root, manifest, stage):
    rel = next(s["entry"] for s in manifest["stages"] if s["stage"] == stage)
    m = json.loads((store_root / rel / "manifest.json").read_text())
    return {k: v["sha256"] for k, v in m["outputs"].items()}


@pytest.mark.anny
@pytest.mark.slow
def test_cold_warm_and_recomputed_builds_agree(tmp_path):
    build = load_build(BUILD)
    store_root = tmp_path / "cache"

    def run(**kw):
        return Builder(build, TINY, tmp_path / "out", Store(store_root), until="assemble", log_fn=lambda s: None,
                       **kw).run()

    cold = run()
    assert cold["counts"] == {"hit": 0, "done": 15, "failed": 0, "skipped": 0}
    ref = json.loads(REFERENCE.read_text(encoding="utf-8"))["recorded_build"]["body"]
    body = next(s for s in cold["stages"] if s["stage"] == "body")["report"]
    assert body["geometry_sha256"] == ref["geometry_sha256"] and body["texcoord_sha256"] == ref["texcoord_sha256"]

    warm = run()
    assert warm["counts"] == {"hit": 15, "done": 0, "failed": 0, "skipped": 0}
    assert [s["fingerprint"] for s in warm["stages"]] == [s["fingerprint"] for s in cold["stages"]]

    stages = ("body", "eyes", "hair", "garments", "weights", "garment_texture.shirt", "skin", "assemble")
    before = {s: outputs(store_root, cold, s) for s in stages}
    again = run(force=stages)
    for s in stages:
        assert outputs(store_root, again, s) == before[s], s  # recomputed from scratch: the same bytes
    bundle = tmp_path / "out" / "bundle"
    b = json.loads((bundle / "bundle.json").read_text())
    assert [p["name"] for p in b["parts"]][:3] == ["body", "eye_l", "eye_r"] and len(b["parts"]) == 25
