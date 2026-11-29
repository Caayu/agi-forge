"""v0.1B backend behaviour on the real Anny model: age conversion, seed influence, batch reuse."""

import numpy as np
import pytest
from conftest import EXAMPLE_SPEC, GOLDEN
from test_v01b_spec_variation import v020

pytest.importorskip("anny")
pytestmark = pytest.mark.anny

from agi_forge.character_lab.backends import anny_backend  # noqa: E402
from agi_forge.character_lab.backends.anny_backend import AnnyBackend  # noqa: E402
from agi_forge.character_lab.generate import generate_batch  # noqa: E402
from agi_forge.character_lab.spec import BackendRef, Body, load_spec, parse_spec  # noqa: E402

REF = BackendRef("anny", "0.6.2", "anny", "anny")


@pytest.mark.parametrize("age", [18.0, 30.0, 64.0, 90.0])
def test_age_conversion_has_no_sex_threshold(age):
    values = {s: AnnyBackend.age_years_to_anny(age, s)[0] for s in (0.0, 0.4999999, 0.5, 0.5000001, 1.0)}
    assert len(set(values.values())) == 1, values
    meta = AnnyBackend.age_years_to_anny(age, 0.5)[1]
    assert meta["sex_independent"] and len(meta["calibration_files"]) == 2


def test_geometry_is_continuous_across_sex_morph_half():
    def verts(sex):
        return AnnyBackend().generate(REF, Body(30.0, sex, 0.5, 0.5, 0.5, 0.5), "rest").mesh.positions.astype(np.float64)

    lo, mid, hi = verts(0.5 - 1e-6), verts(0.5), verts(0.5 + 1e-6)
    # A 2e-6 step in sex_morph must move no vertex by more than a micrometre-scale amount.
    assert np.abs(hi - lo).max() < 1e-5
    assert np.abs(mid - lo).max() < 1e-5


def test_seed_changes_geometry_only_through_variation(tmp_path):
    def spec(cid, seed, amp):
        return parse_spec(v020(character_id=cid, seed=seed, body_variation={"method": "uniform_jitter.v1", "amplitude": amp},
                               export={"texcoords": False}))

    specs = [spec("a", "1", 0.05), spec("a-again", "1", 0.05), spec("b", "2", 0.05),
             spec("c0", "1", 0.0), spec("d0", "2", 0.0)]
    batch = generate_batch(specs, tmp_path)
    geo = {e["character_id"]: e["geometry_sha256"] for e in batch["characters"]}
    assert geo["a"] == geo["a-again"]  # same seed -> same body
    assert geo["a"] != geo["b"]  # different seed -> different body
    assert geo["c0"] == geo["d0"]  # amplitude 0: the seed is not consumed
    assert len({geo["a"], geo["b"], geo["c0"]}) == 3


def test_b2a_agrees_with_anny_anthropometry():
    """Our backend-neutral measurements vs anny's own Anthropometry on the same mesh."""
    import torch
    from anny.anthropometry import Anthropometry

    from agi_forge.character_lab import anthropometry

    spec = load_spec(EXAMPLE_SPEC)
    res = AnnyBackend().generate(spec.backend, spec.body, "rest")
    m = anthropometry.measure(res.mesh, res.landmarks)["measurements"]
    model = anny_backend._MODEL_CACHE[("anny", "anny")]
    native = torch.from_numpy(res.mesh.positions.astype(np.float64) @ anny_backend.ANNY_TO_GLTF)[None]  # back to Z-up
    ref = {k: float(v[0]) for k, v in Anthropometry(model)(native).items()}
    assert m["stature"]["value"] == pytest.approx(ref["height"], abs=1e-6)
    assert m["waist_loop_length"]["value"] == pytest.approx(ref["waist_circumference"], abs=1e-6)
    assert m["total_closed_volume"]["value"] == pytest.approx(ref["volume"], rel=1e-5)
    # Bilateral model: left and right segment lengths agree.
    for seg in ("upper_arm", "forearm", "thigh", "shank"):
        assert m[f"{seg}_length_left"]["value"] == pytest.approx(m[f"{seg}_length_right"]["value"], abs=1e-5)
    assert m["waist_circumference_tape"]["value"] <= m["waist_circumference_contour"]["value"] + 1e-9


def test_batch_reuses_model_and_matches_single_generation(tmp_path):
    anny_backend._MODEL_CACHE.clear()
    specs = [load_spec(EXAMPLE_SPEC), parse_spec(v020(character_id="second", export={"texcoords": False}))]
    batch = generate_batch(specs, tmp_path)
    assert not batch["failures"]
    first, second = batch["characters"]
    assert first["geometry_sha256"] == GOLDEN["cl-adult-neutral-0001"]["geometry_sha256"]
    assert first["glb_sha256"] == GOLDEN["cl-adult-neutral-0001"]["glb_sha256"]
    assert len(anny_backend._MODEL_CACHE) == 1
    assert second["backend_model_load_s"] < 0.05  # cached model, no rebuild
    assert (tmp_path / "batch.record.json").exists()
    assert (tmp_path / "second" / "second.glb").exists()
