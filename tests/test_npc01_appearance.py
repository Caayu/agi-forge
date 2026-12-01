"""NPC-01 appearance machinery: seeded noise, UV bake frame, height->normal, eye fit, garments and grooming.

The fast tests use synthetic geometry (a plane) only to check the machinery; the Anny tests build the real NPC-01
body and check what the delivery depends on: no eyelid inside the fitted eye, garments outside the skin at rest,
hair cards on the scalp, weights normalized without cross-side influence.
"""

import numpy as np
import pytest

from conftest import REPO

from agi_forge.character_lab.appearance import bake as BK
from agi_forge.character_lab.appearance.noise import Noise


def test_noise_is_seeded_per_stream():
    p = np.random.default_rng(0).random((500, 3))
    a = Noise(1846210377, "appearance.skin.pores").fbm(p, 50.0, 3)
    b = Noise(1846210377, "appearance.skin.pores").fbm(p, 50.0, 3)
    c = Noise(1846210377, "appearance.skin.blotch").fbm(p, 50.0, 3)
    d = Noise(1846210378, "appearance.skin.pores").fbm(p, 50.0, 3)
    assert np.array_equal(a, b)
    assert not np.allclose(a, c) and not np.allclose(a, d)
    assert np.abs(a).max() <= 1.6
    f1, f2, cid = Noise(7, "x").cellular(p, 10.0)
    assert (f1 <= f2).all() and (cid >= 0).all() and (cid < 1).all()


def _plane(n=8, size=0.1):
    """XY plane facing +Z, UV u = x, v = 1 - y (glTF: v down)."""
    xs = np.linspace(0, size, n)
    X, Y = np.meshgrid(xs, xs)
    P = np.c_[X.ravel(), Y.ravel(), np.zeros(n * n)]
    uv = np.c_[X.ravel() / size, 1 - Y.ravel() / size]
    idx = np.arange(n * n).reshape(n, n)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    F = np.concatenate([np.stack([a, b, d], 1), np.stack([a, d, c], 1)])
    return P, F, uv


def test_rasterize_covers_the_layout_and_builds_a_gltf_tangent_frame():
    P, F, uv = _plane()
    bk = BK.rasterize(P, F, uv, F, 64)
    assert bk.mask.mean() > 0.95
    assert np.allclose(bk.bary[bk.idx].sum(1), 1, atol=1e-5)
    # +u along +X, image-up (-v) along +Y, normal +Z
    assert np.allclose(bk.tan.mean(0), [1, 0, 0], atol=1e-3)
    assert np.allclose(bk.bit.mean(0), [0, 1, 0], atol=1e-3)
    assert np.allclose(bk.nrm.mean(0), [0, 0, 1], atol=1e-3)
    assert np.allclose(bk.texel_mm, 0.1 / 64 * 1000, rtol=1e-3)


def test_height_ramp_gives_the_expected_tangent_normal():
    P, F, uv = _plane()
    bk = BK.rasterize(P, F, uv, F, 64)
    slope = 0.2  # dh/dx
    h = bk.image(bk.pos[:, 0] * slope, dilate=4)
    n = BK.normals_from_height_image(bk, h)
    inner = (bk.pos[:, 0] > 0.01) & (bk.pos[:, 0] < 0.09) & (bk.pos[:, 1] > 0.01) & (bk.pos[:, 1] < 0.09)
    expect = np.array([-slope, 0, 1]) / np.linalg.norm([-slope, 0, 1])
    assert np.allclose(n[inner].mean(0), expect, atol=2e-3)


@pytest.fixture(scope="module")
def npc(tmp_path_factory):
    """Body and eye fit of NPC-01 through the character pipeline (stages `body` and `eyes`, as in the build)."""
    pytest.importorskip("anny")
    from types import SimpleNamespace

    from agi_forge.character_lab.pipeline.build_spec import load_build
    from agi_forge.character_lab.pipeline.profiles import get_profile
    from agi_forge.character_lab.pipeline.runner import Builder
    from agi_forge.character_lab.pipeline.steps.common import load_body
    from agi_forge.character_lab.pipeline.store import Store

    out = tmp_path_factory.mktemp("npc01")
    build = load_build(REPO / "specs" / "npc" / "npc-01" / "npc-01.build.json")
    builder = Builder(build, get_profile("preview"), out / "out", Store(out / "cache"), until="eyes",
                      log_fn=lambda s: None)
    m = builder.run()
    store = builder.store
    entries = {st["stage"]: store.lookup(st["stage"], st["fingerprint"]).entry for st in m["stages"]}
    d, face, joints = load_body(entries["body"])
    record = {"body": {**entries["body"].report(), "eyes": entries["eyes"].report()["eyes"]}}
    return {"b": SimpleNamespace(seed=build.seed), "d": d, "face": face, "joints": joints, "record": record}


@pytest.mark.anny
def test_fitted_eyes_do_not_intersect_the_eyelids(npc):
    d = npc["d"]
    pos = d["pos"].astype(float)
    helpers = np.concatenate([d["eye_l"], d["eye_r"], d["tongue"]])
    keep = np.ones(len(pos), bool)
    keep[helpers] = False
    for s, ef in npc["record"]["body"]["eyes"].items():
        c, r = np.array(ef["centre"]), ef["radius_mm"] / 1000
        dist = np.linalg.norm(pos[keep] - c, axis=1)
        assert dist.min() >= r + 0.0002, s  # every skin vertex of the socket outside the eye, >= 0.2 mm
        assert 0.0115 < r < 0.0135, s  # human-sized eyeball
        assert ef["replaced_helper_penetration_mm"] > 1.0  # the replaced helper did intersect


@pytest.mark.anny
@pytest.mark.slow
def test_outfit_clears_the_skin_at_rest_and_weights_are_clean(npc):
    from agi_forge.character_lab.appearance import garments as G
    from agi_forge.character_lab.appearance import outfit_ulfar as OU

    d = npc["d"]
    names = [str(n) for n in d["rig_names"]]
    parts = OU.build_outfit(npc["b"].seed, d["pos"], d["faces"], d["uv"], d["uvi"], d["rig_weights"], names,
                            npc["joints"])
    for need in ("shirt", "shirt_skirt", "trousers", "apron", "boots", "belt", "buckle", "cuff_l", "cuff_r"):
        assert need in parts
    probe = G.BodyProbe(d["pos"], d["faces"], seed=3)
    for name in ("shirt", "trousers", "boots", "shirt_skirt", "apron", "belt"):
        P = parts[name].pos
        c, _ = probe.clearance(P)
        near = probe.tree.query(P)[0] < 0.05
        assert (c[near] > -0.003).mean() > 0.995, name  # at most 0.5 % of the vertices more than 3 mm in the skin
        assert np.isfinite(P).all()
    side = np.array([1 if n.endswith("_l") else -1 if n.endswith("_r") else 0 for n in names])
    for name in ("shirt", "trousers", "boots"):
        W = parts[name].weights
        assert np.allclose(W.sum(1), 1, atol=1e-6)
        x = parts[name].pos[:, 0]
        wrong = (np.abs(x)[:, None] > 0.04) & (np.sign(x)[:, None] * side[None] < 0)
        assert (W * wrong).max() < 1e-6, name


@pytest.mark.anny
@pytest.mark.slow
def test_hair_cards_grow_from_the_scalp_and_beard(npc):
    from agi_forge.character_lab.appearance import face as F
    from agi_forge.character_lab.appearance import groom_ulfar as GU

    d, face = npc["d"], npc["face"]
    groom = GU.groom_ulfar(npc["b"].seed, d["pos"], d["faces"], face, npc["record"]["body"]["eyes"])
    for grp, lo in (("scalp", 900), ("beard", 1200), ("brows", 200), ("lashes", 20), ("tail", 60)):
        assert len(groom.groups[grp]) >= lo, grp
    roots = np.array([s.pts[0] for s in groom.groups["scalp"]])
    assert F.scalp(face, roots).mean() > 0.5
    broots = np.array([s.pts[0] for s in groom.groups["beard"] if s.group == "beard"])
    assert F.beard(face, broots).mean() > 0.4
    for s in groom.groups["scalp"][:200]:
        assert np.isfinite(s.pts).all() and len(s.pts) >= 6
