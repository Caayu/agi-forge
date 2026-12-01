"""NPC-01 rig: the MPFB2 game_engine skeleton on the NPC-01 body (AnnyBackend.game_engine_rig + rig.py).

A correct bind pose is not taken as evidence of correct deformation: articulated poses are skinned and
measured (rigid parts stay rigid, joints bend without collapsing, no cross-side influence).
The Blender comparison of the bone frames (rolls) is recorded in docs/NPC-01_ULFAR.md (max 5e-6)."""

import numpy as np
import pytest

from conftest import REPO

pytest.importorskip("anny")
pytestmark = pytest.mark.anny

from agi_forge.character_lab import rig as R  # noqa: E402

NPC = REPO / "specs" / "npc" / "npc-01" / "npc-01.anatomy.json"

EXPECTED_BONES = 53


def build():
    from agi_forge.character_lab.backends.anny_backend import AnnyBackend
    from agi_forge.character_lab.generate import morphology_plan
    from agi_forge.character_lab.spec import load_spec
    from agi_forge.character_lab.variation import apply_variation

    spec = load_spec(NPC)
    body, _ = apply_variation(spec.seed, spec.body, spec.body_variation)
    plan = morphology_plan(spec)
    be = AnnyBackend()
    anc = spec.ancestry.normalized()
    res = be.generate(spec.backend, body, "rest", corrective_profile=spec.corrective_profile,
                      morphology=plan.backend_parameters or None, ancestry=anc)
    pos = res.mesh.positions.astype(np.float64)
    g = be.game_engine_rig(spec.backend, body, pos, ancestry=anc)
    sk = R.Skeleton(g["names"], g["parents"], g["heads"], g["tails"], g["rolls"])
    joints, weights = R.top_influences(g["weights"])
    return {"g": g, "sk": sk, "pos": pos, "faces": res.mesh.indices.astype(np.int64), "joints": joints,
            "weights": weights}


@pytest.fixture(scope="module")
def built():
    return build()


def _idx(sk, name):
    return sk.names.index(name)


def posed_world(sk: R.Skeleton, rot: dict[str, np.ndarray]) -> np.ndarray:
    """World matrices with local rotations (3x3, in each bone's own frame) applied on top of the rest pose."""
    W = np.zeros_like(sk.world)
    for j in R.topological_order(sk.parents):
        p = sk.parents[j]
        local = sk.world[j] if p < 0 else np.linalg.inv(sk.world[p]) @ sk.world[j]
        m = np.eye(4)
        if sk.names[j] in rot:
            m[:3, :3] = rot[sk.names[j]]
        W[j] = (local if p < 0 else W[p] @ local) @ m
    return W


def about_world(sk, name, axis, deg):
    """Local rotation that turns bone `name` by `deg` about a world axis (rest frame) through its head."""
    r = sk.world[_idx(sk, name), :3, :3]
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    t = np.radians(deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    Rw = np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K
    return r.T @ Rw @ r


def rx(deg):
    a = np.radians(deg)
    return np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])


def rz(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])


def ry(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


def test_hierarchy_names_and_single_root(built):
    sk = built["sk"]
    assert sk.joint_count == EXPECTED_BONES
    roots = [j for j, p in enumerate(sk.parents) if p < 0]
    assert [sk.names[j] for j in roots] == ["Root"]
    order = R.topological_order(sk.parents)
    assert sorted(order) == list(range(EXPECTED_BONES))
    assert sk.names[sk.parents[_idx(sk, "pelvis")]] == "Root"
    for chain in (["pelvis", "spine_01", "spine_02", "spine_03", "neck_01", "head"],
                  ["spine_03", "clavicle_l", "upperarm_l", "lowerarm_l", "hand_l", "middle_01_l"],
                  ["pelvis", "thigh_r", "calf_r", "foot_r", "ball_r"]):
        for a, b in zip(chain, chain[1:]):
            assert sk.names[sk.parents[_idx(sk, b)]] == a, (a, b)


def test_joint_positions_are_anatomical(built):
    sk, pos = built["sk"], built["pos"]
    h = sk.heads
    assert np.isfinite(h).all() and np.isfinite(sk.tails).all()
    lo, hi = pos.min(0) - 0.01, pos.max(0) + 0.01
    assert ((h >= lo) & (h <= hi)).all(), "joint outside the body bounding box"
    y = {n: h[_idx(sk, n)][1] for n in ("ball_l", "foot_l", "calf_l", "thigh_l", "pelvis", "spine_03", "neck_01",
                                        "head")}
    assert y["ball_l"] < y["foot_l"] < y["calf_l"] < y["thigh_l"] < y["spine_03"] < y["neck_01"] < y["head"]
    height = pos[:, 1].max()
    assert 0.48 < y["pelvis"] / height < 0.6
    # left side is +X (glTF: the character faces +Z); mirror pairs within 3 mm (spec asymmetry moves a few joints)
    for n in sk.names:
        if n.endswith("_l"):
            a, b = h[_idx(sk, n)], h[_idx(sk, n[:-2] + "_r")]
            assert a[0] > 0 and b[0] < 0, n
            assert np.linalg.norm(a * [-1, 1, 1] - b) < 0.003, n
    # every joint is inside the skin's local extent: joints of the limbs are surrounded by vertices in all directions
    for n in ("upperarm_l", "lowerarm_l", "hand_l", "thigh_r", "calf_r", "foot_r", "neck_01"):
        c = h[_idx(sk, n)]
        near = pos[np.linalg.norm(pos - c, axis=1) < 0.09] - c
        assert len(near) > 20
        assert (near.max(0) > 0).all() and (near.min(0) < 0).all(), n


def test_bones_not_degenerate_and_frames_orthonormal(built):
    sk = built["sk"]
    lengths = np.linalg.norm(sk.tails - sk.heads, axis=1)
    assert lengths.min() > 0.01, sk.names[int(lengths.argmin())]
    for j in range(sk.joint_count):
        r = sk.world[j, :3, :3]
        assert np.allclose(r.T @ r, np.eye(3), atol=1e-9)
        assert np.linalg.det(r) == pytest.approx(1.0, abs=1e-9)
        # head->tail along the local -Z: Blender's +Y bone axis after the Y-up swizzle (exporter convention)
        d = (sk.tails[j] - sk.heads[j]) / lengths[j]
        assert np.dot(r @ R.BONE_AXIS_LOCAL, d) == pytest.approx(1.0, abs=1e-9)


def test_rolls_follow_mpfb_conventions(built):
    """Bone X axes of mirrored bones mirror each other: rolls were applied in the Blender frame."""
    sk = built["sk"]
    M = np.diag([-1.0, 1.0, 1.0])
    for n in sk.names:
        if n.endswith("_l"):
            rl, rr = sk.world[_idx(sk, n), :3, :3], sk.world[_idx(sk, n[:-2] + "_r"), :3, :3]
            # mirrored Y axis matches; mirrored X axis matches up to the sign flip of a mirror (X' = -M X)
            assert np.dot(M @ rl[:, 2], rr[:, 2]) > 0.995, n
            assert abs(np.dot(M @ rl[:, 0], rr[:, 0])) > 0.98, n


def test_inverse_bind_matrices_and_local_trs(built):
    sk = built["sk"]
    ibm = sk.inverse_bind_matrices()
    assert np.isfinite(ibm).all()
    assert np.allclose(np.einsum("jab,jbc->jac", sk.world, ibm), np.eye(4), atol=1e-9)
    # local TRS recompose the world matrices
    trs = sk.local_trs()
    W = np.zeros_like(sk.world)
    for j in R.topological_order(sk.parents):
        t, q = trs[j]
        m = np.eye(4)
        m[:3, :3] = R.quat_to_matrix(q)
        m[:3, 3] = t
        W[j] = m if sk.parents[j] < 0 else W[sk.parents[j]] @ m
        assert abs(np.linalg.norm(q) - 1) < 1e-9
    assert np.abs(W - sk.world).max() < 1e-9


def test_weights_normalized_finite_top4_no_cross_side(built):
    sk, j, w, pos = built["sk"], built["joints"], built["weights"], built["pos"]
    dense = built["g"]["weights"]
    assert np.isfinite(dense).all() and (dense >= 0).all()
    assert np.allclose(dense.sum(1), 1.0, atol=1e-9)
    assert j.shape == (len(pos), R.MAX_INFLUENCES) and w.dtype == np.float32
    assert np.abs(w.sum(1) - 1).max() < 1e-6
    assert (j < sk.joint_count).all()
    # what top-4 drops is small: the largest discarded mass per vertex
    srt = -np.sort(-dense, axis=1)
    assert srt[:, 4:].sum(1).max() < 0.2
    side = np.array([1 if n.endswith("_l") else -1 if n.endswith("_r") else 0 for n in sk.names])
    for k in range(R.MAX_INFLUENCES):
        s = side[j[:, k]] * (w[:, k] > 1e-3)
        assert not ((pos[:, 0] > 0.03) & (s < 0)).any(), "right-side bone on a left vertex"
        assert not ((pos[:, 0] < -0.03) & (s > 0)).any(), "left-side bone on a right vertex"


def test_bind_pose_reconstructs_the_mesh(built):
    sk = built["sk"]
    out = R.skin_vertices(sk, built["pos"], built["joints"], built["weights"], sk.world)
    assert np.abs(out - built["pos"]).max() < 1e-6  # float32 weights


def _edges(faces):
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    return np.unique(np.sort(e, axis=1), axis=0)


POSES = {  # world axes of the rest pose: X = character's left, Y = up, Z = front
    "elbows_90": lambda sk: {"lowerarm_l": about_world(sk, "lowerarm_l", [1, 0, 0], -90),
                             "lowerarm_r": about_world(sk, "lowerarm_r", [1, 0, 0], -90)},
    "hips_60_knees_90": lambda sk: {"thigh_l": about_world(sk, "thigh_l", [1, 0, 0], -60),
                                    "thigh_r": about_world(sk, "thigh_r", [1, 0, 0], -60),
                                    "calf_l": about_world(sk, "calf_l", [1, 0, 0], 90),
                                    "calf_r": about_world(sk, "calf_r", [1, 0, 0], 90)},
    "arms_raised": lambda sk: {"upperarm_l": about_world(sk, "upperarm_l", [0, 0, 1], 60),
                               "upperarm_r": about_world(sk, "upperarm_r", [0, 0, 1], -60)},
    "arms_lowered": lambda sk: {"upperarm_l": about_world(sk, "upperarm_l", [0, 0, 1], -35),
                                "upperarm_r": about_world(sk, "upperarm_r", [0, 0, 1], 35)},
    "stride": lambda sk: {"thigh_l": about_world(sk, "thigh_l", [1, 0, 0], -30),
                          "thigh_r": about_world(sk, "thigh_r", [1, 0, 0], 20),
                          "calf_r": about_world(sk, "calf_r", [1, 0, 0], 40)},
    "spine_neck_twist": lambda sk: {"spine_02": about_world(sk, "spine_02", [0, 1, 0], 20),
                                    "spine_03": about_world(sk, "spine_03", [0, 1, 0], 15),
                                    "neck_01": about_world(sk, "neck_01", [1, 0, 0], 20),
                                    "head": about_world(sk, "head", [0, 1, 0], 30)},
    "fist_and_wrist": lambda sk: {"hand_l": about_world(sk, "hand_l", [1, 0, 0], -30),
                                  **{f"{f}_0{k}_l": rx(70) for f in ("index", "middle", "ring", "pinky")
                                     for k in (1, 2, 3)}},
}


@pytest.mark.parametrize("pose", sorted(POSES))
def test_articulated_poses_deform_plausibly(built, pose):
    sk, pos, faces, j, w = built["sk"], built["pos"], built["faces"], built["joints"], built["weights"]
    world = posed_world(sk, POSES[pose](sk))
    out = R.skin_vertices(sk, pos, j, w, world)
    assert np.isfinite(out).all()
    e = _edges(faces)
    l0 = np.linalg.norm(pos[e[:, 0]] - pos[e[:, 1]], axis=1)
    l1 = np.linalg.norm(out[e[:, 0]] - out[e[:, 1]], axis=1)
    ratio = l1 / np.maximum(l0, 1e-9)
    # LBS creases compress and stretch small edges locally; the bulk of the mesh must stay near rest length.
    # The perineum (3.5 mm edges between the two thighs' skin) is the known LBS weak spot: 60 deg of hip flexion
    # stretches it 6.2x (it is under the trousers; recorded in docs/NPC-01_ULFAR.md); bounded separately.
    mid = pos[e].mean(1)
    perineum = (np.abs(mid[:, 0]) < 0.03) & (mid[:, 1] > 0.8) & (mid[:, 1] < 0.93) & (np.abs(mid[:, 2]) < 0.08)
    assert 0.08 < ratio.min() and ratio[~perineum].max() < 3.6, (ratio.min(), ratio[~perineum].max())
    assert ratio[perineum].max() < 7.0
    assert np.quantile(np.abs(np.log(ratio)), 0.99) < np.log(1.6)
    # vertices dominated by one bone move rigidly with it (relative to their rest position under that bone)
    dom = w[:, 0] == 1.0
    pal = world @ sk.inverse_bind_matrices()
    rigid = np.einsum("vij,vj->vi", pal[j[dom, 0]], np.c_[pos[dom], np.ones(dom.sum())])[:, :3]
    assert np.abs(rigid - out[dom]).max() < 1e-9
    # the posed bones actually moved their skin (a no-op pose would pass every check above)
    moved = np.linalg.norm(out - pos, axis=1)
    assert moved.max() > 0.03
    # no vertex jumps further than the farthest reach of the moved chain
    assert moved.max() < 1.5


def test_elbow_bend_keeps_volume(built):
    """Candy-wrapper / collapse check at the elbow: the arm cross-section at the joint keeps >= 55% of its rest
    radius when bent 90 degrees."""
    sk, pos, j, w = built["sk"], built["pos"], built["joints"], built["weights"]
    world = posed_world(sk, POSES["elbows_90"](sk))
    out = R.skin_vertices(sk, pos, j, w, world)
    e = _idx(sk, "lowerarm_l")
    ring = np.flatnonzero(np.linalg.norm(pos - sk.heads[e], axis=1) < 0.06)
    r0 = np.linalg.norm(pos[ring] - sk.heads[e], axis=1).mean()
    r1 = np.linalg.norm(out[ring] - world[e, :3, 3], axis=1).mean()
    assert r1 > 0.55 * r0, (r0, r1)
