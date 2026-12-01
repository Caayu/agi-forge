"""Skeleton and skin of a generated character (NPC-01), backend-neutral.

The backend gives the joint positions, parents, Blender-style rolls and per-vertex weights of a named rig
profile on its own topology (`AnnyBackend.game_engine_rig`). This module turns that into what glTF needs:

- joint world frames: Blender bone convention (Y along head->tail, roll about it) computed in the Blender
  frame (Z-up, front -Y) where the MPFB rolls are defined, then converted to the glTF frame by the same Y-up
  swizzle as the positions, applied on both sides (C @ M @ C^T, the Blender glTF exporter's convention): in
  glTF the bone runs along its local -Z (C maps Blender +Y to glTF -Z). Checked against Blender 5.3 edit bones
  built from the same heads, tails and rolls (max 5e-6, tests/test_npc01_rig.py and docs/NPC-01_ULFAR.md);
- local TRS per joint (rest == bind), inverse bind matrices, top-k influences renormalized;
- weight transfer to geometry that is not the body (garments, hair, eyes): closest point on the body
  surface, barycentric blend of the body weights, optional smoothing along the new geometry.

The skeleton's rest pose is the body's rest pose (MakeHuman A-pose), so the importer's
`restPoseVertexDeviation` is 0 (AGI Motion M5 contract, docs/AGI_MOTION_M5_ANIMATED_CHARACTER.md §2).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Blender (Z-up, character faces -Y) -> glTF (Y-up, faces +Z): (x, y, z) -> (x, z, -y).
BLENDER_TO_GLTF = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
MAX_INFLUENCES = 4  # AGI Motion M5: JOINTS_0/WEIGHTS_0 only
BONE_AXIS_LOCAL = np.array([0.0, 0.0, -1.0])  # head->tail in a joint's local glTF frame (BLENDER_TO_GLTF @ +Y)


def _rodrigues(axis: np.ndarray, angle: float) -> np.ndarray:
    k = axis / np.linalg.norm(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)


def bone_matrix(head: np.ndarray, tail: np.ndarray, roll: float) -> np.ndarray:
    """3x3 rotation of a Blender edit bone (columns X, Y, Z; Y = head->tail), Blender frame.

    Minimal-arc rotation of +Y onto the bone direction, then `roll` about the bone axis (Blender's
    vec_roll_to_mat3; the degenerate -Y case uses Blender's fallback diag(-1, -1, 1))."""
    v = np.asarray(tail, float) - np.asarray(head, float)
    nor = v / np.linalg.norm(v)
    y = np.array([0.0, 1.0, 0.0])
    c = float(np.dot(y, nor))
    axis = np.cross(y, nor)
    if np.linalg.norm(axis) < 1e-9:
        b = np.eye(3) if c > 0 else np.diag([-1.0, -1.0, 1.0])
    else:
        b = _rodrigues(axis, float(np.arccos(np.clip(c, -1.0, 1.0))))
    return _rodrigues(nor, roll) @ b if roll != 0.0 else b


def quat_from_matrix(m: np.ndarray) -> np.ndarray:
    """(x, y, z, w) unit quaternion of a rotation matrix, w >= 0."""
    t = np.trace(m)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        q = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s]
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s]
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s, (m[1, 0] - m[0, 1]) / s]
    q = np.array(q)
    q /= np.linalg.norm(q)
    return -q if q[3] < 0 else q


def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


@dataclass
class Skeleton:
    names: list[str]
    parents: list[int]  # -1 for the root
    heads: np.ndarray  # (J, 3) glTF frame, metres
    tails: np.ndarray  # (J, 3)
    rolls: np.ndarray  # (J,) radians, Blender convention
    world: np.ndarray = None  # (J, 4, 4) rest world matrices, glTF frame

    def __post_init__(self):
        order = topological_order(self.parents)
        if sorted(order) != list(range(len(self.names))):
            raise ValueError("skeleton parents do not form a forest")
        C = BLENDER_TO_GLTF
        w = np.zeros((len(self.names), 4, 4))
        for j in range(len(self.names)):
            hb, tb = C.T @ self.heads[j], C.T @ self.tails[j]  # glTF -> Blender
            r = C @ bone_matrix(hb, tb, float(self.rolls[j])) @ C.T
            w[j, :3, :3] = r
            w[j, :3, 3] = self.heads[j]
            w[j, 3, 3] = 1.0
        self.world = w

    @property
    def joint_count(self) -> int:
        return len(self.names)

    def local_trs(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """(translation, quaternion xyzw) of every joint relative to its parent (root: to the armature)."""
        out = []
        for j, p in enumerate(self.parents):
            m = self.world[j] if p < 0 else np.linalg.inv(self.world[p]) @ self.world[j]
            out.append((m[:3, 3].copy(), quat_from_matrix(m[:3, :3])))
        return out

    def inverse_bind_matrices(self) -> np.ndarray:
        return np.stack([np.linalg.inv(m) for m in self.world])


def topological_order(parents: list[int]) -> list[int]:
    children: dict[int, list[int]] = {}
    for j, p in enumerate(parents):
        children.setdefault(p, []).append(j)
    out, stack = [], list(reversed(children.get(-1, [])))
    while stack:
        j = stack.pop()
        out.append(j)
        stack.extend(reversed(children.get(j, [])))
    return out


def top_influences(dense: np.ndarray, k: int = MAX_INFLUENCES, floor: float = 1e-4) -> tuple[np.ndarray, np.ndarray]:
    """Dense (V, J) weights -> (V, k) uint16 joints and float32 weights summing to 1 (largest k, ties by index).

    Weights below `floor` are dropped before renormalizing; unused slots point at the vertex's first joint with
    weight 0 (the importer requires an in-range index in every slot)."""
    dense = np.asarray(dense, dtype=np.float64)
    order = np.argsort(-dense, axis=1, kind="stable")[:, :k]
    w = np.take_along_axis(dense, order, axis=1)
    w = np.where(w > floor, w, 0.0)
    s = w.sum(axis=1, keepdims=True)
    if (s <= 0).any():
        raise ValueError(f"{int((s <= 0).sum())} vertices have no influence above {floor}")
    w = w / s
    joints = np.where(w > 0, order, order[:, :1])
    return joints.astype(np.uint16), w.astype(np.float32)


def closest_point_weights(body_pos: np.ndarray, body_faces: np.ndarray, body_dense: np.ndarray,
                          points: np.ndarray, density: float = 2.0e6, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Dense weights of arbitrary points from the closest point on the body surface (barycentric blend).

    The surface is sampled densely (`density` samples per m^2, plus the vertices) and searched with a KD-tree:
    no spatial-index dependency, ~1 mm accuracy at the default density. Returns (weights (N, J), distance (N,))."""
    from scipy.spatial import cKDTree

    P = np.asarray(body_pos, float)
    F = np.asarray(body_faces, np.int64)
    a, b, c = P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    rng = np.random.default_rng(seed)
    n = int(area.sum() * density)
    f = rng.choice(len(F), size=n, p=area / area.sum())
    r1, r2 = rng.random(n), rng.random(n)
    s_ = np.sqrt(r1)
    bary = np.stack([1 - s_, s_ * (1 - r2), s_ * r2], 1)
    sp = bary[:, :1] * a[f] + bary[:, 1:2] * b[f] + bary[:, 2:] * c[f]
    # vertices as exact samples
    vf = np.full(len(P), -1)
    allp = np.concatenate([sp, P])
    tree = cKDTree(allp)
    dist, idx = tree.query(np.asarray(points, float))
    W = np.zeros((len(points), body_dense.shape[1]))
    is_s = idx < n
    si = idx[is_s]
    fi = F[f[si]]
    W[is_s] = (body_dense[fi[:, 0]] * bary[si, :1] + body_dense[fi[:, 1]] * bary[si, 1:2]
               + body_dense[fi[:, 2]] * bary[si, 2:])
    W[~is_s] = body_dense[idx[~is_s] - n]
    del vf
    return W, dist


def smooth_weights(dense: np.ndarray, faces: np.ndarray, iterations: int, keep: np.ndarray | None = None) -> np.ndarray:
    """Laplacian smoothing of dense weights along a mesh (uniform neighbours); rows stay normalized.
    `keep` (bool per vertex) pins vertices that must keep their weights."""
    n = len(dense)
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    e = np.unique(np.sort(e, axis=1), axis=0)
    deg = np.bincount(e.ravel(), minlength=n).astype(np.float64)
    w = dense.copy()
    for _ in range(iterations):
        acc = np.zeros_like(w)
        np.add.at(acc, e[:, 0], w[e[:, 1]])
        np.add.at(acc, e[:, 1], w[e[:, 0]])
        nw = 0.5 * w + 0.5 * acc / np.maximum(deg, 1)[:, None]
        if keep is not None:
            nw[keep] = w[keep]
        w = nw
    return w / w.sum(axis=1, keepdims=True)


def skin_vertices(skeleton: Skeleton, positions: np.ndarray, joints: np.ndarray, weights: np.ndarray,
                  world_pose: np.ndarray) -> np.ndarray:
    """Linear blend skinning (for QC): world_pose (J, 4, 4) posed joint world matrices."""
    pal = world_pose @ skeleton.inverse_bind_matrices()
    p = np.c_[positions, np.ones(len(positions))]
    out = np.zeros((len(positions), 3))
    for k in range(joints.shape[1]):
        m = pal[joints[:, k]]
        out += weights[:, k:k + 1] * np.einsum("vij,vj->vi", m, p)[:, :3]
    return out
