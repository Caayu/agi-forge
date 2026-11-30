"""Shared helpers for the v0.2B morphology probes. Evaluation only: NOT the Morphology Engine.

Used by `tools/probes/morphology_capacity.py` and `tools/probes/defect_correctives.py`.

The probe model is an Anny 0.6.2 model with the same rig and topology as production
(`anny`/`anny`, license allowlist unchanged) plus every local change and four facial
actions (Face Units, CC0) that are needed only to *test* the mouth under opening/smile.
With every extra coefficient at 0 its rest geometry is bit-identical to the production
model (checked and recorded by each probe). Nothing here is used by `generate()`.
"""

from __future__ import annotations

import gzip
import re
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from agi_forge.character_lab import anatomy_qc, anthropometry  # noqa: E402
from agi_forge.character_lab.anthropometry_goal import load_goal  # noqa: E402
from agi_forge.character_lab.backends import anny_backend  # noqa: E402
from agi_forge.character_lab.mesh import HumanMesh  # noqa: E402
from agi_forge.character_lab.spec import BackendRef, Body, load_spec  # noqa: E402
from agi_forge.character_lab.variation import apply_variation  # noqa: E402

REF = BackendRef(name="anny", version="0.6.2", rig="anny", topology="anny")
# Exactly this list, so the probes share one Anny cache entry.
PROBE_FACIAL_ACTIONS = ["jawOpen", "mouthSmileLeft", "mouthSmileRight", "eyeBlinkLeft"]
V01B = sorted((REPO / "specs/characters/v0.1B").glob("cl-b0*.json"))
# The 26 B2A measurements of the v0.2A round trips, with their default tolerances.
B2A_GOAL = REPO / "specs/goals/v0.2A/roundtrip/cl-rt-b02-f26-average.json"


def v01b_bodies() -> dict[str, Body]:
    out = {}
    for path in V01B:
        spec = load_spec(path)
        out[spec.character_id] = apply_variation(spec.seed, spec.body, spec.body_variation)[0]
    return out


def b2a_targets() -> tuple[list[str], np.ndarray]:
    goal = load_goal(B2A_GOAL)
    return [t.name for t in goal.targets], np.array([t.tolerance_si for t in goal.targets])


def body(age=30.0, sex=0.0, muscle=0.5, weight=0.5, height=0.5, proportions=0.5) -> Body:
    return Body(age_years=float(age), sex_morph=float(sex), muscle=float(muscle), weight=float(weight),
                height=float(height), proportions=float(proportions))


class ProbeModel:
    def __init__(self, phenotypes: str = "default"):
        anny, torch = anny_backend._import_anny()
        anny.paths.set_anny_cache_path(anny_backend.default_cache_dir())
        self.torch = torch
        t0 = time.perf_counter()
        self.model = anny.Anny(rig=REF.rig, topology=REF.topology, local_changes="all",
                               facial_actions=PROBE_FACIAL_ACTIONS, phenotypes=phenotypes,
                               extrapolate_phenotypes=False, skinning_method="lbs").to(dtype=torch.float64)
        self.build_s = time.perf_counter() - t0
        backend = anny_backend.AnnyBackend()
        self.base = backend._model(REF)
        self.static = backend._static(REF, self.base)
        self.kp = backend._keypoints(REF, self.base)
        self.faces = self.static["indices"].astype(np.int64)
        self.labels = list(self.model.local_change_labels)
        self.n = int(self.model.template_vertices.shape[0])
        self.comp = anthropometry.connected_components(self.faces, self.n)
        p0 = self.rest(body())
        vols = [abs(anthropometry.signed_volume(p0, self.faces[self.comp[self.faces[:, 0]] == c]))
                for c in range(self.comp.max() + 1)]
        self.body_comp = int(np.argmax(vols))
        self.body_mask = self.comp == self.body_comp
        self.face_comp = self.comp[self.faces[:, 0]]
        w = self.model.vertex_bone_weights.cpu().numpy()
        bi = self.model.vertex_bone_indices.cpu().numpy()
        self.bone_labels = list(self.model.bone_labels)
        self.dominant_bone = np.array([self.bone_labels[b] for b in bi[np.arange(self.n), w.argmax(axis=1)]])
        self._topo = None

    # ------------------------------------------------------------------ forward
    def phenotype(self, b: Body, extra: dict | None = None) -> dict:
        age, _ = anny_backend.AnnyBackend.age_years_to_anny(b.age_years)
        ph = {"gender": b.sex_morph, "age": age, "muscle": b.muscle, "weight": b.weight, "height": b.height,
              "proportions": b.proportions, **(extra or {})}
        return {k: self.torch.tensor([float(v)], dtype=self.torch.float64) for k, v in ph.items()}

    def rest(self, b: Body, lc: dict | None = None, fa: dict | None = None, extra: dict | None = None,
             production: bool = False) -> np.ndarray:
        """Rest vertices in the glTF frame, grounded exactly like AnnyBackend.generate (float64)."""
        m = self.base if production else self.model
        with self.torch.no_grad():
            kw = {"phenotype_kwargs": self.phenotype(b, extra)}
            if not production:
                kw["local_changes_kwargs"] = lc or None
                kw["facial_actions"] = fa or None
            r = m(**kw)["rest_vertices"][0].cpu().numpy().astype(np.float64)
        return ground(r @ anny_backend.ANNY_TO_GLTF.T)

    def ungrounded(self, b: Body, lc: dict | None = None, fa: dict | None = None) -> np.ndarray:
        with self.torch.no_grad():
            r = self.model(phenotype_kwargs=self.phenotype(b), local_changes_kwargs=lc or None,
                           facial_actions=fa or None)["rest_vertices"][0].cpu().numpy().astype(np.float64)
        return r @ anny_backend.ANNY_TO_GLTF.T

    # ------------------------------------------------------------------ measurement
    def mesh(self, pos: np.ndarray) -> HumanMesh:
        return HumanMesh(positions=pos.astype(np.float32), indices=self.static["indices"])

    def landmarks(self, pos: np.ndarray) -> dict:
        with self.torch.no_grad():
            kp = self.kp({"vertices": self.torch.from_numpy(pos.astype(np.float32).astype(np.float64))[None]})[0].numpy()
        return {"keypoints": {label: [float(x) for x in kp[i]] for i, label in enumerate(self.kp.labels)},
                "vertex_loops": {"waist": list(self.static["waist_loop"])}}

    def b2a(self, pos: np.ndarray, names: list[str]) -> np.ndarray:
        mesh = self.mesh(pos)
        if self._topo is None:
            self._topo = anthropometry.MeshTopology.of(mesh)
        vals = anthropometry.measure_values(mesh, self.landmarks(pos), names, topology=self._topo)
        return np.array([np.nan if vals[n] is None else vals[n] for n in names])

    def intersections(self, pos: np.ndarray) -> np.ndarray:
        """(K, 2) self-intersecting triangle pairs of the float32 mesh (same detector as anatomy_qc)."""
        return anatomy_qc.self_intersections(pos.astype(np.float32).astype(np.float64), self.faces)

    def body_body(self, pairs: np.ndarray) -> np.ndarray:
        c = self.face_comp
        return pairs[(c[pairs[:, 0]] == self.body_comp) & (c[pairs[:, 1]] == self.body_comp)]

    def vertex_set(self, pattern: str) -> np.ndarray:
        """Body vertices whose dominant skinning bone matches the regex."""
        rx = re.compile(pattern)
        return np.flatnonzero(self.body_mask & np.array([bool(rx.fullmatch(b)) for b in self.dominant_bone]))

    def tris_within(self, verts: np.ndarray) -> np.ndarray:
        inside = np.zeros(self.n, dtype=bool)
        inside[verts] = True
        return np.flatnonzero(inside[self.faces].all(axis=1))

    # ------------------------------------------------------------------ raw MPFB2 targets (CC0)
    def target_delta(self, rel_path: str) -> np.ndarray:
        """A MakeHuman/MPFB2 .target.gz as an (N, 3) glTF-frame delta on this topology.

        Mapping verified against the model's own local-change blendshapes (see `verify_target_mapping`).
        """
        root = Path(anny_backend._import_anny()[0].__file__).parent / "data/mpfb2/targets"
        bmi = self.model.base_mesh_vertex_indices.cpu().numpy()
        inv = np.full(int(bmi.max()) + 1, -1)
        inv[bmi] = np.arange(len(bmi))
        d = np.zeros((self.n, 3))
        with gzip.open(root / rel_path, "rt") as f:
            for line in f:
                a = line.split()
                k = int(a[0])
                if k < len(inv) and inv[k] >= 0:
                    d[inv[k]] = [float(x) for x in a[1:4]]
        # MakeHuman: Y up, Z front, decimetres -> glTF: Y up, Z front, metres
        return d * 0.1

    def verify_target_mapping(self, labels=("nose-trans-forward", "nose-trans-up", "l-ear-trans-forward",
                                            "chin-prominent-incr", "mouth-trans-forward")) -> dict:
        """Max |raw-file delta - model local-change delta| over a few labels (both in glTF metres)."""
        cats = {"nose": "nose", "l-ear": "ears", "chin": "chin", "mouth": "mouth"}
        worst, used = 0.0, []
        z = self.ungrounded(body())
        for lbl in labels:
            if lbl not in self.labels:
                continue
            cat = next(v for k, v in cats.items() if lbl.startswith(k))
            d_model = self.ungrounded(body(), lc={lbl: 1.0}) - z
            worst = max(worst, float(np.abs(self.target_delta(f"{cat}/{lbl}.target.gz") - d_model).max()))
            used.append(lbl)
        return {"labels": used, "max_abs_difference_m": worst}


def ground(pos: np.ndarray) -> np.ndarray:
    pos = pos.copy()
    pos[:, 1] -= pos[:, 1].min()
    return pos


# ---------------------------------------------------------------------------- geometry helpers
def procrustes(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Similarity-align b onto a. Returns (RMS residual in a's units, scale factor size(b)/size(a))."""
    a0, b0 = a - a.mean(0), b - b.mean(0)
    na, nb = np.linalg.norm(a0), np.linalg.norm(b0)
    u, s, vt = np.linalg.svd(b0.T @ a0)
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1
        r = u @ vt
    bb = (b0 @ r) * (na / nb)
    return float(np.sqrt(((bb - a0) ** 2).sum(1).mean())), float(nb / na)


def point_triangle_closest(p: np.ndarray, tri: np.ndarray) -> np.ndarray:
    """Closest points on triangles tri (M, 3, 3) for points p (N, 3): returns (N, M, 3). Ericson's method."""
    a, b, c = tri[None, :, 0], tri[None, :, 1], tri[None, :, 2]
    p = p[:, None, :]
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(-1), (ac * ap).sum(-1)
    bp = p - b
    d3, d4 = (ab * bp).sum(-1), (ac * bp).sum(-1)
    cp = p - c
    d5, d6 = (ab * cp).sum(-1), (ac * cp).sum(-1)
    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4
    den = np.where(np.abs(va + vb + vc) < 1e-30, 1e-30, va + vb + vc)
    v, w = vb / den, vc / den
    res = a + ab * v[..., None] + ac * w[..., None]
    # edges and vertices
    def lerp(x, y, t):
        return x + (y - x) * np.clip(t, 0, 1)[..., None]
    cand = [res,
            lerp(a, b, np.where(np.abs(d1 - d3) < 1e-30, 0, d1 / np.where(np.abs(d1 - d3) < 1e-30, 1, d1 - d3))),
            lerp(a, c, np.where(np.abs(d2 - d6) < 1e-30, 0, d2 / np.where(np.abs(d2 - d6) < 1e-30, 1, d2 - d6))),
            lerp(b, c, np.where(np.abs((d4 - d3) + (d5 - d6)) < 1e-30, 0,
                                (d4 - d3) / np.where(np.abs((d4 - d3) + (d5 - d6)) < 1e-30, 1, (d4 - d3) + (d5 - d6))))]
    inside = (va >= 0) & (vb >= 0) & (vc >= 0)
    best = cand[0].copy()
    bestd = np.where(inside, ((cand[0] - p) ** 2).sum(-1), np.inf)
    for q in cand[1:]:
        q = np.broadcast_to(q, best.shape)
        d = ((q - p) ** 2).sum(-1)
        sel = d < bestd
        best[sel] = q[sel]
        bestd = np.minimum(bestd, d)
    return best


def signed_distance_to_surface(p: np.ndarray, pos: np.ndarray, faces: np.ndarray, tris: np.ndarray,
                               vertex_normals: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Signed distance of points p to the open surface given by triangles `tris`.

    Sign from the interpolated (area-weighted) vertex normal at the closest point:
    negative = behind the surface (inside the other body part). Returns (sd, closest point, normal).
    """
    tri = pos[faces[tris]]
    q = point_triangle_closest(p, tri)
    d2 = ((q - p[:, None]) ** 2).sum(-1)
    j = d2.argmin(1)
    qq = q[np.arange(len(p)), j]
    # barycentric normal at the closest point
    t = tri[j]
    v0, v1, v2 = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0], qq - t[:, 0]
    d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
    d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
    den = np.maximum(d00 * d11 - d01 * d01, 1e-30)
    bv, bw = (d11 * d20 - d01 * d21) / den, (d00 * d21 - d01 * d20) / den
    bu = 1 - bv - bw
    vn = vertex_normals[faces[tris[j]]]
    n = bu[:, None] * vn[:, 0] + bv[:, None] * vn[:, 1] + bw[:, None] * vn[:, 2]
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    sd = ((p - qq) * n).sum(1)
    return sd, qq, n


def vertex_normals(pos: np.ndarray, faces: np.ndarray) -> np.ndarray:
    fn = np.cross(pos[faces[:, 1]] - pos[faces[:, 0]], pos[faces[:, 2]] - pos[faces[:, 0]])
    vn = np.zeros_like(pos)
    for i in range(3):
        np.add.at(vn, faces[:, i], fn)
    return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-30)


def mirror_map(pos: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each masked vertex, the masked vertex nearest to its mirror image (x -> -x). Returns (map, error m)."""
    from scipy.spatial import cKDTree

    idx = np.flatnonzero(mask)
    tree = cKDTree(pos[idx])
    q = pos[idx] * np.array([-1.0, 1.0, 1.0])
    d, j = tree.query(q)
    mp = np.full(len(pos), -1)
    mp[idx] = idx[j]
    err = np.full(len(pos), np.nan)
    err[idx] = d
    return mp, err


# ---------------------------------------------------------------------------- rendering (evidence, not a renderer)
def rot(yaw, pitch):
    a, b = np.radians(yaw), np.radians(pitch)
    ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    return rx @ ry


def draw(ax, pos, faces, centre, half, yaw=0.0, pitch=0.0, red=None, scalar=None, vmax=None, title=""):
    from matplotlib.collections import PolyCollection

    rr = rot(yaw, pitch)
    q = (pos - centre) @ rr.T
    tri = q[faces]
    keep = (np.abs(tri[:, :, 0]) < half * 1.3).all(1) & (np.abs(tri[:, :, 1]) < half * 1.3).all(1)
    idx = np.flatnonzero(keep)
    tri = tri[idx]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-20)
    vis = fn[:, 2] > 0
    idx, tri, fn = idx[vis], tri[vis], fn[vis]
    order = np.argsort(tri[:, :, 2].mean(1))
    light = np.array([0.3, 0.5, 0.8]) / np.linalg.norm([0.3, 0.5, 0.8])
    shade = 0.3 + 0.7 * np.clip(fn[order] @ light, 0, 1)
    base = np.tile(np.array([0.82, 0.68, 0.58]), (len(order), 1))
    if scalar is not None:
        import matplotlib.cm as cm

        s = scalar[faces[idx[order]]].mean(1) / (vmax or max(float(np.nanmax(scalar)), 1e-9))
        base = cm.viridis(np.clip(s, 0, 1))[:, :3]
    if red is not None:
        base[red[idx[order]]] = [0.9, 0.1, 0.1]
    ax.add_collection(PolyCollection(tri[order][:, :, :2], facecolors=base * shade[:, None], edgecolors="none"))
    ax.set_xlim(-half, half)
    ax.set_ylim(-half, half)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=8)


def r6(x):
    return None if x is None else round(float(x), 6)
