"""Hair, beard, eyebrows and eyelashes as alpha cards grown on the body surface, plus their strand atlases.

Grooming (all seeded, streams 'appearance.hair.*'):
- roots are sampled on the surface where a region field (face.scalp, face.beard, a brow band, the lid margins) is
  high, with a density that thins out toward the region's edge (no hard hairline);
- every root grows a guide polyline along a direction field (scalp: combed back toward a tie at the nape; beard:
  down the face and toward the chin; moustache: down and outward; brows: medial up, lateral out), held at a minimum
  height above the skin that grows along the strand (volume), free to hang below the chin and the tie;
- a card is a ribbon along the guide, lying tangent to the surface (its normal is the skin normal at the root), so
  the cards read as a volume rather than as planes; the shading normal of every card vertex is the skin normal
  (stored per vertex) for the same reason.

Atlas: columns of strand clumps drawn procedurally (coverage splatting, blur, downsample) in RGBA with individual
hair colour, grey hairs, darker roots and tapered tips. Alpha is meant for alpha-test (engine) and blending (Blender).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from agi_forge import seeds
from agi_forge.character_lab.appearance import face as F
from agi_forge.character_lab.appearance.bake import vertex_normals

smoothstep = F.smoothstep


# ----------------------------------------------------------------------------------------------- surface
class Surface:
    """Dense samples of the skin with normals for fast closest-point queries (KD-tree)."""

    def __init__(self, pos, faces, region_mask_v=None, samples_per_m2=4.0e6, rng=None):
        pos = np.asarray(pos, float)
        faces = np.asarray(faces, np.int64)
        if region_mask_v is not None:
            faces = faces[region_mask_v[faces].any(1)]
        vn = vertex_normals(pos, np.asarray(faces))
        a, b, c = pos[faces[:, 0]], pos[faces[:, 1]], pos[faces[:, 2]]
        area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
        n = int(area.sum() * samples_per_m2)
        rng = rng or np.random.default_rng(0)
        f = rng.choice(len(faces), size=n, p=area / area.sum())
        r1, r2 = rng.random(n), rng.random(n)
        s = np.sqrt(r1)
        w = np.stack([1 - s, s * (1 - r2), s * r2], 1)
        self.p = (w[:, :1] * a[f] + w[:, 1:2] * b[f] + w[:, 2:] * c[f])
        nn = w[:, :1] * vn[faces[f, 0]] + w[:, 1:2] * vn[faces[f, 1]] + w[:, 2:] * vn[faces[f, 2]]
        self.n = nn / np.linalg.norm(nn, axis=1, keepdims=True)
        self.tree = cKDTree(self.p)

    def closest(self, q):
        d, i = self.tree.query(np.atleast_2d(q))
        return self.p[i], self.n[i], d

    def sample(self, mask_fn, count, rng, oversample=None):
        """`count` distinct surface points with density proportional to mask_fn(p) (0..1): (points, normals)."""
        m = np.clip(mask_fn(self.p), 0, None)
        idx = np.flatnonzero(m > 1e-3)
        if len(idx) == 0:
            return np.zeros((0, 3)), np.zeros((0, 3))
        w = m[idx] / m[idx].sum()
        pick = rng.choice(idx, size=min(count, len(idx)), replace=False, p=w)
        return self.p[pick], self.n[pick]


def _tangent(v, n):
    t = v - n * (v * n).sum(-1, keepdims=True)
    return t / np.maximum(np.linalg.norm(t, axis=-1, keepdims=True), 1e-12)


# ----------------------------------------------------------------------------------------------- growth
@dataclass
class Strand:
    pts: np.ndarray  # (S, 3)
    root_n: np.ndarray  # (3,)
    width: float  # card width at the root (m)
    taper: float  # width at the tip / width at the root
    column: int  # atlas column
    group: str
    layer: int = 0
    side: np.ndarray = None  # (3,) card width direction at the root (default: root_n x first segment)
    nrm: np.ndarray = None  # (S, 3) skin normal under each point: the card stays tangent to the skin along its length
    v0: float = 0.0  # atlas start (0 = the strands' faded roots; > 0 for short cards whose root must show hair)


def grow(surface: Surface, root, root_n, dir_fn, length, steps, height_fn, gravity_fn=None, noise=None,
         return_normals=False):
    """Guide polyline from a root: steps along dir_fn(p, n), kept at least height_fn(s) above the skin.
    With return_normals, also the skin normal under every point."""
    pts = [root]
    nrms = [np.asarray(root_n, float)]
    p = root.copy()
    n = root_n.copy()
    ds = length / steps
    for k in range(1, steps + 1):
        s = k / steps
        d = dir_fn(p[None], n[None])[0]
        if gravity_fn is not None:
            g = gravity_fn(s)
            d = d * (1 - g) + np.array([0.0, -1.0, 0.0]) * g
        if noise is not None:
            d = d + noise(p, s)
        d /= np.linalg.norm(d)
        q = p + d * ds
        c, cn, dist = surface.closest(q)
        c, cn = c[0], cn[0]
        h = height_fn(s)
        off = (q - c) @ cn
        if off < h:  # inside the shell: push out along the skin normal
            q = q + cn * (h - off)
        n = cn
        p = q
        pts.append(p.copy())
        nrms.append(cn.copy())
    if return_normals:
        return np.array(pts), np.array(nrms)
    return np.array(pts)


def card_mesh(strands: list[Strand], atlas_cols: int, atlas_rows: int = 1, row_of=lambda s: 0):
    """Ribbons: positions, per-vertex normals (skin normal at the root), uv (glTF), triangles, strand id."""
    P, N, UV, T, SID = [], [], [], [], []
    base = 0
    for si, s in enumerate(strands):
        pts = s.pts
        S = len(pts)
        tang = np.gradient(pts, axis=0)
        tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-12)
        side0 = s.side if s.side is not None else np.cross(s.root_n, tang[0])
        sides = []
        for k in range(S):
            if s.nrm is not None:  # follow the skin: the ribbon never tilts into the scalp along a curved path
                sd = np.cross(s.nrm[k], tang[k])
                if sd @ side0 < 0:
                    sd = -sd
            else:
                sd = side0
            sd = sd - tang[k] * (sd @ tang[k])
            sd /= max(np.linalg.norm(sd), 1e-12)
            sides.append(sd)
        sides = np.array(sides)
        t = np.linspace(0, 1, S)
        w = s.width * (1 - (1 - s.taper) * t ** 1.3)
        left = pts - sides * w[:, None] / 2
        right = pts + sides * w[:, None] / 2
        c0 = s.column / atlas_cols
        c1 = (s.column + 1) / atlas_cols
        r = row_of(s)
        v0, v1 = r / atlas_rows, (r + 1) / atlas_rows
        for k in range(S):
            P += [left[k], right[k]]
            nk = s.nrm[k] if s.nrm is not None else s.root_n
            N += [nk, nk]
            v = v0 + (v1 - v0) * (s.v0 + (1 - s.v0) * t[k])
            UV += [[c0 + 0.02 / atlas_cols, v], [c1 - 0.02 / atlas_cols, v]]
            SID += [si, si]
        for k in range(S - 1):
            a, b, c, d = base + 2 * k, base + 2 * k + 1, base + 2 * k + 2, base + 2 * k + 3
            T += [[a, c, b], [b, c, d]]
        base += 2 * S
    P, N, UV, T = np.array(P), np.array(N), np.array(UV), np.array(T, dtype=np.int64)
    # front faces toward the skin normal side (outward)
    if len(T):
        fn = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
        flip = (fn * N[T[:, 0]]).sum(1) < 0
        T[flip] = T[flip][:, [0, 2, 1]]
    return P.astype(np.float32), N.astype(np.float32), UV.astype(np.float32), T, np.array(SID)


# ----------------------------------------------------------------------------------------------- atlas
@dataclass
class AtlasStyle:
    base_srgb: tuple
    grey_srgb: tuple = (0.70, 0.68, 0.64)
    grey_fraction: float = 0.1
    strands: int = 90
    thickness_px: float = 1.1
    wave: float = 0.012
    curl: float = 0.0
    root_dark: float = 0.25
    length_min: float = 0.75
    spread_tip: float = 0.0
    hue_jitter: float = 0.08


def draw_atlas(seed: int, stream: str, styles: list[AtlasStyle], cell_w: int = 256, height: int = 1024,
               ss: int = 2) -> np.ndarray:
    """RGBA float image (height, cell_w * len(styles), 4): one clump of strands per column, roots at the top."""
    rng = seeds.stream_rng(seed, stream)
    W = cell_w * len(styles)
    Hs, Ws = height * ss, W * ss
    cov = np.zeros((Hs, Ws))
    colacc = np.zeros((Hs, Ws, 3))
    for ci, st in enumerate(styles):
        x0 = ci * cell_w * ss
        cw = cell_w * ss
        for k in range(st.strands):
            L = rng.uniform(st.length_min, 1.0)
            xr = np.clip(rng.normal(0.5, 0.17), 0.06, 0.94) * cw  # clump: dense centre, sparse edges
            drift = rng.normal(0, 0.06) * cw + st.spread_tip * (xr - cw / 2)
            ph, fr = rng.uniform(0, 2 * np.pi), rng.uniform(2.0, 5.0)
            npts = int(Hs * L * 1.5)
            t = np.linspace(0, 1, npts)
            y = t * L * (Hs - 2)
            x = x0 + xr + drift * t ** 1.5 + st.wave * cw * np.sin(ph + fr * np.pi * t) * 4 \
                + st.curl * cw * 0.08 * np.sin(ph + 14 * np.pi * t)
            x = np.clip(x, x0 + 1, x0 + cw - 2)
            grey = rng.random() < st.grey_fraction
            base = np.array(st.grey_srgb if grey else st.base_srgb) * (1 + rng.normal(0, st.hue_jitter, 3) * [1, 0.9, 0.8])
            base *= rng.uniform(0.8, 1.2)
            thick = st.thickness_px * ss * rng.uniform(0.7, 1.3)
            t0 = rng.uniform(0.0, 0.32)  # strands start at different heights: no hard line at the card root
            fade = (1 - smoothstep(0.72, 1.0, t)) * smoothstep(t0, t0 + 0.16, t * L)
            shade = (1 - st.root_dark * (1 - smoothstep(0.0, 0.35, t)))[:, None] * (1 + 0.15 * smoothstep(0.6, 1.0, t))[:, None]
            xi, yi = np.round(x).astype(int), np.round(y).astype(int)
            wgt = fade * thick
            np.add.at(cov, (yi, xi), wgt)
            np.add.at(colacc, (yi, xi), (base[None] * shade) * wgt[:, None])
    sig = 0.6 * ss
    cov_b = ndimage.gaussian_filter(cov, sig)
    col_b = np.stack([ndimage.gaussian_filter(colacc[..., c], sig) for c in range(3)], -1)
    col = col_b / np.maximum(cov_b[..., None], 1e-9)
    alpha = 1 - np.exp(-1.4 * cov_b)
    # downsample
    alpha = alpha.reshape(height, ss, W, ss).mean((1, 3))
    col = col.reshape(height, ss, W, ss, 3).mean((1, 3))
    # colour where there is no hair: the column's mean colour (avoids dark fringes under bilinear filtering)
    for ci, st in enumerate(styles):
        sl = slice(ci * cell_w, (ci + 1) * cell_w)
        a = alpha[:, sl]
        mean = (col[:, sl] * a[..., None]).sum((0, 1)) / max(a.sum(), 1e-9)
        col[:, sl] = col[:, sl] * smoothstep(0.0, 0.3, a)[..., None] + mean * (1 - smoothstep(0.0, 0.3, a))[..., None]
    return np.concatenate([np.clip(col, 0, 1), np.clip(alpha, 0, 1)[..., None]], -1)


@dataclass
class Groom:
    groups: dict = field(default_factory=dict)  # name -> list[Strand]
    extras: dict = field(default_factory=dict)  # name -> (pos, faces, uv, nrm) solid parts (hair tie)
    report: dict = field(default_factory=dict)
