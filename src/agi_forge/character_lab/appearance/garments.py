"""Garment geometry for an authored character (NPC-01: first reusable authoring unit, not a universal system).

Three constructions, chosen per piece:
- shell: a region of the body surface (vertex mask), subdivided once, pushed out by an ease field along smoothed
  normals, relaxed (Laplacian) so the cloth bridges anatomical concavities, then kept at a minimum clearance from
  the skin. Inherits the body's topology, UVs (per corner) and skin weights (interpolated). Shirt, trousers, boots.
- hull tube: a ring sweep around a vertical or limb axis whose radius at each height and angle is the body's
  cross-section support function (convex hull: cloth spans across the legs) plus ease, made to hang (it never
  narrows faster than a drape allows going down) and folded. Tunic skirt, rolled cuffs, belt, boot bands.
- front sheet: a height field in front of the dressed body, dilated (stiff leather bridges hollows) and hanging
  from its highest point. Leather apron.
Openings get a rim (the cloth's thickness), so edges never read as zero-thickness surfaces.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from agi_forge.character_lab.appearance.bake import vertex_normals
from agi_forge.character_lab.appearance.face import smoothstep


@dataclass
class Part:
    name: str
    pos: np.ndarray  # (N, 3)
    faces: np.ndarray  # (F, 3)
    uv: np.ndarray  # (T, 2) glTF
    uvi: np.ndarray  # (F, 3) into uv
    weights: np.ndarray | None = None  # (N, J) dense skin weights, or None (assigned later)
    info: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------------------------- helpers
def edges_of(faces):
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    return np.unique(np.sort(e, axis=1), axis=0)


def laplacian(x, faces, iters, lam=0.5, pinned=None):
    e = edges_of(faces)
    n = len(x)
    deg = np.bincount(e.ravel(), minlength=n).astype(np.float64)
    y = x.astype(np.float64).copy()
    for _ in range(iters):
        acc = np.zeros_like(y)
        np.add.at(acc, e[:, 0], y[e[:, 1]])
        np.add.at(acc, e[:, 1], y[e[:, 0]])
        avg = acc / np.maximum(deg, 1)[:, None] if y.ndim == 2 else acc / np.maximum(deg, 1)
        ny = (1 - lam) * y + lam * avg
        if pinned is not None:
            ny[pinned] = y[pinned]
        y = ny
    return y


def boundary_loops(faces):
    """Ordered boundary vertex loops of a triangle mesh."""
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    key = np.sort(e, axis=1)
    u, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    bd = e[cnt[inv] == 1]  # directed boundary edges
    nxt = {int(a): int(b) for a, b in bd}
    loops, seen = [], set()
    for a in list(nxt):
        if a in seen:
            continue
        loop, v = [], a
        while v not in seen and v in nxt:
            seen.add(v)
            loop.append(v)
            v = nxt[v]
        if len(loop) > 2:
            loops.append(np.array(loop))
    return loops


def subdivide(pos, faces, uv, uvi, attrs: list[np.ndarray]):
    """1-to-4 midpoint subdivision of positions (shared edges) and per-corner UVs; per-vertex attributes are
    averaged at new vertices."""
    pos = np.asarray(pos, float)
    F = np.asarray(faces, np.int64)
    T = np.asarray(uvi, np.int64)
    e = edges_of(F)
    emap = {(int(a), int(b)): len(pos) + i for i, (a, b) in enumerate(e)}
    newp = np.concatenate([pos, (pos[e[:, 0]] + pos[e[:, 1]]) / 2])
    na = [np.concatenate([a, (a[e[:, 0]] + a[e[:, 1]]) / 2]) for a in attrs]
    te = edges_of(T)
    tmap = {(int(a), int(b)): len(uv) + i for i, (a, b) in enumerate(te)}
    newuv = np.concatenate([uv, (uv[te[:, 0]] + uv[te[:, 1]]) / 2])

    def mid(m, a, b):
        return m[(min(a, b), max(a, b))]

    nf, nt = [], []
    for (a, b, c), (ta, tb, tc) in zip(F, T):
        ab, bc, ca = mid(emap, a, b), mid(emap, b, c), mid(emap, c, a)
        tab, tbc, tca = mid(tmap, ta, tb), mid(tmap, tb, tc), mid(tmap, tc, ta)
        nf += [[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]]
        nt += [[ta, tab, tca], [tab, tb, tbc], [tca, tbc, tc], [tab, tbc, tca]]
    return newp, np.array(nf), newuv, np.array(nt), na


class BodyProbe:
    """Closest skin point and normal (dense samples + KD-tree)."""

    def __init__(self, pos, faces, density=6e5, seed=0):
        pos = np.asarray(pos, float)
        faces = np.asarray(faces, np.int64)
        vn = vertex_normals(pos, faces)
        a, b, c = pos[faces[:, 0]], pos[faces[:, 1]], pos[faces[:, 2]]
        area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
        rng = np.random.default_rng(seed)
        n = int(area.sum() * density)
        f = rng.choice(len(faces), size=n, p=area / area.sum())
        r1, r2 = rng.random(n), rng.random(n)
        s = np.sqrt(r1)
        w = np.stack([1 - s, s * (1 - r2), s * r2], 1)
        self.p = np.concatenate([w[:, :1] * a[f] + w[:, 1:2] * b[f] + w[:, 2:] * c[f], pos])
        nn = np.concatenate([w[:, :1] * vn[faces[f, 0]] + w[:, 1:2] * vn[faces[f, 1]] + w[:, 2:] * vn[faces[f, 2]], vn])
        self.n = nn / np.linalg.norm(nn, axis=1, keepdims=True)
        self.tree = cKDTree(self.p)

    def clearance(self, q):
        """Signed distance-like clearance of points from the skin (along the closest sample's normal)."""
        d, i = self.tree.query(q, k=4)
        off = ((q[:, None] - self.p[i]) * self.n[i]).sum(-1)
        return off.min(1), self.n[i[:, 0]]

    def push_out(self, q, min_clear):
        c, n = self.clearance(q)
        mc = np.broadcast_to(np.asarray(min_clear, float), c.shape)
        bad = c < mc
        q = q.copy()
        q[bad] += n[bad] * (mc[bad] - c[bad])[:, None]
        return q, int(bad.sum())


# ----------------------------------------------------------------------------------------------- shell
def shell(name, pos, faces, uv, uvi, weights, vmask, ease_fn, probe: BodyProbe, relax=12, min_clear=0.003,
          fold_fn=None, subdiv=True) -> Part:
    pos = np.asarray(pos, float)
    faces = np.asarray(faces, np.int64)
    sel = vmask[faces].all(1)
    F, T = faces[sel], np.asarray(uvi, np.int64)[sel]
    used = np.unique(F)
    remap = -np.ones(len(pos), np.int64)
    remap[used] = np.arange(len(used))
    F = remap[F]
    P = pos[used]
    W = np.asarray(weights, float)[used]
    tused = np.unique(T)
    tremap = -np.ones(len(uv), np.int64)
    tremap[tused] = np.arange(len(tused))
    T = tremap[T]
    UV = np.asarray(uv, float)[tused]
    if subdiv:
        P, F, UV, T, (W,) = subdivide(P, F, UV, T, [W])
    # smoothed normals of the relaxed body region (cloth does not follow small anatomy)
    Ps = laplacian(P, F, 25)
    n = vertex_normals(Ps, F)
    e = ease_fn(P)
    Q = P + n * e[:, None]
    loops = boundary_loops(F)
    bnd = np.concatenate(loops) if loops else np.zeros(0, np.int64)
    for _ in range(relax):
        Q = laplacian(Q, F, 2, lam=0.5)
        Q, _ = probe.push_out(Q, np.maximum(min_clear, 0.6 * e))
    if fold_fn is not None:
        n2 = vertex_normals(Q, F)
        Q = Q + n2 * fold_fn(P, Q)[:, None]
        Q, _ = probe.push_out(Q, min_clear)
    pushed = probe.push_out(Q, min_clear)[1]
    return Part(name, Q, F, UV, T, W, {"construction": "shell", "boundary_loops": len(loops),
                                       "vertices": int(len(Q)), "pushed_out_final": pushed,
                                       "boundary_vertices": int(len(bnd))})


def add_rim(part: Part, thickness: float, uv_width: float = 0.004) -> Part:
    """Thickness at the openings: every boundary loop is duplicated inward (opposite the outward normal) and
    stitched to the original edge."""
    P, F = part.pos, part.faces
    n = vertex_normals(P, F)
    loops = boundary_loops(F)
    P2, F2, UV2, T2 = [P], [F], [part.uv], [part.uvi]
    W2 = [part.weights] if part.weights is not None else None
    base, tbase = len(P), len(part.uv)
    # uv of a boundary vertex: any corner that uses it
    corner_uv = {}
    for f, t in zip(F, part.uvi):
        for v, tt in zip(f, t):
            corner_uv.setdefault(int(v), int(tt))
    for loop in loops:
        inner = P[loop] - n[loop] * thickness
        idx = base + np.arange(len(loop))
        P2.append(inner)
        if W2 is not None:
            W2.append(part.weights[loop])
        uvo = part.uv[[corner_uv[int(v)] for v in loop]]
        uvin = uvo + np.array([0, uv_width])
        tidx_o = tbase + np.arange(len(loop))
        tidx_i = tbase + len(loop) + np.arange(len(loop))
        UV2 += [uvo, uvin]
        tri, tt = [], []
        L = len(loop)
        for i in range(L):
            a, b = loop[i], loop[(i + 1) % L]
            c, d = idx[i], idx[(i + 1) % L]
            ta, tb, tc, td = tidx_o[i], tidx_o[(i + 1) % L], tidx_i[i], tidx_i[(i + 1) % L]
            tri += [[b, a, c], [b, c, d]]
            tt += [[tb, ta, tc], [tb, tc, td]]
        F2.append(np.array(tri))
        T2.append(np.array(tt))
        base += L
        tbase += 2 * L
    out = Part(part.name, np.concatenate(P2), np.concatenate(F2), np.concatenate(UV2), np.concatenate(T2),
               np.concatenate(W2) if W2 is not None else None, dict(part.info))
    out.info["rim_thickness_mm"] = thickness * 1000
    return out


# ----------------------------------------------------------------------------------------------- hull tubes
def support_radius(points, centre_xz, thetas):
    """Support function of a 2D point set about a centre: max projection on each direction (radians, 0 = +Z)."""
    d = np.stack([np.sin(thetas), np.cos(thetas)], 1)  # (x, z)
    rel = points[:, [0, 2]] - centre_xz
    return (rel @ d.T).max(0)


def hull_tube(name, body_pts, y_top, y_bottom, centre_fn, ease_fn, n_theta=96, n_y=40, hang=0.04,
              fold_fn=None, smooth=(1.5, 2.5), uv_rect=(0, 0, 1, 1), y_band=0.012) -> Part:
    """Vertical tube (skirt, belt). body_pts: points that the cloth covers (the hull is taken per height band)."""
    ys = np.linspace(y_top, y_bottom, n_y)
    th = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
    R = np.zeros((n_y, n_theta))
    C = np.array([centre_fn(y) for y in ys])  # (n_y, 2) x, z
    for i, y in enumerate(ys):
        band = body_pts[np.abs(body_pts[:, 1] - y) < y_band]
        if len(band) < 8:
            R[i] = R[i - 1] if i else 0.1
            continue
        R[i] = support_radius(band, C[i], th) + ease_fn(y, th)
    # hang: going down, the radius may shrink by at most `hang` per metre of drop (relative), never jumps in
    for i in range(1, n_y):
        dy = ys[i - 1] - ys[i]
        R[i] = np.maximum(R[i], R[i - 1] * (1 - hang * dy / 0.05))
    R = ndimage.gaussian_filter(R, smooth, mode=("nearest", "wrap"))
    if fold_fn is not None:
        R = R + fold_fn(ys[:, None], th[None, :])
    pos = np.zeros((n_y, n_theta + 1, 3))
    tt = np.concatenate([th, [2 * np.pi]])
    Rw = np.concatenate([R, R[:, :1]], 1)
    pos[..., 0] = C[:, :1] + Rw * np.sin(tt)[None]
    pos[..., 2] = C[:, 1:] + Rw * np.cos(tt)[None]
    pos[..., 1] = ys[:, None]
    u0, v0, u1, v1 = uv_rect
    uv = np.stack(np.meshgrid(u0 + (u1 - u0) * tt / (2 * np.pi), v0 + (v1 - v0) * np.linspace(0, 1, n_y)), -1)
    return _grid_part(name, pos, uv, {"construction": "hull_tube", "rows": n_y, "cols": n_theta})


def limb_tube(name, axis_a, axis_b, t0, t1, body_pts, ease_fn, n_theta=48, n_t=10, fold_fn=None,
              uv_rect=(0, 0, 1, 1)):
    """Ring sweep along a limb segment a->b between parameters t0..t1 (cuffs, boot bands, sleeve rolls)."""
    a, b = np.asarray(axis_a, float), np.asarray(axis_b, float)
    u = (b - a) / np.linalg.norm(b - a)
    ref = np.cross(u, [0, 0, 1.0]) if abs(u[2]) < 0.9 else np.cross(u, [1.0, 0, 0])
    ref /= np.linalg.norm(ref)
    ref2 = np.cross(u, ref)
    ts = np.linspace(t0, t1, n_t)
    th = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
    rel = np.asarray(body_pts, float) - a
    along = rel @ u / np.linalg.norm(b - a)
    R = np.zeros((n_t, n_theta))
    for i, t in enumerate(ts):
        band = rel[np.abs(along - t) < 0.03]
        perp = band - (band @ u)[:, None] * u
        d = np.cos(th)[:, None] * ref + np.sin(th)[:, None] * ref2
        R[i] = (perp @ d.T).max(0) + ease_fn(t, th)
    R = ndimage.gaussian_filter(R, (0.8, 1.5), mode=("nearest", "wrap"))
    if fold_fn is not None:
        R = R + fold_fn(ts[:, None], th[None, :])
    tt = np.concatenate([th, [2 * np.pi]])
    Rw = np.concatenate([R, R[:, :1]], 1)
    centre = a[None] + ts[:, None] * (b - a)[None]
    dirs = np.cos(tt)[:, None] * ref + np.sin(tt)[:, None] * ref2
    pos = centre[:, None] + Rw[..., None] * dirs[None]
    u0, v0, u1, v1 = uv_rect
    uv = np.stack(np.meshgrid(u0 + (u1 - u0) * tt / (2 * np.pi), v0 + (v1 - v0) * np.linspace(0, 1, n_t)), -1)
    return _grid_part(name, pos, uv, {"construction": "limb_tube", "rows": n_t, "cols": n_theta})


def _grid_part(name, pos, uv, info, closed_u=True):
    ny, nx = pos.shape[:2]
    idx = np.arange(ny * nx).reshape(ny, nx)
    a, b = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel()
    c, d = idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    F = np.concatenate([np.stack([a, c, b], 1), np.stack([b, c, d], 1)])
    P = pos.reshape(-1, 3)
    # outward winding: face normal away from the local axis (column centroid)
    cen = pos.mean(1, keepdims=True).repeat(nx, 1).reshape(-1, 3)
    fn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    if ((fn * (P[F[:, 0]] - cen[F[:, 0]])).sum(1) < 0).mean() > 0.5:
        F = F[:, [0, 2, 1]]
    return Part(name, P, F, uv.reshape(-1, 2), F.copy(), None, info)


def merge_seam(part: Part, tol=1e-7) -> Part:
    """Weld duplicated positions (the u = 0/1 seam of tubes) keeping separate UV corners."""
    P = part.pos
    key = np.round(P / 1e-6).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    newP = P[first]
    F = inv.reshape(-1)[part.faces]
    W = part.weights[first] if part.weights is not None else None
    return Part(part.name, newP, F, part.uv, part.uvi, W, part.info)


# ----------------------------------------------------------------------------------------------- front sheet
def front_sheet(name, occluders: list[np.ndarray], outline_fn, x_range, y_range, res=0.006, offset=0.006,
                dilate_m=0.03, hang_slope=0.25, fold_fn=None) -> Part:
    """Height field z(x, y) in front of everything in `occluders` (point clouds), inside outline_fn(x, y) >= 0."""
    xs = np.arange(x_range[0], x_range[1] + 1e-9, res)
    ys = np.arange(y_range[1], y_range[0] - 1e-9, -res)  # top to bottom
    Z = np.full((len(ys), len(xs)), -1.0)
    pts = np.concatenate(occluders)
    ix = np.clip(np.round((pts[:, 0] - xs[0]) / res).astype(int), 0, len(xs) - 1)
    iy = np.clip(np.round((ys[0] - pts[:, 1]) / res).astype(int), 0, len(ys) - 1)
    inside = (pts[:, 0] >= xs[0] - res) & (pts[:, 0] <= xs[-1] + res) & (pts[:, 1] <= ys[0] + res) & (pts[:, 1] >= ys[-1] - res)
    np.maximum.at(Z, (iy[inside], ix[inside]), pts[inside, 2])
    k = max(1, int(dilate_m / res))
    Z = ndimage.maximum_filter(Z, size=(k, k))
    # hang: below the highest point the sheet descends at most `hang_slope` (dz per dy) inward
    for i in range(1, len(ys)):
        Z[i] = np.maximum(Z[i], Z[i - 1] - hang_slope * res)
    Z = ndimage.gaussian_filter(Z, 1.5) + offset
    if fold_fn is not None:
        X, Y = np.meshgrid(xs, ys)
        Z = Z + fold_fn(X, Y)
    X, Y = np.meshgrid(xs, ys)
    pos = np.stack([X, Y, Z], -1)
    inside = outline_fn(X, Y) >= 0
    ny, nx = Z.shape
    idx = np.arange(ny * nx).reshape(ny, nx)
    a, b = idx[:-1, :-1], idx[:-1, 1:]
    c, d = idx[1:, :-1], idx[1:, 1:]
    keepq = inside[:-1, :-1] & inside[:-1, 1:] & inside[1:, :-1] & inside[1:, 1:]
    F = np.concatenate([np.stack([a[keepq], c[keepq], b[keepq]], 1), np.stack([b[keepq], c[keepq], d[keepq]], 1)])
    used = np.unique(F)
    remap = -np.ones(ny * nx, np.int64)
    remap[used] = np.arange(len(used))
    P = pos.reshape(-1, 3)[used]
    U = np.stack([(X.ravel()[used] - xs[0]) / (xs[-1] - xs[0]), (ys[0] - Y.ravel()[used]) / (ys[0] - ys[-1])], 1)
    F = remap[F]
    fn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    if (fn[:, 2] < 0).mean() > 0.5:
        F = F[:, [0, 2, 1]]
    return Part(name, P, F, U, F.copy(), None, {"construction": "front_sheet", "res_m": res})
