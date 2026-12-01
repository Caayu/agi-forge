"""UV rasterization: which surface point every texel shows, with its interpolated attributes and tangent frame.

Texcoords follow glTF (origin top-left, v down); image row r covers v in [r/H, (r+1)/H). The tangent frame is
per-vertex (accumulated per-triangle UV gradients, Gram-Schmidt against the normal), close to the MikkTSpace frame
renderers rebuild, and uses the glTF normal-map convention: +X = +u, +Y = -v (up in the image), +Z = the normal.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def vertex_normals(pos: np.ndarray, faces: np.ndarray) -> np.ndarray:
    p = pos.astype(np.float64)
    n = np.cross(p[faces[:, 1]] - p[faces[:, 0]], p[faces[:, 2]] - p[faces[:, 0]])  # area weighted
    vn = np.zeros_like(p)
    for k in range(3):
        np.add.at(vn, faces[:, k], n)
    return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-20)


@dataclass
class Bake:
    size: int
    tri: np.ndarray  # (H, W) int32 triangle index or -1
    bary: np.ndarray  # (H, W, 3) float32
    mask: np.ndarray  # (H, W) bool, texels covered by a triangle
    idx: tuple  # (rows, cols) of covered texels (flattened order used by every field)
    pos: np.ndarray  # (K, 3) float32 rest position of covered texels
    nrm: np.ndarray  # (K, 3)
    tan: np.ndarray  # (K, 3) +u direction on the surface
    bit: np.ndarray  # (K, 3) image-up (-v) direction on the surface
    texel_mm: np.ndarray  # (K,) approximate surface size of a texel, mm
    faces: np.ndarray
    uv_faces: np.ndarray
    su: np.ndarray = None  # (K,) metres per texel along +u
    sv: np.ndarray = None  # (K,) metres per texel along v

    def interp(self, attr: np.ndarray, corners: str = "vertex") -> np.ndarray:
        """Interpolate a per-vertex (`faces` indexing) or per-uv-corner (`uv_faces`) attribute at covered texels."""
        f = (self.faces if corners == "vertex" else self.uv_faces)[self.tri[self.idx]]
        b = self.bary[self.idx]
        a = np.asarray(attr)
        if a.ndim == 1:
            return (a[f] * b).sum(1)
        return np.einsum("kc,kcd->kd", b, a[f])

    def image(self, values: np.ndarray, fill=0.0, dilate: int = 8) -> np.ndarray:
        """(K,) or (K, C) texel values -> (H, W[, C]) float32 image; empty texels take the nearest covered texel
        within `dilate` texels (mip-map padding), the rest `fill`."""
        from scipy import ndimage

        v = np.asarray(values, dtype=np.float32)
        shape = (self.size, self.size) + v.shape[1:]
        img = np.full(shape, fill, dtype=np.float32)
        img[self.idx] = v
        if dilate:
            d, (ri, ci) = ndimage.distance_transform_edt(~self.mask, return_indices=True)
            near = (d > 0) & (d <= dilate)
            img[near] = img[ri[near], ci[near]]
        return img


def rasterize(pos: np.ndarray, faces: np.ndarray, uv: np.ndarray, uv_faces: np.ndarray, size: int) -> Bake:
    pos = np.asarray(pos, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    uv_faces = np.asarray(uv_faces, dtype=np.int64)
    uvp = np.asarray(uv, dtype=np.float64) * size - 0.5  # texel centres at integer coordinates
    tri = np.full((size, size), -1, dtype=np.int32)
    bary = np.zeros((size, size, 3), dtype=np.float32)
    T = uvp[uv_faces]  # (F, 3, 2)
    lo = np.floor(T.min(1)).astype(int)
    hi = np.ceil(T.max(1)).astype(int)
    lo = np.clip(lo, 0, size - 1)
    hi = np.clip(hi, 0, size - 1)
    for f in range(len(faces)):
        (x0, y0), (x1, y1) = lo[f], hi[f]
        xs, ys = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
        a, b, c = T[f]
        den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(den) < 1e-14:
            continue
        l0 = ((b[1] - c[1]) * (xs - c[0]) + (c[0] - b[0]) * (ys - c[1])) / den
        l1 = ((c[1] - a[1]) * (xs - c[0]) + (a[0] - c[0]) * (ys - c[1])) / den
        l2 = 1 - l0 - l1
        inside = (l0 >= -1e-6) & (l1 >= -1e-6) & (l2 >= -1e-6)
        if not inside.any():
            continue
        r, cc = ys[inside], xs[inside]
        tri[r, cc] = f
        bary[r, cc] = np.stack([l0[inside], l1[inside], l2[inside]], 1)
    mask = tri >= 0
    idx = np.nonzero(mask)

    # per-vertex tangent frame from UV gradients (glTF v down: image-up = -dP/dv)
    p0, p1, p2 = pos[faces[:, 0]], pos[faces[:, 1]], pos[faces[:, 2]]
    u0, u1, u2 = (np.asarray(uv, np.float64)[uv_faces[:, k]] for k in range(3))
    e1, e2 = p1 - p0, p2 - p0
    d1, d2 = u1 - u0, u2 - u0
    r = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    r = np.where(np.abs(r) < 1e-20, 1e-20, r)
    dPdu = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) / r[:, None]
    dPdv = (e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) / r[:, None]
    vn = vertex_normals(pos, faces)
    tv = np.zeros_like(pos)
    bv = np.zeros_like(pos)
    for k in range(3):
        np.add.at(tv, faces[:, k], dPdu)
        np.add.at(bv, faces[:, k], -dPdv)
    fb = Bake(size, tri, bary, mask, idx, None, None, None, None, None, faces, uv_faces)
    P = fb.interp(pos)
    N = fb.interp(vn)
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    Tt = fb.interp(tv)
    Tt -= N * (Tt * N).sum(1, keepdims=True)
    Tt /= np.maximum(np.linalg.norm(Tt, axis=1, keepdims=True), 1e-20)
    Bt = fb.interp(bv)
    Bt -= N * (Bt * N).sum(1, keepdims=True) + Tt * (Bt * Tt).sum(1, keepdims=True)
    Bt /= np.maximum(np.linalg.norm(Bt, axis=1, keepdims=True), 1e-20)
    # texel footprint: |dP/du| / size on the triangle
    ft = fb.tri[idx]
    su = np.linalg.norm(dPdu[ft], axis=1) / size
    sv = np.linalg.norm(dPdv[ft], axis=1) / size
    tmm = np.sqrt(su * sv) * 1000
    return Bake(size, tri, bary, mask, idx, P.astype(np.float32), N.astype(np.float32), Tt.astype(np.float32),
                Bt.astype(np.float32), tmm.astype(np.float32), faces, uv_faces, su.astype(np.float32),
                sv.astype(np.float32))


def normals_from_height_image(bake: Bake, height_img: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """Tangent-space normals (K, 3) from a dilated height image (metres) by central differences in texel space,
    scaled by each texel's metric size along u and v (glTF: +Y = image up = -v)."""
    h = np.asarray(height_img, dtype=np.float64)
    hp = np.pad(h, 1, mode="edge")
    dx = (hp[1:-1, 2:] - hp[1:-1, :-2]) / 2
    dy = (hp[2:, 1:-1] - hp[:-2, 1:-1]) / 2  # +row = +v
    su = np.maximum(bake.su.astype(np.float64), 1e-9)
    sv = np.maximum(bake.sv.astype(np.float64), 1e-9)
    gu = dx[bake.idx] / su
    gb = -dy[bake.idx] / sv
    n = np.stack([-strength * gu, -strength * gb, np.ones_like(gu)], 1)
    return (n / np.linalg.norm(n, axis=1, keepdims=True)).astype(np.float32)


def normal_map_from_height(bake: Bake, height_fn, eps_m: float = 1e-4, strength: float = 1.0) -> np.ndarray:
    """Tangent-space normals of a height field h(p) (metres, along the normal) by central differences along the
    texel's tangent frame. Returns (K, 3) unit vectors in glTF tangent space."""
    P, T, B = bake.pos.astype(np.float64), bake.tan.astype(np.float64), bake.bit.astype(np.float64)
    dhu = (height_fn(P + eps_m * T) - height_fn(P - eps_m * T)) / (2 * eps_m)
    dhv = (height_fn(P + eps_m * B) - height_fn(P - eps_m * B)) / (2 * eps_m)
    n = np.stack([-strength * dhu, -strength * dhv, np.ones_like(dhu)], 1)
    return (n / np.linalg.norm(n, axis=1, keepdims=True)).astype(np.float32)


def encode_normal(n: np.ndarray) -> np.ndarray:
    return np.clip(n * 0.5 + 0.5, 0, 1)


def linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1 / 2.4) - 0.055)


def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    c = np.asarray(c, dtype=np.float64)
    return np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4))


def save_png(path, img: np.ndarray, srgb_from_linear: bool = False, bits: int = 8) -> None:
    from PIL import Image

    a = np.asarray(img, dtype=np.float64)
    if srgb_from_linear:
        a = linear_to_srgb(a)
    a = np.clip(a, 0, 1)
    if bits == 16:
        Image.fromarray((a * 65535 + 0.5).astype(np.uint16)).save(path)
        return
    Image.fromarray((a * 255 + 0.5).astype(np.uint8)).save(path, compress_level=6)
