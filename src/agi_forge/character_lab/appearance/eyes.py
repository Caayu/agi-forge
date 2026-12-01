"""Eyes of an authored character: an eyeball fitted inside the eyelids and a procedural iris/sclera texture.

The Anny eye helper (radius ~16.4 mm, 72 vertices) intersects the eyelids by construction (CL-B05: ~290 triangle
pairs per eye, +0.7 mm with the NPC-01 ancestry). It is replaced, not hidden: a UV sphere about the same centre
whose radius is the smallest eyelid/socket distance minus a clearance, so no skin vertex of the socket is inside
the eye and the lid margins rest on it. The UV is a polar (azimuthal equidistant) projection about the gaze axis:
the iris is a disc in the texture.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from agi_forge.character_lab.appearance.face import smoothstep
from agi_forge.character_lab.appearance.noise import Noise


@dataclass
class EyeFit:
    centre: np.ndarray
    radius: float
    gaze: np.ndarray
    clearance_mm: float
    socket_vertices: int
    min_socket_distance_mm: float
    helper_radius_mm: float
    helper_penetration_mm: float  # how deep the replaced helper went into the lids

    def to_dict(self):
        return {"centre": np.round(self.centre, 6).tolist(), "radius_mm": round(self.radius * 1000, 3),
                "gaze": np.round(self.gaze, 6).tolist(), "clearance_mm": self.clearance_mm,
                "socket_vertices_checked": self.socket_vertices,
                "min_socket_distance_mm": round(self.min_socket_distance_mm, 3),
                "replaced_helper_radius_mm": round(self.helper_radius_mm, 3),
                "replaced_helper_penetration_mm": round(self.helper_penetration_mm, 3)}


def fit_eye(pos: np.ndarray, helper_idx: np.ndarray, exclude: np.ndarray, clearance: float = 0.00025,
            gaze=(0.0, 0.0, 1.0)) -> EyeFit:
    P = np.asarray(pos, dtype=np.float64)
    c = P[helper_idx].mean(0)
    hr = float(np.linalg.norm(P[helper_idx] - c, axis=1).mean())
    keep = np.ones(len(P), bool)
    keep[exclude] = False
    d = np.linalg.norm(P - c, axis=1)
    sock = keep & (d < 0.025)
    dmin = float(d[sock].min())
    r = dmin - clearance
    return EyeFit(centre=c, radius=r, gaze=np.asarray(gaze, float), clearance_mm=clearance * 1000,
                  socket_vertices=int(sock.sum()), min_socket_distance_mm=dmin * 1000, helper_radius_mm=hr * 1000,
                  helper_penetration_mm=(hr - dmin) * 1000)


def eyeball_mesh(fit: EyeFit, rings: int = 24, segments: int = 32):
    """(positions, normals, uv (glTF), triangles) of a UV sphere about the gaze axis; ring 0 is the front pole."""
    g = fit.gaze / np.linalg.norm(fit.gaze)
    up = np.array([0.0, 1.0, 0.0])
    xa = np.cross(up, g)
    xa /= np.linalg.norm(xa)
    ya = np.cross(g, xa)
    pts, nrm, uv = [], [], []
    # front pole, then rings; denser near the front where the iris is
    thetas = np.concatenate([[0.0], np.pi * (np.linspace(0, 1, rings + 1)[1:] ** 1.35)])
    for i, th in enumerate(thetas):
        nseg = 1 if i == 0 or i == len(thetas) - 1 else segments
        for k in range(nseg):
            ph = 2 * np.pi * k / segments
            dvec = np.cos(th) * g + np.sin(th) * (np.cos(ph) * xa + np.sin(ph) * ya)
            pts.append(fit.centre + fit.radius * dvec)
            nrm.append(dvec)
            rr = 0.5 * th / np.pi
            uv.append([0.5 + rr * np.cos(ph), 0.5 - rr * np.sin(ph)])
    pts, nrm, uv = np.array(pts), np.array(nrm), np.array(uv)
    tris = []
    # fan at the front pole
    for k in range(segments):
        tris.append([0, 1 + k, 1 + (k + 1) % segments])
    base = 1
    for i in range(1, len(thetas) - 2):
        a0 = base + (i - 1) * segments
        b0 = a0 + segments
        for k in range(segments):
            a, b = a0 + k, a0 + (k + 1) % segments
            c, d = b0 + k, b0 + (k + 1) % segments
            tris += [[a, c, d], [a, d, b]]
    last = len(pts) - 1
    a0 = base + (len(thetas) - 3) * segments
    for k in range(segments):
        tris.append([a0 + k, last, a0 + (k + 1) % segments])
    tris = np.array(tris, dtype=np.int64)
    # outward winding (counter-clockwise seen from outside)
    v0, v1, v2 = pts[tris[:, 0]], pts[tris[:, 1]], pts[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    flip = (fn * (v0 - fit.centre)).sum(1) < 0
    tris[flip] = tris[flip][:, [0, 2, 1]]
    return pts, nrm, uv, tris


def eye_texture(seed: int, size: int = 1024, iris_angle: float = None, radius: float = 0.013):
    """sRGB albedo (H, W, 3), roughness (H, W) and a height map (H, W, metres) of the polar eye UV.

    Ulfar: steel grey-blue iris with a warm hazel collarette (central heterochromia), dark limbal ring, slightly
    yellowed sclera with fine vessels toward the corners. The iris radius is 6.0 mm on the eye surface."""
    if iris_angle is None:
        iris_angle = np.arcsin(0.006 / radius)
    pupil_angle = np.arcsin(0.0021 / radius)
    n = Noise(seed, "appearance.eyes.iris")
    nv = Noise(seed, "appearance.eyes.sclera")
    yy, xx = np.mgrid[0:size, 0:size]
    u = (xx + 0.5) / size - 0.5
    v = 0.5 - (yy + 0.5) / size
    rr = np.hypot(u, v)
    th = rr * 2 * np.pi  # polar angle from the gaze axis
    ph = np.arctan2(v, u)
    t = th / iris_angle  # 0 centre .. 1 limbus
    tp = pupil_angle / iris_angle
    pts = np.stack([np.cos(ph) * 3, np.sin(ph) * 3, t * 2], -1).reshape(-1, 3)
    fib = n.fbm(np.stack([np.cos(ph) * 40, np.sin(ph) * 40, t * 1.5], -1).reshape(-1, 3), 1.0, 4).reshape(size, size)
    crypt = n.cellular(pts * [1, 1, 1], 4.0)[0].reshape(size, size)
    steel = np.array([0.33, 0.41, 0.46])
    deep = np.array([0.15, 0.20, 0.25])
    hazel = np.array([0.55, 0.42, 0.22])
    iris = steel[None, None] * (1 + 0.35 * fib[..., None])
    iris = iris * (1 - 0.35 * smoothstep(0.55, 0.98, t)[..., None]) + deep * 0.35 * smoothstep(0.55, 0.98, t)[..., None]
    coll = np.exp(-((t - (tp + 0.16)) / 0.11) ** 2) * (0.75 + 0.25 * fib)
    iris = iris * (1 - 0.7 * coll[..., None]) + hazel * 0.7 * coll[..., None]
    iris *= (1 - 0.25 * (1 - smoothstep(0.0, 0.25, crypt)) * (t > tp + 0.2))[..., None]
    limbal = smoothstep(0.82, 1.0, t) * (1 - smoothstep(1.0, 1.1, t))
    iris *= (1 - 0.55 * limbal[..., None])
    pupil = 1 - smoothstep(tp - 0.02, tp + 0.01, t)
    col = iris * (1 - pupil[..., None]) + np.array([0.015, 0.015, 0.018]) * pupil[..., None]
    # sclera
    sclera = np.array([0.86, 0.83, 0.77]) * (1 + 0.03 * nv.fbm(pts, 2.0, 3).reshape(size, size))[..., None]
    side = np.abs(np.cos(ph))  # vessels toward the corners (left/right of the iris)
    ves = nv.ridged(np.stack([np.cos(ph) * 6, np.sin(ph) * 6, th * 4], -1).reshape(-1, 3), 1.0, 3).reshape(size, size)
    vmask = smoothstep(0.88, 0.97, ves) * smoothstep(1.3, 2.2, t) * side ** 2
    sclera = sclera * (1 - 0.45 * vmask[..., None]) + np.array([0.70, 0.30, 0.28]) * 0.45 * vmask[..., None]
    pink = smoothstep(2.6, 3.5, t) * side
    sclera = sclera * (1 - 0.3 * pink[..., None]) + np.array([0.80, 0.55, 0.52]) * 0.3 * pink[..., None]
    lim = smoothstep(0.98, 1.06, t)
    col = col * (1 - lim[..., None]) + sclera * lim[..., None]
    rough = np.where(t < 1.05, 0.06, 0.12)
    height = 0.0004 * (1 - smoothstep(0.9, 1.08, t)) * (1 - pupil * 0.6)  # iris plateau (for the PBR path)
    return np.clip(col, 0, 1), rough, height
