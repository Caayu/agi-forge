"""Ulfar's grooming: hair swept back and tied at the nape, full trimmed beard greying at the chin, moustache,
eyebrows (the left one split by an old scar) and eyelashes. Uses the generic machinery of hair.py."""

from __future__ import annotations

import numpy as np

from agi_forge import seeds
from agi_forge.character_lab.appearance import face as F
from agi_forge.character_lab.appearance.hair import AtlasStyle, Groom, Strand, Surface, _tangent, grow

smoothstep = F.smoothstep

HAIR = (0.30, 0.235, 0.175)
SCALP_STYLES = [AtlasStyle(HAIR, grey_fraction=0.10, strands=110, wave=0.010),
                AtlasStyle(HAIR, grey_fraction=0.14, strands=95, wave=0.016),
                AtlasStyle((0.33, 0.26, 0.19), grey_fraction=0.12, strands=120, wave=0.008),
                AtlasStyle((0.27, 0.21, 0.16), grey_fraction=0.08, strands=100, wave=0.014),
                AtlasStyle(HAIR, grey_fraction=0.45, strands=100, wave=0.012),  # temples
                AtlasStyle(HAIR, grey_fraction=0.55, strands=90, wave=0.015),
                AtlasStyle(HAIR, grey_fraction=0.15, strands=26, wave=0.02, length_min=0.5, thickness_px=0.9),  # wisps
                AtlasStyle((0.26, 0.205, 0.155), grey_fraction=0.10, strands=190, wave=0.006, root_dark=0.35)]  # base
BEARD = (0.34, 0.255, 0.175)
BEARD_STYLES = [AtlasStyle(BEARD, grey_fraction=0.18, strands=85, wave=0.02, curl=0.6, thickness_px=1.3),
                AtlasStyle(BEARD, grey_fraction=0.22, strands=80, wave=0.025, curl=0.8, thickness_px=1.3),
                AtlasStyle((0.37, 0.28, 0.19), grey_fraction=0.15, strands=90, wave=0.018, curl=0.5, thickness_px=1.25),
                AtlasStyle((0.29, 0.22, 0.155), grey_fraction=0.2, strands=85, wave=0.022, curl=0.7, thickness_px=1.3),
                AtlasStyle(BEARD, grey_fraction=0.42, strands=85, wave=0.02, curl=0.7, thickness_px=1.3),  # chin
                AtlasStyle(BEARD, grey_fraction=0.5, strands=80, wave=0.024, curl=0.8, thickness_px=1.3),
                AtlasStyle((0.31, 0.235, 0.165), grey_fraction=0.15, strands=70, wave=0.012, curl=0.3,
                           thickness_px=1.1, spread_tip=0.25),  # moustache
                AtlasStyle((0.27, 0.205, 0.15), grey_fraction=0.18, strands=160, wave=0.015, curl=0.5,
                           thickness_px=1.2, root_dark=0.35)]  # dense base
FINE_STYLES = [AtlasStyle((0.29, 0.225, 0.17), grey_fraction=0.15, strands=30, wave=0.02, thickness_px=1.4,
                          length_min=0.55, root_dark=0.1),  # brows
               AtlasStyle((0.27, 0.21, 0.16), grey_fraction=0.3, strands=24, wave=0.03, thickness_px=1.4,
                          length_min=0.45, root_dark=0.1),
               AtlasStyle((0.10, 0.08, 0.07), grey_fraction=0.03, strands=34, wave=0.0, curl=0.0, thickness_px=1.5,
                          length_min=0.6, root_dark=0.0, spread_tip=0.15),  # upper lashes
               AtlasStyle((0.12, 0.10, 0.08), grey_fraction=0.03, strands=22, wave=0.0, thickness_px=1.4,
                          length_min=0.6, root_dark=0.0, spread_tip=0.1)]  # lower lashes


def _tube(T, ax, radius, half, segs=16, squash=0.75):
    ax = ax / np.linalg.norm(ax)
    u = np.cross(ax, [1, 0, 0])
    u /= np.linalg.norm(u)
    v = np.cross(ax, u)
    P, N, UV = [], [], []
    for j, h in enumerate((-half, half)):
        for i in range(segs + 1):
            a = 2 * np.pi * i / segs
            dvec = np.cos(a) * u + np.sin(a) * v * squash
            P.append(T + ax * h + dvec * radius)
            N.append(dvec / np.linalg.norm(dvec))
            UV.append([i / segs, j])
    tri = []
    for i in range(segs):
        a, b, c, d = i, i + 1, segs + 1 + i, segs + 2 + i
        tri += [[a, c, b], [b, c, d]]
    tri = np.array(tri)
    P, N = np.array(P), np.array(N)
    fn = np.cross(P[tri[:, 1]] - P[tri[:, 0]], P[tri[:, 2]] - P[tri[:, 0]])
    flip = (fn * N[tri[:, 0]]).sum(1) < 0
    tri[flip] = tri[flip][:, [0, 2, 1]]
    return P, tri, np.array(UV), N


def groom_ulfar(seed: int, pos, faces, face: F.Face, eye_fits: dict, scar=None) -> Groom:
    pos = np.asarray(pos, float)
    faces = np.asarray(faces, np.int64)
    rng = seeds.stream_rng(seed, "appearance.hair.roots")
    nz = seeds.stream_rng(seed, "appearance.hair.jitter")
    surf = Surface(pos, faces, pos[:, 1] > 1.2, samples_per_m2=3.0e6,
                   rng=seeds.stream_rng(seed, "appearance.hair.surface"))
    g = Groom()

    # ------------------------------------------------ scalp, combed back to a tie at the nape
    probe = np.array([[face.origin[0], face.origin[1] - 0.035, face.head_centre[2] - 0.2]])
    c, n, _ = surf.closest(probe)
    T = c[0] + n[0] * 0.016

    def scalp_dir(p, nn):
        L = face.local(p)
        lift = smoothstep(-0.03, 0.03, L[:, 2])[:, None] * np.array([0.0, 0.015, 0.0])
        return _tangent((T - p) + lift, nn)

    def scalp_density(p):
        return np.clip(F.scalp(face, p, soft=0.008) * 1.1, 0, 1) ** 1.6

    strands = []
    for layer, (count, width, h0, h1, cols) in enumerate(((620, 0.014, 0.0025, 0.007, [7]),
                                                         (620, 0.010, 0.006, 0.012, [0, 1, 2, 3]),
                                                         (260, 0.007, 0.010, 0.017, [0, 1, 2, 3, 6]))):
        roots, rn = surf.sample(scalp_density, count, rng)
        for r, nr in zip(roots, rn):
            L = face.local(r[None])[0]
            temple = abs(L[0]) > 0.05 and L[1] > -0.03 and L[2] > -0.07
            edge = float(scalp_density(r[None])[0])
            if (layer == 0 and edge < 0.98) or (layer == 1 and edge < 0.8):
                continue  # dense layers stay behind the hairline; only fine strands reach it
            col = int(rng.choice([4, 5])) if (temple and layer > 0 and rng.random() < 0.7) else int(rng.choice(cols))
            if edge < 0.85:
                col = 6
            length = np.linalg.norm(T - r) * 1.12 + rng.uniform(-0.004, 0.012)
            steps = max(6, int(length / 0.009))
            lift = rng.uniform(0.0, 0.003)
            hs = (lambda s, a=h0, b=h1, l=lift, e=edge: (a + (b - a) * np.sin(np.pi * min(s, 0.85) / 1.7) + l)
                  * (0.35 + 0.65 * e))
            pts, nrm = grow(surf, r, nr, scalp_dir, length, steps, hs, noise=lambda p, s: nz.normal(0, 0.06, 3) * (1 - s),
                            return_normals=True)
            k = np.linspace(0, 1, len(pts))[:, None]
            pts = pts + (T - pts[-1]) * smoothstep(0.55, 1.0, k) * 0.9
            strands.append(Strand(pts, nr, width * rng.uniform(0.8, 1.2) * (0.55 + 0.45 * edge), 0.45, col, "scalp", layer,
                                  nrm=nrm))
    g.groups["scalp"] = strands

    # ------------------------------------------------ tail below the tie
    tail = []
    for _ in range(90):
        a = rng.uniform(0, 2 * np.pi)
        r0 = rng.uniform(0, 0.011)
        start = T + np.array([np.cos(a) * r0, np.sin(a) * r0 * 0.7, 0])
        length = rng.uniform(0.12, 0.19)
        steps = 14
        sway = rng.normal(0, 0.008, 3)
        p = start.copy()
        pts = [p.copy()]
        for i in range(1, steps + 1):
            s = i / steps
            d = np.array([0, -1, -0.10 - 0.25 * s]) + sway + np.array([np.cos(a), 0, 0]) * 0.08 * s
            d /= np.linalg.norm(d)
            q = p + d * length / steps
            cc, cn, _ = surf.closest(q[None])
            off = (q - cc[0]) @ cn[0]
            if off < 0.012:
                q = q + cn[0] * (0.012 - off)
            p = q
            pts.append(p.copy())
        nn = np.array([np.cos(a) * 0.3, 0, -1.0])
        nn /= np.linalg.norm(nn)
        tail.append(Strand(np.array(pts), nn, rng.uniform(0.012, 0.02), 0.35, int(rng.choice([0, 1, 2, 3, 7])),
                           "tail", 1, side=np.array([1.0, 0, 0])))
    g.groups["tail"] = tail
    g.extras["hair_tie"] = _tube(T + np.array([0, -0.004, -0.0005]), np.array([0, -1.0, -0.12]), 0.0135, 0.007)

    # ------------------------------------------------ beard and moustache
    mouth = face.mouth

    def beard_dir(p, nn):
        L = face.local(p)
        toward_chin = np.c_[-np.sign(L[:, 0]) * smoothstep(0.02, 0.06, np.abs(L[:, 0])) * 0.35,
                            np.zeros(len(p)), np.full(len(p), 0.25)]
        return _tangent(np.array([0, -1.0, 0]) + toward_chin, nn)

    def beard_density(p):
        return np.clip(F.beard(face, p, soft=0.009) * 1.15, 0, 1) ** 2.0

    beard = []
    for layer, (count, width, Lr, h0, h1, cols) in enumerate(((650, 0.009, (0.018, 0.03), 0.0008, 0.006, [7]),
                                                             (650, 0.007, (0.03, 0.048), 0.002, 0.011, [0, 1, 2, 3]),
                                                             (260, 0.005, (0.035, 0.055), 0.004, 0.015, [0, 1, 2, 3]))):
        roots, rn = surf.sample(beard_density, count, rng)
        for r, nr in zip(roots, rn):
            L = face.local(r[None])[0]
            chin = abs(L[0]) < 0.03 and r[1] < mouth[1] - 0.015
            col = int(rng.choice([4, 5])) if (chin and layer > 0 and rng.random() < 0.6) else int(rng.choice(cols))
            edge = float(beard_density(r[None])[0])
            if (layer == 0 and edge < 0.9) or (layer == 1 and edge < 0.55):
                continue  # dense layers stay inside the beard line
            length = rng.uniform(*Lr) * (1.15 if chin else 1.0) * (0.45 + 0.55 * edge)
            pts, nrm = grow(surf, r, nr, beard_dir, length, 7,
                            lambda s, a=h0, b=h1, e=edge: (a + (b - a) * s ** 0.8) * (0.4 + 0.6 * e),
                            gravity_fn=lambda s: 0.25 * s, noise=lambda p, s: nz.normal(0, 0.12, 3), return_normals=True)
            if edge < 0.5:
                col = 6
            beard.append(Strand(pts, nr, width * rng.uniform(0.8, 1.25) * (0.5 + 0.5 * edge), 0.4, col, "beard", layer,
                                nrm=nrm, v0=0.06))
    sub = face.subnasale
    mloc = face.local(mouth[None])[0]
    sloc = face.local(sub[None])[0]

    def moust_density(p):
        L = face.local(p)
        band = smoothstep(mloc[1] + 0.002, mloc[1] + 0.005, L[:, 1]) * (1 - smoothstep(sloc[1] - 0.002, sloc[1] + 0.001, L[:, 1]))
        return band * (1 - smoothstep(face.mouth_half_width + 0.002, face.mouth_half_width + 0.01, np.abs(L[:, 0]))) \
            * smoothstep(0.005, 0.02, L[:, 2])

    def moust_dir(p, nn):
        L = face.local(p)
        return _tangent(np.c_[np.sign(L[:, 0]) * (0.35 + 6 * np.abs(L[:, 0])), np.full(len(p), -1.0),
                              np.full(len(p), 0.25)], nn)

    roots, rn = surf.sample(moust_density, 520, rng)
    for r, nr in zip(roots, rn):
        pts, nrm = grow(surf, r, nr, moust_dir, rng.uniform(0.018, 0.03), 6, lambda s: 0.0018 + 0.007 * s,
                        gravity_fn=lambda s: 0.3 * s, noise=lambda p, s: nz.normal(0, 0.08, 3), return_normals=True)
        beard.append(Strand(pts, nr, rng.uniform(0.007, 0.011), 0.45, int(rng.choice([0, 1, 2, 3, 6])), "moustache", 2,
                            nrm=nrm, v0=0.32))
    g.groups["beard"] = beard

    # ------------------------------------------------ eyebrows
    brows = []
    for side in (1, -1):
        def brow_density(p, side=side):
            L = face.local(p)
            x = L[:, 0] * side
            t = np.clip((x - 0.010) / 0.048, 0, 1)
            y_lo = 0.013 + 0.006 * np.sin(np.pi * np.clip(t * 1.1, 0, 1)) - 0.006 * t ** 2
            hgt = 0.0085 * (1 - 0.55 * t)
            yy = L[:, 1]
            m = smoothstep(y_lo - 0.0015, y_lo + 0.001, yy) * (1 - smoothstep(y_lo + hgt - 0.0015, y_lo + hgt + 0.001, yy))
            m = m * smoothstep(0.008, 0.013, x) * (1 - smoothstep(0.052, 0.06, x)) * (L[:, 2] > -0.005)
            if scar is not None and side > 0:
                c0, u = scar
                d = p - c0
                tt = d @ u
                lat = np.linalg.norm(d - tt[:, None] * u - (d @ np.array([0, 0, 1.0]))[:, None] * np.array([0, 0, 1.0]), axis=1)
                m = m * np.clip(smoothstep(0.0012, 0.0024, lat) + (np.abs(tt) > 0.01), 0, 1)
            return np.clip(m, 0, 1)

        def brow_dir(p, nn, side=side):
            L = face.local(p)
            t = np.clip((L[:, 0] * side - 0.010) / 0.048, 0, 1)
            return _tangent(np.c_[side * (0.25 + 1.2 * t), 1.0 - 1.6 * t, np.zeros(len(p))], nn)

        roots, rn = surf.sample(brow_density, 170, rng)
        for r, nr in zip(roots, rn):
            pts, nrm = grow(surf, r, nr, brow_dir, rng.uniform(0.006, 0.010), 4, lambda s: 0.0003 + 0.0011 * s,
                            noise=lambda p, s: nz.normal(0, 0.15, 3), return_normals=True)
            brows.append(Strand(pts, nr, rng.uniform(0.002, 0.003), 0.5, int(rng.choice([0, 0, 1])), "brow", 0,
                                nrm=nrm, v0=0.2))
    g.groups["brows"] = brows

    # ------------------------------------------------ eyelashes along the lid margins
    lashes = []
    gz = np.array([0, 0, 1.0])
    for fit in eye_fits.values():
        c, R = np.asarray(fit["centre"]), fit["radius_mm"] / 1000
        d = np.linalg.norm(pos - c, axis=1)
        dirn = (pos - c) / np.maximum(d[:, None], 1e-9)
        cand = np.flatnonzero((d - R < 0.0011) & (d - R > 0) & (dirn @ gz > 0.3))
        for upper in (True, False):
            sel = cand[(pos[cand, 1] > c[1]) == upper]
            if len(sel) < 4:
                continue
            q = pos[sel]
            q = q[np.argsort(q[:, 0])]
            seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
            nseg = 9 if upper else 6
            tt = np.linspace(seg[0] + 0.001, seg[-1] - 0.001, nseg + 1)
            mq = np.stack([np.interp(tt, seg, q[:, k]) for k in range(3)], 1)
            up = np.array([0, 1.0, 0]) if upper else np.array([0, -1.0, 0])
            for i in range(nseg):
                a, b = mq[i], mq[i + 1]
                mid = (a + b) / 2
                rad = mid - c
                rad /= np.linalg.norm(rad)
                tpos = (i + 0.5) / nseg
                length = (0.0085 if upper else 0.0048) * (0.55 + 0.45 * np.sin(np.pi * tpos))
                d0 = rad * 0.55 + gz * 0.55 + up * 0.35
                d0 /= np.linalg.norm(d0)
                sv = np.linspace(0, 1, 5)
                pts = mid + length * (sv[:, None] * d0 + (sv ** 2)[:, None] * up * 0.45)
                nn = np.cross(b - a, d0)
                nn /= np.linalg.norm(nn)
                if nn @ gz < 0:
                    nn = -nn
                lashes.append(Strand(pts, nn, np.linalg.norm(b - a) * 1.08, 0.9, 2 if upper else 3, "lash", 0,
                                     side=(b - a) / np.linalg.norm(b - a)))
    g.groups["lashes"] = lashes
    g.report = {k: len(v) for k, v in g.groups.items()}
    g.report["tie_point"] = np.round(T, 4).tolist()
    return g
