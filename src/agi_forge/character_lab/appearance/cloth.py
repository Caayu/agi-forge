"""Procedural materials of Ulfar's garments, evaluated at texel 3D points and baked into each part's UV layout.

Each material returns sRGB albedo, a height field (metres, for the normal map) and roughness. Directional
structure (warp/weft, twill, creases) uses a frame on the cloth: warp = world up projected on the surface, so the
pattern is continuous across UV seams. Wear is placed where a blacksmith's clothes wear: soot and dust low on the
garments and on the sleeves, sweat at the collar and armpits, spark burns on the apron and the shirt front, knee
wear on the trousers, scuffed toes and dusty soles on the boots.
"""

from __future__ import annotations

import numpy as np

from agi_forge.character_lab.appearance.face import smoothstep
from agi_forge.character_lab.appearance.noise import Noise


def frame(N, T):
    up = np.array([0.0, 1.0, 0.0])
    warp = up[None] - N * (N @ up)[:, None]
    bad = np.linalg.norm(warp, axis=1) < 0.2
    warp[bad] = T[bad]
    warp /= np.linalg.norm(warp, axis=1, keepdims=True)
    weft = np.cross(N, warp)
    return warp, weft


def _mix(a, b, t):
    t = np.clip(t, 0, 1)[:, None] if np.ndim(t) == 1 else np.clip(t, 0, 1)
    return a * (1 - t) + np.asarray(b) * t


class ClothMaterials:
    def __init__(self, seed: int, joints: dict, colours: dict, apron_outline=None):
        self.seed = seed
        self.J = {k: np.asarray(v, float) for k, v in joints.items()}
        self.col = {k: np.asarray(v, float) for k, v in colours.items()}
        self.n = {k: Noise(seed, f"appearance.cloth.{k}") for k in
                  ("tone", "slub", "dirt", "burn", "grain", "crease", "scuff", "fuzz", "stitch")}
        self.apron_outline = apron_outline

    # ------------------------------------------------------------------ shared wear
    def soot(self, p, amount=1.0):
        n = self.n["dirt"]
        low = smoothstep(0.75, 0.35, p[:, 1])
        blot = smoothstep(0.1, 0.6, n.fbm(p, 6.0, 4) + 0.3 * low)
        return np.clip(blot * amount, 0, 1)

    def sparks(self, p, density=0.02, size=0.0016):
        f1, _, cid = self.n["burn"].cellular(p, 180.0)
        hole = (cid < density) * (1 - smoothstep(size * 180 * 0.5, size * 180, f1))
        halo = (cid < density) * (1 - smoothstep(size * 180, size * 180 * 2.2, f1)) - hole
        return hole, np.clip(halo, 0, 1)

    # ------------------------------------------------------------------ linen
    def linen(self, p, N, T, kind="shirt"):
        warp, weft = frame(N, T)
        w = (p * warp).sum(1)
        f = (p * weft).sum(1)
        sl = self.n["slub"]
        pitch = 0.0011
        # plain weave relief + thread thickness variation (slubs along the threads)
        slub_w = sl.gradient(np.c_[f * 900, np.zeros(len(p)), w * 18], 1.0)
        slub_f = sl.gradient(np.c_[w * 900, np.ones(len(p)) * 5, f * 18], 1.0)
        h = 1.6e-5 * (np.cos(2 * np.pi * w / pitch) * np.cos(2 * np.pi * f / pitch))
        h += 1.2e-5 * (slub_w + slub_f)
        h += 3e-5 * sl.fbm(p, 180.0, 2)
        base = self.col["linen"]
        tone = 1 + 0.035 * self.n["tone"].fbm(p, 4.0, 3) + 0.05 * (0.5 * slub_w + 0.5 * slub_f) * 0.5
        col = base[None] * tone[:, None]
        # sweat and yellowing at the collar and armpits
        nc = self.J["neck_01"]
        collar = np.exp(-((p[:, 1] - (nc[1] - 0.03)) / 0.03) ** 2) * (np.hypot(p[:, 0], p[:, 2] - nc[2]) < 0.13)
        pits = np.zeros(len(p))
        for s in "lr":
            pits = np.maximum(pits, np.exp(-np.sum((p - (self.J[f"upperarm_{s}"] + [0, -0.05, -0.01])) ** 2, 1) / 0.06 ** 2))
        stain = np.clip(0.35 * collar + 0.45 * pits, 0, 1) * (0.6 + 0.4 * self.n["dirt"].fbm(p + 3, 25.0, 2))
        col = _mix(col, np.array([0.62, 0.55, 0.38]), stain * 0.6)
        # soot and charcoal: low on the skirt, on the sleeves and forearm rolls, smudges on the front
        sleeve = (np.abs(p[:, 0]) > 0.2) & (p[:, 1] < 1.42)
        so = self.soot(p) * (0.25 + 0.35 * sleeve + 0.35 * (kind == "cuff"))
        smudge = smoothstep(0.45, 0.75, self.n["dirt"].fbm(p + 11, 14.0, 4)) * 0.6
        col = _mix(col, np.array([0.22, 0.20, 0.18]), np.clip(so + smudge * 0.5, 0, 0.75))
        if kind == "skirt":
            hem = smoothstep(0.70, 0.60, p[:, 1])
            col = _mix(col, np.array([0.40, 0.36, 0.30]), hem * 0.5)
            # rolled hem: a raised band with a stitch line
            h += 2.5e-4 * smoothstep(0.640, 0.625, p[:, 1] - 0.012 * 0) * smoothstep(0.585, 0.6, p[:, 1])
        # spark burns on the front and sleeves (small brown holes with a scorched halo)
        hole, halo = self.sparks(p, density=0.003 + 0.006 * sleeve)
        front = (N[:, 2] > 0.2) | sleeve
        col = _mix(col, np.array([0.45, 0.33, 0.20]), halo * 0.55 * front)
        col = _mix(col, np.array([0.08, 0.06, 0.05]), hole * 0.9 * front)
        h -= hole * front * 2e-4
        # seams with stitching: side seams, shoulder seams, sleeve seams
        seam = self.seams_shirt(p, N)
        stitch = 0.5 + 0.5 * np.sign(np.sin(2 * np.pi * (p[:, 1] + p[:, 0] * 0.3) / 0.004))
        h += 3e-4 * np.exp(-(seam / 0.0015) ** 2) - 1.5e-4 * np.exp(-(seam / 0.0005) ** 2)
        col = _mix(col, col * 0.82, np.exp(-(seam / 0.0009) ** 2) * stitch * 0.7)
        rough = 0.86 + 0.06 * self.n["tone"].fbm(p + 2, 30.0, 2) - 0.12 * stain
        return np.clip(col, 0, 1), h, np.clip(rough, 0.5, 1.0)

    def seams_shirt(self, p, N):
        d = np.full(len(p), 1.0)
        torso = (np.abs(p[:, 0]) < 0.2) & (p[:, 1] < 1.42)
        side_x = 0.0
        a = np.arctan2(p[:, 0], p[:, 2] - 0.0)
        r = np.hypot(p[:, 0], p[:, 2])
        for s in (1, -1):
            d = np.where(torso | (p[:, 1] < 1.05), np.minimum(d, np.abs(a - s * np.pi / 2) * r), d)
        for s, sd in (("l", 1), ("r", -1)):
            sh = self.J[f"upperarm_{s}"]
            # shoulder seam: along the top of the shoulder from the neck to the arm (plane x ~ const)
            top = (p[:, 1] > sh[1] - 0.02) & (np.sign(p[:, 0]) == sd)
            d = np.where(top, np.minimum(d, np.abs(p[:, 2] - (sh[2] - 0.005))), d)
            # sleeve seam: underside of the arm
            a0, b0 = self.J[f"upperarm_{s}"], self.J[f"hand_{s}"]
            u = (b0 - a0) / np.linalg.norm(b0 - a0)
            rel = p - a0
            perp = rel - (rel @ u)[:, None] * u
            under = np.array([0, -1.0, 0]) - u * (-u[1])
            under /= np.linalg.norm(under)
            on_arm = (np.sign(p[:, 0]) == sd) & (np.abs(p[:, 0]) > 0.21) & (p[:, 1] < 1.43)
            ang = np.arccos(np.clip((perp @ under) / np.maximum(np.linalg.norm(perp, axis=1), 1e-9), -1, 1))
            d = np.where(on_arm, np.minimum(d, ang * np.linalg.norm(perp, axis=1)), d)
        return d

    # ------------------------------------------------------------------ wool twill
    def wool(self, p, N, T):
        warp, weft = frame(N, T)
        w = (p * warp).sum(1)
        f = (p * weft).sum(1)
        pitch = 0.0024
        h = 2.2e-5 * np.sin(2 * np.pi * (w + f) / pitch)  # twill diagonal
        fz = self.n["fuzz"]
        h += 2.5e-5 * fz.fbm(p, 400.0, 2) + 4e-5 * fz.fbm(p, 60.0, 2)
        heather = 1 + 0.06 * fz.gradient(p, 900.0) + 0.04 * self.n["tone"].fbm(p, 5.0, 3)
        col = self.col["wool"][None] * heather[:, None]
        # knee wear (lighter, flattened nap) and dust low on the legs
        knee = np.zeros(len(p))
        for s in "lr":
            kc = self.J[f"calf_{s}"] + np.array([0, 0.01, 0.05])
            knee = np.maximum(knee, np.exp(-np.sum((p - kc) ** 2, 1) / 0.05 ** 2))
        col = _mix(col, col * 1.35 + 0.03, knee * 0.5 * (0.6 + 0.4 * fz.fbm(p + 7, 40.0, 2)))
        dust = smoothstep(0.55, 0.28, p[:, 1]) * (0.5 + 0.5 * self.n["dirt"].fbm(p + 5, 12.0, 3))
        col = _mix(col, np.array([0.46, 0.41, 0.35]), dust * 0.45)
        so = self.soot(p + 1, 0.35)
        col = _mix(col, np.array([0.14, 0.13, 0.12]), so * 0.5)
        # inseam and outseam
        seam = np.full(len(p), 1.0)
        for s, sd in (("l", 1), ("r", -1)):
            c = self.J[f"thigh_{s}"]
            a = np.arctan2(p[:, 0] - c[0], p[:, 2] - c[2])
            r = np.hypot(p[:, 0] - c[0], p[:, 2] - c[2])
            leg = (np.sign(p[:, 0]) == sd) & (p[:, 1] < 0.86)
            seam = np.where(leg, np.minimum(seam, np.minimum(np.abs(a - sd * np.pi / 2), np.abs(a + sd * np.pi / 2)) * r), seam)
        h += 2.5e-4 * np.exp(-(seam / 0.0016) ** 2) - 1.2e-4 * np.exp(-(seam / 0.0005) ** 2)
        rough = 0.92 - 0.12 * knee
        return np.clip(col, 0, 1), h, np.clip(rough, 0.5, 1.0)

    # ------------------------------------------------------------------ leather
    def leather(self, p, N, T, kind):
        g = self.n["grain"]
        f1, f2, cid = g.cellular(p, 700.0)
        grain = -(1 - smoothstep(0.0, 0.12, f2 - f1)) * 1.8e-5
        h = grain + 3e-5 * g.fbm(p, 150.0, 2)
        base = self.col[kind]
        tone = 1 + 0.06 * self.n["tone"].fbm(p, 7.0, 3) + 0.03 * g.fbm(p, 60.0, 2)
        col = base[None] * tone[:, None]
        cr = self.n["crease"]
        if kind == "apron":
            # horizontal creases from bending at the hips and knees, scuffs, scratches, burns, patina
            crease = cr.ridged(np.c_[p[:, 0] * 6, p[:, 1] * 40, p[:, 2] * 6], 1.0, 3)
            cm = smoothstep(0.78, 0.95, crease) * smoothstep(1.1, 0.95, p[:, 1])
            h -= cm * 1.6e-4
            col = _mix(col, col * 0.75, cm * 0.6)
            scuff = smoothstep(0.55, 0.85, self.n["scuff"].fbm(p, 9.0, 4))
            scratches = smoothstep(0.93, 0.99, self.n["scuff"].ridged(np.c_[p[:, 0] * 30, p[:, 1] * 4, p[:, 2]], 1.0, 2))
            col = _mix(col, col * 1.3 + 0.03, np.clip(scuff * 0.35 + scratches * 0.4, 0, 1))
            hole, halo = self.sparks(p, density=0.018, size=0.0018)
            mid = smoothstep(0.55, 0.75, p[:, 1]) * smoothstep(1.25, 1.05, p[:, 1])
            col = _mix(col, np.array([0.10, 0.06, 0.04]), (halo * 0.6 + hole * 0.95) * (0.4 + 0.6 * mid))
            h -= hole * 1.2e-4
            burn = smoothstep(0.62, 0.8, self.n["burn"].fbm(p + 4, 10.0, 4)) * mid
            col = _mix(col, np.array([0.12, 0.08, 0.05]), burn * 0.7)
            # darker oily patina where the hands wipe (hip sides) and along the edges
            wipe = np.exp(-((np.abs(p[:, 0]) - 0.17) / 0.05) ** 2) * np.exp(-((p[:, 1] - 0.92) / 0.12) ** 2)
            col = _mix(col, col * 0.6, wipe * 0.6)
            if self.apron_outline is not None:
                e = self.apron_outline(p)
                edge = smoothstep(0.012, 0.0, e)
                col = _mix(col, col * 0.62, edge * 0.8)
                stitch = np.exp(-((e - 0.008) / 0.0008) ** 2) * (np.sin(2 * np.pi * (p[:, 0] + p[:, 1]) / 0.005) > 0)
                h -= stitch * 1.2e-4
                col = _mix(col, col * 0.55, stitch * 0.8)
            rough = 0.55 - 0.15 * wipe + 0.15 * scuff
        elif kind == "boots":
            crease = cr.ridged(np.c_[p[:, 0] * 8, p[:, 1] * 90, p[:, 2] * 8], 1.0, 2)
            ank = np.zeros(len(p))
            for s in "lr":
                ank = np.maximum(ank, np.exp(-np.sum((p - self.J[f"foot_{s}"]) ** 2, 1) / 0.06 ** 2))
            cm = smoothstep(0.8, 0.95, crease) * (0.3 + 0.7 * ank)
            h -= cm * 2e-4
            col = _mix(col, col * 0.7, cm * 0.5)
            dust = smoothstep(0.12, 0.0, p[:, 1]) * 0.6 + 0.4 * smoothstep(0.4, 0.75, self.n["dirt"].fbm(p, 15.0, 3)) * smoothstep(0.2, 0.05, p[:, 1])
            col = _mix(col, np.array([0.45, 0.40, 0.33]), dust * 0.55)
            toe = np.zeros(len(p))
            for s in "lr":
                toe = np.maximum(toe, np.exp(-np.sum((p - self.J[f"ball_{s}"] - [0, 0, 0.05]) ** 2, 1) / 0.04 ** 2))
            col = _mix(col, col * 1.5 + 0.03, toe * 0.4 * smoothstep(0.4, 0.8, self.n["scuff"].fbm(p, 30.0, 3)))
            sole = smoothstep(0.012, 0.004, p[:, 1])
            col = _mix(col, np.array([0.09, 0.07, 0.05]), sole)
            h += 2e-4 * np.exp(-((p[:, 1] - 0.013) / 0.0015) ** 2)  # welt
            rough = 0.6 + 0.2 * dust
        else:  # belt, straps, tongue, bands
            worn = smoothstep(0.5, 0.8, self.n["scuff"].fbm(p, 25.0, 3))
            col = _mix(col, col * 1.4 + 0.03, worn * 0.4)
            rough = 0.5 + 0.15 * worn
        return np.clip(col, 0, 1), h, np.clip(rough, 0.3, 1.0)

    def evaluate(self, material, p, N, T):
        if material in ("linen", "linen_skirt", "linen_cuff"):
            return self.linen(p, N, T, {"linen": "shirt", "linen_skirt": "skirt", "linen_cuff": "cuff"}[material])
        if material == "wool":
            return self.wool(p, N, T)
        kind = {"apron_leather": "apron", "boot_leather": "boots", "belt_leather": "belt", "strap_leather": "belt",
                "boot_band": "band"}[material]
        return self.leather(p, N, T, kind)


def _chunk(args):
    mats_args, material, P, N, T = args
    cm = ClothMaterials(*mats_args)
    col, h, r = cm.evaluate(material, P.astype(np.float64), N.astype(np.float64), T.astype(np.float64))
    return col.astype(np.float32), h.astype(np.float32), r.astype(np.float32)


def bake_cloth(bake, mats_args, material, chunk=250_000, workers=14, progress=None):
    """Maps of one cloth material over a part's texels; the chunking fixes the result, not the worker count."""
    from concurrent.futures import ProcessPoolExecutor

    from agi_forge.character_lab.appearance.bake import normals_from_height_image

    K = len(bake.pos)
    jobs = [(mats_args, material, bake.pos[s:s + chunk], bake.nrm[s:s + chunk], bake.tan[s:s + chunk])
            for s in range(0, K, chunk)]
    parts = []
    with ProcessPoolExecutor(max_workers=max(1, min(workers, len(jobs)))) as ex:
        for p in ex.map(_chunk, jobs):
            parts.append(p)
            if progress:
                progress(len(parts), len(jobs))
    col = np.concatenate([p[0] for p in parts])
    h = np.concatenate([p[1] for p in parts])
    r = np.concatenate([p[2] for p in parts])
    n = normals_from_height_image(bake, bake.image(h, dilate=2))
    cav = np.clip(-(h - np.median(h)) / 2e-4, 0, 1)
    eng = np.clip(col * (1 - 0.3 * cav)[:, None], 0, 1)
    return {"albedo_srgb": col, "normal": n, "roughness": r, "engine_albedo_srgb": eng}
