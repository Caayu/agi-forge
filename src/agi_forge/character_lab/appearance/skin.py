"""Skin of NPC-01 (Ulfar, 47, blacksmith): albedo, height/normal, roughness and an engine albedo, baked in UV space.

All fields are evaluated at the texel's rest-pose 3D point (see bake.py), from:
- region fields of the face (face.py) and of the limbs (rig joints): sun and forge exposure, redness, lips, scalp
  and beard follicles;
- seeded noise (noise.py) for blotches, pores, micro relief, freckles, moles and veins;
- authored lines placed on the measured landmarks: forehead lines, glabellar lines, crow's feet, lower-lid lines,
  nasolabial folds, neck lines, finger creases, one old eyebrow scar and forge burn scars on the forearms.

Colours are authored in sRGB and converted to linear for the PBR albedo. The engine albedo (AGI Engine today: base
colour only) multiplies a cavity term derived from the same height field and from the mesh's own concavity, so the
detail the renderer cannot shade still reads; it is a separate map, never used by the PBR material.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from agi_forge.character_lab.appearance import face as F
from agi_forge.character_lab.appearance.bake import Bake, srgb_to_linear, vertex_normals
from agi_forge.character_lab.appearance.noise import Noise

smoothstep = F.smoothstep


@dataclass
class Limbs:
    """Joint heads (glTF frame, metres) of the rig used to place limb features."""
    joints: dict  # name -> (3,) head position

    def seg(self, a: str, b: str):
        return np.asarray(self.joints[a], float), np.asarray(self.joints[b], float)


def _seg_coords(p, a, b):
    """(t along a->b in [0,1] unclamped, distance to the segment axis, unit axis)."""
    d = b - a
    L = np.linalg.norm(d)
    u = d / L
    t = ((p - a) @ u) / L
    q = a + np.clip(t, 0, 1)[:, None] * d
    return t, np.linalg.norm(p - q, axis=1), u


def _groove(d, width, depth):
    """Wrinkle cross-section: a narrow valley with a soft shoulder (metres)."""
    x = d / width
    return -depth * np.exp(-x * x) + 0.18 * depth * np.exp(-((np.abs(x) - 1.6) ** 2) / 0.5)


def mesh_cavity(pos: np.ndarray, faces: np.ndarray, iterations=(6, 24)) -> np.ndarray:
    """Per-vertex concavity in [0, 1] (1 = deep crease/socket): signed offset of the vertex from Laplacian-smoothed
    copies of the mesh along its normal, at two scales."""
    p = pos.astype(np.float64)
    n = vertex_normals(p, faces)
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    e = np.unique(np.sort(e, axis=1), axis=0)
    deg = np.bincount(e.ravel(), minlength=len(p)).astype(np.float64)
    out = np.zeros(len(p))
    q = p.copy()
    done = 0
    for it, scale in zip(iterations, (0.0015, 0.004)):
        for _ in range(it - done):
            acc = np.zeros_like(q)
            np.add.at(acc, e[:, 0], q[e[:, 1]])
            np.add.at(acc, e[:, 1], q[e[:, 0]])
            q = 0.5 * q + 0.5 * acc / np.maximum(deg, 1)[:, None]
        done = it
        off = ((p - q) * n).sum(1)  # negative = below the smoothed surface = concave
        out += smoothstep(0.0, scale, -off)
    return np.clip(out / len(iterations), 0, 1)


class UlfarSkin:
    """Authored skin model; `seed` is the character's root seed (streams 'appearance.skin.*')."""

    # sRGB authoring palette (0..1)
    PALE = np.array([0.890, 0.735, 0.650])  # covered skin (torso, upper arms, legs)
    WEATHERED = np.array([0.835, 0.625, 0.515])  # face, neck, forearms, hands (sun and forge heat)
    RED = np.array([0.80, 0.47, 0.44])  # hemoglobin flush
    TAN_SPOT = np.array([0.66, 0.47, 0.36])  # lentigines and freckles
    MOLE = np.array([0.42, 0.29, 0.23])
    VEIN = np.array([0.55, 0.58, 0.66])
    LIP = np.array([0.66, 0.38, 0.36])
    HAIR_ROOT = np.array([0.32, 0.27, 0.22])  # follicles and stubble shadow (ash brown, greying)
    SCAR = np.array([0.90, 0.72, 0.68])

    def __init__(self, seed: int, face: F.Face, limbs: Limbs, pos: np.ndarray, faces: np.ndarray):
        self.seed = seed
        self.face = face
        self.limbs = limbs
        self.n = {k: Noise(seed, f"appearance.skin.{k}") for k in
                  ("blotch", "red", "pores", "pores2", "micro", "spots", "moles", "veins", "wrinkle", "scar", "lines",
                   "follicle", "rough")}
        self.vertex_cavity = mesh_cavity(pos, faces)
        # moles: authored count, seeded placement on exposed and covered skin (points on the mesh)
        from agi_forge import seeds as _seeds

        g = _seeds.stream_rng(seed, "appearance.skin.mole_sites")
        vid = g.choice(len(pos), size=24, replace=False)
        self.moles = np.asarray(pos, float)[vid]
        self.mole_r = g.uniform(0.0008, 0.0019, size=24)
        # one deliberate mole on the left cheek, below the zygoma (individuality)
        target = face.origin + np.array([0.036, -0.047, 0.03])
        self.moles[0] = np.asarray(pos, float)[np.linalg.norm(np.asarray(pos, float) - target, axis=1).argmin()]
        self.mole_r[0] = 0.0013

    # ----------------------------------------------------------------- regions
    def exposure(self, p):
        """0 covered .. 1 exposed to sun and forge heat."""
        f = self.face
        head = F.head_weight(f, p)
        neck = smoothstep(f.menton[1] - 0.14, f.menton[1] - 0.07, p[:, 1]) * (1 - head)
        neck_front = neck * smoothstep(-0.02, 0.04, p[:, 2] - (f.origin[2] - 0.14))
        e = np.maximum(head, 0.75 * neck_front + 0.45 * neck)
        for s in "lr":
            a, b = self.limbs.seg(f"lowerarm_{s}", f"hand_{s}")
            hand_end = b + (b - a) * 0.9  # through the hand to the fingertips
            t, rd, _ = _seg_coords(p, a, hand_end)
            # sleeves rolled to a hand's width below the elbow: forearm skin from there to the fingertips
            arm = smoothstep(0.16, 0.24, t) * (t < 1.05) * (1 - smoothstep(0.07, 0.09, rd))                 * (np.sign(p[:, 0]) == (1 if s == "l" else -1))
            e = np.maximum(e, 0.9 * arm)
        return np.clip(e, 0, 1)

    def redness(self, p):
        f = self.face
        L = f.local(p)
        ax = np.abs(L[:, 0])
        cheeks = np.exp(-(((ax - 0.042) / 0.017) ** 2 + ((L[:, 1] + 0.032) / 0.02) ** 2)) * (L[:, 2] > -0.05)
        nose = np.exp(-np.sum(((p - f.nose_tip) / [0.016, 0.02, 0.03]) ** 2, axis=1))
        ears = F.ear_mask(f, p, r=0.04)
        chin = 0.4 * np.exp(-np.sum(((p - f.chin) / [0.02, 0.015, 0.03]) ** 2, axis=1))
        r = 0.75 * cheeks + 0.7 * nose + 0.55 * ears + chin
        for s in "lr":  # knuckles, elbows, knees, fingertips
            for j in ("index_01", "middle_01", "ring_01", "pinky_01", "index_02", "middle_02", "ring_02", "pinky_02"):
                c = np.asarray(self.limbs.joints[f"{j}_{s}"])
                r += 0.35 * np.exp(-np.sum((p - c) ** 2, axis=1) / 0.009 ** 2)
            for j, w, rr in (("lowerarm", 0.25, 0.035), ("calf", 0.25, 0.04)):
                c = np.asarray(self.limbs.joints[f"{j}_{s}"])
                r += w * np.exp(-np.sum((p - c) ** 2, axis=1) / rr ** 2)
        return np.clip(r, 0, 1.2)

    # ----------------------------------------------------------------- height (metres along the normal)
    def height(self, p: np.ndarray, detail_scale: np.ndarray | None = None) -> np.ndarray:
        p = np.asarray(p, dtype=np.float64)
        f = self.face
        L = f.local(p)
        x, y, z = L[:, 0], L[:, 1], L[:, 2]
        ax = np.abs(x)
        ds = np.ones(len(p)) if detail_scale is None else detail_scale
        h = np.zeros(len(p))
        head = F.head_weight(f, p)
        lipm = F.lips(f, p, soft=0.0012)
        front = smoothstep(-0.03, 0.0, z)

        # pores: larger on the nose and cheeks, finer elsewhere, absent on lips and lids
        f1, _, cid = self.n["pores"].cellular(p, 1050.0)
        nose_cheek = np.clip(np.exp(-np.sum(((p - f.nose_tip) / [0.022, 0.03, 0.04]) ** 2, axis=1))
                             + 0.8 * np.exp(-(((ax - 0.04) / 0.02) ** 2 + ((y + 0.035) / 0.02) ** 2)), 0, 1)
        lids = np.exp(-np.minimum(np.sum(((p - f.eye_l) / [0.018, 0.012, 0.04]) ** 2, axis=1),
                                  np.sum(((p - f.eye_r) / [0.018, 0.012, 0.04]) ** 2, axis=1)))
        pore_r = 0.16 + 0.10 * nose_cheek
        pore = (1 - smoothstep(0.0, pore_r, f1)) * (0.55 + 0.45 * cid)
        depth = (22e-6 + 30e-6 * nose_cheek) * head + 9e-6 * (1 - head)
        h -= pore * depth * (1 - lipm) * (1 - 0.8 * lids) * ds
        f1b, _, _ = self.n["pores2"].cellular(p, 1900.0)
        h -= (1 - smoothstep(0.0, 0.2, f1b)) * 6e-6 * (1 - lipm) * ds

        # micro relief: polygonal skin lines (cell borders), stronger on hands, neck and with age
        a1, a2, _ = self.n["micro"].cellular(p, 420.0)
        hands = 0.0
        for s in "lr":
            hands = np.maximum(hands, np.exp(-np.sum((p - np.asarray(self.limbs.joints[f"hand_{s}"])) ** 2, 1)
                                             / 0.07 ** 2))
        h -= (1 - smoothstep(0.0, 0.07, a2 - a1)) * (6e-6 + 10e-6 * hands) * (1 - 0.7 * lids) * ds
        # soft unevenness
        h += self.n["micro"].fbm(p, 90.0, octaves=3) * 25e-6

        if np.any(head > 0):
            h += self._face_lines(p, L, x, y, z, ax, front, lipm) * head
        h += self._limb_lines(p, ds)
        h += self._scars(p) * 1.0
        return h

    def _face_lines(self, p, L, x, y, z, ax, front, lipm):
        f = self.face
        nl = self.n["lines"]
        h = np.zeros(len(p))
        warp = nl.fbm(p, 35.0, octaves=2) * 0.0022
        # forehead: four broken horizontal lines following the brow
        fh = smoothstep(-0.005, 0.02, z + 0.0)
        for i, (y0, dep) in enumerate(((0.031, 1.3e-4), (0.040, 1.7e-4), (0.049, 1.5e-4), (0.057, 0.9e-4))):
            yl = y0 + 0.010 * (x / 0.05) ** 2 * (1 if i % 2 else 0.8) + warp
            broken = smoothstep(0.0, 0.35, nl.gradient(p * [1, 0.3, 0] + [i * 0.37, 0, 0], 70.0))
            span = 1 - smoothstep(0.038 + 0.004 * i, 0.055, ax)
            h += _groove(y - yl, 0.0007, dep) * broken * span * fh
        # glabella: two short vertical lines, slightly asymmetric
        for sx, dep in ((0.0055, 3.0e-4), (-0.0062, 2.4e-4)):
            xl = sx + 0.0009 * (y - 0.012) / 0.02 + warp * 0.3
            span = smoothstep(0.006, 0.012, y) * (1 - smoothstep(0.026, 0.034, y))
            h += _groove(x - xl, 0.0006, dep) * span * fh
        # crow's feet: rays from the outer canthus
        for side in (1, -1):
            c = np.array([side * 0.046, -0.003])
            d2 = np.stack([(x - c[0]) * side, y - c[1]], 1)
            r = np.linalg.norm(d2, axis=1)
            ang = np.arctan2(d2[:, 1], d2[:, 0])
            lat = smoothstep(-0.02, 0.005, d2[:, 0])
            rad = smoothstep(0.004, 0.009, r) * (1 - smoothstep(0.018, 0.028, r))
            for k, a0 in enumerate((-0.75, -0.38, -0.05, 0.28, 0.55)):
                a = a0 + 0.08 * np.sin(r * 300 + k) + warp * 20
                dd = (ang - a) * r
                dep = (1.1e-4 if k in (1, 2, 3) else 0.6e-4) * (1.15 if side > 0 else 1.0)
                brk = smoothstep(-0.1, 0.3, nl.gradient(p + [k * 0.21, side * 0.5, 0], 160.0))
                h += _groove(dd, 0.00045, dep) * rad * lat * (z > -0.06) * brk
            # lower lid: two arcs under the eye
            e = f.eye_l if side > 0 else f.eye_r
            de = p - e
            rr = np.hypot(de[:, 0], de[:, 1])
            below = smoothstep(0.0, -0.006, de[:, 1]) * (np.abs(de[:, 0]) < 0.022) * (de[:, 2] > 0)
            for r0, dep in ((f.eye_radius + 0.0042, 0.45e-4), (f.eye_radius + 0.0085, 0.8e-4)):
                brk = smoothstep(-0.2, 0.3, nl.gradient(p + [r0, 0, side], 140.0))
                h += _groove(rr - r0 - warp * 0.4, 0.0008, dep) * below * brk
        # nasolabial folds: from the alar crease down past the mouth corner
        m = f.local(f.mouth[None])[0]
        for side in (1, -1):
            y0, y1 = -0.040, m[1] - 0.010
            t = np.clip((y - y0) / (y1 - y0), 0, 1)
            xl = side * (0.020 + 0.016 * t + 0.004 * t * t) + warp * 0.5
            span = smoothstep(y0 + 0.004, y0 - 0.004, y) * smoothstep(y1 - 0.006, y1 + 0.004, y)
            h += _groove((x - xl) * side, 0.0013, 4.5e-4) * span * front
            h += 1.2e-4 * np.exp(-(((x - xl) * side + 0.003) / 0.003) ** 2) * span * front  # cheek mass
        # neck lines (horizontal rings in front)
        men = f.local(f.menton[None])[0]
        for k, (dy, dep) in enumerate(((-0.028, 2.2e-4), (-0.048, 1.6e-4))):
            yl = men[1] + dy + 0.006 * (x / 0.05) ** 2 + warp
            h += _groove(y - yl, 0.0009, dep) * smoothstep(-0.09, -0.04, z) * (1 - smoothstep(0.045, 0.065, ax))
        # lips: fine vertical lines
        lines = np.abs(np.sin((x + warp * 0.2) * 2 * np.pi / 0.0012))
        h -= (1 - smoothstep(0.0, 0.35, lines)) * 2.5e-5 * lipm
        return h

    def _limb_lines(self, p, ds):
        h = np.zeros(len(p))
        J = self.limbs.joints
        for s in "lr":
            # finger creases: rings at the knuckles and interphalangeal joints
            for fng in ("index", "middle", "ring", "pinky", "thumb"):
                for k in ("01", "02", "03"):
                    name = f"{fng}_{k}_{s}"
                    if name not in J:
                        continue
                    a = np.asarray(J[name], float)
                    nxt = f"{fng}_{int(k) + 1:02d}_{s}"
                    b = np.asarray(J[nxt], float) if nxt in J else a + (a - np.asarray(J[f"{fng}_{int(k) - 1:02d}_{s}"]))
                    u = (b - a) / np.linalg.norm(b - a)
                    t = (p - a) @ u
                    rd = np.linalg.norm((p - a) - t[:, None] * u, axis=1)
                    near = 1 - smoothstep(0.012, 0.016, rd)
                    for off in (-0.0012, 0.0012):
                        h += _groove(t - off, 0.0004, 1.1e-4) * near * (1 - smoothstep(0.004, 0.006, np.abs(t)))
            # veins on the back of the hand and the forearm
            a, b = np.asarray(J[f"lowerarm_{s}"], float), np.asarray(J[f"hand_{s}"], float)
            t, rd, u = _seg_coords(p, a, b + (b - a) * 0.25)
            ref = np.cross(u, [0, 1, 0])
            ref /= np.linalg.norm(ref)
            ref2 = np.cross(u, ref)
            q = p - a
            th = np.arctan2(q @ ref2, q @ ref)
            vn = self.n["veins"]
            veins = np.zeros(len(p))
            for k, th0 in enumerate((0.3, 1.1, 2.0, -0.6, -1.5)):
                tl = th0 + 0.35 * vn.gradient(np.c_[t * 3, np.full(len(t), k), np.zeros(len(t))], 1.0)
                d = np.angle(np.exp(1j * (th - tl))) * rd
                veins = np.maximum(veins, np.exp(-(d / 0.0012) ** 2))
            along = smoothstep(0.15, 0.4, t) * (1 - smoothstep(1.1, 1.22, t)) * (rd < 0.06)
            h += veins * along * 4.0e-4
        return h

    def _scars(self, p):
        f = self.face
        h = np.zeros(len(p))
        # old scar across the left eyebrow (diagonal, 2 cm), slightly raised with a sunken centre line
        c = f.eye_l + np.array([0.004, 0.019, 0.012])
        u = np.array([0.45, -0.89, 0.0])
        u /= np.linalg.norm(u)
        d = p - c
        t = d @ u
        lat = np.linalg.norm(d - t[:, None] * u - (d @ [0, 0, 1])[:, None] * [0, 0, 1], axis=1)
        span = 1 - smoothstep(0.008, 0.012, np.abs(t))
        h += (6e-5 * np.exp(-(lat / 0.0012) ** 2) - 5e-5 * np.exp(-(lat / 0.0004) ** 2)) * span * (d[:, 2] > -0.02)
        self._brow_scar = (c, u)
        # forge burns: irregular smooth patches on both forearms (raised edge)
        for s, (tt, th0, rr) in (("l", (0.55, 0.4, 0.011)), ("r", (0.35, 2.2, 0.008)), ("r", (0.72, 1.0, 0.006))):
            a, b = np.asarray(self.limbs.joints[f"lowerarm_{s}"], float), np.asarray(self.limbs.joints[f"hand_{s}"], float)
            u2 = (b - a) / np.linalg.norm(b - a)
            ref = np.cross(u2, [0, 1, 0])
            ref /= np.linalg.norm(ref)
            ref2 = np.cross(u2, ref)
            centre_dir = np.cos(th0) * ref + np.sin(th0) * ref2
            centre = a + tt * (b - a) + centre_dir * 0.035
            dist = np.linalg.norm(p - centre, axis=1) * (1 + 0.35 * self.n["scar"].gradient(p, 180.0))
            ring = np.exp(-((dist - rr) / 0.0015) ** 2)
            h += 4e-5 * ring - 2e-5 * (1 - smoothstep(rr * 0.6, rr, dist))
        return h

    def scar_mask(self, p):
        f = self.face
        c, u = (self.face.eye_l + np.array([0.004, 0.019, 0.012]), np.array([0.45, -0.89, 0.0]) / np.linalg.norm([0.45, -0.89]))
        d = p - c
        t = d @ u
        lat = np.linalg.norm(d - t[:, None] * u - (d @ [0, 0, 1])[:, None] * [0, 0, 1], axis=1)
        m = np.exp(-(lat / 0.0015) ** 2) * (1 - smoothstep(0.008, 0.012, np.abs(t))) * (d[:, 2] > -0.02)
        for s, (tt, th0, rr) in (("l", (0.55, 0.4, 0.011)), ("r", (0.35, 2.2, 0.008)), ("r", (0.72, 1.0, 0.006))):
            a, b = np.asarray(self.limbs.joints[f"lowerarm_{s}"], float), np.asarray(self.limbs.joints[f"hand_{s}"], float)
            u2 = (b - a) / np.linalg.norm(b - a)
            ref = np.cross(u2, [0, 1, 0])
            ref /= np.linalg.norm(ref)
            ref2 = np.cross(u2, ref)
            centre = a + tt * (b - a) + (np.cos(th0) * ref + np.sin(th0) * ref2) * 0.035
            dist = np.linalg.norm(p - centre, axis=1) * (1 + 0.35 * self.n["scar"].gradient(p, 180.0))
            m = np.maximum(m, 1 - smoothstep(rr * 0.8, rr * 1.15, dist))
        return np.clip(m, 0, 1)

    # ----------------------------------------------------------------- colour
    def albedo_srgb(self, p, cavity):
        f = self.face
        e = self.exposure(p)
        base = self.PALE[None] * (1 - e[:, None]) + self.WEATHERED[None] * e[:, None]
        blot = self.n["blotch"].fbm(p, 14.0, octaves=4)
        blot2 = self.n["blotch"].fbm(p + 3.1, 60.0, octaves=3)
        blot3 = self.n["blotch"].fbm(p + 5.3, 220.0, octaves=2)
        mel = 1 + 0.05 * blot + 0.03 * blot2 + 0.018 * blot3  # melanin-ish brightness modulation
        col = base * mel[:, None]
        red = self.redness(p) * (0.55 + 0.45 * (0.5 + 0.5 * self.n["red"].fbm(p, 25.0, octaves=4)))
        red = np.clip(red + 0.12 * np.clip(self.n["red"].fbm(p + 7, 9.0, 3), 0, 1), 0, 1.2)
        col = col * (1 - 0.42 * red[:, None]) + self.RED[None] * (0.42 * red[:, None])
        # fine capillaries on the cheeks and nose wings (weathered skin)
        cap = self.n["red"].ridged(p, 260.0, octaves=2)
        capm = (smoothstep(0.86, 0.95, cap) * np.clip(self.redness(p) - 0.25, 0, 1))[:, None]
        col = col * (1 - 0.25 * capm) + np.array([0.74, 0.35, 0.36]) * 0.25 * capm
        # lentigines / freckles on exposed skin, sparse on the rest
        # clustered (a low-frequency density field), few, soft-edged and of varied size and strength
        f1, _, cid = self.n["spots"].cellular(p, 150.0)
        cluster = np.clip(0.5 + 0.9 * self.n["spots"].fbm(p + 11.0, 8.0, 2), 0, 1)
        dens = (0.015 + 0.10 * e) * cluster
        rel = cid / np.maximum(dens, 1e-6)
        spot = (cid < dens) * (1 - smoothstep(0.10 + 0.12 * rel, 0.30 + 0.25 * rel, f1))
        sp = (spot * (0.12 + 0.22 * e) * (0.5 + 0.5 * rel))[:, None]
        col = col * (1 - sp) + self.TAN_SPOT[None] * sp
        # moles
        for c, r in zip(self.moles, self.mole_r):
            d = np.linalg.norm(p - c, axis=1)
            m = (1 - smoothstep(r * 0.7, r, d))[:, None] * 0.85
            col = col * (1 - m) + self.MOLE[None] * m
        # under-eye darkness and eyelid tone
        for eye in (f.eye_l, f.eye_r):
            de = p - eye
            und = np.exp(-((de[:, 0] / 0.018) ** 2 + ((de[:, 1] + f.eye_radius * 0.75) / 0.007) ** 2)) * (de[:, 2] > 0)
            col *= (1 - 0.10 * und[:, None] * np.array([1.0, 1.15, 0.95]))
            lid = np.exp(-((de[:, 0] / 0.016) ** 2 + ((de[:, 1] - f.eye_radius * 0.55) / 0.006) ** 2)) * (de[:, 2] > 0)
            col = col * (1 - 0.12 * lid[:, None]) + np.array([0.78, 0.55, 0.52]) * 0.12 * lid[:, None]
        # lips (desaturated, darker toward the slit, lighter vermilion border)
        lm = F.lips(f, p, soft=0.0011)
        L = f.local(p)
        m = f.local(f.mouth[None])[0]
        slit = np.exp(-((L[:, 1] - m[1]) / 0.0018) ** 2)
        lipc = self.LIP[None] * (1 - 0.18 * slit[:, None]) * (1 + 0.04 * self.n["red"].fbm(p, 300, 2))[:, None]
        border = F.lips(f, p, soft=0.0011) * (1 - F.lips(f, p * 1.0 + 0, soft=0.0011))
        col = col * (1 - lm[:, None]) + lipc * lm[:, None]
        del border
        # veins (only where the height has them): bluish tint
        vh = np.clip(self._limb_lines(p, None) / 4e-4, 0, 1)
        col = col * (1 - 0.18 * vh[:, None]) + self.VEIN[None] * 0.18 * vh[:, None]
        # beard stubble and scalp follicles: grey-brown shadow and dots under the hair cards
        fol1, _, fcid = self.n["follicle"].cellular(p, 1400.0)
        dots = (1 - smoothstep(0.1, 0.3, fol1)) * (fcid > 0.15)
        br = F.beard(f, p)
        sc = F.scalp(f, p)
        hair = np.maximum(br, sc)[:, None]
        col = col * (1 - 0.28 * hair) + self.HAIR_ROOT[None] * 0.28 * hair
        col = col * (1 - 0.5 * (dots * hair[:, 0])[:, None]) + self.HAIR_ROOT[None] * 0.5 * (dots * hair[:, 0])[:, None]
        # scars: paler, pinkish
        sm = self.scar_mask(p)[:, None]
        col = col * (1 - 0.45 * sm) + self.SCAR[None] * 0.45 * sm
        # nails: fingertip dorsal plates lighter and pinker
        J = self.limbs.joints
        for s in "lr":
            for fng in ("index", "middle", "ring", "pinky", "thumb"):
                a = np.asarray(J[f"{fng}_03_{s}"], float)
                prev = np.asarray(J[f"{fng}_02_{s}"], float)
                tip = a + (a - prev) * 0.95
                d = np.linalg.norm(p - (a + tip) / 2 - (tip - a) * 0.15, axis=1)
                nm = (1 - smoothstep(0.006, 0.0085, d))[:, None] * 0.55
                col = col * (1 - nm) + np.array([0.86, 0.70, 0.66]) * nm
        # concavity darkens a little even in the PBR albedo (blood and shadowed skin in creases)
        col *= (1 - 0.10 * cavity[:, None])
        return np.clip(col, 0, 1)

    def roughness(self, p, pore_term):
        f = self.face
        L = f.local(p)
        tzone = np.exp(-((L[:, 0] / 0.02) ** 2 + ((L[:, 1] - 0.03) / 0.03) ** 2)) * (L[:, 2] > -0.01) \
            + np.exp(-np.sum(((p - f.nose_tip) / [0.015, 0.03, 0.03]) ** 2, axis=1))
        r = 0.52 - 0.10 * np.clip(tzone, 0, 1) + 0.04 * self.n["rough"].fbm(p, 40.0, 3)
        r = r * (1 - F.lips(f, p)) + 0.42 * F.lips(f, p)
        r = r * (1 - self.scar_mask(p)) + 0.34 * self.scar_mask(p)
        r += 0.08 * pore_term
        return np.clip(r, 0.25, 0.85)


def _skin_chunk(args):
    """Worker: height, cavity, albedo and roughness of a chunk of texels (process pool)."""
    skin_args, P, vcav, texel_mm = args
    skin = UlfarSkin(*skin_args)
    P = P.astype(np.float64)
    # band-limit: texels larger than ~0.3 mm cannot carry pores; fade the micro detail out instead of aliasing
    ds = 1 - smoothstep(0.28, 0.5, texel_mm.astype(np.float64))
    h = skin.height(P, ds)
    cav_h = np.clip(-h / 2.5e-4, 0, 1)
    cav = np.clip(0.65 * vcav + 0.6 * cav_h, 0, 1)
    return (h.astype(np.float32), cav.astype(np.float32), skin.albedo_srgb(P, cav).astype(np.float32),
            skin.roughness(P, np.clip(-h / 3e-5, 0, 1)).astype(np.float32))


def bake_skin(bake: Bake, skin_args: tuple, chunk: int = 200_000, workers: int = 14, progress=None) -> dict:
    """All maps for the covered texels: albedo (sRGB and linear, PBR), engine albedo (sRGB with cavity), tangent
    normals, roughness, height (metres) and the cavity term. `skin_args` = UlfarSkin(*skin_args) in each worker.
    The chunking (not the worker count) fixes the result; `progress(done, total)` reports finished chunks."""
    from concurrent.futures import ProcessPoolExecutor

    from agi_forge.character_lab.appearance.bake import normals_from_height_image

    K = len(bake.pos)
    vcav = bake.interp(UlfarSkin(*skin_args).vertex_cavity).astype(np.float32)
    jobs = [(skin_args, bake.pos[s:s + chunk], vcav[s:s + chunk], bake.texel_mm[s:s + chunk])
            for s in range(0, K, chunk)]
    parts = []
    with ProcessPoolExecutor(max_workers=max(1, min(workers, len(jobs)))) as ex:
        for p in ex.map(_skin_chunk, jobs):
            parts.append(p)
            if progress:
                progress(len(parts), len(jobs))
    out = {"height": np.concatenate([p[0] for p in parts]), "cavity": np.concatenate([p[1] for p in parts]),
           "albedo_srgb": np.concatenate([p[2] for p in parts]), "roughness": np.concatenate([p[3] for p in parts])}
    out["normal"] = normals_from_height_image(bake, bake.image(out["height"], dilate=2))
    out["albedo_linear"] = srgb_to_linear(out["albedo_srgb"]).astype(np.float32)
    shade = 1 - 0.38 * out["cavity"]
    out["engine_albedo_srgb"] = np.clip(out["albedo_srgb"] * shade[:, None], 0, 1).astype(np.float32)
    return out
