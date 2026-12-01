"""Facial landmarks measured on the rest mesh and smooth region fields of the head (scalp, beard, lips, ...).

Landmarks are geometric (midline profile extrema, eyeball helpers), not anthropological measurements: they place
the authored detail (hairline, beard line, wrinkles, lips) on this particular face. Region fields are functions of
3D points, shared by the skin bake and by the hair/beard grooming, so the scalp tint and the hair cards agree.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def smoothstep(a, b, x):
    t = np.clip((np.asarray(x, dtype=np.float64) - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


@dataclass
class Face:
    eye_l: np.ndarray  # eyeball centre (character's left, +X)
    eye_r: np.ndarray
    eye_radius: float
    origin: np.ndarray  # midpoint of the eyeball centres
    nose_tip: np.ndarray
    subnasale: np.ndarray
    mouth: np.ndarray  # centre of the lip slit
    mouth_half_width: float
    upper_lip: np.ndarray  # most anterior midline point of the upper lip
    lower_lip: np.ndarray
    chin: np.ndarray  # pogonion
    menton: np.ndarray
    glabella: np.ndarray
    vertex_top: np.ndarray  # top of the head
    ear_l: np.ndarray  # ear centre (keypoint)
    ear_r: np.ndarray
    head_centre: np.ndarray  # centre of the cranium (for azimuth/elevation of the scalp)

    def to_dict(self) -> dict:
        return {k: (np.round(v, 5).tolist() if isinstance(v, np.ndarray) else round(float(v), 5))
                for k, v in self.__dict__.items()}

    # ----------------------------------------------------------------- frames
    def local(self, p: np.ndarray) -> np.ndarray:
        """Head-local coordinates (metres): x left, y up, z front, origin between the eyeballs."""
        return np.asarray(p, dtype=np.float64) - self.origin

    def sph(self, p: np.ndarray):
        """Azimuth (0 = front, +left, radians), elevation (radians) and radius about the cranium centre."""
        d = np.asarray(p, dtype=np.float64) - self.head_centre
        az = np.arctan2(d[:, 0], d[:, 2])
        el = np.arctan2(d[:, 1], np.hypot(d[:, 0], d[:, 2]))
        return az, el, np.linalg.norm(d, axis=1)


def measure(pos: np.ndarray, eye_l_idx: np.ndarray, eye_r_idx: np.ndarray, keypoints: dict) -> Face:
    P = np.asarray(pos, dtype=np.float64)
    el, er = P[eye_l_idx].mean(0), P[eye_r_idx].mean(0)
    rad = float(np.mean([np.linalg.norm(P[eye_l_idx] - el, axis=1).mean(),
                         np.linalg.norm(P[eye_r_idx] - er, axis=1).mean()]))
    O = (el + er) / 2
    eyes = np.zeros(len(P), bool)
    eyes[eye_l_idx] = True
    eyes[eye_r_idx] = True
    # midline profile: most anterior skin point per 1 mm of height
    # (the mouth interior and the tongue lie far behind the lips: kept out of the facial profile)
    mid = (np.abs(P[:, 0] - O[0]) < 0.004) & ~eyes & (P[:, 1] > O[1] - 0.2) & (P[:, 1] < O[1] + 0.16)         & (P[:, 2] > O[2] - 0.045)
    q = P[mid]
    ys = np.arange(O[1] - 0.16, O[1] + 0.12, 0.001)
    prof = np.full(len(ys), np.nan)
    for i, y in enumerate(ys):
        s = q[np.abs(q[:, 1] - y) < 0.0015]
        if len(s):
            prof[i] = s[:, 2].max()

    def at(y):
        return np.array([O[0], y, np.interp(y, ys[~np.isnan(prof)], prof[~np.isnan(prof)])])

    def argext(lo, hi, fn):
        sel = (ys >= O[1] + lo) & (ys <= O[1] + hi) & ~np.isnan(prof)
        i = np.flatnonzero(sel)[fn(prof[sel])]
        return ys[i]

    y_tip = argext(-0.07, -0.015, np.argmax)
    y_sub = argext(-0.085, y_tip - O[1] - 0.008, np.argmin)
    y_ul = argext(y_sub - O[1] - 0.022, y_sub - O[1] - 0.004, np.argmax)
    y_slit = argext(y_ul - O[1] - 0.016, y_ul - O[1] - 0.002, np.argmin)
    y_ll = argext(y_slit - O[1] - 0.018, y_slit - O[1] - 0.002, np.argmax)
    y_lab = argext(y_ll - O[1] - 0.025, y_ll - O[1] - 0.004, np.argmin)  # mentolabial sulcus
    y_pog = argext(y_lab - O[1] - 0.03, y_lab - O[1] - 0.004, np.argmax)
    # menton: lowest point of the chin near the midline, in front of the neck
    y_men = argext(y_pog - O[1] - 0.05, y_pog - O[1] - 0.005, np.argmin)  # chin-neck angle on the profile
    men = at(y_men)
    y_gla = argext(0.005, 0.03, np.argmax)
    top = P[P[:, 1].argmax()]
    ipd = float(np.linalg.norm(el - er))
    return Face(eye_l=el, eye_r=er, eye_radius=rad, origin=O, nose_tip=at(y_tip), subnasale=at(y_sub),
                mouth=at(y_slit), mouth_half_width=0.41 * ipd, upper_lip=at(y_ul), lower_lip=at(y_ll),
                chin=at(y_pog), menton=men, glabella=at(y_gla), vertex_top=top,
                ear_l=np.asarray(keypoints["left_ear"], float), ear_r=np.asarray(keypoints["right_ear"], float),
                head_centre=np.array([O[0], O[1] + 0.035, O[2] - 0.085]))


# ---------------------------------------------------------------------------- region fields

def head_weight(face: Face, p: np.ndarray) -> np.ndarray:
    """1 on the head and face, fading out over the neck."""
    return smoothstep(face.menton[1] - 0.05, face.menton[1] + 0.01, np.asarray(p)[:, 1])


def ear_mask(face: Face, p: np.ndarray, r: float = 0.034) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    d = np.minimum(np.linalg.norm((p - face.ear_l) * [1.6, 1, 1], axis=1),
                   np.linalg.norm((p - face.ear_r) * [1.6, 1, 1], axis=1))
    return 1 - smoothstep(r * 0.7, r, d)


def scalp(face: Face, p: np.ndarray, soft: float = 0.006) -> np.ndarray:
    """Hair-bearing scalp, 0..1, with an M-shaped (receding at the temples) frontal hairline of a man of 47,
    hairline in front of the ears joining the sideburns, nape line at the back. `soft` (m) is the transition."""
    p = np.asarray(p, dtype=np.float64)
    L = face.local(p)
    az, el, _ = face.sph(p)
    a = np.abs(az)
    # hairline height in head-local y as a function of azimuth (front 0 .. back pi)
    front = 0.064 + 0.009 * np.exp(-((a - 0.55) / 0.16) ** 2)  # temple recession
    side = 0.026  # above the ear: the hairline passes over the ear top
    back = -0.095  # nape
    y_line = np.where(a < 1.0, front + (side - front) * smoothstep(0.62, 1.0, a),
                      side + (back - side) * smoothstep(1.75, 2.5, a))
    s = smoothstep(y_line - soft, y_line + soft, L[:, 1])
    s *= 1 - ear_mask(face, p)
    s *= smoothstep(-0.13, -0.1, L[:, 1])  # never below the nape
    return s


def beard(face: Face, p: np.ndarray, soft: float = 0.004) -> np.ndarray:
    """Full trimmed beard and moustache region, 0..1: cheeks below a natural cheek line, jaw, chin, upper lip,
    under the chin down to the neck crease; excludes the lips (red) and a soft gap under the lower lip edge."""
    p = np.asarray(p, dtype=np.float64)
    L = face.local(p)
    x, y, z = L[:, 0], L[:, 1], L[:, 2]
    ax = np.abs(x)
    m = face.local(face.mouth[None])[0]
    # cheek line: from the sideburn (ax ~ 0.07, y ~ -0.02) down to above the mouth corner (ax ~ 0.03, y ~ m+0.02)
    t = smoothstep(0.025, 0.075, ax)
    y_cheek = (m[1] + 0.024) + t * (-0.022 - (m[1] + 0.024)) - 0.008 * np.exp(-((ax - 0.05) / 0.012) ** 2)
    y_cheek = y_cheek + 0.05 * smoothstep(0.066, 0.078, ax)  # sideburns up to the scalp in front of the ear
    upper = 1 - smoothstep(y_cheek - soft, y_cheek + soft, y)
    # front-facing / lateral only (not the back of the neck)
    facing = smoothstep(-0.075, -0.045, z)
    # lower bound: neck line ~ 3.5 cm below the menton, following the jaw
    men = face.local(face.menton[None])[0]
    y_neck = men[1] - 0.03 + 0.03 * smoothstep(0.02, 0.07, ax)
    lower = smoothstep(y_neck - soft * 2, y_neck + soft * 2, y)
    b = upper * facing * lower
    # moustache: philtrum and upper lip down to the vermilion; a thin shaved gap under the nose is natural
    sub = face.local(face.subnasale[None])[0]
    moust = (1 - smoothstep(sub[1] - 0.004, sub[1] + 0.001, y)) * smoothstep(m[1] + 0.002, m[1] + 0.006, y) \
        * (1 - smoothstep(face.mouth_half_width + 0.004, face.mouth_half_width + 0.012, ax)) * smoothstep(0.0, 0.02, z)
    b = np.maximum(b, moust)
    b *= 1 - lips(face, p, soft=0.0015)
    b *= 1 - ear_mask(face, p)
    # nose and eyes are never bearded
    b *= smoothstep(sub[1] - 0.002, sub[1] - 0.008, y) + (ax > 0.03)
    return np.clip(b, 0, 1)


def lips(face: Face, p: np.ndarray, soft: float = 0.001) -> np.ndarray:
    """Vermilion of both lips, 0..1, with a cupid's bow on the upper lip."""
    p = np.asarray(p, dtype=np.float64)
    L = face.local(p)
    m = face.local(face.mouth[None])[0]
    w = face.mouth_half_width
    x = np.abs(L[:, 0]) / w
    y = L[:, 1] - m[1]
    inside = np.clip(1 - x * x, 0, 1)
    top = (0.0085 * inside ** 0.55) - 0.0016 * np.exp(-(L[:, 0] / 0.0035) ** 2) \
        + 0.0007 * np.exp(-((np.abs(L[:, 0]) - 0.0045) / 0.0025) ** 2)
    bot = -0.0105 * inside ** 0.7
    v = smoothstep(-soft, soft, top - y) * smoothstep(-soft, soft, y - bot) * (x < 1.05)
    return v * smoothstep(m[2] - 0.022, m[2] - 0.012, L[:, 2])
