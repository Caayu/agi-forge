"""Seeded 3D noise (gradient noise, fBm, ridged, cellular) on numpy arrays of points in metres.

Each `Noise` owns a permutation drawn from a named seed stream, so two fields never share values by accident and a
field is reproducible from (root seed, stream name) alone.
"""

from __future__ import annotations

import numpy as np

from agi_forge import seeds


def _fade(t):
    return t * t * t * (t * (t * 6 - 15) + 10)


class Noise:
    def __init__(self, root_seed: int, stream: str):
        rng = seeds.stream_rng(root_seed, stream)
        perm = rng.permutation(256)
        self.perm = np.concatenate([perm, perm]).astype(np.int64)
        g = rng.normal(size=(256, 3))
        self.grad = g / np.linalg.norm(g, axis=1, keepdims=True)
        self.offset = rng.uniform(-1000, 1000, size=3)
        self.cell_jitter = rng.uniform(0, 1, size=(256, 3))

    def _hash(self, i, j, k):
        p = self.perm
        return p[p[p[i & 255] + (j & 255)] + (k & 255)]

    def gradient(self, x: np.ndarray, freq: float) -> np.ndarray:
        """Perlin gradient noise in about [-1, 1], `freq` cycles per metre."""
        q = np.asarray(x, dtype=np.float64) * freq + self.offset
        i0 = np.floor(q).astype(np.int64)
        f = q - i0
        u = _fade(f)
        out = 0.0
        acc = np.zeros(len(q))
        for dx in (0, 1):
            wx = u[:, 0] if dx else 1 - u[:, 0]
            for dy in (0, 1):
                wy = u[:, 1] if dy else 1 - u[:, 1]
                for dz in (0, 1):
                    wz = u[:, 2] if dz else 1 - u[:, 2]
                    g = self.grad[self._hash(i0[:, 0] + dx, i0[:, 1] + dy, i0[:, 2] + dz)]
                    d = f - np.array([dx, dy, dz])
                    acc += wx * wy * wz * (g * d).sum(1)
        out = acc * 1.6
        return out

    def fbm(self, x, freq, octaves=4, lacunarity=2.0, gain=0.5):
        tot, amp, norm = 0.0, 1.0, 0.0
        for o in range(octaves):
            tot = tot + amp * self.gradient(x, freq * lacunarity ** o)
            norm += amp
            amp *= gain
        return tot / norm

    def ridged(self, x, freq, octaves=3):
        tot, amp, norm = 0.0, 1.0, 0.0
        for o in range(octaves):
            tot = tot + amp * (1 - np.abs(self.gradient(x, freq * 2.0 ** o)))
            norm += amp
            amp *= 0.5
        return tot / norm

    def cellular(self, x, freq) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Worley distances F1, F2 (in cell units) and a per-cell random value in [0, 1) of the nearest feature."""
        q = np.asarray(x, dtype=np.float64) * freq + self.offset
        i0 = np.floor(q).astype(np.int64)
        f1 = np.full(len(q), 9.0)
        f2 = np.full(len(q), 9.0)
        cid = np.zeros(len(q))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    c = i0 + np.array([dx, dy, dz])
                    h = self._hash(c[:, 0], c[:, 1], c[:, 2])
                    fp = c + self.cell_jitter[h]
                    d = np.linalg.norm(q - fp, axis=1)
                    closer = d < f1
                    f2 = np.where(closer, f1, np.minimum(f2, d))
                    cid = np.where(closer, h / 256.0, cid)
                    f1 = np.where(closer, d, f1)
        return f1, f2, cid
