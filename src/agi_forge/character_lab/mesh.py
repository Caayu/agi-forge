"""Backend-neutral mesh produced by the Character Lab.

Coordinate convention (identical to glTF 2.0): right-handed, +Y up, the
character faces +Z, units are meters, origin on the floor plane (min Y = 0)
under the backend's sagittal axis (X = 0 is the body's mirror plane).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np

GEOMETRY_HASH_VERSION = "agi-forge.geometry-hash.v1"
TEXCOORD_HASH_VERSION = "agi-forge.texcoord-hash.v1"


@dataclass(frozen=True)
class HumanMesh:
    """Geometric topology (welded vertices) plus optional UVs with their own corner indexing.

    `texcoords` (T, 2) and `texcoord_indices` (F, 3) describe UVs per triangle corner,
    like an OBJ `f v/vt`: a vertex on a UV seam has one position but several UVs. The
    export representation (vertices split at seams) is derived in
    `export_glb.split_for_export`. The geometry hash covers positions and indices only,
    so adding UVs does not change a character's geometric identity.
    """

    positions: np.ndarray  # (N, 3) float32, meters, glTF frame
    indices: np.ndarray  # (F, 3) uint32, counter-clockwise front faces
    info: dict = field(default_factory=dict)  # backend facts (counts, bones, ...)
    texcoords: np.ndarray | None = None  # (T, 2) float32, glTF convention (origin top-left, t down)
    texcoord_indices: np.ndarray | None = None  # (F, 3) uint32 into texcoords

    def __post_init__(self):
        if self.positions.dtype != np.float32 or self.positions.ndim != 2 or self.positions.shape[1] != 3:
            raise TypeError("positions must be (N, 3) float32")
        if self.indices.dtype != np.uint32 or self.indices.ndim != 2 or self.indices.shape[1] != 3:
            raise TypeError("indices must be (F, 3) uint32")
        if (self.texcoords is None) != (self.texcoord_indices is None):
            raise TypeError("texcoords and texcoord_indices must be given together")
        if self.texcoords is not None:
            if self.texcoords.dtype != np.float32 or self.texcoords.ndim != 2 or self.texcoords.shape[1] != 2:
                raise TypeError("texcoords must be (T, 2) float32")
            if self.texcoord_indices.dtype != np.uint32 or self.texcoord_indices.shape != self.indices.shape:
                raise TypeError("texcoord_indices must be uint32 with the same shape as indices")

    @property
    def has_texcoords(self) -> bool:
        return self.texcoords is not None

    @property
    def vertex_count(self) -> int:
        return int(self.positions.shape[0])

    @property
    def triangle_count(self) -> int:
        return int(self.indices.shape[0])

    def geometry_sha256(self) -> str:
        """Hash of the canonical geometry: version tag, counts, LE float32 positions, LE uint32 indices."""
        h = hashlib.sha256()
        h.update(GEOMETRY_HASH_VERSION.encode() + b"\0")
        h.update(np.array([self.vertex_count, self.triangle_count], dtype="<u8").tobytes())
        h.update(np.ascontiguousarray(self.positions, dtype="<f4").tobytes())
        h.update(np.ascontiguousarray(self.indices, dtype="<u4").tobytes())
        return h.hexdigest()

    def texcoord_sha256(self) -> str | None:
        """Hash of the UV layout: version tag, counts, LE float32 texcoords, LE uint32 corner indices."""
        if self.texcoords is None:
            return None
        h = hashlib.sha256()
        h.update(TEXCOORD_HASH_VERSION.encode() + b"\0")
        h.update(np.array([len(self.texcoords), self.triangle_count], dtype="<u8").tobytes())
        h.update(np.ascontiguousarray(self.texcoords, dtype="<f4").tobytes())
        h.update(np.ascontiguousarray(self.texcoord_indices, dtype="<u4").tobytes())
        return h.hexdigest()


def vertex_normals(positions: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """Area-weighted vertex normals (float64 accumulation, deterministic order)."""
    p = positions.astype(np.float64)
    tri = indices.astype(np.int64)
    fn = np.cross(p[tri[:, 1]] - p[tri[:, 0]], p[tri[:, 2]] - p[tri[:, 0]])  # length = 2*area
    n = np.zeros_like(p)
    for k in range(3):
        np.add.at(n, tri[:, k], fn)
    length = np.linalg.norm(n, axis=1, keepdims=True)
    out = np.divide(n, length, out=np.zeros_like(n), where=length > 0)
    # Unreferenced / fully degenerate vertices get +Y so the attribute stays unit-length.
    out[length[:, 0] == 0] = (0.0, 1.0, 0.0)
    return out.astype(np.float32)
