"""Static GLB export (glTF 2.0).

Two export representations of the same geometry:

- `static-v1` (spec 0.1.0, v0.1A): POSITION, NORMAL, uint32 indices on the welded
  geometric vertices, one plain material. This code path is unchanged so v0.1A
  GLB bytes stay identical.
- `static-uv-v1` (spec 0.2.0 with export.texcoords): adds TEXCOORD_0. glTF has a
  single index buffer, so every geometric vertex that carries more than one UV
  (a UV seam) is duplicated once per distinct UV. Normals are computed on the
  welded geometry first and then copied to the duplicates, so shading stays
  continuous across seams; positions are copied bit-for-bit; triangles keep
  their corner order (winding).

Output bytes depend only on the mesh, the options and the `extras` passed in
(no timestamps), so the same spec in the same environment yields the same file.
"""

from __future__ import annotations

import hashlib
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pygltflib as g

from agi_forge.character_lab.mesh import HumanMesh, vertex_normals

ARRAY_BUFFER = 34962
ELEMENT_ARRAY_BUFFER = 34963
EXPORT_PROFILE_STATIC = "static-v1"
EXPORT_PROFILE_UV = "static-uv-v1"


def _pad4(b: bytes) -> bytes:
    return b + b"\0" * (-len(b) % 4)


# ----------------------------------------------------------------------------- seam split

@dataclass(frozen=True)
class ExportMesh:
    positions: np.ndarray  # (M, 3) float32
    normals: np.ndarray  # (M, 3) float32
    texcoords: np.ndarray  # (M, 2) float32, glTF convention
    indices: np.ndarray  # (F, 3) uint32 into the M export vertices
    source_vertex: np.ndarray  # (M,) uint32: export vertex -> geometric vertex
    source_texcoord: np.ndarray  # (M,) uint32: export vertex -> texcoord index

    @property
    def vertex_count(self) -> int:
        return int(len(self.positions))

    def source_map_sha256(self) -> str:
        return hashlib.sha256(np.ascontiguousarray(np.stack([self.source_vertex, self.source_texcoord], 1), dtype="<u4").tobytes()).hexdigest()


def split_for_export(mesh: HumanMesh) -> ExportMesh:
    """One export vertex per distinct (geometric vertex, texcoord) corner pair.

    Export vertices are ordered by (geometric vertex, texcoord index), which is
    deterministic and keeps non-seam vertices in their original relative order.
    """
    if not mesh.has_texcoords:
        raise ValueError("mesh has no texcoords")
    v = mesh.indices.astype(np.int64).ravel()
    tc = mesh.texcoord_indices.astype(np.int64).ravel()
    key = v * len(mesh.texcoords) + tc
    uniq, inverse = np.unique(key, return_inverse=True)
    src_v = (uniq // len(mesh.texcoords)).astype(np.uint32)
    src_t = (uniq % len(mesh.texcoords)).astype(np.uint32)
    normals = vertex_normals(mesh.positions, mesh.indices)
    return ExportMesh(
        positions=mesh.positions[src_v],
        normals=normals[src_v],
        texcoords=mesh.texcoords[src_t],
        indices=inverse.reshape(-1, 3).astype(np.uint32),
        source_vertex=src_v,
        source_texcoord=src_t,
    )


# ----------------------------------------------------------------------------- diagnostic texture

def _png_rgb(img: np.ndarray) -> bytes:
    """Minimal deterministic PNG encoder (8-bit RGB, filter 0, zlib level 9)."""
    h, w, _ = img.shape
    raw = b"".join(b"\0" + img[y].astype(np.uint8).tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def uv_checker_image(size: int = 1024, cells: int = 16) -> np.ndarray:
    """Diagnostic checker in glTF texture space (row 0 = t 0 = top of the image).

    - alternating light/dark cells show stretch (non-square cells) and seams (breaks);
    - hue encodes position: red grows with u (left -> right), green grows with t (top -> bottom),
      so a flipped or rotated island shows reversed gradients;
    - a dark right triangle in each cell's top-left corner shows mirroring (it moves corners).
    """
    s = np.arange(size) + 0.5
    u = np.broadcast_to(s[None, :] / size, (size, size))
    t = np.broadcast_to(s[:, None] / size, (size, size))
    cu, ct = np.floor(u * cells), np.floor(t * cells)
    fu, ft = u * cells - cu, t * cells - ct
    light = ((cu + ct) % 2 == 0)
    base = np.stack([0.25 + 0.75 * (cu + 0.5) / cells, 0.25 + 0.75 * (ct + 0.5) / cells, np.full_like(u, 0.55)], -1)
    img = base * np.where(light, 1.0, 0.55)[..., None]
    marker = (fu + ft < 0.35)
    img[marker] = 0.08
    line = (fu < 0.02) | (ft < 0.02)
    img[line] = 0.0
    return np.round(img * 255).astype(np.uint8)


def uv_checker_png(size: int = 1024, cells: int = 16) -> bytes:
    return _png_rgb(uv_checker_image(size, cells))


# ----------------------------------------------------------------------------- glTF

def _neutral_material(texture: bool) -> g.Material:
    if texture:
        return g.Material(
            name="uv_checker_diagnostic",
            pbrMetallicRoughness=g.PbrMetallicRoughness(
                baseColorFactor=[1.0, 1.0, 1.0, 1.0], baseColorTexture=g.TextureInfo(index=0, texCoord=0),
                metallicFactor=0.0, roughnessFactor=0.8),
            doubleSided=False)
    return g.Material(
        name="neutral_preview",
        pbrMetallicRoughness=g.PbrMetallicRoughness(
            baseColorFactor=[0.8, 0.66, 0.56, 1.0], metallicFactor=0.0, roughnessFactor=0.7),
        doubleSided=False)


def build_gltf(mesh: HumanMesh, *, name: str, generator: str, copyright: str, extras: dict) -> g.GLTF2:
    """`static-v1` profile (v0.1A). Kept byte-stable: do not change."""
    pos = np.ascontiguousarray(mesh.positions, dtype="<f4")
    nrm = np.ascontiguousarray(vertex_normals(mesh.positions, mesh.indices), dtype="<f4")
    idx = np.ascontiguousarray(mesh.indices, dtype="<u4")

    chunks, views = [], []
    offset = 0
    for data, target in ((idx.tobytes(), ELEMENT_ARRAY_BUFFER), (pos.tobytes(), ARRAY_BUFFER), (nrm.tobytes(), ARRAY_BUFFER)):
        views.append(g.BufferView(buffer=0, byteOffset=offset, byteLength=len(data), target=target))
        padded = _pad4(data)
        chunks.append(padded)
        offset += len(padded)
    blob = b"".join(chunks)

    accessors = [
        g.Accessor(bufferView=0, componentType=g.UNSIGNED_INT, count=int(idx.size), type=g.SCALAR,
                   min=[int(idx.min())], max=[int(idx.max())]),
        g.Accessor(bufferView=1, componentType=g.FLOAT, count=mesh.vertex_count, type=g.VEC3,
                   min=[float(x) for x in pos.min(axis=0)], max=[float(x) for x in pos.max(axis=0)]),
        g.Accessor(bufferView=2, componentType=g.FLOAT, count=mesh.vertex_count, type=g.VEC3),
    ]
    gltf = g.GLTF2(
        asset=g.Asset(version="2.0", generator=generator, copyright=copyright, extras=extras),
        scene=0,
        scenes=[g.Scene(name="Scene", nodes=[0])],
        nodes=[g.Node(name=name, mesh=0)],
        meshes=[g.Mesh(name=name, primitives=[g.Primitive(
            attributes=g.Attributes(POSITION=1, NORMAL=2), indices=0, material=0, mode=g.TRIANGLES)])],
        materials=[_neutral_material(texture=False)],
        accessors=accessors,
        bufferViews=views,
        buffers=[g.Buffer(byteLength=len(blob))],
    )
    gltf.set_binary_blob(blob)
    return gltf


def build_gltf_uv(exp: ExportMesh, *, name: str, generator: str, copyright: str, extras: dict,
                  texture_png: bytes | None = None) -> g.GLTF2:
    """`static-uv-v1` profile: POSITION, NORMAL, TEXCOORD_0 on seam-split vertices."""
    idx = np.ascontiguousarray(exp.indices, dtype="<u4")
    pos = np.ascontiguousarray(exp.positions, dtype="<f4")
    nrm = np.ascontiguousarray(exp.normals, dtype="<f4")
    uv = np.ascontiguousarray(exp.texcoords, dtype="<f4")
    parts = [(idx.tobytes(), ELEMENT_ARRAY_BUFFER), (pos.tobytes(), ARRAY_BUFFER), (nrm.tobytes(), ARRAY_BUFFER),
             (uv.tobytes(), ARRAY_BUFFER)]
    if texture_png is not None:
        parts.append((texture_png, None))
    chunks, views, offset = [], [], 0
    for data, target in parts:
        views.append(g.BufferView(buffer=0, byteOffset=offset, byteLength=len(data), target=target))
        padded = _pad4(data)
        chunks.append(padded)
        offset += len(padded)
    blob = b"".join(chunks)
    m = exp.vertex_count
    accessors = [
        g.Accessor(bufferView=0, componentType=g.UNSIGNED_INT, count=int(idx.size), type=g.SCALAR,
                   min=[int(idx.min())], max=[int(idx.max())]),
        g.Accessor(bufferView=1, componentType=g.FLOAT, count=m, type=g.VEC3,
                   min=[float(x) for x in pos.min(axis=0)], max=[float(x) for x in pos.max(axis=0)]),
        g.Accessor(bufferView=2, componentType=g.FLOAT, count=m, type=g.VEC3),
        g.Accessor(bufferView=3, componentType=g.FLOAT, count=m, type=g.VEC2),
    ]
    gltf = g.GLTF2(
        asset=g.Asset(version="2.0", generator=generator, copyright=copyright, extras=extras),
        scene=0,
        scenes=[g.Scene(name="Scene", nodes=[0])],
        nodes=[g.Node(name=name, mesh=0)],
        meshes=[g.Mesh(name=name, primitives=[g.Primitive(
            attributes=g.Attributes(POSITION=1, NORMAL=2, TEXCOORD_0=3), indices=0, material=0, mode=g.TRIANGLES)])],
        materials=[_neutral_material(texture=texture_png is not None)],
        accessors=accessors,
        bufferViews=views,
        buffers=[g.Buffer(byteLength=len(blob))],
    )
    if texture_png is not None:
        gltf.images = [g.Image(name="uv_checker_diagnostic", bufferView=4, mimeType="image/png")]
        gltf.samplers = [g.Sampler(magFilter=9729, minFilter=9987, wrapS=10497, wrapT=10497)]
        gltf.textures = [g.Texture(sampler=0, source=0, name="uv_checker_diagnostic")]
    gltf.set_binary_blob(blob)
    return gltf


def write_glb(path: str | Path, mesh: HumanMesh, *, export: ExportMesh | None = None,
              texture_png: bytes | None = None, **kwargs) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if export is None:
        if texture_png is not None:
            raise ValueError("a texture needs the UV export representation")
        gltf = build_gltf(mesh, **kwargs)
    else:
        gltf = build_gltf_uv(export, texture_png=texture_png, **kwargs)
    gltf.save_binary(str(path))
    return path
