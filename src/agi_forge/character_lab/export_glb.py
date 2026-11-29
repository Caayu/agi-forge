"""Static GLB export (glTF 2.0): positions, normals, uint32 indices, one plain material.

Output bytes depend only on the mesh and the `extras` passed in (no timestamps),
so the same spec in the same environment yields the same file.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pygltflib as g

from agi_forge.character_lab.mesh import HumanMesh, vertex_normals

ARRAY_BUFFER = 34962
ELEMENT_ARRAY_BUFFER = 34963


def _pad4(b: bytes) -> bytes:
    return b + b"\0" * (-len(b) % 4)


def build_gltf(mesh: HumanMesh, *, name: str, generator: str, copyright: str, extras: dict) -> g.GLTF2:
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
        materials=[g.Material(
            name="neutral_preview",
            pbrMetallicRoughness=g.PbrMetallicRoughness(
                baseColorFactor=[0.8, 0.66, 0.56, 1.0], metallicFactor=0.0, roughnessFactor=0.7),
            doubleSided=False)],
        accessors=accessors,
        bufferViews=views,
        buffers=[g.Buffer(byteLength=len(blob))],
    )
    gltf.set_binary_blob(blob)
    return gltf


def write_glb(path: str | Path, mesh: HumanMesh, **kwargs) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    build_gltf(mesh, **kwargs).save_binary(str(path))
    return path
