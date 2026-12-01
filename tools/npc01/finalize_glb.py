"""Finalize and check an exported NPC-01 GLB (AGI Motion M5 subset).

    uv run python tools/npc01/finalize_glb.py <in.glb> <out.glb> <build.json> [--report report.json]

- materials: hair/beard/brows/lashes alphaMode MASK (cutoff 0.45, the engine's cut-out), double-sided cards and
  cloth (openings show the inside), opaque body;
- asset.extras: character id, spec/appearance hashes, seed, licence status (not cleared for commercial
  distribution while the NAVER-derived tensors are pending);
- checks (fail = exit 1): one skin, every mesh skinned, <= 4 influences (JOINTS_0/WEIGHTS_0 only), weights finite,
  non-negative, summing to 1 +- 1 %, joint indices in range, inverse binds finite and invertible, no morph targets,
  LINEAR samplers, increasing times, and the bind pose reconstructed from the node TRS and the inverse binds.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pygltflib as g

CARD_MATERIALS = {"hair", "beard", "fine"}
DOUBLE_SIDED = CARD_MATERIALS | {"tex_shirt", "tex_shirt_skirt", "tex_cuff_l", "tex_cuff_r", "tex_trousers",
                                 "tex_apron", "tex_boots", "strap_leather", "belt_tongue", "leather_tie"}
COMPONENTS = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def accessor(gl, blob, i):
    a = gl.accessors[i]
    bv = gl.bufferViews[a.bufferView]
    dt = np.dtype(COMPONENTS[a.componentType])
    n = NCOMP[a.type]
    start = (bv.byteOffset or 0) + (a.byteOffset or 0)
    stride = bv.byteStride or dt.itemsize * n
    if stride == dt.itemsize * n:
        arr = np.frombuffer(blob, dtype=dt, count=a.count * n, offset=start).reshape(a.count, n)
    else:
        arr = np.stack([np.frombuffer(blob, dtype=dt, count=n, offset=start + k * stride) for k in range(a.count)])
    if a.normalized:
        arr = arr.astype(np.float64) / np.iinfo(dt).max
    return arr


def trs(n):
    m = np.eye(4)
    if n.matrix:
        return np.array(n.matrix, float).reshape(4, 4).T
    q = n.rotation or [0, 0, 0, 1]
    x, y, z, w = q
    r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    s = np.array(n.scale or [1, 1, 1])
    m[:3, :3] = r * s[None]
    m[:3, 3] = n.translation or [0, 0, 0]
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("build")
    ap.add_argument("--report")
    a = ap.parse_args()
    gl = g.GLTF2().load(a.inp)
    build = json.loads(Path(a.build).read_text())
    for m in gl.materials:
        if m.name in CARD_MATERIALS:
            m.alphaMode, m.alphaCutoff = "MASK", 0.45
        m.doubleSided = m.name in DOUBLE_SIDED
    repo = Path(__file__).resolve().parents[2]
    spec = repo / "specs" / "npc" / "npc-01"
    gl.asset.extras = {
        "agi_forge": {
            "character_id": "npc-01-ulfar",
            "anatomy_spec_sha256": hashlib.sha256((spec / "npc-01.anatomy.json").read_bytes()).hexdigest(),
            "appearance_spec_sha256": hashlib.sha256((spec / "npc-01.appearance.json").read_bytes()).hexdigest(),
            "geometry_sha256": build["body"]["geometry_sha256"],
            "seed": json.loads((spec / "npc-01.appearance.json").read_text())["seed"],
            "licence_status": "NOT cleared for commercial distribution: body derived from Anny 0.6.2 tensors "
                              "(NAVER, Apache-2.0 inferred, confirmation pending); rig and weights MPFB2 CC0; "
                              "animations Quaternius UAL CC0; procedural appearance AGI Forge",
        }}
    gl.save(a.out)

    gl = g.GLTF2().load(a.out)
    blob = gl.binary_blob()
    errors, rep = [], {"file": Path(a.out).name, "bytes": Path(a.out).stat().st_size}
    if len(gl.skins) != 1:
        errors.append(f"{len(gl.skins)} skins")
    skin = gl.skins[0]
    J = len(skin.joints)
    ibm = accessor(gl, blob, skin.inverseBindMatrices).reshape(J, 4, 4).transpose(0, 2, 1)
    if not np.isfinite(ibm).all():
        errors.append("non-finite inverse bind")
    if (np.abs(np.linalg.det(ibm[:, :3, :3])) < 1e-8).any():
        errors.append("singular inverse bind")
    # world matrices of the joints at rest
    parent = {}
    for i, n in enumerate(gl.nodes):
        for c in n.children or []:
            parent[c] = i
    world = {}

    def W(i):
        if i not in world:
            world[i] = (W(parent[i]) if i in parent else np.eye(4)) @ trs(gl.nodes[i])
        return world[i]
    palette = np.stack([W(j) @ ibm[k] for k, j in enumerate(skin.joints)])
    mesh_nodes = [n for n in gl.nodes if n.mesh is not None]
    rep["meshes"] = len(mesh_nodes)
    if any(n.skin is None for n in mesh_nodes):
        errors.append("mesh node without skin")
    verts = tris = 0
    worst_sum = worst_dev = 0.0
    for n in mesh_nodes:
        for p in gl.meshes[n.mesh].primitives:
            at = p.attributes
            if getattr(at, "JOINTS_1", None) is not None or getattr(at, "WEIGHTS_1", None) is not None:
                errors.append("JOINTS_1/WEIGHTS_1")
            if p.targets:
                errors.append("morph targets")
            P = accessor(gl, blob, at.POSITION).astype(np.float64)
            jj = accessor(gl, blob, at.JOINTS_0).astype(np.int64)
            ww = accessor(gl, blob, at.WEIGHTS_0).astype(np.float64)
            if not np.isfinite(ww).all() or (ww < 0).any():
                errors.append("bad weights")
            if (jj >= J).any():
                errors.append("joint index out of range")
            worst_sum = max(worst_sum, float(np.abs(ww.sum(1) - 1).max()))
            M = np.einsum("vk,vkab->vab", ww, palette[jj])
            Q = np.einsum("vab,vb->va", M, np.c_[P, np.ones(len(P))])[:, :3]
            worst_dev = max(worst_dev, float(np.linalg.norm(Q - P, axis=1).max()))
            verts += len(P)
            tris += gl.accessors[p.indices].count // 3
    if worst_sum > 0.01:
        errors.append(f"weight sum off by {worst_sum}")
    if worst_dev > 1e-4:
        errors.append(f"bind pose deviation {worst_dev} m")
    for an in gl.animations:
        for s in an.samplers:
            if s.interpolation not in (None, "LINEAR"):
                errors.append(f"{an.name}: {s.interpolation}")
            t = accessor(gl, blob, s.input).ravel()
            if (np.diff(t) <= 0).any():
                errors.append(f"{an.name}: times not increasing")
    rep.update({"joints": J, "vertices": verts, "triangles": tris, "materials": len(gl.materials),
                "textures": len(gl.images or []), "animations": [an.name for an in gl.animations],
                "max_weight_sum_error": worst_sum, "bind_pose_reconstruction_max_m": worst_dev,
                "alpha_modes": {m.name: m.alphaMode for m in gl.materials}, "errors": errors})
    print(json.dumps({k: v for k, v in rep.items() if k != "alpha_modes"}, indent=1))
    if a.report:
        Path(a.report).write_text(json.dumps(rep, indent=1))
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
