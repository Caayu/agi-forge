"""Quality checks for v0.1A: geometric integrity, scale, orientation, GLB validity.

Each check returns a dict {name, ok, value, expected}. Thresholds are
plausibility gates for a static adult in rest pose, not anthropometric claims.
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pygltflib as g

from agi_forge.character_lab.mesh import HumanMesh

ADULT_HEIGHT_RANGE_M = (1.40, 2.20)


def _check(name: str, ok: bool, value, expected: str) -> dict:
    return {"name": name, "ok": bool(ok), "value": value, "expected": expected}


def geometry_checks(mesh: HumanMesh) -> list[dict]:
    p = mesh.positions.astype(np.float64)
    t = mesh.indices.astype(np.int64)
    n = len(p)
    checks = [
        _check("non_empty", n > 0 and len(t) > 0, {"vertices": n, "triangles": len(t)}, "> 0"),
        _check("positions_finite", bool(np.isfinite(p).all()), int((~np.isfinite(p)).sum()), "0 non-finite"),
    ]
    in_range = bool(len(t) and t.min() >= 0 and t.max() < n)
    checks.append(_check("indices_in_range", in_range, [int(t.min()), int(t.max())] if len(t) else None, f"[0, {n - 1}]"))
    if not (checks[0]["ok"] and checks[1]["ok"] and in_range):
        return checks

    repeated = int(((t[:, 0] == t[:, 1]) | (t[:, 1] == t[:, 2]) | (t[:, 0] == t[:, 2])).sum())
    checks.append(_check("no_repeated_index_triangles", repeated == 0, repeated, "0"))
    area = np.linalg.norm(np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]), axis=1) / 2
    degenerate = int((area < 1e-12).sum())
    checks.append(_check("no_zero_area_triangles", degenerate == 0, degenerate, "0 (area < 1e-12 m^2)"))
    unreferenced = n - len(np.unique(t))
    checks.append(_check("no_unreferenced_vertices", unreferenced == 0, unreferenced, "0"))

    # Winding: outward CCW faces give a positive enclosed volume.
    volume = float(np.einsum("ij,ij->i", p[t[:, 0]], np.cross(p[t[:, 1]], p[t[:, 2]])).sum() / 6)
    checks.append(_check("outward_winding_positive_volume", volume > 0, round(volume, 6), "> 0 m^3"))

    ext = p.max(axis=0) - p.min(axis=0)
    height = float(ext[1])
    lo, hi = ADULT_HEIGHT_RANGE_M
    checks.append(_check("scale_meters_adult_height", lo <= height <= hi, round(height, 4), f"[{lo}, {hi}] m along +Y"))
    checks.append(_check("grounded_min_y_zero", abs(float(p[:, 1].min())) < 1e-6, float(p[:, 1].min()), "0"))
    checks.append(_check("up_axis_is_longest_extent", ext[1] > ext[0] and ext[1] > ext[2], [round(float(e), 4) for e in ext], "Y > X and Y > Z"))
    checks.append(_check("sagittal_plane_x0", abs(float(p[:, 0].max() + p[:, 0].min())) < 0.01, round(float(p[:, 0].max() + p[:, 0].min()), 6), "|xmax + xmin| < 0.01 m"))

    # Volumetric centroid (signed tetrahedra from origin): ~0.5-0.65 H for an upright human.
    tet_v = np.einsum("ij,ij->i", p[t[:, 0]], np.cross(p[t[:, 1]], p[t[:, 2]])) / 6
    centroid_y = float((tet_v * (p[t[:, 0], 1] + p[t[:, 1], 1] + p[t[:, 2], 1]) / 4).sum() / tet_v.sum())
    rel = centroid_y / height
    checks.append(_check("head_up_volume_centroid", 0.50 <= rel <= 0.65, round(rel, 4), "[0.50, 0.65] x height"))

    # Facing +Z: toes reach much further forward from the ankle than heels reach back.
    y = p[:, 1]
    ankle = p[(y > 0.06 * height) & (y < 0.09 * height)]
    feet = p[y < 0.04 * height]
    if len(ankle) and len(feet):
        c = (ankle[:, 2].max() + ankle[:, 2].min()) / 2
        fwd, back = float(feet[:, 2].max() - c), float(c - feet[:, 2].min())
        ratio = fwd / back if back > 0 else float("inf")
        checks.append(_check("faces_plus_z_toes_forward", ratio > 1.3, round(ratio, 3), "toe/heel reach ratio > 1.3"))
    else:
        checks.append(_check("faces_plus_z_toes_forward", False, None, "foot and ankle bands present"))
    return checks


def _accessor_array(gltf: g.GLTF2, blob: bytes, index: int) -> np.ndarray:
    acc = gltf.accessors[index]
    view = gltf.bufferViews[acc.bufferView]
    dtype = {g.FLOAT: "<f4", g.UNSIGNED_INT: "<u4", g.UNSIGNED_SHORT: "<u2"}[acc.componentType]
    width = {g.SCALAR: 1, g.VEC3: 3}[acc.type]
    start = (view.byteOffset or 0) + (acc.byteOffset or 0)
    arr = np.frombuffer(blob, dtype=dtype, count=acc.count * width, offset=start)
    return arr.reshape(acc.count, width) if width > 1 else arr


def read_glb_mesh(path: str | Path) -> tuple[g.GLTF2, np.ndarray, np.ndarray, np.ndarray]:
    gltf = g.GLTF2().load_binary(str(path))
    blob = gltf.binary_blob()
    prim = gltf.meshes[0].primitives[0]
    pos = _accessor_array(gltf, blob, prim.attributes.POSITION)
    nrm = _accessor_array(gltf, blob, prim.attributes.NORMAL)
    idx = _accessor_array(gltf, blob, prim.indices).reshape(-1, 3)
    return gltf, pos, nrm, idx


def glb_checks(path: str | Path, mesh: HumanMesh | None = None) -> list[dict]:
    path = Path(path)
    raw = path.read_bytes()
    magic, version, length = struct.unpack_from("<4sII", raw, 0)
    checks = [
        _check("glb_header", magic == b"glTF" and version == 2 and length == len(raw),
               {"magic": magic.decode(errors="replace"), "version": version, "length": length, "file_size": len(raw)},
               "magic glTF, version 2, length == file size"),
    ]
    j_len, j_type = struct.unpack_from("<I4s", raw, 12)
    b_len, b_type = struct.unpack_from("<I4s", raw, 20 + j_len)
    checks.append(_check("glb_chunks", j_type == b"JSON" and b_type == b"BIN\0" and j_len % 4 == 0 and b_len % 4 == 0,
                         {"json": j_len, "bin": b_len}, "JSON then BIN chunk, 4-byte aligned"))

    gltf, pos, nrm, idx = read_glb_mesh(path)
    prim = gltf.meshes[0].primitives[0]
    acc_pos = gltf.accessors[prim.attributes.POSITION]
    checks.append(_check("primitive_triangles", prim.mode in (None, g.TRIANGLES), prim.mode, "4 (TRIANGLES)"))
    checks.append(_check("position_min_max_match", np.allclose(acc_pos.min, pos.min(0)) and np.allclose(acc_pos.max, pos.max(0)),
                         {"min": acc_pos.min, "max": acc_pos.max}, "accessor bounds == data bounds"))
    checks.append(_check("indices_in_range", int(idx.max()) < len(pos), int(idx.max()), f"< {len(pos)}"))
    nlen = np.linalg.norm(nrm.astype(np.float64), axis=1)
    checks.append(_check("normals_unit_length", bool(np.all(np.abs(nlen - 1) < 1e-3)), round(float(np.abs(nlen - 1).max()), 6), "|len-1| < 1e-3"))
    checks.append(_check("all_finite", bool(np.isfinite(pos).all() and np.isfinite(nrm).all()), None, "true"))
    if mesh is not None:
        same = np.array_equal(pos, mesh.positions) and np.array_equal(idx, mesh.indices)
        checks.append(_check("roundtrip_bit_exact", same, None, "GLB arrays == generated arrays"))

    import trimesh  # independent loader

    scene = trimesh.load(str(path), force="scene", process=False)
    geoms = list(scene.geometry.values())
    tv = sum(len(m.vertices) for m in geoms)
    tf = sum(len(m.faces) for m in geoms)
    checks.append(_check("trimesh_independent_load", tv == len(pos) and tf == len(idx), {"vertices": tv, "faces": tf},
                         f"{len(pos)} vertices, {len(idx)} faces"))
    return checks


def all_ok(checks: list[dict]) -> bool:
    return all(c["ok"] for c in checks)
