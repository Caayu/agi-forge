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
    width = {g.SCALAR: 1, g.VEC2: 2, g.VEC3: 3}[acc.type]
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


def read_glb_texcoords(path: str | Path) -> tuple[g.GLTF2, np.ndarray | None]:
    gltf = g.GLTF2().load_binary(str(path))
    prim = gltf.meshes[0].primitives[0]
    if prim.attributes.TEXCOORD_0 is None:
        return gltf, None
    return gltf, _accessor_array(gltf, gltf.binary_blob(), prim.attributes.TEXCOORD_0)


def glb_checks(path: str | Path, mesh: HumanMesh | None = None, export=None) -> list[dict]:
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
    if export is not None:
        same = (np.array_equal(pos, export.positions) and np.array_equal(idx, export.indices)
                and np.array_equal(nrm, export.normals) and np.array_equal(read_glb_texcoords(path)[1], export.texcoords))
        checks.append(_check("roundtrip_bit_exact", same, None, "GLB arrays == export arrays (positions, normals, uv, indices)"))
    elif mesh is not None:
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


def _uv_tri_signed_area(uv: np.ndarray, t: np.ndarray) -> np.ndarray:
    a, b, c = uv[t[:, 0]], uv[t[:, 1]], uv[t[:, 2]]
    return ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])) / 2


def uv_checks(path: str | Path, mesh: HumanMesh) -> tuple[list[dict], dict]:
    """Re-read a `static-uv-v1` GLB from disk and verify it against the welded source geometry.

    Identity is checked without any side channel: every exported position must match
    exactly one source vertex bit-for-bit (the source positions are unique), and the
    remapped triangles must equal the source triangles corner by corner.
    Returns (checks, uv_report) where the report carries seam and distortion statistics.
    """
    gltf, pos, nrm, idx = read_glb_mesh(path)
    _, uv = read_glb_texcoords(path)
    checks = []
    if uv is None:
        return [_check("texcoord0_present", False, None, "TEXCOORD_0 accessor")], {}
    acc = gltf.accessors[gltf.meshes[0].primitives[0].attributes.TEXCOORD_0]
    checks.append(_check("texcoord0_float_vec2", acc.componentType == g.FLOAT and acc.type == g.VEC2 and acc.count == len(pos),
                         {"componentType": acc.componentType, "type": acc.type, "count": acc.count}, f"FLOAT VEC2, count {len(pos)}"))
    checks.append(_check("texcoords_finite_in_unit_square", bool(np.isfinite(uv).all() and uv.min() >= 0 and uv.max() <= 1),
                         [round(float(uv.min()), 6), round(float(uv.max()), 6)], "finite, within [0, 1]"))

    src_p = mesh.positions
    keys = {row.tobytes(): i for i, row in enumerate(np.ascontiguousarray(src_p, dtype="<f4"))}
    unique_src = len(keys) == len(src_p)
    checks.append(_check("source_positions_unique", unique_src, {"unique": len(keys), "vertices": len(src_p)},
                         "every geometric vertex has a distinct position (needed to weld by position)"))
    mapped = np.array([keys.get(row.tobytes(), -1) for row in np.ascontiguousarray(pos, dtype="<f4")])
    welded_ok = bool(unique_src and (mapped >= 0).all() and len(np.unique(mapped)) == len(src_p))
    checks.append(_check("weld_recovers_all_geometric_vertices", welded_ok, int(len(np.unique(mapped[mapped >= 0]))),
                         f"{len(src_p)} distinct source vertices, none unmatched"))
    same_topology = welded_ok and np.array_equal(mapped[idx], mesh.indices.astype(np.int64))
    checks.append(_check("welded_triangles_equal_source_winding_preserved", bool(same_topology), None,
                         "source vertex of each GLB corner == source triangle corner (same order)"))
    corner_uv_ok = bool(same_topology and np.array_equal(uv[idx], mesh.texcoords[mesh.texcoord_indices]))
    checks.append(_check("corner_texcoords_equal_source", corner_uv_ok, None, "GLB corner UVs == source corner UVs (bit-exact)"))
    expected_m = len(np.unique(mesh.indices.astype(np.int64) * len(mesh.texcoords) + mesh.texcoord_indices))
    checks.append(_check("vertex_split_minimal", len(pos) == expected_m, {"export_vertices": len(pos), "geometric": len(src_p)},
                         f"{expected_m} = distinct (vertex, uv) corner pairs"))
    if welded_ok:
        # Duplicates of one geometric vertex must carry the same normal (smooth across seams).
        order = np.argsort(mapped, kind="stable")
        m_sorted, n_sorted = mapped[order], nrm[order]
        same_v = m_sorted[1:] == m_sorted[:-1]
        seam_normals_ok = bool(np.array_equal(n_sorted[1:][same_v], n_sorted[:-1][same_v]))
    else:
        seam_normals_ok = False
    checks.append(_check("seam_duplicates_share_normals", seam_normals_ok, None, "identical NORMAL on all copies of a vertex"))

    area_uv = _uv_tri_signed_area(uv.astype(np.float64), idx.astype(np.int64))
    zero_uv = int((np.abs(area_uv) < 1e-12).sum())
    checks.append(_check("no_zero_area_uv_triangles", zero_uv == 0, zero_uv, "0 (|area| < 1e-12)"))

    # Seams: geometric edges whose two adjacent triangles disagree on the UVs of its endpoints.
    t = mesh.indices.astype(np.int64)
    tt = mesh.texcoord_indices.astype(np.int64)
    edges = {}
    seam_edges = 0
    for f in range(len(t)):
        for k in range(3):
            a, b = t[f, k], t[f, (k + 1) % 3]
            ua, ub = tt[f, k], tt[f, (k + 1) % 3]
            key = (a, b) if a < b else (b, a)
            uvk = (ua, ub) if a < b else (ub, ua)
            if key in edges:
                seam_edges += edges.pop(key) != uvk
            else:
                edges[key] = uvk
    # Distortion: per-triangle linear scale sqrt(area_3d / area_uv), normalised by the global ratio.
    p = pos.astype(np.float64)
    i64 = idx.astype(np.int64)
    area_3d = np.linalg.norm(np.cross(p[i64[:, 1]] - p[i64[:, 0]], p[i64[:, 2]] - p[i64[:, 0]]), axis=1) / 2
    au = np.abs(area_uv)
    ok = au > 0
    scale = np.sqrt(area_3d[ok] / au[ok]) / np.sqrt(area_3d.sum() / au.sum())
    # Note: the UV winding sign depends on the t-down convention; it is reported, not judged.
    neg = int((area_uv < 0).sum())
    report = {
        "export_vertices": int(len(pos)),
        "geometric_vertices": int(len(src_p)),
        "seam_split_extra_vertices": int(len(pos) - len(src_p)),
        "seam_edges": int(seam_edges),
        "open_edges_in_geometry": int(len(edges)),
        "uv_triangles_by_orientation": {"positive": int((area_uv > 0).sum()), "negative": neg},
        "uv_area_coverage": round(float(au.sum()), 6),
        "relative_texel_scale_percentiles_per_triangle": {
            q: round(float(np.percentile(scale, q)), 4) for q in (1, 5, 50, 95, 99)},
        "relative_texel_scale_note": "1.0 = global mean texel density; >1 means the triangle gets fewer texels per metre",
    }
    return checks, report


def all_ok(checks: list[dict]) -> bool:
    return all(c["ok"] for c in checks)
