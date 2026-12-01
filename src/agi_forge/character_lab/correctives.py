"""Anatomical correctives (v0.2B stage B1): data, regional detectors, per-body reserve.

Backend-neutral. A corrective is a versioned, sparse rest-shape delta

    D(b) = sum_k g_k(b) * C_k        (C_k: (S, 3) displacements on S support vertices)

whose gates g_k(b) are computed by the backend from its own interpolation weights
(see `backends/anny_backend.corrective_gates`). This module:

- reads the corrective data of a profile and REFUSES it when a file hash, the
  backend, the topology hash or the source-model hash does not match the manifest
  (`CorrectiveDataError`);
- applies the fields;
- runs the regional detectors (exact triangle-pair intersection inside the region,
  with pair-plane penetration depth), before and after;
- if a region still intersects, runs the deterministic per-body reserve
  (`agi-forge.harmonic-separation.v1`) and records it;
- enforces the 1 mm limit on the SUM of field and reserve displacement per vertex;
- returns an explicit status. A failed body must not be published as approved.

Data format (`agi-forge.corrective-field` 1): one canonical JSON file per corrective,
arrays as base64 of little-endian bytes, so the bytes and the SHA-256 are deterministic.
"""

from __future__ import annotations

import base64
import functools
import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from agi_forge.character_lab.anatomy_qc import self_intersections

FIELD_SCHEMA = "agi-forge.corrective-field"
FIELD_FORMAT_VERSION = "1"
MANIFEST_SCHEMA = "agi-forge.corrective-manifest"
DATA_ROOT = Path(__file__).parent / "data" / "correctives"

MAX_TOTAL_DISPLACEMENT_M = 1.0e-3  # field + reserve, per vertex (contract: max_displacement_mm)
SEPARATION_MARGIN_M = 3.0e-4
RESERVE_METHOD = "agi-forge.harmonic-separation.v1"
RESERVE_MAX_ITERATIONS = 12
DETECTOR_METHOD = "agi-forge.regional-detector.v1"

STATUS_CLEAN = "clean"  # no pair in any target region after the fields
STATUS_RESERVE = "corrected_with_reserve"  # the per-body reserve removed the remaining pairs within the limit
STATUS_FAILED_RESIDUAL = "failed_residual_intersections"
STATUS_FAILED_LIMIT = "failed_displacement_limit"
FAILED_STATUSES = (STATUS_FAILED_RESIDUAL, STATUS_FAILED_LIMIT)


class CorrectiveDataError(RuntimeError):
    """Corrective data missing, corrupted, or made for another backend, topology or source model."""


# --------------------------------------------------------------------------------- encoding
def encode_array(a: np.ndarray) -> dict:
    a = np.ascontiguousarray(a)
    dt = {np.dtype(np.int32): "<i4", np.dtype(np.float64): "<f8"}.get(a.dtype)
    if dt is None:
        raise ValueError(f"unsupported dtype {a.dtype}")
    return {"dtype": dt, "shape": list(a.shape), "data": base64.b64encode(a.astype(dt).tobytes()).decode("ascii")}


def decode_array(d: dict, where: str) -> np.ndarray:
    try:
        if d["dtype"] not in ("<i4", "<f8"):
            raise ValueError(d["dtype"])
        raw = base64.b64decode(d["data"].encode("ascii"), validate=True)
        a = np.frombuffer(raw, dtype=np.dtype(d["dtype"])).reshape(d["shape"]).copy()
    except Exception as e:  # noqa: BLE001 - any decoding problem is a data error
        raise CorrectiveDataError(f"{where}: undecodable array ({type(e).__name__}: {e})") from None
    return a.astype(np.int64) if d["dtype"] == "<i4" else a


def canonical_bytes(obj: dict) -> bytes:
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False) + "\n").encode()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def topology_sha256(faces: np.ndarray, vertex_count: int) -> str:
    h = hashlib.sha256(f"agi-forge.topology-hash.v1\0{vertex_count}\0".encode())
    h.update(np.ascontiguousarray(faces, dtype="<u4").tobytes())
    return h.hexdigest()


# --------------------------------------------------------------------------------- data
@dataclass(frozen=True)
class FieldData:
    id: str
    addresses: str
    gate_bases: tuple[str, ...]
    support: np.ndarray  # (S,) vertex indices
    deltas: np.ndarray  # (B, S, 3) metres, glTF frame
    detect_regions: dict  # name -> (T,) triangle indices
    separation_vertices: np.ndarray  # vertices the reserve may move
    fixed_axes: tuple[int, ...]  # axes the reserve never moves (toes: 1 = Y, keeps the floor contact)
    sha256: str


@dataclass(frozen=True)
class ProfileData:
    profile: str
    manifest: dict
    manifest_sha256: str
    fields: tuple[FieldData, ...]


def profile_dir(profile: str) -> Path:
    return DATA_ROOT / profile


def load_profile(profile: str, *, backend: dict, topology: str, source: str, vertex_count: int,
                 face_count: int, root: Path | None = None) -> ProfileData:
    """Load and verify a corrective profile. Raises CorrectiveDataError on any mismatch."""
    d = Path(root) if root is not None else profile_dir(profile)
    mpath = d / "manifest.json"
    if not mpath.is_file():
        raise CorrectiveDataError(f"corrective profile {profile!r}: no manifest at {mpath}")
    mbytes = mpath.read_bytes()
    try:
        man = json.loads(mbytes)
    except json.JSONDecodeError as e:
        raise CorrectiveDataError(f"{mpath}: invalid JSON ({e})") from None
    if man.get("schema") != MANIFEST_SCHEMA or man.get("profile") != profile:
        raise CorrectiveDataError(f"{mpath}: not a manifest of profile {profile!r}")
    for key, want in (("backend", backend), ("topology_sha256", topology), ("source_model_sha256", source)):
        if man.get(key) != want:
            raise CorrectiveDataError(f"corrective profile {profile!r} was built for {key} {man.get(key)!r}, "
                                      f"this backend has {want!r}; refusing to apply")
    fields = []
    for entry in man["fields"]:
        fpath = d / entry["file"]
        if not fpath.is_file():
            raise CorrectiveDataError(f"{fpath}: missing corrective data file")
        raw = fpath.read_bytes()
        if sha256_bytes(raw) != entry["sha256"]:
            raise CorrectiveDataError(f"{fpath}: SHA-256 differs from the manifest (corrupted or edited data)")
        fields.append(_parse_field(json.loads(raw), entry["sha256"], vertex_count, face_count, str(fpath)))
    ids = [f.id for f in fields]
    if len(set(ids)) != len(ids):
        raise CorrectiveDataError(f"{mpath}: duplicate corrective ids")
    return ProfileData(profile=profile, manifest=man, manifest_sha256=sha256_bytes(mbytes), fields=tuple(fields))


def _parse_field(obj: dict, sha: str, n: int, nf: int, where: str) -> FieldData:
    if obj.get("schema") != FIELD_SCHEMA or obj.get("format_version") != FIELD_FORMAT_VERSION:
        raise CorrectiveDataError(f"{where}: not a {FIELD_SCHEMA} {FIELD_FORMAT_VERSION} file")
    support = decode_array(obj["support_vertices"], where)
    deltas = decode_array(obj["deltas"], where)
    bases = tuple(obj["gate_bases"])
    regions = {k: decode_array(v, where) for k, v in sorted(obj["detect_regions"].items())}
    sep = decode_array(obj["separation_vertices"], where)
    if support.ndim != 1 or deltas.shape != (len(bases), len(support), 3):
        raise CorrectiveDataError(f"{where}: deltas shape {deltas.shape} does not match bases x support x 3")
    if not np.isfinite(deltas).all():
        raise CorrectiveDataError(f"{where}: non-finite displacement")
    for name, arr, hi in (("support", support, n), ("separation", sep, n),
                          *((f"region {k}", v, nf) for k, v in regions.items())):
        if len(arr) and (arr.min() < 0 or arr.max() >= hi or len(np.unique(arr)) != len(arr)):
            raise CorrectiveDataError(f"{where}: {name} indices out of range or repeated")
    return FieldData(id=obj["id"], addresses=obj["addresses"], gate_bases=bases, support=support, deltas=deltas,
                     detect_regions=regions, separation_vertices=sep, fixed_axes=tuple(obj["fixed_axes"]), sha256=sha)


def field_document(*, id: str, addresses: str, profile: str, gate_model: str, gate_bases: list[str], support,
                   deltas, detect_regions: dict, separation_vertices, fixed_axes: list[int], region: str,
                   generator: str) -> dict:
    return {
        "schema": FIELD_SCHEMA, "format_version": FIELD_FORMAT_VERSION, "id": id, "addresses": addresses,
        "profile": profile, "region": region, "generator": generator,
        "gate_model": gate_model, "gate_bases": list(gate_bases),
        "support_vertices": encode_array(np.asarray(support, dtype=np.int32)),
        "deltas": encode_array(np.asarray(deltas, dtype=np.float64)),
        "detect_regions": {k: encode_array(np.asarray(v, dtype=np.int32)) for k, v in sorted(detect_regions.items())},
        "separation_vertices": encode_array(np.asarray(separation_vertices, dtype=np.int32)),
        "fixed_axes": list(fixed_axes),
    }


# --------------------------------------------------------------------------------- fields
def field_displacement(f: FieldData, gates, n: int) -> np.ndarray | None:
    """(n, 3) displacement of one field, or None when every gate is exactly zero (no arithmetic at all)."""
    g = np.asarray(gates, dtype=np.float64)
    if g.shape != (len(f.gate_bases),) or not np.isfinite(g).all():
        raise ValueError(f"{f.id}: expected {len(f.gate_bases)} finite gates, got {gates!r}")
    if not g.any():
        return None
    d = np.zeros((n, 3))
    d[f.support] = np.tensordot(g, f.deltas, axes=1)
    return d


# --------------------------------------------------------------------------------- detection
def as_exported(pos: np.ndarray) -> np.ndarray:
    """Positions as the exported float32 mesh sees them (detection runs on what is written)."""
    return pos.astype(np.float32).astype(np.float64)


def region_pairs(pos: np.ndarray, faces: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Intersecting triangle pairs (global triangle indices) among the triangles `tris`."""
    if len(tris) == 0:
        return np.zeros((0, 2), dtype=np.int64)
    pr = self_intersections(as_exported(pos), faces[tris])
    return tris[pr] if len(pr) else np.zeros((0, 2), dtype=np.int64)


def pair_depths(pos: np.ndarray, faces: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    """Pair-plane penetration depth (m): for each pair, the smaller over the two triangles of the
    deepest vertex behind the other triangle's plane."""
    if len(pairs) == 0:
        return np.zeros(0)
    p = as_exported(pos)
    out = np.empty(len(pairs))
    for i, (a, b) in enumerate(pairs):
        ds = []
        for x, y in ((a, b), (b, a)):
            ty = p[faces[y]]
            nrm = np.cross(ty[1] - ty[0], ty[2] - ty[0])
            nrm /= max(np.linalg.norm(nrm), 1e-30)
            ds.append(max(0.0, -float(((p[faces[x]] - ty[0]) @ nrm).min())))
        out[i] = min(ds)
    return out


def detect(pos: np.ndarray, faces: np.ndarray, regions: dict) -> dict:
    """{region: {"pairs": (K, 2) array, "depths": (K,) m}} for every named region."""
    out = {}
    for name, tris in regions.items():
        pr = region_pairs(pos, faces, tris)
        out[name] = {"pairs": pr, "depths": pair_depths(pos, faces, pr)}
    return out


def summarize(det: dict) -> dict:
    return {k: {"pairs": int(len(v["pairs"])),
                "max_depth_mm": round(float(v["depths"].max() * 1000), 4) if len(v["depths"]) else 0.0}
            for k, v in det.items()}


def pairs_intersect(pos: np.ndarray, faces: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    """Exact test of given triangle pairs (same segment/triangle test as the detector), float32 positions."""
    from agi_forge.character_lab.anatomy_qc import _segments_hit_triangles

    if len(pairs) == 0:
        return np.zeros(0, dtype=bool)
    p = as_exported(pos)
    A, B = p[faces[pairs[:, 0]]], p[faces[pairs[:, 1]]]
    hit = np.zeros(len(pairs), dtype=bool)
    for X, Y in ((A, B), (B, A)):
        for i in range(3):
            hit |= _segments_hit_triangles(X[:, i], X[:, (i + 1) % 3], Y[:, 0], Y[:, 1], Y[:, 2])
    return hit


def new_pairs_near(before: np.ndarray, after: np.ndarray, faces: np.ndarray, moved: np.ndarray,
                   pad: float = 2e-3) -> np.ndarray:
    """Intersecting pairs present after but not before. The detector runs once, on the `after` positions of
    the triangles near the moved ones; only pairs with at least one moved triangle can be new (a pair of
    unmoved triangles cannot change), and those are re-tested exactly on the `before` positions. Exact; global
    triangle indices, sorted."""
    if not moved.any():
        return np.zeros((0, 2), dtype=np.int64)
    touched = moved[faces].any(1)
    lo = np.minimum(before, after)[faces[touched]].min((0, 1)) - pad
    hi = np.maximum(before, after)[faces[touched]].max((0, 1)) + pad
    tb = np.maximum(before, after)[faces]
    ta = np.minimum(before, after)[faces]
    near = np.flatnonzero((tb.max(1) >= lo).all(1) & (ta.min(1) <= hi).all(1))
    after_pairs = region_pairs(after, faces, near)
    if len(after_pairs) == 0:
        return np.zeros((0, 2), dtype=np.int64)
    cand = after_pairs[touched[after_pairs[:, 0]] | touched[after_pairs[:, 1]]]
    new = cand[~pairs_intersect(before, faces, cand)]
    return np.unique(new, axis=0).reshape(-1, 2) if len(new) else np.zeros((0, 2), dtype=np.int64)


# --------------------------------------------------------------------------------- reserve
@functools.lru_cache(maxsize=4)
def _laplacian(faces_bytes: bytes, n: int) -> sp.csr_matrix:
    faces = np.frombuffer(faces_bytes, dtype=np.int64).reshape(-1, 3)
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    e = np.unique(np.sort(e, axis=1), axis=0)
    a = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    a = ((a + a.T) > 0).astype(float).tocsr()
    return (sp.diags(np.asarray(a.sum(1)).ravel()) - a).tocsr()


def laplacian(faces: np.ndarray, n: int) -> sp.csr_matrix:
    """Uniform graph Laplacian of the mesh (cached per topology)."""
    return _laplacian(np.ascontiguousarray(faces, dtype=np.int64).tobytes(), n)


def harmonic(lap: sp.csr_matrix, region: np.ndarray, fixed: dict[int, np.ndarray], n: int) -> np.ndarray:
    """Displacement equal to `fixed` on its vertices, zero outside `region`, harmonic (uniform
    Laplacian) on the rest of the region. Bounded by the targets (maximum principle)."""
    d = np.zeros((n, 3))
    cidx = np.array(sorted(fixed), dtype=np.int64)
    if len(cidx):
        d[cidx] = np.array([fixed[i] for i in cidx])
    free = np.setdiff1d(region, cidx)
    if len(free):
        solve = spla.factorized(lap[free][:, free].tocsc())
        rhs = -(lap[free] @ d)
        d[free] = np.stack([solve(np.ascontiguousarray(rhs[:, k])) for k in range(3)], 1)
    return d


def separate(pos: np.ndarray, faces: np.ndarray, f: FieldData, region_tris: dict, margin: float = SEPARATION_MARGIN_M,
             max_iterations: int = RESERVE_MAX_ITERATIONS) -> tuple[np.ndarray, int]:
    """Per-body reserve: harmonic separation inside `f.separation_vertices` until the regional detector
    reports no pair (or the iteration limit). Each vertex behind the other triangle's plane gets a target
    along that normal of half the pair depth plus the margin; `f.fixed_axes` are zeroed. Deterministic:
    pairs come sorted from the detector and targets are accumulated in that order."""
    n = len(pos)
    lap = laplacian(faces, n)
    cur, total = pos.copy(), np.zeros_like(pos)
    it = 0
    for it in range(1, max_iterations + 1):
        det = detect(cur, faces, region_tris)
        pairs = np.concatenate([v["pairs"] for v in det.values()]) if det else np.zeros((0, 2), dtype=np.int64)
        depths = np.concatenate([v["depths"] for v in det.values()]) if det else np.zeros(0)
        if not len(pairs):
            return total, it - 1
        p = as_exported(cur)
        push: dict[int, list] = {}
        for (a, b), dp in zip(pairs, depths):
            for x, y in ((a, b), (b, a)):
                ty = p[faces[y]]
                nrm = np.cross(ty[1] - ty[0], ty[2] - ty[0])
                nrm /= max(np.linalg.norm(nrm), 1e-30)
                sd = (p[faces[x]] - ty[0]) @ nrm
                for k in range(3):
                    if sd[k] < 0:
                        push.setdefault(int(faces[x, k]), []).append(0.5 * (margin + dp) * nrm)
        targets = {}
        for v, vs in sorted(push.items()):
            m = np.mean(vs, 0)
            t = m / max(np.linalg.norm(m), 1e-30) * max(np.linalg.norm(u) for u in vs)
            t[list(f.fixed_axes)] = 0.0
            targets[v] = t
        allowed = np.zeros(n, dtype=bool)
        allowed[f.separation_vertices] = True
        targets = {v: t for v, t in targets.items() if allowed[v]}
        if not targets:
            return total, it
        d = harmonic(lap, f.separation_vertices, targets, n)
        cur = cur + d
        total += d
    return total, it  # the caller re-detects: pairs may remain after the iteration limit


# --------------------------------------------------------------------------------- apply + verify
@dataclass
class CorrectiveOutcome:
    positions: np.ndarray
    report: dict
    timings_s: dict = field(default_factory=dict)

    @property
    def failed(self) -> bool:
        return self.report["status"] in FAILED_STATUSES


def apply_profile(pos: np.ndarray, faces: np.ndarray, data: ProfileData, gates: dict[str, list[float]],
                  *, limit_m: float = MAX_TOTAL_DISPLACEMENT_M) -> CorrectiveOutcome:
    """Apply every field of the profile, verify the regions, run the reserve where needed, enforce the
    cumulative limit. `gates` maps field id -> gate values (from the backend)."""
    n = len(pos)
    faces = np.asarray(faces, dtype=np.int64)
    timings = {"corrective_apply": 0.0, "corrective_detect": 0.0, "corrective_reserve": 0.0}
    t0 = time.perf_counter()
    field_disp = np.zeros_like(pos)
    per_field = []
    for f in data.fields:
        d = field_displacement(f, gates[f.id], n)
        mag = np.zeros(n) if d is None else np.linalg.norm(d, axis=1)
        if d is not None:
            field_disp += d
        per_field.append({"id": f.id, "addresses": f.addresses, "gates": dict(zip(f.gate_bases, map(float, gates[f.id]))),
                          "active": d is not None, "max_displacement_mm": round(float(mag.max() * 1000), 4),
                          "vertices_moved_gt_0.01mm": int((mag > 1e-5).sum()), "data_sha256": f.sha256})
    corrected = pos + field_disp
    timings["corrective_apply"] = time.perf_counter() - t0

    regions = {f"{f.id}:{k}": v for f in data.fields for k, v in f.detect_regions.items()}
    t0 = time.perf_counter()
    before = summarize(detect(pos, faces, regions))
    after_field = detect(corrected, faces, regions)
    timings["corrective_detect"] = time.perf_counter() - t0

    reserve_disp = np.zeros_like(pos)
    reserve = {"method": RESERVE_METHOD, "used": False, "fields": {}}
    t0 = time.perf_counter()
    for f in data.fields:
        own = {f"{f.id}:{k}": v for k, v in f.detect_regions.items()}
        if any(len(after_field[k]["pairs"]) for k in own):
            d, it = separate(corrected + reserve_disp, faces, f, own)
            reserve_disp += d
            mag = np.linalg.norm(d, axis=1)
            reserve["used"] = True
            reserve["fields"][f.id] = {"iterations": it, "max_displacement_mm": round(float(mag.max() * 1000), 4),
                                       "vertices_moved_gt_0.01mm": int((mag > 1e-5).sum())}
    timings["corrective_reserve"] = time.perf_counter() - t0
    final_pos = corrected + reserve_disp
    t0 = time.perf_counter()
    final = detect(final_pos, faces, regions) if reserve["used"] else after_field
    timings["corrective_detect"] += time.perf_counter() - t0

    total = np.linalg.norm(field_disp + reserve_disp, axis=1)
    residual = sum(len(v["pairs"]) for v in final.values())
    if residual:
        status = STATUS_FAILED_RESIDUAL
    elif total.max() > limit_m:
        status = STATUS_FAILED_LIMIT
    else:
        status = STATUS_RESERVE if reserve["used"] else STATUS_CLEAN
    report = {
        "profile": data.profile,
        "manifest_sha256": data.manifest_sha256,
        "generator": data.manifest.get("generator"),
        "detector": DETECTOR_METHOD,
        "fields": per_field,
        "regions": {k: {"before": before[k], "after_fields": summarize({k: after_field[k]})[k],
                        "final": summarize({k: final[k]})[k]} for k in regions},
        "reserve": reserve,
        "total_max_displacement_mm": round(float(total.max() * 1000), 4),
        "limit_mm": limit_m * 1000,
        "limit_applies_to": "sum of field and reserve displacement per vertex",
        "status": status,
        "regional_approval": status not in FAILED_STATUSES,
        "note": "regional approval covers the corrected regions only; the full-mesh anatomical QC is reported "
                "separately (anatomy_qc, advisory)",
    }
    return CorrectiveOutcome(positions=final_pos, report=report, timings_s=timings)
