"""Spec -> backend -> QC -> GLB -> generation record."""

from __future__ import annotations

import datetime as _dt
import hashlib
import importlib.metadata as md
import json
import platform
import sys
import time
from pathlib import Path

from agi_forge.character_lab import qc
from agi_forge.character_lab.backends import get_backend
from agi_forge.character_lab.export_glb import write_glb
from agi_forge.character_lab.spec import CharacterSpec, canonical_dumps

RECORD_SCHEMA = "agi-forge.character-lab.generation-record"
RECORD_VERSION = "0.1.0"
# Fields that legitimately differ between identical runs.
VOLATILE_FIELDS = ("generated_at_utc", "timings_s", "output_dir")

LICENSE_SUMMARY = {
    "code": "anny (NAVER Corp.) Apache-2.0",
    "assets": "MakeHuman / MPFB2 assets bundled in anny/data/mpfb2, CC0-1.0",
    "excluded": "SMPL / SMPL-X topologies and anny 'noncommercial' download (blocked by adapter)",
    "manifest": "provenance/anny-0.6.2.manifest.json",
}


class GenerationError(RuntimeError):
    def __init__(self, message: str, record: dict):
        super().__init__(message)
        self.record = record


def _versions() -> dict:
    out = {"python": sys.version.split()[0], "platform": platform.platform()}
    for dist in ("agi-forge", "anny", "torch", "numpy", "pygltflib", "trimesh", "roma", "warp-lang"):
        try:
            out[dist] = md.version(dist)
        except md.PackageNotFoundError:
            out[dist] = None
    return out


def generate(spec: CharacterSpec, out_dir: str | Path) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    backend = get_backend(spec.backend.name)
    result = backend.generate(spec.backend, spec.body, spec.pose)
    mesh = result.mesh

    record = {
        "schema": RECORD_SCHEMA,
        "schema_version": RECORD_VERSION,
        "character_id": spec.character_id,
        "spec": spec.to_json_dict(),
        "spec_sha256": spec.sha256(),
        "seed_usage": {
            "seed": spec.to_json_dict()["seed"],
            "streams_consumed": [],
            "note": "v0.1A realizes explicit parameters only; no random stream is consumed.",
        },
        "backend": {
            "name": backend.name,
            "resolved_parameters": result.resolved_parameters,
            "environment": result.environment,
        },
        "environment": _versions(),
        "mesh": {
            "vertex_count": mesh.vertex_count,
            "triangle_count": mesh.triangle_count,
            "geometry_sha256": mesh.geometry_sha256(),
            "coordinate_system": {"up": "+Y", "forward": "+Z", "handedness": "right", "units": "m", "origin": "floor, X=0 sagittal plane"},
            **mesh.info,
        },
        "licenses": LICENSE_SUMMARY,
        "output_dir": str(out_dir),
        "generated_at_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
    }
    geo_checks = qc.geometry_checks(mesh)
    record["qc"] = {"geometry": geo_checks}
    timings = dict(result.timings_s)
    if not qc.all_ok(geo_checks):
        record["timings_s"] = timings
        _write_record(out_dir, record)
        raise GenerationError("geometry QC failed; GLB not written", record)

    t0 = time.perf_counter()
    glb_path = out_dir / f"{spec.character_id}.glb"
    write_glb(
        glb_path,
        mesh,
        name=spec.character_id,
        generator=f"agi-forge {md.version('agi-forge')} character-lab (anny {result.environment['anny']})",
        copyright="Generated with Anny (Apache-2.0, NAVER Corp.) from MakeHuman/MPFB2 assets (CC0-1.0)",
        extras={
            "agi_forge": {
                "record_schema": RECORD_SCHEMA,
                "character_id": spec.character_id,
                "spec_sha256": record["spec_sha256"],
                "geometry_sha256": record["mesh"]["geometry_sha256"],
                "seed": record["seed_usage"]["seed"],
            }
        },
    )
    timings["export_glb"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    glb_checks = qc.glb_checks(glb_path, mesh)
    timings["qc_glb"] = time.perf_counter() - t0
    record["qc"]["glb"] = glb_checks
    record["glb"] = {
        "file": glb_path.name,
        "bytes": glb_path.stat().st_size,
        "sha256": hashlib.sha256(glb_path.read_bytes()).hexdigest(),
    }
    timings["generate_total_in_process"] = time.perf_counter() - t_start
    record["timings_s"] = {k: round(v, 4) for k, v in timings.items()}
    _write_record(out_dir, record)
    if not qc.all_ok(glb_checks):
        raise GenerationError("GLB QC failed", record)
    return record


def _write_record(out_dir: Path, record: dict) -> Path:
    path = out_dir / f"{record['character_id']}.record.json"
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return path


def canonical_record(record: dict) -> dict:
    return {k: v for k, v in record.items() if k not in VOLATILE_FIELDS}


def compare_records(a: dict, b: dict) -> dict:
    """Compare two generation records for reproducibility."""
    ca, cb = canonical_record(a), canonical_record(b)
    diffs = sorted(k for k in set(ca) | set(cb) if canonical_dumps(ca.get(k)) != canonical_dumps(cb.get(k)))
    return {
        "same_spec": a["spec_sha256"] == b["spec_sha256"],
        "same_geometry": a["mesh"]["geometry_sha256"] == b["mesh"]["geometry_sha256"],
        "same_glb_bytes": a.get("glb", {}).get("sha256") == b.get("glb", {}).get("sha256"),
        "same_canonical_record": not diffs,
        "differing_fields": diffs,
    }
