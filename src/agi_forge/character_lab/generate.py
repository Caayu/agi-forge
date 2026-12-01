"""Spec -> variation -> backend -> QC -> GLB -> generation record; single or batch."""

from __future__ import annotations

import datetime as _dt
import hashlib
import importlib.metadata as md
import json
import platform
import sys
import time
from pathlib import Path

from agi_forge.character_lab import anatomy_qc, anthropometry, correctives, morphology, morphology_qc, qc
from agi_forge.character_lab.backends import get_backend, get_morphology_adapter
from agi_forge.character_lab.export_glb import (
    EXPORT_PROFILE_STATIC,
    EXPORT_PROFILE_UV,
    split_for_export,
    uv_checker_png,
    write_glb,
)
from agi_forge.character_lab.morphology import MorphologyNotRealizable
from agi_forge.character_lab.spec import MORPHOLOGY_SCHEMA_VERSIONS, CharacterSpec, canonical_dumps
from agi_forge.character_lab.variation import apply_variation

RECORD_SCHEMA = "agi-forge.character-lab.generation-record"
RECORD_VERSION = "0.2.1"  # 0.2.1: anatomy_qc diagnosis r2 (structured findings); 0.2.0 kept in history
# Records of spec 0.3.0 add the `morphology` section (morphology.report); specs 0.1.0/0.2.0 keep 0.2.1.
RECORD_VERSION_MORPHOLOGY = "0.3.0"
# Records of spec 0.4.0: the 0.3.0 record plus the optional `ancestry` section (backend realization of body.ancestry).
RECORD_VERSION_ANCESTRY = "0.4.0"
BATCH_SCHEMA = "agi-forge.character-lab.batch-record"
BATCH_VERSION = "0.1.0"
# Fields that legitimately differ between identical runs.
VOLATILE_FIELDS = ("generated_at_utc", "timings_s", "output_dir")

LICENSE_SUMMARY = {
    "code": "anny (NAVER Corp.) Apache-2.0",
    "assets": "MakeHuman / MPFB2 assets bundled in anny/data/mpfb2, CC0-1.0",
    "naver_data_pending": "anny/data/cached, shape_calibration, keypoints: Apache-2.0 inferred from the wheel, "
                          "not confirmed by NAVER (see docs/LICENSING.md)",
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


def _seed_usage(spec: CharacterSpec, variation_report: dict | None) -> dict:
    seed = spec.to_json_dict()["seed"]
    if variation_report is None:  # spec 0.1.0
        return {"seed": seed, "streams_consumed": [],
                "note": "spec 0.1.0 realizes explicit parameters only; no random stream is consumed."}
    return {"seed": seed, "streams_consumed": variation_report["streams_consumed"],
            "body_variation": {k: variation_report[k] for k in ("method", "amplitude", "effective_body")}}


def morphology_plan(spec: CharacterSpec):
    """The adapter's plan for a spec 0.3.0 (None for older specs). Raises `MorphologyNotRealizable`
    if the backend adapter cannot realize the morphology or corrective profile."""
    if spec.schema_version not in MORPHOLOGY_SCHEMA_VERSIONS:
        return None
    plan = get_morphology_adapter(spec.backend.name).plan(spec.morphology, spec.corrective_profile)
    if not plan.realizable:
        raise MorphologyNotRealizable(
            f"{spec.character_id}: morphology/correctives not realizable by {plan.adapter} {plan.adapter_version}: "
            + "; ".join(plan.blockers), plan.blockers)
    return plan


def generate(spec: CharacterSpec, out_dir: str | Path, *, uv_checker: bool = False,
             skip_glb: str | None = None) -> dict:
    """Generate one character. The backend keeps its loaded model between calls in
    the same process, so calling this repeatedly (see `generate_batch`) pays the
    library import and model load only once.

    `skip_glb` (a reason) stops after measurements, anatomical QC and geometry QC: the
    record is written with `glb_skipped` and no GLB. Used by `fit` when a result does
    not meet its export criteria."""
    # Resolved before anything is written or the backend runs: a request the adapter
    # cannot realize produces no geometry and no files.
    plan = morphology_plan(spec)
    morph_section = None if plan is None else morphology.report(spec.morphology, spec.corrective_profile, plan)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    timings: dict[str, float] = {}

    if spec.schema_version == "0.1.0":
        body, variation_report = spec.body, None
    else:
        t0 = time.perf_counter()
        body, variation_report = apply_variation(spec.seed, spec.body, spec.body_variation)
        timings["variation"] = time.perf_counter() - t0
    if uv_checker and not spec.export.texcoords:
        raise ValueError("the UV checker GLB needs a spec with export.texcoords = true")

    backend = get_backend(spec.backend.name)
    if spec.schema_version in MORPHOLOGY_SCHEMA_VERSIONS:
        kw = {} if spec.ancestry is None else {"ancestry": spec.ancestry.normalized()}
        result = backend.generate(spec.backend, body, spec.pose, corrective_profile=spec.corrective_profile,
                                  morphology=plan.backend_parameters or None, **kw)
    else:
        result = backend.generate(spec.backend, body, spec.pose)  # 0.1.0/0.2.0: the call of v0.2A, unchanged
    if morph_section is not None and result.morphology is not None:
        morph_section["realization"] = result.morphology
    if morph_section is not None and result.correctives is not None:
        morph_section["correctives"]["applied"] = [f["id"] for f in result.correctives["fields"] if f["active"]]
        morph_section["correctives"]["verification"] = result.correctives
    timings.update(result.timings_s)
    mesh = result.mesh

    record = {
        "schema": RECORD_SCHEMA,
        "schema_version": (RECORD_VERSION if morph_section is None else
                           RECORD_VERSION_ANCESTRY if spec.schema_version == "0.4.0" else RECORD_VERSION_MORPHOLOGY),
        "character_id": spec.character_id,
        "spec": spec.to_json_dict(),
        "spec_sha256": spec.sha256(),
        "seed_usage": _seed_usage(spec, variation_report),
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
        **({"morphology": morph_section} if morph_section is not None else {}),
        **({"ancestry": result.ancestry} if result.ancestry is not None else {}),
        "output_dir": str(out_dir),
        "generated_at_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
    }
    t0 = time.perf_counter()
    record["anthropometry"] = anthropometry.measure(mesh, result.landmarks)
    timings["anthropometry"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    anatomy = anatomy_qc.analyze(mesh, result.landmarks)
    final_pairs = anatomy.pop("_pairs")
    record["anatomy_qc"] = anatomy
    timings["anatomy_qc"] = time.perf_counter() - t0
    geo_checks = qc.geometry_checks(mesh)
    record["qc"] = {"geometry": geo_checks}
    if result.correctives is not None:
        status = result.correctives["status"]
        record["qc"]["correctives"] = [{
            "name": "corrective_regional_verification", "ok": status not in correctives.FAILED_STATUSES,
            "value": status, "expected": f"{correctives.STATUS_CLEAN} or {correctives.STATUS_RESERVE}"}]
        if status in correctives.FAILED_STATUSES:  # never published as approved
            record["timings_s"] = {k: round(v, 4) for k, v in timings.items()}
            _write_record(out_dir, record)
            raise GenerationError(f"corrective verification failed ({status}); GLB not written", record)
    if result.morphology is not None:
        t0 = time.perf_counter()
        integ = morphology_qc.finish(result, final_pairs=final_pairs)
        timings["morphology_qc"] = time.perf_counter() - t0
        record["qc"]["morphology"] = [{
            "name": "morphology_integrity", "ok": integ["ok"],
            "value": {k: integ[k] for k in ("new_pairs_skin_or_other", "eyelid_depth_increase_mm", "new_folds",
                                            "new_needles", "area_ratio")},
            "expected": "0 new skin pairs, eyelid depth increase <= 0.3 mm, 0 new folds/needles, area ratio 0.25-4"}]
        if not integ["ok"]:  # never published as approved
            record["timings_s"] = {k: round(v, 4) for k, v in timings.items()}
            _write_record(out_dir, record)
            raise GenerationError("morphology integrity check failed; GLB not written", record)
    if not qc.all_ok(geo_checks):
        record["timings_s"] = {k: round(v, 4) for k, v in timings.items()}
        _write_record(out_dir, record)
        raise GenerationError("geometry QC failed; GLB not written", record)
    if skip_glb is not None:
        record["glb_skipped"] = skip_glb
        timings["generate_total_in_process"] = time.perf_counter() - t_start
        record["timings_s"] = {k: round(v, 4) for k, v in timings.items()}
        _write_record(out_dir, record)
        return record

    t0 = time.perf_counter()
    glb_path = out_dir / f"{spec.character_id}.glb"
    extras = {
        "agi_forge": {
            "record_schema": RECORD_SCHEMA,
            "character_id": spec.character_id,
            "spec_sha256": record["spec_sha256"],
            "geometry_sha256": record["mesh"]["geometry_sha256"],
            "seed": record["seed_usage"]["seed"],
        }
    }
    common = dict(
        name=spec.character_id,
        generator=f"agi-forge {md.version('agi-forge')} character-lab (anny {result.environment['anny']})",
        copyright="Generated with Anny (Apache-2.0, NAVER Corp.) from MakeHuman/MPFB2 assets (CC0-1.0)",
    )
    exp = None
    if spec.export.texcoords:
        exp = split_for_export(mesh)
        extras["agi_forge"].update({
            "export_profile": EXPORT_PROFILE_UV,
            "texcoord_sha256": mesh.texcoord_sha256(),
            "export_vertex_count": exp.vertex_count,
            "geometric_vertex_count": mesh.vertex_count,
            "export_to_geometric_map_sha256": exp.source_map_sha256(),
        })
    write_glb(glb_path, mesh, export=exp, extras=extras, **common)
    timings["export_glb"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    glb_checks = qc.glb_checks(glb_path, mesh, export=exp)
    timings["qc_glb"] = time.perf_counter() - t0
    record["qc"]["glb"] = glb_checks
    all_checks = list(glb_checks)
    record["mesh"]["export"] = {
        "profile": EXPORT_PROFILE_UV if exp is not None else EXPORT_PROFILE_STATIC,
        "attributes": ["POSITION", "NORMAL", "TEXCOORD_0"] if exp is not None else ["POSITION", "NORMAL"],
        "geometric_vertex_count": mesh.vertex_count,
        "export_vertex_count": exp.vertex_count if exp is not None else mesh.vertex_count,
    }
    if exp is not None:
        t0 = time.perf_counter()
        uv_checks, uv_report = qc.uv_checks(glb_path, mesh)
        timings["qc_uv"] = time.perf_counter() - t0
        record["qc"]["uv"] = uv_checks
        all_checks += uv_checks
        record["mesh"]["export"].update({
            "texcoord_count_source": int(len(mesh.texcoords)),
            "texcoord_sha256": mesh.texcoord_sha256(),
            "export_to_geometric_map_sha256": exp.source_map_sha256(),
            "texcoord_convention": "glTF: origin top-left, t = 1 - v_obj",
            "uv_report": uv_report,
        })
    record["glb"] = {
        "file": glb_path.name,
        "bytes": glb_path.stat().st_size,
        "sha256": hashlib.sha256(glb_path.read_bytes()).hexdigest(),
    }
    if uv_checker:
        t0 = time.perf_counter()
        png = uv_checker_png()
        chk_path = out_dir / f"{spec.character_id}.uv-checker.glb"
        chk_extras = {"agi_forge": {**extras["agi_forge"], "diagnostic": "UV checker texture; not the character's appearance"}}
        write_glb(chk_path, mesh, export=exp, texture_png=png, extras=chk_extras, **common)
        chk = qc.glb_checks(chk_path, mesh, export=exp)
        record["qc"]["uv_checker_glb"] = chk
        all_checks += chk
        record["uv_checker_glb"] = {
            "file": chk_path.name, "bytes": chk_path.stat().st_size,
            "sha256": hashlib.sha256(chk_path.read_bytes()).hexdigest(),
            "texture": {"mime": "image/png", "size": 1024, "cells": 16, "sha256": hashlib.sha256(png).hexdigest(),
                        "purpose": "diagnostic only: stretch, seams, orientation, mirroring"},
        }
        timings["uv_checker_glb"] = time.perf_counter() - t0
    timings["generate_total_in_process"] = time.perf_counter() - t_start
    record["timings_s"] = {k: round(v, 4) for k, v in timings.items()}
    _write_record(out_dir, record)
    if not qc.all_ok(all_checks):
        raise GenerationError("GLB QC failed", record)
    return record


def generate_batch(specs: list[CharacterSpec], out_root: str | Path, *, uv_checker: bool = False,
                   on_record=None) -> dict:
    """Generate several characters in one process, reusing the loaded backend model.

    Each character goes to `out_root/<character_id>/` with its own GLB and record,
    identical to what `generate` writes for it alone. Returns a batch record with
    per-character summaries and the one-time vs per-character costs.
    """
    out_root = Path(out_root)
    ids = [s.character_id for s in specs]
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate character_id in batch: {sorted({i for i in ids if ids.count(i) > 1})}")
    for spec in specs:  # refuse the whole batch up front rather than stopping half-way
        morphology_plan(spec)
    t_batch = time.perf_counter()
    entries, failures = [], []
    for spec in specs:
        t0 = time.perf_counter()
        try:
            rec = generate(spec, out_root / spec.character_id, uv_checker=uv_checker)
            ok, err = True, None
        except GenerationError as e:
            rec, ok, err = e.record, False, str(e)
            failures.append(spec.character_id)
        wall = time.perf_counter() - t0
        entries.append({
            "character_id": spec.character_id,
            "ok": ok,
            "error": err,
            "spec_sha256": rec["spec_sha256"],
            "geometry_sha256": rec["mesh"]["geometry_sha256"],
            "glb_sha256": rec.get("glb", {}).get("sha256"),
            "record": f"{spec.character_id}/{spec.character_id}.record.json",
            "wall_s": round(wall, 4),
            "backend_import_and_check_s": rec["timings_s"].get("import_and_check"),
            "backend_model_load_s": rec["timings_s"].get("model_load"),
            "forward_s": rec["timings_s"].get("forward"),
        })
        if on_record is not None:
            on_record(spec, rec, ok)
    batch = {
        "schema": BATCH_SCHEMA,
        "schema_version": BATCH_VERSION,
        "characters": entries,
        "failures": failures,
        "model_reuse": "one process; backend model and keypoint regressor cached after the first character",
        "environment": _versions(),
        "generated_at_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "timings_s": {"batch_total_in_process": round(time.perf_counter() - t_batch, 4)},
    }
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "batch.record.json").write_text(json.dumps(batch, indent=2, ensure_ascii=False) + "\n",
                                                encoding="utf-8", newline="\n")
    return batch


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
