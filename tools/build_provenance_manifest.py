"""Build provenance/anny-<version>.manifest.json.

Runs the given specs in ONE process with an EMPTY Anny cache (the first one
pays the cold build from bundled assets) under a Python audit hook, records
which files inside the installed `anny` package each spec caused to be opened,
hashes every bundled data file and attaches the license that applies to each
data subtree, separating licenses DECLARED by the anny README / bundled LICENSE
files from licenses only INFERRED from the wheel (pending NAVER confirmation).

Usage: python tools/build_provenance_manifest.py SPEC.json [SPEC.json ...]
v0.1B manifest: the v0.1A example spec plus every spec in specs/characters/v0.1B.
"""

from __future__ import annotations

import hashlib
import importlib.metadata as md
import json
import os
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

DECLARED = "declared"
INFERRED = "inferred_pending_naver_confirmation"
# Longest prefix wins. Source: anny 0.6.2 README "License" section + bundled LICENSE files.
LICENSE_BY_PREFIX = {
    "": ("Apache-2.0", INFERRED,
         "NAVER Corp. anny package. The README declares the CODE Apache-2.0 and lists licenses only for data/mpfb2, "
         "data/faceunits01 and data/soma; other data ships in the same Apache-2.0 wheel without its own statement"),
    "data/mpfb2/": ("CC0-1.0", DECLARED, "MakeHuman / MPFB2 assets adapted by NAVER; data/mpfb2/LICENSE.md and README"),
    "data/faceunits01/": ("CC0-1.0", DECLARED, "Face Units asset pack by Mika Suominen (anny README)"),
    "data/soma/": ("Apache-2.0", DECLARED, "adapted from NVlabs SOMA-X (anny README)"),
    "data/shape_calibration/": ("Apache-2.0", INFERRED,
                                "NAVER calibration tensors. anny.shape_distribution says the age mapping is handcrafted and "
                                "the distributions are calibrated to WHO height-for-age data; the terms of that upstream data "
                                "for derived parameters are not stated. Only morphological_age_mapping is used"),
    "data/keypoints/": ("Apache-2.0", INFERRED, "NAVER keypoint regression weights (COCO joint set); origin not documented"),
    "data/cached/": ("Apache-2.0", INFERRED, "NAVER precomputed model tensors"),
}


def license_for(rel: str) -> tuple[str, str, str]:
    best = max((p for p in LICENSE_BY_PREFIX if rel.startswith(p)), key=len)
    return LICENSE_BY_PREFIX[best]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(spec_paths: list[str]) -> int:
    cache = Path(tempfile.mkdtemp(prefix="agi-forge-cold-cache-"))
    os.environ["AGI_FORGE_CACHE_DIR"] = str(cache)
    opened: set[str] = set()
    tracing = [False]

    import anny  # noqa: E402  (import before hook: we only trace generation)

    root = Path(anny.__file__).resolve().parent

    def hook(event, args):
        if tracing[0] and event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
            try:
                p = Path(os.fsdecode(args[0])).resolve()
            except (OSError, ValueError):
                return
            if p.is_relative_to(root):
                opened.add(p.relative_to(root).as_posix())

    sys.path.insert(0, str(REPO / "src"))
    from agi_forge.character_lab.generate import generate
    from agi_forge.character_lab.spec import load_spec

    sys.addaudithook(hook)
    runs, read_by = [], {}
    for i, spec_path in enumerate(spec_paths):
        spec = load_spec(spec_path)
        out = Path(tempfile.mkdtemp(prefix="agi-forge-prov-out-"))
        opened.clear()
        t0 = time.perf_counter()
        tracing[0] = True
        record = generate(spec, out, uv_checker=spec.export.texcoords)
        tracing[0] = False  # audit hooks cannot be removed; stop recording before hashing
        for f in opened:
            read_by.setdefault(f, []).append(spec.character_id)
        runs.append({
            "spec": Path(spec_path).resolve().relative_to(REPO).as_posix(),
            "character_id": spec.character_id,
            "cache": "cold (empty cache, builds model data)" if i == 0 else "warm (same process, model cached)",
            "geometry_sha256": record["mesh"]["geometry_sha256"],
            "glb_sha256": record["glb"]["sha256"],
            "files_opened": len(opened),
            "wall_time_s": round(time.perf_counter() - t0, 2),
        })

    data_files = sorted(p for p in (root / "data").rglob("*") if p.is_file())
    files = []
    for p in data_files:
        rel = p.relative_to(root).as_posix()
        lic, status, src = license_for(rel)
        files.append({"path": rel, "bytes": p.stat().st_size, "sha256": sha256(p), "license": lic,
                      "license_status": status, "source": src,
                      "read_during_generation": rel in read_by, "read_by": sorted(read_by.get(rel, []))})
    used = [f for f in files if f["read_during_generation"]]
    agg = hashlib.sha256("".join(f"{f['path']}\0{f['sha256']}\n" for f in files).encode()).hexdigest()

    dist = md.distribution("anny")
    manifest = {
        "schema": "agi-forge.provenance.backend-manifest",
        "schema_version": "0.2.0",
        "backend": "anny",
        "distribution": {
            "name": "anny", "version": dist.version, "source": "https://pypi.org/project/anny/",
            "repository": "https://github.com/naver/anny",
            "wheel": "anny-0.6.2-py3-none-any.whl",
            "wheel_sha256": "bad70bdc2be0dfa9880d60129c3a1339678f08f493184f637dc2825c3e27b8d2",
            "wheel_sha256_source": "PyPI JSON API and uv.lock",
            "code_license": "Apache-2.0 (dist-info/licenses/LICENSE)",
        },
        "excluded_components": [
            {"name": "anny noncommercial.zip (anny2smpl / anny2smplx, SMPL / SMPL-X topologies)",
             "url": "https://download.europe.naverlabs.com/humans/Anny/noncommercial.zip",
             "reason": "non-commercial license; never downloaded; adapter blocks anny.paths.download_noncommercial_data"},
            {"name": "anny[smpl] extra (smplx, chumpy)", "reason": "SMPL-family, non-commercial; not installed"},
            {"name": "anny[examples] extra", "reason": "not needed; pulls py-soma-x and gradio"},
        ],
        "generations": runs,
        "trace_method": "sys.addaudithook 'open' events under the anny package root, per spec; files read by native "
                        "code (e.g. safetensors cache) are not seen",
        "data_files_total": len(files),
        "data_bytes_total": sum(f["bytes"] for f in files),
        "data_files_read_during_generation": len(used),
        "licenses_of_files_read": sorted({f["license"] for f in used}),
        "files_read_with_inferred_license": [f["path"] for f in used if f["license_status"] == INFERRED],
        "data_tree_sha256": agg,
        "data_tree_sha256_method": "sha256 over sorted lines '<path>\\0<file sha256>\\n'",
        "files": files,
    }
    dst = REPO / "provenance" / f"anny-{dist.version}.manifest.json"
    dst.parent.mkdir(exist_ok=True)
    dst.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in manifest.items() if k != "files"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
