"""Build provenance/anny-<version>.manifest.json.

Runs one generation with an EMPTY Anny cache (cold build from bundled assets)
under a Python audit hook, records which files inside the installed `anny`
package were opened, hashes every bundled data file, and attaches the license
that applies to each data subtree (per the anny README / bundled LICENSE files).

Usage: python tools/build_provenance_manifest.py SPEC.json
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

# Longest prefix wins. Source: anny 0.6.2 README "License" section + bundled LICENSE files.
LICENSE_BY_PREFIX = {
    "": ("Apache-2.0", "NAVER Corp. (anny package; README declares code Apache-2.0, data not otherwise listed is shipped in the same Apache-2.0 wheel)"),
    "data/mpfb2/": ("CC0-1.0", "MakeHuman / MPFB2 assets adapted by NAVER; data/mpfb2/LICENSE.md"),
    "data/faceunits01/": ("CC0-1.0", "Face Units asset pack by Mika Suominen (per anny README)"),
    "data/soma/": ("Apache-2.0", "adapted from NVlabs SOMA-X (per anny README)"),
}


def license_for(rel: str) -> tuple[str, str]:
    best = max((p for p in LICENSE_BY_PREFIX if rel.startswith(p)), key=len)
    return LICENSE_BY_PREFIX[best]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(spec_path: str) -> int:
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

    spec = load_spec(spec_path)
    sys.addaudithook(hook)
    t0 = time.perf_counter()
    out = Path(tempfile.mkdtemp(prefix="agi-forge-cold-out-"))
    tracing[0] = True
    record = generate(spec, out)
    tracing[0] = False  # audit hooks cannot be removed; stop recording before hashing
    cold_s = time.perf_counter() - t0

    data_files = sorted(p for p in (root / "data").rglob("*") if p.is_file())
    files = []
    for p in data_files:
        rel = p.relative_to(root).as_posix()
        lic, src = license_for(rel)
        files.append({"path": rel, "bytes": p.stat().st_size, "sha256": sha256(p), "license": lic,
                      "source": src, "read_during_cold_generation": rel in opened})
    used = [f for f in files if f["read_during_cold_generation"]]
    agg = hashlib.sha256("".join(f"{f['path']}\0{f['sha256']}\n" for f in files).encode()).hexdigest()

    dist = md.distribution("anny")
    manifest = {
        "schema": "agi-forge.provenance.backend-manifest",
        "schema_version": "0.1.0",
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
        "cold_generation": {
            "spec": Path(spec_path).as_posix(),
            "geometry_sha256": record["mesh"]["geometry_sha256"],
            "glb_sha256": record["glb"]["sha256"],
            "wall_time_s_including_cold_cache_build": round(cold_s, 2),
            "trace_method": "sys.addaudithook 'open' events under the anny package root; files read by native code (e.g. safetensors) are not seen",
        },
        "data_files_total": len(files),
        "data_bytes_total": sum(f["bytes"] for f in files),
        "data_files_read_during_cold_generation": len(used),
        "licenses_of_files_read": sorted({f["license"] for f in used}),
        "data_tree_sha256": agg,
        "data_tree_sha256_method": "sha256 over sorted lines '<path>\\0<file sha256>\\n'",
        "files": files,
    }
    dst = REPO / "provenance" / f"anny-{dist.version}.manifest.json"
    dst.parent.mkdir(exist_ok=True)
    dst.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in manifest.items() if k != "files"}, indent=2))
    print("read files:", *[f"{f['license']:10s} {f['path']}" for f in used], sep="\n  ")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
