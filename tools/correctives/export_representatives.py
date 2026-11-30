"""Representative corrected characters (v0.2B B1): specs 0.3.0 + GLBs + records.

  uv run python tools/correctives/export_representatives.py [OUT_DIR]

Writes specs/characters/v0.2B/<id>.json (explicit migration of an existing spec with
corrective profile agi-forge.correctives.v1, character_id suffixed with "-cv1" so the
assets never collide with the historical ones) and generates each into
OUT_DIR/<id>/ (default artifacts/v0.2B/correctives/glb).
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from agi_forge.character_lab.generate import generate  # noqa: E402
from agi_forge.character_lab.morphology import CORRECTIVE_PROFILE_V1  # noqa: E402
from agi_forge.character_lab.spec import load_spec, migrate_spec  # noqa: E402

SOURCES = [
    "specs/characters/v0.1B/cl-b05-m79-short-slight.json",
    "specs/characters/v0.1B/variants/cl-b05-m79-short-slight-h024.json",
    "specs/characters/v0.1B/cl-b04-f36-athletic.json",
    "artifacts/v0.2A/fits/authored/cl-c03-x41-measured/cl-c03-x41-measured.spec.json",
]


def main(out_dir: str | None = None) -> int:
    out = Path(out_dir) if out_dir else REPO / "artifacts/v0.2B/correctives/glb"
    spec_dir = REPO / "specs/characters/v0.2B"
    spec_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for src in SOURCES:
        spec, rep = migrate_spec(load_spec(REPO / src), corrective_profile=CORRECTIVE_PROFILE_V1)
        spec = replace(spec, character_id=f"{spec.character_id}-cv1")
        (spec_dir / f"{spec.character_id}.json").write_text(json.dumps(spec.to_json_dict(), indent=2) + "\n",
                                                             encoding="utf-8", newline="\n")
        rec = generate(spec, out / spec.character_id)
        v = rec["morphology"]["correctives"]["verification"]
        summary[spec.character_id] = {
            "source": src, "geometry_sha256": rec["mesh"]["geometry_sha256"], "glb_sha256": rec["glb"]["sha256"],
            "status": v["status"], "applied": rec["morphology"]["correctives"]["applied"],
            "regions": {k: (x["before"]["pairs"], x["final"]["pairs"]) for k, x in v["regions"].items()},
            "total_max_displacement_mm": v["total_max_displacement_mm"],
            "anatomy_qc_by_kind": rec["anatomy_qc"]["self_intersections_by_kind"],
        }
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else None))
