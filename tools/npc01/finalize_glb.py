"""Compatibility wrapper: finalize and check an exported NPC-01 GLB (the rules live in
agi_forge.character_lab.pipeline.finalize; `agi-forge character build` runs them for every exported variant).

    uv run python tools/npc01/finalize_glb.py <in.glb> <out.glb> <build.json> [--report report.json]

`build.json` is the legacy NPC-01 build record (only body.geometry_sha256 is read); the spec hashes and the seed
come from specs/npc/npc-01/, as before.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from agi_forge.character_lab.pipeline.finalize import accessor, character_extras, check, finalize, trs  # noqa: E402,F401


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("build")
    ap.add_argument("--report")
    a = ap.parse_args()
    build = json.loads(Path(a.build).read_text())
    spec = REPO / "specs" / "npc" / "npc-01"
    extras = character_extras(
        "npc-01-ulfar",
        hashlib.sha256((spec / "npc-01.anatomy.json").read_bytes()).hexdigest(),
        hashlib.sha256((spec / "npc-01.appearance.json").read_bytes()).hexdigest(),
        build["body"]["geometry_sha256"],
        json.loads((spec / "npc-01.appearance.json").read_text())["seed"])
    finalize(Path(a.inp), Path(a.out), extras)
    rep = check(Path(a.out))
    print(json.dumps({k: v for k, v in rep.items() if k != "alpha_modes"}, indent=1))
    if a.report:
        Path(a.report).write_text(json.dumps(rep, indent=1))
    sys.exit(1 if rep["errors"] else 0)


if __name__ == "__main__":
    main()
