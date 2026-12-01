"""Compatibility wrapper (NPC-01C): the NPC-01 build now runs through the character pipeline.

    uv run python tools/npc01/build_ulfar.py [--out out/npc01/ulfar] [--size 4096|1024] [--stages ...]

The generation algorithms moved, unchanged, to agi_forge.character_lab.pipeline.steps; the stages are cached by
content (see docs/NPC-01C_CHARACTER_PIPELINE.md). This wrapper builds specs/npc/npc-01/npc-01.build.json up to the
assembly (--size 4096: final profile, 1024: preview profile) and links the bundle into --out with the legacy layout
(bundle.json, bundle_export.json, parts/, textures/), which tools/npc01/blender_ulfar.py reads as before.
`--stages` is accepted for old command lines; the pipeline decides what must run from the cache, and `--stages`
only limits how far it goes (body < ... < assemble/weights).

Preferred: uv run agi-forge character build specs/npc/npc-01/npc-01.build.json --profile final
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from agi_forge.character_lab.pipeline.build_spec import load_build  # noqa: E402
from agi_forge.character_lab.pipeline.profiles import get_profile  # noqa: E402
from agi_forge.character_lab.pipeline.runner import Builder  # noqa: E402
from agi_forge.character_lab.pipeline.store import Store, link_or_copy  # noqa: E402

BUILD = REPO / "specs" / "npc" / "npc-01" / "npc-01.build.json"
LEGACY_ORDER = {"body": "body", "skin": "skin", "hair": "hair", "garments": "garments",
                "garment_textures": "garment_texture.belt", "weights": "assemble", "assemble": "assemble"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "out" / "npc01" / "ulfar"))
    ap.add_argument("--size", type=int, default=4096)
    ap.add_argument("--stages", default="body,skin,hair,garments,garment_textures,assemble,weights")
    ap.add_argument("--cache", default=str(REPO / "out" / ".forge-cache"))
    a = ap.parse_args()
    profile = {4096: "final", 1024: "preview"}.get(a.size)
    if profile is None:
        ap.error("--size must be 4096 (final profile) or 1024 (preview profile)")
    wanted = [LEGACY_ORDER[s] for s in a.stages.split(",") if s]
    order = ["body", "garments", "hair", "garment_texture.belt", "skin", "assemble"]
    until = max(wanted, key=order.index)
    out = Path(a.out)
    print("build_ulfar.py is a compatibility wrapper: running the character pipeline "
          f"(profile {profile}, until {until})", flush=True)
    b = Builder(load_build(BUILD), get_profile(profile), out / "pipeline", Store(a.cache), until=until)
    b.run()
    bundle = out / "pipeline" / "bundle"
    if bundle.exists():
        for f in bundle.rglob("*"):
            if f.is_file():
                link_or_copy(f, out / f.relative_to(bundle))
        print(f"legacy bundle layout linked into {out}")


if __name__ == "__main__":
    main()
