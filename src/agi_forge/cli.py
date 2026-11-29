"""agi-forge command line.

  agi-forge character generate SPEC.json [--out DIR] [--preview]
  agi-forge character validate FILE.glb
  agi-forge character preview FILE.glb [--png OUT.png]
  agi-forge character compare A.record.json B.record.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


def _print_checks(checks: list[dict]) -> None:
    for c in checks:
        print(f"  [{'ok' if c['ok'] else 'FAIL'}] {c['name']}: {c['value']} (expected {c['expected']})")


def cmd_generate(args) -> int:
    from agi_forge.character_lab.generate import GenerationError, generate
    from agi_forge.character_lab.spec import SpecError, load_spec

    try:
        spec = load_spec(args.spec)
    except SpecError as e:
        print(f"invalid spec: {e}", file=sys.stderr)
        return 2
    out = Path(args.out) if args.out else Path("out") / spec.character_id
    try:
        record = generate(spec, out)
    except GenerationError as e:
        print(f"generation failed: {e}", file=sys.stderr)
        for group in e.record.get("qc", {}).values():
            _print_checks(group)
        return 1
    print(f"character  {record['character_id']}")
    print(f"glb        {out / record['glb']['file']} ({record['glb']['bytes']} bytes)")
    print(f"vertices   {record['mesh']['vertex_count']}, triangles {record['mesh']['triangle_count']}")
    print(f"geometry   sha256 {record['mesh']['geometry_sha256']}")
    print(f"glb        sha256 {record['glb']['sha256']}")
    for group, checks in record["qc"].items():
        print(f"qc {group}:")
        _print_checks(checks)
    if args.preview:
        from agi_forge.character_lab.preview import render_glb

        t0 = time.perf_counter()
        png = render_glb(out / record["glb"]["file"], out / f"{spec.character_id}.preview.png",
                         title=f"{spec.character_id} — exported GLB, software preview")
        print(f"preview    {png} ({time.perf_counter() - t0:.2f} s)")
    print(f"timings_s  {json.dumps(record['timings_s'])}")
    return 0


def cmd_validate(args) -> int:
    from agi_forge.character_lab import qc
    from agi_forge.character_lab.mesh import HumanMesh

    _, pos, _, idx = qc.read_glb_mesh(args.glb)
    checks = qc.glb_checks(args.glb) + qc.geometry_checks(HumanMesh(pos.copy(), idx.copy()))
    _print_checks(checks)
    return 0 if qc.all_ok(checks) else 1


def cmd_preview(args) -> int:
    from agi_forge.character_lab.preview import render_glb

    png = Path(args.png) if args.png else Path(args.glb).with_suffix(".preview.png")
    print(render_glb(args.glb, png))
    return 0


def cmd_compare(args) -> int:
    from agi_forge.character_lab.generate import compare_records

    a, b = (json.loads(Path(p).read_text(encoding="utf-8")) for p in (args.a, args.b))
    result = compare_records(a, b)
    print(json.dumps(result, indent=2))
    return 0 if result["same_geometry"] and result["same_canonical_record"] else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agi-forge")
    sub = parser.add_subparsers(dest="lab", required=True)
    ch = sub.add_parser("character", help="Character Lab").add_subparsers(dest="cmd", required=True)

    p = ch.add_parser("generate", help="generate a character GLB from a spec")
    p.add_argument("spec")
    p.add_argument("--out", help="output directory (default: out/<character_id>)")
    p.add_argument("--preview", action="store_true", help="also render a PNG preview of the exported GLB")
    p.set_defaults(func=cmd_generate)

    p = ch.add_parser("validate", help="validate a GLB file")
    p.add_argument("glb")
    p.set_defaults(func=cmd_validate)

    p = ch.add_parser("preview", help="render a PNG preview of a GLB file")
    p.add_argument("glb")
    p.add_argument("--png")
    p.set_defaults(func=cmd_preview)

    p = ch.add_parser("compare", help="compare two generation records")
    p.add_argument("a")
    p.add_argument("b")
    p.set_defaults(func=cmd_compare)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
