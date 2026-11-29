"""agi-forge command line.

  agi-forge character generate SPEC.json [--out DIR] [--preview] [--uv-checker]
  agi-forge character batch SPEC.json|DIR ... [--out DIR] [--preview]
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
        record = generate(spec, out, uv_checker=args.uv_checker)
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
    b2a = record.get("anthropometry", {}).get("measurements", {})
    if b2a:
        print("b2a (model geometry, rest A-pose; not calibrated anthropometry):")
        for name in ("stature", "body_volume", "waist_circumference_tape", "hip_circumference_tape", "shoulder_joint_breadth"):
            if name in b2a and b2a[name]["value"] is not None:
                print(f"  {name:28s} {b2a[name]['value']:.4f} {b2a[name]['unit']}")
    if args.preview:
        from agi_forge.character_lab.preview import render_glb

        t0 = time.perf_counter()
        png = render_glb(out / record["glb"]["file"], out / f"{spec.character_id}.preview.png",
                         title=f"{spec.character_id} — exported GLB, software preview")
        print(f"preview    {png} ({time.perf_counter() - t0:.2f} s)")
    print(f"timings_s  {json.dumps(record['timings_s'])}")
    return 0


def _collect_specs(paths: list[str]) -> list[Path]:
    files: list[Path] = []
    for p in map(Path, paths):
        files += sorted(p.glob("*.json")) if p.is_dir() else [p]
    return files


def cmd_batch(args) -> int:
    from agi_forge.character_lab.generate import generate_batch
    from agi_forge.character_lab.spec import SpecError, load_spec

    t_proc = time.perf_counter()
    specs = []
    for f in _collect_specs(args.specs):
        try:
            specs.append(load_spec(f))
        except SpecError as e:
            print(f"invalid spec {f}: {e}", file=sys.stderr)
            return 2
    if not specs:
        print("no specs given", file=sys.stderr)
        return 2
    out = Path(args.out) if args.out else Path("out") / "batch"

    def on_record(spec, rec, ok):
        status = "ok  " if ok else "FAIL"
        print(f"[{status}] {spec.character_id:32s} {rec['mesh']['geometry_sha256'][:12]}  "
              f"{rec['timings_s'].get('generate_total_in_process', float('nan')):.2f} s", flush=True)
        if ok and args.preview:
            from agi_forge.character_lab.preview import render_glb

            d = out / spec.character_id
            render_glb(d / rec["glb"]["file"], d / f"{spec.character_id}.preview.png",
                       title=f"{spec.character_id} — exported GLB, software preview")

    batch = generate_batch(specs, out, uv_checker=args.uv_checker, on_record=on_record)
    print(f"batch      {out / 'batch.record.json'} ({len(specs)} characters, {len(batch['failures'])} failed)")
    print(f"timings_s  in-process {batch['timings_s']['batch_total_in_process']:.2f}, "
          f"process wall incl. imports {time.perf_counter() - t_proc:.2f}")
    return 0 if not batch["failures"] else 1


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
    p.add_argument("--uv-checker", action="store_true",
                   help="also write <id>.uv-checker.glb with a diagnostic checker texture (needs export.texcoords)")
    p.set_defaults(func=cmd_generate)

    p = ch.add_parser("batch", help="generate several characters in one process (model loaded once)")
    p.add_argument("specs", nargs="+", help="spec files and/or directories of *.json specs")
    p.add_argument("--out", help="output root (default: out/batch); one subdirectory per character")
    p.add_argument("--preview", action="store_true", help="also render a PNG preview per character")
    p.add_argument("--uv-checker", action="store_true",
                   help="also write <id>.uv-checker.glb with a diagnostic checker texture (needs export.texcoords)")
    p.set_defaults(func=cmd_batch)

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
