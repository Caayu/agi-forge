"""agi-forge command line.

  agi-forge character generate SPEC.json [--out DIR] [--preview] [--uv-checker]
  agi-forge character batch SPEC.json|DIR ... [--out DIR] [--preview]
  agi-forge character fit GOAL.json|DIR ... [--out DIR] [--preview] [--export-outside-tolerance]
  agi-forge character validate FILE.glb
  agi-forge character preview FILE.glb [--png OUT.png]
  agi-forge character compare A.record.json B.record.json
  agi-forge character build BUILD.json | --spec ANATOMY.json --appearance APPEARANCE.json
                            [--profile preview|final] [--out DIR] [--cache DIR] [--force STAGE ...]
                            [--until STAGE] [--render [VIEWS]] [--workers N]
  agi-forge character plan  (same selection options): what would run, what comes from the cache, and why
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path


def _print_checks(checks: list[dict]) -> None:
    for c in checks:
        print(f"  [{'ok' if c['ok'] else 'FAIL'}] {c['name']}: {c['value']} (expected {c['expected']})")


def cmd_generate(args) -> int:
    from agi_forge.character_lab.generate import GenerationError, generate
    from agi_forge.character_lab.morphology import MorphologyNotRealizable
    from agi_forge.character_lab.spec import SpecError, load_spec

    try:
        spec = load_spec(args.spec)
    except SpecError as e:
        print(f"invalid spec: {e}", file=sys.stderr)
        return 2
    out = Path(args.out) if args.out else Path("out") / spec.character_id
    try:
        record = generate(spec, out, uv_checker=args.uv_checker)
    except MorphologyNotRealizable as e:
        print(f"not realizable (no geometry generated): {e}", file=sys.stderr)
        return 1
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
    from agi_forge.character_lab.morphology import MorphologyNotRealizable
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

    try:
        batch = generate_batch(specs, out, uv_checker=args.uv_checker, on_record=on_record)
    except MorphologyNotRealizable as e:
        print(f"not realizable (no geometry generated): {e}", file=sys.stderr)
        return 1
    print(f"batch      {out / 'batch.record.json'} ({len(specs)} characters, {len(batch['failures'])} failed)")
    print(f"timings_s  in-process {batch['timings_s']['batch_total_in_process']:.2f}, "
          f"process wall incl. imports {time.perf_counter() - t_proc:.2f}")
    return 0 if not batch["failures"] else 1


def cmd_fit(args) -> int:
    """Exit codes: 0 every goal within tolerance with its GLB written; 1 a fit ran but did not meet tolerance or
    the export criteria; 2 invalid input (nothing is run)."""
    from agi_forge.character_lab.anthropometry_goal import GoalError, load_goal
    from agi_forge.character_lab.fit import fit

    files = _collect_specs(args.goals)
    goals = []
    for f in files:
        try:
            goals.append(load_goal(f))
        except (GoalError, OSError) as e:
            print(f"status     invalid_input: {f}: {e}", file=sys.stderr)
            return 2
    if not goals:
        print("status     invalid_input: no goal files given", file=sys.stderr)
        return 2
    ids = [g.character_id for g in goals]
    if len(set(ids)) != len(ids):
        print(f"status     invalid_input: duplicate character_id {sorted({i for i in ids if ids.count(i) > 1})}", file=sys.stderr)
        return 2
    single = len(files) == 1 and not Path(args.goals[0]).is_dir()
    code = 0
    for goal in goals:  # one process: the backend model is loaded once for all goals
        if single:
            out = Path(args.out) if args.out else Path("out") / goal.character_id
        else:
            out = (Path(args.out) if args.out else Path("out") / "fit") / goal.character_id
        report = fit(goal, out, export_outside_tolerance=args.export_outside_tolerance)
        code = max(code, _print_fit(report, out, args.preview))
    return code


def _print_fit(report: dict, out: Path, preview: bool) -> int:
    cid = report["character_id"]
    st, conv = report["status"], report["convergence"]
    print(f"character  {report['character_id']}")
    print(f"status     numeric {st['numeric']} | anatomy {st['anatomy']} | export {st['export']} | "
          f"artistic review {st['artistic_review']}")
    print(f"           {st['numeric_meaning']}")
    print(f"solver     {st['termination']}: {st['termination_detail']}")
    print(f"           {conv['evaluations']} evaluations (limit {conv['max_evaluations']}), start {conv['chosen_start']}, "
          f"{report['timings_s']['solve_total']:.2f} s, {report['timings_s']['evaluation_mean_after_first'] * 1000:.1f} ms per evaluation")
    fixed, locked = report["parameters"]["fixed"], report["parameters"]["locked"]
    print(f"fixed      age_years {fixed['age_years']:g}, sex_morph {fixed['sex_morph']:g}"
          + "".join(f", {k} {v:g} (locked)" for k, v in locked.items()))
    print("fitted     " + ", ".join(f"{k} {v:.6f}" for k, v in report["parameters"]["fitted"].items()))
    print(f"{'measurement':36s} {'requested':>11s} {'achieved':>11s} {'error':>10s} {'rel':>8s} {'tol':>8s}  unit  ok")
    for r in report["measurements"]:
        if r["achieved"] is None:
            print(f"{r['name']:36s} {r['requested']:11.4f} {'unavailable':>11s} {'-':>10s} {'-':>8s} {r['tolerance']:8.4f}  {r['unit']:4s}  NO")
        else:
            print(f"{r['name']:36s} {r['requested']:11.4f} {r['achieved']:11.4f} {r['error']:+10.4f} "
                  f"{r['relative_error'] * 100:7.3f}% {r['tolerance']:8.4f}  {r['unit']:4s}  {'yes' if r['within_tolerance'] else 'NO'}")
    an = report["anatomy"]
    print(f"anatomy    {an['status']} (advisory; not an artistic approval)")
    for c in an["geometry_qc_failed"]:
        print(f"  [FAIL] {c['name']}: {c['value']} (expected {c['expected']})")
    for fnd in an["findings"]:
        print(f"  {fnd['classification']:26s} {fnd['area']} ({fnd['triangle_pairs']} triangle pairs, {fnd['backlog']})")
    for hint in report["diagnostics"]:
        print(f"note       {hint}")
    ex = report["export"]
    if ex["glb_written"]:
        print(f"glb        {out / ex['glb']['file']} ({ex['glb']['bytes']} bytes, sha256 {ex['glb']['sha256']})")
        if preview:
            from agi_forge.character_lab.preview import render_glb

            png = render_glb(out / ex["glb"]["file"], out / f"{cid}.preview.png",
                             title=f"{cid} - fitted from measurements, software preview")
            print(f"preview    {png}")
    else:
        print(f"glb        not written: {ex['reason']}")
    print(f"spec       {out / report['resolved_spec_file']}")
    print(f"report     {out / (cid + '.fit.json')}", flush=True)
    print()
    return 0 if st["numeric"] == "within_tolerance" and ex["glb_written"] else 1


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


def cmd_migrate(args) -> int:
    """Explicit spec migration. Exit codes: 0 written, 2 invalid input or refused migration."""
    from agi_forge.character_lab.spec import SpecError, load_spec, migrate_spec

    try:
        spec = load_spec(args.spec)
        migrated, report = migrate_spec(spec, args.to, corrective_profile=args.corrective_profile)
    except SpecError as e:
        print(f"invalid input: {e}", file=sys.stderr)
        return 2
    text = json.dumps(migrated.to_json_dict(), indent=2, ensure_ascii=False) + "\n"
    if args.out:
        out = Path(args.out)
        if out.resolve() == Path(args.spec).resolve():
            print("invalid input: --out must differ from the source spec (sources are never overwritten)",
                  file=sys.stderr)
            return 2
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8", newline="\n")
        print(f"spec       {out}")
    else:
        sys.stdout.write(text)
    print(json.dumps(report, indent=2), file=sys.stderr)
    return 0


# ------------------------------------------------------------------------------------ character pipeline
def _pipeline_builder(args, log_fn=None):
    from agi_forge.character_lab.pipeline.build_spec import from_specs, load_build
    from agi_forge.character_lab.pipeline.graph import Environment
    from agi_forge.character_lab.pipeline.profiles import get_profile
    from agi_forge.character_lab.pipeline.runner import Builder
    from agi_forge.character_lab.pipeline.store import Store

    if args.build_spec:
        build = load_build(args.build_spec)
    elif args.spec and args.appearance:
        build = from_specs(args.spec, args.appearance, args.character_id, args.seed)
    else:
        raise SystemExit("give a build spec (BUILD.json) or --spec ANATOMY.json --appearance APPEARANCE.json")
    profile = get_profile(args.profile)
    out = Path(args.out) if args.out else Path("out") / "characters" / build.character_id / profile.name
    cache = Path(args.cache or os.environ.get("AGI_FORGE_CACHE", "out/.forge-cache"))
    env = Environment()
    if args.workers:
        env.workers = args.workers
    force = tuple(x for f in (args.force or []) for x in f.split(",") if x)
    log_fn = log_fn or (lambda line: print(line, flush=True))  # flushed: progress visible when redirected
    return Builder(build, profile, out, Store(cache, verify=args.verify), env, force=force, render=args.render,
                   until=args.until, log_fn=log_fn)


def _low_priority() -> None:
    """Long bakes run below normal priority so the desktop stays responsive (children inherit it)."""
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    else:
        try:
            os.nice(5)
        except OSError:
            pass


def cmd_plan(args) -> int:
    from agi_forge.character_lab.pipeline.build_spec import BuildSpecError

    try:
        b = _pipeline_builder(args)
    except (BuildSpecError, ValueError, RuntimeError) as e:
        print(f"invalid build: {e}", file=sys.stderr)
        return 2
    bs = b.build
    print(f"character  {bs.character_id}  (seed {bs.seed_str} from {bs.seed_source})")
    print(f"profile    {b.profile.name}: skin {b.profile.skin_texture_size(bs.appearance)} px, garments base "
          f"{b.profile.garment_base} px, export textures <= {b.profile.export_texture_max} px, variants "
          f"{', '.join(b.profile.variants(bs.export_variants))}")
    print(f"presets    {bs.presets} | rig {bs.rig_profile} | animations {bs.animation_set}")
    print(f"out        {b.out}")
    print(f"cache      {b.store.root}")
    usage = {}
    for path, kind, _ in bs.appearance_usage():
        usage.setdefault(kind, []).append(path)
    for kind in ("consumed", "checked", "ignored", "descriptive", "unknown"):
        if usage.get(kind):
            print(f"appearance {kind:11s} {', '.join(usage[kind])}")
    print()
    print(f"{'stage':30s} {'status':8s} reason")
    for st in b.plan():
        print(f"{st.name:30s} {st.status.upper():8s} {st.reason}")
    return 0


def cmd_build(args) -> int:
    from agi_forge.character_lab.pipeline.build_spec import BuildSpecError
    from agi_forge.character_lab.pipeline.runner import BuildFailed, OutputMismatch
    from agi_forge.character_lab.pipeline.store import OutputBusy

    try:
        b = _pipeline_builder(args)
    except (BuildSpecError, ValueError, OutputMismatch) as e:
        print(f"invalid build: {e}", file=sys.stderr)
        return 2
    if not args.normal_priority:
        _low_priority()
    try:
        b.run()
    except OutputBusy as e:
        print(f"refused: {e}", file=sys.stderr)
        return 3
    except BuildFailed as e:
        print(f"build failed: {e}", file=sys.stderr)
        return 1
    return 0


def _add_pipeline_args(p) -> None:
    p.add_argument("build_spec", nargs="?", help="character build spec (agi-forge.character-lab.character-build)")
    p.add_argument("--spec", help="anatomy spec (instead of a build spec)")
    p.add_argument("--appearance", help="appearance spec (with --spec)")
    p.add_argument("--character-id", help="with --spec/--appearance (default: the appearance's character_id)")
    p.add_argument("--seed", help="with --spec/--appearance: override the appearance seed (decimal string)")
    p.add_argument("--profile", default="final", choices=("preview", "final"))
    p.add_argument("--out", help="output directory (default: out/characters/<id>/<profile>)")
    p.add_argument("--cache", help="stage cache root (default: $AGI_FORGE_CACHE or out/.forge-cache)")
    p.add_argument("--force", action="append", help="rebuild these stages even if cached (name or prefix, e.g. "
                                                     "skin, garment_texture, export.engine); repeatable")
    p.add_argument("--until", help="stop after this stage (and what it needs), e.g. assemble")
    p.add_argument("--render", nargs="?", const="default",
                   help="also render the bundle in Blender (the profile's view set, or a named one)")
    p.add_argument("--workers", type=int, help="processes for the texture bakes (default: cores - 2, max 14)")
    p.add_argument("--verify", default="hash", choices=("hash", "size"),
                   help="cache entry verification: SHA-256 of every file (default) or sizes only")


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

    p = ch.add_parser("build", help="build a dressed, textured, rigged character through the cached pipeline")
    _add_pipeline_args(p)
    p.add_argument("--normal-priority", action="store_true", help="do not lower the process priority")
    p.set_defaults(func=cmd_build)

    p = ch.add_parser("plan", help="show which pipeline stages would run or come from the cache, and why")
    _add_pipeline_args(p)
    p.set_defaults(func=cmd_plan)

    p = ch.add_parser("batch", help="generate several characters in one process (model loaded once)")
    p.add_argument("specs", nargs="+", help="spec files and/or directories of *.json specs")
    p.add_argument("--out", help="output root (default: out/batch); one subdirectory per character")
    p.add_argument("--preview", action="store_true", help="also render a PNG preview per character")
    p.add_argument("--uv-checker", action="store_true",
                   help="also write <id>.uv-checker.glb with a diagnostic checker texture (needs export.texcoords)")
    p.set_defaults(func=cmd_batch)

    p = ch.add_parser("fit", help="fit body controls to requested measurements (A2B) and generate the character")
    p.add_argument("goals", nargs="+", help="anthropometry goal JSON files and/or directories of *.json goals "
                                              "(schema agi-forge.character-lab.anthropometry-goal)")
    p.add_argument("--out", help="output directory for one goal file (default: out/<character_id>); with several goals "
                                 "or a directory, the root that gets one subdirectory per character (default: out/fit)")
    p.add_argument("--preview", action="store_true", help="also render a PNG preview of the exported GLB")
    p.add_argument("--export-outside-tolerance", action="store_true",
                   help="write the GLB even when the measurements are not within tolerance (the report still says so)")
    p.set_defaults(func=cmd_fit)

    p = ch.add_parser("migrate", help="explicitly migrate a 0.1.0/0.2.0 spec to 0.3.0 (report on stderr)")
    p.add_argument("spec")
    p.add_argument("--to", default="0.3.0", help="target schema version (only 0.3.0)")
    p.add_argument("--corrective-profile", default="none",
                   help="corrective profile of the migrated spec; anything but 'none' changes the geometry")
    p.add_argument("--out", help="write the migrated spec here (default: stdout); never the source file")
    p.set_defaults(func=cmd_migrate)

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
