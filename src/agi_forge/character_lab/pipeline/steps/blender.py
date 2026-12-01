"""Blender stages: `export.<variant>` (armature, skin, UAL retarget, glTF export, then finalize and checks) and
`render.<views>` (Cycles renders of the bundle). Blender runs tools/npc01/blender_ulfar.py on the assembled bundle;
its full output is kept in logs/, and only the lines that measure real progress are relayed."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from agi_forge.character_lab.pipeline.files import write_json

REPO = Path(__file__).resolve().parents[5]
BLENDER_SCRIPT = "tools/npc01/blender_ulfar.py"
WATCH = ("CLIP", "SKIN", "EXPORTED", "RENDERED", "POSED")


def run_blender(ctx, args: list[str], log_name: str) -> None:
    cmd = [ctx.env.blender, "-b", "--factory-startup", "--python", str(REPO / BLENDER_SCRIPT), "--", *args]
    log_path = ctx.out / "logs" / log_name
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8", errors="replace") as lf:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                encoding="utf-8", errors="replace")
        for line in proc.stdout:
            lf.write(line)
            if line.startswith(WATCH):
                ctx.log(line.strip())
        code = proc.wait()
    if code != 0:
        tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-15:]
        raise RuntimeError(f"Blender exited with {code}; last lines:\n" + "\n".join(tail))


def run_export(ctx) -> dict:
    from agi_forge.character_lab.pipeline import finalize as FZ

    p = ctx.params
    cid, variant = p["character_id"], p["variant"]
    raw = ctx.out / f"{cid}-{variant}.raw.glb"
    final = ctx.out / f"{cid}-{variant}.glb"
    ual = ctx.env.animation_file(p["animation_set"], p["animation_sha256"])
    run_blender(ctx, [str(ctx.dep("assemble").path), "export", str(raw), str(ual), "-", variant],
                f"export-{variant}.log")
    rt = raw.with_suffix(".retarget.json")
    if rt.exists():
        os.replace(rt, ctx.out / f"{cid}-{variant}.retarget.json")
    extras = FZ.character_extras(cid, p["anatomy_spec_sha256"], p["appearance_spec_sha256"],
                                 ctx.dep("body").report()["geometry_sha256"], p["seed"])
    # pygltflib's save() replaces the asset object, so these extras never reached the approved GLBs (finding
    # NPC01C-F01, kept as is pending the owner's decision): the provenance travels beside the GLB instead
    write_json(ctx.out / f"{cid}-{variant}.provenance.json",
               {**extras["agi_forge"], "variant": variant, "embedded_in_glb": False,
                "note": "asset.extras is dropped by pygltflib GLTF2.save(asset=Asset()); see NPC01C-F01"})
    if variant == "static":  # no skin and no animation: kept as exported, as in the approved delivery
        os.replace(raw, final)
        return {"file": final.name, "variant": variant, "bytes": final.stat().st_size}
    FZ.finalize(raw, final, extras)
    raw.unlink()
    rep = FZ.check(final)
    write_json(ctx.out / f"{cid}-{variant}.check.json", rep)
    if rep["errors"]:
        raise RuntimeError(f"{final.name}: export checks failed: {rep['errors']}")
    ctx.log(f"{final.name}: {rep['vertices']} vertices, {rep['joints']} joints, {len(rep['animations'])} clips, "
            f"bind pose rebuilt to {rep['bind_pose_reconstruction_max_m']:.1e} m")
    return {"file": final.name, "variant": variant, "bytes": final.stat().st_size,
            "check": {k: v for k, v in rep.items() if k != "alpha_modes"}}


def run_render(ctx) -> dict:
    views, samples = ctx.params["views"], ctx.params["samples"]
    run_blender(ctx, [str(ctx.dep("assemble").path), "render", str(ctx.out / "renders"), views, str(samples)],
                f"render-{views}.log")
    return {"views": views, "samples": samples,
            "images": sorted(p.name for p in (ctx.out / "renders").glob("*.png"))}
