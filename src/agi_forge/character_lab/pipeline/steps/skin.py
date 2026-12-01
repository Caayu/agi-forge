"""Stage `skin`: UV bake of the skin preset (albedo PBR and engine, normal, roughness, cavity)."""

from __future__ import annotations

import time

import numpy as np

from agi_forge.character_lab.pipeline.steps.common import load_body, save_png


def run(ctx) -> dict:
    from agi_forge.character_lab.appearance import bake as BK
    from agi_forge.character_lab.appearance import face as FA
    from agi_forge.character_lab.appearance.skin import Limbs, bake_skin

    size = ctx.params["size"]
    d, face, joints = load_body(ctx.dep("body"))
    pos, faces = d["pos"].astype(np.float64), d["faces"].astype(np.int64)
    t0 = time.perf_counter()
    bake = BK.rasterize(pos, faces, d["uv"], d["uvi"], size)
    face_mm = float(np.median(bake.texel_mm[FA.head_weight(face, bake.pos.astype(np.float64)) > 0.9]))
    ctx.log(f"{size}px: {len(bake.pos)} texels rasterized in {time.perf_counter() - t0:.1f} s, "
            f"face texel {face_mm:.3f} mm")
    maps = bake_skin(bake, (ctx.build.seed, face, Limbs(joints), pos, faces), workers=ctx.env.workers,
                     progress=lambda k, n: ctx.progress("chunks", k, n))
    tex = ctx.out / "textures"
    save_png(tex / "skin_albedo.png", bake.image(maps["albedo_srgb"]))
    save_png(tex / "skin_albedo_engine.png", bake.image(maps["engine_albedo_srgb"]))
    save_png(tex / "skin_normal.png", bake.image(BK.encode_normal(maps["normal"]), fill=0.5))
    save_png(tex / "skin_roughness.png", bake.image(maps["roughness"], fill=0.5))
    save_png(tex / "skin_cavity.png", bake.image(1 - maps["cavity"], fill=1.0))
    np.save(ctx.out / "skin_height_preview.npy", bake.image(maps["height"])[::4, ::4])
    return {"size": size, "texels": int(len(bake.pos)), "face_texel_mm": round(face_mm, 5)}
