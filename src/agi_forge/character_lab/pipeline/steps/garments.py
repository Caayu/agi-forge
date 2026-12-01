"""Stages `garments` (geometry of outfit ulfar.v1) and `garment_texture.<part>` (one cloth bake per textured part).

The garment stage no longer writes materials: the textured materials are derived by the assembly from the list
of baked parts, so a texture bake never rewrites the garment parts list."""

from __future__ import annotations

import numpy as np

from agi_forge.character_lab.pipeline.steps.common import load_body, save_png
from agi_forge.character_lab.pipeline.steps.parts import GARMENT_MATERIAL_OF, SUBDIVIDED
from agi_forge.character_lab.pipeline.files import save_npz


def run_geometry(ctx) -> dict:
    from agi_forge.character_lab.appearance import outfit_ulfar as OU

    d, face, joints = load_body(ctx.dep("body"))
    names = [str(n) for n in d["rig_names"]]
    parts = OU.build_outfit(ctx.build.seed, d["pos"], d["faces"], d["uv"], d["uvi"], d["rig_weights"], names, joints)
    (ctx.out / "parts").mkdir()
    out, info = [], {}
    for name, p in parts.items():
        extra = {} if p.weights is None else {"weights": p.weights.astype(np.float32)}
        save_npz(ctx.out / "parts" / f"{name}.npz", pos=p.pos.astype(np.float32), faces=p.faces, uv=p.uv,
                 uvi=p.uvi, **extra)
        mat = GARMENT_MATERIAL_OF.get(name, "boot_band" if name.startswith("boot_band") else "linen")
        out.append({"name": name, "file": f"parts/{name}.npz", "material": mat,
                    "weights": "own" if p.weights is not None else "garment_rule",
                    "subdivide": 1 if name in SUBDIVIDED else 0})
        info[name] = {**p.info, "vertices": int(len(p.pos)), "triangles": int(len(p.faces))}
    ctx.log("vertices " + str({k: v["vertices"] for k, v in info.items()}))
    return {"parts": out, "info": info}


def run_texture(ctx) -> dict:
    """Bake of one garment part; `ctx.params`: part, material, size, colours (only the colour it reads)."""
    from agi_forge.character_lab.appearance import bake as BK
    from agi_forge.character_lab.appearance import cloth as CL
    from agi_forge.character_lab.appearance import outfit_ulfar as OU

    part, material, size = ctx.params["part"], ctx.params["material"], ctx.params["size"]
    d, face, joints = load_body(ctx.dep("body"))
    mats_args = (ctx.build.seed, {k: np.asarray(v) for k, v in joints.items()}, ctx.params["colours"],
                 OU.apron_edge_distance)
    z = np.load(ctx.dep("garments").file(f"parts/{part}.npz"))
    bake = BK.rasterize(z["pos"], z["faces"], z["uv"], z["uvi"], size)
    maps = CL.bake_cloth(bake, mats_args, material, workers=ctx.env.workers,
                         progress=lambda k, n: ctx.progress("chunks", k, n))
    tex = ctx.out / "textures"
    save_png(tex / f"{part}_albedo.png", bake.image(maps["albedo_srgb"]))
    save_png(tex / f"{part}_albedo_engine.png", bake.image(maps["engine_albedo_srgb"]))
    save_png(tex / f"{part}_normal.png", bake.image(BK.encode_normal(maps["normal"]), fill=0.5))
    save_png(tex / f"{part}_roughness.png", bake.image(maps["roughness"], fill=0.8))
    ctx.log(f"{material} {size}px, {len(bake.pos)} texels")
    return {"part": part, "material": material, "size": size, "texels": int(len(bake.pos))}
