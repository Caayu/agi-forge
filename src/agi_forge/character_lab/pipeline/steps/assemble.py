"""Stage `assemble`: the self-contained bundle read by Blender and the exporter.

`bundle.json` (authoring textures, for renders), `bundle_export.json` (export copies capped by the profile),
`parts/*.npz` (each part's geometry with its `skin_weights`, written as new files) and `textures/` (hard links to
the stage entries that produced them, plus the export copies made from the image content, not file dates).
Part and material order is the approved bundle's: body, eyes, garments, hair.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from agi_forge.character_lab.pipeline.steps.parts import BAND_COLOUR, GARMENT_TEXTURES, part_sources
from agi_forge.character_lab.pipeline.files import link_or_copy, save_npz, write_json

SKIN_MATERIAL = {"albedo": "textures/skin_albedo.png", "engine_albedo": "textures/skin_albedo_engine.png",
                 "normal": "textures/skin_normal.png", "roughness_map": "textures/skin_roughness.png",
                 "sss": 0.2, "sss_radius": [1.0, 0.4, 0.25], "sss_scale": 0.0035, "specular": 0.5}
EYE_MATERIAL = {"albedo": "textures/eye_albedo.png", "roughness": 0.08, "coat": 1.0,
                "coat_roughness": 0.02, "sss": 0.05, "specular": 0.5}
TEXTURE_KEYS = ("albedo", "engine_albedo", "normal", "roughness_map", "alpha")


def garment_materials(colours: dict, garment_parts: list[dict]) -> dict:
    """Base colours from the appearance spec, then one textured material per baked part."""
    def m(colour, rough, **kw):
        return {"color": colour, "roughness": rough, **kw}
    mats = {"linen": m(colours["shirt"], 0.8, sheen=0.4), "linen_skirt": m(colours["shirt"], 0.8, sheen=0.4),
            "linen_cuff": m(colours["shirt"], 0.8, sheen=0.4), "wool": m(colours["trousers"], 0.9, sheen=0.6),
            "boot_leather": m(colours["boots"], 0.55), "apron_leather": m(colours["apron"], 0.5),
            "strap_leather": m(colours["belt"], 0.55), "belt_leather": m(colours["belt"], 0.5),
            "boot_band": m(BAND_COLOUR, 0.6),
            "iron": {"color": [0.16, 0.155, 0.15], "roughness": 0.5, "metallic": 1.0}}
    for p in garment_parts:
        name = p["name"]
        if name in GARMENT_TEXTURES:
            base = mats[GARMENT_TEXTURES[name][0]]
            mats["tex_" + name] = {**{k: v for k, v in base.items() if k not in TEXTURE_KEYS},
                                   "albedo": f"textures/{name}_albedo.png",
                                   "engine_albedo": f"textures/{name}_albedo_engine.png",
                                   "normal": f"textures/{name}_normal.png",
                                   "roughness_map": f"textures/{name}_roughness.png"}
    return mats


def _owner(deps: dict, rel: str):
    owners = [d for d in deps.values() if rel in d.outputs()]
    if len(owners) != 1:
        raise RuntimeError(f"{rel}: produced by {len(owners)} stages (expected exactly one)")
    return owners[0]


def run(ctx) -> dict:
    from PIL import Image

    deps = ctx.deps
    garment_parts = deps["garments"].report()["parts"]
    parts = part_sources(garment_parts, deps["hair"].report()["parts"])
    materials = {"skin": SKIN_MATERIAL, "eye": EYE_MATERIAL}
    materials.update(garment_materials(ctx.params["garment_colours"], garment_parts))
    materials.update(deps["hair"].report()["materials"])
    used = {p["material"] for p, _ in parts}
    if used - set(materials):
        raise RuntimeError(f"parts use undefined materials {sorted(used - set(materials))}")
    (ctx.out / "parts").mkdir()
    for k, (part, owner) in enumerate(parts):
        z = dict(np.load(deps[owner].file(part["file"])))
        w = np.load(deps["weights"].file(f"weights/{part['name']}.npz"))["skin_weights"]
        if len(w) != len(z["pos"]):
            raise RuntimeError(f"{part['name']}: {len(w)} weight rows for {len(z['pos'])} vertices")
        z["skin_weights"] = w
        save_npz(ctx.out / part["file"], **z)
    label, cap = ctx.params["export_dir"], ctx.params["export_texture_max"]
    export_materials, sizes = {}, {}
    for mname, spec in materials.items():
        e = dict(spec)
        for key in TEXTURE_KEYS:
            if key in spec:
                rel = spec[key]
                src = _owner(deps, rel).file(rel)
                dst = ctx.out / rel
                if not dst.exists():
                    link_or_copy(src, dst)
                exp = ctx.out / "textures" / label / Path(rel).name
                if not exp.exists():
                    im = Image.open(src)
                    sizes[rel] = list(im.size)
                    if max(im.size) > cap:
                        f = cap / max(im.size)
                        im = im.resize((round(im.size[0] * f), round(im.size[1] * f)), Image.LANCZOS)
                    exp.parent.mkdir(parents=True, exist_ok=True)
                    im.save(exp)
                e[key] = f"textures/{label}/" + exp.name
        export_materials[mname] = e
    d = np.load(deps["body"].file("body.npz"))
    bundle = {"character_id": ctx.params["character_id"], "parts": [p for p, _ in parts], "materials": materials,
              "landmarks": deps["body"].report()["landmarks"],
              "rig": {"names": [str(x) for x in d["rig_names"]], "parents": d["rig_parents"].tolist(),
                      "heads": d["rig_heads"].tolist(), "tails": d["rig_tails"].tolist(),
                      "rolls": d["rig_rolls"].tolist()}}
    write_json(ctx.out / "bundle.json", bundle)
    write_json(ctx.out / "bundle_export.json", {**bundle, "materials": export_materials})
    ctx.log(f"{len(parts)} parts, {len(materials)} materials, export textures <= {cap} px")
    return {"parts": [p["name"] for p, _ in parts], "authoring_texture_sizes": sizes, "export_texture_max": cap}
