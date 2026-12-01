"""Stage `hair`: scalp hair, beard, brows and lashes as alpha cards (groom ulfar.v1) and the strand atlases."""

from __future__ import annotations

import json

import numpy as np

from agi_forge.character_lab.pipeline.steps.common import load_body, save_png
from agi_forge.character_lab.pipeline.files import save_npz

MATERIALS = {
    "hair": {"albedo": "textures/hair_atlas.png", "engine_albedo": "textures/hair_atlas_engine.png",
             "alpha_from_albedo": True, "alpha_clip": 0.45, "roughness": 0.42, "sheen": 0.3, "specular": 0.35},
    "beard": {"albedo": "textures/beard_atlas.png", "engine_albedo": "textures/beard_atlas_engine.png",
              "alpha_from_albedo": True, "alpha_clip": 0.45, "roughness": 0.5, "sheen": 0.3, "specular": 0.3},
    "fine": {"albedo": "textures/fine_atlas.png", "engine_albedo": "textures/fine_atlas_engine.png",
             "alpha_from_albedo": True, "alpha_clip": 0.4, "roughness": 0.45, "specular": 0.3},
    "leather_tie": {"color": [0.12, 0.075, 0.045], "roughness": 0.6}}


def run(ctx) -> dict:
    from agi_forge.character_lab.appearance import groom_ulfar as GU
    from agi_forge.character_lab.appearance import hair as HR

    seed = ctx.build.seed
    d, face, joints = load_body(ctx.dep("body"))
    eye_fits = json.loads(ctx.dep("eyes").file("fit.json").read_text(encoding="utf-8"))["eyes"]
    scar = (face.eye_l + np.array([0.004, 0.019, 0.012]), np.array([0.45, -0.89, 0.0]) / np.hypot(0.45, 0.89))
    groom = GU.groom_ulfar(seed, d["pos"], d["faces"], face, eye_fits, scar=scar)
    tex = ctx.out / "textures"
    parts_dir = ctx.out / "parts"
    parts_dir.mkdir()
    atlases = {"hair": (GU.SCALP_STYLES, 256, 1024, "appearance.hair.atlas.scalp"),
               "beard": (GU.BEARD_STYLES, 256, 512, "appearance.hair.atlas.beard"),
               "fine": (GU.FINE_STYLES, 128, 256, "appearance.hair.atlas.fine")}
    for name, (styles, cw, h, stream) in atlases.items():
        img = HR.draw_atlas(seed, stream, styles, cell_w=cw, height=h)
        save_png(tex / f"{name}_atlas.png", img)
        # engine copy: the AGI Engine alpha-tests at a fixed 0.5 (LitForward PSMainCutout); coverage 0.3 in the
        # blended atlas becomes the cut, so strands keep their width after mip-mapping
        eng = img.copy()
        eng[..., 3] = np.clip(eng[..., 3] / 0.6, 0, 1)
        save_png(tex / f"{name}_atlas_engine.png", eng)
    groups = {"hair_scalp": ("scalp", "hair", len(GU.SCALP_STYLES)), "hair_tail": ("tail", "hair", len(GU.SCALP_STYLES)),
              "beard": ("beard", "beard", len(GU.BEARD_STYLES)), "brows": ("brows", "fine", len(GU.FINE_STYLES)),
              "lashes": ("lashes", "fine", len(GU.FINE_STYLES))}
    parts, counts = [], {}
    for part, (grp, mat, cols) in groups.items():
        P, N, UV, T, _ = HR.card_mesh(groom.groups[grp], cols)
        save_npz(parts_dir / f"{part}.npz", pos=P, faces=T, uv=UV, nrm=N)
        parts.append({"name": part, "file": f"parts/{part}.npz", "material": mat, "weights": "nearest_head",
                      "cards": len(groom.groups[grp])})
        counts[part] = {"cards": len(groom.groups[grp]), "vertices": int(len(P)), "triangles": int(len(T))}
    P, T, UV, N = groom.extras["hair_tie"]
    save_npz(parts_dir / "hair_tie.npz", pos=P.astype(np.float32), faces=T, uv=UV, nrm=N.astype(np.float32))
    parts.append({"name": "hair_tie", "file": "parts/hair_tie.npz", "material": "leather_tie", "weights": "nearest_head"})
    ctx.log("cards " + str({k: v["cards"] for k, v in counts.items()}))
    return {"groom": groom.report, "parts": parts, "counts": counts, "materials": MATERIALS}
