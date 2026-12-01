"""Stage `eyes`: fitted eyeballs (they replace the Anny helper, which cuts the eyelids) and the eye texture."""

from __future__ import annotations

import numpy as np

from agi_forge.character_lab.pipeline.steps.common import save_png
from agi_forge.character_lab.pipeline.files import save_npz, write_json


def run(ctx) -> dict:
    from agi_forge.character_lab.appearance import eyes as EY

    d = np.load(ctx.dep("body").file("body.npz"))
    pos = d["pos"].astype(np.float64)
    excl = np.concatenate([d["eye_l"], d["eye_r"], d["tongue"]])
    clearance = ctx.params["clearance_mm"] / 1000
    fits = {s: EY.fit_eye(pos, d[f"eye_{s}"], excl, clearance=clearance) for s in ("l", "r")}
    report = {s: f.to_dict() for s, f in fits.items()}
    (ctx.out / "parts").mkdir()
    for s in ("l", "r"):
        ef = report[s]  # the mesh comes from the recorded (rounded) fit, as in the approved build
        fit = EY.EyeFit(np.array(ef["centre"]), ef["radius_mm"] / 1000, np.array(ef["gaze"]), ef["clearance_mm"],
                        0, 0, 0, 0)
        pts, nrm, uv, tris = EY.eyeball_mesh(fit)
        save_npz(ctx.out / "parts" / f"eye_{s}.npz", pos=pts.astype(np.float32), faces=tris, uv=uv,
                 nrm=nrm.astype(np.float32))
    el, rl, _ = EY.eye_texture(ctx.build.seed, ctx.params["texture_size"])
    save_png(ctx.out / "textures" / "eye_albedo.png", el)
    save_png(ctx.out / "textures" / "eye_roughness.png", rl)
    ctx.log("eye radius mm " + str({s: round(f.radius * 1000, 2) for s, f in fits.items()})
            + ", replaced helper penetration mm " + str({s: round(f.helper_penetration_mm, 2) for s, f in fits.items()}))
    # the fit alone in its own file: the hair reads it, and it does not depend on the eye texture size (profile)
    write_json(ctx.out / "fit.json", {"eyes": report})
    return {"eyes": report, "texture_size": ctx.params["texture_size"]}
