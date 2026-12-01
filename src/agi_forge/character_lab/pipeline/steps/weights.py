"""Stage `weights`: dense skin weights of every part by rule (docs/NPC-01_ULFAR.md §5), written to
`weights/<part>.npz` (the part geometry files are never modified)."""

from __future__ import annotations

import numpy as np

from agi_forge.character_lab.pipeline.steps.common import load_body
from agi_forge.character_lab.pipeline.steps.parts import part_sources
from agi_forge.character_lab.pipeline.files import save_npz


def run(ctx) -> dict:
    """`weights` in a garment part is only the source written by a construction (shells inherit the body's)."""
    from agi_forge.character_lab import rig as R
    from agi_forge.character_lab.appearance.face import smoothstep as smooth
    from agi_forge.character_lab.appearance.garments import laplacian

    d, face, joints = load_body(ctx.dep("body"))
    names = [str(n) for n in d["rig_names"]]
    J = len(names)
    ix = {n: i for i, n in enumerate(names)}
    body_pos, body_faces, body_w = d["pos"].astype(float), d["faces"].astype(np.int64), d["rig_weights"].astype(float)
    side = np.array([1 if n.endswith("_l") else -1 if n.endswith("_r") else 0 for n in names])
    tie_point = ctx.dep("hair").report()["groom"]["tie_point"]
    report = {}

    def onehot(n, rows):
        w = np.zeros((rows, J))
        w[:, ix[n]] = 1
        return w

    def restricted(points, allowed):
        w, dist = R.closest_point_weights(body_pos, body_faces, body_w, points)
        keep = np.zeros(J, bool)
        keep[[ix[a] for a in allowed]] = True
        w[:, ~keep] = 0
        bad = w.sum(1) <= 1e-9
        w[bad, ix[allowed[0]]] = 1
        return w / w.sum(1, keepdims=True), dist

    def laplacian_w(w, F_, it=6):
        w = laplacian(w, F_, it, lam=0.5)
        return w / w.sum(1, keepdims=True)

    def blend(rows, spec):
        w = np.zeros((rows, J))
        for n, val in spec.items():
            w[:, ix[n]] += val
        return w / np.maximum(w.sum(1, keepdims=True), 1e-12)

    (ctx.out / "weights").mkdir()
    parts = part_sources(ctx.dep("garments").report()["parts"], ctx.dep("hair").report()["parts"])
    for k, (part, owner) in enumerate(parts):
        name = part["name"]
        z = dict(np.load(ctx.dep(owner).file(part["file"])))
        P = z["pos"].astype(float)
        n = len(P)
        y, x = P[:, 1], P[:, 0]
        if name == "body":
            w = body_w
        elif "weights" in z:
            w = z["weights"].astype(float)
        elif name in ("eye_l", "eye_r", "hair_scalp", "brows", "lashes", "hair_tie"):
            w = onehot("head", n)
        elif name == "beard":
            # below the jaw the beard rests on the neck: blend toward neck_01 so a lowered head does not push
            # it into the throat
            s = smooth(face.menton[1] + 0.01, face.menton[1] - 0.04, y)
            w = blend(n, {"head": 1 - 0.55 * s, "neck_01": 0.55 * s})
        elif name == "hair_tail":
            ty = tie_point[1]
            s = np.clip((ty - y) / 0.17, 0, 1)
            w = blend(n, {"head": np.clip(1 - 1.6 * s, 0, 1), "neck_01": 0.6 * s,
                          "spine_03": np.clip(1.2 * s - 0.4, 0, None)})
        elif name in ("shirt_skirt", "apron"):
            # closest skin point (pelvis, spine and legs only), smoothed along the garment so the part between
            # the legs takes both thighs, then blended with a hip-anchored rule toward the waist
            wc, _ = restricted(P, ["pelvis", "spine_01", "spine_02", "thigh_l", "thigh_r", "calf_l", "calf_r"])
            F_ = z["faces"].astype(np.int64)
            wc = laplacian(wc, F_, 40, lam=0.5)
            wc /= wc.sum(1, keepdims=True)
            top = 1.0 if name == "shirt_skirt" else 1.06
            s = smooth(top, 0.80, y)
            wr = blend(n, {"pelvis": 1.0})
            w = wr * (1 - s[:, None]) + wc * s[:, None]
            if name == "apron":  # the bib follows the chest
                up = smooth(1.04, 1.2, y)
                wb = blend(n, {"spine_02": 0.5, "spine_03": 0.5})
                w = w * (1 - up[:, None]) + wb * up[:, None]
        elif name == "belt":
            w, _ = restricted(P, ["pelvis", "spine_01", "spine_02"])
            w = laplacian_w(w, z["faces"].astype(np.int64))
        elif name in ("buckle", "belt_tongue"):
            front = np.array([[0.0, 1.015, P[:, 2].max()]])
            wf, _ = restricted(front, ["pelvis", "spine_01", "spine_02"])
            w = np.repeat(wf, n, 0)
        elif name.startswith("apron_strap"):
            w, _ = restricted(P, ["spine_03", "neck_01", "clavicle_l", "clavicle_r", "spine_02"])
        elif name.startswith("cuff_"):
            s_ = name[-1]
            w, _ = restricted(P, [f"lowerarm_{s_}", f"upperarm_{s_}", f"hand_{s_}"])
        elif name.startswith("boot_band_"):
            s_ = name[len("boot_band_")]
            w, _ = restricted(P, [f"calf_{s_}", f"foot_{s_}"])
        else:
            raise RuntimeError(f"no weight rule for part {name}")
        # no influence from the opposite side outside a 3 cm midline band; the skirt and the apron hang across
        # both legs by construction, so their blend of the two thighs is kept (smoothed, not cross-talk)
        spans_both = name in ("shirt_skirt", "apron")
        wrong = (np.abs(x)[:, None] > 0.03) & (np.sign(x)[:, None] * side[None, :] < 0) & (not spans_both)
        removed = int((w * wrong > 1e-6).any(1).sum())
        w = np.where(wrong, 0.0, w)
        bad = w.sum(1) <= 1e-9
        if bad.any():
            raise RuntimeError(f"{name}: {int(bad.sum())} vertices lost every influence")
        w = w / w.sum(1, keepdims=True)
        save_npz(ctx.out / "weights" / f"{name}.npz", skin_weights=w.astype(np.float32))
        top = -np.sort(-w, axis=1)
        report[name] = {"vertices": n, "max_influences": int((w > 1e-4).sum(1).max()),
                        "dropped_by_top4_max": round(float(top[:, 4:].sum(1).max()) if J > 4 else 0.0, 5),
                        "cross_side_removed": removed}
        ctx.progress("parts", k + 1, len(parts))
    return {"parts": report}
