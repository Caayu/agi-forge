"""Ulfar's outfit: linen shirt (tunic, sleeves rolled below the elbow), wool trousers, knee-length leather apron,
mid-calf turnshoe boots with thong bands, leather belt with a forged iron buckle. Built with garments.py."""

from __future__ import annotations

import numpy as np

from agi_forge import seeds
from agi_forge.character_lab.appearance import garments as G
from agi_forge.character_lab.appearance.face import smoothstep
from agi_forge.character_lab.appearance.noise import Noise


def _seg_t(p, a, b):
    d = b - a
    return ((p - a) @ d) / (d @ d)


def _group_weight(weights, names, prefixes):
    idx = [i for i, n in enumerate(names) if any(n.startswith(p) for p in prefixes)]
    return weights[:, idx].sum(1)


def _box(c, ax, size):
    """Axis-aligned-in-frame box: centre, 3x3 axes (columns), size (3,) -> (pos, faces)."""
    hx, hy, hz = np.asarray(size) / 2
    corners = np.array([[sx * hx, sy * hy, sz * hz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    P = c + corners @ ax.T
    F = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6],
                  [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    return P, F


def ribbon(name, pts, normals, width, uv_rect=(0, 0, 1, 1)):
    pts = np.asarray(pts, float)
    tang = np.gradient(pts, axis=0)
    tang /= np.linalg.norm(tang, axis=1, keepdims=True)
    side = np.cross(normals, tang)
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    P = np.stack([pts - side * width / 2, pts + side * width / 2], 1)
    u0, v0, u1, v1 = uv_rect
    s = np.linspace(v0, v1, len(pts))
    uv = np.stack([np.stack([np.full(len(pts), u0), s], 1), np.stack([np.full(len(pts), u1), s], 1)], 1)
    return G._grid_part(name, P, uv, {"construction": "ribbon"})


def build_outfit(seed, pos, faces, uv, uvi, weights, names, joints):
    pos = np.asarray(pos, float)
    faces = np.asarray(faces, np.int64)
    W = np.asarray(weights, float)
    J = {k: np.asarray(v, float) for k, v in joints.items()}
    probe = G.BodyProbe(pos, faces, seed=7)
    nz = Noise(seed, "appearance.garments.folds")
    rng = seeds.stream_rng(seed, "appearance.garments.layout")
    arm = _group_weight(W, names, ("upperarm", "lowerarm", "hand", "thumb", "index", "middle", "ring", "pinky"))
    hand = _group_weight(W, names, ("hand", "thumb", "index", "middle", "ring", "pinky"))
    leg = _group_weight(W, names, ("thigh", "calf", "foot", "ball"))
    headneck = _group_weight(W, names, ("head", "neck"))
    x, y, z = pos[:, 0], pos[:, 1], pos[:, 2]
    parts = {}

    # sleeve end: a hand's width below the elbow
    def sleeve_t(p):
        tl = _seg_t(p, J["lowerarm_l"], J["hand_l"])
        tr = _seg_t(p, J["lowerarm_r"], J["hand_r"])
        return np.where(p[:, 0] > 0, tl, tr)

    st = sleeve_t(pos)
    on_forearm = _group_weight(W, names, ("lowerarm", "hand")) > 0.5
    # ------------------------------------------------ shirt (shell): torso from the belt up, arms to the rolled cuff
    neck_y = J["neck_01"][1]
    nc = J["neck_01"]
    ang = np.arctan2(x, z - nc[2])
    r_neck = np.hypot(x - nc[0], z - nc[2])
    # a round neckline at the base of the neck (lower in front), shoulders always covered
    neckline = neck_y - 0.012 - 0.03 * np.cos(ang).clip(0, 1) ** 2
    keyhole = (np.abs(x) < 0.011) & (z > nc[2]) & (y > neckline - 0.075) & (r_neck < 0.12)
    collar = (y < neckline) | ((r_neck > 0.085) & (y < neck_y + 0.01))
    shirt_m = (y > 0.955) & collar & ~keyhole & (hand < 0.2) & (leg < 0.5) & (headneck < 0.75)
    shirt_m &= ~(on_forearm & (st > 0.20))

    def shirt_ease(p):
        tt = sleeve_t(p)
        e = 0.008 + 0.004 * smoothstep(1.2, 1.0, p[:, 1]) * (p[:, 2] > 0)  # belly room above the belt
        sleeve = (np.abs(p[:, 0]) > 0.2) & (p[:, 1] < 1.45)
        e = np.where(sleeve, 0.011 + 0.010 * smoothstep(-0.2, 0.2, tt), e)
        e += 0.004 * smoothstep(1.06, 0.97, p[:, 1])  # blousing over the belt
        return e

    def shirt_folds(P0, Q):
        tt = sleeve_t(P0)
        f = 0.0
        # blousing: vertical gathers just above the belt
        a = np.arctan2(Q[:, 0], Q[:, 2])
        f = f + 0.004 * np.sin(a * 13 + 2 * nz.gradient(Q, 6.0)) * smoothstep(1.11, 1.0, Q[:, 1]) * (np.abs(Q[:, 0]) < 0.2)
        # sleeve: diagonal drag folds and the crook of the elbow
        sl = (np.abs(Q[:, 0]) > 0.2) & (Q[:, 1] < 1.45)
        f = f + sl * 0.0035 * np.sin(40 * Q[:, 1] + 25 * Q[:, 2] + 3 * nz.gradient(Q, 15.0))
        f = f + sl * 0.004 * np.exp(-((tt + 0.02) / 0.06) ** 2) * np.sin(70 * Q[:, 1])
        # chest/back: soft drape under the arms
        f = f + 0.0025 * nz.fbm(Q, 9.0, 2)
        return f

    shirt = G.shell("shirt", pos, faces, uv, uvi, W, shirt_m, shirt_ease, probe, relax=14, min_clear=0.003,
                    fold_fn=shirt_folds)
    parts["shirt"] = G.add_rim(shirt, 0.0025)

    # ------------------------------------------------ trousers (shell): pelvis and legs into the boots
    trous_m = (y < 1.035) & (y > 0.21) & (arm < 0.3) & ((leg > 0.02) | (y > 0.8))

    def trous_ease(p):
        knee_d = np.minimum(np.linalg.norm(p - J["calf_l"], axis=1), np.linalg.norm(p - J["calf_r"], axis=1))
        e = 0.008 + 0.010 * smoothstep(0.92, 0.75, p[:, 1]) + 0.006 * np.exp(-(knee_d / 0.08) ** 2)
        e += 0.010 * smoothstep(0.45, 0.30, p[:, 1])  # loose wool gathered into the boots
        return e

    def trous_folds(P0, Q):
        yy = Q[:, 1]
        f = 0.005 * np.sin(95 * yy + 3 * nz.gradient(Q, 10.0)) * smoothstep(0.42, 0.33, yy)  # bunching above boots
        knee = np.minimum(np.linalg.norm(Q - J["calf_l"], axis=1), np.linalg.norm(Q - J["calf_r"], axis=1))
        f += 0.0035 * np.sin(120 * yy + 2 * nz.gradient(Q + 3, 20.0)) * np.exp(-(knee / 0.07) ** 2)
        f += 0.003 * nz.fbm(Q + 9, 7.0, 2)
        return f

    trous = G.shell("trousers", pos, faces, uv, uvi, W, trous_m, trous_ease, probe, relax=14, min_clear=0.004,
                    fold_fn=trous_folds)
    parts["trousers"] = G.add_rim(trous, 0.003)

    # ------------------------------------------------ boots (shell): foot and lower calf, sole flattened
    boot_m = (y < 0.34) & (leg > 0.5)

    def boot_ease(p):
        toes = smoothstep(0.06, 0.16, np.maximum(p[:, 2] - 0.0, 0)) * (p[:, 1] < 0.07)
        return 0.0045 + 0.006 * toes + 0.005 * smoothstep(0.12, 0.30, p[:, 1]) + 0.004 * smoothstep(0.26, 0.33, p[:, 1])

    def boot_folds(P0, Q):
        ank = np.minimum(np.linalg.norm(Q - J["foot_l"], axis=1), np.linalg.norm(Q - J["foot_r"], axis=1))
        return 0.0022 * np.sin(160 * Q[:, 1] + 2 * nz.gradient(Q, 25.0)) * np.exp(-(ank / 0.05) ** 2) * (Q[:, 1] > 0.05)

    # toe box: below the ankle the foot is replaced by its convex hull (a boot does not follow the toes)
    import trimesh
    foot_pos = pos.copy()
    for sd in (1, -1):
        fm = (y < 0.085) & (np.sign(x) == sd) & (leg > 0.5)
        hull = trimesh.Trimesh(pos[fm]).convex_hull
        hp = G.BodyProbe(hull.vertices, hull.faces, density=4e6, seed=9)  # dense samples (no rtree dependency)
        _, i = hp.tree.query(pos[fm])
        foot_pos[fm] = hp.p[i]
    boot_probe = G.BodyProbe(foot_pos, faces, seed=8)
    boots = G.shell("boots", foot_pos, faces, uv, uvi, W, boot_m, boot_ease, boot_probe, relax=20, min_clear=0.0035,
                    fold_fn=boot_folds)
    bp = boots.pos.copy()
    sole = bp[:, 1] < 0.018
    bp[sole, 1] = np.minimum(bp[sole, 1], -0.006 + bp[sole, 1] * 0.2)
    boots.pos = bp
    parts["boots"] = G.add_rim(boots, 0.004)
    boots_pts = boots.pos

    # ------------------------------------------------ tunic skirt (hull tube) from under the belt to mid-thigh
    trous_pts = parts["trousers"].pos
    hip_pts = np.concatenate([trous_pts[trous_pts[:, 1] > 0.55], shirt.pos[shirt.pos[:, 1] < 1.08]])
    hip_pts = hip_pts[np.abs(hip_pts[:, 0]) < 0.3]

    def centre(yv):
        band = hip_pts[np.abs(hip_pts[:, 1] - yv) < 0.02]
        if len(band) < 5:
            band = hip_pts[np.abs(hip_pts[:, 1] - 1.0) < 0.02]
        return np.array([0.0, (band[:, 2].max() + band[:, 2].min()) / 2])

    c_fixed = centre(0.98)
    phases = rng.uniform(0, 2 * np.pi, 3)

    def skirt_ease(yv, th):
        return 0.006 + 0.03 * smoothstep(0.97, 0.62, yv) + 0.008 * (np.cos(th) > 0) * smoothstep(0.9, 0.62, yv)

    def skirt_folds(yv, th):
        s = smoothstep(1.0, 0.62, yv)
        f = (0.003 + 0.011 * s) * np.sin(11 * th + phases[0] + 0.8 * np.sin(3 * th + phases[1]))
        f += 0.004 * s * np.sin(5 * th + phases[2])
        return f

    skirt = G.hull_tube("shirt_skirt", hip_pts, 1.03, 0.60, lambda yv: c_fixed, skirt_ease, n_theta=128, n_y=36,
                        hang=0.02, fold_fn=skirt_folds)
    # uneven hem: the lowest rows follow a gentle wave
    sp = skirt.pos.reshape(36, 129, 3)
    th = np.linspace(0, 2 * np.pi, 129)
    sp[-1, :, 1] += 0.012 * np.sin(2 * th + phases[1]) + 0.006 * np.sin(5 * th + phases[2])
    sp[-2, :, 1] += 0.008 * np.sin(2 * th + phases[1])
    skirt.pos = sp.reshape(-1, 3)
    skirt = G.merge_seam(skirt)
    parts["shirt_skirt"] = G.add_rim(skirt, 0.0025, uv_width=0.002)

    # ------------------------------------------------ rolled cuffs over the sleeve ends
    for s_ in "lr":
        a, b = J[f"lowerarm_{s_}"], J[f"hand_{s_}"]
        fpts = pos[(np.sign(x) == (1 if s_ == "l" else -1)) & (np.abs(x) > 0.2)]
        cuff = G.limb_tube(f"cuff_{s_}", a, b, 0.13, 0.25, fpts,
                           lambda t, th: 0.011 + 0.010 * np.sin(np.pi * np.clip((t - 0.13) / 0.12, 0, 1)),
                           n_theta=48, n_t=8,
                           fold_fn=lambda t, th: 0.0025 * np.sin(7 * th + 4 * t) * np.sin(np.pi * np.clip((t - 0.13) / 0.12, 0, 1)))
        parts[f"cuff_{s_}"] = G.add_rim(G.merge_seam(cuff), 0.002, uv_width=0.002)

    # ------------------------------------------------ leather apron (front sheet over the dressed body)
    occl = [parts["shirt"].pos, parts["shirt_skirt"].pos, parts["trousers"].pos]

    def apron_outline(X, Y):
        top, waist, bottom = 1.36, 1.06, 0.50
        half = np.where(Y > waist, 0.115 + (0.19 - 0.115) * smoothstep(top - 0.12, waist, Y) ** 1.6,
                        0.19 + 0.05 * (waist - Y) / (waist - bottom))
        inside = (Y < top) & (Y > bottom) & (np.abs(X) < half)
        # rounded bottom corners
        cx = np.abs(X) - (half - 0.04)
        cy = (bottom + 0.04) - Y
        corner = (cx > 0) & (cy > 0) & (cx ** 2 + cy ** 2 > 0.04 ** 2)
        return np.where(inside & ~corner, 1.0, -1.0)

    def apron_folds(X, Y):
        return 0.004 * np.sin(18 * X + 3 * nz.gradient(np.c_[X.ravel(), Y.ravel(), np.zeros(X.size)], 4.0).reshape(X.shape)) \
            * smoothstep(0.95, 0.55, Y)

    apron = G.front_sheet("apron", occl, apron_outline, (-0.26, 0.26), (0.48, 1.38), res=0.0065, offset=0.007,
                          dilate_m=0.045, hang_slope=0.35, fold_fn=apron_folds)
    loops = G.boundary_loops(apron.faces)
    ap = apron.pos.copy()
    top, waist, bottom = 1.36, 1.06, 0.50
    for loop in loops:
        for v in loop:
            X, Y = ap[v, 0], ap[v, 1]
            half = (0.115 + (0.19 - 0.115) * smoothstep(top - 0.12, waist, Y) ** 1.6 if Y > waist
                    else 0.19 + 0.05 * (waist - Y) / (waist - bottom))
            if Y > top - 0.008:
                ap[v, 1] = top
            elif Y < bottom + 0.04 and abs(X) > half - 0.04:
                cx, cy = np.sign(X) * (half - 0.04), bottom + 0.04
                d = np.array([X - cx, Y - cy])
                d = d / max(np.linalg.norm(d), 1e-9) * 0.04
                ap[v, 0], ap[v, 1] = cx + d[0], cy + d[1]
            elif Y < bottom + 0.008:
                ap[v, 1] = bottom
            else:
                ap[v, 0] = np.sign(X) * half
    apron.pos = G.laplacian(ap, apron.faces, 2, lam=0.3, pinned=np.concatenate(loops))
    apron_pts = apron.pos
    parts["apron"] = G.add_rim(apron, 0.0035, uv_width=0.002)

    # neck strap of the apron: from the bib corners around the back of the neck
    strap_parts = []
    top_y = 1.36
    for side in (1, -1):
        corner = apron_pts[np.argmin(np.abs(apron_pts[:, 1] - top_y + 0.004) + np.abs(apron_pts[:, 0] - side * 0.105))]
        neck_side = np.array([side * 0.075, neck_y - 0.005, J["neck_01"][2] - 0.005])
        back = np.array([side * 0.02, neck_y - 0.01, J["neck_01"][2] - 0.065])
        tpar = np.linspace(0, 1, 18)[:, None]
        mid = (corner + back) / 2
        mid[:] = neck_side
        pts = (1 - tpar) ** 2 * corner + 2 * (1 - tpar) * tpar * neck_side + tpar ** 2 * back
        pts, _ = probe.push_out(pts, 0.012)
        _, nrm = probe.clearance(pts)
        strap_parts.append(ribbon(f"apron_strap_{'l' if side > 0 else 'r'}", pts, nrm, 0.022))
    for sp_ in strap_parts:
        parts[sp_.name] = sp_

    # ------------------------------------------------ belt over the apron, iron buckle in front
    belt_occ = np.concatenate([parts["shirt"].pos, parts["shirt_skirt"].pos, apron_pts])
    belt_occ = belt_occ[np.abs(belt_occ[:, 0]) < 0.3]
    belt = G.hull_tube("belt", belt_occ, 1.035, 0.995, lambda yv: c_fixed, lambda yv, th: 0.0035, n_theta=128, n_y=4,
                       hang=0.0, smooth=(0.3, 1.5), y_band=0.02)
    belt = G.merge_seam(belt)
    parts["belt"] = G.add_rim(belt, 0.004, uv_width=0.002)
    # buckle: forged D-ring frame and prong, on the front of the belt
    bp = belt.pos
    front = bp[np.argmax(bp[:, 2])]
    cB = np.array([0.0, 1.015, front[2] + 0.004])
    ax = np.eye(3)
    frame = []
    for (dx, dy, sx, sy) in ((-0.024, 0, 0.007, 0.054), (0.024, 0, 0.007, 0.054), (0, 0.025, 0.055, 0.007),
                             (0, -0.025, 0.055, 0.007)):
        frame.append(_box(cB + np.array([dx, dy, 0.003]), ax, (sx, sy, 0.007)))
    frame.append(_box(cB + np.array([0.004, 0, 0.0065]), ax, (0.044, 0.005, 0.004)))  # prong
    P_, F_ = [], []
    off = 0
    for P0, F0 in frame:
        P_.append(P0)
        F_.append(F0 + off)
        off += len(P0)
    Pb, Fb = np.concatenate(P_), np.concatenate(F_)
    parts["buckle"] = G.Part("buckle", Pb, Fb, np.zeros((len(Pb), 2)) + 0.5, Fb.copy(), None,
                             {"construction": "boxes (forged iron D-frame and prong)"})
    # belt tongue hanging from the buckle
    tongue_pts = np.array([[0.03 + 0.002 * k, 1.012 - 0.012 * k, front[2] + 0.006 + 0.0006 * k] for k in range(9)])
    parts["belt_tongue"] = ribbon("belt_tongue", tongue_pts, np.tile([0, 0, 1.0], (9, 1)), 0.034)

    # ------------------------------------------------ thong bands around the boot shafts
    for s_ in "lr":
        a, b = J[f"calf_{s_}"], J[f"foot_{s_}"]
        bpts = boots_pts[(np.sign(boots_pts[:, 0]) == (1 if s_ == "l" else -1))]
        for k, t in enumerate((0.70, 0.78)):
            band = G.limb_tube(f"band_{s_}{k}", a, b, t - 0.008, t + 0.008, bpts, lambda tt, th: 0.0025, n_theta=40,
                               n_t=3)
            parts[f"boot_band_{s_}{k}"] = G.merge_seam(band)
    return parts


APRON_TOP, APRON_WAIST, APRON_BOTTOM = 1.36, 1.06, 0.50


def apron_edge_distance(p):
    """Distance (m) from a point of the apron to its outline, positive inside (front projection)."""
    X, Y = np.abs(p[:, 0]), p[:, 1]
    top, waist, bottom = APRON_TOP, APRON_WAIST, APRON_BOTTOM
    half = np.where(Y > waist, 0.115 + (0.19 - 0.115) * smoothstep(top - 0.12, waist, Y) ** 1.6,
                    0.19 + 0.05 * (waist - Y) / (waist - bottom))
    d = np.minimum.reduce([half - X, top - Y, Y - bottom])
    cx, cy = half - 0.04, bottom + 0.04
    corner = (X > cx) & (Y < cy)
    d = np.where(corner, 0.04 - np.hypot(X - cx, Y - cy), d)
    return d
