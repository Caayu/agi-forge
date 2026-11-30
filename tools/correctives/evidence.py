"""Visual evidence of agi-forge.correctives.v1 on real generated geometry (v0.2B B1).

  uv run python tools/correctives/evidence.py OUT_DIR

Software renders (matplotlib) of the production rest geometry before and after the profile, for
the pinned CL-B03 bodies and CL-B04 bodies. Each sheet shows close-ups with shading, wireframe,
intersecting triangles coloured by pair-plane depth, the corrective displacement |d| as a colour
map, and (lips) sagittal and horizontal lip-contour sections through the commissure, before vs
after, plus the jaw-open state. These are captures of the real meshes, not illustrations.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "probes"))
import morph_probe_lib as L  # noqa: E402
import samples as S  # noqa: E402

from agi_forge.character_lab import correctives as C  # noqa: E402
from agi_forge.character_lab.backends.anny_backend import AnnyBackend, corrective_gates  # noqa: E402
from agi_forge.character_lab.morphology import CORRECTIVE_PROFILE_V1  # noqa: E402


def render(ax, pos, faces, centre, half, yaw, pitch, *, face_rgb=None, wire=False, title=""):
    from matplotlib.collections import PolyCollection

    q = (pos - centre) @ L.rot(yaw, pitch).T
    tri = q[faces]
    keep = (np.abs(tri[:, :, 0]) < half * 1.4).all(1) & (np.abs(tri[:, :, 1]) < half * 1.4).all(1)
    idx = np.flatnonzero(keep)
    tri = tri[idx]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-20)
    vis = fn[:, 2] > 0
    idx, tri, fn = idx[vis], tri[vis], fn[vis]
    order = np.argsort(tri[:, :, 2].mean(1))
    light = np.array([0.3, 0.5, 0.8]) / np.linalg.norm([0.3, 0.5, 0.8])
    shade = 0.35 + 0.65 * np.clip(fn[order] @ light, 0, 1)
    base = np.tile(np.array([0.84, 0.70, 0.60]), (len(order), 1)) if face_rgb is None else face_rgb[idx[order]]
    ax.add_collection(PolyCollection(tri[order][:, :, :2], facecolors=np.clip(base * shade[:, None], 0, 1),
                                     edgecolors=(0, 0, 0, 0.35) if wire else "none", linewidths=0.25 if wire else 0))
    ax.set_xlim(-half, half)
    ax.set_ylim(-half, half)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=7)


def depth_colors(n_faces, pairs, depths, vmax):
    import matplotlib.cm as cm

    rgb = np.tile(np.array([0.84, 0.70, 0.60]), (n_faces, 1))
    for (a, b), d in zip(pairs, depths):
        c = cm.inferno(0.25 + 0.75 * min(1.0, d / vmax))[:3]
        rgb[a] = rgb[b] = c
    return rgb


def disp_colors(faces, mag, vmax):
    import matplotlib.cm as cm

    return cm.viridis(np.clip(mag[faces].mean(1) / vmax, 0, 1))[:, :3]


def section(pos, faces, axis, value, keep):
    """Segments of the mesh cut by the plane pos[:, axis] = value, restricted to triangles `keep`."""
    segs = []
    for t in faces[keep]:
        p = pos[t]
        s = p[:, axis] - value
        pts = []
        for i in range(3):
            a, b = p[i], p[(i + 1) % 3]
            sa, sb = s[i], s[(i + 1) % 3]
            if (sa < 0) != (sb < 0):
                pts.append(a + (b - a) * (sa / (sa - sb)))
        if len(pts) == 2:
            segs.append(pts)
    return np.array(segs)


def main(out_dir: str) -> int:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pm = L.ProbeModel()
    data = AnnyBackend().corrective_data(L.REF, pm.base, CORRECTIVE_PROFILE_V1)
    f = pm.faces
    lips = next(x for x in data.fields if x.id.startswith("lips"))
    toes = next(x for x in data.fields if x.id.startswith("toes"))
    index = {}

    def run(b):
        pos0 = pm.rest(b, production=True)
        o = C.apply_profile(pos0, f, data, corrective_gates(b))
        return pos0, o.positions, o.report

    # ------------------------------------------------------------------ lips
    for name, b in S.PINNED_CL_B03.items():
        pos0, pos1, rep = run(b)
        mag = np.linalg.norm(pos1 - pos0, axis=1) * 1000
        mouth = lips.detect_regions["mouth"]
        det0 = C.detect(pos0, f, {"m": mouth})["m"]
        det1 = C.detect(pos1, f, {"m": mouth})["m"]
        centre = pos0[lips.separation_vertices].mean(0)
        # the left commissure: centroid of the intersecting triangles at x > 0 (character's left)
        cen = pos0[f[det0["pairs"].ravel()]].mean(1)
        corner = cen[cen[:, 0] > 0].mean(0)
        fig, ax = plt.subplots(3, 4, figsize=(16, 12.5))
        vmax_d = max(0.05, float(det0["depths"].max() * 1000) if len(det0["depths"]) else 0.05) / 1000
        for j, (p, d, lab) in enumerate(((pos0, det0, "before (spec 0.3.0, profile none)"), (pos1, det1, "after agi-forge.correctives.v1"))):
            rgb = depth_colors(len(f), d["pairs"], d["depths"], vmax_d)
            render(ax[j, 0], p, f, centre, 0.035, 0, 0, face_rgb=rgb, title=f"{lab}: front ({len(d['pairs'])} pairs, red-yellow = depth)")
            render(ax[j, 1], p, f, corner, 0.009, 55, -25, face_rgb=rgb, wire=True,
                   title=f"{lab}: left commissure, 3x zoom, wireframe")
            render(ax[j, 2], p, f, corner, 0.009, 75, 20, face_rgb=rgb, wire=True,
                   title=f"{lab}: left commissure from the side-above")
        render(ax[0, 3], pos1, f, centre, 0.035, 0, 0, face_rgb=disp_colors(f, mag, 0.35),
               title=f"corrective |d| (0-0.35 mm, max {mag.max():.3f} mm)")
        render(ax[1, 3], pos1, f, corner, 0.009, 55, -25, face_rgb=disp_colors(f, mag, 0.35), wire=True,
               title="|d| at the commissure, wireframe")
        # lip contours near the commissure: horizontal section at its height and a sagittal section through it,
        # +-4 mm around it, so sub-millimetre changes are visible
        near = np.linalg.norm(pos0[f].mean(1) - corner, axis=1) < 0.006
        for k, (axis, val, xy, ttl) in enumerate(((1, corner[1], (0, 2), "horizontal section at the commissure (x, z), mm"),
                                                  (0, corner[0], (2, 1), "sagittal section through the commissure (z, y), mm"))):
            a = ax[2, k]
            for p, col, lab in ((pos0, "tab:red", "before"), (pos1, "tab:blue", "after")):
                sg = section(p, f, axis, val, near)
                if len(sg):
                    a.add_collection(LineCollection((sg[:, :, list(xy)] - corner[list(xy)]) * 1000, colors=col,
                                                    linewidths=0.9, label=lab))
            a.set_xlim(-4, 4)
            a.set_ylim(-4, 4)
            a.set_aspect("equal")
            a.grid(alpha=0.3)
            a.set_title(ttl, fontsize=7)
            a.legend(fontsize=7)
        # jaw open with the same corrective delta
        pj = pm.rest(b, fa={"jawOpen": 0.5})
        pjc = pj + (pos1 - pos0)
        dj = C.detect(pjc, f, {"m": mouth})["m"]
        render(ax[2, 2], pjc, f, centre, 0.035, 25, 0, face_rgb=depth_colors(len(f), dj["pairs"], dj["depths"], vmax_d),
               title=f"after, jawOpen 0.5 ({len(dj['pairs'])} pairs)")
        teeth = ~pm.body_mask
        render(ax[2, 3], pos1, f, centre, 0.035, 0, -60, face_rgb=np.where(teeth[f].all(1)[:, None], [0.4, 0.6, 0.9],
                                                                           disp_colors(f, mag, 0.35)),
               title=f"from below: separate parts (eyes, teeth, tongue; blue) moved {float(mag[teeth].max()):.4f} mm")
        fig.suptitle(f"CL-B03 {name}: real Anny 0.6.2 rest mesh before/after agi-forge.correctives.v1 "
                     f"(status {rep['status']}, total max {rep['total_max_displacement_mm']} mm)", fontsize=10)
        fig.tight_layout()
        png = out / f"cl-b03_{name}.png"
        fig.savefig(png, dpi=105)
        plt.close(fig)
        index[png.name] = {"body": vars(b), "status": rep["status"], "pairs_before": int(len(det0["pairs"])),
                           "pairs_after": int(len(det1["pairs"])), "max_displacement_mm": round(float(mag.max()), 4),
                           "teeth_and_other_parts_max_displacement_mm": round(float(mag[teeth].max()), 6),
                           "jaw_open_0.5_pairs_after": int(len(dj["pairs"]))}

    # ------------------------------------------------------------------ toes
    toe_bodies = {"cl-b04-f36-athletic": S.repository_bodies()["repo_cl-b04-f36-athletic"],
                  "cl-c03-x41-measured": S.repository_bodies()["repo_cl-c03-x41-measured"],
                  "grid_s0.5_h0.725_age42": S.body(age=42, sex=0.5, height=0.725)}
    for name, b in toe_bodies.items():
        pos0, pos1, rep = run(b)
        mag = np.linalg.norm(pos1 - pos0, axis=1) * 1000
        foot = toes.detect_regions["left_foot"]
        det0 = C.detect(pos0, f, {"m": foot})["m"]
        det1 = C.detect(pos1, f, {"m": foot})["m"]
        sep = toes.separation_vertices[pos0[toes.separation_vertices][:, 0] > 0]
        overview = pos0[sep].mean(0)
        centre = pos0[f[det0["pairs"].ravel()]].mean((0, 1)) if len(det0["pairs"]) else overview
        vmax_d = max(0.05, float(det0["depths"].max() * 1000) if len(det0["depths"]) else 0.05) / 1000
        fig, ax = plt.subplots(2, 4, figsize=(16, 8.6))
        for j, (p, d, lab) in enumerate(((pos0, det0, "before"), (pos1, det1, "after"))):
            rgb = depth_colors(len(f), d["pairs"], d["depths"], vmax_d)
            render(ax[j, 0], p, f, overview, 0.045, 0, 89, face_rgb=rgb, title=f"{lab}: left toes from above ({len(d['pairs'])} pairs)")
            render(ax[j, 1], p, f, centre, 0.009, 0, 89, face_rgb=rgb, wire=True,
                   title=f"{lab}: contact zone from above, zoom, wireframe")
            render(ax[j, 2], p, f, centre, 0.009, 0, 12, face_rgb=rgb, wire=True,
                   title=f"{lab}: contact zone from the front, low, wireframe")
        render(ax[0, 3], pos1, f, overview, 0.045, 0, 89, face_rgb=disp_colors(f, mag, 0.6),
               title=f"corrective |d| (0-0.6 mm, max {mag.max():.3f} mm)")
        render(ax[1, 3], pos1, f, centre, 0.009, 0, 12, face_rgb=disp_colors(f, mag, 0.6), wire=True,
               title=f"|d| lateral; toes vertical displacement max "
                     f"{float(np.abs(pos1 - pos0)[toes.separation_vertices, 1].max() * 1000):.4f} mm")
        fig.suptitle(f"CL-B04 {name}: real Anny 0.6.2 rest mesh before/after agi-forge.correctives.v1 "
                     f"(status {rep['status']}, total max {rep['total_max_displacement_mm']} mm)", fontsize=10)
        fig.tight_layout()
        png = out / f"cl-b04_{name}.png"
        fig.savefig(png, dpi=105)
        plt.close(fig)
        index[png.name] = {"body": vars(b), "status": rep["status"], "pairs_before_left": int(len(det0["pairs"])),
                           "pairs_after_left": int(len(det1["pairs"])), "max_displacement_mm": round(float(mag.max()), 4),
                           "toes_max_displacement_mm": round(float(mag[toes.separation_vertices].max()), 4),
                           "toes_max_vertical_displacement_mm": round(float(np.abs(pos1 - pos0)[toes.separation_vertices, 1].max() * 1000), 6)}
    (out / "evidence.json").write_text(json.dumps(index, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(index, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
