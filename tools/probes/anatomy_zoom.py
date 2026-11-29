"""Close-up software renders of self-intersection regions, intersecting triangles in red.

  uv run python tools/probes/anatomy_zoom.py SPEC.json OUT.png

Regenerates the body from the spec in-process (no GLB needed), runs
anatomy_qc.self_intersections and draws orthographic close-ups around the
eyes, the nose and the small toes. Evidence for the QC report, not a renderer.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from agi_forge.character_lab import anatomy_qc  # noqa: E402
from agi_forge.character_lab.backends import get_backend  # noqa: E402
from agi_forge.character_lab.spec import load_spec  # noqa: E402
from agi_forge.character_lab.variation import apply_variation  # noqa: E402

# (title, keypoint, yaw deg around +Y, pitch deg (camera above = positive), half window m)
VIEWS = [
    ("left eye, front", "left_eye", 0, 0, 0.035),
    ("left eye, side", "left_eye", 90, 0, 0.035),
    ("nose, front", "nose", 0, 0, 0.04),
    ("nose, from below", "nose", 0, -60, 0.04),
    ("left toes, from above", "left_small_toe", 0, 89, 0.06),
    ("left toes, front", "left_small_toe", 0, 0, 0.05),
]


def rot(yaw, pitch):
    a, b = np.radians(yaw), np.radians(pitch)
    ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    return rx @ ry


def main(spec_path: str, png: str) -> int:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection

    spec = load_spec(spec_path)
    body = spec.body if spec.schema_version == "0.1.0" else apply_variation(spec.seed, spec.body, spec.body_variation)[0]
    res = get_backend(spec.backend.name).generate(spec.backend, body, spec.pose)
    p = res.mesh.positions.astype(np.float64)
    t = res.mesh.indices.astype(np.int64)
    pairs = anatomy_qc.self_intersections(p, t)
    red = np.zeros(len(t), dtype=bool)
    red[pairs.ravel()] = True
    light = np.array([0.3, 0.5, 0.8])
    light /= np.linalg.norm(light)
    fig, axes = plt.subplots(1, len(VIEWS), figsize=(4 * len(VIEWS), 4.4), facecolor="white")
    for ax, (title, kp, yaw, pitch, half) in zip(axes, VIEWS):
        c = np.array(res.landmarks["keypoints"][kp])
        q = (p - c) @ rot(-yaw, pitch).T
        tri = q[t]
        keep = (np.abs(tri[:, :, :2]) < half * 1.5).all(axis=(1, 2))
        tri_k, red_k = tri[keep], red[keep]
        fn = np.cross(tri_k[:, 1] - tri_k[:, 0], tri_k[:, 2] - tri_k[:, 0])
        fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-20)
        vis = (fn[:, 2] > 0) | red_k  # intersecting triangles drawn even if back-facing
        tri_k, fn, red_k = tri_k[vis], fn[vis], red_k[vis]
        order = np.argsort(tri_k[:, :, 2].mean(axis=1) + red_k * 10.0)  # red on top
        tri_k, fn, red_k = tri_k[order], fn[order], red_k[order]
        shade = 0.35 + 0.65 * np.clip(np.abs(fn @ light), 0, 1)
        col = np.where(red_k[:, None], np.array([0.85, 0.1, 0.1]), np.array([0.8, 0.66, 0.56]) * shade[:, None])
        ax.add_collection(PolyCollection(tri_k[:, :, :2], facecolors=col, edgecolors=(0, 0, 0, 0.15), linewidths=0.2))
        ax.set_xlim(-half, half)
        ax.set_ylim(-half, half)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title, fontsize=10)
    fig.suptitle(f"{spec.character_id}: {len(pairs)} intersecting triangle pairs (red, drawn on top); "
                 f"windows {2 * VIEWS[0][4] * 100:.0f}-{2 * VIEWS[4][4] * 100:.0f} cm", fontsize=10)
    fig.tight_layout()
    Path(png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png, dpi=110)
    plt.close(fig)
    print(png, len(pairs))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
