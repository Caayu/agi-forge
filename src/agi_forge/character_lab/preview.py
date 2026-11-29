"""Software preview of an exported GLB (reads the file from disk, not the in-memory mesh).

Orthographic views, back-face culling, painter's-algorithm depth sort and
Lambert + ambient shading with matplotlib. Good enough to inspect silhouette,
proportions, orientation and surface defects; not a production renderer.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from agi_forge.character_lab.qc import read_glb_mesh

# name -> yaw in degrees around +Y (0 = camera on +Z looking at the character's front)
VIEWS = {"front": 0.0, "three_quarter": 35.0, "side_left": 90.0, "back": 180.0}


def _yaw(deg: float) -> np.ndarray:
    a = np.radians(deg)
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


def render_glb(glb_path: str | Path, png_path: str | Path, *, title: str | None = None, dpi: int = 110) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection

    _, pos, _, idx = read_glb_mesh(glb_path)
    p = pos.astype(np.float64)
    t = idx.astype(np.int64)
    height = p[:, 1].max()
    base = np.array([0.80, 0.66, 0.56])
    light = np.array([0.35, 0.55, 0.75])
    light /= np.linalg.norm(light)

    panels = list(VIEWS.items()) + [("face_zoom", 0.0)]
    fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 6.4), facecolor="white")
    for ax, (name, yaw) in zip(axes, panels):
        # Rotate the model by -yaw so a camera on +Z sees it from `yaw`.
        q = p @ _yaw(-yaw).T
        tri = q[t]
        fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-20)
        visible = fn[:, 2] > 0  # camera looks down -Z
        tri, fn = tri[visible], fn[visible]
        order = np.argsort(tri[:, :, 2].mean(axis=1))  # far to near
        tri, fn = tri[order], fn[order]
        shade = 0.30 + 0.70 * np.clip(fn @ light, 0, 1)
        colors = np.clip(base[None, :] * shade[:, None], 0, 1)
        ax.add_collection(PolyCollection(tri[:, :, :2], facecolors=colors, edgecolors="none", antialiased=False))
        ax.set_aspect("equal")
        ax.set_title(name.replace("_", " "))
        ax.set_xticks([])
        if name == "face_zoom":
            ax.set_xlim(-0.16, 0.16)
            ax.set_ylim(height - 0.38, height + 0.02)
            ax.set_yticks([])
            continue
        ax.set_xlim(-0.75, 0.75)
        ax.set_ylim(-0.05, max(2.0, height + 0.05))
        ax.axhline(0, color="0.6", lw=0.8)
        ax.set_yticks(np.arange(0, 2.01, 0.25))
        ax.grid(axis="y", color="0.9", lw=0.6)
    axes[0].set_ylabel("height (m), floor at 0")
    fig.suptitle(title or Path(glb_path).name, fontsize=11)
    fig.tight_layout()
    png_path = Path(png_path)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=dpi)
    plt.close(fig)
    return png_path
