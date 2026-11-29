"""Feasibility probe for Anny local changes (especially facial) — evaluation only, NOT the Morphology Engine.

  uv run python tools/probes/local_changes_feasibility.py OUT_DIR

Builds an Anny model with local_changes="all" (rig/topology `anny`, license
allowlist unchanged) next to the v0.1A configuration and measures:
- cost: model build/load time, cache files written;
- inventory: local-change labels, grouped by body region from their names;
- neutrality: with every local change at 0, is the rest geometry identical to
  the v0.1A model (bit-exact or within round-off)?
- per facial label: displacement magnitude at +/-1, number of vertices moved
  (> 0.1 mm), share of moved vertices inside the head region, and whether the
  result passes geometry QC and adds self-intersections;
- a visual: neutral face vs a few facial local changes at +/-1.
Writes OUT_DIR/local_changes_feasibility.json and .png.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from agi_forge.character_lab import anatomy_qc, qc  # noqa: E402
from agi_forge.character_lab.backends import anny_backend  # noqa: E402
from agi_forge.character_lab.mesh import HumanMesh  # noqa: E402

FACE_REGIONS = ("head", "forehead", "eyebrows", "neck", "eye", "nose", "mouth", "ear", "chin", "cheek")
# Front-view showcase; the first label of each group that exists is drawn.
SHOWCASE_CANDIDATES = [["nose-scale-horiz-incr"], ["chin-prominent-incr"], ["mouth-scale-horiz-incr"], ["head-fat-incr"],
                       ["l-eye-scale-incr", "l-eye-size-incr"], ["l-cheek-bones-incr", "l-cheek-volume-incr"]]


def _gltf(rest: np.ndarray) -> np.ndarray:
    pos = rest @ anny_backend.ANNY_TO_GLTF.T
    pos[:, 1] -= pos[:, 1].min()
    return pos


def main(out_dir: str) -> int:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    anny, torch = anny_backend._import_anny()
    cache = anny_backend.default_cache_dir()
    anny.paths.set_anny_cache_path(cache)
    before = {p.name for p in cache.rglob("*") if p.is_file()}

    def build(local):
        t0 = time.perf_counter()
        m = anny.Anny(rig="anny", topology="anny", local_changes=local, facial_actions="none", phenotypes="default",
                      extrapolate_phenotypes=False, skinning_method="lbs").to(dtype=torch.float64)
        return m, time.perf_counter() - t0

    base, t_base = build("none")
    full, t_full_first = build("all")
    _, t_full_again = build("all")  # second construction in the same process: cache hit
    written = sorted({p.name for p in cache.rglob("*") if p.is_file()} - before)
    sizes = {n: next(cache.rglob(n)).stat().st_size for n in written}

    age, _ = anny_backend.AnnyBackend.age_years_to_anny(30.0)
    ph = {"gender": 0.0, "age": age, "muscle": 0.5, "weight": 0.5, "height": 0.5, "proportions": 0.5}
    phk = {k: torch.tensor([v], dtype=torch.float64) for k, v in ph.items()}
    with torch.no_grad():
        r_base = base(phenotype_kwargs=phk)["rest_vertices"][0].numpy()
        r_zero = full(phenotype_kwargs=phk)["rest_vertices"][0].numpy()
    faces = full.faces.cpu().numpy()
    labels = list(full.local_change_labels)

    def region(lbl):
        parts = re.split(r"[-_]", lbl)
        return parts[1] if parts[0] in ("l", "r") and len(parts) > 1 else parts[0]

    by_region: dict[str, list[str]] = {}
    for lbl in labels:
        by_region.setdefault(region(lbl), []).append(lbl)

    p0 = _gltf(r_zero)
    h = p0[:, 1].max()
    head_mask = p0[:, 1] > h - 0.26  # head + upper neck band
    base_anat = anatomy_qc.analyze(HumanMesh(p0.astype(np.float32), faces.astype(np.uint32)))["self_intersections_by_kind"]

    facial = [lbl for lbl in labels if region(lbl) in FACE_REGIONS]
    per_label = {}
    t0 = time.perf_counter()
    for lbl in facial:
        row = {}
        for sign in (-1.0, 1.0):
            with torch.no_grad():
                r = full(phenotype_kwargs=phk, local_changes_kwargs={lbl: sign})["rest_vertices"][0].numpy()
            d = np.linalg.norm(r - r_zero, axis=1)
            moved = d > 1e-4
            p = _gltf(r)
            mesh = HumanMesh(p.astype(np.float32), faces.astype(np.uint32))
            checks = qc.geometry_checks(mesh)
            anat = anatomy_qc.analyze(mesh)["self_intersections_by_kind"]
            row["minus" if sign < 0 else "plus"] = {
                "max_displacement_mm": round(float(d.max() * 1000), 3),
                "vertices_moved_gt_0.1mm": int(moved.sum()),
                "share_moved_in_head_band": round(float(head_mask[moved].mean()) if moved.any() else 1.0, 4),
                "geometry_qc_ok": qc.all_ok(checks),
                "body_self_intersections_delta": anat["body_body"] - base_anat["body_body"],
                "eye_contact_delta": anat["body_part"] - base_anat["body_part"],
            }
        per_label[lbl] = row
    t_eval = time.perf_counter() - t0

    report = {
        "anny": anny.__version__,
        "configuration": {"rig": "anny", "topology": "anny", "local_changes": "all", "facial_actions": "none",
                          "license": "same data subtrees as v0.1A (mpfb2 targets, CC0); no SMPL/SMPL-X"},
        "cost_s": {"build_v01a_config": round(t_base, 3), "build_local_changes_all_first": round(t_full_first, 3),
                   "build_local_changes_all_again_same_process": round(t_full_again, 3),
                   "evaluate_all_facial_labels_both_signs": round(t_eval, 2)},
        "cache_files_written": sizes,
        "local_change_labels": len(labels),
        "labels_by_region": {k: len(v) for k, v in sorted(by_region.items())},
        "facial_labels": len(facial),
        "labels": {k: v for k, v in sorted(by_region.items())},
        "label_semantics": "each label is a signed pair from MakeHuman targets: +1 applies the '-incr'/'-up'/'-out'... target, "
                           "-1 its opposite; the 'measure-*' group are MakeHuman measurement modifiers (relevant to A2B)",
        "neutrality_with_all_local_changes_zero": {
            "max_abs_difference_vs_v01a_model_m": float(np.abs(r_zero - r_base).max()),
            "bit_exact": bool(np.array_equal(r_zero, r_base)),
        },
        "baseline_self_intersections": base_anat,
        "facial_label_effects": per_label,
        "summary": {
            "labels_failing_geometry_qc": sorted(k for k, v in per_label.items() if not (v["minus"]["geometry_qc_ok"] and v["plus"]["geometry_qc_ok"])),
            "labels_adding_body_self_intersections": sorted(k for k, v in per_label.items()
                                                            if v["minus"]["body_self_intersections_delta"] > 0 or v["plus"]["body_self_intersections_delta"] > 0),
            "labels_moving_vertices_outside_head_band": sorted(k for k, v in per_label.items()
                                                               if min(v["minus"]["share_moved_in_head_band"], v["plus"]["share_moved_in_head_band"]) < 0.99),
            "max_displacement_mm_range": [min(min(v["minus"]["max_displacement_mm"], v["plus"]["max_displacement_mm"]) for v in per_label.values()),
                                          max(max(v["minus"]["max_displacement_mm"], v["plus"]["max_displacement_mm"]) for v in per_label.values())],
        },
    }
    (out / "local_changes_feasibility.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n")
    showcase = [next(c for c in group if c in labels) for group in SHOWCASE_CANDIDATES if any(c in labels for c in group)]
    _plot(full, phk, r_zero, faces, showcase, out / "local_changes_feasibility.png")
    print(json.dumps({k: report[k] for k in ("cost_s", "local_change_labels", "facial_labels", "labels_by_region",
                                             "neutrality_with_all_local_changes_zero", "summary")}, indent=1))
    return 0


def _plot(model, phk, r_zero, faces, labels, png):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    import torch

    def draw(ax, rest, title):
        p = _gltf(rest)
        h = p[:, 1].max()
        tri = p[faces]
        keep = (tri[:, :, 1] > h - 0.3).all(axis=1)
        tri = tri[keep]
        fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-20)
        vis = fn[:, 2] > 0
        tri, fn = tri[vis], fn[vis]
        order = np.argsort(tri[:, :, 2].mean(axis=1))
        light = np.array([0.35, 0.55, 0.75]) / np.linalg.norm([0.35, 0.55, 0.75])
        shade = 0.3 + 0.7 * np.clip(fn[order] @ light, 0, 1)
        ax.add_collection(PolyCollection(tri[order][:, :, :2], facecolors=np.array([0.8, 0.66, 0.56]) * shade[:, None],
                                         edgecolors="none"))
        ax.set_xlim(-0.12, 0.12)
        ax.set_ylim(h - 0.28, h + 0.01)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(title, fontsize=9)

    fig, axes = plt.subplots(2, len(labels) + 1, figsize=(2.6 * (len(labels) + 1), 6.4))
    draw(axes[0, 0], r_zero, "neutral (all 0)")
    axes[1, 0].axis("off")
    for j, lbl in enumerate(labels, start=1):
        for i, sign in enumerate((-1.0, 1.0)):
            with torch.no_grad():
                r = model(phenotype_kwargs=phk, local_changes_kwargs={lbl: sign})["rest_vertices"][0].numpy()
            draw(axes[i, j], r, f"{lbl} = {sign:+.0f}")
    fig.suptitle("Anny 0.6.2 local changes (feasibility probe): male morph, 30 y, other controls 0.5; front orthographic",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(png, dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    sys.exit(main(sys.argv[1]))
