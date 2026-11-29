"""Explore the Anny body controls with real generations and B2A measurements.

  uv run python tools/probes/parameter_sweep.py OUT_DIR

One process, one loaded model. For each normalized control (muscle, weight,
height, proportions) at 0, .25, .5, .75, 1 with the others at 0.5; for age in
years 18..90; and for sex_morph 0..1 (plus a fine step around 0.5), records the
Anny phenotype value used, the model-geometry measurements, the maximum vertex
displacement from the reference body and the geometry QC. Writes
OUT_DIR/parameter_sweep.json and OUT_DIR/parameter_sweep.png.

These are properties of the parametric model output. They are NOT anthropometric
calibrations: "height 0.5" is a backend-normalized value, not a stature.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from agi_forge.character_lab import anthropometry, qc  # noqa: E402
from agi_forge.character_lab.backends.anny_backend import AnnyBackend  # noqa: E402
from agi_forge.character_lab.spec import BackendRef, Body  # noqa: E402

REF = BackendRef("anny", "0.6.2", "anny", "anny")
KEYS = ["stature", "body_volume", "body_surface_area", "waist_circumference_tape", "hip_circumference_tape",
        "thigh_left_circumference_tape", "shoulder_joint_breadth", "hip_joint_breadth", "thigh_length_left",
        "upper_arm_length_left"]
SEXES = {"male_morph": 0.0, "female_morph": 1.0}


def run(backend, body: Body, ref_pos=None) -> dict:
    res = backend.generate(REF, body, "rest")
    m = anthropometry.measure(res.mesh, res.landmarks)
    checks = qc.geometry_checks(res.mesh)
    pos = res.mesh.positions.astype(np.float64)
    row = {
        "body": body.__dict__,
        "anny_age": res.resolved_parameters["phenotype_kwargs"]["age"],
        "measurements": {k: m["measurements"][k]["value"] for k in KEYS if k in m["measurements"]},
        "sections_unavailable": [k for k, s in m.get("sections", {}).items() if not s["ok"]],
        "qc_geometry_ok": qc.all_ok(checks),
        "qc_failed": [c["name"] for c in checks if not c["ok"]],
    }
    if ref_pos is not None:
        row["max_vertex_displacement_from_reference_m"] = round(float(np.linalg.norm(pos - ref_pos, axis=1).max()), 6)
    return row, pos


def main(out_dir: str) -> int:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    backend = AnnyBackend()
    t0 = time.perf_counter()
    result = {"description": __doc__.strip().splitlines()[0], "reference_body": "age 30 y, other controls 0.5",
              "controls": {}, "age": {}, "sex_morph": {}}
    refs = {}
    for sex_name, sex in SEXES.items():
        base = Body(30.0, sex, 0.5, 0.5, 0.5, 0.5)
        row, refs[sex_name] = run(backend, base)
        result.setdefault("reference", {})[sex_name] = row
    for ctrl in ("muscle", "weight", "height", "proportions"):
        for sex_name, sex in SEXES.items():
            rows = []
            for v in (0.0, 0.25, 0.5, 0.75, 1.0):
                body = replace(Body(30.0, sex, 0.5, 0.5, 0.5, 0.5), **{ctrl: v})
                rows.append(run(backend, body, refs[sex_name])[0])
            result["controls"].setdefault(ctrl, {})[sex_name] = rows
    for sex_name, sex in SEXES.items():
        rows = []
        for age in (18.0, 25.0, 35.0, 50.0, 64.0, 75.0, 90.0):
            rows.append(run(backend, Body(age, sex, 0.5, 0.5, 0.5, 0.5), refs[sex_name])[0])
        result["age"][sex_name] = rows
    sex_vals = [0.0, 0.1, 0.2, 0.3, 0.4, 0.45, 0.5 - 1e-6, 0.5, 0.5 + 1e-6, 0.55, 0.6, 0.7, 0.8, 0.9, 1.0]
    prev, rows = None, []
    for s in sex_vals:
        row, pos = run(backend, Body(30.0, s, 0.5, 0.5, 0.5, 0.5), refs["male_morph"])
        if prev is not None:
            row["max_vertex_step_from_previous_m"] = round(float(np.linalg.norm(pos - prev, axis=1).max()), 9)
        prev = pos
        rows.append(row)
    result["sex_morph"]["age_30"] = rows

    # Seed influence: the same requested body with uniform_jitter.v1 amplitude 0.05 under four seeds.
    from agi_forge.character_lab.spec import BodyVariation
    from agi_forge.character_lab.variation import apply_variation

    requested = Body(26.0, 1.0, 0.5, 0.4, 0.38, 0.5)
    seed_rows = []
    for seed in (1, 2, 3, 1):
        eff, rep = apply_variation(seed, requested, BodyVariation("uniform_jitter.v1", 0.05))
        res = backend.generate(REF, eff, "rest")
        m = anthropometry.measure(res.mesh, res.landmarks)["measurements"]
        seed_rows.append({"seed": str(seed), "effective_body": eff.__dict__,
                          "stream": rep["streams_consumed"][0]["name"],
                          "geometry_sha256": res.mesh.geometry_sha256(),
                          "stature": m["stature"]["value"], "body_volume": m["body_volume"]["value"]})
    result["seed_influence"] = {"requested_body": requested.__dict__, "variation": "uniform_jitter.v1, amplitude 0.05",
                                "runs": seed_rows}
    result["elapsed_s_one_process"] = round(time.perf_counter() - t0, 2)
    result["generations"] = 2 + 4 * 2 * 5 + 2 * 7 + len(sex_vals) + len(seed_rows)
    (out / "parameter_sweep.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    plot(result, out / "parameter_sweep.png")
    print(json.dumps({"generations": result["generations"], "elapsed_s": result["elapsed_s_one_process"]}))
    return 0


def plot(result: dict, png: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"male_morph": "#2a78d6", "female_morph": "#eb6834"}  # validated pair (dataviz reference slots 1-2)
    markers = {"male_morph": "o", "female_morph": "s"}  # secondary encoding
    metrics = [("stature", "stature (m)", 1.0), ("body_volume", "body volume (L)", 1000.0),
               ("waist_circumference_tape", "waist tape (m)", 1.0)]
    panels = [(c, "value of the normalized control") for c in ("muscle", "weight", "height", "proportions")] + [("age", "age (years)")]
    fig, axes = plt.subplots(len(metrics), len(panels), figsize=(18, 10), sharey="row", facecolor="#fcfcfb")
    for j, (panel, xlabel) in enumerate(panels):
        for i, (key, label, scale) in enumerate(metrics):
            ax = axes[i, j]
            ax.set_facecolor("#fcfcfb")
            for sex_name in ("male_morph", "female_morph"):
                rows = result["age"][sex_name] if panel == "age" else result["controls"][panel][sex_name]
                xs = [r["body"]["age_years"] if panel == "age" else r["body"][panel] for r in rows]
                ys = [r["measurements"][key] * scale for r in rows]
                ax.plot(xs, ys, color=colors[sex_name], lw=2, marker=markers[sex_name], ms=8,
                        markeredgecolor="#fcfcfb", markeredgewidth=1.5, label=sex_name.replace("_", " "))
                if j == len(panels) - 1:
                    ax.annotate(sex_name.split("_")[0], (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points",
                                va="center", fontsize=9, color="#3d3d3a")
            ax.grid(color="#e6e5e0", lw=0.6)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            for s in ("left", "bottom"):
                ax.spines[s].set_color("#b9b8b0")
            ax.tick_params(colors="#5f5e58", labelsize=9)
            if i == 0:
                ax.set_title(panel, fontsize=12, color="#1f1f1d")
            if i == len(metrics) - 1:
                ax.set_xlabel(xlabel, fontsize=9, color="#5f5e58")
            if j == 0:
                ax.set_ylabel(label, fontsize=10, color="#1f1f1d")
    axes[0, 0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle("Anny 0.6.2 controls vs model-geometry measurements (rest A-pose; one control varied, others 0.5, age 30 y). "
                 "Not anthropometric calibration.", fontsize=11, color="#1f1f1d")
    fig.tight_layout()
    fig.savefig(png, dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
