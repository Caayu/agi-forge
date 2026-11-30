"""Cost of agi-forge.correctives.v1 (v0.2B B1), measured in one process with the model warm.

  uv run python tools/correctives/perf.py OUT_DIR [REPEATS]

For each body: generate() of the original spec 0.2.0 (the v0.2A path) and of the same body as spec
0.3.0 with the profile, alternating, REPEATS times each (median reported). Breakdown from the record
timings: field application, regional detectors, reserve, full generation. The reserve is timed
separately on a declared stress case (toe field halved), since production bodies rarely need it.
"""

from __future__ import annotations

import json
import statistics
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "probes"))
import morph_probe_lib as L  # noqa: E402
import samples as S  # noqa: E402

from agi_forge.character_lab import correctives as C  # noqa: E402
from agi_forge.character_lab.backends.anny_backend import AnnyBackend, corrective_gates  # noqa: E402
from agi_forge.character_lab.generate import generate  # noqa: E402
from agi_forge.character_lab.morphology import CORRECTIVE_PROFILE_V1  # noqa: E402
from agi_forge.character_lab.spec import load_spec, migrate_spec  # noqa: E402

SPECS = ["specs/characters/v0.1B/cl-b02-f26-average.json", "specs/characters/v0.1B/cl-b04-f36-athletic.json",
         "specs/characters/v0.1B/cl-b05-m79-short-slight.json"]
KEYS = ("forward", "corrective_apply", "corrective_detect", "corrective_reserve", "anthropometry", "anatomy_qc",
        "export_glb", "qc_glb", "qc_uv", "generate_total_in_process")


def med(xs):
    return round(statistics.median(xs), 4)


def main(out_dir: str, repeats: int = 5) -> int:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="agi-forge-perf-"))
    warm = load_spec(L.REPO / SPECS[0])
    generate(warm, tmp / "warm")  # import + model load
    generate(migrate_spec(warm, corrective_profile=CORRECTIVE_PROFILE_V1)[0], tmp / "warm1")  # data load + Laplacian
    rows = {}
    for path in SPECS:
        old = load_spec(L.REPO / path)
        new = migrate_spec(old, corrective_profile=CORRECTIVE_PROFILE_V1)[0]
        t_old, t_new = {k: [] for k in KEYS}, {k: [] for k in KEYS}
        for i in range(repeats):
            for spec, acc in ((old, t_old), (new, t_new)):
                rec = generate(spec, tmp / f"{spec.character_id}-{spec.schema_version}-{i}")
                for k in KEYS:
                    acc[k].append(rec["timings_s"].get(k, 0.0))
        ratio = statistics.median(t_new["generate_total_in_process"]) / statistics.median(t_old["generate_total_in_process"])
        rows[old.character_id] = {"spec_0.2.0_v0.2A_path": {k: med(v) for k, v in t_old.items()},
                                  "spec_0.3.0_correctives_v1": {k: med(v) for k, v in t_new.items()},
                                  "ratio_total": round(ratio, 3)}
    # reserve on a declared stress case (toe field halved): not a production configuration
    pm = L.ProbeModel()
    data = AnnyBackend().corrective_data(L.REF, pm.base, CORRECTIVE_PROFILE_V1)
    toe = next(f for f in data.fields if f.id == "toes.lateral_separation")
    half = replace(data, fields=tuple(replace(f, deltas=f.deltas * 0.5) if f.id == toe.id else f for f in data.fields))
    b = S.body(age=30, sex=0.5, height=0.5)
    pos = pm.rest(b, production=True)
    res = []
    for _ in range(repeats):
        o = C.apply_profile(pos, pm.faces, half, corrective_gates(b))
        res.append(o.timings_s["corrective_reserve"])
    reserve = {"case": "toe field x0.5, age 30, sex 0.5, height 0.5 (declared stress case)",
               "reserve_used": o.report["reserve"]["used"], "status": o.report["status"],
               "reserve_s_median": med(res)}
    # full detector, for reference (validation only; the generate() path runs it inside anatomy_qc as before)
    t = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        C.region_pairs(pos, pm.faces, np.arange(len(pm.faces)))
        t.append(time.perf_counter() - t0)
    report = {"repeats": repeats, "bodies": rows, "reserve_stress": reserve, "full_detector_s_median": med(t),
              "note": "same process, model and corrective data warm; median of alternating runs; Windows 11 x86_64, "
                      "torch CPU; anatomy_qc (full detector, advisory) runs on both paths as in v0.2A"}
    (out / "performance.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 5))
