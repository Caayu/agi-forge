"""Cost of the B2 morphology path, measured in one process with the model warm (v0.2B B2).

  uv run python tools/morphology/perf.py OUT_DIR [REPEATS]

For each body: generate() of the original spec 0.2.0 (v0.2A path), of the same body as 0.3.0 with
correctives.v1 (B1 path) and as 0.3.0 with correctives.v1 + a face-and-body morphology (B2 path),
alternating, REPEATS times each (median). Breakdown from the record timings.
"""

from __future__ import annotations

import json
import statistics
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from agi_forge.character_lab.generate import generate  # noqa: E402
from agi_forge.character_lab.morphology import CATALOG, CORRECTIVE_PROFILE_V1, MORPHOLOGY_SCHEMA, MORPHOLOGY_VERSION  # noqa: E402
from agi_forge.character_lab.spec import load_spec, migrate_spec, parse_spec  # noqa: E402

SPECS = ["specs/characters/v0.1B/cl-b02-f26-average.json", "specs/characters/v0.1B/cl-b04-f36-athletic.json",
         "specs/characters/v0.1B/cl-b05-m79-short-slight.json"]
MORPH = {"forehead.height": 0.6, "brow.ridge_projection": 1.0, "chin.height": 0.5, "nose.dorsum_convexity": 1.0,
         "ears.size": 0.8, "cheeks.malar_volume": 0.5, "muscle.chest": 0.5, "frame.shoulder_breadth": 0.5}
KEYS = ("forward", "morphology_apply", "corrective_apply", "corrective_detect", "corrective_reserve", "morphology_qc",
        "anthropometry", "anatomy_qc", "export_glb", "qc_glb", "qc_uv", "generate_total_in_process")


def main(out_dir: str, repeats: int = 5) -> int:
    out = Path(out_dir)
    tmp = Path(tempfile.mkdtemp(prefix="agi-forge-perf-b2-"))
    rows = {}
    for path in SPECS:
        old = load_spec(REPO / path)
        b1 = migrate_spec(old, corrective_profile=CORRECTIVE_PROFILE_V1)[0]
        d = b1.to_json_dict()
        d["morphology"] = {"schema": MORPHOLOGY_SCHEMA, "version": MORPHOLOGY_VERSION, "catalog": CATALOG,
                           "scale_normalization": "anatomical_dimension.v1", "controls": MORPH, "asymmetry": {},
                           "compensation_sets": []}
        b2 = parse_spec(d)
        for s in (old, b1, b2):  # warm-up (imports, model, data, Laplacian)
            generate(s, tmp / "warm" / s.character_id)
        acc = {"v0.2A": {k: [] for k in KEYS}, "B1": {k: [] for k in KEYS}, "B2": {k: [] for k in KEYS}}
        for i in range(repeats):
            for name, s in (("v0.2A", old), ("B1", b1), ("B2", b2)):
                rec = generate(s, tmp / f"{name}-{i}-{s.character_id}")
                for k in KEYS:
                    acc[name][k].append(rec["timings_s"].get(k, 0.0))
        med = {n: {k: round(statistics.median(v), 4) for k, v in a.items()} for n, a in acc.items()}
        base = med["v0.2A"]["generate_total_in_process"]
        rows[old.character_id] = {**med, "ratio_B1": round(med["B1"]["generate_total_in_process"] / base, 3),
                                  "ratio_B2": round(med["B2"]["generate_total_in_process"] / base, 3)}
    report = {"repeats": repeats, "morphology_request": MORPH, "bodies": rows,
              "note": "same process, warm model and data; median of alternating runs; Windows 11 x86_64, torch CPU"}
    out.mkdir(parents=True, exist_ok=True)
    (out / "performance.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: (v["ratio_B1"], v["ratio_B2"], v["B2"]["morphology_apply"], v["B2"]["morphology_qc"]) for k, v in rows.items()}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 5))
