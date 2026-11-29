"""Wall-clock cost of individual CLI generations vs one batch process (not a benchmark: one run each).

  uv run python tools/probes/batch_timing.py SPEC_DIR OUT_JSON

Runs `agi-forge character generate` once per spec (one process each), then
`agi-forge character batch` once over the same specs, with no preview and no UV
checker. Reports wall time per process and the in-process timings from the records.
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def run(cmd: list[str]) -> float:
    t0 = time.perf_counter()
    subprocess.run(cmd, check=True, capture_output=True)
    return time.perf_counter() - t0


def main(spec_dir: str, out_json: str) -> int:
    specs = sorted(Path(spec_dir).glob("*.json"))
    work = Path(tempfile.mkdtemp(prefix="agi-forge-timing-"))
    exe = [sys.executable, "-m", "agi_forge.cli", "character"]
    single = []
    for s in specs:
        out = work / "single" / s.stem
        wall = run(exe + ["generate", str(s), "--out", str(out)])
        rec = json.loads((out / f"{s.stem}.record.json").read_text(encoding="utf-8"))
        single.append({"character_id": s.stem, "process_wall_s": round(wall, 3), "in_process_s": rec["timings_s"]})
    batch_out = work / "batch"
    batch_wall = run(exe + ["batch", spec_dir, "--out", str(batch_out)])
    batch = json.loads((batch_out / "batch.record.json").read_text(encoding="utf-8"))
    same = all(
        json.loads((work / "single" / e["character_id"] / f"{e['character_id']}.record.json").read_text(encoding="utf-8"))
        ["mesh"]["geometry_sha256"] == e["geometry_sha256"] for e in batch["characters"])
    result = {
        "note": "one run each on the machine described in docs/VALIDATION_v0.1B.md; not a benchmark",
        "platform": platform.platform(),
        "specs": len(specs),
        "single_processes": single,
        "single_total_wall_s": round(sum(x["process_wall_s"] for x in single), 3),
        "batch_process_wall_s": round(batch_wall, 3),
        "batch_characters": batch["characters"],
        "batch_in_process_s": batch["timings_s"]["batch_total_in_process"],
        "same_geometry_single_vs_batch": same,
    }
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: result[k] for k in ("single_total_wall_s", "batch_process_wall_s", "batch_in_process_s",
                                             "same_geometry_single_vs_batch")}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
