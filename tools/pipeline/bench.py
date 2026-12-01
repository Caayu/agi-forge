"""Run one `agi-forge character build` and record its timings with the machine's condition.

    uv run python tools/pipeline/bench.py <name> --record-dir artifacts/npc-01c/bench -- <build arguments...>

Before and after the build it samples the CPU load and lists the processes that would make numbers incomparable
(Blender, other Python builds, the AGI Engine/Motion executables). The record holds the build manifest's timings
per stage (generation, assembly, export, QC, render and cache verification separated) and the wall time of the
whole command, including interpreter start and imports.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
WATCH = ("blender", "agi_", "ag-engine", "python", "node", "cl", "link", "ninja", "msbuild", "cmake", "clang")


def machine_state() -> dict:
    ps = ("$l=(Get-CimInstance Win32_Processor | Measure-Object -Property LoadPercentage -Average).Average;"
          "$p=Get-Process | Where-Object { $_.CPU -ne $null } | Sort-Object CPU -Descending | Select-Object -First 25 "
          "Name,Id,@{n='cpu_s';e={[math]::Round($_.CPU,1)}};"
          "@{load_percent=$l; processes=$p} | ConvertTo-Json -Depth 3")
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True, timeout=60)
        d = json.loads(r.stdout)
    except Exception as e:  # informative only
        return {"error": str(e)}
    procs = d.get("processes") or []
    return {"cpu_load_percent": d.get("load_percent"),
            "relevant_processes": [p for p in procs if str(p["Name"]).lower().startswith(WATCH)]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--record-dir", type=Path, default=REPO / "artifacts" / "npc-01c" / "bench")
    ap.add_argument("--note", default="")
    argv = sys.argv[1:]
    if "--" not in argv:
        ap.error("give the build arguments after --")
    k = argv.index("--")
    a = ap.parse_args(argv[:k])
    args = argv[k + 1:]
    out = Path(args[args.index("--out") + 1])
    before = machine_state()
    t0 = time.perf_counter()
    code = subprocess.call([sys.executable, "-m", "agi_forge.cli", "character", "build", *args])
    wall = time.perf_counter() - t0
    after = machine_state()
    m = json.loads((out / "build-manifest.json").read_text(encoding="utf-8"))
    rec = {"name": a.name, "note": a.note, "command": "agi-forge character build " + " ".join(args),
           "exit_code": code, "command_wall_s": round(wall, 2), "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "machine_before": before, "machine_after": after, "profile": m["profile"],
           "character_id": m["character_id"], "seconds": m["seconds"], "counts": m["counts"],
           "stages": [{k: s.get(k) for k in ("stage", "kind", "status", "reason", "seconds", "bytes")}
                      for s in m["stages"]]}
    a.record_dir.mkdir(parents=True, exist_ok=True)
    (a.record_dir / f"{a.name}.json").write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    print(f"bench {a.name}: exit {code}, command wall {wall:.1f} s, load before {before.get('cpu_load_percent')} % "
          f"after {after.get('cpu_load_percent')} %")
    return code


if __name__ == "__main__":
    sys.exit(main())
