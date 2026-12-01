"""Stage `qc.<variant>`: Khronos glTF Validator on the exported GLB (errors fail the build; warnings are recorded
separately) and, for the engine variant in the final profile, the garment/hair-vs-body pose QC along every clip
(tools/npc01/qc_poses.py, unchanged)."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[5]


def run(ctx) -> dict:
    p = ctx.params
    cid, variant = p["character_id"], p["variant"]
    glb = ctx.dep(f"export.{variant}").file(f"{cid}-{variant}.glb")
    node = shutil.which(ctx.env.node) or ctx.env.node
    r = subprocess.run([node, str(REPO / "tools" / "gltf-validator" / "validate.mjs"), str(glb),
                        str(ctx.out / f"{cid}-{variant}.khronos.json")],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    try:
        summary = json.loads(r.stdout)
    except ValueError:
        raise RuntimeError(f"glTF validator failed: {r.stderr[-1500:]}") from None
    (ctx.out / f"{cid}-{variant}.khronos.txt").write_text(r.stdout, encoding="utf-8")
    out = {"khronos": {k: summary[k] for k in ("validator", "numErrors", "numWarnings", "numInfos", "numHints")}}
    ctx.log(f"Khronos {summary['validator']}: {summary['numErrors']} errors, {summary['numWarnings']} warnings, "
            f"{summary['numInfos']} infos")
    if summary["numErrors"]:
        raise RuntimeError(f"Khronos validator: {summary['numErrors']} errors in {glb.name}")
    frames = p["pose_frames"]
    if frames:
        qc_path = ctx.out / f"{cid}-{variant}.qc_poses.json"
        r = subprocess.run([sys.executable, str(REPO / "tools" / "npc01" / "qc_poses.py"), str(glb),
                            "--frames", str(frames), "--report", str(qc_path)], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError("qc_poses failed:\n" + r.stderr[-2000:])
        qc = json.loads(qc_path.read_text())
        # the garments of docs/NPC-01_ULFAR.md §6 (small pieces such as the 18-vertex belt tongue are in the file)
        main = ("shirt", "shirt_skirt", "trousers", "apron", "boots", "belt", "beard")
        table = {clip: {p_: parts[p_]["inside_frac"] for p_ in main if p_ in parts}
                 for clip, parts in qc.items() if isinstance(parts, dict) and parts}
        out["pose_qc"] = {"frames": frames, "inside_fraction": table}
        worst = {clip: max(v, key=v.get) for clip, v in table.items()}
        ctx.log("pose QC, part most inside the body per clip: "
                + ", ".join(f"{c} {p_} {table[c][p_] * 100:.1f} %" for c, p_ in worst.items()))
    return out
