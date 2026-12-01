"""NPC-01 Ulfar reference: record the approved delivery by content, and compare a new build against it.

    uv run python tools/pipeline/ulfar_reference.py snapshot <approved_dir> --out artifacts/npc-01/ulfar-approved.reference.json
    uv run python tools/pipeline/ulfar_reference.py compare artifacts/npc-01/ulfar-approved.reference.json <build_out_dir> \
        [--approved-dir <approved_dir>] [--report report.json]

`approved_dir` is the approved output (out/npc01/ulfar of feat/forge-npc-01 at 94502a9, preserved read-only in
C:/Users/kaio-/workspace/agi-forge-references/npc-01-ulfar-approved-94502a9). `build_out_dir` is the output of
`agi-forge character build ... --profile final` (bundle/ and glb/). Exit code 1 if anything differs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from importlib import metadata
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from agi_forge.character_lab.pipeline import reference as R  # noqa: E402

VARIANTS = ("engine", "pbr", "static")
CATEGORIES = {  # report the comparison by what a reviewer cares about
    "pos": "geometry", "faces": "geometry", "nrm": "geometry", "uv": "uv", "uvi": "uv",
    "skin_weights": "weights", "weights": "weights"}


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def snapshot(approved: Path, out: Path) -> None:
    build = json.loads((approved / "build.json").read_text(encoding="utf-8"))
    spec = REPO / "specs" / "npc" / "npc-01"
    glbs = {}
    for v in VARIANTS:
        f = approved / "glb" / f"npc-01-ulfar-{v}.glb"
        k = approved / "glb" / f"npc-01-ulfar-{v}.khronos.txt"
        kh = json.loads(k.read_text(encoding="utf-8")) if k.exists() else None
        glbs[v] = {"file": f.name, "bytes": f.stat().st_size, "sha256": sha(f),
                   "khronos": kh and {x: kh[x] for x in ("validator", "numErrors", "numWarnings", "numInfos")},
                   "content": R.glb_digest(f)}
    ref = {
        "schema": "agi-forge.character-lab.reference", "schema_version": "0.1.0",
        "character_id": "npc-01-ulfar",
        "approval": {"by": "owner (responsável)", "date": "2026-12-01", "branch": "feat/forge-npc-01",
                     "commit": "94502a9375d2bc12b15b29db7b03c03d22913513",
                     "code_of_the_assets": "79ca764 (asset code); 9a55e2e..94502a9 changed docs and two lines of "
                                           "the render view parser only",
                     "record": "docs/NPC-01_ULFAR.md (visual approved on 01/12/2026)"},
        "preserved_copy": "C:/Users/kaio-/workspace/agi-forge-references/npc-01-ulfar-approved-94502a9 "
                          "(read-only; SHA-256 list beside it: npc-01-ulfar-approved-94502a9.sha256)",
        "specs": {"anatomy": {"file": "specs/npc/npc-01/npc-01.anatomy.json", "sha256": sha(spec / "npc-01.anatomy.json")},
                  "appearance": {"file": "specs/npc/npc-01/npc-01.appearance.json",
                                 "sha256": sha(spec / "npc-01.appearance.json")}},
        "seed": json.loads((spec / "npc-01.appearance.json").read_text(encoding="utf-8"))["seed"],
        "tools": {"python_packages": {d: metadata.version(d) for d in ("numpy", "scipy", "torch", "anny", "pillow",
                                                                     "pygltflib")},
                  "blender": "Blender 5.3.0 (build 2026-11-10)", "gltf_validator": "2.0.0-dev.3.10",
                  "animation_source": {"file": "agi-art-sources/ual/AnimationLibrary_Godot_Standard.glb",
                                       "sha256": "1b7bf67866360665426bb99e4c71bd619f19b408453c24e30f0c3071601eee5c"}},
        "recorded_build": {"body": {k: build["body"][k] for k in ("geometry_sha256", "texcoord_sha256", "vertices",
                                                                  "triangles", "height_m")},
                           "rig": build["body"]["rig"]["profile"], "bones": build["body"]["rig"]["bones"],
                           "seconds": {k: v.get("seconds") for k, v in build.items()},
                           "skin_texture_size": build["skin"]["size"],
                           "hair_cards": build["hair"]["groom"],
                           "garment_texture_sizes": {k: v["size"] for k, v in build["garment_textures"]["parts"].items()}},
        "bundle": R.bundle_digest(approved),
        "glb": glbs,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(ref, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"reference written: {out} ({out.stat().st_size} bytes)")


def _bundle_findings(ref: dict, new: dict) -> dict:
    found = {}

    def add(cat, msg):
        found.setdefault(cat, []).append(msg)
    for key in ("character_id", "parts_list", "materials", "export_materials", "landmarks", "rig", "rig_bones"):
        for d in R.diff(new.get(key), ref.get(key), key):
            add({"rig": "skeleton", "rig_bones": "skeleton", "landmarks": "landmarks"}.get(key, "materials"), d)
    for part in sorted(set(ref["parts"]) | set(new["parts"])):
        a, b = new["parts"].get(part), ref["parts"].get(part)
        if a is None or b is None:
            add("structure", f"part {part}: {'missing in new' if a is None else 'not in reference'}")
            continue
        for arr in sorted(set(a) | set(b)):
            if a.get(arr) != b.get(arr):
                add(CATEGORIES.get(arr, "geometry"), f"{part}.{arr}: {b.get(arr)} -> {a.get(arr)}")
    for key in ("textures", "export_textures"):
        for d in R.diff(new[key], ref[key], key):
            add("textures", d)
    return found


def _glb_findings(ref: dict, new: dict) -> dict:
    found = {}
    cats = {"meshes": "geometry/uv/weights", "skins": "skeleton", "nodes": "skeleton", "materials": "materials",
            "texture_images": "materials", "images": "textures", "animations": "animations",
            "asset_extras": "metadata", "counts": "structure", "generator": "metadata"}
    for key, cat in cats.items():
        d = R.diff(new.get(key), ref.get(key), key)
        if d:
            found[cat] = found.get(cat, []) + d
    return found


def compare(ref_path: Path, out_dir: Path, approved: Path | None, report: Path | None) -> int:
    ref = json.loads(ref_path.read_text(encoding="utf-8"))
    bundle_new = R.bundle_digest(out_dir / "bundle")
    result = {"reference": str(ref_path), "build": str(out_dir), "bundle": _bundle_findings(ref["bundle"], bundle_new),
              "glb": {}}
    if approved and result["bundle"]:
        result["bundle_numeric"] = {}
        for p in ref["bundle"]["parts_list"]:
            nd = R.numeric_part_diff(approved, out_dir / "bundle", p["file"])
            if any(v != 0.0 for v in nd.values()):
                result["bundle_numeric"][p["name"]] = nd
    for v in VARIANTS:
        f = out_dir / "glb" / f"npc-01-ulfar-{v}.glb"
        if not f.exists():
            result["glb"][v] = {"missing": str(f)}
            continue
        g = ref["glb"][v]
        result["glb"][v] = {"bytes": [g["bytes"], f.stat().st_size],
                            "byte_identical": sha(f) == g["sha256"],
                            "content_differences": _glb_findings(g["content"], R.glb_digest(f))}
    same_bundle = not result["bundle"]
    same_glb = all(not x.get("missing") and not x["content_differences"] for x in result["glb"].values())
    result["verdict"] = "identical content" if same_bundle and same_glb else "DIFFERENT"
    print(f"bundle: {'identical content' if same_bundle else 'differs'}")
    for cat, items in result["bundle"].items():
        print(f"  {cat}: {len(items)} differences, e.g. {items[0]}")
    for v, r in result["glb"].items():
        if r.get("missing"):
            print(f"{v}: missing")
            continue
        state = "byte-identical" if r["byte_identical"] else ("same content" if not r["content_differences"]
                                                               else "differs")
        print(f"{v}: {state} ({r['bytes'][0]} -> {r['bytes'][1]} bytes)")
        for cat, items in r["content_differences"].items():
            print(f"  {cat}: {len(items)} differences, e.g. {items[0]}")
    print(f"verdict: {result['verdict']}")
    if report:
        report.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    return 0 if result["verdict"] == "identical content" else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("snapshot")
    s.add_argument("approved_dir", type=Path)
    s.add_argument("--out", type=Path, default=REPO / "artifacts" / "npc-01" / "ulfar-approved.reference.json")
    c = sub.add_parser("compare")
    c.add_argument("reference", type=Path)
    c.add_argument("build_out", type=Path)
    c.add_argument("--approved-dir", type=Path)
    c.add_argument("--report", type=Path)
    a = ap.parse_args()
    if a.cmd == "snapshot":
        snapshot(a.approved_dir, a.out)
        return 0
    return compare(a.reference, a.build_out, a.approved_dir, a.report)


if __name__ == "__main__":
    sys.exit(main())
