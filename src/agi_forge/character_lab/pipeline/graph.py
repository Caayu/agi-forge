"""The stage graph of one character build: for every stage, its dependencies, the effective parameters that change
its output, the upstream files it reads, the code it runs and the tools that shape its numbers.

    body ──┬── eyes ──── hair ──┬── weights ──┐
           ├── garments ────────┘             │
           │      └── garment_texture.<part> ─┤   (8 textured parts, one bake each)
           └── skin ──────────────────────────┴── assemble ──┬── export.<variant> ── qc.<variant>
                                                              └── render.<views>   (on request)

`eyes` reads only the body; `hair` reads the body and the eye fit; `weights` reads every part's geometry (body,
eyes, garments, hair) and the ponytail tie point; a garment texture reads its own part and the body joints; the
skin reads only the body. The assembly is the single place where everything meets; the exports read the bundle.
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from agi_forge.character_lab.pipeline import sources
from agi_forge.character_lab.pipeline.build_spec import ANIMATION_SETS, CharacterBuild
from agi_forge.character_lab.pipeline.profiles import Profile
from agi_forge.character_lab.pipeline.steps import parts as PARTS
from agi_forge.character_lab.pipeline.files import sha256_file
from agi_forge.character_lab.pipeline.store import Entry

PIPELINE_VERSION = "agi-forge.character-pipeline.v1"
PY_TOOLS = ("python", "numpy", "scipy", "pillow")
STEPS = "agi_forge.character_lab.pipeline.steps."


@dataclass
class Environment:
    """External tools and sources. Their paths are environment, not inputs: only content/versions are hashed."""
    blender: str = os.environ.get("AGI_FORGE_BLENDER",
                                  r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe")
    art_sources: Path = Path(os.environ.get("AGI_ART_SOURCES", str(sources.REPO.parent / "agi-art-sources")))
    node: str = os.environ.get("AGI_FORGE_NODE", "node")
    workers: int = max(1, min(14, (os.cpu_count() or 4) - 2))
    tool_cache: Path | None = None

    def external_version(self, name: str) -> str:
        if name == "blender":
            if not Path(self.blender).exists():
                raise RuntimeError(f"Blender not found at {self.blender} (set AGI_FORGE_BLENDER)")
            return sources.executable_version(self.blender, ["--version"], self.tool_cache)
        if name == "validator":
            pkg = sources.REPO / "tools" / "gltf-validator" / "node_modules" / "gltf-validator" / "package.json"
            if not pkg.exists():
                raise RuntimeError("glTF validator not installed: run `npm ci` in tools/gltf-validator")
            node = shutil.which(self.node) or self.node
            return (f"gltf-validator {json.loads(pkg.read_text())['version']}; "
                    f"node {sources.executable_version(node, ['--version'], self.tool_cache)}")
        raise KeyError(name)

    def animation_file(self, set_name: str, sha256: str) -> Path:
        p = self.art_sources / ANIMATION_SETS[set_name]["file"]
        if not p.exists():
            raise RuntimeError(f"animation source not found: {p} (set AGI_ART_SOURCES)")
        if sha256_file(p) != sha256:
            raise RuntimeError(f"{p}: SHA-256 differs from the registered animation set {set_name}")
        return p


@dataclass
class StageContext:
    build: CharacterBuild
    params: dict  # exactly the parameters hashed into the fingerprint
    env: Environment
    deps: dict  # stage name -> Entry
    out: Path  # private output directory, renamed into the store on success
    log: Callable[[str], None]
    progress: Callable[[str, int, int], None]

    def dep(self, name: str) -> Entry:
        return self.deps[name]


@dataclass
class StageDef:
    name: str
    kind: str  # generation | assembly | export | qc | render
    deps: tuple
    run: Callable[[StageContext], dict]
    params: dict
    modules: tuple  # entry modules; their agi_forge import closure is hashed
    inputs: Callable[[dict], dict] | None = None  # deps -> {label: sha256}; default: every output of every dep
    files: tuple = ()  # repo scripts run by the stage (hashed)
    data: tuple = ()  # data files/directories read by the stage (hashed)
    tools: tuple = PY_TOOLS
    externals: tuple = ()
    version: str = "1"  # bump when the contract changes in a way the hashed code cannot show
    description: str = ""

    def input_hashes(self, deps: dict) -> dict:
        if self.inputs is not None:
            return self.inputs(deps)
        return {f"{d}/{rel}": meta["sha256"] for d in self.deps for rel, meta in sorted(deps[d].outputs().items())}


def files_of(*spec):
    def f(deps):
        return {f"{d}/{rel}": deps[d].sha(rel) for d, rel in spec}
    return f


def _authoring_texture(rel: str) -> bool:
    return rel.startswith("textures/") and rel.count("/") == 1


def _weights_inputs(deps: dict) -> dict:
    out = {"body/body.npz": deps["body"].sha("body.npz"), "body/report.json": deps["body"].sha("report.json"),
           "hair/report.json": deps["hair"].sha("report.json"),
           "garments/report.json": deps["garments"].sha("report.json")}
    for part, owner in PARTS.part_sources(deps["garments"].report()["parts"], deps["hair"].report()["parts"]):
        out[f"{owner}/{part['file']}"] = deps[owner].sha(part["file"])
    return out


def _export_inputs(deps: dict) -> dict:
    out = {f"assemble/{r}": m["sha256"] for r, m in sorted(deps["assemble"].outputs().items())
           if (r.startswith(("parts/", "textures/")) or r == "bundle_export.json") and not _authoring_texture(r)}
    out["body/report.json"] = deps["body"].sha("report.json")
    return out


def _render_inputs(deps: dict) -> dict:
    return {f"assemble/{r}": m["sha256"] for r, m in sorted(deps["assemble"].outputs().items())
            if r == "bundle.json" or r.startswith("parts/") or _authoring_texture(r)}


def build_graph(b: CharacterBuild, p: Profile, render: str | None = None) -> dict[str, StageDef]:
    """Stage definitions of one build, in execution order (cheap stages first, the long skin bake last)."""
    from agi_forge.character_lab.pipeline.steps import assemble, blender, body, eyes, garments, hair, qc, skin, weights

    g: dict[str, StageDef] = {}

    def add(s: StageDef):
        g[s.name] = s

    add(StageDef(
        "body", "generation", (), body.run, {"anatomy": b.anatomy, "rig_profile": b.rig_profile},
        modules=(STEPS + "body",), data=("src/agi_forge/character_lab/data", "provenance/anny-0.6.2.manifest.json"),
        tools=PY_TOOLS + ("torch", "anny"),
        description="anatomy, landmarks, rest rig and body weights (Anny 0.6.2 + MPFB2 game_engine)"))
    add(StageDef(
        "eyes", "generation", ("body",), eyes.run,
        {"seed": b.seed_str, "preset": b.presets["eyes"], "texture_size": p.eye_size,
         "clearance_mm": float(b.appearance["eyes"]["clearance_mm"])},
        modules=(STEPS + "eyes",), inputs=files_of(("body", "body.npz")),
        description="fitted eyeballs and eye texture"))
    add(StageDef(
        "hair", "generation", ("body", "eyes"), hair.run, {"seed": b.seed_str, "groom": b.presets["groom"]},
        modules=(STEPS + "hair",),
        inputs=files_of(("body", "body.npz"), ("body", "report.json"), ("eyes", "report.json")),
        description="hair, beard, brows, lashes (alpha cards) and strand atlases"))
    add(StageDef(
        "garments", "generation", ("body",), garments.run_geometry, {"seed": b.seed_str, "outfit": b.presets["outfit"]},
        modules=(STEPS + "garments",), inputs=files_of(("body", "body.npz"), ("body", "report.json")),
        description="garment geometry"))
    add(StageDef(
        "weights", "generation", ("body", "eyes", "hair", "garments"), weights.run, {"rig_profile": b.rig_profile},
        modules=(STEPS + "weights",), inputs=_weights_inputs, description="skin weights of every part"))
    colours = b.garment_colours()
    for part, (material, _) in PARTS.GARMENT_TEXTURES.items():
        add(StageDef(
            f"garment_texture.{part}", "generation", ("body", "garments"), garments.run_texture,
            {"part": part, "material": material, "size": PARTS.garment_texture_size(p.garment_base, part),
             "seed": b.seed_str, "outfit": b.presets["outfit"], "colours": PARTS.cloth_colours(colours, material)},
            modules=(STEPS + "garments",),
            inputs=files_of(("body", "body.npz"), ("body", "report.json"), ("garments", f"parts/{part}.npz")),
            description=f"cloth bake of {part} ({material})"))
    add(StageDef(
        "skin", "generation", ("body",), skin.run,
        {"seed": b.seed_str, "preset": b.presets["skin"], "size": p.skin_texture_size(b.appearance)},
        modules=(STEPS + "skin",), inputs=files_of(("body", "body.npz"), ("body", "report.json")),
        description="skin maps (albedo PBR/engine, normal, roughness, cavity)"))
    tex = tuple(f"garment_texture.{q}" for q in PARTS.GARMENT_TEXTURES)
    add(StageDef(
        "assemble", "assembly", ("body", "eyes", "skin", "hair", "garments", "weights") + tex, assemble.run,
        {"character_id": b.character_id, "export_texture_max": p.export_texture_max,
         "export_dir": p.export_dir_label(), "garment_colours": colours},
        modules=(STEPS + "assemble",), description="bundle: parts + weights, materials, textures, export copies"))
    anat_sha, app_sha = sha256_file(b.anatomy_path), sha256_file(b.appearance_path)
    for v in p.variants(b.export_variants):
        add(StageDef(
            f"export.{v}", "export", ("assemble", "body"), blender.run_export,
            {"variant": v, "character_id": b.character_id, "seed": b.seed_str, "anatomy_spec_sha256": anat_sha,
             "appearance_spec_sha256": app_sha, "animation_set": b.animation_set,
             "animation_sha256": ANIMATION_SETS[b.animation_set]["sha256"]},
            modules=(STEPS + "blender", "agi_forge.character_lab.pipeline.finalize"), files=(blender.BLENDER_SCRIPT,),
            tools=PY_TOOLS + ("pygltflib", "blender"), externals=("blender",), inputs=_export_inputs,
            description=f"Blender armature, skin, UAL retarget and glTF export ({v}), finalize and checks"))
        add(StageDef(
            f"qc.{v}", "qc", (f"export.{v}",), qc.run,
            {"variant": v, "character_id": b.character_id, "pose_frames": p.pose_qc_frames if v == "engine" else 0},
            inputs=files_of((f"export.{v}", f"{b.character_id}-{v}.glb")),  # the GLB only, not the export logs
            modules=(STEPS + "qc", "agi_forge.character_lab.pipeline.finalize"), files=("tools/gltf-validator/validate.mjs", "tools/npc01/qc_poses.py",
                                             "tools/npc01/finalize_glb.py"),
            tools=PY_TOOLS + ("pygltflib", "validator"), externals=("validator",),
            description="Khronos glTF validator" + (" + pose QC along every clip" if v == "engine" else "")))
    if render:
        views = p.render_views if render == "default" else render
        add(StageDef(
            f"render.{views}", "render", ("assemble",), blender.run_render,
            {"views": views, "samples": p.render_samples}, modules=(STEPS + "blender",),
            files=(blender.BLENDER_SCRIPT,), tools=("python", "blender"), externals=("blender",),
            inputs=_render_inputs, description=f"Blender Cycles renders ({views}, {p.render_samples} samples)"))
    return g
