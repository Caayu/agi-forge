"""Character build specification (`agi-forge.character-lab.character-build` 0.1.0).

A build spec names what to build: the character id, the anatomy spec (character-spec 0.4.0, unchanged), the
appearance spec (npc-appearance 0.1.0, unchanged), the seed, the generation presets, the rig profile and the
export variants. Quality profiles (preview/final) and the output directory are chosen at run time.

Only what the generator really implements is accepted: one preset per family exists today (Ulfar's), so a preset
name is a checked label, not a free parameter. `APPEARANCE_FIELDS` says, for every field of the appearance spec,
whether the generator consumes it; `plan` prints that table so a field that looks like a control but is ignored
is never mistaken for one.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from agi_forge import seeds

SCHEMA = "agi-forge.character-lab.character-build"
SCHEMA_VERSION = "0.1.0"
APPEARANCE_SCHEMA = ("agi-forge.character-lab.npc-appearance", "0.1.0")

# implemented capabilities (a new preset is a new algorithm, added with its own code and tests)
PRESETS = {
    "skin": {"ulfar-skin.v1": "appearance/skin.py UlfarSkin: weathered skin, forge burns, brow scar"},
    "eyes": {"ulfar-eyes.v1": "appearance/eyes.py: fitted eyeballs + steel grey-blue iris, hazel collarette"},
    "groom": {"ulfar.v1": "appearance/groom_ulfar.py: hair swept back and tied, full trimmed beard, brows, lashes"},
    "outfit": {"ulfar.v1": "appearance/outfit_ulfar.py: linen shirt, wool trousers, leather apron, belt, boots"},
}
RIG_PROFILES = ("mpfb2.game_engine",)
EXPORT_VARIANTS = ("engine", "pbr", "static")
ANIMATION_SETS = {"ual-standard.v1": {
    "file": "ual/AnimationLibrary_Godot_Standard.glb",
    "sha256": "1b7bf67866360665426bb99e4c71bd619f19b408453c24e30f0c3071601eee5c",
    "license": "CC0-1.0 (Quaternius Universal Animation Library, Standard)"}}

# What the generator does with each field of the appearance spec 0.1.0 (Ulfar presets).
#   consumed     changes the generated asset
#   checked      validated, does not change the asset
#   descriptive  artistic intent for humans; not read by any algorithm
#   ignored      looks like a control but the preset hard-codes the value: editing it changes nothing
APPEARANCE_FIELDS = {
    "schema": ("checked", "must be agi-forge.character-lab.npc-appearance"),
    "schema_version": ("checked", "must be 0.1.0"),
    "character_id": ("descriptive", "the asset id comes from the build spec"),
    "anatomy_spec": ("checked", "must resolve to the build's anatomy spec"),
    "seed": ("consumed", "root of every appearance.* random stream (skin, eyes, hair, cloth)"),
    "concept": ("descriptive", "concept text"),
    "skin.model": ("descriptive", "label; the skin preset decides the algorithm"),
    "skin.texture_size": ("consumed", "skin map size in the final profile (preview: min(1024, value))"),
    "skin.engine_texture_size": ("ignored", "the export cap is a profile parameter applied to every texture "
                                            "(final 2048, preview 1024)"),
    "eyes.iris": ("ignored", "iris colours are fixed by ulfar-eyes.v1"),
    "eyes.clearance_mm": ("consumed", "gap between the fitted eyeball and the nearest eyelid/socket vertex"),
    "hair.colour_srgb": ("ignored", "strand colours are fixed by groom ulfar.v1"),
    "hair.grey_fraction_temples": ("ignored", "fixed by groom ulfar.v1"),
    "hair.grey_fraction_beard_chin": ("ignored", "fixed by groom ulfar.v1"),
    "hair.scalp_length_m": ("ignored", "fixed by groom ulfar.v1"),
    "hair.style": ("descriptive", "the groom preset decides the style"),
    "hair.beard_length_m": ("ignored", "fixed by groom ulfar.v1"),
    "hair.moustache_length_m": ("ignored", "fixed by groom ulfar.v1"),
    "garments.shirt.colour_srgb": ("consumed", "base colour of the linen (shirt, skirt, cuffs)"),
    "garments.trousers.colour_srgb": ("consumed", "base colour of the wool trousers"),
    "garments.apron.colour_srgb": ("consumed", "base colour of the apron leather"),
    "garments.boots.colour_srgb": ("consumed", "base colour of the boot leather"),
    "garments.belt.colour_srgb": ("consumed", "base colour of the belt, its tongue and the apron straps"),
    "garments.*.material": ("descriptive", "the outfit preset decides the material model"),
    "garments.shirt.sleeves": ("descriptive", "fixed by outfit ulfar.v1"),
    "garments.apron.length": ("descriptive", "fixed by outfit ulfar.v1"),
    "garments.boots.height": ("descriptive", "fixed by outfit ulfar.v1"),
    "garments.belt.buckle": ("descriptive", "fixed by outfit ulfar.v1"),
}
GARMENT_COLOUR_KEYS = ("shirt", "trousers", "apron", "boots", "belt")

_ID = re.compile(r"^[a-z0-9][a-z0-9-]{2,63}$")


class BuildSpecError(ValueError):
    pass


def _flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "."))
        else:
            out[key] = v
    return out


def classify_appearance_field(path: str) -> tuple[str, str]:
    if path in APPEARANCE_FIELDS:
        return APPEARANCE_FIELDS[path]
    parts = path.split(".")
    if len(parts) == 3 and parts[0] == "garments" and parts[2] == "material":
        return APPEARANCE_FIELDS["garments.*.material"]
    return ("unknown", "not part of npc-appearance 0.1.0: ignored by the generator")


@dataclass
class CharacterBuild:
    path: Path | None
    character_id: str
    anatomy_path: Path
    appearance_path: Path
    anatomy: dict  # canonical content of the anatomy spec (also loaded as CharacterSpec by the body stage)
    appearance: dict
    seed: int  # effective appearance seed
    seed_source: str
    presets: dict
    rig_profile: str
    export_variants: tuple
    animation_set: str
    notes: str = ""
    raw: dict = field(default_factory=dict)

    @property
    def seed_str(self) -> str:
        return seeds.format_seed(self.seed)

    def garment_colours(self) -> dict:
        g = self.appearance["garments"]
        return {k: [float(x) for x in g[k]["colour_srgb"]] for k in GARMENT_COLOUR_KEYS}

    def appearance_usage(self) -> list[tuple[str, str, str]]:
        return [(p, *classify_appearance_field(p)) for p in _flatten(self.appearance)]

    def summary(self) -> dict:
        return {"character_id": self.character_id, "build_spec": str(self.path) if self.path else None,
                "anatomy_spec": str(self.anatomy_path), "appearance_spec": str(self.appearance_path),
                "seed": self.seed_str, "seed_source": self.seed_source, "presets": self.presets,
                "rig_profile": self.rig_profile, "export_variants": list(self.export_variants),
                "animation_set": self.animation_set}


def _read_json(path: Path) -> dict:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise BuildSpecError(f"file not found: {path}") from None
    except ValueError as e:
        raise BuildSpecError(f"{path}: invalid JSON ({e})") from None


def _choice(value, allowed, what):
    if value not in allowed:
        raise BuildSpecError(f"{what} {value!r} is not implemented (available: {', '.join(allowed)})")
    return value


def from_dict(raw: dict, base_dir: Path, path: Path | None = None) -> CharacterBuild:
    if raw.get("schema") != SCHEMA or raw.get("schema_version") != SCHEMA_VERSION:
        raise BuildSpecError(f"expected schema {SCHEMA} {SCHEMA_VERSION}")
    allowed = {"schema", "schema_version", "character_id", "anatomy_spec", "appearance_spec", "seed", "presets",
               "rig_profile", "export", "notes"}
    extra = set(raw) - allowed
    if extra:
        raise BuildSpecError(f"unknown fields: {sorted(extra)}")
    cid = raw.get("character_id", "")
    if not _ID.match(cid):
        raise BuildSpecError(f"character_id {cid!r} must match {_ID.pattern}")
    anat_p = (base_dir / raw["anatomy_spec"]).resolve()
    app_p = (base_dir / raw["appearance_spec"]).resolve()
    anatomy, appearance = _read_json(anat_p), _read_json(app_p)
    if (appearance.get("schema"), appearance.get("schema_version")) != APPEARANCE_SCHEMA:
        raise BuildSpecError(f"{app_p}: expected {APPEARANCE_SCHEMA[0]} {APPEARANCE_SCHEMA[1]}")
    if anatomy.get("schema_version") != "0.4.0" and anatomy.get("schema_version") != "0.3.0":
        raise BuildSpecError(f"{anat_p}: the character pipeline is validated with character-spec 0.3.0/0.4.0")
    if "anatomy_spec" in appearance and (app_p.parent / appearance["anatomy_spec"]).resolve() != anat_p:
        raise BuildSpecError(f"{app_p} declares anatomy {appearance['anatomy_spec']!r}, the build uses {anat_p}")
    for k in GARMENT_COLOUR_KEYS:
        c = appearance.get("garments", {}).get(k, {}).get("colour_srgb")
        if not (isinstance(c, list) and len(c) == 3 and all(isinstance(x, (int, float)) and 0 <= x <= 1 for x in c)):
            raise BuildSpecError(f"garments.{k}.colour_srgb must be three sRGB values in [0, 1]")
    if raw.get("seed") is not None:
        seed, src = seeds.parse_seed(raw["seed"]), "build spec"
    else:
        seed, src = seeds.parse_seed(appearance["seed"]), "appearance spec"
    presets = {fam: _choice(raw.get("presets", {}).get(fam, next(iter(opts))), tuple(opts), f"{fam} preset")
               for fam, opts in PRESETS.items()}
    extra_p = set(raw.get("presets", {})) - set(PRESETS)
    if extra_p:
        raise BuildSpecError(f"unknown preset families: {sorted(extra_p)}")
    rig = _choice(raw.get("rig_profile", RIG_PROFILES[0]), RIG_PROFILES, "rig profile")
    exp = raw.get("export", {})
    variants = tuple(exp.get("variants", list(EXPORT_VARIANTS)))
    if not variants:
        raise BuildSpecError("export.variants is empty")
    for v in variants:
        _choice(v, EXPORT_VARIANTS, "export variant")
    anim = _choice(exp.get("animation_set", "ual-standard.v1"), tuple(ANIMATION_SETS), "animation set")
    return CharacterBuild(path=path, character_id=cid, anatomy_path=anat_p, appearance_path=app_p, anatomy=anatomy,
                          appearance=appearance, seed=seed, seed_source=src, presets=presets, rig_profile=rig,
                          export_variants=variants, animation_set=anim, notes=raw.get("notes", ""), raw=raw)


def load_build(path: str | Path) -> CharacterBuild:
    path = Path(path).resolve()
    return from_dict(_read_json(path), path.parent, path)


def from_specs(anatomy: str | Path, appearance: str | Path, character_id: str | None = None,
               seed: str | None = None) -> CharacterBuild:
    """Build from an anatomy and an appearance spec without a build file (default presets and variants)."""
    app = _read_json(Path(appearance))
    raw = {"schema": SCHEMA, "schema_version": SCHEMA_VERSION,
           "character_id": character_id or app.get("character_id", ""),
           "anatomy_spec": str(Path(anatomy).resolve()), "appearance_spec": str(Path(appearance).resolve())}
    if seed is not None:
        raw["seed"] = seed
    return from_dict(raw, Path.cwd())
