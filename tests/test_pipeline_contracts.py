"""NPC-01C: contracts of the character pipeline without running it (build spec, appearance field audit, quality
profiles, effective parameters per stage, code closures, cloth colour isolation)."""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest

from conftest import REPO

from agi_forge.character_lab.pipeline import build_spec as BS
from agi_forge.character_lab.pipeline import sources
from agi_forge.character_lab.pipeline.graph import build_graph
from agi_forge.character_lab.pipeline.profiles import PROFILES, get_profile
from agi_forge.character_lab.pipeline.steps import parts as PARTS

NPC = REPO / "specs" / "npc" / "npc-01"
BUILD = NPC / "npc-01.build.json"
VARIANT = REPO / "specs" / "npc" / "npc-01-variant-indigo" / "npc-01-variant-indigo.build.json"
REFERENCE = REPO / "artifacts" / "npc-01" / "ulfar-approved.reference.json"
SHARED = ("body", "hair", "garments", "weights")  # profile-independent stages


def graph(build, profile="final", render=None):
    return build_graph(build, get_profile(profile), render)


def params(g):
    return {k: json.dumps(v.params, sort_keys=True) for k, v in g.items()}


# ------------------------------------------------------------------------------------------ build spec
def test_ulfar_build_spec():
    b = BS.load_build(BUILD)
    assert b.character_id == "npc-01-ulfar" and b.seed == 1846210377 and b.seed_source == "appearance spec"
    assert b.presets == {"skin": "ulfar-skin.v1", "eyes": "ulfar-eyes.v1", "groom": "ulfar.v1", "outfit": "ulfar.v1"}
    assert b.export_variants == ("engine", "pbr", "static") and b.rig_profile == "mpfb2.game_engine"


def _raw():
    return json.loads(BUILD.read_text(encoding="utf-8"))


@pytest.mark.parametrize("change, message", [
    (lambda r: r["presets"].update(groom="long-braids.v1"), "groom preset"),
    (lambda r: r["export"].update(variants=["engine", "fbx"]), "export variant"),
    (lambda r: r.update(rig_profile="smplx"), "rig profile"),
    (lambda r: r.update(character_id="Bad Id"), "character_id"),
    (lambda r: r.update(lod_levels=3), "unknown fields"),
    (lambda r: r.update(schema_version="0.2.0"), "schema"),
])
def test_build_spec_rejects_what_is_not_implemented(change, message):
    r = _raw()
    change(r)
    with pytest.raises(BS.BuildSpecError, match=message):
        BS.from_dict(r, NPC)


def test_build_spec_checks_the_appearance_anatomy(tmp_path):
    app = json.loads((NPC / "npc-01.appearance.json").read_text(encoding="utf-8"))
    app["anatomy_spec"] = "other.anatomy.json"
    (tmp_path / "a.json").write_text(json.dumps(app))
    r = _raw()
    r["appearance_spec"] = str(tmp_path / "a.json")
    r["anatomy_spec"] = str(NPC / "npc-01.anatomy.json")
    with pytest.raises(BS.BuildSpecError, match="declares anatomy"):
        BS.from_dict(r, NPC)


def test_seed_override_reaches_every_appearance_stage_but_not_the_body():
    r = _raw()
    r["seed"] = "42"
    a, b = graph(BS.load_build(BUILD)), graph(BS.from_dict(r, NPC, BUILD))
    pa, pb = params(a), params(b)
    changed = {k for k in pa if pa[k] != pb[k]}
    assert "body" not in changed and "weights" not in changed
    assert {"eyes", "hair", "garments", "skin", "garment_texture.shirt"} <= changed


# -------------------------------------------------------------------------------- appearance field audit
@pytest.mark.parametrize("path", [BUILD, VARIANT])
def test_every_appearance_field_is_classified(path):
    usage = BS.load_build(path).appearance_usage()
    assert not [p for p, kind, _ in usage if kind == "unknown"]


def _with_appearance(edit):
    b = BS.load_build(BUILD)
    b2 = copy.deepcopy(b)
    edit(b2.appearance)
    return params(graph(b)), params(graph(b2))


@pytest.mark.parametrize("edit", [
    lambda a: a["hair"].update(colour_srgb=[0.9, 0.1, 0.1]),
    lambda a: a["hair"].update(beard_length_m=0.2),
    lambda a: a["eyes"].update(iris="green"),
    lambda a: a["skin"].update(engine_texture_size=512),
    lambda a: a["garments"]["shirt"].update(sleeves="long"),
    lambda a: a.update(concept="another concept"),
])
def test_ignored_and_descriptive_fields_change_nothing(edit):
    before, after = _with_appearance(edit)
    assert before == after  # honest interface: these fields are not controls today


def test_shirt_colour_reaches_only_the_linen_bakes_and_the_assembly():
    before, after = _with_appearance(lambda a: a["garments"]["shirt"].update(colour_srgb=[0.2, 0.3, 0.5]))
    changed = {k for k in before if before[k] != after[k]}
    assert changed == {"garment_texture.shirt", "garment_texture.shirt_skirt", "garment_texture.cuff_l",
                       "garment_texture.cuff_r", "assemble"}


def test_consumed_skin_and_eye_fields():
    before, after = _with_appearance(lambda a: a["skin"].update(texture_size=2048))
    assert {k for k in before if before[k] != after[k]} == {"skin"}
    before, after = _with_appearance(lambda a: a["eyes"].update(clearance_mm=0.4))
    assert {k for k in before if before[k] != after[k]} == {"eyes"}


# ------------------------------------------------------------------------------------------- profiles
def test_final_profile_reproduces_the_approved_resolutions():
    ref = json.loads(REFERENCE.read_text(encoding="utf-8"))["recorded_build"]
    b = BS.load_build(BUILD)
    g = graph(b, "final")
    assert g["skin"].params["size"] == ref["skin_texture_size"] == 4096
    assert {p: g[f"garment_texture.{p}"].params["size"] for p in PARTS.GARMENT_TEXTURES} == ref["garment_texture_sizes"]
    assert g["eyes"].params["texture_size"] == 1024
    assert g["assemble"].params["export_texture_max"] == 2048 and g["assemble"].params["export_dir"] == "2k"
    assert [k for k in g if k.startswith("export.")] == ["export.engine", "export.pbr", "export.static"]
    assert g["qc.engine"].params["pose_frames"] == 10


def test_preview_and_final_share_only_profile_independent_stages():
    b = BS.load_build(BUILD)
    f, p = params(graph(b, "final")), params(graph(b, "preview"))
    for k in SHARED:
        assert f[k] == p[k], k
    # the exports differ through their input (the bundle), not through parameters
    for k in ("eyes", "skin", "assemble", "qc.engine") + tuple(f"garment_texture.{x}" for x in PARTS.GARMENT_TEXTURES):
        assert f[k] != p[k], k
    pg = graph(b, "preview")
    assert pg["skin"].params["size"] == 1024 and pg["assemble"].params["export_texture_max"] == 1024
    assert [k for k in pg if k.startswith("export.")] == ["export.engine"]
    assert set(PROFILES) == {"preview", "final"}


def test_variant_differs_only_where_its_configuration_does():
    u, v = params(graph(BS.load_build(BUILD))), params(graph(BS.load_build(VARIANT)))
    same = {k for k in u if u[k] == v[k]}
    assert {"body", "eyes", "skin", "hair", "garments", "weights", "garment_texture.trousers",
            "garment_texture.boots", "garment_texture.apron", "garment_texture.belt"} <= same
    assert {k for k in u if u[k] != v[k]} == {"garment_texture.shirt", "garment_texture.shirt_skirt",
                                              "garment_texture.cuff_l", "garment_texture.cuff_r", "assemble",
                                              "export.engine", "export.pbr", "export.static", "qc.engine",
                                              "qc.pbr", "qc.static"}


# ------------------------------------------------------------------------------------- code identity
def _closure(stage):
    g = graph(BS.load_build(BUILD), render="preview")
    return set(sources.code_hashes(g[stage].modules)) | set(g[stage].files)


def test_stage_code_closures_are_specific():
    skin = _closure("skin")
    assert {"src/agi_forge/character_lab/appearance/skin.py", "src/agi_forge/character_lab/appearance/bake.py",
            "src/agi_forge/character_lab/appearance/noise.py", "src/agi_forge/character_lab/appearance/face.py",
            "src/agi_forge/seeds.py"} <= skin
    # neither other stages nor the cache bookkeeping belong to the identity of the skin maps
    for other in ("steps/assemble.py", "steps/garments.py", "appearance/outfit_ulfar.py", "appearance/cloth.py",
                  "pipeline/runner.py", "pipeline/graph.py", "pipeline/build_spec.py", "pipeline/profiles.py",
                  "pipeline/store.py"):
        assert not any(f.endswith(other) for f in skin), other
    assert any(f.endswith("character_lab/rig.py") for f in _closure("weights"))
    assert any(f.endswith("backends/anny_backend.py") for f in _closure("body"))
    assert any(f.endswith("pipeline/files.py") for f in _closure("body"))  # the npz writer shapes the bytes
    ex = _closure("export.engine")
    assert "tools/npc01/blender_ulfar.py" in ex and any(f.endswith("pipeline/finalize.py") for f in ex)
    assert "tools/npc01/qc_poses.py" in _closure("qc.engine")


def test_code_closure_follows_function_level_imports(tmp_path):
    # run() functions import the algorithms lazily; the closure must still see them
    assert any(f.endswith("appearance/groom_ulfar.py") for f in _closure("hair"))
    assert any(f.endswith("appearance/eyes.py") for f in _closure("eyes"))


# ------------------------------------------------------------------------------- cloth colour isolation
@pytest.mark.parametrize("material", sorted(PARTS.CLOTH_COLOUR))
def test_each_cloth_material_reads_only_its_declared_colour(material):
    """The bake receives only the colour in its fingerprint; reading any other colour would raise KeyError."""
    from agi_forge.character_lab.appearance import outfit_ulfar as OU
    from agi_forge.character_lab.appearance.cloth import ClothMaterials

    names = ["neck_01"] + [f"{b}_{s}" for b in ("upperarm", "hand", "thigh", "calf", "foot", "ball") for s in "lr"]
    rng = np.random.default_rng(0)
    joints = {n: rng.normal([0, 1.0, 0], 0.3) for n in names}
    colours = PARTS.cloth_colours(BS.load_build(BUILD).garment_colours(), material)
    cm = ClothMaterials(1846210377, joints, colours, OU.apron_edge_distance)
    P = rng.normal([0, 1.0, 0.1], 0.3, (200, 3))
    N = rng.normal(size=(200, 3))
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    T = np.cross(N, [0.0, 1.0, 0.0])
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    col, h, r = cm.evaluate(material, P, N, T)
    assert col.shape == (200, 3) and np.isfinite(col).all() and np.isfinite(h).all() and np.isfinite(r).all()


@pytest.mark.parametrize("path", [BUILD, VARIANT])
def test_build_specs_match_the_json_schema(path):
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads((REPO / "schemas" / "character-build-0.1.0.schema.json").read_text(encoding="utf-8"))
    jsonschema.validate(json.loads(path.read_text(encoding="utf-8")), schema)
    enum = schema["properties"]["presets"]["properties"]
    assert {k: v["enum"] for k, v in enum.items()} == {k: list(v) for k, v in BS.PRESETS.items()}
    assert schema["properties"]["export"]["properties"]["variants"]["items"]["enum"] == list(BS.EXPORT_VARIANTS)


def test_hair_reads_the_eye_fit_not_the_profile_dependent_eye_report():
    """The eye fit is identical in both profiles; the eye texture size is not. The hair must not depend on it."""
    g = graph(BS.load_build(BUILD))
    assert g["hair"].params == graph(BS.load_build(BUILD), "preview")["hair"].params

    class E:
        def sha(self, rel):
            return {"fit.json": "F", "report.json": "R", "body.npz": "B"}[rel]
    labels = g["hair"].inputs({"body": E(), "eyes": E()})
    assert "eyes/fit.json" in labels and "eyes/report.json" not in labels
