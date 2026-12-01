"""Contract tests of spec 0.3.0 and the morphology block (v0.2B stage B0).

Fast: nothing here imports `anny` or generates geometry. The neutrality of a migrated
spec against the real backend is in test_spec_030_neutrality.py (marked `anny`).
"""

import ast
import copy
import dataclasses
import json
import math
import re

import pytest
from conftest import EXAMPLE_SPEC, REPO

from agi_forge.character_lab import morphology as M
from agi_forge.character_lab.anthropometry_goal import TARGETS
from agi_forge.character_lab.backends import get_morphology_adapter
from agi_forge.character_lab.backends.anny_morphology import BINDINGS, translate
from agi_forge.character_lab.spec import (
    Body,
    CharacterSpec,
    SpecError,
    load_json_strict,
    load_spec,
    migrate_spec,
    parse_spec,
)

V01B = REPO / "specs" / "characters" / "v0.1B"
B02 = V01B / "cl-b02-f26-average.json"
B05 = V01B / "cl-b05-m79-short-slight.json"
B05_H024 = V01B / "variants" / "cl-b05-m79-short-slight-h024.json"
SCHEMA_030 = REPO / "schemas" / "character-spec-0.3.0.schema.json"
SCHEMA_020 = REPO / "schemas" / "character-spec-0.2.0.schema.json"
PROBE = REPO / "artifacts" / "v0.2B" / "analysis" / "morphology_capacity.json"

MORPH = {
    "schema": "agi-forge.character-lab.morphology",
    "version": "0.2.0",  # B2: frozen catalog v1 (0.1.0 = draft catalog, still readable)
    "catalog": M.CATALOG,
    "scale_normalization": "anatomical_dimension.v1",
    "controls": {"nose.dorsum_convexity": 0.4, "eyes.size": -0.3, "lips.upper_volume": 0.2, "muscle.chest": 0.5},
    "asymmetry": {"eyes.size": 0.1, "asymmetry.nose_deviation": -0.2},
    "compensation_sets": ["soft_tissue.adiposity"],
}


def _spec_030(morphology=None, profile="none", src=B02) -> dict:
    d = migrate_spec(load_spec(src), corrective_profile=profile)[0].to_json_dict()
    if morphology is not None:
        d["morphology"] = copy.deepcopy(morphology)
    return d


def _anny_identifiers() -> set[str]:
    """Anny local-change labels and MPFB2 asymmetry target names, as recorded by the v0.2B probe."""
    d = json.loads(PROBE.read_text(encoding="utf-8"))
    labels = set(d["b2a_coupling"]["per_label"]["cl-b01-m22-lean-tall"])
    targets = set(d["asymmetry"]["mpfb2_asym_targets"]["per_target"])
    assert len(labels) == 256 and len(targets) == 62
    return labels | targets


# --- valid and invalid specs -------------------------------------------------------------


def test_minimal_030_spec_is_valid_and_neutral():
    spec = parse_spec(_spec_030())
    assert spec.schema_version == "0.3.0" and spec.corrective_profile == "none" and spec.morphology is None


def test_030_spec_with_morphology_is_valid():
    spec = parse_spec(_spec_030(MORPH))
    m = spec.morphology
    assert m.controls_dict()["nose.dorsum_convexity"] == 0.4
    assert m.asymmetry_dict() == {"asymmetry.nose_deviation": -0.2, "eyes.size": 0.1}
    assert m.compensation_sets == ("soft_tissue.adiposity",)
    assert not m.is_neutral()


def _mutate(d: dict, path: tuple, value):
    target = d
    for k in path[:-1]:
        target = target[k]
    if value is _DELETE:
        del target[path[-1]]
    else:
        target[path[-1]] = value


_DELETE = object()


@pytest.mark.parametrize("path,value,match", [
    (("correctives",), _DELETE, "missing"),
    (("correctives", "profile"), "agi-forge.correctives.v9", "not in"),
    (("correctives", "enabled"), True, "unknown keys"),
    (("morphology", "schema"), "anny.local_changes", "schema must be"),
    (("morphology", "version"), "0.3.0", "not in"),
    (("morphology", "catalog"), "agi-forge.morphology-catalog.v2", "not in"),
    (("morphology", "catalog"), "agi-forge.morphology-catalog.v1-draft.1", "goes with catalog"),
    (("morphology", "scale_normalization"), "per_vertex", "not in"),
    (("morphology", "extra"), {}, "unknown keys"),
    (("morphology", "controls"), [0.1], "expected object"),
    (("morphology", "controls", "nose.size"), 0.1, "not in catalog"),
    (("morphology", "controls", "asymmetry.nose_deviation"), 0.1, "antisymmetric"),
    (("morphology", "controls", "nose.length"), 1.5, "outside"),
    (("morphology", "controls", "nose.length"), -1.0000001, "outside"),
    (("morphology", "controls", "nose.length"), True, "finite number"),
    (("morphology", "controls", "nose.length"), "0.3", "finite number"),
    (("morphology", "controls", "nose.length"), None, "finite number"),
    (("morphology", "asymmetry", "nose.length"), 0.1, "midline control has no sides"),
    (("morphology", "asymmetry", "eyes.size"), 0.26, "outside"),
    (("morphology", "asymmetry", "frame.thigh_length"), 0.11, "outside"),
    (("morphology", "compensation_sets"), ["frame.everything"], "unknown set"),
    (("morphology", "compensation_sets"), ["frame.trunk", "frame.trunk"], "duplicates"),
    (("morphology", "compensation_sets"), "frame.trunk", "list of strings"),
])
def test_invalid_030_specs_are_rejected(path, value, match):
    d = _spec_030(MORPH)
    _mutate(d, path, value)
    with pytest.raises(SpecError, match=match):
        parse_spec(d)


@pytest.mark.parametrize("key", ["race.african", "ethnicity", "face.asian_eyes", "caucasian", "Race"])
def test_ethnic_categories_are_rejected_explicitly(key):
    d = _spec_030(MORPH)
    d["morphology"]["controls"][key] = 0.5
    with pytest.raises(M.MorphologyError, match="ethnic categories are not geometric parameters"):
        parse_spec(d)


def test_catalog_has_no_ethnic_axes():
    for cid, c in M.CONTROLS.items():
        text = f"{cid} {c.meaning} {c.notes}".lower()
        assert not any(t in text for t in M.EXCLUDED_TERMS), cid


@pytest.mark.parametrize("key,value", [("morphology", {}), ("correctives", {"profile": "none"})])
def test_older_specs_do_not_accept_030_blocks(key, value):
    d = json.loads(B02.read_text(encoding="utf-8"))
    d[key] = value
    with pytest.raises(SpecError, match="unknown keys"):
        parse_spec(d)


def test_older_versions_cannot_carry_morphology_or_correctives():
    spec = load_spec(B02)
    with pytest.raises(SpecError, match="migrate"):
        dataclasses.replace(spec, morphology=M.MorphologySpec())
    with pytest.raises(SpecError, match="migrate"):
        dataclasses.replace(spec, corrective_profile=M.CORRECTIVE_PROFILE_V1)
    with pytest.raises(SpecError):
        dataclasses.replace(spec, schema_version="0.4.0")


# --- backward compatibility --------------------------------------------------------------


def _recorded_specs():
    for rec_file in sorted((REPO / "artifacts").rglob("*.record.json")):
        rec = json.loads(rec_file.read_text(encoding="utf-8"))
        if "spec" in rec and "spec_sha256" in rec:
            yield rec_file, rec


def test_every_recorded_spec_keeps_its_hash():
    """Every spec recorded in artifacts/ still parses to the recorded spec_sha256: the 0.1.0/0.2.0 history
    (at least 20 records) and, since B1, the 0.3.0 records of artifacts/v0.2B."""
    n = 0
    for rec_file, rec in _recorded_specs():
        spec = parse_spec(rec["spec"])
        assert spec.sha256() == rec["spec_sha256"], rec_file
        assert spec.to_json_dict() == rec["spec"], rec_file
        if spec.schema_version == "0.3.0":
            assert "v0.2B" in rec_file.parts, rec_file  # no historical record became 0.3.0
        else:
            n += 1
    assert n >= 20


@pytest.mark.parametrize("path", [EXAMPLE_SPEC, B02, B05, B05_H024])
def test_old_spec_files_load_without_new_fields(path):
    spec = load_spec(path)
    assert spec.schema_version in ("0.1.0", "0.2.0")
    assert spec.morphology is None and spec.corrective_profile == "none"
    d = spec.to_json_dict()
    assert "morphology" not in d and "correctives" not in d


def test_old_specs_get_no_morphology_plan():
    from agi_forge.character_lab.generate import morphology_plan

    assert morphology_plan(load_spec(B02)) is None and morphology_plan(load_spec(EXAMPLE_SPEC)) is None


def test_020_schema_unchanged_and_030_schema_separate():
    s020 = json.loads(SCHEMA_020.read_text(encoding="utf-8"))
    assert s020["properties"]["schema_version"] == {"const": "0.2.0"}
    assert "morphology" not in s020["properties"] and "correctives" not in s020["properties"]
    assert (REPO / "schemas" / "character-spec-0.1.0.schema.json").exists()


# --- serialization -----------------------------------------------------------------------


def test_round_trip_030():
    spec = parse_spec(_spec_030(MORPH))
    again = parse_spec(json.loads(json.dumps(spec.to_json_dict())))
    assert again == spec and again.sha256() == spec.sha256()
    assert parse_spec(json.loads(spec.canonical_json())) == spec


def test_canonical_form_is_independent_of_input_order():
    a = _spec_030(MORPH)
    b = copy.deepcopy(a)
    b["morphology"]["controls"] = dict(reversed(list(a["morphology"]["controls"].items())))
    b["morphology"]["asymmetry"] = dict(reversed(list(a["morphology"]["asymmetry"].items())))
    b = dict(reversed(list(b.items())))
    assert parse_spec(a) == parse_spec(b) and parse_spec(a).sha256() == parse_spec(b).sha256()


def test_negative_zero_serializes_as_zero():
    a, b = _spec_030(MORPH), _spec_030(MORPH)
    a["morphology"]["controls"]["chin.width"] = -0.0
    b["morphology"]["controls"]["chin.width"] = 0.0
    assert parse_spec(a).sha256() == parse_spec(b).sha256()


def test_absent_and_neutral_morphology_are_distinct_requests_with_the_same_effect():
    absent = parse_spec(_spec_030())
    neutral = parse_spec(_spec_030({k: MORPH[k] for k in ("schema", "version", "catalog", "scale_normalization")}))
    assert absent.sha256() != neutral.sha256()  # the spec says what was written
    assert neutral.morphology.is_neutral()
    adapter = get_morphology_adapter("anny")
    for s in (absent, neutral):
        assert M.report(s.morphology, s.corrective_profile, adapter.plan(s.morphology, "none"))["geometry_effect"] == "none"


def test_030_examples_match_json_schema():
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads(SCHEMA_030.read_text(encoding="utf-8"))
    for d in (_spec_030(), _spec_030(MORPH), _spec_030(profile=M.CORRECTIVE_PROFILE_V1)):
        jsonschema.validate(d, schema)
    old = json.loads(B02.read_text(encoding="utf-8"))
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(old, schema)  # 0.2.0 is not silently a 0.3.0
    bad = _spec_030(MORPH)
    bad["morphology"]["controls"]["race.african"] = 0.5
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(bad, schema)


def test_json_schema_enums_follow_the_catalog():
    m = json.loads(SCHEMA_030.read_text(encoding="utf-8"))["properties"]["morphology"]["properties"]
    assert set(m["controls"]["propertyNames"]["enum"]) == {c.id for c in M.CONTROLS.values() if c.kind != "antisymmetric"}
    assert set(m["asymmetry"]["propertyNames"]["enum"]) == {c.id for c in M.CONTROLS.values() if c.kind != "midline"}
    assert set(m["compensation_sets"]["items"]["enum"]) == set(M.COMPENSATION_SETS)
    assert m["catalog"]["enum"] == list(M.SUPPORTED_CATALOGS)


# --- explicit migration ------------------------------------------------------------------


@pytest.mark.parametrize("path", [EXAMPLE_SPEC, B02, B05, B05_H024])
def test_migration_preserves_every_field(path):
    src = load_spec(path)
    before = src.sha256()
    out, rep = migrate_spec(src)
    assert src.sha256() == before  # the source is not touched
    assert (out.character_id, out.seed, out.backend, out.body, out.pose) == \
           (src.character_id, src.seed, src.backend, src.body, src.pose)
    assert (out.body_variation, out.export) == (src.body_variation, src.export)
    assert out.schema_version == "0.3.0" and out.morphology is None and out.corrective_profile == "none"
    assert rep["geometry_preserving"] is True and rep["from_version"] == src.schema_version
    assert rep["source_spec_sha256"] == before and rep["migrated_spec_sha256"] == out.sha256()
    assert parse_spec(out.to_json_dict()) == out


def test_migration_of_010_makes_implicit_defaults_explicit():
    out, rep = migrate_spec(load_spec(EXAMPLE_SPEC))
    assert out.export.texcoords is False and out.body_variation.amplitude == 0.0  # static-v1, no variation
    assert {c["field"] for c in rep["changes"]} == {"schema_version", "body_variation", "export", "correctives"}


def test_migration_is_deterministic():
    a, ra = migrate_spec(load_spec(B05))
    b, rb = migrate_spec(load_spec(B05))
    assert a == b and a.canonical_json() == b.canonical_json() and ra == rb


def test_migration_with_correctives_is_reported_as_a_geometry_change():
    out, rep = migrate_spec(load_spec(B05), corrective_profile=M.CORRECTIVE_PROFILE_V1)
    assert out.corrective_profile == M.CORRECTIVE_PROFILE_V1 and rep["geometry_preserving"] is False


@pytest.mark.parametrize("kwargs,match", [
    ({"to_version": "0.4.0"}, "not supported"),
    ({"corrective_profile": "smooth"}, "not in"),
])
def test_migration_refuses_unknown_targets(kwargs, match):
    with pytest.raises(SpecError, match=match):
        migrate_spec(load_spec(B02), **kwargs)


def test_migration_refuses_030_input():
    with pytest.raises(SpecError, match="already 0.3.0"):
        migrate_spec(parse_spec(_spec_030()))


def test_cli_migrate_writes_and_never_overwrites_the_source(tmp_path, capsys):
    from agi_forge.cli import main

    out = tmp_path / "b02.030.json"
    assert main(["character", "migrate", str(B02), "--out", str(out)]) == 0
    assert load_spec(out) == migrate_spec(load_spec(B02))[0]
    src_copy = tmp_path / "src.json"
    src_copy.write_text(B02.read_text(encoding="utf-8"), encoding="utf-8")
    assert main(["character", "migrate", str(src_copy), "--out", str(src_copy)]) == 2
    assert src_copy.read_text(encoding="utf-8") == B02.read_text(encoding="utf-8")
    assert main(["character", "migrate", str(out)]) == 2  # already 0.3.0
    capsys.readouterr()


# --- neutral values and realizability ----------------------------------------------------


def test_neutral_values():
    assert M.NEUTRAL == 0.0 and M.CONTROL_DOMAIN == (-1.0, 1.0)
    assert M.MorphologySpec().is_neutral()
    zeros = dict(MORPH, controls={k: 0.0 for k in MORPH["controls"]}, asymmetry={k: 0 for k in MORPH["asymmetry"]},
                 compensation_sets=[])
    m = M.parse_morphology(zeros)
    assert m.is_neutral() and m.intent() == {} and m.sides() == {}
    assert translate(m) == {"local_change": {}, "asym_target": {}}


def test_adapter_refuses_non_validated_directions_explicitly():
    """B2 adaptation (B1 refused every non-neutral request): MORPH asks for fuller upper lips, a direction the
    binding validation refused (new skin/skin pairs at every tested coefficient), so the plan is refused with
    that reason; the same request without it is realizable."""
    adapter = get_morphology_adapter("anny")
    assert adapter.plan(None, "none").realizable
    assert adapter.plan(M.MorphologySpec(), M.CORRECTIVE_PROFILE_V1).realizable
    for profile in ("none", M.CORRECTIVE_PROFILE_V1):
        p = adapter.plan(M.parse_morphology(MORPH), profile)
        assert not p.realizable
        assert any("lips.upper_volume" in b and "positive direction is not validated" in b for b in p.blockers)
    ok = dict(MORPH, controls={k: v for k, v in MORPH["controls"].items() if k != "lips.upper_volume"})
    p = adapter.plan(M.parse_morphology(ok), "none")
    assert p.realizable and p.scale_dimensions == ("head_height", "stature")


def test_catalog_frozen_and_ranges_are_per_backend():
    """B2 adaptation (B0 asserted the draft state): catalog v1 is frozen; validated ranges live in each
    backend's binding data, so the domain keeps validated_range = None."""
    assert M.CATALOG_STATUS == "frozen" and M.CATALOG_STATUSES[M.CATALOG_DRAFT] == "draft"
    assert all(c.validated_range is None for c in M.CONTROLS.values())


def test_generate_refuses_unrealizable_requests_before_the_backend_runs(tmp_path, monkeypatch):
    from agi_forge.character_lab import generate as G

    def no_backend(_name):
        raise AssertionError("the backend must not run")

    monkeypatch.setattr(G, "get_backend", no_backend)
    for d in (_spec_030(MORPH), _spec_030(MORPH, profile=M.CORRECTIVE_PROFILE_V1)):
        with pytest.raises(M.MorphologyNotRealizable) as e:
            G.generate(parse_spec(d), tmp_path / "one")
        assert e.value.blockers
    good = parse_spec(_spec_030())
    bad = parse_spec(dict(_spec_030(MORPH), character_id="other"))
    with pytest.raises(M.MorphologyNotRealizable):
        G.generate_batch([good, bad], tmp_path / "batch")  # refused before the first character
    assert not any(tmp_path.rglob("*"))


def test_cl_b03_pinned_bodies_with_correctives_are_realizable_since_b1():
    """Decision 2: the strict xfail of CL-B03 stays on the 0.2.0 specs. B0 refused these requests;
    since B1 they are planned and generated (positive tests: test_correctives_anny.py)."""
    from agi_forge.character_lab.generate import morphology_plan

    for path in (B05, B05_H024):
        spec, _ = migrate_spec(load_spec(path), corrective_profile=M.CORRECTIVE_PROFILE_V1)
        assert morphology_plan(spec).realizable
    xfail = (REPO / "tests" / "test_v01b_b05_variant.py").read_text(encoding="utf-8")
    assert "@pytest.mark.xfail(strict=True" in xfail


# --- semantic limits ---------------------------------------------------------------------


def test_catalog_entries_are_well_formed():
    assert 40 <= len(M.CONTROLS) <= 80
    for cid, c in M.CONTROLS.items():
        assert re.fullmatch(r"[a-z]+(_[a-z]+)*\.[a-z]+(_[a-z]+)*", cid), cid
        assert c.layer in M.LAYERS and c.kind in M.KINDS and c.scale_dimension in M.SCALE_DIMENSIONS
        assert c.meaning
        if c.kind == "midline":
            assert c.asymmetry_limit == 0.0
        else:
            assert 0.0 < c.asymmetry_limit <= 1.0
        if c.layer == "identity":
            assert c.scale_dimension == "head_height"
        if c.kind == "antisymmetric":
            assert cid.startswith("asymmetry.") and c.layer == "identity"


@pytest.mark.parametrize("value", [-1.0, 1.0, -1, 1, 0])
def test_domain_bounds_are_inclusive(value):
    d = dict(MORPH, controls={"nose.length": value}, asymmetry={}, compensation_sets=[])
    assert M.parse_morphology(d).controls_dict()["nose.length"] == float(value)


def test_stature_coupled_controls_are_reported():
    d = dict(MORPH, controls={"forehead.height": 0.2, "nose.length": 0.1}, asymmetry={}, compensation_sets=[])
    m = M.parse_morphology(d)
    rep = M.report(m, "none", get_morphology_adapter("anny").plan(m, "none"))
    assert rep["stature_coupled_requested"] == ["forehead.height"]
    assert {c for c, d in M.CONTROLS.items() if d.stature_coupled} >= {"craniofacial.head_height", "forehead.height"}


# --- asymmetry ---------------------------------------------------------------------------


def test_bilateral_sides():
    m = M.parse_morphology(dict(MORPH, controls={"eyes.size": 0.5, "ears.size": 0.0}, asymmetry={"eyes.size": 0.2,
                                "ears.size": -0.1, "asymmetry.jaw_deviation": 0.1}, compensation_sets=[]))
    assert m.sides() == {"eyes.size": {"left": 0.7, "right": 0.3}, "ears.size": {"left": -0.1, "right": 0.1}}


@pytest.mark.parametrize("s,a,ok", [(0.75, 0.25, True), (-0.75, -0.25, True), (0.8, 0.25, False), (-0.8, 0.25, False)])
def test_both_sides_must_stay_in_the_domain(s, a, ok):
    d = dict(MORPH, controls={"eyes.size": s}, asymmetry={"eyes.size": a}, compensation_sets=[])
    if ok:
        M.parse_morphology(d)
    else:
        with pytest.raises(M.IncompatibleMorphologyError) as e:
            M.parse_morphology(d)
        assert e.value.code == "side_outside_domain"


def test_asymmetry_limits_per_region():
    for cid, c in M.CONTROLS.items():
        if c.kind != "midline":
            expected = M.ASYMMETRY_LIMIT_FACE if c.layer == "identity" else M.ASYMMETRY_LIMIT_LIMBS
            assert c.asymmetry_limit == expected, cid
            M.parse_morphology(dict(MORPH, controls={}, asymmetry={cid: expected}, compensation_sets=[]))
    trunk = [c for c in M.CONTROLS.values() if c.region in ("trunk", "abdomen") and c.kind != "midline"]
    assert trunk == []  # trunk asymmetry is out of v0.2B (investigation §2.5)


def test_mirroring_the_request_mirrors_the_backend_coefficients():
    a = M.parse_morphology(dict(MORPH, compensation_sets=[]))
    flipped = dict(MORPH, compensation_sets=[], asymmetry={k: -v for k, v in MORPH["asymmetry"].items()})
    b = M.parse_morphology(flipped)
    swap = {"l": "r", "r": "l"}

    def mirror(label):
        if label[:2] in ("l-", "r-"):
            return swap[label[0]] + label[1:]
        if label[-2:] in ("-l", "-r"):
            return label[:-1] + swap[label[-1]]
        return label

    ta, tb = translate(a), translate(b)
    for src in ta:
        assert {mirror(k): v for k, v in ta[src].items()} == pytest.approx(tb[src])


def test_asymmetry_criteria_are_documented_with_units():
    ids = {c.id: c for c in M.ASYMMETRY_CRITERIA}
    assert ids["asymmetry.control_limit_face"].value == 0.25 and ids["asymmetry.control_limit_limbs"].value == 0.10
    assert ids["asymmetry.index_floor"].value == 0.01 and ids["asymmetry.index_floor"].unit == "mm"
    assert ids["asymmetry.index_band"].value is None and ids["asymmetry.index_band"].status == "pending_B4"
    assert ids["asymmetry.new_intersections"].value == 0


# --- NaN and infinity --------------------------------------------------------------------


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("block,key", [("controls", "nose.length"), ("asymmetry", "eyes.size"),
                                       ("asymmetry", "asymmetry.mouth_tilt")])
def test_non_finite_values_are_rejected(value, block, key):
    d = _spec_030(MORPH)
    d["morphology"][block][key] = value
    with pytest.raises(M.MorphologyError, match="finite"):
        parse_spec(d)


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_non_finite_json_constants_are_rejected_on_load(tmp_path, constant):
    text = json.dumps(_spec_030(MORPH)).replace('"nose.dorsum_convexity": 0.4', f'"nose.dorsum_convexity": {constant}')
    assert constant in text
    f = tmp_path / "spec.json"
    f.write_text(text, encoding="utf-8")
    with pytest.raises(SpecError, match="non-finite"):
        load_json_strict(f)


def test_canonical_json_refuses_non_finite_values():
    m = dataclasses.replace(M.MorphologySpec(), controls=(("nose.length", math.nan),))
    spec = dataclasses.replace(parse_spec(_spec_030()), morphology=m)
    with pytest.raises(ValueError):
        spec.canonical_json()


# --- incompatible combinations -----------------------------------------------------------


@pytest.mark.parametrize("controls,asymmetry,sets", [
    ({"adiposity.abdominal": -0.5}, {}, ["soft_tissue.adiposity"]),
    ({}, {"frame.thigh_length": 0.05}, ["frame.lower_limb"]),
    ({"muscle.chest": 0.5, "frame.torso_length": 0.2}, {}, ["frame.trunk"]),
])
def test_compensation_cannot_move_what_the_request_sets(controls, asymmetry, sets):
    d = dict(MORPH, controls=controls, asymmetry=asymmetry, compensation_sets=sets)
    with pytest.raises(M.IncompatibleMorphologyError) as e:
        M.parse_morphology(d)
    assert e.value.code == "compensation_overlaps_intent"


def test_incompatibility_is_a_spec_error_with_a_known_code():
    assert issubclass(M.IncompatibleMorphologyError, M.MorphologyError)
    assert issubclass(M.MorphologyError, SpecError)
    with pytest.raises(ValueError):
        M.IncompatibleMorphologyError("made_up_code", "x")


def test_compensation_is_reported_inactive_without_a_goal():
    m = M.parse_morphology(MORPH)
    rep = M.report(m, "none", get_morphology_adapter("anny").plan(m, "none"))
    assert rep["compensation"]["active"] is False and "goal" in rep["compensation"]["reason"]


# --- determinism -------------------------------------------------------------------------


def test_parameters_are_deterministic():
    adapter = get_morphology_adapter("anny")
    runs = [parse_spec(_spec_030(MORPH)) for _ in range(3)]
    assert len({r.sha256() for r in runs}) == 1
    plans = [adapter.plan(r.morphology, "none") for r in runs]
    assert all(p == plans[0] for p in plans)
    t = plans[0].backend_parameters["coefficients"]
    assert all(list(v) == sorted(v) for v in t.values())
    reports = [json.dumps(M.report(r.morphology, "none", p), sort_keys=True, allow_nan=False) for r, p in zip(runs, plans)]
    assert len(set(reports)) == 1


def test_morphology_consumes_no_random_stream():
    src = (REPO / "src" / "agi_forge" / "character_lab" / "morphology.py").read_text(encoding="utf-8")
    assert "random" not in src and "stream_rng" not in src


# --- the public contract does not depend on Anny's identifiers --------------------------


def _public_contract_texts() -> dict[str, str]:
    src = REPO / "src" / "agi_forge" / "character_lab"
    return {
        "schema 0.3.0": SCHEMA_030.read_text(encoding="utf-8"),
        "morphology.py": (src / "morphology.py").read_text(encoding="utf-8"),
        "spec.py": (src / "spec.py").read_text(encoding="utf-8"),
        "catalog": json.dumps([dataclasses.asdict(c) for c in M.CONTROLS.values()]),
        "compensation": json.dumps([dataclasses.asdict(s) for s in M.COMPENSATION_SETS.values()]),
        "correctives": json.dumps({k: [dataclasses.asdict(c) for c in v] for k, v in M.CORRECTIVE_PROFILES.items()}),
        "criteria": json.dumps([dataclasses.asdict(c) for c in M.DIVERSITY_CRITERIA + M.ASYMMETRY_CRITERIA]),
    }


def test_public_contract_has_no_anny_identifiers():
    names = _anny_identifiers()
    pattern = re.compile(r"(?<![\w-])(?:" + "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True))
                         + r")(?![\w-])")
    style = re.compile(r"-incr\b|-decr\b|\basymm?-|\bmeasure-|\b[lr]-[a-z]+-")
    for where, text in _public_contract_texts().items():
        assert not pattern.search(text), (where, pattern.search(text).group(0))
        assert not style.search(text), (where, style.search(text).group(0))


def test_domain_modules_do_not_import_backends():
    for name in ("morphology.py", "spec.py"):
        tree = ast.parse((REPO / "src" / "agi_forge" / "character_lab" / name).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                mod = node.module if isinstance(node, ast.ImportFrom) else node.names[0].name
                assert "anny" not in (mod or "") and "backends" not in (mod or ""), (name, mod)


def test_morphology_adapter_does_not_import_anny():
    tree = ast.parse((REPO / "src" / "agi_forge" / "character_lab" / "backends" / "anny_morphology.py")
                     .read_text(encoding="utf-8"))
    mods = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)} | \
           {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert not any(m and m.split(".")[0] in ("anny", "torch") for m in mods)


def test_draft_bindings_cover_the_catalog_with_existing_anny_names():
    names = _anny_identifiers()
    assert set(BINDINGS) == set(M.CONTROLS)
    owner: dict[str, str] = {}
    for cid, b in BINDINGS.items():
        kind = M.CONTROLS[cid].kind
        assert b.source == ("asym_target" if kind == "antisymmetric" else "local_change"), cid
        for label, w in b.terms:
            assert 0 < abs(w) <= 1.0
            templated = "{side}" in label
            assert templated == (kind != "midline"), (cid, label)
            for concrete in ({label.format(side=s) for s in "lr"} if templated else {label}):
                assert concrete in names, (cid, concrete)
                assert owner.setdefault(concrete, cid) == cid, f"{concrete} bound by {owner[concrete]} and {cid}"


def test_translation_stays_in_the_backend_domain():
    full = dict(MORPH, compensation_sets=[],
                controls={c: (0.75 if M.CONTROLS[c].kind == "bilateral" else 1.0)
                          for c in M.CONTROLS if M.CONTROLS[c].kind != "antisymmetric"},
                asymmetry={c: M.CONTROLS[c].asymmetry_limit for c in M.CONTROLS if M.CONTROLS[c].kind != "midline"})
    for c, v in list(full["asymmetry"].items()):
        if M.CONTROLS[c].kind == "bilateral" and v > 0.25:
            full["asymmetry"][c] = 0.25
    coef = translate(M.parse_morphology(full))
    assert all(abs(v) <= 1.0 for src in coef.values() for v in src.values())


# --- compensation sets, correctives, precedence, criteria --------------------------------


def test_compensation_sets_are_anatomical_and_disjoint():
    groups = {t.group for t in TARGETS.values()}
    seen: dict[str, str] = {}
    for sid, s in M.COMPENSATION_SETS.items():
        assert sid.split(".")[0] in ("frame", "soft_tissue") and s.rationale
        for m in s.members:
            assert M.CONTROLS[m].layer == sid.split(".")[0], (sid, m)  # never identity, never another layer
            assert seen.setdefault(m, sid) == sid, m
        assert set(s.absorbs) <= groups, (sid, set(s.absorbs) - groups)
    non_identity = {c for c, d in M.CONTROLS.items() if d.layer != "identity"}
    assert set(seen) == non_identity  # every frame/soft-tissue control has exactly one set


def test_corrective_profiles_contract():
    assert M.CORRECTIVE_PROFILES["none"] == ()
    v1 = {c.addresses: c for c in M.CORRECTIVE_PROFILES[M.CORRECTIVE_PROFILE_V1]}
    assert set(v1) == {"CL-B03", "CL-B04"}
    body_fields = {f.name for f in dataclasses.fields(Body)}
    for c in v1.values():
        assert c.activation == "continuous"  # decision 1: never toggled by a detector
        assert set(c.drivers) <= body_fields
        assert c.max_displacement_mm <= 1.0 and c.max_b2a_change_tolerance <= 0.05
        assert "per-body separation" in c.runtime_verification
    assert "age_years" in v1["CL-B03"].drivers and "sex_morph" in v1["CL-B04"].drivers


def test_precedence_and_evaluation_order():
    assert [p[0] for p in M.PRECEDENCE] == ["domain", "fixed_body", "identity", "anthropometric_targets",
                                            "morphology_intent", "incompatible"]
    assert M.MIN_INTENT_RETENTION == 0.8
    assert M.EVALUATION_ORDER[0] == "macro_body" and M.EVALUATION_ORDER.index("correctives") > \
        M.EVALUATION_ORDER.index("asymmetry")


def test_diversity_criteria_are_the_approved_values():
    """Owner decision 3. A change here is an owner decision, recorded in docs/MORPHOLOGY_CONTRACT.md."""
    c = {x.id: (x.comparator, x.value, x.unit) for x in M.DIVERSITY_CRITERIA}
    assert c == {
        "diversity.collection_size": (">=", 10, "count"),
        "diversity.head_shape_mean": (">=", 3.0, "mm"),
        "diversity.head_shape_min": (">=", 1.5, "mm"),
        "diversity.regional_threshold": (">=", 1.0, "mm"),
        "diversity.regional_coverage": (">=", 5, "regions"),
    }
    identity_regions = {d.region for d in M.CONTROLS.values() if d.layer == "identity"}
    assert set(M.DIVERSITY_REGIONS) == identity_regions - {"craniofacial"} and len(M.DIVERSITY_REGIONS) == 8


def test_record_section_is_traceable_and_json_safe():
    m = M.parse_morphology(MORPH)
    plan = get_morphology_adapter("anny").plan(m, "none")
    rep = M.report(m, "none", plan)
    assert rep["requested"]["identity"]["eyes.size"] == {"symmetric": -0.3, "antisymmetric": 0.1}
    assert rep["requested"]["soft_tissue"] == {"muscle.chest": {"symmetric": 0.5}}
    assert rep["requested"]["frame"] == {}
    assert rep["adapter"]["realizable"] is False and rep["adapter"]["catalog"] == M.CATALOG
    assert rep["catalog"] == {"id": M.CATALOG, "status": "frozen"}
    assert "backend_parameters" not in rep["adapter"]  # backend names stay out of the domain section
    json.dumps(rep, allow_nan=False)


def test_spec_factory_default_is_030_and_neutral():
    spec = CharacterSpec(character_id="x", seed=1, backend=load_spec(B02).backend, body=load_spec(B02).body, pose="rest")
    assert spec.schema_version == "0.3.0" and spec.morphology is None and spec.corrective_profile == "none"
