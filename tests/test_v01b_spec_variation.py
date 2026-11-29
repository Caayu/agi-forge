"""Spec 0.2.0, backward compatibility with 0.1.0 and seeded body variation (no backend needed)."""

import copy
import json

import pytest
from conftest import EXAMPLE_SPEC, REPO

from agi_forge.character_lab.spec import Body, BodyVariation, SpecError, load_spec, parse_spec
from agi_forge.character_lab.variation import JITTERED_CONTROLS, apply_variation

# spec_sha256 of the v0.1A example, as committed in artifacts/v0.1A/.../record.json and embedded in its GLB.
V01A_SPEC_SHA256 = "e85d2cb80f34a8257354fbf66c959184e50a799bd6451ae900b85bb6b42af323"


def v020(**over):
    d = {
        "schema": "agi-forge.character-lab.character-spec",
        "schema_version": "0.2.0",
        "character_id": "t-v020",
        "seed": "12345678901234567890",
        "backend": {"name": "anny", "version": "0.6.2", "rig": "anny", "topology": "anny"},
        "body": {"age_years": 40.0, "sex_morph": 1.0, "muscle": 0.5, "weight": 0.5, "height": 0.5, "proportions": 0.5},
        "body_variation": {"method": "uniform_jitter.v1", "amplitude": 0.0},
        "export": {"texcoords": True},
        "pose": "rest",
    }
    d.update(over)
    return d


def test_v010_spec_hash_and_serialization_unchanged(example_spec_dict):
    spec = load_spec(EXAMPLE_SPEC)
    assert spec.schema_version == "0.1.0"
    assert spec.sha256() == V01A_SPEC_SHA256
    assert spec.to_json_dict() == example_spec_dict
    assert not spec.export.texcoords and spec.body_variation.amplitude == 0.0


def test_v020_roundtrip_and_schema():
    spec = parse_spec(v020())
    assert parse_spec(json.loads(spec.canonical_json())) == spec
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads((REPO / "schemas" / "character-spec-0.2.0.schema.json").read_text(encoding="utf-8"))
    jsonschema.validate(spec.to_json_dict(), schema)
    old = json.loads((REPO / "schemas" / "character-spec-0.1.0.schema.json").read_text(encoding="utf-8"))
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(spec.to_json_dict(), old)


@pytest.mark.parametrize("mutate", [
    lambda d: d.pop("body_variation"),
    lambda d: d.pop("export"),
    lambda d: d["body_variation"].update(amplitude=0.2),
    lambda d: d["body_variation"].update(method="gaussian"),
    lambda d: d["export"].update(texcoords=1),
    lambda d: d["export"].update(normals=True),
    lambda d: d.update(schema_version="0.3.0"),
])
def test_v020_invalid_rejected(mutate):
    d = v020()
    mutate(d)
    with pytest.raises(SpecError):
        parse_spec(d)


def test_v010_does_not_accept_v020_blocks(example_spec_dict):
    d = copy.deepcopy(example_spec_dict)
    d["export"] = {"texcoords": True}
    with pytest.raises(SpecError, match="unknown keys"):
        parse_spec(d)


BODY = Body(40.0, 1.0, 0.5, 0.5, 0.5, 0.5)


def test_zero_amplitude_consumes_no_stream():
    body, rep = apply_variation(1, BODY, BodyVariation("uniform_jitter.v1", 0.0))
    assert body == BODY and rep["streams_consumed"] == []


def test_variation_is_seeded_deterministic_and_bounded():
    var = BodyVariation("uniform_jitter.v1", 0.05)
    a, ra = apply_variation(7, BODY, var)
    a2, _ = apply_variation(7, BODY, var)
    b, _ = apply_variation(8, BODY, var)
    assert a == a2 and a != b
    assert (a.age_years, a.sex_morph) == (BODY.age_years, BODY.sex_morph)
    for k in JITTERED_CONTROLS:
        assert abs(getattr(a, k) - getattr(BODY, k)) <= 0.05
    (stream,) = ra["streams_consumed"]
    assert stream["name"] == "body.variation.uniform_jitter.v1"
    assert isinstance(stream["derived_seed"], str)


def test_variation_clamps_to_unit_interval():
    edge = Body(40.0, 0.0, 1.0, 0.0, 1.0, 0.0)
    for seed in range(20):
        body, _ = apply_variation(seed, edge, BodyVariation("uniform_jitter.v1", 0.1))
        assert all(0.0 <= getattr(body, k) <= 1.0 for k in JITTERED_CONTROLS)
