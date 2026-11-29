import copy
import json

import pytest
from conftest import EXAMPLE_SPEC, REPO

from agi_forge.character_lab.spec import SpecError, load_spec, parse_spec


def test_example_spec_loads_and_keeps_uint64_seed():
    spec = load_spec(EXAMPLE_SPEC)
    assert spec.seed == 11400714819323198485 > 2**53
    assert spec.to_json_dict()["seed"] == "11400714819323198485"
    assert parse_spec(json.loads(spec.canonical_json())) == spec


def test_canonical_hash_ignores_key_order(example_spec_dict):
    reordered = dict(reversed(list(example_spec_dict.items())))
    assert parse_spec(reordered).sha256() == parse_spec(example_spec_dict).sha256()


@pytest.mark.parametrize(
    "path,value",
    [
        (("seed",), 11400714819323198485),  # JSON number: rejected
        (("body", "age_years"), 12),  # minors are out of scope for v0.1A
        (("body", "muscle"), 1.5),
        (("body", "weight"), float("nan")),
        (("pose",), "t-pose"),
        (("schema_version",), "0.2.0"),
        (("character_id",), "Bad ID"),
    ],
)
def test_invalid_values_rejected(example_spec_dict, path, value):
    d = copy.deepcopy(example_spec_dict)
    target = d
    for k in path[:-1]:
        target = target[k]
    target[path[-1]] = value
    with pytest.raises(SpecError):
        parse_spec(d)


def test_unknown_keys_rejected(example_spec_dict):
    d = copy.deepcopy(example_spec_dict)
    d["body"]["eye_color"] = "blue"
    with pytest.raises(SpecError, match="unknown keys"):
        parse_spec(d)


def test_example_matches_json_schema(example_spec_dict):
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads((REPO / "schemas" / "character-spec-0.1.0.schema.json").read_text(encoding="utf-8"))
    jsonschema.validate(example_spec_dict, schema)
    bad = copy.deepcopy(example_spec_dict)
    bad["seed"] = 11400714819323198485
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(bad, schema)
