"""Spec 0.4.0 (NPC-01): the optional body.ancestry macro.

- contract: parse/serialize, refusals, JSON schema; older specs untouched (their own tests pin the bytes);
- neutrality: a 0.4.0 spec without ancestry generates the golden geometry of the same 0.3.0 spec, and the
  backend's own neutral weights (equal) reproduce the production body to float precision;
- realization: the ancestry is a macro delta before morphology/correctives, reported with the advisory
  comparison against the default ancestry (not gating, like the other macros).
"""

import copy
import json

import numpy as np
import pytest
from conftest import REPO

from agi_forge.character_lab.spec import Ancestry, SpecError, load_spec, parse_spec

NPC = REPO / "specs" / "npc" / "npc-01" / "npc-01.anatomy.json"
SCHEMA_040 = REPO / "schemas" / "character-spec-0.4.0.schema.json"
B04_030 = REPO / "specs" / "characters" / "v0.2B" / "cl-b04-f36-athletic-cv1.json"


def _npc() -> dict:
    return json.loads(NPC.read_text(encoding="utf-8"))


def test_npc_spec_roundtrip_and_schema():
    jsonschema = pytest.importorskip("jsonschema")
    d = _npc()
    spec = parse_spec(d)
    assert spec.schema_version == "0.4.0" and spec.ancestry == Ancestry(0.02, 0.06, 0.92)
    assert spec.to_json_dict() == d
    assert parse_spec(spec.to_json_dict()).sha256() == spec.sha256()
    jsonschema.validate(d, json.loads(SCHEMA_040.read_text(encoding="utf-8")))
    assert abs(sum(spec.ancestry.normalized().values()) - 1.0) < 1e-12


def test_ancestry_refusals():
    d = _npc()
    old = copy.deepcopy(d)
    old["schema_version"] = "0.3.0"
    with pytest.raises(SpecError, match="unknown keys"):
        parse_spec(old)  # 0.3.0 has no body.ancestry
    zero = copy.deepcopy(d)
    zero["body"]["ancestry"] = {"african": 0.0, "asian": 0.0, "caucasian": 0.0}
    with pytest.raises(SpecError, match="must not all be 0"):
        parse_spec(zero)
    extra = copy.deepcopy(d)
    extra["body"]["ancestry"]["nordic"] = 0.5
    with pytest.raises(SpecError, match="unknown keys"):
        parse_spec(extra)
    out = copy.deepcopy(d)
    out["body"]["ancestry"]["caucasian"] = 1.5
    with pytest.raises(SpecError, match="outside"):
        parse_spec(out)


def test_040_without_ancestry_serializes_like_030_apart_from_the_version():
    d = json.loads(B04_030.read_text(encoding="utf-8"))
    d4 = dict(d, schema_version="0.4.0")
    s3, s4 = parse_spec(d), parse_spec(d4)
    assert s4.ancestry is None and s3.ancestry is None
    a, b = s3.to_json_dict(), s4.to_json_dict()
    a.pop("schema_version"), b.pop("schema_version")
    assert a == b


@pytest.mark.anny
def test_040_without_ancestry_is_the_030_geometry(tmp_path):
    pytest.importorskip("anny")
    from agi_forge.character_lab.generate import generate

    d = json.loads(B04_030.read_text(encoding="utf-8"))
    rec = generate(parse_spec(dict(d, schema_version="0.4.0")), tmp_path)
    ref = generate(load_spec(B04_030), tmp_path / "ref")  # the same request as spec 0.3.0
    assert rec["mesh"]["geometry_sha256"] == ref["mesh"]["geometry_sha256"]
    assert "ancestry" not in rec and rec["schema_version"] == "0.4.0"


@pytest.mark.anny
def test_equal_weights_reproduce_the_production_body():
    pytest.importorskip("anny")
    from agi_forge.character_lab.backends import get_backend

    spec = parse_spec(_npc())
    be = get_backend("anny")
    a = be.generate(spec.backend, spec.body, "rest")
    b = be.generate(spec.backend, spec.body, "rest", ancestry={"african": 1 / 3, "asian": 1 / 3, "caucasian": 1 / 3})
    assert np.abs(a.mesh.positions.astype(np.float64) - b.mesh.positions).max() < 1e-6
    assert b.ancestry["max_displacement_mm"] < 1e-6


@pytest.mark.anny
def test_npc_anatomy_generates_with_ancestry_report(tmp_path):
    pytest.importorskip("anny")
    from agi_forge.character_lab.generate import RECORD_VERSION_ANCESTRY, generate

    rec = generate(load_spec(NPC), tmp_path)
    assert rec["schema_version"] == RECORD_VERSION_ANCESTRY == "0.4.0"
    anc = rec["ancestry"]
    assert anc["weights_normalized"] == {"african": 0.02, "asian": 0.06, "caucasian": 0.92}
    adv = anc["advisory_vs_default_ancestry"]
    assert adv["gating"] is False and adv["new_pairs_skin_or_other"] == 0
    # the morphology integrity is judged against the macro body WITH the ancestry, and it passes
    assert [c["ok"] for c in rec["qc"]["morphology"]] == [True]
    assert rec["backend"]["resolved_parameters"]["ancestry"]["model_constructor"]["phenotypes"] == "all"
    assert (tmp_path / "npc-01-ulfar.glb").exists()
