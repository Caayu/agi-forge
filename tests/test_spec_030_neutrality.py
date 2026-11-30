"""Neutrality of spec 0.3.0 against the real backend (v0.2B criterion 2).

An explicit migration to 0.3.0 with no morphology and `correctives.profile = "none"`
must produce exactly the geometry of the source spec, pinned in tests/golden.json.
No new geometry is generated: these are the v0.1A neutral body (spec 0.1.0) and the
CL-B03 negative-regression body cl-b05 (spec 0.2.0), whose mouth-corner intersection
must still be there (no silent correction).
"""

import pytest
from conftest import EXAMPLE_SPEC, GOLDEN, REPO

pytest.importorskip("anny")
pytestmark = pytest.mark.anny

from agi_forge.character_lab.generate import RECORD_VERSION, RECORD_VERSION_MORPHOLOGY, generate  # noqa: E402
from agi_forge.character_lab.spec import load_spec, migrate_spec  # noqa: E402

B05 = REPO / "specs" / "characters" / "v0.1B" / "cl-b05-m79-short-slight.json"
CASES = [
    (EXAMPLE_SPEC, GOLDEN["cl-adult-neutral-0001"]),
    (B05, GOLDEN["v0.1B-collection"]["cl-b05-m79-short-slight"]),
]


@pytest.mark.parametrize("path,gold", CASES, ids=["v0.1A-neutral-010", "cl-b05-020"])
def test_migrated_spec_generates_the_same_geometry(path, gold, tmp_path):
    src = load_spec(path)
    spec, report = migrate_spec(src)
    assert report["geometry_preserving"]
    rec = generate(spec, tmp_path)
    assert rec["schema_version"] == RECORD_VERSION_MORPHOLOGY != RECORD_VERSION
    assert rec["mesh"]["geometry_sha256"] == gold["geometry_sha256"]
    assert rec["spec"]["schema_version"] == "0.3.0" and rec["spec_sha256"] == spec.sha256()
    assert rec["seed_usage"]["streams_consumed"] == []
    m = rec["morphology"]
    assert m["present"] is False and m["neutral"] is True and m["geometry_effect"] == "none"
    assert m["correctives"] == {"profile": "none", "declared": [], "applied": []}
    assert m["adapter"]["realizable"] is True and m["adapter"]["blockers"] == []
    if "self_intersections_by_kind" in gold:
        assert rec["anatomy_qc"]["self_intersections_by_kind"] == gold["self_intersections_by_kind"]
        assert rec["anatomy_qc"]["self_intersections_by_kind"]["body_body"] == 16  # CL-B03 still present
    # 0.1.0 keeps the static-v1 export profile after migration (no TEXCOORD_0)
    assert rec["mesh"]["export"]["profile"] == ("static-v1" if src.schema_version == "0.1.0" else "static-uv-v1")
