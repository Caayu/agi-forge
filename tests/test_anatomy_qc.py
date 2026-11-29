"""Self-intersection / fold detection: synthetic truth tables, then the problems found in the v0.1B review."""

import numpy as np
import pytest
from test_anthropometry import ngon, prism

from agi_forge.character_lab import anatomy_qc


def _join(*meshes):
    ps, ts, off = [], [], 0
    for p, t in meshes:
        ps.append(p)
        ts.append(t + off)
        off += len(p)
    return np.vstack(ps), np.vstack(ts)


def test_disjoint_and_touching_free_solids_have_no_intersections():
    p, t = _join(prism(ngon(12, 0.05), 1.0, offset=(0.2, 0.0)), prism(ngon(12, 0.05), 1.0, offset=(-0.2, 0.0)))
    assert len(anatomy_qc.self_intersections(p, t)) == 0
    one = prism(ngon(24, 0.1), 1.0, rings=(0.0, 0.25, 0.5, 0.75, 1.0))  # adjacent triangles share vertices only
    assert len(anatomy_qc.self_intersections(*one)) == 0


def test_crossing_solids_are_detected():
    a = prism(ngon(12, 0.05), 1.0, offset=(0.03, 0.0))
    b = prism(ngon(12, 0.05), 1.0, offset=(-0.03, 0.0))
    pairs = anatomy_qc.self_intersections(*_join(a, b))
    assert len(pairs) > 0
    n_a = len(a[1])
    assert np.all((pairs[:, 0] < n_a) & (pairs[:, 1] >= n_a))  # every pair crosses between the two solids


def test_fold_detection():
    t = np.array([[0, 1, 2], [1, 3, 2]])  # same connectivity and winding in both cases
    flat = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=float)
    folded = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0.2, 0.2, 0.01]], dtype=float)  # apex folded back over face 0
    assert len(anatomy_qc.folds(flat, t)[0]) == 0
    assert len(anatomy_qc.folds(folded, t)[0]) == 1


# ----------------------------------------------------------------------------- real model (v0.1B review findings)

anny = pytest.importorskip("anny")

from agi_forge.character_lab.backends.anny_backend import AnnyBackend  # noqa: E402
from agi_forge.character_lab.spec import BackendRef, Body  # noqa: E402

REF = BackendRef("anny", "0.6.2", "anny", "anny")


def _analyze(body):
    res = AnnyBackend().generate(REF, body, "rest")
    return anatomy_qc.analyze(res.mesh, res.landmarks)


def _body_body(a):
    return a["self_intersection_regions_nearest_keypoint"].get("body_body", {})


@pytest.mark.anny
def test_eyeball_socket_intersection_is_base_mesh_and_eye_only():
    a = _analyze(Body(30.0, 0.0, 0.5, 0.5, 0.5, 0.5))  # the v0.1A neutral body
    assert a["self_intersections_by_kind"]["body_body"] == 0
    assert a["self_intersections_by_kind"]["part_part"] == 0
    eyes = a["self_intersection_regions_nearest_keypoint"]["body_part"]
    assert set(eyes) == {"left_eye", "right_eye"} and eyes["left_eye"] == eyes["right_eye"] > 0


@pytest.mark.anny
@pytest.mark.parametrize("sex", [0.25, 0.5, 1.0])
def test_toe_interpenetration_appears_with_female_morph(sex):
    bb = _body_body(_analyze(Body(30.0, sex, 0.5, 0.5, 0.5, 0.5)))
    assert set(bb) == {"left_small_toe", "right_small_toe"} and bb["left_small_toe"] == bb["right_small_toe"] > 0


@pytest.mark.anny
def test_observed_mouth_at_age_30_present_height_022_absent_024():
    """Observed at age 30, other controls 0.5 only; not a height threshold for other ages (diagnosis r2)."""
    assert set(_body_body(_analyze(Body(30.0, 0.0, 0.5, 0.5, 0.22, 0.5)))) == {"nose"}
    assert _body_body(_analyze(Body(30.0, 0.0, 0.5, 0.5, 0.24, 0.5))) == {}


@pytest.mark.anny
def test_findings_carry_structured_diagnosis_r2():
    a = _analyze(Body(79.0, 0.0, 0.2, 0.3, 0.18, 0.3))
    assert a["diagnostic_revision"] == "agi-forge.anatomy-diagnosis.r2"
    areas = {f["area"]: f for f in a["findings"]}
    assert "mouth corners (lip commissures)" in areas
    for f in a["findings"]:
        d = f["diagnosis"]
        assert "known_cause" not in f
        assert d["classification"] in {"harmful_geometric_defect", "under_investigation"}
        assert d["observed_conditions"] and d["hypothesis"] and d["hypothesis_status"]
    assert a["triangle_min_angle_deg"]["count_below_1deg"] == 0


def test_mouth_diagnosis_does_not_state_a_universal_height_rule():
    """Regression guard for the r1 diagnosis, which turned an age-30 observation into a rule
    ("absent from 0.24 up") that the cl-b05 body at age 79 contradicts."""
    import json

    _, mouth = anatomy_qc.FINDING_DIAGNOSES[("body_body", "nose")]
    text = json.dumps(mouth).lower()
    for overstated in ("absent from 0.24 up", "height <= 0.22", "height ≤ 0.22"):
        assert overstated not in text
    assert mouth["classification"] == "harmful_geometric_defect" and mouth["backlog"] == "CL-B03"
    assert mouth["hypothesis_status"].startswith("not generalized")
    obs = " | ".join(mouth["observed_conditions"])
    assert "age 30" in obs and "absent at 0.24" in obs  # the condition under which the old threshold was seen
    assert "age 79" in obs and "height 0.24 (16)" in obs  # the condition that contradicts it
    assert {"height", "age_years"} <= set(mouth["investigated_factors"])
    # no diagnosis may present a hypothesis as established
    for _, d in anatomy_qc.FINDING_DIAGNOSES.values():
        assert d["hypothesis_status"].startswith(("not generalized", "not established"))
