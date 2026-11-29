"""Exporter and QC unit tests on a tiny synthetic tetrahedron (a test fixture, not a character)."""

import numpy as np
import pytest

from agi_forge.character_lab import qc
from agi_forge.character_lab.export_glb import write_glb
from agi_forge.character_lab.mesh import HumanMesh

TETRA_P = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
TETRA_T = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=np.uint32)  # outward CCW


def _by_name(checks):
    return {c["name"]: c for c in checks}


def _write(tmp_path, name):
    return write_glb(tmp_path / name, HumanMesh(TETRA_P, TETRA_T), name="tetra", generator="test", copyright="none", extras={"k": "v"})


def test_glb_roundtrip_bit_exact_and_deterministic(tmp_path):
    a, b = _write(tmp_path, "a.glb"), _write(tmp_path, "b.glb")
    assert a.read_bytes() == b.read_bytes()
    checks = _by_name(qc.glb_checks(a, HumanMesh(TETRA_P, TETRA_T)))
    for name in ("glb_header", "glb_chunks", "position_min_max_match", "normals_unit_length", "roundtrip_bit_exact", "trimesh_independent_load"):
        assert checks[name]["ok"], checks[name]


def test_geometry_hash_changes_with_one_ulp():
    p2 = TETRA_P.copy()
    p2[3, 2] = np.nextafter(np.float32(1), np.float32(2))
    m1 = HumanMesh(TETRA_P, TETRA_T)
    assert m1.geometry_sha256() == HumanMesh(TETRA_P.copy(), TETRA_T.copy()).geometry_sha256()
    assert m1.geometry_sha256() != HumanMesh(p2, TETRA_T).geometry_sha256()


def test_qc_detects_flipped_winding_nan_and_bad_indices():
    assert _by_name(qc.geometry_checks(HumanMesh(TETRA_P, TETRA_T)))["outward_winding_positive_volume"]["ok"]
    flipped = _by_name(qc.geometry_checks(HumanMesh(TETRA_P, TETRA_T[:, ::-1].copy())))
    assert not flipped["outward_winding_positive_volume"]["ok"]
    nan_p = TETRA_P.copy()
    nan_p[0, 0] = np.nan
    assert not _by_name(qc.geometry_checks(HumanMesh(nan_p, TETRA_T)))["positions_finite"]["ok"]
    bad_t = TETRA_T.copy()
    bad_t[0, 0] = 99
    assert not _by_name(qc.geometry_checks(HumanMesh(TETRA_P, bad_t)))["indices_in_range"]["ok"]


def test_qc_rejects_non_human_scale():
    checks = _by_name(qc.geometry_checks(HumanMesh(TETRA_P, TETRA_T)))
    assert not checks["scale_meters_adult_height"]["ok"]  # a 1 m tetrahedron is not an adult


def test_mesh_rejects_wrong_dtypes():
    with pytest.raises(TypeError):
        HumanMesh(TETRA_P.astype(np.float64), TETRA_T)
