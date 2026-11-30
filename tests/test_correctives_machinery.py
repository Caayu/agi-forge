"""Corrective machinery (v0.2B B1), fast and without Anny.

Synthetic patches here test ONLY the data format, the verification, the detectors, the reserve
and the cumulative limit; they say nothing about anatomy. Anatomy is validated on the real
backend (tests/test_correctives_anny.py, tools/correctives/validate_correctives.py).
"""

import json
import shutil

import numpy as np
import pytest
from conftest import REPO

from agi_forge.character_lab import correctives as C
from agi_forge.character_lab.morphology import CORRECTIVE_PROFILE_V1, CORRECTIVE_PROFILES

PACKAGED = REPO / "src" / "agi_forge" / "character_lab" / "data" / "correctives" / CORRECTIVE_PROFILE_V1
BACKEND = {"name": "test", "version": "0", "rig": "r", "topology": "t"}


def grid(nx, ny, z, x0=0.0, y0=0.0, size=0.01):
    xs, ys = np.meshgrid(np.linspace(x0, x0 + size, nx), np.linspace(y0, y0 + size, ny), indexing="ij")
    pos = np.stack([xs.ravel(), ys.ravel(), np.zeros(nx * ny)], 1)
    pos[:, 2] = z(pos[:, 0], pos[:, 1])
    f = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            a, b, c, d = i * ny + j, (i + 1) * ny + j, (i + 1) * ny + j + 1, i * ny + j + 1
            f += [[a, b, c], [a, c, d]]
    return pos, np.array(f)


def crossing_patches():
    """Flat patch P at z = 0 and a tilted patch Q crossing it (Q: z from +0.4 mm to -0.6 mm along x)."""
    p, fp = grid(7, 7, lambda x, y: 0 * x)
    q, fq = grid(7, 7, lambda x, y: 0.0004 - 0.1 * x, x0=0.0, y0=0.0005)
    pos = np.concatenate([p, q])
    faces = np.concatenate([fp, fq + len(p)])
    return pos, faces, np.arange(len(p), len(pos))


def synthetic_profile(tmp_path, *, lift=0.0007, separation=None, fixed_axes=(), nan=False):
    pos, faces, qv = crossing_patches()
    deltas = np.zeros((1, len(qv), 3))
    deltas[0, :, 2] = lift
    if nan:
        deltas[0, 0, 2] = np.nan
    doc = C.field_document(id="test.lift", addresses="TEST", profile="p", gate_model="D = g C", gate_bases=["g"],
                           support=qv, deltas=np.nan_to_num(deltas) if not nan else deltas,
                           detect_regions={"all": np.arange(len(faces))},
                           separation_vertices=qv if separation is None else separation, fixed_axes=list(fixed_axes),
                           region="synthetic", generator="test")
    if nan:  # bypass the JSON NaN refusal of canonical_bytes to plant a corrupted value
        raw = (json.dumps(doc, sort_keys=True, separators=(",", ":")) + "\n").encode()
    else:
        raw = C.canonical_bytes(doc)
    (tmp_path / "test.lift.json").write_bytes(raw)
    man = {"schema": C.MANIFEST_SCHEMA, "profile": "p", "backend": BACKEND,
           "topology_sha256": C.topology_sha256(faces, len(pos)), "source_model_sha256": "src",
           "fields": [{"id": "test.lift", "file": "test.lift.json", "sha256": C.sha256_bytes(raw)}]}
    (tmp_path / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    return pos, faces


def load(tmp_path, pos, faces, **over):
    kw = dict(backend=BACKEND, topology=C.topology_sha256(faces, len(pos)), source="src", vertex_count=len(pos),
              face_count=len(faces), root=tmp_path)
    kw.update(over)
    return C.load_profile("p", **kw)


# --- data format and verification -------------------------------------------------------


def test_array_encoding_round_trip_is_exact():
    a = np.array([[1.0, -2.5e-7, np.pi]])
    assert np.array_equal(C.decode_array(C.encode_array(a), "x"), a)
    i = np.array([0, 5, 13717], dtype=np.int32)
    assert np.array_equal(C.decode_array(C.encode_array(i), "x"), i)


def test_valid_synthetic_profile_loads(tmp_path):
    pos, faces = synthetic_profile(tmp_path)
    data = load(tmp_path, pos, faces)
    assert [f.id for f in data.fields] == ["test.lift"] and data.fields[0].deltas.shape == (1, 49, 3)


@pytest.mark.parametrize("over,match", [
    ({"topology": "0" * 64}, "topology_sha256"),
    ({"source": "other"}, "source_model_sha256"),
    ({"backend": {**BACKEND, "version": "9"}}, "backend"),
])
def test_incompatible_topology_source_or_backend_is_refused(tmp_path, over, match):
    pos, faces = synthetic_profile(tmp_path)
    with pytest.raises(C.CorrectiveDataError, match=match):
        load(tmp_path, pos, faces, **over)


def test_corrupted_file_is_refused(tmp_path):
    pos, faces = synthetic_profile(tmp_path)
    f = tmp_path / "test.lift.json"
    raw = bytearray(f.read_bytes())
    raw[len(raw) // 2] ^= 0x01
    f.write_bytes(bytes(raw))
    with pytest.raises(C.CorrectiveDataError, match="SHA-256"):
        load(tmp_path, pos, faces)


def test_missing_file_or_manifest_is_refused(tmp_path):
    pos, faces = synthetic_profile(tmp_path)
    (tmp_path / "test.lift.json").unlink()
    with pytest.raises(C.CorrectiveDataError, match="missing"):
        load(tmp_path, pos, faces)
    (tmp_path / "manifest.json").unlink()
    with pytest.raises(C.CorrectiveDataError, match="no manifest"):
        load(tmp_path, pos, faces)


def test_non_finite_and_out_of_range_data_are_refused(tmp_path):
    pos, faces = synthetic_profile(tmp_path, nan=True)
    with pytest.raises(C.CorrectiveDataError, match="non-finite"):
        load(tmp_path, pos, faces)
    pos, faces = synthetic_profile(tmp_path)
    with pytest.raises(C.CorrectiveDataError, match="out of range"):
        load(tmp_path, pos, faces, vertex_count=10)


def test_packaged_profile_is_complete_and_matches_the_contract():
    man = json.loads((PACKAGED / "manifest.json").read_text(encoding="utf-8"))
    assert man["profile"] == CORRECTIVE_PROFILE_V1 and man["backend"]["name"] == "anny"
    assert {e["id"] for e in man["fields"]} == {c.id for c in CORRECTIVE_PROFILES[CORRECTIVE_PROFILE_V1]}
    for e in man["fields"]:
        raw = (PACKAGED / e["file"]).read_bytes()
        assert C.sha256_bytes(raw) == e["sha256"]
        doc = json.loads(raw)
        assert raw == C.canonical_bytes(doc)  # canonical, deterministic bytes
    for key in ("generator", "topology_sha256", "source_model_sha256", "source_files", "samples", "license"):
        assert man[key], key
    assert man["license"]["status"] == "inherits_inferred_license"
    assert "not authorized" in man["license"]["commercial_use"]
    for e in man["fields"]:
        assert e["max_displacement_mm"]["bound_over_gate_domain"] <= 1.0
        assert e["training_results"] and e["region"]


def test_packaged_profile_refused_when_a_byte_changes(tmp_path):
    copy = tmp_path / "v1"
    shutil.copytree(PACKAGED, copy)
    man = json.loads((copy / "manifest.json").read_text(encoding="utf-8"))
    f = copy / man["fields"][0]["file"]
    f.write_bytes(f.read_bytes().replace(b'"addresses":"CL-', b'"addresses":"XX-', 1))
    with pytest.raises(C.CorrectiveDataError, match="SHA-256"):
        C.load_profile(CORRECTIVE_PROFILE_V1, backend=man["backend"], topology=man["topology_sha256"],
                       source=man["source_model_sha256"], vertex_count=13718, face_count=27420, root=copy)


# --- detectors ---------------------------------------------------------------------------


def test_regional_detector_reports_pairs_and_depth():
    pos, faces, _ = crossing_patches()
    det = C.detect(pos, faces, {"all": np.arange(len(faces))})
    s = C.summarize(det)["all"]
    assert s["pairs"] > 0 and 0 < s["max_depth_mm"] < 0.6
    lifted = pos.copy()
    lifted[49:, 2] += 0.0007
    assert C.summarize(C.detect(lifted, faces, {"all": np.arange(len(faces))}))["all"] == {"pairs": 0, "max_depth_mm": 0.0}


def test_new_pairs_near_finds_only_new_pairs():
    pos, faces, qv = crossing_patches()
    apart = pos.copy()
    apart[qv, 2] += 0.0007
    moved = np.zeros(len(pos), dtype=bool)
    moved[qv] = True
    assert len(C.new_pairs_near(apart, pos, faces, moved)) > 0  # moving Q down creates them
    assert len(C.new_pairs_near(pos, apart, faces, moved)) == 0  # moving it up removes, never adds


# --- apply, reserve and cumulative limit -------------------------------------------------


def test_field_resolves_and_is_reported_clean(tmp_path):
    pos, faces = synthetic_profile(tmp_path)
    out = C.apply_profile(pos, faces, load(tmp_path, pos, faces), {"test.lift": [1.0]})
    r = out.report
    assert r["status"] == C.STATUS_CLEAN and not r["reserve"]["used"] and r["regional_approval"]
    reg = r["regions"]["test.lift:all"]
    assert reg["before"]["pairs"] > 0 and reg["final"]["pairs"] == 0
    assert r["total_max_displacement_mm"] == pytest.approx(0.7)


def test_zero_gates_do_not_touch_the_geometry(tmp_path):
    pos, faces = synthetic_profile(tmp_path, separation=np.zeros(0, dtype=np.int64))
    out = C.apply_profile(pos, faces, load(tmp_path, pos, faces), {"test.lift": [0.0]})
    assert np.array_equal(out.positions, pos)  # no field arithmetic, no reserve possible
    assert out.report["fields"][0]["active"] is False
    assert out.report["status"] == C.STATUS_FAILED_RESIDUAL and out.failed  # pairs remain: explicit failure


def test_reserve_resolves_what_the_field_leaves(tmp_path):
    pos, faces = synthetic_profile(tmp_path, lift=0.0002)
    out = C.apply_profile(pos, faces, load(tmp_path, pos, faces), {"test.lift": [1.0]})
    r = out.report
    assert r["reserve"]["used"] and r["status"] == C.STATUS_RESERVE
    assert r["regions"]["test.lift:all"]["after_fields"]["pairs"] > 0 and r["regions"]["test.lift:all"]["final"]["pairs"] == 0
    again = C.apply_profile(pos, faces, load(tmp_path, pos, faces), {"test.lift": [1.0]})
    assert np.array_equal(out.positions, again.positions)  # deterministic


def test_limit_applies_to_field_plus_reserve(tmp_path):
    pos, faces = synthetic_profile(tmp_path, lift=0.0002)
    data = load(tmp_path, pos, faces)
    ok = C.apply_profile(pos, faces, data, {"test.lift": [1.0]})
    field_only = 0.2
    total = ok.report["total_max_displacement_mm"]
    assert total > field_only  # the reserve added displacement on top of the field
    reserve_alone = ok.report["reserve"]["fields"]["test.lift"]["max_displacement_mm"]
    limit = (max(field_only, reserve_alone) + total) / 2 / 1000  # above each part alone, below their sum
    if not (limit * 1000 < total and limit * 1000 > max(field_only, reserve_alone)):
        pytest.skip("synthetic reserve too large to separate the parts")
    out = C.apply_profile(pos, faces, data, {"test.lift": [1.0]}, limit_m=limit)
    assert out.report["status"] == C.STATUS_FAILED_LIMIT and out.failed


def test_reserve_respects_fixed_axes_and_fails_explicitly(tmp_path):
    pos, faces = synthetic_profile(tmp_path, lift=0.0, fixed_axes=(2,))
    out = C.apply_profile(pos, faces, load(tmp_path, pos, faces), {"test.lift": [1.0]})
    assert np.array_equal(out.positions[:, 2], pos[:, 2])  # Z never moved
    assert out.report["status"] in C.FAILED_STATUSES
