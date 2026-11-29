"""UV export (static-uv-v1): seam split, identity, checker texture. Synthetic fixtures + one real Anny run."""

import io
import json
import shutil
import subprocess

import numpy as np
import pytest
from conftest import GOLDEN, REPO

from agi_forge.character_lab import qc
from agi_forge.character_lab.export_glb import split_for_export, uv_checker_image, uv_checker_png, write_glb
from agi_forge.character_lab.mesh import HumanMesh

# Tetrahedron (test fixture) with a UV seam: vertex 0 gets two different UVs.
TETRA_P = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
TETRA_T = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=np.uint32)
TETRA_UV = np.array([[0.1, 0.1], [0.9, 0.1], [0.1, 0.9], [0.5, 0.5], [0.9, 0.9]], dtype=np.float32)
TETRA_TT = np.array([[0, 2, 1], [4, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=np.uint32)  # face 1 uses uv 4 for vertex 0


def tetra():
    return HumanMesh(TETRA_P, TETRA_T, texcoords=TETRA_UV, texcoord_indices=TETRA_TT)


def _write(tmp_path, name, mesh, exp=None, png=None):
    exp = exp or split_for_export(mesh)
    return write_glb(tmp_path / name, mesh, export=exp, texture_png=png, name="t", generator="test", copyright="none",
                     extras={}), exp


def test_split_duplicates_only_seam_vertices_and_preserves_corners():
    m = tetra()
    exp = split_for_export(m)
    assert exp.vertex_count == 5  # 4 vertices + 1 seam copy
    assert np.array_equal(exp.source_vertex[exp.indices], m.indices)  # winding and identity
    assert np.array_equal(exp.texcoords[exp.indices], m.texcoords[m.texcoord_indices])
    assert np.array_equal(exp.positions, m.positions[exp.source_vertex])
    dup = exp.source_vertex == 0
    assert dup.sum() == 2 and np.array_equal(exp.normals[dup][0], exp.normals[dup][1])


def test_geometry_hash_ignores_uvs_and_texcoord_hash_does_not():
    plain = HumanMesh(TETRA_P, TETRA_T)
    assert tetra().geometry_sha256() == plain.geometry_sha256()
    assert plain.texcoord_sha256() is None
    uv2 = TETRA_UV.copy()
    uv2[4, 0] = 0.8
    assert HumanMesh(TETRA_P, TETRA_T, texcoords=uv2, texcoord_indices=TETRA_TT).texcoord_sha256() != tetra().texcoord_sha256()


def test_uv_glb_roundtrip_and_qc(tmp_path):
    m = tetra()
    a, exp = _write(tmp_path, "a.glb", m)
    b, _ = _write(tmp_path, "b.glb", m)
    assert a.read_bytes() == b.read_bytes()
    glb = {c["name"]: c for c in qc.glb_checks(a, m, export=exp)}
    assert glb["roundtrip_bit_exact"]["ok"] and glb["trimesh_independent_load"]["ok"]
    checks, report = qc.uv_checks(a, m)
    assert qc.all_ok(checks), [c for c in checks if not c["ok"]]
    assert report["seam_split_extra_vertices"] == 1 and report["seam_edges"] == 2


def test_uv_qc_detects_wrong_uvs_and_broken_identity(tmp_path):
    m = tetra()
    exp = split_for_export(m)
    bad_uv = exp.texcoords.copy()
    bad_uv[0] = 1.0 - bad_uv[0]
    path, _ = _write(tmp_path, "bad_uv.glb", m, exp=type(exp)(**{**exp.__dict__, "texcoords": bad_uv}))
    assert not {c["name"]: c for c in qc.uv_checks(path, m)[0]}["corner_texcoords_equal_source"]["ok"]
    flipped = exp.indices[:, ::-1].copy()
    path, _ = _write(tmp_path, "flip.glb", m, exp=type(exp)(**{**exp.__dict__, "indices": flipped}))
    assert not {c["name"]: c for c in qc.uv_checks(path, m)[0]}["welded_triangles_equal_source_winding_preserved"]["ok"]


def test_checker_png_is_valid_deterministic_and_oriented(tmp_path):
    from PIL import Image

    png = uv_checker_png(256, 8)
    assert png == uv_checker_png(256, 8)
    img = np.asarray(Image.open(io.BytesIO(png)))
    assert img.shape == (256, 256, 3) and np.array_equal(img, uv_checker_image(256, 8))
    # red grows with u (columns), green grows with t (rows, top = 0)
    c = lambda r, k: img[r * 32 + 20, k * 32 + 20].astype(int)  # noqa: E731  (inside a light/dark cell, off marker)
    assert c(0, 6)[0] > c(0, 0)[0] and c(6, 0)[1] > c(0, 0)[1]
    path, exp = _write(tmp_path, "chk.glb", tetra(), png=png)
    gltf = qc.read_glb_texcoords(path)[0]
    assert gltf.images[0].mimeType == "image/png" and gltf.materials[0].pbrMetallicRoughness.baseColorTexture.index == 0


# ----------------------------------------------------------------------------- real Anny model

@pytest.fixture(scope="module")
def uv_record(tmp_path_factory):
    pytest.importorskip("anny")
    from test_v01b_spec_variation import v020

    from agi_forge.character_lab.generate import generate
    from agi_forge.character_lab.spec import parse_spec

    spec = parse_spec(v020(character_id="uv-neutral", seed="11400714819323198485",
                           body={"age_years": 30.0, "sex_morph": 0.0, "muscle": 0.5, "weight": 0.5, "height": 0.5,
                                 "proportions": 0.5}))
    out = tmp_path_factory.mktemp("uv")
    return generate(spec, out, uv_checker=True), out


@pytest.mark.anny
def test_uv_export_keeps_v01a_geometry_identity(uv_record):
    rec, _ = uv_record
    assert rec["mesh"]["geometry_sha256"] == GOLDEN["cl-adult-neutral-0001"]["geometry_sha256"]
    exp = rec["mesh"]["export"]
    assert exp["profile"] == "static-uv-v1"
    assert exp["texcoord_sha256"] == GOLDEN["anny-0.6.2-uv"]["texcoord_sha256"]
    assert exp["export_vertex_count"] == GOLDEN["anny-0.6.2-uv"]["export_vertex_count"]
    assert exp["export_to_geometric_map_sha256"] == GOLDEN["anny-0.6.2-uv"]["export_to_geometric_map_sha256"]
    assert all(c["ok"] for group in rec["qc"].values() for c in group)
    # one consistent UV winding over the whole body: no mirrored islands
    orient = exp["uv_report"]["uv_triangles_by_orientation"]
    assert min(orient.values()) == 0


@pytest.mark.anny
def test_uv_orientation_matches_anny_segmentation_map(uv_record):
    """Anny ships a body-part map in UV space; sampled with the exported (glTF) UVs, the
    top of the head must land on 'head' and the soles on 'foot.*'. A missing or doubled
    V flip lands them on other parts."""
    import anny
    import yaml
    from PIL import Image

    rec, out = uv_record
    root = __import__("pathlib").Path(anny.__file__).parent / "data" / "segmentation"
    seg = np.asarray(Image.open(root / "body_parts_segmentation.png").convert("RGB"))
    colors = {tuple(v): k for k, v in yaml.safe_load((root / "body_parts_segmentation.yaml").read_text())["colors"].items()}
    _, pos, _, idx = qc.read_glb_mesh(out / rec["glb"]["file"])
    _, uv = qc.read_glb_texcoords(out / rec["glb"]["file"])
    h = pos[:, 1].max()
    H, W = seg.shape[:2]

    def labels(mask):
        px = seg[np.clip((uv[mask, 1] * H).astype(int), 0, H - 1), np.clip((uv[mask, 0] * W).astype(int), 0, W - 1)]
        names = [colors.get(tuple(p), "other") for p in px]
        return max(set(names), key=names.count), names

    top, _ = labels(pos[:, 1] > h - 0.05)
    sole, names = labels(pos[:, 1] < 0.01)
    assert top == "head"
    assert sole.startswith("foot") and sum(n.startswith("foot") for n in names) / len(names) > 0.9


@pytest.mark.anny
@pytest.mark.skipif(shutil.which("node") is None or not (REPO / "tools" / "gltf-validator" / "node_modules").exists(),
                    reason="Khronos glTF-Validator (node + tools/gltf-validator/node_modules) not installed")
def test_khronos_validator_accepts_uv_glbs(uv_record):
    rec, out = uv_record
    for f in (rec["glb"]["file"], rec["uv_checker_glb"]["file"]):
        p = subprocess.run(["node", str(REPO / "tools" / "gltf-validator" / "validate.mjs"), str(out / f)],
                           capture_output=True, text=True)
        res = json.loads(p.stdout)
        assert p.returncode == 0 and res["numErrors"] == 0 and res["numWarnings"] == 0, res
