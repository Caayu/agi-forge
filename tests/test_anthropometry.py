"""B2A measurement primitives on synthetic solids with analytic answers (test fixtures, not characters)."""

import math

import numpy as np
import pytest

from agi_forge.character_lab import anthropometry as A
from agi_forge.character_lab.mesh import HumanMesh


def prism(poly_xz, height, rings=(0.0, 1.0), offset=(0.0, 0.0)):
    """Closed prism over a star-shaped polygon (fan caps from the centroid), outward CCW winding.

    `rings` are fractional heights of the vertex rings, so a ring can sit exactly on a section plane.
    """
    poly = np.asarray(poly_xz, dtype=np.float64) + np.asarray(offset)
    n = len(poly)
    verts, faces = [], []
    for r in rings:
        verts += [(x, r * height, z) for x, z in poly]
    c = poly.mean(axis=0)
    bottom_c, top_c = len(verts), len(verts) + 1
    verts += [(c[0], rings[0] * height, c[1]), (c[0], rings[-1] * height, c[1])]
    for k in range(len(rings) - 1):
        for i in range(n):
            a, b = k * n + i, k * n + (i + 1) % n
            faces += [(a, b, b + n), (a, b + n, a + n)]
    top = (len(rings) - 1) * n
    for i in range(n):
        faces += [(bottom_c, (i + 1) % n, i), (top_c, top + i, top + (i + 1) % n)]
    p, t = np.array(verts), np.array(faces)
    if A.signed_volume(p, t) < 0:
        t = t[:, ::-1]
    return p, t


def ngon(n, r):
    a = 2 * np.pi * np.arange(n) / n
    return np.stack([r * np.cos(a), r * np.sin(a)], axis=1)


def star(n, r_out, r_in):
    a = np.pi * np.arange(2 * n) / n
    r = np.where(np.arange(2 * n) % 2 == 0, r_out, r_in)
    return np.stack([r * np.cos(a), r * np.sin(a)], axis=1)


def test_box_section_volume_area():
    box = [(-0.15, -0.1), (0.15, -0.1), (0.15, 0.1), (-0.15, 0.1)]
    p, t = prism(box, 1.7)
    sec = A.section_at(p, t, 0.9, (0.0, 0.0))
    assert sec["ok"] and sec["contour_m"] == pytest.approx(1.0) and sec["tape_m"] == pytest.approx(1.0)
    assert sec["area_m2"] == pytest.approx(0.06)
    assert A.signed_volume(p, t) == pytest.approx(0.3 * 0.2 * 1.7)
    assert A.surface_area(p, t) == pytest.approx(2 * 0.06 + 1.0 * 1.7)
    res = A.measure(HumanMesh(p.astype(np.float32), t.astype(np.uint32)), None)
    assert res["measurements"]["stature"]["value"] == pytest.approx(1.7, abs=1e-6)
    assert res["measurements"]["body_volume"]["value"] == pytest.approx(0.102, abs=1e-6)
    assert "mass" in res["not_measured"] and "mass" not in res["measurements"]


def test_ngon_prism_perimeter_is_exact_polygon_perimeter():
    n, r = 64, 0.15
    p, t = prism(ngon(n, r), 1.0)
    sec = A.section_at(p, t, 0.37, (0.0, 0.0))
    assert sec["contour_m"] == pytest.approx(2 * n * r * math.sin(math.pi / n), rel=1e-12)
    assert sec["tape_m"] == pytest.approx(sec["contour_m"], rel=1e-12)


def test_concave_section_tape_is_convex_hull():
    n, ro, ri = 5, 0.2, 0.08
    p, t = prism(star(n, ro, ri), 1.0)
    sec = A.section_at(p, t, 0.5, (0.0, 0.0))
    edge = math.dist((ro, 0.0), (ri * math.cos(math.pi / n), ri * math.sin(math.pi / n)))
    assert sec["contour_m"] == pytest.approx(2 * n * edge, rel=1e-12)
    assert sec["tape_m"] == pytest.approx(2 * n * ro * math.sin(math.pi / n), rel=1e-12)  # outer pentagon
    assert sec["tape_m"] < sec["contour_m"]


def test_section_through_vertex_ring_is_nudged_and_still_exact():
    p, t = prism(ngon(32, 0.1), 1.0, rings=(0.0, 0.5, 1.0))
    sec = A.section_at(p, t, 0.5, (0.0, 0.0))
    assert sec["ok"] and sec["height_m"] > 0.5 and sec["height_m"] - 0.5 < 1e-5
    assert sec["contour_m"] == pytest.approx(2 * 32 * 0.1 * math.sin(math.pi / 32), rel=1e-9)


def test_probe_selects_contour_and_detects_merged_limbs():
    a = prism(ngon(16, 0.05), 1.0, offset=(0.1, 0.0))
    b = prism(ngon(16, 0.05), 1.0, offset=(-0.1, 0.0))
    p = np.vstack([a[0], b[0]])
    t = np.vstack([a[1], b[1] + len(a[0])])
    left = A.section_at(p, t, 0.5, (0.1, 0.0), others=[(-0.1, 0.0)])
    assert left["ok"] and left["contours_in_plane"] == 2
    assert left["contour_m"] == pytest.approx(2 * 16 * 0.05 * math.sin(math.pi / 16))
    wide = prism(ngon(16, 0.3), 1.0)  # one contour that contains both probes
    merged = A.section_at(*wide, 0.5, (0.1, 0.0), others=[(-0.1, 0.0)])
    assert not merged["ok"] and "another limb" in merged["reason"]
    missing = A.section_at(p, t, 0.5, (0.0, 0.0))
    assert not missing["ok"]


def test_components_and_boundary_edges():
    a = prism(ngon(8, 0.1), 1.0)
    b = prism(ngon(8, 0.02), 0.1, offset=(0.5, 0.0))
    p = np.vstack([a[0], b[0]])
    t = np.vstack([a[1], b[1] + len(a[0])])
    labels = A.connected_components(t, len(p))
    assert labels.max() == 1
    assert A.boundary_edge_count(t) == 0
    assert A.boundary_edge_count(t[1:]) == 3  # removing one triangle opens three edges
