"""B2A (Body-to-Anthropometry), first foundation: deterministic measurements of a generated mesh.

Backend-neutral. Inputs are a `HumanMesh` (glTF frame, metres, rest pose) and the
landmarks the backend provides (`BackendResult.landmarks`): regressed keypoints and
ordered vertex loops. Every value states its method and unit.

What these are: geometric measurements of the model in its rest A-pose.
What these are NOT: ISO 7250-1 measurements of a person in standard posture,
population statistics, or calibrated anthropometry. Mass, body-fat percentage and
BMI are deliberately not reported: they need a tissue density / composition model
that the geometry does not determine.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from agi_forge.character_lab.mesh import HumanMesh

METHOD_VERSION = "agi-forge.b2a.v1"

NOT_MEASURED = {
    "mass": "needs a body density / composition model; geometry gives volume only "
            "(anny.Anthropometry.mass multiplies volume by a constant 980 kg/m^3, an assumption, not a measurement)",
    "body_fat_percent": "not determined by surface geometry",
    "bmi": "depends on mass, which is not measured",
    "chest_circumference": "in the rest A-pose the upper arms touch or nearly touch the torso at chest level; "
                           "a horizontal section cannot separate them reliably without a posed or segmented mesh",
}

LIMITATIONS = [
    "Measured on the rest A-pose mesh, not on a person in ISO 7250-1 standing posture.",
    "Keypoints are joint centres regressed linearly from vertices (anny COCO regressor), not palpated skin landmarks; "
    "segment lengths are joint-centre distances, not ISO segment lengths.",
    "Horizontal sections are taken at heights derived from keypoints or vertex loops; the 'tape' value is the convex-hull "
    "perimeter of the section contour (a taut tape bridges concavities), the 'contour' value follows the skin.",
    "Values are properties of the parametric model output; they say nothing about how representative the body is of a population.",
]


# ----------------------------------------------------------------------------- mesh primitives

def connected_components(indices: np.ndarray, n_vertices: int) -> np.ndarray:
    """Vertex labels of face-connected components (union-find), labels ordered by smallest vertex."""
    parent = np.arange(n_vertices)

    def find(a):
        root = a
        while parent[root] != root:
            root = parent[root]
        while parent[a] != root:
            parent[a], a = root, parent[a]
        return root

    for a, b, c in indices.astype(np.int64):
        ra, rb, rc = find(a), find(b), find(c)
        r = min(ra, rb, rc)
        parent[ra] = parent[rb] = parent[rc] = r
    roots = np.array([find(i) for i in range(n_vertices)])
    _, labels = np.unique(roots, return_inverse=True)
    return labels


def signed_volume(p: np.ndarray, t: np.ndarray) -> float:
    return float(np.einsum("ij,ij->i", p[t[:, 0]], np.cross(p[t[:, 1]], p[t[:, 2]])).sum() / 6.0)


def surface_area(p: np.ndarray, t: np.ndarray) -> float:
    return float(np.linalg.norm(np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]), axis=1).sum() / 2.0)


def boundary_edge_count(t: np.ndarray) -> int:
    e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
    _, counts = np.unique(e, axis=0, return_counts=True)
    return int((counts == 1).sum())


def horizontal_section(p: np.ndarray, t: np.ndarray, y: float) -> tuple[float, list[np.ndarray]]:
    """Closed contours of the plane Y = y with a closed triangle mesh, as (K, 2) arrays in (X, Z).

    If a vertex lies on the plane the plane is nudged upward by 1e-7 m steps
    (deterministic) so every crossing is a proper edge crossing. Returns the height used.
    """
    for _ in range(100):
        d = p[:, 1] - y
        if not np.any(np.abs(d) < 1e-9):
            break
        y += 1e-7
    above = d > 0
    tri_above = above[t]
    crossing = tri_above.any(axis=1) & ~tri_above.all(axis=1)
    edge_of = {}  # edge key -> [segment ids]
    seg_edges = []
    for f in np.nonzero(crossing)[0]:
        a, b, c = (int(i) for i in t[f])
        keys = [tuple(sorted(e)) for e in ((a, b), (b, c), (c, a)) if above[e[0]] != above[e[1]]]
        assert len(keys) == 2
        s = len(seg_edges)
        seg_edges.append(keys)
        for k in keys:
            edge_of.setdefault(k, []).append(s)

    def point(k):
        i, j = k
        w = (y - p[i, 1]) / (p[j, 1] - p[i, 1])
        q = p[i] + w * (p[j] - p[i])
        return (q[0], q[2])

    used = np.zeros(len(seg_edges), dtype=bool)
    loops = []
    for start in range(len(seg_edges)):
        if used[start]:
            continue
        used[start] = True
        first, cur_edge = seg_edges[start]
        pts = [point(first)]
        seg = start
        while cur_edge != first:
            pts.append(point(cur_edge))
            nxt = [s for s in edge_of[cur_edge] if s != seg]
            if len(nxt) != 1 or used[nxt[0]]:
                raise ValueError("section is not a closed manifold contour (open or non-manifold mesh)")
            seg = nxt[0]
            used[seg] = True
            a, b = seg_edges[seg]
            cur_edge = b if a == cur_edge else a
        loops.append(np.array(pts))
    return y, loops


def polygon_perimeter(q: np.ndarray) -> float:
    return float(np.linalg.norm(q - np.roll(q, 1, axis=0), axis=1).sum())


def polygon_area(q: np.ndarray) -> float:
    x, z = q[:, 0], q[:, 1]
    return float(abs(np.dot(x, np.roll(z, -1)) - np.dot(z, np.roll(x, -1))) / 2.0)


def convex_hull(q: np.ndarray) -> np.ndarray:
    """Andrew's monotone chain; returns hull vertices in counter-clockwise order."""
    pts = sorted(set(map(tuple, q.tolist())))
    if len(pts) <= 2:
        return np.array(pts)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for pt in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], pt) <= 0:
            lower.pop()
        lower.append(pt)
    for pt in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], pt) <= 0:
            upper.pop()
        upper.append(pt)
    return np.array(lower[:-1] + upper[:-1])


def point_in_polygon(pt: tuple[float, float], q: np.ndarray) -> bool:
    x, z = pt
    inside = False
    for (x1, z1), (x2, z2) in zip(q, np.roll(q, -1, axis=0)):
        if (z1 > z) != (z2 > z) and x < (x2 - x1) * (z - z1) / (z2 - z1) + x1:
            inside = not inside
    return inside


def section_at(p, t, y, probe, others=()) -> dict:
    """Measure the contour of the section at height y that contains the (X, Z) probe point."""
    y_used, loops = horizontal_section(p, t, y)
    hits = [q for q in loops if point_in_polygon(probe, q)]
    out = {"height_m": round(y_used, 9), "probe_xz_m": [round(float(v), 6) for v in probe], "contours_in_plane": len(loops)}
    if not hits:
        return {**out, "ok": False, "reason": "no section contour contains the probe point"}
    q = min(hits, key=polygon_area)  # innermost contour containing the probe
    merged = [i for i, o in enumerate(others) if point_in_polygon(o, q)]
    hull = convex_hull(q)
    out.update({
        "ok": not merged,
        "tape_m": polygon_perimeter(hull),
        "contour_m": polygon_perimeter(q),
        "area_m2": polygon_area(q),
        "breadth_x_m": float(q[:, 0].max() - q[:, 0].min()),
        "depth_z_m": float(q[:, 1].max() - q[:, 1].min()),
    })
    if merged:
        out["reason"] = "contour also contains another limb's probe point (limbs touching); value not a single-limb girth"
    return out


# ----------------------------------------------------------------------------- B2A

@dataclass(frozen=True)
class MeshTopology:
    """What `measure` derives from the triangle indices alone (components, boundary edges).

    It does not depend on vertex positions, so a caller that measures many bodies of the
    same topology (the A2B solver) computes it once and passes it to `measure` /
    `measure_values`. Results are identical with or without it.
    """

    indices: np.ndarray  # (F, 3) uint32, the indices this was computed from
    labels: np.ndarray  # (N,) component label per vertex
    component_faces: tuple  # per component: (Fc, 3) int64 triangles
    component_vertex_counts: tuple
    component_boundary_edges: tuple

    @classmethod
    def of(cls, mesh: HumanMesh) -> "MeshTopology":
        t = mesh.indices.astype(np.int64)
        labels = connected_components(t, mesh.vertex_count)
        face_label = labels[t[:, 0]]
        faces = tuple(t[face_label == c] for c in range(labels.max() + 1))
        return cls(mesh.indices, labels, faces, tuple(int((labels == c).sum()) for c in range(len(faces))),
                   tuple(boundary_edge_count(tc) for tc in faces))

    def matches(self, mesh: HumanMesh) -> bool:
        if len(self.labels) != mesh.vertex_count:
            return False
        return self.indices is mesh.indices or bool(np.array_equal(self.indices, mesh.indices))


PAIRS = {
    "shoulder_joint_breadth": ("left_shoulder", "right_shoulder"),
    "hip_joint_breadth": ("left_hip", "right_hip"),
    "upper_arm_length_left": ("left_shoulder", "left_elbow"),
    "upper_arm_length_right": ("right_shoulder", "right_elbow"),
    "forearm_length_left": ("left_elbow", "left_wrist"),
    "forearm_length_right": ("right_elbow", "right_wrist"),
    "thigh_length_left": ("left_hip", "left_knee"),
    "thigh_length_right": ("right_hip", "right_knee"),
    "shank_length_left": ("left_knee", "left_ankle"),
    "shank_length_right": ("right_knee", "right_ankle"),
}
JOINT_HEIGHTS = {
    "shoulder_joint_height": ("left_shoulder", "right_shoulder"),
    "hip_joint_height": ("left_hip", "right_hip"),
    "knee_joint_height": ("left_knee", "right_knee"),
}
SECTIONS = ("waist", "hip", "thigh_left", "thigh_right")


def _entry(value, unit, method, **extra):
    """Unrounded measurement entry; `measure` rounds it for the record."""
    return {"value": None if value is None else float(value), "unit": unit, "method": method, **extra}


def _evaluate(mesh: HumanMesh, landmarks: dict | None, topology: MeshTopology | None, sections_wanted) -> dict:
    """The single B2A implementation: unrounded entries plus the component and section reports.

    `sections_wanted` limits which horizontal sections are cut (the costly part once the
    topology is cached); everything else is always computed.
    """
    p = mesh.positions.astype(np.float64)
    if topology is None:
        topology = MeshTopology.of(mesh)
    elif not topology.matches(mesh):
        raise ValueError("MeshTopology does not belong to this mesh (different indices)")
    comps = []
    for c, tc in enumerate(topology.component_faces):
        comps.append({"component": c, "vertices": topology.component_vertex_counts[c], "triangles": int(len(tc)),
                      "boundary_edges": topology.component_boundary_edges[c],
                      "volume_m3": signed_volume(p, tc), "area_m2": surface_area(p, tc)})
    body = max(comps, key=lambda c: c["volume_m3"])
    tb = topology.component_faces[body["component"]]
    pb = p[topology.labels == body["component"]]

    m = {}
    out = {"components": comps, "body": body, "measurements": m, "sections": {}}
    m["stature"] = _entry(pb[:, 1].max() - pb[:, 1].min(), "m", "vertical (Y) extent of the body component, rest A-pose")
    m["body_volume"] = _entry(body["volume_m3"], "m^3", "divergence theorem over the closed body component (signed tetrahedra)")
    m["total_closed_volume"] = _entry(sum(c["volume_m3"] for c in comps), "m^3",
                                      "sum over all closed components (body + eyes + tongue); comparable to anny.Anthropometry.volume")
    m["body_surface_area"] = _entry(body["area_m2"], "m^2", "sum of body-component triangle areas")
    if not landmarks:
        return out
    kp = {k: np.array(v, dtype=np.float64) for k, v in landmarks.get("keypoints", {}).items()}
    kp_method = landmarks.get("keypoint_method", "backend keypoints")

    for name, idx in landmarks.get("vertex_loops", {}).items():
        loop = p[np.asarray(idx)]
        length = np.linalg.norm(loop - np.roll(loop, 1, axis=0), axis=1).sum()
        m[f"{name}_loop_length"] = _entry(length, "m", f"closed polyline through the backend's ordered '{name}' vertex loop "
                                          f"({landmarks.get('vertex_loop_source', {}).get(name, 'backend')}); follows the skin",
                                          height_m=round(float(loop[:, 1].mean()), 6))

    for name, (a, b) in PAIRS.items():
        if a in kp and b in kp:
            m[name] = _entry(np.linalg.norm(kp[a] - kp[b]), "m",
                             f"euclidean distance between keypoints {a} and {b} ({kp_method})")
    for name, keys in JOINT_HEIGHTS.items():
        if all(k in kp for k in keys):
            m[name] = _entry(np.mean([kp[k][1] for k in keys]), "m", f"mean Y of keypoints {' and '.join(keys)} above the floor")

    sections = out["sections"]
    if "waist" in sections_wanted and "waist" in landmarks.get("vertex_loops", {}):
        loop = p[np.asarray(landmarks["vertex_loops"]["waist"])]
        sections["waist"] = section_at(pb, tb, float(loop[:, 1].mean()), (0.0, float(loop[:, 2].mean())))
        sections["waist"]["level"] = "mean height of the waist vertex loop"
    if "hip" in sections_wanted and "left_hip" in kp and "right_hip" in kp:
        hip = (kp["left_hip"] + kp["right_hip"]) / 2
        sections["hip"] = section_at(pb, tb, float(hip[1]), (0.0, float(hip[2])))
        sections["hip"]["level"] = "height of the hip-joint keypoints (not the maximum buttock girth level)"
    if all(k in kp for k in ("left_hip", "left_knee", "right_hip", "right_knee")):
        mid = {s: (kp[f"{s}_hip"] + kp[f"{s}_knee"]) / 2 for s in ("left", "right")}
        for s, o in (("left", "right"), ("right", "left")):
            if f"thigh_{s}" not in sections_wanted:
                continue
            sections[f"thigh_{s}"] = section_at(pb, tb, float(mid[s][1]), (float(mid[s][0]), float(mid[s][2])),
                                                others=[(float(mid[o][0]), float(mid[o][2]))])
            sections[f"thigh_{s}"]["level"] = "midpoint between hip and knee keypoints"
    for name, sec in sections.items():
        if sec["ok"]:
            m[f"{name}_circumference_tape"] = _entry(sec["tape_m"], "m", f"convex-hull perimeter of the horizontal body section at the {sec['level']}",
                                                     height_m=sec["height_m"])
            m[f"{name}_circumference_contour"] = _entry(sec["contour_m"], "m", f"perimeter of the same section contour (follows concavities)",
                                                        height_m=sec["height_m"])
        else:
            m[f"{name}_circumference_tape"] = _entry(None, "m", f"horizontal section at the {sec['level']}", unavailable=sec["reason"])
    return out


def measure(mesh: HumanMesh, landmarks: dict | None, topology: MeshTopology | None = None) -> dict:
    """Full B2A report of one mesh, values rounded to 1e-6 (the form stored in generation records)."""
    raw = _evaluate(mesh, landmarks, topology, SECTIONS)
    body = raw["body"]
    res = {
        "method_version": METHOD_VERSION,
        "frame": "glTF: +Y up, +Z front, metres; rest A-pose",
        "components": [{**c, "role": "body" if c is body else "other", "volume_m3": round(c["volume_m3"], 8),
                        "area_m2": round(c["area_m2"], 6)} for c in raw["components"]],
        "measurements": {k: {**e, "value": None if e["value"] is None else round(e["value"], 6)}
                         for k, e in raw["measurements"].items()},
        "not_measured": NOT_MEASURED,
        "limitations": LIMITATIONS,
    }
    if body["boundary_edges"]:
        res["warnings"] = [f"body component has {body['boundary_edges']} boundary edges: volume is not of a closed surface"]
    for name, sec in raw["sections"].items():
        res.setdefault("sections", {})[name] = {k: (round(v, 6) if isinstance(v, float) and k != "height_m" else v)
                                                for k, v in sec.items()}
    return res


def measure_values(mesh: HumanMesh, landmarks: dict | None, names, topology: MeshTopology | None = None) -> dict:
    """Unrounded values of the named measurements only: {name: float | None}.

    Same operator as `measure` (both call `_evaluate`), without the report and cutting
    only the horizontal sections the names need. None means the measurement is
    unavailable for this body (e.g. a thigh section that merges with the other thigh);
    a name the operator does not produce raises KeyError.
    """
    wanted = {s for s in SECTIONS if any(n.startswith(f"{s}_circumference_") for n in names)}
    m = _evaluate(mesh, landmarks, topology, wanted)["measurements"]
    out = {}
    for n in names:
        if n in m:
            out[n] = m[n]["value"]
        elif n.endswith("_circumference_contour") and n[: -len("contour")] + "tape" in m:
            out[n] = None  # section cut but unavailable; only the tape entry carries the reason
        else:
            raise KeyError(n)
    return out


def summary(b2a: dict) -> dict:
    """Flat {name: value} view for tables and batch reports."""
    return {k: v["value"] for k, v in b2a["measurements"].items()}
