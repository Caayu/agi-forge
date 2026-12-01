"""Anny (NAVER, Apache-2.0 code; MakeHuman/MPFB2 CC0 assets) body backend.

This is the only module that imports `anny`. Facts verified against anny 0.6.2:
- native frame is Z-up, character faces -Y, meters;
- rest pose is the MakeHuman A-pose; `forward()` with identity pose returns the
  same shape re-rooted (pelvis at origin), so v0.1A uses `rest_vertices`;
- phenotype `age` is NOT linear in years: anchors newborn=-1/3, baby=0,
  child=1/3, young=2/3, old=1; Anny's own calibration (data/shape_calibration)
  maps anny_age 0.77 -> 18 y and 0.83 -> 64 y, so the default 0.5 is ~13 y;
- that age mapping is stored twice (boys.pth, girls.pth) with IDENTICAL tensors
  (Anny's own SimpleShapeDistribution asserts it). v0.1A picked the file by
  `sex_morph < 0.5`, which changed only the recorded provenance at 0.5, never
  the value. v0.1B loads both, verifies equality and records both hashes;
- faces are already triangles, aligned 1:1 with `face_texture_coordinate_indices`;
  UVs follow the OBJ convention (v up). glTF uses t = 1 - v (verified against
  Anny's own data/segmentation/body_parts_segmentation.png).
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

from agi_forge.character_lab import correctives
from agi_forge.character_lab.backends import BackendResult
from agi_forge.character_lab.mesh import HumanMesh
from agi_forge.character_lab.spec import BackendRef, Body

SUPPORTED_VERSION = "0.6.2"
# Only configurations whose code and data are cleared for commercial use.
# smpl/smplx topologies pull a non-commercial download and are refused.
ALLOWED_RIGS = {"anny"}
ALLOWED_TOPOLOGIES = {"anny"}

# Anny (Z-up, front -Y) -> glTF (Y-up, front +Z): (x, y, z) -> (x, z, -y). det = +1.
ANNY_TO_GLTF = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])

_MODEL_CACHE: dict[tuple, object] = {}
_KEYPOINT_CACHE: dict[tuple, object] = {}
_STATIC_CACHE: dict[tuple, dict] = {}
_CORRECTIVE_CACHE: dict[tuple, object] = {}
AGE_CALIBRATION_FILES = ("boys.pth", "girls.pth")

# Corrective gates (contract: morphology.CORRECTIVE_PROFILES). They are products of Anny's own
# interpolation weights: female weight s = gender (2 anchors), min/max-height weights 1 - h and h
# (2 anchors), old-age weight w_old = clip(3 * (anny_age - 2/3), 0, 1) (anchors young 2/3, old 1).
# The toe gates all carry s, so they are exactly zero for sex_morph = 0. Data r2 (after round 1):
# the quadratic sex term is split by the height weights, and the lip model gains s*(1-h)*w_old
# (mouth contact also exists in female-ish bodies at very low height and old age).
CORRECTIVE_GATE_MODELS = {
    "toes.lateral_separation": ("s*(1-h)", "s*h", "4*s*(1-s)*(1-h)", "4*s*(1-s)*h"),
    "lips.commissure_separation": ("(1-s)*(1-h)", "(1-s)*(1-h)*w_old", "s*(1-h)*w_old"),
}
SOURCE_MODEL_BUFFERS = ("template_vertices", "blendshapes", "phenotype_blendshape_projection",
                        "stacked_phenotype_blend_shapes_mask", "anchors.age", "anchors.gender", "anchors.muscle",
                        "anchors.weight", "anchors.height", "anchors.proportions")


def anny_data_root() -> Path:
    import anny

    return Path(anny.__file__).parent / "data"


@functools.cache
def local_change_targets() -> dict[str, tuple[str, str]]:
    """Anny local-change label -> (positive, negative) target paths relative to data/mpfb2/targets.

    Same rule as anny.models.full_model: the label is the positive target's name; c > 0 applies the
    positive target scaled by c, c < 0 the negative one scaled by |c| (genitals excluded)."""
    meta = json.loads((anny_data_root() / "mpfb2" / "targets" / "target.json").read_text(encoding="utf-8"))
    out = {}
    for key, m in meta.items():
        if key == "genitals":
            continue
        for cat in m["categories"]:
            if "opposites" not in cat:
                continue
            for side in ("left", "right", "unsided"):
                neg, pos = cat["opposites"][f"negative-{side}"], cat["opposites"][f"positive-{side}"]
                if neg and pos:
                    out[pos] = (f"{key}/{pos}.target.gz", f"{key}/{neg}.target.gz")
    return out


def read_target(rel_path: str) -> tuple[np.ndarray, np.ndarray, str]:
    """A MakeHuman/MPFB2 .target.gz: (base-mesh vertex ids, offsets in decimetres, MakeHuman axes, file SHA-256)."""
    import gzip

    path = anny_data_root() / "mpfb2" / "targets" / rel_path
    raw = path.read_bytes()
    ids, offs = [], []
    for line in gzip.decompress(raw).decode("ascii").splitlines():
        a = line.split()
        if a:
            ids.append(int(a[0]))
            offs.append([float(x) for x in a[1:4]])
    return np.array(ids, dtype=np.int64), np.array(offs, dtype=np.float64).reshape(-1, 3), hashlib.sha256(raw).hexdigest()


def target_delta(rel_path: str, base_mesh_vertex_indices: np.ndarray) -> tuple[np.ndarray, str]:
    """(N, 3) delta of a target on the topology, glTF frame, metres. MakeHuman axes (Y up, Z front) are the
    glTF axes; decimetres -> metres. Topology vertex i takes the offset of base-mesh vertex bmi[i]."""
    ids, offs, sha = read_target(rel_path)
    dense = np.zeros((int(max(ids.max(), base_mesh_vertex_indices.max())) + 1, 3))
    dense[ids] = offs
    return dense[base_mesh_vertex_indices] * 0.1, sha


class MorphologyTargets:
    """MPFB2 targets used by the morphology bindings: loaded once per process, each file verified against the
    SHA-256 recorded in the binding data (refused on mismatch), applied as sparse deltas (glTF metres)."""

    def __init__(self, base_mesh_vertex_indices: np.ndarray, expected_sha256: dict[str, str]):
        self.bmi = base_mesh_vertex_indices
        self.expected = dict(expected_sha256)
        self._cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def get(self, rel_path: str) -> tuple[np.ndarray, np.ndarray]:
        if rel_path not in self._cache:
            if rel_path not in self.expected:
                raise RuntimeError(f"morphology target {rel_path!r} is not declared in the binding data")
            dense, sha = target_delta(rel_path, self.bmi)
            if sha != self.expected[rel_path]:
                raise RuntimeError(f"morphology target {rel_path}: SHA-256 {sha} differs from the binding data "
                                   f"({self.expected[rel_path]}); refusing to apply")
            idx = np.flatnonzero(np.abs(dense).max(axis=1) > 0)
            self._cache[rel_path] = (idx, dense[idx])
        return self._cache[rel_path]

    def delta(self, coefficients: dict[str, float], n: int) -> np.ndarray:
        """Sum_k c_k * target_k, in a fixed (sorted) order so the float result is deterministic."""
        d = np.zeros((n, 3))
        for rel in sorted(coefficients):
            c = coefficients[rel]
            if c != 0.0:
                idx, v = self.get(rel)
                d[idx] += c * v
        return d


def body_dimensions(pos: np.ndarray, landmarks: dict) -> dict[str, float]:
    """Scale dimensions of the contract (morphology.SCALE_DIMENSIONS) on a grounded glTF mesh:
    head_height = crown - menton (fixed topology vertices), stature = max Y (feet at Y = 0)."""
    return {"head_height": float(pos[landmarks["crown"], 1] - pos[landmarks["menton"], 1]),
            "stature": float(pos[:, 1].max())}


def corrective_gates(body: Body) -> dict[str, list[float]]:
    """Gate values of every corrective of agi-forge.correctives.v1 for a body."""
    s, h = float(body.sex_morph), float(body.height)
    anny_age, _ = AnnyBackend.age_years_to_anny(body.age_years)
    w_old = min(1.0, max(0.0, 3.0 * (anny_age - 2.0 / 3.0)))
    q = 4.0 * s * (1.0 - s)
    return {
        "toes.lateral_separation": [s * (1.0 - h), s * h, q * (1.0 - h), q * h],
        "lips.commissure_separation": [(1.0 - s) * (1.0 - h), (1.0 - s) * (1.0 - h) * w_old, s * (1.0 - h) * w_old],
    }


def default_cache_dir() -> Path:
    return Path(os.environ.get("AGI_FORGE_CACHE_DIR", Path.cwd() / ".cache")) / "anny"


def _forbid_noncommercial_download(*_a, **_k):
    raise RuntimeError(
        "agi-forge: Anny attempted to download non-commercial (SMPL/SMPL-X) data; "
        "this is forbidden by the Character Lab license policy"
    )


def _import_anny():
    import anny
    import anny.paths
    import torch

    anny.paths.download_noncommercial_data = _forbid_noncommercial_download
    return anny, torch


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class AnnyBackend:
    name = "anny"

    def _check(self, ref: BackendRef) -> None:
        import anny

        if ref.version != anny.__version__:
            raise RuntimeError(f"spec pins anny {ref.version}, installed {anny.__version__}")
        if ref.version != SUPPORTED_VERSION:
            raise RuntimeError(f"anny {ref.version} not validated by this adapter ({SUPPORTED_VERSION})")
        if ref.rig not in ALLOWED_RIGS:
            raise ValueError(f"rig {ref.rig!r} not in license allowlist {sorted(ALLOWED_RIGS)}")
        if ref.topology not in ALLOWED_TOPOLOGIES:
            raise ValueError(f"topology {ref.topology!r} not in license allowlist {sorted(ALLOWED_TOPOLOGIES)}")

    def _model(self, ref: BackendRef):
        anny, torch = _import_anny()
        key = (ref.rig, ref.topology)
        if key not in _MODEL_CACHE:
            anny.paths.set_anny_cache_path(default_cache_dir())
            _MODEL_CACHE[key] = anny.Anny(
                rig=ref.rig,
                topology=ref.topology,
                local_changes="none",
                facial_actions="none",
                phenotypes="default",
                extrapolate_phenotypes=False,
                skinning_method="lbs",
            ).to(dtype=torch.float64)
        return _MODEL_CACHE[key]

    @staticmethod
    @functools.cache
    def _age_mapping():
        """Load the age mapping from both calibration files and require them to be identical."""
        anny, torch = _import_anny()
        from anny.shape_distribution import MorphologicalAgeMapping

        root = Path(anny.__file__).parent / "data" / "shape_calibration"
        states = {f: torch.load(root / f, map_location="cpu", weights_only=True)["morphological_age_mapping"]
                  for f in AGE_CALIBRATION_FILES}
        ref = states[AGE_CALIBRATION_FILES[0]]
        for f, st in states.items():
            if st.keys() != ref.keys() or not all(torch.equal(st[k], ref[k]) for k in ref):
                raise RuntimeError(f"anny age mapping in {f} differs from {AGE_CALIBRATION_FILES[0]}; "
                                   "the sex-independent age conversion is no longer valid")
        mapping = MorphologicalAgeMapping()
        mapping.load_state_dict(ref)
        meta = {
            "method": "anny.shape_distribution.MorphologicalAgeMapping (piecewise linear)",
            "sex_independent": True,
            "calibration_files": {f"anny/data/shape_calibration/{f}": _sha256_file(root / f)
                                  for f in AGE_CALIBRATION_FILES},
            "calibration_check": "morphological_age_mapping tensors identical in all files (torch.equal)",
            "anny_age_anchors": ref["anny_age_anchors"].tolist(),
            "age_years_anchors": ref["morphological_age_anchors"].tolist(),
        }
        return mapping, meta

    @staticmethod
    def age_years_to_anny(age_years: float, sex_morph: float | None = None) -> tuple[float, dict]:
        """Convert years to Anny's `age` phenotype. Independent of sex_morph (see module docstring)."""
        _, torch = _import_anny()
        mapping, meta = AnnyBackend._age_mapping()
        value = float(mapping.morphological_to_anny_age(torch.tensor([age_years], dtype=torch.float64))[0])
        return value, dict(meta)

    def _keypoints(self, ref: BackendRef, model):
        import anny.keypoints

        key = (ref.rig, ref.topology)
        if key not in _KEYPOINT_CACHE:
            _KEYPOINT_CACHE[key] = anny.keypoints.KeypointsRegressor.coco(model)
        return _KEYPOINT_CACHE[key]

    def _static(self, ref: BackendRef, model) -> dict:
        """Topology, UVs and the waist loop: fixed for a (rig, topology), built once per process.

        The arrays are shared by every HumanMesh of this topology and marked read-only.
        """
        key = (ref.rig, ref.topology)
        if key not in _STATIC_CACHE:
            from anny.anthropometry import BASE_MESH_WAIST_VERTICES

            faces = model.get_triangular_faces() if hasattr(model, "get_triangular_faces") else model.faces
            faces = faces.cpu().numpy()
            # UVs: triangle corners index `texture_coordinates` via face_texture_coordinate_indices.
            ftci = model.face_texture_coordinate_indices.cpu().numpy()
            if ftci.shape != faces.shape or not np.array_equal(model.faces.cpu().numpy(), faces):
                raise RuntimeError("anny faces are not the triangles aligned with face_texture_coordinate_indices")
            uv = model.texture_coordinates.cpu().numpy().astype(np.float64)
            base_index = model.base_mesh_vertex_indices.cpu().numpy().tolist()
            static = {
                "indices": faces.astype(np.uint32),
                "texcoords": np.stack([uv[:, 0], 1.0 - uv[:, 1]], axis=1).astype(np.float32),  # OBJ (v up) -> glTF (t down)
                "texcoord_indices": ftci.astype(np.uint32),
                "waist_loop": tuple(base_index.index(i) for i in BASE_MESH_WAIST_VERTICES),
                "index_range": (int(faces.min()), int(faces.max())),
            }
            for a in static.values():
                if isinstance(a, np.ndarray):
                    a.setflags(write=False)
            _STATIC_CACHE[key] = static
        return _STATIC_CACHE[key]

    def source_model_sha256(self, ref: BackendRef, model) -> str:
        """Hash of the model data the correctives were derived from (template, macro blendshapes,
        phenotype projection and anchors, float64 little-endian, fixed order)."""
        key = ("source", ref.rig, ref.topology)
        if key not in _CORRECTIVE_CACHE:
            bufs = dict(model.named_buffers())
            h = hashlib.sha256(b"agi-forge.source-model-hash.v1\0")
            for name in SOURCE_MODEL_BUFFERS:
                t = bufs[name].detach().cpu().numpy()
                h.update(f"{name}\0{t.shape}\0".encode())
                h.update(np.ascontiguousarray(t, dtype="<f8").tobytes())
            _CORRECTIVE_CACHE[key] = h.hexdigest()
        return _CORRECTIVE_CACHE[key]

    def corrective_data(self, ref: BackendRef, model, profile: str, root=None):
        """The verified data of a corrective profile (CorrectiveDataError if it does not match this
        backend, topology or source model). Cached per process for the packaged data."""
        static = self._static(ref, model)
        key = ("data", ref.rig, ref.topology, profile, str(root))
        if key not in _CORRECTIVE_CACHE:
            n = int(model.template_vertices.shape[0])
            _CORRECTIVE_CACHE[key] = correctives.load_profile(
                profile, backend={"name": "anny", "version": SUPPORTED_VERSION, "rig": ref.rig, "topology": ref.topology},
                topology=correctives.topology_sha256(static["indices"], n), source=self.source_model_sha256(ref, model),
                vertex_count=n, face_count=len(static["indices"]), root=root)
        return _CORRECTIVE_CACHE[key]

    def morphology_support(self, ref: BackendRef, model, data: dict) -> dict:
        """Targets (hash-verified), eyeball vertex sets and topology check for the binding data (cached)."""
        key = ("morph", ref.rig, ref.topology, data["_sha256"])
        if key not in _CORRECTIVE_CACHE:
            static = self._static(ref, model)
            n = int(model.template_vertices.shape[0])
            topo = correctives.topology_sha256(static["indices"], n)
            if data["topology_sha256"] != topo or data["backend"]["version"] != SUPPORTED_VERSION:
                raise RuntimeError("morphology binding data was made for another topology or backend version")
            w = model.vertex_bone_weights.cpu().numpy()
            bi = model.vertex_bone_indices.cpu().numpy()
            labels = list(model.bone_labels)
            dom = np.array([labels[b] for b in bi[np.arange(n), w.argmax(axis=1)]])
            _CORRECTIVE_CACHE[key] = {
                "targets": MorphologyTargets(model.base_mesh_vertex_indices.cpu().numpy(), data["targets"]),
                "eyeballs": {"L": np.flatnonzero(dom == "eye.L"), "R": np.flatnonzero(dom == "eye.R")},
            }
        return _CORRECTIVE_CACHE[key]

    def generate(self, ref: BackendRef, body: Body, pose: str, *, corrective_profile: str = "none",
                 morphology: dict | None = None) -> BackendResult:
        if pose != "rest":
            raise ValueError("AnnyBackend v0.1A supports only the rest pose")
        timings: dict[str, float] = {}
        t0 = time.perf_counter()
        self._check(ref)  # first call imports anny/torch/warp
        timings["import_and_check"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        model = self._model(ref)
        timings["model_load"] = time.perf_counter() - t0
        anny, torch = _import_anny()

        anny_age, age_meta = self.age_years_to_anny(body.age_years, body.sex_morph)
        phenotype = {
            "gender": body.sex_morph,
            "age": anny_age,
            "muscle": body.muscle,
            "weight": body.weight,
            "height": body.height,
            "proportions": body.proportions,
        }
        if sorted(phenotype) != sorted(model.phenotype_labels):
            raise RuntimeError(f"anny phenotype labels changed: {model.phenotype_labels}")

        t0 = time.perf_counter()
        with torch.no_grad():
            out = model(phenotype_kwargs={k: torch.tensor([v], dtype=torch.float64) for k, v in phenotype.items()})
        rest = out["rest_vertices"][0].cpu().numpy().astype(np.float64)
        timings["forward"] = time.perf_counter() - t0

        pos = rest @ ANNY_TO_GLTF.T
        pos[:, 1] -= pos[:, 1].min()  # feet on the floor plane
        static = self._static(ref, model)
        if static["index_range"][0] < 0 or static["index_range"][1] >= len(pos):
            raise RuntimeError("anny returned out-of-range face indices")
        morph_report = None
        macro = pos
        if morphology and morphology.get("coefficients"):
            # Morphology deltas on the macro body: D(body) / D(reference) per scale dimension, measured on the
            # macro-only mesh; re-grounded (feet controls move the floor contact). Then the correctives.
            from agi_forge.character_lab.backends.anny_morphology import binding_data

            t0 = time.perf_counter()
            data = binding_data()
            if morphology.get("binding_data_sha256") != data["_sha256"]:
                raise RuntimeError("morphology plan was made with other binding data")
            sup = self.morphology_support(ref, model, data)
            dims = body_dimensions(pos, data["landmarks"])
            refd = data["reference"]["dimensions"]
            scale = {d: (1.0 if d == "none" else dims[d] / refd[d]) for d in morphology["coefficients"]}
            delta = np.zeros_like(pos)
            for d in sorted(morphology["coefficients"]):
                delta += scale[d] * sup["targets"].delta(morphology["coefficients"][d], len(pos))
            pos = pos + delta
            pos[:, 1] -= pos[:, 1].min()
            morphed = pos
            timings["morphology_apply"] = time.perf_counter() - t0
            morph_report = {"binding_data_sha256": data["_sha256"],
                            "dimensions_m": {k: round(v, 6) for k, v in dims.items()},
                            "reference_dimensions_m": refd, "scale_factors": {k: round(v, 6) for k, v in scale.items()},
                            "targets_applied": sum(len(v) for v in morphology["coefficients"].values()),
                            "max_displacement_mm": round(float(np.linalg.norm(pos - macro, axis=1).max() * 1000), 4)}
        corrective_report = None
        if corrective_profile != "none":
            # Rest-shape correctives on the grounded glTF positions, before float32 conversion and before
            # the landmarks, so B2A measures the corrected mesh. Toe fields and their reserve never move Y.
            data = self.corrective_data(ref, model, corrective_profile)
            gates = corrective_gates(body)
            outcome = correctives.apply_profile(pos, static["indices"], data, gates)
            pos = outcome.positions
            timings.update(outcome.timings_s)
            corrective_report = {**outcome.report, "gate_models": {k: list(v) for k, v in CORRECTIVE_GATE_MODELS.items()}}
        morph_state = None
        if morph_report is not None:
            # The integrity check itself runs in generate() (morphology_qc.finish), where the final-mesh pairs of
            # the advisory anatomy QC are reused; other callers call morphology_qc.finish(result) directly.
            eyes = sup["eyeballs"]
            allv = np.concatenate(list(eyes.values()))
            near = {s: np.flatnonzero(np.linalg.norm(macro - macro[eb].mean(0), axis=1) < 0.03) for s, eb in eyes.items()}
            near = {s: v[~np.isin(v, allv)] for s, v in near.items()}
            morph_state = {"macro": macro, "morphed": morphed, "final": pos, "faces": static["indices"],
                           "eyeballs": eyes, "skin_near": near}

        mesh = HumanMesh(
            positions=pos.astype(np.float32),
            indices=static["indices"],
            texcoords=static["texcoords"],
            texcoord_indices=static["texcoord_indices"],
            info={
                "backend_frame": "anny: Z-up, faces -Y, meters",
                "transform_to_gltf": ANNY_TO_GLTF.tolist(),
                "grounding": "translated along +Y so min(Y) = 0",
                "bone_count": len(model.bone_labels),
                "rig_exported": False,
                "texcoord_source": "anny texture_coordinates + face_texture_coordinate_indices "
                                   "(MakeHuman base mesh UVs); glTF t = 1 - v",
            },
        )

        # B2A landmarks in the exported glTF frame. The COCO regressor is a convex vertex
        # blend (weights sum to 1), so regressing on the transformed positions is exact.
        kp = self._keypoints(ref, model)
        with torch.no_grad():
            kp_pos = kp({"vertices": torch.from_numpy(pos)[None]})[0].numpy()
        landmarks = {
            "keypoints": {label: [float(x) for x in kp_pos[i]] for i, label in enumerate(kp.labels)},
            "keypoint_method": "anny.keypoints.KeypointsRegressor.coco: linear vertex regression of joint "
                               "centres (not skin landmarks)",
            "keypoint_source_file": "anny/data/keypoints/coco.pth",
            "vertex_loops": {"waist": list(static["waist_loop"])},
            "vertex_loop_source": {"waist": "anny.anthropometry.BASE_MESH_WAIST_VERTICES (ordered closed loop)"},
        }
        resolved = {
            "constructor": {
                "rig": ref.rig,
                "topology": ref.topology,
                "local_changes": "none",
                "facial_actions": "none",
                "phenotypes": "default",
                "extrapolate_phenotypes": False,
                "skinning_method": "lbs",
                "pose_parameterization": model.pose_parameterization,
                "dtype": "float64",
            },
            "phenotype_kwargs": phenotype,
            "age_conversion": age_meta,
            "geometry_source": "forward()['rest_vertices'] (rest A-pose, no skinning applied)",
        }
        env = {
            "anny": anny.__version__,
            "torch": torch.__version__,
            "torch_num_threads": torch.get_num_threads(),
            "device": "cpu",
            "anny_cache_dir": "<AGI_FORGE_CACHE_DIR or ./.cache>/anny",
        }
        if corrective_report is not None:
            resolved["corrective_profile"] = corrective_profile
        if morph_report is not None:
            resolved["morphology_target_coefficients"] = morphology["coefficients"]
        return BackendResult(mesh=mesh, resolved_parameters=resolved, environment=env, timings_s=timings,
                             landmarks=landmarks, correctives=corrective_report, morphology=morph_report,
                             morphology_state=morph_state)
