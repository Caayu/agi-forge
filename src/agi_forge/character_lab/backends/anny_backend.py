"""Anny (NAVER, Apache-2.0 code; MakeHuman/MPFB2 CC0 assets) body backend.

This is the only module that imports `anny`. Facts verified against anny 0.6.2:
- native frame is Z-up, character faces -Y, meters;
- rest pose is the MakeHuman A-pose; `forward()` with identity pose returns the
  same shape re-rooted (pelvis at origin), so v0.1A uses `rest_vertices`;
- phenotype `age` is NOT linear in years: anchors newborn=-1/3, baby=0,
  child=1/3, young=2/3, old=1; Anny's own calibration (data/shape_calibration)
  maps anny_age 0.77 -> 18 y and 0.83 -> 64 y, so the default 0.5 is ~13 y.
"""

from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path

import numpy as np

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
    def age_years_to_anny(age_years: float, sex_morph: float) -> tuple[float, dict]:
        anny, torch = _import_anny()
        from anny.shape_distribution import MorphologicalAgeMapping

        fname = "boys.pth" if sex_morph < 0.5 else "girls.pth"
        path = Path(anny.__file__).parent / "data" / "shape_calibration" / fname
        state = torch.load(path, map_location="cpu", weights_only=True)["morphological_age_mapping"]
        mapping = MorphologicalAgeMapping()
        mapping.load_state_dict(state)
        value = float(mapping.morphological_to_anny_age(torch.tensor([age_years], dtype=torch.float64))[0])
        meta = {
            "method": "anny.shape_distribution.MorphologicalAgeMapping (piecewise linear)",
            "calibration_file": f"anny/data/shape_calibration/{fname}",
            "calibration_sha256": _sha256_file(path),
            "anny_age_anchors": state["anny_age_anchors"].tolist(),
            "age_years_anchors": state["morphological_age_anchors"].tolist(),
        }
        return value, meta

    def generate(self, ref: BackendRef, body: Body, pose: str) -> BackendResult:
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
        faces = model.get_triangular_faces() if hasattr(model, "get_triangular_faces") else model.faces
        faces = faces.cpu().numpy()
        if faces.min() < 0 or faces.max() >= len(pos):
            raise RuntimeError("anny returned out-of-range face indices")

        mesh = HumanMesh(
            positions=pos.astype(np.float32),
            indices=faces.astype(np.uint32),
            info={
                "backend_frame": "anny: Z-up, faces -Y, meters",
                "transform_to_gltf": ANNY_TO_GLTF.tolist(),
                "grounding": "translated along +Y so min(Y) = 0",
                "bone_count": len(model.bone_labels),
                "rig_exported": False,
                "uv_exported": False,
            },
        )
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
        return BackendResult(mesh=mesh, resolved_parameters=resolved, environment=env, timings_s=timings)
