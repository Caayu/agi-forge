"""Parametric body backends.

The Character Lab domain never imports a backend library directly; it asks
this registry for a backend by the name pinned in the spec. Each backend
translates domain `Body` controls into its own parameters and returns a
`HumanMesh` in the Character Lab coordinate convention, plus the exact
parameters it used.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from agi_forge.character_lab.mesh import HumanMesh
from agi_forge.character_lab.spec import BackendRef, Body


@dataclass(frozen=True)
class BackendResult:
    mesh: HumanMesh
    resolved_parameters: dict  # exact backend inputs, JSON-serializable
    environment: dict  # backend library versions and settings
    timings_s: dict
    # Backend-specific measurement support for B2A (keypoints, ordered vertex loops), glTF frame.
    landmarks: dict | None = None
    # Corrective verification report (correctives.apply_profile) when a corrective profile was applied.
    correctives: dict | None = None
    # Morphology realization report (scale factors, integrity) when a non-neutral morphology was applied.
    morphology: dict | None = None
    # Ancestry realization report (spec 0.4.0 body.ancestry): weights and displacement.
    ancestry: dict | None = None
    # Arrays for the morphology integrity check (morphology_qc.finish); not serialized.
    morphology_state: dict | None = field(default=None, repr=False, compare=False)


class BodyBackend(Protocol):
    name: str

    def generate(self, ref: BackendRef, body: Body, pose: str, *, corrective_profile: str = "none",
                 morphology: dict | None = None, ancestry: dict | None = None) -> BackendResult: ...


def get_backend(name: str) -> BodyBackend:
    if name == "anny":
        from agi_forge.character_lab.backends.anny_backend import AnnyBackend

        return AnnyBackend()
    raise ValueError(f"unknown body backend {name!r} (available: anny)")


def get_morphology_adapter(name: str):
    """The adapter that translates the Forge morphology contract for backend `name`
    (`morphology.MorphologyAdapter`). It does not import the backend library."""
    if name == "anny":
        from agi_forge.character_lab.backends.anny_morphology import AnnyMorphologyAdapter

        return AnnyMorphologyAdapter()
    raise ValueError(f"no morphology adapter for backend {name!r} (available: anny)")
