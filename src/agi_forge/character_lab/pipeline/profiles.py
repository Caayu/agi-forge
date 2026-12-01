"""Quality profiles of the character pipeline.

Both profiles run the same algorithms with the same artistic parameters, seed and identity; only resolutions and
the amount of export/QC/render work differ. `final` reproduces the approved NPC-01 delivery (authoring maps at 4096,
export textures capped at 2048, three GLB variants, pose QC with 10 frames per clip). `preview` is for fast artistic
review: maps at 1024 (the skin's micro-relief is band-limited by texel size, as in the final bake), one engine GLB
with every clip, export textures capped at 1024, no pose QC, and a short Cycles preview when renders are asked for.

Every value here that changes a stage's output is part of that stage's fingerprint (see `stages.py`), so preview
and final results never share an entry unless the stage's output does not depend on the profile at all (body,
eyes fit, hair, garment geometry and weights are identical in both profiles and are shared, by content).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Profile:
    name: str
    skin_size: int | None  # None: the appearance spec's skin.texture_size
    skin_size_cap: int | None
    eye_size: int
    garment_base: int  # shirt/trousers/boots at base, skirt/apron at base/2, cuffs/belt at base/4
    export_texture_max: int
    export_variants: tuple | None  # None: the build spec's variants
    pose_qc_frames: int  # 0: skip the pose QC
    render_views: str
    render_samples: int

    def skin_texture_size(self, appearance: dict) -> int:
        s = int(appearance.get("skin", {}).get("texture_size", 4096)) if self.skin_size is None else self.skin_size
        if self.skin_size_cap:
            s = min(s, self.skin_size_cap)
        if s < 256 or s > 8192 or s & (s - 1):
            raise ValueError(f"skin texture size {s} must be a power of two in [256, 8192]")
        return s

    def variants(self, build_variants: tuple) -> tuple:
        if self.export_variants is None:
            return tuple(build_variants)
        return tuple(v for v in self.export_variants if v in build_variants) or (build_variants[0],)

    def export_dir_label(self) -> str:
        return {2048: "2k", 1024: "1k", 4096: "4k"}.get(self.export_texture_max, f"{self.export_texture_max}px")


PROFILES = {
    "final": Profile("final", skin_size=None, skin_size_cap=None, eye_size=1024, garment_base=4096,
                     export_texture_max=2048, export_variants=None, pose_qc_frames=10,
                     render_views="final", render_samples=40),
    "preview": Profile("preview", skin_size=None, skin_size_cap=1024, eye_size=512, garment_base=1024,
                       export_texture_max=1024, export_variants=("engine",), pose_qc_frames=0,
                       render_views="preview", render_samples=16),
}


def get_profile(name: str) -> Profile:
    try:
        return PROFILES[name]
    except KeyError:
        raise ValueError(f"unknown profile {name!r} (available: {', '.join(PROFILES)})") from None
