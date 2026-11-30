"""Anny morphology adapter (draft): Forge semantic controls -> Anny local-change coefficients.

This module does NOT import `anny` and does not deform anything. It holds the draft
binding table (catalog control -> Anny local-change labels or MPFB2 asymmetry targets,
with signs) and computes the coefficients a request would translate to. Stage B0 ships
it so the contract has a concrete second side; every non-neutral request is refused
(`realizable = False`) until stage B2 validates each binding, measures the validated
ranges, loads the asymmetry targets with their hashes and adds scale normalization.
Corrective profiles (B1) are realizable with neutral morphology; the backend applies them.

Binding semantics:
- midline control m:        coef[label] += w * m
- bilateral control (s, a): coef[l-label] += w * (s + a); coef[r-label] += w * (s - a)
  ("l-" is the character's left, +X in glTF: the MPFB2 "-l" asymmetry targets move
  vertices at mean x > 0 in the investigation, to be re-verified in B2)
- antisymmetric control a:  a > 0 -> coef[<target>-l] += w * a; a < 0 -> coef[<target>-r] += w * |a|
Each Anny label takes a signed coefficient in [-1, 1] (negative applies the opposite
target). Labels are not shared between controls, so |coef| <= |w| * (|s| + |a|) <= 1.

The labels come from investigation §5.2 and are DRAFT: their names are verified
against the model's own label list (tests/test_morphology_contract.py reads the list
recorded in artifacts/v0.2B/analysis/morphology_capacity.json), their meaning is not.
"""

from __future__ import annotations

from dataclasses import dataclass

from agi_forge.character_lab.morphology import (
    CATALOG,
    CONTROLS,
    CORRECTIVE_PROFILE_NONE,
    CORRECTIVE_PROFILE_V1,
    MorphologyPlan,
    MorphologySpec,
)

ADAPTER_NAME = "agi-forge.anny-morphology"
ADAPTER_VERSION = "0.1.0-draft"
BINDING_STATUS = "draft"  # labels verified to exist; meaning, sign and range not yet validated (B2)


@dataclass(frozen=True)
class Binding:
    source: str  # "local_change" (loaded by Anny) or "asym_target" (MPFB2 .target.gz, loaded by the adapter in B2)
    terms: tuple[tuple[str, float], ...]  # (label, weight); "{side}" -> "l"/"r" for bilateral and antisymmetric controls


def _lc(*terms):
    return Binding("local_change", tuple((t, 1.0) if isinstance(t, str) else t for t in terms))


def _asym(name):
    return Binding("asym_target", ((name, 1.0),))


BINDINGS: dict[str, Binding] = {
    "craniofacial.head_width": _lc("head-scale-horiz-incr"),
    "craniofacial.head_depth": _lc("head-scale-depth-incr"),
    "craniofacial.head_height": _lc("head-scale-vert-incr"),
    "craniofacial.occiput_depth": _lc("head-back-scale-depth-incr"),
    "forehead.height": _lc("forehead-scale-vert-incr"),
    "forehead.projection": _lc("forehead-trans-forward"),
    "forehead.temple_width": _lc("forehead-temple-incr"),
    "brow.ridge_projection": _lc("eyebrows-trans-forward"),
    "brow.height": _lc("eyebrows-trans-up"),
    "brow.angle": _lc("eyebrows-angle-up"),
    "eyes.spacing": _lc("l-eye-trans-out", "r-eye-trans-out"),
    "eyes.size": _lc("{side}-eye-scale-incr"),
    "eyes.depth": _lc(("{side}-eye-push1-out", -1.0)),
    "eyes.canthal_tilt": _lc("{side}-eye-corner2-up"),
    "eyes.aperture": _lc("{side}-eye-height2-incr"),
    "eyes.upper_lid_fold": _lc("{side}-eye-eyefold-up"),
    "eyes.epicanthal_fold": _lc("{side}-eye-epicanthus-out"),
    "eyes.vertical_position": _lc("{side}-eye-trans-up"),
    "nose.length": _lc("nose-scale-vert-incr"),
    "nose.projection": _lc("nose-trans-forward"),
    "nose.dorsum_convexity": _lc("nose-hump-incr"),
    "nose.bridge_width": _lc("nose-width1-incr"),
    "nose.base_width": _lc("nose-scale-horiz-incr"),
    "nose.alar_flare": _lc("nose-flaring-incr"),
    "nose.tip_rotation": _lc("nose-point-up"),
    "nose.tip_width": _lc("nose-point-width-incr"),
    "lips.mouth_width": _lc("mouth-scale-horiz-incr"),
    "lips.upper_volume": _lc("mouth-upperlip-volume-incr"),
    "lips.lower_volume": _lc("mouth-lowerlip-volume-incr"),
    "lips.philtrum_depth": _lc("mouth-philtrum-volume-incr"),
    "lips.cupids_bow": _lc("mouth-cupidsbow-incr"),
    "chin.projection": _lc("chin-prominent-incr"),
    "chin.height": _lc("chin-height-incr"),
    "chin.width": _lc("chin-width-incr"),
    "jaw.mandible_width": _lc("chin-bones-incr"),
    "jaw.prognathism": _lc("chin-prognathism-incr"),
    "cheeks.zygomatic_prominence": _lc("{side}-cheek-bones-incr"),
    "cheeks.malar_volume": _lc("{side}-cheek-volume-incr"),
    "ears.size": _lc("{side}-ear-scale-incr"),
    "ears.protrusion": _lc("{side}-ear-flap-incr"),
    "ears.lobe_size": _lc("{side}-ear-lobe-incr"),
    "ears.vertical_position": _lc("{side}-ear-trans-up"),
    "asymmetry.nose_deviation": _asym("asym-nose-1-{side}"),
    "asymmetry.mouth_tilt": _asym("asym-mouth-2-{side}"),  # asym-mouth-1-l creates intersections at weight 1
    "asymmetry.jaw_deviation": _asym("asym-jaw-1-{side}"),
    "asymmetry.brow_height": _asym("asym-brown-2-{side}"),
    "frame.shoulder_breadth": _lc("measure-shoulder-dist-incr"),
    "frame.torso_length": _lc("torso-scale-vert-incr"),
    "frame.neck_length": _lc("neck-scale-vert-incr"),
    "frame.pelvis_width": _lc("hip-scale-horiz-incr"),
    "frame.upper_arm_length": _lc("{side}-upperarm-scale-vert-incr"),
    "frame.forearm_length": _lc("{side}-lowerarm-scale-vert-incr"),
    "frame.thigh_length": _lc("{side}-upperleg-scale-vert-incr"),
    "frame.shank_length": _lc("{side}-lowerleg-scale-vert-incr"),
    "frame.hand_size": _lc("{side}-hand-scale-incr"),
    "frame.foot_size": _lc("{side}-foot-scale-incr"),
    "muscle.shoulder_arm": _lc("{side}-upperarm-shoulder-muscle-incr", "{side}-upperarm-muscle-incr",
                               "{side}-lowerarm-muscle-incr"),
    "muscle.chest": _lc("torso-muscle-pectoral-incr"),
    "muscle.back": _lc("torso-muscle-dorsi-incr"),
    "muscle.leg": _lc("{side}-upperleg-muscle-incr", "{side}-lowerleg-muscle-incr"),
    "adiposity.abdominal": _lc("stomach-pregnant-incr"),
    "adiposity.gluteofemoral": _lc("buttocks-volume-incr", "l-upperleg-fat-incr", "r-upperleg-fat-incr"),
    "adiposity.upper_limb": _lc("{side}-upperarm-fat-incr", "{side}-lowerarm-fat-incr"),
    "adiposity.lower_leg": _lc("{side}-lowerleg-fat-incr"),
    "adiposity.submental": _lc("neck-double-incr"),
}

_SIDE_TAG = {"left": "l", "right": "r"}


def translate(morphology: MorphologySpec) -> dict[str, dict[str, float]]:
    """Unscaled backend coefficients of a request: {"local_change": {...}, "asym_target": {...}}.

    Pure arithmetic over the binding table; zero coefficients are omitted, keys sorted."""
    out: dict[str, dict[str, float]] = {"local_change": {}, "asym_target": {}}

    def add(source, label, value):
        if value != 0.0:
            out[source][label] = out[source].get(label, 0.0) + value

    sym, anti = morphology.controls_dict(), morphology.asymmetry_dict()
    for cid in sorted(set(sym) | set(anti)):
        b, kind = BINDINGS[cid], CONTROLS[cid].kind
        for label, w in b.terms:
            if kind == "midline":
                add(b.source, label, w * sym.get(cid, 0.0))
            elif kind == "bilateral":
                s, a = sym.get(cid, 0.0), anti.get(cid, 0.0)
                add(b.source, label.format(side=_SIDE_TAG["left"]), w * (s + a))
                add(b.source, label.format(side=_SIDE_TAG["right"]), w * (s - a))
            else:  # antisymmetric
                a = anti.get(cid, 0.0)
                side = "left" if a > 0 else "right"
                add(b.source, label.format(side=_SIDE_TAG[side]), w * abs(a))
    return {src: dict(sorted(v.items())) for src, v in out.items()}


class AnnyMorphologyAdapter:
    name = ADAPTER_NAME
    version = ADAPTER_VERSION
    backend = "anny"

    def supported_catalogs(self) -> tuple[str, ...]:
        return (CATALOG,)

    def supported_corrective_profiles(self) -> tuple[str, ...]:
        """Corrective profiles this adapter realizes (B1: both, with neutral morphology only)."""
        return (CORRECTIVE_PROFILE_NONE, CORRECTIVE_PROFILE_V1)

    def plan(self, morphology: MorphologySpec | None, corrective_profile: str) -> MorphologyPlan:
        blockers: list[str] = []
        params: dict = {}
        dims: tuple[str, ...] = ()
        if corrective_profile not in self.supported_corrective_profiles():
            blockers.append(f"corrective profile {corrective_profile!r} unknown to {ADAPTER_NAME}")
        # agi-forge.correctives.v1 is realizable since B1 (data verified by the backend when it is applied).
        if morphology is not None:
            if morphology.catalog not in self.supported_catalogs():
                blockers.append(f"catalog {morphology.catalog!r} not supported by {ADAPTER_NAME}")
            elif not morphology.is_neutral():
                params = {"unscaled_coefficients": translate(morphology), "binding_status": BINDING_STATUS}
                touched = {cid for cid, _ in morphology.controls} | {cid for cid, _ in morphology.asymmetry}
                if morphology.scale_normalization != "none":
                    dims = tuple(sorted({CONTROLS[c].scale_dimension for c in touched}))
                blockers.append("non-neutral morphology: bindings and validated ranges not established yet (stage B2)")
        return MorphologyPlan(
            adapter=ADAPTER_NAME, adapter_version=ADAPTER_VERSION, backend=self.backend, catalog=CATALOG,
            corrective_profile=corrective_profile, realizable=not blockers, blockers=tuple(blockers),
            scale_dimensions=dims, backend_parameters=params,
        )
