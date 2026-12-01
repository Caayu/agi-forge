"""Anny morphology adapter: Forge semantic controls -> MPFB2 target coefficients for the Anny backend.

This module does NOT import `anny`. Since B2 the realizable bindings come from the binding data
`data/morphology/anny-bindings.v1.json`, written by tools/morphology/validate_bindings.py: per control a
status (validated / refused with the reason), the validated extreme per direction, a region scale (from the
region-combination tests), the scale dimension and the target files (positive, negative) per side, plus the
SHA-256 of every target file. A request that touches a refused control, a non-validated direction, or the
draft catalog is refused explicitly (`realizable = False`, with the blockers). `BINDINGS` below is the
CANDIDATE table the validator starts from; it is not used to deform anything.

Resolution (`resolve_terms`): value v in [-1, 1] (bilateral: left s + a, right s - a; antisymmetric: the
side carries the sign) -> coefficient v * extreme(sign) * region_scale * weight; a negative coefficient
applies the negative target. The backend multiplies by D(body) / D(reference) of the control's scale
dimension (contract `anatomical_dimension.v1`) and verifies each target file's hash before applying it.
"""

from __future__ import annotations

import functools
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from agi_forge.character_lab.morphology import (
    CATALOG,
    CATALOG_DRAFT,
    CONTROLS,
    CORRECTIVE_PROFILE_NONE,
    CORRECTIVE_PROFILE_V1,
    MorphologyPlan,
    MorphologySpec,
)

ADAPTER_NAME = "agi-forge.anny-morphology"
ADAPTER_VERSION = "1.0.0"
BINDING_DATA = Path(__file__).resolve().parents[1] / "data" / "morphology" / "anny-bindings.v1.json"


class BindingDataError(RuntimeError):
    """Binding data missing or inconsistent."""


@functools.cache
def binding_data(path: str | None = None) -> dict:
    """The validated binding data and its SHA-256 (cached per process)."""
    f = Path(path) if path else BINDING_DATA
    if not f.is_file():
        raise BindingDataError(f"no binding data at {f}")
    raw = f.read_bytes()
    data = json.loads(raw)
    if data.get("schema") != "agi-forge.morphology-bindings" or data.get("catalog") != CATALOG:
        raise BindingDataError(f"{f}: not binding data for catalog {CATALOG}")
    if set(data["controls"]) != set(CONTROLS):
        raise BindingDataError(f"{f}: controls differ from catalog {CATALOG}")
    data["_sha256"] = hashlib.sha256(raw).hexdigest()
    return data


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
    "brow.angle": _lc(("eyebrows-angle-up", -1.0)),  # B2: "angle-up" LOWERS the outer brow (measured)
    "eyes.spacing": _lc("l-eye-trans-out", "r-eye-trans-out"),
    "eyes.size": _lc("{side}-eye-scale-incr"),
    "eyes.depth": _lc(("{side}-eye-push1-out", -1.0)),
    # B2: corner1 is the OUTER corner, corner2 the INNER one (measured); the draft bound corner2-up alone,
    # which tilts the eye DOWN. Tilt up = outer corner up and inner corner down.
    "eyes.canthal_tilt": _lc("{side}-eye-corner1-up", ("{side}-eye-corner2-up", -1.0)),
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
    # B2 (measured): asym-mouth-1 lowers one commissure (a tilt); asym-mouth-2 shifts the mouth sideways.
    # MPFB2 "-l"/"-r" do not follow one side convention: the validator maps the sides by measurement.
    "asymmetry.mouth_tilt": _asym("asym-mouth-1-{side}"),
    "asymmetry.jaw_deviation": _asym("asym-jaw-1-{side}"),
    "asymmetry.brow_height": _asym("asym-brown-1-{side}"),  # brown-1 raises one brow; brown-2 moves it sideways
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


def resolve_terms(morphology: MorphologySpec, bindings: dict) -> tuple[dict[str, dict[str, float]], list[str]]:
    """Coefficients per scale dimension and target file for a request, from binding data, plus blockers.

    bindings[cid] = {"status": "validated" | "refused", "reason": str, "scale_dimension": str,
                     "extreme": {"positive": k, "negative": k}, "region_scale": f,
                     "terms": [{"weight": w, "files": {side: [positive_file, negative_file | None]}}]}
    side is "" (midline), "l"/"r" (bilateral and antisymmetric). Control value v in [-1, 1] maps to a backend
    coefficient v * extreme(sign of v) * region_scale * weight; a negative coefficient applies the negative
    file. The backend multiplies by D(body) / D(reference) of the scale dimension."""
    out: dict[str, dict[str, float]] = {}
    blockers: list[str] = []
    sym, anti = morphology.controls_dict(), morphology.asymmetry_dict()
    for cid in sorted(set(sym) | set(anti)):
        s, a = sym.get(cid, 0.0), anti.get(cid, 0.0)
        if s == 0.0 and a == 0.0:
            continue
        b, kind = bindings.get(cid), CONTROLS[cid].kind
        if b is None or b["status"] != "validated":
            blockers.append(f"{cid}: not validated for this backend ({(b or {}).get('reason', 'no binding')})")
            continue
        if kind == "midline":
            sides = {"": s}
        elif kind == "bilateral":
            sides = {"l": s + a, "r": s - a}
        else:
            sides = {"l": a} if a > 0 else {"r": a}
        for side, v in sides.items():
            if v == 0.0:
                continue
            ext = b["extreme"]["positive" if v > 0 else "negative"]
            if ext <= 0.0:
                blockers.append(f"{cid}: the {'positive' if v > 0 else 'negative'} direction is not validated")
                continue
            k = v * ext * b["region_scale"]
            if kind == "antisymmetric":
                k = abs(k)  # the side carries the sign; asymmetry targets have no negative file
            for term in b["terms"]:
                c = term["weight"] * k
                pos, neg = term["files"][side]
                f = pos if c > 0 else neg
                if f is None:
                    blockers.append(f"{cid}: no target for coefficient {c:+.4f}")
                    continue
                dim = out.setdefault(b["scale_dimension"], {})
                dim[f] = dim.get(f, 0.0) + abs(c)
    return {d: dict(sorted(v.items())) for d, v in sorted(out.items())}, blockers


class AnnyMorphologyAdapter:
    name = ADAPTER_NAME
    version = ADAPTER_VERSION
    backend = "anny"

    def supported_catalogs(self) -> tuple[str, ...]:
        return (CATALOG,)

    def supported_corrective_profiles(self) -> tuple[str, ...]:
        return (CORRECTIVE_PROFILE_NONE, CORRECTIVE_PROFILE_V1)

    def plan(self, morphology: MorphologySpec | None, corrective_profile: str) -> MorphologyPlan:
        blockers: list[str] = []
        params: dict = {}
        dims: tuple[str, ...] = ()
        if corrective_profile not in self.supported_corrective_profiles():
            blockers.append(f"corrective profile {corrective_profile!r} unknown to {ADAPTER_NAME}")
        if morphology is not None and not morphology.is_neutral():
            if morphology.catalog == CATALOG_DRAFT:
                blockers.append(f"catalog {CATALOG_DRAFT!r} (morphology 0.1.0) was a draft and is never realizable; "
                                f"use morphology 0.2.0 with catalog {CATALOG!r}")
            elif morphology.catalog not in self.supported_catalogs():
                blockers.append(f"catalog {morphology.catalog!r} not supported by {ADAPTER_NAME}")
            else:
                data = binding_data()
                coeffs, blk = resolve_terms(morphology, data["controls"])
                blockers += blk
                if morphology.scale_normalization == "none":
                    coeffs = {"none": {f: c for fc in coeffs.values() for f, c in fc.items()}}
                dims = tuple(d for d in sorted(coeffs) if d != "none")
                params = {"coefficients": coeffs, "binding_data_sha256": data["_sha256"],
                          "scale_normalization": morphology.scale_normalization}
        return MorphologyPlan(
            adapter=ADAPTER_NAME, adapter_version=ADAPTER_VERSION, backend=self.backend, catalog=CATALOG,
            corrective_profile=corrective_profile, realizable=not blockers, blockers=tuple(blockers),
            scale_dimensions=dims, backend_parameters=params,
        )
