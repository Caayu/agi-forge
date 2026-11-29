"""Seeded variation of domain body controls (backend-agnostic).

Applied before the backend sees the body. Every random draw comes from a named,
versioned stream derived from the spec seed (`seeds.stream_rng`), so changing
one stream never shifts another and the same spec always yields the same body.
"""

from __future__ import annotations

from dataclasses import asdict, replace

from agi_forge.character_lab.spec import Body, BodyVariation
from agi_forge.seeds import derive_stream_seed, format_seed, stream_rng

# Order matters: it is the draw order inside the stream (part of the method version).
JITTERED_CONTROLS = ("muscle", "weight", "height", "proportions")


def stream_name(method: str) -> str:
    return f"body.variation.{method}"


def apply_variation(seed: int, body: Body, variation: BodyVariation) -> tuple[Body, dict]:
    """Return the effective body and a JSON-safe report of the streams consumed."""
    if variation.method != "uniform_jitter.v1":
        raise ValueError(f"unknown body variation method {variation.method!r}")
    report = {"method": variation.method, "amplitude": variation.amplitude, "streams_consumed": []}
    if variation.amplitude == 0.0:
        report["effective_body"] = asdict(body)
        return body, report
    name = stream_name(variation.method)
    rng = stream_rng(seed, name)
    offsets = rng.uniform(-variation.amplitude, variation.amplitude, size=len(JITTERED_CONTROLS))
    values = {}
    for key, off in zip(JITTERED_CONTROLS, offsets):
        values[key] = min(1.0, max(0.0, getattr(body, key) + float(off)))
    effective = replace(body, **values)
    report["streams_consumed"].append({
        "name": name,
        "derived_seed": format_seed(derive_stream_seed(seed, name)),
        "generator": "numpy PCG64, Generator.uniform",
        "draws": {k: float(o) for k, o in zip(JITTERED_CONTROLS, offsets)},
    })
    report["effective_body"] = asdict(effective)
    return effective, report
