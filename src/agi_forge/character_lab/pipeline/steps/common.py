"""Helpers shared by the stages: reading the body entry and writing PNGs into a stage's output directory."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def load_face(body_entry):
    from agi_forge.character_lab.appearance import face as FA

    rep = body_entry.report()
    lm = {k: (np.array(v) if isinstance(v, list) else v) for k, v in rep["landmarks"].items()}
    return FA.Face(**lm)


def load_body(body_entry):
    """(body.npz arrays, landmarks as a Face, rest joint heads by bone name)."""
    d = np.load(body_entry.file("body.npz"))
    face = load_face(body_entry)
    joints = {str(n): h for n, h in zip(d["rig_names"], d["rig_heads"])}
    return d, face, joints


def save_png(path: Path, img) -> None:
    from agi_forge.character_lab.appearance import bake as BK

    path.parent.mkdir(parents=True, exist_ok=True)
    BK.save_png(path, img)
