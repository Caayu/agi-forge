"""Build the v0.2A round-trip goals from the committed v0.1B generation records.

  uv run python tools/build_roundtrip_goals.py [OUT_DIR]

For each of the six v0.1B characters, writes a goal whose targets are every
targetable B2A measurement stored in its record
(artifacts/v0.1B/records/diagnosis-r2/<id>.record.json), with the character's own
age_years and sex_morph fixed. The original controls are NOT written anywhere in the
goal: the reference is the neutral 0.5 configuration and the start is either that
reference or an explicit point that differs from the original in every control.
Default OUT_DIR: specs/goals/v0.2A/roundtrip.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from agi_forge.character_lab.anthropometry_goal import FREE_PARAMETERS, SCHEMA_ID, SCHEMA_VERSION, TARGETS, parse_goal  # noqa: E402

RECORDS = REPO / "artifacts" / "v0.1B" / "records" / "diagnosis-r2"
# Start points (muscle, weight, height, proportions). None = start at the reference (0.5 everywhere).
STARTS = {
    "cl-b01-m22-lean-tall": None,
    "cl-b02-f26-average": (0.2, 0.8, 0.7, 0.2),
    "cl-b03-m47-heavy": None,
    "cl-b04-f36-athletic": (0.3, 0.2, 0.8, 0.3),
    "cl-b05-m79-short-slight": None,
    "cl-b06-f71-heavy": (0.8, 0.3, 0.6, 0.8),
}
SEED_BASE = 4200000000000000000


def build(character_id: str, index: int) -> dict:
    record = json.loads((RECORDS / f"{character_id}.record.json").read_text(encoding="utf-8"))
    body = record["spec"]["body"]
    measurements = record["anthropometry"]["measurements"]
    goal = {
        "schema": SCHEMA_ID,
        "schema_version": SCHEMA_VERSION,
        "character_id": character_id.replace("cl-b", "cl-rt-b", 1),
        "seed": str(SEED_BASE + index),
        "backend": record["spec"]["backend"],
        "measurement_method": record["anthropometry"]["method_version"],
        "fixed": {"age_years": body["age_years"], "sex_morph": body["sex_morph"]},
        "reference": {c: 0.5 for c in FREE_PARAMETERS},
        "free_parameters": list(FREE_PARAMETERS),
        "targets": {n: {"value": measurements[n]["value"], "unit": measurements[n]["unit"]} for n in TARGETS},
        "export": {"texcoords": True},
        "pose": "rest",
    }
    if STARTS[character_id] is not None:
        goal["initial"] = dict(zip(FREE_PARAMETERS, STARTS[character_id]))
        assert all(goal["initial"][c] != body[c] for c in FREE_PARAMETERS)
    parse_goal(goal)
    return goal


def main(out_dir: str) -> int:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for index, character_id in enumerate(STARTS, start=1):
        goal = build(character_id, index)
        path = out / f"{goal['character_id']}.json"
        path.write_text(json.dumps(goal, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else str(REPO / "specs" / "goals" / "v0.2A" / "roundtrip")))
