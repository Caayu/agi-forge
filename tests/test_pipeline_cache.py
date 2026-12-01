"""NPC-01C: the incremental cache of the character pipeline, on a small synthetic graph (no Anny, no Blender).

    a ──> b ──> c        b's output is the parity of a's value plus a parameter, so a can change without
    d                    changing b's output (early cut-off of c)

Covers: no cache, valid cache, input change, missing and corrupted artifacts, algorithm (stage version) change,
interrupted stage and resume, leftovers of a killed process, forced rebuild, indirect dependencies, concurrent
publication, the output lock and refusing to mix two characters in one output directory.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from conftest import REPO

from agi_forge.character_lab.pipeline.build_spec import load_build
from agi_forge.character_lab.pipeline.graph import StageDef
from agi_forge.character_lab.pipeline.profiles import get_profile
from agi_forge.character_lab.pipeline.runner import Builder, BuildFailed, OutputMismatch
from agi_forge.character_lab.pipeline.store import OutputBusy, OutputLock, Store, save_npz

BUILD = REPO / "specs" / "npc" / "npc-01" / "npc-01.build.json"
VARIANT = REPO / "specs" / "npc" / "npc-01-variant-indigo" / "npc-01-variant-indigo.build.json"


class Graph:
    """A tiny graph whose behaviour the test changes through `cfg`; `runs` records executed stages."""

    def __init__(self):
        self.cfg = {"a": 1, "k": 0, "d": "x", "c_kind": "generation", "fail": None, "vb": "1"}
        self.runs = []

    def __call__(self, build, profile, render):
        cfg, runs = self.cfg, self.runs

        def run_a(ctx):
            runs.append("a")
            (ctx.out / "a.txt").write_text(str(ctx.params["value"]))
            return {"value": ctx.params["value"]}

        def run_b(ctx):
            runs.append("b")
            v = int(ctx.dep("a").file("a.txt").read_text())
            (ctx.out / "b.txt").write_text(str(v % 2 + ctx.params["k"]))
            if cfg["fail"] == "b":
                (ctx.out / "partial.bin").write_bytes(b"x" * 64)
                raise RuntimeError("interrupted on purpose")
            return {}

        def run_c(ctx):
            runs.append("c")
            (ctx.out / "c.txt").write_text(ctx.dep("b").file("b.txt").read_text() * 2)
            return {}

        def run_d(ctx):
            runs.append("d")
            (ctx.out / "d.txt").write_text(ctx.params["d"])
            return {}

        return {"a": StageDef("a", "generation", (), run_a, {"value": cfg["a"]}, modules=()),
                "b": StageDef("b", "generation", ("a",), run_b, {"k": cfg["k"]}, modules=(), version=cfg["vb"]),
                "c": StageDef("c", cfg["c_kind"], ("b",), run_c, {}, modules=()),
                "d": StageDef("d", "generation", (), run_d, {"d": cfg["d"]}, modules=())}


@pytest.fixture
def env(tmp_path):
    g = Graph()
    build = load_build(BUILD)
    store_root, out = tmp_path / "cache", tmp_path / "out"
    lines = []

    def builder(**kw):
        g.runs.clear()
        return Builder(build, get_profile("preview"), out, Store(store_root), graph_factory=g,
                       log_fn=lines.append, **kw)
    return {"g": g, "builder": builder, "store": store_root, "out": out, "lines": lines, "build": build}


def statuses(manifest):
    return {s["stage"]: s["status"] for s in manifest["stages"]}


def entry(env, stage):
    m = json.loads((env["out"] / "build-manifest.json").read_text())
    rel = next(s["entry"] for s in m["stages"] if s["stage"] == stage)
    return env["store"] / rel


def test_cold_then_warm_build(env):
    m = env["builder"]().run()
    assert env["g"].runs == ["a", "b", "c", "d"]
    assert set(statuses(m).values()) == {"done"} and m["status"] == "complete"
    m2 = env["builder"]().run()
    assert env["g"].runs == []
    assert set(statuses(m2).values()) == {"hit"}
    assert [s["fingerprint"] for s in m["stages"]] == [s["fingerprint"] for s in m2["stages"]]


def test_volatile_data_is_not_in_the_key(env):
    env["builder"]().run()
    e = entry(env, "a")
    man = json.loads((e / "manifest.json").read_text())
    assert "seconds" in man["metrics"] and "seconds" not in json.dumps(man["key"])
    assert "finished_at" not in json.dumps(man["key"])


def test_input_change_rebuilds_only_what_depends_on_it(env):
    env["builder"]().run()
    env["g"].cfg["d"] = "y"  # independent stage
    m = env["builder"]().run()
    assert env["g"].runs == ["d"]
    assert statuses(m) == {"a": "hit", "b": "hit", "c": "hit", "d": "done"}
    assert "param d" in next(s["reason"] for s in m["stages"] if s["stage"] == "d")


def test_indirect_dependency_and_early_cutoff(env):
    env["builder"]().run()
    env["g"].cfg["a"] = 3  # a changes, b's output (parity) does not: c is reused
    m = env["builder"]().run()
    assert env["g"].runs == ["a", "b"]
    assert statuses(m)["c"] == "hit"
    assert "input changed: a/a.txt" in next(s["reason"] for s in m["stages"] if s["stage"] == "b")
    env["g"].cfg["a"] = 4  # now b's output changes: c, which only depends on a indirectly, is rebuilt
    m = env["builder"]().run()
    assert env["g"].runs == ["a", "b", "c"]


def test_plan_does_not_run_and_marks_dependents_pending(env):
    env["builder"]().run()
    env["g"].cfg["a"] = 2
    plan = {s.name: s for s in env["builder"]().plan()}
    assert env["g"].runs == []
    assert plan["a"].status == "run" and plan["d"].status == "hit"
    assert plan["b"].status == "pending" and plan["c"].status == "pending" and "waits for a" in plan["c"].reason


def test_missing_artifact_is_rebuilt(env):
    env["builder"]().run()
    (entry(env, "b") / "b.txt").unlink()
    m = env["builder"]().run()
    assert env["g"].runs == ["b"]
    assert "artifact missing: b.txt" in next(s["reason"] for s in m["stages"] if s["stage"] == "b")
    assert statuses(m)["c"] == "hit"  # same output again: the dependent is reused


def test_corrupted_artifact_is_detected_by_hash(env):
    env["builder"]().run()
    f = entry(env, "b") / "b.txt"
    f.write_text("9")  # same size, different content
    m = env["builder"]().run()
    assert env["g"].runs == ["b"]
    assert "corrupted" in next(s["reason"] for s in m["stages"] if s["stage"] == "b")


def test_algorithm_version_change_invalidates(env):
    env["builder"]().run()
    env["g"].cfg["vb"] = "2"
    m = env["builder"]().run()
    assert env["g"].runs == ["b"]
    assert "version" in next(s["reason"] for s in m["stages"] if s["stage"] == "b")


def test_interrupted_stage_is_never_complete_and_build_resumes(env):
    env["g"].cfg["fail"] = "b"
    with pytest.raises(BuildFailed):
        env["builder"]().run()
    assert env["g"].runs == ["a", "b"]  # c not attempted after b failed
    man = json.loads((env["out"] / "build-manifest.json").read_text())
    assert man["status"] == "failed" and statuses(man) == {"a": "done", "b": "failed", "c": "skipped", "d": "skipped"}
    assert not (env["store"] / "b").exists() or not any((env["store"] / "b").iterdir())
    assert not any((env["store"] / ".tmp").iterdir())  # the partial output was discarded
    env["g"].cfg["fail"] = None
    m = env["builder"]().run()
    assert env["g"].runs == ["b", "c", "d"]
    assert statuses(m)["a"] == "hit"
    assert any("resuming an incomplete build" in x for x in env["lines"])


def test_leftovers_of_a_killed_process(env):
    env["builder"]().run()
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    tmp = env["store"] / ".tmp" / f"b-0123456789ab-{dead.pid}-abcdef"
    tmp.mkdir()
    (tmp / "b.txt").write_text("half")
    (entry(env, "b") / "manifest.json").unlink()  # an entry without manifest is incomplete, never a hit
    m = env["builder"]().run()
    assert not tmp.exists()
    assert env["g"].runs == ["b"]
    assert "manifest missing" in next(s["reason"] for s in m["stages"] if s["stage"] == "b")


def test_forced_rebuild_checks_determinism(env):
    env["builder"]().run()
    m = env["builder"](force=("b",)).run()
    assert env["g"].runs == ["b"]
    assert statuses(m)["b"] == "done" and statuses(m)["c"] == "hit"
    assert any("identical to the previous entry" in x for x in env["lines"])


def test_concurrent_publication_keeps_one_verified_entry(tmp_path):
    st = Store(tmp_path / "cache")
    fp = "f" * 64
    t1, t2 = st.new_tmp("x", fp), st.new_tmp("x", fp)
    (t1 / "o.txt").write_text("same")
    (t2 / "o.txt").write_text("same")
    e1 = st.publish("x", fp, t1, {"k": 1}, {})
    e2 = st.publish("x", fp, t2, {"k": 1}, {})
    assert e1.path == e2.path and not t2.exists()
    assert st.lookup("x", fp).entry is not None


def test_output_lock_refuses_a_second_build(env):
    with OutputLock(env["out"]):
        with pytest.raises(OutputBusy):
            env["builder"]().run()


def test_stale_output_lock_is_taken_over(env):
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    env["out"].mkdir(parents=True)
    (env["out"] / ".forge-build.lock").write_text(json.dumps({"pid": dead.pid}))
    env["builder"]().run()
    assert not (env["out"] / ".forge-build.lock").exists()


def test_other_character_cannot_reuse_an_output_directory(env):
    env["builder"]().run()
    other = load_build(VARIANT)
    with pytest.raises(OutputMismatch):
        Builder(other, get_profile("preview"), env["out"], Store(env["store"]), graph_factory=env["g"])
    with pytest.raises(OutputMismatch):  # nor the same character in another profile
        Builder(env["build"], get_profile("final"), env["out"], Store(env["store"]), graph_factory=env["g"])


def test_materialized_view_drops_files_of_an_older_build(env):
    env["g"].cfg["c_kind"] = "export"  # export/qc outputs are linked into <out>/glb/
    env["builder"]().run()
    assert (env["out"] / "glb" / "c.txt").exists()
    env["g"].cfg["c_kind"] = "generation"
    env["builder"]().run()
    assert not (env["out"] / "glb" / "c.txt").exists()


def test_save_npz_is_byte_deterministic(tmp_path):
    import numpy as np

    arr = {"pos": np.arange(30, dtype=np.float32).reshape(10, 3), "faces": np.arange(9).reshape(3, 3)}
    save_npz(tmp_path / "a.npz", **arr)
    os.utime(tmp_path / "a.npz", (0, 0))
    save_npz(tmp_path / "b.npz", **arr)
    assert (tmp_path / "a.npz").read_bytes() == (tmp_path / "b.npz").read_bytes()
    with np.load(tmp_path / "b.npz") as z:
        assert (z["pos"] == arr["pos"]).all() and (z["faces"] == arr["faces"]).all()
