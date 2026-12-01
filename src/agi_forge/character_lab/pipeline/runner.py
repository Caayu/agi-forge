"""Plan and run a character build over the stage graph, with the content-addressed cache.

For each stage, in order: when every dependency has a verified entry, the stage's key (code, tools, effective
parameters, SHA-256 of the upstream files it reads) gives its fingerprint; a verified entry with that
fingerprint is reused (cache hit), otherwise the stage runs in a private directory and is published atomically.
A stage whose dependency still has to run is "pending" in a plan: its key depends on the upstream output, which
may turn out identical (then the stage is reused after all).

The output directory is a view: the final artifacts are linked from the store and listed in
`build-manifest.json` (written last). Stages never read from the output directory, so nothing left there by an
older build, or by another character, can leak into a new one.
"""

from __future__ import annotations

import functools
import json
import os
import platform
import time
from dataclasses import dataclass, field
from pathlib import Path

from agi_forge.character_lab.pipeline import sources
from agi_forge.character_lab.pipeline.build_spec import CharacterBuild
from agi_forge.character_lab.pipeline.graph import PIPELINE_VERSION, Environment, StageContext, StageDef, build_graph
from agi_forge.character_lab.pipeline.profiles import Profile
from agi_forge.character_lab.pipeline.store import (Entry, OutputLock, Store, fingerprint_of, link_or_copy,
                                                    write_json)

BUILD_MANIFEST = "build-manifest.json"
BUILD_MANIFEST_SCHEMA = "agi-forge.character-lab.build-manifest"


class BuildFailed(RuntimeError):
    pass


class OutputMismatch(RuntimeError):
    pass


@dataclass
class StageState:
    name: str
    kind: str
    status: str  # hit | run | pending | done | failed | skipped
    reason: str
    fingerprint: str | None = None
    entry: Entry | None = None
    key: dict | None = None
    seconds: float = 0.0  # stage work (run) or verification (hit)
    error: str | None = None

    def row(self, store_root: Path) -> dict:
        r = {"stage": self.name, "kind": self.kind, "status": self.status, "reason": self.reason,
             "fingerprint": self.fingerprint, "seconds": round(self.seconds, 2)}
        if self.entry is not None:
            r["entry"] = self.entry.path.relative_to(store_root).as_posix()
            r["outputs"] = len(self.entry.outputs())
            r["bytes"] = self.entry.bytes
            r["report"] = self.entry.report()
        if self.error:
            r["error"] = self.error
        return r


def _short(v, n=48) -> str:
    s = json.dumps(v, sort_keys=True) if not isinstance(v, str) else v
    return s if len(s) <= n else s[:n - 3] + "..."


def explain(prev: dict | None, key: dict) -> str:
    """Why a stage runs, from the difference between its previous key in this output and the new one."""
    if not prev:
        return "no cached result"
    if prev.get("stage_version") != key.get("stage_version") or prev.get("pipeline") != key.get("pipeline"):
        return "stage contract version changed"
    out = []
    for name in sorted(set(prev.get("params", {})) | set(key.get("params", {}))):
        a, b = prev.get("params", {}).get(name), key.get("params", {}).get(name)
        if a != b:
            out.append(f"param {name}: {_short(a, 28)} -> {_short(b, 28)}")
    for sect, what in (("inputs", "input"), ("code", "code"), ("data", "data"), ("tools", "tool")):
        pa, pb = prev.get(sect, {}), key.get(sect, {})
        changed = sorted(k for k in set(pa) | set(pb) if pa.get(k) != pb.get(k))
        if changed:
            more = f" (+{len(changed) - 2})" if len(changed) > 2 else ""
            out.append(f"{what} changed: {', '.join(changed[:2])}{more}")
    return "; ".join(out) if out else "no cached result (same key: entry missing or invalid)"


@dataclass
class Builder:
    build: CharacterBuild
    profile: Profile
    out: Path
    store: Store
    env: Environment = field(default_factory=Environment)
    force: tuple = ()
    render: str | None = None
    until: str | None = None
    log_fn: callable = functools.partial(print, flush=True)
    progress_interval_s: float = 10.0
    graph_factory: callable = build_graph  # tests inject small synthetic graphs

    def __post_init__(self):
        self.out = Path(self.out).resolve()
        if self.env.tool_cache is None:
            self.env.tool_cache = self.store.root / ".tools.json"
        self.graph = self.graph_factory(self.build, self.profile, self.render)
        if self.until:
            self.graph = self._ancestors(self.until)
        self._externals = {}
        self._lines: list[str] = []
        prev = self._read_out_manifest()
        self.previous = prev
        self.prev_keys = {s["stage"]: s.get("key") for s in prev.get("stages", [])} if prev else {}

    # ------------------------------------------------------------------------------------------ helpers
    def _ancestors(self, name: str) -> dict:
        if name not in self.graph:
            raise ValueError(f"unknown stage {name!r} (stages: {', '.join(self.graph)})")
        keep, todo = set(), [name]
        while todo:
            s = todo.pop()
            if s not in keep:
                keep.add(s)
                todo += list(self.graph[s].deps)
        return {k: v for k, v in self.graph.items() if k in keep}

    def log(self, msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        self._lines.append(line)
        self.log_fn(line)

    def _forced(self, name: str) -> bool:
        return any(name == f or name.startswith(f + ".") for f in self.force)

    def _read_out_manifest(self) -> dict | None:
        p = self.out / BUILD_MANIFEST
        if not p.exists():
            return None
        try:
            m = json.loads(p.read_text(encoding="utf-8"))
        except ValueError:
            return None
        if m.get("character_id") != self.build.character_id or m.get("profile") != self.profile.name:
            raise OutputMismatch(f"{self.out} holds {m.get('character_id')} ({m.get('profile')}); refusing to mix it "
                                 f"with {self.build.character_id} ({self.profile.name}): choose another --out")
        return m

    def key(self, sd: StageDef, deps: dict) -> dict:
        ext = {}
        for name in sd.externals:
            if name not in self._externals:
                self._externals[name] = self.env.external_version(name)
            ext[name] = self._externals[name]
        code = sources.code_hashes(sd.modules)
        code.update(sources.repo_file_hashes(sd.files))
        return {"pipeline": PIPELINE_VERSION, "stage": sd.name, "stage_version": sd.version,
                "code": code, "data": sources.data_hashes(sd.data) if sd.data else {},
                "tools": sources.tool_versions(sd.tools, ext), "params": sd.params,
                "inputs": sd.input_hashes(deps)}

    # --------------------------------------------------------------------------------------------- plan
    def plan(self) -> list[StageState]:
        """What a build would do now, without running anything (cache entries are verified)."""
        states: dict[str, StageState] = {}
        roots: dict[str, set] = {}  # the running stages a pending stage waits for
        for name, sd in self.graph.items():
            blocked = [d for d in sd.deps if states[d].entry is None]
            if blocked:
                roots[name] = set().union(*(roots.get(d, {d}) for d in blocked))
                order = [s for s in self.graph if s in roots[name]]
                states[name] = StageState(name, sd.kind, "pending", f"waits for {', '.join(order)} "
                                          "(reused afterwards if that output is unchanged)")
                continue
            deps = {d: states[d].entry for d in sd.deps}
            key = self.key(sd, deps)
            fp = fingerprint_of(key)
            if self._forced(name):
                states[name] = StageState(name, sd.kind, "run", "forced (--force)", fp, key=key)
                continue
            t0 = time.perf_counter()
            lk = self.store.lookup(name, fp, quarantine=False)  # a plan changes nothing
            dt = time.perf_counter() - t0
            if lk.entry is not None:
                states[name] = StageState(name, sd.kind, "hit", "cache hit", fp, lk.entry, key, dt)
            else:
                why = explain(self.prev_keys.get(name), key) if lk.reason == "absent" else lk.reason
                states[name] = StageState(name, sd.kind, "run", why, fp, key=key)
        return list(states.values())

    # ---------------------------------------------------------------------------------------------- run
    def run(self) -> dict:
        t_start = time.perf_counter()
        with OutputLock(self.out):
            gc = self.store.collect_garbage()
            b, p = self.build, self.profile
            resumed = self.previous is not None and self.previous.get("status") != "complete"
            self.log(f"forge  {b.character_id} | profile {p.name} | {len(self.graph)} stages | "
                     f"cache {self.store.root} | out {self.out}")
            if resumed:
                self.log(f"resuming an incomplete build of this output (status {self.previous.get('status')!r}); "
                         "finished stages come from the cache")
            if gc:
                self.log(f"removed {gc} temporary directories left by interrupted stages")
            self._write_out_manifest([], "running", t_start)
            states: dict[str, StageState] = {}
            failed = None
            for name, sd in self.graph.items():
                if failed:
                    states[name] = StageState(name, sd.kind, "skipped", f"not run: {failed} failed")
                    continue
                st = self._stage(sd, {d: states[d].entry for d in sd.deps})
                states[name] = st
                if st.status == "failed":
                    failed = name
            ordered = list(states.values())
            materialized = self._materialize(ordered) if not failed else []
            summary = self._write_out_manifest(ordered, "failed" if failed else "complete", t_start, materialized)
            self._print_summary(ordered, summary)
            (self.out / "build.log").write_text("\n".join(self._lines) + "\n", encoding="utf-8")
        if failed:
            raise BuildFailed(f"stage {failed} failed: {states[failed].error}")
        return summary

    def _stage(self, sd: StageDef, deps: dict) -> StageState:
        t0 = time.perf_counter()
        try:
            key = self.key(sd, deps)
        except Exception as e:  # an external tool missing, an unreadable dependency
            self.log(f"FAIL {sd.name:28s} {e}")
            return StageState(sd.name, sd.kind, "failed", "could not compute the stage key", error=str(e))
        fp = fingerprint_of(key)
        forced = self._forced(sd.name)
        if not forced:
            lk = self.store.lookup(sd.name, fp)
            if lk.entry is not None:
                dt = time.perf_counter() - t0
                self.log(f"HIT  {sd.name:28s} {fp[:10]}  verified {lk.entry.bytes / 1e6:8.1f} MB in {dt:5.2f} s")
                return StageState(sd.name, sd.kind, "hit", "cache hit", fp, lk.entry, key, dt)
            reason = explain(self.prev_keys.get(sd.name), key) if lk.reason == "absent" else lk.reason
        else:
            reason = "forced (--force)"
        self.log(f"RUN  {sd.name:28s} {fp[:10]}  {reason}")
        tmp = self.store.new_tmp(sd.name, fp)
        last = [time.perf_counter()]
        t_run = time.perf_counter()

        def stage_log(msg):
            self.log(f"     {sd.name:28s} {msg}")

        def progress(what, k, n):
            now = time.perf_counter()
            if k == n or now - last[0] >= self.progress_interval_s:
                last[0] = now
                self.log(f"     {sd.name:28s} {what} {k}/{n} ({now - t_run:.0f} s)")

        ctx = StageContext(self.build, sd.params, self.env, deps, tmp, stage_log, progress)
        try:
            report = sd.run(ctx)
            write_json(tmp / "report.json", report)
            seconds = time.perf_counter() - t_run
            metrics = {"seconds": round(seconds, 2), "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                       "workers": self.env.workers, "cpu_count": os.cpu_count(), "platform": platform.platform()}
            old = self.store.lookup(sd.name, fp).entry if forced else None
            entry = self.store.publish(sd.name, fp, tmp, key, metrics, replace=forced)
        except Exception as e:
            self.store.discard(tmp)
            seconds = time.perf_counter() - t_run
            self.log(f"FAIL {sd.name:28s} after {seconds:.1f} s: {e.__class__.__name__}: {e}")
            return StageState(sd.name, sd.kind, "failed", reason, fp, key=key, seconds=seconds,
                              error=f"{e.__class__.__name__}: {e}")
        note = ""
        if old is not None:
            diff = sorted(r for r in set(old.outputs()) | set(entry.outputs())
                          if old.outputs().get(r, {}).get("sha256") != entry.outputs().get(r, {}).get("sha256")
                          and not r.startswith("logs/"))
            note = "  identical to the previous entry" if not diff else f"  DIFFERS from the previous entry: {diff[:4]}"
        self.log(f"DONE {sd.name:28s} {seconds:7.1f} s  {len(entry.outputs())} files {entry.bytes / 1e6:.1f} MB{note}")
        return StageState(sd.name, sd.kind, "done", reason, fp, entry, key, seconds)

    # ----------------------------------------------------------------------------------- output view
    def _materialize(self, states: list[StageState]) -> list[str]:
        """Link the deliverables into the output directory and remove the ones an older build left there."""
        t0 = time.perf_counter()
        files: dict[str, Path] = {}
        for st in states:
            e = st.entry
            if e is None:
                continue
            if st.name == "assemble":
                for rel in e.outputs():
                    files[f"bundle/{rel}"] = e.path / rel
            elif st.kind in ("export", "qc"):
                for rel in e.outputs():
                    if rel != "report.json":
                        files[f"glb/{rel}"] = e.path / rel
            elif st.kind == "render":
                for rel in e.outputs():
                    if rel.startswith("renders/"):
                        files[f"renders/{st.name.split('.', 1)[1]}/{Path(rel).name}"] = e.path / rel
        for rel, src in files.items():
            dst = self.out / rel
            tmp = dst.with_name(dst.name + ".link-tmp")
            link_or_copy(src, tmp)
            os.replace(tmp, dst)
        previous = set(self.previous.get("materialized", [])) if self.previous else set()
        if self.until:  # a partial build adds to the view; it does not decide what the full build left there
            self.log(f"out  {len(files)} files linked into {self.out} (partial build: nothing removed)")
            return sorted(previous | set(files))
        stale = previous - set(files)
        for rel in stale:
            (self.out / rel).unlink(missing_ok=True)
        self.log(f"out  {len(files)} files linked into {self.out}" + (f", {len(stale)} stale removed" if stale else "")
                 + f" ({time.perf_counter() - t0:.2f} s)")
        return sorted(files)

    def _write_out_manifest(self, states, status, t_start, materialized=None) -> dict:
        by_kind: dict[str, float] = {}
        for st in states:
            if st.status == "done":
                by_kind[st.kind] = by_kind.get(st.kind, 0.0) + st.seconds
        verify = sum(st.seconds for st in states if st.status == "hit")
        b = self.build
        m = {"schema": BUILD_MANIFEST_SCHEMA, "schema_version": "0.1.0", "status": status, "until": self.until,
             "character_id": b.character_id, "profile": self.profile.name, "build": b.summary(),
             "profile_parameters": self.profile.__dict__,
             "licence_status": "NOT cleared for commercial distribution (body from Anny/NAVER tensors, "
                               "Apache-2.0 inferred, confirmation pending)",
             "cache_root": str(self.store.root), "environment": {"workers": self.env.workers, **self._externals},
             "seconds": {"total_wall": round(time.perf_counter() - t_start, 2),
                         "cache_verification": round(verify, 2),
                         **{k: round(v, 2) for k, v in sorted(by_kind.items())}},
             "counts": {s: sum(1 for st in states if st.status == s) for s in ("hit", "done", "failed", "skipped")},
             "stages": [{**st.row(self.store.root), "key": st.key} for st in states],
             "materialized": materialized or (self.previous or {}).get("materialized", []),
             "store_events": self.store.events}
        self.out.mkdir(parents=True, exist_ok=True)
        write_json(self.out / BUILD_MANIFEST, m)
        return m

    def _print_summary(self, states: list[StageState], m: dict) -> None:
        self.log("summary")
        for st in states:
            extra = "" if st.status != "done" else f"  ({st.reason})"
            self.log(f"  {st.status.upper():7s} {st.name:28s} {st.seconds:8.1f} s{extra}")
        s = m["seconds"]
        parts = ", ".join(f"{k} {v:.1f} s" for k, v in s.items() if k not in ("total_wall",))
        c = m["counts"]
        self.log(f"total {s['total_wall']:.1f} s ({parts}); {c['hit']} reused, {c['done']} built, "
                 f"{c['failed']} failed; manifest {self.out / BUILD_MANIFEST}")
