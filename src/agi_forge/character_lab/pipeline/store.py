"""Content-addressed store of stage results (the incremental cache of the character pipeline).

An entry is a directory `<root>/<stage>/<fingerprint[:32]>/` holding the stage's output files and a
`manifest.json` that lists every file with its size and SHA-256, the full fingerprint and the key it was derived
from. The fingerprint is the SHA-256 of the canonical JSON of the key (stage version, source code hashes, tool
versions, effective parameters and the SHA-256 of every upstream file the stage reads). Volatile data (time, host,
duration) lives in `manifest.metrics` and never enters the key.

Rules that keep the cache safe:
- a stage writes into a private temporary directory under `<root>/.tmp/`; the manifest is written last and the
  directory is renamed into place in one step, so an interrupted stage never leaves an entry that looks complete;
- an entry is a hit only if its manifest parses, names the same fingerprint and every listed file exists with the
  recorded size and SHA-256; anything else is moved to `<root>/.trash/` and the stage runs again;
- entries are immutable: nothing writes into a published entry (consumers hard-link or copy out of it);
- two processes publishing the same fingerprint are safe: the rename of the second fails, the first entry wins
  after being verified; two builds into the same output directory are refused by `OutputLock`.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import shutil
import sys
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from agi_forge.character_lab.pipeline.files import link_or_copy, save_npz, sha256_file, write_json  # noqa: F401


MANIFEST = "manifest.json"
MANIFEST_SCHEMA = "agi-forge.character-lab.stage-manifest"
MANIFEST_VERSION = "0.1.0"


# ------------------------------------------------------------------------------------------- hashing


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def canonical_json(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode()


def fingerprint_of(key: dict) -> str:
    return sha256_bytes(canonical_json(key))


# ------------------------------------------------------------------------------------------- processes
def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform == "win32":
        PROCESS_QUERY_LIMITED_INFORMATION, STILL_ACTIVE = 0x1000, 259
        k32 = ctypes.windll.kernel32
        h = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not h:
            return False
        try:
            code = ctypes.c_ulong()
            if not k32.GetExitCodeProcess(h, ctypes.byref(code)):
                return False
            return code.value == STILL_ACTIVE
        finally:
            k32.CloseHandle(h)
    try:
        os.kill(pid, 0)  # POSIX only: signal 0 tests for existence (on Windows os.kill would terminate)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _rename_retry(src: Path, dst: Path, attempts: int = 20) -> None:
    """os.rename with retries: on Windows a scanner briefly holding a file makes a directory rename fail with
    PermissionError. FileExistsError (dst already there) is raised at once."""
    for i in range(attempts):
        try:
            os.rename(src, dst)
            return
        except FileExistsError:
            raise
        except PermissionError:
            if dst.exists():
                raise FileExistsError(str(dst))
            if i == attempts - 1:
                raise
            time.sleep(0.05 * (i + 1))


# ----------------------------------------------------------------------------------------------- store
@dataclass
class Entry:
    stage: str
    fingerprint: str
    path: Path
    manifest: dict

    def file(self, rel: str) -> Path:
        if rel not in self.manifest["outputs"]:
            raise KeyError(f"{self.stage}: no output {rel!r} (has {sorted(self.manifest['outputs'])[:8]}...)")
        return self.path / rel

    def sha(self, rel: str) -> str:
        return self.manifest["outputs"][rel]["sha256"]

    def outputs(self) -> dict:
        return self.manifest["outputs"]

    def report(self) -> dict:
        return json.loads((self.path / "report.json").read_text(encoding="utf-8")) \
            if "report.json" in self.manifest["outputs"] else {}

    @property
    def bytes(self) -> int:
        return sum(v["bytes"] for v in self.manifest["outputs"].values())


@dataclass
class Lookup:
    entry: Entry | None
    reason: str  # "hit", "absent", or why an existing entry was rejected


@dataclass
class Store:
    root: Path
    verify: str = "hash"  # "hash" (size + SHA-256 of every file) or "size"
    events: list = field(default_factory=list)

    def __post_init__(self):
        self.root = Path(self.root).resolve()
        (self.root / ".tmp").mkdir(parents=True, exist_ok=True)

    def entry_dir(self, stage: str, fp: str) -> Path:
        return self.root / stage / fp[:32]

    # -------------------------------------------------------------------- lookup and verification
    def check(self, path: Path, stage: str, fp: str) -> tuple[dict | None, str]:
        mf = path / MANIFEST
        if not path.exists():
            return None, "absent"
        if not mf.exists():
            return None, "manifest missing (incomplete entry)"
        try:
            m = json.loads(mf.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            return None, f"manifest unreadable ({e.__class__.__name__})"
        if m.get("schema") != MANIFEST_SCHEMA or m.get("fingerprint") != fp or m.get("stage") != stage:
            return None, "manifest does not match the fingerprint"
        for rel, meta in m["outputs"].items():
            f = path / rel
            if not f.is_file():
                return None, f"artifact missing: {rel}"
            if f.stat().st_size != meta["bytes"]:
                return None, f"artifact size changed: {rel}"
            if self.verify == "hash" and sha256_file(f) != meta["sha256"]:
                return None, f"artifact corrupted (sha256 mismatch): {rel}"
        return m, "hit"

    def lookup(self, stage: str, fp: str, quarantine: bool = True) -> Lookup:
        path = self.entry_dir(stage, fp)
        m, reason = self.check(path, stage, fp)
        if m is not None:
            return Lookup(Entry(stage, fp, path, m), "hit")
        if reason != "absent" and quarantine:
            self.quarantine(path, reason)
        return Lookup(None, reason)

    def quarantine(self, path: Path, reason: str) -> None:
        if not path.exists():
            return
        dst = self.root / ".trash" / f"{path.parent.name}-{path.name}-{uuid.uuid4().hex[:8]}"
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            _rename_retry(path, dst)
        except OSError:
            shutil.rmtree(path, ignore_errors=True)
        self.events.append({"quarantined": str(path), "reason": reason})
        shutil.rmtree(dst, ignore_errors=True)

    # ------------------------------------------------------------------------------- publishing
    def new_tmp(self, stage: str, fp: str) -> Path:
        d = self.root / ".tmp" / f"{stage}-{fp[:12]}-{os.getpid()}-{uuid.uuid4().hex[:6]}"
        d.mkdir(parents=True)
        return d

    def publish(self, stage: str, fp: str, tmp: Path, key: dict, metrics: dict, replace: bool = False) -> Entry:
        outputs = {}
        for f in sorted(p for p in tmp.rglob("*") if p.is_file()):
            rel = f.relative_to(tmp).as_posix()
            if rel == MANIFEST or ".part-" in rel:
                raise RuntimeError(f"{stage}: unexpected file {rel} in the stage output")
            outputs[rel] = {"sha256": sha256_file(f), "bytes": f.stat().st_size}
        manifest = {"schema": MANIFEST_SCHEMA, "schema_version": MANIFEST_VERSION, "stage": stage,
                    "fingerprint": fp, "key": key, "outputs": outputs, "metrics": metrics}
        write_json(tmp / MANIFEST, manifest)
        final = self.entry_dir(stage, fp)
        final.parent.mkdir(parents=True, exist_ok=True)
        if replace and final.exists():
            self.quarantine(final, "forced rebuild")
        try:
            _rename_retry(tmp, final)
        except FileExistsError:
            # another process published the same fingerprint first: keep the verified one
            m, reason = self.check(final, stage, fp)
            if m is None:
                self.quarantine(final, reason)
                _rename_retry(tmp, final)
                m = manifest
            else:
                shutil.rmtree(tmp, ignore_errors=True)
                self.events.append({"concurrent_publish": str(final)})
            return Entry(stage, fp, final, m)
        return Entry(stage, fp, final, manifest)

    def discard(self, tmp: Path) -> None:
        shutil.rmtree(tmp, ignore_errors=True)

    def collect_garbage(self) -> int:
        """Remove temporary directories left by processes that are no longer running (interrupted stages)."""
        n = 0
        for d in (self.root / ".tmp").iterdir():
            try:
                pid = int(d.name.rsplit("-", 2)[-2])
            except (ValueError, IndexError):
                pid = -1
            if not pid_alive(pid):
                shutil.rmtree(d, ignore_errors=True)
                n += 1
        trash = self.root / ".trash"
        if trash.exists():
            shutil.rmtree(trash, ignore_errors=True)
        return n


# ------------------------------------------------------------------------------------------ output lock
class OutputBusy(RuntimeError):
    pass


class OutputLock:
    """Exclusive lock of a build output directory (a lock file created with O_EXCL). A lock left by a process that
    is no longer running is taken over; a live one makes the second build fail instead of interleaving writes."""

    def __init__(self, out: Path):
        self.path = Path(out) / ".forge-build.lock"
        self.fd = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        for _ in range(2):
            try:
                self.fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(self.fd, json.dumps({"pid": os.getpid(), "since": time.time()}).encode())
                return self
            except FileExistsError:
                try:
                    holder = json.loads(self.path.read_text())
                except (OSError, ValueError):
                    holder = {"pid": -1}
                if pid_alive(int(holder.get("pid", -1))):
                    raise OutputBusy(f"{self.path.parent} is being built by process {holder['pid']}") from None
                self.path.unlink(missing_ok=True)  # stale lock of an interrupted build
        raise OutputBusy(f"could not lock {self.path.parent}")

    def __exit__(self, *exc):
        if self.fd is not None:
            os.close(self.fd)
            self.path.unlink(missing_ok=True)
        return False
