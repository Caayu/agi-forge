"""Algorithm and tool identity for stage fingerprints.

- `code_hashes(modules)`: SHA-256 of every `agi_forge` source file a stage can execute, found by following the
  imports (AST, including imports inside functions) from the stage's entry modules. Editing any of them
  invalidates the stage; comment-only edits do too (conservative, never stale).
- `repo_file_hashes(paths)`: scripts outside the package (the Blender script, the glTF validator wrapper).
- `tool_versions(names)`: versions of the interpreters and libraries whose numerics or encoders shape the output.
  External executables (Blender, Node) are asked once and remembered per executable (path, size, mtime).
"""

from __future__ import annotations

import ast
import functools
import hashlib
import json
import subprocess
import sys
from importlib import metadata
from pathlib import Path

SRC = Path(__file__).resolve().parents[3]  # .../src
REPO = SRC.parent
PACKAGE = "agi_forge"


def _module_file(name: str) -> Path | None:
    base = SRC.joinpath(*name.split("."))
    if base.with_suffix(".py").is_file():
        return base.with_suffix(".py")
    if (base / "__init__.py").is_file():
        return base / "__init__.py"
    return None


def _imports(path: Path, modname: str) -> set[str]:
    tree = ast.parse(path.read_bytes(), filename=str(path))
    pkg = modname if path.name == "__init__.py" else modname.rsplit(".", 1)[0]
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = pkg.split(".")
                base = base[:len(base) - node.level + 1]
                mod = ".".join(base + ([node.module] if node.module else []))
            else:
                mod = node.module or ""
            found.add(mod)
            found.update(f"{mod}.{a.name}" for a in node.names)  # `from pkg import submodule`
    return {m for m in found if m == PACKAGE or m.startswith(PACKAGE + ".")}


@functools.lru_cache(maxsize=None)
def closure(modules: tuple[str, ...]) -> tuple[str, ...]:
    seen, todo = set(), list(modules)
    while todo:
        m = todo.pop()
        if m in seen:
            continue
        f = _module_file(m)
        if f is None:
            continue
        seen.add(m)
        parts = m.split(".")
        todo += [".".join(parts[:k]) for k in range(1, len(parts))]  # parent packages run on import
        todo += sorted(_imports(f, m))
    return tuple(sorted(seen))


def code_hashes(modules: tuple[str, ...]) -> dict:
    out = {}
    for m in closure(tuple(modules)):
        f = _module_file(m)
        out[f.relative_to(REPO).as_posix()] = hashlib.sha256(f.read_bytes()).hexdigest()
    return out


def repo_file_hashes(paths: tuple[str, ...]) -> dict:
    return {p: hashlib.sha256((REPO / p).read_bytes()).hexdigest() for p in paths}


def data_hashes(paths: tuple[str, ...]) -> dict:
    """Package data directories/files (relative to the repo): every file's SHA-256."""
    out = {}
    for p in paths:
        root = REPO / p
        files = sorted(x for x in root.rglob("*") if x.is_file()) if root.is_dir() else [root]
        for f in files:
            out[f.relative_to(REPO).as_posix()] = hashlib.sha256(f.read_bytes()).hexdigest()
    return out


_DISTS = {"numpy": "numpy", "scipy": "scipy", "torch": "torch", "anny": "anny", "pillow": "pillow",
          "pygltflib": "pygltflib"}


def tool_versions(names: tuple[str, ...], externals: dict | None = None) -> dict:
    out = {}
    for n in names:
        if n == "python":
            out[n] = sys.version.split()[0]
        elif n in _DISTS:
            out[n] = metadata.version(_DISTS[n])
        elif externals and n in externals:
            out[n] = externals[n]
        else:
            raise KeyError(f"unknown tool {n!r}")
    return out


def executable_version(exe: str, args: list[str], cache_file: Path) -> str:
    """First line of `exe args` (e.g. 'Blender 5.3.0'), remembered per (path, size, mtime)."""
    p = Path(exe)
    st = p.stat()
    ident = f"{p.resolve()}|{st.st_size}|{st.st_mtime_ns}|{' '.join(args)}"
    cache = {}
    if cache_file.exists():
        try:
            cache = json.loads(cache_file.read_text(encoding="utf-8"))
        except ValueError:
            cache = {}
    if ident not in cache:
        r = subprocess.run([exe, *args], capture_output=True, text=True, timeout=120)
        line = (r.stdout or r.stderr).strip().splitlines()[0].strip()
        cache[ident] = line
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(cache, indent=1), encoding="utf-8")
    return cache[ident]
