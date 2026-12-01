"""Deterministic file writers and hashing used by the stages.

Kept apart from the cache mechanics (store.py) on purpose: these functions decide the bytes of every stage output,
so they are part of every stage's code identity; the bookkeeping of the cache is not, and can change without
invalidating cached results.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import uuid
import zipfile
from pathlib import Path

import numpy as np

_ZIP_EPOCH = (1980, 1, 1, 0, 0, 0)


def sha256_file(path: Path, bufsize: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(bufsize)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def save_npz(path: Path, **arrays) -> None:
    """`np.savez_compressed` with fixed zip timestamps and sorted members: the same arrays give the same bytes
    (numpy stamps each member with the current time, which would make every file hash unique)."""
    path = Path(path)
    tmp = path.with_name(path.name + f".part-{uuid.uuid4().hex[:8]}")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in sorted(arrays):
            buf = io.BytesIO()
            np.lib.format.write_array(buf, np.asanyarray(arrays[name]), allow_pickle=False)
            info = zipfile.ZipInfo(name + ".npy", date_time=_ZIP_EPOCH)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o600 << 16
            zf.writestr(info, buf.getvalue())
    os.replace(tmp, path)


def write_json(path: Path, obj, indent: int | None = 1) -> None:
    """JSON written through a temporary file and an atomic replace, with LF line ends on every platform (the bytes
    of a stage output, hence the keys of its dependents, must not depend on the operating system)."""
    path = Path(path)
    tmp = path.with_name(path.name + f".part-{uuid.uuid4().hex[:8]}")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(obj, indent=indent))
    os.replace(tmp, path)


def link_or_copy(src: Path, dst: Path) -> None:
    """Hard link (same volume, instant) or copy. Published entries are immutable, so sharing the inode is safe;
    an in-place edit of a linked copy would be caught by the SHA-256 check of the entry."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)
