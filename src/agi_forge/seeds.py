"""64-bit seeds that survive JSON round-trips through JavaScript.

JSON numbers are IEEE-754 doubles in JavaScript (53-bit mantissa), so a uint64
seed stored as a number is silently corrupted. Seeds are therefore always
serialized as canonical decimal strings ("0" .. "18446744073709551615").

Named streams are derived with a versioned, hash-based scheme so that adding a
new stream never shifts the values of existing ones.
"""

from __future__ import annotations

import hashlib
import re

import numpy as np

UINT64_MAX = (1 << 64) - 1
_CANONICAL = re.compile(r"^(0|[1-9][0-9]{0,19})$")
STREAM_DERIVATION_VERSION = "agi-forge.seed-stream.v1"


def parse_seed(value: object) -> int:
    """Parse a canonical decimal-string uint64 seed. Rejects JSON numbers."""
    if isinstance(value, bool) or not isinstance(value, str):
        raise ValueError(
            f"seed must be a decimal string (got {type(value).__name__}); "
            "JSON numbers lose precision above 2**53 in JavaScript"
        )
    if not _CANONICAL.match(value):
        raise ValueError(f"seed {value!r} is not a canonical unsigned decimal string")
    seed = int(value)
    if seed > UINT64_MAX:
        raise ValueError(f"seed {value!r} exceeds uint64 range")
    return seed


def format_seed(seed: int) -> str:
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= UINT64_MAX:
        raise ValueError(f"seed must be an int in [0, 2**64-1], got {seed!r}")
    return str(seed)


def derive_stream_seed(root_seed: int, stream_name: str) -> int:
    """Derive an independent uint64 seed for a named stream (e.g. "body.morphology")."""
    if not stream_name or any(c.isspace() for c in stream_name):
        raise ValueError(f"invalid stream name {stream_name!r}")
    payload = f"{STREAM_DERIVATION_VERSION}\0{format_seed(root_seed)}\0{stream_name}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")


def stream_rng(root_seed: int, stream_name: str) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(derive_stream_seed(root_seed, stream_name)))
