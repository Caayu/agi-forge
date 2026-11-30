import json
import sys
from pathlib import Path

import pytest

TESTS = Path(__file__).parent
REPO = TESTS.parent
sys.path.insert(0, str(TESTS))
GOLDEN = json.loads((TESTS / "golden.json").read_text(encoding="utf-8"))
EXAMPLE_SPEC = REPO / "specs" / "characters" / "cl-adult-neutral-0001.json"


def pytest_configure(config):
    config.addinivalue_line("markers", "anny: runs the real Anny backend (slow: imports torch/warp)")
    config.addinivalue_line("markers", "slow: rebuilds data or runs long probes (tens of seconds)")


@pytest.fixture
def example_spec_dict():
    return json.loads(EXAMPLE_SPEC.read_text(encoding="utf-8"))
