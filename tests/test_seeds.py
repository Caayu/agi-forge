import json

import pytest

from conftest import GOLDEN

from agi_forge.seeds import UINT64_MAX, derive_stream_seed, format_seed, parse_seed, stream_rng


def test_uint64_extremes_roundtrip_as_strings():
    for s in (0, 1, 2**53 + 1, UINT64_MAX):
        text = json.dumps({"seed": format_seed(s)})
        assert parse_seed(json.loads(text)["seed"]) == s


@pytest.mark.parametrize("bad", [123, 1.0, True, None, "", "01", "-1", "+1", " 1", "1e3", "0x10", str(2**64)])
def test_rejects_non_canonical_or_numeric_seeds(bad):
    with pytest.raises(ValueError):
        parse_seed(bad)


def test_stream_derivation_is_stable_and_independent():
    root = 11400714819323198485
    assert derive_stream_seed(root, "body.morphology") == derive_stream_seed(root, "body.morphology")
    assert derive_stream_seed(root, "body.morphology") != derive_stream_seed(root, "appearance.skin")
    assert derive_stream_seed(root, "a") != derive_stream_seed(root + 1, "a")
    assert stream_rng(root, "x").integers(0, 2**63, 4).tolist() == stream_rng(root, "x").integers(0, 2**63, 4).tolist()


def test_stream_seed_golden():
    # Changing this value breaks every stored character: bump STREAM_DERIVATION_VERSION instead.
    assert derive_stream_seed(11400714819323198485, "body.morphology") == GOLDEN["seed_stream_body_morphology"]
