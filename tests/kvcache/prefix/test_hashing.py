"""The hash chain: what the root folds in, how blocks chain, and fixed vectors."""

from __future__ import annotations

import hashlib
import struct
from dataclasses import replace

import pytest

from ayaka.core.multimodal import ImageSpan
from ayaka.kvcache.prefix import hashing
from ayaka.kvcache.prefix.hashing import (
    CACHE_FORMAT_VERSION,
    DIGEST_SIZE,
    ChainRoot,
    chain_digests,
    image_span_block_aux,
    root_digest,
    root_digest_v1,
)

pytestmark = pytest.mark.unit

_IDENTITY = ChainRoot(model_id="tiny/abc", dtype="fp16", codec="raw", block_size=4)


def _manual_root(identity: ChainRoot, salt: str) -> bytes:
    """The root written out from the documented layout, sharing no code with the module."""

    def field(data: bytes) -> bytes:
        return struct.pack("<I", len(data)) + data

    payload = (
        field(identity.model_id.encode())
        + field(identity.dtype.encode())
        + field(identity.codec.encode())
        + struct.pack("<I", identity.block_size)
        + struct.pack("<I", CACHE_FORMAT_VERSION)
        + struct.pack("<I", identity.lookahead)
        + field(identity.adapter_id.encode())
        + field(identity.weights_revision.encode())
        + struct.pack("<I", identity.num_loops)
        + field(identity.host_codec.encode())
        + field(salt.encode())
    )
    return hashlib.blake2b(payload, digest_size=16).digest()


def test_the_root_follows_the_documented_layout() -> None:
    assert CACHE_FORMAT_VERSION == 2
    assert root_digest(_IDENTITY, "tenant") == _manual_root(_IDENTITY, "tenant")
    assert len(root_digest(_IDENTITY, None)) == DIGEST_SIZE


def test_fixed_vectors_catch_a_silent_format_change() -> None:
    # Recomputed from the v2 layout in the module docstring; change only with a version bump.
    root = root_digest(_IDENTITY, None)
    chain = chain_digests(root, [1, 2, 3, 4, 5, 6, 7, 8], 4)

    assert root.hex() == "c70a58eeb265542e581e55b8e72c21a7"
    assert [d.hex() for d in chain] == [
        "ea3f843e088669c662b0be989fbf362c",
        "9b9e6237484b353ef59245ade6d522bd",
    ]


@pytest.mark.parametrize(
    "changed",
    [
        replace(_IDENTITY, model_id="tiny/abd"),
        replace(_IDENTITY, dtype="bf16"),
        replace(_IDENTITY, codec="fp8"),
        replace(_IDENTITY, block_size=8),
        replace(_IDENTITY, lookahead=1),
        replace(_IDENTITY, adapter_id="lora-a"),
        replace(_IDENTITY, weights_revision="rev-2"),
        replace(_IDENTITY, num_loops=2),
        replace(_IDENTITY, host_codec="wht_int4"),
    ],
)
def test_every_identity_field_changes_the_root(changed: ChainRoot) -> None:
    assert root_digest(changed, None) != root_digest(_IDENTITY, None)


def test_the_salt_changes_the_root_and_none_equals_empty() -> None:
    assert root_digest(_IDENTITY, "a") != root_digest(_IDENTITY, "b")
    assert root_digest(_IDENTITY, "a") != root_digest(_IDENTITY, None)
    assert root_digest(_IDENTITY, "") == root_digest(_IDENTITY, None)


def test_the_format_version_changes_the_root(monkeypatch: pytest.MonkeyPatch) -> None:
    before = root_digest(_IDENTITY, None)
    monkeypatch.setattr(hashing, "CACHE_FORMAT_VERSION", CACHE_FORMAT_VERSION + 1)

    assert root_digest(_IDENTITY, None) != before


def test_length_prefixes_keep_fields_apart() -> None:
    joined = replace(_IDENTITY, model_id="ab", dtype="c")
    split = replace(_IDENTITY, model_id="a", dtype="bc")

    assert root_digest(joined, None) != root_digest(split, None)


def test_only_full_blocks_get_a_digest() -> None:
    root = root_digest(_IDENTITY, None)

    assert chain_digests(root, [1, 2, 3], 4) == []
    assert len(chain_digests(root, list(range(11)), 4)) == 2


def test_a_digest_depends_on_every_block_before_it() -> None:
    root = root_digest(_IDENTITY, None)
    a = chain_digests(root, [1, 2, 3, 4, 9, 9, 9, 9], 4)
    b = chain_digests(root, [1, 2, 3, 5, 9, 9, 9, 9], 4)

    assert a[0] != b[0]
    assert a[1] != b[1]  # the same second block under a different first block


def test_chaining_in_pieces_equals_chaining_at_once() -> None:
    root = root_digest(_IDENTITY, "s")
    tokens = list(range(100, 124))
    whole = chain_digests(root, tokens, 4)
    first = chain_digests(root, tokens[:8], 4)
    rest = chain_digests(first[-1], tokens[8:], 4)

    assert whole == first + rest


def test_large_token_ids_are_hashed_as_uint32() -> None:
    root = root_digest(_IDENTITY, None)

    assert chain_digests(root, [2**32 - 1] * 4, 4) != chain_digests(root, [0] * 4, 4)


def test_aux_bytes_change_the_digest() -> None:
    root = root_digest(_IDENTITY, None)

    assert chain_digests(root, [1, 2, 3, 4], 4, aux=b"img") != chain_digests(root, [1, 2, 3, 4], 4)


@pytest.mark.unit
def test_multi_lora_and_host_codec_isolate_root_digests() -> None:
    base = root_digest(_IDENTITY, None)
    lora_a = root_digest(replace(_IDENTITY, adapter_id="lora-sales"), None)
    lora_b = root_digest(replace(_IDENTITY, adapter_id="lora-code"), None)
    wht = root_digest(replace(_IDENTITY, host_codec="wht_int4"), None)
    looped = root_digest(replace(_IDENTITY, num_loops=2), None)

    assert len({base, lora_a, lora_b, wht, looped}) == 5


@pytest.mark.unit
def test_multimodal_per_block_aux_preserves_text_prefix_and_isolates_image_blocks() -> None:
    root = root_digest(_IDENTITY, None)
    # 12 tokens -> 3 blocks of 4: block 0 is pure text, blocks 1..2 hold an ImageSpan [4..10).
    tokens = list(range(1, 13))
    span = ImageSpan(image_index=0, token_offset=4, token_count=6)
    aux_a = image_span_block_aux([span], ["sha256_img_a"], block_size=4)
    aux_b = image_span_block_aux([span], ["sha256_img_b"], block_size=4)

    assert 0 not in aux_a
    assert set(aux_a) == {1, 2}
    assert b"mm:sha256_img_a:0" in aux_a[1]
    assert b"mm:sha256_img_a:4" in aux_a[2]

    plain = chain_digests(root, tokens, 4)
    digests_a = chain_digests(root, tokens, 4, block_aux=aux_a)
    digests_b = chain_digests(root, tokens, 4, block_aux=aux_b)

    # Pure-text block 0 is identical across plain text and both images.
    assert digests_a[0] == plain[0]
    assert digests_b[0] == plain[0]
    # Blocks touching the image differ from plain text and from each other.
    assert digests_a[1] != plain[1]
    assert digests_a[1] != digests_b[1]
    assert digests_a[2] != digests_b[2]


def test_nondefault_identity_uses_a_length_prefixed_extended_root() -> None:
    identity = replace(
        _IDENTITY, adapter_id="ab", weights_revision="cd", num_loops=2, host_codec="fp8"
    )

    def field(value: bytes) -> bytes:
        return struct.pack("<I", len(value)) + value

    payload = (
        field(b"tiny/abc")
        + field(b"fp16")
        + field(b"raw")
        + struct.pack("<III", 4, 2, 0)
        + field(b"ab")
        + field(b"cd")
        + struct.pack("<I", 2)
        + field(b"fp8")
        + field(b"tenant")
    )
    assert root_digest(identity, "tenant") == hashlib.blake2b(payload, digest_size=16).digest()
    identities = [
        _IDENTITY,
        replace(_IDENTITY, adapter_id="ab"),
        replace(_IDENTITY, weights_revision="ab"),
        replace(_IDENTITY, num_loops=2),
        replace(_IDENTITY, host_codec="fp8"),
        identity,
        replace(identity, adapter_id="a", weights_revision="bcd"),
    ]
    assert len({root_digest(item, "tenant") for item in identities}) == len(identities)


def test_image_blocks_preserve_plain_prefix_and_separate_image_positions() -> None:
    root = root_digest(_IDENTITY, None)
    tokens = list(range(16))
    span = ImageSpan(image_index=1, token_offset=4, token_count=6)
    first = image_span_block_aux([span], ["ignored", "first"], 4)
    changed = image_span_block_aux([span], ["ignored", "second"], 4)
    moved = image_span_block_aux([replace(span, token_offset=5)], ["ignored", "first"], 4)
    assert set(first) == {1, 2}
    plain = chain_digests(root, tokens, 4)
    chains = [
        chain_digests(root, tokens, 4, block_aux=metadata) for metadata in (first, changed, moved)
    ]
    for chain in chains:
        assert chain[0] == plain[0]
    for index in (1, 2, 3):
        assert len({chain[index] for chain in [plain, *chains]}) == 4
    assert chains[0][1] != chain_digests(plain[0], tokens[4:8], 4, aux=first[1])[0]


def test_reject_missing_or_ambiguous_image_identity() -> None:
    with pytest.raises(ValueError, match="digest"):
        image_span_block_aux([ImageSpan(1, 0, 1)], ["only"], 4)
    with pytest.raises(ValueError, match="lookahead"):
        chain_digests(bytes(16), [1, 2, 3, 4, 5], 4, lookahead=1, block_aux={0: b"image"})


@pytest.mark.parametrize("cut", [1, 2, 3])
def test_chunked_image_digest_preserves_global_positions(cut: int) -> None:
    root = root_digest(_IDENTITY, None)
    tokens = list(range(16))
    metadata = image_span_block_aux(
        [ImageSpan(image_index=0, token_offset=6, token_count=7)], ["img"], 4
    )
    first = chain_digests(root, tokens[: cut * 4], 4, block_aux=metadata)
    last = chain_digests(first[-1], tokens[cut * 4 :], 4, block_aux=metadata, first_block=cut)
    assert first + last == chain_digests(root, tokens, 4, block_aux=metadata)
    with pytest.raises(ValueError, match="first_block"):
        chain_digests(root, tokens, 4, first_block=-1)


def test_legacy_fixed_vectors_catch_a_silent_format_change() -> None:
    # Recomputed from the layout in the module docstring; change only with a version bump.
    root = root_digest_v1(_IDENTITY, None)
    chain = chain_digests(root, [1, 2, 3, 4, 5, 6, 7, 8], 4)

    assert root.hex() == "e499ceb10cddaf9c9f88fe08f2c238e3"
    assert [d.hex() for d in chain] == [
        "257c3f2ae96f095040cb36829f09ddd8",
        "f730581d6ee5e1dfd1a551222619e215",
    ]


def test_image_geometry_matches_native_default_grid() -> None:
    root = root_digest(ChainRoot("qwen3-8b", "bf16", "raw", 4), "tenant-a")
    span = ImageSpan(0, 2, 5)
    metadata = image_span_block_aux([span], ["deadbeef"], 4)
    tokens = list(range(10, 101, 10))
    chain = chain_digests(root, tokens, 4, aux=b"global-aux", block_aux=metadata)
    assert [digest.hex() for digest in chain] == [
        "808a69ffd257079e5af1a1312b4b7e8f",
        "e15db959bd150b2402e89bc84297234b",
    ]
    assert metadata != image_span_block_aux([replace(span, grid_thw=(1, 1, 5))], ["deadbeef"], 4)
