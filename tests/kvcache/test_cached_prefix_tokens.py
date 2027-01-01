"""``cached_prefix_tokens``: what a prompt would not have to compute, over every cache tier."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from fake_runner import BLOCK_SIZE, make_kv, rid

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ayaka.kvcache.manager import KVCacheManager

pytestmark = pytest.mark.unit


def _cached(tokens: Sequence[int], *, salt: str | None = None) -> KVCacheManager:
    kv = make_kv(num_blocks=129, max_blocks=64, prefix=True)
    match = kv.match_prefix(tokens, salt)
    assert kv.allocate(rid("seed"), len(tokens), match)
    kv.commit(rid("seed"), len(tokens))
    kv.cache_blocks(rid("seed"), tokens[: len(tokens) // BLOCK_SIZE * BLOCK_SIZE])
    kv.free(rid("seed"))
    return kv


@pytest.mark.parametrize("length", [1, BLOCK_SIZE, BLOCK_SIZE + 1, 40 * BLOCK_SIZE, 163])
def test_it_agrees_with_the_match_a_request_gets(length: int) -> None:
    tokens = list(range(40 * BLOCK_SIZE + 3))
    kv = _cached(tokens)

    match = kv.match_prefix(tokens[:length], None)

    assert match is not None
    assert kv.cached_prefix_tokens(tokens[:length]) == match.num_tokens


def test_it_ends_at_the_first_block_that_differs() -> None:
    tokens = list(range(40 * BLOCK_SIZE))
    kv = _cached(tokens)
    changed = [*tokens[: 21 * BLOCK_SIZE], 999, *tokens[21 * BLOCK_SIZE + 1 :]]

    assert kv.cached_prefix_tokens(changed) == 21 * BLOCK_SIZE
    assert kv.cached_prefix_tokens(tokens, "another tenant") == 0


def test_a_cold_prompt_hashes_only_the_first_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    kv = _cached(list(range(8)))
    prefix: Any = kv._prefix  # pyright: ignore[reportPrivateUsage]
    hashed: list[int] = []
    digests = prefix.digests

    def counting(parent: bytes, tokens: Sequence[int]) -> list[bytes]:
        hashed.append(len(tokens) // BLOCK_SIZE)
        return digests(parent, tokens)

    monkeypatch.setattr(prefix, "digests", counting)

    assert kv.cached_prefix_tokens([7] * 10_000) == 0
    assert hashed == [8]


def test_without_a_prefix_cache_nothing_is_cached() -> None:
    assert make_kv().cached_prefix_tokens(list(range(64))) == 0
