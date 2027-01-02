"""Unit tests for FreeSpanSet (First-Fit + 4-way coalescing) and ZeroBouncePinnedRing."""

from __future__ import annotations

import itertools
import random

import pytest

from ayaka.memory.pinned_ring import FreeSpanSet, PinnedAllocation, ZeroBouncePinnedRing

_PAGE = 4096


@pytest.mark.unit
class TestFreeSpanSet:
    def test_first_fit_packs_near_offset_zero_and_coalesces_all_four_cases(self) -> None:
        fs = FreeSpanSet(16 * _PAGE, alignment=_PAGE)
        a = fs.allocate(2 * _PAGE)
        b = fs.allocate(2 * _PAGE)
        c = fs.allocate(2 * _PAGE)
        d = fs.allocate(2 * _PAGE)
        assert (a, b, c, d) == (0, 2 * _PAGE, 4 * _PAGE, 6 * _PAGE)
        assert fs.high_water_offset == 8 * _PAGE

        # Case 1: isolated free (neither left nor right adjacent).
        fs.free(2 * _PAGE, 2 * _PAGE)  # free b
        assert fs.spans() == ((2 * _PAGE, 2 * _PAGE), (8 * _PAGE, 8 * _PAGE))

        # Case 2: merge right (free a immediately left of b).
        fs.free(0, 2 * _PAGE)
        assert fs.spans() == ((0, 4 * _PAGE), (8 * _PAGE, 8 * _PAGE))

        # First-Fit prefers the hole near offset 0 before touching the tail.
        reused = fs.allocate(1 * _PAGE)
        assert reused == 0
        assert fs.spans() == ((_PAGE, 3 * _PAGE), (8 * _PAGE, 8 * _PAGE))

        # Case 3: merge left (free c immediately right of [_PAGE, 4*_PAGE)).
        fs.free(4 * _PAGE, 2 * _PAGE)
        assert fs.spans() == ((_PAGE, 5 * _PAGE), (8 * _PAGE, 8 * _PAGE))

        # Case 4: merge both left and right (free d bridges both neighboring spans).
        fs.free(6 * _PAGE, 2 * _PAGE)
        assert fs.spans() == ((_PAGE, 15 * _PAGE),)
        assert fs.high_water_offset == _PAGE

        fs.free(0, _PAGE)
        assert fs.spans() == ((0, 16 * _PAGE),)
        assert fs.high_water_offset == 0
        assert fs.free_bytes == 16 * _PAGE

    def test_overlap_and_bounds_checks_raise(self) -> None:
        fs = FreeSpanSet(4 * _PAGE, alignment=_PAGE)
        off = fs.allocate(2 * _PAGE)
        assert off == 0
        fs.free(0, _PAGE)
        with pytest.raises(ValueError, match="overlaps"):
            fs.free(0, _PAGE)
        with pytest.raises(ValueError, match="overlaps"):
            fs.free(_PAGE, 2 * _PAGE)
        with pytest.raises(ValueError, match="exceeds capacity"):
            fs.free(3 * _PAGE, 2 * _PAGE)

    def test_randomized_alloc_free_preserves_conservation_and_coalescing(self) -> None:
        rng = random.Random(42)  # noqa: S311 - deterministic allocator test
        cap = 64 * _PAGE
        fs = FreeSpanSet(cap, alignment=_PAGE)
        live: list[tuple[int, int]] = []
        for _ in range(400):
            if not live or (rng.random() < 0.55 and fs.free_bytes >= _PAGE):
                pages = rng.randint(1, 6)
                off = fs.allocate(pages * _PAGE)
                if off is not None:
                    live.append((off, pages * _PAGE))
            else:
                idx = rng.randrange(len(live))
                off, length = live.pop(idx)
                fs.free(off, length)
            spans = fs.spans()
            assert fs.free_bytes + fs.allocated_bytes == cap
            assert sum(length for _, length in spans) == fs.free_bytes
            for (s1, l1), (s2, _) in itertools.pairwise(spans):
                assert s1 + l1 < s2  # strictly sorted and maximally coalesced
        for off, length in live:
            fs.free(off, length)
        assert fs.spans() == ((0, cap),)
        assert fs.high_water_offset == 0

    def test_a_span_stays_inside_one_segment(self) -> None:
        fs = FreeSpanSet(8 * _PAGE, alignment=_PAGE)
        segment = 4 * _PAGE
        assert fs.allocate(3 * _PAGE, segment=segment) == 0
        # One page is free before the boundary; two pages would reach across it.
        assert fs.allocate(2 * _PAGE, segment=segment) == 4 * _PAGE
        assert fs.spans() == ((3 * _PAGE, _PAGE), (6 * _PAGE, 2 * _PAGE))
        assert fs.allocate(_PAGE, segment=segment) == 3 * _PAGE
        assert fs.allocate(5 * _PAGE, segment=segment) is None

        rng = random.Random(7)  # noqa: S311  # a workload, not security
        fs = FreeSpanSet(64 * _PAGE, alignment=_PAGE)
        live: dict[int, int] = {}
        for _ in range(3000):
            if live and rng.random() < 0.5:
                offset = rng.choice(list(live))
                fs.free(offset, live.pop(offset))
                continue
            size = rng.randint(1, 4) * _PAGE
            at = fs.allocate(size, segment=segment)
            if at is None:
                continue
            assert at // segment == (at + size - 1) // segment
            assert all(at + size <= o or o + n <= at for o, n in live.items())
            live[at] = size
            assert fs.allocated_bytes == sum(live.values())


@pytest.mark.unit
class TestZeroBouncePinnedRing:
    def test_allocate_span_anti_aba_and_first_fit_reuse(self) -> None:
        pytest.importorskip("torch")
        with ZeroBouncePinnedRing(8 * _PAGE, register_cuda=False) as ring:
            a1 = ring.allocate_span(2 * _PAGE)
            a2 = ring.allocate_span(2 * _PAGE)
            assert isinstance(a1, PinnedAllocation)
            assert isinstance(a2, PinnedAllocation)
            assert a1.offset == 0
            assert a2.offset == 2 * _PAGE
            assert a1.allocation_id == 1
            assert a2.allocation_id == 2
            assert a1.host_ptr == ring.host_ptr
            assert a2.host_ptr == ring.host_ptr + 2 * _PAGE

            # Write distinct payloads to prove views do not overlap.
            a1.view.fill_(11)
            a2.view.fill_(22)
            assert int(a1.view[0].item()) == 11
            assert int(a2.view[0].item()) == 22

            # Release a1, allocate a3 -> reuses offset 0 with a fresh monotonic id (anti-ABA).
            assert ring.release_span(a1.allocation_id) is True
            assert ring.is_live(a1.allocation_id) is False
            a3 = ring.allocate_span(2 * _PAGE)
            assert a3 is not None
            assert a3.offset == 0
            assert a3.allocation_id == 3

            # Stale release of old allocation_id=1 must NOT free a3!
            assert ring.release_span(a1.allocation_id) is False
            assert ring.is_live(a3.allocation_id) is True
            assert ring.allocated_bytes == 4 * _PAGE

            # Exhaust slab, verify None returned cleanly without throwing.
            a4 = ring.allocate_span(4 * _PAGE)
            assert a4 is not None
            assert ring.allocate_span(_PAGE) is None

            assert ring.release_span(a2.allocation_id) is True
            assert ring.release_span(a3.allocation_id) is True
            assert ring.release_span(a4.allocation_id) is True
            assert ring.free_bytes == 8 * _PAGE

    def test_progressive_pinning_syncs_before_pin_and_unpins_on_close(self) -> None:
        pytest.importorskip("torch")
        events: list[tuple[str, int, int]] = []
        pinned_ptrs: list[int] = []
        unpinned_ptrs: list[int] = []

        def on_sync() -> None:
            events.append(("sync", 0, 0))

        def on_pin(ptr: int, size: int) -> bool:
            events.append(("pin", ptr, size))
            pinned_ptrs.append(ptr)
            return True

        def on_unpin(ptr: int) -> None:
            unpinned_ptrs.append(ptr)

        seg = 2 * _PAGE
        ring = ZeroBouncePinnedRing(
            8 * _PAGE,
            register_cuda=True,
            progressive_pin=True,
            pin_segment_bytes=seg,
            wait_stream_idle=on_sync,
            pin_segment_fn=on_pin,
            unpin_segment_fn=on_unpin,
        )
        assert ring.pinned_bytes == 0
        assert ring.pin_sync_count == 0

        # First 4 KiB allocation pins only the first 8 KiB segment after syncing streams.
        a1 = ring.allocate_span(_PAGE)
        assert a1 is not None
        assert a1.pinned is True
        assert ring.pinned_bytes == seg
        assert ring.pin_sync_count == 1
        assert events[0][0] == "sync"
        assert events[1] == ("pin", ring.host_ptr, seg)

        # Second 4 KiB fits inside already-pinned segment 0 -> no extra sync or pin call.
        a2 = ring.allocate_span(_PAGE)
        assert a2 is not None
        assert a2.pinned is True
        assert ring.pin_sync_count == 1
        assert len(pinned_ptrs) == 1

        # Allocating into segment 1 triggers a second sync + pin of segment 1.
        a3 = ring.allocate_span(_PAGE)
        assert a3 is not None
        assert a3.offset == 2 * _PAGE
        assert a3.pinned is True
        assert ring.pinned_bytes == 2 * seg
        assert ring.pin_sync_count == 2
        assert len(pinned_ptrs) == 2

        # Something may still copy from a span that was not released: its pages stay locked.
        with pytest.raises(RuntimeError, match="in use"):
            ring.close()
        assert unpinned_ptrs == []
        assert ring.is_live(a1.allocation_id)
        for allocation_id in range(1, a3.allocation_id + 1):
            ring.release_span(allocation_id)
        ring.close()
        assert unpinned_ptrs == list(reversed(pinned_ptrs))
        assert ring.pinned_bytes == 0
        with pytest.raises(RuntimeError, match="closed"):
            ring.allocate_span(_PAGE)

    def test_progressive_pin_wddm_cap_and_failure_fallback_or_raise(self) -> None:
        pytest.importorskip("torch")
        seg = 2 * _PAGE

        # 1. WDDM / max_pinned_bytes cap with allow_pageable_fallback=True degrades safely.
        with ZeroBouncePinnedRing(
            8 * _PAGE,
            register_cuda=True,
            progressive_pin=True,
            pin_segment_bytes=seg,
            max_pinned_bytes=seg,
            allow_pageable_fallback=True,
            wait_stream_idle=lambda: None,
            pin_segment_fn=lambda _ptr, _n: True,
            unpin_segment_fn=lambda _ptr: None,
        ) as ring:
            first = ring.allocate_span(seg)
            assert first is not None
            assert first.pinned is True
            assert ring.pageable_fallback is False

            second = ring.allocate_span(seg)
            assert second is not None
            assert second.pinned is False
            assert ring.pageable_fallback is True
            assert ring.pinned_bytes == seg
            for span in (first, second):
                assert ring.release_span(span.allocation_id)

        # 2. Pin failure with allow_pageable_fallback=False raises MemoryError and rolls back span.
        with ZeroBouncePinnedRing(
            4 * _PAGE,
            register_cuda=True,
            progressive_pin=True,
            pin_segment_bytes=seg,
            allow_pageable_fallback=False,
            wait_stream_idle=lambda: None,
            pin_segment_fn=lambda _ptr, _n: False,
            unpin_segment_fn=lambda _ptr: None,
        ) as strict_ring:
            with pytest.raises(MemoryError, match="failed to pin"):
                strict_ring.allocate_span(_PAGE)
            assert strict_ring.free_bytes == 4 * _PAGE
            assert strict_ring.live_allocations == 0

    def test_legacy_allocate_slice_stays_backward_compatible(self) -> None:
        pytest.importorskip("torch")
        with ZeroBouncePinnedRing(4 * _PAGE, register_cuda=False) as ring:
            v1, o1 = ring.allocate_slice(_PAGE)
            v2, o2 = ring.allocate_slice(2 * _PAGE)
            v3, o3 = ring.allocate_slice(2 * _PAGE)  # wraps around to 0
            assert (len(v1), o1) == (_PAGE, 0)
            assert (len(v2), o2) == (2 * _PAGE, _PAGE)
            assert (len(v3), o3) == (2 * _PAGE, 0)

    def test_slices_and_spans_do_not_share_a_ring(self) -> None:
        """Both would start at offset 0, and neither knows of the other's memory."""
        pytest.importorskip("torch")
        with ZeroBouncePinnedRing(4 * _PAGE, register_cuda=False) as ring:
            ring.allocate_slice(_PAGE)
            with pytest.raises(RuntimeError, match="overlap"):
                ring.allocate_span(_PAGE)
        with ZeroBouncePinnedRing(4 * _PAGE, register_cuda=False) as ring:
            span = ring.allocate_span(_PAGE)
            assert span is not None
            with pytest.raises(RuntimeError, match="overlap"):
                ring.allocate_slice(_PAGE)
            ring.release_span(span.allocation_id)

    def test_what_progressive_pinning_cannot_lock_as_one_piece_is_refused(self) -> None:
        pytest.importorskip("torch")
        with ZeroBouncePinnedRing(
            8 * _PAGE,
            progressive_pin=True,
            pin_segment_bytes=2 * _PAGE,
            max_pinned_bytes=3 * _PAGE,
            wait_stream_idle=lambda: None,
            pin_segment_fn=lambda _ptr, _n: True,
            unpin_segment_fn=lambda _ptr: None,
        ) as ring:
            with pytest.raises(ValueError, match="exceeds"):
                ring.allocate_span(3 * _PAGE)
            with pytest.raises(RuntimeError, match="not slices"):
                ring.allocate_slice(_PAGE)
            spans = [ring.allocate_span(2 * _PAGE) for _ in range(2)]
            # The limit of 3 pages cuts through the second segment, so none of it is locked.
            assert [span is not None and span.pinned for span in spans] == [True, False]
            assert ring.pinned_bytes == 2 * _PAGE
            for span in spans:
                assert span is not None
                ring.release_span(span.allocation_id)

    def test_an_abandoned_ring_keeps_its_memory(self) -> None:
        """An error while copies run must not unlock the pages they use."""
        pytest.importorskip("torch")
        unpinned: list[int] = []
        ring = ZeroBouncePinnedRing(
            2 * _PAGE,
            progressive_pin=True,
            pin_segment_bytes=_PAGE,
            wait_stream_idle=lambda: None,
            pin_segment_fn=lambda _ptr, _n: True,
            unpin_segment_fn=unpinned.append,
        )

        def use_and_fail() -> None:
            with ring:
                span = ring.allocate_span(_PAGE)
                assert span is not None
                span.view.fill_(7)
                spans.append(span)
                raise KeyError("the copy was never waited for")

        spans: list[PinnedAllocation] = []
        with pytest.raises(KeyError):
            use_and_fail()
        assert unpinned == []
        assert int(spans[0].view.sum()) == 7 * _PAGE
        with pytest.raises(RuntimeError, match="closed"):
            ring.allocate_span(_PAGE)


@pytest.mark.gpu
def test_spans_of_a_progressively_pinned_ring_reach_the_device() -> None:
    """CUDA refuses a copy from two separately locked segments; no span may need one."""
    torch = pytest.importorskip("torch")
    segment = 1 << 20
    with ZeroBouncePinnedRing(
        4 * segment, progressive_pin=True, pin_segment_bytes=segment, max_pinned_bytes=3 * segment
    ) as ring:
        spans: list[PinnedAllocation] = []
        while (span := ring.allocate_span(384 * 1024)) is not None:
            spans.append(span)
        assert len(spans) == 8  # two in each segment, none across a boundary
        assert [span.pinned for span in spans] == [True] * 6 + [False] * 2
        copies = []
        for index, span in enumerate(spans):
            span.view.copy_(
                torch.arange(span.nbytes, dtype=torch.int64).add_(index).to(torch.uint8)
            )
            copies.append(span.view.to("cuda", non_blocking=True))
        torch.cuda.synchronize()
        for span, copy in zip(spans, copies, strict=True):
            assert torch.equal(copy.cpu(), span.view)
            assert ring.release_span(span.allocation_id)
