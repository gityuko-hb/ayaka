"""The read commands and candidates of FlashCore against the same rules in Python."""

from __future__ import annotations

from typing import Any, NamedTuple

import pytest

torch: Any = pytest.importorskip("torch")

pytestmark = pytest.mark.gpu

MISSES = 512  # AYAKA_IO_MAX_MISSES_PER_CMD
SUPERPAGE = 16384
NO_OFFSET = -1  # UINT64_MAX


class Step(NamedTuple):
    selected: Any  # [batch, capacity], padded with -1
    counts: Any
    index_table: Any  # [batch, width]: -index id of a sealed block, 0 and above for the others
    hbm_table: Any  # [batch, width]: -physical block of a sealed block in VRAM
    resident: Any
    offsets: Any  # [pool]


class Result(NamedTuple):
    reads: list[tuple[int, int]]  # arena offset, ring slot
    candidates: list[
        list[tuple[int, int, int, int]]
    ]  # logical, index id, block or slot, from the ring


def _step(batch: int, width: int, selected: int, *, resident: float, seed: int) -> Step:
    """Random tables whose requests share the first half of their blocks."""
    generator = torch.Generator().manual_seed(seed)
    pool = width + batch * width // 2 + 1
    index_table = torch.empty((batch, width), dtype=torch.int32)
    shared = width // 2
    for b in range(batch):
        own = torch.arange(width - shared) + 1 + shared + b * (width - shared)
        index_table[b] = -torch.cat([torch.arange(shared) + 1, own])
    index_table[:, :2] = 5  # raw blocks at the start
    index_table[:, width - 3 :] = 0  # padding at the end
    in_vram = torch.rand((batch, width), generator=generator) < resident
    hbm_table = torch.where(in_vram, index_table, torch.zeros_like(index_table))
    still_there = torch.rand((batch, width), generator=generator) < 0.9
    offsets = (torch.randperm(pool, generator=generator).long() + 1) * SUPERPAGE
    offsets[torch.rand(pool, generator=generator) < 0.05] = NO_OFFSET
    picks = torch.full((batch, selected), -1, dtype=torch.int32)
    counts = torch.empty((batch,), dtype=torch.int32)
    for b in range(batch):
        count = selected - b
        # The same seed for all requests: they pick the same blocks of the part they share.
        pick = torch.randperm(width, generator=torch.Generator().manual_seed(seed))[:count]
        picks[b, :count] = pick.int()
        counts[b] = count
    return Step(picks, counts, index_table, hbm_table, still_there, offsets)


def _expected(step: Step, max_cands: int, slot_base: int, slot_cap: int) -> Result:
    selected, index_table, hbm_table = (
        t.tolist() for t in (step.selected, step.index_table, step.hbm_table)
    )
    resident, offsets = step.resident.tolist(), step.offsets.tolist()
    slots: dict[int, int] = {}
    candidates: list[list[tuple[int, int, int, int]]] = []
    for b, count in enumerate(step.counts.tolist()):
        found: list[tuple[int, int, int, int]] = []
        for block in selected[b][:count]:
            index_id = -index_table[b][block]
            if index_id <= 0:
                continue
            if hbm_table[b][block] < 0 and resident[b][block]:
                found.append((block, index_id, hbm_table[b][block], 0))
            elif offsets[index_id] != NO_OFFSET:
                offset = offsets[index_id]
                if offset not in slots and len(slots) < min(slot_cap, MISSES):
                    slots[offset] = slot_base + len(slots)
                if offset in slots:
                    found.append((block, index_id, slots[offset], 1))
        chosen = set(selected[b][:count])
        found += [
            (block, -index_table[b][block], hbm_table[b][block], 0)
            for block in range(len(index_table[b]))
            if index_table[b][block] < 0
            and hbm_table[b][block] < 0
            and resident[b][block]
            and block not in chosen
        ]
        candidates.append(found[:max_cands])
    return Result(list(slots.items()), candidates)


def _run(step: Step, max_cands: int, slot_base: int, slot_cap: int) -> Result:
    from ayaka.ops.backends.cuda import kernels

    batch = step.selected.shape[0]
    # The struct of ayaka_io_daemon.h: two 32-bit words, 512 offsets, 512 slots, aligned to 64.
    command = torch.zeros(8 + 12 * MISSES + 64, dtype=torch.uint8, device="cuda")
    skip = -command.data_ptr() % 64
    blocks, index_ids, places = (
        torch.full((batch, max_cands), -9, dtype=torch.int32, device="cuda") for _ in range(3)
    )
    from_ring = torch.zeros((batch, max_cands), dtype=torch.uint8, device="cuda")
    counts = torch.empty((batch,), dtype=torch.int32, device="cuda")
    issued = torch.empty((1,), dtype=torch.int32, device="cuda")
    kernels.flashcore_emit_read_cmd(
        step.selected.cuda(),
        step.counts.cuda(),
        step.index_table.cuda(),
        step.hbm_table.cuda(),
        step.offsets.cuda(),
        command.data_ptr() + skip,
        blocks,
        index_ids,
        places,
        from_ring,
        counts,
        is_resident=step.resident.to(torch.uint8).cuda(),
        d_issued_misses_out=issued,
        bank_slot_base=slot_base,
        bank_slot_cap=slot_cap,
        superpage_bytes=SUPERPAGE,
    )
    raw = command[skip:].cpu()
    misses, superpage = raw[:8].view(torch.int32).tolist()
    assert superpage == SUPERPAGE
    assert misses == int(issued)
    offsets = raw[8 : 8 + 8 * misses].view(torch.int64).tolist()
    ring = raw[8 + 8 * MISSES : 8 + 8 * MISSES + 4 * misses].view(torch.int32).tolist()
    columns = [t.tolist() for t in (blocks, index_ids, places, from_ring)]
    return Result(
        list(zip(offsets, ring, strict=True)),
        [
            list(zip(*(column[b][:count] for column in columns), strict=True))
            for b, count in enumerate(counts.tolist())
        ],
    )


@pytest.mark.parametrize("width", [40, 1000, 8192, 65536])
@pytest.mark.parametrize("resident", [0.0, 0.02, 0.7])
def test_candidates_follow_the_rules_at_any_length(width: int, resident: float) -> None:
    step = _step(3, width, min(300, width), resident=resident, seed=width)
    assert _run(step, 512, 1000, 400) == _expected(step, 512, 1000, 400)


def test_a_4m_token_context() -> None:
    step = _step(1, 262144, 256, resident=0.001, seed=3)
    assert _run(step, 512, 0, 512) == _expected(step, 512, 0, 512)


@pytest.mark.parametrize(("max_cands", "slot_cap"), [(64, 512), (512, 20), (16, 4)])
def test_full_rings_and_full_candidate_lists(max_cands: int, slot_cap: int) -> None:
    step = _step(4, 20000, 200, resident=0.3, seed=11)
    expected = _expected(step, max_cands, 7, slot_cap)
    assert len(expected.reads) == slot_cap or max_cands == 64
    assert _run(step, max_cands, 7, slot_cap) == expected


def test_a_block_selected_twice_counts_once() -> None:
    step = _step(1, 30000, 64, resident=0.5, seed=5)
    step.selected[0, 32:] = step.selected[0, :32]
    step.selected[0, :8] = torch.arange(20000, 20008)  # past the first 8192 blocks
    step.selected[0, 40:48] = torch.arange(20000, 20008)
    result = _run(step, 64, 0, 64)
    blocks = [block for block, *_ in result.candidates[0]]
    assert len(blocks) == len(set(blocks))


def test_a_selection_that_failed_keeps_the_resident_blocks() -> None:
    step = _step(2, 5000, 32, resident=0.01, seed=8)
    step.counts[0] = -1
    expected = _expected(step._replace(counts=torch.tensor([0, 31])), 256, 0, 256)
    assert _run(step, 256, 0, 256) == expected


def test_more_selected_blocks_than_the_kernel_tracks_are_refused() -> None:
    from ayaka.core.errors import BackendError

    step = _step(1, 2000, 1025, resident=0.5, seed=1)
    with pytest.raises(BackendError, match="-2"):
        _run(step, 64, 0, 64)
