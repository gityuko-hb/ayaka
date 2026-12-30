"""Chunk, row and capacity planning helpers for :mod:`ayaka.scheduler.scheduler`."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ayaka.core.errors import InvalidRequestError
from ayaka.core.types import ForwardMode
from ayaka.scheduler.request import RequestStatus
from ayaka.scheduler.step import StepInput
from ayaka.utils.validation import require_int

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from ayaka.core.multimodal import ImageSpan
    from ayaka.core.request import TokenizedRequest
    from ayaka.core.types import RequestId, TokenId
    from ayaka.kvcache.inflight import InFlightPrefixTracker
    from ayaka.kvcache.manager import KVCacheManager
    from ayaka.kvcache.prefix.base import PrefixMatch
    from ayaka.scheduler.queue import RequestQueue
    from ayaka.scheduler.request import Request
    from ayaka.scheduler.roster import Roster

__all__ = [
    "build_step_input",
    "check_context",
    "check_kv_capacity",
    "grant_chunk",
    "grant_rows",
    "next_chunk",
    "prompt_targets",
    "select_next_waiting",
    "waits_for_inflight_prefix",
    "waits_for_sibling",
]


def check_context(request: TokenizedRequest, limit: int | None) -> None:
    """Admission check: the prompt and ``max_tokens`` fit the model context."""
    if limit is None:
        return
    total = request.max_total_length
    if total is not None and total > limit:
        raise InvalidRequestError(
            f"prompt ({request.prompt_length}) plus max_tokens "
            f"({request.sampling.max_tokens}) must be <= the model context of {limit} tokens"
        )
    if request.prompt_length >= limit:
        raise InvalidRequestError(
            f"prompt ({request.prompt_length}) must be shorter than the model context "
            f"of {limit} tokens"
        )


def check_kv_capacity(
    request: TokenizedRequest, kv: KVCacheManager, *, reserve_output: bool = False
) -> None:
    """Admission check: the prompt (and output when ``reserve_output=True``) fits KV capacity.

    Read from fixed sizes only: :meth:`KVCacheManager.stats` walks the free queue to count cached
    blocks, which costs milliseconds on a large pool, on the engine thread, for every request.
    """
    capacity = kv.max_context_tokens
    if request.prompt_length > capacity:
        pool_tokens = min(kv.stats().usable_blocks) * kv.block_size
        raise InvalidRequestError(
            f"prompt ({request.prompt_length} tokens) exceeds the {capacity} tokens of KV "
            f"cache this engine can give one request (block table row: "
            f"{kv.max_tokens_per_request}, pool: {pool_tokens}); shorten the prompt or "
            "give the cache more memory"
        )
    total = request.max_total_length
    if reserve_output and total is not None and total > capacity:
        pool_tokens = min(kv.stats().usable_blocks) * kv.block_size
        raise InvalidRequestError(
            f"prompt ({request.prompt_length} tokens) plus max_tokens "
            f"({request.sampling.max_tokens}) = {total} tokens exceeds the {capacity} tokens "
            f"of KV cache this engine can give one request (block table row: "
            f"{kv.max_tokens_per_request}, pool: {pool_tokens}); shorten the prompt, reduce "
            "max_tokens, or give the cache more memory"
        )


def next_chunk(
    prompt_length: int,
    computed: int,
    budget: int,
    block_size: int,
    image_spans: tuple[ImageSpan, ...] = (),
) -> int:
    """The next chunk of a prompt from ``computed``: ends on a block boundary unless the last."""
    remaining = prompt_length - computed
    if remaining <= budget:
        return remaining
    size = budget - ((computed + budget) % block_size)
    size = size if size > 0 else budget
    end = computed + size
    for span in image_spans:
        span_end = span.token_offset + span.token_count
        if span.token_offset < end < span_end and span.token_offset > computed:
            return span.token_offset - computed
    return size


def build_step_input(
    step_id: int,
    mode: ForwardMode,
    entries: Sequence[tuple[Request, int, tuple[TokenId, ...], bool]],
    kv: KVCacheManager,
    *,
    prefill_count: int | None = None,
    prev_token_sources: tuple[tuple[int, int] | None, ...] = (),
) -> StepInput:
    """Freeze scheduled entries into a :class:`StepInput` with state and vision metadata."""
    resolved_prefill = (
        prefill_count
        if prefill_count is not None
        else (len(entries) if mode is ForwardMode.PREFILL else 0)
    )
    has_state = kv.state_slots is not None
    state_slots: tuple[int, ...] = ()
    restore_digests: tuple[bytes | None, ...] = ()
    ckpt_targets: tuple[tuple[tuple[int, bytes], ...], ...] = ()
    if has_state:
        state_slots = tuple(kv.state_slot(r.request_id) for r, _, _, _ in entries)
        if mode in (ForwardMode.PREFILL, ForwardMode.MIXED):
            restore_list: list[bytes | None] = []
            target_list: list[tuple[tuple[int, bytes], ...]] = []
            for index, (req, rows, _, _) in enumerate(entries):
                if index < resolved_prefill:
                    restore_list.append(req.pending_state_restore)
                    req.pending_state_restore = None
                    prompt = req.prefill_tokens()
                    target_list.append(
                        kv.preview_state_checkpoints(
                            req.request_id,
                            prompt[: req.computed + rows],
                            req.computed,
                            rows,
                            prompt_len=len(prompt),
                        )
                    )
                else:
                    restore_list.append(None)
                    target_list.append(())
            restore_digests = tuple(restore_list)
            ckpt_targets = tuple(target_list)
    has_vision = any(r.images for r, _, _, _ in entries)
    targets: tuple[tuple[TokenId, ...], ...] = ()
    if mode in (ForwardMode.PREFILL, ForwardMode.MIXED) and any(
        r.params.prompt_logprobs is not None for r, _, _, _ in entries[:resolved_prefill]
    ):
        raw_targets = tuple(
            prompt_targets(r, rows) if index < resolved_prefill else ()
            for index, (r, rows, _, _) in enumerate(entries)
        )
        if any(raw_targets):
            targets = raw_targets
    return StepInput(
        step_id=step_id,
        mode=mode,
        request_ids=tuple(r.request_id for r, _, _, _ in entries),
        batch_rows=tuple(r.row for r, _, _, _ in entries),
        rows_per_request=tuple(rows for _, rows, _, _ in entries),
        start_positions=tuple(r.computed + r.inflight_rows for r, _, _, _ in entries),
        tokens=tuple(known for _, _, known, _ in entries),
        need_logits=tuple(logits for _, _, _, logits in entries),
        sampling_params=tuple(r.params for r, _, _, _ in entries),
        table_updates=tuple(kv.table.take_dirty()),
        sequence_indices=tuple(r.sequence_index for r, _, _, _ in entries),
        output_lengths=tuple(len(r.output) + r.inflight_rows for r, _, _, _ in entries),
        state_slots=state_slots,
        state_restore_digests=restore_digests,
        state_checkpoint_targets=ckpt_targets,
        images=tuple(r.images for r, _, _, _ in entries) if has_vision else (),
        image_spans=tuple(r.image_spans for r, _, _, _ in entries) if has_vision else (),
        prompt_lengths=tuple(r.prompt_length for r, _, _, _ in entries) if has_vision else (),
        prompt_targets=targets,
        prefill_count=resolved_prefill,
        prev_token_sources=prev_token_sources,
    )


def prompt_targets(request: Request, rows: int) -> tuple[TokenId, ...]:
    """The prompt tokens that follow the rows of a prefill chunk, for ``prompt_logprobs``.

    Row ``j`` of the chunk sits at position ``computed + j`` and predicts the token after it; only
    tokens still inside the prompt count, so a resumed request recomputing its output gets none
    for those rows. Once prompt logprobs have already been recorded (or emitted and cleared), a
    preemption resume skips recomputing them.
    """
    if request.params.prompt_logprobs is None or request.prompt_logprobs is None:
        return ()
    start = request.computed + 1
    stop = min(request.computed + rows + 1, len(request.prompt))
    if start >= stop or stop <= len(request.prompt_logprobs) + 1:
        return ()
    return tuple(request.prompt[start:stop])


def grant_chunk(
    kv: KVCacheManager, request: Request, size: int, prefix: PrefixMatch | None = None
) -> int:
    """Allocate room for a chunk, or for as much of it as the free blocks allow.

    Args:
        kv: The cache manager.
        request: The request.
        size: Tokens of the chunk.
        prefix: For a request leaving the queue, the prefix match to attach first.

    Returns:
        The tokens the request now has room for, 0 if none.
    """
    request_id = request.request_id
    if prefix is not None and prefix.num_tokens:
        size = kv.prefix_chunk_size(prefix, size)
    if kv.allocate(request_id, size, prefix):
        return size
    shrunk = min(size, kv.available_chunk_tokens(request_id, request.computed, prefix))
    if 1 <= shrunk < size and kv.allocate(request_id, shrunk, prefix):
        return shrunk
    return 0


def grant_rows(
    kv: KVCacheManager,
    request: Request,
    drafts: int,
    left: int,
    *,
    inflight_rows: int = 0,
) -> int:
    """Rows to reserve for a decode step: ``1 + k`` if they fit, else 1, else 0.

    When ``inflight_rows > 0`` (overlap scheduling), allocates room for ``inflight_rows + 1``
    tokens beyond ``kv.num_committed`` and caps to 1 decode row (no speculative draft rows).
    """
    k = require_int(drafts, "lookahead", minimum=0)
    effective_pos = request.computed + inflight_rows
    room = kv.max_tokens_per_request - effective_pos
    if room < 1:
        return 0
    if inflight_rows > 0:
        return 1 if kv.allocate(request.request_id, inflight_rows + 1) else 0
    k = min(k, room - 1, left - 1)
    if kv.allocate(request.request_id, 1 + k):
        return 1 + k
    if k > 0 and kv.allocate(request.request_id, 1):
        return 1
    return 0


def waits_for_inflight_prefix(
    head: Request,
    match: PrefixMatch | None,
    now: float,
    *,
    inflight_prefixes: InFlightPrefixTracker,
    requests: Mapping[RequestId, Request],
    timeout: float | None,
) -> bool:
    """Return True if ``head`` should wait in queue for an in-flight prefix leader."""
    if head.blocked_on is not None or match is None:
        return False
    uncached = match.digests[match.num_blocks :]
    leader_id = inflight_prefixes.leader_for(uncached)
    if leader_id is None or leader_id == head.request_id:
        return False
    leader = requests.get(leader_id)
    if leader is None or leader.status is not RequestStatus.RUNNING or not leader.is_prefilling:
        inflight_prefixes.complete(leader_id)
        return False
    return timeout is None or now - head.arrival <= timeout


def waits_for_sibling(roster: Roster, request: Request) -> bool:
    """Whether a sibling this request waits for is still queued, preempted, or prefilling."""
    if request.blocked_on is None:
        return False
    sibling = roster.live.get(request.blocked_on)
    return sibling is not None and (
        sibling.status in (RequestStatus.WAITING, RequestStatus.PREEMPTED) or sibling.is_prefilling
    )


def select_next_waiting(
    *,
    queue: RequestQueue,
    roster: Roster,
    kv: KVCacheManager,
    cache_aware: bool,
    allow_images: bool = True,
    window: int = 16,
    max_passes: int = 8,
) -> tuple[Request | None, list[Request]]:
    """Select the next waiting request to admit and any earlier eligible ones it bypasses.

    When ``cache_aware`` is false, returns the FIFO head (unless ``allow_images=False`` filters
    it out). When ``cache_aware`` is true, scans up to ``window`` queued requests and picks the
    eligible one with the largest prefix-cache hit (ties broken by arrival order), unless the
    oldest eligible request has already been passed over at least ``max_passes`` times.
    """
    if not cache_aware:
        head = queue.peek()
        if head is not None and not allow_images and head.images:
            return None, []
        return head, []
    candidates = queue.first(window)
    if not candidates:
        return None, []
    eligible = [
        request
        for request in candidates
        if not waits_for_sibling(roster, request) and (allow_images or not request.images)
    ]
    if not eligible:
        return None, []
    oldest = eligible[0]
    if oldest.passed_over >= max_passes or len(eligible) == 1:
        return oldest, []
    best, best_cached = oldest, -1
    for request in eligible:
        if request.prefix_cache:
            match = kv.match_prefix(request.prompt, request.cache_salt)
            cached = match.num_tokens if match is not None else 0
        else:
            cached = 0
        if cached > best_cached:
            best, best_cached = request, cached
    return best, [
        r for r in candidates[: candidates.index(best)] if not waits_for_sibling(roster, r)
    ]
