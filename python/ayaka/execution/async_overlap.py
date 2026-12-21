"""Double-buffered packed metadata staging and 1-step async overlap scheduling.

Consolidates per-step scalar metadata tensors (tokens, kv_lengths, state_slots,
seeds, positions, sequences, temperature, top_k, top_p, min_p) into a single
contiguous pinned-host + device byte slab so each step issues ONE non-blocking
H2D DMA transfer instead of 10 separate copies. Two alternating slots allow the
CPU to prepare step ``t + 1`` while the GPU replays step ``t``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast

import torch

from ayaka.utils.validation import require_int

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

    from ayaka.core.outputs import TokenLogprob
    from ayaka.core.types import TokenId
    from ayaka.execution.staged import ModelInputs
    from ayaka.scheduler.step import StepInput, StepOutput
    from ayaka.speculative.proposer import Proposal

__all__ = [
    "DoubleBufferedStaging",
    "PackedMetadataSlab",
    "PendingSampledTokens",
    "PendingStep",
    "RingStaging",
    "chain_sampled_tokens",
]

_ALIGN_BYTES = 16


def _align_up(offset: int, align: int = _ALIGN_BYTES) -> int:
    return (offset + align - 1) & ~(align - 1)


@dataclass(frozen=True, slots=True)
class _FieldSpec:
    name: str
    count: int
    dtype: torch.dtype
    offset: int
    nbytes: int


class PackedMetadataSlab:
    """One contiguous host/device byte slab exposing aligned typed views for all step metadata."""

    def __init__(self, *, max_rows: int, max_requests: int, device: torch.device | str) -> None:
        self._max_rows = require_int(max_rows, "max_rows", minimum=1)
        self._max_requests = require_int(max_requests, "max_requests", minimum=1)
        self._device = torch.device(device)
        on_host = self._device.type == "cpu"

        layout: list[tuple[str, int, torch.dtype]] = [
            ("tokens", self._max_rows, torch.int64),
            ("kv_lengths", self._max_requests, torch.int32),
            ("rows_per_request", self._max_requests, torch.int32),
            ("state_slots", self._max_requests, torch.int32),
            ("seeds", self._max_rows, torch.int64),
            ("positions", self._max_rows, torch.int64),
            ("sequences", self._max_rows, torch.int32),
            ("temperature", self._max_rows, torch.float32),
            ("top_k", self._max_rows, torch.int32),
            ("top_p", self._max_rows, torch.float32),
            ("min_p", self._max_rows, torch.float32),
        ]

        specs: dict[str, _FieldSpec] = {}
        cursor = 0
        for name, count, dtype in layout:
            elem_bytes = torch.empty((), dtype=dtype).element_size()
            cursor = _align_up(cursor)
            nbytes = count * elem_bytes
            specs[name] = _FieldSpec(name, count, dtype, cursor, nbytes)
            cursor += nbytes
        self._total_bytes = _align_up(cursor)
        self._specs = specs

        self._host_bytes = torch.zeros(self._total_bytes, dtype=torch.uint8, pin_memory=not on_host)
        self._device_bytes = (
            self._host_bytes
            if on_host
            else torch.zeros(self._total_bytes, dtype=torch.uint8, device=self._device)
        )

        self._host_views: dict[str, torch.Tensor] = {}
        self._numpy_views: dict[str, NDArray[Any]] = {}
        self._device_views: dict[str, torch.Tensor] = {}
        for name, spec in specs.items():
            h_slice = self._host_bytes[spec.offset : spec.offset + spec.nbytes].view(spec.dtype)
            d_slice = self._device_bytes[spec.offset : spec.offset + spec.nbytes].view(spec.dtype)
            self._host_views[name] = h_slice
            self._numpy_views[name] = h_slice.numpy()
            self._device_views[name] = d_slice

    @property
    def total_bytes(self) -> int:
        return self._total_bytes

    @property
    def device(self) -> torch.device:
        return self._device

    def host_array(self, name: str) -> NDArray[Any]:
        """Writable NumPy view into pinned host slab for ``name``."""
        return self._numpy_views[name]

    def device_tensor(self, name: str) -> torch.Tensor:
        """Stable-address device tensor view for ``name`` (CUDA-Graph safe)."""
        return self._device_views[name]

    def push_all(self) -> None:
        """Copy the entire metadata slab to device in ONE non-blocking H2D DMA operation."""
        if self._device_bytes is not self._host_bytes:
            self._device_bytes.copy_(self._host_bytes, non_blocking=True)


@dataclass(slots=True)
class PendingSampledTokens:
    """Asynchronous D2H readback handle for one completed step's sampled tokens."""

    slot: int
    count: int
    host_buf: torch.Tensor
    done_event: Any = None
    _resolved: list[int] | None = None

    def is_ready(self) -> bool:
        """Non-blocking poll of whether sampled tokens have landed in host RAM."""
        if self._resolved is not None or self.done_event is None:
            return True
        return bool(self.done_event.query())

    def resolve(self) -> list[int]:
        """Wait for the D2H event (if pending) and return the sampled token ids."""
        if self._resolved is None:
            if self.done_event is not None:
                self.done_event.synchronize()
            raw_list = cast(
                "list[int]",
                self.host_buf[: self.count].tolist(),  # pyright: ignore[reportUnknownMemberType]
            )
            self._resolved = [int(t) for t in raw_list]
        return self._resolved


def chain_sampled_tokens(
    token_ids_dev: torch.Tensor,
    slot_buffers: Sequence[torch.Tensor],
    prev_token_sources: Sequence[tuple[int, int] | None],
    *,
    num_slots: int,
    rows_per_request: Sequence[int] | None = None,
) -> None:
    """Copy previously sampled on-device tokens into ``token_ids_dev`` without host sync.

    Groups entries sharing the same previous ring slot so each distinct source slot runs
    as a single vectorized gather + scatter on ``token_ids_dev.device``. When
    ``rows_per_request`` is given (e.g. ``ForwardMode.MIXED``), each request writes to its
    starting row offset rather than its request index.
    """
    if not prev_token_sources:
        return
    by_slot: dict[int, tuple[list[int], list[int]]] = {}
    row_offset = 0
    for req_idx, source in enumerate(prev_token_sources):
        dst_row = row_offset if rows_per_request is not None else req_idx
        if rows_per_request is not None:
            row_offset += rows_per_request[req_idx]
        if source is None:
            continue
        prev_step_id, prev_row_idx = source
        prev_slot = int(prev_step_id) % num_slots
        dst_list, src_list = by_slot.setdefault(prev_slot, ([], []))
        dst_list.append(dst_row)
        src_list.append(prev_row_idx)
    device = token_ids_dev.device
    for prev_slot, (dst_indices, src_indices) in by_slot.items():
        prev_buf = slot_buffers[prev_slot]
        if len(dst_indices) == 1:
            token_ids_dev[dst_indices[0]] = prev_buf[src_indices[0]]
        else:
            src_idx_t = torch.tensor(src_indices, dtype=torch.int64, device=device)
            dst_idx_t = torch.tensor(dst_indices, dtype=torch.int64, device=device)
            gathered = prev_buf.index_select(0, src_idx_t)
            token_ids_dev.index_copy_(0, dst_idx_t, gathered)


class RingStaging:
    """Configurable ``num_slots``-slot staging ring for multi-in-flight CPU/GPU overlap.

    While the compute stream executes earlier steps, the CPU stages up to ``num_slots``
    steps ahead in pinned host slabs, chains decode tokens directly from previous slots'
    ``sampled_dev`` buffers on-device, and polls each step's D2H :class:`PendingSampledTokens`
    in FIFO order.
    """

    def __init__(
        self,
        *,
        max_rows: int,
        max_requests: int,
        device: torch.device | str,
        num_slots: int = 2,
    ) -> None:
        self._num_slots = require_int(num_slots, "num_slots", minimum=1)
        self._device = torch.device(device)
        self._is_cuda = self._device.type == "cuda"
        self._slabs = tuple(
            PackedMetadataSlab(max_rows=max_rows, max_requests=max_requests, device=self._device)
            for _ in range(self._num_slots)
        )
        self._sampled_host = tuple(
            torch.zeros((max_rows,), dtype=torch.int64, pin_memory=self._is_cuda)
            for _ in range(self._num_slots)
        )
        self._sampled_dev = tuple(
            self._sampled_host[i]
            if not self._is_cuda
            else torch.zeros((max_rows,), dtype=torch.int64, device=self._device)
            for i in range(self._num_slots)
        )
        self._copy_stream: Any = torch.cuda.Stream(device=self._device) if self._is_cuda else None
        self._h2d_events: list[Any] = [None] * self._num_slots
        self._compute_events: list[Any] = [None] * self._num_slots
        self._d2h_events: list[Any] = [None] * self._num_slots
        self._builder_h2d_event: Any = None

    @property
    def num_slots(self) -> int:
        """Total ring slots allocated (matches ``max_in_flight``)."""
        return self._num_slots

    def slot_index(self, step_id: int) -> int:
        return int(step_id) % self._num_slots

    def slab(self, slot: int) -> PackedMetadataSlab:
        return self._slabs[slot]

    def sampled_device_buffer(self, slot: int) -> torch.Tensor:
        return self._sampled_dev[slot]

    def sampled_device_for_step(self, step_id: int) -> torch.Tensor:
        """Device sampled-token buffer assigned to ``step_id``."""
        return self._sampled_dev[self.slot_index(step_id)]

    def chain_prev_tokens(
        self,
        token_ids_dev: torch.Tensor,
        prev_token_sources: Sequence[tuple[int, int] | None],
        *,
        rows_per_request: Sequence[int] | None = None,
    ) -> None:
        """Patch ``token_ids_dev`` in-place from prior steps' on-device sampled token buffers."""
        chain_sampled_tokens(
            token_ids_dev,
            self._sampled_dev,
            prev_token_sources,
            num_slots=self._num_slots,
            rows_per_request=rows_per_request,
        )

    def wait_builder_h2d(self) -> None:
        """Wait until the prior step's H2D copies from shared builder buffers have completed."""
        if self._is_cuda and self._builder_h2d_event is not None:
            self._builder_h2d_event.synchronize()
            self._builder_h2d_event = None

    def record_builder_h2d(self) -> None:
        """Record that shared builder H2D copies have been enqueued on the compute stream."""
        if self._is_cuda:
            self._builder_h2d_event = torch.cuda.current_stream(self._device).record_event()

    def begin_stage(self, slot: int) -> PackedMetadataSlab:
        """Ensure any previous GPU consumption of ``slot`` is finished before host overwrite."""
        if self._is_cuda and self._compute_events[slot] is not None:
            self._compute_events[slot].synchronize()
        return self._slabs[slot]

    def commit_h2d(self, slot: int) -> None:
        """Push ``slot``'s packed metadata slab asynchronously and mark device readiness."""
        if not self._is_cuda:
            return
        with torch.cuda.stream(self._copy_stream):
            self._slabs[slot].push_all()
            ev = self._copy_stream.record_event()
        self._h2d_events[slot] = ev

    def wait_h2d_on_compute(self, slot: int) -> None:
        """Insert a device-only wait on the current compute stream for ``slot``'s H2D slab."""
        if self._is_cuda and self._h2d_events[slot] is not None:
            torch.cuda.current_stream(self._device).wait_event(self._h2d_events[slot])

    def copy_sampled_into_slot(
        self, slot: int, sampled_src: torch.Tensor, count: int
    ) -> PendingSampledTokens:
        """Copy ``sampled_src[:count]`` into ``slot`` on compute stream and enqueue D2H readback."""
        if count > 0:
            self._sampled_dev[slot][:count].copy_(sampled_src[:count])
        return self.submit_readback(slot, count)

    def submit_readback(self, slot: int, count: int) -> PendingSampledTokens:
        """Record compute completion and enqueue non-blocking D2H readback of sampled tokens."""
        if not self._is_cuda:
            return PendingSampledTokens(slot=slot, count=count, host_buf=self._sampled_host[slot])
        compute_ev = torch.cuda.current_stream(self._device).record_event()
        self._compute_events[slot] = compute_ev
        with torch.cuda.stream(self._copy_stream):
            self._copy_stream.wait_event(compute_ev)
            if count > 0:
                self._sampled_host[slot][:count].copy_(
                    self._sampled_dev[slot][:count], non_blocking=True
                )
            d2h_ev = self._copy_stream.record_event()
        self._d2h_events[slot] = d2h_ev
        return PendingSampledTokens(
            slot=slot, count=count, host_buf=self._sampled_host[slot], done_event=d2h_ev
        )


class DoubleBufferedStaging(RingStaging):
    """Two-slot specialization of :class:`RingStaging` for 1-step CPU/GPU overlap scheduling."""

    NUM_SLOTS = 2

    def __init__(self, *, max_rows: int, max_requests: int, device: torch.device | str) -> None:
        super().__init__(
            max_rows=max_rows,
            max_requests=max_requests,
            device=device,
            num_slots=self.NUM_SLOTS,
        )


@dataclass(slots=True)
class PendingStep:
    """In-flight handle returned by :meth:`~ayaka.execution.runner.ModelRunner.launch_step`.

    Holds the step metadata and either an already-completed :class:`StepOutput` (for
    synchronous barriers or errors) or an asynchronous :class:`PendingSampledTokens`
    readback waiting on a CUDA copy-stream event.
    """

    step: StepInput
    started: float
    kind: Literal["ready", "graph_decode", "eager"]
    ready_output: StepOutput | None = None
    pending_tokens: PendingSampledTokens | None = None
    drawn_tokens: list[TokenId] | None = None
    inputs: ModelInputs | None = None
    logprobs: Sequence[TokenLogprob | None] = ()
    prompt_logprobs: tuple[tuple[TokenLogprob, ...], ...] = ()
    hidden: torch.Tensor | None = None
    draft_valid: Sequence[Sequence[bool]] | None = None
    used_proposals: Sequence[Proposal] = ()
    disabled: tuple[tuple[str, int], ...] = ()

    @property
    def step_id(self) -> int:
        return self.step.step_id

    def is_ready(self) -> bool:
        """Non-blocking poll of whether this step's sampled tokens are ready on the host."""
        if self.ready_output is not None or self.drawn_tokens is not None:
            return True
        if self.pending_tokens is None:
            return True
        return self.pending_tokens.is_ready()
