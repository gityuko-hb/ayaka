"""What the steps of an engine cost, learned from the steps it ran.

:class:`StepMeter` is told about every answered step. It knows when the device was waited for and
what the time was spent on, and feeds two estimates: the
:class:`~ayaka.scheduler.slo_admission.OnlineLatencyModel`, which predicts when a prompt is done,
and :class:`StepCosts`, which says what a step of a given size takes.

Importing this module never loads torch.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from ayaka.core.types import ForwardMode
from ayaka.scheduler.slo_admission import PrefillWork

if TYPE_CHECKING:
    from collections.abc import Callable

    from ayaka.scheduler.slo_admission import OnlineLatencyModel
    from ayaka.scheduler.step import StepInput

__all__ = ["DecodeWork", "StepCosts", "StepMeter"]

#: How much a sample of a step size still counts when the next one comes: about 50 do.
_MEMORY: Final = 0.98
#: A single sample this many times what its size takes is a hiccup, not a new cost.
_HICCUP: Final = 1.25
#: Contexts must have differed by about this many tokens before their cost is told from noise.
_MIN_CONTEXT_SPREAD: Final = 500.0
#: How much of its step size a mixed step must fill to say what that size costs.
_MIN_FILL: Final = 0.75


@dataclass(frozen=True, slots=True)
class DecodeWork:
    """Rows a step decodes and the KV they read.

    Attributes:
        rows: One per token produced, drafts included.
        context: Cached tokens that the rows attend to, added up over the rows' requests.
    """

    rows: int = 0
    context: int = 0

    def __add__(self, other: DecodeWork) -> DecodeWork:
        return DecodeWork(self.rows + other.rows, self.context + other.context)


@dataclass(slots=True)
class _Size:
    """The steps of one size: their mean, and how their time went with their context."""

    seen: int = 0
    samples: int = 0
    doubted: bool = False
    weight: float = 0.0
    context: float = 0.0
    seconds: float = 0.0
    spread: float = 0.0
    slope: float = 0.0

    def add(self, context: int, seconds: float) -> None:
        self.samples += 1
        self.weight = _MEMORY * self.weight + 1.0
        more, slower = context - self.context, seconds - self.seconds
        self.context += more / self.weight
        self.seconds += slower / self.weight
        self.spread = _MEMORY * self.spread + more * (context - self.context)
        self.slope = _MEMORY * self.slope + more * (seconds - self.seconds)


def _rung(rows: int) -> int:
    """Steps of up to ``2 ** rung`` rows are one size."""
    return max(0, rows - 1).bit_length()


class StepCosts:
    """Seconds of a step by its size and by the KV that its decode rows read.

    What a step takes does not grow evenly with its rows. Reading the weights is most of it and
    costs the same for one row as for several, and matrix kernels are chosen by the number of
    rows. So every power of two of rows has a mean of its own, for steps that only decode and for
    steps that carry prompt tokens too. The KV that decode rows read adds to all of them alike, at
    a cost per token that is fitted over steps of one size with different contexts.
    """

    def __init__(self) -> None:
        self._sizes: dict[tuple[bool, int], _Size] = {}
        self._observed = 0

    @property
    def context_seconds(self) -> float:
        """Estimated seconds per cached token that a decode row reads; 0 until it is known."""
        spread = sum(size.spread for size in self._sizes.values())
        if spread < _MIN_CONTEXT_SPREAD**2:
            return 0.0
        return max(0.0, sum(size.slope for size in self._sizes.values()) / spread)

    def observe(self, decode: DecodeWork, seconds: float, *, prompt_tokens: int = 0) -> None:
        """Record a step that the device was waited for.

        Args:
            decode: What it decoded; a step without decode rows says nothing here.
            seconds: What it took.
            prompt_tokens: Prompt tokens it computed along with them.
        """
        rows = decode.rows + prompt_tokens
        rung = _rung(rows)
        if (
            not decode.rows
            or not 0.0 < seconds < float("inf")
            or (prompt_tokens and rows < _MIN_FILL * (1 << rung))
        ):
            return
        self._observed += 1
        key = (prompt_tokens > 0, rung)
        size = self._sizes.get(key)
        if size is None:
            size = self._sizes[key] = _Size()
        size.seen = self._observed
        if size.samples:
            expected = size.seconds + self.context_seconds * (decode.context - size.context)
            if seconds > _HICCUP * expected:
                if not size.doubted:
                    size.doubted = True
                    return
                size = self._sizes[key] = _Size(seen=self._observed)  # twice in a row: it changed
            elif _HICCUP * seconds < expected and size.samples == 1:
                size = self._sizes[key] = _Size(seen=self._observed)  # the first was the hiccup
        size.doubted = False
        size.add(decode.context, seconds)

    def seconds(self, decode: DecodeWork, *, prompt_tokens: int = 0) -> float | None:
        """Estimated seconds of a step of exactly this size, or ``None`` if none was measured."""
        size = self._sizes.get((prompt_tokens > 0, _rung(decode.rows + prompt_tokens)))
        if size is None:
            return None
        return size.seconds + self.context_seconds * (decode.context - size.context)

    def samples(self, decode: DecodeWork, *, prompt_tokens: int = 0) -> int:
        """Steps of this size that its cost was learned from."""
        size = self._sizes.get((prompt_tokens > 0, _rung(decode.rows + prompt_tokens)))
        return 0 if size is None else size.samples

    def age(self, decode: DecodeWork, *, prompt_tokens: int = 0) -> int:
        """Steps recorded since the last one of this size; 0 if there was none of it."""
        size = self._sizes.get((prompt_tokens > 0, _rung(decode.rows + prompt_tokens)))
        return 0 if size is None else self._observed - size.seen

    def decode_seconds(self, decode: DecodeWork) -> float | None:
        """Estimated seconds of decoding alone; the nearest measured size stands in for others."""
        exact = self.seconds(decode)
        if exact is not None:
            return exact
        rung = _rung(decode.rows)
        known = [other for mixed, other in self._sizes if not mixed]
        if not known:
            return None
        size = self._sizes[False, min(known, key=lambda other: (abs(other - rung), other))]
        return size.seconds + self.context_seconds * (decode.context - size.context)


class StepMeter:
    """Measures steps by the time the device spent on them.

    A chunk that ends no prompt samples nothing, so its step returns before the device is done.
    The time of a run of such chunks is only known at the step that samples, and a decode step
    that follows an unfinished run is not measured: it waited for those chunks too. A step
    launched behind another one is counted from the answer of that one.

    A step that carries decode rows along with prompt tokens costs what the rows cost alone plus
    the tokens. Only the second part says something about prefill.

    Args:
        latency: The estimates of prefill and decode to feed.
        costs: The costs by step size to feed.
        on_prefill: Told ``(tokens, seconds)`` of every prefill that was measured.
    """

    def __init__(
        self,
        latency: OnlineLatencyModel,
        costs: StepCosts,
        *,
        on_prefill: Callable[[int, float], None] | None = None,
    ) -> None:
        self._latency = latency
        self._costs = costs
        self._on_prefill = on_prefill
        self._answered_at = 0.0
        self._since = 0.0
        self._work = PrefillWork()

    def note(self, step: StepInput, *, began: float, ended: float, failed: bool = False) -> None:
        """Account for ``step``, launched at ``began`` and answered at ``ended``."""
        began = max(began, self._answered_at)
        self._answered_at = ended
        prompts, decode = _parts(step)
        alone = not self._work.tokens  # no chunks in front whose work is still to be waited for
        if failed or not prompts.tokens:
            if alone and not failed and step.mode is ForwardMode.DECODE:
                self._latency.observe_decode(ended - began)
                self._costs.observe(decode, ended - began)
            self._work = PrefillWork()
            return
        if alone:
            self._since = began
        self._work += prompts
        if not any(step.need_logits):
            return
        work, self._work = self._work, PrefillWork()
        seconds = ended - self._since
        if decode.rows:
            beside = self._costs.decode_seconds(decode)
            if alone:
                self._costs.observe(decode, seconds, prompt_tokens=prompts.tokens)
            seconds -= beside or 0.0  # until a decode step was measured, all of it is the prompt's
        if self._latency.observe_prefill(work, seconds) and self._on_prefill is not None:
            self._on_prefill(work.tokens, seconds)


def _parts(step: StepInput) -> tuple[PrefillWork, DecodeWork]:
    """What of ``step`` is prompt and what is decode."""
    prompts, rows, context = PrefillWork(), 0, 0
    for index, count in enumerate(step.rows_per_request):
        start = step.start_positions[index]
        if _is_prompt(step, index):
            prompts += PrefillWork.between(start, start + count)
        else:
            rows += count
            context += start + count
    return prompts, DecodeWork(rows, context)


def _is_prompt(step: StepInput, index: int) -> bool:
    if step.mode is ForwardMode.MIXED:
        return index < step.prefill_count
    # With ``mixed_batches`` the plain planner calls a step that carries decode rows ``PREFILL``.
    # Such a row is one token that samples, of a request that has answered before.
    return step.mode is ForwardMode.PREFILL and not (
        step.rows_per_request[index] == 1
        and step.output_length(index) > 0
        and step.need_logits[index]
    )
