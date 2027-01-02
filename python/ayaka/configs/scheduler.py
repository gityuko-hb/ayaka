"""How requests are admitted, ordered and batched into steps.

``SchedulerConfig`` is a frozen host value with the limits the scheduler itself
enforces. Limits that depend on memory (the largest prefill chunk, the number of
running requests the KV pool can feed) are derived by ``memory.plan_budget`` and
combined with these at engine build time; this record holds only what the user
chose.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, cast

from ayaka.configs.base import ConfigMixin
from ayaka.core.errors import ConfigError
from ayaka.utils.validation import require_bool, require_int, require_number

__all__ = [
    "PreemptionPolicyName",
    "SchedulerBackendName",
    "SchedulerConfig",
    "SchedulingPolicyName",
    "StepComposerName",
]

SchedulingPolicyName = Literal[
    "fcfs",  # first come, first served
    "priority",  # higher ``priority`` of the request first; ties go first come, first served
    "cache_aware",  # the longest prompt prefix already in the prefix cache first, near the head
    "slo_slack",  # priority, then least time to spare before the target, with aging
]
"""Order of the waiting queue. The comparison itself lives in ``ayaka.scheduler``."""

PreemptionPolicyName = Literal[
    "newest",  # lowest priority first, then most recently admitted
    "lowest_progress",  # lowest priority first, then fewest emitted/computed tokens
]
"""Policy for picking a running victim request under KV cache pressure."""

_POLICIES: tuple[str, ...] = ("fcfs", "priority", "cache_aware", "slo_slack")
_PREEMPTION_POLICIES: tuple[str, ...] = ("newest", "lowest_progress")
SchedulerBackendName = Literal["auto", "python", "rust"]
_SCHEDULER_BACKENDS: tuple[str, ...] = ("auto", "python", "rust")
StepComposerName = Literal["strict_split", "mixed_budget"]
_STEP_COMPOSERS: tuple[str, ...] = ("strict_split", "mixed_budget")


@dataclass(frozen=True, slots=True)
class SchedulerConfig(ConfigMixin):
    """Admission, ordering and step-size limits of the scheduler.

    Attributes:
        max_running: Most requests that run at once, or ``None`` to let
            ``plan_budget`` derive it from the KV memory.
        max_tokens_per_step: Token budget of one prefill step. The scheduler uses
            ``min(max_tokens_per_step, max_chunk_tokens)`` where
            ``max_chunk_tokens`` is the memory-derived cap.
        max_waiting: Longest waiting queue. A request that arrives when it is full
            is rejected as overloaded instead of queued.
        policy: Queue order. See :data:`SchedulingPolicyName`.
        max_consecutive_prefills: Prefill steps in a row after which one decode
            step is inserted while requests are decoding, so a stream of new
            prompts cannot starve them.
        mixed_batches: Put one row of every decoding request into each prefill
            step, so decoding goes on while prompts are prefilled; the step's
            token budget covers both. Such a step runs eagerly, not in a CUDA
            graph. Off by default. Mixed steps defer speculative drafts.
        async_scheduling: Plan the next decode step while the one before still runs, so the
            host's scheduling and output work overlaps the device's compute (the next step's
            input tokens are read on the device). A request with a penalty or an output
            constraint, and every step that is not a plain decode step, still waits for its
            answer; a request that meets a stop token runs one step more, whose token is
            dropped. Off by default. Verification steps run synchronously.
        slo_admission: Refuse a request as overloaded when the work ahead of it is predicted to
            make its first token late. Off by default. Nothing is refused before the engine
            measured its speed, nor because a prompt is long in itself.
        default_ttft_slo_ms: The first-token target of a request that brings none, or ``None``.
        slo_reject_margin: Share of its target above which a predicted first token is refused.
        slo_admit_margin: Share below which a lane that was refusing admits again.
        slo_warmup_steps: Prefill measurements needed before a prediction refuses anything.
        background_priority_threshold: Requests below this priority are background work. They
            are refused earlier, and whenever the KV use is at ``pressure_high``.
        step_composer: How prefill and decode work are batched into steps: ``"strict_split"``
            (default; separate steps unless ``mixed_batches=True``) or ``"mixed_budget"``
            (reserves decode rows first and sizes mixed prefill chunks under ``tpot_slo_ms``).
        tpot_slo_ms: Target per-step decode latency ceiling in milliseconds for
            ``step_composer="mixed_budget"``, or ``None`` for the composer's default (50 ms).

    Raises:
        TypeError: If a field has the wrong type.
        ValueError: If a number is below its minimum.
        ConfigError: ``INVALID_CHOICE`` for an unknown ``policy``.
    """

    max_running: int | None = None
    max_tokens_per_step: int = 8192
    max_waiting: int = 1024
    policy: SchedulingPolicyName = "fcfs"
    max_consecutive_prefills: int = 2
    preemption_policy: PreemptionPolicyName = "newest"
    pressure_high: float = 0.80
    pressure_critical: float = 0.92
    preemption_timeout: float | None = None
    prefix_wait_timeout: float | None = 5.0
    max_bypasses: int = 8
    mixed_batches: bool = False
    async_scheduling: bool = False
    max_in_flight: int = 1
    backend: SchedulerBackendName = "auto"
    slo_admission: bool = False
    default_ttft_slo_ms: float | None = None
    slo_reject_margin: float = 1.10
    slo_admit_margin: float = 0.90
    slo_warmup_steps: int = 8
    background_priority_threshold: int = 0
    step_composer: StepComposerName = "strict_split"
    tpot_slo_ms: float | None = None

    def __post_init__(self) -> None:
        if self.max_running is not None:
            require_int(self.max_running, "scheduler.max_running", minimum=1)
        require_int(self.max_tokens_per_step, "scheduler.max_tokens_per_step", minimum=1)
        require_int(self.max_waiting, "scheduler.max_waiting", minimum=1)
        require_int(self.max_consecutive_prefills, "scheduler.max_consecutive_prefills", minimum=1)
        require_int(self.max_bypasses, "scheduler.max_bypasses", minimum=1)
        object.__setattr__(
            self, "mixed_batches", require_bool(self.mixed_batches, "scheduler.mixed_batches")
        )
        object.__setattr__(
            self,
            "async_scheduling",
            require_bool(self.async_scheduling, "scheduler.async_scheduling"),
        )
        require_int(self.max_in_flight, "scheduler.max_in_flight", minimum=1)
        if cast("object", self.policy) not in _POLICIES:
            raise ConfigError("scheduler.policy", "INVALID_CHOICE", f"must be one of {_POLICIES}")
        if cast("object", self.preemption_policy) not in _PREEMPTION_POLICIES:
            raise ConfigError(
                "scheduler.preemption_policy",
                "INVALID_CHOICE",
                f"must be one of {_PREEMPTION_POLICIES}",
            )
        if cast("object", self.backend) not in _SCHEDULER_BACKENDS:
            raise ConfigError(
                "scheduler.backend",
                "INVALID_CHOICE",
                f"must be one of {_SCHEDULER_BACKENDS}",
            )
        high = require_number(self.pressure_high, "scheduler.pressure_high")
        critical = require_number(self.pressure_critical, "scheduler.pressure_critical")
        if not 0.0 < high < critical <= 1.0:
            raise ConfigError(
                "scheduler.pressure",
                "INVALID_RANGE",
                f"must satisfy 0 < pressure_high < pressure_critical <= 1, "
                f"got {high} and {critical}",
            )
        object.__setattr__(self, "pressure_high", high)
        object.__setattr__(self, "pressure_critical", critical)
        if self.preemption_timeout is not None:
            timeout = require_number(self.preemption_timeout, "scheduler.preemption_timeout")
            if timeout <= 0.0:
                raise ConfigError(
                    "scheduler.preemption_timeout",
                    "INVALID_RANGE",
                    f"must be > 0, got {timeout}",
                )
            object.__setattr__(self, "preemption_timeout", timeout)
        if self.prefix_wait_timeout is not None:
            wait = require_number(self.prefix_wait_timeout, "scheduler.prefix_wait_timeout")
            if wait <= 0.0:
                raise ConfigError(
                    "scheduler.prefix_wait_timeout",
                    "INVALID_RANGE",
                    f"must be > 0, got {wait}",
                )
            object.__setattr__(self, "prefix_wait_timeout", wait)
        self._check_slo()

    def _check_slo(self) -> None:
        object.__setattr__(
            self, "slo_admission", require_bool(self.slo_admission, "scheduler.slo_admission")
        )
        require_int(self.slo_warmup_steps, "scheduler.slo_warmup_steps", minimum=1)
        require_int(
            self.background_priority_threshold,
            "scheduler.background_priority_threshold",
            minimum=None,
        )
        admit = require_number(self.slo_admit_margin, "scheduler.slo_admit_margin")
        reject = require_number(self.slo_reject_margin, "scheduler.slo_reject_margin")
        if not 0.0 < admit < reject < math.inf:
            raise ConfigError(
                "scheduler.slo_margins",
                "INVALID_RANGE",
                f"must satisfy 0 < slo_admit_margin < slo_reject_margin, got {admit} and {reject}",
            )
        object.__setattr__(self, "slo_admit_margin", admit)
        object.__setattr__(self, "slo_reject_margin", reject)
        if self.default_ttft_slo_ms is not None:
            target = require_number(self.default_ttft_slo_ms, "scheduler.default_ttft_slo_ms")
            if not 0.0 < target < math.inf:
                raise ConfigError(
                    "scheduler.default_ttft_slo_ms",
                    "INVALID_RANGE",
                    f"must be > 0, got {target}",
                )
            object.__setattr__(self, "default_ttft_slo_ms", target)
        if cast("object", self.step_composer) not in _STEP_COMPOSERS:
            raise ConfigError(
                "scheduler.step_composer",
                "INVALID_CHOICE",
                f"must be one of {_STEP_COMPOSERS}",
            )
        if self.tpot_slo_ms is not None:
            tpot = require_number(self.tpot_slo_ms, "scheduler.tpot_slo_ms")
            if not 0.0 < tpot < math.inf:
                raise ConfigError(
                    "scheduler.tpot_slo_ms",
                    "INVALID_RANGE",
                    f"must be > 0, got {tpot}",
                )
            object.__setattr__(self, "tpot_slo_ms", tpot)

    @property
    def uses_mixed_steps(self) -> bool:
        """Whether prefill chunks may share a step with decoding rows."""
        return self.mixed_batches or self.step_composer == "mixed_budget"
