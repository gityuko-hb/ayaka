"""Pipeline Parallelism (PP) stage abstraction and 1F1B micro-batch schedule."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from torch import Tensor

    from ayaka.ops.collectives import CollectiveOps

__all__ = ["PipelineScheduleResult", "PipelineStage", "run_1f1b_pipeline"]


@dataclass(frozen=True, slots=True)
class PipelineScheduleResult:
    """Outputs gathered from the final pipeline stage across all micro-batches."""

    outputs: tuple[Tensor, ...]
    num_stages: int
    num_microbatches: int


class PipelineStage:
    """One pipeline stage executing a contiguous slice of layers with P2P activation handoff."""

    def __init__(
        self,
        *,
        stage_id: int,
        num_stages: int,
        collectives: CollectiveOps,
        forward_fn: Callable[[Tensor], Tensor],
    ) -> None:
        self._stage_id = stage_id
        self._num_stages = num_stages
        self._collectives = collectives
        self._forward_fn = forward_fn

    @property
    def is_first(self) -> bool:
        return self._stage_id == 0

    @property
    def is_last(self) -> bool:
        return self._stage_id == self._num_stages - 1

    def run_microbatches(
        self,
        microbatches: Sequence[Tensor] | None,
        *,
        num_microbatches: int,
        template: Tensor,
    ) -> list[Tensor]:
        """Run ``num_microbatches`` sequentially through this stage with P2P send/recv."""
        outputs: list[Tensor] = []
        for mb_idx in range(num_microbatches):
            if self.is_first:
                if microbatches is None:
                    raise ValueError("first pipeline stage requires microbatches")
                x = microbatches[mb_idx]
            else:
                x = self._collectives.recv(self._stage_id - 1, like=template)
            y = self._forward_fn(x)
            if self.is_last:
                outputs.append(y)
            else:
                self._collectives.send(y, dst=self._stage_id + 1)
        return outputs


def run_1f1b_pipeline(
    stages: Sequence[PipelineStage],
    microbatches: Sequence[Tensor],
) -> PipelineScheduleResult:
    """Execute ``microbatches`` concurrently across ``stages`` and return final-stage outputs."""
    if not stages or not microbatches:
        raise ValueError("run_1f1b_pipeline requires non-empty stages and microbatches")
    n_mb = len(microbatches)
    template = torch.empty_like(microbatches[0])

    with ThreadPoolExecutor(max_workers=len(stages)) as pool:
        futs = [
            pool.submit(
                stage.run_microbatches,
                microbatches if stage.is_first else None,
                num_microbatches=n_mb,
                template=template,
            )
            for stage in stages
        ]
        results = [f.result() for f in futs]
    return PipelineScheduleResult(
        outputs=tuple(results[-1]),
        num_stages=len(stages),
        num_microbatches=n_mb,
    )
