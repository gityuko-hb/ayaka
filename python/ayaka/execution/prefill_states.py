"""The recurrent state of a prefill: fresh slots zeroed, prefix hits restored, boundaries saved.

A model with recurrent-state layers (Mamba, linear attention) keeps one state slot per request.
Before a prefill, :func:`prepare_prefill_states` zeroes the slot of a request that starts at
position 0 and restores the checkpoint of one whose prefix the cache served. After it,
:func:`save_prefill_checkpoints` stores the states the forward captured at block boundaries, so a
later request with the same prefix can restore them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch

from ayaka.core.errors import EngineError
from ayaka.core.types import ForwardMode

if TYPE_CHECKING:
    from ayaka.kvcache.state_slots import StateCheckpointStore
    from ayaka.kvcache.storage.pool import RecurrentStatePool
    from ayaka.layers.context import StateCheckpointCapture
    from ayaka.scheduler.step import StepInput

__all__ = ["prepare_prefill_states", "save_prefill_checkpoints"]


def prepare_prefill_states(
    step: StepInput,
    pool: RecurrentStatePool | None,
    checkpoints: StateCheckpointStore | None,
) -> None:
    """Zero fresh state slots or restore checkpoints from prefix hits before a prefill.

    Raises:
        EngineError: If the step asks for a restore the checkpoint store cannot serve.
    """
    if pool is None or step.mode is not ForwardMode.PREFILL:
        return
    restores = step.state_restore_digests
    for idx, slot in enumerate(step.state_slots):
        if slot == 0:
            continue
        digest = restores[idx] if restores else None
        if digest is not None:
            if checkpoints is None:
                raise EngineError("step requests a state restore with no checkpoint store")
            payload = checkpoints.get(digest)
            if payload is None:
                raise EngineError(
                    f"missing recurrent state checkpoint for prefix digest {digest.hex()}"
                )
            ssm, conv = cast("tuple[torch.Tensor, torch.Tensor]", payload)
            pool.restore_slot(slot, (ssm, conv))
        elif step.start_positions[idx] == 0:
            pool.zero_slot(slot)


def save_prefill_checkpoints(
    step: StepInput,
    capture: StateCheckpointCapture | None,
    pool: RecurrentStatePool | None,
    checkpoints: StateCheckpointStore | None,
) -> None:
    """Persist captured per-layer recurrent states into the bounded checkpoint store."""
    if capture is None or pool is None or checkpoints is None or not capture.snapshots:
        return
    layer_ids = pool.group.layer_ids
    seen: set[bytes] = set()
    for targets in step.state_checkpoint_targets:
        for _, digest in targets:
            if digest in seen:
                continue
            seen.add(digest)
            if not all((layer_id, digest) in capture.snapshots for layer_id in layer_ids):
                continue
            ssm_stack = torch.stack(
                [capture.snapshots[(layer_id, digest)][0] for layer_id in layer_ids], dim=0
            )
            conv_stack = torch.stack(
                [capture.snapshots[(layer_id, digest)][1] for layer_id in layer_ids], dim=0
            )
            nbytes = int(
                ssm_stack.numel() * ssm_stack.element_size()
                + conv_stack.numel() * conv_stack.element_size()
            )
            checkpoints.put(digest, (ssm_stack, conv_stack), nbytes)
