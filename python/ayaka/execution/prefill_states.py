"""The recurrent state of a prefill: fresh slots zeroed, prefix hits restored, boundaries saved.

A model with recurrent-state layers (Mamba, linear attention) keeps one state slot per request.
Before a prefill, :func:`prepare_prefill_states` zeroes the slot of a request that starts at
position 0 and restores the checkpoint of one whose prefix the cache served. After it,
:func:`save_prefill_checkpoints` stores the states the forward captured at block boundaries, so a
later request with the same prefix can restore them.
"""

from __future__ import annotations

import struct
import time
from typing import TYPE_CHECKING, Final, cast

import torch

from ayaka.core.errors import EngineError
from ayaka.core.types import ForwardMode

if TYPE_CHECKING:
    from ayaka.kvcache.state_slots import StateCheckpointStore
    from ayaka.kvcache.storage.pool import RecurrentStatePool
    from ayaka.kvcache.storage.spec import RecurrentStateSpec
    from ayaka.layers.context import StateCheckpointCapture
    from ayaka.scheduler.step import StepInput

__all__ = [
    "decode_recurrent_state",
    "encode_recurrent_state",
    "prepare_prefill_states",
    "save_prefill_checkpoints",
]

_STATE_MAGIC: Final[bytes] = b"AYST01\x00\x00"
_STATE_HDR: Final[str] = "<8sIIIIIIQQ"
_STATE_HDR_SIZE: Final[int] = struct.calcsize(_STATE_HDR)
_STATE_MAGIC_V2: Final[bytes] = b"AYST02\x00\x00"
_STATE_HDR_V2: Final[str] = "<8sIIIIIIIQQ"
_STATE_HDR_V2_SIZE: Final[int] = struct.calcsize(_STATE_HDR_V2)


def encode_recurrent_state(payload: object) -> bytes:
    """Serialize a ``(ssm_stack, conv_stack)`` recurrent checkpoint with geometry header."""
    ssm_raw, conv_raw = cast("tuple[torch.Tensor, torch.Tensor]", payload)
    ssm = ssm_raw.detach().contiguous().cpu()
    conv = conv_raw.detach().contiguous().cpu()
    ssm_bytes = ssm.view(torch.uint8).reshape(-1).numpy().tobytes()
    conv_bytes = conv.view(torch.uint8).reshape(-1).numpy().tobytes()
    num_matrix_layers = int(ssm.shape[0])
    num_conv_layers = int(conv.shape[0])
    num_v_heads = int(ssm.shape[1])
    key_dim = int(ssm.shape[2])
    val_dim = int(ssm.shape[3])
    conv_dim = int(conv.shape[1])
    conv_k = int(conv.shape[2])
    if num_matrix_layers == num_conv_layers:
        header = struct.pack(
            _STATE_HDR,
            _STATE_MAGIC,
            num_conv_layers,
            num_v_heads,
            key_dim,
            val_dim,
            conv_dim,
            conv_k,
            len(ssm_bytes),
            len(conv_bytes),
        )
    else:
        header = struct.pack(
            _STATE_HDR_V2,
            _STATE_MAGIC_V2,
            num_conv_layers,
            num_matrix_layers,
            num_v_heads,
            key_dim,
            val_dim,
            conv_dim,
            conv_k,
            len(ssm_bytes),
            len(conv_bytes),
        )
    return header + ssm_bytes + conv_bytes


def decode_recurrent_state(
    data: bytes, spec: RecurrentStateSpec
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Deserialize and validate a recurrent state checkpoint against ``spec``."""
    if len(data) < _STATE_HDR_SIZE:
        return None
    magic = data[:8]
    if magic == _STATE_MAGIC:
        (
            _,
            num_conv_layers,
            num_v_heads,
            key_dim,
            val_dim,
            conv_dim,
            conv_k,
            ssm_len,
            conv_len,
        ) = struct.unpack_from(_STATE_HDR, data, 0)
        num_matrix_layers = num_conv_layers
        hdr_size = _STATE_HDR_SIZE
    elif magic == _STATE_MAGIC_V2:
        if len(data) < _STATE_HDR_V2_SIZE:
            return None
        (
            _,
            num_conv_layers,
            num_matrix_layers,
            num_v_heads,
            key_dim,
            val_dim,
            conv_dim,
            conv_k,
            ssm_len,
            conv_len,
        ) = struct.unpack_from(_STATE_HDR_V2, data, 0)
        hdr_size = _STATE_HDR_V2_SIZE
    else:
        return None
    if (
        num_conv_layers != spec.num_layers
        or num_matrix_layers != spec.num_matrix_layers
        or num_v_heads != spec.num_v_heads
        or key_dim != spec.key_head_dim
        or val_dim != spec.value_head_dim
        or conv_dim != spec.conv_dim
        or conv_k != spec.conv_kernel_size
    ):
        return None
    ssm_shape = (num_matrix_layers, num_v_heads, key_dim, val_dim)
    conv_shape = (num_conv_layers, conv_dim, conv_k)
    expected_ssm = spec.state_dtype.nbytes(num_matrix_layers * num_v_heads * key_dim * val_dim)
    expected_conv = spec.conv_dtype.nbytes(num_conv_layers * conv_dim * conv_k)
    if (
        ssm_len != expected_ssm
        or conv_len != expected_conv
        or len(data) != hdr_size + ssm_len + conv_len
    ):
        return None
    ssm = (
        torch.frombuffer(bytearray(data[hdr_size : hdr_size + ssm_len]), dtype=torch.uint8)
        .view(spec.state_dtype.torch_dtype)
        .reshape(ssm_shape)
        .clone()
        if ssm_len > 0
        else torch.empty(ssm_shape, dtype=spec.state_dtype.torch_dtype)
    )
    conv = (
        torch.frombuffer(
            bytearray(data[hdr_size + ssm_len : hdr_size + ssm_len + conv_len]),
            dtype=torch.uint8,
        )
        .view(spec.conv_dtype.torch_dtype)
        .reshape(conv_shape)
        .clone()
        if conv_len > 0
        else torch.empty(conv_shape, dtype=spec.conv_dtype.torch_dtype)
    )
    return ssm, conv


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
            checkpoints.record_restored_tokens(step.start_positions[idx])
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
    t0 = time.perf_counter()
    layer_ids = pool.group.layer_ids
    matrix_ids = layer_ids[: pool.group.spec.num_matrix_layers]
    seen: set[bytes] = set()
    for targets in step.state_checkpoint_targets:
        last_idx = len(targets) - 1
        for target_idx, (_, digest) in enumerate(targets):
            if digest in seen:
                continue
            seen.add(digest)
            if not all((layer_id, digest) in capture.snapshots for layer_id in layer_ids):
                continue
            spec = pool.group.spec
            ssm_stack = (
                torch.stack(
                    [capture.snapshots[(layer_id, digest)][0] for layer_id in matrix_ids], dim=0
                )
                if matrix_ids
                else torch.empty(
                    (0, spec.num_v_heads, spec.key_head_dim, spec.value_head_dim),
                    dtype=spec.state_dtype.torch_dtype,
                )
            )
            conv_stack = (
                torch.stack(
                    [capture.snapshots[(layer_id, digest)][1] for layer_id in layer_ids], dim=0
                )
                if layer_ids
                else torch.empty(
                    (0, spec.conv_dim, spec.conv_kernel_size),
                    dtype=spec.conv_dtype.torch_dtype,
                )
            )
            nbytes = int(
                ssm_stack.numel() * ssm_stack.element_size()
                + conv_stack.numel() * conv_stack.element_size()
            )
            # Prioritize the trailing boundary of each prefill step over transient interior blocks.
            priority = 1 if target_idx == last_idx else 0
            checkpoints.put(digest, (ssm_stack, conv_stack), nbytes, priority=priority)
    checkpoints.record_checkpoint_ms((time.perf_counter() - t0) * 1000.0)
