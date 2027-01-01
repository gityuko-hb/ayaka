"""CUDA sampling with a caller-supplied uniform and canonical token order."""

from __future__ import annotations

import ctypes
from typing import Final

import torch

from ayaka.core.errors import BackendError
from ayaka.ops.backends.torch import sampling as reference

__all__ = ["CudaSamplingOps"]

_DTYPE_CODES: Final[dict[torch.dtype, int]] = {
    torch.bfloat16: 0,
    torch.float16: 1,
    torch.float32: 2,
}


def _check_device(first: torch.Tensor, *others: torch.Tensor) -> None:
    if any(t.device != first.device for t in others):
        raise BackendError("sampling tensors must share a device")


class CudaSamplingOps:
    """Native CUDA Philox uniforms and zero-sort canonical histogram sampler."""

    apply_token_bitmask = staticmethod(reference.apply_token_bitmask)
    apply_logit_bias = staticmethod(reference.apply_logit_bias)
    apply_penalties = staticmethod(reference.apply_penalties)
    log_softmax = staticmethod(reference.log_softmax)

    def __init__(self, lib: ctypes.CDLL) -> None:
        self._lib = lib
        self._has_hist = hasattr(lib, "ayaka_hist_sample") and hasattr(
            lib, "ayaka_hist_sample_workspace_bytes"
        )
        #: Zero-sort native histogram path needs no [B, V] sort workspace when controls are absent.
        self.streams_without_sort: bool = self._has_hist
        self._scratch: dict[tuple[int, int], torch.Tensor] = {}
        self._counters: dict[tuple[int, int], torch.Tensor] = {}

    def _scratch_workspace(self, device: torch.device, stream: int, floats: int) -> torch.Tensor:
        key = (int(device.index), stream)
        buf = self._scratch.get(key)
        if buf is None or buf.numel() < floats:
            buf = torch.empty(floats, dtype=torch.float32, device=device)
            if not torch.cuda.is_current_stream_capturing():
                self._scratch[key] = buf
        return buf

    def _counter_workspace(self, device: torch.device, stream: int, count: int) -> torch.Tensor:
        key = (int(device.index), stream)
        buf = self._counters.get(key)
        if buf is None or buf.numel() < count:
            buf = torch.zeros(count, dtype=torch.int32, device=device)
            if not torch.cuda.is_current_stream_capturing():
                self._counters[key] = buf
        return buf

    @staticmethod
    def argmax(logits: torch.Tensor, out: torch.Tensor) -> None:
        _check_device(logits, out)
        with torch.cuda.device(logits.device if logits.is_cuda else None):
            reference.argmax(logits, out)

    def uniform(
        self,
        seeds: torch.Tensor,
        positions: torch.Tensor,
        sequences: torch.Tensor,
        out: torch.Tensor,
        *,
        stream: int,
    ) -> None:
        _check_device(out, seeds, positions, sequences)
        if not out.is_cuda or not 0 < out.numel() < 2**31:
            reference.uniform(seeds, positions, sequences, out, stream=stream)
            return
        with torch.cuda.device(out.device):
            word = reference.check_uniform(seeds, positions, sequences, out, stream=stream)
            inputs = [t.contiguous() for t in (seeds, positions, sequences)]
            target = (
                out
                if out.is_contiguous()
                else torch.empty_like(out, memory_format=torch.contiguous_format)
            )
            rc = self._lib.ayaka_sampling_uniform(
                *(t.data_ptr() for t in inputs),
                target.data_ptr(),
                out.numel(),
                sequences.element_size(),
                word,
                torch.cuda.current_stream().cuda_stream,
            )
            if rc:
                raise BackendError(f"ayaka_sampling_uniform failed with status {rc}")
            if target is not out:
                out.copy_(target)

    def sample(
        self,
        logits: torch.Tensor,
        temperature: torch.Tensor,
        top_k: torch.Tensor,
        top_p: torch.Tensor,
        min_p: torch.Tensor,
        u: torch.Tensor,
        out: torch.Tensor,
        *,
        kept_logprobs: torch.Tensor | None = None,
    ) -> None:
        params = (temperature, top_k, top_p, min_p, u)
        _check_device(logits, *params, out)
        if kept_logprobs is not None:
            _check_device(logits, kept_logprobs)
        dtype_code = _DTYPE_CODES.get(logits.dtype)
        if not logits.is_cuda or logits.ndim != 2 or dtype_code is None:
            reference.sample(logits, *params, out, kept_logprobs=kept_logprobs)
            return
        rows, vocab = int(logits.shape[0]), int(logits.shape[1])
        if rows <= 0 or vocab <= 0:
            reference.sample(logits, *params, out, kept_logprobs=kept_logprobs)
            return

        if self._has_hist:
            self._sample_hist(
                logits,
                dtype_code,
                temperature,
                top_k,
                top_p,
                min_p,
                u,
                out,
                kept_logprobs=kept_logprobs,
            )
            return

        # Legacy sorted-array path (older compiled library without ayaka_hist_sample).
        if rows > 65535 or vocab > 262144:
            reference.sample(logits, *params, out, kept_logprobs=kept_logprobs)
            return
        with torch.cuda.device(logits.device):
            values, ids = reference.ordered_logits(
                logits, *params, out, kept_logprobs=kept_logprobs
            )
            tiles = (vocab + 1023) // 1024
            work = torch.empty((rows, tiles + 2), dtype=torch.float64, device=logits.device)
            inputs = [t.contiguous() for t in (values, ids, *params)]
            target = (
                out
                if out.is_contiguous()
                else torch.empty(rows, device=out.device, dtype=out.dtype)
            )
            logs = kept_logprobs
            if logs is not None and not logs.is_contiguous():
                logs = torch.empty_like(logs, memory_format=torch.contiguous_format)
            rc = self._lib.ayaka_fused_sample(
                *(t.data_ptr() for t in inputs),
                target.data_ptr(),
                logs.data_ptr() if logs is not None else None,
                work.data_ptr(),
                rows,
                vocab,
                torch.cuda.current_stream().cuda_stream,
            )
            if rc:
                raise BackendError(f"ayaka_fused_sample failed with status {rc}")
            if target is not out:
                out.copy_(target)
            if kept_logprobs is not None and logs is not None and logs is not kept_logprobs:
                kept_logprobs.copy_(logs)

    def _sample_hist(
        self,
        logits: torch.Tensor,
        dtype_code: int,
        temperature: torch.Tensor,
        top_k: torch.Tensor,
        top_p: torch.Tensor,
        min_p: torch.Tensor,
        u: torch.Tensor,
        out: torch.Tensor,
        *,
        kept_logprobs: torch.Tensor | None,
    ) -> None:
        with torch.cuda.device(logits.device):
            rows, vocab = reference.check_sample(
                logits,
                temperature,
                top_k,
                top_p,
                min_p,
                u,
                out,
                kept_logprobs=kept_logprobs,
            )
            # Zero-copy when inner stride is 1 and row_stride >= vocab (e.g. sliced views).
            if logits.stride(-1) == 1 and logits.stride(0) >= vocab:
                src = logits
                row_stride = int(logits.stride(0))
            else:
                src = logits.contiguous()
                row_stride = vocab

            t_c = temperature if temperature.is_contiguous() else temperature.contiguous()
            k_c = top_k if top_k.is_contiguous() else top_k.contiguous()
            p_c = top_p if top_p.is_contiguous() else top_p.contiguous()
            m_c = min_p if min_p.is_contiguous() else min_p.contiguous()
            u_c = u if u.is_contiguous() else u.contiguous()
            target = (
                out
                if out.is_contiguous()
                else torch.empty(rows, device=out.device, dtype=out.dtype)
            )
            logs = kept_logprobs
            if logs is not None and not logs.is_contiguous():
                logs = torch.empty_like(logs, memory_format=torch.contiguous_format)

            stream = torch.cuda.current_stream().cuda_stream
            counter_count = ctypes.c_int32(0)
            work_bytes = int(
                self._lib.ayaka_hist_sample_workspace_bytes(
                    rows, vocab, ctypes.byref(counter_count)
                )
            )
            if work_bytes < 0:
                raise BackendError(
                    f"ayaka_hist_sample_workspace_bytes failed for rows={rows}, vocab={vocab}"
                )
            work_ptr: int | None = None
            if work_bytes > 0:
                # Reused per-(device, stream) float32 scratch: zero allocation inside CUDA graphs.
                work = self._scratch_workspace(logits.device, stream, (work_bytes + 3) // 4)
                work_ptr = work.data_ptr()
            counters_ptr: int | None = None
            if counter_count.value > 0:
                # Self-resetting zeroed int32 counters: zero cudaMemsetAsync inside CUDA graphs.
                counters = self._counter_workspace(logits.device, stream, counter_count.value)
                counters_ptr = counters.data_ptr()

            rc = self._lib.ayaka_hist_sample(
                src.data_ptr(),
                row_stride,
                dtype_code,
                t_c.data_ptr(),
                k_c.data_ptr(),
                p_c.data_ptr(),
                m_c.data_ptr(),
                u_c.data_ptr(),
                target.data_ptr(),
                logs.data_ptr() if logs is not None else None,
                work_ptr,
                counters_ptr,
                rows,
                vocab,
                stream,
            )
            if rc:
                raise BackendError(f"ayaka_hist_sample failed with status {rc}")
            if target is not out:
                out.copy_(target)
            if kept_logprobs is not None and logs is not None and logs is not kept_logprobs:
                kept_logprobs.copy_(logs)
