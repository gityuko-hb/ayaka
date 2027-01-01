"""The token embedding table and the output projection onto the vocabulary."""

from __future__ import annotations

import weakref
from typing import TYPE_CHECKING, Any, cast

import torch
from torch import nn

from ayaka.layers.linear import Linear
from ayaka.layers.quantization.method import UNQUANTIZED

if TYPE_CHECKING:
    from ayaka.layers.embedding.pruned import PrunedHeadDescriptor
    from ayaka.layers.quantization.method import QuantMethod
    from ayaka.ops.backend import OpsBackend

__all__ = ["LMHead", "TokenEmbedding"]


class TokenEmbedding(nn.Module):
    """Rows of a ``[vocab_size, hidden_size]`` table selected by token id.

    The parameter is named ``weight``, like :class:`torch.nn.Embedding`, and is
    allocated uninitialised.

    Args:
        vocab_size: Number of rows.
        hidden_size: Width of a row.
        ops: The backend whose ``embedding`` op does the lookup.
        dtype: Compute dtype of the table.
        device: Where the table lives.
    """

    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        *,
        ops: OpsBackend,
        dtype: torch.dtype,
        device: torch.device | str | None = None,
        host_resident: bool = False,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.host_resident = host_resident
        table_device = "cpu" if host_resident else device
        self.weight = nn.Parameter(
            torch.empty(vocab_size, hidden_size, dtype=dtype, device=table_device),
            requires_grad=False,
        )
        self._ops = ops.embedding
        self._device_reads = False

    def enable_graph_lookup(self) -> bool:
        """Let kernels read the table, so that a CUDA graph can look up ids made on the device.

        A table in host memory is page-locked for that, where it is.

        Returns:
            Whether lookups can be captured. ``False`` leaves the table as it was.
        """
        if not self.host_resident or self._device_reads:
            return True
        from ayaka.ops.backends.cuda import kernels as cuda_kernels

        table = self.weight
        row_bytes = self.hidden_size * table.element_size()
        if not cuda_kernels.is_available() or row_bytes % 8 or not table.is_contiguous():
            return False
        if not table.is_pinned():
            torch.cuda.init()
            runtime = cast("Any", torch.cuda).cudart()
            address = table.data_ptr()
            if int(runtime.cudaHostRegister(address, table.nbytes, 0)) != 0:
                return False
            # Not at exit: the CUDA runtime may be gone by then, and the process frees it anyway.
            weakref.finalize(table, runtime.cudaHostUnregister, address).atexit = False
        self._device_reads = True
        return True

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Return the rows for ``token_ids`` of shape ``[...]`` as ``[..., hidden_size]``.

        Every id must be in ``[0, vocab_size)``; the op does not check it.
        """
        if self._device_reads and token_ids.is_cuda:
            from ayaka.ops.backends.cuda import kernels as cuda_kernels

            flat = token_ids.reshape(-1)
            rows = torch.empty(
                (flat.shape[0], self.hidden_size), dtype=self.weight.dtype, device=flat.device
            )
            if cuda_kernels.gather_host_rows(self.weight, flat, rows):
                return rows.view(*token_ids.shape, self.hidden_size)
        if self.host_resident:
            from ayaka.layers.embedding.host import HostLookupTable

            return HostLookupTable(self.weight).lookup(token_ids, device=token_ids.device)
        out = torch.empty(
            (*token_ids.shape, self.hidden_size), dtype=self.weight.dtype, device=token_ids.device
        )
        self._ops.lookup(token_ids, self.weight, out)
        return out


class LMHead(Linear):
    """Projects hidden states onto the vocabulary: a :class:`Linear` without a bias.

    Args:
        hidden_size: Width of the input.
        vocab_size: Number of logits.
        ops: The backend whose ``linear`` op does the work.
        dtype: Compute dtype of the weight.
        device: Where the weight lives.
    """

    def __init__(
        self,
        hidden_size: int,
        vocab_size: int,
        *,
        ops: OpsBackend,
        dtype: torch.dtype,
        device: torch.device | str | None = None,
        quant: QuantMethod | None = None,
    ) -> None:
        super().__init__(
            hidden_size,
            vocab_size,
            bias=False,
            ops=ops,
            dtype=dtype,
            device=device,
            quant=quant,
        )

    def plain_weight(self) -> torch.Tensor | None:
        """The weight, or ``None`` if the head does more than multiply by it (quantized, a bias)."""
        return self.weight if self.method is UNQUANTIZED and self.bias is None else None

    def pruned_descriptor(
        self, *, logit_softcap: float | None = None
    ) -> PrunedHeadDescriptor | None:
        """Describe this head for :class:`~ayaka.layers.embedding.pruned.PrunedHead`, or ``None``.

        Supports unquantized float heads (``FP32``, ``BF16``, ``FP16``) and FP8 quantized heads
        (``FP8_BLOCK128`` and ``FP8_CHANNEL`` / per-tensor FP8) without bias.
        """
        if self.bias is not None:
            return None
        from ayaka.layers.embedding.pruned import PrunedHeadDescriptor
        from ayaka.memory.expert_format import ExpertWeightFormat

        if self.method is UNQUANTIZED:
            return PrunedHeadDescriptor(weight=self.weight, logit_softcap=logit_softcap)
        from ayaka.layers.quantization.fp8 import Fp8Method

        if isinstance(self.method, Fp8Method) and self.weight_scale is not None:
            fmt = self.method.format
            if fmt is None:
                return None
            if fmt.scale_layout == "block" and fmt.block == (128, 128):
                return PrunedHeadDescriptor(
                    weight=self.weight,
                    weight_format=ExpertWeightFormat.FP8_BLOCK128,
                    scales=self.weight_scale,
                    group_size=128,
                    logit_softcap=logit_softcap,
                )
            if fmt.scale_layout in ("channel", "tensor"):
                return PrunedHeadDescriptor(
                    weight=self.weight,
                    weight_format=ExpertWeightFormat.FP8_CHANNEL,
                    scales=self.weight_scale.reshape(-1),
                    logit_softcap=logit_softcap,
                )
        return None

    def tie_weights(self, embedding: TokenEmbedding) -> None:
        """Share the table of ``embedding`` as this head's weight, as GPT-2 does.

        The parameter becomes the same object, so a checkpoint that stores the
        table once loads both.

        Raises:
            ValueError: If the table does not have this head's shape and dtype.
        """
        if (
            embedding.weight.shape != self.weight.shape
            or embedding.weight.dtype != self.weight.dtype
        ):
            raise ValueError(
                f"cannot tie a {self.weight.dtype} head of shape {list(self.weight.shape)} to "
                f"a {embedding.weight.dtype} embedding of shape {list(embedding.weight.shape)}"
            )
        self.weight = embedding.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project ``x`` onto the vocabulary; streams tiles when ``weight`` is host-resident."""
        if self.weight.device == x.device:
            return super().forward(x)
        # Host-UVA offloaded untied LMHead fallback (e.g. logprobs/penalties outside PrunedHead).
        tile = 16384
        flat = x.reshape(-1, self.in_features)
        out = flat.new_empty((flat.shape[0], self.out_features))
        for start in range(0, self.out_features, tile):
            end = min(self.out_features, start + tile)
            w_tile = self.weight[start:end].to(x.device, non_blocking=True)
            s_tile = None
            if self.weight_scale is not None:
                if self.weight_scale.shape[0] == self.out_features:
                    s_tile = self.weight_scale[start:end].to(x.device, non_blocking=True)
                elif self.weight_scale.ndim == 2 and self.weight_scale.shape[0] == (
                    (self.out_features + 127) // 128
                ):
                    s_tile = self.weight_scale[start // 128 : (end + 127) // 128].to(
                        x.device, non_blocking=True
                    )
                else:
                    s_tile = self.weight_scale.to(x.device, non_blocking=True)
            z_tile = (
                self.weight_zero_point[start:end].to(x.device, non_blocking=True)
                if self.weight_zero_point is not None
                else None
            )
            self.method.apply(
                self._ops,
                flat,
                w_tile,
                s_tile,
                None,
                out[:, start:end],
                zero_point=z_tile,
                input_scale=self.input_scale,
                packing=self._runtime_packing,
            )
        return out.view(*x.shape[:-1], self.out_features)
