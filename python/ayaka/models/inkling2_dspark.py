"""The DSpark draft model that ships with Inkling 2 (``mtp.safetensors``).

It drafts a block of tokens at a time. The block is the last committed token followed by
``block_size - 1`` copies of a learned mask vector; a small dense transformer runs over it once, and
the masked rows give the logits of the drafts. What the draft knows about the text before the block
comes from the target: hidden states at four fixed points of its forward pass, which each draft
layer mixes with weights of its own and projects to the keys and values the block attends to.

The logits of a block know nothing of each other, so a recurrent head corrects them one token after
the other. It carries a small state, sees the token drafted before, and adds a low-rank bias.

The numerics follow the published reference (vLLM ``models/inkling2/nvidia/dspark.py``): bf16
tensors, norms and rotations in fp32, rounded where the reference rounds.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, cast

import torch
from torch import nn
from torch.nn import functional

from ayaka.core.errors import ModelLoadError
from ayaka.layers.ffn.dense import GatedMLP
from ayaka.layers.linear import Linear
from ayaka.layers.norm import RMSNorm
from ayaka.layers.rope import RotaryEmbedding
from ayaka.utils.parsing import parse_json_strict
from ayaka.utils.validation import require_int, require_number
from ayaka.weights.safetensors import SafetensorsFile

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from ayaka.ops.backend import OpsBackend
    from ayaka.utils.dtypes import DType

__all__ = [
    "DRAFT_FILE",
    "Inkling2DSparkConfig",
    "Inkling2DSparkModel",
    "describe_dspark_bytes",
    "describe_dspark_kv_bytes_per_token",
    "load_dspark_model",
]

#: The file of the draft in an Inkling 2 checkpoint; the index of the target does not list it.
DRAFT_FILE: Final = "mtp.safetensors"
#: Rows of the output head folded at a time.
_FOLD_ROWS: Final = 8192


@dataclass(frozen=True, slots=True)
class Inkling2DSparkConfig:
    """``mtp_config`` of an Inkling 2 ``config.json``.

    Attributes:
        target_layer_ids: Which points of the target's forward pass the draft reads: the input of
            that layer run, or, for the number of runs, the final hidden state.
        local_layer_ids: Draft layers that see only ``sliding_window_size`` tokens of context.
        block_size: Rows of a block: the last token and the masked rows, one per draft.
        markov_rank: Width of the recurrent head.
        vocab_rows: Rows of the head's token table, padding included.
    """

    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    intermediate_size: int
    max_position_embeddings: int
    rms_norm_eps: float
    rope_theta: float
    sliding_window_size: int
    block_size: int
    markov_rank: int
    vocab_rows: int
    local_layer_ids: tuple[int, ...]
    target_layer_ids: tuple[int, ...]

    def __post_init__(self) -> None:
        for name in (
            "hidden_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "intermediate_size",
            "max_position_embeddings",
            "sliding_window_size",
            "markov_rank",
            "vocab_rows",
        ):
            require_int(getattr(self, name), f"mtp_config.{name}", minimum=1)
        require_int(self.block_size, "mtp_config.block_size", minimum=2)
        require_number(self.rms_norm_eps, "mtp_config.rms_norm_eps", minimum=0.0)
        require_number(self.rope_theta, "mtp_config.rope_theta", minimum=0.0)
        ids = self.target_layer_ids
        if not ids or list(ids) != sorted(set(ids)) or ids[0] < 0:
            raise ModelLoadError(f"mtp_config.target_layer_ids must ascend, got {list(ids)}")

    @property
    def windows(self) -> tuple[int | None, ...]:
        """How much context each layer sees; ``None`` is all of it."""
        local = set(self.local_layer_ids)
        return tuple(
            self.sliding_window_size if layer in local else None
            for layer in range(self.num_hidden_layers)
        )

    @classmethod
    def from_directory(cls, directory: str | Path) -> Inkling2DSparkConfig | None:
        """Read the draft's part of ``config.json``; ``None`` if the checkpoint has no draft.

        Raises:
            ModelLoadError: If the draft is of a kind this module does not implement.
        """
        root = Path(directory)
        if not (root / DRAFT_FILE).is_file():
            return None
        document = parse_json_strict((root / "config.json").read_text(encoding="utf-8"))
        if not isinstance(document, dict):
            raise ModelLoadError(f"{root}: config.json is not an object")
        document = cast("dict[str, Any]", document)
        raw = document.get("mtp_config")
        if not isinstance(raw, dict):
            return None
        fields = cast("dict[str, Any]", raw)
        for name, wanted in (("markov_head_type", "rnn_hidden"), ("q_bias", False)):
            if fields.get(name, wanted) != wanted:
                raise ModelLoadError(
                    f"{root}: mtp_config.{name}={fields[name]!r} is not supported",
                    context={"field": name},
                )
        text = cast("Mapping[str, Any]", document.get("text_config") or document)
        try:
            return cls(
                vocab_rows=text["vocab_size"],
                local_layer_ids=tuple(fields["local_layer_ids"]),
                target_layer_ids=tuple(fields["target_layer_ids"]),
                **{
                    name: fields[name]
                    for name in cls.__dataclass_fields__
                    if name not in ("vocab_rows", "local_layer_ids", "target_layer_ids")
                },
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ModelLoadError(f"{root}: cannot read mtp_config: {exc}") from exc


def _mix(features: torch.Tensor, weights: torch.Tensor, norm: RMSNorm) -> torch.Tensor:
    """RMS-normalized weighted sum of the target's hidden states ``[N, taps, H]``."""
    mixed = torch.einsum("nth,t->nh", features.float(), weights)
    scale = torch.rsqrt(mixed.square().mean(-1, keepdim=True) + norm.eps)
    return (mixed * scale * norm.weight.float()).to(features.dtype)


class _BlockAttention(nn.Module):
    """Attention of a block over its context and over all of itself."""

    def __init__(
        self,
        config: Inkling2DSparkConfig,
        rotary: RotaryEmbedding,
        ops: OpsBackend,
        dtype: torch.dtype,
        device: torch.device | str | None,
    ) -> None:
        super().__init__()
        self.heads, self.kv_heads = config.num_attention_heads, config.num_key_value_heads
        self.dim = config.head_dim
        hidden, width, kv_width = (
            config.hidden_size,
            self.heads * self.dim,
            self.kv_heads * self.dim,
        )

        def linear(rows: int, cols: int = hidden) -> Linear:
            return Linear(cols, rows, bias=False, ops=ops, dtype=dtype, device=device)

        def norm() -> RMSNorm:
            return RMSNorm(self.dim, eps=config.rms_norm_eps, ops=ops, dtype=dtype, device=device)

        self.q_proj, self.k_proj, self.v_proj = linear(width), linear(kv_width), linear(kv_width)
        self.k_proj_ctx, self.v_proj_ctx = linear(kv_width), linear(kv_width)
        self.o_proj = linear(hidden, width)
        self.q_norm, self.k_norm, self.k_norm_ctx = norm(), norm(), norm()
        self.rotary = rotary

    def context(
        self, mixed: torch.Tensor, positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Keys and values ``[N, kv_heads, dim]`` of ``N`` committed tokens."""
        rows = mixed.shape[0]
        k = self.k_norm_ctx(self.k_proj_ctx(mixed).view(-1, self.dim))
        k = k.view(rows, self.kv_heads, self.dim)
        self.rotary(positions, k.new_empty((rows, 1, self.dim)), k)
        return k, self.v_proj_ctx(mixed).view(rows, self.kv_heads, self.dim)

    def forward(
        self, x: torch.Tensor, positions: torch.Tensor, past: tuple[torch.Tensor, torch.Tensor]
    ) -> torch.Tensor:
        rows = x.shape[0]
        q = self.q_norm(self.q_proj(x).view(-1, self.dim)).view(rows, self.heads, self.dim)
        k = self.k_norm(self.k_proj(x).view(-1, self.dim)).view(rows, self.kv_heads, self.dim)
        self.rotary(positions, q, k)
        v = self.v_proj(x).view(rows, self.kv_heads, self.dim)
        keys, values = torch.cat((past[0], k)), torch.cat((past[1], v))
        attended = functional.scaled_dot_product_attention(
            q.transpose(0, 1)[None],
            keys.transpose(0, 1)[None],
            values.transpose(0, 1)[None],
            enable_gqa=True,
        )
        return self.o_proj(attended[0].transpose(0, 1).reshape(rows, -1))


class _DraftLayer(nn.Module):
    def __init__(
        self,
        config: Inkling2DSparkConfig,
        rotary: RotaryEmbedding,
        ops: OpsBackend,
        dtype: torch.dtype,
        device: torch.device | str | None,
    ) -> None:
        super().__init__()

        def norm() -> RMSNorm:
            return RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps, ops=ops, dtype=dtype, device=device
            )

        self.input_layernorm, self.post_attention_layernorm = norm(), norm()
        self.dflare_norm = norm()
        self.self_attn = _BlockAttention(config, rotary, ops, dtype, device)
        self.mlp = GatedMLP(
            config.hidden_size,
            config.intermediate_size,
            activation="silu",
            bias=False,
            ops=ops,
            dtype=dtype,
            device=device,
        )

    def forward(
        self, x: torch.Tensor, positions: torch.Tensor, past: tuple[torch.Tensor, torch.Tensor]
    ) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x), positions, past)
        return x + self.mlp(self.post_attention_layernorm(x))


class _MarkovHead(nn.Module):
    """The recurrent correction: a gated state of width ``markov_rank`` and a low-rank bias."""

    def __init__(
        self,
        config: Inkling2DSparkConfig,
        ops: OpsBackend,
        dtype: torch.dtype,
        device: torch.device | str | None,
    ) -> None:
        super().__init__()
        hidden, rank = config.hidden_size, config.markov_rank
        self.rank = rank

        def parameter(*shape: int) -> nn.Parameter:
            return nn.Parameter(torch.empty(shape, dtype=dtype, device=device), requires_grad=False)

        self.markov_w1 = parameter(config.vocab_rows, rank)
        self.rnn_weight = parameter(3 * rank, 2 * rank + 2 * hidden)
        self.rnn_bias = parameter(3 * rank)
        self.out_weight, self.out_bias = parameter(hidden, rank), parameter(hidden)
        self.dflare_norm = RMSNorm(
            hidden, eps=config.rms_norm_eps, ops=ops, dtype=dtype, device=device
        )
        self.fold_weight: torch.Tensor
        self.fold_bias: torch.Tensor
        self.register_buffer("fold_weight", torch.empty(0, device=device), persistent=False)
        self.register_buffer("fold_bias", torch.empty(0, device=device), persistent=False)

    @torch.no_grad()
    def fold(self, head: torch.Tensor) -> None:
        """Multiply ``hidden_out`` into the target's output head ``[V, H]`` once."""
        weight, bias = self.out_weight.double(), self.out_bias.double()
        self.fold_weight = head.new_empty((head.shape[0], self.rank))
        self.fold_bias = head.new_empty((head.shape[0],))
        for start in range(0, head.shape[0], _FOLD_ROWS):
            rows = slice(start, start + _FOLD_ROWS)
            part = head[rows].double()
            self.fold_weight[rows] = (part @ weight).to(head.dtype)
            self.fold_bias[rows] = (part @ bias).to(head.dtype)

    def forward(
        self, base: torch.Tensor, hidden: torch.Tensor, summary: torch.Tensor, token: torch.Tensor
    ) -> torch.Tensor:
        """Draft greedily: ``[K]`` token ids from the base logits ``[K, V]`` of ``K`` rows.

        Args:
            base: Logits of the masked rows.
            hidden: ``[K, H]`` their hidden states.
            summary: ``[H]`` mixed target features of the last committed token.
            token: ``[1]`` the last committed token.
        """
        dtype, rank = base.dtype, self.rank
        fixed = torch.cat((hidden, summary.expand_as(hidden)), dim=-1).float()
        table = self.rnn_weight.float()
        fixed = functional.linear(fixed, table[:, 2 * rank :], self.rnn_bias.float())
        moving = table[:, : 2 * rank]
        state = hidden.new_zeros((1, rank))
        drafts: list[torch.Tensor] = []
        for row in range(base.shape[0]):
            inputs = torch.cat((state, self.markov_w1[token]), dim=-1).float()
            raw = (fixed[row : row + 1] + functional.linear(inputs, moving)).to(dtype)
            gate, candidate = torch.sigmoid(raw[:, :rank]), raw[:, rank : 2 * rank]
            out = raw[:, 2 * rank :]
            state = gate * state + (1 - gate) * torch.tanh(candidate)
            bias = functional.linear(torch.tanh(out), self.fold_weight, self.fold_bias)
            # The target's soft cap is monotonic, so it does not move the maximum.
            token = (base[row : row + 1].float() + bias.float()).to(dtype).argmax(-1)
            drafts.append(token)
        return torch.cat(drafts)


class Inkling2DSparkModel(nn.Module):
    """The draft: context keys and values, one pass over a block, and the recurrent head."""

    def __init__(
        self,
        config: Inkling2DSparkConfig,
        *,
        ops: OpsBackend,
        dtype: DType,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        kind = cast("torch.dtype", dtype.torch_dtype)
        rotary = RotaryEmbedding(
            config.head_dim,
            max_positions=config.max_position_embeddings,
            theta=config.rope_theta,
            ops=ops,
            device=device,
        )
        self.layers = nn.ModuleList(
            _DraftLayer(config, rotary, ops, kind, device) for _ in range(config.num_hidden_layers)
        )
        self.norm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, ops=ops, dtype=kind, device=device
        )
        self.markov_head = _MarkovHead(config, ops, kind, device)
        taps = len(config.target_layer_ids)
        self.fuse_weight = nn.Parameter(
            torch.empty((config.num_hidden_layers + 1, taps), dtype=kind, device=device),
            requires_grad=False,
        )
        self.mask_embed = nn.Parameter(
            torch.empty(config.hidden_size, dtype=kind, device=device), requires_grad=False
        )
        self._head: torch.Tensor | None = None

    def attach_head(self, head: torch.Tensor) -> None:
        """Share the target's output head ``[V, H]``."""
        self._head = head
        self.markov_head.fold(head)

    def device_bytes(self) -> int:
        """Bytes of the weights, the folded output head included."""
        return sum(t.nbytes for t in (*self.parameters(), *self.buffers()))

    def _fused(self, row: int) -> torch.Tensor:
        return torch.softmax(self.fuse_weight[row].float(), dim=-1)

    def context(
        self, features: torch.Tensor, positions: torch.Tensor
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Keys and values of every layer for tokens with ``features`` ``[N, taps * H]``."""
        taps = features.view(features.shape[0], -1, self.config.hidden_size)
        result: list[tuple[torch.Tensor, torch.Tensor]] = []
        for index, module in enumerate(self.layers):
            layer = cast("_DraftLayer", module)
            mixed = _mix(taps, self._fused(index), layer.dflare_norm)
            result.append(layer.self_attn.context(mixed, positions))
        return result

    def summary(self, features: torch.Tensor) -> torch.Tensor:
        """``[H]``: what the recurrent head reads of the last committed token's ``features``."""
        taps = features.view(1, -1, self.config.hidden_size)
        return _mix(taps, self._fused(-1), self.markov_head.dflare_norm)[0]

    def draft(
        self,
        anchor: torch.Tensor,
        token: torch.Tensor,
        start: int,
        past: Sequence[tuple[torch.Tensor, torch.Tensor]],
        summary: torch.Tensor,
        count: int,
    ) -> torch.Tensor:
        """``[count]`` token ids after ``token``, chosen greedily.

        Args:
            anchor: ``[1, H]`` the target's normalized embedding of ``token``.
            token: ``[1]`` the last committed token.
            start: Its position.
            past: The context of every layer, already cut to the layer's window.
            summary: :meth:`summary` of the token before it, the last one the target has read.
            count: Drafts wanted, below ``block_size``.
        """
        if self._head is None:
            raise RuntimeError("attach_head() comes before the first draft")
        size = self.config.block_size
        masks = self.mask_embed.expand(size - 1, -1)
        x = torch.cat((anchor.to(masks.dtype), masks))
        positions = torch.arange(start, start + size, device=x.device)
        for layer, kv in zip(self.layers, past, strict=True):
            x = layer(x, positions, kv)
        hidden = self.norm(x)[1 : 1 + count]
        return self.markov_head(functional.linear(hidden, self._head), hidden, summary, token)


def _targets(model: Inkling2DSparkModel) -> dict[str, torch.Tensor]:
    """Where each tensor of the file goes."""
    head, inner = model.markov_head, model.config.intermediate_size
    found: dict[str, torch.Tensor] = {
        "fuse_weight": model.fuse_weight,
        "mask_embed": model.mask_embed,
        "norm.weight": model.norm.weight,
        "markov_head.markov_w1.weight": head.markov_w1,
        "markov_head.rnn_proj.weight": head.rnn_weight,
        "markov_head.rnn_proj.bias": head.rnn_bias,
        "markov_head.hidden_out.weight": head.out_weight,
        "markov_head.hidden_out.bias": head.out_bias,
        "markov_head.dflare_norm.weight": head.dflare_norm.weight,
    }
    for index, module in enumerate(model.layers):
        layer = cast("_DraftLayer", module)
        attention, prefix = layer.self_attn, f"layers.{index}"
        for name in ("input_layernorm", "post_attention_layernorm", "dflare_norm"):
            found[f"{prefix}.{name}.weight"] = getattr(layer, name).weight
        for name in ("q_proj", "k_proj", "v_proj", "k_proj_ctx", "v_proj_ctx", "o_proj"):
            found[f"{prefix}.self_attn.{name}.weight"] = getattr(attention, name).weight
        for name in ("q_norm", "k_norm", "k_norm_ctx"):
            found[f"{prefix}.self_attn.{name}.weight"] = getattr(attention, name).weight
        both = layer.mlp.gate_up_proj.weight
        found[f"{prefix}.mlp.gate_proj.weight"] = both[:inner]
        found[f"{prefix}.mlp.up_proj.weight"] = both[inner:]
        found[f"{prefix}.mlp.down_proj.weight"] = layer.mlp.down_proj.weight
    return found


def load_dspark_model(
    directory: str | Path,
    config: Inkling2DSparkConfig,
    *,
    ops: OpsBackend,
    dtype: DType,
    device: torch.device | str | None = None,
) -> Inkling2DSparkModel:
    """Build the draft and read its weights; :meth:`Inkling2DSparkModel.attach_head` comes next.

    Raises:
        ModelLoadError: If a tensor is missing, unknown or of another shape.
    """
    path = Path(directory) / DRAFT_FILE
    model = Inkling2DSparkModel(config, ops=ops, dtype=dtype, device=device)
    targets = _targets(model)
    with SafetensorsFile(path) as file, torch.no_grad():
        stored = file.tensors
        wrong = sorted(set(targets) ^ set(stored)) or sorted(
            name for name, ref in stored.items() if tuple(ref.shape) != tuple(targets[name].shape)
        )
        if wrong:
            raise ModelLoadError(
                f"{path}: not the draft config.json describes: {', '.join(wrong[:6])}",
                context={"tensors": wrong},
            )
        for name, ref in stored.items():
            targets[name].copy_(_tensor(file, name, cast("torch.dtype", ref.dtype.torch_dtype)))
    return model.eval()


def _tensor(file: SafetensorsFile, name: str, dtype: torch.dtype) -> torch.Tensor:
    """A copy, so that no view of the mapped file is left when it is closed."""
    data = torch.frombuffer(bytearray(file.read(name)), dtype=dtype)
    return data.view(file.tensors[name].shape)


def describe_dspark_bytes(config: Inkling2DSparkConfig, *, head_rows: int, dtype: DType) -> int:
    """Device bytes of the draft's weights, the folded head included."""
    hidden, dim, rank = config.hidden_size, config.head_dim, config.markov_rank
    width, kv_width = config.num_attention_heads * dim, config.num_key_value_heads * dim
    layer = hidden * (2 * width + 4 * kv_width + 3 * config.intermediate_size + 3) + 3 * dim
    head = config.vocab_rows * rank + 3 * rank * (2 * rank + 2 * hidden + 1)
    head += hidden * (rank + 2) + head_rows * (rank + 1)
    taps = (config.num_hidden_layers + 1) * len(config.target_layer_ids)
    return dtype.nbytes(config.num_hidden_layers * layer + head + taps + 2 * hidden)


def describe_dspark_kv_bytes_per_token(config: Inkling2DSparkConfig, *, dtype: DType) -> int:
    """Device bytes of the draft's context for one token, before any window cuts it."""
    per_layer = 2 * config.num_key_value_heads * config.head_dim
    return dtype.nbytes(config.num_hidden_layers * per_layer)
