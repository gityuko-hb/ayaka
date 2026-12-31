"""Inkling 2 Loop: a sparse mixture-of-experts decoder whose middle layers run several times.

The forward pass is the fixed schedule of :meth:`~ayaka.configs.inkling.InklingConfig.schedule`: a
prelude, ``loop_passes`` passes over the core with the same modules, and a coda. Two things carry
information besides the stream itself:

* **Block states.** The stream is cut into blocks of ``block_layers`` layers. A layer does not read
  the running sum but a learned mix of the completed blocks and the current partial one
  (:func:`~ayaka.models._inkling_layers.residual_attention`), with one query for a sliding-window
  layer, three (query, key and value inputs) for a full-attention one, and one for the experts.
* **Messages.** Every pass over the core restarts from the stream and the blocks the prelude left,
  not from the end of the pass before. What a pass learned reaches the next one only as messages:
  for each core layer, four learned queries read the blocks the previous pass completed, and a gate
  merges each answer into the query, key, value and expert inputs.

Weights belong to a layer id, caches to a cache id: one module per decoder layer, and one set of
keys, values and convolution states per *run*. :meth:`Inkling2LoopForConditionalGeneration.kv_specs`
and :meth:`~Inkling2LoopForConditionalGeneration.state_spec` therefore speak of runs, and nothing
else in the engine has to know that the model loops.

Images go through :class:`~ayaka.models._vision_inkling2.Inkling2VisionTower`, which reads its own
weights, and take the place of the embeddings of their placeholder tokens. The bundled draft model
of the checkpoint is not implemented; its tensors are ignored.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, Final

import torch
from torch import nn
from torch.nn import functional

from ayaka.core.errors import ModelLoadError
from ayaka.kvcache.storage.spec import (
    KVGroup,
    KVSpec,
    RecurrentStateGroup,
    RecurrentStateSpec,
)
from ayaka.layers.embedding.token import TokenEmbedding
from ayaka.memory.packed_experts import PackedExpertCache, split_slots
from ayaka.memory.placement import WeightAccess, WeightRole, WeightSlice, WeightUnit
from ayaka.models._inkling_layers import (
    InklingAttention,
    InklingRun,
    InklingStep,
    MessageGate,
    RMSScale,
    ShortConv,
    conv_channels,
    fused_layer_ops,
    residual_attention,
)
from ayaka.models._inkling_moe import InklingExperts, InklingMoE
from ayaka.models._vision_common import VisionLifecycle
from ayaka.models._vision_inkling2 import Inkling2VisionTower
from ayaka.models.base import CausalLM
from ayaka.ops.kvcache import RAW_CODEC
from ayaka.utils.dtypes import DType
from ayaka.weights.mapping import WeightMapping
from ayaka.weights.modelopt import MXFP8, NVFP4, check_mxfp8_scales, check_nvfp4_scales
from ayaka.weights.spec import TensorSpec

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from ayaka.configs.inkling import InklingConfig
    from ayaka.configs.model import ModelConfig
    from ayaka.core.multimodal import ImageInput
    from ayaka.core.types import KVLayoutKind
    from ayaka.layers.context import ForwardContext
    from ayaka.ops.backend import OpsBackend
    from ayaka.weights.quant import QuantFormat
    from ayaka.weights.quant_plan import QuantPlan

__all__ = ["Inkling2LoopForConditionalGeneration"]

_LAYER: Final = r"model\.llm\.layers\.(\d+)\."
_RENAMES: Final = (
    (r"model\.llm\.embed\.weight", r"embed_tokens.weight"),
    (r"model\.llm\.(embed_norm|norm)\.weight", r"\1.weight"),
    (r"model\.llm\.unembed\.weight", r"lm_head"),
    (r"model\.llm\.attn_res\.(attn_queries|mlp_queries)\.(\d+)", r"\1.\2"),
    (r"model\.llm\.attn_res\.output_query", r"output_query"),
    (r"model\.llm\.middle_cycle_cross_pass_queries", r"message_queries"),
    (r"model\.llm\.middle_cycle_cross_pass_kv_queries", r"message_kv_queries"),
    (_LAYER + r"(attn_norm|[qkv]_input_norm|mlp_norm)\.weight", r"layers.\1.\2.weight"),
    (_LAYER + r"(attn|mlp)_sconv\.weight", r"layers.\1.\2_conv.weight"),
    (_LAYER + r"attn\.([kv])_sconv\.(weight|static_w|weight_proj)", r"layers.\1.attn.\2_conv.\3"),
    (_LAYER + r"attn\.wq_du\.weight", r"layers.\1.attn.q_proj.weight"),
    (_LAYER + r"attn\.w([kv])_dv\.weight", r"layers.\1.attn.\2_proj.weight"),
    (_LAYER + r"attn\.wr_du\.weight", r"layers.\1.attn.rel_proj.weight"),
    (_LAYER + r"attn\.wo_ud\.weight", r"layers.\1.attn.o_proj.weight"),
    (_LAYER + r"attn\.gate_attn\.weight", r"layers.\1.attn.gate_proj.weight"),
    (_LAYER + r"attn\.attn_sink_proj\.weight", r"layers.\1.attn.sink_proj.weight"),
    (_LAYER + r"attn\.q_l2_clip\.scale", r"layers.\1.attn.q_scale"),
    (_LAYER + r"attn\.rel_l2_clip\.scale", r"layers.\1.attn.rel_scale"),
    (_LAYER + r"attn\.rel_logits_proj\.proj", r"layers.\1.attn.rel_profile"),
    (
        _LAYER + r"controllers\.(attn|k|v|mlp)\.(down|gain|forget)_weight",
        r"layers.\1.gates.\2.\3_weight",
    ),
    (_LAYER + r"mlp\.gate\.(weight|bias)", r"layers.\1.mlp.gate_\2"),
    *(
        (
            _LAYER + rf"mlp\.experts\.{stored}_weight{suffix}",
            rf"layers.\1.mlp.experts.{ours}.{part}",
        )
        for stored, ours in (("w13", "gate_up"), ("w2", "down"))
        for suffix, part in (
            ("", "weight"),
            ("_scale", "scale"),
            ("_amax", "amax"),
            ("_outer_scale_denominator", "denominator"),
        )
    ),
)
#: The vision tower, which loads its own weights, and the DSpark draft model.
_IGNORED: Final = (r"model\.visual\..*", r"(model\.)?mtp\..*")

#: Rows of the output head multiplied at a time, so its float32 copy stays small.
_HEAD_ROWS: Final = 16384
#: The gates of a core layer, in the order of the four messages.
_STREAMS: Final = ("attn", "k", "v", "mlp")
_HELD: Final = {
    torch.uint8: DType.UINT8,
    torch.float8_e4m3fn: DType.FP8_E4M3,
    torch.float32: DType.FP32,
}


class _InklingLayer(nn.Module):
    """The weights of one decoder layer. :meth:`forward` is one run of it."""

    def __init__(
        self,
        config: ModelConfig,
        inkling: InklingConfig,
        layer_id: int,
        formats: tuple[QuantFormat | None, QuantFormat | None],
        *,
        ops: OpsBackend,
        dtype: torch.dtype,
        device: torch.device | str | None,
    ) -> None:
        super().__init__()
        hidden = config.hidden_size
        self.local = config.layer_types[layer_id] == "sliding_attention"
        self.starts_block = layer_id % inkling.block_layers == 0
        self._fused = fused = fused_layer_ops(ops)

        def norm() -> RMSScale:
            return RMSScale(hidden, config.norm_eps, dtype=dtype, device=device, fused=fused)

        def conv(first_channel: int) -> ShortConv:
            return ShortConv(
                hidden,
                inkling.conv_kernel_size,
                first_channel,
                dtype=dtype,
                device=device,
                fused=fused,
            )

        self.attn = InklingAttention(
            config, inkling, local=self.local, ops=ops, dtype=dtype, device=device
        )
        if self.local:
            self.attn_norm = norm()
        else:
            self.q_input_norm, self.k_input_norm, self.v_input_norm = norm(), norm(), norm()
        self.mlp_norm = norm()
        self.mlp = InklingMoE(
            config,
            inkling,
            layer_id,
            formats,
            dtype=dtype,
            device=device,
            use_cuda_kernels="cuda" in ops.providers.values(),
        )
        output_channels = conv_channels(config, inkling) - 2 * hidden
        self.attn_conv, self.mlp_conv = conv(output_channels), conv(output_channels + hidden)
        self.gates: nn.ModuleDict | None = None
        if layer_id in inkling.loop_layers:
            self.gates = nn.ModuleDict(
                {
                    stream: MessageGate(
                        hidden,
                        inkling.loop_gate_rank,
                        config.norm_eps,
                        dtype=dtype,
                        device=device,
                        fused=fused,
                    )
                    for stream in _STREAMS
                }
            )

    def forward(
        self,
        x: torch.Tensor,
        blocks: Sequence[torch.Tensor],
        attn_query: torch.Tensor | None,
        mlp_query: torch.Tensor,
        messages: torch.Tensor | None,
        run: InklingRun,
    ) -> torch.Tensor:
        """Run the layer once.

        Args:
            x: ``[N, H]`` the partial block.
            blocks: The completed blocks before it.
            attn_query: ``[1 or 3, H]`` residual-attention queries, or ``None`` for layer 0, which
                has nothing to mix.
            mlp_query: ``[1, H]``.
            messages: ``[N, 4, H]`` from the previous pass, or ``None`` in the first one.
            run: The caches of this run.

        Returns:
            ``[N, H]`` the next partial block. When the layer starts a block, ``x`` itself is the
            block that just ended and the result does not contain it.
        """
        dtype = x.dtype
        mixed = x[:, None]
        if attn_query is not None:
            mixed = residual_attention(attn_query, (*blocks, x), fused=self._fused)
        inputs = [mixed[:, min(index, mixed.shape[1] - 1)] for index in range(3)]
        if messages is not None:
            inputs = [self._merge(i, value, messages) for i, value in enumerate(inputs)]
        if self.local:
            # One norm, and without messages one input: do not compute it three times.
            q_in = self.attn_norm(inputs[0])
            same = messages is None
            k_in = q_in if same else self.attn_norm(inputs[1])
            v_in = q_in if same else self.attn_norm(inputs[2])
        else:
            q_in = self.q_input_norm(inputs[0])
            k_in = self.k_input_norm(inputs[1])
            v_in = self.v_input_norm(inputs[2])
        attended, tails, ring = self.attn(q_in, k_in, v_in, run)
        attended, tail = self.attn_conv(attended, run)
        if tail is not None:
            tails.append(tail)

        partial = attended.float()
        if self.starts_block:
            blocks = (*blocks, x)
        else:
            partial = x.float() + partial
        mlp_in = residual_attention(mlp_query, (*blocks, partial), fused=self._fused)[:, 0]
        if messages is not None:
            mlp_in = self._merge(3, mlp_in, messages)
        routed, tail = self.mlp_conv(self.mlp(self.mlp_norm(mlp_in)), run)
        if tail is not None:
            tails.append(tail)
        run.snapshot(tails, ring)
        return (partial + routed).to(dtype)

    def _merge(self, stream: int, value: torch.Tensor, messages: torch.Tensor) -> torch.Tensor:
        if self.gates is None:
            raise ValueError("only a looped layer takes messages")
        return self.gates[_STREAMS[stream]](value, messages[:, stream])


class Inkling2LoopForConditionalGeneration(CausalLM):
    """The model of ``inkling2_loop`` checkpoints, such as Inkling 2 Mini."""

    checkpoint_renames: ClassVar[tuple[tuple[str, str], ...]] = _RENAMES
    quantizable: ClassVar[bool] = True
    supported_quants: ClassVar[tuple[str, ...]] = ("modelopt",)
    per_module_quant: ClassVar[bool] = True
    graph_by_default: ClassVar[bool] = False

    def __init__(
        self,
        config: ModelConfig,
        *,
        ops: OpsBackend,
        dtype: DType,
        device: torch.device | str | None = None,
        quant: QuantFormat | None = None,
        quant_plan: QuantPlan | None = None,
    ) -> None:
        super().__init__(
            config, ops=ops, dtype=dtype, device=device, quant=quant, quant_plan=quant_plan
        )
        inkling = config.inkling
        if inkling is None or config.final_logit_softcapping is None:
            raise ModelLoadError(
                f"{config.architecture} needs the Inkling fields of its config.json",
                context={"architecture": config.architecture},
            )
        if dtype is DType.FP16:
            raise ModelLoadError(
                "Inkling 2 runs in bf16 or fp32: its weights are bf16, whose range fp16 lacks",
                context={"dtype": dtype.label},
            )
        self.inkling: InklingConfig = inkling
        self.schedule = inkling.schedule(config.num_layers)
        self._softcap = config.final_logit_softcapping
        torch_dtype = dtype.torch_dtype
        hidden = config.hidden_size

        def fp32(*shape: int) -> nn.Parameter:
            return nn.Parameter(
                torch.empty(shape, dtype=torch.float32, device=device), requires_grad=False
            )

        def layer_formats(layer_id: int) -> tuple[QuantFormat | None, QuantFormat | None]:
            prefix = f"layers.{layer_id}.mlp.experts"
            plan = self.quant_plan
            return plan.format_for(f"{prefix}.gate_up"), plan.format_for(f"{prefix}.down")

        self.embed_tokens = TokenEmbedding(
            inkling.padded_vocab_size, hidden, ops=ops, dtype=torch_dtype, device=device
        )
        self._fused = fused = fused_layer_ops(ops)
        self.embed_norm = RMSScale(
            hidden, config.norm_eps, dtype=torch_dtype, device=device, fused=fused
        )
        self._vision = VisionLifecycle(
            Inkling2VisionTower(config, dtype=torch_dtype, device="meta")
            if config.has_vision
            else None,
            config.vision_spec,
            dtype=torch_dtype,
            device_fn=lambda: self.embed_tokens.weight.device,
        )
        self.layers = nn.ModuleList(
            _InklingLayer(
                config,
                inkling,
                layer_id,
                layer_formats(layer_id),
                ops=ops,
                dtype=torch_dtype,
                device=device,
            )
            for layer_id in range(config.num_layers)
        )
        # Layer 0 has no blocks to mix, so attention query ``i`` belongs to layer ``i + 1``.
        self.attn_queries = nn.ParameterList(
            fp32(hidden) if kind == "sliding_attention" else fp32(3, hidden)
            for kind in config.layer_types[1:]
        )
        self.mlp_queries = nn.ParameterList(fp32(hidden) for _ in range(config.num_layers))
        self.output_query = fp32(hidden)
        # Two rows per core layer: (query, experts) and (key, value).
        self.message_queries = fp32(2 * len(inkling.loop_layers), hidden)
        self.message_kv_queries = fp32(2 * len(inkling.loop_layers), hidden)
        self.norm = RMSScale(hidden, config.norm_eps, dtype=torch_dtype, device=device, fused=fused)
        self.lm_head = nn.Parameter(
            torch.empty(config.vocab_size, hidden, dtype=torch_dtype, device=device),
            requires_grad=False,
        )

    # -- load time ---------------------------------------------------------------------------

    @classmethod
    def weight_mapping(cls, config: ModelConfig) -> WeightMapping:
        del config
        return WeightMapping(renames=cls.checkpoint_renames, ignore=_IGNORED)

    def checkpoint_specs(self) -> list[TensorSpec]:
        """The parameters as stored: packed experts in their own dtypes, the head with padding."""
        specs: list[TensorSpec] = []
        for name, parameter in self.named_parameters():
            shape = tuple(parameter.shape)
            if name == "lm_head":
                shape = (self.inkling.padded_vocab_size, shape[1])
            held = _HELD.get(parameter.dtype, self.compute_dtype)
            specs.append(TensorSpec(name, shape, held))
        return specs

    def load_weight(self, name: str, tensor: torch.Tensor) -> None:
        if name == "lm_head" and tensor.shape[0] == self.inkling.padded_vocab_size:
            tensor = tensor[: self.config.vocab_size]
        super().load_weight(name, tensor)

    def write_rows(self, name: str, start: int, tensor: torch.Tensor) -> None:
        """Drop padded rows of ``lm_head`` when the stripe loader streams it in pieces."""
        if name == "lm_head":
            vocab = self.config.vocab_size
            if start >= vocab:
                return
            rows = tensor.reshape(-1, *self.get_parameter(name).shape[1:])
            if start + int(rows.shape[0]) > vocab:
                tensor = rows[: vocab - start]
        super().write_rows(name, start, tensor)

    def finalize_weights(self) -> None:
        """Check the quantization scales the checkpoint brought.

        Experts that stay in the checkpoint file are checked when a step first reads them.
        """
        super().finalize_weights()
        store = self.weight_store
        in_file: dict[str, tuple[int, int]] = {}
        for layer_id, moe in enumerate(self._moe_blocks()):
            experts = moe.experts
            experts.gate_up.check(f"layers.{layer_id}.mlp.experts.w13_weight")
            experts.down.check(f"layers.{layer_id}.mlp.experts.w2_weight")
            if store is None or not any(
                matrix.format is not None and matrix.scale.is_meta
                for matrix in (experts.gate_up, experts.down)
            ):
                continue
            for expert in range(self.config.num_experts):
                unit = f"layers.{layer_id}.mlp.experts.{expert}"
                views = store.resident_views(unit)
                if views is None:
                    in_file[unit] = (layer_id, expert)
                else:
                    self._check_expert(layer_id, experts, expert, views)
        if store is not None and in_file:
            blocks = [moe.experts for moe in self._moe_blocks()]

            def check(unit: str, views: tuple[torch.Tensor, ...]) -> None:
                if unit in in_file:
                    layer_id, expert = in_file[unit]
                    self._check_expert(layer_id, blocks[layer_id], expert, views)

            store.check_file_units(check)

    @staticmethod
    def _check_expert(
        layer_id: int, experts: InklingExperts, expert: int, views: tuple[torch.Tensor, ...]
    ) -> None:
        """Refuse corrupt scales among the stored matrices of one placed expert."""
        split = len(experts.gate_up.paged_tensors())
        for name, matrix, scale_at in (
            (f"layers.{layer_id}.mlp.experts.w13_weight", experts.gate_up, 1),
            (f"layers.{layer_id}.mlp.experts.w2_weight", experts.down, split + 1),
        ):
            if matrix.format is None or not matrix.scale.is_meta:
                continue
            if matrix.format == NVFP4:
                amax = matrix.amax[expert : expert + 1]
                check_nvfp4_scales(name, views[scale_at], amax, matrix.denominator)
            elif matrix.format == MXFP8:
                check_mxfp8_scales(name, views[scale_at])

    def _moe_blocks(self) -> list[InklingMoE]:
        return [module for module in self.modules() if isinstance(module, InklingMoE)]

    # -- weight placement --------------------------------------------------------------------

    def weight_roles(self) -> dict[str, WeightRole]:
        """Declare semantic :class:`WeightRole` per Inkling 2 parameter group."""
        roles: dict[str, WeightRole] = {
            "embed_tokens": WeightRole.EMBED,
            "lm_head": WeightRole.LM_HEAD,
        }
        for layer_id in range(self.config.num_layers):
            prefix = f"layers.{layer_id}"
            for proj in (
                "q_proj",
                "k_proj",
                "v_proj",
                "rel_proj",
                "sink_proj",
                "gate_proj",
                "o_proj",
            ):
                roles[f"{prefix}.attn.{proj}"] = WeightRole.ATTN
            roles[f"{prefix}.mlp.experts"] = WeightRole.EXPERT
        if self._vision.has_tower:
            roles["visual"] = WeightRole.VISION
        return roles

    def weight_units(self) -> tuple[WeightUnit, ...]:
        """Expose routed NVFP4/MXFP8 experts and host-friendly embeddings for 3-tier placement."""
        parameters: dict[str, torch.Tensor] = dict(self.named_parameters())
        units: list[WeightUnit] = []
        covered: set[str] = set()

        for layer_id, moe in enumerate(self._moe_blocks()):
            num_e = self.config.num_experts
            gu_prefix = f"layers.{layer_id}.mlp.experts.gate_up"
            dn_prefix = f"layers.{layer_id}.mlp.experts.down"
            paged_names: list[str] = [f"{gu_prefix}.weight"]
            if moe.experts.gate_up.format is not None:
                paged_names.append(f"{gu_prefix}.scale")
            paged_names.append(f"{dn_prefix}.weight")
            if moe.experts.down.format is not None:
                paged_names.append(f"{dn_prefix}.scale")
            if not all(name in parameters for name in paged_names):
                continue
            per_expert_bytes = [
                (parameters[name].numel() // num_e) * parameters[name].element_size()
                for name in paged_names
            ]
            covered.update(paged_names)
            for expert in range(num_e):
                slices = tuple(
                    WeightSlice(name, expert, 1, nbytes)
                    for name, nbytes in zip(paged_names, per_expert_bytes, strict=True)
                )
                units.append(
                    WeightUnit(
                        f"layers.{layer_id}.mlp.experts.{expert}",
                        WeightAccess.ROUTED,
                        slices,
                        layer=layer_id,
                        index=expert,
                        pooled=True,
                    )
                )

        if "embed_tokens.weight" in parameters:
            emb = parameters["embed_tokens.weight"]
            emb_rows = int(emb.shape[0])
            emb_bytes = emb.numel() * emb.element_size()
            units.append(
                WeightUnit(
                    "embed_tokens",
                    WeightAccess.ROWS,
                    (WeightSlice("embed_tokens.weight", 0, emb_rows, emb_bytes),),
                    layer=0,
                )
            )
            covered.add("embed_tokens.weight")

        for name, tensor in parameters.items():
            if name in covered:
                continue
            rows = int(tensor.shape[0]) if tensor.ndim > 0 else 1
            nbytes = tensor.numel() * tensor.element_size()
            units.append(
                WeightUnit(name, WeightAccess.ALWAYS, (WeightSlice(name, 0, rows, nbytes),))
            )
        return tuple(units)

    # -- expert paging -----------------------------------------------------------------------

    def host_weight_parameters(self) -> tuple[nn.Parameter, ...]:
        return tuple(p for moe in self._moe_blocks() for p in moe.experts.paged_tensors())

    def _expert_slots(self, slots: int) -> dict[int, int]:
        sizes: dict[int, int] = {}
        for moe in self._moe_blocks():
            size = moe.experts.expert_bytes()
            sizes[size] = sizes.get(size, 0) + 1
        return split_slots(slots, sizes)

    def expert_cache_bytes(self, slots: int) -> int:
        return sum(size * count for size, count in self._expert_slots(slots).items())

    def attach_expert_cache(self, slots: int, device: torch.device | str) -> PackedExpertCache:
        cache = PackedExpertCache(
            self._expert_slots(slots), device, layer_order=[run.layer_id for run in self.schedule]
        )
        for moe in self._moe_blocks():
            moe.experts.attach_cache(cache)
        return cache

    # -- caches ------------------------------------------------------------------------------

    def kv_specs(
        self,
        *,
        block_size: int,
        layout: KVLayoutKind,
        codec: str = RAW_CODEC,
        kv_scale: float = 1.0,
    ) -> tuple[KVGroup, ...]:
        """Paged keys and values for the full-attention runs only, by cache id."""
        runs = self._runs(local=False)
        if not runs:
            raise ModelLoadError("Inkling 2 without a full-attention layer is not supported")
        spec = KVSpec(
            num_layers=len(runs),
            num_kv_heads=self.config.num_kv_heads,
            head_dim=self.config.head_dim,
            block_size=block_size,
            dtype=self.compute_dtype,
            layout=layout,
            codec=codec,
            kv_scale=kv_scale,
        )
        return (KVGroup(runs, spec),)

    def state_spec(self) -> RecurrentStateGroup:
        """Convolution states of every run, and the attention window of the sliding-window ones."""
        local, full = self._runs(local=True), self._runs(local=False)
        window = self.config.sliding_window
        if window is None:
            raise ModelLoadError("Inkling 2 needs a sliding window")
        spec = RecurrentStateSpec(
            num_layers=len(local) + len(full),
            num_v_heads=2 * self.inkling.local_num_kv_heads,
            key_head_dim=window,
            value_head_dim=self.inkling.local_head_dim,
            conv_dim=conv_channels(self.config, self.inkling),
            conv_kernel_size=self.inkling.conv_kernel_size - 1,
            state_dtype=self.compute_dtype,
            conv_dtype=self.compute_dtype,
            matrix_layers=len(local),
            ring=True,
        )
        return RecurrentStateGroup((*local, *full), spec)

    def _runs(self, *, local: bool) -> tuple[int, ...]:
        """The cache ids of the sliding-window or of the full-attention runs."""
        wanted = "sliding_attention" if local else "full_attention"
        kinds = self.config.layer_types
        return tuple(sorted(run.cache_id for run in self.schedule if kinds[run.layer_id] == wanted))

    # -- run time ----------------------------------------------------------------------------

    def forward(self, token_ids: torch.Tensor, context: ForwardContext) -> torch.Tensor:
        given = context.input_embeds
        x = self.embed_input_ids(token_ids) if given is None else given
        if x.shape[0] == 0:
            return x
        step = InklingStep.read(context)
        blocks: list[torch.Tensor] = []
        prelude: tuple[torch.Tensor, list[torch.Tensor]] = (x, blocks)
        bank: tuple[torch.Tensor, ...] = ()
        sink = context.feature_sink
        for run, layer_id, pass_id, cache_id in self.schedule:
            if layer_id == self.inkling.loop_start:
                if pass_id == 0:
                    prelude = (x, list(blocks))
                else:
                    # The blocks this pass completed, without the one it inherited from the
                    # prelude, and its last partial block.
                    bank = (*blocks[len(prelude[1]) + 1 :], x)
                    x, blocks = prelude[0], list(prelude[1])
            if sink is not None:
                sink.record_state(run, x)
            layer = self.layers[layer_id]
            attn_query = self.attn_queries[layer_id - 1] if layer_id else None
            messages = None
            if pass_id:
                query = self._message_query(layer_id)
                messages = residual_attention(query, bank, fused=self._fused)
            after = layer(
                x,
                blocks,
                None if attn_query is None else attn_query.view(-1, x.shape[1]),
                self.mlp_queries[layer_id].view(1, -1),
                messages,
                InklingRun.of(step, cache_id, self.ops),
            )
            if layer.starts_block:
                blocks.append(x)
            x = after
        query = self.output_query.view(1, -1)
        out = self.norm(residual_attention(query, (*blocks, x), fused=self._fused)[:, 0])
        if sink is not None:
            sink.record_state(len(self.schedule), out)
        return out

    def _message_query(self, layer_id: int) -> torch.Tensor:
        """``[4, H]``: the query, key, value and expert queries of a core layer."""
        row = 2 * (layer_id - self.inkling.loop_start)
        q, mlp = self.message_queries[row], self.message_queries[row + 1]
        return torch.stack((q, *self.message_kv_queries[row : row + 2], mlp))

    def compute_logits(self, hidden_rows: torch.Tensor) -> torch.Tensor:
        """Softcapped float32 logits: the checkpoint asks for a float32 output of the bf16 head."""
        rows = hidden_rows.float()
        parts = [
            functional.linear(
                rows,
                self.lm_head[first : first + _HEAD_ROWS].to(
                    device=rows.device, dtype=torch.float32, non_blocking=True
                ),
            )
            for first in range(0, len(self.lm_head), _HEAD_ROWS)
        ]
        return torch.tanh(torch.cat(parts, dim=-1) / self._softcap) * self._softcap

    def plain_head_weight(self) -> torch.Tensor | None:
        return self.lm_head

    def plain_head_softcap(self) -> float | None:
        return self._softcap

    def embed_input_ids(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Normalized token embeddings; image features go beside them as the tower gives them."""
        return self.embed_norm(self.embed_tokens(token_ids))

    # -- images ------------------------------------------------------------------------------

    def has_vision_tower(self) -> bool:
        return self._vision.has_tower

    def vision_loaded(self) -> bool:
        return self._vision.is_loaded

    def vision_weight_bytes(self) -> int:
        return self._vision.weight_bytes()

    def vision_activation_bytes(self) -> int:
        return self._vision.activation_bytes()

    def attach_vision_source(self, directory: Path, *, lazy: bool) -> None:
        self._vision.attach(directory, lazy=lazy)

    def ensure_vision_loaded(self) -> None:
        self._vision.ensure_loaded()

    def release_vision(self) -> None:
        self._vision.release()

    def encode_images(self, images: Sequence[ImageInput]) -> tuple[torch.Tensor, ...]:
        return self._vision.encode(images)
