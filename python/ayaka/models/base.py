"""The contract of a decoder-only language model, and what a model owns of its checkpoint.

A model is a :class:`torch.nn.Module` built from a
:class:`~ayaka.configs.model.ModelConfig` and the ops backend it will call. It
has two jobs at run time and two at load time::

    run time    forward(token_ids, context)  -> hidden states of every row of the step
                compute_logits(hidden_rows)  -> logits of the rows that will be sampled
    load time   weight_mapping(config)       -> checkpoint tensor names -> parameter names
                checkpoint_specs()           -> the parameters, in the layout the checkpoint stores
                load_weight(name, tensor)    -> write one checkpoint tensor into its parameter

Where a checkpoint's layout is turned into the model's
----------------------------------------------------------------

``ayaka.weights`` describes tensors and renames them
(:class:`~ayaka.weights.mapping.WeightMapping` only renames and ignores) and
``ayaka.model_loader`` streams the bytes. Neither knows what a parameter is
*for*, so the model owns every change of layout between the two:

* **Names**: :meth:`CausalLM.weight_mapping`.
* **Transposition**: GPT-2 stores its projections as Hugging Face ``Conv1D``
  weights, ``[in, out]``, where a :class:`~ayaka.layers.linear.Linear` is
  ``[out, in]``. A model lists those parameters in :attr:`CausalLM.stored_transposed`;
  :meth:`CausalLM.checkpoint_specs` then reports the stored (transposed) shape, so a
  checkpoint with the wrong shape is caught by ``bind`` before a byte is read,
  and :meth:`CausalLM.load_weight` transposes while it copies.
* **Quantization**: a :class:`~ayaka.layers.linear.Linear` built with an 8-bit method
  holds an 8-bit ``weight`` and a ``weight_scale``. Its method
  (:class:`~ayaka.layers.quantization.method.QuantMethod`) says what the checkpoint stores
  for each of them, also for one part of a fused parameter, and how a stored tensor fills
  its rows; :meth:`CausalLM.checkpoint_specs` and :meth:`CausalLM.load_weight` ask it.
* **Fusion**: Llama stores ``q_proj``, ``k_proj`` and ``v_proj`` separately
  where the model has one ``qkv_proj``, and ``gate_proj`` and ``up_proj`` where
  it has ``gate_up_proj``. A model lists each fused parameter's parts, in the
  order they are stacked along the first dimension, in :meth:`CausalLM.stored_parts`.
  :meth:`CausalLM.checkpoint_specs` then reports the parts instead of the
  fused parameter, under names of their own (``layers.0.attn.q_proj.weight``),
  and :meth:`CausalLM.load_weight` copies each part into its rows.

The loader never reads a parameter's layout from anywhere but these methods.

Buffers that no checkpoint stores (the rotary table) are computed by
:meth:`CausalLM.initialize_buffers`, which the loader calls once the model has
memory.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, ClassVar

import torch
from torch import nn

from ayaka.core.errors import ModelLoadError, UnsupportedFeatureError
from ayaka.kvcache.storage.spec import KVGroup, KVSpec, LatentKVGroup, RecurrentStateGroup
from ayaka.ops.kvcache import RAW_CODEC
from ayaka.utils.dtypes import DType
from ayaka.weights.spec import TensorSpec

if TYPE_CHECKING:
    from collections.abc import Collection, Sequence
    from pathlib import Path

    from ayaka.configs.model import ModelConfig
    from ayaka.core.multimodal import ImageInput, ImageSpan
    from ayaka.core.types import KVLayoutKind
    from ayaka.layers.context import ForwardContext
    from ayaka.layers.embedding.pruned import PrunedHead, PrunedHeadDescriptor
    from ayaka.layers.quantization.method import QuantMethod
    from ayaka.memory.packed_experts import PackedExpertCache
    from ayaka.memory.placement import WeightRole, WeightUnit
    from ayaka.memory.weight_store import WeightStore
    from ayaka.ops.backend import OpsBackend
    from ayaka.weights.mapping import WeightMapping
    from ayaka.weights.quant import QuantFormat
    from ayaka.weights.quant_plan import QuantPlan

__all__ = ["CausalLM"]


class CausalLM(nn.Module, ABC):
    """A decoder-only transformer that maps token ids to hidden states and logits.

    Subclasses build their layers in ``__init__``, give every parameter the
    compute dtype and ``device``, and leave the parameters uninitialised: the
    model loader writes the values. Parameter names are the model's own; the
    checkpoint's names are translated to them by :meth:`weight_mapping`.

    A model never touches the KV cache or a block manager. Each attention
    layer reads its cache tensors from the :class:`~ayaka.layers.context.ForwardContext`
    by ``layer_id``, and the layer ids are the ones :meth:`kv_specs` reports.

    Args:
        config: The architecture, from ``config.json``.
        ops: The ops backend every layer calls.
        dtype: Compute dtype of the parameters and of the activations.
        device: Where the parameters live; ``"meta"`` builds a model with no memory
            behind it, which is how the loader starts.
        quant: The checkpoint's quantization recipe (``config.json``
            ``quantization_config``), or ``None`` for weights in a 16- or 32-bit float.

    Attributes:
        config: The architecture this model was built for.
        ops: The ops backend, also needed by whoever plans a step (``ops.attention.plan``).
        compute_dtype: The dtype given at construction.
        quant_format: The recipe given at construction.
        quant_method: The method its decoder linear layers are built with.
        stored_transposed: Full-match regular expressions of the names of the
            parameters whose checkpoint tensor is stored with its two dimensions
            swapped. Empty unless the architecture's checkpoints do that.
    """

    stored_transposed: ClassVar[tuple[str, ...]] = ()
    #: Whether the architecture builds its linear layers with :attr:`quant_method`; a model
    #: that does not refuses a quantized checkpoint instead of misreading it.
    quantizable: ClassVar[bool] = False
    #: Supported quantization producers when ``quantizable`` is True.
    supported_quants: ClassVar[tuple[str, ...]] = ("fp8", "compressed-tensors", "awq", "gptq")
    #: Whether the architecture's attention layers support SealKV compressed KV caches.
    supports_sealkv: ClassVar[bool] = True
    #: Whether the constructor takes a ``quant_plan``, so one checkpoint may keep some modules in
    #: 16 bit; otherwise every decoder linear layer has the same recipe.
    per_module_quant: ClassVar[bool] = False
    #: Whether decode steps are captured in CUDA graphs when the user did not say. ``False`` for an
    #: architecture whose graphs nobody has compared with eager steps on a GPU yet;
    #: ``--cuda-graph`` still captures them.
    graph_by_default: ClassVar[bool] = True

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
        super().__init__()
        from ayaka.layers.quantization.method import quant_method
        from ayaka.weights.quant_plan import QuantPlan as _QuantPlan

        effective_plan = quant_plan if quant_plan is not None else _QuantPlan.uniform(quant)
        for producer in effective_plan.producers:
            if not self.quantizable or producer not in self.supported_quants:
                label = quant.name if quant is not None else producer
                raise ModelLoadError(
                    f"{config.architecture} does not run quantized checkpoints "
                    f"({producer}, {label})",
                    context={"architecture": config.architecture, "quantization": label},
                )
        self.config = config
        self.ops = ops
        self.compute_dtype = dtype
        self.quant_format = quant if quant is not None else effective_plan.default
        self.quant_plan: QuantPlan = effective_plan
        self.quant_method: QuantMethod = quant_method(self.quant_format)
        self._parts: dict[str, tuple[str, int, int, int]] | None = None
        #: Owns the weights that a placement keeps off the device; ``None`` when there are none.
        self.weight_store: WeightStore | None = None
        #: Finds the greedy token without the whole head; ``None`` until :meth:`build_pruned_head`.
        self.pruned_head: PrunedHead | None = None

    def quant_method_for(self, module_name: str) -> QuantMethod:
        """Resolve the per-module :class:`QuantMethod` from :attr:`quant_plan`."""
        from ayaka.layers.quantization.method import quant_method

        return quant_method(self.quant_plan.format_for(module_name))

    def weight_roles(self) -> dict[str, WeightRole]:
        """Declare semantic :class:`WeightRole` per module for placement planning."""
        return {}

    def weight_units(self) -> tuple[WeightUnit, ...]:
        """Every parameter of the model as units to place, with how a step reads each.

        The units come from the kinds of module the model is built of, so a model made of the
        shared layers declares nothing itself; see :mod:`ayaka.models._weight_units`. A model
        overrides :meth:`every_token_modules` for a module whose use its kind does not tell.
        """
        from ayaka.models._weight_units import module_weight_units

        return module_weight_units(self)

    def every_token_modules(self) -> frozenset[str]:
        """Names of gated MLPs that stay where the attention is, such as a shared expert's."""
        return frozenset()

    def host_weight_parameters(self) -> tuple[nn.Parameter, ...]:
        """Parameters that stay in host RAM when the experts are paged, for a model whose expert
        block is not a :class:`~ayaka.layers.ffn.moe.MoEBlock`. Empty otherwise."""
        return ()

    def expert_cache_bytes(self, slots: int) -> int:
        """Device bytes :meth:`attach_expert_cache` allocates for ``slots`` experts."""
        del slots
        return 0

    def attach_expert_cache(
        self, slots: int, device: torch.device | str
    ) -> PackedExpertCache | None:
        """Read the experts of :meth:`host_weight_parameters` through ``slots`` device slots;
        ``None`` when the model has none."""
        del slots, device
        return None

    def mtp_layers(self) -> tuple[nn.Module, ...]:
        """Return speculative multi-token-prediction layers owned by this model, if any."""
        return ()

    @classmethod
    @abstractmethod
    def weight_mapping(cls, config: ModelConfig) -> WeightMapping:
        """Return the rules that turn checkpoint tensor names into this model's parameter names.

        It depends on ``config`` because some tensors exist only for some
        configurations, such as an output head that is tied to the embedding.
        """

    @abstractmethod
    def forward(self, token_ids: torch.Tensor, context: ForwardContext) -> torch.Tensor:
        """Run every layer over the rows of one step.

        Args:
            token_ids: ``[N]`` int32 or int64 token ids, the rows of every request of the step
                in the request order of ``context``.
            context: The step's forward context. Models with position embeddings
                read ``context.positions``; attention layers read their cache from it.

        Returns:
            ``[N, hidden_size]`` hidden states after the final normalisation, in the
            compute dtype. Logits are a separate call so that a step samples only the
            rows it needs.
        """

    @abstractmethod
    def compute_logits(self, hidden_rows: torch.Tensor) -> torch.Tensor:
        """Project hidden states onto the vocabulary.

        Args:
            hidden_rows: ``[R, hidden_size]`` rows of :meth:`forward`, usually the last row of
                each request.

        Returns:
            ``[R, vocab_size]`` logits in the compute dtype.
        """

    def plain_head_weight(self) -> torch.Tensor | None:
        """The weight whose product with a hidden state (plus optional :meth:`plain_head_softcap`)
        is what :meth:`compute_logits` does.

        ``None``, the default, when the logits take anything else that breaks exact pruned lookup.
        """
        return None

    def plain_head_softcap(self) -> float | None:
        """Optional positive ``C`` for ``C * tanh(z / C)`` applied after :meth:`plain_head_weight`.

        Strict monotonicity preserves exact ``argmax`` and ``topk`` ordering in :class:`PrunedHead`.
        """
        return None

    def pruned_head_descriptor(self) -> PrunedHeadDescriptor | None:
        """Describe this model's output head for :class:`PrunedHead`, or ``None`` if unsupported.

        Defaults to wrapping :meth:`plain_head_weight` and :meth:`plain_head_softcap`; models
        with an :class:`~ayaka.layers.embedding.token.LMHead` override this to expose quantized
        heads (such as ``FP8_BLOCK128`` / ``FP8_CHANNEL``) as well.
        """
        weight = self.plain_head_weight()
        if weight is None:
            return None
        from ayaka.layers.embedding.pruned import PrunedHeadDescriptor

        return PrunedHeadDescriptor(weight=weight, logit_softcap=self.plain_head_softcap())

    def build_pruned_head(
        self,
        *,
        cache_dir: str | Path | None = None,
        host_head: bool = False,
    ) -> None:
        """Index the output head for pruned decoding. Call after the weights are loaded.

        Args:
            cache_dir: Optional directory for persistent disk caching of the 4-bit index.
            host_head: If ``True`` and the head is untied, offload the raw weight to pinned
                host RAM after indexing and serve Stage 5 over Zero-VRAM Host-UVA.

        Raises:
            ValueError: If the model has no indexable output head.
            BackendError: If the native kernels do not have the pruned head.
        """
        from ayaka.layers.embedding.pruned import PrunedHead

        descriptor = self.pruned_head_descriptor()
        if descriptor is None:
            raise ValueError(f"{self.config.architecture} has no output head to index")
        self.pruned_head = PrunedHead.from_descriptor(descriptor, cache_dir=cache_dir)
        if host_head and not self.config.tie_word_embeddings:
            self.pruned_head.offload_head_to_host()
            host_w = self.pruned_head.head_weight
            head_mod = getattr(self, "lm_head", None)
            if isinstance(head_mod, nn.Parameter):
                self.register_parameter("lm_head", nn.Parameter(host_w, requires_grad=False))
            elif head_mod is not None and isinstance(
                getattr(head_mod, "weight", None), nn.Parameter
            ):
                head_mod.weight = nn.Parameter(host_w, requires_grad=False)
                if self.pruned_head.head_scales is not None and isinstance(
                    getattr(head_mod, "weight_scale", None), nn.Parameter
                ):
                    head_mod.weight_scale = nn.Parameter(
                        self.pruned_head.head_scales, requires_grad=False
                    )
                if self.pruned_head.head_zeros is not None and isinstance(
                    getattr(head_mod, "weight_zero_point", None), nn.Parameter
                ):
                    head_mod.weight_zero_point = nn.Parameter(
                        self.pruned_head.head_zeros, requires_grad=False
                    )

    def tie_weights(self) -> None:
        """Make parameters that share a table the same object again.

        The loader calls this after it materialises a model built on the meta
        device, which gives each tied parameter a tensor of its own. A model
        with nothing tied leaves it as it is.
        """

    def initialize_buffers(self) -> None:
        """Compute the buffers no checkpoint stores, on the device the model now lives on.

        The loader calls this after it materialises a model built on the meta
        device, whose buffers then hold arbitrary memory. The default rebuilds
        the table of every :class:`~ayaka.layers.rope.RotaryEmbedding` in the model.
        """
        from ayaka.layers.rope import RotaryEmbedding

        for module in self.modules():
            if isinstance(module, RotaryEmbedding):
                module.reset_cache()

    def finalize_weights(self) -> None:
        """Prepare loaded weights for execution (e.g. W4A16 GPU repacking) outside CUDA graphs."""
        from ayaka.layers.linear import Linear

        for module in self.modules():
            if isinstance(module, Linear):
                module.finalize_weights()

    def stored_parts(self, name: str) -> tuple[tuple[str, int], ...]:
        """The checkpoint tensors that parameter ``name`` is fused from, with their rows.

        Each entry is ``(part name, rows)``; the parts are stacked along the
        first dimension in this order and their rows add up to the parameter's.
        The default is ``()``: the parameter is stored whole.
        """
        del name
        return ()

    def kv_specs(
        self,
        *,
        block_size: int,
        layout: KVLayoutKind,
        codec: str = RAW_CODEC,
        kv_scale: float = 1.0,
    ) -> tuple[KVGroup | LatentKVGroup, ...]:
        """Describe the KV or latent-KV cache this model needs, one group per geometry.

        The default is full attention in every layer: one group of all
        ``num_layers`` layers, ids ``0`` to ``num_layers - 1``, each with
        ``num_kv_heads`` heads of ``head_dim``. Models with sliding windows,
        mixed head widths, linear attention, or MLA override this.

        Args:
            block_size: Tokens per cache block, from the cache config.
            layout: The layout the ops backend reads fastest (``ops.kvcache.layout()``).
            codec: KV storage codec (``"raw"`` or ``"fp8_e4m3"``).
            kv_scale: Static dequantization scale for FP8 KV caches.
        """
        config = self.config
        spec = KVSpec(
            num_layers=config.num_layers,
            num_kv_heads=config.num_kv_heads,
            head_dim=config.head_dim,
            block_size=block_size,
            dtype=self.compute_dtype,
            layout=layout,
            codec=codec,
            kv_scale=kv_scale,
        )
        return (KVGroup(layer_ids=tuple(range(config.num_layers)), spec=spec),)

    def state_spec(self) -> RecurrentStateGroup | None:
        """Recurrent state group for hybrid linear-attention models, or ``None``."""
        return None

    def vision_weight_bytes(self) -> int:
        """Bytes held by vision tower and projector parameters, or 0 for text models."""
        return 0

    def vision_activation_bytes(self) -> int:
        """Estimated vision workspace activation bytes for one standard image, or 0."""
        return 0

    def has_vision_tower(self) -> bool:
        """Whether this model instance owns a multimodal vision tower."""
        return False

    def vision_loaded(self) -> bool:
        """Whether the vision tower parameters are materialized on the compute device."""
        return False

    def attach_vision_source(self, directory: Path, *, lazy: bool) -> None:
        """Bind ``directory`` for eager or lazy vision tower weight loading."""
        del directory, lazy

    def ensure_vision_loaded(self) -> None:
        """Materialize and load vision tower weights when lazily attached."""
        return None

    def release_vision(self) -> None:
        """Drop materialized vision tower tensors to free device memory."""
        return None

    def uses_bidirectional_vision(self) -> bool:
        """Whether sliding attention uses bidirectional intra-image masks during prefill."""
        return False

    def uses_multimodal_decode_offsets(self) -> bool:
        """Whether decode steps after image prompts need position delta offsets outside graphs."""
        return False

    def encode_images(self, images: Sequence[ImageInput]) -> tuple[torch.Tensor, ...]:
        """Encode validated images into language-model-space feature tensors."""
        del images
        raise UnsupportedFeatureError(f"{type(self).__name__} does not support image inputs")

    def embed_input_ids(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Compute initial token embeddings for multimodal prefill scatter."""
        del token_ids
        raise UnsupportedFeatureError(
            f"{type(self).__name__} does not expose input token embeddings"
        )

    def multimodal_position_ids(
        self,
        prompt_lengths: Sequence[int],
        spans: Sequence[Sequence[ImageSpan]],
        starts: Sequence[int],
        rows: Sequence[int],
        *,
        is_prefill: bool,
        device: torch.device,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Compute optional 3D multimodal RoPE positions and 1D decode position offsets."""
        del prompt_lengths, spans, starts, rows, is_prefill, device
        return None, None

    def adapt_checkpoint_specs(
        self, checkpoint_names: Collection[str], mapping: WeightMapping
    ) -> None:
        """Optional hook called before :meth:`checkpoint_specs` to select a stored layout."""
        del checkpoint_names, mapping

    def checkpoint_specs(self) -> list[TensorSpec]:
        """List every parameter as the checkpoint stores it.

        Names are parameter names (a tied parameter appears once, under the
        first name it is registered with), and a fused parameter is replaced by
        its parts (:meth:`stored_parts`). Shapes are the stored ones, so
        :meth:`~ayaka.weights.mapping.WeightMapping.bind` compares like with
        like: a parameter in :attr:`stored_transposed` is listed with its
        dimensions swapped, and a parameter of a quantized linear layer with the
        shape its method says is stored. The dtype is the one the parameter holds:
        the compute dtype, which any stored 16- or 32-bit float converts to, or the
        8-bit dtype of a quantized weight, which the checkpoint must store as is.
        """
        specs: list[TensorSpec] = []
        for name, parameter in self.named_parameters():
            parts = self.stored_parts(name)
            quantized = self._quantized_owner(name)
            if quantized is not None:
                method, local, in_features, out_features = quantized
                dtype = method.stored_dtype(local, self.compute_dtype)
                pieces = parts or ((name, out_features),)
                if parts:
                    method.part_rows(local, [rows for _, rows in parts])  # refuses a bad fusion
                specs.extend(
                    TensorSpec(part, method.stored_shape(local, rows, in_features), dtype)
                    for part, rows in pieces
                )
                continue
            if parts:
                tail = tuple(parameter.shape[1:])
                specs.extend(
                    TensorSpec(part, (rows, *tail), self.compute_dtype) for part, rows in parts
                )
                continue
            shape = tuple(parameter.shape)
            if self._is_stored_transposed(name):
                shape = tuple(reversed(shape))
            stored_dtype = DType.UINT8 if parameter.dtype == torch.uint8 else self.compute_dtype
            specs.append(TensorSpec(name, shape, stored_dtype))
        return specs

    def load_weight(self, name: str, tensor: torch.Tensor) -> None:
        """Copy one checkpoint tensor into the parameter ``name``, converting its dtype.

        Args:
            name: A name as listed by :meth:`checkpoint_specs`: a parameter, or a
                part of a fused one, which fills that part's rows.
            tensor: The tensor in the checkpoint's layout and dtype, on any device.

        Raises:
            ModelLoadError: If the tensor, once laid out for the parameter, does
                not have the parameter's shape. ``bind`` rules this out for a
                checkpoint it accepted; this is the guard for a direct call.
        """
        target = self._part_target(name)
        fused_name = name if target is None else target[0]
        quantized = self._quantized_owner(fused_name)
        if quantized is not None:
            self._load_quantized(name, tensor, quantized, target)
            return
        if target is not None:
            fused, start, rows = target
            parameter = self.get_parameter(fused)
            expected = (rows, *parameter.shape[1:])
            if tuple(tensor.shape) != expected:
                raise ModelLoadError(
                    f"{name} (rows {start}..{start + rows} of {fused}) is {list(expected)} but "
                    f"the checkpoint tensor is {list(tensor.shape)}",
                    context={"parameter": fused, "part": name},
                )
            self.write_rows(fused, start, tensor)
            return
        parameter = self.get_parameter(name)
        if self._is_stored_transposed(name):
            tensor = tensor.t()
        if tensor.shape != parameter.shape:
            raise ModelLoadError(
                f"parameter {name} is {list(parameter.shape)} but the checkpoint tensor "
                f"is {list(tensor.shape)}",
                context={"parameter": name},
            )
        self.write_rows(name, 0, tensor)

    def row_target(self, name: str) -> tuple[str, int, int] | None:
        """``(parameter, first row, values per row)`` when loading ``name`` is a plain copy.

        The values of the stored tensor are then rows of that parameter, one after the other, and
        :meth:`write_rows` can take them in any number of pieces. ``None`` when :meth:`load_weight`
        needs the whole tensor, to transpose it for example.
        """
        target = self._part_target(name)
        fused = name if target is None else target[0]
        if self._quantized_owner(fused) is not None or self._is_stored_transposed(name):
            return None
        parameter = self.get_parameter(fused)
        if parameter.ndim == 0 or parameter.numel() == 0:
            return None
        width = parameter.numel() // int(parameter.shape[0])
        return fused, 0 if target is None else target[1], width

    def write_rows(self, name: str, start: int, tensor: torch.Tensor) -> None:
        """Copy rows ``start`` onwards of parameter ``name`` to the memory that owns them.

        Threads may write different rows at the same time.
        """
        store = self.weight_store
        if store is not None and store.holds(name):
            store.write_rows(name, start, tensor)
            return
        parameter = self.get_parameter(name)
        if parameter.ndim == 0:
            parameter.copy_(tensor)
        else:
            rows = tensor.reshape(-1, *parameter.shape[1:])
            parameter[start : start + int(rows.shape[0])].copy_(rows)

    def _load_quantized(
        self,
        name: str,
        tensor: torch.Tensor,
        quantized: tuple[QuantMethod, str, int, int],
        target: tuple[str, int, int] | None,
    ) -> None:
        """Fill the rows of a quantized layer's parameter that the stored tensor ``name`` covers."""
        method, local, in_features, out_features = quantized
        dim = method.part_dim(local)
        fused_name = name if target is None else target[0]
        if target is None:
            parameter = self.get_parameter(name)
            rows = out_features
            span, first = int(parameter.shape[dim]), 0
        else:
            fused, _, rows, position = self._part_index()[name]
            parameter = self.get_parameter(fused)
            spans = method.part_rows(local, [count for _, count in self.stored_parts(fused)])
            span, first = spans[position], sum(spans[:position])
        expected = method.stored_shape(local, rows, in_features)
        if tuple(tensor.shape) != expected:
            raise ModelLoadError(
                f"{name} is stored as {list(expected)} but the checkpoint tensor is "
                f"{list(tensor.shape)}",
                context={"parameter": name},
            )
        store = self.weight_store
        if store is not None and store.holds(fused_name):
            if dim != 0:
                raise ModelLoadError(
                    f"staged quantized parameter {fused_name} requires dim-0 row slicing",
                    context={"parameter": fused_name},
                )
            store.write_rows(fused_name, first, tensor)
            return
        method.fill(local, parameter.narrow(dim, first, span), tensor)

    def _quantized_owner(self, name: str) -> tuple[QuantMethod, str, int, int] | None:
        """``(method, local name, in, out features)`` of a parameter of a quantized layer."""
        from ayaka.layers.linear import Linear

        prefix, dot, local = name.rpartition(".")
        if not dot or self.quant_format is None:
            return None
        module = self.get_submodule(prefix)
        if not isinstance(module, Linear) or module.method.format is None:
            return None
        return module.method, local, module.in_features, module.out_features

    def _is_stored_transposed(self, name: str) -> bool:
        return any(re.fullmatch(pattern, name) for pattern in self.stored_transposed)

    def _part_target(self, name: str) -> tuple[str, int, int] | None:
        """``(fused parameter, first row, rows)`` when ``name`` is a part, else ``None``."""
        found = self._part_index().get(name)
        return None if found is None else found[:3]

    def _part_index(self) -> dict[str, tuple[str, int, int, int]]:
        """Every stored part: its fused parameter, first row, rows and position among the parts.

        Built once, on first use: a model with experts stored one by one has thousands of
        parts, and a scan of every parameter for each tensor would be quadratic.
        """
        if self._parts is None:
            index: dict[str, tuple[str, int, int, int]] = {}
            for fused, _ in self.named_parameters():
                start = 0
                for position, (part, rows) in enumerate(self.stored_parts(fused)):
                    index[part] = (fused, start, rows, position)
                    start += rows
            self._parts = index
        return self._parts
