"""Unified long-context memory breakdown, Pareto frontier, and operating-mode planner.

Pure Python arithmetic with no torch dependency: jointly sizes weights, paged expert cache,
attention KV (BF16/FP8/SealKV), recurrent GDN state, host checkpoints, rotary cache, CUDA graphs,
workspaces, and safety reserves across 128K-1M contexts and 4-48 GB GPUs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal

from ayaka.core.types import KVLayoutKind
from ayaka.kvcache.sealkv import (
    SEALKV_BLOCK_SIZE,
    SEALKV_CODECS,
    SealKVSpec,
    sealkv_codec_bits,
    sealkv_plain_pool_blocks,
    sealkv_raw_ring_blocks,
    sealkv_record_bytes,
)
from ayaka.kvcache.storage.spec import KVSpec, RecurrentStateSpec
from ayaka.ops.kvcache import FP8_E4M3_CODEC, RAW_CODEC
from ayaka.utils.dtypes import DType
from ayaka.utils.math_utils import div_ceil
from ayaka.utils.validation import require_int, require_number

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ayaka.configs.model import ModelConfig

__all__ = [
    "LONG_CONTEXT_MODES",
    "KVMemoryBreakdown",
    "LongContextMode",
    "UnifiedPlanCandidate",
    "estimate_kv_breakdown",
    "estimate_model_weights_bytes",
    "estimate_recurrent_state_slot_bytes",
    "pareto_frontier",
    "plan_long_context_configurations",
    "select_operating_mode",
]

type LongContextMode = Literal["max_throughput", "balanced", "long_context", "min_vram"]

LONG_CONTEXT_MODES: Final[tuple[LongContextMode, ...]] = (
    "max_throughput",
    "balanced",
    "long_context",
    "min_vram",
)

_MIB: Final = 1024 * 1024


@dataclass(frozen=True, slots=True)
class KVMemoryBreakdown:
    """Component-level KV memory decomposition (LC3) matching runtime pool allocations."""

    codec: str
    context_tokens: int
    max_running: int
    chunk_tokens: int
    block_size: int
    num_full_layers: int
    num_kv_heads: int
    head_dim: int
    theoretical_kv_payload_bytes: int
    compressed_block_storage_bytes: int
    quantization_metadata_bytes: int
    raw_sink_bytes: int
    raw_window_bytes: int
    inflight_prefill_bytes: int
    plain_startup_pool_bytes: int
    block_table_bytes: int
    alignment_overhead_bytes: int
    compression_scratch_bytes: int
    attention_workspace_bytes: int
    total_device_kv_bytes: int
    effective_bits_per_value: float


@dataclass(frozen=True, slots=True)
class UnifiedPlanCandidate:
    """One evaluated joint configuration of context, KV codec, chunk size, and expert slots."""

    feasible: bool
    limiting_budget: str
    context_tokens: int
    yarn_factor: float
    kv_codec: str
    chunk_tokens: int
    max_running: int
    expert_slots: int
    total_experts: int
    expert_residency_ratio: float
    state_checkpoint_budget_bytes: int
    draft_tokens: int
    vram_weights_bytes: int
    vram_expert_cache_bytes: int
    vram_kv_bytes: int
    vram_state_bytes: int
    vram_rotary_bytes: int
    vram_vision_bytes: int
    vram_workspace_bytes: int
    vram_graph_bytes: int
    vram_draft_bytes: int
    vram_safety_reserve_bytes: int
    vram_total_bytes: int
    vram_free_bytes: int
    host_ram_experts_bytes: int
    host_ram_state_checkpoints_bytes: int
    host_ram_total_bytes: int
    estimated_pcie_bytes_per_token: int
    estimated_kv_bytes_per_token: int
    kv_breakdown: KVMemoryBreakdown
    notes: str = ""


def _full_and_linear_layers(config: ModelConfig) -> tuple[int, int]:
    if not config.layer_types:
        return config.num_layers, 0
    full = sum(1 for kind in config.layer_types if kind == "full_attention")
    linear = sum(1 for kind in config.layer_types if kind == "linear_attention")
    return full, linear


def estimate_recurrent_state_slot_bytes(
    config: ModelConfig, *, compute_dtype: DType = DType.BF16
) -> int:
    """Exact bytes per recurrent state slot matching :class:`RecurrentStateSpec`."""
    _, linear_layers = _full_and_linear_layers(config)
    if linear_layers == 0:
        return 0
    conv_dim = (
        2 * config.linear_num_key_heads * config.linear_key_head_dim
        + config.linear_num_value_heads * config.linear_value_head_dim
    )
    spec = RecurrentStateSpec(
        num_layers=linear_layers,
        conv_dim=conv_dim,
        conv_kernel_size=config.linear_conv_kernel_dim,
        num_v_heads=config.linear_num_value_heads,
        key_head_dim=config.linear_key_head_dim,
        value_head_dim=config.linear_value_head_dim,
        state_dtype=DType.FP32,
        conv_dtype=compute_dtype,
    )
    return spec.bytes_per_slot()


def estimate_model_weights_bytes(
    config: ModelConfig,
    *,
    non_expert_bits: float = 16.0,
    expert_bits: float = 16.0,
    include_vision: bool = False,
    embedding_bits: float = 16.0,
    embed_on_host: bool = False,
) -> tuple[int, int, int]:
    """Return ``(resident_non_expert_bytes, total_routed_expert_bytes, per_expert_slot_bytes)``.

    FP8 and INT4 checkpoints keep the token embedding and the LM head in 16 bits, so those two
    tables take ``embedding_bits`` and never ``non_expert_bits``. ``embed_on_host`` leaves an untied
    embedding out of the device total. Models embeddings, LM head, norms, full-attention & GDN
    projections, shared experts, dense FFN, and MoE routed experts from :class:`ModelConfig`
    geometry without allocating tensors.
    """
    full_layers, linear_layers = _full_and_linear_layers(config)
    h = config.hidden_size
    tables = 1 if config.tie_word_embeddings or embed_on_host else 2  # embed_tokens and lm_head
    embedding_bytes = int(tables * config.vocab_size * h * embedding_bits / 8.0)
    non_expert_params = h  # final norm

    # Full attention layers
    q_mult = 2 if config.attn_output_gate else 1
    q_dim = q_mult * config.num_attention_heads * config.head_dim
    kv_dim = config.num_kv_heads * config.head_dim
    o_in = config.num_attention_heads * config.head_dim
    full_attn_params = h * q_dim + 2 * h * kv_dim + o_in * h + 2 * config.head_dim + 2 * h
    non_expert_params += full_layers * full_attn_params

    # Linear attention (Gated DeltaNet) layers
    if linear_layers > 0:
        k_dim = config.linear_num_key_heads * config.linear_key_head_dim
        v_dim = config.linear_num_value_heads * config.linear_value_head_dim
        conv_dim = 2 * k_dim + v_dim
        gdn_params = (
            h * conv_dim  # in_proj_qkv
            + h * v_dim  # in_proj_z
            + 2 * h * config.linear_num_value_heads  # in_proj_a + in_proj_b
            + v_dim * h  # out_proj
            + conv_dim * config.linear_conv_kernel_dim  # conv1d
            + 2 * config.linear_num_value_heads  # A_log + dt_bias
            + config.linear_value_head_dim  # norm
            + 2 * h  # input/post layernorm
        )
        non_expert_params += linear_layers * gdn_params

    # MLP / MoE layers
    routed_params_per_expert = 0
    total_routed_experts = 0
    if config.is_moe:
        moe_layers = config.num_layers - len(config.dense_layers)
        dense_layers = len(config.dense_layers)
        non_expert_params += dense_layers * 3 * h * config.intermediate_size
        # Router + shared expert + shared expert gate
        shared_w = config.shared_expert_intermediate_size
        non_expert_params += moe_layers * (h * config.num_experts + 3 * h * shared_w + h)
        routed_params_per_expert = 3 * h * config.moe_intermediate_size
        total_routed_experts = moe_layers * config.num_experts
    else:
        non_expert_params += config.num_layers * 3 * h * config.intermediate_size

    resident_bytes = embedding_bytes + int(non_expert_params * non_expert_bits / 8.0)
    if include_vision and config.vision_config is not None:
        vc = config.vision_config
        vh = int(vc.get("hidden_size", 1152))
        vi = int(vc.get("intermediate_size", 4304))
        vd = int(vc.get("depth", 27))
        vision_params = vd * (4 * vh * vh + 2 * vh * vi)
        resident_bytes += int(vision_params * 2)  # BF16 vision tower

    # Account for FP8 128x128 block scale overhead (~0.25 bytes per 128x128 block -> 4B / 16384)
    per_slot_weight = int(routed_params_per_expert * expert_bits / 8.0)
    per_slot_scales = 0
    if routed_params_per_expert > 0 and expert_bits <= 8.5 and h % 128 == 0:
        i_dim = config.moe_intermediate_size
        if i_dim % 128 == 0:
            per_slot_scales = ((2 * i_dim // 128) * (h // 128) + (h // 128) * (i_dim // 128)) * 4
    per_slot_bytes = per_slot_weight + per_slot_scales
    total_expert_bytes = total_routed_experts * per_slot_bytes
    return resident_bytes, total_expert_bytes, per_slot_bytes


def estimate_kv_breakdown(
    config: ModelConfig,
    context_tokens: int,
    *,
    compute_dtype: DType = DType.BF16,
    codec: str = "auto",
    block_size: int = 16,
    max_running: int = 1,
    chunk_tokens: int = 2048,
    sink_blocks: int = 8,
    window_blocks: int = 16,
) -> KVMemoryBreakdown:
    """Compute exact component-by-component KV memory requirements matching runtime allocations."""
    require_int(context_tokens, "context_tokens", minimum=1)
    require_int(max_running, "max_running", minimum=1)
    require_int(chunk_tokens, "chunk_tokens", minimum=1)
    full_layers, _ = _full_and_linear_layers(config)
    kv_heads = config.num_kv_heads
    head_dim = config.head_dim
    total_blocks_per_seq = div_ceil(context_tokens, block_size)
    total_logical_blocks = total_blocks_per_seq * max_running
    block_table_bytes = max_running * total_blocks_per_seq * 4

    # Attention workspace bounded by tiled online-softmax / SDPA cap (32 MiB ceiling).
    attn_workspace = min(
        32 * _MIB,
        max(
            4 * _MIB,
            chunk_tokens * config.num_attention_heads * head_dim * compute_dtype.nbytes(1) * 2,
        ),
    )

    resolved_codec = RAW_CODEC if codec == "auto" else (FP8_E4M3_CODEC if codec == "fp8" else codec)
    if resolved_codec in SEALKV_CODECS:
        if block_size != SEALKV_BLOCK_SIZE:
            raise ValueError(f"SealKV requires block_size={SEALKV_BLOCK_SIZE}, got {block_size}")
        spec = SealKVSpec(
            num_layers=full_layers,
            num_kv_heads=kv_heads,
            head_dim=head_dim,
            dtype=compute_dtype,
            layout=KVLayoutKind.NHD,
            codec=resolved_codec,
            sink_blocks=sink_blocks,
            window_blocks=window_blocks,
        )
        k_bits, v_bits = sealkv_codec_bits(resolved_codec)
        raw_per_blk = spec.raw_bytes_per_block()
        sealed_per_blk = spec.sealed_bytes_per_block()
        # Separate codes payload vs quantization metadata vs 16-byte record alignment.
        k_codes = SEALKV_BLOCK_SIZE * ((head_dim * k_bits) // 8)
        v_codes = SEALKV_BLOCK_SIZE * ((head_dim * v_bits) // 8)
        meta_per_head_kv = 2 * (SEALKV_BLOCK_SIZE * 2 + head_dim // 2 + 2)
        k_rec = sealkv_record_bytes(head_dim, k_bits)
        v_rec = sealkv_record_bytes(head_dim, v_bits)
        align_per_head_kv = (k_rec - (k_codes + meta_per_head_kv // 2)) + (
            v_rec - (v_codes + meta_per_head_kv // 2)
        )
        # Runtime allocates (1 + total_logical_blocks) sealed pool slots + raw ring + plain pool.
        sealed_pool_blocks = max(2, 1 + total_logical_blocks)
        raw_ring = sealkv_raw_ring_blocks(spec, max_running, chunk_tokens)
        plain_pool = sealkv_plain_pool_blocks(chunk_tokens)
        signs_bytes = head_dim * 4

        raw_sink_blks = min(total_blocks_per_seq, sink_blocks) * max_running
        raw_win_blks = min(max(0, total_blocks_per_seq - sink_blocks), window_blocks) * max_running
        inflight_blks = max(0, raw_ring - raw_sink_blks - raw_win_blks)

        raw_sink_bytes = raw_sink_blks * raw_per_blk
        raw_window_bytes = raw_win_blks * raw_per_blk
        inflight_bytes = inflight_blks * raw_per_blk
        plain_bytes = plain_pool * raw_per_blk
        sealed_total_bytes = sealed_pool_blocks * sealed_per_blk
        codes_total_bytes = sealed_pool_blocks * full_layers * kv_heads * (k_codes + v_codes)
        meta_total_bytes = (
            sealed_pool_blocks * full_layers * kv_heads * meta_per_head_kv + signs_bytes
        )
        align_total_bytes = sealed_pool_blocks * full_layers * kv_heads * align_per_head_kv
        theoretical_payload = (
            total_logical_blocks * full_layers * kv_heads * (k_codes + v_codes)
            + (raw_sink_blks + raw_win_blks) * raw_per_blk
        )
        comp_scratch = min(16 * _MIB, raw_per_blk * min(64, div_ceil(chunk_tokens, block_size)))
        total_kv = (
            sealed_total_bytes
            + raw_ring * raw_per_blk
            + plain_bytes
            + signs_bytes
            + block_table_bytes
        )
        total_scalars = 2 * full_layers * max_running * context_tokens * kv_heads * head_dim
        eff_bits = (total_kv * 8.0) / max(total_scalars, 1)
        return KVMemoryBreakdown(
            codec=resolved_codec,
            context_tokens=context_tokens,
            max_running=max_running,
            chunk_tokens=chunk_tokens,
            block_size=block_size,
            num_full_layers=full_layers,
            num_kv_heads=kv_heads,
            head_dim=head_dim,
            theoretical_kv_payload_bytes=theoretical_payload,
            compressed_block_storage_bytes=codes_total_bytes,
            quantization_metadata_bytes=meta_total_bytes,
            raw_sink_bytes=raw_sink_bytes,
            raw_window_bytes=raw_window_bytes,
            inflight_prefill_bytes=inflight_bytes,
            plain_startup_pool_bytes=plain_bytes,
            block_table_bytes=block_table_bytes,
            alignment_overhead_bytes=align_total_bytes,
            compression_scratch_bytes=comp_scratch,
            attention_workspace_bytes=attn_workspace,
            total_device_kv_bytes=total_kv,
            effective_bits_per_value=eff_bits,
        )

    kv_spec = KVSpec(
        num_layers=full_layers,
        num_kv_heads=kv_heads,
        head_dim=head_dim,
        block_size=block_size,
        dtype=compute_dtype,
        layout=KVLayoutKind.NHD,
        codec=resolved_codec,
    )
    payload_bytes = kv_spec.bytes_per_token() * context_tokens * max_running
    allocated_blocks = 1 + total_logical_blocks  # includes padding block 0
    pool_bytes = allocated_blocks * kv_spec.bytes_per_block()
    align_bytes = max(0, pool_bytes - payload_bytes)
    total_kv = pool_bytes + block_table_bytes
    total_scalars = 2 * full_layers * max_running * context_tokens * kv_heads * head_dim
    eff_bits = (total_kv * 8.0) / max(total_scalars, 1)
    return KVMemoryBreakdown(
        codec=resolved_codec,
        context_tokens=context_tokens,
        max_running=max_running,
        chunk_tokens=chunk_tokens,
        block_size=block_size,
        num_full_layers=full_layers,
        num_kv_heads=kv_heads,
        head_dim=head_dim,
        theoretical_kv_payload_bytes=payload_bytes,
        compressed_block_storage_bytes=0,
        quantization_metadata_bytes=0,
        raw_sink_bytes=0,
        raw_window_bytes=0,
        inflight_prefill_bytes=0,
        plain_startup_pool_bytes=0,
        block_table_bytes=block_table_bytes,
        alignment_overhead_bytes=align_bytes,
        compression_scratch_bytes=0,
        attention_workspace_bytes=attn_workspace,
        total_device_kv_bytes=total_kv,
        effective_bits_per_value=eff_bits,
    )


def plan_long_context_configurations(
    config: ModelConfig,
    *,
    vram_bytes: int,
    host_ram_bytes: int,
    target_context: int,
    compute_dtype: DType = DType.BF16,
    non_expert_bits: float = 16.0,
    expert_bits: float | None = None,
    memory_ratio: float = 0.90,
    codecs: Sequence[str] = ("auto", "fp8", "sealkv_k4v4", "sealkv_k4v2", "sealkv_k2v2"),
    chunk_sizes: Sequence[int] = (512, 1024, 2048, 4096),
    max_running_options: Sequence[int] = (1, 2),
    state_checkpoint_budget_bytes: int = 512 * _MIB,
    include_vision: bool = False,
    draft_tokens: int = 0,
    min_useful_expert_fraction: float = 0.10,
    embed_on_host: bool = False,
) -> list[UnifiedPlanCandidate]:
    """Evaluate joint VRAM/RAM trade-offs across KV codecs, chunks, concurrency & expert slots.

    ``vram_bytes`` is what the device really offers (its free memory on an idle card), not the size
    on the box: an ECC card sold as 24 GB reports about 22 GiB. ``embed_on_host`` plans for an
    engine that keeps an untied token embedding in host RAM.
    """
    require_int(vram_bytes, "vram_bytes", minimum=1)
    require_int(host_ram_bytes, "host_ram_bytes", minimum=1)
    require_int(target_context, "target_context", minimum=1)
    require_number(memory_ratio, "memory_ratio")

    exp_bits = non_expert_bits if expert_bits is None else expert_bits
    resident_weights, total_expert_bytes, per_slot_bytes = estimate_model_weights_bytes(
        config,
        non_expert_bits=non_expert_bits,
        expert_bits=exp_bits,
        include_vision=include_vision,
        embed_on_host=embed_on_host and not config.tie_word_embeddings,
    )
    total_experts = (
        (config.num_layers - len(config.dense_layers)) * config.num_experts if config.is_moe else 0
    )
    orig_ctx = (
        config.rope_scaling.original_max_position_embeddings
        if config.rope_scaling is not None
        and config.rope_scaling.original_max_position_embeddings is not None
        else config.max_position_embeddings
    )
    if target_context <= orig_ctx:
        yarn_factor = 1.0
    elif target_context <= orig_ctx * 2:
        yarn_factor = 2.0
    else:
        yarn_factor = 4.0

    rotary_dim = max(2, int(config.head_dim * config.partial_rotary_factor))
    vram_rotary = target_context * rotary_dim * 4 if config.rope_theta is not None else 0
    state_per_slot = estimate_recurrent_state_slot_bytes(config, compute_dtype=compute_dtype)
    usable_vram = int(vram_bytes * memory_ratio)
    safety_reserve = vram_bytes - usable_vram
    usable_host = int(host_ram_bytes * 0.80)
    # Fixed CUDA context + cuBLAS/Triton runtime estimate (384 MiB >=8 GB, 192 MiB 4-6 GB).
    runtime_overhead = 192 * _MIB if vram_bytes <= 6 * 1024 * _MIB else 384 * _MIB
    vision_vram = 0 if not include_vision else 512 * _MIB

    candidates: list[UnifiedPlanCandidate] = []
    for codec in codecs:
        for chunk in chunk_sizes:
            for running in max_running_options:
                kv_bd = estimate_kv_breakdown(
                    config,
                    target_context,
                    compute_dtype=compute_dtype,
                    codec=codec,
                    block_size=16,
                    max_running=running,
                    chunk_tokens=chunk,
                )
                vram_state = state_per_slot * (running + 1)
                # Prefill activation + attention scratch + compression scratch.
                act_scratch = chunk * config.hidden_size * 4 * 8
                vram_workspace = (
                    runtime_overhead
                    + act_scratch
                    + kv_bd.attention_workspace_bytes
                    + kv_bd.compression_scratch_bytes
                )
                # CUDA graph pool estimate scales modestly with concurrency.
                vram_graph = (
                    (64 + 16 * running) * _MIB if vram_bytes >= 8 * 1024 * _MIB else 32 * _MIB
                )
                vram_draft = (
                    (draft_tokens * running * config.hidden_size * 2 * 4) if draft_tokens > 0 else 0
                )

                fixed_vram = (
                    resident_weights
                    + kv_bd.total_device_kv_bytes
                    + vram_state
                    + vram_rotary
                    + vision_vram
                    + vram_workspace
                    + vram_graph
                    + vram_draft
                )

                # Jointly size expert cache slots from remaining VRAM budget.
                expert_slots = 0
                vram_expert_cache = 0
                host_experts = 0
                limiting = ""
                feasible = True
                notes = ""

                if config.is_moe and total_experts > 0 and per_slot_bytes > 0:
                    full_resident_vram = fixed_vram + total_expert_bytes
                    if full_resident_vram <= usable_vram:
                        expert_slots = total_experts
                        vram_expert_cache = total_expert_bytes
                        host_experts = 0
                        notes = "all experts VRAM-resident"
                    else:
                        rem_vram = usable_vram - fixed_vram
                        slot_table_bytes = total_experts * 4
                        if rem_vram <= slot_table_bytes + per_slot_bytes:
                            feasible = False
                            limiting = "vram"
                            expert_slots = 0
                            vram_expert_cache = 0
                        else:
                            max_fit_slots = min(
                                total_experts,
                                max(0, (rem_vram - slot_table_bytes) // per_slot_bytes - 1),
                            )
                            expert_slots = max_fit_slots
                            vram_expert_cache = (
                                expert_slots + 1
                            ) * per_slot_bytes + slot_table_bytes
                            min_slots = max(
                                config.experts_per_token * 2,
                                int(total_experts * min_useful_expert_fraction),
                            )
                            if expert_slots < min_slots:
                                feasible = False
                                limiting = "expert_min_slots"
                                notes = (
                                    f"only {expert_slots}/{total_experts} expert slots fit "
                                    f"(< min {min_slots})"
                                )
                        host_experts = total_expert_bytes
                elif fixed_vram > usable_vram:
                    feasible = False
                    limiting = "vram"

                vram_total = fixed_vram + vram_expert_cache + safety_reserve
                if vram_total > vram_bytes and feasible:
                    feasible = False
                    limiting = "vram"

                ckpt_budget = state_checkpoint_budget_bytes if state_per_slot > 0 else 0
                host_total = host_experts + ckpt_budget
                if host_total > usable_host and feasible:
                    feasible = False
                    limiting = "host_ram"

                residency = (expert_slots / total_experts) if total_experts > 0 else 1.0
                # Analytical PCIe miss traffic per decode token (Zipf-skewed hot expert reuse).
                if total_experts == 0 or expert_slots >= total_experts:
                    pcie_bytes_tok = 0
                else:
                    # Conservative empirical miss rate ~(1 - residency^0.65) across active experts.
                    est_miss_rate = max(0.0, 1.0 - (residency**0.65))
                    active_per_tok = (
                        config.num_layers - len(config.dense_layers)
                    ) * config.experts_per_token
                    pcie_bytes_tok = int(active_per_tok * est_miss_rate * per_slot_bytes)

                # Decode KV bytes read per generated token at full target_context.
                kv_read_bytes = (
                    kv_bd.compressed_block_storage_bytes
                    + kv_bd.quantization_metadata_bytes
                    + kv_bd.raw_sink_bytes
                    + kv_bd.raw_window_bytes
                    if kv_bd.compressed_block_storage_bytes > 0
                    else kv_bd.theoretical_kv_payload_bytes
                ) // max(running, 1)

                candidates.append(
                    UnifiedPlanCandidate(
                        feasible=feasible,
                        limiting_budget=limiting,
                        context_tokens=target_context,
                        yarn_factor=yarn_factor,
                        kv_codec=codec,
                        chunk_tokens=chunk,
                        max_running=running,
                        expert_slots=expert_slots,
                        total_experts=total_experts,
                        expert_residency_ratio=residency,
                        state_checkpoint_budget_bytes=ckpt_budget,
                        draft_tokens=draft_tokens,
                        vram_weights_bytes=resident_weights,
                        vram_expert_cache_bytes=vram_expert_cache,
                        vram_kv_bytes=kv_bd.total_device_kv_bytes,
                        vram_state_bytes=vram_state,
                        vram_rotary_bytes=vram_rotary,
                        vram_vision_bytes=vision_vram,
                        vram_workspace_bytes=vram_workspace,
                        vram_graph_bytes=vram_graph,
                        vram_draft_bytes=vram_draft,
                        vram_safety_reserve_bytes=safety_reserve,
                        vram_total_bytes=vram_total,
                        vram_free_bytes=max(0, vram_bytes - vram_total),
                        host_ram_experts_bytes=host_experts,
                        host_ram_state_checkpoints_bytes=ckpt_budget,
                        host_ram_total_bytes=host_total,
                        estimated_pcie_bytes_per_token=pcie_bytes_tok,
                        estimated_kv_bytes_per_token=kv_read_bytes,
                        kv_breakdown=kv_bd,
                        notes=notes,
                    )
                )
    return candidates


def pareto_frontier(candidates: Sequence[UnifiedPlanCandidate]) -> list[UnifiedPlanCandidate]:
    """Return non-dominated feasible candidates optimizing residency, KV traffic, and VRAM."""
    feasible = [c for c in candidates if c.feasible]
    frontier: list[UnifiedPlanCandidate] = []
    for cand in feasible:
        dominated = False
        for other in feasible:
            if other is cand:
                continue
            better_or_eq = (
                other.expert_residency_ratio >= cand.expert_residency_ratio
                and other.estimated_kv_bytes_per_token <= cand.estimated_kv_bytes_per_token
                and other.vram_total_bytes <= cand.vram_total_bytes
                and other.max_running >= cand.max_running
            )
            strictly_better = (
                other.expert_residency_ratio > cand.expert_residency_ratio
                or other.estimated_kv_bytes_per_token < cand.estimated_kv_bytes_per_token
                or other.vram_total_bytes < cand.vram_total_bytes
                or other.max_running > cand.max_running
            )
            if better_or_eq and strictly_better:
                dominated = True
                break
        if not dominated:
            frontier.append(cand)
    return sorted(
        frontier,
        key=lambda c: (
            -c.expert_residency_ratio,
            c.estimated_kv_bytes_per_token,
            c.vram_total_bytes,
        ),
    )


def select_operating_mode(
    candidates: Sequence[UnifiedPlanCandidate], mode: LongContextMode
) -> UnifiedPlanCandidate | None:
    """Pick the recommended feasible configuration for ``mode``, or ``None`` if none fit."""
    feasible = [c for c in candidates if c.feasible]
    if not feasible:
        return None
    if mode == "max_throughput":
        # Minimize combined PCIe + KV decode traffic while preferring larger chunks & concurrency.
        return min(
            feasible,
            key=lambda c: (
                c.estimated_pcie_bytes_per_token * 12 + c.estimated_kv_bytes_per_token,
                -c.max_running,
                -c.chunk_tokens,
            ),
        )
    if mode == "balanced":
        # Prefer high-fidelity codecs (auto/fp8/k4v4/k4v2) with strong residency & headroom.
        quality_rank = {"auto": 0, "fp8": 1, "sealkv_k4v4": 2, "sealkv_k4v2": 3, "sealkv_k2v2": 4}
        return min(
            feasible,
            key=lambda c: (
                c.estimated_pcie_bytes_per_token * 10 + c.estimated_kv_bytes_per_token,
                quality_rank.get(c.kv_codec, 5),
                c.vram_total_bytes,
            ),
        )
    if mode == "long_context":
        # Maximize headroom and support for long prompts at single/multi concurrency.
        return min(
            feasible,
            key=lambda c: (c.vram_kv_bytes, c.estimated_pcie_bytes_per_token, c.vram_total_bytes),
        )
    # min_vram
    return min(feasible, key=lambda c: (c.vram_total_bytes, c.kv_breakdown.total_device_kv_bytes))
