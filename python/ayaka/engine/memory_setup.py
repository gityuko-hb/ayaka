"""Engine-level host-RAM/NVMe KV tiering and weight-offload attachment."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from ayaka.kvcache.codecs import resolve_host_codec
from ayaka.kvcache.disk_store import DiskKVStore
from ayaka.kvcache.host_store import HostKVStore
from ayaka.memory.host_policy import plan_host_memory

if TYPE_CHECKING:
    from collections.abc import Sequence

    import torch
    from torch import nn

    from ayaka.configs.engine import EngineConfig
    from ayaka.kvcache.manager import KVCacheManager
    from ayaka.kvcache.storage.pool import KVPool
    from ayaka.memory.expert_pool import PagedExpertPool
    from ayaka.ops.backend import OpsBackend
    from ayaka.scheduler.roofline import OnlineRooflineSwitcher

__all__ = [
    "WeightOffloadHandles",
    "configure_disk_kv",
    "configure_host_kv",
    "configure_weight_offload",
]

_LOG = logging.getLogger("ayaka.engine")


@dataclass(frozen=True, slots=True)
class WeightOffloadHandles:
    """Live weight-offload pools attached to a loaded model during engine build."""

    paged_expert_pool: PagedExpertPool | None = None
    paged_moe_layers: int = 0
    split_mlp_layers: int = 0
    roofline_switcher: OnlineRooflineSwitcher | None = None
    spilled_mlp_bytes: int = 0


def configure_host_kv(
    kv: KVCacheManager,
    pools: Sequence[KVPool],
    config: EngineConfig,
) -> HostKVStore | None:
    """Attach storage pools to ``kv`` and build an opt-in :class:`HostKVStore` when enabled."""
    host_cfg = config.host_memory
    if not host_cfg.enabled:
        kv.attach_storage(pools)
        return None
    codec = resolve_host_codec(host_cfg.host_codec)
    bytes_per_block = sum(codec.encoded_block_bytes(pool.group.spec) for pool in pools)
    plan = plan_host_memory(host_cfg, bytes_per_block=bytes_per_block)
    sealed_budget_bytes: int | None = None
    max_blocks = plan.max_blocks
    if kv.sealkv_sealed_block_bytes is not None:
        sealed_blk_bytes = kv.sealkv_sealed_block_bytes
        raw_budget = max(0, plan.budget_bytes)
        reserve_sealed = raw_budget // 4
        if (
            sealed_blk_bytes > 0
            and reserve_sealed >= sealed_blk_bytes
            and (raw_budget - reserve_sealed) >= bytes_per_block
        ):
            max_blocks = (raw_budget - reserve_sealed) // bytes_per_block
            sealed_budget_bytes = max(0, raw_budget - max_blocks * bytes_per_block)
        else:
            max_blocks = plan.max_blocks
            sealed_budget_bytes = max(0, raw_budget - max_blocks * bytes_per_block)
    if max_blocks < 1:
        _LOG.warning(
            "host KV tier requested but computed budget (%d bytes) fits 0 blocks; "
            "keeping host tier off",
            plan.budget_bytes,
        )
        kv.attach_storage(pools)
        return None
    store = HostKVStore(
        [pool.group for pool in pools],
        max_blocks,
        pinned=plan.pinned,
        allow_pageable=plan.allow_pageable,
        max_inflight_offloads=host_cfg.max_inflight_offloads,
        codec=codec,
    )
    kv.attach_storage(pools, host_store=store, sealed_budget_bytes=sealed_budget_bytes)
    _LOG.info(
        "host KV tier enabled: %d blocks (%d MiB, pinned=%s, codec=%s)",
        max_blocks,
        plan.budget_bytes // (1024 * 1024),
        store.pinned_memory,
        store.codec_name,
    )
    return store


def configure_disk_kv(config: EngineConfig) -> DiskKVStore | None:
    """Build an opt-in L3 NVMe Direct I/O :class:`DiskKVStore` when ``disk_kv_dir`` is set."""
    disk_dir = config.host_memory.disk_kv_dir
    if disk_dir is None:
        return None
    tenant_mb = config.host_memory.disk_kv_tenant_max_mb
    store = DiskKVStore(
        Path(disk_dir),
        max_bytes=config.host_memory.disk_kv_max_mb * 1024 * 1024,
        max_tenant_bytes=None if tenant_mb is None else tenant_mb * 1024 * 1024,
        exclusive=True,
        ttl_seconds=config.host_memory.disk_kv_ttl_seconds,
        fsync=config.host_memory.disk_kv_fsync,
    )
    _LOG.info(
        "L3 disk KV store enabled: root=%s (max=%d MiB, backend=%s)",
        store.root,
        config.host_memory.disk_kv_max_mb,
        store.backend,
    )
    return store


def configure_weight_offload(
    model: nn.Module,
    config: EngineConfig,
    *,
    ops: OpsBackend,
    device: torch.device | str,
    extra_layers: int = 0,
) -> WeightOffloadHandles:
    """Apply opt-in ``PagedExpertPool`` and ``SplitGatedMLP`` weight tiering to ``model``."""
    host_cfg = config.host_memory
    paged_pool: PagedExpertPool | None = None
    paged_moe_layers = 0
    split_mlp_layers = 0
    roofline_switcher: OnlineRooflineSwitcher | None = None
    spilled_mlp_bytes = 0

    if host_cfg.paged_expert_slots > 0:
        from ayaka.layers.ffn.moe import MoEBlock, link_expert_hints
        from ayaka.memory.expert_pool import PagedExpertPool
        from ayaka.models.base import CausalLM

        moe_blocks = [m for m in model.modules() if isinstance(m, MoEBlock)]
        if moe_blocks:
            import torch as _torch

            first = moe_blocks[0]
            is_fp8 = first.experts.gate_up_proj.dtype == _torch.float8_e4m3fn
            compute_dtype = first.gate.weight.dtype
            mmap_lease = (
                getattr(model, "_aypk_mmap_lease", None)
                if host_cfg.weight_residency == "mmap"
                else None
            )
            on_resident = (
                None if mmap_lease is None else getattr(mmap_lease, "release_expert_pages", None)
            )
            paged_pool = PagedExpertPool(
                slots=host_cfg.paged_expert_slots,
                num_layers=len(moe_blocks) + max(0, extra_layers),
                num_experts=first.experts.num_experts,
                hidden_size=first.experts.hidden_size,
                intermediate_size=first.experts.intermediate_size,
                dtype=compute_dtype,
                device=device,
                host_compute_max_rows=0 if is_fp8 else host_cfg.expert_host_compute_max_rows,
                fp8=is_fp8,
                on_expert_resident=on_resident,
            )
            model.register_buffer("_expert_gate_up_cache", paged_pool.gate_up, persistent=False)
            model.register_buffer("_expert_down_cache", paged_pool.down, persistent=False)
            model.register_buffer(
                "_expert_slot_table_cache", paged_pool.slot_table, persistent=False
            )
            if paged_pool.gate_up_scale is not None and paged_pool.down_scale is not None:
                model.register_buffer(
                    "_expert_gate_up_scale_cache", paged_pool.gate_up_scale, persistent=False
                )
                model.register_buffer(
                    "_expert_down_scale_cache", paged_pool.down_scale, persistent=False
                )
            per_layer_warm = max(1, host_cfg.paged_expert_slots // len(moe_blocks))
            do_warmup = host_cfg.expert_warmup == "async"
            for layer_idx, block in enumerate(moe_blocks):
                block.attach_paged_pool(
                    paged_pool, layer_id=layer_idx, pin_host=block.experts.page_lock
                )
                if do_warmup:
                    warm_ids = list(range(min(per_layer_warm, block.experts.num_experts)))
                    gu_3d, dn_3d = block.experts.stacked()
                    paged_pool.prefetch_layer(
                        layer_idx,
                        warm_ids,
                        gu_3d,
                        dn_3d,
                        scales=block.expert_scales(),
                        host_slab=block.experts.host_slab,
                    )
            lookahead = host_cfg.paged_expert_lookahead
            host_threads = host_cfg.paged_expert_host_threads
            if (lookahead > 0 or host_threads > 0) and any(
                block.experts.host_slab is None for block in moe_blocks
            ):
                _LOG.warning(
                    "paged_expert_lookahead=%d and paged_expert_host_threads=%d have no effect: "
                    "they need page-locked experts (expert_pin_mode='all')",
                    lookahead,
                    host_threads,
                )
                lookahead = host_threads = 0
            if lookahead > 0 and not paged_pool.native_replays:
                _LOG.warning(
                    "paged_expert_lookahead=%d has no effect: the native library "
                    "(csrc/build_kernels.py) is not built, so experts are copied on demand",
                    lookahead,
                )
                lookahead = 0
            link_expert_hints(moe_blocks, lookahead)
            if host_threads > 0 and not paged_pool.use_host_experts(host_threads):
                _LOG.warning(
                    "paged_expert_host_threads=%d has no effect: it needs FP8 experts, bf16 and "
                    "the native library (csrc/build_kernels.py), so missing experts are copied",
                    host_threads,
                )
                host_threads = 0
            paged_moe_layers = len(moe_blocks)
            _LOG.info(
                "PagedExpertPool enabled: %d slots (%s, warmup=%s) across %d MoE layer(s) "
                "(host_compute_max_rows=%d, lookahead=%d, host_threads=%d)",
                host_cfg.paged_expert_slots,
                "fp8" if is_fp8 else str(compute_dtype),
                host_cfg.expert_warmup,
                paged_moe_layers,
                0 if is_fp8 else host_cfg.expert_host_compute_max_rows,
                lookahead,
                host_threads,
            )
        packed = (
            model.attach_expert_cache(host_cfg.paged_expert_slots, device)
            if isinstance(model, CausalLM)
            else None
        )
        if packed is not None:
            packed.register_on(model)
            _LOG.info("packed expert cache enabled: %d bytes of device slots", packed.nbytes)
    elif host_cfg.places_weights and host_cfg.paged_expert_host_threads > 0:
        from ayaka.layers.ffn.moe import paged_experts

        placed_pool = paged_experts(model)
        if placed_pool is not None:
            host_threads = host_cfg.paged_expert_host_threads
            if not placed_pool.use_host_experts(host_threads):
                _LOG.warning(
                    "paged_expert_host_threads=%d has no effect on placed weights: it needs FP8 "
                    "experts, bf16 and the native library (csrc/build_kernels.py)",
                    host_threads,
                )
            else:
                _LOG.info(
                    "Placed FP8 PagedExpertPool enabled in-graph CPU host experts "
                    "(host_threads=%d, owned_slots=%d)",
                    host_threads,
                    placed_pool.stats().owned_slots,
                )

    if host_cfg.mlp_vram_fraction < 1.0:
        from ayaka.layers.ffn.dense import GatedMLP, SplitGatedMLP
        from ayaka.scheduler.roofline import (
            ExecutionPath,
            HardwareProfile,
            OnlineRooflineSwitcher,
            SpilledSegment,
        )

        # Conservative PCIe Gen4 / DDR5 profile; OnlineRooflineSwitcher refines via EMA.
        switcher = OnlineRooflineSwitcher(
            HardwareProfile(
                bw_pcie_bps=24e9,
                bw_cpu_bps=60e9,
                bw_dram_total_bps=72e9,
                f_cpu_flops=1.2e12,
            ),
            hysteresis_steps=2,
        )

        def _route_host(rows: int, host_bytes: int) -> bool:
            seg = SpilledSegment(nbytes=max(host_bytes, 1), bits=16.0)
            return switcher.decide(seg, b_eff=rows).path is ExecutionPath.CPU

        from ayaka.core.errors import ConfigError
        from ayaka.layers.quantization.method import UNQUANTIZED

        replacements: list[tuple[nn.Module, str, GatedMLP]] = []
        for parent in model.modules():
            if isinstance(parent, SplitGatedMLP):
                continue
            for child_name, child in list(parent.named_children()):
                if (
                    isinstance(child, GatedMLP)
                    and child.gate_up_proj.bias is None
                    and child.down_proj.bias is None
                ):
                    if (
                        child.gate_up_proj.method is not UNQUANTIZED
                        or child.down_proj.method is not UNQUANTIZED
                    ):
                        raise ConfigError(
                            "host_memory.mlp_vram_fraction",
                            "QUANTIZED_MLP_SPLIT_UNSUPPORTED",
                            "mlp_vram_fraction < 1.0 is not supported for quantized GatedMLP "
                            "layers; set mlp_vram_fraction=1.0",
                        )
                    replacements.append((parent, child_name, child))

        for parent, child_name, mlp in replacements:
            inner = mlp.down_proj.in_features
            vram_ch = round(inner * host_cfg.mlp_vram_fraction)
            vram_ch = max(0, min(inner, vram_ch))
            host_ch = inner - vram_ch
            spilled_mlp_bytes += (
                3 * host_ch * mlp.down_proj.out_features * mlp.down_proj.weight.element_size()
            )
            split = SplitGatedMLP.from_gated_mlp(
                mlp,
                vram_channels=vram_ch,
                ops=ops,
                stream_chunks=host_cfg.mlp_stream_chunks,
                route_host_compute=_route_host,
                device=device,
            )
            setattr(parent, child_name, split)
            split_mlp_layers += 1

        if split_mlp_layers > 0:
            roofline_switcher = switcher
            _LOG.info(
                "SplitGatedMLP enabled on %d dense layer(s) (vram_fraction=%.2f, chunks=%d)",
                split_mlp_layers,
                host_cfg.mlp_vram_fraction,
                host_cfg.mlp_stream_chunks,
            )

    return WeightOffloadHandles(
        paged_expert_pool=paged_pool,
        paged_moe_layers=paged_moe_layers,
        split_mlp_layers=split_mlp_layers,
        roofline_switcher=roofline_switcher,
        spilled_mlp_bytes=spilled_mlp_bytes,
    )
