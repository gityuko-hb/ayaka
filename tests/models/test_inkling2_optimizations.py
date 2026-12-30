"""Integration tests for Inkling 2 engine optimizations:
- PrunedHead v2 with monotonic logit_softcap (argmax, topk, CUDA Graph)
- WeightPlacement 3-tier (DEVICE / HOST / FILE) and cycle-aware Belady PagedExpertPool
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

torch: Any = pytest.importorskip("torch")

from ayaka.configs.device import DeviceConfig  # noqa: E402
from ayaka.configs.model_source import ModelSourceConfig  # noqa: E402
from ayaka.layers.embedding.pruned import PrunedHead  # noqa: E402
from ayaka.memory.expert_pool import PagedExpertPool  # noqa: E402
from ayaka.memory.placement import (  # noqa: E402
    PlacementLimits,
    WeightAccess,
    WeightRole,
    WeightTier,
    plan_placement,
)
from ayaka.model_loader.loader import load_model  # noqa: E402
from ayaka.ops.backends.cuda import kernels as cuda_kernels  # noqa: E402
from ayaka.utils.dtypes import DType  # noqa: E402
from inkling_support import PagedRun, prompt, write_checkpoint  # noqa: E402

if TYPE_CHECKING:
    from pathlib import Path


# ---------------------------------------------------------------------------
# PrunedHead v2 with monotonic logit_softcap
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_inkling2_exposes_plain_head_and_softcap(tmp_path: Path) -> None:
    write_checkpoint(tmp_path)
    model = load_model(
        ModelSourceConfig(str(tmp_path)),
        DeviceConfig(device="cpu", dtype=DType.FP32, backends=("torch",)),
    )
    assert model.plain_head_weight() is model.lm_head
    softcap = model.plain_head_softcap()
    assert softcap == model.config.final_logit_softcapping
    assert softcap is not None
    assert softcap > 0


@pytest.mark.unit
def test_pruned_head_rejects_invalid_softcap() -> None:
    w = torch.empty((16, 64), dtype=torch.bfloat16, device="meta")
    with pytest.raises(ValueError, match="logit_softcap"):
        PrunedHead(w, logit_softcap=0.0)
    with pytest.raises(ValueError, match="logit_softcap"):
        PrunedHead(w, logit_softcap=-5.0)
    with pytest.raises(ValueError, match="logit_softcap"):
        PrunedHead(w, logit_softcap=float("nan"))


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_pruned_head_v2_softcap_exact_argmax_topk_and_graph(dtype: Any) -> None:
    if not torch.cuda.is_available() or not cuda_kernels.has_pruned_head_v2():
        pytest.skip("CUDA device and pruned_head v2 kernel required")
    device = torch.device("cuda")
    vocab, dim, softcap, top_k = 4096, 128, 30.0, 16
    gen = torch.Generator(device=device).manual_seed(17)
    head = (torch.randn((vocab, dim), generator=gen, device=device) * 0.2).to(dtype)
    hidden = (torch.randn((12, dim), generator=gen, device=device) * 1.5).to(dtype)

    pruned = PrunedHead(head, logit_softcap=softcap)
    assert pruned.logit_softcap == softcap

    dense_raw = torch.nn.functional.linear(hidden, head)
    dense_capped = torch.tanh(dense_raw.float() / softcap) * softcap

    out_id = torch.empty(1, dtype=torch.int64, device=device)
    out_ids = torch.empty(top_k, dtype=torch.int64, device=device)
    out_vals = torch.empty(top_k, dtype=torch.float32, device=device)

    for r in range(hidden.shape[0]):
        row = hidden[r : r + 1]
        pruned.argmax(row, out_id)
        # Strict monotonicity guarantees argmax matches dense capped logits
        want_arg = int(dense_raw[r].argmax().item())
        assert int(out_id.item()) == want_arg
        assert int(dense_capped[r].argmax().item()) == want_arg

        pruned.topk(row, top_k, out_ids, out_vals)
        want_vals_raw, want_ids = torch.topk(dense_raw[r].float(), top_k, largest=True, sorted=True)
        want_vals_capped = torch.tanh(want_vals_raw / softcap) * softcap
        # For BF16, tie-order on identical rounded logits can tie; verify values match strictly
        torch.testing.assert_close(
            out_vals, want_vals_capped, atol=1e-2 if dtype is torch.bfloat16 else 1e-4, rtol=1e-3
        )
        if dtype is torch.float32:
            assert out_ids.tolist() == want_ids.tolist()

    # CUDA Graph replay matches eager bit-identically
    fed = hidden[:1].clone()
    g_ids = torch.zeros(top_k, dtype=torch.int64, device=device)
    g_vals = torch.zeros(top_k, dtype=torch.float32, device=device)
    pruned.topk(fed, top_k, g_ids, g_vals)
    eager_ids, eager_vals = g_ids.clone(), g_vals.clone()
    g_ids.zero_()
    g_vals.zero_()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        pruned.topk(fed, top_k, g_ids, g_vals)
    graph.replay()
    torch.cuda.synchronize()
    assert g_ids.tolist() == eager_ids.tolist()
    torch.testing.assert_close(g_vals, eager_vals, atol=0.0, rtol=0.0)


# ---------------------------------------------------------------------------
# WeightPlacement 3-tier + Belady PagedExpertPool
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_inkling2_weight_roles_units_and_3tier_placement_parity(tmp_path: Path) -> None:
    write_checkpoint(tmp_path)
    dev_cfg = DeviceConfig(device="cpu", dtype=DType.FP32, backends=("torch",))
    resident = load_model(ModelSourceConfig(str(tmp_path)), dev_cfg)

    roles = resident.weight_roles()
    assert roles["embed_tokens"] is WeightRole.EMBED
    assert roles["lm_head"] is WeightRole.LM_HEAD
    assert roles["layers.0.mlp.experts"] is WeightRole.EXPERT
    assert roles["layers.0.attn.q_proj"] is WeightRole.ATTN

    units = resident.weight_units()
    covered_params = {s.parameter for u in units for s in u.slices}
    all_params = set(dict(resident.named_parameters()))
    assert covered_params == all_params
    assert sum(u.nbytes for u in units) == sum(
        p.numel() * p.element_size() for p in resident.parameters()
    )

    routed = [u for u in units if u.access is WeightAccess.ROUTED]
    rows_units = [u for u in units if u.access is WeightAccess.ROWS]
    always_bytes = sum(u.nbytes for u in units if u.access is WeightAccess.ALWAYS)
    assert len(routed) == resident.config.num_layers * resident.config.num_experts
    assert len(rows_units) == 1

    # Force a true 3-tier split: some experts on DEVICE, some in HOST RAM, some in FILE!
    one_expert = max(u.slab_bytes for u in routed)
    device_budget = always_bytes + 8 * one_expert + 4096
    host_budget = rows_units[0].nbytes + 12 * one_expert + 64 * 1024
    limits = PlacementLimits(
        device_bytes=device_budget,
        host_bytes=host_budget,
        file_tier=True,
        routed_slots=4,
    )
    plan = plan_placement(units, limits)
    tiers_present = {
        t for u, t in zip(plan.units, plan.tiers, strict=True) if u.access is WeightAccess.ROUTED
    }
    assert tiers_present == {WeightTier.DEVICE, WeightTier.HOST, WeightTier.FILE}

    placed = load_model(ModelSourceConfig(str(tmp_path)), dev_cfg, placement=plan)
    try:
        tokens = prompt(10, seed=7)
        want = PagedRun(resident).run(0, tokens, slot=1, chunk=4)
        got = PagedRun(placed).run(0, tokens, slot=1, chunk=4)
        torch.testing.assert_close(got, want, atol=0.0, rtol=0.0)
        assert placed.weight_store is not None
        assert placed.weight_store.stats.host_reads > 0
        assert placed.weight_store.stats.file_reads > 0
    finally:
        if placed.weight_store is not None:
            placed.weight_store.close()


@pytest.mark.unit
def test_paged_expert_pool_belady_layer_order_beats_lru_on_looped_schedule() -> None:
    # Looped schedule: prelude 0, 3 passes over core (1, 2, 3), coda 4 -> 11 runs over 5 layers.
    # Each layer uses 2 experts; capacity=4 fits 2 of the 3 core layers, where equal-frequency
    # LRU/decayed-LFU thrashes by evicting the layer that runs next while Belady keeps it.
    schedule = [0, 1, 2, 3, 1, 2, 3, 1, 2, 3, 4]
    num_layers, num_experts, hidden, inner = 5, 4, 16, 16
    gu_host = [torch.randn(num_experts, 2 * inner, hidden) for _ in range(num_layers)]
    dn_host = [torch.randn(num_experts, hidden, inner) for _ in range(num_layers)]

    pool_lru = PagedExpertPool(
        slots=4,
        num_layers=num_layers,
        num_experts=num_experts,
        hidden_size=hidden,
        intermediate_size=inner,
        dtype=torch.float32,
        device="cpu",
        use_pure_cache=False,
    )
    pool_belady = PagedExpertPool(
        slots=4,
        num_layers=num_layers,
        num_experts=num_experts,
        hidden_size=hidden,
        intermediate_size=inner,
        dtype=torch.float32,
        device="cpu",
        use_pure_cache=False,
        layer_order=schedule,
    )

    lru_misses = 0
    belady_misses = 0
    for _token in range(6):
        for lid in schedule:
            ids = [0, 1]
            lru_misses += pool_lru.stage_experts(lid, ids, gu_host[lid], dn_host[lid])
            belady_misses += pool_belady.stage_experts(lid, ids, gu_host[lid], dn_host[lid])

    assert belady_misses < lru_misses
    assert pool_belady.evictions < pool_lru.evictions
