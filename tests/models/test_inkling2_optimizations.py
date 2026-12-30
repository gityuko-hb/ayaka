"""Integration tests for Inkling 2 engine optimizations:
- PrunedHead v2 with monotonic logit_softcap (argmax, topk, CUDA Graph)
- WeightPlacement 3-tier (DEVICE / HOST / FILE) and cycle-aware Belady PagedExpertPool
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

import pytest

torch: Any = pytest.importorskip("torch")

from ayaka.configs.device import DeviceConfig  # noqa: E402
from ayaka.configs.model_source import ModelSourceConfig  # noqa: E402
from ayaka.core.errors import ModelLoadError  # noqa: E402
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
from inkling_support import (  # noqa: E402
    PagedRun,
    prompt,
    tiny_config,
    tiny_tensors,
    write_checkpoint,
)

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

    # Inkling 2 computes softcapped logits from the FP32 dot product (compute_logits), not BF16.
    dense_raw = torch.nn.functional.linear(hidden.float(), head.float())
    dense_capped = torch.tanh(dense_raw / softcap) * softcap

    out_id = torch.empty(1, dtype=torch.int64, device=device)
    out_ids = torch.empty(top_k, dtype=torch.int64, device=device)
    out_vals = torch.empty(top_k, dtype=torch.float32, device=device)

    for r in range(hidden.shape[0]):
        row = hidden[r : r + 1]
        pruned.argmax(row, out_id)
        # Strict smallest-ID tie-breaking matches dense FP32 softcapped logits.
        want_arg = int(dense_capped[r].argmax().item())
        assert int(out_id.item()) == want_arg

        pruned.topk(row, top_k, out_ids, out_vals)
        want_ids = torch.sort(dense_capped[r], descending=True, stable=True).indices[:top_k]
        want_vals_capped = dense_capped[r][want_ids]
        torch.testing.assert_close(out_vals, want_vals_capped, atol=1e-5, rtol=1e-5)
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


@pytest.mark.gpu
def test_placed_experts_reach_the_gpu_from_every_tier(tmp_path: Path) -> None:
    """The slot holds the bytes of the checkpoint, whether they came from the RAM or the file."""
    write_checkpoint(tmp_path)
    source = ModelSourceConfig(str(tmp_path))
    resident: Any = load_model(source, DeviceConfig(device="cpu", dtype=DType.BF16))
    units = resident.weight_units()
    fixed = sum(u.nbytes for u in units if u.access is WeightAccess.ALWAYS)
    rows = sum(u.nbytes for u in units if u.access is WeightAccess.ROWS)
    one = max(u.slab_bytes for u in units if u.access is WeightAccess.ROUTED)
    limits = PlacementLimits(
        device_bytes=fixed + 8 * one + 4096,
        host_bytes=rows + 12 * one + 64 * 1024,
        file_tier=True,
        routed_slots=4,
    )
    plan = plan_placement(units, limits)
    device = DeviceConfig(device="cuda", dtype=DType.BF16, backends=("torch",))
    placed: Any = load_model(source, device, placement=plan)
    store = placed.weight_store
    assert store is not None
    try:
        for want, got in zip(resident._moe_blocks(), placed._moe_blocks(), strict=True):
            cache = got.experts.cache
            assert cache is not None
            for expert in range(resident.config.num_experts):
                key = (got.experts.layer_id, expert)
                pieces = cache.fetch_placed(key, got.experts._piece_specs)
                stored = (*want.experts.gate_up.pieces(expert), *want.experts.down.pieces(expert))
                for piece, original in zip(pieces, stored, strict=True):
                    assert piece.is_cuda
                    same = piece.cpu().view(torch.uint8) == original.view(torch.uint8)
                    assert bool(same.all())
        assert store.stats.host_reads > 0
        assert store.stats.file_reads > 0
        slabs = [store.host_slab(unit.name) for unit in store.routed_units()]
        assert all(slab.is_pinned() for slab in slabs if slab is not None)
    finally:
        store.close()


@pytest.mark.unit
@pytest.mark.parametrize("suffix", ["w13_weight_scale", "w2_weight_scale"])
@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.uint8], ids=["nvfp4", "mxfp8"])
def test_experts_in_the_file_are_checked_when_first_read(
    tmp_path: Path, suffix: str, dtype: Any
) -> None:
    """A corrupt scale in the file tier loads, because nothing read it, and fails its first read."""
    tensors = tiny_tensors(tiny_config())
    key = next(k for k, v in tensors.items() if k.endswith(suffix) and v.dtype == dtype)
    scales = tensors[key].clone()
    scales.view(torch.uint8)[-1, -1, -1] = 0xFF  # the last expert: NaN in both formats
    write_checkpoint(tmp_path, config=tiny_config(), tensors=tensors | {key: scales})
    source = ModelSourceConfig(str(tmp_path))
    device = DeviceConfig(device="cpu", dtype=DType.FP32, backends=("torch",))
    with pytest.raises(ModelLoadError, match="corrupt quantization"):
        load_model(source, device)

    write_checkpoint(tmp_path / "good")
    units = load_model(ModelSourceConfig(str(tmp_path / "good")), device).weight_units()
    fixed = sum(u.nbytes for u in units if u.access is WeightAccess.ALWAYS)
    rows = sum(u.nbytes for u in units if u.access is WeightAccess.ROWS)
    limits = PlacementLimits(
        device_bytes=fixed + 4 * max(u.slab_bytes for u in units) + 4096,
        host_bytes=rows + 64 * 1024,
        file_tier=True,
        routed_slots=2,
    )
    plan = plan_placement(units, limits)
    placed = load_model(source, device, placement=plan)
    store = placed.weight_store
    assert store is not None
    in_file = [u for u, t in zip(plan.units, plan.tiers, strict=True) if t is WeightTier.FILE]
    layer = int(key.split("layers.")[1].split(".")[0])
    bad = f"layers.{layer}.mlp.experts.{placed.config.num_experts - 1}"
    assert bad in {unit.name for unit in in_file}
    try:
        for unit in in_file:
            memory = torch.empty(unit.slab_bytes, dtype=torch.uint8)
            for _ in range(2):  # a refused unit is refused again
                if unit.name == bad:
                    with pytest.raises(ModelLoadError, match="corrupt quantization"):
                        store.read_into(unit.name, memory)
                else:
                    store.read_into(unit.name, memory)
    finally:
        store.close()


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


# ---------------------------------------------------------------------------
# F08: Engine-level ModelOpt WeightPlacement (Config -> plan_engine -> LLM)
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_placement_units_rejects_generic_modelopt_checkpoint() -> None:
    """F08: only Inkling 2 ModelOpt NVFP4/MXFP8 experts are allowed; generic modelopt fails."""
    from ayaka.core.errors import ConfigError
    from ayaka.engine.weight_placement import placement_units

    class _FakeQuant:
        producer = "modelopt"
        name = "modelopt-generic"
        weight_dtype = DType.FP4_E2M1
        block = (1, 16)
        scale_layout = "block"
        is_w4a16 = False
        group_size = None

    class _FakeConfig:
        inkling = None

    class _FakeModel:
        quant_format = _FakeQuant()
        config = _FakeConfig()

    with pytest.raises(ConfigError, match="modelopt-generic") as exc_info:
        placement_units(_FakeModel())  # type: ignore[arg-type]
    assert exc_info.value.code == "PLACEMENT_UNSUPPORTED"


@pytest.mark.gpu
def test_inkling2_weight_placement_auto_end_to_end_and_scale_check(tmp_path: Path) -> None:
    """F08: plan_engine -> LLM.from_config -> generate with weight_placement='auto' on CUDA."""
    from ayaka.configs.cache import CacheConfig
    from ayaka.configs.engine import EngineConfig
    from ayaka.configs.host_memory import HostMemoryConfig
    from ayaka.configs.scheduler import SchedulerConfig
    from ayaka.core.errors import ModelLoadError
    from ayaka.core.params import SamplingParams
    from ayaka.engine.build import plan_engine
    from ayaka.engine.llm import LLM
    from inkling_support import tiny_config, tiny_tensors
    from tiny_model import tiny_tokenizer

    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")

    raw = tiny_config(
        unpadded_vocab_size=300,
        vocab_size=308,
        head_dim=64,
        swa_head_dim=64,
        model_max_length=1024,
    ) | {"image_token_id": 1}
    tensors = tiny_tensors(raw)
    tensors["model.llm.unembed.weight"][:32] = 0
    tensors["model.llm.unembed.weight"][127:] = 0
    base_dir = tmp_path / "base"
    write_checkpoint(base_dir, config=raw, tensors=tensors)

    def make_cfg(model_dir: Path, placement: Literal["off", "auto"]) -> EngineConfig:
        return EngineConfig(
            source=ModelSourceConfig(str(model_dir)),
            device=DeviceConfig(
                device="cuda", dtype=DType.BF16, backends=("cuda", "torch"), cuda_graph=False
            ),
            host_memory=HostMemoryConfig(weight_placement=placement),
            cache=CacheConfig(block_size=16, kv_dtype="auto", num_blocks=65),
            scheduler=SchedulerConfig(max_running=1, max_tokens_per_step=64),
        )

    tok = tiny_tokenizer()
    params = SamplingParams(temperature=0, max_tokens=6, ignore_eos=True)
    with LLM.from_config(make_cfg(base_dir, "off"), tokenizer=tok) as llm:
        res_off = llm.generate("abcde " * 40, params)
        assert not isinstance(res_off, list)
        want = tuple(res_off.outputs[0].token_ids)

    auto_cfg = make_cfg(base_dir, "auto")
    plan = plan_engine(auto_cfg)
    assert plan.placement is not None
    with LLM.from_config(auto_cfg, tokenizer=tok) as llm:
        res_auto = llm.generate("abcde " * 40, params)
        assert not isinstance(res_auto, list)
        got = tuple(res_auto.outputs[0].token_ids)
    assert got == want

    # Corrupt NVFP4 block scale must be rejected even when experts are placed on meta/DEVICE/HOST.
    bad_dir = tmp_path / "bad_scale"
    bad_tensors = {k: v.clone() for k, v in tensors.items()}
    scale_key = next(
        k
        for k, v in bad_tensors.items()
        if k.endswith("w13_weight_scale") and v.dtype == torch.float8_e4m3fn
    )
    bad_tensors[scale_key][0, 0, 0] = torch.tensor(float("nan"), dtype=torch.float32).to(
        torch.float8_e4m3fn
    )
    write_checkpoint(bad_dir, config=raw, tensors=bad_tensors)
    with (
        pytest.raises(ModelLoadError, match="corrupt quantization"),
        LLM.from_config(make_cfg(bad_dir, "auto"), tokenizer=tok),
    ):
        pass


# ---------------------------------------------------------------------------
# F09: PrunedHead v2 softcap saturation tie-breaking parity
# ---------------------------------------------------------------------------


@pytest.mark.gpu
def test_pruned_head_v2_softcap_saturation_tie_breaking_and_topk() -> None:
    """F09: saturated logits keep exact dense FP32/BF16 softcap tie-breaking and graph parity."""
    if not torch.cuda.is_available() or not cuda_kernels.has_pruned_head_v2():
        pytest.skip("CUDA device and pruned_head v2 kernel required")
    device = torch.device("cuda")
    torch.manual_seed(77)

    # Exact saturation regression: dense tanh(320/30)*30 == tanh(400/30)*30 == 30.0 -> id 0 wins.
    head = torch.zeros((4096, 128), dtype=torch.float32, device=device)
    head[:, 1:] = torch.randn((4096, 127), device=device) * 0.01
    head[0, 0] = 320.0
    head[1, 0] = 400.0
    q = torch.zeros((1, 128), dtype=torch.float32, device=device)
    q[0, 0] = 1.0
    pruned = PrunedHead(head, logit_softcap=30.0)
    out_id = torch.empty(1, dtype=torch.int64, device=device)
    pruned.argmax(q, out_id)
    dense = (torch.tanh((q @ head.T) / 30.0) * 30.0)[0]
    assert int(out_id.item()) == int(dense.argmax().item()) == 0

    for dtype in (torch.float32, torch.bfloat16):
        for vocab in (300, 4096):
            torch.manual_seed(99 + vocab)
            h = (torch.randn((vocab, 128), device=device) * 0.02).to(dtype)
            h[0, 0] = 320.0
            h[1, 0] = 400.0
            h[2, 0] = 350.0
            h[3, 0] = -320.0
            h[4, 0] = -400.0
            h[5, 0] = 55.0
            h[6, 0] = 55.0
            h = h.to(dtype)
            hp = PrunedHead(h, logit_softcap=30.0)
            for q_val in (1.0, -1.0, 0.5):
                qv = torch.zeros((1, 128), dtype=dtype, device=device)
                qv[0, 0] = q_val
                dense_v = (torch.tanh((qv.float() @ h.float().T) / 30.0) * 30.0)[0]
                hp.argmax(qv, out_id)
                assert int(out_id.item()) == int(dense_v.argmax().item())
                for k in (1, 2, 8, 16, 32, 64):
                    o_ids = torch.empty(k, dtype=torch.int64, device=device)
                    o_vals = torch.empty(k, dtype=torch.float32, device=device)
                    hp.topk(qv, k, o_ids, o_vals)
                    order = torch.sort(dense_v, descending=True, stable=True).indices[:k]
                    if dtype is torch.float32:
                        assert o_ids.tolist() == order.tolist()
                    torch.testing.assert_close(o_vals, dense_v[order], atol=1e-5, rtol=1e-5)

    # CUDA Graph replay preserves exact saturation tie-break.
    fed = q.clone()
    g_out = torch.empty(1, dtype=torch.int64, device=device)
    pruned.argmax(fed, g_out)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        pruned.argmax(fed, g_out)
    g_out.fill_(-1)
    graph.replay()
    torch.cuda.synchronize()
    assert int(g_out.item()) == 0
