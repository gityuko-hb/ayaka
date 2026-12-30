"""SealKV and SealKV Tiered integration tests for Inkling 2 global relative-attention runs."""

from __future__ import annotations

from typing import Any

import pytest

torch: Any = pytest.importorskip("torch")

from ayaka.core.types import KVLayoutKind  # noqa: E402
from ayaka.kvcache.sealkv import (  # noqa: E402
    SEALKV_BLOCK_SIZE,
    SealKVPool,
    SealKVSpec,
    sealkv_seal_reference,
    sealkv_unseal_reference,
)
from ayaka.kvcache.sealkv_groups import GroupDirectory  # noqa: E402
from ayaka.kvcache.sealkv_host_tier import ActiveColdSlabStore  # noqa: E402
from ayaka.kvcache.sealkv_index import GroupIndexPool, ReadMode  # noqa: E402
from ayaka.kvcache.sealkv_manager import SealKVSessionManager  # noqa: E402
from ayaka.ops.sealkv_tiered import merge_partials_fp32, partial_from_scores  # noqa: E402
from ayaka.utils.dtypes import DType  # noqa: E402


def _reference_relative_attention(
    q: Any,
    rel_states: Any,
    rel_profile: Any,
    sinks: Any,
    k: Any,
    v: Any,
    positions: Any,
    *,
    scale: float,
) -> Any:
    """Exact FP32 relative-position attention with per-query sinks."""
    r_cnt, h_q, _ = q.shape
    t_len, h_kv, _ = k.shape
    group = h_q // h_kv
    k_exp = k.float().repeat_interleave(group, dim=1)
    v_exp = v.float().repeat_interleave(group, dim=1)
    scores = torch.einsum("rhd,thd->rht", q.float() * scale, k_exp)
    dist = positions.long()[:, None] - torch.arange(t_len, device=q.device)[None, :]
    extent = int(rel_profile.shape[1])
    bias = torch.nn.functional.pad(torch.matmul(rel_states.float(), rel_profile.float()), (0, 1))
    idx = dist.clamp(0, extent)[:, None, :].expand(r_cnt, h_q, t_len)
    scores = scores + bias.gather(-1, idx)
    scores = scores.masked_fill((dist < 0)[:, None, :], float("-inf"))
    with_sink = torch.cat((scores, sinks.float().unsqueeze(-1)), dim=-1)
    probs = torch.softmax(with_sink, dim=-1)[..., :-1]
    return torch.einsum("rht,thd->rhd", probs, v_exp)


@pytest.mark.unit
def test_merge_partials_fp32_supports_2d_per_query_sinks() -> None:
    torch.manual_seed(5)
    b, h, t1, t2, d = 3, 4, 6, 5, 16
    s1 = torch.randn(b, h, t1)
    v1 = torch.randn(b, h, t1, d)
    s2 = torch.randn(b, h, t2)
    v2 = torch.randn(b, h, t2, d)
    sinks_2d = torch.randn(b, h)

    p1 = partial_from_scores(s1, v1)
    p2 = partial_from_scores(s2, v2)
    merged = merge_partials_fp32((p1, p2), sinks=sinks_2d)
    got = merged.u / merged.l.unsqueeze(-1)

    all_s = torch.cat((s1, s2, sinks_2d.unsqueeze(-1)), dim=-1)
    probs = torch.softmax(all_s, dim=-1)[..., :-1]
    all_v = torch.cat((v1, v2), dim=2)
    want = torch.einsum("bht,bhtd->bhd", probs, all_v)
    torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)


def _run_sealkv_tiered_relative_parity(
    device_str: str, read_mode: ReadMode, *, codec: str = "sealkv_k4v2"
) -> None:
    torch.manual_seed(2026)
    device = torch.device(device_str)
    num_layers = 1
    h_q, h_kv, head_dim, d_rel = 4, 2, 64, 4
    scale = head_dim**-0.5
    # 576 prompt tokens -> 36 blocks:
    #   blocks  0..3  (tokens   0..63)  : raw sink (GPU)
    #   blocks  4..7  (tokens  64..127) : sealed middle (GPU, unaligned prefix)
    #   blocks  8..15 (tokens 128..255) : cold group 0 (HOST, FAR at pos=576 when extent=192)
    #   blocks 16..23 (tokens 256..383) : cold group 1 (HOST, FAR at pos=576 when extent=192)
    #   blocks 24..31 (tokens 384..511) : cold group 2 (HOST, NEAR at pos=576 when extent=192)
    #   blocks 32..35 (tokens 512..575) : raw window (GPU)
    prompt_len = 576
    rel_extent = 192

    spec = SealKVSpec(
        num_layers=num_layers,
        num_kv_heads=h_kv,
        head_dim=head_dim,
        dtype=DType.FP32,
        layout=KVLayoutKind.NHD,
        codec=codec,
        sink_blocks=4,
        window_blocks=4,
    )
    pool = SealKVPool(spec, num_raw_blocks=64, num_sealed_blocks=64, device=device)
    mgr = SealKVSessionManager(pool, model_id="test/inkling2-sealkv", enable_prefix_cache=True)
    directory = GroupDirectory(16)
    host_store = ActiveColdSlabStore(
        spec, max_slots=16, max_batch=2, max_stage_groups=4, device=device
    )
    index_pool = GroupIndexPool(spec, max_slots=16, layout="guard_box4", device=device)
    mgr.attach_tiered(
        directory=directory,
        host_store=host_store,
        index_pool=index_pool,
        group_budget=1,
        read_mode=read_mode,
        guard_policy="calibrated",
        guard_eps=0.02,
    )

    tokens = list(range(100, 100 + prompt_len))
    mgr.register_pending("req-ink", tokens)
    k_all = torch.randn(prompt_len + 1, h_kv, head_dim, device=device)
    v_all = torch.randn(prompt_len + 1, h_kv, head_dim, device=device)
    rel_profile = torch.randn(d_rel, rel_extent, device=device) * 0.5
    layer_map = {0: 0}

    pos = 0
    while pos < prompt_len:
        end = min(prompt_len, pos + 128)
        rows = end - pos
        req_of = torch.zeros(rows, dtype=torch.int32, device=device)
        row_pos = torch.arange(pos, end, dtype=torch.int32, device=device)
        view = mgr.make_step_view(["req-ink"], layer_map, [end], req_of, row_pos, is_decode=False)
        view.store_raw(0, k_all[pos:end], v_all[pos:end])
        q_p = torch.randn(rows, h_q, head_dim, device=device)
        rel_p = torch.randn(rows, h_q, d_rel, device=device)
        sinks_p = torch.randn(rows, h_q, device=device)
        out_p = torch.empty_like(q_p)
        view.attend_relative(0, q_p, rel_p, rel_profile, sinks_p, out_p, scale=scale)
        assert torch.isfinite(out_p).all()
        mgr.seal_eligible("req-ink", computed_tokens=end)
        pos = end

    # Verify all 3 cold groups were offloaded to host RAM (2 FAR + 1 NEAR)
    assert mgr.has_cold_groups(["req-ink"])
    assert len(mgr.request_cold_slots("req-ink")) == 3

    mgr.append_tokens("req-ink", [999])
    dec_pos = prompt_len
    view_d = mgr.make_step_view(
        ["req-ink"],
        layer_map,
        [dec_pos + 1],
        torch.zeros(1, dtype=torch.int32, device=device),
        torch.tensor([dec_pos], dtype=torch.int32, device=device),
        is_decode=True,
    )
    view_d.store_raw(0, k_all[dec_pos : dec_pos + 1], v_all[dec_pos : dec_pos + 1])

    q_d = torch.randn(1, h_q, head_dim, device=device)
    rel_d = torch.randn(1, h_q, d_rel, device=device)
    sinks_d = torch.randn(1, h_q, device=device)
    out_d = torch.empty_like(q_d)
    view_d.attend_relative(0, q_d, rel_d, rel_profile, sinks_d, out_d, scale=scale)

    stats = mgr.tiered_stats()
    assert stats.active
    assert stats.groups_requested_total > 0

    # Exact unsealed KV ground truth (raw sink/window + unsealed sealed/cold blocks)
    k_gt = k_all[: dec_pos + 1].clone()
    v_gt = v_all[: dec_pos + 1].clone()
    signs = mgr.pool.signs_tensor
    mid_k = k_all[64:512].reshape(28, SEALKV_BLOCK_SIZE, h_kv, head_dim)
    mid_v = v_all[64:512].reshape(28, SEALKV_BLOCK_SIZE, h_kv, head_dim)
    sk_ref = sealkv_seal_reference(mid_k, signs, bits=spec.k_bits, codec=spec.codec)
    sv_ref = sealkv_seal_reference(mid_v, signs, bits=spec.v_bits, codec=spec.codec)
    k_gt[64:512] = sealkv_unseal_reference(
        sk_ref, signs, head_dim=head_dim, bits=spec.k_bits, dtype=torch.float32, codec=spec.codec
    ).reshape(448, h_kv, head_dim)
    v_gt[64:512] = sealkv_unseal_reference(
        sv_ref, signs, head_dim=head_dim, bits=spec.v_bits, dtype=torch.float32, codec=spec.codec
    ).reshape(448, h_kv, head_dim)

    want_d = _reference_relative_attention(
        q_d,
        rel_d,
        rel_profile,
        sinks_d,
        k_gt,
        v_gt,
        torch.tensor([dec_pos], dtype=torch.int64, device=device),
        scale=scale,
    )
    if read_mode == "full":
        torch.testing.assert_close(out_d, want_d, atol=2e-4, rtol=2e-4)
    elif read_mode == "guard":
        torch.testing.assert_close(out_d, want_d, atol=5e-2, rtol=5e-2)
    else:
        assert torch.isfinite(out_d).all()
        l2_err = float((out_d.float() - want_d.float()).norm(dim=-1).max().item())
        assert l2_err < 0.35
    mgr.release("req-ink")


@pytest.mark.unit
@pytest.mark.parametrize("read_mode", ["full", "tail", "guard"])
def test_sealkv_tiered_inkling2_relative_attention_cpu(read_mode: ReadMode) -> None:
    _run_sealkv_tiered_relative_parity("cpu", read_mode)


@pytest.mark.gpu
@pytest.mark.parametrize("read_mode", ["full", "tail", "guard"])
def test_sealkv_tiered_inkling2_relative_attention_gpu(read_mode: ReadMode) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    _run_sealkv_tiered_relative_parity("cuda", read_mode)


@pytest.mark.unit
def test_hot_partial_relative_tiled_matches_dense_reference() -> None:
    """F10: tiled GQA online-softmax matches exact FP32 dense reference incl. empty rows."""
    from ayaka.kvcache.sealkv_manager import _hot_partial_relative, _KVTile

    torch.manual_seed(123)
    num_rows, h_q, h_kv, head_dim, d_rel, t_hot, extent = 140, 8, 2, 32, 4, 300, 128
    scale = head_dim**-0.5
    q = torch.randn(num_rows, h_q, head_dim, dtype=torch.bfloat16)
    rel_states = torch.randn(num_rows, h_q, d_rel)
    rel_profile = torch.randn(d_rel, extent) * 0.25
    k = torch.randn(t_hot, h_kv, head_dim)
    v = torch.randn(t_hot, h_kv, head_dim)
    tok_pos = torch.arange(10, 10 + t_hot, dtype=torch.int64)
    # Include rows strictly before tok_pos[0] (all-masked -> l == 0, m == -inf).
    row_pos = torch.cat(
        (torch.tensor([0, 5]), torch.linspace(10, 10 + t_hot - 1, num_rows - 2).long())
    )
    sinks = torch.randn(num_rows, h_q)

    part = _hot_partial_relative(
        q,
        rel_states,
        rel_profile,
        (_KVTile(k[i : i + 64], v[i : i + 64], tok_pos[i : i + 64]) for i in range(0, t_hot, 64)),
        row_pos,
        scale=scale,
    )
    assert torch.isfinite(part.u).all()
    assert (part.l[:2] == 0.0).all()
    assert torch.isneginf(part.m[:2]).all()

    # Compare non-empty rows against exact dense FP32 reference.
    merged = merge_partials_fp32((part,), sinks=sinks)
    got = (merged.u / merged.l.unsqueeze(-1))[2:]
    k_exp = k.float().repeat_interleave(h_q // h_kv, dim=1)
    v_exp = v.float().repeat_interleave(h_q // h_kv, dim=1)
    scores = torch.einsum("rhd,thd->rht", q[2:].float() * scale, k_exp)
    dist = row_pos[2:, None] - tok_pos[None, :]
    bias = torch.nn.functional.pad(
        torch.matmul(rel_states[2:].float(), rel_profile.float()), (0, 1)
    )
    scores = scores + bias.gather(-1, dist.clamp(0, extent)[:, None, :].expand(-1, h_q, -1))
    scores = scores.masked_fill((dist < 0)[:, None, :], float("-inf"))
    probs = torch.softmax(torch.cat((scores, sinks[2:].float().unsqueeze(-1)), dim=-1), dim=-1)[
        ..., :-1
    ]
    want = torch.einsum("rht,thd->rhd", probs, v_exp)
    torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)


@pytest.mark.gpu
def test_hot_partial_relative_memory_bounded_on_gpu() -> None:
    """F10: Inkling shape n=2048 stays well under 512 MiB (was 48 GiB materialized V)."""
    from ayaka.kvcache.sealkv_manager import _dense_kv_tiles, _hot_partial_relative

    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    n = 2048
    q = torch.zeros((n, 24, 128), device="cuda", dtype=torch.bfloat16)
    k = torch.zeros((n, 8, 128), device="cuda")
    rp = torch.arange(n, device="cuda")
    res = _hot_partial_relative(
        q,
        torch.zeros((n, 24, 16), device="cuda"),
        torch.zeros((16, 1024), device="cuda"),
        _dense_kv_tiles(k, k, rp),
        rp,
        scale=0.125,
    )
    torch.cuda.synchronize()
    peak_mib = torch.cuda.max_memory_allocated() / 2**20
    assert res.u.shape == (n, 24, 128)
    assert peak_mib < 512.0


@pytest.mark.unit
@pytest.mark.parametrize("rel_extent", [192, 1024])
@pytest.mark.parametrize("read_mode", ["full", "guard", "tail"])
def test_sealkv_tiered_relative_counts_near_and_far_groups(
    rel_extent: int, read_mode: ReadMode
) -> None:
    """F12: near-only (rel_extent=1024) and mixed (rel_extent=192) count all cold reads."""
    torch.manual_seed(2026)
    device = torch.device("cpu")
    h_q, h_kv, head_dim, d_rel = 4, 2, 64, 4
    scale = head_dim**-0.5
    prompt_len = 576
    spec = SealKVSpec(
        num_layers=1,
        num_kv_heads=h_kv,
        head_dim=head_dim,
        dtype=DType.FP32,
        layout=KVLayoutKind.NHD,
        codec="sealkv_k4v2",
        sink_blocks=4,
        window_blocks=4,
    )
    pool = SealKVPool(spec, num_raw_blocks=64, num_sealed_blocks=64, device=device)
    mgr = SealKVSessionManager(pool, model_id="test/inkling2-f12", enable_prefix_cache=True)
    mgr.attach_tiered(
        directory=GroupDirectory(32),
        host_store=ActiveColdSlabStore(
            spec, max_slots=32, max_batch=2, max_stage_groups=4, device=device
        ),
        index_pool=GroupIndexPool(spec, max_slots=32, layout="guard_box4", device=device),
        group_budget=1,
        read_mode=read_mode,
        guard_policy="calibrated",
        guard_eps=0.02,
    )
    for req_id in ("req-f12-a", "req-f12-b"):
        mgr.register_pending(req_id, list(range(100, 100 + prompt_len)))
    k_all = torch.randn(2, prompt_len + 1, h_kv, head_dim)
    v_all = torch.randn(2, prompt_len + 1, h_kv, head_dim)
    rel_profile = torch.randn(d_rel, rel_extent) * 0.5
    pos = 0
    while pos < prompt_len:
        end = min(prompt_len, pos + 128)
        rows = end - pos
        for idx, req_id in enumerate(("req-f12-a", "req-f12-b")):
            view = mgr.make_step_view(
                [req_id],
                {0: 0},
                [end],
                torch.zeros(rows, dtype=torch.int32),
                torch.arange(pos, end, dtype=torch.int32),
                is_decode=False,
            )
            view.store_raw(0, k_all[idx, pos:end], v_all[idx, pos:end])
            view.attend_relative(
                0,
                torch.randn(rows, h_q, head_dim),
                torch.randn(rows, h_q, d_rel),
                rel_profile,
                torch.randn(rows, h_q),
                torch.empty(rows, h_q, head_dim),
                scale=scale,
            )
            mgr.seal_eligible(req_id, computed_tokens=end)
        pos = end
    # Batched multi-request decode with two requests sharing the step.
    for req_id in ("req-f12-a", "req-f12-b"):
        mgr.append_tokens(req_id, [999])
    view_d = mgr.make_step_view(
        ["req-f12-a", "req-f12-b"],
        {0: 0},
        [prompt_len + 1, prompt_len + 1],
        torch.tensor([0, 1], dtype=torch.int32),
        torch.tensor([prompt_len, prompt_len], dtype=torch.int32),
        is_decode=True,
    )
    view_d.store_raw(0, k_all[:, prompt_len], v_all[:, prompt_len])
    view_d.attend_relative(
        0,
        torch.randn(2, h_q, head_dim),
        torch.randn(2, h_q, d_rel),
        rel_profile,
        torch.randn(2, h_q),
        torch.empty(2, h_q, head_dim),
        scale=scale,
    )
    stats = mgr.tiered_stats()
    # Both extents must count every cold group requested/read per request (2 * 518 = 1036 for full).
    if read_mode == "full":
        assert stats.groups_requested_total == 1036
        assert stats.groups_read_total == 1036
    else:
        assert stats.groups_requested_total == 1036
        assert 0 < stats.groups_read_total <= stats.groups_requested_total
    assert stats.h2d_bytes_total > 0
    for req_id in ("req-f12-a", "req-f12-b"):
        mgr.release(req_id)


@pytest.mark.unit
def test_sealkv_tiered_inkling2_rejects_explicit_cuda_graph(tmp_path: Any) -> None:
    """F11: plan_engine rejects explicit cuda_graph=True and auto-disables cuda_graph=None."""
    from ayaka.configs.cache import CacheConfig
    from ayaka.configs.device import DeviceConfig
    from ayaka.configs.engine import EngineConfig
    from ayaka.configs.host_memory import HostMemoryConfig
    from ayaka.configs.model_source import ModelSourceConfig
    from ayaka.configs.scheduler import SchedulerConfig
    from ayaka.core.errors import ConfigError
    from ayaka.engine.build import _resolve_sealkv_graphs
    from ayaka.model_loader.loader import read_model_config
    from inkling_support import write_checkpoint

    write_checkpoint(tmp_path)
    model_cfg = read_model_config(ModelSourceConfig(str(tmp_path)))

    def make_cfg(graph: bool | None) -> EngineConfig:
        return EngineConfig(
            source=ModelSourceConfig(str(tmp_path)),
            device=DeviceConfig(
                device="cuda", dtype=DType.BF16, cuda_graph=graph, graph_buckets=(1,)
            ),
            host_memory=HostMemoryConfig(weight_placement="off"),
            cache=CacheConfig(
                block_size=16,
                kv_dtype="sealkv_k4v2",
                sealkv_tiered=True,
                sealkv_group_budget=2,
            ),
            scheduler=SchedulerConfig(max_running=1, max_tokens_per_step=64),
        )

    with pytest.raises(ConfigError, match=r"GRAPH_INCOMPATIBLE|eager execution"):
        _resolve_sealkv_graphs(make_cfg(True), model_cfg)
    resolved = _resolve_sealkv_graphs(make_cfg(None), model_cfg)
    assert resolved.device.cuda_graph is False


def _resident_manager(
    device: Any, codec: str, layout: KVLayoutKind, blocks: int, heads: int = 2, dim: int = 64
) -> SealKVSessionManager:
    spec = SealKVSpec(
        num_layers=1,
        num_kv_heads=heads,
        head_dim=dim,
        dtype=DType.BF16,
        layout=layout,
        codec=codec,
        sink_blocks=4,
        window_blocks=4,
    )
    pool = SealKVPool(spec, num_raw_blocks=80, num_sealed_blocks=blocks, device=device)
    return SealKVSessionManager(pool, model_id="test/inkling2-tiles", enable_prefix_cache=False)


def _fill(mgr: SealKVSessionManager, device: Any, tokens: int, heads: int, dim: int) -> Any:
    """Prefill ``tokens`` random positions; return the last step's view."""
    mgr.register_pending("r", list(range(tokens)))
    view: Any = None
    for start in range(0, tokens, 256):
        end = min(tokens, start + 256)
        view = mgr.make_step_view(
            ["r"],
            {0: 0},
            [end],
            torch.zeros(end - start, dtype=torch.int32, device=device),
            torch.arange(start, end, dtype=torch.int32, device=device),
            is_decode=False,
        )
        kv = torch.randn(2, end - start, heads, dim, dtype=torch.bfloat16, device=device)
        view.store_raw(0, kv[0], kv[1])
        if end < tokens:
            mgr.seal_eligible("r", computed_tokens=end)
    return view


def _check_hot_tiles(device: Any, codec: str, layout: KVLayoutKind) -> None:
    from ayaka.kvcache.sealkv_manager import _hot_kv_tiles

    torch.manual_seed(3)
    tokens = 1500  # 94 blocks: 4 raw, more than one tile of sealed ones, raw, the last one partial
    mgr = _resident_manager(device, codec, layout, blocks=128)
    row = _fill(mgr, device, tokens, 2, 64).block_table[0]
    pool, buf = mgr.pool, mgr.pool.buffers(0)
    assert int((row < 0).sum()) > 64

    wanted_k: list[Any] = []
    wanted_v: list[Any] = []
    for block_id in row.tolist():
        for raw, sealed, bits, into in (
            (buf.raw_k, buf.sealed_k, buf.k_bits, wanted_k),
            (buf.raw_v, buf.sealed_v, buf.v_bits, wanted_v),
        ):
            if block_id > 0:
                block = raw[block_id]
                into.append(
                    (block if layout is KVLayoutKind.NHD else block.transpose(0, 1)).float()
                )
            else:
                into.append(
                    sealkv_unseal_reference(
                        sealed[-block_id][None],
                        buf.signs,
                        head_dim=64,
                        bits=bits,
                        dtype=torch.float32,
                        codec=pool.spec.codec,
                    )[0]
                )
    # Every tile may reuse the memory of the one before, so copy while iterating.
    tiles = [
        (t.k.clone(), t.v.clone(), t.positions.clone(), t.last)
        for t in _hot_kv_tiles(pool, 0, row, tokens)
    ]
    assert max(len(t[2]) for t in tiles) <= 1024
    assert [t[3] for t in tiles] == [int(t[2][-1]) for t in tiles]
    positions = torch.cat([t[2] for t in tiles])
    assert torch.equal(positions, torch.arange(tokens, device=device))
    torch.testing.assert_close(
        torch.cat([t[0] for t in tiles]), torch.cat(wanted_k)[:tokens], atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(
        torch.cat([t[1] for t in tiles]), torch.cat(wanted_v)[:tokens], atol=1e-5, rtol=1e-5
    )


@pytest.mark.unit
@pytest.mark.parametrize("layout", [KVLayoutKind.NHD, KVLayoutKind.HND])
@pytest.mark.parametrize("codec", ["sealkv_k4v2", "sealkv_v2_k4v2"])
def test_hot_tiles_yield_every_token_once_cpu(codec: str, layout: KVLayoutKind) -> None:
    _check_hot_tiles(torch.device("cpu"), codec, layout)


@pytest.mark.gpu
@pytest.mark.parametrize("layout", [KVLayoutKind.NHD, KVLayoutKind.HND])
@pytest.mark.parametrize("codec", ["sealkv_k4v2", "sealkv_v2_k4v2"])
def test_hot_tiles_yield_every_token_once_gpu(codec: str, layout: KVLayoutKind) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    _check_hot_tiles(torch.device("cuda"), codec, layout)


@pytest.mark.gpu
def test_resident_relative_attention_memory_does_not_grow_with_the_context() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    device = torch.device("cuda")
    grown: list[int] = []
    for tokens in (2048, 16384):
        mgr = _resident_manager(
            device, "sealkv_k4v2", KVLayoutKind.NHD, blocks=1100, heads=8, dim=128
        )
        view = _fill(mgr, device, tokens, 8, 128)
        rows = 256
        q = torch.randn(rows, 24, 128, dtype=torch.bfloat16, device=device)
        out = torch.empty_like(q)
        states = torch.randn(rows, 24, 16, device=device)
        profile = torch.randn(16, 1024, device=device)
        sinks = torch.zeros(rows, 24, device=device)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        view.attend_relative(0, q, states, profile, sinks, out, scale=0.09)
        assert torch.isfinite(out).all()
        grown.append(torch.cuda.max_memory_allocated() - before)
    assert grown[1] < grown[0] * 1.1
