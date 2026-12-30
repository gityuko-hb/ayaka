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
