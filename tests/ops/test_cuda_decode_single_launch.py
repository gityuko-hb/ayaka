"""Single-launch Split-KV decode attention: paged decode and SealKV decode via atomic counters."""

from __future__ import annotations

import ctypes
from typing import Any

import pytest

torch: Any = pytest.importorskip("torch")

from ayaka.core.types import KVLayoutKind  # noqa: E402
from ayaka.ops.backends.cuda import _workspaces, kernels  # noqa: E402


@pytest.fixture(autouse=True)
def _needs_single_launch_decode() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    if not kernels.is_available():
        pytest.skip("native CUDA library not available")
    lib = kernels._load_library()
    if lib is None or not hasattr(lib, "ayaka_paged_decode_splitkv_ex"):
        pytest.skip("native library has no single-launch decode entrypoints")


def _paged_inputs(
    *,
    batch: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    kv_lens: list[int],
    dtype: Any = torch.bfloat16,
    layout: KVLayoutKind = KVLayoutKind.NHD,
    is_fp8: bool = False,
    with_sinks: bool = False,
    block_size: int = 16,
) -> dict[str, Any]:
    torch.manual_seed(17)
    max_len = max(max(kv_lens, default=0), block_size)
    max_blocks = (max_len + block_size - 1) // block_size
    total_blocks = batch * max_blocks + 2
    q = torch.randn((batch, num_heads, head_dim), dtype=dtype, device="cuda") * 0.2
    cache_shape = (
        (total_blocks, block_size, num_kv_heads, head_dim)
        if layout is KVLayoutKind.NHD
        else (total_blocks, num_kv_heads, block_size, head_dim)
    )
    if is_fp8:
        k_cache = (torch.randn(cache_shape, dtype=torch.float32, device="cuda") * 0.25).to(
            torch.float8_e4m3fn
        )
        v_cache = (torch.randn(cache_shape, dtype=torch.float32, device="cuda") * 0.25).to(
            torch.float8_e4m3fn
        )
    else:
        k_cache = torch.randn(cache_shape, dtype=dtype, device="cuda") * 0.25
        v_cache = torch.randn(cache_shape, dtype=dtype, device="cuda") * 0.25
    bt = torch.arange(1, batch * max_blocks + 1, dtype=torch.int32, device="cuda").view(
        batch, max_blocks
    )
    lens = torch.tensor(kv_lens, dtype=torch.int32, device="cuda")
    sinks = (
        torch.randn((num_heads,), dtype=torch.float32, device="cuda") * 0.5 if with_sinks else None
    )
    return {
        "q": q,
        "k_cache": k_cache,
        "v_cache": v_cache,
        "block_table": bt,
        "kv_lengths": lens,
        "sinks": sinks,
        "block_size": block_size,
        "layout": layout,
        "is_fp8": is_fp8,
        "scale": head_dim**-0.5,
    }


def _call_paged_raw(
    inp: dict[str, Any],
    out: Any,
    *,
    num_splits: int,
    po: Any,
    pm: Any,
    pl: Any,
    counters: Any | None,
    window: int | None = None,
) -> None:
    lib = kernels._load_library()
    assert lib is not None
    q = inp["q"]
    k_cache = inp["k_cache"]
    v_cache = inp["v_cache"]
    bt = inp["block_table"]
    lens = inp["kv_lengths"]
    sinks = inp["sinks"]
    layout = inp["layout"]
    batch, num_heads, head_dim = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    num_kv_heads = int(k_cache.shape[2] if layout is KVLayoutKind.NHD else k_cache.shape[1])
    layout_code = kernels._LAYOUT_NHD if layout is KVLayoutKind.NHD else kernels._LAYOUT_HND
    rc = int(
        lib.ayaka_paged_decode_splitkv_ex(
            ctypes.c_void_p(q.data_ptr()),
            ctypes.c_void_p(k_cache.data_ptr()),
            ctypes.c_void_p(v_cache.data_ptr()),
            ctypes.c_void_p(bt.data_ptr()),
            ctypes.c_void_p(lens.data_ptr()),
            ctypes.c_void_p(sinks.data_ptr()) if sinks is not None else ctypes.c_void_p(0),
            ctypes.c_void_p(po.data_ptr()),
            ctypes.c_void_p(pm.data_ptr()),
            ctypes.c_void_p(pl.data_ptr()),
            ctypes.c_void_p(counters.data_ptr()) if counters is not None else ctypes.c_void_p(0),
            ctypes.c_void_p(out.data_ptr()),
            batch,
            num_heads,
            num_kv_heads,
            head_dim,
            int(inp["block_size"]),
            int(bt.shape[1]),
            int(num_splits),
            layout_code,
            kernels._dtype_code(q),
            1 if inp["is_fp8"] else 0,
            float(inp["scale"]),
            1.0,
            1.0,
            int(window) if window is not None else 0,
            ctypes.c_void_p(kernels._current_stream_ptr(q)),
        )
    )
    assert rc == 0


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("num_heads", "num_kv_heads", "head_dim", "dtype", "is_fp8", "layout"),
    [
        (32, 8, 128, torch.bfloat16, False, KVLayoutKind.NHD),
        (28, 4, 128, torch.float16, False, KVLayoutKind.HND),
        (32, 8, 128, torch.bfloat16, True, KVLayoutKind.NHD),
        (16, 4, 64, torch.bfloat16, False, KVLayoutKind.NHD),
        (8, 8, 256, torch.bfloat16, False, KVLayoutKind.NHD),
        (8, 4, 192, torch.bfloat16, False, KVLayoutKind.NHD),  # fallback stage1 path
        (8, 4, 128, torch.float32, False, KVLayoutKind.NHD),  # fallback FP32 path
    ],
)
def test_paged_decode_single_launch_matches_two_launch_and_resets_counters(
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    dtype: Any,
    is_fp8: bool,
    layout: KVLayoutKind,
) -> None:
    # Include a kv_len==0 padding row and a short row (< num_splits) alongside long rows.
    kv_lens = [0, 3, 257, 1024]
    batch = len(kv_lens)
    splits = 4
    inp = _paged_inputs(
        batch=batch,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        kv_lens=kv_lens,
        dtype=dtype,
        layout=layout,
        is_fp8=is_fp8,
        with_sinks=True,
    )
    po = torch.empty((batch, num_heads, splits, head_dim), dtype=torch.float32, device="cuda")
    pm = torch.empty((batch, num_heads, splits), dtype=torch.float32, device="cuda")
    pl = torch.empty((batch, num_heads, splits), dtype=torch.float32, device="cuda")
    counters = torch.zeros((batch * num_heads,), dtype=torch.int32, device="cuda")

    out_two = torch.empty_like(inp["q"])
    out_one = torch.empty_like(inp["q"])
    _call_paged_raw(inp, out_two, num_splits=splits, po=po, pm=pm, pl=pl, counters=None, window=512)
    _call_paged_raw(
        inp, out_one, num_splits=splits, po=po, pm=pm, pl=pl, counters=counters, window=512
    )
    assert torch.equal(out_one, out_two)
    assert not bool(counters.any())
    assert bool((out_one[0] == 0).all())  # kv_len == 0 row is zeroed


@pytest.mark.gpu
def test_paged_decode_single_launch_graph_replay_and_multistream() -> None:
    kv_lens = [0, 5, 513, 2048]
    batch, num_heads, num_kv_heads, head_dim, splits = 4, 32, 8, 128, 4
    inp = _paged_inputs(
        batch=batch,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        kv_lens=kv_lens,
        with_sinks=True,
    )
    po = torch.empty((batch, num_heads, splits, head_dim), dtype=torch.float32, device="cuda")
    pm = torch.empty((batch, num_heads, splits), dtype=torch.float32, device="cuda")
    pl = torch.empty((batch, num_heads, splits), dtype=torch.float32, device="cuda")
    out_eager = torch.empty_like(inp["q"])
    out_graph = torch.empty_like(inp["q"])

    # Warmup eager once, then capture CUDA graph and replay >= 10 times.
    kernels.paged_decode_splitkv(
        inp["q"],
        inp["k_cache"],
        inp["v_cache"],
        inp["block_table"],
        inp["kv_lengths"],
        out_eager,
        block_size=inp["block_size"],
        layout=inp["layout"],
        is_fp8=False,
        scale=inp["scale"],
        sinks=inp["sinks"],
        num_splits=splits,
        partial_o=po,
        partial_m=pm,
        partial_l=pl,
    )
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        kernels.paged_decode_splitkv(
            inp["q"],
            inp["k_cache"],
            inp["v_cache"],
            inp["block_table"],
            inp["kv_lengths"],
            out_graph,
            block_size=inp["block_size"],
            layout=inp["layout"],
            is_fp8=False,
            scale=inp["scale"],
            sinks=inp["sinks"],
            num_splits=splits,
            partial_o=po,
            partial_m=pm,
            partial_l=pl,
        )
    for _ in range(12):
        inp["q"].normal_()
        g.replay()
        kernels.paged_decode_splitkv(
            inp["q"],
            inp["k_cache"],
            inp["v_cache"],
            inp["block_table"],
            inp["kv_lengths"],
            out_eager,
            block_size=inp["block_size"],
            layout=inp["layout"],
            is_fp8=False,
            scale=inp["scale"],
            sinks=inp["sinks"],
            num_splits=splits,
            partial_o=po,
            partial_m=pm,
            partial_l=pl,
        )
        assert torch.equal(out_graph, out_eager)

    # Multi-stream concurrency: independent streams must not share counters.
    streams = [torch.cuda.Stream() for _ in range(3)]
    pos = [torch.empty_like(po) for _ in range(3)]
    pms = [torch.empty_like(pm) for _ in range(3)]
    pls = [torch.empty_like(pl) for _ in range(3)]
    outs = [torch.empty_like(out_eager) for _ in range(18)]
    torch.cuda.synchronize()
    for i, out in enumerate(outs):
        s_idx = i % 3
        with torch.cuda.stream(streams[s_idx]):
            kernels.paged_decode_splitkv(
                inp["q"],
                inp["k_cache"],
                inp["v_cache"],
                inp["block_table"],
                inp["kv_lengths"],
                out,
                block_size=inp["block_size"],
                layout=inp["layout"],
                is_fp8=False,
                scale=inp["scale"],
                sinks=inp["sinks"],
                num_splits=splits,
                partial_o=pos[s_idx],
                partial_m=pms[s_idx],
                partial_l=pls[s_idx],
            )
    torch.cuda.synchronize()
    assert all(torch.equal(o, out_eager) for o in outs)
    for s in streams:
        key = (torch.cuda.current_device(), int(s.cuda_stream))
        ws = _workspaces._counter_workspaces.get(key)
        assert ws is not None
        assert not bool(ws[: batch * num_heads].any())

    # Capture without a pre-existing counter workspace must not cache the capture-local tensor.
    _workspaces.clear_split_workspaces()
    g2 = torch.cuda.CUDAGraph()
    out_g2 = torch.empty_like(out_eager)
    with torch.cuda.graph(g2):
        kernels.paged_decode_splitkv(
            inp["q"],
            inp["k_cache"],
            inp["v_cache"],
            inp["block_table"],
            inp["kv_lengths"],
            out_g2,
            block_size=inp["block_size"],
            layout=inp["layout"],
            is_fp8=False,
            scale=inp["scale"],
            sinks=inp["sinks"],
            num_splits=splits,
            partial_o=po,
            partial_m=pm,
            partial_l=pl,
        )
    assert not _workspaces._counter_workspaces
    for _ in range(5):
        g2.replay()
        assert torch.equal(out_g2, out_eager)


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("num_heads", "num_kv_heads", "k_bits", "v_bits"),
    [(32, 8, 4, 4), (16, 4, 4, 2), (28, 4, 4, 4)],
)
def test_sealkv_decode_single_launch_matches_two_launch_and_graph(
    num_heads: int, num_kv_heads: int, k_bits: int, v_bits: int
) -> None:
    lib = kernels._load_library()
    assert lib is not None
    assert hasattr(lib, "ayaka_sealkv_paged_decode_splitkv_ml_ex")

    torch.manual_seed(23)
    # Mix kv_len == 0 (padding), kv_len == 10 (idle splits), and long context.
    kv_lens = [0, 10, 160, 512]
    batch, head_dim, block_size, splits = len(kv_lens), 128, 16, 4
    max_blocks = max(kv_lens) // block_size + 1
    total_raw = batch * max_blocks + 4
    raw_k = (
        torch.randn(
            (total_raw, block_size, num_kv_heads, head_dim), dtype=torch.bfloat16, device="cuda"
        )
        * 0.25
    )
    raw_v = (
        torch.randn(
            (total_raw, block_size, num_kv_heads, head_dim), dtype=torch.bfloat16, device="cuda"
        )
        * 0.25
    )
    signs = torch.where(torch.rand((head_dim,), device="cuda") > 0.5, 1.0, -1.0).float()
    # Seal half the blocks, leave half raw so both hot sealed & cold raw paths execute.
    k_rec_bytes = kernels.sealkv_block_bytes(head_dim, k_bits)
    v_rec_bytes = kernels.sealkv_block_bytes(head_dim, v_bits)
    sealed_k = torch.zeros((total_raw, num_kv_heads, k_rec_bytes), dtype=torch.uint8, device="cuda")
    sealed_v = torch.zeros((total_raw, num_kv_heads, v_rec_bytes), dtype=torch.uint8, device="cuda")
    bt = torch.zeros((batch, max_blocks), dtype=torch.int32, device="cuda")
    raw_ids = []
    sealed_ids = []
    next_raw = 1
    next_sealed = 1
    for b, kl in enumerate(kv_lens):
        n_blks = (kl + block_size - 1) // block_size
        for bi in range(n_blks):
            if bi < n_blks - 1 and (bi % 2 == 0):
                raw_ids.append(next_raw)
                sealed_ids.append(next_sealed)
                bt[b, bi] = -next_sealed
                next_raw += 1
                next_sealed += 1
            else:
                bt[b, bi] = next_raw
                next_raw += 1
    if raw_ids:
        src_t = torch.tensor(raw_ids, dtype=torch.int32, device="cuda")
        dst_t = torch.tensor(sealed_ids, dtype=torch.int32, device="cuda")
        kernels.sealkv_seal_blocks(
            raw_k, signs, src_t, dst_t, sealed_k, layout=KVLayoutKind.NHD, bits=k_bits
        )
        kernels.sealkv_seal_blocks(
            raw_v, signs, src_t, dst_t, sealed_v, layout=KVLayoutKind.NHD, bits=v_bits
        )

    q = torch.randn((batch, num_heads, head_dim), dtype=torch.bfloat16, device="cuda") * 0.2
    lens = torch.tensor(kv_lens, dtype=torch.int32, device="cuda")
    sinks = torch.randn((num_heads,), dtype=torch.float32, device="cuda") * 0.5
    po = torch.empty((batch, num_heads, splits, head_dim), dtype=torch.float32, device="cuda")
    pm = torch.empty((batch, num_heads, splits), dtype=torch.float32, device="cuda")
    pl = torch.empty((batch, num_heads, splits), dtype=torch.float32, device="cuda")
    counters = torch.zeros((batch * num_heads,), dtype=torch.int32, device="cuda")

    out_two = torch.empty_like(q)
    om_two = torch.empty((batch, num_heads), dtype=torch.float32, device="cuda")
    ol_two = torch.empty((batch, num_heads), dtype=torch.float32, device="cuda")
    out_one = torch.empty_like(q)
    om_one = torch.empty((batch, num_heads), dtype=torch.float32, device="cuda")
    ol_one = torch.empty((batch, num_heads), dtype=torch.float32, device="cuda")

    def call_sealkv_ex(out_t: Any, om_t: Any, ol_t: Any, cnt: Any | None) -> None:
        rc = int(
            lib.ayaka_sealkv_paged_decode_splitkv_ml_ex(
                ctypes.c_void_p(q.data_ptr()),
                ctypes.c_void_p(raw_k.data_ptr()),
                ctypes.c_void_p(raw_v.data_ptr()),
                ctypes.c_void_p(sealed_k.data_ptr()),
                ctypes.c_void_p(sealed_v.data_ptr()),
                ctypes.c_void_p(signs.data_ptr()),
                ctypes.c_void_p(bt.data_ptr()),
                ctypes.c_void_p(lens.data_ptr()),
                ctypes.c_void_p(sinks.data_ptr()),
                ctypes.c_void_p(po.data_ptr()),
                ctypes.c_void_p(pm.data_ptr()),
                ctypes.c_void_p(pl.data_ptr()),
                ctypes.c_void_p(cnt.data_ptr()) if cnt is not None else ctypes.c_void_p(0),
                ctypes.c_void_p(out_t.data_ptr()),
                ctypes.c_void_p(om_t.data_ptr()),
                ctypes.c_void_p(ol_t.data_ptr()),
                batch,
                num_heads,
                num_kv_heads,
                head_dim,
                max_blocks,
                splits,
                kernels._LAYOUT_NHD,
                kernels._dtype_code(q),
                int(k_bits),
                int(v_bits),
                float(head_dim**-0.5),
                0,
                ctypes.c_void_p(kernels._current_stream_ptr(q)),
            )
        )
        assert rc == 0

    call_sealkv_ex(out_two, om_two, ol_two, None)
    call_sealkv_ex(out_one, om_one, ol_one, counters)
    assert torch.equal(out_one, out_two)
    assert torch.equal(om_one, om_two)
    assert torch.equal(ol_one, ol_two)
    assert not bool(counters.any())
    assert bool((out_one[0] == 0).all())
    assert bool((ol_one[0] == 0).all())

    # CUDA Graph replay >= 10x through high-level wrapper
    out_g = torch.empty_like(q)
    om_g = torch.empty_like(om_one)
    ol_g = torch.empty_like(ol_one)
    kernels.sealkv_paged_decode_splitkv(
        q,
        raw_k,
        raw_v,
        sealed_k,
        sealed_v,
        signs,
        bt,
        lens,
        out_one,
        raw_layout=KVLayoutKind.NHD,
        k_bits=k_bits,
        v_bits=v_bits,
        scale=head_dim**-0.5,
        sinks=sinks,
        num_splits=splits,
        partial_o=po,
        partial_m=pm,
        partial_l=pl,
        out_m=om_one,
        out_l=ol_one,
    )
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        kernels.sealkv_paged_decode_splitkv(
            q,
            raw_k,
            raw_v,
            sealed_k,
            sealed_v,
            signs,
            bt,
            lens,
            out_g,
            raw_layout=KVLayoutKind.NHD,
            k_bits=k_bits,
            v_bits=v_bits,
            scale=head_dim**-0.5,
            sinks=sinks,
            num_splits=splits,
            partial_o=po,
            partial_m=pm,
            partial_l=pl,
            out_m=om_g,
            out_l=ol_g,
        )
    for _ in range(12):
        q.normal_()
        g.replay()
        kernels.sealkv_paged_decode_splitkv(
            q,
            raw_k,
            raw_v,
            sealed_k,
            sealed_v,
            signs,
            bt,
            lens,
            out_one,
            raw_layout=KVLayoutKind.NHD,
            k_bits=k_bits,
            v_bits=v_bits,
            scale=head_dim**-0.5,
            sinks=sinks,
            num_splits=splits,
            partial_o=po,
            partial_m=pm,
            partial_l=pl,
            out_m=om_one,
            out_l=ol_one,
        )
        assert torch.equal(out_g, out_one)
        assert torch.equal(om_g, om_one)
        assert torch.equal(ol_g, ol_one)
