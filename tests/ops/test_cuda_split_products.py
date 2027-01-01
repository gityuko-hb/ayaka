"""Products whose tiles are split along K: the blocks of a tile meet through a counter."""

from __future__ import annotations

from typing import Any

import pytest

torch: Any = pytest.importorskip("torch")

from ayaka.layers.quantization.lut2 import quantize_lut2  # noqa: E402
from ayaka.layers.quantization.lut3 import quantize_lut3_weights  # noqa: E402
from ayaka.ops.backends.cuda import _workspaces, kernels  # noqa: E402

ROWS = [5, 16, 17, 32]
FORMATS = ["int4-marlin", "int4-packed", "mxfp4", "lut2", "lut3"]
N, K = 88, 2208  # three tiles, the last one not full, and a last stage of 32 columns


@pytest.fixture(autouse=True)
def _needs_split_products() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    if not kernels.is_available() or kernels.abi_version() < 2:
        pytest.skip("the native library has no split products")


def _product(name: str) -> Any:
    """A launch ``(x, out)`` with random weights in this format."""
    torch.manual_seed(7)
    if name.startswith("int4"):
        marlin = name == "int4-marlin"
        shape, groups = ((K // 8, N), (K // 32, N)) if marlin else ((N, K // 8), (N, K // 32))
        words = torch.randint(-(2**31), 2**31, shape, dtype=torch.int32, device="cuda")
        scales = (torch.rand(groups, device="cuda") * 0.05 + 0.01).to(torch.bfloat16)
        packing = "marlin" if marlin else "packed_k"
        return lambda x, out: kernels.int4_gemm(
            x, words, scales, None, None, out, group_size=32, packing=packing
        )
    if name == "mxfp4":
        blocks = torch.randint(0, 256, (N, K // 32, 16), dtype=torch.uint8, device="cuda")
        exponents = torch.randint(115, 124, (N, K // 32), dtype=torch.uint8, device="cuda")
        return lambda x, out: kernels.mxfp4_gemm(x, blocks, exponents, out)
    dense = torch.randn(N, K, dtype=torch.bfloat16, device="cuda") / 16
    if name == "lut2":
        codes, scales, book = quantize_lut2(dense, group_size=32)
        return lambda x, out: kernels.lut2_gemm(x, codes, scales, book, out, 32)
    words, scales, lut = quantize_lut3_weights(dense, group_size=32)
    return lambda x, out: kernels.lut3_linear(x, words, scales, lut, None, out, group_size=32)


def _workspace() -> tuple[Any, int]:
    """The scratch memory of the current stream and the size of its counters."""
    import ctypes

    lib = kernels._load_library()
    assert lib is not None
    counters = ctypes.c_int64()
    size = int(lib.ayaka_split_workspace_bytes(16, N, K, ctypes.byref(counters)))
    stream = int(torch.cuda.current_stream().cuda_stream)
    device = torch.device("cuda", torch.cuda.current_device())
    memory = _workspaces.split_workspace(device, stream, size, counters.value)
    return memory, counters.value


@pytest.mark.gpu
@pytest.mark.parametrize("rows", ROWS)
@pytest.mark.parametrize("name", FORMATS)
def test_split_products_repeat_bit_for_bit(
    name: str, rows: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    product = _product(name)
    x = torch.randn(rows, K, dtype=torch.bfloat16, device="cuda")
    guarded = torch.full((rows * N + 64,), 7.0, dtype=x.dtype, device="cuda")
    out = guarded[: rows * N].view(rows, N)
    memory, counter_bytes = _workspace()
    memory[counter_bytes:].fill_(255)
    product(x, out)
    assert not bool((memory[counter_bytes:] == 255).all())  # the product was split
    assert not bool(memory[:counter_bytes].any())  # and left its counters at zero
    assert bool((guarded[rows * N :] == 7.0).all())
    first = out.clone()

    for _ in range(20):
        product(x, out)
        assert torch.equal(out, first)

    captured = torch.empty_like(out)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        product(x, captured)
    for _ in range(10):
        x.normal_()
        graph.replay()
        product(x, out)
        assert torch.equal(captured, out)

    monkeypatch.setattr(kernels, "_SPLIT_ROWS", range(0))
    whole = torch.empty_like(out)
    product(x, whole)
    torch.testing.assert_close(out, whole, rtol=2e-2, atol=2e-2)


@pytest.mark.gpu
@pytest.mark.parametrize(("rows", "n", "k"), [(4, 88, 4096), (33, 88, 4096), (16, 88, 1024)])
def test_other_shapes_need_no_scratch_memory(rows: int, n: int, k: int) -> None:
    import ctypes

    lib = kernels._load_library()
    assert lib is not None
    assert lib.ayaka_split_workspace_bytes(rows, n, k, ctypes.byref(ctypes.c_int64())) == 0


@pytest.mark.gpu
def test_streams_do_not_share_counters() -> None:
    product = _product("int4-marlin")
    x = torch.randn(16, K, dtype=torch.bfloat16, device="cuda")
    expected = torch.empty(16, N, dtype=x.dtype, device="cuda")
    product(x, expected)
    streams = [torch.cuda.Stream() for _ in range(3)]
    outs = [torch.empty_like(expected) for _ in range(60)]
    torch.cuda.synchronize()
    for turn, out in enumerate(outs):
        with torch.cuda.stream(streams[turn % 3]):
            product(x, out)
    torch.cuda.synchronize()
    assert all(torch.equal(out, expected) for out in outs)
    held = []
    for stream in streams:
        with torch.cuda.stream(stream):
            memory, counter_bytes = _workspace()
            assert not bool(memory[:counter_bytes].any())
            held.append(memory.data_ptr())
    assert len(set(held)) == 3


@pytest.mark.gpu
def test_a_workspace_made_in_a_capture_is_not_kept() -> None:
    _workspaces.clear_split_workspaces()
    product = _product("mxfp4")
    x = torch.randn(8, K, dtype=torch.bfloat16, device="cuda")
    captured = torch.empty(8, N, dtype=x.dtype, device="cuda")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        product(x, captured)
    assert not _workspaces._split_workspaces
    eager = torch.empty_like(captured)
    product(x, eager)
    for _ in range(3):
        graph.replay()
        assert torch.equal(captured, eager)
