"""Single-launch fused GDN decode: Last-Reader-Writes conv_state shift without a second launch."""

from __future__ import annotations

import ctypes
from typing import Any

import pytest

torch: Any = pytest.importorskip("torch")

from ayaka.ops.backends.cuda import _workspaces, kernels  # noqa: E402


@pytest.fixture(autouse=True)
def _needs_gdn_single_launch() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    lib = kernels._load_library()
    if lib is None or not hasattr(lib, "ayaka_gdn_decode_fused_ex"):
        pytest.skip("native library has no ayaka_gdn_decode_fused_ex")


def _make_gdn_inputs(
    *,
    batch: int,
    num_k_heads: int,
    num_v_heads: int,
    dk: int = 128,
    dv: int = 128,
    k_size: int = 4,
    dtype: Any = torch.bfloat16,
    slots: list[int] | None = None,
) -> dict[str, Any]:
    torch.manual_seed(42)
    conv_dim = 2 * num_k_heads * dk + num_v_heads * dv
    num_slots = max(batch + 2, (max(slots) + 1) if slots else batch + 2)
    return {
        "mixed_raw": torch.randn((batch, conv_dim), dtype=dtype, device="cuda") * 0.25,
        "z": torch.randn((batch, num_v_heads, dv), dtype=dtype, device="cuda") * 0.25,
        "a": torch.randn((batch, num_v_heads), dtype=dtype, device="cuda") * 0.25,
        "b": torch.randn((batch, num_v_heads), dtype=dtype, device="cuda") * 0.25,
        "a_log": torch.randn((num_v_heads,), dtype=torch.float32, device="cuda") * 0.2,
        "dt_bias": torch.randn((num_v_heads,), dtype=torch.float32, device="cuda") * 0.2,
        "conv1d_weight": torch.randn((conv_dim, k_size), dtype=dtype, device="cuda") * 0.2,
        "norm_weight": torch.randn((dv,), dtype=torch.float32, device="cuda") * 0.5 + 1.0,
        "conv_state": torch.randn((num_slots, conv_dim, k_size), dtype=dtype, device="cuda") * 0.2,
        "ssm_state": (
            torch.randn((num_slots, num_v_heads, dk, dv), dtype=torch.float32, device="cuda") * 0.1
        ),
        "state_slots": torch.tensor(
            slots if slots is not None else list(range(1, batch + 1)),
            dtype=torch.int32,
            device="cuda",
        ),
        "num_k_heads": num_k_heads,
        "num_v_heads": num_v_heads,
        "dk": dk,
        "dv": dv,
        "k_size": k_size,
    }


def _call_gdn_ex(
    inp: dict[str, Any],
    conv_state: Any,
    ssm_state: Any,
    out: Any,
    counters: Any | None,
) -> None:
    lib = kernels._load_library()
    assert lib is not None
    mr = inp["mixed_raw"]
    batch = int(mr.shape[0])
    rc = int(
        lib.ayaka_gdn_decode_fused_ex(
            ctypes.c_void_p(mr.data_ptr()),
            ctypes.c_void_p(inp["z"].data_ptr()),
            ctypes.c_void_p(inp["a"].data_ptr()),
            ctypes.c_void_p(inp["b"].data_ptr()),
            ctypes.c_void_p(inp["a_log"].data_ptr()),
            ctypes.c_void_p(inp["dt_bias"].data_ptr()),
            ctypes.c_void_p(inp["conv1d_weight"].data_ptr()),
            ctypes.c_void_p(0),
            ctypes.c_void_p(inp["norm_weight"].data_ptr()),
            ctypes.c_void_p(conv_state.data_ptr()),
            ctypes.c_void_p(ssm_state.data_ptr()),
            ctypes.c_void_p(inp["state_slots"].data_ptr()),
            ctypes.c_void_p(counters.data_ptr()) if counters is not None else ctypes.c_void_p(0),
            ctypes.c_void_p(out.data_ptr()),
            batch,
            inp["num_k_heads"],
            inp["num_v_heads"],
            inp["dk"],
            inp["dv"],
            inp["k_size"],
            ctypes.c_float(float(inp["dk"] ** -0.5)),
            ctypes.c_float(1e-6),
            1,
            kernels._dtype_code(mr),
            kernels._dtype_code(conv_state),
            kernels._dtype_code(inp["a_log"]),
            kernels._dtype_code(inp["norm_weight"]),
            ctypes.c_void_p(kernels._current_stream_ptr(mr)),
        )
    )
    assert rc == 0


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("batch", "hk", "hv", "k_size", "dtype"),
    [
        (1, 16, 32, 4, torch.bfloat16),
        (1, 4, 16, 4, torch.bfloat16),
        (2, 8, 32, 4, torch.float16),
        (1, 8, 16, 3, torch.bfloat16),  # non-4 conv_kernel_size fallback
        (2, 8, 16, 4, torch.float32),
    ],
)
def test_gdn_single_launch_matches_two_launch_and_resets_counters(
    batch: int, hk: int, hv: int, k_size: int, dtype: Any
) -> None:
    slots = [0, 2] if batch == 2 else [1]
    inp = _make_gdn_inputs(
        batch=batch, num_k_heads=hk, num_v_heads=hv, k_size=k_size, dtype=dtype, slots=slots
    )
    cs_two = inp["conv_state"].clone()
    ss_two = inp["ssm_state"].clone()
    out_two = torch.empty((batch, hv, inp["dv"]), dtype=dtype, device="cuda")

    cs_one = inp["conv_state"].clone()
    ss_one = inp["ssm_state"].clone()
    out_one = torch.empty_like(out_two)
    counters = torch.zeros((batch * hk,), dtype=torch.int32, device="cuda")

    # Run 5 sequential decode steps to verify conv_state & ssm_state evolution stays exact!
    for step in range(5):
        inp["mixed_raw"].normal_(std=0.2)
        _call_gdn_ex(inp, cs_two, ss_two, out_two, None)
        _call_gdn_ex(inp, cs_one, ss_one, out_one, counters)
        assert torch.equal(out_one, out_two), f"output mismatch at step {step}"
        assert torch.equal(cs_one, cs_two), f"conv_state mismatch at step {step}"
        assert torch.equal(ss_one, ss_two), f"ssm_state mismatch at step {step}"
        assert not bool(counters.any())
        if slots[0] == 0:
            assert bool((out_one[0] == 0).all())
            assert torch.equal(cs_one[0], inp["conv_state"][0])
            assert torch.equal(ss_one[0], inp["ssm_state"][0])


@pytest.mark.gpu
def test_gdn_single_launch_cuda_graph_replay_and_multistream() -> None:
    batch, hk, hv = 2, 8, 32
    slots = [0, 1]
    inp = _make_gdn_inputs(batch=batch, num_k_heads=hk, num_v_heads=hv, slots=slots)
    cs_g = inp["conv_state"].clone()
    ss_g = inp["ssm_state"].clone()
    out_g = torch.empty((batch, hv, inp["dv"]), dtype=torch.bfloat16, device="cuda")
    cs_e = inp["conv_state"].clone()
    ss_e = inp["ssm_state"].clone()
    out_e = torch.empty_like(out_g)
    cnt = torch.zeros((batch * hk,), dtype=torch.int32, device="cuda")

    # Capture graph with pre-allocated zeroed counter, replay 12 times.
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        ok = kernels.gdn_decode_fused(
            inp["mixed_raw"],
            inp["z"],
            inp["a"],
            inp["b"],
            inp["a_log"],
            inp["dt_bias"],
            inp["conv1d_weight"],
            None,
            inp["norm_weight"],
            cs_g,
            ss_g,
            inp["state_slots"],
            out_g,
            num_k_heads=hk,
            num_v_heads=hv,
            key_head_dim=inp["dk"],
            value_head_dim=inp["dv"],
            conv_kernel_size=inp["k_size"],
            scale=inp["dk"] ** -0.5,
            norm_eps=1e-6,
            counters=cnt,
        )
        assert ok

    for _ in range(12):
        inp["mixed_raw"].normal_(std=0.2)
        g.replay()
        ok = kernels.gdn_decode_fused(
            inp["mixed_raw"],
            inp["z"],
            inp["a"],
            inp["b"],
            inp["a_log"],
            inp["dt_bias"],
            inp["conv1d_weight"],
            None,
            inp["norm_weight"],
            cs_e,
            ss_e,
            inp["state_slots"],
            out_e,
            num_k_heads=hk,
            num_v_heads=hv,
            key_head_dim=inp["dk"],
            value_head_dim=inp["dv"],
            conv_kernel_size=inp["k_size"],
            scale=inp["dk"] ** -0.5,
            norm_eps=1e-6,
            counters=None,
        )
        assert ok
        assert torch.equal(out_g, out_e)
        assert torch.equal(cs_g, cs_e)
        assert torch.equal(ss_g, ss_e)
        assert not bool(cnt.any())

    # Multi-stream concurrency with independent states & per-stream counter workspaces.
    streams = [torch.cuda.Stream() for _ in range(3)]
    cs_list = [inp["conv_state"].clone() for _ in range(3)]
    ss_list = [inp["ssm_state"].clone() for _ in range(3)]
    out_list = [torch.empty_like(out_e) for _ in range(3)]
    torch.cuda.synchronize()
    for _ in range(6):
        for i, s in enumerate(streams):
            with torch.cuda.stream(s):
                kernels.gdn_decode_fused(
                    inp["mixed_raw"],
                    inp["z"],
                    inp["a"],
                    inp["b"],
                    inp["a_log"],
                    inp["dt_bias"],
                    inp["conv1d_weight"],
                    None,
                    inp["norm_weight"],
                    cs_list[i],
                    ss_list[i],
                    inp["state_slots"],
                    out_list[i],
                    num_k_heads=hk,
                    num_v_heads=hv,
                    key_head_dim=inp["dk"],
                    value_head_dim=inp["dv"],
                    conv_kernel_size=inp["k_size"],
                    scale=inp["dk"] ** -0.5,
                    norm_eps=1e-6,
                )
    torch.cuda.synchronize()
    assert torch.equal(out_list[0], out_list[1])
    assert torch.equal(out_list[0], out_list[2])
    assert torch.equal(cs_list[0], cs_list[1])
    for s in streams:
        key = (torch.cuda.current_device(), int(s.cuda_stream))
        ws = _workspaces._counter_workspaces.get(key)
        assert ws is not None
        assert not bool(ws[: batch * hk].any())
