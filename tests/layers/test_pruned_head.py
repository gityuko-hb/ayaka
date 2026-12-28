"""The pruned output head: the token of the dense head, whatever the index has to say about it."""

from __future__ import annotations

from typing import Any

import pytest

torch: Any = pytest.importorskip("torch")

from ayaka.configs.device import DeviceConfig  # noqa: E402
from ayaka.configs.engine import EngineConfig  # noqa: E402
from ayaka.configs.model_source import ModelSourceConfig  # noqa: E402
from ayaka.core.errors import ConfigError, UnsupportedFeatureError  # noqa: E402
from ayaka.engine._plan_helpers import pruned_head_bytes  # noqa: E402
from ayaka.entrypoints.cli._flags import build_parser  # noqa: E402
from ayaka.layers.embedding.pruned import PrunedHead  # noqa: E402
from ayaka.memory.expert_format import ExpertWeightFormat  # noqa: E402
from ayaka.models.llama import LlamaForCausalLM  # noqa: E402
from ayaka.ops.backend import load_backend  # noqa: E402
from ayaka.ops.backends.cuda import kernels  # noqa: E402
from ayaka.utils.dtypes import DType  # noqa: E402
from llama_support import llama_config  # noqa: E402


def _dense(head: Any, hidden: Any) -> list[int]:
    logits = torch.nn.functional.linear(hidden, head)
    out = torch.empty(hidden.shape[0], dtype=torch.int64, device=hidden.device)
    assert kernels.fused_argmax(logits, out)
    return out.tolist()


def _pruned(index: PrunedHead, hidden: Any) -> list[int]:
    out = torch.full((hidden.shape[0],), -1, dtype=torch.int64, device=hidden.device)
    for row in range(hidden.shape[0]):
        index.argmax(hidden[row : row + 1], out[row : row + 1])
    return out.tolist()


def _head(vocab: int, dim: int, seed: int = 0) -> tuple[Any, Any]:
    """A head whose rows share a mean and a few directions, and hidden states that favour a row."""
    generator = torch.Generator("cuda").manual_seed(seed)

    def normal(*shape: int) -> Any:
        return torch.randn(shape, generator=generator, device="cuda")

    head = normal(vocab, dim) + normal(vocab, 8) @ normal(8, dim) + 2.0 * normal(1, dim)
    wanted = torch.randint(0, vocab, (24,), generator=generator, device="cuda")
    pull = torch.linspace(0.0, 1.5, 24, device="cuda")[:, None]
    hidden = normal(24, dim) + pull * head[wanted]
    return (head * 0.03).bfloat16(), hidden.bfloat16()


@pytest.mark.gpu
@pytest.mark.parametrize("vocab", [1, 7, 8, 255, 257, 4099])
@pytest.mark.parametrize("dim", [64, 96, 1024, 2560])
def test_same_token_as_the_dense_head(vocab: int, dim: int) -> None:
    head, hidden = _head(vocab, dim, seed=vocab + dim)
    index = PrunedHead(head)
    assert _pruned(index, hidden) == _dense(head, hidden)
    assert _pruned(index, -hidden) == _dense(head, -hidden)


@pytest.mark.gpu
def test_a_clear_winner_leaves_few_rows_to_read() -> None:
    head, hidden = _head(20_000, 1024)
    index = PrunedHead(head)
    assert _pruned(index, hidden[-1:]) == _dense(head, hidden[-1:])
    assert 1 <= index.rows_read < 200


@pytest.mark.gpu
def test_the_smallest_id_wins_a_tie_in_bf16() -> None:
    head, hidden = _head(3000, 128)
    (winner,) = _dense(head, hidden[:1])
    assert 17 < winner < 2999
    head[2999] = head[17] = head[winner]
    assert _pruned(PrunedHead(head), hidden[:1]) == _dense(head, hidden[:1]) == [17]

    # Logits that differ in float32 but not after rounding to BF16.
    flat = torch.zeros(3000, 128, dtype=torch.bfloat16, device="cuda")
    flat[:, 0] = 1.0
    flat[2000, 1] = 2.0**-12  # the largest logit in float32, by less than BF16 can hold
    index = PrunedHead(flat)
    ones = torch.ones(1, 128, dtype=torch.bfloat16, device="cuda")
    assert _pruned(index, ones) == _dense(flat, ones) == [0]
    assert index.rows_read == 3000  # none of them can be ruled out
    assert _pruned(index, hidden) == _dense(flat, hidden)


@pytest.mark.gpu
def test_degenerate_hidden_states_give_the_dense_token() -> None:
    head, hidden = _head(600, 64)
    index = PrunedHead(head)
    states = torch.cat([hidden * 0.0, hidden * 1e20, torch.full_like(hidden[:1], torch.nan)])
    assert _pruned(index, states) == _dense(head, states)


@pytest.mark.gpu
@pytest.mark.parametrize("scale", [1.0, 1e-18, 1e-20, 1e-25])
def test_close_rivals_are_told_apart_at_any_scale(scale: float) -> None:
    """Eight rows of one block of the scan compete, closer than the 4-bit estimate can tell.

    The squares of the smaller hidden states underflow in float32, and the bound with them.
    """
    generator = torch.Generator("cuda").manual_seed(3)
    head = torch.randn((2048, 1024), generator=generator, device="cuda")
    pull = torch.randn((1, 1024), generator=generator, device="cuda")
    head[800:808] = 2.5 * head[800:808] + pull
    noise = torch.randn((64, 1024), generator=generator, device="cuda")
    head, states = head.bfloat16(), ((pull + noise) * scale).bfloat16()
    wanted = _dense(head, states)
    assert set(wanted) <= set(range(800, 808))
    assert _pruned(PrunedHead(head), states) == wanted


@pytest.mark.gpu
def test_a_captured_graph_follows_its_input() -> None:
    head, hidden = _head(5000, 256)
    index = PrunedHead(head)
    fed = hidden[:1].clone()
    out = torch.zeros(1, dtype=torch.int64, device="cuda")
    index.argmax(fed, out)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        index.argmax(fed, out)
    drawn: list[int] = []
    for row in range(hidden.shape[0]):
        fed.copy_(hidden[row : row + 1])
        graph.replay()
        drawn.append(int(out.item()))
    assert drawn == _dense(head, hidden)


@pytest.mark.gpu
def test_the_plan_counts_what_the_index_takes() -> None:
    head, _ = _head(4099, 96)
    index = PrunedHead(head)
    taken = sum(buffer.nbytes for buffer in index.buffers())
    assert taken <= PrunedHead.index_bytes(4099, 96) <= taken + 4096
    assert not list(index.parameters())
    assert not index.state_dict()


@pytest.mark.unit
def test_what_can_be_indexed() -> None:
    def weight(rows: int, dim: int, dtype: Any = torch.bfloat16) -> Any:
        return torch.empty(rows, dim, dtype=dtype, device="meta")

    assert PrunedHead.supports(weight(10, 64))
    assert PrunedHead.supports(weight(10, 64, torch.float16))
    assert PrunedHead.supports(weight(10, 64, torch.float32))
    assert PrunedHead.supports(
        weight(10, 128, torch.float8_e4m3fn), weight_format=ExpertWeightFormat.FP8_BLOCK128
    )
    assert PrunedHead.supports(
        weight(10, 128, torch.float8_e4m3fn), weight_format=ExpertWeightFormat.FP8_CHANNEL
    )
    assert PrunedHead.supports(
        weight(10, 16, torch.int32),
        weight_format=ExpertWeightFormat.INT4_G128_SYM,
        group_size=128,
    )
    assert PrunedHead.supports(
        weight(10, 16, torch.int32),
        weight_format=ExpertWeightFormat.INT4_G128_ASYM,
        group_size=128,
    )
    assert PrunedHead.supports(
        weight(10, 32, torch.uint8), weight_format=ExpertWeightFormat.MXFP4_BLK32
    )
    assert PrunedHead.supports(
        weight(10, 32, torch.uint8), weight_format=ExpertWeightFormat.NVFP4_BLK16
    )
    assert not PrunedHead.supports(weight(10, 32))
    assert not PrunedHead.supports(weight(10, 72))
    assert not PrunedHead.supports(weight(10, 64, torch.float64))
    assert not PrunedHead.supports(weight(10, 64, torch.int8))
    with pytest.raises(ValueError, match="CUDA device"):
        PrunedHead(torch.zeros(10, 64, dtype=torch.bfloat16))


@pytest.mark.unit
def test_the_flag_needs_cuda_graphs_with_a_bucket_of_one() -> None:
    assert build_parser().parse_args(["run", "m"]).pruned_head is False
    assert build_parser().parse_args(["run", "m", "--pruned-head"]).pruned_head is True
    assert DeviceConfig(device="cuda", pruned_head=True).pruned_head
    refused: tuple[dict[str, Any], ...] = (
        {"device": "cpu"},
        {"device": "cuda", "cuda_graph": False},
        {"device": "cuda", "graph_buckets": (2, 4)},
    )
    for options in refused:
        with pytest.raises(ConfigError) as caught:
            DeviceConfig(pruned_head=True, **options)
        assert caught.value.path == "device.pruned_head"


@pytest.mark.unit
def test_the_plan_refuses_a_head_it_cannot_index(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(kernels, "has_pruned_head_v2", lambda: True)

    def planned(dtype: DType, *, hidden_size: int = 64, wanted: bool = True) -> int:
        ops = load_backend(("torch",), device="cpu", dtype=DType.FP32)
        model = LlamaForCausalLM(
            llama_config(hidden_size=hidden_size), ops=ops, dtype=dtype, device="meta"
        )
        device = DeviceConfig(device="cuda", dtype=dtype, pruned_head=wanted)
        config = EngineConfig(source=ModelSourceConfig("m"), device=device)
        return pruned_head_bytes(model, config)

    vocab = llama_config(hidden_size=64).vocab_size
    assert planned(DType.BF16) == PrunedHead.index_bytes(vocab, 64)
    assert planned(DType.FP16) == PrunedHead.index_bytes(vocab, 64)
    assert planned(DType.FP32) == PrunedHead.index_bytes(vocab, 64)
    assert planned(DType.BF16, hidden_size=32, wanted=False) == 0
    with pytest.raises(UnsupportedFeatureError, match="pruned_head"):
        planned(DType.BF16, hidden_size=32)


def _dense_topk(dequant_w: Any, hidden: Any, k: int) -> list[list[int]]:
    logits = torch.nn.functional.linear(hidden.float(), dequant_w.float()).to(hidden.dtype).float()
    results: list[list[int]] = []
    for row in range(hidden.shape[0]):
        vals = logits[row].tolist()
        pairs = sorted(enumerate(vals), key=lambda p: (-p[1], p[0]))
        results.append([p[0] for p in pairs[:k]])
    return results


@pytest.mark.gpu
@pytest.mark.parametrize("k", [1, 8, 16, 64])
def test_topk_matches_dense_including_boundary_ties(k: int) -> None:
    head, hidden = _head(2051, 256, seed=100 + k)
    # Create an explicit tie across the k-th boundary by cloning the k-th winner onto two rows.
    ref0 = _dense_topk(head, hidden[:1], k)[0]
    kth = ref0[-1]
    t1 = 5 if 5 not in ref0 else 6
    t2 = 2045 if 2045 not in ref0 else 2044
    head[t1] = head[kth]
    head[t2] = head[kth]
    index = PrunedHead(head)
    expected = _dense_topk(head, hidden[:8], k)
    out_ids = torch.empty(k, dtype=torch.int64, device="cuda")
    out_vals = torch.empty(k, dtype=torch.float32, device="cuda")
    for row in range(8):
        index.topk(hidden[row : row + 1], k, out_ids, out_vals)
        assert out_ids.tolist() == expected[row]
        ref_logits = (
            torch.nn.functional.linear(hidden[row : row + 1].float(), head.float())
            .to(hidden.dtype)
            .float()
            .squeeze(0)
        )
        assert torch.equal(out_vals, ref_logits[out_ids])


@pytest.mark.gpu
@pytest.mark.parametrize("k", [16, 64])
def test_topk_captured_graph_follows_its_input(k: int) -> None:
    head, hidden = _head(3000, 256, seed=200 + k)
    index = PrunedHead(head)
    fed = hidden[:1].clone()
    out_ids = torch.zeros(k, dtype=torch.int64, device="cuda")
    out_vals = torch.zeros(k, dtype=torch.float32, device="cuda")
    index.topk(fed, k, out_ids, out_vals)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        index.topk(fed, k, out_ids, out_vals)
    expected = _dense_topk(head, hidden[:12], k)
    for row in range(12):
        fed.copy_(hidden[row : row + 1])
        graph.replay()
        assert out_ids.tolist() == expected[row]


@pytest.mark.gpu
@pytest.mark.parametrize(
    "fmt",
    [
        ExpertWeightFormat.FP32,
        ExpertWeightFormat.BF16,
        ExpertWeightFormat.FP16,
        ExpertWeightFormat.FP8_BLOCK128,
        ExpertWeightFormat.FP8_CHANNEL,
        ExpertWeightFormat.INT4_G128_SYM,
        ExpertWeightFormat.INT4_G128_ASYM,
        ExpertWeightFormat.MXFP4_BLK32,
        ExpertWeightFormat.NVFP4_BLK16,
    ],
)
@pytest.mark.parametrize("hidden_dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_all_nine_weight_formats_match_dense_topk(
    fmt: ExpertWeightFormat, hidden_dtype: Any
) -> None:
    vocab, dim = 2049, 256
    base_bf16, base_h = _head(vocab, dim, seed=300 + int(fmt))
    w_f32 = base_bf16.float()
    h = base_h[:6].to(hidden_dtype).contiguous()
    scales: Any = None
    zeros: Any = None
    group_size = 0
    zp_offset = 0
    global_scale = 1.0

    if fmt is ExpertWeightFormat.FP32:
        w = w_f32.contiguous()
    elif fmt is ExpertWeightFormat.BF16:
        w = w_f32.bfloat16().contiguous()
    elif fmt is ExpertWeightFormat.FP16:
        w = w_f32.half().contiguous()
    elif fmt is ExpertWeightFormat.FP8_BLOCK128:
        vb, db = (vocab + 127) // 128, dim // 128
        w_pad = torch.nn.functional.pad(w_f32, (0, 0, 0, vb * 128 - vocab)).reshape(
            vb, 128, db, 128
        )
        scales = (w_pad.abs().amax(dim=(1, 3)) / 448.0).clamp_min(1e-12).float().contiguous()
        w = (
            (w_pad / scales[:, None, :, None])
            .reshape(vb * 128, dim)[:vocab]
            .to(torch.float8_e4m3fn)
            .contiguous()
        )
        group_size = 128
    elif fmt is ExpertWeightFormat.FP8_CHANNEL:
        scales = (w_f32.abs().amax(dim=1) / 448.0).clamp_min(1e-12).float().contiguous()
        w = (w_f32 / scales[:, None]).to(torch.float8_e4m3fn).contiguous()
    elif fmt is ExpertWeightFormat.INT4_G128_SYM:
        group_size = 128
        wg = w_f32.reshape(vocab, dim // group_size, group_size)
        scales = (wg.abs().amax(dim=-1) / 7.0).clamp_min(1e-12).to(torch.bfloat16).contiguous()
        shifts = torch.arange(0, 32, 4, dtype=torch.int32, device="cuda")
        q = (wg / scales.float().unsqueeze(-1) + 8.0).round().clamp(0, 15).to(torch.int32)
        w = (q.reshape(vocab, dim // 8, 8) << shifts).sum(dim=-1).to(torch.int32).contiguous()
    elif fmt is ExpertWeightFormat.INT4_G128_ASYM:
        group_size = 128
        zp_offset = 1
        wg = w_f32.reshape(vocab, dim // group_size, group_size)
        wmin = wg.amin(dim=-1)
        wmax = wg.amax(dim=-1)
        scales = ((wmax - wmin) / 15.0).clamp_min(1e-12).to(torch.bfloat16).contiguous()
        zeros = (-wmin / scales.float() - 1.0).round().clamp(0, 14).to(torch.uint8).contiguous()
        shifts = torch.arange(0, 32, 4, dtype=torch.int32, device="cuda")
        q = (
            (wg / scales.float().unsqueeze(-1) + (zeros.float() + 1.0).unsqueeze(-1))
            .round()
            .clamp(0, 15)
            .to(torch.int32)
        )
        w = (q.reshape(vocab, dim // 8, 8) << shifts).sum(dim=-1).to(torch.int32).contiguous()
    elif fmt is ExpertWeightFormat.MXFP4_BLK32:
        group_size = 32
        e2m1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device="cuda")
        wg = w_f32.reshape(vocab, dim // 32, 32)
        amax = wg.abs().amax(dim=-1).clamp_min(1e-30)
        exp = torch.ceil(torch.log2(amax / 6.0)).clamp(-127, 127).to(torch.int32)
        scales = (exp + 127).to(torch.uint8).contiguous()
        norm = wg / torch.ldexp(torch.ones_like(amax), exp).unsqueeze(-1)
        sgn = (norm < 0).to(torch.uint8) << 3
        mag = (norm.abs().unsqueeze(-1) - e2m1).abs().argmin(dim=-1).to(torch.uint8)
        nib = (sgn | mag).reshape(vocab, dim // 2, 2)
        w = (nib[..., 0] | (nib[..., 1] << 4)).contiguous()
    else:
        group_size = 16
        e2m1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device="cuda")
        global_scale = float((w_f32.abs().max() / (6.0 * 448.0)).clamp_min(1e-12).item())
        wg = w_f32.reshape(vocab, dim // 16, 16)
        s16 = (
            (wg.abs().amax(dim=-1) / (6.0 * global_scale)).clamp(0.0, 448.0).to(torch.float8_e4m3fn)
        )
        scales = s16.view(torch.uint8).contiguous()
        norm = wg / (s16.float() * global_scale).clamp_min(1e-30).unsqueeze(-1)
        sgn = (norm < 0).to(torch.uint8) << 3
        mag = (norm.abs().unsqueeze(-1) - e2m1).abs().argmin(dim=-1).to(torch.uint8)
        nib = (sgn | mag).reshape(vocab, dim // 2, 2)
        w = (nib[..., 0] | (nib[..., 1] << 4)).contiguous()

    index = PrunedHead(
        w,
        weight_format=fmt,
        scales=scales,
        zeros=zeros,
        group_size=group_size,
        zp_offset=zp_offset,
        global_scale=global_scale,
    )
    w_ref = index._dequant_chunk(0, vocab)
    for k in (1, 16, 64):
        expected = _dense_topk(w_ref, h, k)
        out_ids = torch.empty(k, dtype=torch.int64, device="cuda")
        for row in range(h.shape[0]):
            index.topk(h[row : row + 1], k, out_ids)
            assert out_ids.tolist() == expected[row]
