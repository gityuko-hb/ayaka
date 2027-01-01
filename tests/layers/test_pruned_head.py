"""The pruned output head: the token of the dense head, whatever the index has to say about it."""

from __future__ import annotations

from typing import Any

import pytest

torch: Any = pytest.importorskip("torch")

from ayaka.configs.device import DeviceConfig  # noqa: E402
from ayaka.configs.engine import EngineConfig  # noqa: E402
from ayaka.configs.host_memory import HostMemoryConfig  # noqa: E402
from ayaka.configs.model_source import ModelSourceConfig  # noqa: E402
from ayaka.core.errors import ConfigError, UnsupportedFeatureError  # noqa: E402
from ayaka.engine._plan_helpers import (  # noqa: E402
    pruned_head_bytes,
    pruned_head_raw_bytes,
    should_offload_pruned_head_to_host,
)
from ayaka.engine.profile import pruned_head_cache_directory  # noqa: E402
from ayaka.entrypoints.cli._flags import build_parser  # noqa: E402
from ayaka.layers.embedding.pruned import PrunedHead, PrunedHeadDescriptor  # noqa: E402
from ayaka.layers.embedding.token import LMHead  # noqa: E402
from ayaka.layers.quantization.fp8 import Fp8Method  # noqa: E402
from ayaka.memory.expert_format import ExpertWeightFormat  # noqa: E402
from ayaka.models.gpt2 import GPT2LMHeadModel  # noqa: E402
from ayaka.models.llama import LlamaForCausalLM  # noqa: E402
from ayaka.ops.backend import load_backend  # noqa: E402
from ayaka.ops.backends.cuda import kernels  # noqa: E402
from ayaka.ops.backends.cuda.sampling import CudaSamplingOps  # noqa: E402
from ayaka.ops.sampling import DrawStream  # noqa: E402
from ayaka.sampling.batch import SamplingBatch  # noqa: E402
from ayaka.utils.dtypes import DType  # noqa: E402
from ayaka.weights.quant import QuantFormat  # noqa: E402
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
def test_pruned_head_flag_accepts_eager_and_multi_bucket_cuda() -> None:
    assert build_parser().parse_args(["run", "m"]).pruned_head is False
    assert build_parser().parse_args(["run", "m", "--pruned-head"]).pruned_head is True
    assert DeviceConfig(device="cuda", pruned_head=True).pruned_head
    assert DeviceConfig(device="cuda", cuda_graph=False, pruned_head=True).pruned_head
    assert DeviceConfig(device="cuda", graph_buckets=(2, 4), pruned_head=True).pruned_head
    with pytest.raises(ConfigError) as caught:
        DeviceConfig(device="cpu", pruned_head=True)
    assert caught.value.path == "device.pruned_head"


@pytest.mark.unit
def test_pruned_head_auto_host_offload_and_cache_dir_helpers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    """Auto Host-UVA offload triggers on untied heads when memory offload/placement is active."""
    monkeypatch.setenv("AYAKA_CACHE_DIR", str(tmp_path))
    assert pruned_head_cache_directory() == tmp_path / "pruned_head"

    ops = load_backend(("torch",), device="cpu", dtype=DType.FP32)
    untied = LlamaForCausalLM(
        llama_config(hidden_size=64, tie_word_embeddings=False),
        ops=ops,
        dtype=DType.BF16,
        device="meta",
    )
    tied = LlamaForCausalLM(
        llama_config(hidden_size=64, tie_word_embeddings=True),
        ops=ops,
        dtype=DType.BF16,
        device="meta",
    )
    dev = DeviceConfig(device="cuda", dtype=DType.BF16, pruned_head=True)
    plain = EngineConfig(source=ModelSourceConfig("m"), device=dev)
    assert not should_offload_pruned_head_to_host(untied, plain)
    assert pruned_head_raw_bytes(untied, plain) == 0

    auto_place = EngineConfig(
        source=ModelSourceConfig("m"),
        device=dev,
        host_memory=HostMemoryConfig(weight_placement="auto"),
    )
    assert not should_offload_pruned_head_to_host(untied, auto_place, weights_spill=False)
    assert pruned_head_raw_bytes(untied, auto_place, weights_spill=False) == 0
    assert should_offload_pruned_head_to_host(untied, auto_place, weights_spill=True)
    assert (
        pruned_head_raw_bytes(untied, auto_place, weights_spill=True)
        == untied.lm_head.weight.nbytes
    )
    assert not should_offload_pruned_head_to_host(tied, auto_place, weights_spill=True)

    for hm in (
        HostMemoryConfig(paged_expert_slots=8),
        HostMemoryConfig(mlp_vram_fraction=0.5),
        HostMemoryConfig(offload_head_to_host=True),
    ):
        cfg = EngineConfig(source=ModelSourceConfig("m"), device=dev, host_memory=hm)
        assert should_offload_pruned_head_to_host(untied, cfg)
        assert pruned_head_raw_bytes(untied, cfg) == untied.lm_head.weight.nbytes
        assert not should_offload_pruned_head_to_host(tied, cfg)
        assert pruned_head_raw_bytes(tied, cfg) == 0

    opt_out = EngineConfig(
        source=ModelSourceConfig("m"),
        device=dev,
        host_memory=HostMemoryConfig(weight_placement="auto", offload_head_to_host=False),
    )
    assert not should_offload_pruned_head_to_host(untied, opt_out)
    assert not should_offload_pruned_head_to_host(untied, opt_out, weights_spill=True)
    assert pruned_head_raw_bytes(untied, opt_out, weights_spill=True) == 0


@pytest.mark.unit
def test_the_plan_refuses_a_head_it_cannot_index(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(kernels, "has_pruned_head", lambda: True)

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


@pytest.mark.gpu
def test_rht_tightens_heavy_tail_outliers_with_zero_soundness_error() -> None:
    """2-Stage Block-RHT crushes heavy-tail coordinate outliers and keeps bit-exact parity."""
    gen = torch.Generator("cuda").manual_seed(77)
    vocab, dim = 16_384, 512
    g_raw = torch.randn((vocab, dim), generator=gen, device="cuda")
    chi2 = (
        torch.randn((vocab, dim, 3), generator=gen, device="cuda").square().sum(-1).clamp_min(0.1)
    )
    head = (g_raw / (chi2 / 3.0).sqrt() * 0.025).bfloat16().contiguous()
    wanted = torch.randint(0, vocab, (4,), generator=gen, device="cuda")
    hidden = (
        (torch.randn((4, dim), generator=gen, device="cuda") * 0.35 + 1.8 * head[wanted].float())
        .bfloat16()
        .contiguous()
    )

    idx_rht = PrunedHead(head, use_rht=True, max_batch=4)
    idx_plain = PrunedHead(head, use_rht=False, max_batch=4)
    assert idx_rht.use_rht is True
    assert idx_plain.use_rht is False

    ratio_rht = float(
        (idx_rht.meta234[:, 6] / idx_rht.meta234[:, 7].clamp_min(1e-8)).median().item()
    )
    ratio_plain = float(
        (idx_plain.meta234[:, 6] / idx_plain.meta234[:, 7].clamp_min(1e-8)).median().item()
    )
    assert ratio_rht < ratio_plain * 0.70

    out_ids = torch.empty((4, 64), dtype=torch.int64, device="cuda")
    idx_rht.topk(hidden, 64, out_ids)
    expected = _dense_topk(head, hidden, 64)
    assert [row.tolist() for row in out_ids] == expected

    out_arg = torch.empty(1, dtype=torch.int64, device="cuda")
    idx_rht.argmax(hidden[:1], out_arg)
    rht_read = idx_rht.rows_read
    idx_plain.argmax(hidden[:1], out_arg)
    plain_read = idx_plain.rows_read
    assert rht_read < plain_read


@pytest.mark.gpu
@pytest.mark.parametrize("batch", [1, 2, 3, 4])
@pytest.mark.parametrize("k", [1, 16, 64])
def test_blackwell_s8_mma_matches_dense_for_batched_b1_to_b4(batch: int, k: int) -> None:
    """Blackwell mma_m16n8k32_s8 path (force_s8=True) matches dense on both sharp & flat rows."""
    head, hidden = _head(4099, 512, seed=400 + batch * 17 + k)
    # Include both sharp rows and a flat/noisy row that triggers fused23_s8 (surv1 >= vocab/4).
    mixed = hidden[:batch].clone()
    mixed[-1] = mixed[-1] * 0.02
    index = PrunedHead(head, use_rht=True, max_batch=batch)
    out_ids = torch.empty((batch, k), dtype=torch.int64, device="cuda")
    out_vals = torch.empty((batch, k), dtype=torch.float32, device="cuda")
    index.topk(mixed, k, out_ids, out_vals, force_s8=True)
    expected = _dense_topk(head, mixed, k)
    assert [row.tolist() for row in out_ids] == expected
    ref_logits = torch.nn.functional.linear(mixed.float(), head.float()).to(mixed.dtype).float()
    for b in range(batch):
        assert torch.equal(out_vals[b], ref_logits[b, out_ids[b]])


@pytest.mark.gpu
@pytest.mark.parametrize("batch", [1, 2, 3, 4])
def test_batched_sample_topk_matches_dense_and_cuda_graph(batch: int) -> None:
    """PrunedHead.sample_topk matches PR #372 canonical sampling bit-exact inside CUDA graphs."""
    ops = load_backend(("cuda", "torch"), device="cuda", dtype=DType.BF16, cuda_graph=True)
    head, hidden = _head(4103, 512, seed=500 + batch)
    index = PrunedHead(head, use_rht=True)
    index.ensure_batch(batch, sampling=True)

    # Mix greedy row (temperature=0, top_k=0) and stochastic top_k <= 64 rows with top_p & min_p.
    temps = [0.8, 0.0, 1.1, 0.65][:batch]
    top_ks = [64, 0, 32, 16][:batch]
    top_ps = [0.9, 1.0, 0.95, 0.85][:batch]
    min_ps = [0.05, 0.0, 0.02, 0.0][:batch]
    sb = SamplingBatch(
        seeds=torch.tensor([11, 22, 33, 44][:batch], dtype=torch.int64, device="cuda"),
        positions=torch.tensor([3, 4, 5, 6][:batch], dtype=torch.int64, device="cuda"),
        sequences=torch.zeros(batch, dtype=torch.int32, device="cuda"),
        temperature=torch.tensor(temps, dtype=torch.float32, device="cuda"),
        top_k=torch.tensor(top_ks, dtype=torch.int32, device="cuda"),
        top_p=torch.tensor(top_ps, dtype=torch.float32, device="cuda"),
        min_p=torch.tensor(min_ps, dtype=torch.float32, device="cuda"),
        all_greedy=False,
    )

    fed = hidden[:batch].clone()
    out = torch.empty(batch, dtype=torch.int64, device="cuda")
    # Warmup + capture in CUDA graph
    for _ in range(2):
        index.sample_topk(fed, sb, out, sampling_ops=ops.sampling)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        index.sample_topk(fed, sb, out, sampling_ops=ops.sampling)

    u = torch.empty(batch, dtype=torch.float32, device="cuda")
    ref = torch.empty(batch, dtype=torch.int64, device="cuda")
    for start in range(0, 16, batch):
        h_slice = hidden[start : start + batch]
        if h_slice.shape[0] < batch:
            break
        fed.copy_(h_slice)
        graph.replay()
        logits = torch.nn.functional.linear(h_slice, head)
        ops.sampling.uniform(sb.seeds, sb.positions, sb.sequences, u, stream=DrawStream.PICK)
        ops.sampling.sample(logits, sb.temperature, sb.top_k, sb.top_p, sb.min_p, u, ref)
        assert out.tolist() == ref.tolist()


@pytest.mark.gpu
def test_llguidance_token_bitmask_fast_path_matches_dense() -> None:
    """Token bitmask filtering skips disallowed tokens (including all Tier-0 rows & <k allowed)."""
    ops = load_backend(("cuda", "torch"), device="cuda", dtype=DType.BF16, cuda_graph=True)
    vocab, dim = 4099, 256
    head, hidden = _head(vocab, dim, seed=600)
    index = PrunedHead(head, use_rht=True, max_batch=4)
    index.ensure_batch(4, sampling=True)

    words = (vocab + 31) // 32
    masks = torch.zeros((4, words), dtype=torch.int32, device="cuda")
    # Row 0: mask out ALL Tier-0 rows (0..511), allow only 600..1200
    for tok in range(600, 1200):
        masks[0, tok // 32] |= 1 << (tok % 32)
    # Row 1: allow ONLY 3 tokens (fewer than k=16 / k=64 -> tests -inf padding!)
    for tok in (777, 1500, 3999):
        masks[1, tok // 32] |= 1 << (tok % 32)
    # Row 2: allow even tokens only
    masks[2] = torch.tensor(0x55555555, dtype=torch.int32, device="cuda")
    # Row 3: allow only the last word (tail bits >= 4064)
    for tok in range(4064, vocab):
        masks[3, tok // 32] |= 1 << (tok % 32)

    h4 = hidden[:4].contiguous()
    logits_f32 = torch.nn.functional.linear(h4, head).float()
    ops.sampling.apply_token_bitmask(logits_f32, masks)

    # 1. Masked greedy argmax
    out_g = torch.empty(4, dtype=torch.int64, device="cuda")
    ref_g = torch.empty(4, dtype=torch.int64, device="cuda")
    index.argmax(h4, out_g, bitmask=masks)
    ops.sampling.argmax(logits_f32, ref_g)
    assert out_g.tolist() == ref_g.tolist()

    # 2. Masked sample_topk (k <= 64, including row 1 with only 3 allowed tokens!)
    sb = SamplingBatch(
        seeds=torch.tensor([1, 2, 3, 4], dtype=torch.int64, device="cuda"),
        positions=torch.tensor([10, 11, 12, 13], dtype=torch.int64, device="cuda"),
        sequences=torch.zeros(4, dtype=torch.int32, device="cuda"),
        temperature=torch.tensor([0.8, 0.9, 0.7, 1.0], dtype=torch.float32, device="cuda"),
        top_k=torch.tensor([32, 64, 16, 8], dtype=torch.int32, device="cuda"),
        top_p=torch.tensor([0.9, 0.95, 1.0, 0.9], dtype=torch.float32, device="cuda"),
        min_p=torch.tensor([0.05, 0.0, 0.02, 0.0], dtype=torch.float32, device="cuda"),
        all_greedy=False,
    )
    out_s = torch.empty(4, dtype=torch.int64, device="cuda")
    ref_s = torch.empty(4, dtype=torch.int64, device="cuda")
    u = torch.empty(4, dtype=torch.float32, device="cuda")
    index.sample_topk(h4, sb, out_s, sampling_ops=ops.sampling, bitmask=masks)
    ops.sampling.uniform(sb.seeds, sb.positions, sb.sequences, u, stream=DrawStream.PICK)
    ops.sampling.sample(logits_f32, sb.temperature, sb.top_k, sb.top_p, sb.min_p, u, ref_s)
    assert out_s.tolist() == ref_s.tolist()


@pytest.mark.gpu
def test_exact_minp_pruning_matches_dense_and_detects_overflow() -> None:
    """Exact min_p (top_k=0, top_p=1.0) matches dense PR #372 bit-exact & reports overflow."""
    ops = load_backend(("cuda", "torch"), device="cuda", dtype=DType.BF16, cuda_graph=True)
    head, hidden = _head(4099, 256, seed=700)
    index = PrunedHead(head, use_rht=True, max_batch=4)
    index.ensure_batch(4, sampling=True)

    # Sharp queries: well within 512 candidates
    sharp = (hidden[:4].float() * 2.5).bfloat16().contiguous()
    sb = SamplingBatch(
        seeds=torch.tensor([101, 202, 303, 404], dtype=torch.int64, device="cuda"),
        positions=torch.tensor([1, 2, 3, 4], dtype=torch.int64, device="cuda"),
        sequences=torch.zeros(4, dtype=torch.int32, device="cuda"),
        temperature=torch.tensor([0.7, 0.9, 0.5, 0.8], dtype=torch.float32, device="cuda"),
        top_k=torch.zeros(4, dtype=torch.int32, device="cuda"),
        top_p=torch.ones(4, dtype=torch.float32, device="cuda"),
        min_p=torch.tensor([0.05, 0.1, 0.02, 0.15], dtype=torch.float32, device="cuda"),
        all_greedy=False,
    )
    out = torch.empty(4, dtype=torch.int64, device="cuda")
    ref = torch.empty(4, dtype=torch.int64, device="cuda")
    u = torch.empty(4, dtype=torch.float32, device="cuda")
    ok = index.sample_minp(sharp, sb, out, sampling_ops=ops.sampling)
    assert ok is True
    logits = torch.nn.functional.linear(sharp, head)
    ops.sampling.uniform(sb.seeds, sb.positions, sb.sequences, u, stream=DrawStream.PICK)
    ops.sampling.sample(logits, sb.temperature, sb.top_k, sb.top_p, sb.min_p, u, ref)
    assert out.tolist() == ref.tolist()

    # Zero hidden state -> all 4,099 logits equal 0.0 -> overflows 512 cap cleanly!
    flat = torch.zeros_like(sharp)
    assert index.sample_minp(flat, sb, out, sampling_ops=ops.sampling) is False


@pytest.mark.gpu
def test_fp32_stage5_batch_invariance_and_linear_f32_parity() -> None:
    """FP32 Stage 5 is batch-invariant and matches ayaka_linear_f32 bit-for-bit when available."""
    base_bf16, base_h = _head(2053, 256, seed=800)
    head_f32 = base_bf16.float().contiguous()
    hidden_f32 = base_h[:4].float().contiguous()

    index = PrunedHead(head_f32, use_rht=True, max_batch=4)
    out_ids = torch.empty((4, 32), dtype=torch.int64, device="cuda")
    out_vals = torch.empty((4, 32), dtype=torch.float32, device="cuda")
    index.topk(hidden_f32, 32, out_ids, out_vals)

    # Batch-invariant float4 warp reduction: B=1 must match row 0 of B=4 bit-for-bit.
    single_ids = torch.empty((1, 32), dtype=torch.int64, device="cuda")
    single_vals = torch.empty((1, 32), dtype=torch.float32, device="cuda")
    index.topk(hidden_f32[:1].contiguous(), 32, single_ids, single_vals)
    assert single_ids[0].tolist() == out_ids[0].tolist()
    assert torch.equal(single_vals[0], out_vals[0])

    linear_f32 = getattr(kernels, "linear_f32", None)
    if callable(linear_f32):
        dense_logits = torch.empty((4, 2053), dtype=torch.float32, device="cuda")
        assert linear_f32(hidden_f32, head_f32, None, dense_logits)
        for b in range(4):
            assert torch.equal(out_vals[b], dense_logits[b, out_ids[b]])
    else:
        dense_logits = torch.nn.functional.linear(hidden_f32, head_f32)
        for b in range(4):
            assert torch.allclose(out_vals[b], dense_logits[b, out_ids[b]], atol=1e-4, rtol=1e-5)


@pytest.mark.gpu
def test_quantized_fp8_lmhead_descriptor_and_softcap_parity() -> None:
    """LMHead.pruned_descriptor() indexes FP8 heads & Gemma-4 softcap matches dense bit-exact."""
    ops = load_backend(("cuda", "torch"), device="cuda", dtype=DType.BF16, cuda_graph=True)
    vocab, dim = 1024, 256
    base_bf16, base_h = _head(vocab, dim, seed=900)
    w_f32 = base_bf16.float()

    # FP8_BLOCK128 LMHead
    qfmt_blk = QuantFormat(
        producer="fp8",
        weight_dtype=DType.FP8_E4M3,
        scale_layout="block",
        block=(128, 128),
        scale_name="weight_scale_inv",
    )
    lm_blk = LMHead(
        dim, vocab, ops=ops, dtype=torch.bfloat16, device="cuda", quant=Fp8Method(qfmt_blk)
    )
    vb, db = vocab // 128, dim // 128
    w_blk = w_f32.reshape(vb, 128, db, 128)
    sc_blk = (w_blk.abs().amax(dim=(1, 3)) / 448.0).clamp_min(1e-12).float().contiguous()
    lm_blk.weight.copy_(
        (w_blk / sc_blk[:, None, :, None]).reshape(vocab, dim).to(torch.float8_e4m3fn)
    )
    assert lm_blk.weight_scale is not None
    lm_blk.weight_scale.copy_(sc_blk)

    desc = lm_blk.pruned_descriptor(logit_softcap=30.0)
    assert desc is not None
    assert desc.weight_format is ExpertWeightFormat.FP8_BLOCK128
    assert PrunedHead.supports_descriptor(desc)

    idx = PrunedHead.from_descriptor(desc, max_batch=2)
    h2 = base_h[:2].contiguous()
    out_ids = torch.empty((2, 16), dtype=torch.int64, device="cuda")
    out_vals = torch.empty((2, 16), dtype=torch.float32, device="cuda")
    idx.topk(h2, 16, out_ids, out_vals)

    w_ref = idx._dequant_chunk(0, vocab)
    raw = torch.nn.functional.linear(h2.float(), w_ref)
    capped = (torch.tanh(raw.double() / 30.0) * 30.0).float()
    for b in range(2):
        pairs = sorted(enumerate(capped[b].tolist()), key=lambda p: (-p[1], p[0]))
        assert out_ids[b].tolist() == [p[0] for p in pairs[:16]]


@pytest.mark.unit
def test_models_expose_pruned_head_descriptor() -> None:
    """Models with LMHead expose pruned_head_descriptor() on meta tensors."""
    ops = load_backend(("torch",), device="cpu", dtype=DType.FP32)
    llama = LlamaForCausalLM(llama_config(hidden_size=64), ops=ops, dtype=DType.BF16, device="meta")
    desc = llama.pruned_head_descriptor()
    assert isinstance(desc, PrunedHeadDescriptor)
    assert PrunedHead.supports_descriptor(desc)
    assert desc.resolved_shape() == (llama.config.vocab_size, 64)

    gpt2_cfg = llama_config(hidden_size=64)
    from dataclasses import replace

    gpt2 = GPT2LMHeadModel(
        replace(
            gpt2_cfg,
            architecture="GPT2LMHeadModel",
            num_kv_heads=gpt2_cfg.num_attention_heads,
            head_dim=64 // gpt2_cfg.num_attention_heads,
            hidden_act="gelu_new",
            max_position_embeddings=256,
        ),
        ops=ops,
        dtype=DType.BF16,
        device="meta",
    )
    gpt2_desc = gpt2.pruned_head_descriptor()
    assert isinstance(gpt2_desc, PrunedHeadDescriptor)
    assert PrunedHead.supports_descriptor(gpt2_desc)


@pytest.mark.gpu
@pytest.mark.parametrize("force_s8", [False, True])
def test_pruned_head_wide_dim_pass1_q16_parity(force_s8: bool) -> None:
    """At H >= 4096, full q_int16 Pass 1 (b1 & s8) matches dense for B=1 and B=4."""
    vocab, dim = 4096, 4096
    head, _ = _head(vocab, dim, seed=1050)
    idx = PrunedHead(head, use_rht=True, max_batch=4)
    ops = load_backend(("cuda", "torch"), device="cuda", dtype=DType.BF16, cuda_graph=True)

    for batch in (1, 4):
        targets = torch.linspace(700, vocab - 50, batch, device="cuda").long()
        gen = torch.Generator(device="cuda").manual_seed(1150 + batch)
        noise = torch.randn((batch, dim), generator=gen, device="cuda", dtype=torch.float32) * 0.25
        h = (head[targets].float() * 2.5 + noise).bfloat16().contiguous()

        dense = torch.nn.functional.linear(h, head)
        ref_arg = torch.empty(batch, dtype=torch.int64, device="cuda")
        ops.sampling.argmax(dense, ref_arg)

        out_arg = torch.empty(batch, dtype=torch.int64, device="cuda")
        idx.argmax(h, out_arg, force_s8=force_s8)
        assert out_arg.tolist() == ref_arg.tolist()

        out_ids = torch.empty((batch, 16), dtype=torch.int64, device="cuda")
        out_vals = torch.empty((batch, 16), dtype=torch.float32, device="cuda")
        idx.topk(h, 16, out_ids, out_vals, force_s8=force_s8)
        for b in range(batch):
            pairs = sorted(enumerate(dense[b].float().tolist()), key=lambda p: (-p[1], p[0]))
            assert out_ids[b].tolist() == [p[0] for p in pairs[:16]]


def _batched_queries(head: Any, batch: int, *, seed: int) -> Any:
    """Create sharp multi-row queries pointing near distinct head rows (for B = 8..512 tests)."""
    vocab, dim = int(head.shape[0]), int(head.shape[1])
    gen = torch.Generator(device=head.device).manual_seed(seed)
    targets = torch.randint(0, vocab, (batch,), generator=gen, device=head.device)
    t1 = head.index_select(0, targets).float()
    t1 = t1 / t1.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    noise = torch.randn((batch, dim), generator=gen, device=head.device)
    noise = noise / noise.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    h = (3.2 * t1 + 0.85 * noise) * 20.0
    return h.to(head.dtype).contiguous()


@pytest.mark.gpu
def test_pruned_head_high_batch_w4a8_parity_and_overflow_valve() -> None:
    """Regime 2 W4A8 + Row-Grouped Stage 5 + Per-Row Overflow Valve matches dense at B=8..512."""
    assert kernels.has_pruned_head_batched()
    assert kernels.has_vocab_tiled_head()
    ops = load_backend(("cuda", "torch"), device="cuda", dtype=DType.BF16, cuda_graph=True)
    vocab, dim = 4099, 256
    head, _ = _head(vocab, dim, seed=910)
    index = PrunedHead(head, use_rht=True, max_batch=4)

    for batch in (8, 16, 64, 128, 256, 512):
        h = _batched_queries(head, batch, seed=920 + batch)
        # Force row 3 to all-zeros (triggers Per-Row Overflow Valve -> exact completion!).
        h[3].zero_()
        dense = torch.nn.functional.linear(h, head)

        ref_arg = torch.empty(batch, dtype=torch.int64, device="cuda")
        ops.sampling.argmax(dense, ref_arg)
        out_arg = torch.empty(batch, dtype=torch.int64, device="cuda")
        index.argmax(h, out_arg)
        assert out_arg.tolist() == ref_arg.tolist()
        assert index.unique_vocab_read > 0

        sb = SamplingBatch(
            seeds=torch.arange(1, batch + 1, dtype=torch.int64, device="cuda"),
            positions=torch.arange(5, 5 + batch, dtype=torch.int64, device="cuda"),
            sequences=torch.zeros(batch, dtype=torch.int32, device="cuda"),
            temperature=torch.full((batch,), 0.8, dtype=torch.float32, device="cuda"),
            top_k=torch.full((batch,), 64, dtype=torch.int32, device="cuda"),
            top_p=torch.full((batch,), 0.9, dtype=torch.float32, device="cuda"),
            min_p=torch.full((batch,), 0.05, dtype=torch.float32, device="cuda"),
            all_greedy=False,
        )
        u = torch.empty(batch, dtype=torch.float32, device="cuda")
        ref_k = torch.empty(batch, dtype=torch.int64, device="cuda")
        ops.sampling.uniform(sb.seeds, sb.positions, sb.sequences, u, stream=DrawStream.PICK)
        ops.sampling.sample(dense, sb.temperature, sb.top_k, sb.top_p, sb.min_p, u, ref_k)
        out_k = torch.empty(batch, dtype=torch.int64, device="cuda")
        index.sample_topk(h, sb, out_k, sampling_ops=ops.sampling, k=64)
        assert out_k.tolist() == ref_k.tolist()

        sb_minp = SamplingBatch(
            seeds=sb.seeds,
            positions=sb.positions,
            sequences=sb.sequences,
            temperature=torch.full((batch,), 0.75, dtype=torch.float32, device="cuda"),
            top_k=torch.zeros(batch, dtype=torch.int32, device="cuda"),
            top_p=torch.ones(batch, dtype=torch.float32, device="cuda"),
            min_p=torch.full((batch,), 0.05, dtype=torch.float32, device="cuda"),
            all_greedy=False,
        )
        ref_m = torch.empty(batch, dtype=torch.int64, device="cuda")
        ops.sampling.uniform(
            sb_minp.seeds, sb_minp.positions, sb_minp.sequences, u, stream=DrawStream.PICK
        )
        ops.sampling.sample(
            dense, sb_minp.temperature, sb_minp.top_k, sb_minp.top_p, sb_minp.min_p, u, ref_m
        )
        out_m = torch.empty(batch, dtype=torch.int64, device="cuda")
        ov = index.batched_sample_minp(
            h, sb_minp, out_m, sampling_ops=ops.sampling, allow_fallback=True
        )
        assert ov >= 1  # zero row 3 must trip overflow valve cleanly
        assert out_m.tolist() == ref_m.tolist()

    # Shrinking from B=512 back to B=16 reuses the fixed-offset self-resetting vocab_deg cleanly.
    h16 = _batched_queries(head, 16, seed=999)
    ref16 = torch.empty(16, dtype=torch.int64, device="cuda")
    ops.sampling.argmax(torch.nn.functional.linear(h16, head), ref16)
    out16 = torch.empty(16, dtype=torch.int64, device="cuda")
    index.argmax(h16, out16)
    assert out16.tolist() == ref16.tolist()


@pytest.mark.gpu
def test_pruned_head_high_batch_bitmask_and_softcap() -> None:
    """High-batch Regime 2 & Regime 3 match dense with varying per-row masks and softcap=30."""
    ops = load_backend(("cuda", "torch"), device="cuda", dtype=DType.BF16, cuda_graph=True)
    vocab, dim, batch = 4099, 256, 16
    head, _ = _head(vocab, dim, seed=930)
    index = PrunedHead(head, logit_softcap=30.0, use_rht=True, max_batch=4)
    h = _batched_queries(head, batch, seed=931)

    words = (vocab + 31) // 32
    masks = torch.full((batch, words), -1, dtype=torch.int32, device="cuda")
    # Row 0: mask out all Tier-0 rows (0..511), allow only 700..1300.
    masks[0].zero_()
    for tok in range(700, 1300):
        masks[0, tok // 32] |= 1 << (tok % 32)
    # Row 1: allow only 3 tokens (< top_k=16).
    masks[1].zero_()
    for tok in (555, 1999, 4098):
        masks[1, tok // 32] |= 1 << (tok % 32)
    # Row 2: even tokens only.
    masks[2] = torch.tensor(0x55555555, dtype=torch.int32, device="cuda")

    raw = torch.nn.functional.linear(h.float(), head.float())
    capped = (torch.tanh(raw.double() / 30.0) * 30.0).float()
    ops.sampling.apply_token_bitmask(capped, masks)

    ref_arg = torch.empty(batch, dtype=torch.int64, device="cuda")
    ops.sampling.argmax(capped, ref_arg)

    out_r2 = torch.empty(batch, dtype=torch.int64, device="cuda")
    out_r3 = torch.empty(batch, dtype=torch.int64, device="cuda")
    index.batched_argmax(h, out_r2, bitmask=masks)
    index.vocab_tiled_argmax(h, out_r3, bitmask=masks, tile_vocab=256)
    assert out_r2.tolist() == ref_arg.tolist()
    assert out_r3.tolist() == ref_arg.tolist()

    sb = SamplingBatch(
        seeds=torch.arange(10, 10 + batch, dtype=torch.int64, device="cuda"),
        positions=torch.arange(1, 1 + batch, dtype=torch.int64, device="cuda"),
        sequences=torch.zeros(batch, dtype=torch.int32, device="cuda"),
        temperature=torch.full((batch,), 0.85, dtype=torch.float32, device="cuda"),
        top_k=torch.full((batch,), 16, dtype=torch.int32, device="cuda"),
        top_p=torch.full((batch,), 0.92, dtype=torch.float32, device="cuda"),
        min_p=torch.full((batch,), 0.03, dtype=torch.float32, device="cuda"),
        all_greedy=False,
    )
    u = torch.empty(batch, dtype=torch.float32, device="cuda")
    ref_s = torch.empty(batch, dtype=torch.int64, device="cuda")
    ops.sampling.uniform(sb.seeds, sb.positions, sb.sequences, u, stream=DrawStream.PICK)
    ops.sampling.sample(capped, sb.temperature, sb.top_k, sb.top_p, sb.min_p, u, ref_s)

    out_s2 = torch.empty(batch, dtype=torch.int64, device="cuda")
    out_s3 = torch.empty(batch, dtype=torch.int64, device="cuda")
    index.batched_sample_topk(h, sb, out_s2, sampling_ops=ops.sampling, bitmask=masks, k=16)
    index.vocab_tiled_sample_topk(
        h, sb, out_s3, sampling_ops=ops.sampling, bitmask=masks, k=16, tile_vocab=256
    )
    assert out_s2.tolist() == ref_s.tolist()
    assert out_s3.tolist() == ref_s.tolist()


@pytest.mark.gpu
def test_pruned_head_high_batch_fp32_scalar_and_quantized_formats() -> None:
    """High-batch Stage 5 matches ayaka_linear_f32 bit-exact, scalar dim=128, and quantized."""
    # 1. FP32 batch-invariance & ayaka_linear_f32 bit-exact parity at B=16
    vocab, dim, batch = 2053, 256, 16
    base_bf16, _ = _head(vocab, dim, seed=940)
    w_f32 = base_bf16.float().contiguous()
    h_f32 = _batched_queries(w_f32, batch, seed=941)

    idx_f32 = PrunedHead(w_f32, use_rht=True, max_batch=4)
    out_ids = torch.empty((batch, 16), dtype=torch.int64, device="cuda")
    out_vals = torch.empty((batch, 16), dtype=torch.float32, device="cuda")
    idx_f32.batched_topk(h_f32, 16, out_ids, out_vals)
    single_ids = torch.empty((1, 16), dtype=torch.int64, device="cuda")
    single_vals = torch.empty((1, 16), dtype=torch.float32, device="cuda")
    idx_f32.topk(h_f32[:1].contiguous(), 16, single_ids, single_vals)
    assert single_ids[0].tolist() == out_ids[0].tolist()
    assert torch.equal(single_vals[0], out_vals[0])

    linear_f32 = getattr(kernels, "linear_f32", None)
    if callable(linear_f32):
        dense_f32 = torch.empty((batch, vocab), dtype=torch.float32, device="cuda")
        assert linear_f32(h_f32, w_f32, None, dense_f32)
        for b in range(batch):
            assert torch.equal(out_vals[b], dense_f32[b, out_ids[b]])
    else:
        dense_f32 = torch.nn.functional.linear(h_f32, w_f32)
        for b in range(batch):
            assert torch.allclose(out_vals[b], dense_f32[b, out_ids[b]], atol=1e-4, rtol=1e-5)

    # 2. Scalar W4A8 fallback when dim % 256 != 0 (dim = 128)
    w_128, _ = _head(1024, 128, seed=942)
    h_128 = _batched_queries(w_128, 16, seed=943)
    idx_128 = PrunedHead(w_128, max_batch=4)
    out_128 = torch.empty(16, dtype=torch.int64, device="cuda")
    idx_128.batched_argmax(h_128, out_128)
    ops = load_backend(("cuda", "torch"), device="cuda", dtype=DType.BF16, cuda_graph=True)
    ref_128 = torch.empty(16, dtype=torch.int64, device="cuda")
    ops.sampling.argmax(torch.nn.functional.linear(h_128, w_128), ref_128)
    assert out_128.tolist() == ref_128.tolist()

    # 3. Quantized FP8_BLOCK128 & MXFP4_BLK32 high-batch Regime 2 + Regime 3
    w_q, _ = _head(1024, 256, seed=944)
    h_q = _batched_queries(w_q, 16, seed=945)
    wf = w_q.float().reshape(8, 128, 2, 128)
    sc_fp8 = (wf.abs().amax(dim=(1, 3)) / 448.0).clamp_min(1e-12).float().contiguous()
    w_fp8 = (wf / sc_fp8[:, None, :, None]).reshape(1024, 256).to(torch.float8_e4m3fn).contiguous()
    idx_fp8 = PrunedHead(
        w_fp8, weight_format=ExpertWeightFormat.FP8_BLOCK128, scales=sc_fp8, max_batch=4
    )
    lg_fp8 = torch.empty((16, 1024), dtype=torch.bfloat16, device="cuda")
    assert kernels.fp8_block128_gemm(h_q, w_fp8, sc_fp8, None, lg_fp8)
    ref_fp8 = torch.empty(16, dtype=torch.int64, device="cuda")
    ops.sampling.argmax(lg_fp8, ref_fp8)
    out_fp8_r2 = torch.empty(16, dtype=torch.int64, device="cuda")
    out_fp8_r3 = torch.empty(16, dtype=torch.int64, device="cuda")
    idx_fp8.batched_argmax(h_q, out_fp8_r2)
    idx_fp8.vocab_tiled_argmax(h_q, out_fp8_r3, tile_vocab=256)
    assert out_fp8_r2.tolist() == ref_fp8.tolist()
    assert out_fp8_r3.tolist() == ref_fp8.tolist()


@pytest.mark.gpu
def test_vocab_tiled_head_regime3_cuda_graph_replay() -> None:
    """Regime 3 Vocab-Tiled argmax and sample_topk capture and replay bit-exact in CUDA Graphs."""
    ops = load_backend(("cuda", "torch"), device="cuda", dtype=DType.BF16, cuda_graph=True)
    vocab, dim, batch = 4099, 256, 16
    head, _ = _head(vocab, dim, seed=950)
    index = PrunedHead(head, max_batch=4)
    index.ensure_vocab_tiled(batch, k=32, tile_vocab=256, dtype=torch.bfloat16, sampling=True)

    fed = torch.zeros((batch, dim), dtype=torch.bfloat16, device="cuda")
    out_arg = torch.empty(batch, dtype=torch.int64, device="cuda")
    out_samp = torch.empty(batch, dtype=torch.int64, device="cuda")
    sb = SamplingBatch(
        seeds=torch.arange(1, batch + 1, dtype=torch.int64, device="cuda"),
        positions=torch.arange(3, 3 + batch, dtype=torch.int64, device="cuda"),
        sequences=torch.zeros(batch, dtype=torch.int32, device="cuda"),
        temperature=torch.full((batch,), 0.8, dtype=torch.float32, device="cuda"),
        top_k=torch.full((batch,), 32, dtype=torch.int32, device="cuda"),
        top_p=torch.full((batch,), 0.9, dtype=torch.float32, device="cuda"),
        min_p=torch.full((batch,), 0.05, dtype=torch.float32, device="cuda"),
        all_greedy=False,
    )

    # Warmup on side stream before CUDA Graph capture
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(2):
            index.vocab_tiled_argmax(fed, out_arg, tile_vocab=256)
            index.vocab_tiled_sample_topk(
                fed, sb, out_samp, sampling_ops=ops.sampling, k=32, tile_vocab=256
            )
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        index.vocab_tiled_argmax(fed, out_arg, tile_vocab=256)
        index.vocab_tiled_sample_topk(
            fed, sb, out_samp, sampling_ops=ops.sampling, k=32, tile_vocab=256
        )

    u = torch.empty(batch, dtype=torch.float32, device="cuda")
    ref_arg = torch.empty(batch, dtype=torch.int64, device="cuda")
    ref_samp = torch.empty(batch, dtype=torch.int64, device="cuda")
    for trial in range(3):
        h = _batched_queries(head, batch, seed=960 + trial)
        fed.copy_(h)
        graph.replay()
        dense = torch.nn.functional.linear(h, head)
        ops.sampling.argmax(dense, ref_arg)
        ops.sampling.uniform(sb.seeds, sb.positions, sb.sequences, u, stream=DrawStream.PICK)
        ops.sampling.sample(dense, sb.temperature, sb.top_k, sb.top_p, sb.min_p, u, ref_samp)
        assert out_arg.tolist() == ref_arg.tolist()
        assert out_samp.tolist() == ref_samp.tolist()


@pytest.mark.gpu
@pytest.mark.parametrize("dim", [4096, 4128])
def test_pruned_head_batched_w4a16_wide_dim(dim: int) -> None:
    """Regime-2 2-limb W4A16 + plane0 pre-seed at H >= 4096 matches dense across B=16/32/64."""
    vocab = 8192
    head, _ = _head(vocab, dim, seed=1011 + dim)
    idx = PrunedHead(head, use_rht=True, max_batch=4)
    ops = load_backend(("cuda", "torch"), device="cuda", dtype=DType.BF16, cuda_graph=True)

    for batch in (16, 32, 64):
        targets = torch.linspace(1000, vocab - 100, batch, device="cuda").long()
        gen = torch.Generator(device="cuda").manual_seed(1200 + dim + batch)
        noise = torch.randn((batch, dim), generator=gen, device="cuda", dtype=torch.float32) * 0.2
        h = (head[targets].float() * 3.0 + noise).bfloat16().contiguous()

        dense = torch.nn.functional.linear(h, head)
        ref_arg = torch.empty(batch, dtype=torch.int64, device="cuda")
        ops.sampling.argmax(dense, ref_arg)

        out_arg = torch.empty(batch, dtype=torch.int64, device="cuda")
        ov = idx.batched_argmax(h, out_arg)
        assert out_arg.tolist() == ref_arg.tolist()
        if dim == 4096:
            assert ov == 0, (
                f"expected zero overflows with W4A16 + plane0 pre-seed, got {ov}/{batch}"
            )

        if batch == 32:
            seeds = torch.arange(1, batch + 1, dtype=torch.int64, device="cuda")
            pos = torch.arange(1, batch + 1, dtype=torch.int64, device="cuda")
            seqs = torch.zeros(batch, dtype=torch.int32, device="cuda")
            sb_k = SamplingBatch(
                seeds=seeds,
                positions=pos,
                sequences=seqs,
                temperature=torch.full((batch,), 0.8, dtype=torch.float32, device="cuda"),
                top_k=torch.full((batch,), 16, dtype=torch.int32, device="cuda"),
                top_p=torch.full((batch,), 0.9, dtype=torch.float32, device="cuda"),
                min_p=torch.full((batch,), 0.05, dtype=torch.float32, device="cuda"),
                all_greedy=False,
            )
            sb_m = SamplingBatch(
                seeds=seeds,
                positions=pos,
                sequences=seqs,
                temperature=torch.full((batch,), 0.8, dtype=torch.float32, device="cuda"),
                top_k=torch.zeros(batch, dtype=torch.int32, device="cuda"),
                top_p=torch.ones(batch, dtype=torch.float32, device="cuda"),
                min_p=torch.full((batch,), 0.05, dtype=torch.float32, device="cuda"),
                all_greedy=False,
            )
            u = torch.empty(batch, dtype=torch.float32, device="cuda")
            ops.sampling.uniform(
                sb_k.seeds, sb_k.positions, sb_k.sequences, u, stream=DrawStream.PICK
            )
            ref_k = torch.empty(batch, dtype=torch.int64, device="cuda")
            ref_m = torch.empty(batch, dtype=torch.int64, device="cuda")
            ops.sampling.sample(
                dense, sb_k.temperature, sb_k.top_k, sb_k.top_p, sb_k.min_p, u, ref_k
            )
            ops.sampling.sample(
                dense, sb_m.temperature, sb_m.top_k, sb_m.top_p, sb_m.min_p, u, ref_m
            )

            out_k = torch.empty(batch, dtype=torch.int64, device="cuda")
            out_m = torch.empty(batch, dtype=torch.int64, device="cuda")
            idx.batched_sample_topk(h, sb_k, out_k, sampling_ops=ops.sampling, k=16)
            idx.batched_sample_minp(h, sb_m, out_m, sampling_ops=ops.sampling, allow_fallback=True)
            assert out_k.tolist() == ref_k.tolist()
            assert out_m.tolist() == ref_m.tolist()


@pytest.mark.gpu
def test_pruned_head_cuda_builder_matches_python_and_disk_cache(tmp_path: Any) -> None:
    """Fused CUDA builder + Streaming Sketch + zero-pickle Disk Cache match dense bit-exact."""
    assert kernels.has_pruned_head_builder()
    ops = load_backend(("cuda", "torch"), device="cuda", dtype=DType.BF16, cuda_graph=True)

    for vocab, dim in ((1027, 128), (4099, 512)):
        head, _ = _head(vocab, dim, seed=970 + dim)
        h = _batched_queries(head, 16, seed=980 + dim)
        ref = torch.empty(16, dtype=torch.int64, device="cuda")
        ops.sampling.argmax(torch.nn.functional.linear(h, head), ref)

        # Cold build (writes disk cache via CUDA builder + Streaming Sketch)
        idx_cold = PrunedHead(head, use_rht=True, max_batch=4, cache_dir=tmp_path)
        assert idx_cold.loaded_from_cache is False

        # Warm reload from disk cache (bit-identical buffers!)
        idx_warm = PrunedHead(head, use_rht=True, max_batch=4, cache_dir=tmp_path)
        assert idx_warm.loaded_from_cache is True
        for name in ("plane0", "plane1", "plane2", "plane3", "coords", "meta1", "meta234"):
            assert torch.equal(getattr(idx_cold, name), getattr(idx_warm, name))

        # Exact parity in both Regime 1 (B=4) and Regime 2 (B=16)
        out_r1 = torch.empty(4, dtype=torch.int64, device="cuda")
        out_r2 = torch.empty(16, dtype=torch.int64, device="cuda")
        idx_warm.argmax(h[:4].contiguous(), out_r1)
        idx_warm.argmax(h, out_r2)
        assert out_r1.tolist() == ref[:4].tolist()
        assert out_r2.tolist() == ref.tolist()

        # Mutating a weight row changes cache_key() -> cache miss + exact rebuild
        mut = head.clone()
        mut[0].add_(0.25)
        idx_mut = PrunedHead(mut, use_rht=True, max_batch=4, cache_dir=tmp_path)
        assert idx_mut.loaded_from_cache is False
        assert idx_mut.cache_key() != idx_cold.cache_key()


@pytest.mark.gpu
def test_pruned_head_zero_vram_host_uva_stage5_and_offload() -> None:
    """Zero-VRAM Host-UVA Stage 5 works on pinned/pageable CPU heads (BF16 & FP8) and offload."""
    ops = load_backend(("cuda", "torch"), device="cuda", dtype=DType.BF16, cuda_graph=True)
    vocab, dim = 4099, 512
    head_gpu, _ = _head(vocab, dim, seed=990)
    h = _batched_queries(head_gpu, 16, seed=991)
    dense = torch.nn.functional.linear(h, head_gpu)
    ref_arg = torch.empty(16, dtype=torch.int64, device="cuda")
    ops.sampling.argmax(dense, ref_arg)

    # 1. Construct directly from pageable CPU tensor (registers via cudaHostRegisterMapped!)
    head_cpu = head_gpu.detach().cpu().contiguous()
    idx_uva = PrunedHead(head_cpu, device="cuda", use_rht=True, max_batch=4)
    assert idx_uva.host_resident is True
    assert idx_uva.head_weight.device.type == "cpu"

    out_b1 = torch.empty(1, dtype=torch.int64, device="cuda")
    out_b4 = torch.empty(4, dtype=torch.int64, device="cuda")
    out_b16 = torch.empty(16, dtype=torch.int64, device="cuda")
    out_vt = torch.empty(16, dtype=torch.int64, device="cuda")
    idx_uva.argmax(h[:1].contiguous(), out_b1)
    idx_uva.argmax(h[:4].contiguous(), out_b4)
    idx_uva.argmax(h, out_b16)
    idx_uva.vocab_tiled_argmax(h, out_vt, tile_vocab=512)
    assert out_b1.tolist() == ref_arg[:1].tolist()
    assert out_b4.tolist() == ref_arg[:4].tolist()
    assert out_b16.tolist() == ref_arg.tolist()
    assert out_vt.tolist() == ref_arg.tolist()

    # 2. Construct on GPU then offload_head_to_host() -> frees head VRAM & preserves parity
    idx_off = PrunedHead(head_gpu.clone(), use_rht=True, max_batch=4)
    assert idx_off.host_resident is False
    freed = idx_off.offload_head_to_host()
    assert freed == head_gpu.nbytes
    assert idx_off.host_resident is True
    out_off = torch.empty(16, dtype=torch.int64, device="cuda")
    idx_off.argmax(h, out_off)
    assert out_off.tolist() == ref_arg.tolist()

    # 3. Host-UVA FP8_BLOCK128 head
    w_q, _ = _head(1024, 256, seed=992)
    h_q = _batched_queries(w_q, 8, seed=993)
    wf = w_q.float().reshape(8, 128, 2, 128)
    sc = (wf.abs().amax(dim=(1, 3)) / 448.0).clamp_min(1e-12).float().contiguous()
    w_fp8 = (wf / sc[:, None, :, None]).reshape(1024, 256).to(torch.float8_e4m3fn).contiguous()
    lg_ref = torch.empty((8, 1024), dtype=torch.bfloat16, device="cuda")
    assert kernels.fp8_block128_gemm(h_q, w_fp8, sc, None, lg_ref)
    ref8 = torch.empty(8, dtype=torch.int64, device="cuda")
    ops.sampling.argmax(lg_ref, ref8)

    idx_fp8_uva = PrunedHead(
        w_fp8.cpu().pin_memory(),
        weight_format=ExpertWeightFormat.FP8_BLOCK128,
        scales=sc.cpu().pin_memory(),
        device="cuda",
        max_batch=4,
    )
    assert idx_fp8_uva.host_resident is True
    out8 = torch.empty(8, dtype=torch.int64, device="cuda")
    idx_fp8_uva.argmax(h_q, out8)
    assert out8.tolist() == ref8.tolist()

    # 4. LMHead.forward() streams tiles seamlessly when weight is host-resident
    lm = LMHead(dim, vocab, ops=ops, dtype=torch.bfloat16, device="cpu")
    lm.weight.data.copy_(head_cpu)
    streamed_logits = lm(h[:2])
    assert streamed_logits.device == h.device
    assert torch.allclose(streamed_logits, dense[:2], atol=1e-2, rtol=1e-2)


@pytest.mark.gpu
def test_pruned_head_tp_4byte_max_sync_and_sharded_argmax() -> None:
    """TP 4-byte max(tau) sync kernel & sharded-vocab argmax match unsharded dense head."""
    # 1. Verify symm_allreduce_max_f32 for world_size in {2, 4, 8}
    for ws in (2, 4, 8):
        peers = [
            torch.randn(16, dtype=torch.float32, device="cuda") * 10.0 - 5.0 for _ in range(ws)
        ]
        out = torch.empty(16, dtype=torch.float32, device="cuda")
        PrunedHead.sync_tp_thresholds(peers, out)
        expected = torch.stack(peers, dim=0).amax(dim=0)
        assert torch.equal(out, expected)

    # 2. Verify 4-way vocab-sharded PrunedHead reproduces unsharded dense argmax + tie-break!
    vocab, dim, batch = 4096, 256, 8
    head, _ = _head(vocab, dim, seed=995)
    # Force an exact cross-shard tie between shard 1 (row 1029) and shard 3 (row 3077)
    h = _batched_queries(head, batch, seed=996)
    head[1029] = (h[0].float() * 4.0).bfloat16()
    head[3077] = head[1029]  # row 0 must pick 1029 (smaller global ID across shards!)

    ops = load_backend(("cuda", "torch"), device="cuda", dtype=DType.BF16, cuda_graph=True)
    ref = torch.empty(batch, dtype=torch.int64, device="cuda")
    ops.sampling.argmax(torch.nn.functional.linear(h, head), ref)

    shard = vocab // 4
    shard_ids: list[Any] = []
    shard_vals: list[Any] = []
    offsets: list[int] = []
    for r in range(4):
        off = r * shard
        sub = PrunedHead(head[off : off + shard].contiguous(), use_rht=True, max_batch=4)
        ids_r = torch.empty((batch, 1), dtype=torch.int64, device="cuda")
        vals_r = torch.empty((batch, 1), dtype=torch.float32, device="cuda")
        sub.topk(h, 1, ids_r, vals_r)
        shard_ids.append(ids_r.squeeze(1))
        shard_vals.append(vals_r.squeeze(1))
        offsets.append(off)

    # Sync 4-byte/row max thresholds across all 4 shards via CUDA 1-shot max kernel
    tau_global = torch.empty(batch, dtype=torch.float32, device="cuda")
    PrunedHead.sync_tp_thresholds(shard_vals, tau_global)
    best_ids, best_vals = PrunedHead.tp_merge_sharded_argmax(shard_ids, shard_vals, offsets)
    assert torch.equal(best_vals, tau_global)
    assert best_ids.tolist() == ref.tolist()
    assert int(best_ids[0].item()) == 1029


@pytest.mark.gpu
def test_pruned_head_with_cuda_sampling_ops_and_linear_f32() -> None:
    """PrunedHead full-spectrum sampling composes bit-exact with CudaSamplingOps and linear_f32."""
    ops = load_backend(("cuda", "torch"), device="cuda", dtype=DType.BF16, cuda_graph=True)
    assert isinstance(ops.sampling, CudaSamplingOps)
    assert ops.sampling.streams_without_sort
    assert callable(kernels.linear_f32)

    vocab, dim = 4099, 256
    head_bf16, _ = _head(vocab, dim, seed=1300)
    idx_bf16 = PrunedHead(head_bf16, use_rht=True, max_batch=4)

    for batch in (1, 4, 16):
        h = _batched_queries(head_bf16, batch, seed=1310 + batch)
        dense = torch.nn.functional.linear(h, head_bf16)
        u = torch.empty(batch, dtype=torch.float32, device="cuda")

        # 1. top_k <= 64 via CudaSamplingOps zero-sort histogram
        sb_k = SamplingBatch(
            seeds=torch.arange(1, batch + 1, dtype=torch.int64, device="cuda"),
            positions=torch.arange(7, 7 + batch, dtype=torch.int64, device="cuda"),
            sequences=torch.zeros(batch, dtype=torch.int32, device="cuda"),
            temperature=torch.full((batch,), 0.8, dtype=torch.float32, device="cuda"),
            top_k=torch.full((batch,), 32, dtype=torch.int32, device="cuda"),
            top_p=torch.full((batch,), 0.9, dtype=torch.float32, device="cuda"),
            min_p=torch.full((batch,), 0.05, dtype=torch.float32, device="cuda"),
            all_greedy=False,
        )
        ops.sampling.uniform(sb_k.seeds, sb_k.positions, sb_k.sequences, u, stream=DrawStream.PICK)
        ref_k = torch.empty(batch, dtype=torch.int64, device="cuda")
        ops.sampling.sample(dense, sb_k.temperature, sb_k.top_k, sb_k.top_p, sb_k.min_p, u, ref_k)
        out_k = torch.empty(batch, dtype=torch.int64, device="cuda")
        idx_bf16.sample_topk(h, sb_k, out_k, sampling_ops=ops.sampling, k=32)
        assert out_k.tolist() == ref_k.tolist()

        # 2. exact min_p via CudaSamplingOps zero-sort histogram
        sb_m = SamplingBatch(
            seeds=sb_k.seeds,
            positions=sb_k.positions,
            sequences=sb_k.sequences,
            temperature=torch.full((batch,), 0.8, dtype=torch.float32, device="cuda"),
            top_k=torch.zeros(batch, dtype=torch.int32, device="cuda"),
            top_p=torch.ones(batch, dtype=torch.float32, device="cuda"),
            min_p=torch.full((batch,), 0.05, dtype=torch.float32, device="cuda"),
            all_greedy=False,
        )
        ops.sampling.uniform(sb_m.seeds, sb_m.positions, sb_m.sequences, u, stream=DrawStream.PICK)
        ref_m = torch.empty(batch, dtype=torch.int64, device="cuda")
        ops.sampling.sample(dense, sb_m.temperature, sb_m.top_k, sb_m.top_p, sb_m.min_p, u, ref_m)
        out_m = torch.empty(batch, dtype=torch.int64, device="cuda")
        assert idx_bf16.sample_minp(h, sb_m, out_m, sampling_ops=ops.sampling, fallback=True)
        assert out_m.tolist() == ref_m.tolist()

        # 3. unconstrained top_p-only via dense_chunked_sample + CudaSamplingOps zero-sort histogram
        sb_p = SamplingBatch(
            seeds=sb_k.seeds,
            positions=sb_k.positions,
            sequences=sb_k.sequences,
            temperature=torch.full((batch,), 0.9, dtype=torch.float32, device="cuda"),
            top_k=torch.zeros(batch, dtype=torch.int32, device="cuda"),
            top_p=torch.full((batch,), 0.92, dtype=torch.float32, device="cuda"),
            min_p=torch.zeros(batch, dtype=torch.float32, device="cuda"),
            all_greedy=False,
        )
        ops.sampling.uniform(sb_p.seeds, sb_p.positions, sb_p.sequences, u, stream=DrawStream.PICK)
        ref_p = torch.empty(batch, dtype=torch.int64, device="cuda")
        ops.sampling.sample(dense, sb_p.temperature, sb_p.top_k, sb_p.top_p, sb_p.min_p, u, ref_p)
        out_p = torch.empty(batch, dtype=torch.int64, device="cuda")
        idx_bf16.dense_chunked_sample(h, sb_p, out_p, sampling_ops=ops.sampling)
        assert out_p.tolist() == ref_p.tolist()

    # 4. FP32 Vocab-Tiled & Stage 5 match ayaka_linear_f32 bit-for-bit
    head_f32 = head_bf16.float().contiguous()
    h_f32 = _batched_queries(head_f32, 8, seed=1350)
    idx_f32 = PrunedHead(head_f32, use_rht=True, max_batch=4)
    dense_f32 = torch.empty((8, vocab), dtype=torch.float32, device="cuda")
    assert kernels.linear_f32(h_f32, head_f32, None, dense_f32)
    vt_ids = torch.empty((8, 16), dtype=torch.int64, device="cuda")
    vt_vals = torch.empty((8, 16), dtype=torch.float32, device="cuda")
    idx_f32.vocab_tiled_topk(h_f32, 16, vt_ids, vt_vals, tile_vocab=512)
    for b in range(8):
        assert torch.equal(vt_vals[b], dense_f32[b, vt_ids[b]])
