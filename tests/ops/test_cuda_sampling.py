"""External-uniform parity and speculative-window invariants on the native backend."""

from __future__ import annotations

from typing import Any

import pytest

from ayaka.core.params import SamplingParams
from ayaka.ops.backend import available_backends, load_backend
from ayaka.ops.sampling import DrawStream, SamplingOps
from ayaka.sampling.rng import draw_uniform
from ayaka.utils.dtypes import DType

torch: Any = pytest.importorskip("torch")


@pytest.mark.unit
def test_cuda_declares_graph_safe_external_sampling() -> None:
    caps = next(c for c in available_backends() if c.name == "cuda")
    assert "sampling" in caps.families & caps.graph_safe
    assert caps.external_uniform


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [DType.FP16, DType.BF16])
def test_fp32_projections_leave_lower_precision_dispatch_alone(dtype: DType) -> None:
    backend = load_backend(("cuda", "torch"), device="cuda", dtype=dtype, cuda_graph=True)
    assert backend.providers["linear"] == "torch"
    assert backend.providers["sampling"] == "cuda"


@pytest.mark.unit
def test_legacy_library_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    from ayaka.ops.backends.cuda import kernels
    from ayaka.ops.backends.torch import sampling

    monkeypatch.setattr(kernels, "_load_library", object)
    assert kernels.load_sampling() is sampling


@pytest.fixture
def ops() -> SamplingOps:
    from ayaka.ops.backends.cuda.sampling import CudaSamplingOps

    backend = load_backend(("cuda", "torch"), device="cuda", dtype=DType.FP32, cuda_graph=True)
    assert backend.providers["sampling"] == "cuda"
    assert isinstance(backend.sampling, CudaSamplingOps), "rebuild csrc with fused sampling"
    return backend.sampling


@pytest.mark.gpu
@pytest.mark.parametrize("stream", list(DrawStream))
@pytest.mark.parametrize("wide", [False, True])
def test_uniform_matches_host(ops: SamplingOps, stream: DrawStream, wide: bool) -> None:
    seeds = [0, 17, 2**63 - 1, 256]
    positions = [2**32, 2**63 - 1, 0, 52]
    sequences = [1, 0, 2**32 - 1 if wide else 2**31 - 1, 7]
    out = torch.empty(8, device="cuda")[::2]
    ops.uniform(
        torch.tensor(seeds, device="cuda"),
        torch.tensor(positions, device="cuda"),
        torch.tensor(sequences, dtype=torch.int64 if wide else torch.int32, device="cuda"),
        out,
        stream=stream,
    )
    assert out.tolist() == [
        draw_uniform(s, p, stream=stream, sequence=q)
        for s, p, q in zip(seeds, positions, sequences, strict=True)
    ]


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("vocab", [9, 1024, 1025, 4097, 131072, 262144])
def test_canonical_draw(ops: SamplingOps, dtype: Any, vocab: int) -> None:
    from ayaka.ops.backends.torch import sampling as reference

    # Non-contiguous input, tied extrema, masked ids and top-k crossing a tile.
    x = torch.zeros((7, vocab + 1), device="cuda", dtype=dtype)[:, 1:]
    x[0, 2:] = -torch.inf
    x[1, 0] = -0.0
    x[2, -1] = 7
    x[3, :2] = -torch.inf
    x[4:, 4:] = -torch.inf
    x[4:, :4] = torch.tensor([0.1, 0.2, 0.4, 0.3], device="cuda").log()
    t = torch.tensor([1, 1, 0, 1, 1, 1, 0.5], device="cuda")
    k = torch.tensor([0, 3, 0, 1025, 3, 0, 0], dtype=torch.int32, device="cuda")
    p = torch.tensor([1, 1, 1, 1, 0.7, 1, 0.95], device="cuda")
    m = torch.tensor([0, 0, 0, 0, 0, 0.6, 0.4], device="cuda")
    u = torch.tensor([0.5, 1 - 2**-24, 0.5, 1 - 2**-24, 0.99, 0.99, 0.4], device="cuda")
    expected = torch.empty(7, dtype=torch.int64, device="cuda")
    got = torch.empty(14, dtype=torch.int64, device="cuda")[::2]
    logs = torch.empty((vocab, 7), device="cuda").T
    ref = torch.empty_like(logs)
    reference.sample(x, t, k, p, m, u, expected, kept_logprobs=ref)
    ops.sample(x, t, k, p, m, u, got, kept_logprobs=logs)
    assert got.tolist()[:6] == [1, 2, vocab - 1, min(vocab - 1, 1026), 3, 3]
    assert torch.equal(got, expected)
    # A disabled filter must keep the full row, even when its CDF rounds to one early.
    torch.testing.assert_close(logs[2], torch.log_softmax(x[2].float(), dim=0))
    torch.testing.assert_close(logs, ref, atol=2e-5, rtol=2e-5)


@pytest.mark.gpu
def test_uniform_just_below_a_prefix(ops: SamplingOps) -> None:
    # The seventh prefix is exactly 7/10. Its rounded fp32 value is a
    # possible Philox draw and lies strictly below the true crossing.
    x = torch.zeros((2, 10), device="cuda")
    u = torch.tensor([11744051, 11744052], device="cuda", dtype=torch.float32) * 2**-24
    ones = torch.ones_like(u)
    out = torch.empty(2, dtype=torch.int64, device="cuda")
    ops.sample(x, ones, torch.zeros_like(u, dtype=torch.int32), ones, ones * 0, u, out)
    assert out.tolist() == [6, 7]


@pytest.mark.gpu
def test_filter_and_draw_at_tile_boundaries(ops: SamplingOps) -> None:
    # Top-p reaches its threshold on rank 1023. For min-p, rank 1024
    # is the first rejected token. Both leave exactly one tile.
    x = torch.zeros((3, 2048), device="cuda")
    x[1, 1024:] = -1
    ones = torch.ones(3, device="cuda")
    out = torch.empty(3, dtype=torch.int64, device="cuda")
    logs = torch.empty_like(x)
    ops.sample(
        x,
        ones,
        torch.zeros(3, dtype=torch.int32, device="cuda"),
        torch.tensor([0.5, 1.0, 1.0], device="cuda"),
        torch.tensor([0.0, 0.5, 0.0], device="cuda"),
        torch.tensor([1 - 2**-24, 1 - 2**-24, 0.5], device="cuda"),
        out,
        kept_logprobs=logs,
    )
    assert out.tolist() == [1023, 1023, 1024]
    assert logs.isfinite().sum(-1).tolist() == [1024, 1024, 2048]


@pytest.mark.gpu
def test_wider_than_scan_capacity_uses_torch(ops: SamplingOps) -> None:
    x = torch.zeros((1, 262145), device="cuda")
    x[0, -1] = 1
    one = torch.ones(1, device="cuda")
    out = torch.empty(1, dtype=torch.int64, device="cuda")
    ops.sample(x, one, one.int(), one, one * 0, one * 0.5, out)
    assert out.item() == x.shape[1] - 1


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_extreme_temperature_scaling(ops: SamplingOps, dtype: Any) -> None:
    logits = torch.tensor([[2e38, 3e38, -1e38], [-2e38, -1e38, -3e38]], dtype=dtype, device="cuda")
    ones = torch.ones(2, device="cuda")
    out = torch.empty(2, dtype=torch.int64, device="cuda")
    logs = torch.empty_like(logits, dtype=torch.float32)
    ops.sample(
        logits,
        ones * 0.01,
        ones.int() * 0,
        ones,
        ones * 0,
        ones * 0.6,
        out,
        kept_logprobs=logs,
    )
    assert out.tolist() == [1, 1]
    assert logs.exp().tolist() == [[0, 1, 0], [0, 1, 0]]


@pytest.mark.gpu
def test_coupled_window_and_graph_replay(ops: SamplingOps) -> None:
    from ayaka.ops.backends.torch import sampling as reference
    from ayaka.sampling.batch import SamplingBatch, SamplingRow
    from ayaka.sampling.logits import LogitControls
    from ayaka.sampling.sampler import Sampler

    sampler = Sampler(ops)
    params = SamplingParams(temperature=0.8)
    rows = [
        SamplingRow(params=params, seed=121, position=2**32 + i, sequence=i % 2) for i in range(4)
    ]
    batch = SamplingBatch.build(rows, device="cuda")
    x = torch.randn(4, 4096, generator=torch.Generator().manual_seed(71)).cuda()
    # A draft and target share the same draw despite occupying different physical rows.
    x[3].copy_(x[0])
    out = torch.empty(4, dtype=torch.int64, device="cuda")
    mask = torch.full((4, 128), -1, dtype=torch.int32, device="cuda")
    controls = LogitControls(bitmask=mask, bias=None, penalties=None, logprobs=(None,) * 4)
    original = x.clone()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        sampler.sample(x, batch, out, controls)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            sampler.sample(x, batch, out, controls)
        for step, (k, p, m) in enumerate(((0, 1, 0), (50, 0.9, 0), (0, 0.95, 0.07), (0, 0.5, 0))):
            batch.positions.add_(1)
            batch.positions[3] = batch.positions[0]
            batch.sequences[3] = batch.sequences[0]
            batch.seeds.add_(step)
            batch.top_k.fill_(k)
            batch.top_p.fill_(p)
            batch.min_p.fill_(m)
            batch.temperature[1] = 0
            mask[:, step] = 0
            g.replay()
            assert out[0].item() == out[3].item()
            expected = torch.empty_like(out)
            Sampler(reference).sample(x, batch, expected, controls)
            assert torch.equal(out, expected)
            for r in range(4):
                uniform = draw_uniform(
                    int(batch.seeds[r]), int(batch.positions[r]), sequence=int(batch.sequences[r])
                )
                one = torch.empty_like(out[:1])
                logits = x[r : r + 1].clone()
                ops.apply_token_bitmask(logits, mask[r : r + 1])
                ops.sample(
                    logits,
                    batch.temperature[r : r + 1],
                    batch.top_k[r : r + 1],
                    batch.top_p[r : r + 1],
                    batch.min_p[r : r + 1],
                    torch.tensor([uniform], device="cuda"),
                    one,
                )
                assert torch.equal(out[r : r + 1], one)
        assert torch.equal(original, x)


@pytest.mark.gpu
@pytest.mark.parametrize(("columns", "with_bias"), [(769, True), (2051, False)])
def test_fp32_projection_replays_single_row_bits(columns: int, with_bias: bool) -> None:
    from ayaka.ops.backends.cuda import kernels
    from ayaka.ops.backends.cuda.linear import CudaLinearOps

    # Exercise both single-row kernels, incomplete warps along K, and the
    # final partial tile. A contiguous offset view still needs realignment.
    torch.manual_seed(105)
    k = 260
    weight = torch.randn(columns, k, device="cuda") * 0.05
    bias = torch.randn(columns * 2, device="cuda")[::2] if with_bias else None
    x = torch.randn(33 * k + 1, device="cuda")[1:].view(33, k)
    out = torch.empty((33, columns * 2), device="cuda")[:, ::2]
    one = torch.empty_like(out, memory_format=torch.contiguous_format)

    def project() -> None:
        CudaLinearOps.linear(x, weight, bias, out)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        project()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            project()
        for _ in range(2):
            x.normal_()
            graph.replay()
            for i in range(len(x)):
                assert kernels.linear_f32(x[i : i + 1], weight, bias, one[i : i + 1])
            torch.testing.assert_close(
                out, torch.nn.functional.linear(x, weight, bias), rtol=1e-4, atol=1e-5
            )
            assert torch.equal(out.view(torch.int32), one.view(torch.int32))
            for m in (2, 3, 4, 5, 8, 9, 16, 17, 32):
                actual = torch.empty_like(one[:m])
                assert kernels.linear_f32(x[:m], weight, bias, actual)
                assert torch.equal(actual.view(torch.int32), one[:m].view(torch.int32))


@pytest.mark.gpu
def test_fp32_projection_spans_multiple_grid_planes() -> None:
    from ayaka.ops.backends.cuda import kernels

    # Four output columns per block, 65535 blocks per grid Y dimension.
    columns = 4 * 65535 + 1
    weight = torch.randn(columns, 4, device="cuda")
    x = torch.randn(17, 4, device="cuda")
    out = torch.empty(17, columns, device="cuda")
    one = torch.empty_like(out[:1])
    assert kernels.linear_f32(x, weight, None, out)
    for i in (0, 15, 16):
        assert kernels.linear_f32(x[i : i + 1], weight, None, one)
        assert torch.equal(out[i].view(torch.int32), one[0].view(torch.int32))


@pytest.mark.gpu
def test_fp32_projection_preserves_subnormal_weights() -> None:
    from ayaka.ops.backends.cuda import kernels

    # Flushing subnormal operands to zero would even change this normal result.
    weight = torch.full((1, 4), 2.0**-128, dtype=torch.float32, device="cuda")
    x = torch.ones((17, 4), dtype=torch.float32, device="cuda")
    out = torch.empty((17, 1), dtype=torch.float32, device="cuda")
    for m in (1, 4, 8, 17):
        assert kernels.linear_f32(x[:m], weight, None, out[:m])
        assert torch.equal(out[:m], torch.full_like(out[:m], 2.0**-126))


@pytest.mark.gpu
@pytest.mark.parametrize("legacy", [True, False])
def test_fp32_projection_fallback_keeps_row_order(
    legacy: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ayaka.ops.backends.cuda import kernels
    from ayaka.ops.backends.cuda.linear import CudaLinearOps

    if legacy:
        monkeypatch.setattr(kernels, "_load_library", object)
    k = 128 if legacy else 129
    weight = torch.randn(65, k, device="cuda")
    x = torch.randn(13, k, device="cuda")
    out = torch.empty(13, 65, device="cuda")
    assert not kernels.linear_f32(x, weight, None, out)
    CudaLinearOps.linear(x, weight, None, out)
    single = torch.empty_like(out)
    for i in range(len(x)):
        CudaLinearOps.linear(x[i : i + 1], weight, None, single[i : i + 1])
    assert torch.equal(out.view(torch.int32), single.view(torch.int32))


@pytest.mark.gpu
def test_fp32_logits_are_identical_across_prefill_decode_and_verify() -> None:
    from ayaka.core.types import ForwardMode
    from ayaka.layers.context import ForwardContext
    from tiny_model import build_tiny_stack, tiny_gpt2_config

    # A nearly tied pair can swap ranks on a one-ulp change. Check every logit,
    # not only the token selected by one particular uniform.
    stack = build_tiny_stack(
        device="cuda",
        backends=("cuda", "torch"),
        config=tiny_gpt2_config(hidden_size=256, head_dim=64, intermediate_size=1024),
        block_size=16,
    )
    model = stack.model
    assert model.ops.providers["linear"] == "cuda"
    buffers = {i: stack.pool.buffers(i) for i in range(stack.config.num_layers)}
    tokens = torch.arange(109, device="cuda", dtype=torch.int64) + 32
    table = torch.arange(1, 8, device="cuda", dtype=torch.int32)[None, :]

    def step(mode: ForwardMode, start: int, end: int) -> Any:
        meta = model.ops.attention.plan(
            mode,
            torch.tensor([end - start], device="cuda", dtype=torch.int32),
            torch.tensor([end], device="cuda", dtype=torch.int32),
            table,
            16,
        )
        context = ForwardContext(attention=meta, kv_buffers=buffers)
        return model.compute_logits(model(tokens[start:end], context))

    with torch.inference_mode():
        prompt = step(ForwardMode.PREFILL, 0, 92)
        plain = torch.cat([step(ForwardMode.DECODE, i, i + 1) for i in range(92, 109)])
        split = torch.cat([step(ForwardMode.PREFILL, 0, 27), step(ForwardMode.PREFILL, 27, 92)])
        verify = step(ForwardMode.VERIFY, 92, 109)
        assert torch.equal(prompt.view(torch.int32), split.view(torch.int32))
        assert torch.equal(plain.view(torch.int32), verify.view(torch.int32))


@pytest.mark.gpu
@pytest.mark.parametrize("filtered", [False, True])
def test_speculative_runner_keeps_plain_tokens(filtered: bool) -> None:
    from adversarial_proposers import RandomProposer
    from ayaka.configs.speculative import SpeculativeConfig
    from ayaka.core.request import TokenizedRequest
    from ayaka.core.types import ForwardMode, RequestId
    from ayaka.execution.runner import ModelRunner
    from ayaka.speculative.policy import FixedController
    from tiny_model import build_tiny_stack, tiny_gpt2_config

    def generate(width: int) -> tuple[list[int], bool]:
        stack = build_tiny_stack(
            device="cuda",
            backends=("cuda", "torch"),
            block_size=16,
            config=tiny_gpt2_config(hidden_size=256, head_dim=64, intermediate_size=1024),
        )
        runner = ModelRunner(
            stack.model,
            [stack.pool],
            stack.kv.table,
            max_rows=ModelRunner.required_rows(token_budget=16, max_running=4, lookahead=width),
            device="cuda",
            speculative=SpeculativeConfig(
                enabled=width > 0, max_draft_tokens=max(1, width), controller="fixed", fixed_k=width
            ),
            proposer=RandomProposer(stack.config.vocab_size, seed=5) if width else None,
            controller=FixedController(width),
        )
        request = TokenizedRequest(
            request_id=RequestId("coupled"),
            prompt_token_ids=(45, 36, 37, 45, 36, 37),
            sampling=SamplingParams(
                max_tokens=16,
                seed=123,
                temperature=0.8,
                top_k=50 if filtered else 0,
                top_p=0.9 if filtered else 1.0,
                min_p=0.01 if filtered else 0.0,
            ),
        )
        stack.scheduler.add_request(request)
        runner.admit_speculative(
            request.request_id,
            request.prompt_token_ids,
            sampling=request.sampling,
            has_constraint=False,
            prediction=(),
        )
        emitted: list[int] = []
        verified = False
        for _ in range(40):
            step = stack.scheduler.schedule(runner.plan_lookahead())
            if step is None:
                break
            verified |= step.mode is ForwardMode.VERIFY and max(step.rows_per_request) > 1
            stack.scheduler.update(runner.execute(step))
            for event in stack.scheduler.take_events():
                emitted.extend(event.token_ids)
                if event.finished:
                    runner.release_speculative(event.request_id)
                elif event.token_ids:
                    runner.commit_speculative(event.request_id, event.token_ids)
            stack.kv.check_integrity()
        assert len(emitted) == 16
        return emitted, verified

    plain, _ = generate(0)
    window, verified = generate(3)
    assert verified
    assert window == plain


@pytest.mark.gpu
def test_hist_sampler_never_calls_torch_sort_and_handles_wide_vocab(
    ops: SamplingOps, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbid_sort(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("zero-sort histogram sampler must not call torch.sort")

    monkeypatch.setattr(torch, "sort", forbid_sort)
    vocab = 262145
    for rows in (1, 64):
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            x = torch.randn((rows, vocab), device="cuda", dtype=dtype)
            x[:, 0] = 20.0
            t = torch.full((rows,), 0.8, device="cuda")
            k = torch.full((rows,), 50, dtype=torch.int32, device="cuda")
            p = torch.full((rows,), 0.9, device="cuda")
            m = torch.full((rows,), 0.05, device="cuda")
            u = torch.full((rows,), 0.5, device="cuda")
            out = torch.empty(rows, dtype=torch.int64, device="cuda")
            ops.sample(x, t, k, p, m, u, out)
            assert torch.all((out >= 0) & (out < vocab))


@pytest.mark.gpu
def test_hist_sampler_matches_sorted_across_filters_and_adversarial_bins(
    ops: SamplingOps,
) -> None:
    from ayaka.ops.backends.cuda.sampling import CudaSamplingOps
    from ayaka.ops.backends.torch import sampling as reference

    assert isinstance(ops, CudaSamplingOps)
    vocab = 65536
    rows = 16
    gen = torch.Generator(device="cuda").manual_seed(2027)
    x = torch.randn((rows, vocab), generator=gen, device="cuda") * 3.0
    # Adversarial cases: all distinct floats packed in bin 0, all-zero giant bin,
    # extreme exp(-79.5) tail, partial giant bin + min_p boundary, and masked prefix.
    x[0] = torch.linspace(0.0, 0.0005, vocab, device="cuda")
    x[1] = 0.0
    x[2, 1:] = -79.5
    x[2, 0] = 0.0
    x[3, :4096] = torch.linspace(0.0, -0.02, 4096, device="cuda")
    x[4, :3000] = 0.0
    x[4, 3000:] = -1.0
    x[5, :128] = -torch.inf

    configs = (
        (1.0, 0, 1.0, 0.0),
        (1.0, 0, 0.9, 0.0),
        (0.8, 0, 0.95, 0.05),
        (0.9, 50, 0.9, 0.0),
        (1.0, 2000, 1.0, 0.01),
        (1.5, 0, 0.95, 0.0),
        (0.8, 0, 1.0, 0.05),
    )
    for step, (temp, tk, tp, mp) in enumerate(configs):
        t = torch.full((rows,), temp, device="cuda")
        k = torch.full((rows,), tk, dtype=torch.int32, device="cuda")
        p = torch.full((rows,), tp, device="cuda")
        m = torch.full((rows,), mp, device="cuda")
        u = torch.empty(rows, device="cuda")
        ops.uniform(
            torch.arange(rows, device="cuda") + 100 + step,
            torch.full((rows,), 17 + step, dtype=torch.int64, device="cuda"),
            torch.zeros(rows, dtype=torch.int32, device="cuda"),
            u,
            stream=DrawStream.PICK,
        )
        out_hist = torch.empty(rows, dtype=torch.int64, device="cuda")
        logs_hist = torch.empty((rows, vocab), device="cuda")
        ops.sample(x, t, k, p, m, u, out_hist, kept_logprobs=logs_hist)

        out_sorted = torch.empty(rows, dtype=torch.int64, device="cuda")
        logs_sorted = torch.empty((rows, vocab), device="cuda")
        vals, ids = reference.ordered_logits(
            x, t, k, p, m, u, out_sorted, kept_logprobs=logs_sorted
        )
        work = torch.empty((rows, (vocab + 1023) // 1024 + 2), dtype=torch.float64, device="cuda")
        rc = ops._lib.ayaka_fused_sample(
            vals.contiguous().data_ptr(),
            ids.contiguous().data_ptr(),
            t.data_ptr(),
            k.data_ptr(),
            p.data_ptr(),
            m.data_ptr(),
            u.data_ptr(),
            out_sorted.data_ptr(),
            logs_sorted.data_ptr(),
            work.data_ptr(),
            rows,
            vocab,
            torch.cuda.current_stream().cuda_stream,
        )
        assert rc == 0
        assert torch.equal(out_hist, out_sorted)
        torch.testing.assert_close(logs_hist, logs_sorted, atol=2e-5, rtol=2e-5)


@pytest.mark.gpu
def test_hist_sampler_batch_invariance_and_graph_counter_reset(ops: SamplingOps) -> None:
    vocab = 32768
    gen = torch.Generator(device="cuda").manual_seed(909)
    base_x = (torch.randn((8, vocab), generator=gen, device="cuda") * 2.5).bfloat16()
    base_x[0, :64] += 8.0
    base_x[1] = 0.0
    t = torch.tensor([1.0, 0.8, 0.7, 1.2, 0.0, 0.9, 1.0, 0.6], device="cuda")
    k = torch.tensor([0, 50, 0, 2000, 0, 10, 0, 0], dtype=torch.int32, device="cuda")
    p = torch.tensor([1.0, 0.9, 0.95, 1.0, 1.0, 0.8, 0.9, 1.0], device="cuda")
    m = torch.tensor([0.0, 0.0, 0.05, 0.01, 0.0, 0.0, 0.0, 0.05], device="cuda")
    u = torch.empty(8, device="cuda")
    ops.uniform(
        torch.arange(8, device="cuda") + 55,
        torch.full((8,), 99, dtype=torch.int64, device="cuda"),
        torch.zeros(8, dtype=torch.int32, device="cuda"),
        u,
        stream=DrawStream.PICK,
    )

    # Single-row draws (Split-V path, splits > 1) must match batched Single-CTA draws (B = 128).
    single_out = torch.empty(8, dtype=torch.int64, device="cuda")
    for r in range(8):
        ops.sample(
            base_x[r : r + 1],
            t[r : r + 1],
            k[r : r + 1],
            p[r : r + 1],
            m[r : r + 1],
            u[r : r + 1],
            single_out[r : r + 1],
        )

    # Replay both Split-V (B=8) and Single-CTA (B=128) inside CUDA Graphs multiple times
    # to verify self-resetting atomic counters never leak state across replays.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for mult in (1, 16):
            bx = base_x.repeat(mult, 1).contiguous()
            bt, bk, bp, bm, bu = (
                t.repeat(mult),
                k.repeat(mult),
                p.repeat(mult),
                m.repeat(mult),
                u.repeat(mult),
            )
            bout = torch.empty(8 * mult, dtype=torch.int64, device="cuda")
            ops.sample(bx, bt, bk, bp, bm, bu, bout)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                ops.sample(bx, bt, bk, bp, bm, bu, bout)
            for _ in range(4):
                bout.fill_(-1)
                g.replay()
                assert torch.equal(bout[:8], single_out)
                assert torch.equal(bout[-8:], single_out)


@pytest.mark.gpu
@pytest.mark.parametrize("with_mirrors", [True, False])
def test_fp32_mixed_tail_matches_decode_and_verify_bitwise(
    ops: SamplingOps, with_mirrors: bool
) -> None:
    """Single-row requests at the end of an FP32 MIXED batch must match DECODE and VERIFY."""
    from ayaka.core.types import ForwardMode, KVLayoutKind
    from ayaka.ops.backends.cuda import attention as cuda_attn
    from ayaka.ops.kvcache import RAW_CODEC, KVBuffers

    torch.manual_seed(5)
    block_size, heads, kv_heads, dim = 16, 8, 2, 128
    lengths_all = [90, 70, 300]
    rows_all = [40, 1, 1]
    blocks_per_req = [(length + block_size - 1) // block_size for length in lengths_all]
    max_blocks = max(blocks_per_req)
    total_blocks = sum(blocks_per_req) + 1
    keys = torch.randn(total_blocks, block_size, kv_heads, dim, device="cuda", dtype=torch.float32)
    values = torch.randn(
        total_blocks, block_size, kv_heads, dim, device="cuda", dtype=torch.float32
    )
    table = torch.zeros(len(lengths_all), max_blocks, device="cuda", dtype=torch.int32)
    cursor = 1
    for i, count in enumerate(blocks_per_req):
        table[i, :count] = torch.arange(cursor, cursor + count, device="cuda", dtype=torch.int32)
        cursor += count
    q = torch.randn(sum(rows_all), heads, dim, device="cuda", dtype=torch.float32)
    buffers = KVBuffers(k=keys, v=values, layout=KVLayoutKind.NHD, codec=RAW_CODEC)
    scale = dim**-0.5

    def attend(mode: ForwardMode, rows: list[int], lengths: list[int], bt: Any, query: Any) -> Any:
        host_r = torch.tensor(rows, dtype=torch.int32)
        host_l = torch.tensor(lengths, dtype=torch.int32)
        if with_mirrors:
            meta = cuda_attn.plan_with_mirrors(
                mode,
                host_r.cuda(),
                host_l.cuda(),
                bt,
                block_size,
                host_inputs=(host_r, host_l, bt.cpu()),
            )
        else:
            meta = cuda_attn.plan(mode, host_r.cuda(), host_l.cuda(), bt, block_size)
        out = torch.full_like(query, float("nan"))
        cuda_attn.attend(query, buffers, meta, out, scale=scale, window=None, sinks=None)
        return out

    mixed_tail = attend(ForwardMode.MIXED, rows_all, lengths_all, table, q)[-2:]
    decode = attend(ForwardMode.DECODE, [1, 1], [70, 300], table[-2:], q[-2:])
    verify = attend(ForwardMode.VERIFY, [1, 1], [70, 300], table[-2:], q[-2:])
    assert torch.equal(mixed_tail.view(torch.int32), decode.view(torch.int32))
    assert torch.equal(verify.view(torch.int32), decode.view(torch.int32))

    # Project identical attention outputs to logits and confirm identical canonical draws.
    proj = torch.randn(256, heads * dim, device="cuda", dtype=torch.float32)
    u = torch.tensor([0.37, 0.73], device="cuda", dtype=torch.float32)
    t = torch.tensor([0.9, 0.9], device="cuda", dtype=torch.float32)
    k = torch.tensor([32, 32], device="cuda", dtype=torch.int32)
    p = torch.tensor([0.95, 0.95], device="cuda", dtype=torch.float32)
    m = torch.tensor([0.0, 0.0], device="cuda", dtype=torch.float32)
    draws: list[Any] = []
    for vec in (mixed_tail, decode, verify):
        logits = vec.reshape(2, -1) @ proj.t()
        out_ids = torch.empty(2, device="cuda", dtype=torch.int64)
        ops.sample(logits, t, k, p, m, u, out_ids)
        draws.append(out_ids)
    assert torch.equal(draws[0], draws[1])
    assert torch.equal(draws[1], draws[2])
