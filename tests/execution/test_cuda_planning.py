"""CUDA planning and SDPA reference paths that can be exercised on a CPU."""

from types import SimpleNamespace
from typing import Any

import pytest

from ayaka.configs.scheduler import SchedulerConfig
from ayaka.core.types import ForwardMode
from ayaka.scheduler.scheduler import Scheduler

torch: Any = pytest.importorskip("torch")
from ayaka.execution.graph import GraphRunner  # noqa: E402
from ayaka.execution.inputs import InputBuilder  # noqa: E402
from ayaka.ops.backends.cuda import _prefill, attention  # noqa: E402
from ayaka.ops.backends.cuda._prefill import fits_sdpa, prefill_sdpa  # noqa: E402
from fake_runner import BLOCK_SIZE, make_kv, make_request  # noqa: E402

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("size", [511, 512])
def test_cuda_prefill_receives_host_mirrors(size: int) -> None:
    kv = make_kv(256, max_requests=2, max_blocks=160)
    scheduler = Scheduler(SchedulerConfig(max_tokens_per_step=520), kv, max_model_len=640)
    scheduler.add_request(make_request("x", size))
    scheduler.add_request(make_request("y", 4))
    step = scheduler.schedule()
    assert step is not None
    builder = InputBuilder(
        attention=attention, table=kv.table, block_size=BLOCK_SIZE, max_rows=520, device="cpu"
    )
    plan = builder.build(step, None).attention.plan
    assert isinstance(plan, attention.CudaAttentionPlan)
    assert plan.host_rows is not None
    assert plan.host_lengths is not None
    assert plan.host_rows == (size, 4)
    assert plan.host_lengths == (size, 4)
    assert fits_sdpa(plan.host_rows, plan.host_lengths, 8, 8, 64, 16) == (size == 512)
    assert not fits_sdpa((size,), (131072,), 8, 8, 64, 16)


def test_the_scratch_estimate_follows_the_fused_kernels() -> None:
    # 32 query heads of 128 over 8 key heads, Qwen3-4B. Measured on an L4, SDPA takes 4 MiB at
    # 1,024 fresh rows of 32 x 64 and 44 MiB for 2,048 rows over 8,192 tokens with a mask.
    def fits(rows: int, length: int) -> bool:
        return fits_sdpa((rows,), (length,), 32, 8, 128, 16)

    assert fits(1024, 1024)
    assert fits(4096, 4096)
    assert fits(2048, 8192)
    assert fits(2048, 40960)  # cut into chunks of at least 512 rows
    assert not fits(2048, 65536)  # keys and values alone fill the limit


def test_a_chunk_cut_to_the_limit_attends_like_a_whole_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(3)
    rows, length = (40, 24), (72, 24)
    keys, values = torch.randn(2, 7, 16, 2, 8).unbind()
    table = torch.tensor([[1, 2, 3, 4, 5], [6, 0, 0, 0, 0]])
    table[1, 1] = 5
    q = torch.randn(sum(rows), 4, 8)
    whole, cut = torch.empty_like(q), torch.empty_like(q)
    prefill_sdpa(q, keys, values, table, rows, length, whole, scale=0.3)

    context = 4 * 2 * 8 * 80
    monkeypatch.setattr(_prefill, "_MAX_SCRATCH", context + 9 * (4 * 4 * 8 + 3 * 72))
    prefill_sdpa(q, keys, values, table, rows, length, cut, scale=0.3)

    torch.testing.assert_close(cut, whole, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize(
    ("batch", "segments", "expected"),
    [(7, False, None), (8, False, None), (9, False, 16), (1, True, 16), (8, True, 16)],
)
def test_sparse_decode_buckets(
    monkeypatch: pytest.MonkeyPatch, batch: int, segments: bool, expected: int | None
) -> None:
    """Without the kernel that rounds alike in every batch a step needs a bucket of its own kind."""
    monkeypatch.setattr(attention, "has_decode_segments", lambda: segments)
    graph: Any = SimpleNamespace(
        _graphs={16: True},
        _buckets=(16,),
        _model=SimpleNamespace(ops=SimpleNamespace(attention=attention)),
    )
    step: Any = SimpleNamespace(num_requests=batch, num_rows=batch, mode=ForwardMode.DECODE)
    assert GraphRunner.bucket_for(graph, step) == expected


def test_cached_prefix_mask_is_bottom_right_aligned() -> None:
    q = torch.zeros(3, 2, 4)
    v = torch.arange(8, dtype=torch.float32).reshape(2, 4, 1, 1).expand(2, 4, 1, 4)
    out = torch.empty_like(q)
    prefill_sdpa(q, v, v, torch.tensor([[1], [0]]), (2, 1), (4, 1), out, scale=1.0)
    torch.testing.assert_close(out, torch.tensor([5.0, 5.5, 0.0]).view(3, 1, 1).expand_as(q))
