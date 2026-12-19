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
from ayaka.ops.backends.cuda import attention  # noqa: E402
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
    assert fits_sdpa(plan.host_rows, plan.host_lengths, 8, 64, 16) == (size == 512)
    assert not fits_sdpa((size,), (131072,), 8, 64, 16)


@pytest.mark.parametrize(("batch", "expected"), [(7, None), (8, None), (9, 16)])
def test_sparse_decode_buckets(batch: int, expected: int | None) -> None:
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
