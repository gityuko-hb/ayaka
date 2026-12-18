"""Validate the memory estimate against actual reference tensor storage."""

import pytest

from ayaka.kvcache.sealkv import SEALKV_CODECS, SealKVSpec, sealkv_seal_reference
from ayaka.kvcache.sealkv_memory import plan_sealkv_memory
from ayaka.utils.dtypes import DType

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.unit


@pytest.mark.parametrize("codec", SEALKV_CODECS)
@pytest.mark.parametrize(("running", "chunk", "chunks"), [(1, 1, 1), (3, 16, 1), (4, 17, 2)])
def test_pool_sizes_match_reference_tensors(
    codec: str, running: int, chunk: int, chunks: int
) -> None:
    spec = SealKVSpec(2, 3, 64, DType.BF16, codec=codec, sink_blocks=1, window_blocks=3)
    signs = torch.ones(64, dtype=torch.float32)
    raw = torch.zeros((2, 2, running * 6 + chunks, 16, 3, 64), dtype=torch.bfloat16)
    startup = torch.empty((2, 2, 1 + chunks, 16, 3, 64), dtype=torch.bfloat16)
    fixed = raw.nbytes + startup.nbytes + signs.nbytes
    keys = sealkv_seal_reference(raw[0, 0, :1], signs, bits=spec.k_bits)
    values = sealkv_seal_reference(raw[0, 1, :1], signs, bits=spec.v_bits)
    per_block = 2 * (keys.nbytes + values.nbytes)
    budget = fixed + 4 * per_block - 1
    plan = plan_sealkv_memory(spec, budget_bytes=budget, max_running=running, chunk_tokens=chunk)
    assert plan.raw_blocks == raw.shape[2]
    assert plan.startup_blocks == startup.shape[2]
    assert plan.fixed_bytes == fixed
    assert plan.sealed_blocks == 3
    assert plan.allocated_bytes == fixed + 3 * per_block
    assert plan.allocated_bytes <= budget < plan.allocated_bytes + per_block


def test_one_byte_short_cannot_fund_a_sealed_block() -> None:
    spec = SealKVSpec(1, 1, 128, DType.FP16)
    minimum = (27 + 2) * spec.raw_bytes_per_block() + 512 + spec.sealed_bytes_per_block()
    with pytest.raises(ValueError, match=str(minimum)):
        plan_sealkv_memory(spec, budget_bytes=minimum - 1, max_running=1, chunk_tokens=16)
    plan = plan_sealkv_memory(spec, budget_bytes=minimum, max_running=1, chunk_tokens=16)
    assert plan.sealed_blocks == 1
    assert plan.allocated_bytes == minimum


@pytest.mark.parametrize("running", [1, 7, 65])
@pytest.mark.parametrize("chunk", [15, 16, 17, 1025])
def test_shared_chunk_rounding_and_exact_budget(running: int, chunk: int) -> None:
    spec = SealKVSpec(2, 3, 192, DType.BF16, sink_blocks=1, window_blocks=3)
    chunks = (chunk + 15) // 16
    fixed = (6 * running + 2 * chunks + 1) * spec.raw_bytes_per_block() + 192 * 4
    minimum = fixed + spec.sealed_bytes_per_block()
    with pytest.raises(ValueError, match=str(minimum)):
        plan_sealkv_memory(spec, budget_bytes=minimum - 1, max_running=running, chunk_tokens=chunk)
    plan = plan_sealkv_memory(spec, budget_bytes=minimum, max_running=running, chunk_tokens=chunk)
    assert plan.fixed_bytes == fixed
    assert plan.allocated_bytes == minimum
    assert plan.sealed_blocks == 1
