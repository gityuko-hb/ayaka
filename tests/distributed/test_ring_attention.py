"""Attention over a prompt that several ranks hold parts of, against the same model on one."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

torch: Any = pytest.importorskip("torch")

import torch.distributed as distributed  # noqa: E402
from torch.multiprocessing.spawn import spawn  # noqa: E402

from ayaka.core.errors import EngineError  # noqa: E402
from ayaka.distributed.groups import EmulatedFabric, TorchProcessGroup  # noqa: E402
from ayaka.distributed.ring_attention import RingAttention, RingLayout  # noqa: E402
from ayaka.layers.context import ForwardContext  # noqa: E402
from ayaka.ops.backends.cuda import kernels  # noqa: E402
from gpt2_support import load_hf_state  # noqa: E402  # needs the importorskip above
from llama_support import llama_config, llama_reference_hidden, llama_state  # noqa: E402

if TYPE_CHECKING:
    from ayaka.ops.collectives import CollectiveOps


@pytest.mark.unit
@pytest.mark.parametrize("ranks", [1, 2, 3, 8])
@pytest.mark.parametrize("tokens", [1, 16, 100, 1000, 4096])
def test_every_token_has_one_rank_and_the_work_is_even(ranks: int, tokens: int) -> None:
    layout = RingLayout(tokens, ranks)
    every = [layout.positions(rank) for rank in range(ranks)]
    assert sorted(position for rows in every for position in rows) == list(range(tokens))
    assert all(
        start % 16 == 0 or start == tokens for r in range(ranks) for start, _ in layout.spans(r)
    )
    if tokens % (32 * ranks) == 0:
        seen = [sum(position + 1 for position in rows) for rows in every]
        assert max(seen) == min(seen)


@pytest.mark.unit
def test_what_does_not_fit_is_refused() -> None:
    with pytest.raises(ValueError, match="out of range"):
        RingLayout(64, 2).spans(2)
    group = EmulatedFabric(1).group(0)
    with pytest.raises(ValueError, match="2 ranks"):
        RingAttention(group, RingLayout(64, 2))
    ring = RingAttention(group, RingLayout(20, 1), new_tokens=1)
    q, kv = torch.randn(20, 2, 8), torch.randn(20, 1, 8)
    with pytest.raises(EngineError, match="holds 20 tokens"):
        ring.attend(0, torch.arange(19), q[:19], kv[:19], kv[:19], scale=1.0)
    ring.attend(0, torch.arange(20), q, kv, kv, scale=1.0)
    ring.attend(0, torch.tensor([20]), q[:1], kv[:1], kv[:1], scale=1.0)
    with pytest.raises(EngineError, match="1 of them at most"):
        ring.attend(0, torch.tensor([21]), q[:1], kv[:1], kv[:1], scale=1.0)


def _reference(q: Any, k: Any, v: Any, scale: float, sinks: Any = None) -> Any:
    """Causal attention of all rows in FP64."""
    group = q.shape[1] // k.shape[1]
    keys, values = (t.double().repeat_interleave(group, dim=1) for t in (k, v))
    scores = torch.einsum("qhd,khd->hqk", q.double(), keys) * scale
    hidden = torch.ones(len(q), len(k), dtype=torch.bool, device=q.device).triu(1)
    scores = scores.masked_fill(hidden, -torch.inf)
    if sinks is not None:
        scores = torch.cat([scores, sinks.double()[:, None, None].expand(-1, len(q), 1)], dim=-1)
        values = torch.cat([values, torch.zeros_like(values[:1])])
    return torch.einsum("hqk,khd->qhd", scores.softmax(-1), values)


def _ring(
    ranks: int, tokens: int, new: int, q: Any, k: Any, v: Any, scale: float, sinks: Any
) -> tuple[Any, list[Any]]:
    """All rows of a prompt in order, and what every rank returns for the tokens after it."""
    layout = RingLayout(tokens, ranks)
    fabric = EmulatedFabric(ranks)

    def run(rank: int) -> tuple[Any, Any]:
        ring = RingAttention(fabric.group(rank), layout, new_tokens=new)
        at = torch.tensor(layout.positions(rank), dtype=torch.long, device=q.device)
        first = ring.attend(3, at, q[at], k[at], v[at], scale=scale, sinks=sinks)
        rest = []
        for t in range(tokens, tokens + new):
            one, where = slice(t, t + 1), torch.tensor([t], device=q.device)
            rest.append(ring.attend(3, where, q[one], k[one], v[one], scale=scale, sinks=sinks))
        return first, torch.cat(rest) if rest else q[:0]

    with ThreadPoolExecutor(ranks) as pool:
        parts = list(pool.map(run, range(ranks)))
    out = torch.zeros_like(q[:tokens])
    for rank, (first, _) in enumerate(parts):
        out[torch.tensor(layout.positions(rank), dtype=torch.long, device=q.device)] = first
    return out, [rest for _, rest in parts]


@pytest.mark.unit
@pytest.mark.parametrize("ranks", [1, 2, 4])
@pytest.mark.parametrize("tokens", [200, 130, 20])  # the last ranks get little or nothing of 20
def test_a_layer_gives_what_one_rank_gives(ranks: int, tokens: int) -> None:
    torch.manual_seed(tokens)
    new = 40
    q = torch.randn(tokens + new, 4, 16)
    k, v = (torch.randn(tokens + new, 2, 16) for _ in range(2))
    sinks = torch.randn(4) if tokens == 130 else None
    out, rest = _ring(ranks, tokens, new, q, k, v, 0.3, sinks)
    want = _reference(q, k, v, 0.3, sinks)
    torch.testing.assert_close(out.double(), want[:tokens], atol=1e-5, rtol=1e-5)
    for one in rest:
        torch.testing.assert_close(one.double(), want[tokens:], atol=1e-5, rtol=1e-5)


@pytest.mark.gpu
@pytest.mark.parametrize("ranks", [1, 2, 4])
@pytest.mark.parametrize(("heads", "kv_heads", "dim"), [(32, 8, 128), (28, 4, 128), (9, 1, 64)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_native_parts_of_a_softmax(
    ranks: int, heads: int, kv_heads: int, dim: int, dtype: Any
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    torch.manual_seed(ranks * heads)
    tokens, new = 1500, 18
    q = torch.randn(tokens + new, heads, dim, device="cuda").to(dtype)
    k, v = (torch.randn(tokens + new, kv_heads, dim, device="cuda").to(dtype) for _ in range(2))
    if not kernels.covers_ragged_parts(q, kv_heads, 16):
        pytest.skip("native library cannot add up a softmax over several launches")
    sinks = torch.randn(heads, device="cuda") if heads == 28 else None
    out, rest = _ring(ranks, tokens, new, q, k, v, dim**-0.5, sinks)
    want = _reference(q, k, v, dim**-0.5, sinks)
    torch.testing.assert_close(out.double(), want[:tokens], atol=1.2e-2, rtol=0)
    for one in rest:
        torch.testing.assert_close(one.double(), want[tokens:], atol=1.2e-2, rtol=0)
        assert torch.equal(one, rest[0])  # the ranks must go on with the same token


def _hidden(model: Any, ids: Any, prompt: int, group: CollectiveOps) -> tuple[list[int], Any, Any]:
    """Hidden states of this rank's part of the prompt, and of the tokens after it."""
    layout = RingLayout(prompt, group.world_size)
    ring = RingAttention(group, layout, new_tokens=len(ids) - prompt)

    def step(positions: list[int]) -> Any:
        meta = ring.metadata(positions, ids.device)
        return model(
            ids[positions], ForwardContext(attention=meta, kv_buffers={}, sharded_attention=ring)
        )

    mine = layout.positions(group.rank)
    first = step(mine)
    return mine, first, torch.cat([step([t]) for t in range(prompt, len(ids))])


@pytest.mark.parametrize(
    ("device", "ranks"),
    [
        pytest.param("cpu", 2, marks=pytest.mark.unit),
        pytest.param("cpu", 4, marks=pytest.mark.unit),
        pytest.param("cuda", 2, marks=pytest.mark.gpu),
        pytest.param("cuda", 4, marks=pytest.mark.gpu),
    ],
)
def test_a_model_gives_the_hidden_states_of_one_rank(device: str, ranks: int) -> None:
    """Each rank runs the model on its own rows, and all of them on the tokens after the prompt."""
    from ayaka.models.llama import LlamaForCausalLM
    from ayaka.ops.backend import load_backend
    from ayaka.utils.dtypes import DType

    prompt, total = 300, 320
    config = llama_config(
        max_position_embeddings=512, head_dim=64, num_attention_heads=4, num_kv_heads=2
    )
    state = llama_state(config)
    ids = torch.randint(0, 64, (total,), generator=torch.Generator().manual_seed(1))
    want = llama_reference_hidden(state, config, ids)
    native = device == "cuda"
    dtype = DType.BF16 if native else DType.FP32
    ops = load_backend(["cuda", "torch"] if native else ["torch"], device=device, dtype=dtype)
    with torch.device(device):
        model = LlamaForCausalLM(config, ops=ops, dtype=dtype)
    load_hf_state(model, state)
    on_device = ids.to(device)

    def run(count: int) -> list[tuple[list[int], Any, Any]]:
        fabric = EmulatedFabric(count)
        with ThreadPoolExecutor(count) as pool:
            return list(
                pool.map(lambda r: _hidden(model, on_device, prompt, fabric.group(r)), range(count))
            )

    def error(parts: list[tuple[list[int], Any, Any]]) -> float:
        """Of all rows of the prompt and one copy of those after it, relative to the reference."""
        rows = [row for mine, _, _ in parts for row in mine] + list(range(prompt, total))
        got = torch.cat([*(first for _, first, _ in parts), parts[0][2]]).double().cpu()
        return float((got - want[rows]).norm() / want[rows].norm())

    parts = run(ranks)
    for _, _, rest in parts:
        assert torch.equal(rest, parts[0][2])
    # 16-bit numbers alone make an error; sharing the prompt out must not add to it.
    assert error(parts) < (1.2 * error(run(1)) if native else 1e-5)


def _rank(rank: int, uri: str) -> None:
    distributed.init_process_group(
        "gloo", init_method=uri, rank=rank, world_size=2, timeout=timedelta(seconds=30)
    )
    try:
        group = TorchProcessGroup()
        mine = torch.full((3, 2), float(rank))
        arrived = group.exchange(mine, dst=1 - rank, src=1 - rank)
        torch.testing.assert_close(arrived(), torch.full((3, 2), float(1 - rank)))
        torch.manual_seed(5)
        tokens, new = 150, 20
        q = torch.randn(tokens + new, 4, 16)
        k, v = (torch.randn(tokens + new, 2, 16) for _ in range(2))
        want = _reference(q, k, v, 0.3)
        layout = RingLayout(tokens, 2)
        ring = RingAttention(group, layout, new_tokens=new)
        at = torch.tensor(layout.positions(rank))
        out = ring.attend(0, at, q[at], k[at], v[at], scale=0.3)
        torch.testing.assert_close(out.double(), want[at], atol=1e-5, rtol=1e-5)
        for t in range(tokens, tokens + new):
            one = slice(t, t + 1)
            out = ring.attend(0, torch.tensor([t]), q[one], k[one], v[one], scale=0.3)
            torch.testing.assert_close(out.double(), want[one], atol=1e-5, rtol=1e-5)
    finally:
        distributed.destroy_process_group()


@pytest.mark.integration
def test_two_processes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Spawned ranks need to import this test module under pytest's importlib mode.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    spawn(_rank, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2, join=True)
