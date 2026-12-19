"""Exercise two local CPU ranks without a network rendezvous server."""

from datetime import timedelta
from pathlib import Path

import pytest

pytest.importorskip("torch")

import torch
import torch.distributed as distributed
from torch.multiprocessing.spawn import spawn

from ayaka.distributed.groups import TorchProcessGroup


@pytest.mark.unit
def test_no_implicit_process_group() -> None:
    with pytest.raises(RuntimeError, match="initialize"):
        TorchProcessGroup()


def _rank(rank: int, uri: str) -> None:
    distributed.init_process_group(
        "gloo", init_method=uri, rank=rank, world_size=2, timeout=timedelta(seconds=30)
    )
    try:
        group = TorchProcessGroup()
        assert group.rank == rank
        assert group.world_size == 2
        base = torch.arange(6).reshape(2, 3).t()
        values = base + rank
        before = values.clone()
        torch.testing.assert_close(group.all_reduce_sum(values), base * 2 + 1)
        torch.testing.assert_close(group.all_gather(values), torch.cat([base, base + 1], dim=1))
        torch.testing.assert_close(
            group.all_gather(values, dim=0), torch.cat([base, base + 1], dim=0)
        )
        torch.testing.assert_close(values, before)
        assert not values.is_contiguous()
        subgroup = distributed.new_group(ranks=[1])
        if rank == 1:
            assert isinstance(subgroup, distributed.ProcessGroup)
            single = TorchProcessGroup(subgroup)
            assert single.rank == 0
            assert single.world_size == 1
            reduced = single.all_reduce_sum(values)
            assert reduced.is_contiguous()
            assert reduced.data_ptr() != values.data_ptr()
            torch.testing.assert_close(reduced, values)
            empty = values[:0]
            torch.testing.assert_close(single.all_gather(empty, dim=-2), empty)
        distributed.barrier()
        with pytest.raises(ValueError, match="dimension"):
            group.all_gather(values, dim=2)
    finally:
        distributed.destroy_process_group()


@pytest.mark.integration
def test_two_cpu_ranks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Spawned ranks need to import this test module under pytest's importlib mode.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    spawn(_rank, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2, join=True)
