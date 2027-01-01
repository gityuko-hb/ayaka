"""Exercise local CPU ranks without a network rendezvous server."""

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


def _load_rank(rank: int, uri: str, directory: str) -> None:
    from ayaka.distributed.groups import ParallelTopology
    from ayaka.model_loader.collective import (
        ParallelLoadContext,
        collective_load_safetensors,
        infer_shard_spec,
    )

    distributed.init_process_group(
        "gloo", init_method=uri, rank=rank, world_size=4, timeout=timedelta(seconds=30)
    )
    try:
        # DP replicas are not neighbours: their groups are the global ranks [0, 2] and [1, 3].
        topology = ParallelTopology(tp_size=2, dp_size=2)
        groups = {
            ranks: distributed.new_group(ranks=list(ranks))
            for ranks in ((0, 1), (2, 3), (0, 2), (1, 3))
        }
        tp_group, dp_group = (
            TorchProcessGroup(group) for ranks, group in groups.items() if rank in ranks
        )
        assert (dp_group.rank, dp_group.world_size) == (rank // 2, 2)
        keys, norm = "layers.0.attn.k_proj.weight", "layers.0.input_layernorm.weight"
        specs = {keys: infer_shard_spec(keys, num_kv_heads=1), norm: infer_shard_spec(norm)}
        specs["layers.0.mlp.down_proj.weight"] = infer_shard_spec("layers.0.mlp.down_proj.weight")
        loaded, stats = collective_load_safetensors(
            directory,
            specs,
            ParallelLoadContext(
                topology, topology.coords_of(rank), tp_group=tp_group, dp_group=dp_group
            ),
            direct_io="off",
        )
        full = torch.arange(32, dtype=torch.float32).reshape(8, 4)
        assert torch.equal(loaded[keys], full)
        assert torch.equal(loaded[norm], full[0])
        column = rank % 2
        assert torch.equal(
            loaded["layers.0.mlp.down_proj.weight"], full[:, 2 * column : 2 * column + 2]
        )
        if rank < 2:  # the first replica reads every tensor once, divided between its ranks
            read = tp_group.all_reduce_sum(torch.tensor([stats.bytes_read]))
            assert int(read) == 2 * full.nbytes + full[0].nbytes
        else:
            assert stats.bytes_read == 0
        distributed.barrier()
    finally:
        distributed.destroy_process_group()


@pytest.mark.integration
def test_weights_reach_replicas_whose_ranks_are_not_neighbours(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from safetensors_files import write_safetensors

    full = torch.arange(32, dtype=torch.float32).reshape(8, 4)
    tensors = {
        "layers.0.attn.k_proj.weight": full,
        "layers.0.mlp.down_proj.weight": full,
        "layers.0.input_layernorm.weight": full[0],
    }
    write_safetensors(
        tmp_path / "model.safetensors",
        {key: ("F32", tuple(w.shape), w.numpy().tobytes()) for key, w in tensors.items()},
    )
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    spawn(_load_rank, args=((tmp_path / "rendezvous").as_uri(), str(tmp_path)), nprocs=4, join=True)
