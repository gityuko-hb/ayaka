"""Unit tests for Collective Multi-Level Parallel Weight Loader (TP / PP / EP / DP)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

import pytest

torch: Any = pytest.importorskip("torch")
from torch.nn import functional  # noqa: E402

from ayaka.core.errors import ModelLoadError  # noqa: E402
from ayaka.distributed.groups import EmulatedFabric, ParallelTopology, TorchProcessGroup  # noqa: E402
from ayaka.layers.parallel import ColumnParallelLinear, RowParallelLinear  # noqa: E402
from ayaka.model_loader.collective import (  # noqa: E402
    ParallelLoadContext,
    collective_load_aypk_expert_slabs,
    collective_load_safetensors,
    infer_shard_spec,
)
from ayaka.utils.dtypes import DType  # noqa: E402
from ayaka.weights.aypk import AYPK_LAYOUT_EXPERT_SLAB, write_aypk  # noqa: E402
from safetensors_files import write_safetensors  # noqa: E402

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit


def _write_two_layer_ckpt(directory: Path, *, sharded: bool) -> dict[str, Any]:
    torch.manual_seed(42)
    tensors: dict[str, Any] = {
        "embed_tokens.weight": torch.randn(32, 16, dtype=torch.float32),
        "layers.0.attn.qkv_proj.weight": torch.randn(48, 16, dtype=torch.float32),
        "layers.0.attn.o_proj.weight": torch.randn(16, 16, dtype=torch.float32),
        "layers.0.mlp.gate_up_proj.weight": torch.randn(64, 16, dtype=torch.float32),
        "layers.0.mlp.down_proj.weight": torch.randn(16, 32, dtype=torch.float32),
        "layers.0.input_layernorm.weight": torch.randn(16, dtype=torch.float32),
        "layers.1.attn.qkv_proj.weight": torch.randn(48, 16, dtype=torch.float32),
        "layers.1.attn.o_proj.weight": torch.randn(16, 16, dtype=torch.float32),
        "layers.1.mlp.gate_up_proj.weight": torch.randn(64, 16, dtype=torch.float32),
        "layers.1.mlp.down_proj.weight": torch.randn(16, 32, dtype=torch.float32),
        "layers.1.input_layernorm.weight": torch.randn(16, dtype=torch.float32),
        "norm.weight": torch.randn(16, dtype=torch.float32),
        "lm_head.weight": torch.randn(32, 16, dtype=torch.float32),
    }
    directory.mkdir(parents=True, exist_ok=True)
    if not sharded:
        entries = {
            k: ("F32", tuple(v.shape), v.contiguous().view(torch.uint8).numpy().tobytes())
            for k, v in tensors.items()
        }
        write_safetensors(directory / "model.safetensors", entries)
    else:
        keys = list(tensors)
        half = len(keys) // 2
        for idx, sub in enumerate((keys[:half], keys[half:])):
            entries = {
                k: (
                    "F32",
                    tuple(tensors[k].shape),
                    tensors[k].contiguous().view(torch.uint8).numpy().tobytes(),
                )
                for k in sub
            }
            write_safetensors(directory / f"model-0000{idx + 1}-of-00002.safetensors", entries)
    return tensors


@pytest.mark.parametrize("tp_size", [2, 4])
@pytest.mark.parametrize("sharded", [False, True])
def test_tp_owner_reads_once_and_matches_tp1_forward(
    tmp_path: Path, tp_size: int, sharded: bool
) -> None:
    """TP=2/4 reads each tensor from disk exactly once across ranks and matches TP=1 math."""
    tensors = _write_two_layer_ckpt(tmp_path / f"tp{tp_size}_{sharded}", sharded=sharded)
    specs = {name: infer_shard_spec(name) for name in tensors}
    topo = ParallelTopology(tp_size=tp_size)
    fabric = EmulatedFabric(tp_size)

    def run_rank(r: int) -> tuple[dict[str, Any], Any]:
        ctx = ParallelLoadContext(
            topology=topo,
            coords=topo.coords_of(r),
            tp_group=fabric.group(r),
            num_layers=2,
        )
        return collective_load_safetensors(
            tmp_path / f"tp{tp_size}_{sharded}", specs, ctx, dtype=DType.FP32, direct_io="off"
        )

    with ThreadPoolExecutor(max_workers=tp_size) as pool:
        outputs = [f.result() for f in [pool.submit(run_rank, r) for r in range(tp_size)]]

    total_ckpt_bytes = sum(t.nbytes for t in tensors.values())
    total_read = sum(stats.bytes_read for _, stats in outputs)
    # Owner-Reads-Once: sum of bytes read across all TP ranks equals exactly 1x checkpoint.
    assert total_read == total_ckpt_bytes
    assert all(stats.bytes_read > 0 for _, stats in outputs)

    # Verify ColumnParallelLinear + RowParallelLinear forward matches single-device reference!
    torch.manual_seed(9)
    x = torch.randn(4, 16)
    w_up = tensors["layers.0.mlp.gate_up_proj.weight"]
    w_dn = tensors["layers.0.mlp.down_proj.weight"]
    gate, up = functional.linear(x, w_up).chunk(2, -1)
    ref_y = functional.linear(functional.silu(gate) * up, w_dn)

    def run_mlp(r: int) -> Any:
        grp = fabric.group(r)
        loaded = outputs[r][0]
        for key, parts in (
            ("layers.0.mlp.gate_up_proj.weight", 2),
            ("layers.0.attn.qkv_proj.weight", 3),
        ):
            expected = torch.cat([p.chunk(tp_size)[r] for p in tensors[key].chunk(parts)])
            assert torch.equal(loaded[key], expected)
            assert loaded[key].untyped_storage().nbytes() == loaded[key].nbytes
        chunk_row = 32 // tp_size
        assert torch.equal(
            loaded["layers.0.mlp.down_proj.weight"],
            w_dn[:, r * chunk_row : (r + 1) * chunk_row],
        )
        assert torch.equal(
            loaded["layers.0.input_layernorm.weight"],
            tensors["layers.0.input_layernorm.weight"],
        )
        col = ColumnParallelLinear(16, 64, collectives=grp)
        row = RowParallelLinear(32, 16, collectives=grp)
        with torch.no_grad():
            col.weight.copy_(loaded["layers.0.mlp.gate_up_proj.weight"])
            row.weight.copy_(loaded["layers.0.mlp.down_proj.weight"])
        local_gate, local_up = col(x).chunk(2, -1)
        return row(functional.silu(local_gate) * local_up)

    with ThreadPoolExecutor(max_workers=tp_size) as pool:
        ys = [f.result() for f in [pool.submit(run_mlp, r) for r in range(tp_size)]]
    for y in ys:
        torch.testing.assert_close(y, ref_y, atol=1e-4, rtol=1e-5)


def test_pp_filters_layers_and_halves_disk_reads(tmp_path: Path) -> None:
    """PP=2 reads only owned stage layers, embeddings on stage 0, head on stage 1 (1x total)."""
    tensors = _write_two_layer_ckpt(tmp_path / "pp2", sharded=False)
    specs = {name: infer_shard_spec(name) for name in tensors}
    topo = ParallelTopology(pp_size=2)

    stage0, s0 = collective_load_safetensors(
        tmp_path / "pp2",
        specs,
        ParallelLoadContext(topology=topo, coords=topo.coords_of(0), num_layers=2),
        direct_io="off",
    )
    stage1, s1 = collective_load_safetensors(
        tmp_path / "pp2",
        specs,
        ParallelLoadContext(topology=topo, coords=topo.coords_of(1), num_layers=2),
        direct_io="off",
    )

    assert "embed_tokens.weight" in stage0
    assert "layers.0.attn.o_proj.weight" in stage0
    assert "layers.1.attn.o_proj.weight" not in stage0
    assert "lm_head.weight" not in stage0

    assert "lm_head.weight" in stage1
    assert "norm.weight" in stage1
    assert "layers.1.attn.o_proj.weight" in stage1
    assert "layers.0.attn.o_proj.weight" not in stage1
    assert "embed_tokens.weight" not in stage1

    assert s0.bytes_read + s1.bytes_read == sum(t.nbytes for t in tensors.values())
    assert s0.tensors_skipped_pp > 0
    assert s1.tensors_skipped_pp > 0


def test_ep_reads_exact_expert_byte_slices_on_safetensors_and_aypk_slab(tmp_path: Path) -> None:
    """EP=2 reads strictly 50% of expert bytes from both safetensors and AYPK_LAYOUT_EXPERT_SLAB."""
    torch.manual_seed(11)
    gu = torch.randn(8, 16, 16, dtype=torch.float32)
    st_dir = tmp_path / "ep_st"
    st_dir.mkdir()
    write_safetensors(
        st_dir / "model.safetensors",
        {
            "layers.0.mlp.experts.gate_up_proj": (
                "F32",
                tuple(gu.shape),
                gu.view(torch.uint8).numpy().tobytes(),
            )
        },
    )
    topo = ParallelTopology(tp_size=2, ep_size=2)
    specs = {
        "layers.0.mlp.experts.gate_up_proj": infer_shard_spec(
            "layers.0.mlp.experts.gate_up_proj", num_experts=8
        )
    }
    ep0, st0 = collective_load_safetensors(
        st_dir,
        specs,
        ParallelLoadContext(topology=topo, coords=topo.coords_of(0), num_layers=1),
        direct_io="off",
    )
    ep1, st1 = collective_load_safetensors(
        st_dir,
        specs,
        ParallelLoadContext(topology=topo, coords=topo.coords_of(1), num_layers=1),
        direct_io="off",
    )
    assert st0.bytes_read == gu.nbytes // 2
    assert st1.bytes_read == gu.nbytes // 2
    assert torch.equal(
        torch.cat(
            [ep0["layers.0.mlp.experts.gate_up_proj"], ep1["layers.0.mlp.experts.gate_up_proj"]],
            dim=0,
        ),
        gu,
    )

    # Also test AYPK_LAYOUT_EXPERT_SLAB = 5 combined with PP=2 x EP=2 (4 ranks -> 25% read each!).
    slab0 = torch.randint(0, 255, (8, 512), dtype=torch.uint8)
    slab1 = torch.randint(0, 255, (8, 512), dtype=torch.uint8)
    aypk_path = tmp_path / "ep_slabs.ayaka"
    write_aypk(
        aypk_path,
        [
            (
                "layers.0.mlp.experts.__slab__",
                DType.UINT8,
                (8, 512),
                AYPK_LAYOUT_EXPERT_SLAB,
                memoryview(slab0.reshape(-1).numpy()),
            ),
            (
                "layers.1.mlp.experts.__slab__",
                DType.UINT8,
                (8, 512),
                AYPK_LAYOUT_EXPERT_SLAB,
                memoryview(slab1.reshape(-1).numpy()),
            ),
        ],
        source_sha256=b"\x00" * 32,
        fsync=False,
    )
    topo_4 = ParallelTopology(tp_size=2, pp_size=2, ep_size=2)
    loaded_by_rank: list[tuple[dict[str, Any], Any]] = []
    for r in range(topo_4.world_size):
        loaded_by_rank.append(
            collective_load_aypk_expert_slabs(
                aypk_path,
                ParallelLoadContext(topology=topo_4, coords=topo_4.coords_of(r), num_layers=2),
                direct_io="off",
            )
        )
    # Each rank reads strictly 1/4 of the total slab payload (1 layer x 4 experts).
    for _res, stats in loaded_by_rank:
        assert stats.bytes_read == 4 * 512
        assert stats.tensors_skipped_pp == 1
    assert torch.equal(
        torch.cat(
            [
                loaded_by_rank[0][0]["layers.0.mlp.experts.__slab__"],
                loaded_by_rank[1][0]["layers.0.mlp.experts.__slab__"],
            ],
            dim=0,
        ),
        slab0,
    )
    assert torch.equal(
        torch.cat(
            [
                loaded_by_rank[2][0]["layers.1.mlp.experts.__slab__"],
                loaded_by_rank[3][0]["layers.1.mlp.experts.__slab__"],
            ],
            dim=0,
        ),
        slab1,
    )


def test_dp_same_node_reads_disk_only_on_dp_rank_zero(tmp_path: Path) -> None:
    """DP=2 reads disk strictly once (on dp_rank=0) and broadcasts exact weights to dp_rank=1."""
    tensors = _write_two_layer_ckpt(tmp_path / "dp2", sharded=False)
    specs = {name: infer_shard_spec(name) for name in tensors}
    topo = ParallelTopology(dp_size=2)
    fabric = EmulatedFabric(2)

    def run_dp(r: int) -> tuple[dict[str, Any], Any]:
        ctx = ParallelLoadContext(
            topology=topo,
            coords=topo.coords_of(r),
            dp_group=fabric.group(r),
            num_layers=2,
        )
        return collective_load_safetensors(tmp_path / "dp2", specs, ctx, direct_io="off")

    with ThreadPoolExecutor(max_workers=2) as pool:
        (r0, s0), (r1, s1) = [f.result() for f in [pool.submit(run_dp, r) for r in range(2)]]

    assert s0.bytes_read == sum(t.nbytes for t in tensors.values())
    assert s1.bytes_read == 0
    assert s1.tensors_received == len(tensors)
    for name, expected in tensors.items():
        assert torch.equal(r0[name], expected)
        assert torch.equal(r1[name], expected)


def test_experts_shared_only_across_matching_replicas(tmp_path: Path) -> None:
    experts = torch.arange(24, dtype=torch.float32).reshape(4, 3, 2)
    prefix = "layers.0.mlp.experts."
    stacked = prefix + "gate_up_proj"
    tensors = {prefix + f"{i}.up_proj.weight": experts[i] for i in range(4)}
    tensors[stacked] = experts
    tensors["norm.weight"] = experts[0]
    write_safetensors(
        tmp_path / "model.safetensors",
        {key: ("F32", tuple(w.shape), w.numpy().tobytes()) for key, w in tensors.items()},
    )
    specs = {key: infer_shard_spec(key) for key in tensors}
    topo = ParallelTopology(dp_size=4, ep_size=2)
    fabric = EmulatedFabric(4)

    def load(r: int) -> tuple[dict[str, Any], Any]:
        ctx = ParallelLoadContext(topo, topo.coords_of(r), dp_group=fabric.group(r))
        return collective_load_safetensors(tmp_path, specs, ctx, direct_io="off")

    with ThreadPoolExecutor(4) as pool:
        outputs = list(pool.map(load, range(4)))
    assert sum(stats.bytes_read for _, stats in outputs) == sum(w.nbytes for w in tensors.values())
    for rank, (loaded, stats) in enumerate(outputs):
        assert (stats.bytes_read == 0) == (rank >= 2)
        start = 2 * (rank % 2)
        assert torch.equal(loaded[stacked], experts[start : start + 2])
        assert torch.equal(loaded["norm.weight"], experts[0])
        for i in range(4):
            key = prefix + f"{i}.up_proj.weight"
            if start <= i < start + 2:
                assert torch.equal(loaded[key], experts[i])
            else:
                assert key not in loaded


def test_grouped_query_bias_and_column_storage(tmp_path: Path) -> None:
    bias = torch.arange(12, dtype=torch.float32)
    weight = torch.arange(32, dtype=torch.float32).reshape(8, 4)
    key = "layers.0.attn.qkv_proj.bias"
    proj = "layers.0.attn.q_proj.weight"
    write_safetensors(
        tmp_path / "model.safetensors",
        {k: ("F32", tuple(w.shape), w.numpy().tobytes()) for k, w in [(key, bias), (proj, weight)]},
    )
    specs = {
        key: infer_shard_spec(key, qkv_widths=(8, 2, 2), head_dim=2),
        proj: infer_shard_spec(proj),
    }
    topo = ParallelTopology(tp_size=4)
    fabric = EmulatedFabric(4)

    def load(r: int) -> dict[str, Any]:
        ctx = ParallelLoadContext(topo, topo.coords_of(r), tp_group=fabric.group(r))
        return collective_load_safetensors(tmp_path, specs, ctx, direct_io="off")[0]

    with ThreadPoolExecutor(4) as pool:
        for r, loaded in enumerate(pool.map(load, range(4))):
            assert torch.equal(loaded[key], torch.cat([bias[2 * r : 2 * r + 2], bias[8:]]))
            assert loaded[proj].untyped_storage().nbytes() == weight.nbytes // 4


def _load_on_tp_ranks(directory: Path, specs: dict[str, Any], tp_size: int) -> list[dict[str, Any]]:
    topo = ParallelTopology(tp_size=tp_size)
    fabric = EmulatedFabric(tp_size)

    def load(r: int) -> dict[str, Any]:
        ctx = ParallelLoadContext(topo, topo.coords_of(r), tp_group=fabric.group(r))
        return collective_load_safetensors(directory, specs, ctx, direct_io="off")[0]

    with ThreadPoolExecutor(tp_size) as pool:
        return list(pool.map(load, range(tp_size)))


def _write(directory: Path, tensors: dict[str, Any]) -> None:
    write_safetensors(
        directory / "model.safetensors",
        {key: ("F32", tuple(w.shape), w.numpy().tobytes()) for key, w in tensors.items()},
    )


@pytest.mark.parametrize(("tp_size", "kv_heads"), [(2, 2), (4, 2), (4, 1), (2, 4)])
@pytest.mark.parametrize("gated", [False, True])
def test_every_rank_gets_the_heads_its_attention_computes(
    tmp_path: Path, tp_size: int, kv_heads: int, gated: bool
) -> None:
    """Separate and fused projections, weight and bias, against slices taken head by head."""
    q_heads, head_dim, hidden = 4, 32, 8
    attn = "layers.0.attn."
    torch.manual_seed(3)
    # [heads, rows of a head, hidden]; a gated query stores its gate inside each head.
    parts = {
        "q_proj": torch.randn(q_heads, head_dim * (2 if gated else 1), hidden),
        "k_proj": torch.randn(kv_heads, head_dim, hidden),
        "v_proj": torch.randn(kv_heads, head_dim, hidden),
    }
    stored = {f"{attn}{key}.weight": w.reshape(-1, hidden) for key, w in parts.items()}
    stored |= {f"{attn}{key}.bias": w[..., 0].reshape(-1) for key, w in parts.items()}
    for kind in ("weight", "bias"):
        rows = [stored[f"{attn}{key}.{kind}"] for key in parts]
        stored[f"{attn}qkv_proj.{kind}"] = torch.cat(rows)
    _write(tmp_path, stored)
    specs = {
        key: infer_shard_spec(key, num_q_heads=q_heads, num_kv_heads=kv_heads, head_dim=head_dim)
        for key in stored
    }

    for rank, loaded in enumerate(_load_on_tp_ranks(tmp_path, specs, tp_size)):
        per_rank = q_heads // tp_size
        own_queries = range(rank * per_rank, (rank + 1) * per_rank)
        # The KV heads that those query heads attend with.
        own_keys = sorted({head * kv_heads // q_heads for head in own_queries})
        heads = {"q_proj": list(own_queries), "k_proj": own_keys, "v_proj": own_keys}
        for kind in ("weight", "bias"):
            expected = {
                key: torch.cat([w[h] if kind == "weight" else w[h, :, 0] for h in heads[key]])
                for key, w in parts.items()
            }
            for key, rows in expected.items():
                got = loaded[f"{attn}{key}.{kind}"]
                assert torch.equal(got, rows), (rank, key, kind)
                assert got.untyped_storage().nbytes() == got.nbytes
            fused = loaded[f"{attn}qkv_proj.{kind}"]
            assert torch.equal(fused, torch.cat(list(expected.values())))


def test_two_ranks_share_a_key_head_when_there_are_fewer_heads_than_ranks(tmp_path: Path) -> None:
    keys = torch.arange(64 * 2, dtype=torch.float32).reshape(64, 2)
    name = "layers.0.attn.k_proj.weight"
    _write(tmp_path, {name: keys})
    ranks = _load_on_tp_ranks(tmp_path, {name: infer_shard_spec(name, head_dim=32)}, 4)
    for rank, loaded in enumerate(ranks):
        assert torch.equal(loaded[name], keys[:32] if rank < 2 else keys[32:])


@pytest.mark.parametrize(
    ("key", "rows", "heads", "message"),
    [
        ("k_proj", 64, {}, "needs num_kv_heads or head_dim"),
        ("v_proj", 64, {"num_q_heads": 4}, "needs num_kv_heads or head_dim"),
        ("qkv_proj", 256, {"qkv_widths": (128, 64, 64)}, "needs num_kv_heads or head_dim"),
        ("qkv_proj", 192, {"num_q_heads": 4}, "needs num_kv_heads or head_dim"),
        # 4 gated query heads and 2 KV heads of 32 rows, or 48 rows for each of 8 plain heads?
        ("qkv_proj", 384, {"num_q_heads": 4, "num_kv_heads": 2}, "need qkv_widths, or head_dim"),
        ("k_proj", 64, {"head_dim": 48}, "whole heads"),
        ("k_proj", 64, {"num_kv_heads": 2, "head_dim": 16}, "whole heads"),
        ("k_proj", 96, {"num_kv_heads": 3}, "must be divisible"),
        ("q_proj", 96, {"num_q_heads": 6}, "cannot be sharded"),
    ],
)
def test_heads_that_cannot_be_divided_are_refused(
    tmp_path: Path, key: str, rows: int, heads: dict[str, Any], message: str
) -> None:
    name = f"layers.0.attn.{key}.weight"
    _write(tmp_path, {name: torch.zeros(rows, 4)})
    topo = ParallelTopology(tp_size=4)
    group = EmulatedFabric(4).group(0)
    with pytest.raises(ModelLoadError, match=message):
        collective_load_safetensors(
            tmp_path,
            {name: infer_shard_spec(name, **heads)},
            ParallelLoadContext(topo, topo.coords_of(0), tp_group=group),
            direct_io="off",
        )


def test_a_missing_or_foreign_group_is_refused_before_reading(tmp_path: Path) -> None:
    """Without its TP group a rank would hold the whole tensor and call it a slice."""
    name = "layers.0.mlp.up_proj.weight"
    norm = "layers.0.input_layernorm.weight"
    _write(tmp_path, {name: torch.zeros(8, 4), norm: torch.ones(4)})
    topo = ParallelTopology(tp_size=2)
    coords = topo.coords_of(1)
    specs = {name: infer_shard_spec(name)}
    with pytest.raises(ModelLoadError, match="no TP group"):
        collective_load_safetensors(
            tmp_path, specs, ParallelLoadContext(topo, coords), direct_io="off"
        )
    for group in (EmulatedFabric(4).group(1), EmulatedFabric(2).group(0)):
        with pytest.raises(ModelLoadError, match="the TP group has rank"):
            collective_load_safetensors(
                tmp_path, specs, ParallelLoadContext(topo, coords, tp_group=group), direct_io="off"
            )
    # What no rank divides needs no group: every rank reads it.
    loaded, _ = collective_load_safetensors(
        tmp_path, {norm: infer_shard_spec(norm)}, ParallelLoadContext(topo, coords), direct_io="off"
    )
    assert torch.equal(loaded[norm], torch.ones(4))


def test_subgroup_uses_group_relative_peers(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import Mock

    dist = torch.distributed
    group = object()
    for name, result in [("is_initialized", True), ("get_world_size", 2), ("get_rank", 0)]:
        monkeypatch.setattr(dist, name, Mock(return_value=result))
    send, recv = Mock(), Mock()
    monkeypatch.setattr(dist, "send", send)
    monkeypatch.setattr(dist, "recv", recv)
    wrapper = TorchProcessGroup(group)
    tensor = torch.ones(1)
    wrapper.send(tensor, 1)
    buf = wrapper.recv(1, like=tensor)
    send.assert_called_once_with(tensor, group_dst=1, group=group)
    recv.assert_called_once_with(buf, group_src=1, group=group)
