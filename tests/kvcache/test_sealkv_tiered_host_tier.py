"""Unit tests for SealKV Tiered ActiveColdSlabStore (head-major RAM + double-buffered slabs)."""

from __future__ import annotations

from typing import Any

import pytest

from ayaka.kvcache.sealkv import SEALKV_K4V2_CODEC, SealKVSpec, sealkv_record_bytes
from ayaka.kvcache.sealkv_host_tier import ActiveColdSlabStore, ColdSlotUnavailableError
from ayaka.kvcache.sealkv_tiered_memory import SEALKV_TIERED_GROUP_BLOCKS
from ayaka.utils.dtypes import DType

torch: Any = pytest.importorskip("torch")

pytestmark = pytest.mark.unit


def _spec() -> SealKVSpec:
    return SealKVSpec(
        num_layers=2, num_kv_heads=4, head_dim=128, dtype=DType.BF16, codec=SEALKV_K4V2_CODEC
    )


def test_store_and_stage_per_kv_head_roundtrip_and_padding_slot_zero() -> None:
    spec = _spec()
    store = ActiveColdSlabStore(spec, max_slots=8, max_stage_groups=4, max_batch=2, device="cpu")
    k_rec = sealkv_record_bytes(128, 4)
    v_rec = sealkv_record_bytes(128, 2)

    # Write distinct deterministic patterns into slots 1..5 across both layers
    gen = torch.Generator().manual_seed(7)
    k_written: dict[tuple[int, int], Any] = {}
    v_written: dict[tuple[int, int], Any] = {}
    for layer in range(2):
        for slot in range(1, 6):
            kb = torch.randint(
                0, 256, (SEALKV_TIERED_GROUP_BLOCKS, 4, k_rec), dtype=torch.uint8, generator=gen
            )
            vb = torch.randint(
                0, 256, (SEALKV_TIERED_GROUP_BLOCKS, 4, v_rec), dtype=torch.uint8, generator=gen
            )
            store.store_group(layer, slot, kb, vb)
            k_written[(layer, slot)] = kb.permute(1, 0, 2).reshape(4, -1)
            v_written[(layer, slot)] = vb.permute(1, 0, 2).reshape(4, -1)

    # Each KV head selects a DIFFERENT subset of slots (plus padding slot 0)!
    selected = torch.tensor(
        [
            [[1, 3, 0], [2, 5, 4], [5, 1, 2], [0, 0, 3]],
            [[4, 2, 1], [3, 0, 5], [1, 4, 0], [2, 2, 5]],
        ],
        dtype=torch.int32,
    )
    gk, gv, ev = store.stage_layer_slab(1, slab_idx=0, selected_slots=selected)
    store.wait_slab(ev)

    assert gk.shape == (2, 4, 3, SEALKV_TIERED_GROUP_BLOCKS * k_rec)
    assert gv.shape == (2, 4, 3, SEALKV_TIERED_GROUP_BLOCKS * v_rec)
    for b in range(2):
        for h in range(4):
            for g in range(3):
                s = int(selected[b, h, g].item())
                if s == 0:
                    assert int(gk[b, h, g].sum().item()) == 0
                    assert int(gv[b, h, g].sum().item()) == 0
                else:
                    assert torch.equal(gk[b, h, g], k_written[(1, s)][h])
                    assert torch.equal(gv[b, h, g], v_written[(1, s)][h])

    st = store.stats()
    assert st.d2h_ops == 10
    assert st.h2d_ops == 1
    assert st.h2d_bytes_total == 2 * 4 * 3 * (store.k_group_bytes + store.v_group_bytes)


def test_batched_all_layer_store_and_fault_injection_raises_explicitly() -> None:
    spec = _spec()
    store = ActiveColdSlabStore(spec, max_slots=6, max_stage_groups=3, max_batch=1, device="cpu")
    k_rec = sealkv_record_bytes(128, 4)
    v_rec = sealkv_record_bytes(128, 2)

    sealed_k = torch.randint(0, 256, (2, 20, 4, k_rec), dtype=torch.uint8)
    sealed_v = torch.randint(0, 256, (2, 20, 4, v_rec), dtype=torch.uint8)
    block_ids = torch.tensor(
        [[1, 2, 3, 4, 5, 6, 7, 8], [10, 11, 12, 13, 14, 15, 16, 17]], dtype=torch.int32
    )
    store.store_groups_all_layers([2, 5], sealed_k, sealed_v, block_ids)

    sel = torch.tensor([[[2, 5], [5, 2], [2, 0], [5, 0]]], dtype=torch.int32)
    gk, _, _ = store.stage_layer_slab(0, slab_idx=1, selected_slots=sel)
    expected_slot2_h0 = sealed_k[0, 1:9, 0].reshape(-1)
    assert torch.equal(gk[0, 0, 0], expected_slot2_h0)

    # Fault injection must raise ColdSlotUnavailableError (never silently drop!)
    store.inject_read_failure()
    with pytest.raises(ColdSlotUnavailableError):
        store.stage_layer_slab(0, slab_idx=0, selected_slots=sel)

    # Out-of-range slot must also raise ColdSlotUnavailableError
    bad = torch.tensor([[[99], [1], [1], [1]]], dtype=torch.int32)
    with pytest.raises(ColdSlotUnavailableError):
        store.stage_layer_slab(0, slab_idx=0, selected_slots=bad)
