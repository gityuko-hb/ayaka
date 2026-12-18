"""Regressions for mixed scheduling, draft storage and full VERIFY batches."""

from typing import Any

import pytest

from ayaka.configs.scheduler import SchedulerConfig
from ayaka.scheduler.scheduler import Scheduler

torch: Any = pytest.importorskip("torch")
from ayaka.execution.inputs import InputBuilder  # noqa: E402
from ayaka.ops.backends.torch import attention  # noqa: E402
from ayaka.speculative.dflash import DFlashProposer  # noqa: E402
from fake_runner import BLOCK_SIZE, FakeRunner, make_kv, make_request, rid  # noqa: E402

pytestmark = pytest.mark.unit


def test_verify_padding_with_no_free_request_slot() -> None:
    kv = make_kv(32, max_requests=1, max_blocks=16)
    scheduler = Scheduler(SchedulerConfig(max_tokens_per_step=8), kv, max_model_len=32)
    scheduler.add_request(make_request("x", 4))
    step = scheduler.schedule()
    assert step is not None
    builder = InputBuilder(
        attention=attention, table=kv.table, block_size=BLOCK_SIZE, max_rows=8, device="cpu"
    )
    builder.build(step, None)
    scheduler.update(FakeRunner(kv).execute(step))
    verify = scheduler.schedule({rid("x"): 2})
    assert verify is not None
    staged = builder.stage_verify(verify, [(21, 22)], 4)
    assert staged.rows_per_request.tolist() == [3, 1]
    assert staged.kv_lengths.tolist() == [7, 0]
    assert not staged.block_rows[1].any()
    assert staged.draft_tokens == ((21, 22),)


def test_mixed_hint_does_not_reserve_kv_or_suppress_plain_verify() -> None:
    kv = make_kv(32, max_requests=2, max_blocks=16)
    scheduler = Scheduler(
        SchedulerConfig(max_tokens_per_step=8, mixed_batches=True), kv, max_model_len=32
    )
    scheduler.add_request(make_request("x", 4))
    step = scheduler.schedule()
    assert step is not None
    scheduler.update(FakeRunner(kv).execute(step))
    assert not scheduler.defer_drafts()
    scheduler.add_request(make_request("y", 4))
    assert scheduler.defer_drafts()
    mixed = scheduler.schedule()
    assert mixed is not None
    assert mixed.rows_per_request == (1, 4)
    kv.check_integrity()


def test_one_head_does_not_keep_other_requests_storage() -> None:
    class Draft:
        def compute_context_kv(self, f: Any, p: Any) -> Any:
            return [f.unsqueeze(0).clone()], [f.unsqueeze(0).clone()]

    draft: Any = Draft()
    unused: Any = None
    proposer: Any = DFlashProposer(
        draft,
        unused,
        unused,
        block_size=4,
        mask_token_id=99,
        target_layer_ids=(0,),
        target_hidden_size=8,
        target_num_layers=1,
        device="cpu",
        context_cap=16,
    )
    for name in ("a", "b"):
        proposer.on_admit(rid(name), (1,))
    proposer.observe_features(
        (rid("a"), rid("b")), (0, 0), (1, 4096), ((2,), (3,)), torch.ones(4097, 8)
    )
    for name, rows in (("b", 16), ("a", 1)):
        state = proposer._states[rid(name)]
        for tensor in (state.k_ctx[0], state.v_ctx[0]):
            assert tensor.untyped_storage().nbytes() == rows * 8 * 4
        proposer.release(rid(name))
