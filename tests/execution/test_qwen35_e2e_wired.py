"""End-to-end wiring tests for Qwen3.5 + LinearVerifyScratch + DSpark-GDN + SealKV."""

from __future__ import annotations

from typing import Any

import pytest

torch: Any = pytest.importorskip("torch")

from ayaka.configs.model import ModelConfig  # noqa: E402
from ayaka.configs.scheduler import SchedulerConfig  # noqa: E402
from ayaka.configs.speculative import SpeculativeConfig  # noqa: E402
from ayaka.core.params import SamplingParams  # noqa: E402
from ayaka.core.request import TokenizedRequest  # noqa: E402
from ayaka.core.types import ForwardMode, RequestId  # noqa: E402
from ayaka.execution.runner import ModelRunner  # noqa: E402
from ayaka.kvcache.manager import KVCacheManager  # noqa: E402
from ayaka.kvcache.sealkv import SEALKV_K4V2_CODEC, SealKVPool, SealKVSpec  # noqa: E402
from ayaka.kvcache.sealkv_manager import SealKVSessionManager  # noqa: E402
from ayaka.kvcache.state_slots import StateSlotPool  # noqa: E402
from ayaka.kvcache.state_verify import LinearVerifyScratch  # noqa: E402
from ayaka.kvcache.storage.pool import KVPool, RecurrentStatePool  # noqa: E402
from ayaka.kvcache.storage.spec import KVGroup  # noqa: E402
from ayaka.models.qwen3_5 import Qwen3_5ForConditionalGeneration  # noqa: E402
from ayaka.ops.backend import load_backend  # noqa: E402
from ayaka.scheduler.scheduler import Scheduler  # noqa: E402
from ayaka.speculative.confidence import DSparkGDNController, DSparkGDNCostModel  # noqa: E402
from ayaka.speculative.proposer import Proposal  # noqa: E402
from ayaka.speculative.suffix import SuffixAutomatonProposer  # noqa: E402
from ayaka.utils.dtypes import DType  # noqa: E402

pytestmark = pytest.mark.unit

_LINEAR = "linear_attention"
_FULL = "full_attention"


def _tiny_qwen35_config(*, head_dim: int = 64) -> ModelConfig:
    return ModelConfig.from_hf_config(
        {
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "tie_word_embeddings": False,
            "text_config": {
                "vocab_size": 64,
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_hidden_layers": 4,
                "layer_types": [_LINEAR, _LINEAR, _LINEAR, _FULL],
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "head_dim": head_dim,
                "attn_output_gate": True,
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 4,
                "linear_key_head_dim": 16,
                "linear_value_head_dim": 16,
                "linear_conv_kernel_dim": 4,
                "hidden_act": "silu",
                "rms_norm_eps": 1e-6,
                "max_position_embeddings": 256,
                "rope_parameters": {
                    "rope_type": "default",
                    "rope_theta": 10000.0,
                    "partial_rotary_factor": 0.5,
                },
            },
        }
    )


def _init_model(model: Any, *, seed: int = 19) -> None:
    torch.manual_seed(seed)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "a_log" in name:
                param.uniform_(-2.0, 0.5)
            elif "norm" in name or "dt_bias" in name:
                param.normal_(0.0, 0.1)
            else:
                param.normal_(0.0, 0.15)


class _MixedDraftProposer:
    """Deterministic proposer returning real and wrong drafts to test partial acceptance."""

    def __init__(self, oracle_tokens: list[int]) -> None:
        self._oracle = oracle_tokens
        self._committed: dict[RequestId, int] = {}

    def supports(self, config: ModelConfig) -> str | None:
        del config
        return None

    def on_admit(
        self,
        request_id: RequestId,
        prompt: Any,
        *,
        prediction: Any = (),
        allowed_tokens: Any = None,
    ) -> None:
        del prompt, prediction, allowed_tokens
        self._committed[request_id] = 0

    def on_commit(self, request_id: RequestId, tokens: Any) -> None:
        self._committed[request_id] = self._committed.get(request_id, 0) + len(tokens)

    def propose(self, request_id: RequestId, max_k: int) -> Proposal:
        pos = self._committed.get(request_id, 0)
        # First 2 drafts match oracle, 3rd draft intentionally mismatches to exercise rollback!
        drafts: list[int] = []
        for i in range(min(3, max_k)):
            idx = pos + i
            if idx >= len(self._oracle):
                break
            tok = self._oracle[idx]
            if i == 2:
                tok = (tok + 1) % 64
            drafts.append(tok)
        return Proposal(
            tokens=tuple(drafts),
            confidence=8,
            source="oracle_mix",
            probs=(0.95,) * len(drafts),
        )

    def release(self, request_id: RequestId) -> None:
        self._committed.pop(request_id, None)


def _run_session(
    model: Qwen3_5ForConditionalGeneration,
    prompt: tuple[int, ...],
    *,
    max_tokens: int,
    device: str,
    proposer: Any = None,
    controller: Any = None,
    use_sealkv: bool = False,
) -> tuple[list[int], int, Any, SealKVSessionManager | None]:
    kv_groups = model.kv_specs(block_size=16, layout=model.ops.kvcache.layout())
    state_group = model.state_spec()
    assert state_group is not None
    state_slots = StateSlotPool(5)
    state_pool = RecurrentStatePool(state_group, 5, device=device)
    kv_mgr = KVCacheManager(
        kv_groups,
        [32],
        max_requests=4,
        max_blocks_per_request=16,
        state_slots=state_slots,
    )
    kv_pools = [KVPool(g, 32, device=device) for g in kv_groups]
    sched = Scheduler(
        SchedulerConfig(max_running=4, max_tokens_per_step=128),
        kv_mgr,
        max_model_len=256,
        max_chunk_tokens=128,
        eos_token_ids=(),
    )

    spec_cfg = (
        SpeculativeConfig(
            enabled=True, method="suffix", controller="dspark_gdn", max_draft_tokens=4
        )
        if proposer is not None
        else None
    )
    verify_scratch = (
        LinearVerifyScratch(
            state_group.spec,
            max_verify_rows=64,
            device=device,
            layer_ids=state_group.layer_ids,
        )
        if proposer is not None
        else None
    )

    sealkv_mgr: SealKVSessionManager | None = None
    sealkv_layer_ids: tuple[int, ...] = ()
    if use_sealkv:
        grp0 = kv_groups[0]
        assert isinstance(grp0, KVGroup)
        sealkv_spec = SealKVSpec(
            num_layers=grp0.spec.num_layers,
            num_kv_heads=grp0.spec.num_kv_heads,
            head_dim=grp0.spec.head_dim,
            dtype=grp0.spec.dtype,
            layout=grp0.spec.layout,
            codec=SEALKV_K4V2_CODEC,
            sink_blocks=1,
            window_blocks=1,
        )
        sealkv_pool = SealKVPool(
            sealkv_spec, num_raw_blocks=16, num_sealed_blocks=32, device=device
        )
        sealkv_mgr = SealKVSessionManager(sealkv_pool, model_id="tiny-qwen35")
        sealkv_layer_ids = grp0.layer_ids

    runner = ModelRunner(
        model,
        kv_pools,
        kv_mgr.table,
        max_rows=128,
        device=device,
        state_pool=state_pool,
        sealkv_manager=sealkv_mgr,
        sealkv_layer_ids=sealkv_layer_ids,
        verify_scratch=verify_scratch,
        speculative=spec_cfg,
        proposer=proposer,
        controller=controller,
    )

    rid = RequestId("req-1")
    sampling = SamplingParams(temperature=0.0, max_tokens=max_tokens)
    req = TokenizedRequest(request_id=rid, prompt_token_ids=prompt, sampling=sampling)
    sched.add_request(req)
    runner.admit_speculative(rid, prompt, sampling=sampling)
    runner.admit_sealkv(rid, prompt)

    emitted: list[int] = []
    verify_steps = 0
    while sched.has_unfinished:
        step = sched.schedule(runner.plan_lookahead())
        assert step is not None
        if step.mode is ForwardMode.VERIFY:
            verify_steps += 1
        out = runner.execute(step)
        assert out.error is None
        sched.update(out)
        for ev in sched.take_events():
            if ev.token_ids:
                emitted.extend(ev.token_ids)
                runner.commit_speculative(ev.request_id, ev.token_ids)
                runner.commit_sealkv(ev.request_id, ev.token_ids)
            if ev.finished:
                runner.flush_verify_commits()
                runner.release_speculative(ev.request_id)

    runner.flush_verify_commits()
    # Snapshot slot 1 before returning (even after release, tensor memory retains committed state)
    final_ssm = state_pool.buffers(state_group.layer_ids[0]).ssm_state[1].clone()
    return emitted, verify_steps, final_ssm, sealkv_mgr


def test_qwen35_gdn_delayed_commit_greedy_parity_cpu() -> None:
    cfg = _tiny_qwen35_config()
    ops = load_backend(("torch",), device="cpu", dtype=DType.FP32)
    model = Qwen3_5ForConditionalGeneration(cfg, ops=ops, dtype=DType.FP32, device="cpu")
    _init_model(model, seed=11)

    prompt = (1, 2, 3, 4, 5, 6, 7, 8, 2, 3, 4, 5)
    base_tokens, base_verify, base_ssm, _ = _run_session(
        model, prompt, max_tokens=10, device="cpu"
    )
    assert base_verify == 0
    assert len(base_tokens) == 10

    proposer = _MixedDraftProposer(base_tokens)
    controller = DSparkGDNController(
        DSparkGDNCostModel(weight_base_ms=14.0, c_gdn_per_token_ms=0.1, c_commit_ms=0.1)
    )
    spec_tokens, spec_verify, spec_ssm, _ = _run_session(
        model,
        prompt,
        max_tokens=10,
        device="cpu",
        proposer=proposer,
        controller=controller,
    )
    assert spec_verify > 0
    assert spec_tokens == base_tokens
    assert torch.allclose(spec_ssm, base_ssm, atol=1e-4, rtol=1e-4)


def test_qwen35_suffix_proposer_dspark_controller_parity_cpu() -> None:
    cfg = _tiny_qwen35_config()
    ops = load_backend(("torch",), device="cpu", dtype=DType.FP32)
    model = Qwen3_5ForConditionalGeneration(cfg, ops=ops, dtype=DType.FP32, device="cpu")
    _init_model(model, seed=23)

    # Repeating prompt so SuffixAutomatonProposer proposes tokens right after prefill.
    prompt = (4, 5, 6, 7, 8, 9, 4, 5, 6, 7, 8, 9, 4, 5, 6)
    base_tokens, _, _, _ = _run_session(model, prompt, max_tokens=8, device="cpu")
    proposer = SuffixAutomatonProposer(min_match=2)
    controller = DSparkGDNController(
        DSparkGDNCostModel(weight_base_ms=14.0, c_gdn_per_token_ms=0.1, c_commit_ms=0.1)
    )
    spec_tokens, _, _, _ = _run_session(
        model, prompt, max_tokens=8, device="cpu", proposer=proposer, controller=controller
    )
    assert spec_tokens == base_tokens


def test_qwen35_sealkv_wired_end_to_end_cpu() -> None:
    cfg = _tiny_qwen35_config(head_dim=64)
    ops = load_backend(("torch",), device="cpu", dtype=DType.FP32)
    model = Qwen3_5ForConditionalGeneration(cfg, ops=ops, dtype=DType.FP32, device="cpu")
    _init_model(model, seed=31)

    # 48 tokens = 3 full blocks -> sink(1) + middle(1, sealed!) + window(1)
    prompt = tuple((i * 7 + 3) % 60 + 1 for i in range(48))
    tokens, _, _, sealkv_mgr = _run_session(
        model, prompt, max_tokens=18, device="cpu", use_sealkv=True
    )
    assert len(tokens) == 18
    assert sealkv_mgr is not None
    stats = sealkv_mgr.stats()
    assert stats.total_sealed_transitions >= 2
    assert stats.sealed_used_blocks >= 2
    sealkv_mgr.release(RequestId("req-1"))
    after = sealkv_mgr.stats()
    assert after.num_requests == 0
    assert after.raw_used_blocks == 0
    assert after.sealed_used_blocks == 0


def test_speculative_config_accepts_suffix_and_dspark_gdn() -> None:
    cfg = SpeculativeConfig(
        enabled=True,
        method="suffix",
        controller="dspark_gdn",
        max_draft_tokens=8,
    )
    assert cfg.method == "suffix"
    assert cfg.controller == "dspark_gdn"


@pytest.mark.gpu
def test_qwen35_wired_gdn_verify_and_sealkv_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    cfg = _tiny_qwen35_config(head_dim=64)
    ops = load_backend(("torch",), device="cuda", dtype=DType.BF16)
    model = Qwen3_5ForConditionalGeneration(cfg, ops=ops, dtype=DType.BF16, device="cuda")
    _init_model(model, seed=41)

    prompt = tuple((i * 5 + 1) % 60 + 1 for i in range(48))
    base_tokens, _, base_ssm, _ = _run_session(
        model, prompt, max_tokens=12, device="cuda"
    )
    proposer = _MixedDraftProposer(base_tokens)
    controller = DSparkGDNController(
        DSparkGDNCostModel(weight_base_ms=14.0, c_gdn_per_token_ms=0.1, c_commit_ms=0.1)
    )
    spec_tokens, spec_verify, spec_ssm, _ = _run_session(
        model,
        prompt,
        max_tokens=12,
        device="cuda",
        proposer=proposer,
        controller=controller,
    )
    assert spec_verify > 0
    assert spec_tokens == base_tokens
    assert torch.allclose(spec_ssm, base_ssm, atol=1e-2, rtol=1e-2)

    seal_tokens, _, _, sealkv_mgr = _run_session(
        model, prompt, max_tokens=18, device="cuda", use_sealkv=True
    )
    assert len(seal_tokens) == 18
    assert sealkv_mgr is not None
    assert sealkv_mgr.stats().total_sealed_transitions >= 2
    sealkv_mgr.release(RequestId("req-1"))
    assert sealkv_mgr.stats().raw_used_blocks == 0
    assert sealkv_mgr.stats().sealed_used_blocks == 0
