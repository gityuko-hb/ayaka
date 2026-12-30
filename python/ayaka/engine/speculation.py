"""The speculative drafter of an engine: which proposer, which controller, how many look-ahead rows.

:func:`build_speculation` is the step of :func:`ayaka.engine.build.build_engine` that turns the
speculative configuration into a proposer (lookup, token recycling, the multi-token-prediction
layer of a MiMo checkpoint, or a DFlash block drafter) and a draft-length controller, after the
memory plan has decided whether a drafter with weights fits.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ayaka.speculative.confidence import DSparkGDNController
from ayaka.speculative.ngram import LookupProposer
from ayaka.speculative.policy import CostAwareController, FixedController
from ayaka.speculative.suffix import SuffixAutomatonProposer
from ayaka.speculative.token_recycling import TokenRecyclingProposer

if TYPE_CHECKING:
    from ayaka.configs.device import DeviceConfig
    from ayaka.configs.model_source import ModelSourceConfig
    from ayaka.configs.speculative import SpeculativeConfig
    from ayaka.engine.build import EnginePlan
    from ayaka.kvcache.storage.pool import KVPool, LatentKVPool
    from ayaka.kvcache.storage.spec import KVGroup, LatentKVGroup
    from ayaka.memory.expert_pool import PagedExpertPool
    from ayaka.models.base import CausalLM
    from ayaka.ops.backend import OpsBackend
    from ayaka.speculative.policy import DraftController
    from ayaka.speculative.proposer import Proposer

__all__ = ["SpeculativeSetup", "build_speculation"]

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class SpeculativeSetup:
    """What :func:`build_speculation` decided.

    Attributes:
        proposer: The drafter, or ``None`` when speculation is off or refused.
        controller: The draft-length controller, or ``None`` without a proposer.
        lookahead: Draft rows a request may carry per step; the runner's buffers hold them.
        draft_bytes: Bytes of the drafter's own weights, loaded beside the model.
    """

    proposer: Proposer | None = None
    controller: DraftController | None = None
    lookahead: int = 0
    draft_bytes: int = 0


def build_speculation(
    spec_cfg: SpeculativeConfig,
    *,
    device: DeviceConfig,
    model: CausalLM,
    ops: OpsBackend,
    engine_plan: EnginePlan,
    pool: KVPool | LatentKVPool,
    group: KVGroup | LatentKVGroup,
    mtp_active: bool,
    source: ModelSourceConfig,
    has_recurrent_state: bool = False,
    recurrent_verify_supported: bool = False,
    paged_expert_pool: PagedExpertPool | None = None,
    paged_pool_layer_id: int | None = None,
) -> SpeculativeSetup:
    """The proposer and controller ``spec_cfg`` asks for, or none, with the reason logged.

    ``pool`` and ``group`` are the model's KV pool and group, the prediction layer's KV included
    when ``mtp_active``. A DFlash draft checkpoint is read at ``source``'s revision and offline
    setting. A model with recurrent-state layers takes a drafter only if
    ``recurrent_verify_supported``: its state must not move past a rejected draft.
    """
    proposer: Proposer | None = None
    controller: DraftController | None = None
    lookahead = 0
    draft_bytes = 0
    if spec_cfg.enabled:
        if spec_cfg.method == "lookup":
            proposer = LookupProposer(
                min_match=spec_cfg.lookup_min_match,
                max_match=spec_cfg.lookup_max_match,
                candidates=spec_cfg.lookup_candidates,
                accept_prediction=spec_cfg.accept_prediction,
            )
        elif spec_cfg.method == "suffix":
            proposer = SuffixAutomatonProposer(min_match=spec_cfg.lookup_min_match)
        elif spec_cfg.method == "token_recycling":
            proposer = TokenRecyclingProposer()
        elif spec_cfg.method == "mtp":
            from ayaka.kvcache.storage.pool import KVPool

            # mtp_active means the plan put the prediction layer in the model's one paged group.
            if (
                mtp_active
                and isinstance(pool, KVPool)
                and hasattr(model, "rotary")
                and hasattr(model, "embed_tokens")
            ):
                import torch

                from ayaka.models.qwen3_5_mtp import (
                    is_qwen3_5_architecture,
                    load_qwen3_5_mtp_layer,
                )
                from ayaka.speculative.mtp import MTPProposer
                from ayaka.weights.quant import QuantFormat

                mtp_layer: torch.nn.Module
                if is_qwen3_5_architecture(engine_plan.model_config.architecture):
                    raw_quant = getattr(model, "quant_format", None)
                    model_quant = raw_quant if isinstance(raw_quant, QuantFormat) else None
                    mtp_layer = load_qwen3_5_mtp_layer(
                        engine_plan.directory,
                        engine_plan.model_config,
                        rotary=model.rotary,  # type: ignore[attr-defined]  # Qwen3.5 shares rotary
                        ops=ops,
                        dtype=device.dtype,
                        device=device.device,
                        layer_id=engine_plan.model_config.num_layers,
                        mtp_index=0,
                        quant=model_quant,
                        offload_experts_to_cpu=(paged_expert_pool is not None),
                        paged_pool=paged_expert_pool,
                        paged_pool_layer_id=paged_pool_layer_id,
                    )
                else:
                    from ayaka.models.mimo import load_mimo_mtp_layer

                    mtp_layer = load_mimo_mtp_layer(
                        engine_plan.directory,
                        engine_plan.model_config,
                        rotary=model.rotary,  # type: ignore[attr-defined]  # MiMo/Qwen2/Llama share rotary
                        ops=ops,
                        dtype=device.dtype,
                        device=device.device,
                        layer_id=engine_plan.model_config.num_layers,
                        mtp_index=0,
                    )
                target_dev = torch.device(device.device).type
                draft_bytes = sum(
                    p.numel() * p.element_size()
                    for p in mtp_layer.parameters()
                    if p.device.type == target_dev
                )
                kv_bufs = {lid: pool.buffers(lid) for lid in group.layer_ids}
                lm_head_mod = getattr(model, "lm_head", None)
                lm_head_w = getattr(lm_head_mod, "weight", None)
                proposer = MTPProposer(
                    mtp_layer,
                    model.embed_tokens,  # type: ignore[attr-defined]  # Llama/Qwen2/MiMo/Qwen3.5 embed_tokens
                    model.compute_logits,
                    attention=ops.attention,
                    kv_buffers=kv_bufs,
                    mtp_layer_id=engine_plan.model_config.num_layers,
                    block_size=engine_plan.block_size,
                    vocab_size=engine_plan.model_config.vocab_size,
                    hidden_size=engine_plan.model_config.hidden_size,
                    dtype=device.dtype.torch_dtype,
                    device=device.device,
                    depth=spec_cfg.mtp_depth,
                    vocab_limit=spec_cfg.mtp_vocab_limit,
                    lookup_override_match=spec_cfg.lookup_override_match,
                    lm_head_weight=lm_head_w,
                )
                if spec_cfg.lookup_override_match == 0:
                    lookahead = min(spec_cfg.max_draft_tokens, max(1, spec_cfg.mtp_depth))
            elif any(name == "mtp" for name, _ in engine_plan.budget.skipped):
                logger.warning("speculative mtp disabled: insufficient memory in budget")
            else:
                logger.warning(
                    "speculative mtp disabled: %s checkpoint has num_nextn_predict_layers=0",
                    engine_plan.model_config.architecture,
                )
        elif spec_cfg.method == "dflash":
            if (
                "dflash" in engine_plan.budget.loaded_drafts
                and spec_cfg.draft_model
                and hasattr(model, "embed_tokens")
            ):
                from ayaka.configs.model_source import ModelSourceConfig
                from ayaka.model_loader.source import resolve_source
                from ayaka.models.dflash import load_dflash_draft_model
                from ayaka.speculative.dflash import DFlashProposer

                draft_dir = resolve_source(
                    ModelSourceConfig(
                        spec_cfg.draft_model, revision=source.revision, offline=source.offline
                    )
                )
                dflash_model = load_dflash_draft_model(
                    draft_dir, ops=ops, dtype=device.dtype, device=device.device
                )
                draft_bytes = sum(p.numel() * p.element_size() for p in dflash_model.parameters())
                model_config = engine_plan.model_config
                proposer = DFlashProposer(
                    dflash_model,
                    model.embed_tokens,  # type: ignore[attr-defined]  # Llama/Qwen3 embed_tokens
                    model.compute_logits,
                    block_size=dflash_model.config.block_size,
                    mask_token_id=dflash_model.config.mask_token_id,
                    target_layer_ids=dflash_model.config.target_layer_ids,
                    target_hidden_size=model_config.hidden_size,
                    target_num_layers=model_config.num_layers,
                    device=device.device,
                    confidence_threshold=spec_cfg.draft_confidence_threshold,
                    context_cap=spec_cfg.draft_context_cap,
                    lookup_override_match=spec_cfg.lookup_override_match,
                )
                lookahead = min(spec_cfg.max_draft_tokens, dflash_model.config.block_size - 1)
            elif any(name == "dflash" for name, _ in engine_plan.budget.skipped):
                logger.warning("speculative dflash disabled: insufficient memory in budget")
            else:
                logger.warning("speculative dflash disabled: missing draft_model")
        elif spec_cfg.method == "dspark":
            from ayaka.models.inkling2_loop import Inkling2LoopForConditionalGeneration

            if "dspark" in engine_plan.budget.loaded_drafts and isinstance(
                model, Inkling2LoopForConditionalGeneration
            ):
                from ayaka.models.inkling2_dspark import Inkling2DSparkConfig, load_dspark_model
                from ayaka.speculative.dspark import DSparkProposer

                draft_config = Inkling2DSparkConfig.from_directory(engine_plan.directory)
                assert draft_config is not None  # noqa: S101  # the plan priced it
                draft = load_dspark_model(
                    engine_plan.directory,
                    draft_config,
                    ops=ops,
                    dtype=device.dtype,
                    device=device.device,
                )
                draft.attach_head(model.lm_head)
                draft_bytes = draft.device_bytes()
                proposer = DSparkProposer(
                    draft,
                    model.embed_input_ids,
                    block_size=draft_config.block_size,
                    windows=draft_config.windows,
                    target_layer_ids=draft_config.target_layer_ids,
                    target_runs=len(model.schedule),
                    hidden_size=draft_config.hidden_size,
                    device=device.device,
                )
                lookahead = min(spec_cfg.max_draft_tokens, draft_config.block_size - 1)
            elif any(name == "dspark" for name, _ in engine_plan.budget.skipped):
                logger.warning("speculative dspark disabled: insufficient memory in budget")
            else:
                logger.warning(
                    "speculative dspark disabled: only an Inkling 2 checkpoint with its "
                    "mtp.safetensors has this draft"
                )
        if proposer is not None:
            reason = proposer.supports(engine_plan.model_config)
            if reason is None and has_recurrent_state and not recurrent_verify_supported:
                reason = (
                    "the model has recurrent-state layers, which a draft window cannot undo "
                    "with this configuration"
                )
            if reason is not None:
                logger.warning("speculative %s disabled: %s", spec_cfg.method, reason)
                proposer = None
                lookahead = 0
            else:
                if lookahead == 0:
                    lookahead = spec_cfg.max_draft_tokens
                if spec_cfg.controller == "fixed":
                    controller = FixedController(
                        min(spec_cfg.fixed_k, lookahead),
                        confidence_threshold=spec_cfg.draft_confidence_threshold,
                    )
                elif spec_cfg.controller == "dspark_gdn":
                    controller = DSparkGDNController()
                else:
                    controller = CostAwareController(
                        max_k=lookahead,
                        min_gain=spec_cfg.min_gain,
                        ema=spec_cfg.ema,
                        confidence_threshold=spec_cfg.draft_confidence_threshold,
                    )
    return SpeculativeSetup(
        proposer=proposer, controller=controller, lookahead=lookahead, draft_bytes=draft_bytes
    )
