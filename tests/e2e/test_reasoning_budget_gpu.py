"""GPU end-to-end verification of reasoning effort token budgets."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import pytest

from ayaka.core.params import SamplingParams
from ayaka.core.reasoning import ReasoningBudget
from ayaka.core.request import GenerateRequest
from ayaka.core.types import RequestId

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.gpu


def test_reasoning_budget_gpu_closes_think_block_across_levels(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        if os.environ.get("AYAKA_REQUIRE_GPU") == "1":
            pytest.fail("AYAKA_REQUIRE_GPU=1 set, but CUDA is unavailable")
        pytest.skip("CUDA GPU unavailable")

    from ayaka.configs.device import DeviceConfig
    from ayaka.configs.engine import EngineConfig
    from ayaka.configs.model_source import ModelSourceConfig
    from ayaka.engine.llm import LLM
    from ayaka.utils.dtypes import DType
    from tiny_model import tiny_tokenizer, write_tiny_gpt2

    checkpoint = write_tiny_gpt2(tmp_path / "tiny-gpt2-gpu")
    engine_cfg = EngineConfig(
        source=ModelSourceConfig(model=str(checkpoint.directory)),
        device=DeviceConfig(device="cuda", dtype=DType.FP16),
    )
    close_seq = (33, 34)
    with LLM.from_config(engine_cfg, tokenizer=tiny_tokenizer()) as llm:
        for level, budget_tokens in (("minimal", 1), ("low", 2), ("medium", 4), ("high", 6)):
            req = GenerateRequest(
                request_id=RequestId(f"gpu-budget-{level}"),
                prompt=(65, 66, 67),
                sampling=SamplingParams(temperature=0.0, max_tokens=budget_tokens + 4),
                reasoning_budget=ReasoningBudget(
                    max_reasoning_tokens=budget_tokens,
                    close_token_ids=close_seq,
                    starts_inside=True,
                ),
            )
            outputs = llm.generate([req])
            assert isinstance(outputs, list)
            tokens = outputs[0].outputs[0].token_ids
            assert any(
                tokens[i : i + len(close_seq)] == close_seq
                for i in range(len(tokens) - len(close_seq) + 1)
            ), f"reasoning close marker missing for level={level}: {tokens}"
