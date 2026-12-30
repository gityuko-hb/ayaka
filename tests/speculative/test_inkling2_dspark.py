"""Inkling 2's own draft model: its numbers against the published formulas, then in the engine."""

from __future__ import annotations

import json
import logging
import math
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest

torch: Any = pytest.importorskip("torch")

from ayaka.configs.cache import CacheConfig  # noqa: E402
from ayaka.configs.device import DeviceConfig  # noqa: E402
from ayaka.configs.engine import EngineConfig  # noqa: E402
from ayaka.configs.model_source import ModelSourceConfig  # noqa: E402
from ayaka.configs.scheduler import SchedulerConfig  # noqa: E402
from ayaka.configs.speculative import SpeculativeConfig  # noqa: E402
from ayaka.core.errors import ModelLoadError  # noqa: E402
from ayaka.core.params import SamplingParams  # noqa: E402
from ayaka.core.types import RequestId  # noqa: E402
from ayaka.engine.llm import LLM  # noqa: E402
from ayaka.model_loader.loader import load_model  # noqa: E402
from ayaka.models.inkling2_dspark import (  # noqa: E402
    Inkling2DSparkConfig,
    describe_dspark_bytes,
    describe_dspark_kv_bytes_per_token,
    load_dspark_model,
)
from ayaka.ops.backend import load_backend  # noqa: E402
from ayaka.speculative.dspark import DSparkProposer  # noqa: E402
from ayaka.utils.dtypes import DType  # noqa: E402
from inkling_support import (  # noqa: E402
    DRAFT_CONFIG,
    add_draft,
    alone,
    prompt,
    write_text_checkpoint,
)
from tiny_model import tiny_tokenizer  # noqa: E402

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit

HIDDEN, DIM, BLOCK = DRAFT_CONFIG["hidden_size"], DRAFT_CONFIG["head_dim"], 5
WINDOW, RANK, EPS = DRAFT_CONFIG["sliding_window_size"], DRAFT_CONFIG["markov_rank"], 1e-6
NEW_TOKENS = 16
PROMPTS = tuple(tuple(32 + token for token in prompt(n, vocab=95, seed=n)) for n in (1, 7, 20, 33))


@pytest.fixture(scope="module")
def directory(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = write_text_checkpoint(tmp_path_factory.mktemp("inkling-dspark"))
    add_draft(path)
    return path


def _norm(x: Any, weight: Any) -> Any:
    return x / torch.sqrt((x * x).mean(-1, keepdim=True) + EPS) * weight


def _rotate(x: Any, position: int) -> Any:
    """Rotary embedding of one ``[dim]`` vector, first half against second half."""
    half = DIM // 2
    out = x.clone()
    for i in range(half):
        angle = position / DRAFT_CONFIG["rope_theta"] ** (2 * i / DIM)
        a, b = x[i], x[half + i]
        out[i] = a * math.cos(angle) - b * math.sin(angle)
        out[half + i] = b * math.cos(angle) + a * math.sin(angle)
    return out


def _reference(t: dict[str, Any], head: Any, anchor: Any, token: int, features: Any) -> list[int]:
    """The published computation in fp32, one row, head and token at a time, with no cache."""
    t = {name: tensor.float() for name, tensor in t.items()}
    length = len(features)
    fused = torch.softmax(t["fuse_weight"], dim=-1)
    taps = features.view(length, 4, HIDDEN)

    def mix(row: int, norm: str) -> Any:
        return _norm(sum(fused[row, i] * taps[:, i] for i in range(4)), t[norm])

    x = torch.stack([anchor] + [t["mask_embed"]] * (BLOCK - 1))
    heads, kv_heads = DRAFT_CONFIG["num_attention_heads"], DRAFT_CONFIG["num_key_value_heads"]
    for layer in range(DRAFT_CONFIG["num_hidden_layers"]):
        p = f"layers.{layer}"
        a = f"{p}.self_attn"
        first = max(0, length - WINDOW) if layer in DRAFT_CONFIG["local_layer_ids"] else 0
        context = mix(layer, f"{p}.dflare_norm.weight")
        y = _norm(x, t[f"{p}.input_layernorm.weight"])
        attended = torch.zeros(BLOCK, heads * DIM)
        for h in range(heads):
            g = h * kv_heads // heads
            mine, theirs = slice(h * DIM, (h + 1) * DIM), slice(g * DIM, (g + 1) * DIM)
            keys, values = [], []
            for j in range(first, length):
                k = (t[f"{a}.k_proj_ctx.weight"] @ context[j])[theirs]
                keys.append(_rotate(_norm(k, t[f"{a}.k_norm_ctx.weight"]), j))
                values.append((t[f"{a}.v_proj_ctx.weight"] @ context[j])[theirs])
            for j in range(BLOCK):
                k = (t[f"{a}.k_proj.weight"] @ y[j])[theirs]
                keys.append(_rotate(_norm(k, t[f"{a}.k_norm.weight"]), length + j))
                values.append((t[f"{a}.v_proj.weight"] @ y[j])[theirs])
            for j in range(BLOCK):
                q = _norm((t[f"{a}.q_proj.weight"] @ y[j])[mine], t[f"{a}.q_norm.weight"])
                scores = torch.stack(keys) @ _rotate(q, length + j) / math.sqrt(DIM)
                attended[j, mine] = torch.softmax(scores, dim=0) @ torch.stack(values)
        x = x + attended @ t[f"{a}.o_proj.weight"].T
        y = _norm(x, t[f"{p}.post_attention_layernorm.weight"])
        gate = torch.nn.functional.silu(y @ t[f"{p}.mlp.gate_proj.weight"].T)
        x = x + (gate * (y @ t[f"{p}.mlp.up_proj.weight"].T)) @ t[f"{p}.mlp.down_proj.weight"].T
    hidden = _norm(x, t["norm.weight"])

    m = "markov_head"
    summary = mix(-1, f"{m}.dflare_norm.weight")[-1]
    state, drafts = torch.zeros(RANK), []
    for row in range(1, BLOCK):
        seen = torch.cat((state, t[f"{m}.markov_w1.weight"][token], hidden[row], summary))
        raw = t[f"{m}.rnn_proj.weight"] @ seen + t[f"{m}.rnn_proj.bias"]
        gate, candidate, out = raw.split(RANK)
        gate = torch.sigmoid(gate)
        state = gate * state + (1 - gate) * torch.tanh(candidate)
        bias = t[f"{m}.hidden_out.weight"] @ torch.tanh(out) + t[f"{m}.hidden_out.bias"]
        token = int((head @ (hidden[row] + bias)).argmax())
        drafts.append(token)
    return drafts


def _draft(directory: Path) -> tuple[Any, Any]:
    config = Inkling2DSparkConfig.from_directory(directory)
    assert config is not None
    ops = load_backend(["torch"], device="cpu", dtype=DType.FP32)
    return config, load_dspark_model(directory, config, ops=ops, dtype=DType.FP32, device="cpu")


@pytest.mark.parametrize("length", [1, 5, 6, 7, 19])
def test_the_drafts_are_those_of_the_published_formulas(directory: Path, length: int) -> None:
    """The proposer takes the context in uneven pieces; the reference reads it whole."""
    config, model = _draft(directory)
    torch.manual_seed(length)
    head, table = torch.randn(300, HIDDEN), torch.randn(300, HIDDEN)
    model.attach_head(head)
    proposer = DSparkProposer(
        model,
        lambda ids: table[ids],
        block_size=config.block_size,
        windows=config.windows,
        target_layer_ids=config.target_layer_ids,
        target_runs=16,
        hidden_size=HIDDEN,
        device="cpu",
    )
    request, features = RequestId("r"), torch.randn(length, 4 * HIDDEN)
    proposer.on_admit(request, [1])
    assert proposer.propose(request, 4).tokens == ()
    prefill = max(1, length - 4)
    proposer.observe_features([request], [0], [prefill], [(7,)], features[:prefill])
    at = prefill
    while at < length:
        # Four rows, of which the first ``kept`` were accepted: the others must leave no trace.
        kept = min(1 + at % 3, length - at)
        rows = torch.cat((features[at : at + kept], torch.full((4 - kept, 4 * HIDDEN), 1e3)))
        proposer.observe_features([request], [at], [4], [tuple(range(7, 7 + kept))], rows)
        at += kept
    last = proposer._requests[request].last
    assert last is not None

    tensors = add_draft(directory)
    expected = _reference(tensors, head, table[last], last, features)
    assert list(proposer.propose(request, 8).tokens) == expected
    assert list(proposer.propose(request, 2).tokens) == expected[:2]
    proposer.release(request)
    assert proposer.propose(request, 4).tokens == ()


def test_the_plan_prices_what_is_loaded(directory: Path) -> None:
    config, model = _draft(directory)
    model.attach_head(torch.randn(300, HIDDEN))
    rotary = sum(b.nbytes for n, b in model.named_buffers() if "fold" not in n)
    planned = describe_dspark_bytes(config, head_rows=300, dtype=DType.FP32)
    assert planned == model.device_bytes() - rotary
    assert describe_dspark_kv_bytes_per_token(config, dtype=DType.BF16) == 3 * 2 * 2 * 8 * 2


def test_another_kind_of_draft_is_refused(tmp_path: Path) -> None:
    path = write_text_checkpoint(tmp_path)
    assert Inkling2DSparkConfig.from_directory(path) is None
    add_draft(path)
    document = json.loads((path / "config.json").read_text(encoding="utf-8"))
    document["mtp_config"]["markov_head_type"] = "plain"
    (path / "config.json").write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ModelLoadError, match="markov_head_type"):
        Inkling2DSparkConfig.from_directory(path)


def _config(directory: Path, **changes: Any) -> EngineConfig:
    base = EngineConfig(
        source=ModelSourceConfig(str(directory)),
        device=DeviceConfig(device="cpu", dtype=DType.FP32),
        cache=CacheConfig(block_size=4, num_blocks=200, kv_reserve_tokens=128),
        scheduler=SchedulerConfig(max_running=4, max_tokens_per_step=64),
        speculative=SpeculativeConfig(enabled=True, method="dspark", controller="fixed"),
    )
    return replace(base, **changes)


@pytest.mark.parametrize("chunk", [5, 64])
def test_drafting_changes_no_token(directory: Path, chunk: int) -> None:
    model = load_model(
        ModelSourceConfig(str(directory)), DeviceConfig(device="cpu", dtype=DType.FP32)
    )
    expected = [alone(model, tokens, NEW_TOKENS) for tokens in PROMPTS]
    scheduler = SchedulerConfig(max_running=4, max_tokens_per_step=max(chunk, 20))
    with LLM.from_config(
        _config(directory, scheduler=scheduler), tokenizer=tiny_tokenizer()
    ) as llm:
        assert isinstance(llm.engine.runner.proposer, DSparkProposer)
        greedy = SamplingParams(temperature=0.0, max_tokens=NEW_TOKENS, ignore_eos=True)
        outputs = llm.generate(list(PROMPTS), greedy)
        assert isinstance(outputs, list)
        assert [list(o.outputs[0].token_ids) for o in outputs] == expected
        assert isinstance(llm.engine.runner.proposer, DSparkProposer)  # it did not fail on the way
        llm.engine.kv.check_integrity()


def test_a_checkpoint_without_the_draft_says_so(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = write_text_checkpoint(tmp_path)
    with (
        caplog.at_level(logging.WARNING),
        LLM.from_config(_config(path), tokenizer=tiny_tokenizer()) as llm,
    ):
        assert llm.engine.runner.proposer is None
    assert "speculative dspark disabled" in caplog.text
