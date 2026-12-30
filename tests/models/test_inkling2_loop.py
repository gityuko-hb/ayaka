"""Inkling 2 Loop: golden values of the reference, shared weights, and caches that never mix."""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Any

import pytest

torch: Any = pytest.importorskip("torch")
from torch.utils._python_dispatch import TorchDispatchMode  # noqa: E402

from ayaka.configs.device import DeviceConfig  # noqa: E402
from ayaka.configs.model import ModelConfig  # noqa: E402
from ayaka.configs.model_source import ModelSourceConfig  # noqa: E402
from ayaka.core.errors import ModelLoadError  # noqa: E402
from ayaka.core.types import KVLayoutKind  # noqa: E402
from ayaka.layers.context import StateCheckpointCapture  # noqa: E402
from ayaka.model_loader.loader import load_model  # noqa: E402
from ayaka.models._inkling_moe import InklingExperts  # noqa: E402
from ayaka.models.inkling2_loop import Inkling2LoopForConditionalGeneration  # noqa: E402
from ayaka.models.registry import resolve_model  # noqa: E402
from ayaka.multimodal.preprocess import image_token_count  # noqa: E402
from ayaka.ops.backend import load_backend  # noqa: E402
from ayaka.ops.backends.torch import relative_attention  # noqa: E402
from ayaka.utils.dtypes import DType  # noqa: E402
from ayaka.weights.modelopt import MXFP8, NVFP4, precision_from_names  # noqa: E402
from ayaka.weights.quant import read_quant_format  # noqa: E402
from ayaka.weights.quant_plan import ModuleQuantRule, QuantPlan  # noqa: E402
from inkling_official import (  # noqa: E402
    OFFICIAL_CONFIG,
    OFFICIAL_TOTAL_SIZE,
    official_expert_names,
)
from inkling_reference import (  # noqa: E402
    GREEDY_TOKENS,
    IMAGE,
    PROMPT,
    ROWS,
    image_prompt,
    load_golden,
)
from inkling_support import (  # noqa: E402
    PagedRun,
    picture,
    prompt,
    tiny_config,
    tiny_tensors,
    write_checkpoint,
)

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit

#: Two ways to run the same rows differ by float32 rounding only (16 looped passes).
TOLERANCE = 2e-4


def _load(directory: Path, dtype: DType = DType.FP32) -> Any:
    return load_model(ModelSourceConfig(str(directory)), DeviceConfig(device="cpu", dtype=dtype))


@pytest.fixture(scope="module")
def directory(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return write_checkpoint(tmp_path_factory.mktemp("inkling"))


@pytest.fixture(scope="module")
def model(directory: Path) -> Any:
    return _load(directory)


class _HostReads(TorchDispatchMode):
    """Collects the operations of a block whose result, or its shape, comes from a value."""

    _OPS = frozenset(
        {
            "aten::_local_scalar_dense",
            "aten::bincount",
            "aten::equal",
            "aten::masked_select",
            "aten::nonzero",
            "aten::unique_consecutive",
            "aten::_unique2",
        }
    )

    def __init__(self) -> None:
        super().__init__()
        self.seen: set[str] = set()

    def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
        del types
        name = func._schema.name
        boolean = name in {"aten::index", "aten::index_put_"} and any(
            index is not None and index.dtype == torch.bool for index in args[1]
        )
        if name in self._OPS or boolean:
            self.seen.add(name)
        return func(*args, **(kwargs or {}))


def _close(found: Any, wanted: Any) -> None:
    torch.testing.assert_close(found, wanted, rtol=TOLERANCE, atol=TOLERANCE)


def _official_model() -> Any:
    config = ModelConfig.from_hf_config(OFFICIAL_CONFIG)
    mapping = Inkling2LoopForConditionalGeneration.weight_mapping(config)
    rules = tuple(
        ModuleQuantRule(re.escape(str(mapping.target(name)).removesuffix(".weight")), fmt)
        for name, fmt in precision_from_names(official_expert_names()).items()
    )
    return Inkling2LoopForConditionalGeneration(
        config,
        ops=load_backend(["torch"], device="cpu", dtype=DType.BF16),
        dtype=DType.BF16,
        device="meta",
        quant=read_quant_format(OFFICIAL_CONFIG),
        quant_plan=QuantPlan(None, rules),
    )


class TestPublishedModel:
    """The full-size model on the meta device."""

    def test_registry_resolves_the_architecture(self) -> None:
        name = "Inkling2LoopForConditionalGeneration"
        assert resolve_model(name) is Inkling2LoopForConditionalGeneration

    def test_every_byte_of_the_published_file_is_accounted_for(self) -> None:
        model = _official_model()
        text = sum(spec.dtype.nbytes(spec.numel) for spec in model.checkpoint_specs())

        # 318,256,128 bf16 parameters, as transformers' Inkling2VisionModel has.
        assert model.vision_weight_bytes() == 636_512_256
        assert text + model.vision_weight_bytes() == OFFICIAL_TOTAL_SIZE

    def test_weights_are_counted_once_and_caches_per_run(self) -> None:
        model = _official_model()
        experts = [m for m in model.modules() if type(m).__name__ == "InklingExperts"]
        [group] = model.kv_specs(block_size=16, layout=KVLayoutKind.NHD)
        state = model.state_spec()

        assert len(model.layers) == len(experts) == 24
        assert len(model.schedule) == 48
        assert [m.gate_up.format for m in experts] == [NVFP4] * 20 + [MXFP8] * 4
        # Full attention: layers 5 and 23 once, 11 and 17 in every pass.
        assert group.layer_ids == (5, 11, 17, 23, 29, 35, 41, 47)
        assert group.spec.bytes_per_token() == 8 * 2 * 8 * 128 * 2
        assert group.spec.window is None
        # The other 40 runs keep 1024 tokens each, whatever the context; all 48 have convolutions.
        assert state.spec.num_matrix_layers == 40
        assert sorted(state.layer_ids) == list(range(48))
        assert state.spec.ssm_bytes_per_slot() == 40 * 1024 * 2 * 8 * 128 * 2
        assert state.spec.conv_bytes_per_slot() == 48 * (2 * 1024 + 2 * 2304) * 3 * 2


class TestGolden:
    """What ``transformers`` computed for the same checkpoint; see ``inkling_reference``."""

    def test_layer_runs_routing_and_logits(self, model: Any) -> None:
        golden = load_golden()
        runs: list[Any] = []
        routes: list[Any] = []
        hooks = [
            layer.register_forward_hook(lambda _m, _a, out: runs.append(out))
            for layer in model.layers
        ]
        hooks += [
            layer.mlp.experts.register_forward_pre_hook(lambda _m, args: routes.append(args[1]))
            for layer in model.layers
        ]
        hidden = PagedRun(model).run(0, PROMPT, slot=1, chunk=len(PROMPT))
        for hook in hooks:
            hook.remove()

        rows = list(ROWS)
        assert len(runs) == len(golden["runs"]) == 16
        for mine, theirs in zip(runs, golden["runs"], strict=True):
            _close(mine[rows, :6], torch.tensor(theirs))
        found = [torch.sort(ids[rows].long(), dim=-1).values.tolist() for ids in routes]
        assert found == golden["experts"]
        _close(model.compute_logits(hidden[rows]), torch.tensor(golden["logits"]))

    def test_greedy_decoding(self, model: Any) -> None:
        run = PagedRun(model)
        hidden = run.run(0, PROMPT, slot=1, chunk=9)
        found = [int(model.compute_logits(hidden[-1:]).argmax())]
        while len(found) < GREEDY_TOKENS:
            [row] = run.step([(0, found[-1:])], decode=True)
            found.append(int(model.compute_logits(row).argmax()))

        assert found == load_golden()["greedy"]


class TestImages:
    def test_features_and_logits_match_the_reference(self, model: Any) -> None:
        golden = load_golden()
        tokens, rows, cols = image_prompt()
        assert image_token_count(IMAGE[1], IMAGE[0], model.config.vision_spec) == (
            rows * cols,
            (1, 2 * rows, 2 * cols),
        )
        [features] = model.encode_images([picture(*IMAGE)])
        _close(features[:, :8], torch.tensor(golden["image_features"]))

        embeds = model.embed_input_ids(torch.tensor(tokens)).clone()
        embeds[5 : 5 + rows * cols] = features
        run = PagedRun(model)
        run.admit(0, 1)
        [hidden] = run.step([(0, tokens)], embeds=embeds)
        _close(model.compute_logits(hidden[[5, -7, -1]]), torch.tensor(golden["image_logits"]))

    def test_the_tower_can_wait_on_disk(self, directory: Path) -> None:
        device = DeviceConfig(device="cpu", dtype=DType.FP32, vision_load="lazy")
        model = load_model(ModelSourceConfig(str(directory)), device)
        assert model.has_vision_tower()
        assert not model.vision_loaded()
        eager = _load(directory)
        assert eager.vision_loaded()

        [lazy], [loaded] = (m.encode_images([picture(9, 9)]) for m in (model, eager))
        assert torch.equal(lazy, loaded)
        assert not model.vision_loaded()

    def test_a_missing_vision_tensor_is_named(self, tmp_path: Path) -> None:
        config = tiny_config()
        config["vision_config"]["num_hidden_layers"] = 3
        write_checkpoint(tmp_path, config=tiny_config())
        (tmp_path / "config.json").write_text(json.dumps(config))
        with pytest.raises(ModelLoadError, match=r"missing 1\d tensors: backbone\.layers\.2"):
            _load(tmp_path)

    def test_a_config_without_a_tower_is_a_text_model(self, tmp_path: Path) -> None:
        config = tiny_config()
        write_checkpoint(tmp_path, config=config)
        del config["vision_config"]
        (tmp_path / "config.json").write_text(json.dumps(config))
        model = _load(tmp_path)
        assert model.config.vision_spec is None
        assert not model.has_vision_tower()


class TestCaches:
    @pytest.mark.parametrize("chunk", [1, 3, 7, 8, 9, 16])
    def test_a_prompt_cut_anywhere_gives_the_same_states(self, model: Any, chunk: int) -> None:
        tokens = prompt(50, seed=2)
        whole = PagedRun(model).run(0, tokens, slot=1, chunk=50)

        _close(PagedRun(model).run(0, tokens, slot=1, chunk=chunk), whole)

    @pytest.mark.parametrize("length", [1, 2, 3, 7, 8, 9, 40])
    def test_decoding_matches_a_full_forward(self, model: Any, length: int) -> None:
        tokens = prompt(length + 20, seed=3)
        whole = PagedRun(model).run(0, tokens, slot=1, chunk=len(tokens))
        run = PagedRun(model)
        parts = [run.run(0, tokens[:length], slot=1, chunk=length)]
        parts += [run.step([(0, [token])], decode=True)[0] for token in tokens[length:]]

        _close(torch.cat(parts), whole)

    def test_batched_requests_do_not_see_each_other(self, model: Any) -> None:
        sequences = {request: prompt(n, seed=n) for request, n in enumerate((21, 5, 34))}
        alone = {r: PagedRun(model).run(r, t, slot=1, chunk=len(t)) for r, t in sequences.items()}
        run = PagedRun(model)
        for request, slot in ((0, 3), (1, 1), (2, 2)):
            run.admit(request, slot)
        done = {request: [] for request in sequences}
        # Ragged prefill steps until only four tokens of each are left, then joint decode steps.
        cuts = {0: (10, 7), 1: (1, 0), 2: (13, 17)}
        for step in range(2):
            batch = []
            for request, tokens in sequences.items():
                start = sum(cuts[request][:step])
                batch.append((request, tokens[start : start + cuts[request][step]]))
            for (request, _), hidden in zip(batch, run.step(batch), strict=True):
                done[request].append(hidden)
        for back in range(4, 0, -1):
            batch = [(request, [tokens[-back]]) for request, tokens in sequences.items()]
            for (request, _), hidden in zip(batch, run.step(batch, decode=True), strict=True):
                done[request].append(hidden)

        for request in sequences:
            _close(torch.cat(done[request]), alone[request])

    def test_a_reused_slot_remembers_nothing(self, model: Any) -> None:
        tokens = prompt(30, seed=4)
        fresh = PagedRun(model).run(0, tokens, slot=1, chunk=30)
        run = PagedRun(model)
        run.run(0, prompt(45, seed=9), slot=1, chunk=11)

        _close(run.run(1, tokens, slot=1, chunk=30), fresh)

    def test_every_run_owns_its_state(self, model: Any) -> None:
        """No two runs of a layer share a tensor, and after a prompt no two hold the same values."""
        run = PagedRun(model)
        run.run(0, prompt(20), slot=1, chunk=20)
        for layer in range(2, 6):
            ids = [step.cache_id for step in model.schedule if step.layer_id == layer]
            assert len(ids) == 3
            states = [run.states.buffers(i) for i in ids]
            assert len({s.conv_state.data_ptr() for s in states}) == 3
            caches = [s.conv_state[1] for s in states]
            if layer % 2:
                caches += [run.pool.layer_tensors(i)[0] for i in ids]
            else:
                caches += [s.ssm_state[1] for s in states]
            for first, second in ((0, 1), (0, 2), (1, 2), (3, 4), (3, 5), (4, 5)):
                assert not torch.equal(caches[first], caches[second])

    def test_changing_one_run_changes_only_what_follows_it(self, model: Any) -> None:
        """Damage the state of pass 1: passes 1 and 2 notice, the prelude and pass 0 do not."""

        def decode(damage: int | None) -> list[Any]:
            run = PagedRun(model)
            run.run(0, prompt(20), slot=1, chunk=20)
            if damage is not None:
                run.states.buffers(damage).conv_state[1] += 1.0
            seen: list[Any] = []
            hooks = [
                layer.register_forward_hook(lambda _m, _a, out: seen.append(out))
                for layer in model.layers
            ]
            run.step([(0, [5])], decode=True)
            for hook in hooks:
                hook.remove()
            return seen

        target = next(step for step in model.schedule if (step.layer_id, step.pass_id) == (2, 1))
        clean, damaged = decode(None), decode(target.cache_id)

        for step, one, other in zip(model.schedule, clean, damaged, strict=True):
            assert torch.equal(one, other) == (step.execution_id < target.execution_id)

    def test_a_decode_graph_would_compute_the_same_without_reading_the_device(
        self, model: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The code a CUDA graph captures, on its padded fixed-shape inputs, run on a CPU.

        Whether a capture works on a GPU is for a GPU test; this one shows that nothing in the
        step reads a value back to the host or makes a tensor whose shape depends on one.
        """
        run = PagedRun(model)
        for request, slot, length in ((0, 3, 21), (1, 1, 6)):
            run.run(request, prompt(length, seed=length), slot=slot, chunk=length)
        twin = PagedRun(model)
        for request, slot, length in ((0, 2, 21), (1, 4, 6)):
            twin.run(request, prompt(length, seed=length), slot=slot, chunk=length)
        eager = [twin.step([(0, [t]), (1, [t + 1])], decode=True) for t in range(3)]

        monkeypatch.setattr(relative_attention, "capturing", lambda _tensor: True)
        monkeypatch.setattr(InklingExperts, "forward", InklingExperts.gathered)
        guard, forward = _HostReads(), model.forward

        def guarded(*args: Any) -> Any:
            with guard:
                return forward(*args)

        monkeypatch.setattr(model, "forward", guarded)
        found = [run.step([(0, [t]), (1, [t + 1])], decode=True, bucket=4) for t in range(3)]

        assert guard.seen == set()
        for mine, wanted in zip(found, eager, strict=True):
            _close(torch.cat(mine), torch.cat(wanted))

    def test_a_snapshot_inside_a_chunk_resumes_exactly(self, model: Any) -> None:
        tokens = prompt(44, seed=6)
        whole = PagedRun(model).run(0, tokens, slot=1, chunk=44)
        run = PagedRun(model)
        run.run(0, tokens[:10], slot=1, chunk=10)
        capture = StateCheckpointCapture(boundaries=(((2, b"a"), (18, b"b")),), snapshots={})
        run.step([(0, tokens[10:36])], capture=capture)

        # Another slot, restored to position 28 = 10 + 18, over the same paged blocks.
        group = run.states.group
        matrix = group.layer_ids[: group.spec.num_matrix_layers]
        restored = (
            torch.stack([capture.snapshots[(layer, b"b")][0] for layer in matrix]),
            torch.stack([capture.snapshots[(layer, b"b")][1] for layer in group.layer_ids]),
        )
        run.states.restore_slot(3, restored)
        run.slots[0], run._lengths[0] = 3, 28
        resumed = run.step([(0, tokens[28:])])[0]

        _close(resumed, whole[28:])


class TestWeights:
    def test_looped_layers_are_one_module(self, model: Any) -> None:
        calls: dict[int, int] = {}
        hooks = [
            layer.register_forward_hook(
                lambda module, _a, _o: calls.update({id(module): calls.get(id(module), 0) + 1})
            )
            for layer in model.layers
        ]
        PagedRun(model).run(0, prompt(3), slot=1, chunk=3)
        for hook in hooks:
            hook.remove()

        assert [calls[id(layer)] for layer in model.layers] == [1, 1, 3, 3, 3, 3, 1, 1]
        storages = [p.data_ptr() for p in model.parameters()]
        assert len(set(storages)) == len(storages)

    def test_experts_stay_packed(self, model: Any) -> None:
        experts = model.get_submodule("layers.0.mlp.experts")
        assert experts.gate_up.weight.dtype == torch.uint8
        assert experts.gate_up.weight.shape == (6, 64, 16)
        assert model.get_submodule("layers.7.mlp.experts").down.weight.dtype == torch.float8_e4m3fn

    def test_the_fixed_shape_path_computes_the_same_experts(self, model: Any) -> None:
        for layer in (0, 7):
            moe = model.get_submodule(f"layers.{layer}.mlp")
            x = torch.randn(9, 32, generator=torch.Generator().manual_seed(layer))
            _, ids, weights = moe.route(x)

            torch.testing.assert_close(
                moe.experts.gathered(x, ids, weights), moe.experts(x, ids, weights)
            )

    def test_the_bias_chooses_experts_but_does_not_weigh_them(self, directory: Path) -> None:
        model = _load(directory)
        moe = model.get_submodule("layers.0.mlp")
        x = torch.randn(5, 32, generator=torch.Generator().manual_seed(0))
        moe.gate_bias.zero_()
        moe.gate_bias[4] = 10.0
        logits, ids, weights = moe.route(x)

        assert bool((ids[:, 0] == 4).all())
        chosen = torch.sigmoid(logits).gather(1, ids)
        torch.testing.assert_close(weights, 8.0 * chosen / chosen.sum(-1, keepdim=True))

    def test_logits_are_softcapped_float32_of_the_real_vocabulary(self, model: Any) -> None:
        logits = model.compute_logits(1e4 * torch.ones(2, 32))
        assert logits.shape == (2, 64)
        assert logits.dtype == torch.float32
        assert float(logits.abs().max()) <= 30.0

    def test_bf16_stays_finite(self, directory: Path) -> None:
        model = _load(directory, DType.BF16)
        hidden = PagedRun(model).run(0, prompt(30), slot=1, chunk=8)
        assert hidden.dtype == torch.bfloat16
        assert bool(torch.isfinite(model.compute_logits(hidden)).all())


class TestLoading:
    def _refused(self, tmp_path: Path, message: str, **write: Any) -> None:
        write_checkpoint(tmp_path, **write)
        with pytest.raises(ModelLoadError, match=message):
            _load(tmp_path)

    def test_a_missing_scale_is_named(self, tmp_path: Path) -> None:
        tensors = tiny_tensors(tiny_config())
        del tensors["model.llm.layers.0.mlp.experts.w2_weight_outer_scale_denominator"]
        self._refused(tmp_path, r"layers\.0\.mlp\.experts\.down\.denominator", tensors=tensors)

    def test_a_tensor_nobody_claims_is_an_error(self, tmp_path: Path) -> None:
        tensors = tiny_tensors(tiny_config())
        tensors["model.llm.layers.0.mystery.weight"] = torch.zeros(1)
        self._refused(tmp_path, r"mystery", tensors=tensors)

    def test_a_wrong_shape_is_an_error(self, tmp_path: Path) -> None:
        tensors = tiny_tensors(tiny_config())
        name = "model.llm.layers.0.mlp.experts.w13_weight_scale"
        tensors[name] = tensors[name][:, :, :1].contiguous()
        self._refused(tmp_path, r"gate_up\.scale", tensors=tensors)

    def test_a_precision_list_that_disagrees_with_the_header(self, tmp_path: Path) -> None:
        tensors = tiny_tensors(tiny_config())
        name = "model.llm.layers.0.mlp.experts.w13_weight"
        del tensors[f"{name}_amax"]
        self._refused(tmp_path, "1 tensors are not stored in the precision", tensors=tensors)

    def test_corrupt_scales(self, tmp_path: Path) -> None:
        tensors = tiny_tensors(tiny_config())
        name = "model.llm.layers.6.mlp.experts.w2_weight_scale"
        tensors[name][0, 0, 0] = 255
        self._refused(tmp_path, r"layers\.6\.mlp\.experts\.w2_weight: corrupt", tensors=tensors)

    def test_the_header_is_enough_without_the_precision_list(
        self, directory: Path, tmp_path: Path
    ) -> None:
        write_checkpoint(tmp_path)
        (tmp_path / "hf_quant_config.json").unlink()
        want = PagedRun(_load(directory)).run(0, prompt(5), slot=1, chunk=5)
        assert torch.equal(PagedRun(_load(tmp_path)).run(0, prompt(5), slot=1, chunk=5), want)

    def test_fp16_is_refused(self, directory: Path) -> None:
        with pytest.raises(ModelLoadError, match="bf16 or fp32"):
            _load(directory, DType.FP16)

    def test_sealkv_is_supported_for_full_attention_runs(self, model: Any) -> None:
        from dataclasses import replace

        from ayaka.models.inkling2_loop import Inkling2LoopForConditionalGeneration
        from ayaka.ops.backend import load_backend

        # Tiny fixture has head_dim=8, so KVSpec's standard head-dim check rejects it,
        # while a head_dim=64 Inkling 2 model builds a valid SealKV group for full runs.
        with pytest.raises(ValueError, match="requires head_dim in"):
            model.kv_specs(block_size=16, layout=KVLayoutKind.NHD, codec="sealkv_k4v4")
        cfg64 = replace(model.config, head_dim=64)
        ops = load_backend(["torch"], device="cpu", dtype=DType.FP32)
        m64 = Inkling2LoopForConditionalGeneration(cfg64, ops=ops, dtype=DType.FP32, device="meta")
        (group,) = m64.kv_specs(block_size=16, layout=KVLayoutKind.NHD, codec="sealkv_k4v4")
        assert group.spec.codec == "sealkv_k4v4"
        assert group.spec.head_dim == 64
        expected_runs = tuple(
            sorted(
                run.cache_id
                for run in m64.schedule
                if m64.config.layer_types[run.layer_id] == "full_attention"
            )
        )
        assert group.layer_ids == expected_runs

    def test_write_rows_drops_padded_lm_head_stripes(self, directory: Path) -> None:
        """F13: multi-stripe streaming of padded lm_head must drop trailing padding rows."""
        model = _load(directory)
        vocab = int(model.config.vocab_size)
        padded = int(model.inkling.padded_vocab_size)
        hidden = int(model.config.hidden_size)
        assert padded > vocab
        full = torch.randn(padded, hidden, dtype=model.lm_head.dtype)
        model.lm_head.zero_()
        # Three stripes: entirely valid, straddling vocab boundary, entirely padded.
        cut_a = vocab // 2
        cut_b = vocab + max(1, (padded - vocab) // 2)
        model.write_rows("lm_head", 0, full[:cut_a])
        model.write_rows("lm_head", cut_a, full[cut_a:cut_b])
        model.write_rows("lm_head", cut_b, full[cut_b:])
        assert torch.equal(model.lm_head, full[:vocab])
