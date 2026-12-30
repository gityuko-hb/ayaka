"""Inkling 2 Loop against ``transformers``: one checkpoint on disk, two independent loaders."""

from __future__ import annotations

import json
import os
from typing import TYPE_CHECKING, Any

import pytest

torch: Any = pytest.importorskip("torch")
transformers: Any = pytest.importorskip("transformers")
pytest.importorskip(
    "transformers.models.inkling2_loop",
    reason="the installed transformers has no inkling2_loop; run with transformers 5.27.1",
)

from ayaka.configs.device import DeviceConfig  # noqa: E402
from ayaka.configs.model_source import ModelSourceConfig  # noqa: E402
from ayaka.model_loader.loader import load_model  # noqa: E402
from ayaka.multimodal.preprocess import preprocess_inkling2  # noqa: E402
from ayaka.utils.dtypes import DType  # noqa: E402
from inkling_reference import (  # noqa: E402
    GOLDEN,
    GREEDY_TOKENS,
    IMAGE,
    PROMPT,
    greedy,
    load_golden,
    load_reference,
    record,
    record_image,
)
from inkling_support import PagedRun, picture, prompt, write_checkpoint  # noqa: E402

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.integration

#: fp32 rounding, amplified by 16 layer runs over random weights. Moving the reference's embedding
#: by one unit in the last place moves its own last run by up to 4e-5.
TOLERANCE = 1e-4


@pytest.fixture(scope="module")
def directory(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return write_checkpoint(tmp_path_factory.mktemp("inkling"))


@pytest.fixture(scope="module")
def reference(directory: Path) -> Any:
    return load_reference(directory)


def _ours(directory: Path, dtype: DType = DType.FP32) -> Any:
    return load_model(ModelSourceConfig(str(directory)), DeviceConfig(device="cpu", dtype=dtype))


@pytest.fixture(scope="module")
def reference_with_images(directory: Path) -> Any:
    return load_reference(directory, images=True)


def _squares(model: Any, image: Any) -> tuple[Any, int, int]:
    return preprocess_inkling2(image, model.config.vision_spec)


def test_the_golden_values_are_the_reference(
    directory: Path, reference: Any, reference_with_images: Any
) -> None:
    squares, _, _ = _squares(_ours(directory), picture(*IMAGE))
    found = record(reference) | record_image(reference_with_images, squares)
    if os.environ.get("AYAKA_UPDATE_GOLDEN") == "1":
        GOLDEN.parent.mkdir(exist_ok=True)
        GOLDEN.write_text(json.dumps({"transformers": transformers.__version__} | found) + "\n")
        return
    golden = load_golden()
    assert found["experts"] == golden["experts"]
    assert found["greedy"] == golden["greedy"]
    for key in ("runs", "logits", "image_features", "image_logits"):
        torch.testing.assert_close(
            torch.tensor(found[key]), torch.tensor(golden[key]), rtol=TOLERANCE, atol=TOLERANCE
        )


def test_the_unpacked_experts_are_bit_identical(directory: Path, reference: Any) -> None:
    ours = _ours(directory)
    for layer in range(8):
        experts: Any = ours.get_submodule(f"layers.{layer}.mlp.experts")
        theirs = reference.model.layers[layer].mlp.experts
        for expert in range(6):
            stored = experts.gate_up.pieces(expert)
            rows = experts.gate_up.unpack(stored, expert)
            # The reference moves the interleaved gate and up rows apart.
            assert torch.equal(torch.cat((rows[::2], rows[1::2])), theirs.gate_up_proj[expert])
            down = experts.down.unpack(experts.down.pieces(expert), expert)
            assert torch.equal(down, theirs.down_proj[expert])


@pytest.mark.parametrize("chunk", [64, 8, 5, 1])
def test_every_layer_run_and_the_logits_match(directory: Path, reference: Any, chunk: int) -> None:
    ours = _ours(directory)
    tokens = prompt(64, seed=5)
    theirs_runs: list[Any] = []
    ours_runs: list[list[Any]] = [[] for _ in ours.schedule]
    calls = iter(range(10**9))
    hooks = [
        layer.register_forward_hook(lambda _m, _a, out: theirs_runs.append(out[0]))
        for layer in reference.model.layers
    ]
    hooks += [
        layer.register_forward_hook(
            lambda _m, _a, out: ours_runs[next(calls) % len(ours_runs)].append(out)
        )
        for layer in ours.layers
    ]
    with torch.no_grad():
        logits = reference(torch.tensor([tokens])).logits[0]
    hidden = PagedRun(ours).run(0, tokens, slot=1, chunk=chunk)
    for hook in hooks:
        hook.remove()

    assert len(theirs_runs) == len(ours_runs) == 16
    for run, theirs, mine in zip(ours.schedule, theirs_runs, ours_runs, strict=True):
        where = f"{run}: "
        torch.testing.assert_close(
            torch.cat(mine), theirs, rtol=TOLERANCE, atol=TOLERANCE, msg=lambda m, at=where: at + m
        )
    torch.testing.assert_close(ours.compute_logits(hidden), logits, rtol=TOLERANCE, atol=TOLERANCE)


def test_greedy_decoding_matches(directory: Path, reference: Any) -> None:
    ours = _ours(directory)
    run = PagedRun(ours)
    hidden = run.run(0, PROMPT, slot=1, chunk=7)
    found = [int(ours.compute_logits(hidden[-1:]).argmax())]
    while len(found) < GREEDY_TOKENS:
        [row] = run.step([(0, found[-1:])], decode=True)
        found.append(int(ours.compute_logits(row).argmax()))

    assert found == greedy(reference, PROMPT, GREEDY_TOKENS)


def test_bf16_is_as_close_to_fp32_as_the_reference_is(directory: Path, reference: Any) -> None:
    """Random weights amplify bf16 rounding until two correct runs disagree, so the measure is the
    first layer, where the error of one layer shows and nothing has amplified it yet."""
    rounded = load_reference(directory, dtype=torch.bfloat16)
    ours = _ours(directory, DType.BF16)
    seen: dict[str, Any] = {}

    def keep(name: str, *, batched: bool) -> Any:
        def hook(_module: Any, _args: Any, out: Any) -> None:
            seen.setdefault(name, (out[0] if batched else out).float())

        return hook

    hooks = [
        reference.model.layers[0].register_forward_hook(keep("fp32", batched=True)),
        rounded.model.layers[0].register_forward_hook(keep("theirs", batched=True)),
        ours.layers[0].register_forward_hook(keep("ours", batched=False)),
    ]
    with torch.no_grad():
        reference(torch.tensor([list(PROMPT)]))
        rounded(torch.tensor([list(PROMPT)]))
    PagedRun(ours).run(0, PROMPT, slot=1, chunk=41)
    for hook in hooks:
        hook.remove()

    scale = seen["fp32"].norm()
    theirs = float((seen["theirs"] - seen["fp32"]).norm() / scale)
    mine = float((seen["ours"] - seen["fp32"]).norm() / scale)
    assert mine < 0.02
    assert mine < 1.5 * theirs


def test_images_of_every_shape_give_the_same_features(
    directory: Path, reference_with_images: Any
) -> None:
    ours = _ours(directory)
    sizes = ((8, 8), (30, 17), (9, 41), (64, 64), (1, 1), (100, 7))
    images = [picture(width, height, seed=width) for width, height in sizes]
    cut = [_squares(ours, image) for image in images]
    with torch.no_grad():
        theirs = reference_with_images.model.get_image_features(
            torch.cat([squares for squares, _, _ in cut]),
            torch.tensor([[1, rows, cols] for _, rows, cols in cut]),
        ).pooler_output

    for mine, wanted in zip(ours.encode_images(images), theirs, strict=True):
        torch.testing.assert_close(mine, wanted, rtol=TOLERANCE, atol=TOLERANCE)
