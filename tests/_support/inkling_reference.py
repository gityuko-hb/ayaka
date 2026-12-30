"""The tiny Inkling 2 checkpoint in ``transformers``, and the golden values it gave.

``transformers`` has ``inkling2_loop`` since a release newer than the one ``uv.lock`` pins, so the
unit tests compare with values recorded from the release named in the fixture, and the integration
test compares with the live module where one is installed::

    uv run --no-sync --with transformers==5.27.1 pytest -m integration \\
        tests/models/test_inkling2_loop_transformers.py

With ``AYAKA_UPDATE_GOLDEN=1`` that test writes the fixture instead of checking it.

Import this module only after ``pytest.importorskip`` of ``torch``.
"""

from __future__ import annotations

import json
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import torch

from inkling_support import IMAGE_TOKEN, prompt

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = [
    "GOLDEN",
    "GREEDY_TOKENS",
    "IMAGE",
    "PROMPT",
    "ROWS",
    "greedy",
    "image_prompt",
    "load_golden",
    "load_reference",
    "record",
    "record_image",
]

GOLDEN: Final = (
    Path(__file__).resolve().parents[1] / "models" / "fixtures" / "inkling2_loop_tiny.json"
)
#: Five windows of the sliding layers and more.
PROMPT: Final = tuple(prompt(41))
#: Positions whose values are kept: the first, those around the window of 8, and the last.
ROWS: Final = (0, 6, 7, 8, 9, 23, 40)
GREEDY_TOKENS: Final = 12
#: Width and height of the golden picture: two squares by three, the last ones padded.
IMAGE: Final = (21, 13)


def load_reference(
    directory: Path, *, dtype: torch.dtype = torch.float32, images: bool = False
) -> Any:
    """The checkpoint in ``directory`` read by ``transformers``' own loader.

    Only the language model, or with ``images`` the vision tower as well.
    """
    transformers: Any = import_module("transformers")
    config = transformers.AutoConfig.from_pretrained(directory)
    # It ignores ``local_layer_ids`` and assumes every sixth layer is global, as in the published
    # model; the tiny one alternates.
    published = json.loads((directory / "config.json").read_text())["text_config"]
    local = set(published["local_layer_ids"])
    config.text_config.layer_types = [
        "hybrid_sliding" if layer in local else "hybrid"
        for layer in range(published["num_hidden_layers"])
    ]
    model: Any = (
        transformers.Inkling2LoopForConditionalGeneration
        if images
        else transformers.Inkling2LoopForCausalLM
    )
    loaded = model.from_pretrained(
        directory, config=config if images else config.text_config, dtype=dtype, use_kernels=False
    )
    return loaded.eval()


def greedy(model: Any, tokens: Sequence[int], count: int) -> list[int]:
    """``count`` greedy tokens of the reference, one cached step at a time."""
    with torch.no_grad():
        out = model(torch.tensor([list(tokens)]), use_cache=True)
        found = [int(out.logits[0, -1].argmax())]
        while len(found) < count:
            out = model(torch.tensor([[found[-1]]]), cache=out.cache, use_cache=True)
            found.append(int(out.logits[0, -1].argmax()))
    return found


def record(model: Any) -> dict[str, Any]:
    """What the reference computes for :data:`PROMPT`: every layer run, its routing, the logits."""
    runs: list[torch.Tensor] = []
    routes: list[torch.Tensor] = []
    hooks = [
        layer.register_forward_hook(lambda _m, _a, out: runs.append(out[0]))
        for layer in model.model.layers
    ]
    hooks += [
        layer.mlp.gate.register_forward_hook(lambda _m, _a, out: routes.append(out[2]))
        for layer in model.model.layers
    ]
    with torch.no_grad():
        logits = model(torch.tensor([list(PROMPT)])).logits[0]
    for hook in hooks:
        hook.remove()
    rows = list(ROWS)
    return {
        "runs": [_rounded(run[rows, :6]) for run in runs],
        "experts": [torch.sort(route[rows], dim=-1).values.tolist() for route in routes],
        "logits": _rounded(logits[rows]),
        "greedy": greedy(model, PROMPT, GREEDY_TOKENS),
    }


def image_prompt() -> tuple[list[int], int, int]:
    """Token ids around :data:`IMAGE`, one placeholder per square, and its rows and columns."""
    width, height = IMAGE
    rows, cols = -(-height // 8), -(-width // 8)
    return [*prompt(5, vocab=60), *[IMAGE_TOKEN] * (rows * cols), *prompt(6, vocab=60)], rows, cols


def record_image(model: Any, squares: torch.Tensor) -> dict[str, Any]:
    """The reference's features of :data:`IMAGE` and its logits for :func:`image_prompt`."""
    tokens, rows, cols = image_prompt()
    grid = torch.tensor([[1, rows, cols]])
    with torch.no_grad():
        [features] = model.model.get_image_features(squares, grid).pooler_output
        out = model(torch.tensor([tokens]), pixel_values=squares, image_grid_thw=grid)
    return {
        "image_features": _rounded(features[:, :8]),
        "image_logits": _rounded(out.logits[0, [5, -7, -1]]),
    }


def load_golden() -> dict[str, Any]:
    """The recorded values."""
    return json.loads(GOLDEN.read_text())


def _rounded(tensor: torch.Tensor) -> list[list[float]]:
    return [[round(value, 6) for value in row] for row in tensor.tolist()]
