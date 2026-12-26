"""Compare a run of ``weight_placement_eval`` with Transformers, on a device neither model fits.

Transformers runs its own text model over prompt and output of one recorded request, with teacher
forcing: every position sees the tokens the engine really produced. A hook loads the weights of a
decoder layer from the checkpoint just before the layer runs and drops them after it, so the device
holds one layer at a time. Nothing of Ayaka computes anything here.

For each output token it reports whether both sides rank the same token first, and
``KL(reference || engine)`` when the run saved its logits (``--save-logits``).

    uv run python -m benchmarks.e2e.layerwise_reference /path/to/snapshot run.json --request 0
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from torch import nn
from transformers import AutoConfig, AutoModel


class _Checkpoint:
    """Tensors of a sharded checkpoint by the name a text model gives them."""

    def __init__(self, directory: Path) -> None:
        index = json.loads((directory / "model.safetensors.index.json").read_text())
        self._shards: dict[str, str] = index["weight_map"]
        self._directory = directory

    def key(self, name: str) -> str:
        for prefix in ("model.language_model.", "model.", ""):
            if prefix + name in self._shards:
                return prefix + name
        raise KeyError(name)

    def load(self, name: str, dtype: torch.dtype | None) -> torch.Tensor:
        key = self.key(name)
        path = self._directory / self._shards[key]
        with safe_open(str(path), framework="pt", device="cuda") as shard:
            tensor: torch.Tensor = shard.get_tensor(key)
        return tensor if dtype is None else tensor.to(dtype)


def _fill(module: nn.Module, prefix: str, files: _Checkpoint, dtype: torch.dtype | None) -> None:
    for name, _ in list(module.named_parameters()):
        owner, _, leaf = name.rpartition(".")
        value = nn.Parameter(files.load(prefix + name, dtype), requires_grad=False)
        setattr(module.get_submodule(owner), leaf, value)


def _drop(module: nn.Module) -> None:
    for name, tensor in list(module.named_parameters()):
        owner, _, leaf = name.rpartition(".")
        empty = nn.Parameter(torch.empty_like(tensor, device="meta"), requires_grad=False)
        setattr(module.get_submodule(owner), leaf, empty)


def reference_logits(
    directory: Path, tokens: list[int], first: int, *, stored_dtypes: bool
) -> torch.Tensor:
    """Logits of Transformers for the positions of ``tokens`` from ``first`` on, on the CPU."""
    config: Any = AutoConfig.from_pretrained(directory).get_text_config()
    files = _Checkpoint(directory)
    with torch.device("meta"):
        model: Any = AutoModel.from_config(config, dtype=torch.bfloat16)
    model.eval()
    model.rotary_emb = type(model.rotary_emb)(config=config).to("cuda")
    for part in ("embed_tokens", "norm"):
        _fill(getattr(model, part), f"{part}.", files, torch.bfloat16)
    # Most tensors are BF16 already; the exceptions are a few FP32 ones of linear attention.
    layer_dtype = None if stored_dtypes else torch.bfloat16
    for index, layer in enumerate(model.layers):

        def load(module: nn.Module, _: Any, prefix: str = f"layers.{index}.") -> None:
            _fill(module, prefix, files, layer_dtype)

        def unload(module: nn.Module, *_: Any) -> None:
            _drop(module)

        layer.register_forward_pre_hook(load)
        layer.register_forward_hook(unload)
    with torch.no_grad():
        ids = torch.tensor([tokens], device="cuda")
        hidden = model(input_ids=ids, use_cache=False).last_hidden_state[0, first:]
        head = "embed_tokens.weight" if config.tie_word_embeddings else "lm_head.weight"
        weight = files.load(head, torch.bfloat16)
        return nn.functional.linear(hidden, weight).float().cpu()


def compare(reference: torch.Tensor, output: list[int], saved: torch.Tensor | None) -> Any:
    """Agreement of the engine's greedy tokens, and of its logits when it saved them."""
    best = reference.argmax(dim=-1).tolist()
    differ = [
        at for at, (ours, theirs) in enumerate(zip(output, best, strict=True)) if ours != theirs
    ]
    top = reference.topk(2, dim=-1).values
    margins = (top[:, 0] - top[:, 1]).tolist()
    result: dict[str, Any] = {
        "tokens": len(output),
        "top1_matches": len(output) - len(differ),
        "first_difference": differ[0] if differ else None,
        # How close the reference itself was to the other token where they differ.
        "reference_margin_at_differences": [round(margins[at], 4) for at in differ],
        "median_reference_margin": round(statistics.median(margins), 4),
    }
    if saved is not None:
        if saved.shape != reference.shape:
            raise ValueError(f"saved logits are {saved.shape}, the reference {reference.shape}")
        log_p = torch.log_softmax(reference.double(), dim=-1)
        log_q = torch.log_softmax(saved.double(), dim=-1)
        divergence = (log_p.exp() * (log_p - log_q)).sum(dim=-1)
        result["kl_mean"] = float(divergence.mean())
        result["kl_max"] = float(divergence.max())
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("model", type=Path, help="directory of the snapshot")
    parser.add_argument("run", type=Path, help="JSON written by weight_placement_eval")
    parser.add_argument("--request", type=int, default=0, help="which recorded request")
    parser.add_argument(
        "--stored-dtypes",
        action="store_true",
        help="keep FP32 tensors in FP32 instead of loading the whole model in BF16",
    )
    args = parser.parse_args()
    report = json.loads(args.run.read_text())
    request = report["requests"][args.request]
    prompt = report["prompt_ids"][request["name"].partition("#")[0]]
    output = request["output_ids"]
    started = time.perf_counter()
    reference = reference_logits(
        args.model,
        [*prompt, *output[:-1]],
        len(prompt) - 1,
        stored_dtypes=args.stored_dtypes,
    )
    logits_file = args.run.with_suffix(f".{args.request}.pt")
    saved = torch.load(logits_file, weights_only=True) if logits_file.is_file() else None
    result = compare(reference, output, saved)
    result |= {
        "request": request["name"],
        "revision": args.model.resolve().name,
        "fp32_tensors": "as stored" if args.stored_dtypes else "bf16",
        "seconds": round(time.perf_counter() - started, 1),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
    }
    print(json.dumps(result, indent=1))
    suffix = ".reference-fp32.json" if args.stored_dtypes else ".reference.json"
    args.run.with_suffix(f".{args.request}{suffix}").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
