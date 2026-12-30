"""First-token quality of an FP8 checkpoint against its 16-bit original, through Ayaka's models.

For each of :data:`PROMPTS` (32 fixed prompts, rendered with the checkpoint's chat template),
both checkpoints are loaded by Ayaka in turn (one at a time, so a pair fits a 24 GB card), the
prompt is prefilled once and the distribution of the first generated token is read from the
logits of the last position, in float32. The result is, per prompt and averaged:

* ``KL(16 bit || FP8)`` in nats, ``sum p16 * (log p16 - log p8)`` over the whole vocabulary;
* whether the two argmax tokens agree (top-1 agreement);
* the entropy of the 16-bit distribution, so that a prompt whose first token is all but certain
  (and whose KL says little) shows.

The threshold fixed in #112 before any run: mean KL at most 0.05 nats.

    uv run python benchmarks/e2e/quant_kl.py --reference /path/to/Llama-3.1-8B-Instruct \
        --quantized /path/to/Llama-3.1-8B-Instruct-FP8 --dtype bf16 \
        --out benchmarks/results/<date>-<machine>/quant-kl-llama-3.1-8b.json
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from _machine import machine, write

from ayaka.configs.device import DeviceConfig
from ayaka.configs.model_source import ModelSourceConfig
from ayaka.core.types import ForwardMode
from ayaka.kvcache.storage.pool import KVPool
from ayaka.layers.context import ForwardContext
from ayaka.model_loader.loader import load_model
from ayaka.utils.dtypes import DType

THRESHOLD_NATS = 0.05
#: Without it, Qwen3's template lets the model open with ``<think>`` at a probability of nearly 1,
#: which makes every first-token distribution the same and the KL meaningless. Templates without
#: the switch ignore it.
TEMPLATE_KWARGS: dict[str, Any] = {"enable_thinking": False}
BLOCK_SIZE = 16
PROMPTS = (
    "What is the capital of France?",
    "Write a haiku about the sea.",
    "Explain what a hash table is in two sentences.",
    "Translate 'good morning' into Spanish.",
    "What is 17 multiplied by 23?",
    "Name three primary colors.",
    "Write a Python function that reverses a string.",
    "Why is the sky blue?",
    "Summarize the plot of Romeo and Juliet in one sentence.",
    "What does HTTP stand for?",
    "Give me a synonym for 'happy'.",
    "How many continents are there?",
    "Write a SQL query that counts the rows of a table named users.",
    "What is the boiling point of water at sea level in Celsius?",
    "List the planets of the solar system in order.",
    "What is a prime number?",
    "Describe a cat to someone who has never seen one.",
    "What year did the Second World War end?",
    "Write a short apology for being late to a meeting.",
    "What is the difference between a list and a tuple in Python?",
    "Suggest a name for a coffee shop.",
    "How do vaccines work?",
    "What is the square root of 144?",
    "Write the first line of a mystery novel.",
    "Explain recursion to a ten-year-old.",
    "What is the largest ocean on Earth?",
    "Convert 5 kilometres to miles.",
    "What is photosynthesis?",
    "Write a bash command that lists files sorted by size.",
    "Who wrote 'Pride and Prejudice'?",
    "What are the three states of matter?",
    "Give one tip for writing clear documentation.",
)


def select_long_range_critical_mask(
    attn_weights: torch.Tensor,
    *,
    local_window: int,
    mass_threshold: float = 0.5,
    query_positions: torch.Tensor | None = None,
) -> torch.Tensor:
    """Identify tokens whose R0 attention places >= ``mass_threshold`` beyond ``local_window``.

    Args:
        attn_weights: ``[..., seq_q, seq_k]`` float attention probabilities (row-normalized).
            Leading head/layer dimensions (if present) are averaged before thresholding.
        local_window: Distance threshold in tokens (e.g. 4096) separating local vs remote keys.
        mass_threshold: Minimum remote attention mass in ``(0, 1]`` to classify as critical.
        query_positions: Optional ``[seq_q]`` absolute token positions (defaults to the trailing
            ``seq_q`` positions of ``[0 .. seq_k - 1]``).

    Returns:
        ``[seq_q]`` boolean mask of long-range critical token positions.
    """
    if local_window < 0:
        raise ValueError(f"local_window must be >= 0, got {local_window}")
    if not 0.0 < mass_threshold <= 1.0:
        raise ValueError(f"mass_threshold must be in (0, 1], got {mass_threshold}")
    if attn_weights.ndim < 2:
        raise ValueError(f"attn_weights must have >= 2 dims, got {attn_weights.ndim}")
    probs = attn_weights.float()
    if probs.ndim > 2:
        probs = probs.reshape(-1, probs.shape[-2], probs.shape[-1]).mean(dim=0)
    seq_q, seq_k = int(probs.shape[0]), int(probs.shape[1])
    if query_positions is None:
        q_pos = torch.arange(seq_k - seq_q, seq_k, device=probs.device, dtype=torch.int64)
    else:
        q_pos = query_positions.to(device=probs.device, dtype=torch.int64).reshape(-1)
    k_pos = torch.arange(seq_k, device=probs.device, dtype=torch.int64)
    is_remote = (q_pos[:, None] - k_pos[None, :]) > local_window
    remote_mass = (probs * is_remote.float()).sum(dim=-1)
    return remote_mass >= mass_threshold


def _summarize_kl_slice(
    kl: torch.Tensor,
    entropy: torch.Tensor,
    agree: torch.Tensor,
    top5_overlap: torch.Tensor,
    margin_flip: torch.Tensor,
) -> dict[str, float]:
    n = int(kl.numel())
    if n == 0:
        return {
            "count": 0.0,
            "mean_kl_nats": 0.0,
            "p50_kl_nats": 0.0,
            "p95_kl_nats": 0.0,
            "p99_kl_nats": 0.0,
            "max_kl_nats": 0.0,
            "top1_agreement": 1.0,
            "top5_overlap": 1.0,
            "margin_flip_rate": 0.0,
            "mean_reference_entropy_nats": 0.0,
        }
    q_pts = torch.tensor([0.50, 0.95, 0.99], dtype=torch.float32, device=kl.device)
    quantiles = torch.quantile(kl.float(), q_pts).tolist()
    return {
        "count": float(n),
        "mean_kl_nats": float(kl.mean().item()),
        "p50_kl_nats": float(quantiles[0]),
        "p95_kl_nats": float(quantiles[1]),
        "p99_kl_nats": float(quantiles[2]),
        "max_kl_nats": float(kl.max().item()),
        "top1_agreement": float(agree.float().mean().item()),
        "top5_overlap": float(top5_overlap.float().mean().item()),
        "margin_flip_rate": float(margin_flip.float().mean().item()),
        "mean_reference_entropy_nats": float(entropy.mean().item()),
    }


def compute_long_range_kl_metrics(
    ref_logprobs: torch.Tensor,
    cand_logprobs: torch.Tensor,
    *,
    long_range_mask: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Compute distribution KL quantiles, top-k stability, and long-range critical token KL.

    Args:
        ref_logprobs: ``[N, vocab]`` float32 log-probabilities under R0 reference.
        cand_logprobs: ``[N, vocab]`` float32 log-probabilities under candidate (R1/R2/R3).
        long_range_mask: Optional ``[N]`` bool mask flagging tokens whose R0 attention depends
            primarily on remote context (so easy local tokens do not dilute retrieval errors).
    """
    if ref_logprobs.shape != cand_logprobs.shape or ref_logprobs.ndim != 2:
        raise ValueError(
            f"expected matching 2-D [N, vocab] tensors, got {tuple(ref_logprobs.shape)} "
            f"and {tuple(cand_logprobs.shape)}"
        )
    ref = ref_logprobs.float()
    cand = cand_logprobs.float()
    n_tok, vocab = int(ref.shape[0]), int(ref.shape[1])
    probs = ref.exp()
    kl = (probs * (ref - cand)).sum(dim=-1).clamp_min(0.0)
    entropy = -(probs * ref).sum(dim=-1).clamp_min(0.0)
    agree = ref.argmax(dim=-1) == cand.argmax(dim=-1)

    k_top = min(5, vocab)
    ref_topk = ref.topk(k_top, dim=-1).indices  # [N, k_top]
    cand_topk = cand.topk(k_top, dim=-1).indices  # [N, k_top]
    overlap = (ref_topk.unsqueeze(-1) == cand_topk.unsqueeze(-2)).any(dim=-1).float().mean(dim=-1)

    if vocab >= 2:
        ref_top2 = ref.topk(2, dim=-1).indices  # [N, 2]
        cand_on_ref = cand.gather(1, ref_top2)
        margin_flip = cand_on_ref[:, 0] < cand_on_ref[:, 1]
    else:
        margin_flip = torch.zeros((n_tok,), dtype=torch.bool, device=ref.device)

    summary = _summarize_kl_slice(kl, entropy, agree, overlap, margin_flip)
    out: dict[str, Any] = {
        **summary,
        "kl_per_token": kl.tolist(),
        "entropy_per_token": entropy.tolist(),
        "top1_agrees_per_token": agree.tolist(),
        "margin_flips_per_token": margin_flip.tolist(),
    }
    if long_range_mask is not None:
        mask = long_range_mask.to(device=ref.device, dtype=torch.bool).reshape(-1)
        if int(mask.numel()) != n_tok:
            raise ValueError(f"long_range_mask length {mask.numel()} != {n_tok}")
        crit = _summarize_kl_slice(
            kl[mask], entropy[mask], agree[mask], overlap[mask], margin_flip[mask]
        )
        crit["fraction"] = float(mask.float().mean().item()) if n_tok > 0 else 0.0
        out["critical_long_range"] = crit
    return out


def _load_prompt_texts(prompts_file: Path | None) -> tuple[str, ...]:
    if prompts_file is None:
        return PROMPTS
    raw = prompts_file.read_text(encoding="utf-8")
    if prompts_file.suffix.lower() == ".jsonl":
        items: list[str] = []
        for line in raw.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            items.append(str(obj["prompt"] if isinstance(obj, dict) else obj))
        if not items:
            raise ValueError(f"no prompts found in {prompts_file}")
        return tuple(items)
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    if not lines:
        raise ValueError(f"no prompts found in {prompts_file}")
    return tuple(lines)


def _prompt_ids(directory: Path, prompt_texts: tuple[str, ...] = PROMPTS) -> list[list[int]]:
    from transformers import AutoTokenizer

    tokenizer: Any = AutoTokenizer.from_pretrained(str(directory), local_files_only=True)
    rendered: list[list[int]] = []
    for prompt in prompt_texts:
        messages = [{"role": "user", "content": prompt}]
        ids = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, **TEMPLATE_KWARGS
        )
        if not isinstance(ids, list):  # a BatchEncoding in some versions
            ids = ids["input_ids"]
        rendered.append([int(token) for token in ids])
    return rendered


def _first_token_logprobs(
    directory: Path, prompts: list[list[int]], dtype: DType, backends: tuple[str, ...]
) -> tuple[torch.Tensor, float]:
    """``[P, vocab]`` float32 log-probabilities of the first generated token, and load seconds."""
    started = time.perf_counter()
    model = load_model(
        ModelSourceConfig(str(directory), offline=True),
        DeviceConfig(device="cuda", dtype=dtype, backends=backends),
    )
    loaded = time.perf_counter() - started
    ops = model.ops
    [group] = model.kv_specs(block_size=BLOCK_SIZE, layout=ops.kvcache.layout())
    longest = max(len(ids) for ids in prompts)
    blocks = -(-longest // BLOCK_SIZE)
    pool = KVPool(group, blocks + 1, device="cuda")
    buffers = {layer: pool.buffers(layer) for layer in group.layer_ids}
    rows: list[torch.Tensor] = []
    with torch.inference_mode():
        for ids in prompts:
            count = -(-len(ids) // BLOCK_SIZE)
            # The step's tensors live on the device, as the runner gives them to ``plan``.
            meta = ops.attention.plan(
                ForwardMode.MIXED,
                torch.tensor([len(ids)], dtype=torch.int32, device="cuda"),
                torch.tensor([len(ids)], dtype=torch.int32, device="cuda"),
                torch.tensor([list(range(1, count + 1))], dtype=torch.int32, device="cuda"),
                BLOCK_SIZE,
            )
            tokens = torch.tensor(ids, dtype=torch.int64, device="cuda")
            hidden = model(tokens, ForwardContext(attention=meta, kv_buffers=buffers))
            logits = model.compute_logits(hidden[-1:]).to(torch.float32)
            rows.append(torch.log_softmax(logits, dim=-1)[0].cpu())
    del model, pool, buffers
    gc.collect()
    torch.cuda.empty_cache()
    return torch.stack(rows), loaded


def main() -> None:
    parser = argparse.ArgumentParser(description="First-token KL of FP8 against 16 bit.")
    parser.add_argument("--reference", required=True, help="the 16-bit checkpoint directory")
    parser.add_argument("--quantized", required=True, help="the FP8 checkpoint directory")
    parser.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument("--backends", default="torch")
    parser.add_argument("--threshold", type=float, default=THRESHOLD_NATS)
    parser.add_argument(
        "--prompts-file",
        type=Path,
        default=None,
        help=(
            "Optional .jsonl (with 'prompt' key) or newline-delimited prompt file for "
            "long-context KL."
        ),
    )
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    threshold = float(args.threshold)
    dtype = DType.from_str(args.dtype)
    backends = tuple(args.backends.split(","))
    reference_dir, quantized_dir = Path(args.reference), Path(args.quantized)
    prompt_texts = _load_prompt_texts(args.prompts_file)
    prompts = _prompt_ids(reference_dir, prompt_texts)
    if prompts != _prompt_ids(quantized_dir, prompt_texts):
        raise SystemExit("the two checkpoints render the prompts to different tokens")

    reference, reference_load = _first_token_logprobs(reference_dir, prompts, dtype, backends)
    quantized, quantized_load = _first_token_logprobs(quantized_dir, prompts, dtype, backends)
    if reference.shape != quantized.shape:
        raise SystemExit(f"vocabularies differ: {reference.shape} and {quantized.shape}")
    metrics = compute_long_range_kl_metrics(reference, quantized)
    kl_vals = metrics["kl_per_token"]
    entropy_vals = metrics["entropy_per_token"]
    agree_vals = metrics["top1_agrees_per_token"]
    flip_vals = metrics["margin_flips_per_token"]
    per_prompt = [
        {
            "prompt": text,
            "tokens": len(ids),
            "kl_nats": float(value),
            "reference_entropy_nats": float(spread),
            "top1_agrees": bool(same),
            "margin_flipped": bool(flipped),
            "top1_reference": int(ref),
            "top1_quantized": int(quant),
        }
        for text, ids, value, spread, same, flipped, ref, quant in zip(
            prompt_texts,
            prompts,
            kl_vals,
            entropy_vals,
            agree_vals,
            flip_vals,
            reference.argmax(dim=-1).tolist(),
            quantized.argmax(dim=-1).tolist(),
            strict=True,
        )
    ]
    mean = float(metrics["mean_kl_nats"])
    result = {
        "benchmark": "quant_kl",
        "machine": machine(),
        "reference": str(reference_dir),
        "quantized": str(quantized_dir),
        "dtype": dtype.label,
        "backends": list(backends),
        "prompts": len(prompt_texts),
        "threshold_nats": threshold,
        "mean_kl_nats": mean,
        "p50_kl_nats": float(metrics["p50_kl_nats"]),
        "p95_kl_nats": float(metrics["p95_kl_nats"]),
        "p99_kl_nats": float(metrics["p99_kl_nats"]),
        "max_kl_nats": float(metrics["max_kl_nats"]),
        "top1_agreement": float(metrics["top1_agreement"]),
        "top5_overlap": float(metrics["top5_overlap"]),
        "margin_flip_rate": float(metrics["margin_flip_rate"]),
        "mean_reference_entropy_nats": float(metrics["mean_reference_entropy_nats"]),
        "chat_template_kwargs": TEMPLATE_KWARGS,
        "passes": mean <= threshold,
        "load_seconds": {"reference": reference_load, "quantized": quantized_load},
        "per_prompt": per_prompt,
    }
    write(result, args.out)
    print(
        f"mean KL {mean:.5f} nats (max {result['max_kl_nats']:.5f}), top-1 agreement "
        f"{result['top1_agreement']:.3f}: {'passes' if result['passes'] else 'fails'} "
        f"the {threshold} threshold"
    )


if __name__ == "__main__":
    main()
