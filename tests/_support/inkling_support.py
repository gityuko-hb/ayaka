"""A tiny Inkling 2 Loop checkpoint in the published format, and ways to run it.

:func:`write_checkpoint` writes what the Hub has for ``thinkingmachines/Inkling-2-Mini``: the
original tensor names, NVFP4 experts in most layers and MXFP8 ones in the last, the padded output
head, ``config.json`` and ``hf_quant_config.json``. ``transformers`` and Ayaka each read it with
their own loader, so a parity test covers names, layouts and decoding as well as the model.

The numbers come from raw PCG64 words, which numpy guarantees never to change, so the golden logits
in ``tests/models/fixtures`` stay valid whatever the numpy and torch versions.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, ClassVar, Final

import numpy as np
import torch

from ayaka.core.multimodal import ImageInput
from ayaka.core.types import ForwardMode, KVLayoutKind
from ayaka.kvcache.storage.pool import KVPool, RecurrentStatePool
from ayaka.kvcache.storage.spec import KVGroup
from ayaka.layers.context import ForwardContext, StateCheckpointCapture
from ayaka.multimodal.png import encode_png_rgb
from ayaka.ops.linear_attention import LinearAttentionMetadata
from ayaka.speculative.proposer import Proposal
from ayaka.weights.safetensors import SafetensorsFile
from safetensors_files import TensorData, write_safetensors

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from ayaka.configs.model import ModelConfig
    from ayaka.core.types import RequestId
    from ayaka.models.base import CausalLM

__all__ = [
    "BLOCK_SIZE",
    "DRAFT_CONFIG",
    "IMAGE_TOKEN",
    "MXFP8_LAYERS",
    "KnownDrafts",
    "PagedRun",
    "add_draft",
    "alone",
    "draft_tensors",
    "picture",
    "prompt",
    "tiny_config",
    "tiny_tensors",
    "tiny_vision_tensors",
    "write_checkpoint",
    "write_text_checkpoint",
]

#: Layers of the tiny model whose experts are MXFP8; the others are NVFP4.
MXFP8_LAYERS: Final = (6, 7)
BLOCK_SIZE: Final = 4
#: The image placeholder of the tiny vocabulary.
IMAGE_TOKEN: Final = 63


def tiny_config(**text: Any) -> dict[str, Any]:
    """An official-style ``config.json``: 8 layers in blocks of 2, layers 2..5 looped three times.

    Even layers slide over 8 tokens and odd ones attend to everything. Two blocks inside the core
    make the messages read a completed block and a partial one, as in the real model.
    """
    text_config: dict[str, Any] = {
        "model_type": "inkling2_loop_text",
        "model_max_length": 512,
        "hidden_size": 32,
        "num_hidden_layers": 8,
        "vocab_size": 72,
        "unpadded_vocab_size": 64,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "swa_num_attention_heads": 4,
        "swa_num_key_value_heads": 2,
        "swa_head_dim": 8,
        "d_rel": 4,
        "rel_extent": 6,
        "q_bias": False,
        "o_bias": False,
        "log_scaling_n_floor": 8,
        "log_scaling_alpha": 0.1,
        "rms_norm_eps": 1e-6,
        "use_value_norm_no_gamma": True,
        "qk_l2_clip_threshold": 2.5,
        "rel_l2_clip_threshold": 1.5,
        "local_layer_ids": [0, 2, 4, 6],
        "sliding_window_size": 8,
        "sconv_kernel_size": 4,
        "final_logit_softcapping": 30.0,
        "n_layers_per_attn_res_block": 2,
        "attn_res_normalize_values": True,
        "n_routed_experts": 6,
        "num_experts_per_tok": 2,
        "n_shared_experts": 0,
        "intermediate_size": 32,
        "mlp_gate_softcap": 4.0,
        "mlp_up_softcap": 25.0,
        "route_scale": 8.0,
        "use_gate_bias": True,
        "loop_config": {
            "core_start": 2,
            "core_end": 6,
            "num_passes": 3,
            "gate_rank": 4,
            "is_varloop": False,
        },
    }
    text_config.update(text)
    return {
        "architectures": ["Inkling2LoopForConditionalGeneration"],
        "model_type": "inkling2_loop",
        "dtype": "bfloat16",
        "eos_token_id": 3,
        "text_config": text_config,
        "vision_config": {
            "model_type": "inkling2_vision",
            "text_hidden_size": text_config["hidden_size"],
            "temporal_patch_size": 2,
            "native_patch_size": 4,
            "adapter_merge_size": 2,
            "projection_hidden_dim": 24,
            "projector_bias": False,
            "hidden_size": 16,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "mlp_ratio": 2.0,
            "posemb_grid_size": 4,
            "layer_norm_eps": 1e-05,
        },
        "image_token_id": IMAGE_TOKEN,
        "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"},
    }


class _Numbers:
    def __init__(self, seed: int) -> None:
        self._bits = np.random.PCG64(seed)

    def words(self, *shape: int) -> Any:
        return self._bits.random_raw(int(np.prod(shape))).reshape(shape)

    def centered(self, *shape: int, scale: float = 0.3) -> torch.Tensor:
        """Uniform on ``[-scale * sqrt(3), scale * sqrt(3))``, in steps a bf16 tensor can hold."""
        unit = (self.words(*shape) >> np.uint64(57)).astype(np.float64) / 64.0 - 1.0
        step = 2.0 ** round(float(np.log2(scale * 1.7)))
        return torch.from_numpy((unit * step).astype(np.float32))

    def around_one(self, *shape: int) -> torch.Tensor:
        return 1.0 + self.centered(*shape, scale=0.15)

    def integers(self, low: int, high: int, *shape: int) -> Any:
        return (self.words(*shape) % np.uint64(high - low)).astype(np.int64) + low


def _fp8(values: Any) -> torch.Tensor:
    return torch.from_numpy(values.astype(np.uint8)).view(torch.float8_e4m3fn)


def _expert(
    numbers: _Numbers, name: str, experts: int, rows: int, cols: int, *, mxfp8: bool
) -> dict[str, torch.Tensor]:
    if mxfp8:
        # Magnitudes 0.25 .. 7.5 (exponent codes 5 .. 9 of E4M3), either sign.
        codes = numbers.integers(5 << 3, 10 << 3, experts, rows, cols)
        codes = codes | (numbers.integers(0, 2, experts, rows, cols) << 7)
        scales = numbers.integers(120, 123, experts, rows, cols // 32)
        return {name: _fp8(codes), f"{name}_scale": torch.from_numpy(scales.astype(np.uint8))}
    packed = numbers.integers(0, 256, experts, rows, cols // 2)
    amax = 1.0 + numbers.centered(experts, scale=0.3).abs()
    return {
        name: torch.from_numpy(packed.astype(np.uint8)),
        # E4M3 codes of 8 .. 15: positive and finite. With larger experts the random model amplifies
        # one rounding error a thousandfold over its 16 layer runs, and hides real differences.
        f"{name}_scale": _fp8(numbers.integers(10 << 3, 11 << 3, experts, rows, cols // 16)),
        f"{name}_amax": amax,
        f"{name}_outer_scale_denominator": torch.tensor([448.0]),
    }


def tiny_tensors(config: dict[str, Any], *, seed: int = 7) -> dict[str, torch.Tensor]:
    """Every tensor of the checkpoint ``config`` describes, by its published name."""
    text = config["text_config"]
    loop = text["loop_config"]
    hidden, taps, rank = text["hidden_size"], text["sconv_kernel_size"], loop["gate_rank"]
    heads, kv_heads = text["num_attention_heads"], text["num_key_value_heads"]
    dim = text["head_dim"]
    layers, experts = text["num_hidden_layers"], text["n_routed_experts"]
    local = set(text["local_layer_ids"])
    n = _Numbers(seed)
    out: dict[str, torch.Tensor] = {}

    def bf16(name: str, tensor: torch.Tensor) -> None:
        out[f"model.llm.{name}"] = tensor.to(torch.bfloat16)

    bf16("embed.weight", n.centered(text["vocab_size"], hidden))
    bf16("embed_norm.weight", n.around_one(hidden))
    bf16("norm.weight", n.around_one(hidden))
    bf16("unembed.weight", n.centered(text["vocab_size"], hidden))
    core = loop["core_end"] - loop["core_start"]
    for name in ("middle_cycle_cross_pass_queries", "middle_cycle_cross_pass_kv_queries"):
        out[f"model.llm.{name}"] = n.centered(2 * core, hidden)
    out["model.llm.attn_res.output_query"] = n.centered(hidden)
    for layer in range(layers):
        shape = (hidden,) if layer in local else (3, hidden)
        if layer:
            out[f"model.llm.attn_res.attn_queries.{layer - 1}"] = n.centered(*shape)
        out[f"model.llm.attn_res.mlp_queries.{layer}"] = n.centered(hidden)
        base = f"layers.{layer}"
        bf16(f"{base}.attn.wq_du.weight", n.centered(heads * dim, hidden))
        bf16(f"{base}.attn.wk_dv.weight", n.centered(kv_heads * dim, hidden))
        bf16(f"{base}.attn.wv_dv.weight", n.centered(kv_heads * dim, hidden))
        bf16(f"{base}.attn.wr_du.weight", n.centered(heads * text["d_rel"], hidden))
        bf16(f"{base}.attn.wo_ud.weight", n.centered(hidden, heads * dim))
        bf16(f"{base}.attn.gate_attn.weight", n.centered(heads * dim, hidden))
        bf16(f"{base}.attn.attn_sink_proj.weight", n.centered(heads, hidden))
        bf16(f"{base}.attn.q_l2_clip.scale", n.around_one(heads, dim))
        bf16(f"{base}.attn.rel_l2_clip.scale", n.around_one(heads, text["d_rel"]))
        extent = text["sliding_window_size"] if layer in local else text["rel_extent"]
        bf16(f"{base}.attn.rel_logits_proj.proj", n.centered(text["d_rel"], extent, scale=0.8))
        for side in ("k", "v"):
            if layer in local:
                bf16(f"{base}.attn.{side}_sconv.weight", n.centered(kv_heads * dim, 1, taps))
            else:
                bf16(f"{base}.attn.{side}_sconv.static_w", n.centered(taps, kv_heads * dim))
                bf16(f"{base}.attn.{side}_sconv.weight_proj", n.centered(kv_heads * taps, hidden))
        separate = ("q_input_norm", "k_input_norm", "v_input_norm")
        for norm in (*(("attn_norm",) if layer in local else separate), "mlp_norm"):
            bf16(f"{base}.{norm}.weight", n.around_one(hidden))
        bf16(f"{base}.attn_sconv.weight", n.centered(hidden, 1, taps))
        bf16(f"{base}.mlp_sconv.weight", n.centered(hidden, 1, taps))
        bf16(f"{base}.mlp.gate.weight", n.centered(experts, hidden))
        out[f"model.llm.{base}.mlp.gate.bias"] = n.centered(experts, scale=0.1)
        inner = text["intermediate_size"]
        for name, rows, cols in (("w13", 2 * inner, hidden), ("w2", hidden, inner)):
            full = f"model.llm.{base}.mlp.experts.{name}_weight"
            out |= _expert(n, full, experts, rows, cols, mxfp8=layer in MXFP8_LAYERS)
        if loop["core_start"] <= layer < loop["core_end"]:
            for stream in ("attn", "k", "v", "mlp"):
                gate = f"{base}.controllers.{stream}"
                bf16(f"{gate}.down_weight", n.centered(rank, 2 * hidden))
                bf16(f"{gate}.gain_weight", n.centered(hidden, rank, scale=0.6))
                bf16(f"{gate}.forget_weight", n.centered(hidden, rank, scale=0.6))
    return out


_TOKENS: Final = {
    torch.float32: "F32",
    torch.bfloat16: "BF16",
    torch.uint8: "U8",
    torch.float8_e4m3fn: "F8_E4M3",
}


def _stored(tensor: torch.Tensor) -> TensorData:
    raw = tensor.contiguous().flatten().view(torch.uint8).numpy().tobytes()
    return _TOKENS[tensor.dtype], tuple(tensor.shape), raw


def tiny_vision_tensors(config: dict[str, Any], *, seed: int = 11) -> dict[str, torch.Tensor]:
    """The ``model.visual`` tensors ``config`` describes."""
    vision = config["vision_config"]
    width, grid = vision["hidden_size"], vision["posemb_grid_size"]
    inner, projected = int(width * vision["mlp_ratio"]), vision["projection_hidden_dim"]
    n = _Numbers(seed)
    out: dict[str, torch.Tensor] = {}

    def bf16(name: str, tensor: torch.Tensor) -> None:
        out[f"model.visual.{name}"] = tensor.to(torch.bfloat16)

    embeddings = "backbone.embeddings"
    bf16(f"{embeddings}.patch_embedding.weight", n.centered(width, 3 * 4 * 4, scale=0.1))
    bf16(f"{embeddings}.position_embedding", n.centered(grid * grid, width))
    bf16(f"{embeddings}.class_embedding", n.centered(width))
    bf16(f"{embeddings}.cls_position_embedding", n.centered(width))
    norms = ["backbone.ln_pre"]
    for layer in range(vision["num_hidden_layers"]):
        base = f"backbone.layers.{layer}"
        norms += [f"{base}.ln_1", f"{base}.ln_2"]
        shapes = {f"self_attn.{part}_proj": (width, width) for part in ("q", "k", "v", "out")}
        shapes |= {"mlp.c_fc": (inner, width), "mlp.c_proj": (width, inner)}
        for part, shape in shapes.items():
            bf16(f"{base}.{part}.weight", n.centered(*shape))
            bf16(f"{base}.{part}.bias", n.centered(shape[0], scale=0.1))
        for part in ("ls_1", "ls_2"):
            bf16(f"{base}.{part}.gamma", n.around_one(width))
    for norm in norms:
        bf16(f"{norm}.weight", n.around_one(width))
        bf16(f"{norm}.bias", n.centered(width, scale=0.1))
    bf16("proj_in.weight", n.centered(projected, vision["adapter_merge_size"] ** 2 * width))
    bf16("proj_out.weight", n.centered(vision["text_hidden_size"], projected))
    return out


def precision_document(config: dict[str, Any]) -> dict[str, Any]:
    """``hf_quant_config.json``: which experts are NVFP4 and which MXFP8."""
    layers = range(config["text_config"]["num_hidden_layers"])

    def names(chosen: Sequence[int]) -> list[str]:
        return [
            f"model.llm.layers.{layer}.mlp.experts.{part}_weight"
            for layer in chosen
            for part in ("w13", "w2")
        ]

    return {
        "quant_method": "inkling2",
        "model": {
            "parameter_groups": [
                {
                    "compute_dtype": "bfloat16",
                    "output_dtype": "bfloat16",
                    "weight_transform": "cast",
                    "weight_block_shape": None,
                    "required_activation_quantization": None,
                    "tensors": ["model.llm.norm.weight"],
                },
                {
                    "compute_dtype": "nvfp4",
                    "output_dtype": "uint8",
                    "weight_transform": "nvfp4_nearest",
                    "weight_scale_format": "amax_denominator",
                    "weight_block_shape": [1, 16],
                    "required_activation_quantization": {"format": "nvfp4_e2m1"},
                    "tensors": names([layer for layer in layers if layer not in MXFP8_LAYERS]),
                },
                {
                    "compute_dtype": "mxfp8",
                    "output_dtype": "float8_e4m3fn",
                    "weight_transform": "mxfp8_nearest",
                    "weight_block_shape": [32, 32],
                    "required_activation_quantization": {"format": "mxfp8_e4m3"},
                    "tensors": names([layer for layer in layers if layer in MXFP8_LAYERS]),
                },
            ]
        },
    }


def write_checkpoint(
    directory: Path,
    *,
    config: dict[str, Any] | None = None,
    tensors: dict[str, torch.Tensor] | None = None,
    seed: int = 7,
) -> Path:
    """Write a tiny checkpoint in the published layout and return ``directory``."""
    config = tiny_config() if config is None else config
    tensors = tiny_tensors(config, seed=seed) if tensors is None else tensors
    directory.mkdir(parents=True, exist_ok=True)
    # The vision tower is in the file too; the language model must skip it.
    every = tensors | tiny_vision_tensors(config)
    stored = {name: _stored(tensor) for name, tensor in every.items()}
    write_safetensors(directory / "model.safetensors", stored)
    (directory / "config.json").write_text(json.dumps(config))
    (directory / "hf_quant_config.json").write_text(json.dumps(precision_document(config)))
    return directory


def write_text_checkpoint(directory: Path, **text: Any) -> Path:
    """A checkpoint for the engine and its byte tokenizer: it only ever picks printable ASCII.

    The image placeholder is token 1, a control character. ``text`` goes to :func:`tiny_config`.
    """
    config = tiny_config(unpadded_vocab_size=300, vocab_size=308, **text) | {"image_token_id": 1}
    tensors = tiny_tensors(config)
    head = tensors["model.llm.unembed.weight"]
    head[:32] = 0
    head[127:] = 0
    return write_checkpoint(directory, config=config, tensors=tensors)


def alone(model: Any, tokens: Sequence[int], count: int) -> list[int]:
    """``count`` greedy tokens after ``tokens``, read whole and with nothing else in the batch."""
    run = PagedRun(model)
    hidden = run.run(0, tokens, slot=1, chunk=len(tokens))
    found = [int(model.compute_logits(hidden[-1:]).argmax())]
    while len(found) < count:
        [row] = run.step([(0, found[-1:])], decode=True)
        found.append(int(model.compute_logits(row).argmax()))
    return found


DRAFT_CONFIG: Final[dict[str, Any]] = {
    "hidden_size": 32,
    "num_hidden_layers": 3,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 8,
    "intermediate_size": 48,
    "max_position_embeddings": 512,
    "torch_dtype": "bfloat16",
    "q_bias": False,
    "o_bias": False,
    "rms_norm_eps": 1e-6,
    "rope_theta": 10000.0,
    "local_layer_ids": [0, 2],
    "sliding_window_size": 6,
    "block_size": 5,
    "markov_rank": 16,
    "markov_head_type": "rnn_hidden",
    "target_layer_ids": [1, 5, 9, 16],  # the tiny model has 16 layer runs
}


def draft_tensors(vocab: int, *, seed: int = 13) -> dict[str, torch.Tensor]:
    """The tensors of a ``mtp.safetensors`` for :data:`DRAFT_CONFIG`."""
    c, n = DRAFT_CONFIG, _Numbers(seed)
    hidden, rank, dim, inner = c["hidden_size"], c["markov_rank"], c["head_dim"], 48
    width, kv = c["num_attention_heads"] * dim, c["num_key_value_heads"] * dim
    out = {
        "fuse_weight": n.centered(c["num_hidden_layers"] + 1, 4),
        "mask_embed": n.centered(hidden),
        "norm.weight": n.around_one(hidden),
        "markov_head.markov_w1.weight": n.centered(vocab, rank),
        "markov_head.rnn_proj.weight": n.centered(3 * rank, 2 * rank + 2 * hidden),
        "markov_head.rnn_proj.bias": n.centered(3 * rank),
        "markov_head.hidden_out.weight": n.centered(hidden, rank),
        "markov_head.hidden_out.bias": n.centered(hidden),
        "markov_head.dflare_norm.weight": n.around_one(hidden),
    }
    for layer in range(c["num_hidden_layers"]):
        base = f"layers.{layer}"
        for name in ("input_layernorm", "post_attention_layernorm", "dflare_norm"):
            out[f"{base}.{name}.weight"] = n.around_one(hidden)
        shapes = {"q_proj": (width, hidden), "o_proj": (hidden, width)}
        shapes |= dict.fromkeys(("k_proj", "v_proj", "k_proj_ctx", "v_proj_ctx"), (kv, hidden))
        for name, shape in shapes.items():
            out[f"{base}.self_attn.{name}.weight"] = n.centered(*shape)
        for name in ("q_norm", "k_norm", "k_norm_ctx"):
            out[f"{base}.self_attn.{name}.weight"] = n.around_one(dim)
        for name, shape in (("gate_proj", (inner, hidden)), ("up_proj", (inner, hidden))):
            out[f"{base}.mlp.{name}.weight"] = n.centered(*shape)
        out[f"{base}.mlp.down_proj.weight"] = n.centered(hidden, inner)
    return {name: tensor.to(torch.bfloat16) for name, tensor in out.items()}


def add_draft(directory: Path) -> dict[str, torch.Tensor]:
    """Put a draft model into the checkpoint in ``directory``, as the published one has it."""
    path = directory / "config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    tensors = draft_tensors(config["text_config"]["vocab_size"])
    path.write_text(json.dumps(config | {"mtp_config": DRAFT_CONFIG}), encoding="utf-8")
    write_safetensors(
        directory / "mtp.safetensors", {name: _stored(t) for name, t in tensors.items()}
    )
    # The index names the target's tensors only, as in the published checkpoint.
    names = SafetensorsFile(directory / "model.safetensors").tensors
    index = {"metadata": {}, "weight_map": dict.fromkeys(names, "model.safetensors")}
    (directory / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
    return tensors


class KnownDrafts:
    """A drafter that knows the greedy output, and spoils one more or one fewer token each turn.

    Every length from a window refused at its first token to one taken whole comes up.
    """

    name: ClassVar[str] = "known"

    def __init__(self, sequences: Sequence[Sequence[int]]) -> None:
        self._sequences = [list(sequence) for sequence in sequences]
        self._seen: dict[RequestId, list[int]] = {}
        self._turn = 0
        #: How many tokens each step committed.
        self.commits: list[int] = []

    def supports(self, model_config: ModelConfig) -> str | None:
        return None

    def on_admit(self, request_id: RequestId, prompt: Sequence[int], **_: object) -> None:
        self._seen[request_id] = list(prompt)

    def on_commit(self, request_id: RequestId, tokens: Sequence[int]) -> None:
        self._seen[request_id] += tokens
        self.commits.append(len(tokens))

    def release(self, request_id: RequestId) -> None:
        self._seen.pop(request_id, None)

    def propose(self, request_id: RequestId, max_k: int) -> Proposal:
        seen = self._seen[request_id]
        [whole] = [each for each in self._sequences if each[: len(seen)] == seen]
        tokens = whole[len(seen) : len(seen) + max_k]
        wrong = self._turn % (max_k + 1)
        self._turn += 1
        if wrong < len(tokens):
            tokens[wrong] = 33 if tokens[wrong] != 33 else 34
        return Proposal(tuple(tokens), confidence=len(tokens), source=self.name)


def prompt(length: int, *, vocab: int = 64, seed: int = 1) -> list[int]:
    """``length`` token ids."""
    return _Numbers(seed).integers(0, vocab, length).tolist()


def picture(width: int, height: int, *, seed: int = 3) -> ImageInput:
    """A PNG of noise."""
    pixels = _Numbers(seed).integers(0, 256, height, width, 3).astype(np.uint8)
    return ImageInput(encode_png_rgb(width, height, pixels.tobytes()))


class PagedRun:
    """Drives a model step by step over real pools, as the runner does, for chosen batches.

    Every pool starts full of NaN: a read of something no step wrote shows in the output.
    """

    def __init__(self, model: CausalLM, *, requests: int = 4, blocks: int = 96) -> None:
        self.model = model
        [group] = model.kv_specs(block_size=BLOCK_SIZE, layout=KVLayoutKind.NHD)
        assert isinstance(group, KVGroup)
        state = model.state_spec()
        assert state is not None
        self.pool = KVPool(group, blocks, device="cpu")
        self.states = RecurrentStatePool(state, requests + 1, device="cpu")
        for layer in group.layer_ids:
            for tensor in self.pool.layer_tensors(layer):
                tensor.fill_(float("nan"))
        for layer in state.layer_ids:
            for tensor in self.states.buffers(layer):
                tensor.fill_(float("nan"))
        self._free = list(range(blocks - 1, 0, -2)) + list(range(2, blocks, 2))
        self._tables: dict[int, list[int]] = {}
        self._lengths: dict[int, int] = {}
        self.slots: dict[int, int] = {}

    def admit(self, request: int, slot: int) -> None:
        """Give a new request a state slot, cleared as the runner clears it."""
        self.slots[request], self._lengths[request], self._tables[request] = slot, 0, []
        self.states.zero_slot(slot)

    def step(
        self,
        batch: Sequence[tuple[int, Sequence[int]]],
        *,
        decode: bool = False,
        capture: StateCheckpointCapture | None = None,
        bucket: int = 0,
        embeds: torch.Tensor | None = None,
    ) -> list[torch.Tensor]:
        """Run ``(request, tokens)`` rows in one step; the hidden states of each request.

        A decode step with a ``bucket`` runs on the fixed-shape inputs of a decode graph of that
        many requests, filled up with padding rows. ``embeds`` replaces the token embeddings.
        """
        rows = [len(tokens) for _, tokens in batch]
        for (request, _), count in zip(batch, rows, strict=True):
            self._lengths[request] += count
            while len(self._tables[request]) * BLOCK_SIZE < self._lengths[request]:
                self._tables[request].append(self._free.pop())
        width = max(len(self._tables[request]) for request, _ in batch)
        table = torch.zeros((len(batch), width), dtype=torch.int32)
        for index, (request, _) in enumerate(batch):
            held = self._tables[request]
            table[index, : len(held)] = torch.tensor(held, dtype=torch.int32)
        lengths = torch.tensor([self._lengths[request] for request, _ in batch], dtype=torch.int32)
        slots = [self.slots[request] for request, _ in batch]
        tokens = [token for _, part in batch for token in part]
        if bucket:
            padding = bucket - len(batch)
            most = self.pool.usable_blocks
            wide = torch.zeros((bucket, most), dtype=torch.int32)
            wide[: len(batch), :width] = table
            meta = self.model.ops.attention.graph_metadata(
                bucket, most, BLOCK_SIZE, torch.device("cpu")
            )
            lengths = torch.cat((lengths, torch.zeros(padding, dtype=torch.int32)))
            self.model.ops.attention.update_graph_metadata(meta, lengths, wide)
            rows, slots, tokens = [1] * bucket, slots + [0] * padding, tokens + [0] * padding
        else:
            meta = self.model.ops.attention.plan(
                ForwardMode.DECODE if decode else ForwardMode.PREFILL,
                torch.tensor(rows, dtype=torch.int32),
                lengths,
                table,
                BLOCK_SIZE,
            )
        linear = LinearAttentionMetadata(
            is_prefill=not decode,
            cu_seqlens=torch.tensor([0, *np.cumsum(rows).tolist()], dtype=torch.int32),
            state_slots=torch.tensor(slots, dtype=torch.int32),
            rows_per_request=torch.tensor(rows, dtype=torch.int32),
        )
        context = ForwardContext(
            attention=meta,
            kv_buffers={i: self.pool.buffers(i) for i in self.pool.group.layer_ids},
            state_buffers={i: self.states.buffers(i) for i in self.states.group.layer_ids},
            linear_attention=linear,
            checkpoint_capture=capture,
            input_embeds=embeds,
        )
        with torch.no_grad():
            hidden = self.model(torch.tensor(tokens, dtype=torch.int64), context)
        return list(hidden.split(rows))[: len(batch)]

    def run(self, request: int, tokens: Sequence[int], *, slot: int, chunk: int) -> torch.Tensor:
        """Prefill ``tokens`` in chunks and return every hidden state."""
        self.admit(request, slot)
        parts = [
            self.step([(request, tokens[start : start + chunk])])[0]
            for start in range(0, len(tokens), chunk)
        ]
        return torch.cat(parts)
