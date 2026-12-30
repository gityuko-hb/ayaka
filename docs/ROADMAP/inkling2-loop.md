# Inkling 2 Loop: design notes

Internal. How `inkling2_loop` checkpoints (Inkling 2 Mini) run in Ayaka, and what is still open.

References, all read on 2026-12-25: checkpoint `thinkingmachines/Inkling-2-Mini` @ `5703cc2`; `transformers` 5.27.1 (the
oracle of the tests); vLLM @ `40923fc` and SGLang @ `f6a0fb9` (cross-checks only, no code taken).

## What the architecture asks for

| Fact | Consequence |
| --- | --- |
| 24 layers, layers 6-17 run three times: 48 runs | weights are per *layer id*, caches per *cache id* |
| every pass restarts from the prelude's stream and blocks | a pass reaches the next only through the message bank |
| a pass writes its own keys, values and convolution inputs | `LoopShareBinding` (shared KV between passes) is wrong here |
| 20 of 24 layers slide over 1,024 tokens, 4 are global | 40 of 48 runs need a fixed amount of memory |
| relative position bias, per-query sinks, no RoPE | no existing attention kernel fits; new op family |
| NVFP4 experts in layers 0-19, MXFP8 in 20-23 | per-module quant plan, checked against the header |

## Cache ids

Pass 0 uses the layer id. Pass `p >= 1` uses `24 + 12 * (p - 1) + (layer - 6)`. The coda keeps 18-23.
`InklingConfig.schedule` is the only place that knows this.

| Runs | Layers | Cache ids |
| --- | --- | --- |
| prelude | 0-5 | 0-5 |
| core, pass 0 | 6-17 | 6-17 |
| core, pass 1 | 6-17 | 24-35 |
| core, pass 2 | 6-17 | 36-47 |
| coda | 18-23 | 18-23 |

## Where state lives

- **Paged KV**: only the 8 global runs (5, 11, 17, 23, 29, 35, 41, 47): 32 KiB per token in bf16. Paged KV for all 48
  runs would take 192 KiB per token.
- **State slot** (`RecurrentStateSpec`, one per request): a ring of 1,024 keys and values for each of the 40 sliding
  runs (160 MiB) and the last three inputs of the four convolutions of every run (1.8 MiB). It does not grow with the
  context. `matrix_layers` says that only the first 40 layers of the group have a ring.
- Prefix cache hits resume from a state checkpoint, as for the other hybrid models. A checkpoint is as large as a slot,
  so the default 512 MiB (`--state-checkpoint-max-mb`) holds three.

## Decisions

- **Ops**: `relative_attention` is a family with a torch reference only. Fused kernels need a GPU to be worth writing.
- **Experts stay packed.** A step unpacks each expert it routes to, once. Activations are not quantized: the
  `required_activation_quantization` in `hf_quant_config.json` describes native FP4 and FP8 products, and
  `transformers` uses bf16 activations too.
- **Paged experts** go through `PackedExpertCache`, keyed by physical layer. Its victim is the layer whose next run is
  farthest away; LRU never hits on a cyclic schedule until everything fits.
- **CUDA graphs are opt-in** (`graph_by_default = False`): the captured path is tested on the CPU for equal results and
  for host reads, never on a GPU.
- **Logits are fp32**, as the checkpoint's `fwd_output_dtype` asks; the padded rows of the head are dropped on load.
- **Output format**: every marker is a special token, so requests of this format keep special tokens in the text and
  `MessageParser` removes them.

## Open

1. A run of the published checkpoint on a GPU: logits against `transformers`, then `ayaka bench`.
2. Graph replay and paged experts on a GPU (`tests/e2e/test_inkling2_loop_gpu.py` is written, not run).
3. The bundled DSpark draft, which reads layers 5, 23, 41 and 48. Draft windows themselves work (`--speculative lookup`):
   the rings have a spare entry per draft token, so a rejected one falls outside the window, and the convolution states
   take in only accepted tokens, before the next step.
4. Native NVFP4 and MXFP8 products, and a fused relative-attention kernel. Measure first.
5. Images other than PNG, and PNGs with a single transparent colour (refused).
6. `is_varloop` checkpoints (a variable number of passes) are refused.
