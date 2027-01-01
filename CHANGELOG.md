# Changelog

## Unreleased

### Changed

- CUDA graphs are on by default on a GPU: `DeviceConfig.cuda_graph` is `None` unless set, which means on for a CUDA
  device and off on the CPU (`DeviceConfig.uses_cuda_graph`), and `--cuda-graph` became `--cuda-graph` /
  `--no-cuda-graph`. Replaying graphs made batch-1 fp16 decode steps 2.13× (Llama-3.2-1B) to 9.09× (SmolLM2-135M)
  faster than eager ones on an NVIDIA L4 (#99), above that gate's 1.5×. Pass `--no-cuda-graph` (or `cuda_graph=False`) for the eager path.

### Added

- `--slo-admission` (`SchedulerConfig.slo_admission`, off by default): a request is answered 429 when the work ahead of
  it is predicted to push its first token past its `ttft_slo_ms` or `--ttft-slo-ms`, before anything is computed for it.
  The prediction uses speeds measured while serving. `Retry-After` then says how long to wait instead of always 1.
- `ttft_slo_ms` and `timeout_s` on every generation endpoint, on `GenerateRequest` and over gRPC. The first is a target:
  with `--scheduling-policy slo_slack` it orders the queue, using the prefill speed the engine measured and what the
  prefix cache already holds. The second ends the request with a timeout. That policy had no effect beyond `priority`
  before, because nothing could give a request a deadline; it now always runs on the Python scheduler.
- `--pruned-head` (`DeviceConfig.pruned_head`, off by default): the CUDA graph that decodes one greedy request reads a
  4-bit index of a BF16 output head, and in full only the rows that could still win. The token is the one the dense
  head gives. The index takes a little more than a quarter of the head, and the memory plan counts it.
- Inkling 2 Loop checkpoints (`Inkling2LoopForConditionalGeneration`, such as Inkling 2 Mini), read as published:
  NVFP4 and MXFP8 experts stay packed in memory and are unpacked where a step needs them. The looped layers share their
  weights and keep caches per run. PNG images go through the vision tower. Experts can stay in host RAM
  (`--paged-expert-slots`). Checked against `transformers` 5.27.1 with a tiny checkpoint on the CPU; no GPU has run it
  yet, so decode steps are not captured in CUDA graphs unless `--cuda-graph` is given. Speculative decoding (the
  checkpoint's own draft model included), SealKV and fp16 are not supported and say so.
- `--reasoning-parser inkling` and `--tool-call-parser inkling` for models that write their turns as marked messages, and
  `SamplingParams.skip_special_tokens` (on by default), which that format turns off.
- Qwen2 and Qwen2.5 checkpoints (`Qwen2ForCausalLM`). A model whose sliding window is shorter than its trained context
  is served up to the window, because windowed attention is not implemented; `ayaka plan` shows the shorter context.
- Qwen3 checkpoints (`Qwen3ForCausalLM`), whose `<think>` reasoning and `<tool_call>` calls go through the `think` and
  `hermes` parsers.
- Phi-3 and Phi-4 checkpoints (`Phi3ForCausalLM`). `longrope` scaling and a partial rotary embedding (Phi-3.5-mini,
  Phi-4-mini) are refused with the reason. Phi-3-mini-4k is served up to its 2,047-token sliding window.
- When the first listed backend has no attention kernels for a model's head width (flashinfer: 64, 128 and 256 only),
  attention comes from the next backend in `--backends`, with a log line, instead of failing on the first request.
- FP8 checkpoints of the Llama, Qwen2, Qwen3 and Phi-3 architectures: Hugging Face `fp8` (e4m3, `weight_block_size`
  blocks, as in Qwen3-8B-FP8) and `compressed-tensors` 8-bit float weights with per-tensor, per-channel or block scales
  (as in RedHatAI's FP8 checkpoints). The weights stay 8 bit in memory and each linear layer dequantizes a bounded slice
  of rows before its product, which is slower than 16-bit weights; `ayaka plan` says so in one line. Activation scales
  are not used. Any other `quantization_config` is refused with the reason.
- `ayaka plan <file>.gguf` plans a `llama` GGUF file from its header: the weights are the sum of the tensor sizes the
  header gives (any mix of GGML quantization types), and the KV cache follows the metadata. The engine does not run
  GGUF tensors and refuses such a file with the reason.
- A mixture-of-experts op family, `moe` (`route`: float32 softmax and top-k, ties to the lower expert id;
  `experts`: the SiLU-gated expert MLPs), and `MoEBlock`, which holds every expert in device memory. The torch backend
  picks one of three exact strategies by the number of rows; CUDA graphs capture MoE steps of up to 32 rows.
- OLMoE (`OlmoeForCausalLM`, such as OLMoE-1B-7B) and Qwen3-MoE (`Qwen3MoeForCausalLM`, such as Qwen3-30B-A3B)
  checkpoints, with every expert in device memory. `clip_qkv` and quantized MoE checkpoints are refused with the
  reason. `ModelConfig` reads the expert fields of `config.json`.
- MiMo-7B checkpoints (`MiMoForCausalLM`, such as MiMo-7B-RL), which are Qwen2 checkpoints. The multi-token-prediction
  layer they also store (`model.mtp_layers.*`) is set aside, not loaded and not counted by `ayaka plan`; using it for
  speculative decoding is tracked in #128.
- Serving Core version 2 (#136):
  - Prompt rendering layer (`ayaka.entrypoints.render`) that inspects each chat template's thinking policy, enables
    request-scoped thinking controls (`reasoning_effort`, `reasoning`, `thinking`), `chat_template_kwargs`,
    `continue_final_message`, assistant prefill, the `developer` role, and historical reasoning turns, and keeps
    prompt tokens, parser interpretation, and structured constraint start synchronized per request.
  - Multi-family reasoning parsers with unclosed-block `tool_start` recovery (`deepseek_r1`, `deepseek_v3`, `glm45`,
    `minimax_m3`), JSON tool-call families (`hermes`, `llama3_json`, `qwen3_json`, `deepseek_json`), tagged
    Extensible Markup Language tool-call families (`qwen3_coder`, `mimo`, `glm_xml`, `minimax_m2`, `minimax_m3`,
    `deepseek_dsml`), JSON-Schema parameter coercion (`ToolSchemas`), and `ToolStrictLevel` grammar generation.
  - Structured output version 2 supporting regular expressions, fixed choices, custom grammars, and structural tags
    alongside JSON schema, JSON object, and tool-call grammars, plus an optional `xgrammar` compiler extra, token
    validation and rollback, and guided speculative verification windows.
  - Optional remote procedure call transport (`grpc` extra): `ayaka engine-server`, `ayaka serve --engine-grpc`, and
    the engine-free `ayaka render-server` (without `torch`).
- Speculative decoding that does not change the output (#127), **off by default**. `--speculative lookup`
  drafts by copying from the prompt and the output so far, and `--speculative token_recycling` is an
  experiment; a cost-aware or fixed controller (`--spec-controller`) picks how many draft tokens each
  request carries, and the `prediction` field of the chat API is read as a hint for the lookup. On an
  NVIDIA L4, Qwen3-8B, five alternating pairs at concurrency 1, 2 and 4: 1.00× to 4.03× over plain
  decoding at one request and no class below plain at four, so the speed part of the default-on rule
  passes; in float32 speculation emits exactly the ids of plain decoding, and in bf16 its differences
  are near ties that plain decoding also moves when the batch changes. It stays off by default until a
  pull request of its own changes that; `docs/EXPERIMENTS.md` has every number and what was not run.
- Speculative decoding on requests with structured output (#127, #136): each row of a verify window is
  masked by the request's grammar after the drafts before it, a draft is cut before the first token the
  grammar refuses, and only accepted tokens advance the grammar. Requests with a repetition, frequency
  or presence penalty still do not speculate.
- Multi-token-prediction drafting for MiMo-7B checkpoints (`--speculative mtp`, #128), which uses the
  prediction layer the checkpoint stores. On an NVIDIA L4 with MiMo-7B-RL at one request, one run per
  variant: 1.43× over plain decoding, but the draft is accepted 0.64 to 0.74 of the time against the
  model card's 0.90, which the alignment gate of #128 treats as a defect still to be traced, so it
  stays off by default. The memory plan understates what the drafter takes from the KV cache (5.8%
  planned, 18.8% in the running engine).
- DFlash block drafting for Qwen3 and Llama-3.1 checkpoints (`--speculative dflash --spec-draft-model
  REPO`, #129) with the `z-lab` DFlash checkpoints, loaded without running their code. On an NVIDIA
  L4, one request, one run per arm: 1.51× over plain on Qwen3-8B and 2.31× on Llama-3.1-8B-Instruct,
  and the drafter takes about half of the KV capacity (30,368 to 14,592 tokens on Qwen3-8B). On
  Qwen3-8B it is 0.75× of the reference loop of the DFlash repository on a code-edit prompt and 0.93×
  of lookup on a reasoning prompt, so it stays off by default; `docs/EXPERIMENTS.md` has the numbers.

### Fixed

- `tool_choice: "none"` (OpenAI Chat Completions and Responses) and `{"type": "none"}` (Anthropic Messages) dropped
  the tool definitions from the prompt, so a session switching from `auto` to `none` lost its prefix cache from the
  tool block on (12 of 168 prompt tokens cached instead of 168 in the tiny-model test). The tools now stay in the
  prompt; no call is parsed, and with a one-token opening marker (`hermes`) the answer ends at that marker.

- The torch backend's decode attention no longer runs out of GPU memory on long-context models (#122). It gathered
  every request's whole block table, sized for the model's full context, into float32 at once: for Llama-3.2-1B
  (131,072 tokens) with 4 requests, a decode step peaked at 3,201 MiB, which the memory plan does not count. It now
  walks the table in chunks of at most 64 MiB of keys with an online softmax, and the same step peaks at 232 MiB. The
  flashinfer backend was not affected.

- The start-up memory check no longer fails for an engine built in a process that already used the GPU (#123). The
  start-up run read the allocator while it still cached the run's freed scratch and counted that cache as workspace;
  capturing CUDA graphs then gave it back, so the allocator held less than the ledger. On an NVIDIA L4 the sixth
  engine built in one test process was 402 MiB short against a 336 MiB tolerance. The cache is now released before
  the reading, as the capture does.

- An engine that captures CUDA graphs no longer leaves about 100 MiB of GPU memory behind after it shuts down. The
  warm-up before each capture ran on a new CUDA stream, and PyTorch keeps a cuBLAS workspace (8,519,680 bytes on an
  NVIDIA L4) for every stream that ran a matrix product until the process exits: 12 of them, 97.5 MiB, per engine
  with Llama-3.2-1B and four decode buckets. Every capture on a device now warms up on one shared stream, so the
  process keeps one such workspace per device.

## 0.1.0 (not published on PyPI)

On an NVIDIA L4 24 GB, Ayaka reads a 4,096-token prompt of Llama-3.1-8B-Instruct in fp16 at 2,393 tok/s and
generates 15.1 tok/s after it, 0.93× the generation speed of llama.cpp on the same card and model in f16
([bench result](https://github.com/gityuko-hb/ayaka/blob/2a0470dfb668802b9f965520a541ff14eb46dde9/benchmarks/results/2026-11-23-nvidia-l4/llama-3.1-8b-instruct/results.json),
[comparison](https://github.com/gityuko-hb/ayaka/blob/2a0470dfb668802b9f965520a541ff14eb46dde9/benchmarks/results/2026-11-23-nvidia-l4/compare-llama-cpp-f16-llama-3.1-8b.json); both measured at commit
`46437b4`, before the SentencePiece grammar fix of #106, which leaves byte-level tokenizers such as Llama 3's unchanged).

The distribution is named `ayaka-llm`, because the name `ayaka` is taken on PyPI. The package is still imported as
`ayaka` and the command is still `ayaka`. This version is installed from a checkout ([Install](docs/INSTALL.md)).

### What 0.1.0 does

- Runs Llama-architecture checkpoints (and GPT-2 on the CPU) in fp16 or bf16 on an NVIDIA GPU through flashinfer and
  CUDA graphs, with a hash-chain prefix cache, chunked prefill and several sequences per request.
- `ayaka serve` answers OpenAI (Chat Completions, Completions, Responses) and Anthropic (Messages) clients, with
  streaming, tool calls (`hermes` and `llama3_json`), reasoning sections and, with the `structured` extra, JSON answers
  and forced tool calls checked by a grammar.
- `ayaka plan` prints whether a model fits before anything is loaded; `ayaka info` and `ayaka config show` print the
  machine and the settings.
- `ayaka connect` writes, checks and observes the configuration of Claude Code, Codex and OpenCode.
- `ayaka bench` measures prompt read, generation, the first token, a short agent session and peak memory, with two
  sanity checks, and writes every raw run to `results.json`.

What runs where, and the result file behind every number, is in [Capabilities](docs/CAPABILITIES.md).

### Limits

- Only Llama-architecture models run on the GPU. Other families are not supported yet.
- Linux and WSL2 only; there is no native Windows build.
- There are no native (C++/CUDA) extensions of Ayaka's own yet; the GPU kernels come from flashinfer and PyTorch.
- There is no preemption yet. A prompt longer than the KV cache is refused; when running requests together run out of
  KV cache memory, the lowest-ranked one ends early with `length` and a note that memory was the limit.
