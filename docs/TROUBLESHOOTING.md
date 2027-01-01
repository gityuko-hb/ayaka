# Troubleshooting

Each entry is a symptom, its cause and a fix. The numbers in the examples were seen on the development machine
(an RTX 3050 Laptop GPU with 4 GB under WSL2); yours will differ.

## The model does not fit

**Symptom.** `ayaka plan`, `serve`, `run` or `bench` stops with exit code 5 and a line such as

```text
DOES NOT FIT: KV floor needs 6,454 MiB, 2,948 MiB is available, 3,506 MiB short
```

**Cause.** By default every request may reach the model's whole context, and the KV cache for it must fit next to
the weights. Llama-3.2-1B-Instruct allows 131,072 tokens, which needs 6.4 GB of KV in fp16: more than a 4 GB GPU has.

**Fix.** Ask for the context you need with `--kv-reserve-tokens N`; the cache still takes every block the memory
allows, `N` is only the floor. `ayaka plan MODEL --kv-reserve-tokens N` shows the result without loading anything,
and `ayaka plan MODEL --for claude-code` (or `codex`, `opencode`) says whether a request holds that tool's prompt.

## The weights themselves do not fit: use FP8 or W4A16

**Symptom.** `ayaka plan` says the weights alone (or the weights and the shortest context you need) do not fit,
for example Phi-4 (14B) in bf16, 29 GB, on a 24 GB GPU, or an 8B model in bf16 on an 8 GB GPU.

**Cause.** 16-bit weights take two bytes per parameter.

**Fix.** Use a quantized safetensors checkpoint of the same model:

- **FP8** (`Qwen/Qwen3-8B-FP8` 128x128 block-FP8, or `compressed-tensors` per-tensor / per-row FP8 such as
  `RedHatAI/Meta-Llama-3.1-8B-Instruct-FP8` and `RedHatAI/phi-4-FP8-dynamic`). On NVIDIA `sm_89`+ GPUs
  (L4, RTX 40-series and newer), Ayaka executes FP8 weights natively through `torch._scaled_mm` and, for block
  FP8, the native CUDA library ([build it](INSTALL.md)) or Triton kernels inside CUDA graphs (1.52x to 1.60x bf16
  decode on 8B models, and 14.2 tok/s on Phi-4 14B on an NVIDIA L4; [results](https://github.com/gityuko-hb/ayaka/tree/c12a14f2a90b3e75dfad568201bda81d26d2d0bc/benchmarks/results/2026-11-29-nvidia-l4/m07-quant), [record](EXPERIMENTS.md)).
- **W4A16** (safetensors 4-bit AWQ, GPTQ, or `compressed-tensors` `pack-quantized` INT4, such as
  `Qwen/Qwen3-8B-AWQ` or `casperhansen/llama-3.2-3b-instruct-awq`). On NVIDIA `sm_80`+ GPUs (A100, RTX 30-series,
  L4, RTX 40-series) with the native CUDA library ([build it](INSTALL.md)) or the optional `triton` extra
  (`uv sync --extra cu130 --extra triton`), Ayaka repacks weights at startup and multiplies them in their packed
  form inside CUDA graphs (2.32x bf16 decode on Qwen3-8B-AWQ on L4 with Triton, fitting 8B in 5,816 MiB and 3B in
  2,148 MiB). With neither, every step dequantizes the weights.
- **Fallback on older GPUs (`sm < 80`) or CPU.** Without native GPU kernels (`sm < 80`, CPU, or `fp32`), FP8 falls
  back to slice dequantization and W4A16 falls back to reference dequantization, which is much slower than 16-bit
  weights. On `sm_80` / `sm_86` GPUs (no native FP8 tensor cores), 128x128 block FP8 runs weight-only (W8A16) on
  the native library. Other FP8 weights need `triton` for that, or fall back to slice dequantization; prefer W4A16
  on 4 to 8 GB `sm_86` cards.

## Not enough headroom for a prefill step

**Symptom.**

```text
headroom for one prefill block: need 507853888 bytes, have 332356649, short 175497239
```

**Cause.** `--memory-ratio` (0.9 by default) is the share of free memory the engine plans with; the rest is headroom
for the activations of a prefill step. After the first start-up on a machine, Ayaka measures the runtime memory and
plans with it, so a ratio that worked once can be refused on the next start.

**Fix.** Lower `--memory-ratio` (0.86 worked for Llama-3.2-1B on the 4 GB GPU after the measurement; 0.95 did not).
`ayaka plan` prints the usable memory and the headroom for a ratio.

## Prompts read at about half speed under WSL2

**Symptom.** Under WSL2, a long prompt takes about twice as long to read as it did on an earlier start with the
same flags, with no error. The start-up log reads, for example,

```text
device free cross-check: NVML 4154458112 bytes before the backend, CUDA 3459986228 bytes after it
startup run: ... runtime outside the allocator 272629760 bytes ...
```

where the runtime is well below the gap between the two free figures (here 266 MB against a gap of about 690 MB).

**Cause.** Under WSL2, NVML reports more free memory than CUDA does. Ayaka plans from the NVML figure and from the
runtime memory it measured on the previous start. When a start measured too little runtime, the plan gives the
allocator more than CUDA's free memory; the driver accepts it, prompt reading slows down, and that start measures
too little again. Seen on the development machine with Llama-3.2-1B-Instruct, `--memory-ratio 0.86
--kv-reserve-tokens 8192`: 1,900 tok/s instead of 3,400 tok/s on a 3,549-token prompt. This is a bug in the
planning, not in your setup.

**Fix.** Start once with a lower `--memory-ratio` (0.80 on the development machine), stop the server, and start
again with your usual ratio: the lower start measures the real runtime, and the next starts plan with it. If the
usual ratio then stops with "KV floor ... short", raise it a little or lower `--kv-reserve-tokens`.

## No GPU is used

**Symptom.** `ayaka info` shows `CUDA none, not usable`, or `--device cuda` fails with a capability error naming
the driver.

**Cause.** The installed PyTorch is the CPU build (`--extra cpu`), or the NVIDIA driver is not visible (on WSL2, the
Windows driver provides it).

**Fix.** `uv sync --extra cu130 ...` instead of `--extra cpu` (never both), and check `nvidia-smi` in the same shell.

## flashinfer does not load

**Symptom.** An error naming flashinfer and the remedy
`install it on Linux or WSL2 with uv sync --extra cu130 --extra flashinfer`.

**Cause.** flashinfer is Linux-only, needs the `cu130` PyTorch, and compiles kernels on first use, which needs the
CUDA toolkit's `nvcc` on `PATH`.

**Fix.** Install the extras above on Linux or WSL2, put the toolkit on `PATH` (for example
`export PATH=/usr/local/cuda/bin:$PATH`), or leave flashinfer out: `--backends torch`.

## The port is taken

**Symptom.**

```text
error while attempting to bind on address ('127.0.0.1', 8000): [errno 98] address already in use
```

**Cause.** Another server (often an earlier `ayaka serve`) listens on the port.

**Fix.** Stop it, or pass `--port N` (`--port 0` picks a free one and prints it).

## 401 from the server

**Symptom.** Every request answers 401.

**Cause.** The server was started with `--api-key` or `--api-key-file` and the client sends no key or another one.

**Fix.** Send the key as `Authorization: Bearer KEY` or `x-api-key: KEY`. `ayaka connect TOOL` writes it where each
tool expects it.

## WSL2 runs out of memory while loading

**Symptom.** The process is killed while a model loads, or the machine swaps.

**Cause.** WSL2 gives Linux a share of the machine's RAM (`free -g` shows it), and loading a model needs room for its
weights in RAM before they move to the GPU.

**Fix.** Close other programs, or give WSL2 more memory in `%UserProfile%\.wslconfig` (`[wsl2]` `memory=...`) and run
`wsl --shutdown`.

## A tokenizer, Hub or serving extra is missing

**Symptom.** An error saying a capability is not available, with a remedy such as `uv sync --extra hf`,
`uv sync --extra serve` or `uv sync --extra structured`.

**Cause.** The extra that provides it is not installed: Hugging Face tokenizers and Hub downloads need `hf`,
`ayaka serve` needs `serve`, JSON answers and forced tool calls need `structured`.

**Fix.** Run the remedy the error names (together with the extras you already use: `uv sync` removes extras that are
not listed).

## A coding tool cannot work with the server

Run `ayaka connect TOOL --check` against the running server. Each of its seven steps that fails names one fix; the
last one says whether one request holds the tool's measured prompt.

## Preflight check reports warnings or failures (`ayaka doctor`)

**Symptom.** `ayaka doctor` (or `ayaka doctor --output json`) exits with status 1 or prints `[WARN]` / `[FAIL]` lines.

**Cause.** The host environment has an issue before serving: missing CUDA PyTorch build, an NVML vs CUDA free-memory gap
exceeding 20% under WSL2, insufficient `cudaHostAlloc` pinned RAM ceiling, missing `nvcc` when `flashinfer` is
installed, low free disk space in the model cache directory, or stale runtime startup profiles.

**Fix.** Follow the `fix:` line printed under each check: for example `uv sync --extra cu130` for CPU-only torch,
lowering `--memory-ratio` (around `0.80` on WSL2) or resetting `~/.cache/ayaka/startup_profiles`, freeing cache disk
space, adding the CUDA toolkit `bin` directory to `PATH` or selecting `--backends torch`, or running
`ayaka plan MODEL` to refresh startup profiles.

## Out-of-memory recovery, preemption timeouts, and over-long inputs

**Symptom.** Requests receive `503 out_of_memory` (`Retry-After`), `408 preempted_timeout`, or stop early with
`finish_reason: "length"` even below the model's trained context limit.

**Cause.** When KV cache occupancy reaches `pressure_high` / `pressure_critical`, new waiting admissions pause and
excess requests are preempted by releasing their KV blocks (and recomputing them once space returns). If a step throws
a device out-of-memory error, the runner drops stale compiled graphs/caches, frees memory, and the scheduler preempts a
victim or halves the prefill chunk size instead of crashing the engine. A request that waits longer than
`preemption_timeout` without room fails with `408 preempted_timeout`; a single minimal request that still exhausts
device memory fails with `503 out_of_memory`. Prompts that exceed the machine context/KV limit fail with `400` by
default.

**Fix.** Reduce `--memory-ratio` slightly or lower concurrency (`--max-running`), retry `503 out_of_memory` /
`408 preempted_timeout` responses after backoff, or opt in to oldest-turn truncation on the server with
`--overlong-policy truncate` (or `truncation: "auto"` on `POST /v1/responses`).

## Requests are answered 429 although the queue is short (`--slo-admission`)

**Symptom.** With `--slo-admission` some requests get `429` and a `Retry-After` of up to 30 seconds. The message says
when the first token is predicted and what the target was, or that the KV cache is under pressure.

**Cause.** The server measures how fast it prefills and decodes, and refuses a request when the work ahead of it is
predicted to push its first token past its target: its own `ttft_slo_ms`, or `--ttft-slo-ms`. Refusing starts above
1.1 times the target and ends below 0.9 times. Requests with a negative `priority` are background work: they are
refused from 0.85 times the target, and whenever requests hold 80% of the KV cache. A request with nothing ahead of it
is always admitted, however long its prompt is, and nothing is predicted before eight prefills were measured.

**Fix.** Wait for the `Retry-After` seconds and send the request again, raise the target, or send work that can wait
without a target. Under `--scheduling-policy fcfs`, the default, everything in the queue is ahead of a new request;
with `priority` or `slo_slack` only requests of the same or a higher priority are.

## Host-RAM KV cache tiering, pinned memory limits, and runtime pool resize

**Symptom.** Enabling `--host-kv` fails with a pinned-allocation error, offloaded prefixes miss host promotion, or a
runtime KV pool resize raises `CapacityError` / `OutOfMemoryError`.

**Cause.**
- Host-RAM KV offloading is opt-in (`HostMemoryConfig.enabled = False`) and requests CUDA page-locked memory by
  default (`pinned=True`, `allow_pageable=False`), keeping `ram_keep_fraction` (default `0.20`) untouched for the OS
  and respecting container cgroup limits.
- When `RLIMIT_MEMLOCK` or host RAM headroom is constrained, pinned allocation can fail unless pageable fallback is
  permitted (`allow_pageable=True`) or `--host-kv-max-mb` is capped.
- Runtime KV pool shrink refuses (`CapacityError`) if the target usable block count cannot hold currently active and
  pinned blocks; reallocation fails cleanly (`OutOfMemoryError`) with the old pools untouched if device memory is
  exhausted.

**Fix.** Run `ayaka doctor` to verify `host_pinned_ram`, cap host usage explicitly with `--host-kv --host-kv-max-mb N`
or raise `--ram-keep`, and unpin unused prefixes or wait for running requests to finish before shrinking the KV pool.
