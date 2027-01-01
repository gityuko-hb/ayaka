# Installing Ayaka

Ayaka is in early development. Its distribution name is `ayaka-llm` (the name `ayaka` is taken on PyPI); the package
it installs is still imported as `ayaka` and the command is still `ayaka`. Version 0.1.0 is not published on PyPI, so
it is installed from a checkout with [uv](https://docs.astral.sh/uv/). Every command below runs from the checkout's root.

## 1. Get the code and uv

```sh
git clone https://github.com/gityuko-hb/ayaka.git
cd ayaka
```

Install uv by following its own instructions if `uv --version` does not answer. Do not call `pip` or activate the
virtual environment by hand: `uv sync` creates `.venv` and `uv run` uses it.

## 2. Pick the extras

PyTorch comes from an extra, never from the base install; pick **one** of `cpu` and `cu130`.
The extras fall into three groups — one extra per real install decision.

**Accelerator** — pick exactly one of the torch extras; `flashinfer` is Linux/WSL2 only:

| Extra | What it adds | When |
| --- | --- | --- |
| `cpu` | PyTorch for the CPU | no NVIDIA GPU, or CI |
| `cu130` | PyTorch built for CUDA 13.0 | an NVIDIA GPU (not with `cpu`) |
| `flashinfer` | the flashinfer attention backend | Linux or WSL2 with `cu130`; needs `nvcc` on `PATH` |

**Tokenizers** — either or both; `import ayaka` and the tests need neither:

| Extra | What it adds | When |
| --- | --- | --- |
| `hf` | transformers, tokenizers, huggingface-hub | Hugging Face tokenizers and downloads from the Hub |
| `tiktoken` | tiktoken and jinja2 | tiktoken-based tokenizers |

**Server** — either or both; `structured` is engine-level and works from `ayaka run` too:

| Extra | What it adds | When |
| --- | --- | --- |
| `serve` | aiohttp, for `ayaka serve` | serving HTTP clients |
| `structured` | llguidance, for JSON answers and tool grammars | `response_format`, `tool_choice`, strict tools (default backend) |
| `xgrammar` | xgrammar, optional second grammar compiler | `--structured-backend xgrammar` |
| `grpc` | grpcio and protobuf, for remote engine/render services | `ayaka engine-server`, `ayaka render-server`, `--engine-grpc` |

A machine with an NVIDIA GPU under Linux or WSL2, serving coding tools:

```sh
uv sync --extra cu130 --extra flashinfer --extra serve --extra structured --extra hf
```

A machine without a GPU:

```sh
uv sync --extra cpu --extra serve --extra structured --extra hf
```

### Optional native backends in a source checkout

The Python package uses Hatchling. A regular install does not build the CUDA library or
the Rust scheduler. The default ops backend is `torch` and the default scheduler is Python.

For the CUDA backend, install CMake 3.25 or newer, a CUDA toolkit with `nvcc` and a compatible
C++ compiler. Build for your GPU's compute capability. For example, for SM 8.6 run:

```sh
uv run python csrc/build_kernels.py --archs 86
```

Without `--archs` the library holds code for SM 8.0, 8.6, 8.9 and 9.0, and with CUDA 12.8 or newer
also for SM 10.0 and 12.0. That build takes longer and makes a larger file. `--usage` prints the
registers, shared memory and stack of every kernel.

The script stages the shared library in the CUDA backend's `_lib` directory. Use
`--device cuda --backends cuda,torch` to select CUDA first and keep Torch available for
other operations. To use SealKV, choose `--kv-dtype sealkv_k4v4`, `sealkv_k4v2` or
`sealkv_k2v2`. SealKV supports `--host-kv` on CUDA with prefix caching and
`--host-kv-codec raw`. MTP speculation is unsupported with SealKV.

With `cuda,torch`, the native sampler uses the same Philox counters for plain decoding and
speculative verification. It builds a per-bin associative histogram directly over the
unsorted logits and sorts only the boundary bins in shared memory, avoiding a full-vocabulary
GPU sort across all batch sizes and vocabulary widths. Rebuild older libraries to enable it
(older libraries without `ayaka_hist_sample` fall back to the sorted scan up to 262,144
tokens, and libraries without native sampling use Torch). Keep the same backend when
comparing seeded outputs because floating-point rounding can change a token near a CDF
boundary.

For dense FP32 models on `cuda,torch`, rebuild the native library to use
batch-independent dot products. Each warp reduces the input features in the
same order for prefill, decode and speculative verification. The kernel takes
contiguous, 16-byte aligned weights with an input width divisible by four.
Older libraries and other weight layouts use fixed eight-row matrix multiplies.
Decode uses the same per-query attention reduction as verification. Seeded
outputs can change across builds. FP16, BF16 and quantized projections keep
their existing dispatch.

Use `--disk-kv-dir DIR` to persist completed text prefix blocks across restarts. Choose a
private directory on trusted local storage. The cache contains sensitive model activations
and is unencrypted. Set `--disk-kv-max-mb` to bound its size. Disk caching requires prefix
caching, safetensors and one full-attention KV group without vision, recurrent state or
speculation. Persistent prefixes do not increase the active context limit.

Each engine locks its disk directory while it is open. Use a separate directory per
engine. The following settings are optional.

- `--disk-kv-tenant-max-mb` limits stored bytes per model prefix identity and cache salt
  within the global limit. Assign salts in trusted application code. Requests without
  a salt share a budget. This limit does not authenticate tenants or reserve space.
- `--disk-kv-ttl-seconds` expires records by age since writing. Ayaka checks expiry at
  startup and on access. A hit does not reset the timer.
- `--disk-kv-fsync` flushes each record before replacing the published file. On POSIX
  it also syncs the directory after replacement. This can slow writes. A crash can
  still lose queued writes. Treat this cache as disposable even with syncing enabled.

When serving with Prometheus, inspect `ayaka_kv_ssd_writes_dropped_total`,
`ayaka_kv_ssd_write_errors_total` and `ayaka_kv_ssd_pending_bytes` to distinguish
queue pressure from failed writes. Promotion counters use blocks as the unit:
`ayaka_kv_host_promotions_total` counts raw `HostKVStore` transfers back to device
(including non-SealKV and SealKV raw sink/window blocks), while
`ayaka_kv_ram_promoted_blocks_total` counts committed prefix blocks restored from
host RAM (including SealKV compressed middle blocks).

At startup, Ayaka identifies each weight shard using file metadata, its safetensors header
and samples of the tensor data. Use a separate cache directory when replacing weights in
place. Writes run in the background and may be dropped when the queue is full. Once Ayaka
has measured prefill speed, it can skip a disk read when recomputing the prefix is cheaper.

SealKV can restore a complete snapshot when the prompt matches the saved prefix at its
block boundary. The snapshot includes the initial raw blocks (the sink), the compressed
middle and the recent raw window. If the snapshot is incomplete or the prefix diverges,
Ayaka reuses only matching sink blocks and recomputes the rest.

For the optional Rust scheduler, install a Rust toolchain and build the Python extension
from the workspace in this checkout:

```sh
uv run --with maturin maturin develop --release --manifest-path rust/crates/ayaka-native/Cargo.toml --features extension-module
```

Select `--scheduler-backend rust` for text-only, standard KV decoding with one step in flight.
The engine falls back to Python when the binding is unavailable or the configuration needs
speculation, vision, recurrent state, SealKV, host or disk KV, shared loop blocks or multiple steps
in flight. Check the startup log to see which scheduler is active. The Rust scheduler does
not support dynamic pool resizing or prefix prewarming.

## 3. WSL2

- Install the NVIDIA driver on Windows; WSL2 uses it, and nothing NVIDIA is installed inside Linux except the CUDA
  toolkit when `flashinfer` has to compile (`nvcc` on `PATH`).
- Keep the checkout and its `.venv` in the Linux file system (for example `~/ayaka`), never under `/mnt/c` or
  `/mnt/d`: a virtual environment shared with Windows breaks, and file access across the boundary is slow.
- The Hugging Face cache defaults to `~/.cache/huggingface` inside Linux; keep it there for the same reason.
- WSL2 gives Linux a share of the machine's memory; `free -g` shows it, and a model that needs more RAM than that
  will not load (see [TROUBLESHOOTING.md](TROUBLESHOOTING.md)).

## 4. Check the installation

```sh
uv run ayaka --version
uv run ayaka info
```

`ayaka info` lists the PyTorch build, the devices it sees, the backends, which extras are installed and the
directories Ayaka uses. A GPU missing from its `device` line will not be used.

## 5. First run

Before loading a model, ask whether it fits:

```sh
uv run ayaka plan HuggingFaceTB/SmolLM2-135M --device cuda --dtype fp16
```

`plan` reads `config.json` only and never downloads (a repo id must already be in the Hub cache; otherwise point it
at a local directory). Exit code 5 means it does not fit, with the shortfall and ways out.

Then generate a first answer (this downloads the model unless `--offline` is given):

```sh
uv run ayaka run HuggingFaceTB/SmolLM2-135M --device cuda --dtype fp16 -p "Say hello."
```

and serve it to OpenAI and Anthropic clients on `127.0.0.1:8000`:

```sh
uv run ayaka serve HuggingFaceTB/SmolLM2-135M --device cuda --dtype fp16
```

For a coding tool, continue with `ayaka connect` ([AI_SETUP.md](AI_SETUP.md) has the whole sequence).
