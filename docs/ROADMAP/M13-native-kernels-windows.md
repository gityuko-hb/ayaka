# M13 — Native Kernel Engine (`kernel-ops`) & Windows Native (`0.3.0`)

- **Goal:** Give Ayaka a native CUDA backend (`kops`) built from the separate
  [`kernel-ops`](https://github.com/Yumeio/kernel-ops) repository, and deliver **native Windows GPU
  support without WSL2** — shipped as **`ayaka-llm 0.3.0`**.
- **Status:** Step 0 is ready (the fast quantized kernels milestone is merged). Decided on
  `2026-12-12`: kernels live in a separate project, rewritten gradually, instead of `csrc/` inside
  Ayaka. How Ayaka loads them (the binding below) is settled in step 0.
- **Target Release:** **`ayaka-llm 0.3.0`** (combined with M12 Scale-out). Steps 0 and 1 run much
  earlier, because M9 and M11 need the MoE kernels.

## Exit Conditions

1. The `kops` backend passes full op-parity suites on both Linux and **native Windows (no WSL2)**.
2. GPU e2e, CUDA graph capture, `ayaka bench`, and `ayaka connect --check` (7/7) pass on native
   Windows.
3. `import ayaka` continues to succeed cleanly on machines without CUDA, `torch` or the kernel wheel.
4. Linux and Windows wheels of both projects install cleanly into fresh environments and pass smoke +
   GPU validation.

## Architecture

### Two repositories

```text
   kernel-ops (Apache-2.0)                          Ayaka
   +-----------------------------------+            +---------------------------------------+
   | csrc/<family>/*.cu   C++ launchers|            | ayaka.ops          contracts          |
   | bindings/c_api/kops_c.h  C ABI    |  wheel     | ayaka.ops.backends                    |
   | tests/unit/*.cc      ctest        | ---------> |   torch | flashinfer | triton | kops  |
   | -> libkops_cuda_<arch>.so / .dll  | ayaka-cuda |   kops: ctypes, no torch linkage      |
   +-----------------------------------+            +---------------------------------------+
```

- **Ayaka's build does not change:** hatchling, CPU-only CI and a torch-free `import ayaka` stay.
- **`kops` is an optional extra** that pins the kernel wheel exactly, like `flashinfer` today.
- **Binding: C ABI + `ctypes`.** The library never links `torch`, so one wheel serves several PyTorch
  releases. Ayaka passes device pointers, shapes and the current stream.
- **At load**, the backend compares `kops_abi_manifest` (ABI version and struct sizes) and the card's
  architecture. On any mismatch it raises `CapabilityError` and Ayaka falls back to another backend,
  with the reason shown by `ayaka info`.
- **Inside CUDA graphs**, the Python call runs once, at capture. The launch context is made before
  capture starts, because `kops_make_launch_context` queries the device.

Why not the alternatives:

| Option | Cost |
| --- | --- |
| `csrc/` in Ayaka + `scikit-build-core` (the previous plan) | Every Ayaka build needs a CUDA toolchain or a second build path; kernel work and engine work share one CI without GPUs. |
| `torch.library` custom ops or `nanobind` + torch headers | The wheel is tied to each PyTorch minor release. |
| **C ABI + `ctypes`** | One thin function per kernel to write, and no type checking across the boundary: hence the manifest and the checks in `kops_c.cpp`. |

### What must be added first

`kernel-ops` at `5c46e6d` declares its C ABI (version 9) but does not implement it: there is no
`kops_c.cpp`, no shared-library target, and no entry point for any kernel family. Its own roadmap adds an
entry only when a real consumer exists; Ayaka becomes that consumer.

Its roadmap names CUDA 12.9 as the main toolkit, but its benchmarks were built with CUDA 13.4 next to
`torch 2.14.1+cu130`, so building with the same major version as Ayaka's `cu130` extra works.

### One kernel at a time

The kernels are rewritten gradually, so Ayaka never waits for a complete library and never switches
over in one go. `ayaka.ops` already picks a backend per family: `kops` takes a family when its kernel
passes the gate below, and `torch`, `flashinfer` or `triton` keeps every family it has not taken. A
missing or refused kernel therefore costs speed, not function. The one exception is 4-bit MoE experts,
which no other backend runs.

### Gate for every kernel

A kernel becomes usable in Ayaka in four steps, and none may be skipped:

1. a numerical test in `kernel-ops` on the architecture it will run on;
2. a C entry point;
3. parity with the `torch` backend in Ayaka, eager and inside a captured CUDA graph;
4. a before/after measurement on L4 or A100. Only then may it become the default.

### Which kernels, and which not

| Kernel | Verdict | Reason |
| --- | --- | --- |
| `marlin_moe_gemm`, `align_block_size`, `fp4_to_marlin` | **first** (M9, M11) | no other backend offers 4-bit MoE; **`marlin_moe_gemm` has no test yet** |
| DSA, mHC, attention-residual kernels | M11 | written and tested on an RTX 5060 Ti, never on A100/L4 |
| Dense Marlin W4A16 | step 4 | Ayaka is at 0.75x of llama.cpp (Q4_K_M) with Triton on L4; no kernel-ops test yet |
| Sampler | step 3 | 6.4x PyTorch on an RTX 5060 Ti; needs an external uniform, as Ayaka's RNG requires |
| Paged attention | Windows only (step 2) | FlashInfer covers Linux; prefill measured 0.70–0.94x PyTorch SDPA |
| Megakernel, GGUF products, comm-GEMM, large all-reduce | no | slower than what they replace (6.6–22.9x, 1.1–2.5x, 0.56x, 0.87x NCCL) |

All speeds in this table except the L4 one are `kernel-ops`' own, on one RTX 5060 Ti, from a build
with uncommitted changes that its own report calls diagnostic only.

---

## Execution Nodes (7 Nodes)

### `M13-N00` — Binding ADR, C ABI & CUDA Graph Spike
- **Status:** `READY`
- **Depends On:** `M7-N05` (merged)
- **Hardware:** `Linux GPU` + `Windows Native GPU`
- **Touches:** in `kernel-ops`: `bindings/c_api/`, `CMakeLists.txt`; in Ayaka: `docs/ROADMAP/decisions.md`, a spike branch only
- **Deliverable:**
  - Architecture Decision Record (ADR) filed as a GitHub issue: separate wheel, C ABI + `ctypes`,
    CUDA 13.x, the architecture list (`sm_80`, `sm_86`, `sm_89`, `sm_120` to start), and what happens
    on an ABI mismatch.
  - `kops_c.cpp`, a shared-library target, and entries for two kernels: `rms_norm` (the simplest
    check) and `moe::align_block_size` (the first one M9 needs).
  - A `ctypes` loader in a spike branch that captures and replays both inside a PyTorch CUDA graph.
- **Exit Check:** ADR agreed; both kernels match `torch` eagerly and in a replayed graph on Linux and
  native Windows; a wrong ABI version is refused with a clear message.

### `M13-N01` — `kops` Extra, Kernel Wheel & MoE Family
- **Status:** `BLOCKED`
- **Depends On:** `M13-N00`
- **Hardware:** `Linux GPU` + `Windows Native GPU`
- **Touches:** in `kernel-ops`: `pyproject.toml`, `tools/`, `tests/unit/`; in Ayaka: `pyproject.toml`, `uv.lock`, `python/ayaka/ops/backends/kops/`, `python/ayaka/ops/backend.py`, `tests/ops/`
- **Deliverable:**
  - A kernel wheel for Linux and Windows and an exact-pinned `kops` extra.
  - `kops` backend with `families={"moe"}` on `sm_80`+: `marlin_moe_gemm`, `align_block_size`, the
    repacking functions. Tests for `marlin_moe_gemm` and `marlin_gemm` in `kernel-ops` come first.
- **Exit Check:** Parity with the `torch` MoE backend on A100 or L4, eager and captured; `uv sync
  --extra cpu` and CPU CI unchanged; `import ayaka` works with no wheel, GPU or `torch`.

### `M13-N02` — Native Paged Attention & KV Kernels for Windows
- **Status:** `BLOCKED`
- **Depends On:** `M13-N01`
- **Hardware:** `Windows Native GPU` + `Linux GPU`
- **Touches:** `python/ayaka/ops/backends/kops/`, `tests/ops/`; entries in `kernel-ops`
- **Deliverable:**
  - Paged prefill, multi-row verify, and decode attention on native Windows, where FlashInfer does not
    run. Linux keeps FlashInfer unless step 4 of the gate says otherwise.
- **Exit Check:** Full op-parity suite green vs `torch` reference on Linux and native Windows;
  CUDA graph capture verified.

### `M13-N03` — Deterministic Sampler & Fast KV Codecs
- **Status:** `BLOCKED`
- **Depends On:** `M13-N01`
- **Hardware:** `Linux GPU` + `Windows Native GPU`
- **Touches:** `python/ayaka/ops/backends/kops/`, `tests/ops/`, `benchmarks/ops/`; entries in `kernel-ops`
- **Deliverable:**
  - Sampler taking Ayaka's position-keyed uniform draw, top-k/top-p and the grammar bitmask.
  - FP8/INT8 KV pack/unpack and paged read kernels aimed at the `1.28–1.50×` batch-1 FP8 KV latency
    overhead observed on FlashInfer 0.7.4 in #99.
- **Exit Check:** Exact token-ID equivalence with the `torch` deterministic sampler; FP8 KV latency
  measured against the #99 baseline in `docs/EXPERIMENTS.md`.

### `M13-N04` — Native Quantized Dense Products (W4A16, FP8, Blackwell FP4)
- **Status:** `BLOCKED`
- **Depends On:** `M13-N01`
- **Hardware:** `Linux GPU` + `Windows Native GPU` (L4 / RTX 3050 / Blackwell)
- **Touches:** `python/ayaka/ops/backends/kops/`, `python/ayaka/ops/linear.py`, `benchmarks/ops/`; entries in `kernel-ops`
- **Deliverable:**
  - Dense Marlin W4A16 and FP8 products replacing Triton where they are faster, and MXFP4/NVFP4 on
    Blackwell. The MoE products moved to M13-N01 and M11-N04.
- **Exit Check:** Parity plus a measured gain over the M7 Triton baselines on L4 (34.75 tok/s for
  Qwen3-8B-AWQ, 22.85 for Qwen3-8B-FP8), re-compared with llama.cpp; runs natively on Windows.

### `M13-N05` — Native Windows GPU E2E & `ayaka connect --check` Without WSL2
- **Status:** `BLOCKED`
- **Depends On:** `M13-N02`, `M13-N03`, `M13-N04`
- **Hardware:** `Windows Native GPU`
- **Touches:** `tests/e2e/`, `docs/INSTALL.md`, `docs/TROUBLESHOOTING.md`, `docs/CAPABILITIES.md`
- **Deliverable:**
  - Full GPU e2e, CUDA graph capture, `ayaka bench`, `ayaka plan` (WDDM-aware), and `ayaka connect
    --check` (7/7) running natively on Windows PowerShell without WSL2.
- **Exit Check:** Native Windows benchmark reported in the PR with its runs and added to
  `docs/CAPABILITIES.md`.

### `M13-N06` — Release Wheels & Publish `ayaka-llm 0.3.0`
- **Status:** `BLOCKED`
- **Depends On:** `M13-N05`, `M12-N06`
- **Hardware:** `Linux CI` + `Windows CI` + `GPU validation`
- **Touches:** `.github/workflows/`, `pyproject.toml`, `python/ayaka/__version__.py`, `CHANGELOG.md`; `cibuildwheel` in `kernel-ops`
- **Deliverable:**
  - `cibuildwheel` pipelines for the kernel wheel (Linux and Windows); `ayaka-llm` stays a pure-Python
    wheel. Both verified in clean virtual environments.
  - Publish **`ayaka-llm 0.3.0`** (Scale-out + native kernels + native Windows).
- **Exit Check:** Fresh-env wheel installs pass on Linux & Windows; release notes backed by
  measured numbers.

## Risks

- Two repositories drifting apart: the exact pin and the ABI manifest are the only guards.
- The C++ runtime in the kernel library and the one in PyTorch disagreeing about a stream or a graph;
  step 0 exists to find this out early.
- Lack of hosted GPU runners on Windows CI (requires explicit local GPU validation reports per
  `CONTRIBUTING.md`).
- Wheel size limits on PyPI when bundling multiple `sm_` architectures.
- Most `kernel-ops` measurements come from one RTX 5060 Ti; `sm_80` has no validated kernel yet.
