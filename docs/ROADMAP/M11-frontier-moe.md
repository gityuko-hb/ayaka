# M11 — Frontier MoE & Public PyPI `0.2.0` GA

- **Goal:** Run frontier-class sparse MoE models (`Qwen4-35B-A3B`, `Qwen3.8-Flash-Next`, then the
  `DeepSeek-V4.1-Flash`, `GLM-5.3-Flash` and `MiniMax-M2.5` class) on **8–64 GB** GPUs via sparse
  attention, out-of-VRAM n-gram/Engram tables, FP4 experts, and drafting over offloaded experts —
  culminating in the **first public PyPI launch: `ayaka-llm 0.2.0`**.
- **Status:** Planned (not filed yet). Architecture rewritten on `2026-12-12`.
- **Target Release:** **`ayaka-llm 0.2.0` (Public PyPI GA)**
- **Representative Architecture Targets** *(exact checkpoints pinned when M11 opens)*, in this order:

| Order | Model | Experts, 4-bit | Read per token | Ceiling at 0% hits, 12.3 GB/s | What it needs beyond M9 |
| ---: | --- | ---: | ---: | ---: | --- |
| 1 | `gpt-oss-20b` | MXFP4, fits in VRAM | — | — | step 4 only; the cheapest proof of the FP4 path |
| 2 | **`Qwen4-35B-A3B`** (main target) | ~16 GB | ~0.5 GB | ~24 tok/s | QSA (step 1) + n-gram table, 41 GB in bf16 (step 2) |
| 3 | `Qwen3.8-Flash-Next` | ~60 GB | ~1.2 GB | ~10 tok/s | same family, more RAM |
| 4 | DeepSeek / GLM / MiniMax class | — | — | — | DSA + MLA, mHC, KDA |
| 5 | `Inkling-Small` *(optional)* | ~129 GB | ~3.0 GB | ~4 tok/s | about 160 GB of RAM |

The ceilings are computed from the expert sizes, not measured.

## Exit Conditions

1. Tiny-model parity passes for each representative frontier MoE architecture, plus at least one
   real frontier checkpoint running end to end with expert offload on 8–64 GB.
2. DeepSeek-class model (MLA + sparse attention + Engram + FP8/FP4) matches on a tiny reference and
   completes a real long-context run.
3. GLM-class model (KDA + sparse attention + MLA + mHC) matches on a tiny reference.
4. Sparse attention stays inside pre-registered Needle-in-a-Haystack / RULER quality thresholds.
5. Out-of-VRAM n-gram / Engram lookup tables retrieve identically from RAM without corruption.
6. Hierarchical 3-tier (`VRAM -> RAM -> SSD`) experts emit identical tokens to `fused` on a tiny
   model, with hit rate and throughput measured on a real model.
7. DFlash / DSpark on frontier/offloaded MoE preserves exact tokens and speeds up at least one
   prompt class.
8. `ayaka plan` estimates VRAM, RAM, NVMe SSD, and expected tok/s; **`ayaka-llm 0.2.0`** passes
   clean-environment build/install verification and is published to PyPI with measured release
   notes.

## Architecture

M11 adds three things to the M9 engine and changes none of its rules.

```text
              M9 engine (expert pool, two-pass misses, streaming prefill)
                 |                     |                        |
   attention side|           embedding side                expert side
                 v                     v                        v
   N01 sparse attention      N02 n-gram / Engram       N04 FP4 experts (MXFP4/NVFP4)
   DSA: kernels written      tables in RAM             marlin_moe_gemm, group 32/16
   QSA: to be written        few rows per token        N03 SSD tier, last resort
                 \                     |                        /
                  +------> N06 model families <---------------+
                                       |
                         N05 drafting, N07 plan/bench, N08 release
```

What `kernel-ops` already has at commit `5c46e6d`, so M11 wires it instead of writing it:

| Piece | Kernel | State there (RTX 5060 Ti, against PyTorch) | Still to do |
| --- | --- | --- | --- |
| DSA sparse attention | `lightning_indexer`, `sparse_topk`, `sparse_mla` | written, tested; 12.3–12.8x, 1.27–3.76x, 2.36x (top-512) but **0.68x (top-2048)** | never run on A100 or L4; the fused V4.1 form is not implemented |
| QSA sparse attention (Qwen) | — | **does not exist** | write it, or run on `torch` first |
| mHC, attention residuals | `hyper_connection`, `attn_res` | written, tested; 2–5x, 20.9x | op contract in Ayaka |
| FP4 experts | `marlin_moe_gemm` (`kFE2M1`), `fp4_to_marlin` repack | written; the MoE product has **no test** | test, C entry, parity |
| n-gram gather | — | does not exist | not needed: a `torch` gather of 16 rows per token |

- **n-gram tables do not depend on sparse attention.** They are an embedding lookup: `Qwen4-35B`'s
  table is larger than all its experts in 4-bit, but a token reads 16 rows of it. They live in RAM
  and only the rows read cross PCIe.
- **SSD is the last resort.** It is slower than RAM, and expert reads are not sequential. It is for
  machines whose RAM cannot hold the experts; only the planner and the release wait for it.
- **FP4 on cards older than Blackwell** runs as weight-only FP4 (dequantized in registers), so it
  works from `sm_80` up. Native FP4 products need `sm_100`/`sm_120`.

---

## Execution Nodes (8 Nodes)

### `M11-N01` — Sparse Attention: DSA then QSA
- **Status:** `BLOCKED`
- **Depends On:** `M8-N02` (done), `M13-N01`
- **Hardware:** `GPU-L4` or `A100`
- **Touches:** `python/ayaka/kvcache/`, `python/ayaka/ops/`, `python/ayaka/ops/backends/`, `benchmarks/e2e/`
- **Deliverable:**
  - Sparse-attention op contract with a `torch` reference; DSA through the `kernel-ops` kernels; QSA
    on `torch` first, then as a new kernel in `kernel-ops`. QSA comes first if `Qwen4-35B-A3B` is
    still the main target when the step opens.
- **Exit Check:** Tiny parity green; long-context Needle-in-a-Haystack & RULER scores clear
  pre-registered thresholds in `docs/EXPERIMENTS.md`; DSA speed measured on A100 or L4.

### `M11-N02` — Out-of-VRAM N-gram & Engram Lookup Tables
- **Status:** `BLOCKED`
- **Depends On:** `M9-N02`
- **Hardware:** `CPU` + `GPU-L4`
- **Touches:** `python/ayaka/layers/embedding/`, `python/ayaka/memory/`, `python/ayaka/model_loader/`, `tests/layers/`
- **Deliverable:**
  - Lookup tables for n-gram and Engram conditional embeddings in host RAM, with only the rows read
    copied to the GPU; memory-mapped from disk when RAM is short; latency measured for VRAM, RAM and disk.
- **Exit Check:** Exact lookup equivalence when table resides in RAM vs VRAM; zero corruption under
  concurrent batches.

### `M11-N03` — NVMe SSD Expert Tier (Last Resort)
- **Status:** `BLOCKED`
- **Depends On:** `M9-N05`
- **Hardware:** `GPU-L4` + `NVMe SSD`
- **Touches:** `python/ayaka/memory/`, `python/ayaka/weights/`, `benchmarks/e2e/`
- **Deliverable:**
  - A third column of the M9 residency table (`VRAM -> host RAM -> NVMe SSD`) with async direct I/O,
    measuring RAM-vs-SSD crossover latency, hit rates, and SSD read amplification.
- **Exit Check:** Hierarchical SSD experts produce **identical tokens** to `fused` on a tiny MoE;
  real-model hit rate and tok/s recorded in `docs/EXPERIMENTS.md`.

### `M11-N04` — MXFP4 / NVFP4 Weights & FP4 Experts
- **Status:** `BLOCKED`
- **Depends On:** `M7-N04` (done), `M9-N02`, `M13-N01`
- **Hardware:** `A100` / `GPU-L4`; Blackwell for the native path
- **Touches:** `python/ayaka/layers/quantization/`, `python/ayaka/weights/mxfp4.py`, `python/ayaka/models/gpt_oss.py`, `python/ayaka/ops/backends/kops/`, `benchmarks/e2e/`
- **Deliverable:**
  - Load MXFP4 (group 32) and NVFP4 (group 16) checkpoints without expanding them, repack them with
    `fp4_to_marlin` at startup, and run experts with `marlin_moe_gemm`. `gpt_oss.py` expands MXFP4 on
    every call today.
- **Exit Check:** First-token KL vs the expanded path and tool-call JSON sanity gates pass;
  `gpt-oss-20b` on an A100 against today's **13.0 tok/s**, threshold written before the run.

### `M11-N05` — DFlash / DSpark & Suffix Drafting for Frontier / Offloaded MoE
- **Status:** `BLOCKED`
- **Depends On:** speculative decoding step 3 (done), `M9-N06`
- **Hardware:** `GPU-L4`
- **Touches:** `python/ayaka/speculative/`, `benchmarks/e2e/`
- **Deliverable:**
  - Extend the DFlash block drafter to frontier & offloaded MoE architectures, plus evaluate DSpark
    and suffix-tree combinations to amortize expert uploads.
- **Exit Check:** Exact token parity preserved; measurable speedup on at least one prompt class
  recorded in `docs/EXPERIMENTS.md`.

### `M11-N06` — Representative Frontier MoE Model Families
- **Status:** `BLOCKED`
- **Depends On:** `M11-N01`, `M11-N02`, `M11-N04`
- **Hardware:** `GPU 8–64 GB`
- **Touches:** `python/ayaka/models/`, `python/ayaka/weights/`, `tests/e2e/`
- **Deliverable:**
  - One PR per family, in the order of the table above: `Qwen4-35B-A3B`, `Qwen3.8-Flash-Next`,
    `DeepSeek-V4.1-Flash` (MLA + sparse + Engram + FP8/FP4), `GLM-5.3-Flash` (KDA + sparse + MLA +
    mHC), and `MiniMax-M2.5` class, each with a tiny-reference parity suite, plus real offloaded
    long-context runs on 8–64 GB GPUs.
- **Exit Check:** All tiny-model parity suites green; at least one real frontier checkpoint runs
  end to end with offload and passing sanity checks.

### `M11-N07` — Tiered `ayaka plan` (VRAM + RAM + SSD + tok/s) & Frontier E2E Bench
- **Status:** `BLOCKED`
- **Depends On:** `M11-N03`, `M11-N06`
- **Hardware:** `GPU 8–64 GB`
- **Touches:** `python/ayaka/entrypoints/cli/_plan.py`, `python/ayaka/entrypoints/bench/`, `benchmarks/e2e/`, `docs/EXPERIMENTS.md`, `docs/capabilities.toml`, `docs/CAPABILITIES.md`
- **Deliverable:**
  - `ayaka plan` outputs full 3-tier memory budget (`VRAM`, `RAM`, `SSD`) and predicted tok/s
    estimates from the M9 cost model; refreshed benchmark suite against `llama.cpp`, Strata, and FreeToken.
- **Exit Check:** `ayaka plan` estimates match observed startup/offload telemetry; all frontier
  numbers reported in their PRs with the individual runs.

### `M11-N08` — Public PyPI Release Gate: `ayaka-llm 0.2.0` GA
- **Status:** `BLOCKED`
- **Depends On:** `M11-N05`, `M11-N07`, `M10-N05`
- **Hardware:** `CPU` + `GPU-L4` + `GPU-4GB-WSL2`
- **Touches:** `python/ayaka/__version__.py`, `.github/ISSUE_TEMPLATE/`, `README.md`, `docs/INSTALL.md`, `docs/TROUBLESHOOTING.md`, `docs/CAPABILITIES.md`, `CHANGELOG.md`
- **Deliverable:**
  - Add community benchmark issue form, reproducible test-request template, and intake workflow.
  - Bump version to `0.2.0`, verify clean-environment install of built `sdist` & `wheel`
    (`uv build`) with CPU and CUDA extras, audit every public doc (`tests/test_docs.py` green).
  - If the `kops` extra is documented in the release, the kernel wheel it names is on PyPI first.
  - Publish **`ayaka-llm 0.2.0`** to PyPI and GitHub Releases with measured release notes naming
    machine, model, and version.
- **Exit Check:** `pip`/`uv add ayaka-llm==0.2.0` installs and passes `ayaka info`, `ayaka plan`,
  `ayaka serve`, and `ayaka connect --check` cleanly; all M4–M11 exit conditions verified.

## Risks

- Sparse attention silently dropping essential symbol definitions in long coding contexts.
- QSA has no kernel anywhere in `kernel-ops`; on `torch` it may be too slow for `Qwen4-35B-A3B`.
- NVMe SSD wear and tail-latency spikes under poor expert locality.
- FP4 quantization degrading strict JSON/tool-call schema adherence.
- Complexity of coordinating block speculation over offloaded experts.
