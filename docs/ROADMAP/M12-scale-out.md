# M12 — Scale-Out (`v0.3.0-a1`)

- **Goal:** Scale Ayaka beyond a single GPU (Pipeline, Expert, then Tensor Parallelism) and run
  **Amazon Ergo**, a ~1-trillion-parameter-class MoE, on 8 GPUs or on 2 GPUs with a large host RAM;
  then evaluate Prefill/Decode (P/D) disaggregation and multi-node serving.
- **Status:** Planned (not filed yet). Target changed from `Kimi K3` to Ergo, and the order from
  TP-first to PP/EP-first, on `2026-12-12`.
- **Target Checkpoint:** `v0.3.0-a1` (leading into `0.3.0` alongside M13)
- **Representative Architecture Target:** `Amazon-FMR/Ergo` (MXFP4, 64 layers, 256 experts, top-8).

## Exit Conditions

1. 2-GPU pipeline and expert parallelism emit **identical greedy tokens** to one GPU on a tiny MoE at
   the same batch shapes. Tensor parallelism changes the order of floating-point sums, so it is gated
   on first-token KL instead.
2. A **tiny Ergo** matches the `transformers` reference on CPU, and on 2 GPUs.
3. The `Ergo` checkpoint runs end to end on **8 GPUs, or on 2 GPUs + 768 GB of RAM**, with a tok/s
   floor written before the run.
4. P/D disaggregation and a 2-machine run each end in a measured result or in a recorded deferral.
5. `ayaka plan --distributed` prints a verified PP/EP/TP placement plan.

## Architecture

### Ergo in numbers

From its `config.json` and reference code; the totals are computed.

| Piece | Value |
| --- | --- |
| Experts | 63 MoE layers x 256 experts x 35.65 MB = **575 GB** |
| Everything else ("spine") | **46.7 GB** |
| Total | 621.7 GB (579 GiB) |
| Read per token | 18.0 GB of experts + 42 GB of spine, about 60 GB |
| Attention | GQA; 3 of 4 layers use a 512-token sliding window, so KV is small |
| Experts | `relu2`, no gate, an output RMSNorm **per expert** |
| Routing | sigmoid top-8, bias, scale 2.83 |
| Residuals | learned gate per dimension, kept in fp32 |
| Drafter | `Ergo-dspark`, 3.24B parameters, 6.5 GB |

Ergo needs neither sparse attention nor n-gram tables nor the SSD tier. What it needs is M9's expert
pool, M11's MXFP4 experts, and more than one GPU.

### Placement

```text
   8 GPUs x 80-96 GB                             2 GPUs x 80 GB + 768 GB RAM

   every expert in VRAM                          spine and hot experts in VRAM, the rest in RAM
   +------+------+     +------+                  +---------------+   +---------------+
   | GPU0 | GPU1 | ... | GPU7 |                  | GPU0          |   | GPU1          |
   | spine 1/8, experts 1/8   |                  | layers 0-31   |   | layers 32-63  |   PP
   +------+------+     +------+                  | pool: experts |   | pool: experts |   EP adds reads
     EP: a token's rows go to                    +-------+-------+   +-------+-------+   from the other
     the GPU holding the expert                          | PCIe              | PCIe        GPU's pool
                                                 +-------+-------------------+-------+
                                                 |       host RAM: all 575 GB        |
                                                 +-----------------------------------+
```

| Machine | Computed ceiling |
| --- | --- |
| 8 x 80–96 GB, all experts in VRAM | ~30 tok/s |
| 2 x A100 80 GB + 768 GB RAM, PP | ~1.6 tok/s |
| the same, EP | ~3 tok/s |
| the same, CPU computes the misses (opt-in, not token-identical) | ~16–28 tok/s |

The two-GPU rows assume a 60% hit rate, 12.3 GB/s per PCIe link and 200 GB/s of RAM bandwidth. None of
these are measured; step 1 replaces them with the planner's numbers.

### Order: PP, then EP, then TP

1. **Pipeline (PP)** splits the layers in one process. It needs one small copy per split and no
   collective, so it works without NVLink and keeps tokens identical.
2. **Expert (EP)** extends M9's residency table with "another GPU": the pools of all GPUs become one,
   so fewer misses go to RAM. Rows are exchanged, then summed in the same fixed order.
3. **Tensor (TP)** comes last: it needs collectives inside every layer, and its reduced sums are not
   bit-identical to one GPU's.

Communication uses `torch.distributed` with NCCL. `kernel-ops` has its own communication kernels, but
they measured 0.87x NCCL on large all-reduces and 0.56x on the combined comm-GEMM; they are not used.

## Decisions to Measure

- PP vs EP on consumer dual-GPU rigs without NVLink (e.g., 2x 24 GB over PCIe).
- Whether CPU compute for misses (M9 step 5) should be built for Ergo: it is the difference between
  ~3 and ~16+ tok/s on two GPUs.
- Whether P/D disaggregation pays at 2 GPUs vs only at higher concurrency/node scale.
- Whether Vulkan or Metal justifies maintenance cost (strictly conditional on real test hardware).

---

## Execution Nodes (6 Nodes)

### `M12-N01` — Distributed Planner (`ayaka plan --distributed`) & Comms Contract
- **Status:** `BLOCKED`
- **Depends On:** `M9-N05` (the cost model; does not wait for the `0.2.0` release)
- **Hardware:** `CPU`
- **Touches:** `python/ayaka/entrypoints/cli/_plan.py`, `python/ayaka/distributed/`, `python/ayaka/configs/`, `tests/distributed/`
- **Deliverable:**
  - `ayaka plan --distributed` outputting PP / EP / TP memory, communication volume, and device
    placement plans without downloading weights.
  - Clean `ayaka.distributed` comms abstraction (`torch.distributed` process groups, lazily imported
    so single-GPU & CPU installs stay zero-overhead).
- **Exit Check:** Unit tests verify PP/EP/TP memory math and CLI output against Ergo's config;
  `import ayaka` remains torch-free.

### `M12-N02` — Pipeline Parallelism in One Process
- **Status:** `BLOCKED`
- **Depends On:** `M12-N01`, `M11-N08`
- **Hardware:** `2+ GPU`
- **Touches:** `python/ayaka/model_loader/`, `python/ayaka/execution/`, `python/ayaka/kvcache/`, `python/ayaka/distributed/`, `tests/e2e/`
- **Deliverable:**
  - Layers, their KV and their expert pool placed per GPU; hidden states copied at each split; CUDA
    graphs captured per GPU.
- **Exit Check:** 2-GPU PP emits **identical greedy tokens** to 1-GPU execution on a dense model and
  a tiny MoE; throughput recorded in `docs/EXPERIMENTS.md`.

### `M12-N03` — Expert Parallelism (EP) over a Shared Expert Pool
- **Status:** `BLOCKED`
- **Depends On:** `M12-N02`, `M9-N05`
- **Hardware:** `2+ GPU`
- **Touches:** `python/ayaka/layers/ffn/moe.py`, `python/ayaka/distributed/`, `python/ayaka/memory/`, `python/ayaka/metrics/`
- **Deliverable:**
  - "Another GPU" as a place in the M9 residency table, exchange of rows between GPUs, placement by
    measured expert frequency, and load-imbalance telemetry per GPU.
- **Exit Check:** Multi-GPU EP matches single-GPU `fused` greedy tokens on a tiny MoE; hit rate and
  tok/s against PP alone recorded on a real MoE checkpoint.

### `M12-N04` — Amazon Ergo
- **Status:** `BLOCKED`
- **Depends On:** `M12-N03`, `M11-N04`. The model code and its tiny parity suite need only `M9-N02`
  and can be written earlier, on CPU.
- **Hardware:** `CPU` (tiny model); `8-GPU` or `2 GPU + 768 GB RAM` (checkpoint)
- **Touches:** `python/ayaka/models/ergo.py`, `python/ayaka/weights/`, `python/ayaka/speculative/`, `tests/models/`, `tests/e2e/`, `docs/CAPABILITIES.md`
- **Deliverable:**
  - Ergo model class: sliding + global GQA, sigmoid top-8 routing, ungated `relu2` experts with their
    own output norm (a `torch` operation after the second Marlin product), fp32 residual gates; DSpark
    drafting once the base model runs.
  - Read Ergo's license before any public claim or artifact that uses its weights.
- **Exit Check:** Tiny Ergo matches `transformers`; the real checkpoint runs on the machine above and
  passes sanity checks, with its runs reported in the PR.

### `M12-N05` — Intra-Node Tensor Parallelism (TP)
- **Status:** `BLOCKED`
- **Depends On:** `M12-N02`
- **Hardware:** `2+ GPU`
- **Touches:** `python/ayaka/layers/`, `python/ayaka/models/`, `python/ayaka/distributed/`, `tests/e2e/`
- **Deliverable:**
  - Column/row-parallel linear and sharded attention/MLP layers with all-reduce synchronization
    compatible with CUDA graph capture and position-keyed RNG.
- **Exit Check:** First-token KL against 1 GPU inside a threshold written before the run; multi-GPU
  throughput & PCIe/NVLink scaling recorded in `docs/EXPERIMENTS.md`.

### `M12-N06` — P/D Split, Multi-Node, Non-CUDA Backends & `v0.3.0-a1` *(GATED)*
- **Status:** `GATED`
- **Depends On:** `M12-N04`, `M12-N05`
- **Hardware:** Conditional (2+ GPU, two machines, Apple Silicon / Vulkan GPU)
- **Touches:** `python/ayaka/kvcache/`, `python/ayaka/distributed/`, `python/ayaka/ops/backends/`, `docs/ROADMAP/decisions.md`
- **Deliverable:**
  - Each of these is built only if a measurement and real hardware justify it, and otherwise deferred
    in `decisions.md`: KV transfer between prefill and decode workers with a pre-registered 2-GPU
    benchmark; a 2-machine benchmark; a Vulkan or Metal backend. Tag `v0.3.0-a1`.
- **Exit Check:** M12 exit conditions 1–5 verified; tag `v0.3.0-a1`.

## Risks

- Lack of multi-GPU / multi-node hardware for routine regression testing.
- Ergo on two GPUs staying near 3 tok/s if CPU compute for misses is not built.
- Distributed error handling complicating single-GPU simplicity.
- Premature non-CUDA backends diluting focus from NVIDIA GPUs.
