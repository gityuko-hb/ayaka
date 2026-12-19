# M9 — MoE on Small Machines (`v0.2.0-a6`)

- **Goal:** Run MoE models larger than available VRAM (e.g., `Qwen3-30B-A3B` in 4-bit on 8–24 GB VRAM
  + 32–64 GB RAM, or `OLMoE-1B-7B` on 4 GB VRAM) with experts stored in host RAM and cached on the
  GPU — measured head-to-head against **Strata** and **FreeToken** on the same card.
- **Status:** Planned (not filed yet). Step 1 is ready. Architecture rewritten on `2026-12-12`.
- **Target Checkpoint:** `v0.2.0-a6`
- **Leverage from M7:** M3 (#121) showed `Qwen3-30B-A3B` in bf16 needs `61.06 GB` (`57.98 GB` of
  experts), more than the 56.9 GB of host RAM on that machine. In 4-bit the experts take about 15 GB.
- **Needs from M13:** the 4-bit expert kernel (`marlin_moe_gemm`) comes from the `kernel-ops`
  repository through native kernel engine steps 0 and 1. The 16-bit path needs only `torch`.

## Exit Conditions

1. `offload` produces **identical token IDs** to `fused` on a tiny MoE and on `OLMoE-1B-7B` with a
   constrained GPU expert cache. Both runs use the same batch shapes: in bf16, different batch shapes
   alone change tokens (`docs/EXPERIMENTS.md`, host-RAM KV section).
2. A real MoE model larger than VRAM runs end to end with an expert cache smaller than the total
   experts and passes `ayaka bench` sanity checks.
3. `ayaka bench` records tok/s, expert cache hit rate, and host-to-device bytes copied per token.
4. The analytical miss-cost model matches measured latency across **3 distinct cache sizes**.
5. **Strata** and **FreeToken** are measured directly by Ayaka on the same machine, model, and
   recommended config and recorded in `docs/EXPERIMENTS.md`.

## Architecture

### Where an expert lives

One residency table maps every `(layer, expert)` to a place. M9 fills the first two columns, M11 adds
the SSD and M12 adds other GPUs; the table and its callers stay the same.

```text
                 residency table:  (layer, expert) -> place
        +----------------+----------------+----------------+----------------+
        |  VRAM slot     |  host RAM      |  NVMe SSD      |  another GPU   |
        |  M9 (LRU pool) |  M9 (all)      |  M11, last     |  M12 (EP)      |
        |                |                |  resort        |                |
        +----------------+----------------+----------------+----------------+
```

- **Host RAM holds every expert** in the byte layout the kernel reads (Marlin tiles for 4-bit), so an
  upload is a plain copy. Pinned when the machine allows it, pageable otherwise.
- **VRAM holds one slot pool shared by all MoE layers**, with one LRU order. FreeToken reports a 16%
  miss rate for a shared LRU pool against 62% for a fixed placement per layer (their numbers, not
  measured here). A model whose layers have different expert shapes gets one pool per shape.
- **`expert_map[layer][expert]`** is an int32 device tensor holding the slot id, or `-1` for a miss.
  `moe::align_block_size` in `kernel-ops` reads exactly this map on the device.

### One decode step

A miss is known only after the router has run, so a whole-step CUDA graph cannot cover it. The step
is captured as one graph per MoE layer segment, with one small device-to-host read in between.

```text
 graph segment L                       host                      graph segment L+1
 +----------------------------+        +--------------------+    +---------------------------+
 | attention -> router        | ids    | look up slots      |    | pass 2: rows that missed  |
 | pass 1: rows that hit      |------->| pick LRU victims   |--->| sum over k in fixed order |
 | (writes into [N*k, H])     |        | upload the misses  |    | next layer ...            |
 +----------------------------+        +--------------------+    +---------------------------+
```

- **Same tokens as `fused`:** both modes use the same kernel. Pass 1 writes the rows whose expert is
  in VRAM and skips the others; pass 2 writes only the missed rows into the same `[N*k, H]` buffer;
  the sum then runs over `k` in a fixed order. Each row is computed on its own, so the slot an expert
  sits in should not matter. This comes from reading the kernel; the parity test decides.
- **No miss, no pass 2:** a step whose experts are all in VRAM pays only the read of the ids.
- **The router of the next layer may be used to prefetch.** It is a hint and never changes a token.
- **Alternative to measure in step 3:** replay the whole-step graph, count the misses on the device,
  and run again from the first layer that missed (KV writes are idempotent). It can pay only when
  almost every step is free of misses.

### Where a miss is computed

| Path | Output | Default |
| --- | --- | --- |
| Upload over PCIe, compute on the GPU | identical tokens | **yes** |
| Compute in host RAM on the CPU | different arithmetic, so tokens may differ | opt-in, behind a first-token KL gate |

With `m` missed experts, sending `q = m x B_PCIe / (B_PCIe + B_CPU)` of them over PCIe makes both
sides finish together. `B_CPU` is the rate at which the CPU *computes* experts. Step 1 measures both
bandwidths; step 5 decides whether a CPU path is worth writing. `kernel-ops` has no CPU kernels.

### What limits the speed

```text
time per token = GPU time + (MoE layers x one D2H read) + (1 - hit rate) x expert bytes per token / B_PCIe
```

Ceilings at a 0% hit rate and the 12.3 GB/s measured on an A100 (computed, not measured):

| Model, 4-bit | All experts | Read per token | Ceiling at 0% hits |
| --- | ---: | ---: | ---: |
| `OLMoE-1B-7B` | ~3.3 GB | ~0.4 GB | ~30 tok/s |
| `Qwen3-30B-A3B` | ~15 GB | ~0.9 GB | ~13 tok/s |
| `Qwen4-35B-A3B` *(after M11 steps 1 and 2)* | ~16 GB | ~0.5 GB | ~24 tok/s |

### Prefill

A prompt chunk touches almost every expert, so prefill streams instead of caching: two staging
buffers, each holding one layer's experts, one being computed while the other is filled. The cost is
one pass over all experts per chunk, so the chunk size sets the speed. For `Qwen4-35B-A3B` the
computed ceiling is ~390 tok/s with 512-token chunks and ~6,200 tok/s with 8,192.

### Activations and norms between the two products

`marlin_moe_gemm` returns `[N*k, H]` rows before the sum. The SiLU gate, gpt-oss's swiglu, `relu2`
and Ergo's per-expert output norm are therefore plain `torch` operations between or after the two
products. A fused kernel for them is an optimization, never a blocker.

## Decisions to Measure

- Safe pinned-RAM ceiling on WSL2 vs native Linux for large expert stores (Strata's documentation
  says about 1 GB under WSL2).
- `B_PCIe` at expert-sized copies, `B_CPU`, and the cost of one device-to-host read per MoE layer.
- Segmented graphs vs whole-step replay with retry.
- Profile-guided + decay eviction vs LRU; VRAM split between expert cache and KV pool. Today
  `plan_budget` would give the expert cache everything above the KV floor, which is wrong for agents.
- Whether two layers of staging buffers fit alongside KV on a 4 GB Tier 1 card.
- Whether MTP or DFlash pays on offloaded MoE.

---

## Execution Nodes (7 Nodes)

### `M9-N01` — PCIe, Pinning, CPU & D2H Probe, Target MoE Selection
- **Status:** `READY`
- **Depends On:** `M8-N08` (done)
- **Hardware:** `GPU-L4` or `A100` + `GPU-4GB-WSL2`
- **Touches:** `benchmarks/memory/`, `docs/EXPERIMENTS.md`, `docs/ROADMAP/decisions.md`
- **Deliverable:**
  - Extend `benchmarks/memory/probe_host_pinning.py`: sustained H2D bandwidth at expert-sized copies
    (0.2–36 MB), maximum safe pinned allocation on Linux and WSL2, CPU compute rate on one expert,
    and the cost of one D2H read of the router ids between two CUDA graph segments.
  - Lock the checkpoints: `OLMoE-1B-7B` and `Qwen3-30B-A3B-GPTQ-Int4` first; `Qwen4-35B-A3B` after
    frontier MoE steps 1 and 2. Check each against the kernel's limits (no act-order, group
    -1/32/64/128, output rows divisible by 64, input columns by 16).
- **Exit Check:** Bandwidth, pinning and D2H numbers in `docs/EXPERIMENTS.md` (raw runs in the PR).

### `M9-N02` — MoE Contract v2 & Host Expert Store
- **Status:** `BLOCKED`
- **Depends On:** `M9-N01`, `M13-N00`
- **Hardware:** `CPU` + `GPU-L4`
- **Touches:** `python/ayaka/ops/moe.py`, `python/ayaka/ops/backends/torch/moe.py`, `python/ayaka/layers/ffn/moe.py`, `python/ayaka/models/_moe.py`, `python/ayaka/models/gpt_oss.py`, `python/ayaka/memory/`, `python/ayaka/model_loader/`, `tests/ops/`, `tests/layers/`
- **Deliverable:**
  - Extend the `ops.moe` contract: 4-bit experts, softmax or sigmoid routing with bias and scale, an
    activation and optional per-expert norm, and an `expert_map` with misses. Move `gpt_oss.py`'s own
    MoE loop onto it, so one path serves every model.
  - Host expert store with residency `fused` (all experts in VRAM) or `offload` (host RAM + slot
    pool), filled by the loader without a second copy; CPU compute stays an unimplemented option.
  - Connect `ExpertCost` to the engine's memory plan.
- **Exit Check:** Unit tests for layout, accounting, and mode selection pass; gpt-oss tokens unchanged.

### `M9-N03` — Shared Expert Pool, Segmented Graphs & Offload Decode Parity
- **Status:** `BLOCKED`
- **Depends On:** `M9-N02`; the 4-bit path also needs `M13-N01`
- **Hardware:** `GPU-L4` + `GPU-4GB-WSL2`
- **Touches:** `python/ayaka/layers/ffn/moe.py`, `python/ayaka/execution/graph.py`, `python/ayaka/execution/runner.py`, `python/ayaka/ops/backends/kops/`, `tests/e2e/`
- **Deliverable:**
  - The slot pool, LRU, upload stream and two-pass miss path above; 16-bit experts on `torch` first,
    then 4-bit on `kops`. Upload follows the pinned-buffer pattern of `kvcache/host_store.py`.
  - CUDA graphs per segment. `--async-scheduling` is refused with `offload`: it plans the next step
    before the router ids of this one can be read.
- **Exit Check:** `offload` emits **identical token IDs** to `fused` on tiny MoE and `OLMoE-1B-7B`
  across multiple cache capacities, including a pool that holds only one step's experts.

### `M9-N04` — Streaming Prefill with Two Staging Buffers
- **Status:** `BLOCKED`
- **Depends On:** `M9-N03`
- **Hardware:** `GPU-L4`
- **Touches:** `python/ayaka/layers/ffn/moe.py`, `python/ayaka/execution/`, `python/ayaka/scheduler/`, `tests/e2e/`
- **Deliverable:**
  - Two one-layer buffers borrowed from the pool, upload of layer `L+1` overlapping compute of layer
    `L`, and prompt chunks up to 8,192 tokens in `offload` mode (`max_tokens_per_step` is 2,048 today).
- **Exit Check:** Token parity with `fused` at the same chunk size; prefill speed at 512, 2,048 and
  8,192-token chunks and the overlap gain over a synchronous copy recorded on L4.

### `M9-N05` — Routing Trace, Eviction, Miss-Cost Model & `ayaka plan`
- **Status:** `BLOCKED`
- **Depends On:** `M9-N04`
- **Hardware:** `GPU-L4`
- **Touches:** `python/ayaka/memory/budget.py`, `python/ayaka/metrics/`, `python/ayaka/entrypoints/cli/_plan.py`, `python/ayaka/entrypoints/bench/`, `benchmarks/e2e/`
- **Deliverable:**
  - Routing trace recorder; LRU vs profile + decay on real traces; the cost model above checked at
    **3 cache sizes**; a policy for the VRAM split between experts and KV.
  - Go/no-go on CPU compute for misses, from `B_CPU` and a first-token KL gate written before the run.
  - `ayaka plan` / `ayaka bench` report hit rate and bytes copied per token.
- **Exit Check:** Predicted vs measured latency across 3 cache sizes documented; `ayaka plan` prints
  the VRAM/RAM split and a hit-rate estimate.

### `M9-N06` — Drafting over Offloaded MoE
- **Status:** `BLOCKED`
- **Depends On:** `M9-N04`, speculative decoding step 2 (done)
- **Hardware:** `GPU-L4` + `GPU-4GB-WSL2`
- **Touches:** `python/ayaka/speculative/`, `python/ayaka/execution/`, `benchmarks/e2e/`
- **Deliverable:**
  - Lookup drafting, then MTP or DFlash where the checkpoint has a drafter, over offloaded MoE. A
    verify window of several rows shares its expert uploads, which is where the gain should come from.
- **Exit Check:** Exact token parity verified; payoff vs memory cost recorded in
  `docs/EXPERIMENTS.md`.

### `M9-N07` — Head-to-Head Strata & FreeToken Comparison + `v0.2.0-a6`
- **Status:** `BLOCKED`
- **Depends On:** `M9-N05`, `M9-N06`
- **Hardware:** `GPU-L4`
- **Touches:** `benchmarks/e2e/`, `docs/EXPERIMENTS.md`, `docs/capabilities.toml`, `docs/CAPABILITIES.md`
- **Deliverable:**
  - Run Ayaka, **Strata** (`Niko1221/Strata`), and **FreeToken** side-by-side on the same machine,
    model, and recommended config (alternating rounds), naming each engine's precision: Strata's
    published numbers use 2–3 bit packs. Update `docs/CAPABILITIES.md` and tag `v0.2.0-a6`.
- **Exit Check:** All 5 M9 exit conditions green; results and their individual runs reported in the PRs; tag `v0.2.0-a6`.

## Risks

- PCIe Gen3/Gen4 and host-RAM bandwidth caps limiting throughput on cold/diverse routing.
- One D2H read per MoE layer costing more than the whole-step graph saves.
- Expert cache thrashing under multi-stream coding sessions.
- WSL2 pinning only a small part of the expert store, so uploads run at pageable speed.
- `marlin_moe_gemm` has no test in `kernel-ops` yet; M13's gate for a kernel applies before it ships.
