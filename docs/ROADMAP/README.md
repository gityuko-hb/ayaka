# Ayaka Roadmap

Internal source of truth for the Ayaka capability roadmap and sequential **Execution Nodes**.
Public tracking index: [gityuko-hb/ayaka#62](https://github.com/gityuko-hb/ayaka/issues/62).

**Last updated:** `2026-12-12` (synced against `main` @ `d6feb2c`; the MoE, frontier MoE, scale-out and native kernel
milestones rewritten). No internal tag exists in git yet.

## How This Roadmap Works

- A milestone is a **capability**, judged by runnable **exit conditions** — not by PR count.
- Every active and future milestone lives in its own file containing its goals, exit conditions,
  pre-registered measurement gates, and sequential **Execution Nodes** (called steps in prose, for example
  "memory step 3"). There are 86 steps in total.
- Use [EXECUTION_GRAPH.md](EXECUTION_GRAPH.md) to pick the next `READY` step in dependency order.
- Every open technical decision has a pre-registered measurement and threshold written *before* the
  run; new features stay **opt-in** until a before/after run on the same hardware clears its gate.
- Strategy rationale, hardware tiers, and competitive positioning live in
  [../strategy/README.md](../strategy/README.md).

## Where Things Stand (2026-12-12)

| Milestone | On `main` | Still open |
| --- | --- | --- |
| Serving Core v2 (`a1`) | #134, #137–#139, then the vLLM-parity work #158–#162, #165–#168 | exit audit on L4: no XGrammar vs LLGuidance result is recorded; the gRPC gate passes at 1 stream on A100 and misses at 8 (`0.976×` vs `≥ 0.98×`); the new scheduling defaults (#156) |
| Memory (`a2`) | #141, #142, #163 | host KV tier on L4 and WSL2, so it stays opt-in |
| Fast quantized kernels (`a3`) | #155, all L4 gates pass | RTX 3050 and A100 runs |
| Speculative decoding (`a4`) | #131–#133, #135, all L4 runs | the PR deciding whether lookup is on by default (it passes its gates), RTX 3050 start-up |
| Hybrid, state and vision (`a5`) | #148–#150, A100 | L4 runs, the full DeepSeek checkpoint |
| **MoE on small machines (`a6`)** | — | **next**: step 1, with native kernel step 0 in parallel |

## Milestone Order (decided 2026-11-27)

The order below held for the four milestones of that round, all of them now merged:

1. **Serving Core v2** — internal tag `v0.2.0-a1`.
2. **Memory** — internal tag `v0.2.0-a2`.
3. **Fast quantized kernels (FP8 and W4A16)** — internal tag `v0.2.0-a3`.
4. **Speculative decoding** — internal tag `v0.2.0-a4`.

From here: **MoE on small machines** (with native kernel steps 0 and 1 in parallel, because its 4-bit experts need
them), **agent platform**, **frontier MoE** and the `0.2.0` release, **scale-out** up to Amazon Ergo, then the rest of
the **native kernel engine** and Windows.

Reason for the round's order: speculative decoding builds on the surfaces the other three define. Its verify windows
must roll back grammar state (Serving Core v2 structured output), its drafts take KV blocks that preemption and the
host tier must account for (memory), and its cost-aware controller and benchmarks depend on the per-token decode
cost, which the FP8 and 4-bit kernels change. Speculative numbers measured before those land would have to be measured again.

## Hardware and Reference Models This Round

- Development GPUs: NVIDIA A100-SXM4-80GB (sm_80) and NVIDIA L4 24 GB (sm_89).
- Gates written for the NVIDIA L4 stay **unverified** until they run on an NVIDIA L4. Speculative decoding and the
  fast quantized kernels have run there; the memory and hybrid milestones have not.
- sm_80 has no FP8 tensor cores. On A100, FP8 checkpoints run as weight-only FP8 (W8A16) kernels. Native FP8 GEMM is
  an sm_89 and newer path.
- Reference models: `Qwen/Qwen3-8B` (bf16); `Qwen/Qwen3-8B-FP8` and `Qwen/Qwen3-8B-AWQ` for quantized kernels;
  `z-lab/Qwen3-8B-DFlash-b16` for speculative decoding; `Qwen/Qwen3-0.6B` for fast tests.

## Release Ladder

| Release | Milestones Included | Meaning |
| --- | --- | --- |
| **`0.1.0`** *(done, preview)* | Foundation through models and quantization | Foundation, GPU execution, Serving + hardening, Dense/MoE & sliced FP8 (checkout / GitHub preview) |
| **`0.2.0-a1` .. `a4`** *(internal tags)* | Serving Core v2, memory, fast quantized kernels, speculative decoding | Per-milestone regression & benchmark checkpoints on the road to `0.2.0` |
| **`0.2.0-a5` .. `a7`** *(internal tags)* | Hybrid, state and vision; MoE on small machines; agent platform | Continuation of the same checkpoints |
| **`0.2.0` GA** *(First Public PyPI)* | **Serving Core v2 through frontier MoE** | Full single-machine coding-agent & Frontier MoE engine on 4–64 GB GPUs |
| **`0.3.0`** | **Scale-out + native kernel engine** | Multi-GPU Scale-out (PP/EP/TP, Amazon Ergo) + native kernels (`kops`, from the `kernel-ops` repository) & Windows Native wheels |
| **`0.4.0`** | **Multi-agent fabric** | Multi-Agent & Distributed Prefix Fabric (swarm zero-copy KV/state trees, QoS lanes, opt-in persistent KV) |
| **`1.0.0` GA** | **Omni-modal** | Omni-Modal Computer-Use (screen/video/audio), frozen Python/Wire/Plugin ABI, security audit |

## Milestone Map

| Order | Milestone | Target Tag | Steps | Status | File |
| --- | --- | --- | ---: | --- | --- |
| done | **Foundation — CPU, torch backend** | `0.0.1` | — | **done** (#10) | [01-completed.md](01-completed.md) |
| done | **GPU execution** | `0.0.1` | — | **done** (#26, #99) | [01-completed.md](01-completed.md) |
| done | **Serving & hardening** | `0.1.0` | — | **done** (#43–#110) | [01-completed.md](01-completed.md) |
| done | **Models and quantization** | `0.1.0` | — | **done** (#111–#121, #130) | [01-completed.md](01-completed.md) |
| 1 | **Serving Core v2: Render, Parsers, Structured Output (XGrammar) & gRPC** | `0.2.0-a1` | 13 | **merged**, exit audit open (#136) | [M05-serving-v2.md](M05-serving-v2.md) |
| 2 | **Memory** | `0.2.0-a2` | 10 | **merged**, L4/WSL2 runs open (#140) | [M06-memory.md](M06-memory.md) |
| 3 | **Fast Quantized Kernels (FP8 & W4A16)** | `0.2.0-a3` | 5 | **merged, L4 gates pass** (#155); RTX 3050 open | [M07-fast-quant.md](M07-fast-quant.md) |
| 4 | **Speculative decoding** | `0.2.0-a4` | 5 | **merged** (#131–#133, #135), default decision open (#127–#129) | [M04-speculative.md](M04-speculative.md) |
| 5 | **Hybrid dense, state and vision** | `0.2.0-a5` | 8 | **done on A100** (#147; PRs #148, #149, #150; NVIDIA L4 and full DeepSeek checkpoint untested) | [M08-hybrid-vision.md](M08-hybrid-vision.md) |
| 6 | **MoE on small machines** | `0.2.0-a6` | 7 | **next** (not filed; step 1 ready) | [M09-moe-small-machines.md](M09-moe-small-machines.md) |
| 7 | **Agent platform** | `0.2.0-a7` | 7 | **planned** (not filed) | [M10-agent-platform.md](M10-agent-platform.md) |
| 8 | **Frontier MoE & `0.2.0` Public PyPI GA** | **`0.2.0`** | 8 | **planned** (not filed) | [M11-frontier-moe.md](M11-frontier-moe.md) |
| 9 | **Scale-out** | `0.3.0-a1` | 6 | **planned** (not filed) | [M12-scale-out.md](M12-scale-out.md) |
| 10 | **Native Kernel Engine (`kops`) & Windows Native** | **`0.3.0`** | 7 | **step 0 ready**; steps 0 and 1 run before MoE step 3 | [M13-native-kernels-windows.md](M13-native-kernels-windows.md) |
| 11 | **Multi-Agent & Distributed Prefix Fabric** | **`0.4.0`** | 5 | **planned** (not filed) | [M14-multi-agent-fabric.md](M14-multi-agent-fabric.md) |
| 12 | **Omni-Modal Computer-Use & `1.0.0` GA** | **`1.0.0`** | 5 | **planned** (not filed) | [M15-omni-v1.md](M15-omni-v1.md) |

## Dependency Graph

```text
Foundation -> GPU execution -> Serving & hardening (0.1.0) -> Models & Quantization (done)
                                                                      |
                                                                      v
                                 Serving Core v2: Render, Request-Scoped Parsers & gRPC [0.2.0-a1]
                                                                      |
                                                                      v
                                                        Memory [0.2.0-a2]
                                                                      |
                                                                      v
                                              Fast Quantized Kernels [0.2.0-a3]
                                                |                           |
                                                |                           +--> Native kernel engine step 0
                                                v                                (ADR, C ABI, CUDA graph spike)
                                        Speculative Decoding [0.2.0-a4]                     |
                                                |                                           v
                                                v                                Native kernel engine step 1
                                  Hybrid, State & Vision [0.2.0-a5]              (kernel-ops wheel, MoE family)
                                                |                                           |
             we are here ---------------------> v                                           |
                                  MoE on Small Machines [0.2.0-a6] <------------------------+
                                                |
                                                v
                                    Agent Platform [0.2.0-a7]
                                                |
                                                v
                                       Frontier MoE (Qwen4-35B-A3B first)
                                                |
                          =======[ Public PyPI 0.2.0 GA ]=======
                                                |
                                                v
                                  Scale-out [0.3.0-a1] (PP, EP, Amazon Ergo)
                                                |
                                                v
            Native Kernel Engine steps 2 to 6 & Windows Native [0.3.0]
                                                |
                                                v
                      Multi-Agent & Distributed Prefix Fabric [0.4.0]
                                                |
                                                v
                        Omni-Modal Computer-Use & ABI [1.0.0 GA]
```

## Risk Register

| Risk | Impact | Mitigation |
| --- | --- | --- |
| Long `0.2.0` horizon causes drift or regressions | Broken invariants before PyPI launch | Mandatory internal tags `0.2.0-a1`..`a7` with exit audits after every milestone; results stay in the PRs (#169) |
| Request-scoped thinking/parser mismatch deadlocks `llguidance` | Hung or corrupted tool calls | Unified `RenderedChat` -> `ChatResponseProcessor` -> `constraint_start()` contract in Serving Core v2 step 3 |
| `grpcio` event-loop contention slows token streaming | Latency regression on remote gateway | Pre-registered L4 overhead gate (`≤ 0.3 ms` p50/token, `≤ 2%` tok/s) & UDS transport in Serving Core v2 step 12 |
| XGrammar special-token / rollback bugs with XML `STRUCTURAL_TAG` or speculative decoding | Invalid tool calls or grammar desync | Dual-compiler isolation (`json` vs `full_vocab`), `rollback(k)` replay tests in Serving Core v2 step 7, and guided-speculation equivalence tests in speculative decoding step 6 |
| 4 GB VRAM too tight for full coding-tool system prompt or strong agent model | Tier 1 usability ceiling | Honest `ayaka plan --for <tool>` + W4A16 (fast quantized kernels step 4) + Host KV (memory step 7) + RAM MoE offload (MoE on small machines milestone) |
| WSL2 WDDM oversubscription / pinning limits | Silent 2×–5× paging slowdown or capped host tier | Startup reconciliation, `ayaka doctor` (memory step 1), Linux/WSL2 pin probes (memory step 6, MoE on small machines step 1) |
| FP8 / W4A16 kernel incompatibility with CUDA graphs or `sm_86`/`sm_89`/`sm_80` | Fast quantized kernels gate missed | Pre-registered per-backend parity & graph-capture tests on NVIDIA L4 (`sm_89`) and RTX 3050 (`sm_86`); A100 (`sm_80`) runs use the weight-only FP8 path and are reported separately |
| Speculative decoding regresses busy multi-stream servers | Hurts concurrent serving | Cost-aware controller + mandatory multi-concurrency gate (speculative decoding steps 1 and 6); opt-in default |
| Warm KV / hybrid state / offloaded MoE corruption | Silent wrong tokens across turns | Exact token-ID equivalence tests (cold vs warm, 1-chunk vs N-chunk, offload vs fused) |
| Frontier model definitions shift rapidly | Wasted modeling work | Model names in the hybrid, MoE, frontier MoE and scale-out milestones are representative targets; exact checkpoints pinned only when each milestone opens |
| Native ABI/graph surprises | Stalls 4-bit MoE (`a6`) and Windows native (`0.3.0`) | Native kernel engine step 0 now, before any MoE step depends on it; the 16-bit MoE path needs only `torch` |
| `kernel-ops` and Ayaka drifting apart | A kernel reads the wrong layout and emits wrong tokens | Exact version pin, ABI manifest checked at load, parity tests against `torch` in Ayaka |
| A miss is known only after the router runs | One device read per MoE layer eats the CUDA graph gain | Measured in MoE step 1 before the engine is written; whole-step replay with retry as the alternative |

## Index

- [EXECUTION_GRAPH.md](EXECUTION_GRAPH.md) — Master sequential queue & cross-milestone DAG across all **86 steps**
- [decisions.md](decisions.md) — Complete settled & open decision log
- [01-completed.md](01-completed.md) — Completed milestones (foundation through models and quantization)
- Milestone Execution Files:
  [Serving Core v2](M05-serving-v2.md) · [Memory](M06-memory.md) ·
  [Fast quantized kernels](M07-fast-quant.md) · [Speculative decoding](M04-speculative.md) ·
  [Hybrid, state and vision](M08-hybrid-vision.md) · [MoE on small machines](M09-moe-small-machines.md) ·
  [Agent platform](M10-agent-platform.md) · [Frontier MoE](M11-frontier-moe.md) · [Scale-out](M12-scale-out.md) ·
  [Native kernel engine](M13-native-kernels-windows.md) · [Multi-agent fabric](M14-multi-agent-fabric.md) ·
  [Omni-modal](M15-omni-v1.md)
