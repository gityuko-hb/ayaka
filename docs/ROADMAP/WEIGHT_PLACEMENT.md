# Weight Placement — Models Larger Than The Device

- **Goal:** Run a checkpoint that does not fit the GPU, and maybe not the RAM either, without writing memory code
  for its architecture. A new model declares how its weights are used; the planner and the runtime stay as they are.
- **Belongs to:** [M09](M09-moe-small-machines.md) (experts in host RAM) and [M11](M11-frontier-moe.md) (the SSD tier).
- **Opt-in:** `--weight-placement auto`. Nothing changes without it.

## Three Layers

| Layer | Decides | Code |
| --- | --- | --- |
| **Declaration** | What the units are and how a step reads each | `CausalLM.weight_units()`, `models/_weight_units.py` |
| **Plan** | Which memory owns each unit, and the staging buffers | `memory/placement.py`, `engine/weight_placement.py` |
| **Execution** | How a unit reaches the operator that reads it | `memory/weight_store.py`, `memory/staging.py`, `memory/expert_pool.py`, `layers/ffn/streamed.py`, `model_loader/placed.py` |

Every unit has **one** owner. A staging buffer holds a copy and never the unit, so nothing is held twice.

| Access | Units today | Tiers |
| --- | --- | --- |
| `ALWAYS` | attention, linear attention, norms, router, shared expert, output head | GPU |
| `BLOCK` | a dense gated MLP, whole | GPU, RAM, file |
| `ROUTED` | one expert | GPU, RAM, file |
| `ROWS` | an untied token embedding | GPU, RAM |

The units follow from the kinds of module a model is built of (`GatedMLP`, `MoEBlock`, `TokenEmbedding`). A model
overrides `every_token_modules()` for a module whose use its kind does not tell, such as a shared expert next to the
routed ones. A test fails when the planner or the runtime names an architecture.

## Phases

| Phase | Capability | Proven on | Status |
| --- | --- | --- | --- |
| **P0** | Planner over units, staging sized from the units, measured link and CPU rates | geometry of five models | done |
| **P1** | Each weight loaded once, shared staging, host embedding, dense layers streamed or run on the CPU | Qwen3.5-27B BF16 | done |
| **P2** | Experts with one owner, copies in a few slots, ranking by measured use | Qwen3.5-35B-A3B BF16 | done; experts on the CPU are in #295 |
| **P3** | Sliding and global attention of a wide dense model | Muse Glimmer 1.5-30B | not started |
| **P4** | Lookup tables read from the file by row, sparse attention | Qwen4-35B-A3B | the file tier for experts and dense layers is done; the rest is not started |
| **P5** | Quantized units (MXFP4, FP8, INT4): scales belong to the unit | Mistral 5 Nano | not started |
| **P6** | Moving units between tiers while serving | DeepSeek-V4.1, Mistral 5 Flash | not started |

What the planner already says about later models, in BF16 and before any code for them exists: a dense layer of Muse
Glimmer is 760.5 MiB, so its two staging buffers take 1.5 GiB and fit an L4 next to about 14.4 GiB that every token
reads. The experts of Qwen4-35B-A3B have the size and number of Qwen3.5-35B-A3B's; its n-gram table is what does not
fit, because a `ROWS` unit cannot stay in the file yet.

## What Bounds The Speed

The size of a checkpoint does not say how fast it runs. What matters is how many bytes a token moves, and over which
link. `ayaka plan` prints the most a decoded token can copy.

- **Dense layers** are all read by every token. Copying the 60 layers of Qwen3.5-27B that stay in RAM moves 30 GiB per
  token, so `--mlp-host-rows auto` runs them on the CPU when a step has few rows.
- **Experts** are read by route, so what counts is which ones the GPU owns. `--expert-ranking` takes a measured use of
  each expert. It is only as good as the text it was measured on.
- **Launching operators** cost more than the copies until decode steps with experts were captured as CUDA graphs that
  end at each router. A dense layer that is streamed or runs on the CPU cannot be captured this way.
- **The file tier** costs what the disk costs. Experts that are rarely used belong there.

## Measured

One NVIDIA L4 (22.5 GiB) on Colab with 53 GiB of RAM, 12 CPU threads and a disk that reads 274 MB/s. The original BF16
checkpoints, the `torch` backend, prefill chunk 1,024, one greedy request. Median (lowest to highest) of six runs over
two starts; the tokens were the same in all six.

| Checkpoint | Prompt + output | Time to first token | Decode | Peak reserved |
| --- | --- | --- | --- | --- |
| Qwen3.5-27B, 55.6 GB, `--mlp-host-rows auto` | 128 + 16 | 2.82 s (2.82 to 6.44) | 1.05 tok/s (1.04 to 1.06) | 20,066 MiB |
| | 512 + 64 | 5.90 s (5.79 to 6.05) | 1.08 tok/s (1.04 to 1.10) | 20,216 MiB |
| | 3,968 + 128 | 38.4 s (37.7 to 38.6) | 1.10 tok/s (1.06 to 1.10) | 20,514 MiB |
| Qwen3.5-35B-A3B, 71.9 GB, `--expert-ranking` | 128 + 16 | 2.75 s (2.63 to 3.24) | 15.2 tok/s (14.9 to 15.3) | 20,178 MiB |
| | 512 + 64 | 6.10 s (5.99 to 6.24) | 11.2 tok/s (11.0 to 11.4) | 20,332 MiB |
| | 3,968 + 128 | 35.8 s (35.1 to 36.1) | 8.41 tok/s (8.34 to 8.46) | 20,526 MiB |

The ranking of the 35B was measured on the 512 + 64 prompt of this table, which flatters it. On another part of the same
documents, two runs each, 64 tokens out:

| Qwen3.5-35B-A3B, decode | 512 in | 3,968 in |
| --- | --- | --- |
| eager, no ranking | 3.5 tok/s | 3.4 tok/s |
| eager, ranking | 4.7 to 5.0 tok/s | 4.2 tok/s |
| graphs, no ranking | 5.8 to 5.9 tok/s | 5.8 tok/s |
| graphs, ranking | 10.4 tok/s | 7.3 to 7.5 tok/s |

Fitted to the eight graph runs, a token costs about 50 ms plus its copies at 11.9 GB/s, within 3.4 ms. The same fit for
the eager runs gave about 155 ms plus the copies.

With 1,178 experts (6.9 GiB) left in the file, 512 + 64 gave the same tokens at 10.9 tok/s, and the first token took 17
to 18 s instead of 6.

**Accuracy** against Transformers in BF16, on the tokens Ayaka chose:

| Checkpoint | Prompt + output | Same top-1 | KL mean | KL max |
| --- | --- | --- | --- | --- |
| Qwen3.5-35B-A3B, graphs | 512 + 64 | 62 of 64 | 2.1e-3 | 1.9e-2 |
| | 3,968 + 128 | 126 of 128 | 2.1e-3 | 2.0e-2 |
| Qwen3.5-27B, dense layers on the CPU | 512 + 64 | 62 of 64 | 7.7e-4 | 2.6e-3 |
| | 3,968 + 128 | 126 of 128 | 4.9e-3 | 1.9e-1 |

Where they differ, the two best tokens of Transformers were at most 0.25 apart. The large maximum of the 27B is the
precision of BF16, not of the placement: against Transformers in FP32, that run agrees on 128 of 128 tokens with a KL
mean of 2.5e-3, and Transformers in BF16 on 126 with 4.9e-3. Running the dense layers of the 27B on the CPU instead of
the GPU gave the same tokens until the 24th of 64, with a KL mean of 4.7e-4 up to there.

## Next To Other Engines

The same machine and prompt token ids, 64 tokens out, no speculation, three runs each. Ayaka is behind.

| Qwen3.5-35B-A3B | First token, 512 in | First token, 3,968 in | Decode, 512 in | Decode, 3,968 in |
| --- | --- | --- | --- | --- |
| [Seppia](https://github.com/sfumato-ai/seppia) 0.8.5, BF16 | 2.8 s | 8.0 s | 10.6 tok/s | 9.4 tok/s |
| Ayaka, BF16, no ranking (two runs) | 6.1 to 6.5 s | 36.8 to 37.3 s | 5.8 to 5.9 tok/s | 5.8 tok/s |
| Seppia 0.8.5, FP8 | 1.1 to 1.5 s | 2.2 to 2.5 s | 62 to 68 tok/s | 61 to 67 tok/s |
| [Strata](https://github.com/Niko1221/Strata) 0.1.94, GGUF Q8_0 | 2.9 to 3.3 s | 5.6 to 5.9 s | 49 to 53 tok/s | 48 tok/s |
| Ayaka, FP8, `--paged-expert-slots 5400`, first run | 6.3 s | 23.9 s | 22 tok/s | 21 tok/s |

Q8_0 and FP8 are different weights, so those rows compare speed at a similar size and say nothing about quality. The
others used up to 21,986 MiB of the GPU; Ayaka keeps 10% free. Neither of them runs Qwen3.5-27B.

What this points to, in order:

1. **Prefill.** The `torch` backend computes the gated delta rule with one Python step per token. How much of the time
   that is has not been measured on its own.
2. **Experts on the CPU.** Strata runs missing experts there when a step has few rows, and Seppia plans the same for
   FP8. #295 covers it for Ayaka.
3. **The 50 ms of a decode step outside its copies.** In a model of the same shape with 8 layers and no copies, the host
   spent 86% of a replayed step waiting for the GPU, so what is left there is mostly GPU work.
