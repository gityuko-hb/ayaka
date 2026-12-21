# Validate MoE and KV caching on an NVIDIA L4

[A](https://github.com/gityuko-hb/ayaka/pull/244) changes MoE dispatch
independently. [H](https://github.com/gityuko-hb/ayaka/pull/251) includes B through H.
Running H alone leaves A untested. These instructions describe a validation procedure.
Record L4 results in the relevant pull request.

## Run all eight PRs automatically

On a clean Linux machine with Git, uv and a CUDA 13.0 compatible driver, select one
idle L4 and set `SSD` to an existing private, writable directory on local SSD storage.
Use a fresh directory for the commands below. Review the PR heads before running their
code. Use an isolated GPU instance without production credentials. The runner fetches
the current heads from GitHub and checks out each revision in a detached worktree.
It never pushes or merges branches.

```bash
set -euo pipefail
: "${SSD:?Set SSD to a private SSD directory}"
export CUDA_VISIBLE_DEVICES=0
git clone --depth=1 --branch feat/metrics-kv-tier-counters https://github.com/gityuko-hb/ayaka.git ayaka-l4-runner
cd ayaka-l4-runner
runner=benchmarks/e2e/bench_l4_prs.py
uv run --no-project --python 3.13 "$runner" --plan
uv run --no-project --python 3.13 "$runner" --out "$SSD/ayaka-run-01"
```

The first run installs one locked environment after verifying identical dependencies
across all nine revisions. By default the runner downloads pinned snapshots of
[Llama 3.2 1B Instruct](https://huggingface.co/unsloth/Llama-3.2-1B-Instruct/tree/5a8abab4a5d6f164389b1079fb721cfab8d7126c)
and [Writing Thunder](https://huggingface.co/DavidAU/Qwen3-MOE-4x0.6B-2.4B-Writing-Thunder/tree/eefad94adc46e7d2b001761f08d737f3a45861f9).
Review the model licenses and access requirements. To use existing local snapshots,
append `--dense /path/to/llama --moe /path/to/writing-thunder` to the run command.
Both directories need config.json, tokenizer.json and safetensors weights.
Allow room for PyTorch, the uv and Hugging Face caches, checkpoints and SSD records.

### What runs

| Jobs | Workload |
| --- | --- |
| 90 | Live main and each of #244–#251, each with two models and five codecs. Every process uses FP16 compute, Torch ops, one active request and no prefix reuse. Dense enables decode graphs. Paged MoE uses eager execution, 48 expert slots and no host-computed routes. |
| 2 | Main and A each compare 200 single-token partial-hit and warm-hit pairs after warm-up. A mismatch on A is a failure. Main records the baseline. |
| 8 | One focused pytest group per PR including GPU tests on A, G and H. Inspect skip counts and the test logs. |
| 24 | Dense first request and restart in separate processes, with 513 prompt tokens, a private 128 MiB store and fsync enabled. E and F exercise auto. G and H exercise all five codecs. |

The main matrix uses 513 input tokens, 16 output tokens, two warm-ups and six timed
requests alternating between two prompts. Adjust `--length`, `--tokens`, `--repeats`
and `--slots` before a fresh run. Use an even repeat count. The SSD probes always use
512 reusable tokens plus one token to compute logits. The graph replay count shows whether capture
was actually used. The Torch path does not test a native CUDA build.

### Read or resume a run

Start with `report.md` in the output directory. `summary.csv` contains per-case medians,
IQR widths and nearest-rank p95. `summary.json` includes the job list and outstanding
checks. `manifest.json` records the SHA of every head, runtime and model fingerprints.
See `logs/nvidia-smi.log` for driver details. Keep `logs/`, `raw/` and `ssd/` private.
They can contain local paths, generated IDs and unencrypted model activations.

- Compare each revision with main using the same model and codec. Deltas use
  `100 × (candidate / main − 1)`. Lower TTFT and higher decode tokens/s are better.
  An ID difference against auto measures divergence on the same revision.
  Check the corresponding parent before attributing a change to one stacked PR.
- `DIFF` flags token changes against main. `MISMATCH` flags an A dispatch or SSD
  parity failure. `NO_REUSE` means restart lacked a disk hit or did not reuse all 512 tokens.
  `NO_BASE` means a matching reference is unavailable. `ERROR` points to a failed
  worker or test group. `PENDING` means the job has not finished.
- A nonzero exit can indicate a completed report with findings. Setup failures stop
  before the matrix. Review the setup log. Individual job failures leave the rest
  of the matrix running. Reports refresh after each job. To continue an interrupted
  run on the same host, use the original script and directory.

```bash
uv run --no-project --python 3.13 "$runner" --out "$SSD/ayaka-run-01" --resume
```

Resume checks the saved script, worktrees, runtime and model fingerprints. It uses
the original workload and retries unfinished jobs and execution errors. Start a new
directory to remeasure completed cases or evaluate new commits. Greedy parity on
two prompts cannot establish overall model quality. Restart probes cover process
boundaries, with no simulation of power loss or SSD wear.

## Manual checks for individual changes

Use Bash, Git, uv, Python 3.13 and a driver compatible with the CUDA 13.0 PyTorch build.
Select one idle L4. Set `SSD` to an absolute path on a trusted local SSD before starting.
Keep the following blocks in the same shell. Use a fresh parent directory for each run.

```bash
set -euo pipefail
umask 077
: "${SSD:?Set SSD to a writable local SSD directory}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" AYAKA_REQUIRE_GPU=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
RUN=$(mktemp -d "$SSD/ayaka-l4.XXXXXXXX")
mkdir "$RUN/tmp"
export TMPDIR="$RUN/tmp"
nvidia-smi | tee "$RUN/gpu.txt"
git clone https://github.com/gityuko-hb/ayaka.git ayaka-l4
cd ayaka-l4
for n in {244..251}; do
  git fetch origin "refs/pull/$n/head:refs/remotes/origin/pr-$n"
  git log -1 --format="$n %H %s" "origin/pr-$n" | tee -a "$RUN/revisions.txt"
done
git worktree add --detach ../ayaka-base 8eec9a4a2e8cd16e74a17d36788b21d5fd026cf3
git worktree add --detach ../ayaka-moe origin/pr-244
git worktree add --detach ../ayaka-kv origin/pr-251
for tree in base moe kv; do
  (
    cd "../ayaka-$tree"
    git rev-parse HEAD
    uv sync --locked --extra cu130 --extra hf --extra serve --extra structured
    uv run --no-sync python -c 'import torch as t
assert t.cuda.is_available() and t.cuda.device_count() == 1
name = t.cuda.get_device_name(0)
print(t.__version__, t.version.cuda, name)
assert "L4" in name.split()'
  ) | tee "$RUN/$tree-env.txt"
done
```

The base is the original comparison commit for A. If a branch changes, check the recorded
SHAs and its merge base before comparing runs. For an isolated change in C–H, compare
its fetched head with the preceding PR head. B starts from main. Use the commands from
that PR when a test or flag only exists later in the series.

## A — check single-token dispatch

```bash
(
  cd ../ayaka-moe
  uv run --no-sync python -m pytest -q -ra -m gpu \
    tests/layers/test_wave4_moe_and_split_mlp.py tests/layers/test_expert_pool.py
) | tee "$RUN/moe-tests.txt"
```

Confirm that `test_single_token_expert_batch_independent_of_slot_hits` ran and passed.
It compares exact outputs after a partial hit and a warm hit. For a paired benchmark,
review and save `dispatch.py` and `real.py` from the reproduction section of
[PR A](https://github.com/gityuko-hb/ayaka/pull/244) in an absolute directory named by
`TOOLS`. Set `MODEL` to a local copy of the pinned
[Writing Thunder checkpoint](https://huggingface.co/DavidAU/Qwen3-MOE-4x0.6B-2.4B-Writing-Thunder/tree/eefad94adc46e7d2b001761f08d737f3a45861f9).
The two orders below match the original comparison.

```bash
: "${TOOLS:?Set TOOLS to the reviewed scripts directory}" "${MODEL:?Set MODEL to the MoE checkpoint}"
for arm in base-1 moe-1 moe-2 base-2; do
  (cd "../ayaka-${arm%-*}" && PYTHONPATH="$PWD/python" uv run --no-sync python \
    "$TOOLS/dispatch.py" "$RUN/dispatch-$arm.json")
done
for arm in moe-1 base-1 base-2 moe-2; do
  (cd "../ayaka-${arm%-*}" && PYTHONPATH="$PWD/python" uv run --no-sync python \
    "$TOOLS/real.py" "$MODEL" "$RUN/real-$arm.json")
done
```

Report exact mismatch counts and partial-hit latency separately. Compare greedy token IDs,
hits and misses for each matching prompt. Short greedy outputs can agree even when the
dispatch tensors differ. The fix covers single-token CUDA dispatch with non-FP8 weights,
no host-computed routes and `top_k <= min(pool.capacity, 32)`.

## B–H — check ordering, recovery and counters

```bash
(
  cd ../ayaka-kv
  uv run --no-sync python -m pytest -q -ra -m "not gpu and not integration" \
    tests/execution/test_runner.py tests/kvcache tests/e2e/test_disk_prefix.py \
    tests/engine/test_wave5_config_and_offload_wiring.py tests/test_public_api.py tests/test_docs.py
  uv run --no-sync python -m pytest -v -ra -m gpu tests/e2e/test_disk_prefix.py
) | tee "$RUN/kv-tests.txt"
```

Check for skips. The GPU cases use a generated tiny checkpoint and `sealkv_k4v2`.
The 192- and 512-token restart cases check graph replay and prefix reuse. The fault
case damages a middle block and a manifest. These cases do not establish long-context
quality on a production checkpoint.

| Change | What to check and where the result applies |
| --- | --- |
| [B · Prefill fences](https://github.com/gityuko-hb/ayaka/pull/245) | For chunks without logits, plain KV protects staged inputs. SealKV queues sealing before the fence. The sampled-token path is unchanged. |
| [C · Graph budget](https://github.com/gityuko-hb/ayaka/pull/246) | Without native SealKV kernels, fallback workspace is limited to the smaller of 256 MiB and a quarter of free VRAM. Decode can run eagerly. Check actual replay counts. |
| [D · Disk records](https://github.com/gityuko-hb/ayaka/pull/247) | Check interrupted writes and corrupt records. Valid v2 records share a quota bucket. Process termination cannot simulate physical power loss or measure SSD wear. |
| [E · Persistent prefixes](https://github.com/gityuko-hb/ayaka/pull/248) | Enable prefix caching with a text safetensors model and one full-attention group. Vision, recurrent state and speculation are unsupported. Disk reuse does not extend the active context. |
| [F · Host prefixes](https://github.com/gityuko-hb/ayaka/pull/249) | Use CUDA, prefix caching and the raw host codec. MoE reuse is restricted to whole prefill chunks to preserve grouping. |
| [G · Disk snapshots](https://github.com/gityuko-hb/ayaka/pull/250) | Check the sink, compressed middle and raw window together. An invalid snapshot can reuse a matching sink and recompute the rest. Old arena entries are not migrated. Budget additional host space for sealed blocks. |
| [H · Metrics](https://github.com/gityuko-hb/ayaka/pull/251) | Compare repeated scrapes with engine counts. Promotions count blocks. Pending storage uses bytes. Distinguish queue drops from write errors. Disk series require a configured store. |

## Measure five KV formats on one checkpoint

Set `DENSE` to an absolute path to a compatible local text safetensors checkpoint with its
tokenizer. Use the same revision for every run. Start with a fresh directory per format.
The cache contains unencrypted activations. Use one private directory per engine and
change directories when replacing weights. See [installation and storage options](INSTALL.md).

```bash
: "${DENSE:?Set DENSE to the dense checkpoint}"
(
  cd ../ayaka-kv
  for codec in auto fp8 sealkv_k4v4 sealkv_k4v2 sealkv_k2v2; do
    cache=$(mktemp -d "$RUN/$codec.XXXXXXXX")
    for pass in first restart; do
      uv run --no-sync python -m benchmarks.e2e.bench_full_stack \
        --mode compare --model "$DENSE" --offline --scheduler-backend python \
        --speculative off --kv-dtype "$codec" --disk-kv-dir "$cache" \
        --max-tokens 128 --out "$cache-$pass.json"
    done
  done
)
```

This harness warms up each process. Compare time to first text and peak allocated VRAM.
Its throughput counts nonempty streamed chunks, which can span multiple tokens. Verify
actual disk hits independently before attributing a timing change to SSD reuse. The
harness records text previews. Keep the reports private and use a separate token-level
evaluation for quality. Report unsupported configurations and failed runs explicitly.

For native CUDA coverage, follow the [build instructions](INSTALL.md) in the KV worktree
using the detected architecture. Record compilation separately from the GPU tests.

```bash
(
  cd ../ayaka-kv
  arch=$(uv run --no-sync python -c 'import torch; print("%d%d" % torch.cuda.get_device_capability(0))')
  uv run --no-sync python csrc/build_kernels.py --archs "$arch"
  uv run --no-sync python -m pytest -v -ra -m gpu tests/ops/test_cuda_sealkv.py
)
```

For each comparison, repeat with fresh directories and alternate revision order. Include
the SHAs, model revision, GPU, driver, PyTorch and CUDA versions, backend, filesystem,
commands, individual runs and median with interquartile range in the relevant PR.
Separate first runs from restarts and list skipped checks. Follow the
[contribution guide](../CONTRIBUTING.md) and keep benchmark output out of Git.
