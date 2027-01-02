"""Argument parser and flag builders for the ``ayaka`` command line."""

from __future__ import annotations

import argparse
from pathlib import Path

from ayaka.__version__ import __version__
from ayaka.configs.server import DEFAULT_PORT
from ayaka.configs.speculative import SPECULATIVE_CONTROLLERS, SPECULATIVE_METHODS
from ayaka.entrypoints.console import PROG
from ayaka.utils.dtypes import COMPUTE_DTYPES

__all__ = ["build_parser"]


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level ``ayaka`` command-line argument parser."""
    parser = argparse.ArgumentParser(prog=PROG, description="Ayaka: an LLM inference engine.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", metavar="command")
    quantize = commands.add_parser(
        "quantize", help="convert a local SafeTensors checkpoint to a packed Ayaka archive"
    )
    quantize.add_argument("model")
    quantize.add_argument("--output", required=True)
    quantize.add_argument("--quant", choices=("A16", "A8", "A4", "A3", "A2"))
    quantize.add_argument(
        "--fit-vram",
        metavar="GiB",
        help="total device budget, including the following simultaneous allocations",
    )
    quantize.add_argument(
        "--calibration", help="SafeTensors of activation rows keyed by weight name"
    )
    quantize.add_argument(
        "--measure-load", action="store_true", help="reload on CUDA and report allocator deltas"
    )
    for owner in ("kv", "graph", "workspace", "other"):
        quantize.add_argument(
            f"--{owner}-bytes",
            type=int,
            default=0,
            help=f"reserve concurrent {owner} bytes (default 0)",
        )

    _run_parser(commands)
    _serve_parser(commands)
    _plan_parser(commands)
    _pack_parser(commands)
    _info_parser(commands)
    _doctor_parser(commands)
    _replay_parser(commands)
    _config_parser(commands)
    _connect_parser(commands)
    _bench_parser(commands)
    _mcp_parser(commands)
    _engine_server_parser(commands)
    _render_server_parser(commands)
    return parser


def _run_parser(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:  # pyright: ignore[reportPrivateUsage]
    run = commands.add_parser(
        "run",
        help="generate text for a prompt and print it",
        description="Load a model, generate text for one prompt and print it to standard output.",
    )
    run.add_argument("model", help="a local model directory or a Hugging Face repo id (owner/name)")
    run.add_argument(
        "-p",
        "--prompt",
        help="the prompt; when absent it is read from standard input",
    )
    run.add_argument(
        "--chat",
        action="store_true",
        help="send the prompt as one user message, rendered with the model's chat template; "
        "reasoning that the model marks as such goes to standard error",
    )
    sampling = run.add_argument_group("sampling")
    sampling.add_argument(
        "--max-tokens", type=int, default=128, metavar="N", help="most tokens to generate (128)"
    )
    sampling.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        metavar="T",
        help="softmax temperature; 0 is greedy decoding (0)",
    )
    sampling.add_argument("--top-k", type=int, default=-1, metavar="K", help="top-k; -1 is off")
    sampling.add_argument("--top-p", type=float, default=1.0, metavar="P", help="top-p (1)")
    sampling.add_argument(
        "--seed",
        type=int,
        default=None,
        metavar="S",
        help="seed of the random numbers; the same seed gives the same text",
    )
    sampling.add_argument(
        "--stop",
        action="append",
        default=[],
        metavar="TEXT",
        help="stop when this text is generated and cut it from the output (repeatable)",
    )
    _engine_flags(run)
    run.add_argument("-q", "--quiet", action="store_true", help="do not print the start-up line")
    run.add_argument(
        "-v", "--verbose", action="count", default=0, help="log progress; twice for debug"
    )


def _pack_parser(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:  # pyright: ignore[reportPrivateUsage]
    pack = commands.add_parser(
        "pack",
        help="pack a local safetensors checkpoint into a 4 KiB-aligned AYPK01 cache file",
        description="Convert a local Hugging Face safetensors checkpoint once into a single "
        "4 KiB-aligned AYPK01 binary cache for fast zero-copy mmap startups.",
    )
    pack.add_argument("model", help="local safetensors checkpoint directory")
    pack.add_argument(
        "--out",
        type=Path,
        default=None,
        metavar="FILE",
        help="output .ayaka file path (default: ~/.cache/ayaka/packed/<sha>.ayaka)",
    )
    pack.add_argument(
        "--dtype",
        choices=sorted(dtype.label for dtype in COMPUTE_DTYPES),
        default="bf16",
        help="target compute dtype stored in the packed cache (bf16)",
    )
    pack.add_argument(
        "--quant",
        choices=("none", "rht-lut3"),
        default="none",
        help="optional offline quantization applied during packing (none, rht-lut3) (none)",
    )
    pack.add_argument(
        "--no-fsync",
        dest="fsync",
        action="store_false",
        help="skip os.fsync before atomic rename (faster on ephemeral disks)",
    )
    pack.add_argument("-v", "--verbose", action="count", default=0, help="log more")


def _info_parser(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:  # pyright: ignore[reportPrivateUsage]
    info = commands.add_parser(
        "info",
        help="print the version, devices, backends, extras and directories",
        description="Print what this installation has: the version, the devices, the ops backends "
        "that run here, the installed extras and the directories Ayaka uses, with their sizes.",
    )
    info.add_argument("--output", choices=("text", "json"), default="text", help="text or json")
    info.add_argument("-v", "--verbose", action="count", default=0, help="log more")


def _config_parser(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:  # pyright: ignore[reportPrivateUsage]
    config = commands.add_parser(
        "config",
        help="print the settings a server would use",
        description="Inspect the configuration.",
    )
    actions = config.add_subparsers(dest="action", metavar="action")
    show = actions.add_parser(
        "show",
        help="print each server setting and where it comes from",
        description="Print the server settings `ayaka serve` would use with the same flags, each "
        "with its source: a flag, the configuration file or the default.",
    )
    _server_flags(show)
    show.add_argument("-v", "--verbose", action="count", default=0, help="log more")


def _bench_parser(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:  # pyright: ignore[reportPrivateUsage]
    bench = commands.add_parser(
        "bench",
        help="measure a model on this machine: prompt read, generation, first token, sanity",
        description="Load a model in-process and measure prompt read (cold), generation, the "
        "first token (cold and warm), a short agent session, peak memory, and two sanity checks "
        "(a forced tool call, a JSON answer). Writes results.json with every raw run. Exit codes: "
        "0 done, 1 the benchmark failed, 2 a sanity check failed (the result is written and "
        "marked invalid).",
    )
    bench.add_argument("model", help="a local model directory or a Hugging Face repo id")
    bench.add_argument(
        "--out",
        type=Path,
        metavar="DIR",
        help="where results.json goes (benchmarks/results/<date>-<machine>/, ignored by git)",
    )
    bench.add_argument(
        "--history",
        type=Path,
        metavar="DIR",
        help="append the summary line to DIR/bench.jsonl (benchmarks/history when it exists)",
    )
    bench.add_argument("--quick", action="store_true", help="1K and 4K only, two repetitions")
    bench.add_argument("--seed", type=int, default=0, help="the run's seed (sampling is greedy)")
    bench.add_argument(
        "--record",
        type=Path,
        metavar="DIR",
        help="write every benchmark request as token ids to DIR (owner-only)",
    )
    bench.add_argument("--json", action="store_true", help="print results.json, not the summary")
    bench.add_argument(
        "--max-running", type=int, metavar="N", help="requests run at once (from the memory plan)"
    )
    _engine_flags(bench)
    bench.add_argument("-v", "--verbose", action="count", default=0, help="log more")


def _connect_parser(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:  # pyright: ignore[reportPrivateUsage]
    connect = commands.add_parser(
        "connect",
        help="configure a coding tool for a running server, and check it",
        description="Print, write or check the configuration of a coding tool "
        "(claude-code, codex, opencode, pi, cline, agy) for a running `ayaka serve`. Exit codes of "
        "--check: 0 every step passed or could not be measured, 1 a step failed, 2 the check could "
        "not run.",
    )
    connect.add_argument("tool", nargs="?", help="claude-code, codex, opencode, pi, cline or agy")
    target = connect.add_argument_group("the server")
    target.add_argument("--url", help="the server's root URL (from the server settings)")
    target.add_argument("--model", help="the model name the tool sends (the server's first name)")
    target.add_argument("--small-model", help="the name for the tool's background work")
    target.add_argument("--api-key-file", type=Path, metavar="FILE", help="the server's key")
    target.add_argument("--config", type=Path, metavar="FILE", help="a TOML file with [server]")
    mode = connect.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="write the tool's configuration file")
    mode.add_argument("--check", action="store_true", help="run the seven steps")
    mode.add_argument("--observe", action="store_true", help="count the tool's fixed prompt")
    connect.add_argument("--yes", action="store_true", help="write without asking (--write)")
    connect.add_argument(
        "--create-dirs", action="store_true", help="create the file's folder if missing (--write)"
    )
    connect.add_argument(
        "--timeout", type=float, default=60.0, metavar="S", help="seconds per step (--check)"
    )
    connect.add_argument(
        "--tokenizer", metavar="MODEL", help="the model whose tokenizer counts (--observe)"
    )
    connect.add_argument("--port", type=int, default=8100, help="the proxy's port (--observe)")
    connect.add_argument(
        "--listen", default="127.0.0.1", metavar="HOST", help="the proxy's address (--observe)"
    )
    connect.add_argument(
        "--out", type=Path, metavar="DIR", help="where the counts go (--observe; owner-only)"
    )
    connect.add_argument(
        "--record", type=Path, metavar="DIR", help="also keep each request in DIR (--observe)"
    )
    connect.add_argument(
        "--count",
        type=int,
        default=3,
        metavar="N",
        help="model requests to wait for; the largest is the tool's floor (--observe)",
    )
    connect.add_argument("--output", choices=("text", "json"), default="text", help="text or json")
    connect.add_argument("-v", "--verbose", action="count", default=0, help="log more")


def _engine_flags(command: argparse.ArgumentParser) -> None:
    """The flags that say where and how the model runs, shared by engine subcommands."""
    where = command.add_argument_group("where and how it runs")
    where.add_argument(
        "--device", default="cpu", metavar="DEVICE", help="cpu, cuda or cuda:N (cpu)"
    )
    where.add_argument(
        "--dtype",
        choices=sorted(dtype.label for dtype in COMPUTE_DTYPES),
        default="fp32",
        help="compute dtype of the model (fp32)",
    )
    where.add_argument(
        "--backends",
        default="torch",
        metavar="LIST",
        help="ops backends, most preferred first, comma separated; each op family comes from the "
        "first that serves it, e.g. flashinfer,torch on Linux or WSL2 (torch)",
    )
    where.add_argument(
        "--cuda-graph",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="capture decode steps in CUDA graphs at start-up and replay them; on by default on "
        "a GPU, --no-cuda-graph runs every step eagerly",
    )
    where.add_argument(
        "--piecewise-graph",
        action="store_true",
        help="capture dense Llama and Qwen2 prefill MLPs on CUDA",
    )
    where.add_argument(
        "--sphere-blocks",
        type=int,
        default=0,
        help="optional sparse sealed-block budget per query (0 disables; above 1024 all are read)",
    )
    where.add_argument(
        "--pruned-head",
        action="store_true",
        help="find the token of a greedy decode step of one request with a 4-bit index of the "
        "output head instead of reading all of it; same tokens, needs --dtype bf16 and memory "
        "for a quarter of the head",
    )
    where.add_argument(
        "--no-rope-table",
        action="store_true",
        help="compute the rotary embedding of each step instead of keeping a table of all "
        "positions; same tokens, saves 512 MiB for 1M positions of 128 channels",
    )
    where.add_argument(
        "--share-prefix-reads",
        action="store_true",
        help="let 8 or more decoding requests with the same cached beginning read it together; "
        "faster for long ones, but rounded differently than a request on its own",
    )
    where.add_argument(
        "--graph-buckets",
        default=None,
        metavar="LIST",
        help="decode batch sizes captured in CUDA graphs, comma separated (default: 1,2,4,8,16,32)",
    )
    where.add_argument(
        "--structured-backend",
        choices=("llguidance", "xgrammar"),
        default="llguidance",
        help="grammar compiler backend for structured output (llguidance)",
    )
    where.add_argument(
        "--memory-ratio",
        type=float,
        default=None,
        metavar="R",
        help="share of the free memory the engine may use, in (0, 1] (0.9)",
    )
    where.add_argument(
        "--kv-reserve-tokens",
        type=int,
        default=None,
        metavar="N",
        help="tokens of KV one request must be able to hold; the model context when absent",
    )
    where.add_argument(
        "--kv-dtype",
        choices=("auto", "fp8", "sealkv_k4v4", "sealkv_k4v2", "sealkv_k2v2", "sealkv_v2_k4v2"),
        default="auto",
        help="KV cache storage dtype: auto (compute dtype), fp8 (float8_e4m3fn), or "
        "SealKV codecs (sealkv_k4v4, sealkv_k4v2, sealkv_k2v2, sealkv_v2_k4v2)",
    )
    where.add_argument(
        "--kv-fp8-scale",
        type=float,
        default=1.0,
        metavar="SCALE",
        help="static dequantization scale for --kv-dtype fp8 (1.0)",
    )
    where.add_argument(
        "--sealkv-tiered",
        action="store_true",
        help="enable opt-in SealKV Tiered two-tier host-RAM cold groups + GPU resident index "
        "(requires a SealKV --kv-dtype)",
    )
    where.add_argument(
        "--sealkv-group-budget",
        type=int,
        default=64,
        metavar="G",
        help="per-KV-head 128-token cold group budget in --sealkv-tiered mode (64)",
    )
    where.add_argument(
        "--sealkv-read-mode",
        choices=("full", "guard", "tail", "drop"),
        default="guard",
        help="SealKV Tiered cold read mode: full, guard, tail, or drop (guard)",
    )
    where.add_argument(
        "--sealkv-guard-policy",
        choices=("certified", "calibrated"),
        default="calibrated",
        help="SealKV Tiered guard policy: calibrated (rank tail-mass) or "
        "certified (worst-case) (calibrated)",
    )
    where.add_argument(
        "--sealkv-guard-eps",
        type=float,
        default=0.05,
        metavar="EPS",
        help="SealKV Tiered guard tolerance epsilon in (0, 1) (0.05)",
    )
    where.add_argument(
        "--sealkv-index-layout",
        choices=("compact", "tail", "guard_box4"),
        default="guard_box4",
        help="SealKV Tiered GPU index entry layout: compact, tail, or guard_box4 (guard_box4)",
    )
    where.add_argument(
        "--state-checkpoint-stride",
        type=int,
        default=64,
        metavar="N",
        help="checkpoint recurrent states every N KV blocks, and near the end of every prompt, "
        "for hybrid prefix reuse; a small N slows long prompts down (64)",
    )
    where.add_argument(
        "--state-checkpoint-max-mb",
        type=int,
        default=512,
        metavar="MB",
        help="host RAM budget in MiB for recurrent state prefix checkpoints (512)",
    )
    where.add_argument(
        "--state-checkpoint-policy",
        choices=("adaptive", "fixed"),
        default="adaptive",
        help="recurrent state checkpoint placement: adaptive (sparse distant history, dense "
        "anchors/tails, budget-capped) or fixed stride (adaptive)",
    )
    where.add_argument(
        "--vision-load",
        choices=("eager", "lazy"),
        default="eager",
        help="keep the vision encoder resident (eager) or load it only for uncached images (lazy)",
    )
    where.add_argument(
        "--reprofile",
        action="store_true",
        default=False,
        help="force fresh GPU startup memory measurement instead of reusing a cached profile",
    )
    where.add_argument(
        "--no-prefix-cache",
        dest="prefix_cache",
        action="store_false",
        help="do not share the KV of a prompt prefix between requests",
    )
    where.add_argument("--revision", default="", help="repo branch, tag or commit; default: latest")
    where.add_argument("--tokenizer", default="", help="tokenizer directory or repo id")
    where.add_argument(
        "--offline", action="store_true", help="never use the network; read the local cache only"
    )
    where.add_argument(
        "--pack-cache",
        choices=("off", "auto", "require"),
        default="off",
        help="start from a local AYPK01 file of the packed weights: off (safetensors), auto (reuse "
        "or pack on first load), require (fail if missing). Offloaded experts are read into "
        "page-locked RAM or, where --expert-pin-mode keeps them pageable, mapped from the file "
        "(off)",
    )
    where.add_argument(
        "--pack-verify",
        choices=("auto", "header", "full"),
        default="auto",
        help="AYPK01 integrity check level: auto (CRC32 on copied tensors), header (skip payload "
        "CRC32), full (verify CRC32 on every tensor including mmap views) (auto)",
    )
    where.add_argument(
        "--direct-io",
        choices=("auto", "on", "off"),
        default="auto",
        help="4 KiB-aligned direct checkpoint reads (O_DIRECT / read-only arena I/O with buffered "
        "fallback and POSIX_FADV_DONTNEED): auto, on, off (auto)",
    )
    where.add_argument(
        "--weight-residency",
        choices=("auto", "resident", "prefetch", "mmap"),
        default="auto",
        help="host residency mode for offloaded packed weights: auto (follow --expert-pin-mode), "
        "resident (pinned host slabs), prefetch (mmap with bounded willneed window), mmap "
        "(zero-copy mmap with random access and MADV_DONTNEED) (auto)",
    )
    where.add_argument(
        "--host-kv",
        action="store_true",
        help="enable opt-in host-RAM KV cache offloading and promotion",
    )
    where.add_argument(
        "--ram-keep",
        type=float,
        default=0.20,
        metavar="F",
        help="fraction of host RAM reserved for the OS when --host-kv is set (0.20)",
    )
    where.add_argument(
        "--host-kv-max-mb",
        type=int,
        default=None,
        metavar="MB",
        help="maximum host-RAM KV cache tier size in MiB when --host-kv is set",
    )
    where.add_argument(
        "--host-kv-codec",
        choices=("raw", "fp8", "wht_int4"),
        default="raw",
        help="host-RAM KV compression codec when --host-kv is set (raw, fp8, wht_int4) (raw)",
    )
    where.add_argument(
        "--disk-kv-dir",
        default=None,
        metavar="DIR",
        help="trusted local directory for persistent text KV prefixes (off by default). "
        "SealKV can restore complete snapshots at matching block boundaries",
    )
    where.add_argument(
        "--disk-kv-max-mb",
        type=int,
        default=8192,
        metavar="MB",
        help="maximum L3 disk KV store size in MiB when --disk-kv-dir is set (8192)",
    )
    where.add_argument(
        "--disk-kv-tenant-max-mb",
        type=int,
        metavar="MB",
        help="optional SSD limit per model and cache salt in MiB, within the global budget",
    )
    where.add_argument(
        "--disk-kv-ttl-seconds",
        type=float,
        metavar="SECONDS",
        help="expire cached records this many seconds after writing them",
    )
    where.add_argument(
        "--disk-kv-fsync",
        action="store_true",
        help="flush each SSD record to storage before atomic replacement",
    )
    where.add_argument(
        "--paged-expert-slots",
        type=int,
        default=0,
        metavar="N",
        help="VRAM slots for In-Graph PagedExpertPool on MoE models; 0 keeps experts resident (0)",
    )
    where.add_argument(
        "--expert-pin-mode",
        choices=("auto", "staging", "all"),
        default="auto",
        help="how offloaded MoE experts are held in host RAM: all (page-locked: fastest misses), "
        "staging (pageable, copied through a pinned ring of at most 96 MiB: least locked RAM), or "
        "auto (all when the experts fit 65%% of the usable RAM, else staging) (auto)",
    )
    where.add_argument(
        "--expert-warmup",
        choices=("async", "lazy", "none"),
        default="async",
        help="PagedExpertPool startup warm-up: async (pipelined non-blocking DMA), lazy/none "
        "(stage experts on demand with 0 startup copy) (async)",
    )
    where.add_argument(
        "--paged-expert-lookahead",
        type=int,
        default=0,
        metavar="N",
        help="with --paged-expert-slots, copy the experts the next N MoE layers will probably use "
        "while the layers before them run; needs the native library; 0 copies on demand only (0)",
    )
    where.add_argument(
        "--paged-expert-host-threads",
        type=int,
        default=0,
        metavar="N",
        help="with --paged-expert-slots and FP8 experts in bf16, let N CPU threads evaluate the "
        "experts that are not on the GPU instead of waiting for their copy; needs the native "
        "library; greedy tokens may then depend on which experts were on the GPU; 0 is off (0)",
    )
    where.add_argument(
        "--mlp-vram-fraction",
        type=float,
        default=1.0,
        metavar="F",
        help="fraction of dense GatedMLP channels kept in VRAM via SplitGatedMLP, in [0, 1] (1.0)",
    )
    where.add_argument(
        "--weight-placement",
        choices=("off", "auto"),
        default="off",
        help="auto plans one owner for every weight, GPU, host RAM or checkpoint file, from the "
        "memory this machine has, and copies dense layers and experts to the GPU for each step; "
        "16- and 32-bit checkpoints and FP8 ones with 128x128 blocks, one GPU. Replaces "
        "--paged-expert-slots, --mlp-vram-fraction and --embed-offload (off)",
    )
    where.add_argument(
        "--weight-file-tier",
        action="store_true",
        help="with --weight-placement auto, leave weights that do not fit the RAM in the "
        "checkpoint file and read them when a step needs them",
    )
    where.add_argument(
        "--weight-ram-keep-mb",
        type=int,
        default=4096,
        metavar="MB",
        help="host RAM in MiB that --weight-placement auto leaves free (4096)",
    )
    where.add_argument(
        "--expert-ranking",
        default=None,
        metavar="FILE",
        help="with --weight-placement auto, a JSON object of expert names and numbers: the GPU "
        "owns the experts with the highest ones (default: an even share of every layer)",
    )
    where.add_argument(
        "--mlp-host-rows",
        default="0",
        metavar="N",
        help="with --weight-placement auto, run the dense layers held in host RAM on the CPU in "
        "steps of at most N rows instead of copying them to the GPU; auto measures the machine "
        "and picks N. Tokens can differ slightly from the GPU's (0)",
    )
    where.add_argument(
        "--embed-offload",
        choices=("auto", "on", "off"),
        default="auto",
        help="keep the token embedding table in host RAM and copy one step's rows to the GPU: on, "
        "off, or auto (on with --paged-expert-slots); only for untied tables of the supported "
        "architectures (auto)",
    )
    _scheduling_flags(command)
    _speculative_flags(command)


def _scheduling_flags(command: argparse.ArgumentParser) -> None:
    order = command.add_argument_group("scheduling")
    order.add_argument(
        "--max-model-len",
        type=int,
        default=None,
        metavar="N",
        help="longest sequence (prompt and output) a request may reach, below the model's "
        "context (or extended context with --rope-scaling); less KV per request lets more run at "
        "once (the model's context)",
    )
    order.add_argument(
        "--rope-scaling",
        default=None,
        metavar="SPEC",
        help="explicit rotary context extension: 'yarn:auto' (2x <=2x native, 4x <=4x native), "
        "'yarn:<factor>' (e.g. yarn:2.0, yarn:4.0), or a JSON rope_scaling object (native)",
    )
    order.add_argument(
        "--max-tokens-per-step",
        type=int,
        default=8192,
        metavar="N",
        help="most prompt tokens one prefill step computes, capped by the memory plan (8192)",
    )
    order.add_argument(
        "--mixed-batches",
        action="store_true",
        help="decode the running requests inside prefill steps instead of alternating the two; "
        "such steps run without CUDA graphs (off)",
    )
    order.add_argument(
        "--async-scheduling",
        action="store_true",
        help="plan each decode step while the one before still runs on the device, so host "
        "work overlaps compute. Verification steps wait for results (off)",
    )
    order.add_argument(
        "--scheduling-policy",
        choices=("fcfs", "priority", "cache_aware", "slo_slack"),
        default="fcfs",
        help="queue order: fcfs; priority (a request's priority field, higher first); "
        "cache_aware (of the first waiting requests, the one with the longest prompt prefix "
        "already in the prefix cache); or slo_slack (priority, then the request whose ttft_slo_ms "
        "or timeout_s leaves the least time after its prefill, with anti-starvation aging; "
        "always the Python scheduler) (fcfs)",
    )
    order.add_argument(
        "--slo-admission",
        action="store_true",
        help="answer 429 with Retry-After when the work ahead of a request is predicted to make "
        "its first token later than its ttft_slo_ms, and to requests of negative priority while "
        "the KV cache is under pressure (off)",
    )
    order.add_argument(
        "--ttft-slo-ms",
        type=float,
        default=None,
        metavar="MS",
        help="first-token target of requests that send no ttft_slo_ms (none)",
    )
    order.add_argument(
        "--step-composer",
        choices=("strict_split", "mixed_budget"),
        default=None,
        help="step composition strategy: strict_split (separate prefill and decode steps unless "
        "--mixed-batches is set) or mixed_budget (reserves decode rows first and budgets mixed "
        "prefill chunks under --tpot-slo-ms; on CUDA requires --piecewise-graph or "
        "--no-cuda-graph) (strict_split)",
    )
    order.add_argument(
        "--tpot-slo-ms",
        type=float,
        default=None,
        metavar="MS",
        help="target per-step decode latency ceiling in milliseconds for "
        "--step-composer mixed_budget (50 ms default when mixed_budget is active)",
    )
    order.add_argument(
        "--preemption-policy",
        choices=("newest", "lowest_progress"),
        default="newest",
        help="which running request gives up its KV first under memory pressure, after the "
        "lowest priority: the newest, or the one with the least progress (newest)",
    )
    order.add_argument(
        "--scheduler-backend",
        choices=("auto", "python", "rust"),
        default="auto",
        help="scheduler implementation: auto/python use the Python scheduler; rust opts into "
        "ayaka_native.NativeSchedulerCore when built and supported. With Rust, an out-of-memory "
        "error fails every request in the affected batch without retry. Pool resizing and "
        "prefix prewarming are unavailable (auto)",
    )
    order.add_argument(
        "--max-in-flight",
        type=int,
        default=1,
        metavar="N",
        help="maximum overlapped decode steps in flight with --async-scheduling (1)",
    )


def _speculative_flags(command: argparse.ArgumentParser) -> None:
    spec = command.add_argument_group("speculative decoding")
    spec.add_argument(
        "--speculative",
        choices=("off", *SPECULATIVE_METHODS),
        default="off",
        help="speculative decoding method; off disables speculation (off)",
    )
    spec.add_argument(
        "--spec-max-draft-tokens",
        type=int,
        default=8,
        metavar="K",
        help="maximum draft tokens per round (8)",
    )
    spec.add_argument(
        "--spec-controller",
        choices=SPECULATIVE_CONTROLLERS,
        default="cost",
        help="draft window controller (cost)",
    )
    spec.add_argument(
        "--spec-fixed-k",
        type=int,
        default=2,
        metavar="K",
        help="draft window length when --spec-controller=fixed (2)",
    )
    spec.add_argument(
        "--spec-mtp-depth",
        type=int,
        default=1,
        metavar="D",
        help="sequential MTP draft steps per round (1)",
    )
    spec.add_argument(
        "--spec-mtp-vocab-limit",
        type=int,
        default=0,
        metavar="V",
        help="experimental reduced MTP vocab rows; 0 uses full target head (0)",
    )
    spec.add_argument(
        "--spec-lookup-override",
        type=int,
        default=0,
        metavar="N",
        help="prefer n-gram lookup over model drafter when match reaches N tokens; 0 disables (0)",
    )
    spec.add_argument(
        "--spec-draft-model",
        default="",
        metavar="MODEL",
        help="draft checkpoint for --speculative=dflash",
    )
    spec.add_argument(
        "--spec-confidence-threshold",
        type=float,
        default=0.0,
        metavar="P",
        help="cumulative probability cutoff for block drafting; 0 disables (0)",
    )
    spec.add_argument(
        "--spec-context-cap",
        type=int,
        default=0,
        metavar="N",
        help="maximum committed context tokens kept for DFlash; 0 keeps all (0)",
    )


def _serve_parser(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:  # pyright: ignore[reportPrivateUsage]
    serve = commands.add_parser(
        "serve",
        help="answer OpenAI and Anthropic clients over HTTP",
        description="Load a model and answer OpenAI Chat Completions, Completions and Responses "
        "and Anthropic Messages requests over HTTP. Needs the serve extra.",
    )
    serve.add_argument("model", help="a local model directory or a Hugging Face repo id")
    _server_flags(serve)
    serve.add_argument(
        "--max-running", type=int, metavar="N", help="requests run at once (from the memory plan)"
    )
    _engine_flags(serve)
    serve.add_argument(
        "--record",
        type=Path,
        metavar="DIR",
        help="write every request's prompt and output token ids to DIR (owner-only; off by "
        "default; the files hold the session's content)",
    )
    serve.add_argument(
        "-v", "--verbose", action="count", default=0, help="log more; twice for debug"
    )


def _plan_parser(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:  # pyright: ignore[reportPrivateUsage]
    plan = commands.add_parser(
        "plan",
        help="print whether a model fits this machine and how memory would be divided",
        description="Plan the memory of a model on this machine with the planner a start-up "
        "runs: weights, KV cache, context per request, requests at once. Reads config.json or a "
        "GGUF header only: no weight is loaded, nothing is downloaded. Exits 5 if it does not fit.",
    )
    plan.add_argument("model", help="a model directory, a .gguf file or a cached Hub repo id")
    plan.add_argument(
        "--max-running", type=int, metavar="N", help="requests run at once (from the memory plan)"
    )
    plan.add_argument("--output", choices=("text", "json"), default="text", help="text or json")
    plan.add_argument(
        "--for",
        dest="for_tool",
        choices=("claude-code", "codex", "opencode", "pi", "cline"),
        help="also say whether one request holds this coding tool's measured prompt "
        "(exit 5 when not)",
    )
    _engine_flags(plan)
    plan.add_argument("-v", "--verbose", action="count", default=0, help="log more")


def _server_flags(command: argparse.ArgumentParser) -> None:
    """The flags of the server settings, shared by ``serve`` and ``config show``."""
    server = command.add_argument_group(
        "server (flags win over --config, which wins over defaults)"
    )
    server.add_argument("--config", type=Path, metavar="FILE", help="a TOML file with [server]")
    server.add_argument("--host", help="address to bind (127.0.0.1: this machine only)")
    server.add_argument("--port", type=int, help=f"TCP port ({DEFAULT_PORT}); 0 picks a free one")
    server.add_argument("--api-key", help="require this key (Authorization: Bearer, or x-api-key)")
    server.add_argument(
        "--api-key-file",
        type=Path,
        metavar="FILE",
        help="read the key from the first line of FILE (keeps it out of the process list)",
    )
    server.add_argument(
        "--admin-api-key",
        help="require this key for admin and MCP write/control operations "
        "(x-admin-api-key or Bearer)",
    )
    server.add_argument(
        "--admin-api-key-file",
        type=Path,
        metavar="FILE",
        help="read the admin key from the first line of FILE (keeps it out of the process list)",
    )
    server.add_argument(
        "--cors-origin",
        action="append",
        metavar="ORIGIN",
        help="let browsers call from ORIGIN; * for any (repeatable)",
    )
    server.add_argument(
        "--served-model-name",
        action="append",
        metavar="NAME",
        help="a name clients may use for the model; the first is reported (repeatable)",
    )
    server.add_argument(
        "--reasoning-parser",
        metavar="NAME",
        help="the model's reasoning format: think, deepseek_r1, deepseek_v3, glm45, minimax_m3, "
        "inkling",
    )
    server.add_argument(
        "--tool-call-parser",
        metavar="NAME",
        help="tool-call format (hermes, llama3_json, qwen3_json, deepseek_json, qwen3_coder, "
        "mimo, glm_xml, minimax_m2, minimax_m3, deepseek_dsml, inkling)",
    )
    server.add_argument(
        "--tool-strict-level",
        choices=("auto", "function", "parameter"),
        default=None,
        help="tool schema enforcement level: auto, function or parameter (auto)",
    )
    server.add_argument(
        "--engine-grpc",
        metavar="ADDR",
        help="connect HTTP gateway to a remote InferenceService target (host:port or unix:PATH)",
    )
    server.add_argument("--max-body-bytes", type=int, metavar="N", help="largest request body")
    server.add_argument(
        "--shutdown-timeout",
        type=float,
        metavar="S",
        help="seconds requests in flight get after SIGINT/SIGTERM (30)",
    )
    server.add_argument(
        "--sse-coalesce-ms", type=int, metavar="MS", help="wait this long to batch tokens (0)"
    )
    server.add_argument(
        "--keepalive", type=float, metavar="S", help="idle seconds between keepalive frames (15)"
    )
    server.add_argument(
        "--slow-client-timeout",
        type=float,
        metavar="S",
        help="cancel a request whose client blocks a write this long (30)",
    )
    server.add_argument(
        "--stall-timeout",
        type=float,
        metavar="S",
        help="/health answers stalled once the engine has work but no progress for S (60)",
    )
    server.add_argument(
        "--no-normalize",
        dest="normalize_prompts",
        action="store_false",
        default=None,
        help="send every prompt to the tokenizer unchanged, with no client churn rules",
    )
    server.add_argument(
        "--overlong-policy",
        choices=("reject", "truncate"),
        default=None,
        help="what to do when a conversation exceeds context or KV capacity (reject)",
    )
    server.add_argument(
        "--mcp",
        dest="mcp_enabled",
        action="store_true",
        default=None,
        help="mount the opt-in local MCP server on /mcp (read-only by default)",
    )
    server.add_argument(
        "--mcp-allow-write",
        dest="mcp_allow_write",
        action="store_true",
        default=None,
        help="enable MCP write/control tools (stop, bench, connect write); "
        "requires --mcp and --admin-api-key",
    )
    server.add_argument(
        "--session-dir",
        metavar="DIR",
        help="opt-in owner-only directory for persisted /v1/responses sessions (off: RAM only)",
    )
    server.add_argument(
        "--session-max-entries",
        type=int,
        metavar="N",
        help="maximum stored /v1/responses sessions retained in LRU cache (256)",
    )
    server.add_argument(
        "--session-max-mb",
        type=int,
        metavar="MB",
        help="maximum serialized session-store size in MiB (128)",
    )
    server.add_argument(
        "--session-ttl",
        type=float,
        metavar="S",
        help="seconds a stored /v1/responses session remains valid before expiring (3600)",
    )


def _mcp_parser(
    commands: argparse._SubParsersAction[argparse.ArgumentParser],  # pyright: ignore[reportPrivateUsage]
) -> None:
    mcp = commands.add_parser(
        "mcp",
        help="run Ayaka's local Model Context Protocol (MCP) server",
        description="Run the opt-in local MCP server exposing plan, doctor, status, connect, "
        "bench, and stop over stdio (default, standard library only) or loopback Streamable HTTP "
        "(requires the serve extra). Write/control tools stay disabled unless --allow-write "
        "is passed.",
    )
    mcp.add_argument(
        "--transport",
        choices=("stdio", "http"),
        default="stdio",
        help="MCP transport: stdio (default) or http (Streamable HTTP on /mcp)",
    )
    mcp.add_argument(
        "--host",
        default="127.0.0.1",
        help="HTTP bind address for --transport http (127.0.0.1: this machine only)",
    )
    mcp.add_argument(
        "--port",
        type=int,
        default=8001,
        help="HTTP TCP port for --transport http (8001; 0 picks a free port)",
    )
    mcp.add_argument(
        "--allow-write",
        action="store_true",
        help="allow MCP write/control tools (connect write, bench, stop); over HTTP also requires "
        "--admin-api-key-file",
    )
    mcp.add_argument(
        "--server-url",
        help="URL of a running `ayaka serve` instance inspected by status and connect",
    )
    mcp.add_argument(
        "--api-key-file",
        type=Path,
        metavar="FILE",
        help="read the API key from the first line of FILE (auth for HTTP MCP and server probes)",
    )
    mcp.add_argument(
        "--admin-api-key-file",
        type=Path,
        metavar="FILE",
        help="read the admin API key from the first line of FILE (required for HTTP --allow-write)",
    )
    mcp.add_argument("-v", "--verbose", action="count", default=0, help="log more")


def _doctor_parser(
    commands: argparse._SubParsersAction[argparse.ArgumentParser],  # pyright: ignore[reportPrivateUsage]
) -> None:
    doctor = commands.add_parser(
        "doctor",
        help="check CUDA, memory, toolchain, disk space and startup profiles",
        description="Run environment and memory-health diagnostics: CUDA driver visibility, "
        "NVML-vs-CUDA free-memory gap, host pinned-RAM headroom, FlashInfer/nvcc availability, "
        "cache disk space and startup profile validity. Prints pass/warn/fail with one concrete "
        "fix per issue. Exits 1 when any check fails.",
    )
    doctor.add_argument("--output", choices=("text", "json"), default="text", help="text or json")
    doctor.add_argument(
        "--min-disk-gib",
        type=float,
        default=5.0,
        metavar="GIB",
        help="minimum free disk space on cache directories in GiB (5.0)",
    )
    doctor.add_argument("-v", "--verbose", action="count", default=0, help="log more")


def _replay_parser(
    commands: argparse._SubParsersAction[argparse.ArgumentParser],  # pyright: ignore[reportPrivateUsage]
) -> None:
    replay = commands.add_parser(
        "replay",
        help="replay a recorded ayaka.session/1 trace and verify token parity and cache hit rate",
        description="Load a model and replay a recorded session JSONL file from --record DIR, "
        "checking generated token parity, cache hit rate, and request latencies.",
    )
    replay.add_argument("session", type=Path, help="path to session-*.jsonl created by --record")
    replay.add_argument(
        "--model", required=True, help="a local model directory or a Hugging Face repo id"
    )
    replay.add_argument("--output", choices=("text", "json"), default="text", help="text or json")
    replay.add_argument(
        "--max-running", type=int, metavar="N", help="requests run at once (from the memory plan)"
    )
    _engine_flags(replay)
    replay.add_argument("-v", "--verbose", action="count", default=0, help="log more")


def _engine_server_parser(
    commands: argparse._SubParsersAction[argparse.ArgumentParser],  # pyright: ignore[reportPrivateUsage]
) -> None:
    srv = commands.add_parser(
        "engine-server",
        help="run the gRPC inference engine server for remote HTTP gateways",
        description="Load a model and expose InferenceService over gRPC or Unix Domain Sockets.",
    )
    srv.add_argument("model", help="a local model directory or a Hugging Face repo id")
    srv.add_argument(
        "--listen", default="127.0.0.1:50051", metavar="ADDR", help="gRPC bind address or unix:PATH"
    )
    srv.add_argument("--max-running", type=int, metavar="N", help="requests run at once")
    _engine_flags(srv)
    srv.add_argument("-v", "--verbose", action="count", default=0, help="log more")


def _render_server_parser(
    commands: argparse._SubParsersAction[argparse.ArgumentParser],  # pyright: ignore[reportPrivateUsage]
) -> None:
    srv = commands.add_parser(
        "render-server",
        help="run the engine-free gRPC prompt rendering and output parsing server",
        description="Serve RenderService without loading PyTorch or a GPU.",
    )
    srv.add_argument("model", help="a local tokenizer directory or a Hugging Face repo id")
    srv.add_argument(
        "--listen", default="127.0.0.1:50052", metavar="ADDR", help="gRPC bind address or unix:PATH"
    )
    srv.add_argument("--max-model-len", type=int, default=32768, metavar="N", help="context limit")
    srv.add_argument("--revision", default="", help="repo branch, tag or commit")
    srv.add_argument("--tokenizer", default="", help="tokenizer directory or repo id")
    srv.add_argument("--offline", action="store_true", help="never use the network")
    _server_flags(srv)
    srv.add_argument("-v", "--verbose", action="count", default=0, help="log more")
