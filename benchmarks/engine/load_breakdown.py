"""Where the time and the host RAM of a start-up go, and what the disk alone would take.

Four measurements, each a process of its own::

    disk     read the checkpoint with nothing behind it: the least time a cold load can take
    stream   copy some shards into the model from the disk and again from the page cache, where
             the copy costs what it costs without a disk; read other shards for comparison
    weights  load the weights once, without an engine: what two ways to read a pack differ in
    load     build the engine once, time its phases, sample its host RAM, then serve requests

``weights`` and ``load`` also report which way the weights really came (``weights_from``), how many
bytes were read, checked and copied, and how long the reader threads spent on each. Those seconds
are summed over threads that run at the same time: they do not add up to the time that passed.

    uv run python -m benchmarks.engine.load_breakdown disk /path/to/snapshot --cold
    uv run python -m benchmarks.engine.load_breakdown stream /path/to/snapshot
    uv run python -m benchmarks.engine.load_breakdown load /path/to/snapshot --cold \\
        --paged-expert-slots 5200 --runs 2044+64 --output benchmarks/results/load.json

``--cold`` empties the page cache of the machine first, by filling the RAM for a few seconds.
Without it a file that was read before comes from RAM. Every result records the bytes that block
devices really read meanwhile, so a run that was not cold shows itself.
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import itertools
import mmap
import os
import statistics
import threading
import time
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

try:
    import resource
except ImportError:  # Windows has no POSIX resource module
    resource = None

import torch
from benchmarks._machine import machine, write

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

_MIB: Final = 2**20
_GIB: Final = 2**30
_CHUNK: Final = 16 * _MIB
#: Memory that emptying the page cache leaves alone.
_KEEP_FREE: Final = 6 * _GIB
_RSS_FIELDS: Final = ("RssAnon", "RssFile", "RssShmem", "VmRSS")


def _available_bytes() -> int:
    for line in Path("/proc/meminfo").read_text(encoding="ascii").splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    raise SystemExit("/proc/meminfo does not say how much memory is available")


def _evict_page_cache() -> None:
    """Empty most of the page cache by asking for the memory it is in, and giving that back.

    A container may not write ``/proc/sys/vm/drop_caches``, and ``POSIX_FADV_DONTNEED`` on a file
    leaves the cache of the image file under its loop device alone. The kernel takes clean pages
    back before anything else, so nothing is lost; :data:`_KEEP_FREE` stays available throughout.
    """
    os.sync()
    held: list[torch.Tensor] = []
    while _available_bytes() > _KEEP_FREE + _GIB:
        held.append(torch.ones(_GIB, dtype=torch.uint8))
    held.clear()


def _device_read_bytes() -> int:
    """Bytes read so far by the block devices that have a queue of their own (no loop devices)."""
    total = 0
    for line in Path("/proc/diskstats").read_text(encoding="ascii").splitlines():
        fields = line.split()
        name = fields[2]
        if name.startswith(("loop", "ram", "dm-")) or not Path(f"/sys/block/{name}").exists():
            continue
        total += int(fields[5]) * 512
    return total


def _status() -> dict[str, int]:
    """This process's resident memory by kind, in bytes."""
    found: dict[str, int] = {}
    for line in Path("/proc/self/status").read_text(encoding="ascii").splitlines():
        name, _, rest = line.partition(":")
        if name in _RSS_FIELDS or name == "VmHWM":
            found[name] = int(rest.split()[0]) * 1024
    return found


class _MemorySampler:
    """Samples the resident memory in a thread and keeps the peaks.

    ``VmHWM`` counts mapped file pages, which the kernel can take back at any time. The peak of
    ``RssAnon`` does not, so the two together tell a real second copy from a mapped file.
    """

    def __init__(self, interval: float = 0.05) -> None:
        self.peaks = dict.fromkeys(_RSS_FIELDS, 0)
        self.at_peak: dict[str, int] = {}
        self._interval = interval
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _sample(self) -> None:
        now = _status()
        if now["VmRSS"] > self.peaks["VmRSS"]:
            self.at_peak = now
        for field in _RSS_FIELDS:
            self.peaks[field] = max(self.peaks[field], now[field])

    def _run(self) -> None:
        self._sample()
        while not self._stop.wait(self._interval):
            self._sample()

    def __enter__(self) -> _MemorySampler:
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        self._thread.join()


class _Phases:
    """Total seconds and calls of the functions it wraps. A phase inside another counts in both."""

    def __init__(self) -> None:
        self.seconds: dict[str, float] = {}
        self.calls: dict[str, int] = {}
        self._undo: list[tuple[Any, str, Any]] = []
        self._lock = threading.Lock()

    def wrap(self, owner: Any, attribute: str, label: str) -> None:
        """Time every call of ``owner.attribute`` until :meth:`restore`."""
        original = getattr(owner, attribute)

        def timed(*args: Any, **kwargs: Any) -> Any:
            started = time.perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                elapsed = time.perf_counter() - started
                with self._lock:
                    self.seconds[label] = self.seconds.get(label, 0.0) + elapsed
                    self.calls[label] = self.calls.get(label, 0) + 1

        setattr(owner, attribute, timed)
        self._undo.append((owner, attribute, original))

    def restore(self) -> None:
        while self._undo:
            owner, attribute, original = self._undo.pop()
            setattr(owner, attribute, original)


class _Transfers:
    """What the reader threads moved while a model loaded, and where its weights came from.

    It replaces functions of the loader while it is entered, like :class:`_Phases`, so the loader
    itself carries no counters. Reading a file that a direct handle cannot serve any more falls back
    to the page cache; ``fallbacks`` tells such a load from a direct one.
    """

    def __init__(self, requested: str) -> None:
        self.bytes: Counter[str] = Counter()
        self.thread_seconds: Counter[str] = Counter()
        self.backends: Counter[str] = Counter()
        self.fallbacks = 0
        self.weights_from = "checkpoint"
        self.pack = "off" if requested == "off" else "not used with this placement"
        self._lock = threading.Lock()
        self._loading_model = 0
        self._undo: list[Callable[[], None]] = []

    def _replace(self, owner: Any, name: str, make: Callable[[Any], Any]) -> None:
        own = name in vars(owner)
        original = getattr(owner, name)
        setattr(owner, name, make(original))
        if own:
            self._undo.append(lambda: setattr(owner, name, original))
        else:  # inherited: an attribute left behind would hide the one of the base class
            self._undo.append(lambda: delattr(owner, name))

    def _count(self, owner: Any, name: str, kind: str, size: Callable[..., int]) -> None:
        """Add the bytes ``size(result, *args)`` and the time of each call to ``kind``."""

        def make(original: Any) -> Any:
            def counted(*args: Any, **kwargs: Any) -> Any:
                started = time.perf_counter()
                result = original(*args, **kwargs)
                elapsed = time.perf_counter() - started
                with self._lock:
                    self.bytes[kind] += size(result, *args)
                    self.thread_seconds[kind] += elapsed
                return result

            return counted

        self._replace(owner, name, make)

    def __enter__(self) -> _Transfers:
        from ayaka.model_loader import loader, packer
        from ayaka.utils.shard_file import ShardFile

        try:
            from ayaka.model_loader import aypk_parts as _aypk_parts
        except ImportError:
            _aypk_parts = None

        def loading(original: Any) -> Any:
            def run(*args: Any, **kwargs: Any) -> Any:
                with self._lock:
                    self._loading_model += 1
                try:
                    return original(*args, **kwargs)
                finally:
                    with self._lock:
                        self._loading_model -= 1

            return run

        def opened(original: Any) -> Any:
            def init(file: Any, *args: Any, **kwargs: Any) -> None:
                original(file, *args, **kwargs)
                with self._lock:
                    self.backends[file.io_backend] += 1

            return init

        def gave_up(original: Any) -> Any:
            def disable(file: Any) -> None:
                with self._lock:
                    self.fallbacks += file.is_direct
                original(file)

            return disable

        def looked_up(original: Any) -> Any:
            def path(*args: Any, **kwargs: Any) -> Any:
                self.pack = "missing"
                return original(*args, **kwargs)

            return path

        def filled(original: Any) -> Any:
            def fill(*args: Any, **kwargs: Any) -> Any:
                self.pack = "refused"
                mapped = original(*args, **kwargs)
                self.pack, self.weights_from = "used", "pack"
                self.bytes["mapped"] += mapped
                return mapped

            return fill

        def verified(original: Any) -> Any:
            def verify(aypk: Any, entries: Any) -> None:
                original(aypk, entries)
                if aypk.has_checksums:
                    self.bytes["read_to_verify"] += sum(entry.nbytes for entry in entries)

            return verify

        self._replace(loader, "load_model", loading)
        self._replace(ShardFile, "__init__", opened)
        self._replace(ShardFile, "_disable_direct_and_fallback", gave_up)
        self._replace(loader, "aypk_cache_path", looked_up)
        self._replace(packer, "_fill_from_aypk", filled)
        self._replace(packer, "_verify_mapped_entries", verified)
        read_modules: list[Any] = [loader, packer]
        if _aypk_parts is not None and hasattr(_aypk_parts, "read_bytes"):
            read_modules.append(_aypk_parts)
        for module in read_modules:  # what was asked for; the rest of what was read is padding
            self._count(module, "read_bytes", "requested", lambda memory, *_: memory.numel())
        self._count(
            ShardFile,
            "_read_direct_aligned_span",
            "read_direct",
            lambda done, _file, view, *_: len(view) if done else 0,
        )
        self._count(
            ShardFile, "read_into", "read_buffered", lambda _none, _file, view, _at: len(view)
        )
        self._count(zlib, "crc32", "checksummed", lambda _crc, data, *_: memoryview(data).nbytes)
        self._count(ctypes, "memmove", "copied_in_ram", lambda _none, _to, _from, size: size)

        def copy_counted(original: Any) -> Any:
            def run(to: Any, *args: Any, **kwargs: Any) -> Any:
                if self._loading_model <= 0:
                    return original(to, *args, **kwargs)
                started = time.perf_counter()
                result = original(to, *args, **kwargs)
                elapsed = time.perf_counter() - started
                with self._lock:
                    self.bytes["copied_by_torch"] += to.nbytes
                    self.thread_seconds["copied_by_torch"] += elapsed
                return result

            return run

        self._replace(torch.Tensor, "copy_", copy_counted)
        return self

    def __exit__(self, *_: object) -> None:
        while self._undo:
            self._undo.pop()()

    def report(self) -> dict[str, Any]:
        read = self.bytes["read_direct"] + self.bytes["read_buffered"]
        return {
            "weights_from": self.weights_from,
            "pack": self.pack,
            "io_backends": dict(self.backends),
            "direct_fallbacks": self.fallbacks,
            "bytes": {**self.bytes, "padding": max(0, read - self.bytes["requested"])},
            "thread_seconds": dict(self.thread_seconds),
        }


def _faults() -> dict[str, int] | None:
    if resource is None:
        return None
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return {"major": usage.ru_majflt, "minor": usage.ru_minflt}


def _fault_delta(before: dict[str, int] | None) -> dict[str, int] | None:
    after = _faults()
    if before is None or after is None:
        return None
    return {kind: count - before[kind] for kind, count in after.items()}


def _shards(model: str) -> list[Path]:
    shards = sorted(Path(model).glob("*.safetensors"))
    if not shards:
        raise SystemExit(f"{model} holds no .safetensors files")
    return shards


def _read_ranges(ranges: Iterator[tuple[Path, int]], readers: int, *, direct: bool) -> int:
    """Read every ``(file, offset)`` chunk with ``readers`` threads; the bytes that arrived."""
    lock = threading.Lock()

    def work() -> int:
        # Anonymous mappings start on a page, which is what O_DIRECT needs.
        buffer = memoryview(mmap.mmap(-1, _CHUNK))
        files: dict[Path, int] = {}
        done = 0
        try:
            while True:
                with lock:
                    item = next(ranges, None)
                if item is None:
                    return done
                path, offset = item
                if path not in files:
                    flags = os.O_RDONLY | (os.O_DIRECT if direct else 0)
                    files[path] = os.open(path, flags)
                done += os.preadv(files[path], [buffer], offset)
        finally:
            for descriptor in files.values():
                os.close(descriptor)

    with ThreadPoolExecutor(readers) as pool:
        return sum(future.result() for future in [pool.submit(work) for _ in range(readers)])


def _disk(args: argparse.Namespace) -> dict[str, Any]:
    shards = _shards(args.model)
    chunks = [(path, offset) for path in shards for offset in range(0, path.stat().st_size, _CHUNK)]
    per_run = max(1, int(args.gib * _GIB) // _CHUNK)
    results: list[dict[str, Any]] = []
    if args.cold:
        _evict_page_cache()
    # Each run reads its own part of the checkpoint while there is some left.
    source = itertools.cycle(chunks)
    for direct, readers in itertools.product((False, True), args.readers):
        for repeat in range(args.repeats):
            part = list(itertools.islice(source, per_run))
            device = _device_read_bytes()
            started = time.perf_counter()
            try:
                done = _read_ranges(iter(part), readers, direct=direct)
            except OSError as exc:
                results.append({"direct": direct, "readers": readers, "error": str(exc)})
                break
            seconds = time.perf_counter() - started
            results.append(
                {
                    "direct": direct,
                    "readers": readers,
                    "repeat": repeat,
                    "bytes": done,
                    "seconds": seconds,
                    "mb_per_second": done / seconds / 1e6,
                    "device_read_bytes": _device_read_bytes() - device,
                }
            )
            print(
                f"{'O_DIRECT' if direct else 'buffered':>8} {readers} reader(s): "
                f"{results[-1]['mb_per_second']:7.0f} MB/s",
                flush=True,
            )
    return {"disk": results, "checkpoint_bytes": sum(path.stat().st_size for path in shards)}


def _load_config(args: argparse.Namespace) -> Any:
    from ayaka.configs.cache import CacheConfig
    from ayaka.configs.device import DeviceConfig
    from ayaka.configs.engine import EngineConfig
    from ayaka.configs.host_memory import HostMemoryConfig
    from ayaka.configs.model_source import ModelSourceConfig
    from ayaka.configs.scheduler import SchedulerConfig
    from ayaka.utils.dtypes import DType

    return EngineConfig(
        source=ModelSourceConfig(
            args.model,
            offline=True,
            pack_cache=args.pack_cache,
            pack_verify=args.pack_verify,
            direct_io=args.direct_io,
        ),
        device=DeviceConfig(
            device="cuda",
            dtype=DType.BF16,
            backends=tuple(args.backends.split(",")),
            vision_load="lazy",
        ),
        cache=CacheConfig(memory_ratio=args.memory_ratio, prefix_cache=False),
        scheduler=SchedulerConfig(max_running=1, max_tokens_per_step=args.chunk),
        host_memory=HostMemoryConfig(
            paged_expert_slots=args.paged_expert_slots,
            expert_pin_mode=args.expert_pin_mode,
            weight_residency=args.weight_residency,
        ),
        max_model_len=args.max_model_len,
    )


def _stream(args: argparse.Namespace) -> dict[str, Any]:
    """The loader's own copy of whole shards, next to plain reads of as many other shards.

    A page that was read twice survives :func:`_evict_page_cache`, so no shard is read from the
    disk twice: each group of shards is new to the page cache when its turn comes.
    """
    from ayaka.model_loader import loader

    config = _load_config(args)
    device = config.device
    directory, model = loader.describe_model(config.source, device)
    bound, manifest = loader._bind(model, directory)
    loader._materialize_model(
        model,
        torch.device("cuda"),
        offload_experts_to_cpu=args.paged_expert_slots > 0,
        offload_dense_mlp_to_cpu=False,
        expert_pin_mode=args.expert_pin_mode,
    )
    model.tie_weights()
    groups = list(itertools.batched(_shards(args.model), args.shards, strict=False))
    if len(groups) < 2 * args.repeats:
        raise SystemExit(f"{len(groups)} groups of {args.shards} shards; lower --repeats")
    _evict_page_cache()
    passes: list[dict[str, Any]] = []

    def measure(label: str, size: int, work: Callable[[], object]) -> None:
        device_bytes = _device_read_bytes()
        started = time.perf_counter()
        work()
        torch.cuda.synchronize()
        seconds = time.perf_counter() - started
        passes.append(
            {
                "what": label,
                "bytes": size,
                "seconds": seconds,
                "mb_per_second": size / seconds / 1e6,
                "device_read_bytes": _device_read_bytes() - device_bytes,
            }
        )
        print(f"{label:>15}: {passes[-1]['mb_per_second']:6.0f} MB/s", flush=True)

    for copied, read in itertools.batched(groups[: 2 * args.repeats], 2, strict=True):
        part = {name: ref for name, ref in bound.items() if ref.path in copied}
        size = sum(ref.nbytes for ref in part.values())

        def copy(part: Any = part) -> None:
            loader._stream(model, part, manifest=manifest, max_workers=args.workers)

        chunks = [(p, at) for p in read for at in range(0, p.stat().st_size, _CHUNK)]
        measure("loader, cold", size, copy)
        measure("loader, cached", size, copy)
        measure(
            "reads, cold",
            sum(path.stat().st_size for path in read),
            lambda chunks=chunks: _read_ranges(iter(chunks), max(args.readers), direct=False),
        )
    speed = {
        label: statistics.median(p["mb_per_second"] for p in passes if p["what"] == label)
        for label in ("loader, cold", "loader, cached", "reads, cold")
    }
    return {"stream": passes, "median_mb_per_second": speed}


def _weights(args: argparse.Namespace) -> dict[str, Any]:
    """Load the weights as the engine would, and nothing else."""
    from ayaka.model_loader import loader

    config = _load_config(args)
    torch.zeros(1, device="cuda")  # the CUDA context is not part of a load
    if args.cold:
        _evict_page_cache()
    faults, device_bytes = _faults(), _device_read_bytes()
    with _MemorySampler() as memory, _Transfers(args.pack_cache) as transfers:
        started = time.perf_counter()
        model = loader.load_model(
            config.source,
            config.device,
            offload_experts_to_cpu=args.paged_expert_slots > 0,
            expert_pin_mode=args.expert_pin_mode,
            weight_residency=args.weight_residency,
        )
        torch.cuda.synchronize()
        seconds = time.perf_counter() - started
    handle = getattr(model, "_aypk_build_handle", None)
    result = {
        "load_seconds": seconds,
        "device_read_bytes": _device_read_bytes() - device_bytes,
        "transfers": transfers.report(),
        "page_faults": _fault_delta(faults),
        "host_peaks": memory.peaks,
        "device_allocated_bytes": torch.cuda.memory_allocated(),
    }
    print(
        f"weights from the {transfers.weights_from} in {seconds:.2f} s "
        f"(pack: {transfers.pack}, io: {dict(transfers.backends)})",
        flush=True,
    )
    if handle is not None:  # the next run needs the whole file
        handle.wait()
        result["pack_written_seconds"] = time.perf_counter() - started
    return result


def _load(args: argparse.Namespace) -> dict[str, Any]:
    from benchmarks.e2e.weight_placement_eval import _prompt_ids, _serve

    from ayaka.engine import build, memory_setup
    from ayaka.layers.ffn.moe import paged_experts
    from ayaka.memory import expert_pool
    from ayaka.model_loader import loader
    from ayaka.models.base import CausalLM

    try:
        from ayaka.memory import weight_store as _weight_store
    except ImportError:
        _weight_store = None

    phases = _Phases()
    wraps: list[tuple[Any, str, str]] = [
        (build, "_plan", "plan"),
        (loader, "load_model", "load_model"),
        (loader, "_bind", "load_model.bind"),
        (loader, "_materialize_model", "load_model.materialize"),
        (loader, "_stream", "load_model.stream"),
        (loader, "load_model_from_aypk", "load_model.read_pack"),
        (loader, "pack_loaded_model", "load_model.write_pack"),
        (CausalLM, "finalize_weights", "load_model.finalize_weights"),
        (memory_setup, "configure_weight_offload", "offload"),
        (expert_pool.PagedExpertPool, "pack_host_slab", "offload.pack_host_slab"),
        (expert_pool, "_alloc_exact_pinned_slab", "offload.pack_host_slab.page_lock"),
        (expert_pool, "alloc_pinned_slab", "load_model.page_lock"),
        (build, "startup_run", "startup_run"),
    ]
    if _weight_store is not None:
        wraps.append((_weight_store.WeightStore, "_memory", "load_model.slab_alloc"))
    for owner, attribute, label in wraps:
        if hasattr(owner, attribute):  # a revision under test may have moved or dropped it
            phases.wrap(owner, attribute, label)
    config = _load_config(args)
    if args.cold:
        _evict_page_cache()
    before = _status()
    faults, device_bytes = _faults(), _device_read_bytes()
    started = time.perf_counter()
    try:
        with _MemorySampler() as memory, _Transfers(args.pack_cache) as transfers:
            engine = build.build_engine(config)
    finally:
        phases.restore()
    seconds = time.perf_counter() - started
    result: dict[str, Any] = {
        "ready_seconds": seconds,
        "device_read_bytes": _device_read_bytes() - device_bytes,
        "phase_seconds": phases.seconds,
        "phase_calls": phases.calls,
        "transfers": transfers.report(),
        "page_faults": _fault_delta(faults),
        "host_before": before,
        "host_peaks": memory.peaks,
        "host_at_peak_rss": memory.at_peak,
        "host_ready": _status(),
        "requests": [],
    }
    print(
        f"ready in {seconds:.1f} s, weights from the {transfers.weights_from} "
        f"(pack: {transfers.pack}, io: {dict(transfers.backends)})",
        flush=True,
    )
    for label, spent in phases.seconds.items():
        print(f"  {label:<40} {spent:7.1f} s  ({phases.calls[label]} call(s))", flush=True)
    for field, peak in memory.peaks.items():
        print(f"  peak {field:<35} {peak / _GIB:7.2f} GiB", flush=True)
    try:
        pool = paged_experts(engine.runner.model)
        result["native_replays"] = pool is not None and pool.native_replays
        result["host_slab_layers"] = sum(
            getattr(module, "host_slab", None) is not None
            for module in engine.runner.model.modules()
        )
        for run in filter(None, args.runs.split(",")):
            prompt_tokens, _, output_tokens = run.partition("+")
            prompt = _prompt_ids(engine.tokenizer.tokenizer, int(prompt_tokens), args.seed)
            for repeat in range(args.repeats):
                sent = time.perf_counter()
                served = _serve(engine, f"{run}#{repeat}", prompt, int(output_tokens))
                if not result["requests"]:
                    result["start_to_first_token_seconds"] = sent - started + served["ttft_seconds"]
                result["requests"].append(served)
                print(
                    f"{served['name']:>14}: ttft {served['ttft_seconds']:.2f} s, "
                    f"decode {served['decode_tokens_per_second'] or 0:.2f} tok/s",
                    flush=True,
                )
        result["host_after"] = _status()
    finally:
        engine.shutdown()
    return result


def _parse(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("what", choices=("disk", "stream", "weights", "load"))
    parser.add_argument("model", help="directory of the snapshot; nothing is downloaded")
    parser.add_argument(
        "--cold", action="store_true", help="empty the page cache first; stream always does"
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--gib", type=float, default=2.0, help="disk: bytes one run reads")
    parser.add_argument("--readers", type=int, nargs="+", default=[1, 4, 8], help="disk: threads")
    parser.add_argument("--shards", type=int, default=2, help="stream: how many shards to copy")
    parser.add_argument("--workers", type=int, default=None, help="stream: the loader's workers")
    parser.add_argument("--paged-expert-slots", type=int, default=0)
    parser.add_argument("--expert-pin-mode", default="auto", choices=("auto", "staging", "all"))
    parser.add_argument("--pack-cache", default="off", choices=("off", "auto", "require"))
    parser.add_argument("--pack-verify", default="auto", choices=("auto", "header", "full"))
    parser.add_argument("--direct-io", default="auto", choices=("auto", "on", "off"))
    parser.add_argument(
        "--weight-residency", default="auto", choices=("auto", "resident", "prefetch", "mmap")
    )
    parser.add_argument("--backends", default="flashinfer,torch")
    parser.add_argument("--chunk", type=int, default=2048)
    parser.add_argument("--memory-ratio", type=float, default=0.95)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--runs", default="2044+64", help="load: prompt+output tokens, by commas")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", help="also write the JSON here")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse(argv)
    measures: dict[str, Callable[[argparse.Namespace], dict[str, Any]]] = {
        "disk": _disk,
        "stream": _stream,
        "weights": _weights,
        "load": _load,
    }
    report: dict[str, Any] = {
        "machine": machine(),
        "revision": Path(args.model).resolve().name,
        # A result may be shared: the revision names the checkpoint, its path names a user.
        "arguments": {
            name: str(value)
            for name, value in vars(args).items()
            if name not in ("model", "output")
        },
    }
    report |= measures[args.what](args)
    with contextlib.suppress(BrokenPipeError):
        write(report, args.output)


if __name__ == "__main__":
    main()
