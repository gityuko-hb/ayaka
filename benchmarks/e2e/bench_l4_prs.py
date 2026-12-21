"""Run the Ayaka L4 comparison from a single file. See docs/L4_VALIDATION.md."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO = "https://github.com/gityuko-hb/ayaka.git"
REFS = {"main": "refs/heads/main", **{chr(65 + i): f"refs/pull/{244 + i}/head" for i in range(8)}}
CODECS = ("auto", "fp8", "sealkv_k4v4", "sealkv_k4v2", "sealkv_k2v2")
MODELS = {
    "dense": ("unsloth/Llama-3.2-1B-Instruct", "5a8abab4a5d6f164389b1079fb721cfab8d7126c"),
    "moe": (
        "DavidAU/Qwen3-MOE-4x0.6B-2.4B-Writing-Thunder",
        "eefad94adc46e7d2b001761f08d737f3a45861f9",
    ),
}
SCRIPT = Path(__file__).resolve()
Row = dict[str, Any]


def save(path: Path, data: Any) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def check(ok: bool, reason: str) -> None:
    if not ok:
        raise RuntimeError(reason)


def gpu_info(allow_other: bool) -> Row:
    import torch

    check(torch.cuda.is_available() and torch.cuda.device_count() == 1, "Select one CUDA GPU")
    name = torch.cuda.get_device_name(0)
    check(allow_other or "L4" in name.split(), f"Expected an NVIDIA L4, found {name}")
    return {
        "gpu": name,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "capability": torch.cuda.get_device_capability(0),
        "python": platform.python_version(),
    }


def models(paths: Row) -> Row:
    """Pin downloads and fingerprint local overrides once outside timed regions."""
    from huggingface_hub import snapshot_download

    result = {}
    for kind, (repo, revision) in MODELS.items():
        path = paths[kind] or snapshot_download(
            repo, revision=revision, allow_patterns=["*.safetensors", "*.json"]
        )
        src = Path(path).resolve()
        weights = sorted(src.glob("*.safetensors"))
        check(bool(weights), f"No safetensors for {kind}")
        digest = hashlib.sha256()
        for file in [src / "config.json", src / "tokenizer.json", *weights]:
            check(file.stat().st_size > 0, f"Empty checkpoint file: {file.name}")
            digest.update(file.name.encode())
            with file.open("rb") as f:
                digest.update(hashlib.file_digest(f, "sha256").digest())
        result[kind] = {
            "path": str(src),
            "sha256": digest.hexdigest(),
            "source": "local" if paths[kind] else f"{repo}@{revision}",
        }
    return result


def dispatch() -> Row:
    """Reproduce the partial-hit vs warm-hit fixture in PR 244 on both revisions."""
    import torch

    from ayaka.memory.expert_pool import PagedExpertPool
    from ayaka.ops.backend import load_backend
    from ayaka.utils.dtypes import DType

    ops = load_backend(("torch",), device="cuda", dtype=DType.FP16, cuda_graph=False)
    pool = PagedExpertPool(
        4, 1, 4, 1024, 3072, dtype=torch.float16, device="cuda", host_compute_max_rows=0
    )
    gu = torch.randn((4, 6144, 1024), dtype=torch.float16).mul_(0.03).pin_memory()
    down = torch.randn((4, 1024, 3072), dtype=torch.float16).mul_(0.03).pin_memory()
    x = torch.randn(1, 1024, dtype=torch.float16, device="cuda")
    ids = torch.tensor([[0, 1]], dtype=torch.int32, device="cuda")
    weights = torch.tensor([[0.625, 0.375]], device="cuda")

    def call() -> Any:
        return pool.dispatch_exact(0, x, gu, down, weights, ids, ops.moe.expert_rows)

    rows = []
    with torch.inference_mode():
        for i in range(240):
            pool.clear()
            pool.prefetch_layer(0, [0], gu, down)
            torch.cuda.synchronize()
            start = time.perf_counter()
            mixed = call()
            torch.cuda.synchronize()
            middle = time.perf_counter()
            warm = call()
            torch.cuda.synchronize()
            end = time.perf_counter()
            if i >= 40:
                rows.append(
                    {
                        "mixed_ms": (middle - start) * 1000,
                        "warm_ms": (end - middle) * 1000,
                        "mismatch": not torch.equal(mixed, warm),
                    }
                )
    return {"pairs": rows}


def request(core: Any, prompt: tuple[int, ...], count: int, index: int, cache: bool) -> Row:
    import torch

    from ayaka.core.params import SamplingParams
    from ayaka.core.request import GenerateRequest
    from ayaka.core.types import RequestId

    req = GenerateRequest(
        request_id=RequestId(str(index)),
        prompt=prompt,
        prefix_cache=cache,
        sampling=SamplingParams(temperature=0.0, max_tokens=count, ignore_eos=True),
    )
    ids: list[int] = []
    cached, first = -1, 0.0
    graph = core.runner.graph
    before = graph.replays if graph else 0
    torch.cuda.synchronize()
    start = time.perf_counter()
    core.add_request(req, stream=True)
    while core.has_unfinished:
        for out in core.step():
            if out.error:
                raise RuntimeError(str(out.error))
            tokens = out.outputs[0].token_ids
            if tokens and not ids:
                check(len(tokens) == 1, "Unexpected batched first token")
                torch.cuda.synchronize()
                first = time.perf_counter()
            ids.extend(tokens)
            if out.finished and out.usage is not None:
                cached = out.usage.cached_tokens
    torch.cuda.synchronize()
    end = time.perf_counter()
    check(len(ids) == count and cached >= 0, "Incomplete generation or missing usage")
    core.kv.check_integrity()
    return {
        "ttft_ms": 1000 * (first - start),
        "decode_tps": (count - 1) / (end - first),
        "e2e_ms": 1000 * (end - start),
        "ids": ids,
        "cached": cached,
        "replays": graph.replays - before if graph else 0,
    }


def inference(job: Row) -> Row:
    import torch

    from ayaka.configs.cache import CacheConfig
    from ayaka.configs.device import DeviceConfig
    from ayaka.configs.engine import EngineConfig
    from ayaka.configs.host_memory import HostMemoryConfig
    from ayaka.configs.model_source import ModelSourceConfig
    from ayaka.configs.scheduler import SchedulerConfig
    from ayaka.engine.build import build_engine
    from ayaka.layers.ffn.moe import MoEBlock
    from ayaka.utils.dtypes import DType
    from tokenizers import Tokenizer

    src = Path(job["path"])
    tokenizer = Tokenizer.from_file(str(src / "tokenizer.json"))
    length, count = job["length"], job["tokens"]
    filler = tokenizer.encode(
        "Read the following facts carefully. Paris is the capital of France. "
        "Addition combines two numbers. ",
        add_special_tokens=False,
    ).ids
    prompts = []
    for question in ("\nThe capital of France is", "\ndef add(a, b):\n    return"):
        tail = tokenizer.encode(question, add_special_tokens=False).ids
        check(len(tail) < length and bool(filler), "Invalid prompt tokenizer")
        prompts.append(
            tuple((filler * math.ceil(length / len(filler)))[: length - len(tail)] + tail)
        )
    moe = job["model"] == "moe"
    disk = job.get("disk")
    host = HostMemoryConfig(
        paged_expert_slots=job["slots"] if moe else 0,
        expert_host_compute_max_rows=0,
        **({"disk_kv_dir": disk, "disk_kv_max_mb": 128, "disk_kv_fsync": True} if disk else {}),
    )
    cfg = EngineConfig(
        source=ModelSourceConfig(str(src), offline=True),
        device=DeviceConfig(
            device="cuda",
            dtype=DType.FP16,
            backends=("torch",),
            cuda_graph=not moe,
            graph_buckets=(1,),
        ),
        scheduler=SchedulerConfig(max_running=1, max_tokens_per_step=128),
        max_model_len=length + count + 16,
        cache=CacheConfig(
            block_size=16,
            num_blocks=math.ceil((length + count) / 16) + 8,
            memory_ratio=0.84 if disk else 0.90,
            prefix_cache=bool(disk),
            kv_dtype=job["codec"],
        ),
        host_memory=host,
    )
    core = build_engine(cfg)
    try:
        layers = [m for m in core.runner.model.modules() if isinstance(m, MoEBlock)]
        check(bool(layers) == moe, "Checkpoint does not match the selected model kind")
        pool = layers[0]._pool if moe else None
        if moe:
            check(
                pool is not None and all(m._pool is pool for m in layers),
                "Expected a shared paged expert pool",
            )

        def measure(i: int, cache: bool) -> Row:
            prev = pool.stats() if pool is not None else None
            row = request(core, prompts[i % 2], count, i, cache)
            if pool is not None and prev is not None:
                stats = pool.stats()
                row.update(hits=stats.hits - prev.hits, misses=stats.misses - prev.misses)
            return row

        result: Row = {"prompts": prompts}
        if disk:
            # First request on a new engine, with no in-process prefix warm-up.
            row = measure(0, True)
            prefix = core.kv.disk_prefix
            check(prefix is not None, "Disk prefix store missing")
            prefix.flush()
            result.update(
                rows=[row], store=asdict(prefix.store.stats()), disk_stats=asdict(prefix.stats())
            )
        else:
            for i in (-2, -1):
                measure(i, False)
            torch.cuda.reset_peak_memory_stats()
            result["rows"] = [measure(i, False) for i in range(job["repeats"])]
            check(all(r["cached"] == 0 for r in result["rows"]), "Unexpected prefix reuse")
        result["peak_mib"] = torch.cuda.max_memory_allocated() / 2**20
        return result
    finally:
        core.shutdown()


def worker(job: Row) -> None:
    import torch

    import ayaka

    check(
        Path(ayaka.__file__).resolve().is_relative_to(Path.cwd() / "python"),
        "Imported Ayaka from another revision",
    )
    info = gpu_info(job["allow_other_gpu"])
    torch.set_num_threads(3)
    torch.manual_seed(7)
    if job["mode"] == "prepare":
        data = {"models": models(job["paths"])}
    elif job["mode"] == "dispatch":
        data = dispatch()
    else:
        data = inference(job)
    save(Path(job["out"]), dict(env=info, **data))


def plan() -> list[Row]:
    tasks = []
    for ref in REFS:
        if ref in ("main", "A"):
            tasks.append({"ref": ref, "mode": "dispatch"})
        if ref != "main":
            tasks.append({"ref": ref, "mode": "tests"})
    # Rotate the order to avoid always measuring H on the warmest device.
    for model in MODELS:
        for index, codec in enumerate(CODECS):
            order = list(REFS)
            if (index + int(model == "moe")) % 2:
                order.reverse()
            for ref in order:
                tasks.append({"ref": ref, "mode": "infer", "model": model, "codec": codec})
    for ref in "EFGH":
        for codec in CODECS if ref in "GH" else ("auto",):
            for mode in ("cold", "restart"):
                tasks.append({"ref": ref, "mode": mode, "model": "dense", "codec": codec})
    return tasks


def key(row: Row) -> str:
    return "-".join(row[k] for k in ("ref", "mode", "model", "codec") if k in row)


def test_commands(ref: str) -> list[list[str]]:
    runner = "tests/execution/test_runner.py"
    seal = "tests/kvcache/test_sealkv.py"
    disk = "tests/e2e/test_disk_prefix.py"
    wiring = "tests/engine/test_wave5_config_and_offload_wiring.py"
    paths = {
        "A": ["tests/layers/test_wave4_moe_and_split_mlp.py", "tests/layers/test_expert_pool.py"],
        "B": [runner],
        "C": [runner, seal],
        "D": ["tests/kvcache/test_disk_store.py", "tests/kvcache/test_disk_durability.py"],
        "E": [disk, wiring],
        "F": [disk, seal, wiring],
        "G": [disk, seal],
        "H": [
            runner,
            "tests/kvcache",
            disk,
            wiring,
            "tests/test_docs.py",
            "tests/test_l4_benchmark.py",
            "tests/test_public_api.py",
        ],
    }
    tests = [["-m", "not gpu and not integration", *paths[ref]]]
    if ref in "AGH":
        tests.append(["-m", "gpu", *(paths[ref] if ref == "A" else [disk])])
    return tests


def compare(data: Row, baseline: Row | None) -> Row:
    if not baseline or data["prompts"] != baseline["prompts"]:
        return {}
    rows, base = data["rows"], baseline["rows"]
    diffs = [
        a != b
        for r, s in zip(rows, base, strict=True)
        for a, b in zip(r["ids"], s["ids"], strict=True)
    ]

    def delta(field: str) -> float:
        return round(
            100
            * (
                statistics.median(r[field] for r in rows)
                / statistics.median(r[field] for r in base)
                - 1
            ),
            2,
        )

    return {
        "ttft_pct": delta("ttft_ms"),
        "decode_pct": delta("decode_tps"),
        "id_diff": sum(diffs),
        "id_total": len(diffs),
    }


def summarize(task: Row, results: Row) -> Row:
    data = results.get(key(task), {})
    status = data.get("status", "PENDING")
    row = {**task, "status": status}
    if status != "OK":
        return row
    mode = task["mode"]
    if mode == "tests":
        return {**row, **data["counts"]}
    if mode == "dispatch":
        pairs = data["pairs"]
        wrong = sum(r["mismatch"] for r in pairs)
        if task["ref"] == "A" and wrong:
            row["status"] = "MISMATCH"
        return {
            **row,
            "mismatch": wrong,
            "pairs": len(pairs),
            **{
                f: round(statistics.median(r[f] for r in pairs), 4) for f in ("mixed_ms", "warm_ms")
            },
        }
    samples = data["rows"]
    row.update(peak_mib=round(data["peak_mib"], 1), n=len(samples))
    for field in ("ttft_ms", "decode_tps", "e2e_ms"):
        values = sorted(s[field] for s in samples)
        row[field] = round(statistics.median(values), 2)
        if len(values) > 1:
            q1, _, q3 = statistics.quantiles(values, n=4, method="inclusive")
            row[field + "_iqr"] = round(q3 - q1, 2)
            row[field + "_p95"] = round(values[math.ceil(0.95 * len(values)) - 1], 2)
    for field in ("hits", "misses", "replays", "cached"):
        if field in samples[0]:
            row[field] = sum(s[field] for s in samples)
    if mode == "infer":
        for label, target in (("main", dict(task, ref="main")), ("auto", dict(task, codec="auto"))):
            baseline = results.get(key(target))
            if baseline and baseline["status"] == "OK":
                row.update({label + "_" + k: v for k, v in compare(data, baseline).items()})
        if row.get("main_id_diff"):
            row["status"] = "DIFF"
        elif "main_id_diff" not in row:
            row["status"] = "NO_BASE"
    else:
        row.update(read_hits=data["store"]["hits"], writes=data["store"]["writes"])
        if mode == "restart":
            cold = results.get(key(dict(task, mode="cold")))
            if not cold or cold["status"] != "OK":
                row["status"] = "NO_BASE"
            elif samples[0]["ids"] != cold["rows"][0]["ids"]:
                row["status"] = "MISMATCH"
            elif not row["read_hits"] or row["cached"] != 512:
                row["status"] = "NO_REUSE"
    return row


def report(root: Path, manifest: Row, results: Row) -> int:
    rows = [summarize(task, results) for task in plan()]
    failure = [key(r) for r in rows if r["status"] != "OK"]
    save(root / "summary.json", {"manifest": manifest, "attention": failure, "rows": rows})
    with (root / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# Ayaka GPU comparison",
        "",
        f"Run started {manifest['started']}",
        "",
        f"Completed {len(results)}/{len(rows)} jobs. {len(failure)} need attention or are pending.",
        "",
        f"Environment: {manifest['env']}",
        f"Workload: {manifest['settings']}",
        "",
        "FP16, Torch backend, batch 1. Dense requests enable graphs. Paged MoE runs eagerly.",
        "Two warm-ups per inference cell. SSD cases use the first request of each process.",
        "TTFT and decode show median [IQR width]. Deltas are relative to main with the same codec.",
        "Lower TTFT and higher decode rates are better. ID columns count differing generated IDs.",
        "Auto uses uncompressed KV on that revision. Greedy agreement is not a quality score.",
        "Check raw samples and repeat small differences. No speed ranking is inferred.",
        "",
    ]
    for kind, meta in manifest["models"].items():
        lines.extend([f"- {kind} {meta['source']} (fingerprint {meta['sha256']})"])
    lines.extend(["", "## Revisions", ""])
    for name, sha in manifest["shas"].items():
        lines.append(f"- {name} {REFS[name]} {sha}")

    def table(title: str, modes: tuple[str, ...], columns: str) -> None:
        fields = columns.split()
        lines.extend(["", "## " + title, "", " | ".join(fields), " | ".join(["---"] * len(fields))])
        for r in rows:
            if r["mode"] in modes:
                values = []
                for field in fields:
                    value = str(r.get(field, "—"))
                    if field + "_iqr" in r:
                        value += f" [{r[field + '_iqr']}]"
                    values.append(value)
                lines.append(" | ".join(values))

    table("PR checks", ("tests",), "ref status tests skipped")
    table("Single-token MoE", ("dispatch",), "ref status pairs mismatch mixed_ms warm_ms")
    table(
        "Inference",
        ("infer",),
        "ref model codec status n ttft_ms main_ttft_pct decode_tps "
        "main_decode_pct peak_mib main_id_diff auto_id_diff main_id_total hits misses replays",
    )
    table(
        "Dense SSD restart",
        ("cold", "restart"),
        "ref codec mode status ttft_ms cached read_hits writes replays",
    )
    lines.extend(
        [
            "",
            "## Attention",
            "",
            *(f"- {key(r)} — {r['status']}" for r in rows if r["status"] != "OK"),
            "",
            "See logs/ for commands and raw/ for per-request data.",
        ]
    )
    (root / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return int(bool(failure))


def run_cmd(cmd: list[str], cwd: Path, log: Path, timeout: int = 1800) -> None:
    env = os.environ.copy()
    env.pop("VIRTUAL_ENV", None)
    root = log.parent.parent
    env.update(
        UV_PROJECT_ENVIRONMENT=str(root / "env"),
        PYTHONPATH=str(cwd / "python"),
        PYTHONDONTWRITEBYTECODE="1",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        AYAKA_REQUIRE_GPU="1",
        TMPDIR=str(root / "tmp"),
        TEMP=str(root / "tmp"),
        TMP=str(root / "tmp"),
    )
    with log.open("a", encoding="utf-8") as f:
        print(json.dumps(cmd), file=f, flush=True)
        # Only fixed executables and argument lists are used. No shell interpolation.
        subprocess.run(  # noqa: S603
            cmd,
            cwd=cwd,
            env=env,
            check=True,
            timeout=timeout,
            stdout=f,
            stderr=subprocess.STDOUT,
        )


def checkout(root: Path) -> Row:
    """Fetch all heads together, without modifying the caller's repository."""
    repo = root / "repo"
    log = root / "logs" / "setup.log"
    repo.mkdir()
    run_cmd(["git", "init", "--quiet"], repo, log)
    run_cmd(
        [
            "git",
            "fetch",
            "--depth=1",
            "--no-tags",
            REPO,
            *(f"{ref}:refs/bench/{name}" for name, ref in REFS.items()),
        ],
        repo,
        log,
    )
    shas = {}
    for name in REFS:
        tree = root / "trees" / name
        run_cmd(["git", "worktree", "add", "--detach", str(tree), "refs/bench/" + name], repo, log)
        shas[name] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],  # noqa: S607
            cwd=tree,
            text=True,
        ).strip()
    return shas


def run_tests(task: Row, cwd: Path, log: Path, timeout: int) -> Row:
    from xml.etree import ElementTree

    tests = skipped = 0
    for index, cmd in enumerate(test_commands(task["ref"])):
        xml = log.with_suffix(f".{index}.xml")
        run_cmd(
            [
                "uv",
                "run",
                "--no-sync",
                "python",
                "-m",
                "pytest",
                "-q",
                "-ra",
                "--tb=short",
                "--junitxml",
                str(xml),
                *cmd,
            ],
            cwd,
            log,
            timeout,
        )
        suites = ElementTree.parse(xml).findall("testsuite")  # noqa: S314
        n = sum(int(s.attrib["tests"]) for s in suites)
        skip = sum(int(s.attrib["skipped"]) for s in suites)
        check(n > skip and (cmd[1] != "gpu" or skip == 0), "Missing or skipped GPU checks")
        tests += n
        skipped += skip
    return {"counts": {"tests": tests, "skipped": skipped}}


def invoke(job: Row, cwd: Path, log: Path, timeout: int) -> Row:
    run_cmd(
        ["uv", "run", "--no-sync", "python", str(SCRIPT), "--worker", json.dumps(job)],
        cwd,
        log,
        timeout,
    )
    return json.loads(Path(job["out"]).read_text(encoding="utf-8"))


def setup(root: Path, args: argparse.Namespace) -> Row:
    log = root / "logs" / "setup.log"
    manifest: Row = {
        "started": datetime.now(UTC).isoformat(),
        "script_sha256": hashlib.sha256(SCRIPT.read_bytes()).hexdigest(),
        "settings": {
            k: vars(args)[k] for k in ("length", "tokens", "repeats", "slots", "allow_other_gpu")
        },
    }
    run_cmd(["nvidia-smi"], root, root / "logs" / "nvidia-smi.log")
    manifest["shas"] = checkout(root)
    main = root / "trees" / "main"
    # One locked environment is safe only while the projects and locks match.
    for name in REFS:
        for path in ("uv.lock", "pyproject.toml"):
            check(
                (main / path).read_bytes() == (root / "trees" / name / path).read_bytes(),
                f"{path} differs at {name}. Review dependencies before comparing.",
            )
    run_cmd(
        [
            "uv",
            "sync",
            "--locked",
            "--python",
            "3.13",
            "--no-install-project",
            "--extra",
            "cu130",
            "--extra",
            "hf",
            "--extra",
            "serve",
            "--extra",
            "structured",
        ],
        main,
        log,
        3600,
    )
    paths = {k: str(Path(vars(args)[k]).resolve()) if vars(args)[k] else None for k in MODELS}
    meta = invoke(
        {
            "mode": "prepare",
            "paths": paths,
            "allow_other_gpu": args.allow_other_gpu,
            "out": str(root / "models.json"),
        },
        main,
        log,
        3600,
    )
    manifest.update(meta)
    save(root / "manifest.json", manifest)
    return manifest


def run(args: argparse.Namespace) -> int:
    if args.plan:
        for task in plan():
            print(key(task))
        return 0
    root = args.out.resolve()
    results: Row = {}
    tasks = plan()
    if args.resume:
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        check(
            manifest["script_sha256"] == hashlib.sha256(SCRIPT.read_bytes()).hexdigest(),
            "Runner has changed. Start a new run.",
        )
        for name, sha in manifest["shas"].items():
            tree = root / "trees" / name
            head = subprocess.check_output(
                ["git", "rev-parse", "HEAD"],  # noqa: S607
                cwd=tree,
                text=True,
            ).strip()
            dirty = subprocess.check_output(
                ["git", "status", "--porcelain"],  # noqa: S607
                cwd=tree,
                text=True,
            )
            check(head == sha and not dirty, f"Changed checkout {name}")
        meta = invoke(
            {
                "mode": "prepare",
                "paths": {k: m["path"] for k, m in manifest["models"].items()},
                "allow_other_gpu": manifest["settings"]["allow_other_gpu"],
                "out": str(root / "resume.json"),
            },
            root / "trees" / "main",
            root / "logs" / "resume.log",
            3600,
        )
        check(
            meta["env"] == manifest["env"]
            and all(
                m["sha256"] == manifest["models"][k]["sha256"] for k, m in meta["models"].items()
            ),
            "GPU, runtime or model changed",
        )
        for task in tasks:
            raw = root / "raw" / (key(task) + ".json")
            if raw.is_file():
                data = json.loads(raw.read_text(encoding="utf-8"))
                if data.get("status") == "OK":
                    results[key(task)] = data
    else:
        root.mkdir(mode=0o700, parents=True, exist_ok=False)
        for name in ("logs", "trees", "raw", "tmp", "ssd"):
            (root / name).mkdir()
        print(f"Preparing revisions and checkpoints. See {root / 'logs' / 'setup.log'}", flush=True)
        manifest = setup(root, args)
    report(root, manifest, results)
    for i, task in enumerate(tasks, 1):
        name = key(task)
        if name in results:
            continue
        print(f"[{i}/{len(tasks)}] {name}", flush=True)
        ref = task["ref"]
        cwd = root / "trees" / ref
        log = root / "logs" / (name + ".log")
        raw = root / "raw" / (name + ".json")
        job = {**task, **manifest["settings"], "out": str(raw)}
        if "model" in task:
            job["path"] = manifest["models"][task["model"]]["path"]
        if task["mode"] in ("cold", "restart"):
            # Never reuse data from an interrupted first request.
            cold_key = key(dict(task, mode="cold"))
            if task["mode"] == "cold":
                job["disk"] = str(root / "ssd" / (cold_key + "-" + str(time.time_ns())))
            elif cold_key in results and results[cold_key].get("status") == "OK":
                job["disk"] = results[cold_key]["disk"]
            else:
                results[name] = {"status": "NO_BASE"}
                save(raw, results[name])
                report(root, manifest, results)
                continue
            # Reserve the last token for logits so all 32 prefix blocks are reusable.
            job["length"] = 513
        try:
            if task["mode"] == "tests":
                data = run_tests(task, cwd, log, args.timeout)
            else:
                data = invoke(job, cwd, log, args.timeout)
                check(data["env"] == manifest["env"], "Changed GPU or runtime")
                if "disk" in job:
                    data["disk"] = job["disk"]
            data["status"] = "OK"
        except (OSError, RuntimeError, subprocess.SubprocessError, ValueError) as error:
            print(f"Failed {name}. See {log}", flush=True)
            data = {"status": "ERROR", "error": str(error)}
        results[name] = data
        save(raw, data)
        report(root, manifest, results)
    print(f"Report: {root / 'report.md'}", flush=True)
    return report(root, manifest, results)


def cli() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--resume", action="store_true", help="Resume an existing --out with its original settings"
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("l4-" + datetime.now(UTC).strftime("%Y%m%d-%H%M%S")),
        help="New directory on a trusted local SSD",
    )
    parser.add_argument(
        "--plan", action="store_true", help="Print jobs without network or GPU access"
    )
    parser.add_argument("--dense", help="Local dense checkpoint instead of pinned Llama 3.2 1B")
    parser.add_argument("--moe", help="Local MoE checkpoint instead of pinned Writing Thunder")
    parser.add_argument(
        "--length", type=int, default=513, help="Prompt tokens, excluding SSD probes"
    )
    parser.add_argument("--tokens", type=int, default=16, help="Generated tokens per request")
    parser.add_argument(
        "--repeats", type=int, default=6, help="Timed requests per cell, alternating prompts"
    )
    parser.add_argument("--slots", type=int, default=48, help="MoE expert slots")
    parser.add_argument(
        "--timeout", type=int, default=1800, help="Seconds per worker or test command"
    )
    parser.add_argument("--allow-other-gpu", action="store_true", help="Explicit non-L4 smoke run")
    args = parser.parse_args()
    if (
        min(args.tokens, args.repeats) < 2
        or args.length < 512
        or args.slots < 1
        or args.timeout < 1
    ):
        parser.error("Use length >= 512, tokens and repeats >= 2, positive slots and timeout")
    if not args.plan and not args.resume and args.out.exists():
        parser.error("Output already exists. Choose a fresh directory.")
    if hasattr(os, "umask"):
        os.umask(0o077)
    return run(args)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        worker(json.loads(sys.argv[2]))
    else:
        sys.exit(cli())
