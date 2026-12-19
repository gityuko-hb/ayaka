"""Start one server, run commands against it, stop it, and record where it ran (#226).

    uv run --no-sync python benchmarks/gsm8k/serve.py --engine ayaka --name noise-c8-r0 \
        --results DIR --client "--prompts P --api ayaka --concurrency 8" -- \
        ayaka serve MODEL --port 8123 ...

Writes ``NAME.meta.json``, ``NAME.server.log``, ``NAME.device.csv`` (GPU memory, temperature,
clock, power and available host RAM, every second) and, through ``client.py``, ``NAME.jsonl``.
The commit in the metadata must be clean: a run of modified code has no revision to report.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

_GPU_FIELDS = "memory.used,temperature.gpu,clocks.sm,power.draw,utilization.gpu"


def _available_ram_mib() -> int:
    for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) // 1024
    raise RuntimeError("no MemAvailable in /proc/meminfo")


def _gpu() -> str:
    command = ["nvidia-smi", f"--query-gpu={_GPU_FIELDS}", "--format=csv,noheader,nounits"]
    return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()  # noqa: S603


def _sample(path: Path, stop: threading.Event) -> None:
    with path.open("w", encoding="utf-8") as file:
        print(f"unix,{_GPU_FIELDS},available_ram_mib", file=file)
        while not stop.is_set():
            gpu = _gpu().replace(" ", "")
            print(f"{time.time():.1f},{gpu},{_available_ram_mib()}", file=file, flush=True)
            stop.wait(1.0)


def _wait_ready(url: str, server: subprocess.Popen[bytes], timeout: float) -> float:
    started = time.monotonic()
    while time.monotonic() - started < timeout:
        if server.poll() is not None:
            raise RuntimeError(f"the server exited with {server.returncode} before it was ready")
        try:
            with urllib.request.urlopen(url, timeout=5) as response:  # noqa: S310
                if response.status == 200:
                    return time.monotonic() - started
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(1)
    raise TimeoutError(f"{url} did not answer within {timeout} s")


def _kernels_sha256() -> str | None:
    root = HERE.parents[1] / "python/ayaka/ops/backends/cuda/_lib/libayaka_cuda_kernels.so"
    return hashlib.sha256(root.read_bytes()).hexdigest() if root.is_file() else None


def _package_tree() -> str:
    """The git tree of ``python/``: equal trees are the same engine, whatever the commit."""
    command = ["git", "-C", str(HERE), "rev-parse", "HEAD:python"]
    return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()  # noqa: S603


def metadata(args: argparse.Namespace) -> dict[str, Any]:
    """The machine, the commit, the command and the idle GPU state before the server starts."""
    from _machine import machine

    where = machine()
    if str(where["commit"]).endswith("-dirty") and not args.allow_dirty:
        raise SystemExit("the checkout has changes; commit them so the run has a revision")
    return {
        "name": args.name,
        "engine": args.engine,
        "engine_versions": args.engine_versions,
        "command": shlex.join(args.server),
        "machine": where,
        "python_tree": _package_tree(),
        "cuda_kernels_sha256": _kernels_sha256(),
        "idle_gpu": _gpu(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    parser.add_argument("--engine", required=True)
    parser.add_argument("--engine-versions", type=json.loads, default={})
    parser.add_argument("--name", required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--ready", default="http://127.0.0.1:8123/health")
    parser.add_argument("--port", type=int, default=8123)
    parser.add_argument("--startup-timeout", type=float, default=1800)
    parser.add_argument("--client", required=True, help="client.py run arguments")
    parser.add_argument("--allow-dirty", action="store_true", help="smoke runs only")
    parser.add_argument("server", nargs="+")
    args = parser.parse_args()
    args.results.mkdir(parents=True, exist_ok=True)
    base = args.results / args.name
    meta = metadata(args)
    stop = threading.Event()
    sampler = threading.Thread(target=_sample, args=(Path(f"{base}.device.csv"), stop), daemon=True)
    with Path(f"{base}.server.log").open("wb") as log:
        server = subprocess.Popen(  # noqa: S603
            args.server, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        sampler.start()
        try:
            meta["startup_seconds"] = _wait_ready(args.ready, server, args.startup_timeout)
            meta_path = Path(f"{base}.meta.json")
            meta_path.write_text(json.dumps(meta, indent=1), encoding="utf-8")
            command = [sys.executable, str(HERE / "client.py"), "run", *shlex.split(args.client)]
            command += ["--port", str(args.port), "--meta", str(meta_path)]
            command += ["--out", f"{base}.jsonl"]
            subprocess.run(command, check=True)  # noqa: S603
        finally:
            # The server has its own session: this reaches its workers and nothing else.
            if server.poll() is None:
                os.killpg(server.pid, signal.SIGTERM)
                try:
                    server.wait(60)
                except subprocess.TimeoutExpired:
                    os.killpg(server.pid, signal.SIGKILL)
                    server.wait()
            stop.set()
            sampler.join()


if __name__ == "__main__":
    main()
