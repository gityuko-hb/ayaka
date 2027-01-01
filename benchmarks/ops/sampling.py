"""Benchmark full PICK draws in CUDA graphs across batch sizes (zero-sort vs Torch)."""

from __future__ import annotations

import argparse
import statistics

import torch

from ayaka.ops.backend import load_backend
from ayaka.sampling.batch import SamplingBatch
from ayaka.sampling.sampler import Sampler
from ayaka.utils.dtypes import DType


def measure(graph: torch.cuda.CUDAGraph, repeats: int) -> float:
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeats):
        graph.replay()
    end.record()
    end.synchronize()
    return 1000 * start.elapsed_time(end) / repeats


def compare(
    rows: int, vocab: int, k: int, p: float, runs: int, repeats: int, baseline: bool
) -> None:
    def full(value: float, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return torch.full((rows,), value, device="cuda", dtype=dtype)

    x = (torch.randn((rows, vocab), device="cuda") * 2).bfloat16()
    batch = SamplingBatch(
        torch.arange(rows, device="cuda") + 42,
        full(7, torch.int64),
        full(0, torch.int32),
        full(1),
        full(k, torch.int32),
        full(p),
        full(0),
        False,
    )
    graphs = []
    outputs = []
    targets = ("torch",) if baseline else ("torch", "cuda")
    for name in targets:
        names = ("torch",) if name == "torch" else ("cuda", "torch")
        ops = load_backend(names, device="cuda", dtype=DType.BF16, cuda_graph=True)
        if name == "cuda":
            from ayaka.ops.backends.cuda.sampling import CudaSamplingOps

            if not isinstance(ops.sampling, CudaSamplingOps):
                raise RuntimeError("rebuild the CUDA library with fused sampling")
        sampler = Sampler(ops.sampling)
        out = full(-1, torch.int64)
        sampler.sample(x, batch, out)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            sampler.sample(x, batch, out)
        for _ in range(20):
            graph.replay()
        graphs.append(graph)
        outputs.append(out)
    if not baseline and not torch.equal(*outputs):
        # Reference Torch sums probabilities in fp32 (drifting on flat distributions), while
        # the native kernel accumulates in fp64; report any boundary drift instead of aborting.
        mismatches = int((outputs[0] != outputs[1]).sum().item())
        print(
            f"# note: {mismatches}/{rows} fp32-vs-fp64 CDF boundary diffs "
            f"at B={rows}, V={vocab}, k={k}, p={p}",
            flush=True,
        )
    times: list[list[float]] = [[] for _ in targets]
    for run in range(runs):
        for i in (0,) if baseline else (run % 2, 1 - run % 2):
            times[i].append(round(measure(graphs[i], repeats), 3))
    for name, values in zip(targets, times, strict=True):
        print(rows, vocab, k, p, name, statistics.median(values), values, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vocab", type=int, default=131072)
    parser.add_argument("--rows", type=str, default="1,16,64,256,512")
    parser.add_argument("--runs", type=int, default=7)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--baseline", action="store_true", help="time Torch alone on an older tree")
    args = parser.parse_args()
    row_list = tuple(int(r) for r in args.rows.split(",") if r.strip())
    torch.manual_seed(486)
    print(torch.cuda.get_device_name(), torch.__version__, torch.version.cuda)
    print("rows vocab k p backend median_us runs_us")
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        for rows in row_list:
            for k, p in ((0, 1.0), (0, 0.9), (50, 0.9)):
                compare(rows, args.vocab, k, p, args.runs, args.repeats, args.baseline)


if __name__ == "__main__":
    main()
