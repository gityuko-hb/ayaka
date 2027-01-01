"""SphereIndex selection: one library against another, and how many of the best blocks each finds.

One launch group scores every sealed block of a context against one query per request and returns
the best ones. The libraries take turns, a burst of launches each, as in
``benchmarks/ops/cuda_kernels.py``. ``found`` is the share of the truly best blocks in the result,
once with the best blocks scattered over the context and once with all of them next to each other.

    uv run python benchmarks/kvcache/sphere_select.py \\
        --library before=<old .so> --library after=<new .so>

The index entries are random, so ``found`` says what the selection drops and not how well the index
ranks the blocks of a real prompt.
"""

from __future__ import annotations

import argparse
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ops"))

import torch
from _machine import machine, write
from cuda_kernels import _Blocker, _burst, _Library

from ayaka.ops.backends.cuda import kernels


class _Case:
    """One context of random index entries, of which ``top_k`` score far above the others."""

    def __init__(self, batch: int, blocks: int, top_k: int, heads: int, *, together: bool) -> None:
        dim = 128
        self.query = torch.ones((batch, heads, dim), device="cuda")
        # Every code is 1 or 2, and the scales differ little, so that the winners are known.
        self.codes = torch.randint(0, 2, (blocks + 1, heads, dim), device="cuda", dtype=torch.uint8)
        self.codes = (self.codes[..., ::2] + 9) | ((self.codes[..., 1::2] + 9) << 4)
        self.meta = torch.zeros((blocks + 1, heads, 4), dtype=torch.float16, device="cuda")
        self.meta[:, :, 0] = 0.01
        start = blocks // 3
        self.best = (
            torch.arange(start, start + top_k, device="cuda")
            if together
            else torch.randperm(blocks, device="cuda")[:top_k].sort().values
        )
        self.meta[self.best + 1, :, 0] = 1.0
        self.table = -(torch.arange(blocks, device="cuda", dtype=torch.int32) + 1).repeat(batch, 1)
        self.lengths = torch.full((batch,), blocks, dtype=torch.int32, device="cuda")
        self.resident = (torch.rand((batch, blocks), device="cuda") < 0.1).to(torch.uint8)
        self.alpha = torch.tensor([0.1], device="cuda")
        need = kernels.sphere_tiled_scratch_elems(batch, blocks, top_k)
        self.scores = torch.empty(need, device="cuda")
        self.ids = torch.empty(need, dtype=torch.int32, device="cuda")
        self.picked = torch.empty((batch, top_k), dtype=torch.int32, device="cuda")
        self.counts = torch.empty((batch,), dtype=torch.int32, device="cuda")
        self.top_k = top_k

    def launch(self, _x: object, _out: object) -> None:
        kernels.sphere_select_tiled(
            self.query,
            self.codes,
            self.meta,
            self.table,
            self.lengths,
            self.scores,
            self.ids,
            self.picked,
            self.counts,
            top_k=self.top_k,
            sink_blocks=0,
            local_blocks=0,
            cofetch=False,
            beta=0.0,
            is_resident=self.resident,
            d_alpha=self.alpha,
        )

    def found(self) -> float:
        self.launch(None, None)
        return float(torch.isin(self.best, self.picked[0]).float().mean())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", action="append", required=True, metavar="LABEL=PATH")
    parser.add_argument("--tokens", default="32768,131072,262144,1048576,4194304")
    parser.add_argument("--top-k", default="64,256")
    parser.add_argument("--batches", default="1,4")
    parser.add_argument("--heads", type=int, default=1, help="index heads of a block")
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--burst", type=int, default=8)
    parser.add_argument("--out", help="write the numbers of every round to this JSON file")
    args = parser.parse_args()

    libraries = [_Library(*item.split("=", 1)) for item in args.library]
    blocker = _Blocker()
    empty = torch.empty(0)
    rows: list[dict[str, object]] = []
    titles = [f"{lib.label}, us | found" for lib in libraries]
    print("| Batch | Tokens | Top-k | " + " | ".join(titles) + " |")
    print("|---:|---:|---:|" + "---:|---:|" * len(libraries))
    for batch in map(int, args.batches.split(",")):
        for tokens in map(int, args.tokens.split(",")):
            for top_k in map(int, args.top_k.split(",")):
                case = _Case(batch, tokens // 16, top_k, args.heads, together=False)
                close = _Case(1, tokens // 16, top_k, args.heads, together=True)
                times: dict[str, list[float]] = {lib.label: [] for lib in libraries}
                found: dict[str, tuple[float, float]] = {}
                for lib in libraries:
                    lib.use()
                    found[lib.label] = (case.found(), close.found())
                for turn in range(args.rounds + 1):
                    for lib in random.sample(libraries, len(libraries)):
                        lib.use()
                        took = _burst([case.launch], empty, empty, args.burst, blocker)
                        if turn:  # the first round warms up
                            times[lib.label].append(took)
                cells: list[str] = []
                for lib in libraries:
                    low, middle, high = statistics.quantiles(times[lib.label], n=4)
                    scattered, together = found[lib.label]
                    cells.append(
                        f"{middle:.1f} [{low:.1f}-{high:.1f}] | {scattered:.0%} / {together:.0%}"
                    )
                print(f"| {batch} | {tokens} | {top_k} | " + " | ".join(cells) + " |")
                rows.append(
                    {"batch": batch, "tokens": tokens, "top_k": top_k, "us": times, "found": found}
                )
    if args.out:
        write({"machine": machine(), "rows": rows}, args.out)


if __name__ == "__main__":
    main()
