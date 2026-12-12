"""Time conditional embedding lookup from resident, RAM and warm mapped tables.

Use --directory to place the temporary raw file on the storage device being tested.
Mapped timings include the OS page cache. They are not a cold NVMe throughput test.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import torch
from benchmarks._machine import machine, write
from benchmarks.memory._timing import positive, summary, timings_us

from ayaka.layers.embedding.host import HostLookupTable


@torch.inference_mode()
def run(args: argparse.Namespace, path: Path) -> dict[str, Any]:
    generator = torch.Generator().manual_seed(args.seed)
    weight = torch.randn(args.rows, args.width, generator=generator, dtype=torch.bfloat16)
    with path.open("xb") as stream:
        weight.view(torch.uint8).numpy().tofile(stream)
    ram = HostLookupTable(weight)
    mapped = HostLookupTable.from_file(path, rows=args.rows, width=args.width, dtype=weight.dtype)
    resident = weight.to(args.device)
    # Precompute IDs outside the timed region. Host lookups include D2H when IDs are on CUDA.
    batches = torch.randint(args.rows, (args.steps, args.batch, args.ids), generator=generator)
    ids = batches.to(args.device).unbind()
    for batch, indices in enumerate(ids):
        expected = resident[indices]
        for table in (ram, mapped):
            if not torch.equal(table.lookup(indices), expected):
                raise RuntimeError(f"lookup mismatch in batch {batch}")

    def baseline() -> None:
        for indices in ids:
            resident[indices]

    def host(table: HostLookupTable) -> None:
        for indices in ids:
            table.lookup(indices)

    samples = timings_us(
        {"resident": baseline, "ram": lambda: host(ram), "warm_mmap": lambda: host(mapped)},
        repeats=args.repeats,
        steps=1,
        cuda=args.device == "cuda",
    )
    return {
        "machine": machine(),
        "config": vars(args),
        "dtype": str(weight.dtype),
        "table_bytes": ram.nbytes,
        "selected_bytes_per_batch": args.batch * args.ids * args.width * weight.element_size(),
        "verified_batches": len(ids),
        "us_per_batch": {
            name: summary([us / args.steps for us in times]) for name, times in samples.items()
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--rows", type=positive, default=65536)
    parser.add_argument("--width", type=positive, default=512)
    parser.add_argument("--ids", type=positive, default=16)
    parser.add_argument("--batch", type=positive, default=1)
    parser.add_argument("--steps", type=positive, default=64)
    parser.add_argument("--repeats", type=positive, default=7)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--directory")
    parser.add_argument("--out")
    args = parser.parse_args()
    with TemporaryDirectory(dir=args.directory) as directory:
        result = run(args, Path(directory) / "table.bin")
    write(result, args.out)


if __name__ == "__main__":
    main()
