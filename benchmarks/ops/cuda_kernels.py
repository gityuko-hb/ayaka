"""Native linear kernels: one library against another, and both against cuBLAS and Triton.

Every case is one weight format, one ``N x K`` weight and a number of rows. The variants of a case
take turns, a burst of launches each, for ``--rounds`` rounds: they see the same clocks and the same
temperature, which a power-limited card needs. A time is GPU time per launch between two CUDA
events; the table gives the median over the rounds and the quartiles. A long product runs ahead of
every burst, so the launches are queued before the first one starts: otherwise a small kernel would
be timed at the pace of Python, about 20 us a launch, which is not what a CUDA graph pays.

The launches of a burst go around copies of the weight, up to 256 MB together, because a model does
not fit into the L2 cache either: with one copy a small weight is read from L2 and every kernel
looks faster than it is in decode. The long product before a burst also clears L2. ``--one-weight``
measures the cached case.

``cublas`` is the dense product of the same shape in BF16. ``triton`` runs where Ayaka would use it,
from 5 rows on. ``fp8-dot`` rounds the activations of more than 4 rows to FP8. A ``-moe`` format
times both launches of the indexed experts: ``N`` is the inner width, ``K`` the hidden width, and
every row is a route. ``difference`` is the largest difference of a result from the first library's,
relative to its largest value: a faster kernel that computes something else shows up here.

    uv run python benchmarks/ops/cuda_kernels.py \\
        --library before=<old .so> --library after=<new .so> --formats int4,fp8 --rows 1,2,4

Weights are random, so this measures speed only. Per-op numbers choose a kernel; they are not
Ayaka's performance, which is the end-to-end number of ``benchmarks/e2e``.
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from _machine import machine, write

from ayaka.ops.backends.cuda import kernels

if TYPE_CHECKING:
    from collections.abc import Callable

#: ``N x K`` of Qwen3-8B (qkv, output, gate and up, down) and of the 0.6B model.
SHAPES = "6144x4096,4096x4096,24576x4096,4096x12288,2048x1024,6144x1024,1024x3072"
#: Inner x hidden width of one expert of Qwen3-30B-A3B.
MOE_SHAPES = "768x2048"
MOE_SLOTS = 9
GROUP = 128
#: Bytes of weights a burst reads before it comes back to the first one. L2 is 48 MB on an L4.
COLD_BYTES = 256 * 2**20
BITS = {"bf16": 16, "fp8": 8, "fp8-dot": 8, "lut2": 2, "lut3": 3}  # the others take 4
DTYPE = torch.bfloat16

type Launch = Callable[[torch.Tensor, torch.Tensor], object]


def _bytes(*shape: int) -> torch.Tensor:
    return torch.randint(0, 256, shape, dtype=torch.uint8, device="cuda")


def _words(*shape: int) -> torch.Tensor:
    return torch.randint(-(2**31), 2**31, shape, dtype=torch.int32, device="cuda")


def _scales(*shape: int, dtype: torch.dtype = DTYPE) -> torch.Tensor:
    return (torch.rand(shape, device="cuda") + 0.5).to(dtype)


def _by_rows(few: str, many: str, **many_options: Any) -> Callable[..., bool]:
    """One binding for up to four rows, another for more, which this checkout may not have yet."""

    def launch(x: torch.Tensor, *args: Any, **options: Any) -> bool:
        if x.shape[0] <= 4:
            return getattr(kernels, few)(x, *args, **options)
        product = getattr(kernels, many, None)
        return product is not None and product(x, *args, **options, **many_options)

    return launch


def _format(name: str, n: int, k: int) -> tuple[Launch, Launch | None]:
    """The native launch of a random ``n x k`` weight in this format, and the Triton one."""
    if name == "bf16":
        dense = torch.randn(n, k, dtype=DTYPE, device="cuda")
        return lambda x, out: kernels.float_gemv(x, dense, None, out), None
    if name in ("fp8", "fp8-dot"):
        weight = torch.randn(n, k, device="cuda").to(torch.float8_e4m3fn)
        scale = _scales(-(-n // GROUP), k // GROUP, dtype=torch.float32)

        def triton_fp8(x: torch.Tensor, out: torch.Tensor) -> None:
            from ayaka.ops.backends.triton.fp8_block import triton_block_fp8_linear

            triton_block_fp8_linear(x, weight, scale, None, out, block=(GROUP, GROUP))

        rounded = {"fp8_activations": True} if name == "fp8-dot" else {}
        native_fp8 = _by_rows("fp8_block128_gemv", "fp8_block128_gemm", **rounded)
        return lambda x, out: native_fp8(x, weight, scale, None, out), triton_fp8
    if name in ("int4", "int4-marlin"):
        marlin = name == "int4-marlin"
        packed = _words(k // 8, n) if marlin else _words(n, k // 8)
        groups = _scales(k // GROUP, n) if marlin else _scales(n, k // GROUP)
        packing = "marlin" if marlin else "packed_k"

        def triton_int4(x: torch.Tensor, out: torch.Tensor) -> None:
            from ayaka.ops.backends.triton.w4a16 import triton_w4a16_linear

            triton_w4a16_linear(
                x, packed, groups, None, None, out, group_size=GROUP, symmetric=True, zp_offset=0
            )

        native_int4 = _by_rows("int4_gemv", "int4_gemm")
        return (
            lambda x, out: native_int4(
                x, packed, groups, None, None, out, group_size=GROUP, packing=packing
            ),
            triton_int4 if marlin else None,
        )
    if name == "mxfp4":
        blocks, exponents = _bytes(n, k // 32, 16), 120 + _bytes(n, k // 32) % 8
        return lambda x, out: kernels.mxfp4_gemm(x, blocks, exponents, out), None
    if name == "nvfp4":
        blocks, scales = _bytes(n, k // 2), 0x30 + _bytes(n, k // 16) % 16
        return lambda x, out: kernels.nvfp4_gemm(x, blocks, scales, 1.0, None, out), None
    if name == "lut2":
        codes, groups = _bytes(n, k // 4), _scales(n, k // GROUP)
        book = torch.randn(256, 4, dtype=torch.bfloat16, device="cuda")
        return lambda x, out: kernels.lut2_gemm(x, codes, groups, book, out, GROUP), None
    if name == "lut3":
        packed, groups = _words(n, k // 32 * 3), _scales(n, k // GROUP)
        table = torch.randn(8, device="cuda")

        def lut3(x: torch.Tensor, out: torch.Tensor) -> bool:
            kernels.lut3_linear(x, packed, groups, table, None, out, group_size=GROUP)
            return True

        return lut3, None
    raise SystemExit(f"unknown format {name!r}")


def _moe_format(name: str, n: int, k: int, rows: int) -> Launch:
    """The native indexed-expert launch: ``rows`` routes over random experts, slot 0 left out."""
    tokens = torch.arange(rows, dtype=torch.int32, device="cuda")
    slots = 1 + tokens % (MOE_SLOTS - 1)
    act = torch.empty(rows, n, dtype=DTYPE, device="cuda")
    # Gate and up are one 2N x K weight, down is K x N.
    pair = ((MOE_SLOTS, 2 * n, k), (MOE_SLOTS, k, n))
    launch: Callable[..., bool]
    if name == "fp8-moe":
        weights = [torch.randn(s, device="cuda").to(torch.float8_e4m3fn) for s in pair]
        scales = [_scales(s, a // GROUP, b // GROUP, dtype=torch.float32) for s, a, b in pair]
        launch = kernels.fp8_indexed_moe
    elif name == "int4-moe":
        weights = [_words(s, a, b // 8) for s, a, b in pair]
        scales = [_scales(s, a, b // GROUP) for s, a, b in pair]
        launch = kernels.int4_indexed_moe
    elif name == "mxfp4-moe":
        weights = [_bytes(s, a, b // 2) for s, a, b in pair]
        scales = [120 + _bytes(s, a, b // 32) % 8 for s, a, b in pair]
        launch = kernels.mxfp4_indexed_moe
    else:
        raise SystemExit(f"unknown format {name!r}")
    return lambda x, out: launch(
        x, tokens, weights[0], weights[1], slots, scales[0], scales[1], act, out
    )


FORMATS = (
    *("bf16", "fp8", "fp8-dot", "int4", "int4-marlin", "mxfp4", "nvfp4", "lut2", "lut3"),
    *("fp8-moe", "int4-moe", "mxfp4-moe"),
)


class _Library:
    """One build of the native library. ``use`` makes the bindings call it."""

    def __init__(self, label: str, path: str) -> None:
        self.label = label
        os.environ["AYAKA_CUDA_KERNELS_LIB"] = str(Path(path).resolve())
        kernels._lib_probed, kernels._lib_cache = False, None
        self._handle = kernels._load_library()
        # The search goes on with the staged library when this one does not load.
        if self._handle is None or self._handle._name != str(Path(path).resolve()):
            raise SystemExit(f"cannot load {path}")

    def use(self) -> None:
        kernels._lib_cache = self._handle


class _Blocker:
    """Keeps the GPU busy, for about 5 ms on an L4, while a burst of launches is queued."""

    def __init__(self, size: int = 6144) -> None:
        self._a = torch.randn(size, size, dtype=DTYPE, device="cuda")
        self._out = torch.empty_like(self._a)

    def __call__(self) -> None:
        torch.mm(self._a, self._a, out=self._out)


def _burst(
    launches: list[Launch], x: torch.Tensor, out: torch.Tensor, count: int, blocker: _Blocker
) -> float:
    """Microseconds of GPU time per launch."""
    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    blocker()
    start.record()
    for turn in range(count):
        launches[turn % len(launches)](x, out)
    stop.record()
    if start.query():
        raise SystemExit("the burst was not queued in time: use a smaller --burst")
    stop.synchronize()
    return start.elapsed_time(stop) * 1000 / count


def _dense(n: int, k: int) -> Launch:
    weight = torch.randn(n, k, dtype=DTYPE, device="cuda")
    return lambda x, out: torch.mm(x, weight.t(), out=out)


def _case(
    name: str,
    n: int,
    k: int,
    rows: int,
    libraries: list[_Library],
    blocker: _Blocker,
    args: argparse.Namespace,
) -> dict[str, Any]:
    moe = name.endswith("-moe")
    size = n * k * BITS.get(name.removesuffix("-moe"), 4) // 8
    # The experts are 3 N x K weights each, and every route reads another one.
    size *= 3 * min(rows, MOE_SLOTS - 1) if moe else 1
    copies = 1 if args.one_weight else min(args.burst, -(-COLD_BYTES // size))
    pairs = [
        (_moe_format(name, n, k, rows), None) if moe else _format(name, n, k) for _ in range(copies)
    ]
    native = [pair[0] for pair in pairs]
    triton = [pair[1] for pair in pairs if pair[1] is not None]
    x = torch.randn(rows, k, dtype=DTYPE, device="cuda")
    out = torch.empty(rows, k if moe else n, dtype=DTYPE, device="cuda")
    variants: dict[str, tuple[_Library | None, list[Launch]]] = {}
    results: dict[str, torch.Tensor] = {}
    for library in libraries:
        library.use()
        if native[0](x, out) is False:
            continue  # this library has no kernel for the case
        results[library.label] = out.float().clone()
        variants[library.label] = (library, native)
    if args.compare and not moe:
        dense_copies = 1 if args.one_weight else min(args.burst, -(-COLD_BYTES // (2 * n * k)))
        variants["cublas"] = (None, [_dense(n, k) for _ in range(dense_copies)])
        if triton and rows > 4:
            variants["triton"] = (None, triton)

    for library, launches in variants.values():  # the first call of a kernel also loads it
        if library is not None:
            library.use()
        launches[0](x, out)
    torch.cuda.synchronize()
    times: dict[str, list[float]] = {label: [] for label in variants}
    for turn in range(-args.warmup, args.rounds):
        for label, (library, launches) in variants.items():
            if library is not None:
                library.use()
            took = _burst(launches, x, out, args.burst, blocker)
            if turn >= 0:
                times[label].append(took)
    row: dict[str, Any] = {"format": name, "n": n, "k": k, "rows": rows, "copies": copies}
    row["variants"] = {}
    first = next(iter(results.values()), None)
    for label, values in times.items():
        low, median, high = statistics.quantiles(values, n=4)
        entry = {"us": round(median, 2), "q1": round(low, 2), "q3": round(high, 2)}
        if label in results and first is not None:
            peak = first.abs().max().clamp_min(1e-9)
            entry["difference"] = float((results[label] - first).abs().max() / peak)
        row["variants"][label] = entry
    return row


def _line(row: dict[str, Any]) -> str:
    parts = [f"{row['format']:12} {row['n']:6}x{row['k']:<6} M={row['rows']:<4}"]
    base = None
    for label, v in row["variants"].items():
        base = base or v["us"]
        spread = f"[{v['q1']:.2f}-{v['q3']:.2f}]"
        parts.append(f"{label} {v['us']:9.2f} us {spread} {base / v['us']:5.2f}x")
    return " | ".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description="Native linear kernels, library against library.")
    parser.add_argument(
        "--library", action="append", required=True, metavar="LABEL=PATH", help="repeat to compare"
    )
    parser.add_argument("--formats", default=",".join(FORMATS))
    parser.add_argument("--shapes", default=SHAPES, help="NxK, comma-separated")
    parser.add_argument("--moe-shapes", default=MOE_SHAPES, help="the same for the -moe formats")
    parser.add_argument("--rows", default="1,2,4,8,16,64,256")
    parser.add_argument("--rounds", type=int, default=11)
    parser.add_argument("--burst", type=int, default=20, help="launches per round")
    parser.add_argument("--warmup", type=int, default=2, help="rounds that are not counted")
    parser.add_argument("--one-weight", action="store_true", help="let small weights stay in L2")
    parser.add_argument("--compare", action="store_true", help="also time cuBLAS and Triton")
    parser.add_argument("--out")
    args = parser.parse_args()

    libraries = [_Library(*entry.split("=", 1)) for entry in args.library]
    torch.manual_seed(0)
    blocker = _Blocker()
    results: list[dict[str, Any]] = []
    with torch.inference_mode():
        for name in args.formats.split(","):
            shapes = args.moe_shapes if name.endswith("-moe") else args.shapes
            for shape in shapes.split(","):
                n, k = (int(part) for part in shape.split("x"))
                for rows in (int(part) for part in args.rows.split(",")):
                    row = _case(name, n, k, rows, libraries, blocker, args)
                    if row["variants"]:
                        results.append(row)
                        print(_line(row), file=sys.stderr, flush=True)
                torch.cuda.empty_cache()
    write(
        {
            "benchmark": "ops/cuda_kernels",
            "machine": machine(),
            "libraries": args.library,
            "rounds": args.rounds,
            "burst": args.burst,
            "results": results,
        },
        args.out,
    )


if __name__ == "__main__":
    main()
