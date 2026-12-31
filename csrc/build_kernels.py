"""Build script for Ayaka's optional native CUDA C++ kernels (`ayaka_cuda_kernels`).

Compiles ``csrc/`` via CMake + NVCC into a pure C ABI shared library and stages
the binary into ``python/ayaka/ops/backends/cuda/_lib/`` so ``ayaka`` loads it
automatically on CUDA machines while falling back cleanly to pure-PyTorch on CPU.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]
CSRC = ROOT / "csrc"
BUILD_DIR = CSRC / "build"
STAGE_DIR = ROOT / "python" / "ayaka" / "ops" / "backends" / "cuda" / "_lib"


class KernelUsage(NamedTuple):
    """What one kernel takes on one architecture, as ``cuobjdump -res-usage`` reports it."""

    arch: str
    name: str
    registers: int
    #: Static shared memory of a block; memory given at launch is not in it.
    shared_bytes: int
    #: Stack and local memory of a thread: spilled registers, but also indexed local arrays.
    stack_bytes: int


def configure_command(cmake: str, *, archs: str | None, config: str) -> list[str]:
    """The CMake call that configures the build. CMakeLists.txt chooses if ``archs`` is ``None``."""
    command = [cmake, "-S", str(CSRC), "-B", str(BUILD_DIR)]
    # The build directory remembers the architectures of the last build.
    command.append(
        "-UCMAKE_CUDA_ARCHITECTURES" if archs is None else f"-DCMAKE_CUDA_ARCHITECTURES={archs}"
    )
    if sys.platform != "win32":
        command.append(f"-DCMAKE_BUILD_TYPE={config}")
    return command


def build(*, archs: str | None = None, config: str = "Release") -> Path:
    cmake = shutil.which("cmake")
    if cmake is None:
        raise RuntimeError("cmake not found on PATH")
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    subprocess.run(configure_command(cmake, archs=archs, config=config), check=True)  # noqa: S603
    subprocess.run(  # noqa: S603
        [cmake, "--build", str(BUILD_DIR), "--config", config, "--parallel"],
        check=True,
    )

    lib_name = "ayaka_cuda_kernels.dll" if sys.platform == "win32" else "libayaka_cuda_kernels.so"
    candidates = [
        BUILD_DIR / config / lib_name,
        BUILD_DIR / lib_name,
    ]
    built = next((p for p in candidates if p.is_file()), None)
    if built is None:
        raise FileNotFoundError(f"built library {lib_name!r} not found under {BUILD_DIR}")
    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    staged = STAGE_DIR / lib_name
    shutil.copy2(built, staged)
    return staged


def parse_usage(text: str) -> list[KernelUsage]:
    """Read the output of ``cuobjdump -res-usage``."""
    found: list[KernelUsage] = []
    arch = name = ""
    for line in text.splitlines():
        if match := re.match(r"arch = (\S+)", line):
            arch = match[1]
        elif match := re.match(r"\s*Function (\S+):", line):
            name = match[1]
        elif name and "REG:" in line:
            fields = dict(re.findall(r"([A-Z]+):(\d+)", line))
            found.append(
                KernelUsage(
                    arch,
                    name,
                    registers=int(fields["REG"]),
                    shared_bytes=int(fields.get("SHARED", 0)),
                    stack_bytes=int(fields.get("STACK", 0)) + int(fields.get("LOCAL", 0)),
                )
            )
            name = ""
    return found


def print_usage(library: Path) -> None:
    """Print the resources of every kernel in ``library``, the ones with a stack first."""
    tool = shutil.which("cuobjdump")
    if tool is None:
        raise RuntimeError("cuobjdump not found on PATH; it is part of the CUDA toolkit")
    dump = subprocess.run(  # noqa: S603
        [tool, "-res-usage", str(library)], check=True, capture_output=True, text=True
    )
    usage = parse_usage(dump.stdout)
    usage.sort(key=lambda u: (-u.stack_bytes, u.arch, -u.shared_bytes, -u.registers))
    print(f"{'arch':8} {'registers':>9} {'shared':>8} {'stack':>6}  kernel")
    for u in usage:
        print(f"{u.arch:8} {u.registers:9} {u.shared_bytes:8} {u.stack_bytes:6}  {u.name}")
    spilled = sum(u.stack_bytes > 0 for u in usage)
    print(f"{len(usage)} kernels, {spilled} with a stack")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Ayaka native CUDA kernels")
    parser.add_argument(
        "--archs",
        help="Semicolon-separated CUDA SM architectures, e.g. '86' for an RTX 3050 "
        "(default: every architecture the CUDA toolkit supports, see csrc/CMakeLists.txt)",
    )
    parser.add_argument("--config", default="Release", help="CMake build config (Release/Debug)")
    parser.add_argument(
        "--usage",
        action="store_true",
        help="Print the registers, shared memory and stack of every kernel after the build",
    )
    args = parser.parse_args()
    staged = build(archs=args.archs, config=args.config)
    print(f"Staged native CUDA kernel library: {staged}")
    if args.usage:
        print_usage(staged)


if __name__ == "__main__":
    main()
