"""Build script for Ayaka's optional native CUDA C++ kernels (`ayaka_cuda_kernels`).

Compiles ``csrc/`` via CMake + NVCC into a pure C ABI shared library and stages
the binary into ``python/ayaka/ops/backends/cuda/_lib/`` so ``ayaka`` loads it
automatically on CUDA machines while falling back cleanly to pure-PyTorch on CPU.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CSRC = ROOT / "csrc"
BUILD_DIR = CSRC / "build"
STAGE_DIR = ROOT / "python" / "ayaka" / "ops" / "backends" / "cuda" / "_lib"


def build(*, archs: str = "80;86;89;90", config: str = "Release") -> Path:
    cmake = shutil.which("cmake")
    if cmake is None:
        raise RuntimeError("cmake not found on PATH")
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    configure_cmd = [
        cmake,
        "-S",
        str(CSRC),
        "-B",
        str(BUILD_DIR),
        f"-DCMAKE_CUDA_ARCHITECTURES={archs}",
    ]
    if sys.platform != "win32":
        configure_cmd.append(f"-DCMAKE_BUILD_TYPE={config}")
    subprocess.run(configure_cmd, check=True)  # noqa: S603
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Ayaka native CUDA kernels")
    parser.add_argument(
        "--archs",
        default="80;86;89;90",
        help="Semicolon-separated CUDA SM architectures (e.g. '86' for RTX 3050 local dev)",
    )
    parser.add_argument("--config", default="Release", help="CMake build config (Release/Debug)")
    args = parser.parse_args()
    staged = build(archs=args.archs, config=args.config)
    print(f"Staged native CUDA kernel library: {staged}")


if __name__ == "__main__":
    main()
