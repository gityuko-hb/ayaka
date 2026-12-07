"""``ayaka bench``: measure the engine on this machine and write a result file.

:mod:`~ayaka.entrypoints.bench.command` runs the command; the modules with a leading underscore
(the machine probes, the prompt set, the result files, the extended probes) are its parts and are
not used outside this package.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ayaka.utils.lazy_exports import build_lazy_exports

if TYPE_CHECKING:
    from ayaka.entrypoints.bench.command import BenchOptions, bench_command

__all__ = ["BenchOptions", "bench_command"]

_EXPORTS = {
    "command": ("BenchOptions", "bench_command"),
}

__getattr__, __dir__ = build_lazy_exports(__name__, _EXPORTS, globals())
