"""The ``ayaka`` command line.

:mod:`~ayaka.entrypoints.cli.command` parses the flags and runs a command; ``serve`` starts the
servers and :mod:`~ayaka.entrypoints.cli.connect` points a coding tool at one. The modules with a
leading underscore (flags, settings, ``doctor``, ``info``, ``plan``, ``replay``) are parts of the
command line and are not used outside this package.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ayaka.utils.lazy_exports import build_lazy_exports

if TYPE_CHECKING:
    from ayaka.entrypoints.cli.command import main

__all__ = ["main"]

_EXPORTS = {
    "command": ("main",),
}

__getattr__, __dir__ = build_lazy_exports(__name__, _EXPORTS, globals())
