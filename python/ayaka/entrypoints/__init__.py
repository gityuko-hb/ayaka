"""The ways to reach the engine from outside the process: the command line and its protocols.

``create_app`` is the HTTP server (it needs the ``serve`` extra); ``Conversation`` and
``OutputEvent`` are the format every protocol speaks inside it.

Public names are resolved from the module that defines them on first access. Nothing here imports
torch: the command line builds an engine, and the engine loads torch, only when a command runs.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ayaka.utils.lazy_exports import build_lazy_exports

if TYPE_CHECKING:
    from ayaka.entrypoints.cli.command import main
    from ayaka.entrypoints.conversation import Conversation, OutputEvent
    from ayaka.entrypoints.server.http import create_app

__all__ = ["Conversation", "OutputEvent", "create_app", "main"]

_EXPORTS = {
    "cli.command": ("main",),
    "conversation": ("Conversation", "OutputEvent"),
    "server.http": ("create_app",),
}

__getattr__, __dir__ = build_lazy_exports(__name__, _EXPORTS, globals())
