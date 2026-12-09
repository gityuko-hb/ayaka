"""The HTTP server: the OpenAI and Anthropic protocols.

:mod:`~ayaka.entrypoints.server.http` builds the application and
:mod:`~ayaka.entrypoints.server.serving` is what every handler shares. The modules with a leading
underscore (delivery, metrics, normalization, prompt preparation, truncation) are parts of the
server and are not used outside this package. Importing it loads nothing: aiohttp, from the
``serve`` extra, is imported only by the modules that answer requests.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ayaka.utils.lazy_exports import build_lazy_exports

if TYPE_CHECKING:
    from ayaka.entrypoints.server.http import create_app
    from ayaka.entrypoints.server.serving import Serving

__all__ = ["Serving", "create_app"]

_EXPORTS = {
    "http": ("create_app",),
    "serving": ("Serving",),
}

__getattr__, __dir__ = build_lazy_exports(__name__, _EXPORTS, globals())
