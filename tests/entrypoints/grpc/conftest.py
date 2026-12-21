"""Shared event-loop runner for gRPC tests.

On Windows, ``grpc.aio`` binds a background ``PollerCompletionQueue`` daemon thread to each event
loop; creating and closing a new loop per test via ``asyncio.run`` lets a late C-core teardown
event hit a closed loop and wedge ``PollerCompletionQueue.__dealloc__`` during GC. Sharing one
``asyncio.Runner`` across the gRPC tests keeps the poller loop alive until session teardown.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine, Iterator


@pytest.fixture(scope="session")
def grpc_run() -> Iterator[Callable[[Coroutine[Any, Any, Any]], Any]]:
    """Run async gRPC tests on a single session-scoped event loop."""
    with asyncio.Runner() as runner:
        yield runner.run
