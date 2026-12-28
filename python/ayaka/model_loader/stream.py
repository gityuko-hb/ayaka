"""Read a file with several threads, each into a buffer of its own that it also copies from.

The disk is what limits a cold load, and one reader does not keep it busy. While one thread copies
what it read, the others are still reading, so no separate stage is needed to overlap the two. The
buffers are all the memory this takes, whatever the size of the model.
"""

from __future__ import annotations

import contextlib
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Final, cast

import torch

from ayaka.core.errors import ModelLoadError
from ayaka.memory.pinned_ring import ZeroBouncePinnedRing
from ayaka.utils.math_utils import align_up

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from ayaka.utils.shard_file import ShardFile

__all__ = ["for_each_with_buffer", "read_bytes", "stored_view"]

#: Most threads that read at a time. More do not make a disk faster, and each needs a buffer.
_MAX_READERS: Final = 8
#: So that every dtype can start where a buffer does.
_BUFFER_ALIGNMENT: Final = 64
#: Page alignment required for pinned ring slots.
_PAGE_ALIGNMENT: Final = 4096


def for_each_with_buffer[T](
    items: Sequence[T],
    work: Callable[[T, torch.Tensor], None],
    *,
    buffer_bytes: int,
    page_locked: bool,
    max_workers: int | None = None,
) -> int:
    """Call ``work(item, buffer)`` for every item, in order, on several threads.

    Args:
        items: What to do. They are handed out in this order.
        work: Runs without gradients. It may use the buffer, a ``uint8`` vector, until it returns.
        buffer_bytes: Size of each buffer.
        page_locked: Whether a device reads the buffers.
        max_workers: Most threads; ``None`` picks a number for this machine.

    Returns:
        The threads that worked.

    Raises:
        BaseException: The first error of ``work``. The items nobody had begun are not started.
    """
    if not items:
        return 0
    limit = min(_MAX_READERS, os.cpu_count() or 1) if max_workers is None else max(1, max_workers)
    workers = min(limit, len(items))
    size = align_up(max(1, buffer_bytes), _PAGE_ALIGNMENT if page_locked else _BUFFER_ALIGNMENT)
    source = iter(items)
    lock = threading.Lock()
    errors: list[BaseException] = []

    def run(buffer: torch.Tensor) -> None:
        with torch.no_grad():
            while True:
                with lock:
                    if errors:
                        return
                    try:
                        item = next(source)
                    except StopIteration:
                        return
                try:
                    work(item, buffer)
                except BaseException as exc:
                    with lock:
                        errors.append(exc)
                    return

    with contextlib.ExitStack() as stack:
        if page_locked:
            ring = stack.enter_context(
                ZeroBouncePinnedRing(workers * size, slot_bytes=size, register_cuda=True)
            )
            buffers = [ring.buffer[i * size : (i + 1) * size] for i in range(workers)]
        else:
            slab = torch.empty((workers, size), dtype=torch.uint8)
            buffers = [slab[i] for i in range(workers)]
        if workers == 1:
            run(buffers[0])
        else:
            with ThreadPoolExecutor(workers, thread_name_prefix="ayaka-load") as pool:
                for buffer in buffers:
                    pool.submit(run, buffer)
    if errors:
        try:
            raise errors[0]
        finally:
            errors.clear()  # the traceback refers to this frame, and through it to the model
    return workers


def read_bytes(file: ShardFile, offset: int, nbytes: int, buffer: torch.Tensor) -> torch.Tensor:
    """``nbytes`` of ``file`` from ``offset``, in ``buffer`` or in new memory if it is too small.

    Raises:
        ModelLoadError: If the file cannot be read, is too short or changed since it was opened.
    """
    memory = buffer if nbytes <= buffer.numel() else torch.empty(nbytes, dtype=torch.uint8)
    memory = memory[:nbytes]
    try:
        file.read_into(memoryview(memory.numpy()), offset)
    except OSError as exc:
        raise ModelLoadError(
            f"{file.path}: cannot read {nbytes} bytes at {offset}: {exc}",
            context={"path": str(file.path), "offset": offset},
        ) from exc
    return memory


def stored_view(memory: torch.Tensor, dtype: torch.dtype, shape: tuple[int, ...]) -> torch.Tensor:
    """The bytes of ``memory`` as a tensor. They are copied only if ``dtype`` cannot start there."""
    if cast("int", memory.storage_offset()) % dtype.itemsize:
        memory = memory.clone()
    return memory.view(dtype).view(shape)
