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
from ayaka.device.numa import physical_core_count, pin_current_thread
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
#: Page alignment required for pinned ring slots and direct I/O.
_PAGE_ALIGNMENT: Final = 4096
#: Extra bytes per slot for outward 4 KiB alignment when reading unaligned direct offsets.
_DIRECT_HEADROOM: Final = 2 * _PAGE_ALIGNMENT


def for_each_with_buffer[T](
    items: Sequence[T],
    work: Callable[[T, torch.Tensor], None],
    *,
    buffer_bytes: int,
    page_locked: bool,
    max_workers: int | None = None,
    direct: bool = False,
    pin_threads: bool = True,
) -> int:
    """Call ``work(item, buffer)`` for every item, in order, on several threads.

    Args:
        items: What to do. They are handed out in this order.
        work: Runs without gradients. It may use the buffer, a ``uint8`` vector, until it returns.
        buffer_bytes: Size of each buffer.
        page_locked: Whether a device reads the buffers.
        max_workers: Most threads; ``None`` picks a number for this machine.
        direct: Reserve extra page-aligned headroom for 4 KiB-aligned direct I/O.
        pin_threads: Pin reader threads to physical cores when enough cores are available.

    Returns:
        The threads that worked.

    Raises:
        BaseException: The first error of ``work``. The items nobody had begun are not started.
    """
    if not items:
        return 0
    limit = min(_MAX_READERS, os.cpu_count() or 1) if max_workers is None else max(1, max_workers)
    workers = min(limit, len(items))
    need_page_align = page_locked or direct
    raw_size = max(1, buffer_bytes) + (_DIRECT_HEADROOM if direct else 0)
    size = align_up(raw_size, _PAGE_ALIGNMENT if need_page_align else _BUFFER_ALIGNMENT)
    phys_cores = physical_core_count() if (workers > 1 and pin_threads) else 0
    source = iter(items)
    lock = threading.Lock()
    errors: list[BaseException] = []

    def run(worker_idx: int, buffer: torch.Tensor) -> None:
        if workers > 1 and pin_threads and phys_cores >= workers:
            pin_current_thread(worker_idx % phys_cores)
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
        if need_page_align:
            ring = stack.enter_context(
                ZeroBouncePinnedRing(workers * size, slot_bytes=size, register_cuda=page_locked)
            )
            buffers = [ring.buffer[i * size : (i + 1) * size] for i in range(workers)]
        else:
            slab = torch.empty((workers, size), dtype=torch.uint8)
            buffers = [slab[i] for i in range(workers)]
        if workers == 1:
            run(0, buffers[0])
        else:
            with ThreadPoolExecutor(workers, thread_name_prefix="ayaka-load") as pool:
                for idx, buffer in enumerate(buffers):
                    pool.submit(run, idx, buffer)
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
    if nbytes == 0:
        return buffer[:0]
    head_pad = offset & (_PAGE_ALIGNMENT - 1)
    aligned_need = align_up(head_pad + nbytes, _PAGE_ALIGNMENT)
    if (
        file.is_direct
        and (buffer.data_ptr() & (_PAGE_ALIGNMENT - 1)) == 0
        and buffer.numel() >= aligned_need
    ):
        try:
            start, end = file.read_aligned_into(
                memoryview(buffer.numpy()), buffer.data_ptr(), offset, nbytes
            )
        except OSError as exc:
            raise ModelLoadError(
                f"{file.path}: cannot read {nbytes} bytes at {offset}: {exc}",
                context={"path": str(file.path), "offset": offset},
            ) from exc
        return buffer[start:end]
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
