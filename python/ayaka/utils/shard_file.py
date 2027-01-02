"""Positioned reads of a file that must not change while it is read.

Supports optional 4 KiB-aligned direct I/O (Linux ``O_DIRECT`` / native read-only batched arena I/O
/ Windows ``ayaka_direct_read_aligned``) with automatic fallback to buffered ``preadv`` and
``POSIX_FADV_DONTNEED`` range eviction. Importing this module does not import ``torch``.
"""

from __future__ import annotations

import contextlib
import ctypes
import os
import sys
import threading
from typing import TYPE_CHECKING, Final, cast

from ayaka.core.errors import ModelLoadError
from ayaka.utils.math_utils import align_up
from ayaka.utils.native_lib import load_native_kernels

if TYPE_CHECKING:
    from collections.abc import Callable, Generator
    from pathlib import Path
    from types import TracebackType

__all__ = ["ShardFile"]

_PAGE_ALIGN: Final = 4096
_PAGE_MASK: Final = _PAGE_ALIGN - 1
_ARENA_QUEUE_DEPTH: Final = 64


def _preadv(fd: int, buffers: list[memoryview], offset: int) -> int | None:
    """Positioned vectored read when supported by the OS, else ``None``."""
    if sys.platform != "win32":
        fn = cast(
            "Callable[[int, list[memoryview], int], int] | None",
            getattr(os, "preadv", None),
        )
        if fn is not None:
            return fn(fd, buffers, offset)
    return None


class _AyakaIoBatchDesc(ctypes.Structure):
    _fields_ = (
        ("arena_offset", ctypes.c_uint64),
        ("host_buf", ctypes.c_void_p),
        ("nbytes", ctypes.c_uint32),
        ("op", ctypes.c_uint8),
        ("prio", ctypes.c_uint8),
        ("flags", ctypes.c_uint16),
    )


def _bind_arena_ro() -> ctypes.CDLL | None:
    lib = load_native_kernels()
    if lib is None:
        return None
    if not (
        hasattr(lib, "ayaka_arena_open_readonly")
        and hasattr(lib, "ayaka_arena_submit_batch")
        and hasattr(lib, "ayaka_arena_close")
    ):
        return None
    vp = ctypes.c_void_p
    u32 = ctypes.c_uint32
    i32 = ctypes.c_int32
    lib.ayaka_arena_open_readonly.argtypes = [
        ctypes.c_char_p,
        u32,
        i32,
        ctypes.POINTER(vp),
    ]
    lib.ayaka_arena_open_readonly.restype = i32
    lib.ayaka_arena_submit_batch.argtypes = [vp, ctypes.POINTER(_AyakaIoBatchDesc), u32]
    lib.ayaka_arena_submit_batch.restype = i32
    lib.ayaka_arena_close.argtypes = [vp]
    lib.ayaka_arena_close.restype = i32
    return lib


def _bind_direct_read() -> ctypes.CDLL | None:
    lib = load_native_kernels()
    if lib is None or not hasattr(lib, "ayaka_direct_read_aligned"):
        return None
    lib.ayaka_direct_read_aligned.argtypes = [
        ctypes.c_char_p,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_uint64,
    ]
    lib.ayaka_direct_read_aligned.restype = ctypes.c_int32
    return lib


class ShardFile:
    """One checkpoint file, open for positioned reads and refused once it changed.

    Args:
        path: The file.
        size: The bytes it had when its header was read, if that was before now.
        direct: Request 4 KiB-aligned direct reads (``O_DIRECT`` / read-only arena I/O),
            falling back cleanly to buffered reads on unsupported filesystems or ``EINVAL``.
        drop_cache: Advise the kernel to drop read ranges via ``POSIX_FADV_DONTNEED`` on
            buffered reads so large checkpoints do not pollute the page cache.
        use_arena: Prefer ``ayaka_arena_open_readonly`` when direct reads are requested and
            the native kernel library exposes it.

    Raises:
        ModelLoadError: If the file cannot be opened or no longer has ``size`` bytes.
    """

    def __init__(
        self,
        path: Path,
        *,
        size: int | None = None,
        direct: bool = False,
        drop_cache: bool = False,
        use_arena: bool = True,
    ) -> None:
        self.path = path
        try:
            self._file = path.open("rb", buffering=0)
        except OSError as exc:
            raise ModelLoadError(
                f"{path}: cannot open the file: {exc}", context={"path": str(path)}
            ) from exc
        self._identity = self._state()
        self._lock = threading.Lock()
        self._drop_cache = drop_cache
        self._direct_fd: int = -1
        self._arena_lib: ctypes.CDLL | None = None
        self._arena_handle: ctypes.c_void_p | None = None
        self._direct_lib: ctypes.CDLL | None = None
        self._use_direct = False
        self._direct_readers = 0
        self._active_reads = 0
        self._path_bytes = os.fsencode(path)
        self._closed = False
        if size is not None and self._identity[0] != size:
            self.close()
            raise ModelLoadError(
                f"{path}: the file is now {self._identity[0]} bytes but its header was read at "
                f"{size}; it changed after it was opened",
                context={"path": str(path)},
            )
        if direct:
            self._open_direct(use_arena=use_arena)

    def _open_direct(self, *, use_arena: bool) -> None:
        if use_arena:
            arena_lib = _bind_arena_ro()
            if arena_lib is not None:
                handle = ctypes.c_void_p()
                rc = int(
                    arena_lib.ayaka_arena_open_readonly(
                        self._path_bytes,
                        ctypes.c_uint32(_ARENA_QUEUE_DEPTH),
                        ctypes.c_int32(1),
                        ctypes.byref(handle),
                    )
                )
                if rc == 0 and handle.value:
                    self._arena_lib = arena_lib
                    self._arena_handle = handle
                    self._use_direct = True
                    return
        o_direct = getattr(os, "O_DIRECT", None)
        if o_direct is not None:
            with contextlib.suppress(OSError):
                self._direct_fd = os.open(self.path, os.O_RDONLY | int(o_direct))
                self._use_direct = True
                return
        direct_lib = _bind_direct_read()
        if direct_lib is not None:
            self._direct_lib = direct_lib
            self._use_direct = True

    @property
    def is_direct(self) -> bool:
        """Whether 4 KiB-aligned direct reads are currently active on this file."""
        return self._use_direct

    @property
    def drop_cache(self) -> bool:
        """Whether buffered reads advise the OS to drop read ranges after copying."""
        return self._drop_cache

    @property
    def io_backend(self) -> str:
        """Active read backend name for diagnostics and benchmarks."""
        if self._arena_handle is not None:
            return "arena_direct"
        if self._direct_fd >= 0:
            return "o_direct"
        if self._direct_lib is not None:
            return "native_direct_io"
        return "preadv" if hasattr(os, "preadv") else "readinto"

    def _state(self) -> tuple[int, int]:
        status = os.fstat(self._file.fileno())
        return status.st_size, status.st_mtime_ns

    @contextlib.contextmanager
    def _read_guard(self) -> Generator[None]:
        """Keep the underlying buffered file open until an in-flight read returns."""
        with self._lock:
            if self._closed:
                raise OSError("the file is closed")
            self._active_reads += 1
        try:
            yield
        finally:
            with self._lock:
                self._active_reads -= 1
                self._release_file()

    def _release_file(self) -> None:
        """Close ``self._file`` once closed and no reader is still inside it."""
        if not self._closed or self._active_reads or self._file.closed:
            return
        self._file.close()

    @contextlib.contextmanager
    def _direct_handle(self) -> Generator[bool]:
        """Keep the direct handle open for one read; ``False`` if there is none any more."""
        with self._lock:
            held = self._use_direct
            self._direct_readers += held
        try:
            yield held
        finally:
            if held:
                with self._lock:
                    self._direct_readers -= 1
                    self._release_direct()

    def _release_direct(self) -> None:
        """Close the direct handle once nothing reads through it. The caller holds the lock."""
        if self._use_direct or self._direct_readers:
            return
        if self._arena_handle is not None and self._arena_lib is not None:
            with contextlib.suppress(Exception):
                self._arena_lib.ayaka_arena_close(self._arena_handle)
        self._arena_handle = None
        self._arena_lib = None
        if self._direct_fd >= 0:
            with contextlib.suppress(OSError):
                os.close(self._direct_fd)
            self._direct_fd = -1
        self._direct_lib = None

    def _disable_direct_and_fallback(self) -> None:
        with self._lock:
            self._use_direct = False
            self._drop_cache = True
            self._release_direct()

    def read_into(self, view: memoryview, offset: int) -> None:
        """Fill ``view`` from ``offset``; raises ``OSError`` for a short or changed file."""
        with self._read_guard():
            self._read_into_open(view, offset)

    def _read_into_open(self, view: memoryview, offset: int) -> None:
        if self._state() != self._identity:
            raise OSError("the file changed after it was opened")
        done = 0
        while done < len(view):
            count = _preadv(self._file.fileno(), [view[done:]], offset + done)
            if count is None:  # Windows has no positioned read
                with self._lock:
                    self._file.seek(offset + done)
                    count = self._file.readinto(view[done:]) or 0
            if count <= 0:
                raise OSError(f"the file ends at byte {offset + done}")
            done += count
        if self._drop_cache and len(view) > 0:
            self.evict_range(offset, len(view))

    def _read_direct_aligned_span(self, view: memoryview, buf_addr: int, offset: int) -> bool:
        nbytes = len(view)
        if self._arena_handle is not None and self._arena_lib is not None:
            desc = _AyakaIoBatchDesc(
                arena_offset=offset,
                host_buf=ctypes.c_void_p(buf_addr),
                nbytes=nbytes,
                op=0,
                prio=1,
                flags=0,
            )
            rc = int(
                self._arena_lib.ayaka_arena_submit_batch(
                    self._arena_handle, ctypes.byref(desc), ctypes.c_uint32(1)
                )
            )
            return rc == 0
        if self._direct_fd >= 0:
            done = 0
            while done < nbytes:
                start = done & ~_PAGE_MASK  # a direct read continues only from a page
                count = _preadv(self._direct_fd, [view[start:]], offset + start)
                if count is None:
                    break
                if start + count <= done:
                    raise OSError(f"the file ends at byte {offset + done}")
                done = start + count
            else:
                return True
        if self._direct_lib is not None:
            rc = int(
                self._direct_lib.ayaka_direct_read_aligned(
                    self._path_bytes,
                    ctypes.c_uint64(offset),
                    ctypes.c_void_p(buf_addr),
                    ctypes.c_uint64(nbytes),
                )
            )
            return rc == 0
        return False

    def read_aligned_into(
        self, aligned_buf: memoryview, buf_addr: int, offset: int, nbytes: int
    ) -> tuple[int, int]:
        """Read ``[offset, offset + nbytes)`` using 4 KiB-aligned direct I/O when possible.

        Returns ``(start, end)`` indices inside ``aligned_buf`` holding the requested bytes.
        Automatically handles unaligned safetensors offsets and trailing EOF bytes ``< 4096``.
        """
        with self._read_guard():
            if self._state() != self._identity:
                raise OSError("the file changed after it was opened")
            if nbytes == 0:
                return (0, 0)
            file_size = self._identity[0]
            if offset < 0 or offset + nbytes > file_size:
                raise OSError(f"the file ends before byte {offset + nbytes}")
            if self._use_direct and (buf_addr & _PAGE_MASK) == 0:
                aligned_start = offset & ~_PAGE_MASK
                head_pad = offset - aligned_start
                aligned_end = min(align_up(offset + nbytes, _PAGE_ALIGN), file_size & ~_PAGE_MASK)
                direct_len = aligned_end - aligned_start
                req_end = head_pad + nbytes
                if direct_len > 0 and len(aligned_buf) >= max(direct_len, req_end):
                    with self._direct_handle() as held:
                        try:
                            ok = held and self._read_direct_aligned_span(
                                aligned_buf[:direct_len], buf_addr, aligned_start
                            )
                        except OSError:
                            ok = False
                    if ok:
                        if aligned_end < offset + nbytes:
                            tail_start = aligned_end - aligned_start
                            self._read_into_open(aligned_buf[tail_start:req_end], aligned_end)
                        return (head_pad, req_end)
                    self._disable_direct_and_fallback()
            self._read_into_open(aligned_buf[:nbytes], offset)
            return (0, nbytes)

    def evict_range(self, offset: int, nbytes: int) -> None:
        """Advise the OS page cache that ``[offset, offset + nbytes)`` is no longer needed."""
        if nbytes <= 0 or self._closed:
            return
        fadvise = getattr(os, "posix_fadvise", None)
        dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
        if fadvise is not None and dontneed is not None:
            with contextlib.suppress(OSError):
                fadvise(self._file.fileno(), offset, nbytes, dontneed)

    def close(self) -> None:
        """Close the file and any direct/arena handles. Safe to call twice."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._use_direct = False
            self._release_direct()
            self._release_file()

    def __enter__(self) -> ShardFile:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()
