"""Lossless, opt-in async L3 SSD persistence for complete KV blocks and SealKV snapshots."""

from __future__ import annotations

import contextlib
import hashlib
import logging
import queue
import struct
import threading
import time
from collections import OrderedDict, deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from ayaka.core.errors import UnsupportedFeatureError
from ayaka.utils.torch_utils import require_torch

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from torch import Tensor

    from ayaka.kvcache.disk_store import DiskKVStore

__all__ = ["DiskPrefix", "DiskPrefixStats"]

_LOG = logging.getLogger(__name__)
_MAX_SAFETENSORS_HEADER = 64 * 1024 * 1024
_SAMPLE_WINDOW = 64 * 1024
_DEFAULT_SSD_READ_BPS = 1.2e9
_DEFAULT_H2D_BPS = 8.0e9
_MAX_STAGING_BUFFERS = 64


@dataclass(slots=True)
class _StagedBuffer:
    """Pinned host staging buffer shared between async worker and concurrent readers."""

    tensor: Tensor
    event: Any
    refs: int = 1


@dataclass(frozen=True, slots=True)
class DiskPrefixStats:
    """Live telemetry for asynchronous L3 SSD persistence and cost-gated restoration."""

    writes_queued: int
    writes_completed: int
    writes_dropped: int
    write_errors: int
    pending_writes: int
    pending_bytes: int
    read_hits_pending: int
    read_hits_disk: int
    read_misses: int
    bytes_read: int
    read_ms_total: float
    cost_gate_skips: int
    ewma_ssd_read_bps: float
    ewma_prefill_tok_per_sec: float | None


def _read_exact(stream: Any, n: int, name: str) -> bytes:
    """Read exactly ``n`` bytes, handling short reads and raising on premature EOF."""
    if n <= 0:
        return b""
    chunks: list[bytes] = []
    remaining = n
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            raise ValueError(f"truncated safetensors checkpoint in {name}")
        chunks.append(chunk)
        remaining -= len(chunk)
    return chunks[0] if len(chunks) == 1 else b"".join(chunks)


def _hash_safetensors_fast(path: Path, hasher: Any) -> None:
    """Fingerprint a safetensors shard in <1 ms via JSON header + 3 data boundary samples."""
    st = path.stat()
    size = st.st_size
    hasher.update(path.name.encode())
    hasher.update(struct.pack("<QQ", size, st.st_mtime_ns))
    with path.open("rb") as stream:
        raw_len = _read_exact(stream, 8, path.name)
        (hdr_len,) = struct.unpack("<Q", raw_len)
        if hdr_len == 0 or hdr_len > min(size - 8, _MAX_SAFETENSORS_HEADER):
            raise ValueError(f"invalid safetensors header length {hdr_len} in {path.name}")
        hasher.update(raw_len)
        hasher.update(_read_exact(stream, hdr_len, path.name))
        data_start = 8 + hdr_len
        data_len = size - data_start
        if data_len <= 3 * _SAMPLE_WINDOW:
            hasher.update(_read_exact(stream, data_len, path.name))
        else:
            # Sample start, middle, and tail of tensor payload to catch in-place rewrites.
            for offset in (
                data_start,
                data_start + (data_len - _SAMPLE_WINDOW) // 2,
                size - _SAMPLE_WINDOW,
            ):
                stream.seek(offset)
                hasher.update(_read_exact(stream, _SAMPLE_WINDOW, path.name))


class DiskPrefix:
    """Bind disk records to checkpoint identity with async bounded writes and T_resume gating."""

    def __init__(
        self,
        store: DiskKVStore,
        directory: Path,
        identity: str,
        *,
        verify_weights: Literal["fast", "full"] = "fast",
        async_writes: bool = True,
        max_pending_writes: int = 2048,
        max_pending_bytes: int = 256 * 1024 * 1024,
        cost_ratio: float = 0.85,
    ) -> None:
        self.store = store
        self._async_writes = bool(async_writes)
        self._max_pending_writes = max(1, int(max_pending_writes))
        self._max_pending_bytes = max(4096, int(max_pending_bytes))
        self._cost_ratio = float(cost_ratio)

        namespace = hashlib.sha256(b"ayaka-prefix-v2")
        namespace.update(identity.encode())
        # Paths and model config alone are insufficient when a checkpoint is replaced in place.
        if directory.suffix.lower() == ".gguf":
            raise UnsupportedFeatureError(
                "disk KV does not support GGUF checkpoints yet",
                context={"features": ("disk_kv", "gguf")},
            )
        weights = sorted(directory.glob("*.safetensors"))
        if not weights:
            if directory.is_dir() and any(directory.glob("*.gguf")):
                raise UnsupportedFeatureError(
                    "disk KV does not support GGUF checkpoints yet",
                    context={"features": ("disk_kv", "gguf")},
                )
            raise ValueError("disk KV requires a local safetensors checkpoint")
        for path in weights:
            if verify_weights == "full":
                namespace.update(path.name.encode())
                with path.open("rb") as stream:
                    namespace.update(hashlib.file_digest(stream, "sha256").digest())
            else:
                _hash_safetensors_fast(path, namespace)
        self._namespace = namespace.digest()

        self._lock = threading.Lock()
        # key -> (bytes | _StagedBuffer, cuda_event | None, nbytes) for read-your-writes.
        self._pending: dict[bytes, tuple[Any, Any, int]] = {}
        self._pending_bytes = 0
        self._reserved: set[bytes] = set()
        self._reserved_bytes = 0
        self._staging_pool: dict[int, deque[tuple[Tensor, Any]]] = {}
        self._staging_pool_bytes = 0
        self._staging_pool_count = 0
        self._d2h_streams: dict[int, Any] = {}
        self._queue: queue.Queue[tuple[bytes, Any, Any, int, bytes] | None] = queue.Queue()
        self._closed = False

        self._writes_queued = 0
        self._writes_completed = 0
        self._writes_dropped = 0
        self._write_errors = 0
        self._read_hits_pending = 0
        self._read_hits_disk = 0
        self._read_misses = 0
        self._bytes_read = 0
        self._read_ms_total = 0.0
        self._cost_gate_skips = 0
        self._ewma_ssd_read_bps = _DEFAULT_SSD_READ_BPS
        self._ewma_h2d_bps = _DEFAULT_H2D_BPS
        self._ewma_prefill_tps: float | None = None

        self._reader: ThreadPoolExecutor | None = None
        self._prefetch_cache: OrderedDict[bytes, bytes] = OrderedDict()
        self._prefetch_bytes = 0
        self._max_prefetch_bytes = self._max_pending_bytes
        self._inflight_reads: dict[bytes, Future[bytes | None]] = {}

        self._worker: threading.Thread | None = None
        if self._async_writes:
            self._worker = threading.Thread(
                target=self._worker_loop,
                name="ayaka-disk-kv",
                daemon=True,
            )
            self._worker.start()

    @property
    def max_prefetch_bytes(self) -> int:
        """Maximum bytes retained in the background prefetch cache."""
        return self._max_prefetch_bytes

    def _key(self, digest: bytes) -> bytes:
        return hashlib.blake2b(self._namespace + digest, digest_size=16).digest()

    def _d2h_stream(self, device: Any) -> Any:
        torch = require_torch(capability="disk_kv")
        idx = int(device.index or 0)
        stream = self._d2h_streams.get(idx)
        if stream is None:
            stream = torch.cuda.Stream(device=device)
            self._d2h_streams[idx] = stream
        return stream

    @staticmethod
    def _validate_tenant(tenant: bytes) -> None:
        if tenant and len(tenant) != 16:
            raise ValueError("a quota identity must contain 16 bytes")

    def _acquire_staging_buffer(self, total_bytes: int) -> Tensor:
        torch = require_torch(capability="disk_kv")
        ready: Tensor | None = None
        pending_pair: tuple[Tensor, Any] | None = None
        with self._lock:
            bucket = self._staging_pool.get(total_bytes)
            if bucket:
                for idx, (buf, ev) in enumerate(bucket):
                    if ev is None or ev.query():
                        del bucket[idx]
                        self._staging_pool_count -= 1
                        self._staging_pool_bytes -= total_bytes
                        if not bucket:
                            del self._staging_pool[total_bytes]
                        ready = buf
                        break
                else:
                    pending_pair = bucket.popleft()
                    self._staging_pool_count -= 1
                    self._staging_pool_bytes -= total_bytes
                    if not bucket:
                        del self._staging_pool[total_bytes]
        if ready is not None:
            return ready
        if pending_pair is not None:
            buf, ev = pending_pair
            if ev is not None:
                ev.synchronize()
            return buf
        return torch.empty(total_bytes, dtype=torch.uint8, pin_memory=True)

    def _return_staging_buffer_locked(self, buf: Tensor, event: Any) -> None:
        nbytes = int(buf.numel()) * int(buf.element_size())
        if (
            self._closed
            or self._staging_pool_count >= _MAX_STAGING_BUFFERS
            or self._staging_pool_bytes + nbytes > self._max_pending_bytes
        ):
            return
        self._staging_pool.setdefault(nbytes, deque()).append((buf, event))
        self._staging_pool_count += 1
        self._staging_pool_bytes += nbytes

    def _release_staged_ref(self, buf: _StagedBuffer, event: Any) -> None:
        with self._lock:
            buf.refs -= 1
            if buf.refs == 0:
                self._return_staging_buffer_locked(buf.tensor, event)

    @staticmethod
    def _materialize_bytes(data: Any, event: Any) -> bytes:
        if event is not None:
            event.synchronize()
        if isinstance(data, _StagedBuffer):
            return bytes(data.tensor.numpy().tobytes())
        if isinstance(data, (bytes, bytearray)):
            return bytes(data)
        return bytes(data.numpy().tobytes())

    def _worker_loop(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                self._queue.task_done()
                return
            key, data, event, nbytes, tenant = item
            try:
                raw = self._materialize_bytes(data, event)
                wrote = self.store.put_block(key, key + raw, tenant=tenant)
                with self._lock:
                    self._writes_completed += int(wrote)
                    self._writes_dropped += int(not wrote)
            except (OSError, RuntimeError) as exc:
                with self._lock:
                    self._write_errors += 1
                _LOG.warning("disk KV async write failed (%s)", exc)
            finally:
                with self._lock:
                    if key in self._pending:
                        del self._pending[key]
                        self._pending_bytes = max(0, self._pending_bytes - nbytes)
                if isinstance(data, _StagedBuffer):
                    if event is not None:
                        with contextlib.suppress(RuntimeError):
                            if not event.query():
                                event.synchronize()
                    self._release_staged_ref(data, event)
                self._queue.task_done()

    def _enqueue_or_write(
        self, key: bytes, data: Any, event: Any, nbytes: int, tenant: bytes
    ) -> bool:
        self._validate_tenant(tenant)
        if not self._async_writes:
            with self._lock:
                if self._closed:
                    return False
            try:
                raw = self._materialize_bytes(data, event)
                wrote = self.store.put_block(key, key + raw, tenant=tenant)
                with self._lock:
                    if self._closed:
                        return False
                    self._writes_queued += 1
                    self._writes_completed += int(wrote)
                    self._writes_dropped += int(not wrote)
                return wrote
            except OSError as exc:
                with self._lock:
                    if not self._closed:
                        self._write_errors += 1
                _LOG.warning("disk KV write failed (%s)", exc)
                return False

        with self._lock:
            if self._closed:
                return False
            if key in self._pending or key in self._reserved or self.store.contains_block(key):
                return False
            if (
                len(self._pending) + len(self._reserved) >= self._max_pending_writes
                or self._pending_bytes + self._reserved_bytes + nbytes > self._max_pending_bytes
            ):
                self._writes_dropped += 1
                return False
            self._pending[key] = (data, event, nbytes)
            self._pending_bytes += nbytes
            self._writes_queued += 1
            self._queue.put((key, data, event, nbytes, tenant))
            return True

    def write(self, digest: bytes, blocks: tuple[Tensor, Tensor], *, tenant: bytes = b"") -> None:
        """Snapshot ``blocks`` to SSD asynchronously (or synchronously if disabled)."""
        self._validate_tenant(tenant)
        torch = require_torch(capability="disk_kv")
        key = self._key(digest)
        with self._lock:
            if (
                self._closed
                or key in self._pending
                or key in self._reserved
                or self.store.contains_block(key)
            ):
                return
        total_bytes = sum(int(t.numel()) * int(t.element_size()) for t in blocks)
        if total_bytes <= 0:
            return
        if self._async_writes and blocks[0].device.type == "cuda":
            with self._lock:
                if (
                    self._closed
                    or key in self._pending
                    or key in self._reserved
                    or self.store.contains_block(key)
                ):
                    return
                if (
                    len(self._pending) + len(self._reserved) >= self._max_pending_writes
                    or self._pending_bytes + self._reserved_bytes + total_bytes
                    > self._max_pending_bytes
                ):
                    self._writes_dropped += 1
                    return
                self._reserved.add(key)
                self._reserved_bytes += total_bytes

            staged: Tensor | None = None
            stream: Any = None
            event: Any = None
            d2h_started = False
            committed = False
            try:
                device = blocks[0].device
                stream = self._d2h_stream(device)
                current = torch.cuda.current_stream(device)
                staged = self._acquire_staging_buffer(total_bytes)
                stream.wait_stream(current)
                with torch.cuda.stream(stream):
                    flats: list[Tensor] = []
                    for tensor in blocks:
                        flat = tensor.detach().contiguous()
                        if flat.data_ptr() == tensor.data_ptr():
                            flat = flat.clone()
                        flat.record_stream(stream)
                        flats.append(flat)
                    # Only order the main stream after reading source KV tensors, not D2H.
                    d2d_event = stream.record_event()
                    current.wait_event(d2d_event)
                    d2h_started = True
                    offset = 0
                    for flat in flats:
                        u8 = flat.view(torch.uint8).reshape(-1)
                        u8.record_stream(stream)
                        size = int(u8.numel())
                        staged[offset : offset + size].copy_(u8, non_blocking=True)
                        offset += size
                    event = stream.record_event()

                buf = _StagedBuffer(tensor=staged, event=event, refs=1)
                with self._lock:
                    self._reserved.discard(key)
                    self._reserved_bytes = max(0, self._reserved_bytes - total_bytes)
                    if not self._closed:
                        self._pending[key] = (buf, event, total_bytes)
                        self._pending_bytes += total_bytes
                        self._writes_queued += 1
                        self._queue.put((key, buf, event, total_bytes, tenant))
                        committed = True
            finally:
                if not committed:
                    with self._lock:
                        self._reserved.discard(key)
                        self._reserved_bytes = max(0, self._reserved_bytes - total_bytes)
                    synced = True
                    if event is not None:
                        try:
                            event.synchronize()
                        except RuntimeError:
                            synced = False
                    elif d2h_started and stream is not None:
                        try:
                            stream.synchronize()
                        except RuntimeError:
                            synced = False
                    if staged is not None and synced:
                        with self._lock:
                            self._return_staging_buffer_locked(staged, None)
            return

        parts = [t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes() for t in blocks]
        payload = b"".join(parts)
        self._enqueue_or_write(key, payload, None, len(payload), tenant)

    def write_raw(self, digest: bytes, payload: bytes, *, tenant: bytes = b"") -> None:
        """Persist an already-serialized byte payload (e.g. manifest or sealed slab)."""
        self._validate_tenant(tenant)
        with self._lock:
            if self._closed:
                return
        key = self._key(digest)
        self._enqueue_or_write(key, bytes(payload), None, len(payload), tenant)

    def _ensure_reader(self) -> ThreadPoolExecutor:
        if self._reader is None:
            self._reader = ThreadPoolExecutor(max_workers=2, thread_name_prefix="ayaka-disk-read")
        return self._reader

    def _read_from_store(self, key: bytes) -> bytes | None:
        t0 = time.perf_counter()
        try:
            record = self.store.get_block(key)
        except OSError as exc:
            _LOG.warning("disk KV read failed (%s)", exc)
            with self._lock:
                self._read_misses += 1
            return None
        elapsed = max(time.perf_counter() - t0, 1e-6)
        if record is None or not record.startswith(key):
            with self._lock:
                self._read_misses += 1
            return None
        payload = record[len(key) :]
        with self._lock:
            self._read_ms_total += elapsed * 1000.0
            if len(payload) >= 32 * 1024:
                inst_bps = len(payload) / elapsed
                self._ewma_ssd_read_bps = 0.7 * self._ewma_ssd_read_bps + 0.3 * inst_bps
        return payload

    def _store_prefetched(self, key: bytes, payload: bytes | None) -> bytes | None:
        with self._lock:
            self._inflight_reads.pop(key, None)
            if payload is None or self._closed:
                return payload
            size = len(payload)
            if size > self._max_prefetch_bytes:
                return payload
            old = self._prefetch_cache.pop(key, None)
            if old is not None:
                self._prefetch_bytes = max(0, self._prefetch_bytes - len(old))
            while self._prefetch_cache and self._prefetch_bytes + size > self._max_prefetch_bytes:
                _, evicted = self._prefetch_cache.popitem(last=False)
                self._prefetch_bytes = max(0, self._prefetch_bytes - len(evicted))
            self._prefetch_cache[key] = payload
            self._prefetch_bytes += size
        return payload

    def _prefetch_task(self, key: bytes) -> bytes | None:
        payload = self._read_from_store(key)
        return self._store_prefetched(key, payload)

    def prefetch(self, digests: Sequence[bytes]) -> bool:
        """Queue missing on-disk reads on a background pool; return True once ready."""
        if not digests:
            return True
        with self._lock:
            if self._closed:
                return True
        ready = True
        to_submit: list[bytes] = []
        for digest in digests:
            key = self._key(digest)
            with self._lock:
                if self._closed:
                    return True
                if key in self._pending:
                    continue
                if key in self._prefetch_cache:
                    self._prefetch_cache.move_to_end(key)
                    continue
                if key in self._inflight_reads:
                    ready = False
                    continue
                if self._prefetch_bytes >= self._max_prefetch_bytes and to_submit:
                    break
            if self.store.contains_block(key):
                to_submit.append(key)
                ready = False
        if not to_submit:
            return ready
        with self._lock:
            if self._closed:
                return True
            reader = self._ensure_reader()
            for key in to_submit:
                if key in self._prefetch_cache or key in self._inflight_reads:
                    continue
                if key in self._pending:
                    continue
                fut = reader.submit(self._prefetch_task, key)
                self._inflight_reads[key] = fut
                ready = False
        return ready

    def read(self, digest: bytes) -> bytes | None:
        """Check prefetch cache, in-flight read, pending queue, then CRC/key on SSD."""
        key = self._key(digest)
        with self._lock:
            prefetched = self._prefetch_cache.pop(key, None)
            if prefetched is not None:
                self._prefetch_bytes = max(0, self._prefetch_bytes - len(prefetched))
                self._read_hits_disk += 1
                self._bytes_read += len(prefetched)
                return prefetched
            inflight = self._inflight_reads.get(key)
        if inflight is not None:
            raw = inflight.result()
            with self._lock:
                popped = self._prefetch_cache.pop(key, None)
                if popped is not None:
                    self._prefetch_bytes = max(0, self._prefetch_bytes - len(popped))
                    raw = popped
                if raw is not None:
                    self._read_hits_disk += 1
                    self._bytes_read += len(raw)
                return raw

        with self._lock:
            pending = self._pending.get(key)
            if pending is not None and isinstance(pending[0], _StagedBuffer):
                pending[0].refs += 1
        if pending is not None:
            data, event, _ = pending
            try:
                raw = self._materialize_bytes(data, event)
            finally:
                if isinstance(data, _StagedBuffer):
                    self._release_staged_ref(data, event)
            with self._lock:
                self._read_hits_pending += 1
                self._bytes_read += len(raw)
            return raw

        payload = self._read_from_store(key)
        if payload is not None:
            with self._lock:
                self._read_hits_disk += 1
                self._bytes_read += len(payload)
        return payload

    def read_raw(self, digest: bytes) -> bytes | None:
        """Alias for reading serialized byte records from the same namespaced store."""
        return self.read(digest)

    def has(self, digest: bytes) -> bool:
        """Return True if ``digest`` is queued in flight or currently indexed on disk."""
        key = self._key(digest)
        with self._lock:
            if key in self._pending:
                return True
        return self.store.contains_block(key)

    def write_state(self, digest: bytes, payload: bytes) -> bool:
        """Persist a verified GDN recurrent state checkpoint keyed by ``digest``."""
        key = self._key(digest)
        with self._lock:
            if self._closed:
                return False
        if self.store.contains_state(key):
            return False
        try:
            wrote = self.store.put_state(key, key + bytes(payload))
        except OSError as exc:
            with self._lock:
                self._write_errors += 1
            _LOG.warning("disk GDN state write failed (%s)", exc)
            return False
        with self._lock:
            self._writes_queued += 1
            self._writes_completed += int(wrote)
            self._writes_dropped += int(not wrote)
        return wrote

    def read_state(self, digest: bytes) -> bytes | None:
        """Load a namespaced GDN recurrent state checkpoint, verifying embedded key."""
        key = self._key(digest)
        t0 = time.perf_counter()
        try:
            record = self.store.get_state(key)
        except OSError as exc:
            _LOG.warning("disk GDN state read failed (%s)", exc)
            with self._lock:
                self._read_misses += 1
            return None
        elapsed = max(time.perf_counter() - t0, 1e-6)
        if record is None or not record.startswith(key):
            with self._lock:
                self._read_misses += 1
            return None
        payload = record[len(key) :]
        with self._lock:
            self._read_hits_disk += 1
            self._bytes_read += len(payload)
            self._read_ms_total += elapsed * 1000.0
        return payload

    def has_state(self, digest: bytes) -> bool:
        """Return True if a GDN state checkpoint for ``digest`` is indexed on disk."""
        return self.store.contains_state(self._key(digest))

    def record_prefill_rate(self, num_tokens: int, elapsed_seconds: float) -> None:
        """Calibrate observed cold prefill throughput for the ``T_resume < T_cold`` gate."""
        if num_tokens < 64 or elapsed_seconds <= 1e-4:
            return
        tps = num_tokens / elapsed_seconds
        with self._lock:
            if self._ewma_prefill_tps is None:
                self._ewma_prefill_tps = tps
            else:
                self._ewma_prefill_tps = 0.7 * self._ewma_prefill_tps + 0.3 * tps

    def will_restore(
        self,
        num_blocks: int,
        bytes_per_block: int,
        block_size: int,
    ) -> bool:
        """Pure cost check: True when estimated SSD+H2D restore beats cold prefill."""
        if num_blocks <= 0 or bytes_per_block <= 0 or block_size <= 0:
            return False
        with self._lock:
            prefill_tps = self._ewma_prefill_tps
            ssd_bps = self._ewma_ssd_read_bps
            h2d_bps = self._ewma_h2d_bps
        if prefill_tps is None:
            return True
        total_bytes = num_blocks * bytes_per_block
        est_resume_s = (total_bytes / max(ssd_bps, 1e6)) + (total_bytes / max(h2d_bps, 1e6))
        est_cold_s = (num_blocks * block_size) / max(prefill_tps, 1.0)
        return est_resume_s < self._cost_ratio * est_cold_s

    def should_restore(
        self,
        num_blocks: int,
        bytes_per_block: int,
        block_size: int,
    ) -> bool:
        """Return True when estimated SSD+H2D restore beats cold prefill (T_resume < T_cold)."""
        if num_blocks <= 0 or bytes_per_block <= 0 or block_size <= 0:
            return False
        if self.will_restore(num_blocks, bytes_per_block, block_size):
            return True
        with self._lock:
            self._cost_gate_skips += 1
        return False

    def flush(self) -> None:
        """Wait for all queued background SSD writes to complete."""
        if self._worker is not None:
            self._queue.join()

    def close(self) -> None:
        """Drain queued writes, stop the background writer thread, and release store locks."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
        if self._worker is not None:
            self._queue.put(None)
            self._worker.join()
            self._worker = None
        if self._reader is not None:
            self._reader.shutdown(wait=True, cancel_futures=True)
            self._reader = None
        with self._lock:
            self._inflight_reads.clear()
            self._prefetch_cache.clear()
            self._prefetch_bytes = 0
            self._staging_pool.clear()
            self._staging_pool_bytes = 0
            self._staging_pool_count = 0
        self.store.close()

    def stats(self) -> DiskPrefixStats:
        """Return a consistent telemetry snapshot of async SSD writes and cost gating."""
        with self._lock:
            return DiskPrefixStats(
                writes_queued=self._writes_queued,
                writes_completed=self._writes_completed,
                writes_dropped=self._writes_dropped,
                write_errors=self._write_errors,
                pending_writes=len(self._pending) + len(self._reserved),
                pending_bytes=self._pending_bytes + self._reserved_bytes,
                read_hits_pending=self._read_hits_pending,
                read_hits_disk=self._read_hits_disk,
                read_misses=self._read_misses,
                bytes_read=self._bytes_read,
                read_ms_total=self._read_ms_total,
                cost_gate_skips=self._cost_gate_skips,
                ewma_ssd_read_bps=self._ewma_ssd_read_bps,
                ewma_prefill_tok_per_sec=self._ewma_prefill_tps,
            )

    def restore(self, payload: bytes, blocks: tuple[Tensor, Tensor]) -> bool:
        """Validate both lengths before changing either destination. Never deserialize objects."""
        torch = require_torch(capability="disk_kv")
        if len(payload) != sum(int(t.numel()) * int(t.element_size()) for t in blocks):
            return False
        began = time.perf_counter()
        data = torch.frombuffer(bytearray(payload), dtype=torch.uint8)
        start = 0
        for tensor in blocks:
            end = start + int(tensor.numel()) * int(tensor.element_size())
            tensor.copy_(data[start:end].view(tensor.dtype).reshape(tensor.shape))
            start = end
        # Copies from pageable memory return when they are done, so this is their real cost. It is
        # far above what the link needs: a block is spread over the layers of the pool.
        if len(payload) >= 32 * 1024:
            rate = len(payload) / max(time.perf_counter() - began, 1e-6)
            with self._lock:
                self._ewma_h2d_bps = 0.7 * self._ewma_h2d_bps + 0.3 * rate
        return True

    def restore_batch(
        self,
        payloads: Sequence[bytes],
        targets: Sequence[tuple[Tensor, Tensor]],
    ) -> int:
        """Restore a contiguous run of blocks via pooled pinned buffers and async H2D."""
        if not payloads:
            return 0
        if len(payloads) != len(targets):
            raise ValueError("payloads and targets must have the same length")
        torch = require_torch(capability="disk_kv")
        device = targets[0][0].device
        if device.type != "cuda":
            restored = 0
            for payload, blocks in zip(payloads, targets, strict=True):
                if not self.restore(payload, blocks):
                    break
                restored += 1
            return restored

        began = time.perf_counter()
        stream = torch.cuda.current_stream(device)
        restored = 0
        total_bytes_done = 0
        last_event: Any = None
        staged_pairs: list[tuple[Tensor, Any]] = []
        try:
            for payload, blocks in zip(payloads, targets, strict=True):
                expected = sum(int(t.numel()) * int(t.element_size()) for t in blocks)
                if len(payload) != expected:
                    break
                staged = self._acquire_staging_buffer(expected)
                mv = memoryview(staged.numpy())[:expected]
                mv[:] = payload
                del mv
                start = 0
                for tensor in blocks:
                    end = start + int(tensor.numel()) * int(tensor.element_size())
                    tensor.copy_(
                        staged[start:end].view(tensor.dtype).reshape(tensor.shape),
                        non_blocking=True,
                    )
                    start = end
                ev = stream.record_event()
                staged_pairs.append((staged, ev))
                last_event = ev
                restored += 1
                total_bytes_done += expected
        finally:
            if last_event is not None:
                last_event.synchronize()
            with self._lock:
                for staged, ev in staged_pairs:
                    self._return_staging_buffer_locked(staged, ev)
        if total_bytes_done >= 32 * 1024:
            rate = total_bytes_done / max(time.perf_counter() - began, 1e-6)
            with self._lock:
                self._ewma_h2d_bps = 0.7 * self._ewma_h2d_bps + 0.3 * rate
        return restored
