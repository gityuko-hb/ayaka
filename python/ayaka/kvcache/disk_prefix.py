"""Lossless, opt-in async L3 SSD persistence for complete KV blocks and SealKV snapshots."""

from __future__ import annotations

import hashlib
import logging
import queue
import struct
import threading
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from ayaka.utils.torch_utils import require_torch

if TYPE_CHECKING:
    from pathlib import Path

    from torch import Tensor

    from ayaka.kvcache.disk_store import DiskKVStore

__all__ = ["DiskPrefix", "DiskPrefixStats"]

_LOG = logging.getLogger(__name__)
_MAX_SAFETENSORS_HEADER = 64 * 1024 * 1024
_SAMPLE_WINDOW = 64 * 1024
_DEFAULT_SSD_READ_BPS = 1.2e9
_DEFAULT_H2D_BPS = 8.0e9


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


def _hash_safetensors_fast(path: Path, hasher: Any) -> None:
    """Fingerprint a safetensors shard in <1 ms via JSON header + 3 data boundary samples."""
    st = path.stat()
    size = st.st_size
    hasher.update(path.name.encode())
    hasher.update(struct.pack("<QQ", size, st.st_mtime_ns))
    with path.open("rb") as stream:
        raw_len = stream.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"truncated safetensors header in {path.name}")
        (hdr_len,) = struct.unpack("<Q", raw_len)
        if hdr_len == 0 or hdr_len > min(size - 8, _MAX_SAFETENSORS_HEADER):
            raise ValueError(f"invalid safetensors header length {hdr_len} in {path.name}")
        hasher.update(raw_len)
        hasher.update(stream.read(hdr_len))
        data_start = 8 + hdr_len
        data_len = size - data_start
        if data_len <= 3 * _SAMPLE_WINDOW:
            hasher.update(stream.read(data_len))
        else:
            # Sample start, middle, and tail of tensor payload to catch in-place rewrites.
            for offset in (
                data_start,
                data_start + (data_len - _SAMPLE_WINDOW) // 2,
                size - _SAMPLE_WINDOW,
            ):
                stream.seek(offset)
                hasher.update(stream.read(_SAMPLE_WINDOW))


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
        weights = sorted(directory.glob("*.safetensors"))
        if not weights:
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
        # key -> (bytes | Tensor, cuda_event | None, nbytes) for read-your-writes consistency.
        self._pending: dict[bytes, tuple[Any, Any, int]] = {}
        self._pending_bytes = 0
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
        self._ewma_prefill_tps: float | None = None

        self._worker: threading.Thread | None = None
        if self._async_writes:
            self._worker = threading.Thread(
                target=self._worker_loop,
                name="ayaka-disk-kv",
                daemon=True,
            )
            self._worker.start()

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
    def _materialize_bytes(data: Any, event: Any) -> bytes:
        if event is not None:
            event.synchronize()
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
                self._queue.task_done()

    def _enqueue_or_write(
        self, key: bytes, data: Any, event: Any, nbytes: int, tenant: bytes
    ) -> bool:
        if tenant and len(tenant) != 16:
            raise ValueError("a quota identity must contain 16 bytes")
        if not self._async_writes:
            try:
                raw = self._materialize_bytes(data, event)
                wrote = self.store.put_block(key, key + raw, tenant=tenant)
                with self._lock:
                    self._writes_queued += 1
                    self._writes_completed += int(wrote)
                    self._writes_dropped += int(not wrote)
                return wrote
            except OSError as exc:
                with self._lock:
                    self._write_errors += 1
                _LOG.warning("disk KV write failed (%s)", exc)
                return False

        with self._lock:
            if self._closed:
                return False
            if key in self._pending or self.store.contains_block(key):
                return False
            if (
                len(self._pending) >= self._max_pending_writes
                or self._pending_bytes + nbytes > self._max_pending_bytes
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
        torch = require_torch(capability="disk_kv")
        key = self._key(digest)
        with self._lock:
            if self._closed or key in self._pending or self.store.contains_block(key):
                return
        total_bytes = sum(int(t.numel()) * int(t.element_size()) for t in blocks)
        if total_bytes <= 0:
            return
        if self._async_writes and blocks[0].device.type == "cuda":
            with self._lock:
                if (
                    len(self._pending) >= self._max_pending_writes
                    or self._pending_bytes + total_bytes > self._max_pending_bytes
                ):
                    self._writes_dropped += 1
                    return
            device = blocks[0].device
            stream = self._d2h_stream(device)
            current = torch.cuda.current_stream(device)
            stream.wait_stream(current)
            staged = torch.empty(total_bytes, dtype=torch.uint8, pin_memory=True)
            offset = 0
            with torch.cuda.stream(stream):
                for tensor in blocks:
                    flat = tensor.detach().contiguous().view(torch.uint8).reshape(-1)
                    flat.record_stream(stream)
                    size = int(flat.numel())
                    staged[offset : offset + size].copy_(flat, non_blocking=True)
                    offset += size
            event = stream.record_event()
            # Source blocks belong to a reusable pool. record_stream alone cannot
            # prevent the producer from overwriting them before D2H has completed.
            current.wait_event(event)
            self._enqueue_or_write(key, staged, event, total_bytes, tenant)
            return

        parts = [t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes() for t in blocks]
        payload = b"".join(parts)
        self._enqueue_or_write(key, payload, None, len(payload), tenant)

    def write_raw(self, digest: bytes, payload: bytes, *, tenant: bytes = b"") -> None:
        """Persist an already-serialized byte payload (e.g. manifest or sealed slab)."""
        key = self._key(digest)
        self._enqueue_or_write(key, bytes(payload), None, len(payload), tenant)

    def read(self, digest: bytes) -> bytes | None:
        """Check pending queue, then CRC and embedded key on SSD before reserving VRAM."""
        key = self._key(digest)
        with self._lock:
            pending = self._pending.get(key)
        if pending is not None:
            data, event, _ = pending
            raw = self._materialize_bytes(data, event)
            with self._lock:
                self._read_hits_pending += 1
                self._bytes_read += len(raw)
            return raw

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
            self._read_hits_disk += 1
            self._bytes_read += len(payload)
            self._read_ms_total += elapsed * 1000.0
            if len(payload) >= 32 * 1024:
                inst_bps = len(payload) / elapsed
                self._ewma_ssd_read_bps = 0.7 * self._ewma_ssd_read_bps + 0.3 * inst_bps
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

    def should_restore(
        self,
        num_blocks: int,
        bytes_per_block: int,
        block_size: int,
        *,
        h2d_bps: float = _DEFAULT_H2D_BPS,
    ) -> bool:
        """Return True when estimated SSD+H2D restore beats cold prefill (T_resume < T_cold)."""
        if num_blocks <= 0 or bytes_per_block <= 0 or block_size <= 0:
            return False
        with self._lock:
            prefill_tps = self._ewma_prefill_tps
            ssd_bps = self._ewma_ssd_read_bps
        if prefill_tps is None:
            return True
        total_bytes = num_blocks * bytes_per_block
        est_resume_s = (total_bytes / max(ssd_bps, 1e6)) + (total_bytes / max(h2d_bps, 1e6))
        est_cold_s = (num_blocks * block_size) / max(prefill_tps, 1.0)
        if est_resume_s < self._cost_ratio * est_cold_s:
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
        self.store.close()

    def stats(self) -> DiskPrefixStats:
        """Return a consistent telemetry snapshot of async SSD writes and cost gating."""
        with self._lock:
            return DiskPrefixStats(
                writes_queued=self._writes_queued,
                writes_completed=self._writes_completed,
                writes_dropped=self._writes_dropped,
                write_errors=self._write_errors,
                pending_writes=len(self._pending),
                pending_bytes=self._pending_bytes,
                read_hits_pending=self._read_hits_pending,
                read_hits_disk=self._read_hits_disk,
                read_misses=self._read_misses,
                bytes_read=self._bytes_read,
                read_ms_total=self._read_ms_total,
                cost_gate_skips=self._cost_gate_skips,
                ewma_ssd_read_bps=self._ewma_ssd_read_bps,
                ewma_prefill_tok_per_sec=self._ewma_prefill_tps,
            )

    @staticmethod
    def restore(payload: bytes, blocks: tuple[Tensor, Tensor]) -> bool:
        """Validate both lengths before changing either destination. Never deserialize objects."""
        torch = require_torch(capability="disk_kv")
        if len(payload) != sum(int(t.numel()) * int(t.element_size()) for t in blocks):
            return False
        data = torch.frombuffer(bytearray(payload), dtype=torch.uint8)
        start = 0
        for tensor in blocks:
            end = start + int(tensor.numel()) * int(tensor.element_size())
            tensor.copy_(data[start:end].view(tensor.dtype).reshape(tensor.shape))
            start = end
        return True
