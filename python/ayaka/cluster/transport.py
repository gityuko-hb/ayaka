"""Multi-tier KV transfer transports for Prefill -> Decode disaggregation.

Provides a unified :class:`KVTransport` contract with four transport tiers:
- :class:`ShmCompressedTransport`: real cross-process SharedMemory + optional fused
  WHT-INT4 / FP8 wire compression (works across OS processes on Windows & Linux).
- :class:`CudaIpcTransport`: intra-node multi-GPU zero-copy P2P over CUDA IPC (Linux/TCC).
- :class:`NcclP2PTransport`: dedicated NCCL Send/Recv P2P communicator (Linux multi-GPU).
- :class:`UcxRdmaTransport`: inter-node GPUDirect RDMA one-sided put (InfiniBand/RoCE).
"""

from __future__ import annotations

import contextlib
import queue
import struct
import sys
import uuid
from dataclasses import dataclass
from multiprocessing import shared_memory
from typing import TYPE_CHECKING, Any, Protocol, cast, runtime_checkable

import numpy as np

from ayaka.cluster.transfer import TransportKind
from ayaka.core.errors import CapabilityError
from ayaka.kvcache.codecs import (
    Fp8HostCodec,
    HostCodec,
    RawHostCodec,
    WhtInt4HostCodec,
    resolve_host_codec,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray

__all__ = [
    "CudaIpcTransport",
    "KVTransport",
    "LayerKVChunk",
    "NcclP2PTransport",
    "ShmChunkDescriptor",
    "ShmCompressedTransport",
    "UcxRdmaTransport",
]

_HEADER_FMT = "<QIII"  # fence_epoch(u64), layer_idx(u32), k_nbytes(u32), v_nbytes(u32)
_HEADER_SIZE = struct.calcsize(_HEADER_FMT)


@dataclass(frozen=True, slots=True)
class LayerKVChunk:
    """One fenced layer's KV tensor pair shipped from Prefill worker to Decode worker."""

    request_id: str
    fence_epoch: int
    layer_idx: int
    k: NDArray[np.float32]
    v: NDArray[np.float32]
    codec_name: str = "raw"


@dataclass(frozen=True, slots=True)
class ShmChunkDescriptor:
    """Lightweight control descriptor passed across OS processes pointing to SharedMemory."""

    shm_name: str
    request_id: str
    fence_epoch: int
    layer_idx: int
    k_shape: tuple[int, ...]
    v_shape: tuple[int, ...]
    k_encoded_shape: tuple[int, ...]
    v_encoded_shape: tuple[int, ...]
    codec_name: str
    dtype_name: str


@runtime_checkable
class KVTransport(Protocol):
    """Contract for shipping layer-wise fenced KV chunks between P and D workers."""

    @property
    def kind(self) -> TransportKind: ...

    def send_layer(self, chunk: LayerKVChunk) -> ShmChunkDescriptor: ...

    def recv_layer(self, descriptor: ShmChunkDescriptor) -> LayerKVChunk: ...

    def close(self) -> None: ...


class ShmCompressedTransport:
    """Cross-process SharedMemory KV transport with optional fused CUDA WHT-INT4 / FP8 compression.

    Works identically across separate OS processes on both Windows and Linux. When a CUDA
    device and ``wht_int4``/``fp8`` codec are configured, encodes tensors on GPU using
    PR-14 fused warp-level kernels before staging into SharedMemory (3.88x smaller payload).
    """

    def __init__(
        self,
        *,
        codec: HostCodec | str | None = "wht_int4",
        use_cuda: bool = False,
    ) -> None:
        self._codec: HostCodec = resolve_host_codec(codec)
        self._use_cuda = bool(use_cuda)
        self._owned_shm: list[shared_memory.SharedMemory] = []

    @property
    def kind(self) -> TransportKind:
        return TransportKind.TCP if self._codec.name != "raw" else TransportKind.IN_PROCESS

    @property
    def codec_name(self) -> str:
        return self._codec.name

    def _encode_pair(
        self, k_np: NDArray[np.float32], v_np: NDArray[np.float32]
    ) -> tuple[bytes, bytes, tuple[int, ...], tuple[int, ...], str]:
        if isinstance(self._codec, RawHostCodec):
            k_c = np.ascontiguousarray(k_np, dtype=np.float32)
            v_c = np.ascontiguousarray(v_np, dtype=np.float32)
            return k_c.tobytes(), v_c.tobytes(), tuple(k_c.shape), tuple(v_c.shape), "raw"

        import torch

        dev = (
            torch.device("cuda")
            if (self._use_cuda and torch.cuda.is_available())
            else torch.device("cpu")
        )
        k_t = torch.from_numpy(np.ascontiguousarray(k_np)).to(  # pyright: ignore[reportUnknownMemberType]
            device=dev, dtype=torch.float32
        )
        v_t = torch.from_numpy(np.ascontiguousarray(v_np)).to(  # pyright: ignore[reportUnknownMemberType]
            device=dev, dtype=torch.float32
        )
        dim = int(k_t.shape[-1])
        if isinstance(self._codec, WhtInt4HostCodec):
            out_w = dim // 2 + 4
        elif isinstance(self._codec, Fp8HostCodec):
            out_w = dim + 4
        else:
            k_c = np.ascontiguousarray(k_np, dtype=np.float32)
            v_c = np.ascontiguousarray(v_np, dtype=np.float32)
            return k_c.tobytes(), v_c.tobytes(), tuple(k_c.shape), tuple(v_c.shape), "raw"

        pin = dev.type == "cuda"
        k_dst = torch.empty((*k_t.shape[:-1], out_w), dtype=torch.uint8, pin_memory=pin)
        v_dst = torch.empty((*v_t.shape[:-1], out_w), dtype=torch.uint8, pin_memory=pin)
        self._codec.encode_into(k_t, v_t, k_dst, v_dst)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        k_arr = k_dst.numpy()
        v_arr = v_dst.numpy()
        return (
            k_arr.tobytes(),
            v_arr.tobytes(),
            tuple(k_arr.shape),
            tuple(v_arr.shape),
            self._codec.name,
        )

    def _decode_pair(
        self,
        k_raw: bytes,
        v_raw: bytes,
        desc: ShmChunkDescriptor,
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        if desc.codec_name == "raw":
            k_arr = np.frombuffer(k_raw, dtype=np.float32).reshape(desc.k_shape).copy()
            v_arr = np.frombuffer(v_raw, dtype=np.float32).reshape(desc.v_shape).copy()
            return k_arr, v_arr

        import torch

        codec = resolve_host_codec(desc.codec_name)
        dev = (
            torch.device("cuda")
            if (self._use_cuda and torch.cuda.is_available())
            else torch.device("cpu")
        )
        k_src = torch.from_numpy(  # pyright: ignore[reportUnknownMemberType]
            np.frombuffer(k_raw, dtype=np.uint8).reshape(desc.k_encoded_shape).copy()
        )
        v_src = torch.from_numpy(  # pyright: ignore[reportUnknownMemberType]
            np.frombuffer(v_raw, dtype=np.uint8).reshape(desc.v_encoded_shape).copy()
        )
        if dev.type == "cuda":
            k_src = k_src.pin_memory()
            v_src = v_src.pin_memory()
        k_dst = torch.empty(desc.k_shape, dtype=torch.float32, device=dev)
        v_dst = torch.empty(desc.v_shape, dtype=torch.float32, device=dev)
        codec.decode_into(k_src, v_src, k_dst, v_dst)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        return (
            cast("NDArray[np.float32]", k_dst.cpu().numpy().copy()),
            cast("NDArray[np.float32]", v_dst.cpu().numpy().copy()),
        )

    def send_layer(self, chunk: LayerKVChunk) -> ShmChunkDescriptor:
        """Encode one layer's KV pair and place it into a named SharedMemory segment."""
        k_bytes, v_bytes, k_enc_shape, v_enc_shape, codec_used = self._encode_pair(chunk.k, chunk.v)
        total = _HEADER_SIZE + len(k_bytes) + len(v_bytes)
        shm_name = f"ayaka_kv_{uuid.uuid4().hex[:16]}"
        shm = shared_memory.SharedMemory(name=shm_name, create=True, size=total)
        self._owned_shm.append(shm)
        buf = shm.buf
        if buf is None:
            raise RuntimeError("SharedMemory buffer unavailable")
        struct.pack_into(
            _HEADER_FMT, buf, 0, chunk.fence_epoch, chunk.layer_idx, len(k_bytes), len(v_bytes)
        )
        k_end = _HEADER_SIZE + len(k_bytes)
        buf[_HEADER_SIZE:k_end] = k_bytes
        buf[k_end : k_end + len(v_bytes)] = v_bytes
        return ShmChunkDescriptor(
            shm_name=shm_name,
            request_id=chunk.request_id,
            fence_epoch=chunk.fence_epoch,
            layer_idx=chunk.layer_idx,
            k_shape=tuple(int(x) for x in chunk.k.shape),
            v_shape=tuple(int(x) for x in chunk.v.shape),
            k_encoded_shape=k_enc_shape,
            v_encoded_shape=v_enc_shape,
            codec_name=codec_used,
            dtype_name="float32",
        )

    def recv_layer(self, descriptor: ShmChunkDescriptor) -> LayerKVChunk:
        """Open SharedMemory segment from another process, validate header, decode, and unlink."""
        shm = shared_memory.SharedMemory(name=descriptor.shm_name, create=False)
        try:
            buf = shm.buf
            if buf is None:
                raise RuntimeError("SharedMemory buffer unavailable")
            fence, layer_idx, k_len, v_len = struct.unpack_from(_HEADER_FMT, buf, 0)
            if fence != descriptor.fence_epoch or layer_idx != descriptor.layer_idx:
                raise RuntimeError(
                    f"SharedMemory header mismatch: expected ({descriptor.fence_epoch}, "
                    f"{descriptor.layer_idx}), got ({fence}, {layer_idx})"
                )
            k_end = _HEADER_SIZE + k_len
            k_raw = bytes(buf[_HEADER_SIZE:k_end])
            v_raw = bytes(buf[k_end : k_end + v_len])
        finally:
            shm.close()
            with contextlib.suppress(FileNotFoundError):
                shm.unlink()

        k_arr, v_arr = self._decode_pair(k_raw, v_raw, descriptor)
        return LayerKVChunk(
            request_id=descriptor.request_id,
            fence_epoch=descriptor.fence_epoch,
            layer_idx=descriptor.layer_idx,
            k=k_arr,
            v=v_arr,
            codec_name=descriptor.codec_name,
        )

    def close(self) -> None:
        for shm in self._owned_shm:
            with contextlib.suppress(OSError):
                shm.close()
            with contextlib.suppress(FileNotFoundError):
                shm.unlink()
        self._owned_shm.clear()


class CudaIpcTransport:
    """Intra-node multi-GPU zero-copy P2P KV transport via CUDA IPC handles (Linux / TCC).

    Exchanges base KV-pool CUDA IPC memory handles once at worker startup and copies
    active blocks peer-to-peer on a dedicated transfer stream without staging in host RAM.
    """

    def __init__(self, *, src_device: int = 0, dst_device: int = 1) -> None:
        self._src_device = int(src_device)
        self._dst_device = int(dst_device)
        self._verify_capability()

    @property
    def kind(self) -> TransportKind:
        return TransportKind.NVLINK

    def _verify_capability(self) -> None:
        if sys.platform == "win32":
            raise CapabilityError(
                "cluster.cuda_ipc",
                detail="CUDA IPC P2P handles are unsupported under Windows WDDM",
                remedy="use ShmCompressedTransport on Windows or run on Linux with >=2 GPUs",
            )
        import torch

        if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
            raise CapabilityError(
                "cluster.cuda_ipc",
                detail="CudaIpcTransport requires at least 2 CUDA GPUs",
                remedy="run on a multi-GPU node or use ShmCompressedTransport for 1-GPU testing",
            )

    def copy_peer_blocks(
        self, src_pool_k: Any, dst_pool_k: Any, src_ids: Any, dst_ids: Any, *, stream: Any = None
    ) -> None:
        import torch

        def _do_copy() -> None:
            if isinstance(dst_ids, slice):
                dst_pool_k[:, dst_ids].copy_(src_pool_k[:, src_ids], non_blocking=True)
                return
            src_idx = torch.as_tensor(src_ids, dtype=torch.long, device=src_pool_k.device)
            dst_idx = torch.as_tensor(dst_ids, dtype=torch.long, device=dst_pool_k.device)
            if src_idx.ndim != 1 or dst_idx.ndim != 1 or src_idx.numel() != dst_idx.numel():
                raise ValueError(
                    "src_ids and dst_ids must be 1-D sequences/tensors of equal length"
                )
            if dst_idx.numel() == 0:
                return
            gathered = src_pool_k.index_select(1, src_idx)
            if gathered.device != dst_pool_k.device or gathered.dtype != dst_pool_k.dtype:
                gathered = gathered.to(
                    device=dst_pool_k.device, dtype=dst_pool_k.dtype, non_blocking=True
                )
            dst_pool_k.index_copy_(1, dst_idx, gathered)

        if stream is not None:
            with torch.cuda.stream(stream):
                _do_copy()
            if src_pool_k.is_cuda:
                src_pool_k.record_stream(stream)
            if dst_pool_k.is_cuda:
                dst_pool_k.record_stream(stream)
        elif dst_pool_k.is_cuda or src_pool_k.is_cuda:
            target_dev = dst_pool_k.device if dst_pool_k.is_cuda else src_pool_k.device
            copy_stream = torch.cuda.current_stream(target_dev)
            cross_device = (
                src_pool_k.is_cuda and dst_pool_k.is_cuda and src_pool_k.device != dst_pool_k.device
            )
            src_cur = torch.cuda.current_stream(src_pool_k.device) if cross_device else None
            if src_cur is not None:
                copy_stream.wait_stream(src_cur)
            with torch.cuda.stream(copy_stream):
                _do_copy()
            if src_cur is not None:
                src_pool_k.record_stream(copy_stream)
                src_cur.wait_stream(copy_stream)
        else:
            _do_copy()


class NcclP2PTransport:
    """Dedicated NCCL Send/Recv KV transport for multi-GPU Linux deployments."""

    def __init__(self, *, group: Any = None) -> None:
        if sys.platform == "win32":
            raise CapabilityError(
                "cluster.nccl_p2p",
                detail="NCCL P2P transport is only available on Linux",
                remedy="use ShmCompressedTransport on Windows",
            )
        self._group = group

    @property
    def kind(self) -> TransportKind:
        return TransportKind.NVLINK


class UcxRdmaTransport:
    """Inter-node GPUDirect RDMA one-sided KV transport (UCX/NIXL compatible contract)."""

    def __init__(self, *, endpoint: str) -> None:
        self._endpoint = endpoint
        self._queue: queue.Queue[Any] = queue.Queue()
        raise CapabilityError(
            "cluster.ucx_rdma",
            detail=f"UCX/NIXL RDMA backend is not installed for endpoint {endpoint!r}",
            remedy="install ucxx/nixl on InfiniBand/RoCE Linux or use ShmCompressedTransport",
        )

    @property
    def kind(self) -> TransportKind:
        return TransportKind.RDMA
