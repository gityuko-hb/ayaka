"""Optional cluster datacenter layer: fenced PDMutex, PD disaggregation, L3, and Peer sharing.

Public names are lazily resolved via :func:`~ayaka.utils.lazy_exports.build_lazy_exports` and
this package is never imported by ``ayaka.__init__`` or the Local-first single-node path.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ayaka.utils.lazy_exports import build_lazy_exports

if TYPE_CHECKING:
    from ayaka.cluster.lease_renewer import AsyncLeaseRenewer
    from ayaka.cluster.pd_mutex import (
        ExpiredLease,
        FencedTransferGuard,
        GrpcPDMutex,
        InProcessPDMutex,
        LeaseHandle,
        LeaseReply,
        LockScope,
        PDMutex,
    )
    from ayaka.cluster.pd_mutex_service import (
        FileWalEpochFloor,
        GrpcPDMutexClient,
        LockEvent,
        LockEventKind,
        PDMutexCoordinatorServer,
    )

__all__ = [
    "AsyncLeaseRenewer",
    "ExpiredLease",
    "FencedTransferGuard",
    "FileWalEpochFloor",
    "GrpcPDMutex",
    "GrpcPDMutexClient",
    "InProcessPDMutex",
    "LeaseHandle",
    "LeaseReply",
    "LockEvent",
    "LockEventKind",
    "LockScope",
    "PDMutex",
    "PDMutexCoordinatorServer",
]

_EXPORTS = {
    "lease_renewer": ("AsyncLeaseRenewer",),
    "pd_mutex": (
        "ExpiredLease",
        "FencedTransferGuard",
        "GrpcPDMutex",
        "InProcessPDMutex",
        "LeaseHandle",
        "LeaseReply",
        "LockScope",
        "PDMutex",
    ),
    "pd_mutex_service": (
        "FileWalEpochFloor",
        "GrpcPDMutexClient",
        "LockEvent",
        "LockEventKind",
        "PDMutexCoordinatorServer",
    ),
}

__getattr__, __dir__ = build_lazy_exports(__name__, _EXPORTS, globals())
