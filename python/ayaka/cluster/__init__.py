"""Optional cluster datacenter layer: fenced PDMutex, PD disaggregation, L3, and Peer sharing.

Public names are lazily resolved via :func:`~ayaka.utils.lazy_exports.build_lazy_exports` and
this package is never imported by ``ayaka.__init__`` or the Local-first single-node path.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ayaka.utils.lazy_exports import build_lazy_exports

if TYPE_CHECKING:
    from ayaka.cluster.l3_store import (
        InMemoryL3Store,
        L3OpKind,
        L3OpRecord,
        L3PressureGate,
        L3Quarantine,
        L3Store,
    )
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
    from ayaka.cluster.pd_roles import (
        ClusterRole,
        DecodeRoleCoordinator,
        DecodeTransferState,
        KVTransferPayload,
        PDTransferRecord,
        PrefillRoleCoordinator,
        PrefillTransferState,
    )
    from ayaka.cluster.peer import (
        HardPeerLease,
        PeerDirectory,
        PeerLeaseKind,
        SoftHint,
    )
    from ayaka.cluster.transfer import (
        GroupTransferPlan,
        TransferPlan,
        TransferPlanner,
        TransferPolicy,
        TransportKind,
    )

__all__ = [
    "AsyncLeaseRenewer",
    "ClusterRole",
    "DecodeRoleCoordinator",
    "DecodeTransferState",
    "ExpiredLease",
    "FencedTransferGuard",
    "FileWalEpochFloor",
    "GroupTransferPlan",
    "GrpcPDMutex",
    "GrpcPDMutexClient",
    "HardPeerLease",
    "InMemoryL3Store",
    "InProcessPDMutex",
    "KVTransferPayload",
    "L3OpKind",
    "L3OpRecord",
    "L3PressureGate",
    "L3Quarantine",
    "L3Store",
    "LeaseHandle",
    "LeaseReply",
    "LockEvent",
    "LockEventKind",
    "LockScope",
    "PDMutex",
    "PDMutexCoordinatorServer",
    "PDTransferRecord",
    "PeerDirectory",
    "PeerLeaseKind",
    "PrefillRoleCoordinator",
    "PrefillTransferState",
    "SoftHint",
    "TransferPlan",
    "TransferPlanner",
    "TransferPolicy",
    "TransportKind",
]

_EXPORTS = {
    "l3_store": (
        "InMemoryL3Store",
        "L3OpKind",
        "L3OpRecord",
        "L3PressureGate",
        "L3Quarantine",
        "L3Store",
    ),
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
    "lease_renewer": ("AsyncLeaseRenewer",),
    "pd_mutex_service": (
        "FileWalEpochFloor",
        "GrpcPDMutexClient",
        "LockEvent",
        "LockEventKind",
        "PDMutexCoordinatorServer",
    ),
    "pd_roles": (
        "ClusterRole",
        "DecodeRoleCoordinator",
        "DecodeTransferState",
        "KVTransferPayload",
        "PDTransferRecord",
        "PrefillRoleCoordinator",
        "PrefillTransferState",
    ),
    "peer": (
        "HardPeerLease",
        "PeerDirectory",
        "PeerLeaseKind",
        "SoftHint",
    ),
    "transfer": (
        "GroupTransferPlan",
        "TransferPlan",
        "TransferPlanner",
        "TransferPolicy",
        "TransportKind",
    ),
}

__getattr__, __dir__ = build_lazy_exports(__name__, _EXPORTS, globals())
