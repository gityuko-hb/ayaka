#![forbid(unsafe_code)]

//! Pure-Rust cluster coordination layer for Ayaka (zero `unsafe` code).
//!
//! - `pd_mutex`: Fenced distributed mutual exclusion (`PdMutexEngine`) with Hashed Timing
//!   Wheel O(1) TTL expiration and strictly monotonic `fence_epoch`.

pub mod epoch_store;
pub mod error;
pub mod l3_tracker;
pub mod pd_coordinator;
pub mod pd_mutex;
pub mod peer_leases;

pub use epoch_store::FileWalEpochStore;
pub use error::ClusterError;
pub use l3_tracker::{L3Command, L3OpKind, L3Tracker, PressureGate, Quarantine};
pub use pd_coordinator::{
    ClusterRole, DecodeTransferState, PdCoordinator, PdTransferRecord, PinnedBlockLease,
    PrefillTransferState,
};
pub use pd_mutex::{ExpiredLease, LeaseHandle, LeaseReply, LockKey, LockScope, PdMutexEngine};
pub use peer_leases::{HardPeerLease, PeerLeaseKind, PeerLeaseManager, SoftHint};
