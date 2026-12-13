//! 2-phase Peer KV sharing leases (`kSoft` discovery hint -> `kHard` `PDMutex` pin).

use ayaka_core::Digest16;
use rustc_hash::FxHashMap;

use crate::error::ClusterError;
use crate::pd_mutex::{LockKey, LockScope, PdMutexEngine};

/// Peer lease strength.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum PeerLeaseKind {
    /// Short-TTL best-effort discovery hint (does NOT pin VRAM blocks).
    Soft,
    /// Fenced `BlockTransferPin` lease backed by `PdMutexEngine` (pins VRAM blocks).
    Hard,
}

/// Unpinned `kSoft` hint advertised by a peer node.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SoftHint {
    pub peer_node: String,
    pub group_idx: usize,
    pub block_id: u32,
    pub digest: Digest16,
    pub expires_at_ms: u64,
}

/// Pinned `kHard` lease acquired through `PdMutexEngine` before remote RDMA/TCP fetch.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HardPeerLease {
    pub lease_id: u64,
    pub peer_node: String,
    pub group_idx: usize,
    pub block_id: u32,
    pub digest: Digest16,
    pub requester_node: String,
    pub fence_epoch: u64,
    pub expires_at_ms: u64,
}

/// Manages `kSoft` peer prefix hints and upgrades them to `kHard` pinned leases via `PdMutexEngine`.
#[derive(Clone, Debug, Default)]
pub struct PeerLeaseManager {
    soft_by_digest: FxHashMap<Digest16, Vec<SoftHint>>,
    hard_by_lease: FxHashMap<u64, HardPeerLease>,
}

impl PeerLeaseManager {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn active_hard_leases(&self) -> usize {
        self.hard_by_lease.len()
    }

    /// Advertise a `kSoft` hint for `(peer_node, group_idx, block_id)` holding `digest`.
    pub fn advertise_soft(
        &mut self,
        peer_node: impl Into<String>,
        group_idx: usize,
        block_id: u32,
        digest: Digest16,
        ttl_ms: u64,
        now_ms: u64,
    ) -> Result<SoftHint, ClusterError> {
        let peer_node = peer_node.into();
        if peer_node.is_empty() || ttl_ms == 0 {
            return Err(ClusterError::InvalidArgument(
                "peer_node must be non-empty and ttl_ms >= 1".to_string(),
            ));
        }
        let hint = SoftHint {
            peer_node,
            group_idx,
            block_id,
            digest,
            expires_at_ms: now_ms.saturating_add(ttl_ms),
        };
        let list = self.soft_by_digest.entry(digest).or_default();
        if let Some(existing) = list.iter_mut().find(|h| {
            h.peer_node == hint.peer_node
                && h.group_idx == hint.group_idx
                && h.block_id == hint.block_id
        }) {
            existing.expires_at_ms = hint.expires_at_ms;
        } else {
            list.push(hint.clone());
        }
        Ok(hint)
    }

    /// Look up live `kSoft` hints for each digest in `digests` (filtering expired entries).
    pub fn lookup_soft(&mut self, digests: &[Digest16], now_ms: u64) -> Vec<Option<SoftHint>> {
        let mut out = Vec::with_capacity(digests.len());
        for &digest in digests {
            let found = if let Some(list) = self.soft_by_digest.get_mut(&digest) {
                list.retain(|h| h.expires_at_ms > now_ms);
                list.first().cloned()
            } else {
                None
            };
            out.push(found);
        }
        out
    }

    /// Upgrade a `kSoft` hint to a `kHard` transfer pin via `PdMutexEngine`.
    pub fn upgrade_to_hard(
        &mut self,
        mutex: &mut PdMutexEngine,
        hint: &SoftHint,
        requester_node: &str,
        pin_ttl_ms: u64,
        now_ms: u64,
    ) -> Result<Option<HardPeerLease>, ClusterError> {
        if hint.expires_at_ms <= now_ms {
            return Ok(None);
        }
        let key = LockKey::new(
            LockScope::BlockTransferPin,
            format!("{}:g{}:b{}", hint.peer_node, hint.group_idx, hint.block_id),
        );
        let reply = mutex.acquire(key, requester_node, pin_ttl_ms, now_ms)?;
        if !reply.granted {
            return Ok(None);
        }
        let hard = HardPeerLease {
            lease_id: reply.lease_id,
            peer_node: hint.peer_node.clone(),
            group_idx: hint.group_idx,
            block_id: hint.block_id,
            digest: hint.digest,
            requester_node: requester_node.to_string(),
            fence_epoch: reply.fence_epoch,
            expires_at_ms: reply.expires_at_ms,
        };
        self.hard_by_lease.insert(hard.lease_id, hard.clone());
        Ok(Some(hard))
    }

    /// Release a `kHard` peer lease, returning `(peer_node, group_idx, block_id)` to unpin.
    pub fn release_hard(
        &mut self,
        mutex: &mut PdMutexEngine,
        lease_id: u64,
        requester_node: &str,
        now_ms: u64,
    ) -> Option<(String, usize, u32)> {
        let hard = self.hard_by_lease.get(&lease_id)?.clone();
        if hard.requester_node != requester_node {
            return None;
        }
        let reply = mutex.release(lease_id, requester_node, hard.fence_epoch, now_ms);
        self.hard_by_lease.remove(&lease_id);
        if reply.granted {
            Some((hard.peer_node, hard.group_idx, hard.block_id))
        } else {
            None
        }
    }

    /// Expire stale `kSoft` hints and reap expired `kHard` leases via `mutex.expire_tick(now_ms)`.
    pub fn reap_expired(
        &mut self,
        mutex: &mut PdMutexEngine,
        now_ms: u64,
    ) -> Vec<(String, usize, u32)> {
        self.soft_by_digest.retain(|_, list| {
            list.retain(|h| h.expires_at_ms > now_ms);
            !list.is_empty()
        });
        let expired = mutex.expire_tick(now_ms);
        let mut unpinned = Vec::new();
        for ev in expired {
            if let Some(hard) = self.hard_by_lease.remove(&ev.lease_id) {
                unpinned.push((hard.peer_node, hard.group_idx, hard.block_id));
            }
        }
        unpinned
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn peer_soft_to_hard_upgrade_release_and_ttl_reap() {
        let mut mutex = PdMutexEngine::new(10, 1).unwrap();
        let mut mgr = PeerLeaseManager::new();
        let d = Digest16([0xAB; 16]);

        let hint = mgr
            .advertise_soft("peer-a", 0, 5, d, 200, 1000)
            .unwrap();
        let found = mgr.lookup_soft(&[d], 1050);
        assert_eq!(found[0].as_ref(), Some(&hint));
        assert_eq!(mutex.active_leases(), 0); // kSoft holds no PDMutex pin

        let hard = mgr
            .upgrade_to_hard(&mut mutex, &hint, "peer-b", 100, 1060)
            .unwrap()
            .unwrap();
        assert_eq!(mgr.active_hard_leases(), 1);
        assert_eq!(mutex.active_leases(), 1);

        // Contention: peer-c cannot steal the same hard pin while peer-b holds it.
        assert!(mgr
            .upgrade_to_hard(&mut mutex, &hint, "peer-c", 100, 1070)
            .unwrap()
            .is_none());

        // Normal release returns peer coordinates to unpin.
        let unpinned = mgr.release_hard(&mut mutex, hard.lease_id, "peer-b", 1080);
        assert_eq!(unpinned, Some(("peer-a".to_string(), 0, 5)));
        assert_eq!(mgr.active_hard_leases(), 0);
        assert_eq!(mutex.active_leases(), 0);

        // Crash path: re-acquire hard lease, let TTL expire, reap returns unpin target.
        let hard2 = mgr
            .upgrade_to_hard(&mut mutex, &hint, "peer-c", 40, 1100)
            .unwrap()
            .unwrap();
        assert_eq!(hard2.peer_node, "peer-a");
        let reaped = mgr.reap_expired(&mut mutex, 1160);
        assert_eq!(reaped, vec![("peer-a".to_string(), 0, 5)]);
        assert_eq!(mgr.active_hard_leases(), 0);
    }
}
