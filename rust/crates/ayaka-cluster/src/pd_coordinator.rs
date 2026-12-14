//! Prefill/Decode disaggregation handoff FSM coordinated via `PdMutexEngine`.
//!
//! Keeps the 4-state Local-first `RequestStatus` untouched by isolating all distributed
//! transfer states inside `PDTransferRecord` on `ayaka-cluster`.

use rustc_hash::FxHashMap;

use crate::error::ClusterError;
use crate::pd_mutex::{LockKey, LockScope, PdMutexEngine};

/// Node execution role in a cluster deployment.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum ClusterRole {
    Fused,
    Prefill,
    Decode,
}

/// Prefill-node transfer phase for one disaggregated request.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum PrefillTransferState {
    Prefilling,
    Transferring,
    TransferDone,
    Aborted,
}

/// Decode-node transfer phase for one disaggregated request.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum DecodeTransferState {
    Bootstrapping,
    ReceivingKv,
    ReadyToDecode,
    Aborted,
}

/// Pinned block lease tracked during active P -> D KV transfer.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PinnedBlockLease {
    pub group_idx: usize,
    pub block_id: u32,
    pub lease_id: u64,
    pub fence_epoch: u64,
}

/// Complete handoff state record for a single disaggregated request.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PdTransferRecord {
    pub request_id: String,
    pub prefill_node: String,
    pub decode_node: Option<String>,
    pub handoff_lease_id: u64,
    pub fence_epoch: u64,
    pub prefill_state: PrefillTransferState,
    pub decode_state: DecodeTransferState,
    pub pinned_blocks: Vec<PinnedBlockLease>,
    pub first_token: Option<u32>,
}

/// Coordinator owning active `PdTransferRecord` FSM instances backed by `PdMutexEngine`.
#[derive(Clone, Debug, Default)]
pub struct PdCoordinator {
    records: FxHashMap<String, PdTransferRecord>,
    pin_by_lease: FxHashMap<u64, (String, usize, u32)>,
}

impl PdCoordinator {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn active_transfers(&self) -> usize {
        self.records.len()
    }

    pub fn get(&self, request_id: &str) -> Option<&PdTransferRecord> {
        self.records.get(request_id)
    }

    /// Start prefill on `prefill_node` by acquiring a `RequestHandoff` lease.
    pub fn begin_prefill(
        &mut self,
        mutex: &mut PdMutexEngine,
        request_id: &str,
        prefill_node: &str,
        ttl_ms: u64,
        now_ms: u64,
    ) -> Result<PdTransferRecord, ClusterError> {
        if self.records.contains_key(request_id) {
            return Err(ClusterError::InvalidTransition(format!(
                "transfer record for {request_id:?} already exists"
            )));
        }
        let key = LockKey::new(LockScope::RequestHandoff, request_id);
        let reply = mutex.acquire(key, prefill_node, ttl_ms, now_ms)?;
        if !reply.granted {
            return Err(ClusterError::Fenced(format!(
                "request handoff lock for {request_id:?} held by {:?}",
                reply.current_owner
            )));
        }
        let record = PdTransferRecord {
            request_id: request_id.to_string(),
            prefill_node: prefill_node.to_string(),
            decode_node: None,
            handoff_lease_id: reply.lease_id,
            fence_epoch: reply.fence_epoch,
            prefill_state: PrefillTransferState::Prefilling,
            decode_state: DecodeTransferState::Bootstrapping,
            pinned_blocks: Vec::new(),
            first_token: None,
        };
        self.records.insert(request_id.to_string(), record.clone());
        Ok(record)
    }

    /// Pin all source blocks with `BlockTransferPin` leases and enter `Transferring` / `ReceivingKv`.
    #[allow(clippy::too_many_arguments)]
    pub fn begin_transfer(
        &mut self,
        mutex: &mut PdMutexEngine,
        request_id: &str,
        decode_node: &str,
        expected_fence: u64,
        blocks_to_pin: &[(usize, u32)],
        first_token: u32,
        pin_ttl_ms: u64,
        now_ms: u64,
    ) -> Result<Vec<(usize, u32)>, ClusterError> {
        let prefill_node = {
            let rec = self.records.get(request_id).ok_or_else(|| {
                ClusterError::InvalidTransition(format!("unknown transfer {request_id:?}"))
            })?;
            if rec.prefill_state != PrefillTransferState::Prefilling {
                return Err(ClusterError::InvalidTransition(format!(
                    "request {request_id:?} not in Prefilling state"
                )));
            }
            if rec.fence_epoch != expected_fence {
                return Err(ClusterError::Fenced(format!(
                    "stale fence {expected_fence}, expected {}",
                    rec.fence_epoch
                )));
            }
            rec.prefill_node.clone()
        };

        let handoff_key = LockKey::new(LockScope::RequestHandoff, request_id);
        if !mutex.verify_fence(&handoff_key, &prefill_node, expected_fence, now_ms) {
            return Err(ClusterError::Fenced(format!(
                "handoff lease for {request_id:?} no longer valid for {prefill_node:?}"
            )));
        }

        let mut acquired_pins: Vec<PinnedBlockLease> = Vec::with_capacity(blocks_to_pin.len());
        let mut pinned_coords = Vec::with_capacity(blocks_to_pin.len());
        for &(group_idx, block_id) in blocks_to_pin {
            let pin_key = LockKey::new(
                LockScope::BlockTransferPin,
                format!("{prefill_node}:g{group_idx}:b{block_id}:{request_id}"),
            );
            let reply = mutex.acquire(pin_key, &prefill_node, pin_ttl_ms, now_ms)?;
            if !reply.granted {
                // Roll back already-acquired pins on failure.
                for pin in acquired_pins {
                    mutex.release(pin.lease_id, &prefill_node, pin.fence_epoch, now_ms);
                    self.pin_by_lease.remove(&pin.lease_id);
                }
                return Err(ClusterError::Fenced(format!(
                    "failed to acquire BlockTransferPin for ({group_idx}, {block_id})"
                )));
            }
            self.pin_by_lease
                .insert(reply.lease_id, (request_id.to_string(), group_idx, block_id));
            acquired_pins.push(PinnedBlockLease {
                group_idx,
                block_id,
                lease_id: reply.lease_id,
                fence_epoch: reply.fence_epoch,
            });
            pinned_coords.push((group_idx, block_id));
        }

        let rec = self.records.get_mut(request_id).expect("record exists");
        rec.decode_node = Some(decode_node.to_string());
        rec.prefill_state = PrefillTransferState::Transferring;
        rec.decode_state = DecodeTransferState::ReceivingKv;
        rec.pinned_blocks = acquired_pins;
        rec.first_token = Some(first_token);
        Ok(pinned_coords)
    }

    /// Complete KV transfer: atomically hand off `RequestHandoff` lease `P -> D`, advance
    /// `fence_epoch`, release all `BlockTransferPin` leases, and return `(new_fence, unpinned)`.
    pub fn complete_handoff(
        &mut self,
        mutex: &mut PdMutexEngine,
        request_id: &str,
        expected_fence: u64,
        decode_ttl_ms: u64,
        now_ms: u64,
    ) -> Result<(u64, Vec<(usize, u32)>), ClusterError> {
        let (lease_id, prefill_node, decode_node) = {
            let rec = self.records.get(request_id).ok_or_else(|| {
                ClusterError::InvalidTransition(format!("unknown transfer {request_id:?}"))
            })?;
            if rec.prefill_state != PrefillTransferState::Transferring {
                return Err(ClusterError::InvalidTransition(format!(
                    "request {request_id:?} not in Transferring state"
                )));
            }
            if rec.fence_epoch != expected_fence {
                return Err(ClusterError::Fenced(format!(
                    "stale fence {expected_fence}, expected {}",
                    rec.fence_epoch
                )));
            }
            let d_node = rec.decode_node.clone().ok_or_else(|| {
                ClusterError::InvalidTransition("decode_node not set".to_string())
            })?;
            (rec.handoff_lease_id, rec.prefill_node.clone(), d_node)
        };

        let handed = mutex.handoff(
            lease_id,
            &prefill_node,
            &decode_node,
            expected_fence,
            decode_ttl_ms,
            now_ms,
        )?;
        if !handed.granted {
            return Err(ClusterError::Fenced(format!(
                "PDMutex handoff denied for {request_id:?}"
            )));
        }

        let rec = self.records.get_mut(request_id).expect("record exists");
        let pins = core::mem::take(&mut rec.pinned_blocks);
        let mut unpinned = Vec::with_capacity(pins.len());
        for pin in pins {
            mutex.release(pin.lease_id, &prefill_node, pin.fence_epoch, now_ms);
            self.pin_by_lease.remove(&pin.lease_id);
            unpinned.push((pin.group_idx, pin.block_id));
        }
        rec.fence_epoch = handed.fence_epoch;
        rec.prefill_state = PrefillTransferState::TransferDone;
        rec.decode_state = DecodeTransferState::ReadyToDecode;
        Ok((handed.fence_epoch, unpinned))
    }

    /// Release the decode-node handoff lease once decode finishes or closes.
    pub fn finish_decode(
        &mut self,
        mutex: &mut PdMutexEngine,
        request_id: &str,
        now_ms: u64,
    ) -> Result<(), ClusterError> {
        let Some(rec) = self.records.remove(request_id) else {
            return Ok(());
        };
        if let Some(d_node) = rec.decode_node {
            mutex.release(rec.handoff_lease_id, &d_node, rec.fence_epoch, now_ms);
        }
        Ok(())
    }

    /// Abort a transfer (disconnect/error) and return every `(group_idx, block_id)` to unpin.
    pub fn abort_transfer(
        &mut self,
        mutex: &mut PdMutexEngine,
        request_id: &str,
        now_ms: u64,
    ) -> Vec<(usize, u32)> {
        let Some(mut rec) = self.records.remove(request_id) else {
            return Vec::new();
        };
        let mut unpinned = Vec::with_capacity(rec.pinned_blocks.len());
        for pin in rec.pinned_blocks.drain(..) {
            mutex.release(pin.lease_id, &rec.prefill_node, pin.fence_epoch, now_ms);
            self.pin_by_lease.remove(&pin.lease_id);
            unpinned.push((pin.group_idx, pin.block_id));
        }
        let owner = rec
            .decode_node
            .as_deref()
            .filter(|_| rec.prefill_state == PrefillTransferState::TransferDone)
            .unwrap_or(&rec.prefill_node);
        mutex.release(rec.handoff_lease_id, owner, rec.fence_epoch, now_ms);
        unpinned
    }

    /// Tick `mutex` and reclaim any expired pin leases, returning `(group_idx, block_id)` to unpin.
    pub fn reap_expired(
        &mut self,
        mutex: &mut PdMutexEngine,
        now_ms: u64,
    ) -> Vec<(usize, u32)> {
        let expired = mutex.expire_tick(now_ms);
        let mut unpinned = Vec::new();
        for ev in expired {
            if let Some((req_id, group_idx, block_id)) = self.pin_by_lease.remove(&ev.lease_id) {
                unpinned.push((group_idx, block_id));
                if let Some(rec) = self.records.get_mut(&req_id) {
                    rec.pinned_blocks.retain(|p| p.lease_id != ev.lease_id);
                }
            }
        }
        unpinned
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_prefill_to_decode_handoff_fsm() {
        let mut mutex = PdMutexEngine::new(10, 1).unwrap();
        let mut coord = PdCoordinator::new();

        let rec = coord
            .begin_prefill(&mut mutex, "req-1", "p-0", 500, 1000)
            .unwrap();
        assert_eq!(rec.prefill_state, PrefillTransferState::Prefilling);
        assert_eq!(rec.decode_state, DecodeTransferState::Bootstrapping);

        let pinned = coord
            .begin_transfer(
                &mut mutex,
                "req-1",
                "d-0",
                rec.fence_epoch,
                &[(0, 1), (0, 2), (1, 1)],
                42,
                200,
                1020,
            )
            .unwrap();
        assert_eq!(pinned, vec![(0, 1), (0, 2), (1, 1)]);
        assert_eq!(mutex.active_leases(), 4);

        let (new_fence, unpinned) = coord
            .complete_handoff(&mut mutex, "req-1", rec.fence_epoch, 500, 1050)
            .unwrap();
        assert!(new_fence > rec.fence_epoch);
        assert_eq!(unpinned, vec![(0, 1), (0, 2), (1, 1)]);
        assert_eq!(mutex.active_leases(), 1); // only D's handoff lease remains

        let cur = coord.get("req-1").unwrap();
        assert_eq!(cur.prefill_state, PrefillTransferState::TransferDone);
        assert_eq!(cur.decode_state, DecodeTransferState::ReadyToDecode);

        coord.finish_decode(&mut mutex, "req-1", 1100).unwrap();
        assert_eq!(mutex.active_leases(), 0);
        assert_eq!(coord.active_transfers(), 0);
    }

    #[test]
    fn abort_and_ttl_expiry_release_all_pins() {
        let mut mutex = PdMutexEngine::new(10, 1).unwrap();
        let mut coord = PdCoordinator::new();

        let r1 = coord
            .begin_prefill(&mut mutex, "req-abort", "p-0", 500, 100)
            .unwrap();
        coord
            .begin_transfer(
                &mut mutex,
                "req-abort",
                "d-0",
                r1.fence_epoch,
                &[(0, 5), (0, 6)],
                7,
                200,
                110,
            )
            .unwrap();
        let unpinned = coord.abort_transfer(&mut mutex, "req-abort", 120);
        assert_eq!(unpinned, vec![(0, 5), (0, 6)]);
        assert_eq!(mutex.active_leases(), 0);

        // Crash without abort: reap_expired reclaims pin after TTL.
        let r2 = coord
            .begin_prefill(&mut mutex, "req-crash", "p-0", 500, 200)
            .unwrap();
        coord
            .begin_transfer(
                &mut mutex,
                "req-crash",
                "d-0",
                r2.fence_epoch,
                &[(0, 9)],
                8,
                50,
                210,
            )
            .unwrap();
        let reaped = coord.reap_expired(&mut mutex, 280);
        assert_eq!(reaped, vec![(0, 9)]);
    }
}
