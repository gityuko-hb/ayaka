//! Fenced `PdMutexEngine` with `FxHashMap<LockKey, LeaseEntry>`, O(1) Hashed Timing Wheel
//! TTL expiration, and globally monotonic `fence_epoch: u64`.

use std::path::Path;

use rustc_hash::{FxHashMap, FxHashSet};

use crate::epoch_store::FileWalEpochStore;
use crate::error::ClusterError;

const WHEEL_SLOTS: usize = 256;
const WHEEL_MASK: usize = WHEEL_SLOTS - 1;

/// Four lock scopes matching `proto/ayaka/v1/cluster.proto::LockScope`.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum LockScope {
    RequestHandoff = 1,
    PrefixFlight = 2,
    BlockTransferPin = 3,
    L3ObjectWrite = 4,
}

impl LockScope {
    /// Parse from canonical snake_case string used in Python/config.
    pub fn parse(name: &str) -> Result<Self, ClusterError> {
        match name {
            "request_handoff" => Ok(Self::RequestHandoff),
            "prefix_flight" => Ok(Self::PrefixFlight),
            "block_pin" | "block_transfer_pin" => Ok(Self::BlockTransferPin),
            "l3_write" | "l3_object_write" => Ok(Self::L3ObjectWrite),
            other => Err(ClusterError::InvalidArgument(format!(
                "unknown lock scope {other:?}"
            ))),
        }
    }

    /// Canonical wire/Python identifier.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RequestHandoff => "request_handoff",
            Self::PrefixFlight => "prefix_flight",
            Self::BlockTransferPin => "block_pin",
            Self::L3ObjectWrite => "l3_write",
        }
    }
}

/// Composite lock identifier `(scope, resource_key)`.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct LockKey {
    pub scope: LockScope,
    pub resource_key: String,
}

impl LockKey {
    pub fn new(scope: LockScope, resource_key: impl Into<String>) -> Self {
        Self {
            scope,
            resource_key: resource_key.into(),
        }
    }
}

/// Active lease handle returned to a worker.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LeaseHandle {
    pub lease_id: u64,
    pub key: LockKey,
    pub owner_id: String,
    pub fence_epoch: u64,
    pub expires_at_ms: u64,
}

impl LeaseHandle {
    /// Split-brain self-fencing check: returns `false` once `now_ms` crosses
    /// `expires_at_ms - renew_margin_ms`.
    #[inline]
    pub const fn is_locally_valid(&self, now_ms: u64, renew_margin_ms: u64) -> bool {
        let local_deadline = self.expires_at_ms.saturating_sub(renew_margin_ms);
        now_ms < local_deadline
    }
}

/// Reply returned by `acquire`, `renew`, `handoff`, and `release`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LeaseReply {
    pub granted: bool,
    pub lease_id: u64,
    pub fence_epoch: u64,
    pub expires_at_ms: u64,
    pub current_owner: String,
}

/// Record emitted whenever a lease expires via TTL timeout.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExpiredLease {
    pub lease_id: u64,
    pub key: LockKey,
    pub previous_owner: String,
    pub new_fence_epoch: u64,
}

#[derive(Clone, Debug)]
struct LeaseEntry {
    lease_id: u64,
    owner_id: String,
    fence_epoch: u64,
    expires_at_ms: u64,
}

#[derive(Clone, Debug)]
struct WheelItem {
    lease_id: u64,
    key: LockKey,
    expires_at_ms: u64,
    rounds: u64,
}

/// O(1) Hashed Timing Wheel (256 buckets, lazy cancellation on renew/release).
#[derive(Clone, Debug)]
struct HashedTimingWheel {
    tick_ms: u64,
    current_tick: u64,
    buckets: Vec<Vec<WheelItem>>,
}

impl HashedTimingWheel {
    fn new(tick_ms: u64) -> Self {
        Self {
            tick_ms: tick_ms.max(1),
            current_tick: 0,
            buckets: vec![Vec::new(); WHEEL_SLOTS],
        }
    }

    #[inline]
    fn tick_of(&self, ts_ms: u64) -> u64 {
        ts_ms / self.tick_ms
    }

    /// O(1) schedule of a lease expiration timestamp.
    fn schedule(&mut self, lease_id: u64, key: LockKey, expires_at_ms: u64) {
        let target_tick = self.tick_of(expires_at_ms);
        let delta = target_tick.saturating_sub(self.current_tick);
        let rounds = delta / (WHEEL_SLOTS as u64);
        let slot = (target_tick as usize) & WHEEL_MASK;
        self.buckets[slot].push(WheelItem {
            lease_id,
            key,
            expires_at_ms,
            rounds,
        });
    }

    /// Advance the wheel to `now_ms` and collect candidate items whose deadline `<= now_ms`.
    fn advance(&mut self, now_ms: u64, due: &mut Vec<WheelItem>) {
        let target_tick = self.tick_of(now_ms);
        if target_tick < self.current_tick {
            return;
        }
        let steps = target_tick - self.current_tick;
        if steps >= WHEEL_SLOTS as u64 {
            // Fast path when time jumps more than a full wheel revolution: scan all buckets once.
            let full_rounds = steps / (WHEEL_SLOTS as u64);
            for bucket in &mut self.buckets {
                let mut i = 0;
                while i < bucket.len() {
                    if bucket[i].expires_at_ms <= now_ms {
                        due.push(bucket.swap_remove(i));
                    } else {
                        bucket[i].rounds = bucket[i].rounds.saturating_sub(full_rounds);
                        i += 1;
                    }
                }
            }
            self.current_tick = target_tick;
            return;
        }

        // Visit every tick from current_tick..=target_tick (each slot visited at most once).
        for step in 0..=steps {
            let tick = self.current_tick + step;
            let slot = (tick as usize) & WHEEL_MASK;
            let bucket = &mut self.buckets[slot];
            let mut i = 0;
            while i < bucket.len() {
                if bucket[i].expires_at_ms <= now_ms {
                    due.push(bucket.swap_remove(i));
                } else if step > 0 && bucket[i].rounds > 0 {
                    bucket[i].rounds -= 1;
                    i += 1;
                } else {
                    i += 1;
                }
            }
        }
        self.current_tick = target_tick;
    }
}

/// Fenced distributed mutual exclusion engine with O(1) Hashed Timing Wheel TTL expiry.
#[derive(Clone, Debug)]
pub struct PdMutexEngine {
    entries: FxHashMap<LockKey, LeaseEntry>,
    by_lease_id: FxHashMap<u64, LockKey>,
    next_lease_id: u64,
    next_fence_epoch: u64,
    wheel: HashedTimingWheel,
    wal: Option<FileWalEpochStore>,
}

impl PdMutexEngine {
    /// Construct a new `PdMutexEngine` with timing-wheel granularity `tick_ms >= 1` and
    /// monotonic fence floor `initial_fence_epoch >= 1`.
    pub fn new(tick_ms: u64, initial_fence_epoch: u64) -> Result<Self, ClusterError> {
        if tick_ms == 0 {
            return Err(ClusterError::InvalidArgument(
                "tick_ms must be >= 1".to_string(),
            ));
        }
        if initial_fence_epoch == 0 {
            return Err(ClusterError::InvalidArgument(
                "initial_fence_epoch must be >= 1".to_string(),
            ));
        }
        Ok(Self {
            entries: FxHashMap::default(),
            by_lease_id: FxHashMap::default(),
            next_lease_id: 1,
            next_fence_epoch: initial_fence_epoch,
            wheel: HashedTimingWheel::new(tick_ms),
            wal: None,
        })
    }

    /// Construct a `PdMutexEngine` backed by a durable WAL fence-epoch floor.
    pub fn with_wal(
        tick_ms: u64,
        wal_path: impl AsRef<Path>,
        block_size: u64,
    ) -> Result<Self, ClusterError> {
        if tick_ms == 0 {
            return Err(ClusterError::InvalidArgument(
                "tick_ms must be >= 1".to_string(),
            ));
        }
        let (wal, next_safe_epoch) = FileWalEpochStore::open(wal_path, block_size)?;
        Ok(Self {
            entries: FxHashMap::default(),
            by_lease_id: FxHashMap::default(),
            next_lease_id: 1,
            next_fence_epoch: next_safe_epoch,
            wheel: HashedTimingWheel::new(tick_ms),
            wal: Some(wal),
        })
    }

    #[inline]
    pub fn active_leases(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub const fn current_fence_epoch(&self) -> u64 {
        self.next_fence_epoch - 1
    }

    #[inline]
    fn allocate_fence(&mut self) -> u64 {
        let epoch = self.next_fence_epoch;
        if let Some(ref mut wal) = self.wal {
            let _ = wal.ensure_covered(epoch);
        }
        self.next_fence_epoch = self.next_fence_epoch.saturating_add(1);
        epoch
    }

    /// Expire all leases whose `expires_at_ms <= now_ms` in amortized O(1) via the timing wheel.
    pub fn expire_tick(&mut self, now_ms: u64) -> Vec<ExpiredLease> {
        let mut due = Vec::new();
        self.wheel.advance(now_ms, &mut due);
        let mut expired = Vec::new();
        for item in due {
            let is_live_match = self
                .entries
                .get(&item.key)
                .is_some_and(|e| e.lease_id == item.lease_id && e.expires_at_ms <= now_ms);
            if is_live_match {
                if let Some(entry) = self.entries.remove(&item.key) {
                    self.by_lease_id.remove(&entry.lease_id);
                    let new_fence_epoch = self.allocate_fence();
                    expired.push(ExpiredLease {
                        lease_id: entry.lease_id,
                        key: item.key,
                        previous_owner: entry.owner_id,
                        new_fence_epoch,
                    });
                }
            }
        }
        expired
    }

    /// Acquire a fenced lease on `key` for `owner_id` with duration `ttl_ms`.
    pub fn acquire(
        &mut self,
        key: LockKey,
        owner_id: &str,
        ttl_ms: u64,
        now_ms: u64,
    ) -> Result<LeaseReply, ClusterError> {
        if owner_id.is_empty() || ttl_ms == 0 {
            return Err(ClusterError::InvalidArgument(
                "owner_id must be non-empty and ttl_ms >= 1".to_string(),
            ));
        }
        // Check whether an existing lease on `key` has already expired at `now_ms`.
        let existing_expired = self
            .entries
            .get(&key)
            .is_some_and(|e| e.expires_at_ms <= now_ms);
        if existing_expired {
            if let Some(old) = self.entries.remove(&key) {
                self.by_lease_id.remove(&old.lease_id);
                let _ = self.allocate_fence();
            }
        }

        if let Some(existing) = self.entries.get(&key) {
            return Ok(LeaseReply {
                granted: false,
                lease_id: existing.lease_id,
                fence_epoch: existing.fence_epoch,
                expires_at_ms: existing.expires_at_ms,
                current_owner: existing.owner_id.clone(),
            });
        }

        let lease_id = self.next_lease_id;
        self.next_lease_id = self.next_lease_id.saturating_add(1);
        let fence_epoch = self.allocate_fence();
        let expires_at_ms = now_ms.saturating_add(ttl_ms);

        self.entries.insert(
            key.clone(),
            LeaseEntry {
                lease_id,
                owner_id: owner_id.to_string(),
                fence_epoch,
                expires_at_ms,
            },
        );
        self.by_lease_id.insert(lease_id, key.clone());
        self.wheel.schedule(lease_id, key, expires_at_ms);

        Ok(LeaseReply {
            granted: true,
            lease_id,
            fence_epoch,
            expires_at_ms,
            current_owner: owner_id.to_string(),
        })
    }

    /// Renew an active lease keeping the same `fence_epoch`, provided owner & fence match.
    pub fn renew(
        &mut self,
        lease_id: u64,
        owner_id: &str,
        expected_fence: u64,
        ttl_ms: u64,
        now_ms: u64,
    ) -> Result<LeaseReply, ClusterError> {
        if ttl_ms == 0 {
            return Err(ClusterError::InvalidArgument(
                "ttl_ms must be >= 1".to_string(),
            ));
        }
        let Some(key) = self.by_lease_id.get(&lease_id).cloned() else {
            return Ok(LeaseReply {
                granted: false,
                lease_id: 0,
                fence_epoch: self.current_fence_epoch(),
                expires_at_ms: 0,
                current_owner: String::new(),
            });
        };
        let Some(entry) = self.entries.get_mut(&key) else {
            return Ok(LeaseReply {
                granted: false,
                lease_id: 0,
                fence_epoch: self.current_fence_epoch(),
                expires_at_ms: 0,
                current_owner: String::new(),
            });
        };
        if entry.expires_at_ms <= now_ms {
            let dead = self.entries.remove(&key).expect("entry existed");
            self.by_lease_id.remove(&dead.lease_id);
            let bumped = self.allocate_fence();
            return Ok(LeaseReply {
                granted: false,
                lease_id: 0,
                fence_epoch: bumped,
                expires_at_ms: 0,
                current_owner: String::new(),
            });
        }
        if entry.owner_id != owner_id || entry.fence_epoch != expected_fence {
            return Ok(LeaseReply {
                granted: false,
                lease_id: entry.lease_id,
                fence_epoch: entry.fence_epoch,
                expires_at_ms: entry.expires_at_ms,
                current_owner: entry.owner_id.clone(),
            });
        }
        let new_expires = now_ms.saturating_add(ttl_ms);
        entry.expires_at_ms = new_expires;
        let reply = LeaseReply {
            granted: true,
            lease_id: entry.lease_id,
            fence_epoch: entry.fence_epoch,
            expires_at_ms: new_expires,
            current_owner: entry.owner_id.clone(),
        };
        self.wheel.schedule(lease_id, key, new_expires);
        Ok(reply)
    }

    /// Atomically hand off a lease from `from_owner` to `to_owner`, advancing `fence_epoch` so
    /// any late/stale write from `from_owner` carrying `expected_fence` is immediately fenced.
    pub fn handoff(
        &mut self,
        lease_id: u64,
        from_owner: &str,
        to_owner: &str,
        expected_fence: u64,
        new_ttl_ms: u64,
        now_ms: u64,
    ) -> Result<LeaseReply, ClusterError> {
        if to_owner.is_empty() || new_ttl_ms == 0 {
            return Err(ClusterError::InvalidArgument(
                "to_owner must be non-empty and new_ttl_ms >= 1".to_string(),
            ));
        }
        let Some(key) = self.by_lease_id.get(&lease_id).cloned() else {
            return Ok(LeaseReply {
                granted: false,
                lease_id: 0,
                fence_epoch: self.current_fence_epoch(),
                expires_at_ms: 0,
                current_owner: String::new(),
            });
        };
        let expired_or_mismatch = match self.entries.get(&key) {
            None => {
                return Ok(LeaseReply {
                    granted: false,
                    lease_id: 0,
                    fence_epoch: self.current_fence_epoch(),
                    expires_at_ms: 0,
                    current_owner: String::new(),
                })
            }
            Some(e) if e.expires_at_ms <= now_ms => true,
            Some(e) if e.owner_id != from_owner || e.fence_epoch != expected_fence => {
                return Ok(LeaseReply {
                    granted: false,
                    lease_id: e.lease_id,
                    fence_epoch: e.fence_epoch,
                    expires_at_ms: e.expires_at_ms,
                    current_owner: e.owner_id.clone(),
                });
            }
            Some(_) => false,
        };
        if expired_or_mismatch {
            if let Some(dead) = self.entries.remove(&key) {
                self.by_lease_id.remove(&dead.lease_id);
            }
            let bumped = self.allocate_fence();
            return Ok(LeaseReply {
                granted: false,
                lease_id: 0,
                fence_epoch: bumped,
                expires_at_ms: 0,
                current_owner: String::new(),
            });
        }

        let new_fence = self.allocate_fence();
        let new_expires = now_ms.saturating_add(new_ttl_ms);
        let entry = self.entries.get_mut(&key).expect("entry exists");
        entry.owner_id = to_owner.to_string();
        entry.fence_epoch = new_fence;
        entry.expires_at_ms = new_expires;
        self.wheel.schedule(lease_id, key, new_expires);

        Ok(LeaseReply {
            granted: true,
            lease_id,
            fence_epoch: new_fence,
            expires_at_ms: new_expires,
            current_owner: to_owner.to_string(),
        })
    }

    /// Release a lease if `owner_id` and `expected_fence` match.
    pub fn release(
        &mut self,
        lease_id: u64,
        owner_id: &str,
        expected_fence: u64,
        now_ms: u64,
    ) -> LeaseReply {
        let Some(key) = self.by_lease_id.get(&lease_id).cloned() else {
            return LeaseReply {
                granted: false,
                lease_id: 0,
                fence_epoch: self.current_fence_epoch(),
                expires_at_ms: 0,
                current_owner: String::new(),
            };
        };
        let Some(entry) = self.entries.get(&key) else {
            return LeaseReply {
                granted: false,
                lease_id: 0,
                fence_epoch: self.current_fence_epoch(),
                expires_at_ms: 0,
                current_owner: String::new(),
            };
        };
        if entry.owner_id != owner_id
            || entry.fence_epoch != expected_fence
            || entry.expires_at_ms <= now_ms
        {
            return LeaseReply {
                granted: false,
                lease_id: entry.lease_id,
                fence_epoch: entry.fence_epoch,
                expires_at_ms: entry.expires_at_ms,
                current_owner: entry.owner_id.clone(),
            };
        }
        self.entries.remove(&key);
        self.by_lease_id.remove(&lease_id);
        let bumped = self.allocate_fence();
        LeaseReply {
            granted: true,
            lease_id,
            fence_epoch: bumped,
            expires_at_ms: 0,
            current_owner: String::new(),
        }
    }

    /// Fast-path validation that `(owner_id, fence_epoch)` still holds an unexpired lease on `key`.
    pub fn verify_fence(
        &self,
        key: &LockKey,
        owner_id: &str,
        fence_epoch: u64,
        now_ms: u64,
    ) -> bool {
        self.entries.get(key).is_some_and(|e| {
            e.owner_id == owner_id && e.fence_epoch == fence_epoch && e.expires_at_ms > now_ms
        })
    }

    /// Atomic all-or-nothing batch acquire: either every key in `keys` is granted in one step,
    /// or zero keys are modified and conflict replies are returned.
    pub fn acquire_batch(
        &mut self,
        keys: &[LockKey],
        owner_id: &str,
        ttl_ms: u64,
        now_ms: u64,
    ) -> Result<(bool, Vec<LeaseReply>), ClusterError> {
        if owner_id.is_empty() || ttl_ms == 0 {
            return Err(ClusterError::InvalidArgument(
                "owner_id must be non-empty and ttl_ms >= 1".to_string(),
            ));
        }
        // Phase 1: expire stale entries and validate zero conflicts + zero duplicate keys.
        let mut seen: FxHashSet<&LockKey> = FxHashSet::default();
        let mut has_conflict = false;
        let mut conflicts: Vec<LeaseReply> = Vec::with_capacity(keys.len());
        for key in keys {
            if !seen.insert(key) {
                has_conflict = true;
                conflicts.push(LeaseReply {
                    granted: false,
                    lease_id: 0,
                    fence_epoch: self.current_fence_epoch(),
                    expires_at_ms: 0,
                    current_owner: owner_id.to_string(),
                });
                continue;
            }
            let is_expired = self
                .entries
                .get(key)
                .is_some_and(|e| e.expires_at_ms <= now_ms);
            if is_expired {
                if let Some(old) = self.entries.remove(key) {
                    self.by_lease_id.remove(&old.lease_id);
                    let _ = self.allocate_fence();
                }
            }
            if let Some(existing) = self.entries.get(key) {
                has_conflict = true;
                conflicts.push(LeaseReply {
                    granted: false,
                    lease_id: existing.lease_id,
                    fence_epoch: existing.fence_epoch,
                    expires_at_ms: existing.expires_at_ms,
                    current_owner: existing.owner_id.clone(),
                });
            } else {
                conflicts.push(LeaseReply {
                    granted: false,
                    lease_id: 0,
                    fence_epoch: self.current_fence_epoch(),
                    expires_at_ms: 0,
                    current_owner: String::new(),
                });
            }
        }
        if has_conflict {
            return Ok((false, conflicts));
        }

        // Phase 2: grant every key cleanly.
        let mut replies = Vec::with_capacity(keys.len());
        for key in keys {
            let reply = self.acquire(key.clone(), owner_id, ttl_ms, now_ms)?;
            replies.push(reply);
        }
        Ok((true, replies))
    }

    /// Batch renew multiple `(lease_id, expected_fence)` pairs in one lock pass.
    pub fn renew_batch(
        &mut self,
        leases: &[(u64, u64)],
        owner_id: &str,
        ttl_ms: u64,
        now_ms: u64,
    ) -> Result<(bool, Vec<LeaseReply>), ClusterError> {
        let mut all_ok = true;
        let mut replies = Vec::with_capacity(leases.len());
        for &(lease_id, expected_fence) in leases {
            let rep = self.renew(lease_id, owner_id, expected_fence, ttl_ms, now_ms)?;
            if !rep.granted {
                all_ok = false;
            }
            replies.push(rep);
        }
        Ok((all_ok, replies))
    }

    /// Batch release multiple `(lease_id, expected_fence)` pairs in one lock pass.
    pub fn release_batch(
        &mut self,
        leases: &[(u64, u64)],
        owner_id: &str,
        now_ms: u64,
    ) -> (bool, Vec<LeaseReply>) {
        let mut all_ok = true;
        let mut replies = Vec::with_capacity(leases.len());
        for &(lease_id, expected_fence) in leases {
            let rep = self.release(lease_id, owner_id, expected_fence, now_ms);
            if !rep.granted {
                all_ok = false;
            }
            replies.push(rep);
        }
        (all_ok, replies)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn acquire_renew_handoff_release_and_monotonic_fencing() {
        let mut engine = PdMutexEngine::new(10, 1).unwrap();
        let key = LockKey::new(LockScope::RequestHandoff, "req-1");

        let r1 = engine.acquire(key.clone(), "p-node-0", 100, 1000).unwrap();
        assert!(r1.granted);
        assert_eq!(r1.fence_epoch, 1);
        assert!(engine.verify_fence(&key, "p-node-0", 1, 1050));

        // Second owner cannot steal live lease.
        let blocked = engine.acquire(key.clone(), "p-node-1", 100, 1050).unwrap();
        assert!(!blocked.granted);
        assert_eq!(blocked.current_owner, "p-node-0");

        // Renew preserves fence_epoch.
        let renewed = engine
            .renew(r1.lease_id, "p-node-0", r1.fence_epoch, 200, 1080)
            .unwrap();
        assert!(renewed.granted);
        assert_eq!(renewed.fence_epoch, 1);
        assert_eq!(renewed.expires_at_ms, 1280);

        // Handoff P -> D bumps fence_epoch so stale writes from P with epoch 1 are rejected.
        let handed = engine
            .handoff(r1.lease_id, "p-node-0", "d-node-0", 1, 200, 1100)
            .unwrap();
        assert!(handed.granted);
        assert_eq!(handed.fence_epoch, 2);
        assert!(!engine.verify_fence(&key, "p-node-0", 1, 1105));
        assert!(engine.verify_fence(&key, "d-node-0", 2, 1105));

        // Release by D succeeds and clears active lease.
        let rel = engine.release(handed.lease_id, "d-node-0", 2, 1150);
        assert!(rel.granted);
        assert_eq!(engine.active_leases(), 0);
    }

    #[test]
    fn hashed_timing_wheel_expires_crashed_worker_and_bumps_fence() {
        let mut engine = PdMutexEngine::new(10, 10).unwrap();
        let key = LockKey::new(LockScope::BlockTransferPin, "node0:g0:b7");
        let r = engine.acquire(key.clone(), "worker-a", 50, 100).unwrap();
        assert!(r.granted);
        assert_eq!(r.fence_epoch, 10);

        // Before expiry: nothing expired.
        assert!(engine.expire_tick(140).is_empty());
        assert_eq!(engine.active_leases(), 1);

        // After TTL: timing wheel expires it and advances fence_epoch.
        let expired = engine.expire_tick(155);
        assert_eq!(expired.len(), 1);
        assert_eq!(expired[0].key, key);
        assert_eq!(expired[0].previous_owner, "worker-a");
        assert!(expired[0].new_fence_epoch > r.fence_epoch);
        assert_eq!(engine.active_leases(), 0);
        assert!(!engine.verify_fence(&key, "worker-a", r.fence_epoch, 155));
    }

    #[test]
    fn self_fencing_deadline_triggers_before_ttl() {
        let handle = LeaseHandle {
            lease_id: 1,
            key: LockKey::new(LockScope::L3ObjectWrite, "abc"),
            owner_id: "w0".to_string(),
            fence_epoch: 5,
            expires_at_ms: 1000,
        };
        assert!(handle.is_locally_valid(899, 100));
        assert!(!handle.is_locally_valid(900, 100));
    }

    #[test]
    fn acquire_batch_is_atomic_all_or_nothing() {
        let mut engine = PdMutexEngine::new(10, 1).unwrap();
        let k1 = LockKey::new(LockScope::BlockTransferPin, "n0:g0:b1");
        let k2 = LockKey::new(LockScope::BlockTransferPin, "n0:g0:b2");
        let k3 = LockKey::new(LockScope::BlockTransferPin, "n0:g0:b3");

        // Pre-hold k2 by another worker
        let held = engine.acquire(k2.clone(), "other", 500, 100).unwrap();
        assert!(held.granted);

        // Batch acquire [k1, k2, k3] must fail atomically without holding k1 or k3!
        let (ok, replies) = engine
            .acquire_batch(&[k1.clone(), k2.clone(), k3.clone()], "p0", 500, 110)
            .unwrap();
        assert!(!ok);
        assert_eq!(replies.len(), 3);
        assert_eq!(replies[1].current_owner, "other");
        assert_eq!(engine.active_leases(), 1); // only k2 held

        // Release k2, then batch acquire succeeds for all 3 in one shot
        engine.release(held.lease_id, "other", held.fence_epoch, 120);
        let (ok2, replies2) = engine.acquire_batch(&[k1, k2, k3], "p0", 500, 130).unwrap();
        assert!(ok2);
        assert!(replies2.iter().all(|r| r.granted));
        assert_eq!(engine.active_leases(), 3);

        // Batch renew & release
        let refs: Vec<(u64, u64)> = replies2
            .iter()
            .map(|r| (r.lease_id, r.fence_epoch))
            .collect();
        let (rok, _) = engine.renew_batch(&refs, "p0", 500, 200).unwrap();
        assert!(rok);
        let (rel_ok, _) = engine.release_batch(&refs, "p0", 250);
        assert!(rel_ok);
        assert_eq!(engine.active_leases(), 0);
    }
}
