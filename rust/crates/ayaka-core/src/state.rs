//! Recurrent state slot allocator and bounded LRU state checkpoint store.
//!
//! Matches `python/ayaka/kvcache/state_slots.py` with zero `unsafe` code and zero `Rc<RefCell>`.

use rustc_hash::{FxHashMap, FxHashSet};

use crate::error::CoreError;
use crate::types::{Digest16, ReqKey};

/// Padding state slot (always 0, never assigned to a request).
pub const PADDING_STATE_SLOT: u32 = 0;

/// Fixed-capacity allocator mapping live requests to recurrent state slots `1 .. max_slots - 1`.
#[derive(Clone, Debug)]
pub struct StateSlotPool {
    max_slots: u32,
    free: Vec<u32>,
    slots: FxHashMap<ReqKey, u32>,
}

impl StateSlotPool {
    /// Create a pool with `max_slots` total slots including padding slot 0 (`max_slots >= 2`).
    pub fn new(max_slots: u32) -> Result<Self, CoreError> {
        if max_slots < 2 {
            return Err(CoreError::InvalidArgument(format!(
                "max_slots must be >= 2, got {max_slots}"
            )));
        }
        let free = (1..max_slots).rev().collect();
        Ok(Self {
            max_slots,
            free,
            slots: FxHashMap::default(),
        })
    }

    #[inline]
    pub const fn max_slots(&self) -> u32 {
        self.max_slots
    }

    #[inline]
    pub const fn usable_slots(&self) -> u32 {
        self.max_slots - 1
    }

    #[inline]
    pub fn free_count(&self) -> usize {
        self.free.len()
    }

    #[inline]
    pub fn used_count(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    pub fn has(&self, req: ReqKey) -> bool {
        self.slots.contains_key(&req)
    }

    #[inline]
    pub fn slot_of(&self, req: ReqKey) -> Option<u32> {
        self.slots.get(&req).copied()
    }

    /// Assign a free slot to `req` (idempotent if already assigned), or `None` if exhausted.
    pub fn allocate(&mut self, req: ReqKey) -> Option<u32> {
        if let Some(&existing) = self.slots.get(&req) {
            return Some(existing);
        }
        let slot = self.free.pop()?;
        self.slots.insert(req, slot);
        Some(slot)
    }

    /// Release `req`'s slot back to the pool.
    pub fn release(&mut self, req: ReqKey) -> Option<u32> {
        let slot = self.slots.remove(&req)?;
        self.free.push(slot);
        Some(slot)
    }

    /// Verify no slot is leaked, duplicated, or out of range.
    pub fn check_integrity(&self) -> Result<(), CoreError> {
        let mut seen = FxHashSet::default();
        for &slot in self.slots.values() {
            if slot == 0 || slot >= self.max_slots || !seen.insert(slot) {
                return Err(CoreError::Engine(format!(
                    "state slot pool duplicate or out-of-range used slot {slot}"
                )));
            }
        }
        for &slot in &self.free {
            if slot == 0 || slot >= self.max_slots || !seen.insert(slot) {
                return Err(CoreError::Engine(format!(
                    "state slot pool duplicate, overlapping, or out-of-range free slot {slot}"
                )));
            }
        }
        if seen.len() != (self.max_slots - 1) as usize {
            return Err(CoreError::Engine(format!(
                "state slot pool accounts for {} slots instead of {}",
                seen.len(),
                self.max_slots - 1
            )));
        }
        Ok(())
    }
}

const LRU_NONE: usize = usize::MAX;

#[derive(Clone, Debug)]
struct CheckpointNode {
    digest: Digest16,
    payload: Vec<u8>,
    nbytes: usize,
    prev: usize,
    next: usize,
    alive: bool,
}

/// Bounded LRU store of recurrent state checkpoints indexed by `Digest16`.
///
/// Uses an arena-indexed doubly-linked list (O(1) get/put/evict, zero `Rc<RefCell>`).
#[derive(Clone, Debug)]
pub struct StateCheckpointStore {
    max_bytes: usize,
    stride_blocks: usize,
    nodes: Vec<CheckpointNode>,
    free_nodes: Vec<usize>,
    by_digest: FxHashMap<Digest16, usize>,
    head: usize, // oldest (LRU)
    tail: usize, // newest (MRU)
    current_bytes: usize,
    hits: u64,
    misses: u64,
    evictions: u64,
}

impl StateCheckpointStore {
    /// Create a checkpoint store capped at `max_bytes` with checkpoint interval `stride_blocks >= 1`.
    pub fn new(max_bytes: usize, stride_blocks: usize) -> Result<Self, CoreError> {
        if stride_blocks == 0 {
            return Err(CoreError::InvalidArgument(
                "stride_blocks must be >= 1".to_string(),
            ));
        }
        Ok(Self {
            max_bytes,
            stride_blocks,
            nodes: Vec::new(),
            free_nodes: Vec::new(),
            by_digest: FxHashMap::default(),
            head: LRU_NONE,
            tail: LRU_NONE,
            current_bytes: 0,
            hits: 0,
            misses: 0,
            evictions: 0,
        })
    }

    #[inline]
    pub const fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    #[inline]
    pub const fn stride_blocks(&self) -> usize {
        self.stride_blocks
    }

    #[inline]
    pub const fn current_bytes(&self) -> usize {
        self.current_bytes
    }

    #[inline]
    pub fn count(&self) -> usize {
        self.by_digest.len()
    }

    #[inline]
    pub const fn hits(&self) -> u64 {
        self.hits
    }

    #[inline]
    pub const fn misses(&self) -> u64 {
        self.misses
    }

    #[inline]
    pub const fn evictions(&self) -> u64 {
        self.evictions
    }

    #[inline]
    pub const fn should_checkpoint(&self, block_index: usize) -> bool {
        (block_index + 1).is_multiple_of(self.stride_blocks)
    }

    #[inline]
    pub fn contains(&self, digest: Digest16) -> bool {
        self.by_digest.contains_key(&digest)
    }

    /// Look up `digest`, promoting it to MRU on hit.
    pub fn get(&mut self, digest: Digest16) -> Option<&[u8]> {
        let Some(&idx) = self.by_digest.get(&digest) else {
            self.misses += 1;
            return None;
        };
        self.move_to_tail(idx);
        self.hits += 1;
        Some(&self.nodes[idx].payload)
    }

    /// Insert or replace `digest` with `payload` accounted as `nbytes`.
    ///
    /// Evicts oldest entries until `nbytes` fits within `max_bytes`. Returns `false` if
    /// `nbytes > max_bytes`.
    pub fn put(&mut self, digest: Digest16, payload: Vec<u8>, nbytes: usize) -> bool {
        if nbytes > self.max_bytes {
            return false;
        }
        if let Some(existing_idx) = self.by_digest.remove(&digest) {
            self.unlink(existing_idx);
            self.current_bytes -= self.nodes[existing_idx].nbytes;
            self.nodes[existing_idx].alive = false;
            self.nodes[existing_idx].payload.clear();
            self.free_nodes.push(existing_idx);
        }
        while self.head != LRU_NONE && self.current_bytes + nbytes > self.max_bytes {
            let victim = self.head;
            let victim_digest = self.nodes[victim].digest;
            self.unlink(victim);
            self.by_digest.remove(&victim_digest);
            self.current_bytes -= self.nodes[victim].nbytes;
            self.nodes[victim].alive = false;
            self.nodes[victim].payload.clear();
            self.free_nodes.push(victim);
            self.evictions += 1;
        }
        let idx = if let Some(slot) = self.free_nodes.pop() {
            self.nodes[slot] = CheckpointNode {
                digest,
                payload,
                nbytes,
                prev: LRU_NONE,
                next: LRU_NONE,
                alive: true,
            };
            slot
        } else {
            let slot = self.nodes.len();
            self.nodes.push(CheckpointNode {
                digest,
                payload,
                nbytes,
                prev: LRU_NONE,
                next: LRU_NONE,
                alive: true,
            });
            slot
        };
        self.push_tail(idx);
        self.by_digest.insert(digest, idx);
        self.current_bytes += nbytes;
        true
    }

    /// Drop all stored checkpoints.
    pub fn clear(&mut self) {
        self.nodes.clear();
        self.free_nodes.clear();
        self.by_digest.clear();
        self.head = LRU_NONE;
        self.tail = LRU_NONE;
        self.current_bytes = 0;
    }

    /// Verify byte accounting and LRU links.
    pub fn check_integrity(&self) -> Result<(), CoreError> {
        let mut total_bytes = 0usize;
        let mut visited = 0usize;
        let mut cur = self.head;
        let mut prev = LRU_NONE;
        while cur != LRU_NONE {
            if visited > self.by_digest.len() {
                return Err(CoreError::Engine(
                    "state checkpoint store LRU cycle detected".to_string(),
                ));
            }
            let node = &self.nodes[cur];
            if !node.alive || node.prev != prev {
                return Err(CoreError::Engine(
                    "state checkpoint store LRU links inconsistent".to_string(),
                ));
            }
            total_bytes += node.nbytes;
            visited += 1;
            prev = cur;
            cur = node.next;
        }
        if prev != self.tail || visited != self.by_digest.len() {
            return Err(CoreError::Engine(
                "state checkpoint store count/tail mismatch".to_string(),
            ));
        }
        if total_bytes != self.current_bytes || self.current_bytes > self.max_bytes {
            return Err(CoreError::Engine(format!(
                "state checkpoint store bytes mismatch: tracked {}, actual {}, max {}",
                self.current_bytes, total_bytes, self.max_bytes
            )));
        }
        Ok(())
    }

    fn push_tail(&mut self, idx: usize) {
        self.nodes[idx].prev = self.tail;
        self.nodes[idx].next = LRU_NONE;
        if self.tail != LRU_NONE {
            self.nodes[self.tail].next = idx;
        } else {
            self.head = idx;
        }
        self.tail = idx;
    }

    fn unlink(&mut self, idx: usize) {
        let prev = self.nodes[idx].prev;
        let next = self.nodes[idx].next;
        if prev != LRU_NONE {
            self.nodes[prev].next = next;
        } else {
            self.head = next;
        }
        if next != LRU_NONE {
            self.nodes[next].prev = prev;
        } else {
            self.tail = prev;
        }
        self.nodes[idx].prev = LRU_NONE;
        self.nodes[idx].next = LRU_NONE;
    }

    fn move_to_tail(&mut self, idx: usize) {
        if self.tail == idx {
            return;
        }
        self.unlink(idx);
        self.push_tail(idx);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn state_slot_pool_lifecycle() {
        let mut pool = StateSlotPool::new(4).unwrap();
        let r1 = ReqKey::new(0, 1);
        let r2 = ReqKey::new(1, 1);
        let r3 = ReqKey::new(2, 1);
        let r4 = ReqKey::new(3, 1);

        assert_eq!(pool.allocate(r1), Some(1));
        assert_eq!(pool.allocate(r1), Some(1));
        assert_eq!(pool.allocate(r2), Some(2));
        assert_eq!(pool.allocate(r3), Some(3));
        assert_eq!(pool.allocate(r4), None);
        pool.check_integrity().unwrap();

        assert_eq!(pool.release(r2), Some(2));
        assert_eq!(pool.allocate(r4), Some(2));
        pool.check_integrity().unwrap();
    }

    #[test]
    fn checkpoint_store_lru_eviction() {
        let mut store = StateCheckpointStore::new(100, 2).unwrap();
        assert!(!store.should_checkpoint(0));
        assert!(store.should_checkpoint(1));

        let d1 = Digest16([1; 16]);
        let d2 = Digest16([2; 16]);
        let d3 = Digest16([3; 16]);

        assert!(store.put(d1, vec![1; 40], 40));
        assert!(store.put(d2, vec![2; 40], 40));
        assert_eq!(store.get(d1).unwrap().len(), 40); // promote d1 -> d2 is now LRU
        assert!(store.put(d3, vec![3; 40], 40)); // evicts d2

        assert!(store.contains(d1));
        assert!(!store.contains(d2));
        assert!(store.contains(d3));
        assert_eq!(store.evictions(), 1);
        assert_eq!(store.hits(), 1);
        assert_eq!(store.current_bytes(), 80);
        store.check_integrity().unwrap();
    }
}
