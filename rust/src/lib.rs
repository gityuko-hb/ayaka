//! Flat Structure-of-Arrays (SoA) `BlockLedger` for cache ownership and eviction.
//!
//! All counters (`free_count`, `cached_count`, `pinned_count`, `evictions`) are maintained in O(1).
//! Free blocks form an intrusive doubly-linked list (leaf-first LRU when chains are freed in
//! reverse order). Evicted `(block_id, digest)` pairs are buffered in `evicted_out` so callers
//! can drain them in batches without per-block closure allocations.

use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, Eq, PartialEq)]
pub enum LedgerError {
    InvalidArgument(String),
    Capacity(String),
    Engine(String),
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct Digest16(pub [u8; 16]);

#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct BlockId(pub u32);

impl BlockId {
    fn index(self) -> usize {
        self.0 as usize
    }
    fn is_padding(self) -> bool {
        self.0 == 0
    }
}
const NONE: u32 = u32::MAX;
const FLAG_QUEUED: u8 = 1 << 0;

/// Flat SoA block ledger tracking references, pins, digests, and leaf-first LRU free queue.
#[derive(Clone, Debug)]
pub struct BlockLedger {
    num_blocks: u32,
    ref_cnt: Vec<u32>,
    pin_cnt: Vec<u32>,
    prev: Vec<u32>,
    next: Vec<u32>,
    flags: Vec<u8>,
    digests: Vec<Option<Digest16>>,
    by_digest: HashMap<Digest16, u32>,
    head: u32,
    tail: u32,
    free_count: u32,
    cached_count: u32,
    pinned_count: u32,
    evictions: u64,
    evicted_out: Vec<(u32, Digest16)>,
}

impl BlockLedger {
    /// Create a ledger of `num_blocks` blocks (including padding block 0); requires `num_blocks >= 2`.
    pub fn new(num_blocks: u32) -> Result<Self, LedgerError> {
        if num_blocks < 2 {
            return Err(LedgerError::InvalidArgument(format!(
                "num_blocks must be >= 2, got {num_blocks}"
            )));
        }
        let n = num_blocks as usize;
        let mut ledger = Self {
            num_blocks,
            ref_cnt: vec![0; n],
            pin_cnt: vec![0; n],
            prev: vec![NONE; n],
            next: vec![NONE; n],
            flags: vec![0; n],
            digests: vec![None; n],
            by_digest: HashMap::default(),
            head: NONE,
            tail: NONE,
            free_count: 0,
            cached_count: 0,
            pinned_count: 0,
            evictions: 0,
            evicted_out: Vec::new(),
        };
        for block_id in 1..num_blocks {
            ledger.push_tail(block_id);
        }
        Ok(ledger)
    }

    // -- O(1) readers -------------------------------------------------------------------------

    #[inline]
    pub const fn num_blocks(&self) -> u32 {
        self.num_blocks
    }

    #[inline]
    pub const fn usable_blocks(&self) -> u32 {
        self.num_blocks - 1
    }

    #[inline]
    pub const fn free_count(&self) -> u32 {
        self.free_count
    }

    #[inline]
    pub const fn cached_count(&self) -> u32 {
        self.cached_count
    }

    #[inline]
    pub const fn pinned_count(&self) -> u32 {
        self.pinned_count
    }

    #[inline]
    pub const fn evictions(&self) -> u64 {
        self.evictions
    }

    pub fn ref_count(&self, block_id: BlockId) -> Result<u32, LedgerError> {
        self.check_id(block_id)?;
        Ok(self.ref_cnt[block_id.index()])
    }

    pub fn pin_count(&self, block_id: BlockId) -> Result<u32, LedgerError> {
        self.check_id(block_id)?;
        Ok(self.pin_cnt[block_id.index()])
    }

    pub fn is_pinned(&self, block_id: BlockId) -> Result<bool, LedgerError> {
        self.check_id(block_id)?;
        Ok(self.pin_cnt[block_id.index()] > 0)
    }

    pub fn is_free(&self, block_id: BlockId) -> Result<bool, LedgerError> {
        self.check_id(block_id)?;
        Ok((self.flags[block_id.index()] & FLAG_QUEUED) != 0)
    }

    pub fn digest_of(&self, block_id: BlockId) -> Result<Option<Digest16>, LedgerError> {
        self.check_id(block_id)?;
        Ok(self.digests[block_id.index()])
    }

    #[inline]
    pub fn lookup(&self, digest: Digest16) -> Option<BlockId> {
        self.by_digest.get(&digest).copied().map(BlockId)
    }

    /// Return the free queue from head (reused first) to tail (reused last).
    pub fn free_queue(&self) -> Vec<BlockId> {
        let mut out = Vec::with_capacity(self.free_count as usize);
        let mut cur = self.head;
        while cur != NONE {
            out.push(BlockId(cur));
            cur = self.next[cur as usize];
        }
        out
    }

    /// Drain evicted `(block_id, digest)` records accumulated since the last call.
    pub fn take_evicted(&mut self) -> Vec<(u32, Digest16)> {
        core::mem::take(&mut self.evicted_out)
    }

    // -- mutations ----------------------------------------------------------------------------

    /// Allocate the head of the free queue (`ref_cnt = 1`), evicting its digest if cached.
    pub fn allocate(&mut self) -> Result<BlockId, LedgerError> {
        if self.free_count == 0 {
            return Err(LedgerError::Capacity("no free block".to_string()));
        }
        let raw = self.head;
        self.unlink(raw);
        let idx = raw as usize;
        if let Some(digest) = self.digests[idx].take() {
            self.by_digest.remove(&digest);
            self.evicted_out.push((raw, digest));
            self.evictions += 1;
        }
        self.ref_cnt[idx] = 1;
        Ok(BlockId(raw))
    }

    /// All-or-nothing batch allocation of `count` blocks into `out`.
    pub fn allocate_batch(
        &mut self,
        count: usize,
        out: &mut Vec<BlockId>,
    ) -> Result<(), LedgerError> {
        if count > self.free_count as usize {
            return Err(LedgerError::Capacity(format!(
                "requested {count} blocks, only {} free",
                self.free_count
            )));
        }
        out.reserve(count);
        for _ in 0..count {
            out.push(self.allocate()?);
        }
        Ok(())
    }

    /// Increment reference count on a shared block; unlinks it if currently queued.
    pub fn touch(&mut self, block_id: BlockId) -> Result<(), LedgerError> {
        self.check_id(block_id)?;
        let idx = block_id.index();
        if self.ref_cnt[idx] == 0 {
            if (self.flags[idx] & FLAG_QUEUED) != 0 {
                self.unlink(block_id.0);
            } else if self.pin_cnt[idx] == 0 {
                return Err(LedgerError::Engine(format!(
                    "block {} has no references and is not free",
                    block_id.0
                )));
            }
        }
        self.ref_cnt[idx] = self.ref_cnt[idx]
            .checked_add(1)
            .ok_or_else(|| LedgerError::Capacity("too many references".into()))?;
        Ok(())
    }

    /// Drop one reference; if `ref_cnt == 0 && pin_cnt == 0`, return to head (uncached) or tail (cached).
    pub fn free(&mut self, block_id: BlockId) -> Result<(), LedgerError> {
        self.check_id(block_id)?;
        let idx = block_id.index();
        if self.ref_cnt[idx] == 0 {
            return Err(LedgerError::Engine(format!(
                "block {} is already free",
                block_id.0
            )));
        }
        self.ref_cnt[idx] -= 1;
        if self.ref_cnt[idx] == 0 && self.pin_cnt[idx] == 0 {
            if self.digests[idx].is_none() {
                self.push_head(block_id.0);
            } else {
                self.push_tail(block_id.0);
            }
        }
        Ok(())
    }

    /// Drop one reference on each block in reverse order (leaf-first LRU).
    pub fn free_chain(&mut self, block_ids: &[BlockId]) -> Result<(), LedgerError> {
        let mut releases = HashMap::new();
        for &block in block_ids {
            let count = releases.entry(block).or_insert(0usize);
            *count += 1;
            if *count > self.ref_count(block)? as usize {
                return Err(LedgerError::Engine(format!(
                    "excess releases for block {}",
                    block.0
                )));
            }
        }
        for &block_id in block_ids.iter().rev() {
            self.free(block_id)?;
        }
        Ok(())
    }

    /// Pin a referenced or cached block so LRU eviction skips it.
    pub fn pin(&mut self, block_id: BlockId) -> Result<(), LedgerError> {
        self.check_id(block_id)?;
        let idx = block_id.index();
        if self.ref_cnt[idx] == 0 && self.digests[idx].is_none() {
            return Err(LedgerError::Engine(format!(
                "block {} has no content to pin",
                block_id.0
            )));
        }
        if self.pin_cnt[idx] == 0 {
            if self.ref_cnt[idx] == 0 {
                if (self.flags[idx] & FLAG_QUEUED) == 0 {
                    return Err(LedgerError::Engine(format!(
                        "block {} is unreferenced and not queued",
                        block_id.0
                    )));
                }
                self.unlink(block_id.0);
            }
            self.pinned_count += 1;
        }
        self.pin_cnt[idx] = self.pin_cnt[idx]
            .checked_add(1)
            .ok_or_else(|| LedgerError::Capacity("too many pins".into()))?;
        Ok(())
    }

    /// Release one pin; unreferenced blocks rejoin the free queue at head (uncached) or tail (cached).
    pub fn unpin(&mut self, block_id: BlockId) -> Result<(), LedgerError> {
        self.check_id(block_id)?;
        let idx = block_id.index();
        if self.pin_cnt[idx] == 0 {
            return Err(LedgerError::Engine(format!(
                "block {} is not pinned",
                block_id.0
            )));
        }
        self.pin_cnt[idx] -= 1;
        if self.pin_cnt[idx] == 0 {
            self.pinned_count -= 1;
            if self.ref_cnt[idx] == 0 {
                if self.digests[idx].is_none() {
                    self.push_head(block_id.0);
                } else {
                    self.push_tail(block_id.0);
                }
            }
        }
        Ok(())
    }

    /// Register a referenced block under `digest`. Returns `Ok(false)` if another block already holds it.
    pub fn register(&mut self, block_id: BlockId, digest: Digest16) -> Result<bool, LedgerError> {
        self.check_id(block_id)?;
        let idx = block_id.index();
        if self.ref_cnt[idx] == 0 {
            return Err(LedgerError::Engine(format!(
                "block {} is not referenced and cannot be registered",
                block_id.0
            )));
        }
        if self.digests[idx].is_some() {
            return Err(LedgerError::Engine(format!(
                "block {} is already registered",
                block_id.0
            )));
        }
        if self.by_digest.contains_key(&digest) {
            return Ok(false);
        }
        self.by_digest.insert(digest, block_id.0);
        self.digests[idx] = Some(digest);
        Ok(true)
    }

    /// Verify all internal ledger invariants in one pass.
    pub fn check_integrity(&self) -> Result<(), LedgerError> {
        let mut problems: Vec<String> = Vec::new();
        let mut order: Vec<u32> = Vec::with_capacity(self.free_count as usize);
        let mut seen: HashSet<u32> = HashSet::default();
        let mut cur = self.head;
        let mut previous = NONE;
        let mut broken = false;

        while cur != NONE && order.len() <= self.num_blocks as usize {
            if cur == 0 || cur >= self.num_blocks {
                problems.push(format!("queue link points outside the pool: {cur}"));
                broken = true;
                break;
            }
            if !seen.insert(cur) {
                problems.push(format!("queue has a cycle at block {cur}"));
                broken = true;
                break;
            }
            if self.prev[cur as usize] != previous {
                problems.push(format!(
                    "block {cur} has prev {}, not {previous}",
                    self.prev[cur as usize]
                ));
            }
            order.push(cur);
            previous = cur;
            cur = self.next[cur as usize];
        }
        if !broken && previous != self.tail {
            problems.push(format!(
                "queue ends at {previous} but the tail is {}",
                self.tail
            ));
        }
        if order.len() != self.free_count as usize {
            problems.push(format!(
                "queue holds {} blocks but free_count is {}",
                order.len(),
                self.free_count
            ));
        }
        let cached_seen = order
            .iter()
            .filter(|&&id| self.digests[id as usize].is_some())
            .count() as u32;
        if cached_seen != self.cached_count {
            problems.push(format!(
                "cached_count is {}, expected {cached_seen}",
                self.cached_count
            ));
        }

        let mut pinned_seen = 0u32;
        for candidate in 1..self.num_blocks {
            let idx = candidate as usize;
            let refs = self.ref_cnt[idx];
            let pins = self.pin_cnt[idx];
            let queued = (self.flags[idx] & FLAG_QUEUED) != 0;
            if pins > 0 {
                pinned_seen += 1;
            }
            if queued != seen.contains(&candidate) {
                problems.push(format!(
                    "block {candidate} queued flag disagrees with queue"
                ));
            }
            if queued && (refs != 0 || pins != 0) {
                problems.push(format!(
                    "free block {candidate} has refs={refs} pins={pins}"
                ));
            }
            if !queued && refs == 0 && pins == 0 {
                problems.push(format!(
                    "block {candidate} has no references or pins and is not free (leaked)"
                ));
            }
        }
        if pinned_seen != self.pinned_count {
            problems.push(format!(
                "pinned_count is {}, expected {pinned_seen}",
                self.pinned_count
            ));
        }

        for (&digest, &owner) in &self.by_digest {
            if owner == 0
                || owner >= self.num_blocks
                || self.digests[owner as usize] != Some(digest)
            {
                problems.push(format!(
                    "digest table points at block {owner}, which disagrees"
                ));
            }
        }
        let registered = self.digests.iter().filter(|d| d.is_some()).count();
        if registered != self.by_digest.len() {
            problems.push(format!(
                "{registered} blocks hold digests, the table has {}",
                self.by_digest.len()
            ));
        }

        if self.ref_cnt[0] != 0
            || self.pin_cnt[0] != 0
            || (self.flags[0] & FLAG_QUEUED) != 0
            || self.digests[0].is_some()
        {
            problems.push("the padding block has bookkeeping".to_string());
        }

        if problems.is_empty() {
            Ok(())
        } else {
            Err(LedgerError::Engine(format!(
                "block ledger is inconsistent: {}",
                problems.join("; ")
            )))
        }
    }

    // -- internal intrusive doubly-linked list ------------------------------------------------

    #[inline]
    fn check_id(&self, block_id: BlockId) -> Result<(), LedgerError> {
        if block_id.is_padding() {
            return Err(LedgerError::InvalidArgument(
                "block 0 is the padding block and has no bookkeeping".to_string(),
            ));
        }
        if block_id.0 >= self.num_blocks {
            return Err(LedgerError::InvalidArgument(format!(
                "block id {} is outside 1..{}",
                block_id.0,
                self.num_blocks - 1
            )));
        }
        Ok(())
    }

    #[inline]
    fn push_head(&mut self, block_id: u32) {
        let idx = block_id as usize;
        self.prev[idx] = NONE;
        self.next[idx] = self.head;
        if self.head != NONE {
            self.prev[self.head as usize] = block_id;
        } else {
            self.tail = block_id;
        }
        self.head = block_id;
        self.flags[idx] |= FLAG_QUEUED;
        self.free_count += 1;
        if self.digests[idx].is_some() {
            self.cached_count += 1;
        }
    }

    #[inline]
    fn push_tail(&mut self, block_id: u32) {
        let idx = block_id as usize;
        self.next[idx] = NONE;
        self.prev[idx] = self.tail;
        if self.tail != NONE {
            self.next[self.tail as usize] = block_id;
        } else {
            self.head = block_id;
        }
        self.tail = block_id;
        self.flags[idx] |= FLAG_QUEUED;
        self.free_count += 1;
        if self.digests[idx].is_some() {
            self.cached_count += 1;
        }
    }

    #[inline]
    fn unlink(&mut self, block_id: u32) {
        let idx = block_id as usize;
        let before = self.prev[idx];
        let after = self.next[idx];
        if before != NONE {
            self.next[before as usize] = after;
        } else {
            self.head = after;
        }
        if after != NONE {
            self.prev[after as usize] = before;
        } else {
            self.tail = before;
        }
        self.prev[idx] = NONE;
        self.next[idx] = NONE;
        self.flags[idx] &= !FLAG_QUEUED;
        self.free_count -= 1;
        if self.digests[idx].is_some() {
            self.cached_count -= 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pinned_blocks_wait_for_release_before_eviction() {
        let digests = [Digest16([1; 16]), Digest16([2; 16])];
        let mut ledger = BlockLedger::new(6).unwrap();
        let first = ledger.allocate().unwrap();
        let second = ledger.allocate().unwrap();
        let third = ledger.allocate().unwrap();
        assert_eq!([first.0, second.0, third.0], [1, 2, 3]);

        assert!(ledger.register(first, digests[0]).unwrap());
        assert!(ledger.register(second, digests[1]).unwrap());
        ledger.pin(first).unwrap();
        ledger.free_chain(&[first, second, third]).unwrap();

        let order: Vec<u32> = ledger.free_queue().iter().map(|b| b.0).collect();
        assert_eq!(order, vec![3, 4, 5, 2]);
        assert_eq!(ledger.free_count(), 4);
        assert_eq!(ledger.cached_count(), 1);
        assert_eq!(ledger.pinned_count(), 1);
        assert_eq!(ledger.evictions(), 0);
        ledger.check_integrity().unwrap();

        ledger.unpin(first).unwrap();
        let order: Vec<u32> = ledger.free_queue().iter().map(|b| b.0).collect();
        assert_eq!(order, vec![3, 4, 5, 2, 1]);
        assert_eq!(ledger.free_count(), 5);
        assert_eq!(ledger.cached_count(), 2);
        assert_eq!(ledger.pinned_count(), 0);
        ledger.check_integrity().unwrap();

        let mut batch = Vec::new();
        ledger.allocate_batch(4, &mut batch).unwrap();
        let allocs: Vec<u32> = batch.iter().map(|b| b.0).collect();
        assert_eq!(allocs, vec![3, 4, 5, 2]);
        let order: Vec<u32> = ledger.free_queue().iter().map(|b| b.0).collect();
        assert_eq!(order, vec![1]);
        assert_eq!(ledger.free_count(), 1);
        assert_eq!(ledger.cached_count(), 1);
        assert_eq!(ledger.evictions(), 1);
        assert_eq!(ledger.take_evicted(), vec![(2, digests[1])]);
        ledger.check_integrity().unwrap();
    }

    #[test]
    fn invalid_chain_preserves_all_references() {
        let mut ledger = BlockLedger::new(4).unwrap();
        let first = ledger.allocate().unwrap();
        let second = ledger.allocate().unwrap();
        for invalid in [first, BlockId(0), BlockId(4)] {
            assert!(ledger.free_chain(&[invalid, first, second]).is_err());
            assert_eq!(ledger.ref_count(first).unwrap(), 1);
            assert_eq!(ledger.ref_count(second).unwrap(), 1);
            ledger.check_integrity().unwrap();
        }
        ledger.touch(first).unwrap();
        ledger.free_chain(&[first, first, second]).unwrap();
        assert_eq!(ledger.free_count(), 3);
        ledger.check_integrity().unwrap();
    }

    #[test]
    fn repeated_references_release_once_and_evict_once() {
        let mut ledger = BlockLedger::new(3).unwrap();
        let first = ledger.allocate().unwrap();
        let other = ledger.allocate().unwrap();
        let digest = Digest16([7; 16]);
        assert!(ledger.register(first, digest).unwrap());
        assert!(!ledger.register(other, digest).unwrap());
        ledger.touch(first).unwrap();
        ledger.pin(first).unwrap();
        ledger.free_chain(&[first, first]).unwrap();
        assert_eq!(ledger.ref_count(first).unwrap(), 0);
        assert_eq!(ledger.lookup(digest), Some(first));
        assert!(ledger.free_queue().is_empty());
        ledger.check_integrity().unwrap();
        ledger.unpin(first).unwrap();
        assert_eq!(ledger.free_queue(), vec![first]);
        assert_eq!(ledger.allocate().unwrap(), first);
        assert_eq!(ledger.take_evicted(), vec![(first.0, digest)]);
        assert!(ledger.take_evicted().is_empty());
        assert_eq!(ledger.lookup(digest), None);
        ledger.check_integrity().unwrap();
    }

    #[test]
    fn oversized_allocation_does_not_consume_capacity() {
        let mut ledger = BlockLedger::new(3).unwrap();
        let mut blocks = Vec::new();
        assert!(ledger.allocate_batch(3, &mut blocks).is_err());
        assert!(blocks.is_empty());
        assert_eq!(ledger.free_count(), 2);
        ledger.check_integrity().unwrap();
    }
}
