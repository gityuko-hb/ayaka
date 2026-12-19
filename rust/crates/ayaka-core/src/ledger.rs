//! Flat Structure-of-Arrays (SoA) `BlockLedger` matching `python/ayaka/kvcache/blocks.py`.
//!
//! All counters (`free_count`, `cached_count`, `pinned_count`, `evictions`) are maintained in O(1).
//! Free blocks form an intrusive doubly-linked list (leaf-first LRU when chains are freed in
//! reverse order). Evicted `(block_id, digest)` pairs are buffered in `evicted_out` so callers
//! can drain them in batches without per-block closure allocations.

use rustc_hash::{FxHashMap, FxHashSet};

use crate::error::CoreError;
use crate::types::{BlockId, Digest16};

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
    by_digest: FxHashMap<Digest16, u32>,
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
    pub fn new(num_blocks: u32) -> Result<Self, CoreError> {
        if num_blocks < 2 {
            return Err(CoreError::InvalidArgument(format!(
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
            by_digest: FxHashMap::default(),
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

    pub fn ref_count(&self, block_id: BlockId) -> Result<u32, CoreError> {
        self.check_id(block_id)?;
        Ok(self.ref_cnt[block_id.index()])
    }

    pub fn pin_count(&self, block_id: BlockId) -> Result<u32, CoreError> {
        self.check_id(block_id)?;
        Ok(self.pin_cnt[block_id.index()])
    }

    pub fn is_pinned(&self, block_id: BlockId) -> Result<bool, CoreError> {
        self.check_id(block_id)?;
        Ok(self.pin_cnt[block_id.index()] > 0)
    }

    pub fn is_free(&self, block_id: BlockId) -> Result<bool, CoreError> {
        self.check_id(block_id)?;
        Ok((self.flags[block_id.index()] & FLAG_QUEUED) != 0)
    }

    pub fn digest_of(&self, block_id: BlockId) -> Result<Option<Digest16>, CoreError> {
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
    pub fn allocate(&mut self) -> Result<BlockId, CoreError> {
        if self.free_count == 0 {
            return Err(CoreError::Capacity("no free block".to_string()));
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
    ) -> Result<(), CoreError> {
        if count > self.free_count as usize {
            return Err(CoreError::Capacity(format!(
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
    pub fn touch(&mut self, block_id: BlockId) -> Result<(), CoreError> {
        self.check_id(block_id)?;
        let idx = block_id.index();
        if self.ref_cnt[idx] == 0 {
            if (self.flags[idx] & FLAG_QUEUED) != 0 {
                self.unlink(block_id.0);
            } else if self.pin_cnt[idx] == 0 {
                return Err(CoreError::Engine(format!(
                    "block {} has no references and is not free",
                    block_id.0
                )));
            }
        }
        self.ref_cnt[idx] = self.ref_cnt[idx]
            .checked_add(1)
            .ok_or_else(|| CoreError::Capacity("too many references".into()))?;
        Ok(())
    }

    /// Drop one reference; if `ref_cnt == 0 && pin_cnt == 0`, return to head (uncached) or tail (cached).
    pub fn free(&mut self, block_id: BlockId) -> Result<(), CoreError> {
        self.check_id(block_id)?;
        let idx = block_id.index();
        if self.ref_cnt[idx] == 0 {
            return Err(CoreError::Engine(format!(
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
    pub fn free_chain(&mut self, block_ids: &[BlockId]) -> Result<(), CoreError> {
        let mut releases = FxHashMap::default();
        for &block in block_ids {
            let count = releases.entry(block).or_insert(0usize);
            *count += 1;
            if *count > self.ref_count(block)? as usize {
                return Err(CoreError::Engine(format!(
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
    pub fn pin(&mut self, block_id: BlockId) -> Result<(), CoreError> {
        self.check_id(block_id)?;
        let idx = block_id.index();
        if self.ref_cnt[idx] == 0 && self.digests[idx].is_none() {
            return Err(CoreError::Engine(format!(
                "block {} has no content to pin",
                block_id.0
            )));
        }
        if self.pin_cnt[idx] == 0 {
            if self.ref_cnt[idx] == 0 {
                if (self.flags[idx] & FLAG_QUEUED) == 0 {
                    return Err(CoreError::Engine(format!(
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
            .ok_or_else(|| CoreError::Capacity("too many pins".into()))?;
        Ok(())
    }

    /// Release one pin; unreferenced blocks rejoin the free queue at head (uncached) or tail (cached).
    pub fn unpin(&mut self, block_id: BlockId) -> Result<(), CoreError> {
        self.check_id(block_id)?;
        let idx = block_id.index();
        if self.pin_cnt[idx] == 0 {
            return Err(CoreError::Engine(format!(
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
    pub fn register(&mut self, block_id: BlockId, digest: Digest16) -> Result<bool, CoreError> {
        self.check_id(block_id)?;
        let idx = block_id.index();
        if self.ref_cnt[idx] == 0 {
            return Err(CoreError::Engine(format!(
                "block {} is not referenced and cannot be registered",
                block_id.0
            )));
        }
        if self.digests[idx].is_some() {
            return Err(CoreError::Engine(format!(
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

    /// Rebuild ledger arrays for `new_num_blocks` applying `old_id -> new_id` compaction.
    pub fn apply_resize(
        &mut self,
        new_num_blocks: u32,
        remap: &FxHashMap<u32, u32>,
    ) -> Result<(), CoreError> {
        if new_num_blocks < 2 {
            return Err(CoreError::InvalidArgument(format!(
                "new_num_blocks must be >= 2, got {new_num_blocks}"
            )));
        }
        let n = new_num_blocks as usize;
        let mut new_ref = vec![0u32; n];
        let mut new_pin = vec![0u32; n];
        let mut new_digests: Vec<Option<Digest16>> = vec![None; n];
        let mut new_by_digest: FxHashMap<Digest16, u32> = FxHashMap::default();

        let old_free_order = self.free_queue();
        let mut evicted_cached: u64 = 0;

        for old_id in 1..self.num_blocks {
            let old_idx = old_id as usize;
            let digest = self.digests[old_idx];
            match remap.get(&old_id).copied() {
                None => {
                    if self.ref_cnt[old_idx] > 0 || self.pin_cnt[old_idx] > 0 {
                        return Err(CoreError::Engine(format!(
                            "resize remap dropped active or pinned block {old_id}"
                        )));
                    }
                    if let Some(d) = digest {
                        evicted_cached += 1;
                        self.evicted_out.push((old_id, d));
                    }
                }
                Some(new_id) => {
                    if new_id == 0 || new_id >= new_num_blocks {
                        return Err(CoreError::InvalidArgument(format!(
                            "remapped block id {new_id} is outside 1..{}",
                            new_num_blocks - 1
                        )));
                    }
                    let new_idx = new_id as usize;
                    new_ref[new_idx] = self.ref_cnt[old_idx];
                    new_pin[new_idx] = self.pin_cnt[old_idx];
                    new_digests[new_idx] = digest;
                    if let Some(d) = digest {
                        new_by_digest.insert(d, new_id);
                    }
                }
            }
        }

        let mut preserved_free = Vec::new();
        for old_block in old_free_order {
            if let Some(&new_id) = remap.get(&old_block.0) {
                let idx = new_id as usize;
                if new_ref[idx] == 0 && new_pin[idx] == 0 {
                    preserved_free.push(new_id);
                }
            }
        }

        self.num_blocks = new_num_blocks;
        self.pinned_count = new_pin[1..].iter().filter(|&&p| p > 0).count() as u32;
        self.ref_cnt = new_ref;
        self.pin_cnt = new_pin;
        self.prev = vec![NONE; n];
        self.next = vec![NONE; n];
        self.flags = vec![0; n];
        self.digests = new_digests;
        self.by_digest = new_by_digest;
        self.head = NONE;
        self.tail = NONE;
        self.free_count = 0;
        self.cached_count = 0;
        self.evictions += evicted_cached;

        let mut seen_free: FxHashSet<u32> = FxHashSet::default();
        for new_id in preserved_free {
            seen_free.insert(new_id);
            if self.digests[new_id as usize].is_none() {
                self.push_head(new_id);
            } else {
                self.push_tail(new_id);
            }
        }
        for new_id in 1..new_num_blocks {
            let idx = new_id as usize;
            if !seen_free.contains(&new_id) && self.ref_cnt[idx] == 0 && self.pin_cnt[idx] == 0 {
                if self.digests[idx].is_none() {
                    self.push_head(new_id);
                } else {
                    self.push_tail(new_id);
                }
            }
        }
        self.check_integrity()
    }

    /// Verify all internal ledger invariants in one pass.
    pub fn check_integrity(&self) -> Result<(), CoreError> {
        let mut problems: Vec<String> = Vec::new();
        let mut order: Vec<u32> = Vec::with_capacity(self.free_count as usize);
        let mut seen: FxHashSet<u32> = FxHashSet::default();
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
            Err(CoreError::Engine(format!(
                "block ledger is inconsistent: {}",
                problems.join("; ")
            )))
        }
    }

    // -- internal intrusive doubly-linked list ------------------------------------------------

    #[inline]
    fn check_id(&self, block_id: BlockId) -> Result<(), CoreError> {
        if block_id.is_padding() {
            return Err(CoreError::InvalidArgument(
                "block 0 is the padding block and has no bookkeeping".to_string(),
            ));
        }
        if block_id.0 >= self.num_blocks {
            return Err(CoreError::InvalidArgument(format!(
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
    use crate::hashing::{chain_digests, root_digest, ChainRoot};

    #[test]
    fn matches_python_block_pool_transitions() {
        let root = ChainRoot::new("qwen3-8b", "bf16", "raw", 4).unwrap();
        let d_root = root_digest(&root, None);
        let digests = chain_digests(
            d_root,
            &[10, 20, 30, 40, 50, 60, 70, 80, 90, 100],
            4,
            0,
            b"",
            None,
        );

        let mut ledger = BlockLedger::new(6).unwrap();
        let b1 = ledger.allocate().unwrap();
        let b2 = ledger.allocate().unwrap();
        let b3 = ledger.allocate().unwrap();
        assert_eq!([b1.0, b2.0, b3.0], [1, 2, 3]);

        assert!(ledger.register(b1, digests[0]).unwrap());
        assert!(ledger.register(b2, digests[1]).unwrap());
        ledger.pin(b1).unwrap();
        ledger.free_chain(&[b1, b2, b3]).unwrap();

        let q: Vec<u32> = ledger.free_queue().iter().map(|b| b.0).collect();
        assert_eq!(q, vec![3, 4, 5, 2]);
        assert_eq!(ledger.free_count(), 4);
        assert_eq!(ledger.cached_count(), 1);
        assert_eq!(ledger.pinned_count(), 1);
        assert_eq!(ledger.evictions(), 0);
        ledger.check_integrity().unwrap();

        ledger.unpin(b1).unwrap();
        let q: Vec<u32> = ledger.free_queue().iter().map(|b| b.0).collect();
        assert_eq!(q, vec![3, 4, 5, 2, 1]);
        assert_eq!(ledger.free_count(), 5);
        assert_eq!(ledger.cached_count(), 2);
        assert_eq!(ledger.pinned_count(), 0);
        ledger.check_integrity().unwrap();

        let mut batch = Vec::new();
        ledger.allocate_batch(4, &mut batch).unwrap();
        let allocs: Vec<u32> = batch.iter().map(|b| b.0).collect();
        assert_eq!(allocs, vec![3, 4, 5, 2]);
        let q: Vec<u32> = ledger.free_queue().iter().map(|b| b.0).collect();
        assert_eq!(q, vec![1]);
        assert_eq!(ledger.free_count(), 1);
        assert_eq!(ledger.cached_count(), 1);
        assert_eq!(ledger.evictions(), 1);
        assert_eq!(ledger.take_evicted(), vec![(2, digests[1])]);
        ledger.check_integrity().unwrap();
    }

    #[test]
    fn leaf_first_eviction_and_resize_integrity() {
        let mut ledger = BlockLedger::new(8).unwrap();
        let mut chain = Vec::new();
        ledger.allocate_batch(4, &mut chain).unwrap();
        for (i, &bid) in chain.iter().enumerate() {
            let mut raw = [0u8; 16];
            raw[0] = i as u8 + 1;
            assert!(ledger.register(bid, Digest16(raw)).unwrap());
        }
        // Freeing chain puts leaf (chain[3]) before root (chain[0]) at tail.
        ledger.free_chain(&chain).unwrap();
        let q: Vec<u32> = ledger.free_queue().iter().map(|b| b.0).collect();
        assert_eq!(q, vec![5, 6, 7, 4, 3, 2, 1]);

        // Resize compaction preserving only blocks 1 and 2 as 1 and 2.
        let mut remap = FxHashMap::default();
        remap.insert(1, 1);
        remap.insert(2, 2);
        ledger.apply_resize(5, &remap).unwrap();
        assert_eq!(ledger.num_blocks(), 5);
        assert_eq!(ledger.cached_count(), 2);
        assert_eq!(ledger.evictions(), 2);
        ledger.check_integrity().unwrap();
    }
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
