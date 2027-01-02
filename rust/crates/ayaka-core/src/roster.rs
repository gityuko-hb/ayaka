//! Flat generational `SlabRoster` with `SlotBitSet` tracking for `running_prefill` and
//! `running_decode`. Zero `Rc<RefCell>`, zero `unsafe`.

use std::collections::VecDeque;

use rustc_hash::FxHashMap;

use crate::error::CoreError;
use crate::types::ReqKey;

/// Compact bitset indexed by slab slot index, iterated via `trailing_zeros()`.
#[derive(Clone, Debug, Default)]
pub struct SlotBitSet {
    words: Vec<u64>,
    count: usize,
}

impl SlotBitSet {
    /// Ensure capacity for at least `num_bits` indices.
    pub fn ensure_capacity(&mut self, num_bits: usize) {
        let needed = num_bits.div_ceil(64);
        if self.words.len() < needed {
            self.words.resize(needed, 0);
        }
    }

    /// Set bit `idx`. Returns `true` if the bit changed from 0 to 1.
    #[inline]
    pub fn set(&mut self, idx: usize) -> bool {
        let word_idx = idx / 64;
        if word_idx >= self.words.len() {
            self.words.resize(word_idx + 1, 0);
        }
        let mask = 1u64 << (idx % 64);
        let was_set = (self.words[word_idx] & mask) != 0;
        if !was_set {
            self.words[word_idx] |= mask;
            self.count += 1;
        }
        !was_set
    }

    /// Clear bit `idx`. Returns `true` if the bit changed from 1 to 0.
    #[inline]
    pub fn clear(&mut self, idx: usize) -> bool {
        let word_idx = idx / 64;
        if word_idx >= self.words.len() {
            return false;
        }
        let mask = 1u64 << (idx % 64);
        let was_set = (self.words[word_idx] & mask) != 0;
        if was_set {
            self.words[word_idx] &= !mask;
            self.count -= 1;
        }
        was_set
    }

    /// Test bit `idx`.
    #[inline]
    pub fn contains(&self, idx: usize) -> bool {
        let word_idx = idx / 64;
        if word_idx >= self.words.len() {
            return false;
        }
        (self.words[word_idx] & (1u64 << (idx % 64))) != 0
    }

    /// Number of set bits (O(1)).
    #[inline]
    pub const fn len(&self) -> usize {
        self.count
    }

    /// Whether no bits are set.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Iterate over all set bit indices in ascending order using `trailing_zeros()`.
    pub fn iter_ones(&self) -> SlotBitSetIter<'_> {
        SlotBitSetIter {
            words: &self.words,
            word_idx: 0,
            current: self.words.first().copied().unwrap_or(0),
        }
    }
}

/// Iterator over set bit indices in a `SlotBitSet`.
pub struct SlotBitSetIter<'a> {
    words: &'a [u64],
    word_idx: usize,
    current: u64,
}

impl Iterator for SlotBitSetIter<'_> {
    type Item = usize;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        while self.current == 0 {
            self.word_idx += 1;
            if self.word_idx >= self.words.len() {
                return None;
            }
            self.current = self.words[self.word_idx];
        }
        let tz = self.current.trailing_zeros() as usize;
        self.current &= self.current - 1;
        Some(self.word_idx * 64 + tz)
    }
}

/// Lifecycle status of a live request slot (4-state Local-first contract).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum RequestStatus {
    Waiting,
    Running,
    Preempted,
    Finished,
}

/// Reason a request finished.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum FinishReason {
    Stop,
    Length,
    Cancelled,
    Timeout,
    Error,
}

/// Flat owned request record stored inside `SlabRoster`.
#[derive(Clone, Debug)]
pub struct RequestSlot {
    pub key: ReqKey,
    pub ext_id: String,
    pub status: RequestStatus,
    pub priority: i32,
    pub arrival_us: i64,
    pub deadline_us: Option<i64>,
    pub tbt_slo_ms: Option<f64>,
    pub ttft_target_us: Option<i64>,
    pub est_prefill_us: Option<i64>,
    pub prompt_len: u32,
    pub prefill_target: u32,
    pub computed: u32,
    pub cached_tokens: u32,
    pub max_tokens: u32,
    pub output_len: u32,
    pub row: i32,
    pub prefix_cache: bool,
    pub cache_salt: Option<String>,
    pub ignore_eos: bool,
    pub min_tokens: u32,
    pub stop_token_ids: Vec<u32>,
    pub pending_token: Option<u32>,
    pub tokens: Vec<u32>,
    pub preempted_count: u32,
    pub preempted_since_us: Option<i64>,
    pub preempted_total_us: i64,
    pub abort_reason: Option<FinishReason>,
    pub finish_reason: Option<FinishReason>,
    pub resuming: bool,
}

impl RequestSlot {
    /// Whether the request still has prompt/resume tokens to prefill.
    #[inline]
    pub const fn is_prefilling(&self) -> bool {
        self.computed < self.prefill_target
    }

    /// Remaining tokens this request is allowed to generate.
    #[inline]
    pub fn tokens_left(&self, max_model_len: Option<u32>) -> u32 {
        let by_max = self.max_tokens.saturating_sub(self.output_len);
        match max_model_len {
            Some(limit) => {
                let by_ctx = limit.saturating_sub(self.prompt_len + self.output_len);
                by_max.min(by_ctx)
            }
            None => by_max,
        }
    }
}

/// Parameters for inserting a newly admitted request into `SlabRoster`.
#[derive(Clone, Debug)]
pub struct NewRequest {
    pub ext_id: String,
    pub tokens: Vec<u32>,
    pub max_tokens: u32,
    pub priority: i32,
    pub arrival_us: i64,
    pub deadline_us: Option<i64>,
    pub tbt_slo_ms: Option<f64>,
    pub ttft_target_us: Option<i64>,
    pub est_prefill_us: Option<i64>,
    pub prefix_cache: bool,
    pub cache_salt: Option<String>,
    pub ignore_eos: bool,
    pub min_tokens: u32,
    pub stop_token_ids: Vec<u32>,
}

/// Generational slab owning all live requests, phase bitsets, and FIFO preempted queue.
#[derive(Clone, Debug, Default)]
pub struct SlabRoster {
    slots: Vec<Option<RequestSlot>>,
    generations: Vec<u32>,
    free_slots: Vec<u32>,
    by_ext_id: FxHashMap<String, ReqKey>,
    running_prefill_bits: SlotBitSet,
    running_decode_bits: SlotBitSet,
    running_order: Vec<ReqKey>,
    decode_order: Vec<ReqKey>,
    preempted_order: VecDeque<ReqKey>,
    live_count: usize,
}

impl SlabRoster {
    /// Create an empty roster.
    pub fn new() -> Self {
        Self::default()
    }

    /// Insert a newly waiting request and return its generational `ReqKey`.
    pub fn insert(&mut self, req: NewRequest) -> Result<ReqKey, CoreError> {
        if self.by_ext_id.contains_key(&req.ext_id) {
            return Err(CoreError::InvalidArgument(format!(
                "request id {:?} is already live",
                req.ext_id
            )));
        }
        if req.tokens.is_empty() {
            return Err(CoreError::InvalidArgument(
                "request prompt must contain at least one token".to_string(),
            ));
        }
        let idx = if let Some(reused) = self.free_slots.pop() {
            self.generations[reused as usize] = self.generations[reused as usize].wrapping_add(1);
            reused
        } else {
            let new_idx = u32::try_from(self.slots.len())
                .map_err(|_| CoreError::Capacity("roster slab index overflow".to_string()))?;
            self.slots.push(None);
            self.generations.push(1);
            self.running_prefill_bits.ensure_capacity(self.slots.len());
            self.running_decode_bits.ensure_capacity(self.slots.len());
            new_idx
        };
        let key = ReqKey::new(idx, self.generations[idx as usize]);
        let prompt_len = u32::try_from(req.tokens.len())
            .map_err(|_| CoreError::InvalidArgument("prompt length overflow".to_string()))?;
        let ext_id = req.ext_id;
        self.by_ext_id.insert(ext_id.clone(), key);
        self.slots[idx as usize] = Some(RequestSlot {
            key,
            ext_id,
            status: RequestStatus::Waiting,
            priority: req.priority,
            arrival_us: req.arrival_us,
            deadline_us: req.deadline_us,
            tbt_slo_ms: req.tbt_slo_ms,
            ttft_target_us: req.ttft_target_us,
            est_prefill_us: req.est_prefill_us,
            prompt_len,
            prefill_target: prompt_len,
            computed: 0,
            cached_tokens: 0,
            max_tokens: req.max_tokens,
            output_len: 0,
            row: -1,
            prefix_cache: req.prefix_cache,
            cache_salt: req.cache_salt,
            ignore_eos: req.ignore_eos,
            min_tokens: req.min_tokens,
            stop_token_ids: req.stop_token_ids,
            pending_token: None,
            tokens: req.tokens,
            preempted_count: 0,
            preempted_since_us: None,
            preempted_total_us: 0,
            abort_reason: None,
            finish_reason: None,
            resuming: false,
        });
        self.live_count += 1;
        Ok(key)
    }

    #[inline]
    pub fn key_of(&self, ext_id: &str) -> Option<ReqKey> {
        self.by_ext_id.get(ext_id).copied()
    }

    #[inline]
    pub fn get(&self, key: ReqKey) -> Option<&RequestSlot> {
        let slot = self.slots.get(key.idx as usize)?.as_ref()?;
        if slot.key.gen == key.gen {
            Some(slot)
        } else {
            None
        }
    }

    #[inline]
    pub fn get_mut(&mut self, key: ReqKey) -> Option<&mut RequestSlot> {
        let slot = self.slots.get_mut(key.idx as usize)?.as_mut()?;
        if slot.key.gen == key.gen {
            Some(slot)
        } else {
            None
        }
    }

    #[inline]
    pub const fn live_len(&self) -> usize {
        self.live_count
    }

    #[inline]
    pub fn running_len(&self) -> usize {
        self.running_prefill_bits.len() + self.running_decode_bits.len()
    }

    #[inline]
    pub const fn running_prefill_len(&self) -> usize {
        self.running_prefill_bits.len()
    }

    #[inline]
    pub const fn running_decode_len(&self) -> usize {
        self.running_decode_bits.len()
    }

    #[inline]
    pub fn preempted_len(&self) -> usize {
        self.preempted_order.len()
    }

    #[inline]
    pub fn running_prefill_bits(&self) -> &SlotBitSet {
        &self.running_prefill_bits
    }

    #[inline]
    pub fn running_decode_bits(&self) -> &SlotBitSet {
        &self.running_decode_bits
    }

    /// Running keys in admission order (matches Python `dict` insertion order).
    #[inline]
    pub fn running_order(&self) -> &[ReqKey] {
        &self.running_order
    }

    /// Order in which requests became ready for decode, including resumed requests.
    pub fn decode_order(&self) -> &[ReqKey] {
        &self.decode_order
    }

    /// Mark `key` as `Running` in the appropriate phase bitset (`prefill` or `decode`).
    pub fn mark_running(&mut self, key: ReqKey, row: u32) -> Result<(), CoreError> {
        let is_prefilling = {
            let slot = self.get_mut(key).ok_or_else(|| {
                CoreError::InvalidArgument(format!("stale or missing request {key:?}"))
            })?;
            slot.status = RequestStatus::Running;
            slot.row = row as i32;
            slot.is_prefilling()
        };
        let idx = key.idx as usize;
        if is_prefilling {
            if self.running_decode_bits.contains(idx) {
                self.decode_order.retain(|&k| k != key);
                self.running_decode_bits.clear(idx);
            }
            self.running_prefill_bits.set(idx);
        } else {
            self.mark_decode(key)?;
        }
        if !self.running_order.contains(&key) {
            self.running_order.push(key);
        }
        Ok(())
    }

    /// Move a running request from `running_prefill` bitset to `running_decode` bitset.
    pub fn mark_decode(&mut self, key: ReqKey) -> Result<(), CoreError> {
        if self.get(key).is_none() {
            return Err(CoreError::InvalidArgument(format!(
                "stale or missing request {key:?}"
            )));
        }
        let idx = key.idx as usize;
        self.running_prefill_bits.clear(idx);
        if !self.running_decode_bits.contains(idx) {
            self.running_decode_bits.set(idx);
            self.decode_order.push(key);
        }
        Ok(())
    }

    /// Move a running request to `Preempted` (caller frees its KV blocks).
    pub fn preempt(&mut self, key: ReqKey, now_us: i64) -> Result<(), CoreError> {
        let slot = self.get_mut(key).ok_or_else(|| {
            CoreError::InvalidArgument(format!("stale or missing request {key:?}"))
        })?;
        slot.status = RequestStatus::Preempted;
        slot.row = -1;
        slot.computed = 0;
        slot.prefill_target = slot.tokens.len() as u32;
        slot.pending_token = None;
        slot.resuming = true;
        slot.preempted_count += 1;
        slot.preempted_since_us = Some(now_us);
        let idx = key.idx as usize;
        self.running_prefill_bits.clear(idx);
        self.running_decode_bits.clear(idx);
        self.running_order.retain(|&k| k != key);
        self.decode_order.retain(|&k| k != key);
        self.preempted_order.push_back(key);
        Ok(())
    }

    /// Peek at the oldest preempted request.
    pub fn peek_preempted(&self) -> Option<ReqKey> {
        self.preempted_order.front().copied()
    }

    /// Pop the oldest preempted request (when resuming).
    pub fn pop_preempted(&mut self, now_us: i64) -> Option<ReqKey> {
        let key = self.preempted_order.pop_front()?;
        if let Some(slot) = self.get_mut(key) {
            if let Some(since) = slot.preempted_since_us.take() {
                slot.preempted_total_us += (now_us - since).max(0);
            }
        }
        Some(key)
    }

    /// Remove `key` from all active sets and recycle its slab slot.
    pub fn finish(&mut self, key: ReqKey, reason: FinishReason) -> Option<RequestSlot> {
        let mut slot = self.slots.get_mut(key.idx as usize)?.take()?;
        if slot.key.gen != key.gen {
            // Put it back if generation did not match.
            self.slots[key.idx as usize] = Some(slot);
            return None;
        }
        slot.status = RequestStatus::Finished;
        slot.finish_reason = Some(reason);
        self.by_ext_id.remove(&slot.ext_id);
        let idx = key.idx as usize;
        self.running_prefill_bits.clear(idx);
        self.running_decode_bits.clear(idx);
        self.running_order.retain(|&k| k != key);
        self.decode_order.retain(|&k| k != key);
        self.preempted_order.retain(|&k| k != key);
        self.live_count -= 1;
        self.free_slots.push(key.idx);
        Some(slot)
    }

    /// Iterate keys currently in `running_prefill` (using `SlotBitSet::iter_ones`).
    pub fn iter_running_prefill(&self) -> impl Iterator<Item = ReqKey> + '_ {
        self.running_prefill_bits
            .iter_ones()
            .filter_map(|idx| self.slots[idx].as_ref().map(|s| s.key))
    }

    /// Iterate keys currently in `running_decode` (using `SlotBitSet::iter_ones`).
    pub fn iter_running_decode(&self) -> impl Iterator<Item = ReqKey> + '_ {
        self.running_decode_bits
            .iter_ones()
            .filter_map(|idx| self.slots[idx].as_ref().map(|s| s.key))
    }

    /// Iterate all live keys.
    pub fn iter_live(&self) -> impl Iterator<Item = ReqKey> + '_ {
        self.slots.iter().filter_map(|s| s.as_ref().map(|r| r.key))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slot_bitset_and_slab_roster_transitions() {
        let mut roster = SlabRoster::new();
        let k0 = roster
            .insert(NewRequest {
                ext_id: "r0".to_string(),
                tokens: vec![1, 2, 3, 4],
                max_tokens: 8,
                priority: 0,
                arrival_us: 10,
                deadline_us: None,
                tbt_slo_ms: None,
                ttft_target_us: None,
                est_prefill_us: None,
                prefix_cache: true,
                cache_salt: None,
                ignore_eos: false,
                min_tokens: 0,
                stop_token_ids: vec![],
            })
            .unwrap();
        let k1 = roster
            .insert(NewRequest {
                ext_id: "r1".to_string(),
                tokens: vec![5, 6],
                max_tokens: 8,
                priority: 1,
                arrival_us: 20,
                deadline_us: None,
                tbt_slo_ms: None,
                ttft_target_us: None,
                est_prefill_us: None,
                prefix_cache: true,
                cache_salt: None,
                ignore_eos: false,
                min_tokens: 0,
                stop_token_ids: vec![],
            })
            .unwrap();

        roster.mark_running(k0, 0).unwrap();
        roster.mark_running(k1, 1).unwrap();
        assert_eq!(roster.running_prefill_len(), 2);
        assert_eq!(roster.running_decode_len(), 0);
        assert_eq!(
            roster.iter_running_prefill().collect::<Vec<_>>(),
            vec![k0, k1]
        );

        roster.mark_decode(k0).unwrap();
        assert_eq!(roster.running_prefill_len(), 1);
        assert_eq!(roster.running_decode_len(), 1);
        assert_eq!(roster.iter_running_decode().collect::<Vec<_>>(), vec![k0]);

        roster.preempt(k1, 100).unwrap();
        assert_eq!(roster.preempted_len(), 1);
        assert_eq!(roster.peek_preempted(), Some(k1));
        assert_eq!(roster.pop_preempted(150), Some(k1));
        assert_eq!(roster.get(k1).unwrap().preempted_total_us, 50);

        let done = roster.finish(k0, FinishReason::Stop).unwrap();
        assert_eq!(done.ext_id, "r0");
        assert!(roster.get(k0).is_none());

        // Reusing slot 0 bumps generation so old ReqKey remains invalid.
        let k2 = roster
            .insert(NewRequest {
                ext_id: "r2".to_string(),
                tokens: vec![9],
                max_tokens: 4,
                priority: 0,
                arrival_us: 200,
                deadline_us: None,
                tbt_slo_ms: None,
                ttft_target_us: None,
                est_prefill_us: None,
                prefix_cache: false,
                cache_salt: None,
                ignore_eos: false,
                min_tokens: 0,
                stop_token_ids: vec![],
            })
            .unwrap();
        assert_eq!(k2.idx, 0);
        assert_eq!(k2.gen, 2);
        assert!(roster.get(k0).is_none());
        assert!(roster.get(k2).is_some());
    }
}
