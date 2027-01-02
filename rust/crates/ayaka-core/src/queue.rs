//! 4-ary heap `DaryQueue` supporting FCFS, Priority, and SLO-Slack policies with O(1) lazy
//! removal and anti-starvation bypass promotion.
//!
//! Matches `python/ayaka/scheduler/queue.py` ordering semantics exactly.

use rustc_hash::FxHashMap;

use crate::error::CoreError;
use crate::types::ReqKey;

const ARITY: usize = 4;
const DEFAULT_PREFILL_US_PER_TOKEN: i64 = 100;

/// Waiting queue ordering policy.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum QueuePolicy {
    Fcfs,
    Priority,
    SloSlack,
}

/// Sort key for a queued request: `(lane, tier, metric, seq)`.
///
/// Smaller keys are served first; equal keys break ties by monotonic sequence number.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub struct QueueKey {
    pub lane: i32,
    pub tier: i32,
    pub metric: i64,
    pub seq: u64,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
struct HeapEntry {
    sort_key: QueueKey,
    req: ReqKey,
}

#[derive(Copy, Clone, Debug)]
struct LiveEntry {
    sort_key: QueueKey,
    priority: i32,
    arrival_seq: u64,
    bypass_count: u32,
}

/// 4-ary min-heap waiting queue with O(1) lazy removal and optional anti-starvation aging.
#[derive(Clone, Debug)]
pub struct DaryQueue {
    policy: QueuePolicy,
    max_bypasses: Option<u32>,
    heap: Vec<HeapEntry>,
    live: FxHashMap<ReqKey, LiveEntry>,
    counter: u64,
}

impl DaryQueue {
    /// Construct an empty 4-ary queue with `policy` and optional `max_bypasses >= 1`.
    pub fn new(policy: QueuePolicy, max_bypasses: Option<u32>) -> Result<Self, CoreError> {
        if let Some(0) = max_bypasses {
            return Err(CoreError::InvalidArgument(
                "max_bypasses must be >= 1".to_string(),
            ));
        }
        Ok(Self {
            policy,
            max_bypasses,
            heap: Vec::new(),
            live: FxHashMap::default(),
            counter: 0,
        })
    }

    #[inline]
    pub const fn policy(&self) -> QueuePolicy {
        self.policy
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.live.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.live.is_empty()
    }

    #[inline]
    pub fn contains(&self, req: ReqKey) -> bool {
        self.live.contains_key(&req)
    }

    #[inline]
    pub fn bypass_count(&self, req: ReqKey) -> u32 {
        self.live.get(&req).map_or(0, |e| e.bypass_count)
    }

    /// Push a waiting request onto the 4-ary heap.
    pub fn push(
        &mut self,
        req: ReqKey,
        priority: i32,
        prompt_len: u32,
        deadline_us: Option<i64>,
    ) -> Result<(), CoreError> {
        self.push_with_slo(req, priority, prompt_len, deadline_us, None, None)
    }

    /// Push a waiting request with optional TTFT target and measured prefill estimate.
    pub fn push_with_slo(
        &mut self,
        req: ReqKey,
        priority: i32,
        prompt_len: u32,
        deadline_us: Option<i64>,
        ttft_target_us: Option<i64>,
        est_prefill_us: Option<i64>,
    ) -> Result<(), CoreError> {
        if self.live.contains_key(&req) {
            return Err(CoreError::Engine(format!(
                "request {req:?} is already queued"
            )));
        }
        self.counter += 1;
        let seq = self.counter;
        let sort_key = self.compute_key(
            priority,
            prompt_len,
            deadline_us,
            ttft_target_us,
            est_prefill_us,
            seq,
        );
        self.live.insert(
            req,
            LiveEntry {
                sort_key,
                priority,
                arrival_seq: seq,
                bypass_count: 0,
            },
        );
        self.heap_push(HeapEntry { sort_key, req });
        Ok(())
    }

    /// Peek at the next request in service order without removing it.
    pub fn peek(&mut self) -> Option<ReqKey> {
        self.drop_stale();
        self.heap.first().map(|e| e.req)
    }

    /// Pop the highest-priority request, applying anti-starvation bypass aging if enabled.
    pub fn pop(&mut self) -> Option<ReqKey> {
        self.drop_stale();
        let entry = self.heap_pop()?;
        let popped = self.live.remove(&entry.req)?;
        if self.max_bypasses.is_some() {
            self.record_bypasses(popped.priority, popped.arrival_seq);
        }
        Some(entry.req)
    }

    /// O(1) lazy removal of `req` from the queue.
    pub fn remove(&mut self, req: ReqKey) -> bool {
        self.live.remove(&req).is_some()
    }

    /// Return all currently waiting keys in service order.
    pub fn ordered_keys(&self) -> Vec<ReqKey> {
        let mut items: Vec<(QueueKey, ReqKey)> = self
            .live
            .iter()
            .map(|(&req, entry)| (entry.sort_key, req))
            .collect();
        items.sort_by_key(|&(k, _)| k);
        items.into_iter().map(|(_, req)| req).collect()
    }

    // -- internal 4-ary heap operations -------------------------------------------------------

    fn compute_key(
        &self,
        priority: i32,
        prompt_len: u32,
        deadline_us: Option<i64>,
        ttft_target_us: Option<i64>,
        est_prefill_us: Option<i64>,
        seq: u64,
    ) -> QueueKey {
        match self.policy {
            QueuePolicy::Fcfs => QueueKey {
                lane: 0,
                tier: 0,
                metric: 0,
                seq,
            },
            QueuePolicy::Priority => QueueKey {
                lane: -priority,
                tier: 0,
                metric: 0,
                seq,
            },
            QueuePolicy::SloSlack => {
                let lane = -priority;
                let due_us = match (ttft_target_us, deadline_us) {
                    (Some(t), Some(d)) => Some(t.min(d)),
                    (Some(t), None) => Some(t),
                    (None, Some(d)) => Some(d),
                    (None, None) => None,
                };
                match due_us {
                    Some(due) => {
                        let est_prefill = est_prefill_us.unwrap_or_else(|| {
                            i64::from(prompt_len) * DEFAULT_PREFILL_US_PER_TOKEN
                        });
                        QueueKey {
                            lane,
                            tier: 0,
                            metric: due - est_prefill,
                            seq,
                        }
                    }
                    None => QueueKey {
                        lane,
                        tier: 1,
                        metric: 0,
                        seq,
                    },
                }
            }
        }
    }

    fn record_bypasses(&mut self, popped_priority: i32, popped_arrival: u64) {
        let Some(limit) = self.max_bypasses else {
            return;
        };
        let mut promoted: Vec<(ReqKey, QueueKey)> = Vec::new();
        for (&req, entry) in &mut self.live {
            if entry.priority != popped_priority {
                continue;
            }
            if entry.arrival_seq < popped_arrival {
                entry.bypass_count += 1;
                if entry.bypass_count >= limit && entry.sort_key.tier != -1 {
                    self.counter += 1;
                    let new_key = QueueKey {
                        lane: -entry.priority,
                        tier: -1,
                        metric: entry.arrival_seq as i64,
                        seq: self.counter,
                    };
                    entry.sort_key = new_key;
                    promoted.push((req, new_key));
                }
            }
        }
        for (req, sort_key) in promoted {
            self.heap_push(HeapEntry { sort_key, req });
        }
    }

    fn drop_stale(&mut self) {
        while let Some(&top) = self.heap.first() {
            if let Some(live) = self.live.get(&top.req) {
                if live.sort_key == top.sort_key {
                    return;
                }
            }
            self.heap_pop();
        }
    }

    fn heap_push(&mut self, entry: HeapEntry) {
        let mut idx = self.heap.len();
        self.heap.push(entry);
        while idx > 0 {
            let parent = (idx - 1) / ARITY;
            if self.heap[idx].sort_key < self.heap[parent].sort_key {
                self.heap.swap(idx, parent);
                idx = parent;
            } else {
                break;
            }
        }
    }

    fn heap_pop(&mut self) -> Option<HeapEntry> {
        if self.heap.is_empty() {
            return None;
        }
        let min = self.heap.swap_remove(0);
        if !self.heap.is_empty() {
            self.sift_down(0);
        }
        Some(min)
    }

    fn sift_down(&mut self, mut idx: usize) {
        let len = self.heap.len();
        loop {
            let first_child = idx * ARITY + 1;
            if first_child >= len {
                break;
            }
            let last_child = (first_child + ARITY).min(len);
            let mut best = first_child;
            for child in (first_child + 1)..last_child {
                if self.heap[child].sort_key < self.heap[best].sort_key {
                    best = child;
                }
            }
            if self.heap[best].sort_key < self.heap[idx].sort_key {
                self.heap.swap(idx, best);
                idx = best;
            } else {
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dary_queue_fcfs_priority_and_lazy_remove() {
        let mut q = DaryQueue::new(QueuePolicy::Priority, None).unwrap();
        let r0 = ReqKey::new(0, 1);
        let r1 = ReqKey::new(1, 1);
        let r2 = ReqKey::new(2, 1);
        let r3 = ReqKey::new(3, 1);
        q.push(r0, 0, 10, None).unwrap();
        q.push(r1, 5, 10, None).unwrap();
        q.push(r2, 5, 10, None).unwrap();
        q.push(r3, 2, 10, None).unwrap();

        assert!(q.remove(r1));
        assert_eq!(q.len(), 3);
        assert_eq!(q.pop(), Some(r2));
        assert_eq!(q.pop(), Some(r3));
        assert_eq!(q.pop(), Some(r0));
        assert_eq!(q.pop(), None);
    }

    #[test]
    fn dary_queue_slo_slack_bypass_promotion() {
        let mut q = DaryQueue::new(QueuePolicy::SloSlack, Some(2)).unwrap();
        let old = ReqKey::new(0, 1);
        let tight1 = ReqKey::new(1, 1);
        let tight2 = ReqKey::new(2, 1);
        let tight3 = ReqKey::new(3, 1);

        q.push(old, 0, 10, Some(10_000_000)).unwrap();
        q.push(tight1, 0, 10, Some(1_000_000)).unwrap();
        q.push(tight2, 0, 10, Some(2_000_000)).unwrap();
        q.push(tight3, 0, 10, Some(3_000_000)).unwrap();

        assert_eq!(q.pop(), Some(tight1));
        assert_eq!(q.bypass_count(old), 1);
        assert_eq!(q.pop(), Some(tight2));
        // After 2 bypasses, `old` is promoted to lane head ahead of `tight3`.
        assert_eq!(q.pop(), Some(old));
        assert_eq!(q.pop(), Some(tight3));
    }
}
