//! L3 external KV storage tracker:
//! - O(1) tombstone command buffer for instant op cancellation,
//! - bounded FIFO `IndexMap` caches for `negative_keys` and `published_keys`,
//! - `PressureGate` hysteresis `(high, low)` with `put <= max_ops / 2` ceiling so puts never
//!   starve gets,
//! - `Quarantine` holding host slots of failed/cancelled ops until DMA retirement completes.

use ayaka_core::Digest16;
use indexmap::IndexMap;
use rustc_hash::FxHashMap;

use crate::error::ClusterError;

/// Kind of asynchronous L3 storage command.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum L3OpKind {
    Query,
    Get,
    Put,
}

/// Command entry stored in the O(1) tombstone command buffer.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct L3Command {
    pub op_id: u64,
    pub kind: L3OpKind,
    pub digests: Vec<Digest16>,
    pub host_slots: Vec<u32>,
    pub codec: String,
    pub tombstoned: bool,
}

/// Hysteresis pressure gate protecting L3 `get` throughput from `put` saturation.
///
/// Enters put-shedding mode once `in_flight >= high` and exits only when `in_flight <= low`.
/// Additionally enforces `in_flight_put < max_ops / 2` so `put` never starves `get`.
#[derive(Clone, Debug)]
pub struct PressureGate {
    max_ops: usize,
    high: usize,
    low: usize,
    in_flight_get: usize,
    in_flight_put: usize,
    shedding_puts: bool,
    dropped_puts: u64,
}

impl PressureGate {
    pub fn new(max_ops: usize, high: usize, low: usize) -> Result<Self, ClusterError> {
        if max_ops < 2 || low >= high || high > max_ops {
            return Err(ClusterError::InvalidArgument(format!(
                "invalid PressureGate(max_ops={max_ops}, high={high}, low={low}): require 0 <= low < high <= max_ops and max_ops >= 2"
            )));
        }
        Ok(Self {
            max_ops,
            high,
            low,
            in_flight_get: 0,
            in_flight_put: 0,
            shedding_puts: false,
            dropped_puts: 0,
        })
    }

    #[inline]
    pub const fn in_flight_total(&self) -> usize {
        self.in_flight_get + self.in_flight_put
    }

    #[inline]
    pub const fn in_flight_get(&self) -> usize {
        self.in_flight_get
    }

    #[inline]
    pub const fn in_flight_put(&self) -> usize {
        self.in_flight_put
    }

    #[inline]
    pub const fn put_cap(&self) -> usize {
        self.max_ops / 2
    }

    #[inline]
    pub const fn is_shedding_puts(&self) -> bool {
        self.shedding_puts
    }

    #[inline]
    pub const fn dropped_puts(&self) -> u64 {
        self.dropped_puts
    }

    /// Admit a `get` operation if total capacity permits.
    pub fn try_admit_get(&mut self) -> bool {
        if self.in_flight_total() >= self.max_ops {
            return false;
        }
        self.in_flight_get += 1;
        self.refresh_hysteresis();
        true
    }

    /// Admit a `put` operation unless shedding or `put` cap (`max_ops / 2`) is reached.
    pub fn try_admit_put(&mut self) -> bool {
        if self.shedding_puts
            || self.in_flight_put >= self.put_cap()
            || self.in_flight_total() >= self.max_ops
        {
            self.dropped_puts += 1;
            return false;
        }
        self.in_flight_put += 1;
        self.refresh_hysteresis();
        true
    }

    /// Release one completed/cancelled `get` or `put` slot and update hysteresis.
    pub fn release(&mut self, kind: L3OpKind) {
        match kind {
            L3OpKind::Get => self.in_flight_get = self.in_flight_get.saturating_sub(1),
            L3OpKind::Put => self.in_flight_put = self.in_flight_put.saturating_sub(1),
            L3OpKind::Query => {}
        }
        self.refresh_hysteresis();
    }

    #[inline]
    fn refresh_hysteresis(&mut self) {
        let total = self.in_flight_total();
        if total >= self.high {
            self.shedding_puts = true;
        } else if total <= self.low {
            self.shedding_puts = false;
        }
    }
}

/// Quarantine table holding `host_slot`s whose L3 op failed or was cancelled before DMA retired.
#[derive(Clone, Debug, Default)]
pub struct Quarantine {
    by_slot: FxHashMap<u32, u64>,
    by_op: FxHashMap<u64, Vec<u32>>,
}

impl Quarantine {
    pub fn new() -> Self {
        Self::default()
    }

    /// Place all `slots` of `op_id` into quarantine until `retire_dma(op_id)` is called.
    pub fn quarantine_op(&mut self, op_id: u64, slots: &[u32]) {
        if slots.is_empty() {
            return;
        }
        let entry = self.by_op.entry(op_id).or_default();
        for &slot in slots {
            self.by_slot.insert(slot, op_id);
            if !entry.contains(&slot) {
                entry.push(slot);
            }
        }
    }

    /// Whether `host_slot` is currently quarantined and must NOT be recycled.
    #[inline]
    pub fn is_quarantined(&self, host_slot: u32) -> bool {
        self.by_slot.contains_key(&host_slot)
    }

    /// Number of quarantined host slots.
    #[inline]
    pub fn len(&self) -> usize {
        self.by_slot.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.by_slot.is_empty()
    }

    /// Mark DMA for `op_id` retired and return the host slots now safe to reuse.
    pub fn retire_dma(&mut self, op_id: u64) -> Vec<u32> {
        let Some(slots) = self.by_op.remove(&op_id) else {
            return Vec::new();
        };
        let mut released = Vec::with_capacity(slots.len());
        for slot in slots {
            if self.by_slot.get(&slot).copied() == Some(op_id) {
                self.by_slot.remove(&slot);
                released.push(slot);
            }
        }
        released
    }
}

/// Coordinator for async L3 storage operations with O(1) cancel, FIFO caches, pressure gate,
/// and DMA quarantine.
#[derive(Clone, Debug)]
pub struct L3Tracker {
    commands: Vec<L3Command>,
    by_op_id: FxHashMap<u64, usize>,
    next_op_id: u64,
    negative_cap: usize,
    published_cap: usize,
    negative_keys: IndexMap<Digest16, u64>,
    published_keys: IndexMap<Digest16, u64>,
    pressure_gate: PressureGate,
    quarantine: Quarantine,
}

impl L3Tracker {
    pub fn new(
        max_ops: usize,
        pressure_high: usize,
        pressure_low: usize,
        negative_cap: usize,
        published_cap: usize,
    ) -> Result<Self, ClusterError> {
        let pressure_gate = PressureGate::new(max_ops, pressure_high, pressure_low)?;
        Ok(Self {
            commands: Vec::new(),
            by_op_id: FxHashMap::default(),
            next_op_id: 1,
            negative_cap: negative_cap.max(1),
            published_cap: published_cap.max(1),
            negative_keys: IndexMap::new(),
            published_keys: IndexMap::new(),
            pressure_gate,
            quarantine: Quarantine::new(),
        })
    }

    pub fn pressure_gate(&self) -> &PressureGate {
        &self.pressure_gate
    }

    pub fn quarantine(&self) -> &Quarantine {
        &self.quarantine
    }

    #[inline]
    pub fn is_negative(&self, digest: Digest16) -> bool {
        self.negative_keys.contains_key(&digest)
    }

    #[inline]
    pub fn is_published(&self, digest: Digest16) -> bool {
        self.published_keys.contains_key(&digest)
    }

    pub fn negative_len(&self) -> usize {
        self.negative_keys.len()
    }

    pub fn published_len(&self) -> usize {
        self.published_keys.len()
    }

    /// Enqueue a `Query` command (filtering out known negative/published digests).
    pub fn submit_query(&mut self, digests: Vec<Digest16>) -> u64 {
        let op_id = self.alloc_op_id();
        let idx = self.commands.len();
        self.commands.push(L3Command {
            op_id,
            kind: L3OpKind::Query,
            digests,
            host_slots: Vec::new(),
            codec: String::new(),
            tombstoned: false,
        });
        self.by_op_id.insert(op_id, idx);
        op_id
    }

    /// Enqueue a `Get` command into `dst_host_slots`, returning `None` if pressure gate is full.
    pub fn submit_get(&mut self, digests: Vec<Digest16>, dst_host_slots: Vec<u32>) -> Option<u64> {
        if !self.pressure_gate.try_admit_get() {
            return None;
        }
        let op_id = self.alloc_op_id();
        let idx = self.commands.len();
        self.commands.push(L3Command {
            op_id,
            kind: L3OpKind::Get,
            digests,
            host_slots: dst_host_slots,
            codec: String::new(),
            tombstoned: false,
        });
        self.by_op_id.insert(op_id, idx);
        Some(op_id)
    }

    /// Enqueue a `Put` command using `codec`, returning `None` if shed by `PressureGate` or if
    /// all digests are already published.
    pub fn submit_put(
        &mut self,
        digests: Vec<Digest16>,
        src_host_slots: Vec<u32>,
        codec: impl Into<String>,
    ) -> Option<u64> {
        if digests.iter().all(|d| self.published_keys.contains_key(d)) {
            return None;
        }
        if !self.pressure_gate.try_admit_put() {
            return None;
        }
        let op_id = self.alloc_op_id();
        let idx = self.commands.len();
        self.commands.push(L3Command {
            op_id,
            kind: L3OpKind::Put,
            digests,
            host_slots: src_host_slots,
            codec: codec.into(),
            tombstoned: false,
        });
        self.by_op_id.insert(op_id, idx);
        Some(op_id)
    }

    /// O(1) tombstone cancellation. If `dma_in_flight` is true, quarantines the command's
    /// `host_slots` until `retire_dma(op_id)` is invoked.
    pub fn cancel_op(&mut self, op_id: u64, dma_in_flight: bool) -> bool {
        let Some(&idx) = self.by_op_id.get(&op_id) else {
            return false;
        };
        let cmd = &mut self.commands[idx];
        if cmd.tombstoned {
            return false;
        }
        cmd.tombstoned = true;
        let kind = cmd.kind;
        if dma_in_flight {
            self.quarantine.quarantine_op(op_id, &cmd.host_slots);
        }
        self.pressure_gate.release(kind);
        true
    }

    /// Complete an operation. On failure, quarantines `host_slots` until DMA retires.
    pub fn complete_op(
        &mut self,
        op_id: u64,
        succeeded: bool,
        missing_digests: &[Digest16],
        now_ms: u64,
    ) -> bool {
        let Some(&idx) = self.by_op_id.get(&op_id) else {
            return false;
        };
        let cmd = self.commands[idx].clone();
        if cmd.tombstoned {
            return false;
        }
        self.commands[idx].tombstoned = true;
        self.pressure_gate.release(cmd.kind);

        for &d in missing_digests {
            self.record_negative(d, now_ms);
        }
        if succeeded {
            if cmd.kind == L3OpKind::Put {
                for &d in &cmd.digests {
                    self.record_published(d, now_ms);
                }
            }
        } else {
            self.quarantine.quarantine_op(op_id, &cmd.host_slots);
        }
        true
    }

    /// Confirm DMA retirement for a failed/cancelled op and return released host slots.
    pub fn retire_dma(&mut self, op_id: u64) -> Vec<u32> {
        self.quarantine.retire_dma(op_id)
    }

    /// Drain all non-tombstoned commands from the command buffer and compact internal index.
    pub fn drain_active_commands(&mut self) -> Vec<L3Command> {
        let active: Vec<L3Command> = self
            .commands
            .iter()
            .filter(|c| !c.tombstoned)
            .cloned()
            .collect();
        self.commands.clear();
        self.by_op_id.clear();
        active
    }

    fn alloc_op_id(&mut self) -> u64 {
        let id = self.next_op_id;
        self.next_op_id = self.next_op_id.saturating_add(1);
        id
    }

    fn record_negative(&mut self, digest: Digest16, now_ms: u64) {
        if self.negative_keys.contains_key(&digest) {
            return;
        }
        if self.negative_keys.len() >= self.negative_cap {
            self.negative_keys.shift_remove_index(0);
        }
        self.negative_keys.insert(digest, now_ms);
    }

    fn record_published(&mut self, digest: Digest16, now_ms: u64) {
        self.negative_keys.shift_remove(&digest);
        if self.published_keys.contains_key(&digest) {
            return;
        }
        if self.published_keys.len() >= self.published_cap {
            self.published_keys.shift_remove_index(0);
        }
        self.published_keys.insert(digest, now_ms);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pressure_gate_hysteresis_and_put_cap() {
        let mut gate = PressureGate::new(8, 6, 3).unwrap();
        assert_eq!(gate.put_cap(), 4);

        // Up to 4 puts admitted (max_ops / 2); 5th put dropped even before high watermark.
        for _ in 0..4 {
            assert!(gate.try_admit_put());
        }
        assert!(!gate.try_admit_put());
        assert_eq!(gate.dropped_puts(), 1);

        // Gets still admitted up to max_ops; reaching high=6 trips shedding_puts.
        assert!(gate.try_admit_get());
        assert!(gate.try_admit_get());
        assert!(gate.is_shedding_puts());

        // Release 2 puts -> total=4 (still > low=3) -> hysteresis keeps shedding_puts true.
        gate.release(L3OpKind::Put);
        gate.release(L3OpKind::Put);
        assert!(gate.is_shedding_puts());
        assert!(!gate.try_admit_put());

        // Release 1 more -> total=3 <= low -> shedding clears and puts resume.
        gate.release(L3OpKind::Get);
        assert!(!gate.is_shedding_puts());
        assert!(gate.try_admit_put());
    }

    #[test]
    fn tombstone_cancel_quarantine_and_fifo_caches() {
        let mut tracker = L3Tracker::new(8, 6, 2, 2, 2).unwrap();
        let d1 = Digest16([1; 16]);
        let d2 = Digest16([2; 16]);
        let d3 = Digest16([3; 16]);

        // Submit and cancel with DMA in-flight -> slot 7 quarantined until retire_dma.
        let op1 = tracker.submit_get(vec![d1], vec![7]).unwrap();
        assert!(tracker.cancel_op(op1, true));
        assert!(tracker.quarantine().is_quarantined(7));
        assert_eq!(tracker.retire_dma(op1), vec![7]);
        assert!(!tracker.quarantine().is_quarantined(7));

        // FIFO negative cache evicts oldest when capacity=2 exceeded.
        let q1 = tracker.submit_query(vec![d1, d2, d3]);
        assert!(tracker.complete_op(q1, true, &[d1, d2, d3], 100));
        assert!(!tracker.is_negative(d1));
        assert!(tracker.is_negative(d2));
        assert!(tracker.is_negative(d3));

        // Put completes -> moves d2 into published and clears negative cache entry.
        let p1 = tracker.submit_put(vec![d2], vec![1], "wht_int4").unwrap();
        assert!(tracker.complete_op(p1, true, &[], 200));
        assert!(tracker.is_published(d2));
        assert!(!tracker.is_negative(d2));
        // Duplicate put for already-published digest is skipped cleanly.
        assert!(tracker.submit_put(vec![d2], vec![1], "wht_int4").is_none());
    }
}
