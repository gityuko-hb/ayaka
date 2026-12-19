//! Unified Two-Ended Physical Arena (`GDN_STATE` low-end up, `KV` high-end down, `TILE` middle).
//!
//! Inspired by FreeToken's VMM two-ended page arena with zero-unsafe, WAR-safe deferred freeing
//! for async-overlap scheduling, fail-fast capacity checks, and bounded lazy compaction.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};

use crate::error::CoreError;

/// Which logical band owns a virtual page inside [`UnifiedArena`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BandKind {
    /// Low-end band growing upward from physical page `0` (GDN recurrent state / conv slabs).
    GdnState,
    /// High-end band growing downward from physical page `capacity - 1` (KV / SealKV pages).
    Kv,
    /// Middle floating band (MoE / weight tiles); never compacted automatically.
    Tile,
}

/// One physical page copy instruction produced by [`UnifiedArena::flush_opportunistic`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoveOp {
    pub vpage: u32,
    pub src_phys: u32,
    pub dst_phys: u32,
}

/// Occupancy and fragmentation summary of a [`UnifiedArena`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArenaStats {
    pub capacity: usize,
    pub used_gdn: usize,
    pub used_kv: usize,
    pub used_tile: usize,
    pub pending_free: usize,
    pub free_pages: usize,
    pub low_frontier: usize,
    pub high_frontier: usize,
}

#[derive(Clone, Copy, Debug)]
struct PendingEntry {
    band: BandKind,
    vpage: u32,
    phys: u32,
}

/// Two-ended virtual-to-physical page arena with WAR-safe deferred physical reclamation.
#[derive(Debug)]
pub struct UnifiedArena {
    capacity: usize,
    next_vpage: u32,
    /// Low-end exclusive frontier: pages `[0, low_frontier)` have been carved for `GdnState`.
    low_frontier: usize,
    /// High-end inclusive frontier: pages `(high_frontier, capacity)` carved for `Kv`.
    /// Stored as exclusive count from top: physical index is `capacity - 1 - offset`.
    high_used_from_top: usize,
    /// Virtual page -> `(band, physical_page)` for currently live allocations.
    v2p: HashMap<u32, (BandKind, u32)>,
    /// Physical page -> `Some((band, vpage))` when physically occupied (live OR pending WAR retire).
    p2v: Vec<Option<(BandKind, u32)>>,
    /// Min-heap of reclaimed holes inside `[0, low_frontier)` for `GdnState`.
    gdn_holes: BinaryHeap<Reverse<u32>>,
    /// Max-heap of reclaimed holes inside `[capacity - high_used_from_top, capacity)` for `Kv`
    /// (highest physical index first to keep the high band dense near the top).
    kv_holes: BinaryHeap<u32>,
    /// Free physical pages available to the middle `Tile` band (reclaimed tile pages).
    tile_holes: BinaryHeap<Reverse<u32>>,
    /// Physical pages logically freed during `fwd_id` awaiting `on_step_processed(fwd_id)`.
    pending: HashMap<u64, Vec<PendingEntry>>,
    // Completed ids coalesce even when the completion callbacks arrive out of order.
    retired: Vec<(u64, u64)>,
    used_gdn: usize,
    used_kv: usize,
    used_tile: usize,
    pending_count: usize,
}

impl UnifiedArena {
    /// Create a new unified arena over `capacity` uniform physical pages.
    pub fn new(capacity: usize) -> Result<Self, CoreError> {
        if capacity == 0 {
            return Err(CoreError::InvalidArgument(
                "arena capacity must be positive".to_string(),
            ));
        }
        Ok(Self {
            capacity,
            next_vpage: 1,
            low_frontier: 0,
            high_used_from_top: 0,
            v2p: HashMap::new(),
            p2v: vec![None; capacity],
            gdn_holes: BinaryHeap::new(),
            kv_holes: BinaryHeap::new(),
            tile_holes: BinaryHeap::new(),
            pending: HashMap::new(),
            retired: Vec::new(),
            used_gdn: 0,
            used_kv: 0,
            used_tile: 0,
            pending_count: 0,
        })
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    #[inline]
    fn high_boundary(&self) -> usize {
        self.capacity - self.high_used_from_top
    }

    #[inline]
    fn middle_free(&self) -> usize {
        self.high_boundary().saturating_sub(self.low_frontier)
    }

    /// Snapshot current occupancy, frontiers, and pending WAR-deferred pages.
    pub fn stats(&self) -> ArenaStats {
        let total_phys_occupied =
            self.used_gdn + self.used_kv + self.used_tile + self.pending_count;
        ArenaStats {
            capacity: self.capacity,
            used_gdn: self.used_gdn,
            used_kv: self.used_kv,
            used_tile: self.used_tile,
            pending_free: self.pending_count,
            free_pages: self.capacity.saturating_sub(total_phys_occupied),
            low_frontier: self.low_frontier,
            high_frontier: self.high_boundary(),
        }
    }

    /// Translate a live virtual page to its current physical page index.
    pub fn resolve(&self, vpage: u32) -> Option<u32> {
        self.v2p.get(&vpage).map(|&(_, phys)| phys)
    }

    /// Available immediately reusable physical pages for `band` (holes + middle gap).
    fn available_for(&self, band: BandKind) -> usize {
        match band {
            BandKind::GdnState => self.gdn_holes.len() + self.middle_free(),
            BandKind::Kv => self.kv_holes.len() + self.middle_free(),
            BandKind::Tile => {
                // Tiles can take reclaimed tile holes plus any completely uncarved middle slots
                // not already occupied by a tile.
                self.tile_holes.len() + self.free_middle_slots_for_tile()
            }
        }
    }

    fn free_middle_slots_for_tile(&self) -> usize {
        let lo = self.low_frontier;
        let hi = self.high_boundary();
        self.p2v[lo..hi]
            .iter()
            .filter(|slot| slot.is_none())
            .count()
    }

    /// Acquire `count` virtual pages in `band`.
    ///
    /// Fail-fast: checks capacity BEFORE mutating any arena state so a failed allocation never
    /// leaves partial leaks.
    pub fn acquire(&mut self, band: BandKind, count: usize) -> Result<Vec<u32>, CoreError> {
        if count == 0 {
            return Ok(Vec::new());
        }
        // Fail-fast capacity check before mutating anything!
        let avail = match band {
            BandKind::GdnState => self.gdn_holes.len() + self.free_middle_slots_for_tile(),
            BandKind::Kv => self.kv_holes.len() + self.free_middle_slots_for_tile(),
            BandKind::Tile => self.available_for(BandKind::Tile),
        };
        if avail < count {
            return Err(CoreError::Capacity(format!(
                "arena cannot acquire {count} page(s) for {band:?}: only {avail} available"
            )));
        }

        let mut allocated = Vec::with_capacity(count);
        for _ in 0..count {
            let phys = match band {
                BandKind::GdnState => self.pop_gdn_phys()?,
                BandKind::Kv => self.pop_kv_phys()?,
                BandKind::Tile => self.pop_tile_phys()?,
            };
            let vpage = self.next_vpage;
            self.next_vpage = self.next_vpage.checked_add(1).ok_or_else(|| {
                CoreError::Engine("virtual page counter overflowed u32".to_string())
            })?;
            self.v2p.insert(vpage, (band, phys));
            self.p2v[phys as usize] = Some((band, vpage));
            match band {
                BandKind::GdnState => self.used_gdn += 1,
                BandKind::Kv => self.used_kv += 1,
                BandKind::Tile => self.used_tile += 1,
            }
            allocated.push(vpage);
        }
        Ok(allocated)
    }

    fn pop_gdn_phys(&mut self) -> Result<u32, CoreError> {
        while let Some(Reverse(p)) = self.gdn_holes.pop() {
            if (p as usize) < self.low_frontier && self.p2v[p as usize].is_none() {
                return Ok(p);
            }
        }
        // Grow low_frontier upward across empty middle slots (skipping any middle Tile pages).
        if self.low_frontier < self.high_boundary() {
            let p = self.low_frontier;
            if self.p2v[p].is_none() {
                self.low_frontier += 1;
                return Ok(p as u32);
            }
            // Middle slot occupied by a Tile: scan for an empty slot below high_boundary.
            if let Some(empty) = (p..self.high_boundary()).find(|&idx| self.p2v[idx].is_none()) {
                return Ok(empty as u32);
            }
        }
        Err(CoreError::Capacity(
            "no physical page available for GdnState".to_string(),
        ))
    }

    fn pop_kv_phys(&mut self) -> Result<u32, CoreError> {
        while let Some(p) = self.kv_holes.pop() {
            if (p as usize) >= self.high_boundary() && self.p2v[p as usize].is_none() {
                return Ok(p);
            }
        }
        if self.high_boundary() > self.low_frontier {
            let p = self.high_boundary() - 1;
            if self.p2v[p].is_none() {
                self.high_used_from_top += 1;
                return Ok(p as u32);
            }
            if let Some(empty) = (self.low_frontier..=p)
                .rev()
                .find(|&idx| self.p2v[idx].is_none())
            {
                return Ok(empty as u32);
            }
        }
        Err(CoreError::Capacity(
            "no physical page available for Kv".to_string(),
        ))
    }

    fn pop_tile_phys(&mut self) -> Result<u32, CoreError> {
        while let Some(Reverse(p)) = self.tile_holes.pop() {
            let idx = p as usize;
            if idx >= self.low_frontier && idx < self.high_boundary() && self.p2v[idx].is_none() {
                return Ok(p);
            }
        }
        let lo = self.low_frontier;
        let hi = self.high_boundary();
        if lo < hi {
            let mid = lo + (hi - lo) / 2;
            // Prefer middle pages furthest from both growing frontiers.
            for delta in 0..=(hi - lo) {
                if mid + delta < hi && self.p2v[mid + delta].is_none() {
                    return Ok((mid + delta) as u32);
                }
                if delta > 0 && mid >= lo + delta && self.p2v[mid - delta].is_none() {
                    return Ok((mid - delta) as u32);
                }
            }
        }
        Err(CoreError::Capacity(
            "no physical page available for Tile".to_string(),
        ))
    }

    /// Logically free `vpages` immediately, deferring physical reuse until
    /// `on_step_processed(fwd_id)` retires step `fwd_id` (WAR-safe under async overlap).
    ///
    /// Pass `fwd_id = None` to reclaim physical pages immediately (synchronous path).
    pub fn free(
        &mut self,
        band: BandKind,
        vpages: &[u32],
        fwd_id: Option<u64>,
    ) -> Result<(), CoreError> {
        if let Some(id) = fwd_id {
            if self.retired.iter().any(|&(lo, hi)| lo <= id && id <= hi) {
                return Err(CoreError::InvalidArgument("step already processed".into()));
            }
        }
        let mut seen = HashSet::with_capacity(vpages.len());
        for &vp in vpages {
            if !seen.insert(vp) {
                return Err(CoreError::InvalidArgument(
                    "duplicate page in release".into(),
                ));
            }
            match self.v2p.get(&vp) {
                Some(&(owner_band, _)) if owner_band == band => {}
                Some(&(owner_band, _)) => {
                    return Err(CoreError::InvalidArgument(format!(
                        "vpage {vp} belongs to {owner_band:?}, cannot free from {band:?}"
                    )));
                }
                None => {
                    return Err(CoreError::InvalidArgument(format!(
                        "vpage {vp} is not live in arena"
                    )));
                }
            }
        }

        for &vp in vpages {
            let (_, phys) = self.v2p.remove(&vp).expect("validated above");
            match band {
                BandKind::GdnState => self.used_gdn -= 1,
                BandKind::Kv => self.used_kv -= 1,
                BandKind::Tile => self.used_tile -= 1,
            }
            if let Some(step_id) = fwd_id {
                self.pending.entry(step_id).or_default().push(PendingEntry {
                    band,
                    vpage: vp,
                    phys,
                });
                self.pending_count += 1;
            } else {
                self.reclaim_physical(band, phys);
            }
        }
        Ok(())
    }

    /// Retire all physical pages deferred on `fwd_id` so they become reusable immediately.
    pub fn on_step_processed(&mut self, fwd_id: u64) -> usize {
        let (mut first, mut last) = (fwd_id, fwd_id);
        self.retired.retain(|&(lo, hi)| {
            if hi.saturating_add(1) < first || last.saturating_add(1) < lo {
                return true;
            }
            first = first.min(lo);
            last = last.max(hi);
            false
        });
        self.retired.push((first, last));
        let Some(entries) = self.pending.remove(&fwd_id) else {
            return 0;
        };
        let count = entries.len();
        self.pending_count -= count;
        for entry in entries {
            let _ = entry.vpage;
            self.reclaim_physical(entry.band, entry.phys);
        }
        count
    }

    fn reclaim_physical(&mut self, band: BandKind, phys: u32) {
        self.p2v[phys as usize] = None;
        match band {
            BandKind::GdnState => {
                if (phys as usize) < self.low_frontier {
                    self.gdn_holes.push(Reverse(phys));
                }
                self.shrink_low_frontier();
            }
            BandKind::Kv => {
                if (phys as usize) >= self.high_boundary() {
                    self.kv_holes.push(phys);
                }
                self.shrink_high_frontier();
            }
            BandKind::Tile => {
                self.tile_holes.push(Reverse(phys));
            }
        }
    }

    fn shrink_low_frontier(&mut self) {
        while self.low_frontier > 0 && self.p2v[self.low_frontier - 1].is_none() {
            self.low_frontier -= 1;
        }
    }

    fn shrink_high_frontier(&mut self) {
        while self.high_used_from_top > 0 && self.p2v[self.high_boundary()].is_none() {
            self.high_used_from_top -= 1;
        }
    }

    /// Bounded lazy compaction for `GdnState` or `Kv` (never compacts `Tile`, and never moves
    /// pages while WAR-deferred frees are still unretired).
    ///
    /// Updates `v2p`/`p2v` in place and returns the physical `(src_phys -> dst_phys)` copy plan
    /// for the caller to execute on GPU/host.
    pub fn flush_opportunistic(&mut self, band: BandKind, max_moves: usize) -> Vec<MoveOp> {
        if band == BandKind::Tile || max_moves == 0 || self.pending_count > 0 {
            return Vec::new();
        }
        let mut moves = Vec::new();
        match band {
            BandKind::GdnState => {
                while moves.len() < max_moves {
                    self.shrink_low_frontier();
                    let Some(Reverse(hole)) = self.pop_valid_gdn_hole() else {
                        break;
                    };
                    if self.low_frontier == 0 {
                        break;
                    }
                    let tail = (self.low_frontier - 1) as u32;
                    if hole >= tail {
                        break;
                    }
                    let Some((owner_band, vp)) = self.p2v[tail as usize] else {
                        continue;
                    };
                    if owner_band != BandKind::GdnState {
                        break;
                    }
                    self.p2v[tail as usize] = None;
                    self.p2v[hole as usize] = Some((BandKind::GdnState, vp));
                    self.v2p.insert(vp, (BandKind::GdnState, hole));
                    self.low_frontier -= 1;
                    moves.push(MoveOp {
                        vpage: vp,
                        src_phys: tail,
                        dst_phys: hole,
                    });
                }
                self.shrink_low_frontier();
            }
            BandKind::Kv => {
                while moves.len() < max_moves {
                    self.shrink_high_frontier();
                    let Some(hole) = self.pop_valid_kv_hole() else {
                        break;
                    };
                    if self.high_used_from_top == 0 {
                        break;
                    }
                    let tail = self.high_boundary() as u32;
                    if hole <= tail {
                        break;
                    }
                    let Some((owner_band, vp)) = self.p2v[tail as usize] else {
                        continue;
                    };
                    if owner_band != BandKind::Kv {
                        break;
                    }
                    self.p2v[tail as usize] = None;
                    self.p2v[hole as usize] = Some((BandKind::Kv, vp));
                    self.v2p.insert(vp, (BandKind::Kv, hole));
                    self.high_used_from_top -= 1;
                    moves.push(MoveOp {
                        vpage: vp,
                        src_phys: tail,
                        dst_phys: hole,
                    });
                }
                self.shrink_high_frontier();
            }
            BandKind::Tile => {}
        }
        moves
    }

    fn pop_valid_gdn_hole(&mut self) -> Option<Reverse<u32>> {
        while let Some(Reverse(p)) = self.gdn_holes.pop() {
            if (p as usize) < self.low_frontier && self.p2v[p as usize].is_none() {
                return Some(Reverse(p));
            }
        }
        None
    }

    fn pop_valid_kv_hole(&mut self) -> Option<u32> {
        while let Some(p) = self.kv_holes.pop() {
            if (p as usize) >= self.high_boundary() && self.p2v[p as usize].is_none() {
                return Some(p);
            }
        }
        None
    }

    /// Exhaustive structural integrity invariant check across `v2p`, `p2v`, frontiers, and pending.
    pub fn check_integrity(&self) -> Result<(), CoreError> {
        if self.low_frontier > self.high_boundary() {
            return Err(CoreError::Engine(format!(
                "frontiers crossed: low={} > high={}",
                self.low_frontier,
                self.high_boundary()
            )));
        }
        let mut live_counts = [0usize; 3];
        for (&vp, &(band, phys)) in &self.v2p {
            let idx = phys as usize;
            if idx >= self.capacity {
                return Err(CoreError::Engine(format!(
                    "vpage {vp} out of range phys {phys}"
                )));
            }
            if self.p2v[idx] != Some((band, vp)) {
                return Err(CoreError::Engine(format!(
                    "v2p/p2v mismatch for vpage {vp} -> phys {phys}"
                )));
            }
            match band {
                BandKind::GdnState => live_counts[0] += 1,
                BandKind::Kv => live_counts[1] += 1,
                BandKind::Tile => live_counts[2] += 1,
            }
        }
        if live_counts != [self.used_gdn, self.used_kv, self.used_tile] {
            return Err(CoreError::Engine(
                "band counters disagree with v2p table".to_string(),
            ));
        }
        let pending_total: usize = self.pending.values().map(Vec::len).sum();
        if pending_total != self.pending_count {
            return Err(CoreError::Engine(
                "pending_count disagrees with pending map".to_string(),
            ));
        }
        let p2v_occupied = self.p2v.iter().filter(|slot| slot.is_some()).count();
        if p2v_occupied != self.v2p.len() + self.pending_count {
            return Err(CoreError::Engine(format!(
                "p2v occupied {p2v_occupied} != live {} + pending {}",
                self.v2p.len(),
                self.pending_count
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_ended_growth_and_war_deferred_free() {
        let mut arena = UnifiedArena::new(16).unwrap();
        let gdn = arena.acquire(BandKind::GdnState, 4).unwrap();
        let kv = arena.acquire(BandKind::Kv, 4).unwrap();
        let tiles = arena.acquire(BandKind::Tile, 2).unwrap();

        assert_eq!(arena.resolve(gdn[0]), Some(0));
        assert_eq!(arena.resolve(gdn[3]), Some(3));
        assert_eq!(arena.resolve(kv[0]), Some(15));
        assert_eq!(arena.resolve(kv[3]), Some(12));
        assert!(tiles.iter().all(|&vp| {
            let p = arena.resolve(vp).unwrap();
            (4..12).contains(&p)
        }));
        arena.check_integrity().unwrap();

        // WAR-deferred free: logical free immediate, physical held until on_step_processed
        arena
            .free(BandKind::GdnState, &gdn[1..3], Some(42))
            .unwrap();
        assert_eq!(arena.resolve(gdn[1]), None);
        assert_eq!(arena.stats().pending_free, 2);
        // Compaction must NOT move while pending WAR frees exist
        assert!(arena.flush_opportunistic(BandKind::GdnState, 8).is_empty());
        arena.check_integrity().unwrap();

        assert_eq!(arena.on_step_processed(42), 2);
        assert_eq!(arena.stats().pending_free, 0);
        let moves = arena.flush_opportunistic(BandKind::GdnState, 8);
        assert_eq!(moves.len(), 1);
        assert_eq!(moves[0].src_phys, 3);
        assert_eq!(moves[0].dst_phys, 1);
        assert_eq!(arena.resolve(gdn[3]), Some(1));
        assert_eq!(arena.stats().low_frontier, 2);
        arena.check_integrity().unwrap();
    }

    #[test]
    fn fail_fast_capacity_leaves_state_unchanged() {
        let mut arena = UnifiedArena::new(4).unwrap();
        let _ = arena.acquire(BandKind::Kv, 3).unwrap();
        let before = arena.stats();
        assert!(arena.acquire(BandKind::GdnState, 2).is_err());
        assert_eq!(arena.stats(), before);
        arena.check_integrity().unwrap();
    }

    #[test]
    fn late_and_duplicate_releases_leave_pages_live() {
        let mut arena = UnifiedArena::new(2).unwrap();
        let pages = arena.acquire(BandKind::Kv, 2).unwrap();
        arena.on_step_processed(12);
        arena.on_step_processed(10);
        assert!(arena
            .free(BandKind::Kv, &[pages[0], pages[0]], None)
            .is_err());
        assert!(arena.free(BandKind::Kv, &pages, Some(12)).is_err());
        assert_eq!(arena.resolve(pages[0]), Some(1));
        arena.free(BandKind::Kv, &pages, Some(11)).unwrap();
        assert_eq!(arena.on_step_processed(11), 2);
        assert_eq!(arena.on_step_processed(11), 0);
        arena.check_integrity().unwrap();
    }
}
