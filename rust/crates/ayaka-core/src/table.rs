//! Flat host-side `BlockTable` matching `python/ayaka/kvcache/table.py`.

use rustc_hash::FxHashMap;

use crate::error::CoreError;
use crate::types::{BlockId, ReqKey};

/// Dirty range `(group, row, start, stop)` recorded since the last `take_dirty()`.
pub type DirtyRange = (u32, u32, u32, u32);

/// Flat block table storing `[num_groups, max_requests, max_blocks_per_request]` `i32` block ids.
#[derive(Clone, Debug)]
pub struct BlockTable {
    num_groups: usize,
    max_requests: usize,
    max_blocks_per_request: usize,
    rows: Vec<i32>,
    lengths: Vec<i32>,
    free_rows: Vec<u32>,
    row_of: FxHashMap<ReqKey, u32>,
    dirty: Vec<DirtyRange>,
}

impl BlockTable {
    /// Create a flat block table with all entries initialized to 0 (`BlockId::PADDING`).
    pub fn new(
        num_groups: usize,
        max_requests: usize,
        max_blocks_per_request: usize,
    ) -> Result<Self, CoreError> {
        if num_groups == 0 || max_requests == 0 || max_blocks_per_request == 0 {
            return Err(CoreError::InvalidArgument(
                "num_groups, max_requests, and max_blocks_per_request must be >= 1".to_string(),
            ));
        }
        let total = num_groups
            .checked_mul(max_requests)
            .and_then(|v| v.checked_mul(max_blocks_per_request))
            .ok_or_else(|| CoreError::InvalidArgument("block table size overflow".to_string()))?;
        let free_rows = (0..max_requests as u32).rev().collect();
        Ok(Self {
            num_groups,
            max_requests,
            max_blocks_per_request,
            rows: vec![0; total],
            lengths: vec![0; num_groups * max_requests],
            free_rows,
            row_of: FxHashMap::default(),
            dirty: Vec::new(),
        })
    }

    #[inline]
    pub const fn num_groups(&self) -> usize {
        self.num_groups
    }

    #[inline]
    pub const fn max_requests(&self) -> usize {
        self.max_requests
    }

    #[inline]
    pub const fn max_blocks_per_request(&self) -> usize {
        self.max_blocks_per_request
    }

    #[inline]
    pub fn free_rows(&self) -> usize {
        self.free_rows.len()
    }

    #[inline]
    pub fn rows_flat(&self) -> &[i32] {
        &self.rows
    }

    #[inline]
    pub fn lengths_flat(&self) -> &[i32] {
        &self.lengths
    }

    #[inline]
    pub fn has(&self, req: ReqKey) -> bool {
        self.row_of.contains_key(&req)
    }

    #[inline]
    pub fn row_of(&self, req: ReqKey) -> Option<u32> {
        self.row_of.get(&req).copied()
    }

    /// Assign an empty row across all groups to `req`.
    pub fn acquire(&mut self, req: ReqKey) -> Result<u32, CoreError> {
        if self.row_of.contains_key(&req) {
            return Err(CoreError::Engine(format!(
                "request {req:?} already holds a block table row"
            )));
        }
        let row = self.free_rows.pop().ok_or_else(|| {
            CoreError::Capacity(format!(
                "all {} block table rows are in use",
                self.max_requests
            ))
        })?;
        self.row_of.insert(req, row);
        Ok(row)
    }

    /// Clear `req`'s row in every group, record dirty ranges, and return the row to `free_rows`.
    pub fn release(&mut self, req: ReqKey) -> Result<(), CoreError> {
        let row = self
            .row_of
            .remove(&req)
            .ok_or_else(|| CoreError::InvalidArgument(format!("request {req:?} holds no row")))?;
        for group in 0..self.num_groups {
            let len_idx = self.len_index(group, row as usize);
            let used = self.lengths[len_idx] as usize;
            if used > 0 {
                let start_idx = self.row_offset(group, row as usize);
                self.rows[start_idx..start_idx + used].fill(0);
                self.lengths[len_idx] = 0;
                self.dirty.push((group as u32, row, 0, used as u32));
            }
        }
        self.free_rows.push(row);
        Ok(())
    }

    /// Number of blocks currently stored for `req` in `group`.
    pub fn num_blocks(&self, req: ReqKey, group: usize) -> Result<usize, CoreError> {
        self.check_group(group)?;
        let row = self
            .row_of
            .get(&req)
            .copied()
            .ok_or_else(|| CoreError::InvalidArgument(format!("request {req:?} holds no row")))?;
        Ok(self.lengths[self.len_index(group, row as usize)] as usize)
    }

    /// Slice of block ids held by `req` in `group`.
    pub fn blocks_i32(&self, req: ReqKey, group: usize) -> Result<&[i32], CoreError> {
        self.check_group(group)?;
        let row = self
            .row_of
            .get(&req)
            .copied()
            .ok_or_else(|| CoreError::InvalidArgument(format!("request {req:?} holds no row")))?;
        let used = self.lengths[self.len_index(group, row as usize)] as usize;
        let offset = self.row_offset(group, row as usize);
        Ok(&self.rows[offset..offset + used])
    }

    /// Block ids held by `req` in `group` as `Vec<BlockId>`.
    pub fn blocks(&self, req: ReqKey, group: usize) -> Result<Vec<BlockId>, CoreError> {
        Ok(self
            .blocks_i32(req, group)?
            .iter()
            .map(|&id| BlockId(id as u32))
            .collect())
    }

    /// Remaining block capacity for `req` in `group`.
    pub fn room(&self, req: ReqKey, group: usize) -> Result<usize, CoreError> {
        Ok(self.max_blocks_per_request - self.num_blocks(req, group)?)
    }

    /// Append `block_ids` to `req`'s row in `group`.
    pub fn append(
        &mut self,
        req: ReqKey,
        group: usize,
        block_ids: &[BlockId],
    ) -> Result<(), CoreError> {
        self.check_group(group)?;
        if block_ids.is_empty() {
            return Ok(());
        }
        if block_ids.iter().any(|b| b.is_padding()) {
            return Err(CoreError::Engine(
                "a block table cannot hold the padding block".to_string(),
            ));
        }
        let row = self
            .row_of
            .get(&req)
            .copied()
            .ok_or_else(|| CoreError::InvalidArgument(format!("request {req:?} holds no row")))?;
        let len_idx = self.len_index(group, row as usize);
        let start = self.lengths[len_idx] as usize;
        let stop = start + block_ids.len();
        if stop > self.max_blocks_per_request {
            return Err(CoreError::Capacity(format!(
                "request {req:?} needs {stop} blocks in group {group}, row holds {}",
                self.max_blocks_per_request
            )));
        }
        let offset = self.row_offset(group, row as usize);
        for (i, &bid) in block_ids.iter().enumerate() {
            self.rows[offset + start + i] = bid.0 as i32;
        }
        self.lengths[len_idx] = stop as i32;
        self.dirty
            .push((group as u32, row, start as u32, stop as u32));
        Ok(())
    }

    /// Rewrite live block ids in `group` according to `remap` (`old_id -> new_id`) and mark dirty.
    pub fn remap_blocks(
        &mut self,
        group: usize,
        remap: &FxHashMap<u32, u32>,
    ) -> Result<(), CoreError> {
        self.check_group(group)?;
        if remap.is_empty() || self.row_of.is_empty() {
            return Ok(());
        }
        let rows: Vec<u32> = self.row_of.values().copied().collect();
        for row in rows {
            let len_idx = self.len_index(group, row as usize);
            let used = self.lengths[len_idx] as usize;
            if used == 0 {
                continue;
            }
            let offset = self.row_offset(group, row as usize);
            let mut changed = false;
            for entry in &mut self.rows[offset..offset + used] {
                if let Some(&new_id) = remap.get(&(*entry as u32)) {
                    if *entry != new_id as i32 {
                        *entry = new_id as i32;
                        changed = true;
                    }
                }
            }
            if changed {
                self.dirty.push((group as u32, row, 0, used as u32));
            }
        }
        Ok(())
    }

    /// Copy the rows of `reqs` in order as a flattened `[reqs.len() * max_blocks_per_request]` vector.
    pub fn gather(&self, group: usize, reqs: &[ReqKey]) -> Result<Vec<i32>, CoreError> {
        self.check_group(group)?;
        let mut out = Vec::with_capacity(reqs.len() * self.max_blocks_per_request);
        for &req in reqs {
            let row = self.row_of.get(&req).copied().ok_or_else(|| {
                CoreError::InvalidArgument(format!("request {req:?} holds no row"))
            })?;
            let offset = self.row_offset(group, row as usize);
            out.extend_from_slice(&self.rows[offset..offset + self.max_blocks_per_request]);
        }
        Ok(out)
    }

    /// Drain and return all dirty ranges recorded since the previous call.
    pub fn take_dirty(&mut self) -> Vec<DirtyRange> {
        core::mem::take(&mut self.dirty)
    }

    #[inline]
    fn check_group(&self, group: usize) -> Result<(), CoreError> {
        if group >= self.num_groups {
            return Err(CoreError::InvalidArgument(format!(
                "group {group} out of range 0..{}",
                self.num_groups
            )));
        }
        Ok(())
    }

    #[inline]
    const fn len_index(&self, group: usize, row: usize) -> usize {
        group * self.max_requests + row
    }

    #[inline]
    const fn row_offset(&self, group: usize, row: usize) -> usize {
        (group * self.max_requests + row) * self.max_blocks_per_request
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn acquire_append_remap_and_release() {
        let mut table = BlockTable::new(2, 4, 8).unwrap();
        let r0 = ReqKey::new(0, 1);
        let r1 = ReqKey::new(1, 1);

        assert_eq!(table.acquire(r0).unwrap(), 0);
        assert_eq!(table.acquire(r1).unwrap(), 1);
        table.append(r0, 0, &[BlockId(3), BlockId(5)]).unwrap();
        table.append(r0, 1, &[BlockId(7)]).unwrap();
        assert_eq!(table.blocks_i32(r0, 0).unwrap(), &[3, 5]);
        assert_eq!(table.take_dirty(), vec![(0, 0, 0, 2), (1, 0, 0, 1)]);

        let mut remap = FxHashMap::default();
        remap.insert(5, 2);
        table.remap_blocks(0, &remap).unwrap();
        assert_eq!(table.blocks_i32(r0, 0).unwrap(), &[3, 2]);
        assert_eq!(table.take_dirty(), vec![(0, 0, 0, 2)]);

        table.release(r0).unwrap();
        assert_eq!(table.free_rows(), 3);
        assert_eq!(table.take_dirty(), vec![(0, 0, 0, 2), (1, 0, 0, 1)]);
        // Released row 0 is reused first.
        assert_eq!(table.acquire(ReqKey::new(2, 1)).unwrap(), 0);
    }
}
