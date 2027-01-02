//! Coarse-grained PyO3 + NumPy zero-copy bindings for `ayaka-core`.
//!
//! Exposes three coarse-grained entry points (never per-block FFI):
//! - `NativePrefixMatcher.match_and_hash`: hashes prompt & matches all KV ledgers in one
//!   GIL-released call over a zero-copy NumPy `uint32` slice.
//! - `NativeKVBookkeeper`: batch `allocate_batch`, `commit_batch`, `free_requests`, `stats`,
//!   writing directly into a caller-owned `[num_groups, max_requests, max_blocks]` `int32`
//!   NumPy block table buffer.
//! - `NativeSchedulerCore`: coarse-grained `schedule_step` and `update_step` with GIL release.

use std::collections::HashMap;

use ayaka_cluster::{ClusterError, LockKey, LockScope, PdMutexEngine};
use ayaka_core::{
    BandKind, BlockId, BlockLedger, BlockTable, ChainRoot, ComposerConfig, CoreError, Digest16,
    FinishReason, ForwardMode, HashPrefixMatcher, NewRequest, PreemptionPolicy, QueuePolicy,
    ReqKey, SchedulerCore, SchedulerCoreConfig, UnifiedArena,
};
use numpy::{PyArray3, PyReadonlyArray1, PyReadwriteArray3, PyUntypedArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rustc_hash::{FxHashMap, FxHashSet};

type BatchAllocItem = (String, u32, Option<Vec<Vec<u32>>>);
type BatchAllocResult = (Vec<bool>, Vec<(u32, u32, u32, u32)>);
type BatchCommitItem = (String, u32);
type BatchRegItem = (String, Vec<Vec<u8>>);

fn to_py_cluster_err(err: ClusterError) -> PyErr {
    match err {
        ClusterError::InvalidArgument(msg) => PyValueError::new_err(msg),
        ClusterError::Fenced(msg) | ClusterError::InvalidTransition(msg) => {
            PyRuntimeError::new_err(msg)
        }
    }
}

fn to_py_err(err: CoreError) -> PyErr {
    match err {
        CoreError::InvalidArgument(msg) => PyValueError::new_err(msg),
        CoreError::Capacity(msg) | CoreError::Engine(msg) => PyRuntimeError::new_err(msg),
    }
}

fn mode_to_str(mode: ForwardMode) -> &'static str {
    match mode {
        ForwardMode::Prefill => "PREFILL",
        ForwardMode::Decode => "DECODE",
        ForwardMode::Verify => "VERIFY",
        ForwardMode::Mixed => "MIXED",
    }
}

fn finish_reason_to_str(reason: FinishReason) -> &'static str {
    match reason {
        FinishReason::Stop => "STOP",
        FinishReason::Length => "LENGTH",
        FinishReason::Cancelled => "CANCELLED",
        FinishReason::Timeout => "TIMEOUT",
        FinishReason::Error => "ERROR",
    }
}

// ---------------------------------------------------------------------------
// 1. NativePrefixMatcher
// ---------------------------------------------------------------------------

/// Result returned by `NativePrefixMatcher.match_and_hash`.
#[pyclass(frozen)]
#[derive(Clone, Debug)]
pub struct NativePrefixMatch {
    #[pyo3(get)]
    pub num_tokens: usize,
    #[pyo3(get)]
    pub num_blocks: usize,
    root_bytes: [u8; 16],
    digest_bytes: Vec<[u8; 16]>,
    #[pyo3(get)]
    pub blocks: Vec<Vec<u32>>,
}

#[pymethods]
impl NativePrefixMatch {
    #[getter]
    fn root<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.root_bytes)
    }

    #[getter]
    fn digests<'py>(&self, py: Python<'py>) -> Vec<Bound<'py, PyBytes>> {
        self.digest_bytes
            .iter()
            .map(|d| PyBytes::new(py, d))
            .collect()
    }

    #[getter]
    fn hit(&self) -> bool {
        self.num_blocks > 0
    }
}

/// Coarse-grained BLAKE2b prefix hasher and multi-group matcher.
#[pyclass]
pub struct NativePrefixMatcher {
    inner: HashPrefixMatcher,
}

#[pymethods]
impl NativePrefixMatcher {
    #[new]
    #[pyo3(signature = (
        model_id,
        dtype,
        codec,
        block_size,
        lookahead = 0,
        adapter_id = "",
        weights_revision = "",
        num_loops = 1,
        host_codec = "raw",
        format_version = 2
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        model_id: &str,
        dtype: &str,
        codec: &str,
        block_size: u32,
        lookahead: u32,
        adapter_id: &str,
        weights_revision: &str,
        num_loops: u32,
        host_codec: &str,
        format_version: u32,
    ) -> PyResult<Self> {
        let root = ChainRoot {
            model_id: model_id.to_string(),
            dtype: dtype.to_string(),
            codec: codec.to_string(),
            block_size,
            lookahead,
            adapter_id: adapter_id.to_string(),
            weights_revision: weights_revision.to_string(),
            num_loops,
            host_codec: host_codec.to_string(),
        };
        let inner =
            HashPrefixMatcher::with_format_version(root, format_version).map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn block_size(&self) -> usize {
        self.inner.block_size()
    }

    #[getter]
    fn lookahead(&self) -> usize {
        self.inner.lookahead()
    }

    #[pyo3(signature = (salt = None))]
    fn root_digest<'py>(&mut self, py: Python<'py>, salt: Option<&str>) -> Bound<'py, PyBytes> {
        let d = self.inner.root(salt);
        PyBytes::new(py, d.as_bytes())
    }

    /// Hash `tokens` (zero-copy `uint32` NumPy array) and match across all ledgers of
    /// `bookkeeper` (if supplied) in a single GIL-released Rust call.
    #[pyo3(signature = (tokens, bookkeeper = None, salt = None, aux = None, block_aux = None))]
    fn match_and_hash(
        &mut self,
        py: Python<'_>,
        tokens: PyReadonlyArray1<'_, u32>,
        bookkeeper: Option<&NativeKVBookkeeper>,
        salt: Option<&str>,
        aux: Option<&[u8]>,
        block_aux: Option<HashMap<usize, Vec<u8>>>,
    ) -> PyResult<NativePrefixMatch> {
        let contiguous = tokens.as_slice().ok();
        let owned_fallback: Vec<u32> = if contiguous.is_none() {
            tokens.as_array().iter().copied().collect()
        } else {
            Vec::new()
        };
        let token_slice: &[u32] = contiguous.unwrap_or(&owned_fallback);
        let aux_bytes: &[u8] = aux.unwrap_or(b"");
        let block_aux_fx: Option<FxHashMap<usize, Vec<u8>>> =
            block_aux.map(|m| m.into_iter().collect());
        let ledgers_slice: &[BlockLedger] = bookkeeper.map_or(&[], |bk| bk.ledgers.as_slice());

        let matched = py
            .allow_threads(|| {
                self.inner.match_pools(
                    ledgers_slice,
                    token_slice,
                    salt,
                    aux_bytes,
                    block_aux_fx.as_ref(),
                )
            })
            .map_err(to_py_err)?;

        Ok(NativePrefixMatch {
            num_tokens: matched.num_tokens,
            num_blocks: matched.num_blocks,
            root_bytes: *matched.root.as_bytes(),
            digest_bytes: matched.digests.iter().map(|d| *d.as_bytes()).collect(),
            blocks: matched
                .blocks
                .into_iter()
                .map(|g| g.into_iter().map(|b| b.0).collect())
                .collect(),
        })
    }
}

// ---------------------------------------------------------------------------
// 2. NativeKVBookkeeper
// ---------------------------------------------------------------------------

/// Snapshot of KV occupancy returned by `NativeKVBookkeeper.stats()`.
#[pyclass(frozen)]
#[derive(Clone, Debug)]
pub struct NativeKVStats {
    #[pyo3(get)]
    pub num_requests: usize,
    #[pyo3(get)]
    pub usable_blocks: Vec<u32>,
    #[pyo3(get)]
    pub free_blocks: Vec<u32>,
    #[pyo3(get)]
    pub cached_blocks: Vec<u32>,
    #[pyo3(get)]
    pub pinned_blocks: Vec<u32>,
    #[pyo3(get)]
    pub evictions: u64,
    #[pyo3(get)]
    pub lookups: u64,
    #[pyo3(get)]
    pub hit_tokens: u64,
}

/// Coarse-grained multi-group KV ledger + flat block table bookkeeper.
#[pyclass]
pub struct NativeKVBookkeeper {
    ledgers: Vec<BlockLedger>,
    table: BlockTable,
    block_size: u32,
    req_keys: FxHashMap<String, ReqKey>,
    committed: FxHashMap<ReqKey, u32>,
    next_idx: u32,
    lookups: u64,
    hit_tokens: u64,
}

impl NativeKVBookkeeper {
    fn key_or_insert(&mut self, request_id: &str) -> ReqKey {
        if let Some(&key) = self.req_keys.get(request_id) {
            return key;
        }
        let idx = self.next_idx;
        self.next_idx = self.next_idx.wrapping_add(1);
        let key = ReqKey::new(idx, 1);
        self.req_keys.insert(request_id.to_string(), key);
        key
    }

    fn allocate_one(
        &mut self,
        request_id: &str,
        num_tokens: u32,
        prefix_blocks: Option<&[Vec<u32>]>,
    ) -> Result<bool, CoreError> {
        let known = self
            .req_keys
            .get(request_id)
            .is_some_and(|k| self.committed.contains_key(k));
        if prefix_blocks.is_some() && known {
            return Err(CoreError::Engine(format!(
                "request {request_id:?} already holds blocks; prefix invalid"
            )));
        }
        let shared = prefix_blocks.and_then(|g| g.first()).map_or(0, Vec::len);
        if let Some(groups) = prefix_blocks {
            if groups.len() != self.ledgers.len() || groups.iter().any(|ids| ids.len() != shared) {
                return Err(CoreError::InvalidArgument(
                    "prefix_blocks group count or block lengths mismatch".to_string(),
                ));
            }
        }
        let base_tokens = if known {
            let key = self.req_keys[request_id];
            self.committed[&key]
        } else {
            (shared as u32) * self.block_size
        };
        let wanted = (base_tokens + num_tokens).div_ceil(self.block_size) as usize;
        if wanted > self.table.max_blocks_per_request() {
            return Ok(false);
        }
        if !known && self.table.free_rows() == 0 {
            return Ok(false);
        }

        let mut need = Vec::with_capacity(self.ledgers.len());
        for (g, ledger) in self.ledgers.iter().enumerate() {
            let held = if known {
                let key = self.req_keys[request_id];
                self.table.num_blocks(key, g)?
            } else {
                shared
            };
            let extra = wanted.saturating_sub(held);
            let reused_free = prefix_blocks.map_or(0, |groups| {
                groups[g]
                    .iter()
                    .filter(|&&raw| ledger.is_free(BlockId(raw)).unwrap_or(false))
                    .count()
            });
            if (ledger.free_count() as usize) < extra + reused_free {
                return Ok(false);
            }
            need.push(extra);
        }

        let key = self.key_or_insert(request_id);
        if !known {
            self.table.acquire(key)?;
            self.committed.insert(key, 0);
            if prefix_blocks.is_some() {
                self.lookups += 1;
                self.hit_tokens += (shared as u64) * u64::from(self.block_size);
            }
        }
        if let Some(groups) = prefix_blocks {
            if shared > 0 {
                for (g, ledger) in self.ledgers.iter_mut().enumerate() {
                    let bids: Vec<BlockId> = groups[g].iter().copied().map(BlockId).collect();
                    for &bid in &bids {
                        ledger.touch(bid)?;
                    }
                    self.table.append(key, g, &bids)?;
                }
                self.committed
                    .insert(key, (shared as u32) * self.block_size);
            }
        }
        let mut newly = Vec::new();
        for (g, &extra) in need.iter().enumerate() {
            if extra > 0 {
                newly.clear();
                self.ledgers[g].allocate_batch(extra, &mut newly)?;
                self.table.append(key, g, &newly)?;
            }
        }
        Ok(true)
    }

    fn sync_dirty_into_slice(
        &self,
        dirty: &[(u32, u32, u32, u32)],
        dst: &mut [i32],
    ) -> Result<(), CoreError> {
        let num_groups = self.table.num_groups();
        let max_req = self.table.max_requests();
        let max_blk = self.table.max_blocks_per_request();
        let expected_len = num_groups * max_req * max_blk;
        if dst.len() != expected_len {
            return Err(CoreError::InvalidArgument(format!(
                "table_out buffer has {} elements, expected {expected_len}",
                dst.len()
            )));
        }
        let src = self.table.rows_flat();
        for &(g, row, start, stop) in dirty {
            let base = ((g as usize) * max_req + (row as usize)) * max_blk;
            let lo = base + (start as usize);
            let hi = base + (stop as usize);
            dst[lo..hi].copy_from_slice(&src[lo..hi]);
        }
        Ok(())
    }
}

#[pymethods]
impl NativeKVBookkeeper {
    #[new]
    fn new(
        num_blocks_per_group: Vec<u32>,
        block_size: u32,
        max_requests: usize,
        max_blocks_per_request: usize,
    ) -> PyResult<Self> {
        if num_blocks_per_group.is_empty() || block_size == 0 {
            return Err(PyValueError::new_err(
                "num_blocks_per_group must be non-empty and block_size >= 1",
            ));
        }
        let mut ledgers = Vec::with_capacity(num_blocks_per_group.len());
        for count in num_blocks_per_group {
            ledgers.push(BlockLedger::new(count).map_err(to_py_err)?);
        }
        let table = BlockTable::new(ledgers.len(), max_requests, max_blocks_per_request)
            .map_err(to_py_err)?;
        Ok(Self {
            ledgers,
            table,
            block_size,
            req_keys: FxHashMap::default(),
            committed: FxHashMap::default(),
            next_idx: 0,
            lookups: 0,
            hit_tokens: 0,
        })
    }

    #[getter]
    fn block_size(&self) -> u32 {
        self.block_size
    }

    #[getter]
    fn num_groups(&self) -> usize {
        self.ledgers.len()
    }

    fn row_of(&self, request_id: &str) -> Option<u32> {
        let key = self.req_keys.get(request_id)?;
        self.table.row_of(*key)
    }

    fn blocks_of(&self, request_id: &str) -> PyResult<Vec<Vec<u32>>> {
        let Some(&key) = self.req_keys.get(request_id) else {
            return Err(PyValueError::new_err(format!(
                "unknown request {request_id:?}"
            )));
        };
        let mut out = Vec::with_capacity(self.ledgers.len());
        for g in 0..self.ledgers.len() {
            let ids = self
                .table
                .blocks(key, g)
                .map_err(to_py_err)?
                .into_iter()
                .map(|b| b.0)
                .collect();
            out.push(ids);
        }
        Ok(out)
    }

    /// Coarse-grained batch allocation, optionally syncing dirty ranges zero-copy into
    /// a caller-owned `[num_groups, max_requests, max_blocks_per_request]` `int32` NumPy array.
    #[pyo3(signature = (requests, table_out = None))]
    fn allocate_batch(
        &mut self,
        py: Python<'_>,
        requests: Vec<BatchAllocItem>,
        mut table_out: Option<PyReadwriteArray3<'_, i32>>,
    ) -> PyResult<BatchAllocResult> {
        let (granted, dirty) = py
            .allow_threads(|| -> Result<BatchAllocResult, CoreError> {
                let mut flags = Vec::with_capacity(requests.len());
                for (req_id, num_tokens, prefix_blocks) in &requests {
                    let ok = self.allocate_one(req_id, *num_tokens, prefix_blocks.as_deref())?;
                    flags.push(ok);
                }
                let dirty = self.table.take_dirty();
                Ok((flags, dirty))
            })
            .map_err(to_py_err)?;

        if let Some(ref mut arr) = table_out {
            let dst = arr.as_slice_mut().map_err(|_| {
                PyValueError::new_err("table_out must be a C-contiguous int32 NumPy array")
            })?;
            py.allow_threads(|| self.sync_dirty_into_slice(&dirty, dst))
                .map_err(to_py_err)?;
        }
        Ok((granted, dirty))
    }

    /// Coarse-grained batch token commit + optional block-digest registration across all groups.
    #[pyo3(signature = (commits, registrations = None))]
    fn commit_batch(
        &mut self,
        py: Python<'_>,
        commits: Vec<BatchCommitItem>,
        registrations: Option<Vec<BatchRegItem>>,
    ) -> PyResult<usize> {
        py.allow_threads(|| -> Result<usize, CoreError> {
            for (req_id, num_tokens) in &commits {
                let key = self.req_keys.get(req_id).copied().ok_or_else(|| {
                    CoreError::InvalidArgument(format!("unknown request {req_id:?}"))
                })?;
                let prev = self.committed.get(&key).copied().unwrap_or(0);
                let next = prev + *num_tokens;
                let room = (self.table.num_blocks(key, 0)? as u32) * self.block_size;
                if next > room {
                    return Err(CoreError::Engine(format!(
                        "request {req_id:?} commits {next} tokens but holds room for {room}"
                    )));
                }
                self.committed.insert(key, next);
            }
            let mut added = 0usize;
            if let Some(regs) = &registrations {
                for (req_id, digests_raw) in regs {
                    let key = self.req_keys.get(req_id).copied().ok_or_else(|| {
                        CoreError::InvalidArgument(format!("unknown request {req_id:?}"))
                    })?;
                    let mut group_blocks = Vec::with_capacity(self.ledgers.len());
                    for g in 0..self.ledgers.len() {
                        group_blocks.push(self.table.blocks(key, g)?);
                    }
                    let full_blocks = (self.committed[&key] / self.block_size) as usize;
                    for (idx, raw) in digests_raw.iter().enumerate() {
                        if idx >= full_blocks {
                            break;
                        }
                        let digest = Digest16::from_slice(raw)?;
                        if self.ledgers.iter().any(|l| l.lookup(digest).is_some()) {
                            continue;
                        }
                        let mut registered_any = false;
                        for (g, ledger) in self.ledgers.iter_mut().enumerate() {
                            if idx < group_blocks[g].len()
                                && ledger.digest_of(group_blocks[g][idx])?.is_none()
                                && ledger.register(group_blocks[g][idx], digest)?
                            {
                                registered_any = true;
                            }
                        }
                        if registered_any {
                            added += 1;
                        }
                    }
                }
            }
            Ok(added)
        })
        .map_err(to_py_err)
    }

    /// Coarse-grained batch release of finished/preempted requests (leaf-first LRU).
    #[pyo3(signature = (request_ids, table_out = None))]
    fn free_requests(
        &mut self,
        py: Python<'_>,
        request_ids: Vec<String>,
        mut table_out: Option<PyReadwriteArray3<'_, i32>>,
    ) -> PyResult<Vec<(u32, u32, u32, u32)>> {
        let dirty = py
            .allow_threads(|| -> Result<Vec<(u32, u32, u32, u32)>, CoreError> {
                for req_id in &request_ids {
                    let Some(key) = self.req_keys.remove(req_id) else {
                        continue;
                    };
                    if self.committed.remove(&key).is_none() {
                        continue;
                    }
                    for (g, ledger) in self.ledgers.iter_mut().enumerate() {
                        let blocks = self.table.blocks(key, g)?;
                        ledger.free_chain(&blocks)?;
                    }
                    self.table.release(key)?;
                }
                Ok(self.table.take_dirty())
            })
            .map_err(to_py_err)?;

        if let Some(ref mut arr) = table_out {
            let dst = arr.as_slice_mut().map_err(|_| {
                PyValueError::new_err("table_out must be a C-contiguous int32 NumPy array")
            })?;
            py.allow_threads(|| self.sync_dirty_into_slice(&dirty, dst))
                .map_err(to_py_err)?;
        }
        Ok(dirty)
    }

    /// Batch pin physical blocks in `group` against LRU eviction.
    fn pin_blocks(
        &mut self,
        py: Python<'_>,
        group: usize,
        block_ids: PyReadonlyArray1<'_, u32>,
    ) -> PyResult<()> {
        let ids: Vec<u32> = block_ids.as_array().iter().copied().collect();
        py.allow_threads(|| -> Result<(), CoreError> {
            let ledger = self
                .ledgers
                .get_mut(group)
                .ok_or_else(|| CoreError::InvalidArgument(format!("group {group} out of range")))?;
            for raw in ids {
                ledger.pin(BlockId(raw))?;
            }
            Ok(())
        })
        .map_err(to_py_err)
    }

    /// Batch unpin physical blocks in `group`.
    fn unpin_blocks(
        &mut self,
        py: Python<'_>,
        group: usize,
        block_ids: PyReadonlyArray1<'_, u32>,
    ) -> PyResult<()> {
        let ids: Vec<u32> = block_ids.as_array().iter().copied().collect();
        py.allow_threads(|| -> Result<(), CoreError> {
            let ledger = self
                .ledgers
                .get_mut(group)
                .ok_or_else(|| CoreError::InvalidArgument(format!("group {group} out of range")))?;
            for raw in ids {
                ledger.unpin(BlockId(raw))?;
            }
            Ok(())
        })
        .map_err(to_py_err)
    }

    /// Export the full block table as a 3D NumPy `int32` array.
    fn rows_numpy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<i32>>> {
        let shape = (
            self.table.num_groups(),
            self.table.max_requests(),
            self.table.max_blocks_per_request(),
        );
        let flat = self.table.rows_flat().to_vec();
        let arr = numpy::ndarray::Array3::from_shape_vec(shape, flat)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(PyArray3::from_owned_array(py, arr))
    }

    /// O(groups) occupancy snapshot.
    fn stats(&self) -> NativeKVStats {
        NativeKVStats {
            num_requests: self.committed.len(),
            usable_blocks: self
                .ledgers
                .iter()
                .map(BlockLedger::usable_blocks)
                .collect(),
            free_blocks: self.ledgers.iter().map(BlockLedger::free_count).collect(),
            cached_blocks: self.ledgers.iter().map(BlockLedger::cached_count).collect(),
            pinned_blocks: self.ledgers.iter().map(BlockLedger::pinned_count).collect(),
            evictions: self.ledgers.iter().map(BlockLedger::evictions).sum(),
            lookups: self.lookups,
            hit_tokens: self.hit_tokens,
        }
    }

    fn check_integrity(&self) -> PyResult<()> {
        for ledger in &self.ledgers {
            ledger.check_integrity().map_err(to_py_err)?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// 3. NativeSchedulerCore
// ---------------------------------------------------------------------------

/// One request entry in a `NativeStepPlan`.
#[pyclass(frozen)]
#[derive(Clone, Debug)]
pub struct NativePlannedEntry {
    #[pyo3(get)]
    pub request_id: String,
    #[pyo3(get)]
    pub row: u32,
    #[pyo3(get)]
    pub rows: u32,
    #[pyo3(get)]
    pub start_pos: u32,
    #[pyo3(get)]
    pub need_logits: bool,
    #[pyo3(get)]
    pub is_prefill: bool,
}

/// Coarse-grained step plan returned by `NativeSchedulerCore.schedule_step`.
#[pyclass(frozen)]
#[derive(Clone, Debug)]
pub struct NativeStepPlan {
    #[pyo3(get)]
    pub step_id: u64,
    #[pyo3(get)]
    pub mode: String,
    #[pyo3(get)]
    pub prefill_count: usize,
    #[pyo3(get)]
    pub entries: Vec<NativePlannedEntry>,
    #[pyo3(get)]
    pub table_updates: Vec<(u32, u32, u32, u32)>,
}

/// Event returned by `NativeSchedulerCore.update_step`.
#[pyclass(frozen)]
#[derive(Clone, Debug)]
pub struct NativeStepEvent {
    #[pyo3(get)]
    pub request_id: String,
    #[pyo3(get)]
    pub token_ids: Vec<u32>,
    #[pyo3(get)]
    pub finish_reason: Option<String>,
    #[pyo3(get)]
    pub cached_tokens: u32,
}

/// Snapshot returned by `NativeSchedulerCore.snapshot`.
#[pyclass(frozen)]
#[derive(Clone, Debug)]
pub struct NativeSchedulerSnapshot {
    #[pyo3(get)]
    pub num_waiting: usize,
    #[pyo3(get)]
    pub num_running: usize,
    #[pyo3(get)]
    pub num_preempted: usize,
    #[pyo3(get)]
    pub free_blocks: Vec<u32>,
    #[pyo3(get)]
    pub cached_blocks: Vec<u32>,
    #[pyo3(get)]
    pub evictions: u64,
    #[pyo3(get)]
    pub lookups: u64,
    #[pyo3(get)]
    pub hit_tokens: u64,
    #[pyo3(get)]
    pub prefill_streak: u32,
    #[pyo3(get)]
    pub steps: u64,
}

/// Coarse-grained Rust scheduler core exposed via PyO3 (releases GIL during step planning & update).
#[pyclass]
pub struct NativeSchedulerCore {
    inner: SchedulerCore,
    table_requests: usize,
}

#[pymethods]
impl NativeSchedulerCore {
    #[new]
    #[pyo3(signature = (
        num_blocks_per_group,
        block_size,
        max_running,
        max_blocks_per_request,
        max_waiting,
        max_tokens_per_step,
        policy = "fcfs",
        composer = "strict_split",
        max_consecutive_prefills = 2,
        tpot_slo_ms = 50.0,
        preemption_policy = "newest",
        pressure_high = 0.90,
        max_model_len = None,
        eos_token_ids = None,
        prefix_model_id = None,
        prefix_dtype = "bf16",
        prefix_codec = "raw",
        prefix_lookahead = 0,
        max_bypasses = None,
        table_requests = None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        num_blocks_per_group: Vec<u32>,
        block_size: u32,
        max_running: usize,
        max_blocks_per_request: usize,
        max_waiting: usize,
        max_tokens_per_step: u32,
        policy: &str,
        composer: &str,
        max_consecutive_prefills: u32,
        tpot_slo_ms: f64,
        preemption_policy: &str,
        pressure_high: f64,
        max_model_len: Option<u32>,
        eos_token_ids: Option<Vec<u32>>,
        prefix_model_id: Option<&str>,
        prefix_dtype: &str,
        prefix_codec: &str,
        prefix_lookahead: u32,
        max_bypasses: Option<u32>,
        table_requests: Option<usize>,
    ) -> PyResult<Self> {
        let table_requests = table_requests.unwrap_or(max_running);
        if table_requests < max_running {
            return Err(PyValueError::new_err(
                "table_requests must cover max_running",
            ));
        }
        let queue_policy = match policy {
            "fcfs" => QueuePolicy::Fcfs,
            "priority" => QueuePolicy::Priority,
            "slo_slack" => QueuePolicy::SloSlack,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown scheduling policy {other:?}"
                )))
            }
        };
        let composer_cfg = match composer {
            "strict_split" => ComposerConfig::StrictSplit {
                max_consecutive_prefills,
            },
            "mixed_budget" => ComposerConfig::MixedBudget {
                tpot_slo_ms,
                ewma_alpha: 0.2,
                base_decode_ms: 5.0,
                decode_per_req_ms: 0.25,
                prefill_ms_per_token: 0.05,
            },
            other => return Err(PyValueError::new_err(format!("unknown composer {other:?}"))),
        };
        let preempt = match preemption_policy {
            "newest" => PreemptionPolicy::Newest,
            "lowest_progress" => PreemptionPolicy::LowestProgress,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown preemption_policy {other:?}"
                )))
            }
        };
        let matcher = if let Some(model_id) = prefix_model_id {
            let mut root = ChainRoot::new(model_id, prefix_dtype, prefix_codec, block_size)
                .map_err(to_py_err)?;
            root.lookahead = prefix_lookahead;
            Some(HashPrefixMatcher::new(root).map_err(to_py_err)?)
        } else {
            None
        };
        let cfg = SchedulerCoreConfig {
            num_groups: num_blocks_per_group.len(),
            num_blocks_per_group,
            block_size,
            max_running,
            max_blocks_per_request,
            max_waiting,
            max_tokens_per_step,
            max_model_len,
            policy: queue_policy,
            max_bypasses,
            composer: composer_cfg,
            preemption_policy: preempt,
            pressure_high,
            queue_timeout_us: None,
            preemption_timeout_us: None,
            eos_token_ids: eos_token_ids.unwrap_or_default(),
        };
        let inner = SchedulerCore::new(cfg, matcher, None, None).map_err(to_py_err)?;
        Ok(Self {
            inner,
            table_requests,
        })
    }

    #[pyo3(signature = (
        request_id,
        tokens,
        max_tokens,
        priority = 0,
        arrival_us = 0,
        deadline_us = None,
        prefix_cache = true,
        cache_salt = None,
        ignore_eos = false,
        min_tokens = 0,
        stop_token_ids = None,
        tbt_slo_ms = None,
        ttft_target_us = None,
        est_prefill_us = None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn add_request(
        &mut self,
        py: Python<'_>,
        request_id: String,
        tokens: PyReadonlyArray1<'_, u32>,
        max_tokens: u32,
        priority: i32,
        arrival_us: i64,
        deadline_us: Option<i64>,
        prefix_cache: bool,
        cache_salt: Option<String>,
        ignore_eos: bool,
        min_tokens: u32,
        stop_token_ids: Option<Vec<u32>>,
        tbt_slo_ms: Option<f64>,
        ttft_target_us: Option<i64>,
        est_prefill_us: Option<i64>,
    ) -> PyResult<()> {
        let tok_vec: Vec<u32> = tokens.as_array().iter().copied().collect();
        py.allow_threads(|| {
            self.inner.add_request(NewRequest {
                ext_id: request_id,
                tokens: tok_vec,
                max_tokens,
                priority,
                arrival_us,
                deadline_us,
                tbt_slo_ms,
                ttft_target_us,
                est_prefill_us,
                prefix_cache,
                cache_salt,
                ignore_eos,
                min_tokens,
                stop_token_ids: stop_token_ids.unwrap_or_default(),
            })
        })
        .map_err(to_py_err)?;
        Ok(())
    }

    fn observe_step(&mut self, decode_batch: usize, prefill_tokens: u32, step_ms: f64) {
        self.inner
            .composer_mut()
            .observe(decode_batch, prefill_tokens, step_ms);
    }

    fn prefill_chunk_budget(
        &self,
        decode_batch: usize,
        decode_rows: u32,
        total_budget: u32,
    ) -> u32 {
        self.inner
            .prefill_chunk_budget(decode_batch, decode_rows, total_budget)
    }

    fn take_preempted(&mut self) -> Vec<(String, u32)> {
        self.inner.take_preempted()
    }

    fn abort(&mut self, py: Python<'_>, request_id: &str) -> bool {
        py.allow_threads(|| self.inner.abort(request_id, FinishReason::Cancelled))
    }

    fn abort_with_reason(&mut self, py: Python<'_>, request_id: &str, reason: &str) -> bool {
        let fr = match reason {
            "stop" => FinishReason::Stop,
            "length" => FinishReason::Length,
            "timeout" => FinishReason::Timeout,
            "error" => FinishReason::Error,
            _ => FinishReason::Cancelled,
        };
        py.allow_threads(|| self.inner.abort(request_id, fr))
    }

    fn take_events(&mut self) -> Vec<NativeStepEvent> {
        self.inner
            .take_events()
            .into_iter()
            .map(|ev| NativeStepEvent {
                request_id: ev.ext_id,
                token_ids: ev.token_ids,
                finish_reason: ev
                    .finish_reason
                    .map(|r| finish_reason_to_str(r).to_string()),
                cached_tokens: ev.cached_tokens,
            })
            .collect()
    }

    #[pyo3(signature = (now_us, lookahead = None, table_out = None))]
    fn schedule_step(
        &mut self,
        py: Python<'_>,
        now_us: i64,
        lookahead: Option<HashMap<String, u32>>,
        mut table_out: Option<PyReadwriteArray3<'_, i32>>,
    ) -> PyResult<Option<NativeStepPlan>> {
        let dst = self.output_slice(table_out.as_mut())?;
        let plan_opt = py
            .allow_threads(|| {
                let mut la_map: FxHashMap<ReqKey, u32> = FxHashMap::default();
                if let Some(la) = lookahead {
                    for (id, k) in la {
                        if let Some(key) = self.inner.roster().key_of(&id) {
                            la_map.insert(key, k);
                        }
                    }
                }
                self.inner.schedule_step(now_us, &la_map)
            })
            .map_err(to_py_err)?;

        let Some(plan) = plan_opt else {
            return Ok(None);
        };
        if let Some(dst) = dst {
            py.allow_threads(|| self.sync_dirty(&plan.table_updates, dst));
        }

        Ok(Some(NativeStepPlan {
            step_id: plan.step_id,
            mode: mode_to_str(plan.mode).to_string(),
            prefill_count: plan.prefill_count,
            entries: plan
                .entries
                .into_iter()
                .map(|e| NativePlannedEntry {
                    request_id: e.ext_id,
                    row: e.row,
                    rows: e.rows,
                    start_pos: e.start_pos,
                    need_logits: e.need_logits,
                    is_prefill: e.is_prefill,
                })
                .collect(),
            table_updates: plan.table_updates,
        }))
    }

    #[pyo3(signature = (now_us, blocked_ids = None, table_out = None))]
    fn run_ahead_step(
        &mut self,
        py: Python<'_>,
        now_us: i64,
        blocked_ids: Option<Vec<String>>,
        mut table_out: Option<PyReadwriteArray3<'_, i32>>,
    ) -> PyResult<Option<NativeStepPlan>> {
        let dst = self.output_slice(table_out.as_mut())?;
        let plan_opt = py
            .allow_threads(|| {
                let blocked: FxHashSet<String> = blocked_ids
                    .map(|v| v.into_iter().collect())
                    .unwrap_or_default();
                self.inner.run_ahead_step(now_us, &blocked)
            })
            .map_err(to_py_err)?;

        let Some(plan) = plan_opt else {
            return Ok(None);
        };
        if let Some(dst) = dst {
            py.allow_threads(|| self.sync_dirty(&plan.table_updates, dst));
        }

        Ok(Some(NativeStepPlan {
            step_id: plan.step_id,
            mode: mode_to_str(plan.mode).to_string(),
            prefill_count: plan.prefill_count,
            entries: plan
                .entries
                .into_iter()
                .map(|e| NativePlannedEntry {
                    request_id: e.ext_id,
                    row: e.row,
                    rows: e.rows,
                    start_pos: e.start_pos,
                    need_logits: e.need_logits,
                    is_prefill: e.is_prefill,
                })
                .collect(),
            table_updates: plan.table_updates,
        }))
    }

    fn fail_step(&mut self, step_id: u64) -> PyResult<()> {
        self.inner.fail_step(step_id).map_err(to_py_err)
    }

    fn retreat(&mut self) -> PyResult<()> {
        self.inner.retreat().map_err(to_py_err)
    }

    fn drop_ahead(&mut self, step_id: u64) -> PyResult<()> {
        self.inner.drop_ahead(step_id).map_err(to_py_err)
    }

    #[getter]
    fn in_flight(&self) -> bool {
        self.inner.in_flight()
    }

    fn update_step(
        &mut self,
        py: Python<'_>,
        step_id: u64,
        emitted_per_req: Vec<Vec<u32>>,
        now_us: i64,
    ) -> PyResult<Vec<NativeStepEvent>> {
        let events = py
            .allow_threads(|| -> Result<Vec<ayaka_core::StepEvent>, CoreError> {
                self.inner.update_step(step_id, &emitted_per_req, now_us)?;
                Ok(self.inner.take_events())
            })
            .map_err(to_py_err)?;

        Ok(events
            .into_iter()
            .map(|ev| NativeStepEvent {
                request_id: ev.ext_id,
                token_ids: ev.token_ids,
                finish_reason: ev
                    .finish_reason
                    .map(|r| finish_reason_to_str(r).to_string()),
                cached_tokens: ev.cached_tokens,
            })
            .collect())
    }

    #[getter]
    fn has_unfinished(&self) -> bool {
        self.inner.has_unfinished()
    }

    #[getter]
    fn num_waiting(&self) -> usize {
        self.inner.num_waiting()
    }

    fn check_integrity(&self) -> PyResult<()> {
        for ledger in self.inner.ledgers() {
            ledger.check_integrity().map_err(to_py_err)?;
        }
        Ok(())
    }

    #[pyo3(signature = (tokens, salt = None))]
    fn cached_prefix_blocks(&mut self, tokens: Vec<u32>, salt: Option<&str>) -> usize {
        self.inner.cached_prefix_blocks(&tokens, salt)
    }

    fn snapshot(&self) -> NativeSchedulerSnapshot {
        let s = self.inner.snapshot();
        NativeSchedulerSnapshot {
            num_waiting: s.num_waiting,
            num_running: s.num_running,
            num_preempted: s.num_preempted,
            free_blocks: s.free_blocks,
            cached_blocks: s.cached_blocks,
            evictions: s.evictions,
            lookups: s.lookups,
            hit_tokens: s.hit_tokens,
            prefill_streak: s.prefill_streak,
            steps: s.steps,
        }
    }
}

impl NativeSchedulerCore {
    fn output_slice<'a>(
        &self,
        arr: Option<&'a mut PyReadwriteArray3<'_, i32>>,
    ) -> PyResult<Option<&'a mut [i32]>> {
        let Some(arr) = arr else {
            return Ok(None);
        };
        let table = self.inner.table();
        let shape = [
            table.num_groups(),
            self.table_requests,
            table.max_blocks_per_request(),
        ];
        if arr.shape() != shape || !arr.is_c_contiguous() {
            return Err(PyValueError::new_err(format!(
                "table_out must be C-contiguous with shape {shape:?}"
            )));
        }
        arr.as_slice_mut()
            .map(Some)
            .map_err(|_| PyValueError::new_err("table_out is not writable as a slice"))
    }

    fn sync_dirty(&self, dirty: &[(u32, u32, u32, u32)], dst: &mut [i32]) {
        let table = self.inner.table();
        let src = table.rows_flat();
        let width = table.max_blocks_per_request();
        for &(g, r, start, stop) in dirty {
            // The engine may cap running requests below the physical table size.
            let offset = |rows| ((g as usize) * rows + r as usize) * width + start as usize;
            let from = offset(table.max_requests());
            let to = offset(self.table_requests);
            let count = (stop - start) as usize;
            dst[to..to + count].copy_from_slice(&src[from..from + count]);
        }
    }
}

// ---------------------------------------------------------------------------
// 4. NativeUnifiedArena
// ---------------------------------------------------------------------------

fn parse_band(band: &str) -> PyResult<BandKind> {
    match band {
        "gdn_state" | "gdn" => Ok(BandKind::GdnState),
        "kv" => Ok(BandKind::Kv),
        "tile" => Ok(BandKind::Tile),
        other => Err(PyValueError::new_err(format!(
            "unknown band {other:?}; expected 'gdn_state', 'kv', or 'tile'"
        ))),
    }
}

/// Snapshot of [`NativeUnifiedArena`] occupancy and frontiers.
#[pyclass(frozen)]
#[derive(Clone, Debug)]
pub struct NativeArenaStats {
    #[pyo3(get)]
    pub capacity: usize,
    #[pyo3(get)]
    pub used_gdn: usize,
    #[pyo3(get)]
    pub used_kv: usize,
    #[pyo3(get)]
    pub used_tile: usize,
    #[pyo3(get)]
    pub pending_free: usize,
    #[pyo3(get)]
    pub free_pages: usize,
    #[pyo3(get)]
    pub low_frontier: usize,
    #[pyo3(get)]
    pub high_frontier: usize,
}

/// Pure-Rust two-ended physical arena exposed via PyO3.
#[pyclass]
pub struct NativeUnifiedArena {
    inner: UnifiedArena,
}

#[pymethods]
impl NativeUnifiedArena {
    #[new]
    fn new(capacity: usize) -> PyResult<Self> {
        let inner = UnifiedArena::new(capacity).map_err(to_py_err)?;
        Ok(Self { inner })
    }

    fn acquire(&mut self, band: &str, count: usize) -> PyResult<Vec<u32>> {
        let kind = parse_band(band)?;
        self.inner.acquire(kind, count).map_err(to_py_err)
    }

    #[pyo3(signature = (band, vpages, fwd_id = None))]
    fn free(&mut self, band: &str, vpages: Vec<u32>, fwd_id: Option<u64>) -> PyResult<()> {
        let kind = parse_band(band)?;
        self.inner.free(kind, &vpages, fwd_id).map_err(to_py_err)
    }

    fn on_step_processed(&mut self, fwd_id: u64) -> usize {
        self.inner.on_step_processed(fwd_id)
    }

    fn resolve(&self, vpage: u32) -> Option<u32> {
        self.inner.resolve(vpage)
    }

    #[pyo3(signature = (band, max_moves = 4096))]
    fn flush_opportunistic(
        &mut self,
        band: &str,
        max_moves: usize,
    ) -> PyResult<Vec<(u32, u32, u32)>> {
        let kind = parse_band(band)?;
        Ok(self
            .inner
            .flush_opportunistic(kind, max_moves)
            .into_iter()
            .map(|m| (m.vpage, m.src_phys, m.dst_phys))
            .collect())
    }

    fn stats(&self) -> NativeArenaStats {
        let s = self.inner.stats();
        NativeArenaStats {
            capacity: s.capacity,
            used_gdn: s.used_gdn,
            used_kv: s.used_kv,
            used_tile: s.used_tile,
            pending_free: s.pending_free,
            free_pages: s.free_pages,
            low_frontier: s.low_frontier,
            high_frontier: s.high_frontier,
        }
    }

    fn check_integrity(&self) -> PyResult<()> {
        self.inner.check_integrity().map_err(to_py_err)
    }
}

// ---------------------------------------------------------------------------
// 5. NativePdMutex
// ---------------------------------------------------------------------------

/// Lease reply returned by `NativePdMutex` operations.
#[pyclass(frozen)]
#[derive(Clone, Debug)]
pub struct NativeLeaseReply {
    #[pyo3(get)]
    pub granted: bool,
    #[pyo3(get)]
    pub lease_id: u64,
    #[pyo3(get)]
    pub fence_epoch: u64,
    #[pyo3(get)]
    pub expires_at_ms: u64,
    #[pyo3(get)]
    pub current_owner: String,
}

/// Expired lease emitted by `NativePdMutex.expire_tick`.
#[pyclass(frozen)]
#[derive(Clone, Debug)]
pub struct NativeExpiredLease {
    #[pyo3(get)]
    pub lease_id: u64,
    #[pyo3(get)]
    pub scope: String,
    #[pyo3(get)]
    pub resource_key: String,
    #[pyo3(get)]
    pub previous_owner: String,
    #[pyo3(get)]
    pub new_fence_epoch: u64,
}

/// Coarse-grained Rust `PdMutexEngine` exposed via PyO3 (O(1) Hashed Timing Wheel + fencing).
#[pyclass]
pub struct NativePdMutex {
    inner: PdMutexEngine,
}

#[pymethods]
impl NativePdMutex {
    #[new]
    #[pyo3(signature = (tick_ms = 10, initial_fence_epoch = 1))]
    fn new(tick_ms: u64, initial_fence_epoch: u64) -> PyResult<Self> {
        let inner = PdMutexEngine::new(tick_ms, initial_fence_epoch).map_err(to_py_cluster_err)?;
        Ok(Self { inner })
    }

    fn acquire(
        &mut self,
        py: Python<'_>,
        scope: &str,
        resource_key: &str,
        owner_id: &str,
        ttl_ms: u64,
        now_ms: u64,
    ) -> PyResult<NativeLeaseReply> {
        let parsed = LockScope::parse(scope).map_err(to_py_cluster_err)?;
        let key = LockKey::new(parsed, resource_key);
        let reply = py
            .allow_threads(|| self.inner.acquire(key, owner_id, ttl_ms, now_ms))
            .map_err(to_py_cluster_err)?;
        Ok(NativeLeaseReply {
            granted: reply.granted,
            lease_id: reply.lease_id,
            fence_epoch: reply.fence_epoch,
            expires_at_ms: reply.expires_at_ms,
            current_owner: reply.current_owner,
        })
    }

    fn renew(
        &mut self,
        py: Python<'_>,
        lease_id: u64,
        owner_id: &str,
        expected_fence: u64,
        ttl_ms: u64,
        now_ms: u64,
    ) -> PyResult<NativeLeaseReply> {
        let reply = py
            .allow_threads(|| {
                self.inner
                    .renew(lease_id, owner_id, expected_fence, ttl_ms, now_ms)
            })
            .map_err(to_py_cluster_err)?;
        Ok(NativeLeaseReply {
            granted: reply.granted,
            lease_id: reply.lease_id,
            fence_epoch: reply.fence_epoch,
            expires_at_ms: reply.expires_at_ms,
            current_owner: reply.current_owner,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn handoff(
        &mut self,
        py: Python<'_>,
        lease_id: u64,
        from_owner: &str,
        to_owner: &str,
        expected_fence: u64,
        new_ttl_ms: u64,
        now_ms: u64,
    ) -> PyResult<NativeLeaseReply> {
        let reply = py
            .allow_threads(|| {
                self.inner.handoff(
                    lease_id,
                    from_owner,
                    to_owner,
                    expected_fence,
                    new_ttl_ms,
                    now_ms,
                )
            })
            .map_err(to_py_cluster_err)?;
        Ok(NativeLeaseReply {
            granted: reply.granted,
            lease_id: reply.lease_id,
            fence_epoch: reply.fence_epoch,
            expires_at_ms: reply.expires_at_ms,
            current_owner: reply.current_owner,
        })
    }

    fn release(
        &mut self,
        py: Python<'_>,
        lease_id: u64,
        owner_id: &str,
        expected_fence: u64,
        now_ms: u64,
    ) -> NativeLeaseReply {
        let reply = py.allow_threads(|| {
            self.inner
                .release(lease_id, owner_id, expected_fence, now_ms)
        });
        NativeLeaseReply {
            granted: reply.granted,
            lease_id: reply.lease_id,
            fence_epoch: reply.fence_epoch,
            expires_at_ms: reply.expires_at_ms,
            current_owner: reply.current_owner,
        }
    }

    fn verify_fence(
        &self,
        scope: &str,
        resource_key: &str,
        owner_id: &str,
        fence_epoch: u64,
        now_ms: u64,
    ) -> PyResult<bool> {
        let parsed = LockScope::parse(scope).map_err(to_py_cluster_err)?;
        let key = LockKey::new(parsed, resource_key);
        Ok(self.inner.verify_fence(&key, owner_id, fence_epoch, now_ms))
    }

    fn expire_tick(&mut self, py: Python<'_>, now_ms: u64) -> Vec<NativeExpiredLease> {
        let expired = py.allow_threads(|| self.inner.expire_tick(now_ms));
        expired
            .into_iter()
            .map(|e| NativeExpiredLease {
                lease_id: e.lease_id,
                scope: e.key.scope.as_str().to_string(),
                resource_key: e.key.resource_key,
                previous_owner: e.previous_owner,
                new_fence_epoch: e.new_fence_epoch,
            })
            .collect()
    }

    #[getter]
    fn active_leases(&self) -> usize {
        self.inner.active_leases()
    }

    #[getter]
    fn current_fence_epoch(&self) -> u64 {
        self.inner.current_fence_epoch()
    }

    /// Create a WAL-backed `NativePdMutex` whose fence epoch survives restarts monotonically.
    #[staticmethod]
    #[pyo3(signature = (wal_path, tick_ms = 10, block_size = 10000))]
    fn with_wal(wal_path: &str, tick_ms: u64, block_size: u64) -> PyResult<Self> {
        let inner =
            PdMutexEngine::with_wal(tick_ms, wal_path, block_size).map_err(to_py_cluster_err)?;
        Ok(Self { inner })
    }

    /// Atomic all-or-nothing batch acquire over `(scope, resource_key)` pairs.
    fn acquire_batch(
        &mut self,
        py: Python<'_>,
        keys: Vec<(String, String)>,
        owner_id: &str,
        ttl_ms: u64,
        now_ms: u64,
    ) -> PyResult<(bool, Vec<NativeLeaseReply>)> {
        let mut parsed_keys = Vec::with_capacity(keys.len());
        for (scope, rk) in keys {
            let sc = LockScope::parse(&scope).map_err(to_py_cluster_err)?;
            parsed_keys.push(LockKey::new(sc, rk));
        }
        let (ok, replies) = py
            .allow_threads(|| {
                self.inner
                    .acquire_batch(&parsed_keys, owner_id, ttl_ms, now_ms)
            })
            .map_err(to_py_cluster_err)?;
        let py_replies = replies
            .into_iter()
            .map(|r| NativeLeaseReply {
                granted: r.granted,
                lease_id: r.lease_id,
                fence_epoch: r.fence_epoch,
                expires_at_ms: r.expires_at_ms,
                current_owner: r.current_owner,
            })
            .collect();
        Ok((ok, py_replies))
    }

    fn renew_batch(
        &mut self,
        py: Python<'_>,
        leases: Vec<(u64, u64)>,
        owner_id: &str,
        ttl_ms: u64,
        now_ms: u64,
    ) -> PyResult<(bool, Vec<NativeLeaseReply>)> {
        let (ok, replies) = py
            .allow_threads(|| self.inner.renew_batch(&leases, owner_id, ttl_ms, now_ms))
            .map_err(to_py_cluster_err)?;
        let py_replies = replies
            .into_iter()
            .map(|r| NativeLeaseReply {
                granted: r.granted,
                lease_id: r.lease_id,
                fence_epoch: r.fence_epoch,
                expires_at_ms: r.expires_at_ms,
                current_owner: r.current_owner,
            })
            .collect();
        Ok((ok, py_replies))
    }

    fn release_batch(
        &mut self,
        py: Python<'_>,
        leases: Vec<(u64, u64)>,
        owner_id: &str,
        now_ms: u64,
    ) -> (bool, Vec<NativeLeaseReply>) {
        let (ok, replies) =
            py.allow_threads(|| self.inner.release_batch(&leases, owner_id, now_ms));
        let py_replies = replies
            .into_iter()
            .map(|r| NativeLeaseReply {
                granted: r.granted,
                lease_id: r.lease_id,
                fence_epoch: r.fence_epoch,
                expires_at_ms: r.expires_at_ms,
                current_owner: r.current_owner,
            })
            .collect();
        (ok, py_replies)
    }
}

/// Python module definition (`import ayaka_native`).
#[pymodule]
fn ayaka_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<NativePrefixMatch>()?;
    m.add_class::<NativePrefixMatcher>()?;
    m.add_class::<NativeKVStats>()?;
    m.add_class::<NativeKVBookkeeper>()?;
    m.add_class::<NativePlannedEntry>()?;
    m.add_class::<NativeStepPlan>()?;
    m.add_class::<NativeStepEvent>()?;
    m.add_class::<NativeSchedulerSnapshot>()?;
    m.add_class::<NativeSchedulerCore>()?;
    m.add_class::<NativeArenaStats>()?;
    m.add_class::<NativeUnifiedArena>()?;
    m.add_class::<NativeLeaseReply>()?;
    m.add_class::<NativeExpiredLease>()?;
    m.add_class::<NativePdMutex>()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bookkeeper_batch_lifecycle_without_python() {
        let mut bk = NativeKVBookkeeper {
            ledgers: vec![BlockLedger::new(8).unwrap(), BlockLedger::new(8).unwrap()],
            table: BlockTable::new(2, 4, 8).unwrap(),
            block_size: 4,
            req_keys: FxHashMap::default(),
            committed: FxHashMap::default(),
            next_idx: 0,
            lookups: 0,
            hit_tokens: 0,
        };
        assert!(bk.allocate_one("r0", 8, None).unwrap());
        let dirty = bk.table.take_dirty();
        assert_eq!(dirty.len(), 2);
        let mut buf = vec![0i32; 2 * 4 * 8];
        bk.sync_dirty_into_slice(&dirty, &mut buf).unwrap();
        assert_eq!(buf[0], 1);
        assert_eq!(buf[1], 2);
    }
}
