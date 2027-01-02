//! Step composition (`StrictSplit` / `MixedBudget`), preemption victim selection, and
//! pure-Rust `SchedulerCore` matching `python/ayaka/scheduler/` semantics.

use std::collections::VecDeque;

use rustc_hash::{FxHashMap, FxHashSet};

use crate::error::CoreError;
use crate::ledger::BlockLedger;
use crate::prefix::{HashPrefixMatcher, PrefixMatch};
use crate::queue::{DaryQueue, QueuePolicy};
use crate::roster::{FinishReason, NewRequest, RequestSlot, RequestStatus, SlabRoster};
use crate::state::{StateCheckpointStore, StateSlotPool};
use crate::table::{BlockTable, DirtyRange};
use crate::types::{BlockId, Digest16, ReqKey};

/// Forward mode of one scheduled step.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum ForwardMode {
    Prefill = 0,
    Decode = 1,
    Verify = 2,
    Mixed = 3,
}

/// Victim selection policy when KV memory is exhausted.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum PreemptionPolicy {
    Newest,
    LowestProgress,
}

/// Step composition strategy (`StrictSplit` or `MixedBudget` TPOT-SLO EWMA).
#[derive(Clone, Debug)]
pub enum ComposerConfig {
    StrictSplit {
        max_consecutive_prefills: u32,
    },
    MixedBudget {
        tpot_slo_ms: f64,
        ewma_alpha: f64,
        base_decode_ms: f64,
        decode_per_req_ms: f64,
        prefill_ms_per_token: f64,
    },
}

impl Default for ComposerConfig {
    fn default() -> Self {
        Self::StrictSplit {
            max_consecutive_prefills: 2,
        }
    }
}

/// Strategy engine composing prefill/decode/mixed steps and tracking EWMA latency.
#[derive(Clone, Debug)]
pub struct StepComposer {
    config: ComposerConfig,
    pressure_high: f64,
}

impl StepComposer {
    pub fn new(config: ComposerConfig, pressure_high: f64) -> Result<Self, CoreError> {
        if let ComposerConfig::StrictSplit {
            max_consecutive_prefills,
        } = config
        {
            if max_consecutive_prefills == 0 {
                return Err(CoreError::InvalidArgument(
                    "max_consecutive_prefills must be >= 1".to_string(),
                ));
            }
        }
        if let ComposerConfig::MixedBudget {
            tpot_slo_ms,
            ewma_alpha,
            base_decode_ms,
            decode_per_req_ms,
            prefill_ms_per_token,
        } = config
        {
            if tpot_slo_ms <= 0.0
                || !(0.0 < ewma_alpha && ewma_alpha <= 1.0)
                || base_decode_ms < 0.0
                || decode_per_req_ms < 0.0
                || prefill_ms_per_token <= 0.0
            {
                return Err(CoreError::InvalidArgument(
                    "invalid MixedBudget composer parameters".to_string(),
                ));
            }
        }
        Ok(Self {
            config,
            pressure_high,
        })
    }

    pub fn config(&self) -> &ComposerConfig {
        &self.config
    }

    /// Estimated decode step latency `t_decode(B)` in ms (for `MixedBudget`).
    pub fn estimate_decode_ms(&self, decode_batch: usize) -> f64 {
        if decode_batch == 0 {
            return 0.0;
        }
        match self.config {
            ComposerConfig::StrictSplit { .. } => 0.0,
            ComposerConfig::MixedBudget {
                base_decode_ms,
                decode_per_req_ms,
                ..
            } => base_decode_ms + decode_per_req_ms * (decode_batch as f64),
        }
    }

    /// Compute `clamp(floor((tpot_slo_ms - t_decode(B)) / c_p), 0, total_budget - decode_rows)`.
    pub fn prefill_chunk_budget(
        &self,
        decode_batch: usize,
        decode_rows: u32,
        total_budget: u32,
    ) -> u32 {
        self.prefill_chunk_budget_for_slo(decode_batch, decode_rows, total_budget, None)
    }

    /// Compute the prefill chunk budget using the tighter of `tpot_slo_ms` and `slo_ms_override`.
    pub fn prefill_chunk_budget_for_slo(
        &self,
        decode_batch: usize,
        decode_rows: u32,
        total_budget: u32,
        slo_ms_override: Option<f64>,
    ) -> u32 {
        let token_cap = total_budget.saturating_sub(decode_rows);
        if token_cap == 0 {
            return 0;
        }
        match self.config {
            ComposerConfig::StrictSplit { .. } => 0,
            ComposerConfig::MixedBudget {
                tpot_slo_ms,
                prefill_ms_per_token,
                ..
            } => {
                let effective_slo_ms = match slo_ms_override {
                    Some(slo) if slo.is_finite() && slo > 0.0 => tpot_slo_ms.min(slo),
                    _ => tpot_slo_ms,
                };
                let headroom = effective_slo_ms - self.estimate_decode_ms(decode_batch);
                if headroom <= 0.0 {
                    return 0;
                }
                let slo_tokens = (headroom / prefill_ms_per_token).floor().max(0.0) as u32;
                slo_tokens.min(token_cap)
            }
        }
    }

    /// Update EWMA latency estimates from an observed step duration (for `MixedBudget`).
    pub fn observe(&mut self, decode_batch: usize, prefill_tokens: u32, step_ms: f64) {
        if !step_ms.is_finite() || step_ms < 0.0 {
            return;
        }
        let decode_est = self.estimate_decode_ms(decode_batch);
        if let ComposerConfig::MixedBudget {
            ewma_alpha,
            base_decode_ms,
            prefill_ms_per_token,
            ..
        } = &mut self.config
        {
            if decode_batch > 0 && prefill_tokens == 0 {
                let error = step_ms - decode_est;
                *base_decode_ms = (*base_decode_ms + *ewma_alpha * error).max(0.0);
            } else if prefill_tokens > 0 {
                let marginal = ((step_ms - decode_est) / f64::from(prefill_tokens)).max(1e-4);
                *prefill_ms_per_token =
                    (1.0 - *ewma_alpha) * *prefill_ms_per_token + *ewma_alpha * marginal;
            }
        }
    }
}

/// Choose which running request to preempt under KV pressure, matching Python `select_victim`.
pub fn select_victim(roster: &SlabRoster, policy: PreemptionPolicy) -> Option<ReqKey> {
    let mut best_key: Option<ReqKey> = None;
    match policy {
        PreemptionPolicy::LowestProgress => {
            let mut best_score: Option<(i32, i32, i32, i64)> = None;
            for &key in roster.running_order() {
                let Some(slot) = roster.get(key) else {
                    continue;
                };
                let score = (
                    -slot.priority,
                    -(slot.output_len as i32),
                    -(slot.computed as i32),
                    slot.arrival_us,
                );
                if best_score.is_none_or(|b| score >= b) {
                    best_score = Some(score);
                    best_key = Some(key);
                }
            }
        }
        PreemptionPolicy::Newest => {
            let mut best_score: Option<(i32, i64)> = None;
            for &key in roster.running_order() {
                let Some(slot) = roster.get(key) else {
                    continue;
                };
                let score = (-slot.priority, slot.arrival_us);
                if best_score.is_none_or(|b| score >= b) {
                    best_score = Some(score);
                    best_key = Some(key);
                }
            }
        }
    }
    best_key
}

/// Next prefill chunk ending on a block boundary unless it completes the prompt.
#[inline]
pub fn next_chunk(prompt_length: u32, computed: u32, budget: u32, block_size: u32) -> u32 {
    let remaining = prompt_length.saturating_sub(computed);
    if remaining <= budget {
        return remaining;
    }
    let aligned = budget.saturating_sub((computed + budget) % block_size);
    if aligned > 0 {
        aligned
    } else {
        budget
    }
}

/// One request entry inside a scheduled `StepPlan`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PlannedEntry {
    pub key: ReqKey,
    pub ext_id: String,
    pub row: u32,
    pub rows: u32,
    pub start_pos: u32,
    pub need_logits: bool,
    pub is_prefill: bool,
}

/// Output of `SchedulerCore::schedule_step`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StepPlan {
    pub step_id: u64,
    pub mode: ForwardMode,
    pub prefill_count: usize,
    pub entries: Vec<PlannedEntry>,
    pub table_updates: Vec<DirtyRange>,
}

/// Per-request event emitted by `SchedulerCore::update_step`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StepEvent {
    pub ext_id: String,
    pub token_ids: Vec<u32>,
    pub finish_reason: Option<FinishReason>,
    pub cached_tokens: u32,
}

/// Snapshot of KV occupancy and scheduler state.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SchedulerSnapshot {
    pub num_waiting: usize,
    pub num_running: usize,
    pub num_preempted: usize,
    pub free_blocks: Vec<u32>,
    pub cached_blocks: Vec<u32>,
    pub evictions: u64,
    pub lookups: u64,
    pub hit_tokens: u64,
    pub prefill_streak: u32,
    pub steps: u64,
}

/// Configuration for `SchedulerCore`.
#[derive(Clone, Debug)]
pub struct SchedulerCoreConfig {
    pub num_groups: usize,
    pub num_blocks_per_group: Vec<u32>,
    pub block_size: u32,
    pub max_running: usize,
    pub max_blocks_per_request: usize,
    pub max_waiting: usize,
    pub max_tokens_per_step: u32,
    pub max_model_len: Option<u32>,
    pub policy: QueuePolicy,
    pub max_bypasses: Option<u32>,
    pub composer: ComposerConfig,
    pub preemption_policy: PreemptionPolicy,
    pub pressure_high: f64,
    pub queue_timeout_us: Option<i64>,
    pub preemption_timeout_us: Option<i64>,
    pub eos_token_ids: Vec<u32>,
}

#[derive(Clone, Debug)]
struct RequestChain {
    parent: Digest16,
    digests: Vec<Digest16>,
    registered: usize,
}

#[derive(Clone, Debug)]
struct InFlightStep {
    step_id: u64,
    mode: ForwardMode,
    prefill_count: usize,
    keys: Vec<ReqKey>,
    rows: Vec<u32>,
    advanced: bool,
}

/// Pure-Rust self-contained scheduler + KV bookkeeper for parity testing, benchmarking, and PyO3.
#[derive(Clone, Debug)]
pub struct SchedulerCore {
    config: SchedulerCoreConfig,
    ledgers: Vec<BlockLedger>,
    table: BlockTable,
    prefix: Option<HashPrefixMatcher>,
    state_slots: Option<StateSlotPool>,
    state_checkpoints: Option<StateCheckpointStore>,
    committed: FxHashMap<ReqKey, u32>,
    chains: FxHashMap<ReqKey, RequestChain>,
    queue: DaryQueue,
    roster: SlabRoster,
    composer: StepComposer,
    flights: VecDeque<InFlightStep>,
    deferred_free: FxHashSet<ReqKey>,
    steps: u64,
    prefill_streak: u32,
    events: Vec<StepEvent>,
    preempted_log: Vec<(String, u32)>,
    lookups: u64,
    hit_tokens: u64,
}

impl SchedulerCore {
    /// Construct a new `SchedulerCore`.
    pub fn new(
        config: SchedulerCoreConfig,
        prefix: Option<HashPrefixMatcher>,
        state_slots: Option<StateSlotPool>,
        state_checkpoints: Option<StateCheckpointStore>,
    ) -> Result<Self, CoreError> {
        if config.num_groups == 0 || config.num_blocks_per_group.len() != config.num_groups {
            return Err(CoreError::InvalidArgument(
                "num_blocks_per_group must match num_groups >= 1".to_string(),
            ));
        }
        if config.block_size == 0 || config.max_tokens_per_step == 0 {
            return Err(CoreError::InvalidArgument(
                "block_size and max_tokens_per_step must be >= 1".to_string(),
            ));
        }
        let mut ledgers = Vec::with_capacity(config.num_groups);
        for &count in &config.num_blocks_per_group {
            ledgers.push(BlockLedger::new(count)?);
        }
        let table = BlockTable::new(
            config.num_groups,
            config.max_running,
            config.max_blocks_per_request,
        )?;
        let queue = DaryQueue::new(config.policy, config.max_bypasses)?;
        let composer = StepComposer::new(config.composer.clone(), config.pressure_high)?;
        Ok(Self {
            config,
            ledgers,
            table,
            prefix,
            state_slots,
            state_checkpoints,
            committed: FxHashMap::default(),
            chains: FxHashMap::default(),
            queue,
            roster: SlabRoster::new(),
            composer,
            flights: VecDeque::with_capacity(2),
            deferred_free: FxHashSet::default(),
            steps: 0,
            prefill_streak: 0,
            events: Vec::new(),
            preempted_log: Vec::new(),
            lookups: 0,
            hit_tokens: 0,
        })
    }

    pub fn ledgers(&self) -> &[BlockLedger] {
        &self.ledgers
    }

    pub fn table(&self) -> &BlockTable {
        &self.table
    }

    pub fn roster(&self) -> &SlabRoster {
        &self.roster
    }

    pub fn composer_mut(&mut self) -> &mut StepComposer {
        &mut self.composer
    }

    /// Current prefill chunk budget for `decode_batch` decoding requests under `MixedBudget`.
    pub fn prefill_chunk_budget(
        &self,
        decode_batch: usize,
        decode_rows: u32,
        total_budget: u32,
    ) -> u32 {
        self.composer
            .prefill_chunk_budget(decode_batch, decode_rows, total_budget)
    }

    /// Drain `(request_id, prefill_target)` records of requests preempted since the last call.
    pub fn take_preempted(&mut self) -> Vec<(String, u32)> {
        core::mem::take(&mut self.preempted_log)
    }

    pub fn in_flight(&self) -> bool {
        !self.flights.is_empty()
    }

    pub fn has_unfinished(&self) -> bool {
        self.roster.live_len() > 0 || !self.flights.is_empty()
    }

    /// Count all cached blocks, including a final full block omitted by scheduling.
    pub fn cached_prefix_blocks(&mut self, tokens: &[u32], salt: Option<&str>) -> usize {
        let Some(matcher) = &mut self.prefix else {
            return 0;
        };
        let root = matcher.root(salt);
        matcher
            .digests(root, tokens)
            .into_iter()
            .take_while(|&digest| self.ledgers.iter().all(|l| l.lookup(digest).is_some()))
            .count()
    }

    pub fn num_waiting(&self) -> usize {
        self.queue.len()
    }

    pub fn snapshot(&self) -> SchedulerSnapshot {
        SchedulerSnapshot {
            num_waiting: self.queue.len(),
            num_running: self.roster.running_len(),
            num_preempted: self.roster.preempted_len(),
            free_blocks: self.ledgers.iter().map(BlockLedger::free_count).collect(),
            cached_blocks: self.ledgers.iter().map(BlockLedger::cached_count).collect(),
            evictions: self.ledgers.iter().map(BlockLedger::evictions).sum(),
            lookups: self.lookups,
            hit_tokens: self.hit_tokens,
            prefill_streak: self.prefill_streak,
            steps: self.steps,
        }
    }

    pub fn take_events(&mut self) -> Vec<StepEvent> {
        core::mem::take(&mut self.events)
    }

    /// Admit a request into the waiting queue.
    pub fn add_request(&mut self, req: NewRequest) -> Result<ReqKey, CoreError> {
        if self.queue.len() >= self.config.max_waiting {
            return Err(CoreError::Capacity("waiting queue is full".to_string()));
        }
        if let Some(tbt) = req.tbt_slo_ms {
            if !tbt.is_finite() || tbt <= 0.0 {
                return Err(CoreError::InvalidArgument(
                    "tbt_slo_ms must be finite and > 0".to_string(),
                ));
            }
        }
        let priority = req.priority;
        let prompt_len = req.tokens.len() as u32;
        let deadline_us = req.deadline_us;
        let ttft_target_us = req.ttft_target_us;
        let est_prefill_us = req.est_prefill_us;
        let key = self.roster.insert(req)?;
        self.queue.push_with_slo(
            key,
            priority,
            prompt_len,
            deadline_us,
            ttft_target_us,
            est_prefill_us,
        )?;
        Ok(key)
    }

    /// Abort a request by external id.
    pub fn abort(&mut self, ext_id: &str, reason: FinishReason) -> bool {
        let Some(key) = self.roster.key_of(ext_id) else {
            return false;
        };
        if self.flights.iter().any(|f| f.keys.contains(&key)) {
            if let Some(slot) = self.roster.get_mut(key) {
                if slot.abort_reason.is_none() {
                    slot.abort_reason = Some(reason);
                }
            }
            return true;
        }
        self.finish_request(key, reason, Vec::new());
        true
    }

    /// Plan the next step, preempting or shedding when needed, matching Python `Scheduler.schedule`.
    pub fn schedule_step(
        &mut self,
        now_us: i64,
        lookahead: &FxHashMap<ReqKey, u32>,
    ) -> Result<Option<StepPlan>, CoreError> {
        if !self.flights.is_empty() {
            return Err(CoreError::Engine(
                "schedule_step called while a step is in flight".to_string(),
            ));
        }
        self.expire(now_us);
        loop {
            if let Some(plan) = self.try_compose_step(now_us, lookahead)? {
                return Ok(Some(plan));
            }
            if self.roster.running_len() > 1 {
                if let Some(victim) = select_victim(&self.roster, self.config.preemption_policy) {
                    self.free_kv(victim);
                    self.roster.preempt(victim, now_us)?;
                    if let Some(slot) = self.roster.get(victim) {
                        self.preempted_log
                            .push((slot.ext_id.clone(), slot.prefill_target));
                    }
                    continue;
                }
            } else if self.roster.running_len() == 1 {
                if let Some(victim) = select_victim(&self.roster, PreemptionPolicy::Newest) {
                    self.finish_request(victim, FinishReason::Length, Vec::new());
                    continue;
                }
            } else if let Some(head) = self.roster.peek_preempted() {
                self.finish_request(head, FinishReason::Length, Vec::new());
                continue;
            } else if let Some(head) = self.queue.peek() {
                self.finish_request(head, FinishReason::Error, Vec::new());
                continue;
            }
            return Ok(None);
        }
    }

    /// Plan the next decode step ahead while the current decode step is in flight.
    ///
    /// Matches Python `Scheduler.run_ahead`: only fires when exactly one plain decode
    /// step is in flight, nothing is waiting or preempted, every running request is in
    /// that step, and none are in `blocked_ids`.
    pub fn run_ahead_step(
        &mut self,
        now_us: i64,
        blocked_ids: &FxHashSet<String>,
    ) -> Result<Option<StepPlan>, CoreError> {
        if self.flights.len() != 1 {
            return Ok(None);
        }
        let flight = &self.flights[0];
        if flight.mode != ForwardMode::Decode
            || flight.advanced
            || flight.rows.iter().any(|&r| r != 1)
        {
            return Ok(None);
        }
        if !self.queue.is_empty() || self.roster.preempted_len() > 0 || self.state_slots.is_some() {
            return Ok(None);
        }
        if self.roster.running_len() != flight.keys.len() {
            return Ok(None);
        }
        let keys = flight.keys.clone();
        for &key in &keys {
            let Some(slot) = self.roster.get(key) else {
                return Ok(None);
            };
            if slot.status != RequestStatus::Running || blocked_ids.contains(&slot.ext_id) {
                return Ok(None);
            }
            // Validate every row before advancing any request in the batch.
            let Some(&committed) = self.committed.get(&key) else {
                return Err(CoreError::Engine("in-flight request has no KV".into()));
            };
            for group in 0..self.ledgers.len() {
                let blocks = self.table.num_blocks(key, group)?;
                if committed / self.config.block_size >= blocks as u32 {
                    return Err(CoreError::Engine("no room to commit decode token".into()));
                }
            }
            if committed != slot.computed {
                return Ok(None);
            }
        }
        for &key in &keys {
            self.commit_kv(key, 1)?;
            if let Some(slot) = self.roster.get_mut(key) {
                slot.computed += 1;
            }
        }
        self.flights[0].advanced = true;

        let max_tok_per_req = (self.config.max_blocks_per_request as u32) * self.config.block_size;
        let max_model_len = self.config.max_model_len;
        let mut entries = Vec::with_capacity(keys.len());
        for &key in &keys {
            let (ext_id, row, computed, ends_now) = {
                let s = self.roster.get(key).expect("in-flight key exists");
                let ends = s.tokens_left(max_model_len) <= 1
                    || s.abort_reason.is_some()
                    || s.deadline_us.is_some_and(|dl| now_us > dl)
                    || s.computed >= max_tok_per_req;
                (s.ext_id.clone(), s.row as u32, s.computed, ends)
            };
            if ends_now {
                continue;
            }
            if self.allocate_kv(key, 1, None)? {
                entries.push(PlannedEntry {
                    key,
                    ext_id,
                    row,
                    rows: 1,
                    start_pos: computed,
                    need_logits: true,
                    is_prefill: false,
                });
            }
        }
        if entries.is_empty() {
            self.retreat()?;
            return Ok(None);
        }
        self.prefill_streak = 0;
        Ok(Some(self.issue_step(ForwardMode::Decode, 0, entries)))
    }

    /// Undo what `run_ahead_step` did to the oldest in-flight step (after `drop_ahead`).
    pub fn retreat(&mut self) -> Result<(), CoreError> {
        if self.flights.len() > 1 {
            return Err(CoreError::Engine(
                "drop the newer step before retreating".into(),
            ));
        }
        let Some(front) = self.flights.front_mut() else {
            return Ok(());
        };
        if !front.advanced {
            return Ok(());
        }
        let keys = front.keys.clone();
        front.advanced = false;
        for key in keys {
            if let Some(slot) = self.roster.get_mut(key) {
                slot.computed = slot.computed.saturating_sub(1);
            }
            if let Some(c) = self.committed.get_mut(&key) {
                *c = c.saturating_sub(1);
            }
        }
        Ok(())
    }

    /// Drop the second in-flight step planned ahead when the first step fails.
    pub fn drop_ahead(&mut self, step_id: u64) -> Result<(), CoreError> {
        if self.flights.len() != 2 || self.flights.back().is_none_or(|f| f.step_id != step_id) {
            return Err(CoreError::Engine(format!(
                "step {step_id} is not a step planned ahead"
            )));
        }
        self.flights.pop_back();
        Ok(())
    }

    /// Retire a failed step without committing or publishing any of its rows.
    pub fn fail_step(&mut self, step_id: u64) -> Result<(), CoreError> {
        if self.flights.len() != 1 || self.flights[0].step_id != step_id {
            return Err(CoreError::Engine(format!("cannot fail step {step_id}")));
        }
        self.retreat()?;
        let flight = self.flights.pop_front().expect("validated flight");
        for key in flight.keys {
            if self.deferred_free.remove(&key) {
                self.free_kv(key);
            } else {
                self.finish_request(key, FinishReason::Error, Vec::new());
            }
        }
        Ok(())
    }

    /// Apply runner outputs for the in-flight step.
    pub fn update_step(
        &mut self,
        step_id: u64,
        emitted_per_req: &[Vec<u32>],
        now_us: i64,
    ) -> Result<(), CoreError> {
        let flight = self
            .flights
            .pop_front()
            .ok_or_else(|| CoreError::Engine("update_step called without in-flight step".into()))?;
        if flight.step_id != step_id || emitted_per_req.len() != flight.keys.len() {
            self.flights.push_front(flight);
            return Err(CoreError::Engine(format!(
                "update_step mismatch: expected step {} ({} reqs), got step {} ({} reqs)",
                self.flights[0].step_id,
                self.flights[0].keys.len(),
                step_id,
                emitted_per_req.len()
            )));
        }

        let max_tok_per_req = (self.config.max_blocks_per_request as u32) * self.config.block_size;

        for (index, &key) in flight.keys.iter().enumerate() {
            if self.deferred_free.contains(&key) {
                let still_ref = self.flights.iter().any(|f| f.keys.contains(&key));
                if !still_ref {
                    self.deferred_free.remove(&key);
                    self.free_kv(key);
                }
                continue;
            }
            let rows = flight.rows[index];
            let produced = &emitted_per_req[index];
            let is_prefill = flight.mode == ForwardMode::Prefill
                || (flight.mode == ForwardMode::Mixed && index < flight.prefill_count);

            let mut emitted: Vec<u32> = Vec::new();
            let mut finish_reason: Option<FinishReason> = None;

            if is_prefill {
                self.commit_kv(key, rows)?;
                let finished_prefill = {
                    let slot = self.roster.get_mut(key).ok_or_else(|| {
                        CoreError::Engine("in-flight prefill request missing".to_string())
                    })?;
                    slot.computed += rows;
                    !slot.is_prefilling()
                };
                self.cache_full_blocks(key)?;
                if !finished_prefill && !produced.is_empty() {
                    return Err(CoreError::Engine(
                        "partial prefill chunk emitted tokens".to_string(),
                    ));
                }
                if finished_prefill {
                    if produced.len() != 1 {
                        return Err(CoreError::Engine(format!(
                            "last prefill chunk must emit 1 token, got {}",
                            produced.len()
                        )));
                    }
                    let (acc, reason) = self.accept_tokens(key, produced)?;
                    emitted = acc;
                    finish_reason = reason;
                    if let Some(slot) = self.roster.get_mut(key) {
                        slot.resuming = false;
                    }
                    self.roster.mark_decode(key)?;
                }
            } else {
                if produced.is_empty() || produced.len() > rows as usize {
                    return Err(CoreError::Engine(format!(
                        "decode step with {rows} rows emitted {} tokens",
                        produced.len()
                    )));
                }
                let (acc, reason) = self.accept_tokens(key, produced)?;
                emitted = acc;
                finish_reason = reason;
                if !flight.advanced {
                    self.commit_kv(key, emitted.len() as u32)?;
                    if let Some(slot) = self.roster.get_mut(key) {
                        slot.computed += emitted.len() as u32;
                    }
                }
                self.cache_full_blocks(key)?;
            }

            if finish_reason.is_none() {
                if let Some(slot) = self.roster.get(key) {
                    if slot.computed >= max_tok_per_req {
                        finish_reason = Some(FinishReason::Length);
                    } else if let Some(abort) = slot.abort_reason {
                        finish_reason = Some(abort);
                    } else if slot.deadline_us.is_some_and(|dl| now_us > dl) {
                        finish_reason = Some(FinishReason::Timeout);
                    }
                }
            }

            if let Some(reason) = finish_reason {
                let still_ref = self.flights.iter().any(|f| f.keys.contains(&key));
                if still_ref {
                    self.finish_request_deferred(key, reason, emitted);
                } else {
                    self.finish_request(key, reason, emitted);
                }
            } else if !emitted.is_empty() {
                if let Some(slot) = self.roster.get(key) {
                    self.events.push(StepEvent {
                        ext_id: slot.ext_id.clone(),
                        token_ids: emitted,
                        finish_reason: None,
                        cached_tokens: slot.cached_tokens,
                    });
                }
            }
        }
        Ok(())
    }

    // -- internal composition & KV helpers ----------------------------------------------------

    fn utilization(&self) -> f64 {
        let mut max_util = 0.0_f64;
        for ledger in &self.ledgers {
            let total = ledger.usable_blocks();
            if total > 0 {
                let used = total.saturating_sub(ledger.free_count());
                let util = f64::from(used) / f64::from(total);
                if util > max_util {
                    max_util = util;
                }
            }
        }
        max_util
    }

    fn free_blocks_min(&self) -> u32 {
        self.ledgers
            .iter()
            .map(BlockLedger::free_count)
            .min()
            .unwrap_or(0)
    }

    fn expire(&mut self, now_us: i64) {
        let q_to = self.config.queue_timeout_us;
        let p_to = self.config.preemption_timeout_us;
        let live_keys: Vec<ReqKey> = self.roster.iter_live().collect();
        for key in live_keys {
            let Some(slot) = self.roster.get(key) else {
                continue;
            };
            let expired = match slot.status {
                RequestStatus::Waiting => {
                    q_to.is_some_and(|t| now_us - slot.arrival_us > t)
                        || slot.deadline_us.is_some_and(|dl| now_us > dl)
                }
                RequestStatus::Running => slot.deadline_us.is_some_and(|dl| now_us > dl),
                RequestStatus::Preempted => {
                    slot.deadline_us.is_some_and(|dl| now_us > dl)
                        || p_to.is_some_and(|t| {
                            slot.preempted_since_us.is_some_and(|since| {
                                slot.preempted_total_us + (now_us - since).max(0) > t
                            })
                        })
                }
                RequestStatus::Finished => false,
            };
            if expired {
                self.finish_request(key, FinishReason::Timeout, Vec::new());
            }
        }
    }

    fn try_compose_step(
        &mut self,
        now_us: i64,
        lookahead: &FxHashMap<ReqKey, u32>,
    ) -> Result<Option<StepPlan>, CoreError> {
        let budget = self.config.max_tokens_per_step;
        match self.composer.config().clone() {
            ComposerConfig::StrictSplit {
                max_consecutive_prefills,
            } => {
                let ready = self.roster.running_decode_len() > 0;
                if ready && self.prefill_streak >= max_consecutive_prefills {
                    if let Some(plan) = self.try_decode_step(lookahead)? {
                        return Ok(Some(plan));
                    }
                    return self.try_prefill_step(budget, now_us);
                }
                if let Some(plan) = self.try_prefill_step(budget, now_us)? {
                    return Ok(Some(plan));
                }
                self.try_decode_step(lookahead)
            }
            ComposerConfig::MixedBudget { .. } => {
                let (decode_entries, decode_mode) = self.plan_decode_entries(lookahead)?;
                if !decode_entries.is_empty() {
                    let decode_rows: u32 = decode_entries.iter().map(|e| e.rows).sum();
                    let tightest_tbt = decode_entries
                        .iter()
                        .filter_map(|e| self.roster.get(e.key).and_then(|s| s.tbt_slo_ms))
                        .reduce(f64::min);
                    let chunk_budget = self.composer.prefill_chunk_budget_for_slo(
                        decode_entries.len(),
                        decode_rows,
                        budget,
                        tightest_tbt,
                    );
                    let prefill_entries = if chunk_budget > 0 {
                        self.plan_prefill_entries(chunk_budget, now_us)?
                    } else {
                        Vec::new()
                    };
                    if !prefill_entries.is_empty() {
                        let prefill_count = prefill_entries.len();
                        let mut combined = prefill_entries;
                        combined.extend(decode_entries);
                        self.prefill_streak = 0;
                        return Ok(Some(self.issue_step(
                            ForwardMode::Mixed,
                            prefill_count,
                            combined,
                        )));
                    }
                    self.prefill_streak = 0;
                    return Ok(Some(self.issue_step(decode_mode, 0, decode_entries)));
                }
                self.try_prefill_step(budget, now_us)
            }
        }
    }

    fn try_prefill_step(
        &mut self,
        budget: u32,
        now_us: i64,
    ) -> Result<Option<StepPlan>, CoreError> {
        let entries = self.plan_prefill_entries(budget, now_us)?;
        if entries.is_empty() {
            return Ok(None);
        }
        let prefill_count = entries.len();
        self.prefill_streak += 1;
        Ok(Some(self.issue_step(
            ForwardMode::Prefill,
            prefill_count,
            entries,
        )))
    }

    fn try_decode_step(
        &mut self,
        lookahead: &FxHashMap<ReqKey, u32>,
    ) -> Result<Option<StepPlan>, CoreError> {
        let (entries, mode) = self.plan_decode_entries(lookahead)?;
        if entries.is_empty() {
            return Ok(None);
        }
        self.prefill_streak = 0;
        Ok(Some(self.issue_step(mode, 0, entries)))
    }

    fn plan_prefill_entries(
        &mut self,
        budget: u32,
        now_us: i64,
    ) -> Result<Vec<PlannedEntry>, CoreError> {
        let mut remaining = budget;
        let mut chunks: Vec<(ReqKey, u32)> = Vec::new();
        let block_size = self.config.block_size;

        if self.roster.running_prefill_len() > 0 {
            let active_prefill: Vec<ReqKey> = self
                .roster
                .running_order()
                .iter()
                .copied()
                .filter(|k| self.roster.running_prefill_bits().contains(k.idx as usize))
                .collect();
            for key in active_prefill {
                if remaining == 0 {
                    break;
                }
                let (target, computed) = {
                    let s = self.roster.get(key).expect("running key exists");
                    (s.prefill_target, s.computed)
                };
                let chunk = next_chunk(target, computed, remaining, block_size);
                let granted = self.grant_chunk(key, chunk, None)?;
                if granted > 0 {
                    chunks.push((key, granted));
                    remaining -= granted;
                }
            }
        } else {
            // 1. Resume preempted requests FIFO first.
            while self.roster.preempted_len() > 0
                && remaining > 0
                && self.roster.running_len() < self.config.max_running
            {
                let Some(key) = self.roster.peek_preempted() else {
                    break;
                };
                let (tokens, salt, use_prefix, target) = {
                    let s = self.roster.get(key).expect("preempted key exists");
                    (
                        s.tokens.clone(),
                        s.cache_salt.clone(),
                        s.prefix_cache,
                        s.prefill_target,
                    )
                };
                let matched = if use_prefix {
                    self.match_prefix(&tokens, salt.as_deref())?
                } else {
                    None
                };
                let start = matched.as_ref().map_or(0, |m| m.num_tokens as u32);
                let chunk = next_chunk(target, start, remaining, block_size);
                let granted = self.grant_chunk(key, chunk, matched.as_ref())?;
                if granted == 0 {
                    break;
                }
                self.roster.pop_preempted(now_us);
                let row = self.table.row_of(key).expect("row allocated");
                if let Some(s) = self.roster.get_mut(key) {
                    s.computed = start;
                }
                self.roster.mark_running(key, row)?;
                chunks.push((key, granted));
                remaining -= granted;
            }

            // 2. Admit waiting requests in queue order.
            while self.roster.preempted_len() == 0
                && remaining > 0
                && self.roster.running_len() < self.config.max_running
            {
                if self.roster.running_len() > 0
                    && self.utilization() >= self.composer.pressure_high
                {
                    break;
                }
                let Some(head) = self.queue.peek() else {
                    break;
                };
                let (tokens, salt, use_prefix, prompt_len) = {
                    let s = self.roster.get(head).expect("queued key exists");
                    (
                        s.tokens.clone(),
                        s.cache_salt.clone(),
                        s.prefix_cache,
                        s.prompt_len,
                    )
                };
                let matched = if use_prefix {
                    self.match_prefix(&tokens, salt.as_deref())?
                } else {
                    None
                };
                let start = matched.as_ref().map_or(0, |m| m.num_tokens as u32);
                let chunk = next_chunk(prompt_len, start, remaining, block_size);
                let granted = self.grant_chunk(head, chunk, matched.as_ref())?;
                if granted == 0 {
                    break;
                }
                self.queue.pop();
                let row = self.table.row_of(head).expect("row allocated");
                if let Some(s) = self.roster.get_mut(head) {
                    s.computed = start;
                    s.cached_tokens = start;
                }
                self.roster.mark_running(head, row)?;
                chunks.push((head, granted));
                remaining -= granted;
            }
        }

        let entries = chunks
            .into_iter()
            .map(|(key, size)| {
                let s = self.roster.get(key).expect("chunk key exists");
                PlannedEntry {
                    key,
                    ext_id: s.ext_id.clone(),
                    row: s.row as u32,
                    rows: size,
                    start_pos: s.computed,
                    need_logits: s.computed + size >= s.prefill_target,
                    is_prefill: true,
                }
            })
            .collect();
        Ok(entries)
    }

    fn plan_decode_entries(
        &mut self,
        lookahead: &FxHashMap<ReqKey, u32>,
    ) -> Result<(Vec<PlannedEntry>, ForwardMode), CoreError> {
        let decode_keys = self.roster.decode_order().to_vec();
        let mut entries = Vec::with_capacity(decode_keys.len());
        let max_tok_per_req = (self.config.max_blocks_per_request as u32) * self.config.block_size;

        for key in decode_keys {
            let (pending_present, computed, left) = {
                let s = self.roster.get(key).expect("decode key exists");
                (
                    s.pending_token.is_some(),
                    s.computed,
                    s.tokens_left(self.config.max_model_len),
                )
            };
            if !pending_present || left == 0 {
                continue;
            }
            let room = max_tok_per_req.saturating_sub(computed);
            if room == 0 {
                continue;
            }
            let raw_k = lookahead.get(&key).copied().unwrap_or(0);
            let k = raw_k.min(room - 1).min(left - 1);
            let rows = if self.allocate_kv(key, 1 + k, None)? {
                1 + k
            } else if k > 0 && self.allocate_kv(key, 1, None)? {
                1
            } else {
                0
            };
            if rows > 0 {
                let s = self.roster.get(key).expect("decode key exists");
                entries.push(PlannedEntry {
                    key,
                    ext_id: s.ext_id.clone(),
                    row: s.row as u32,
                    rows,
                    start_pos: s.computed,
                    need_logits: true,
                    is_prefill: false,
                });
            }
        }
        let mode = if entries.iter().any(|e| e.rows > 1) {
            ForwardMode::Verify
        } else {
            ForwardMode::Decode
        };
        Ok((entries, mode))
    }

    fn issue_step(
        &mut self,
        mode: ForwardMode,
        prefill_count: usize,
        entries: Vec<PlannedEntry>,
    ) -> StepPlan {
        self.steps += 1;
        let step_id = self.steps;
        let keys: Vec<ReqKey> = entries.iter().map(|e| e.key).collect();
        let rows: Vec<u32> = entries.iter().map(|e| e.rows).collect();
        self.flights.push_back(InFlightStep {
            step_id,
            mode,
            prefill_count,
            keys,
            rows,
            advanced: false,
        });
        let table_updates = self.table.take_dirty();
        StepPlan {
            step_id,
            mode,
            prefill_count,
            entries,
            table_updates,
        }
    }

    fn match_prefix(
        &mut self,
        tokens: &[u32],
        salt: Option<&str>,
    ) -> Result<Option<PrefixMatch>, CoreError> {
        let Some(matcher) = &mut self.prefix else {
            return Ok(None);
        };
        let m = matcher.match_pools(&self.ledgers, tokens, salt, b"", None)?;
        Ok(Some(m))
    }

    fn grant_chunk(
        &mut self,
        key: ReqKey,
        size: u32,
        prefix: Option<&PrefixMatch>,
    ) -> Result<u32, CoreError> {
        if self.allocate_kv(key, size, prefix)? {
            return Ok(size);
        }
        let held = if self.committed.contains_key(&key) {
            let blocks = self.table.num_blocks(key, 0)? as u32;
            let computed = self.roster.get(key).map_or(0, |s| s.computed);
            (blocks * self.config.block_size).saturating_sub(computed)
        } else {
            0
        };
        let shrunk = size.min(held + self.free_blocks_min() * self.config.block_size);
        if shrunk >= 1 && shrunk < size && self.allocate_kv(key, shrunk, prefix)? {
            return Ok(shrunk);
        }
        Ok(0)
    }

    fn allocate_kv(
        &mut self,
        key: ReqKey,
        num_tokens: u32,
        prefix: Option<&PrefixMatch>,
    ) -> Result<bool, CoreError> {
        let known = self.committed.contains_key(&key);
        if prefix.is_some() && known {
            return Err(CoreError::Engine(
                "request already holds blocks; prefix match invalid".to_string(),
            ));
        }
        let shared = prefix.map_or(0, |p| p.num_blocks);
        let base_tokens = if known {
            self.committed[&key]
        } else {
            (shared as u32) * self.config.block_size
        };
        let wanted = (base_tokens + num_tokens).div_ceil(self.config.block_size) as usize;
        if wanted > self.config.max_blocks_per_request {
            return Ok(false);
        }
        if !known && self.table.free_rows() == 0 {
            return Ok(false);
        }
        if !known {
            if let Some(pool) = &self.state_slots {
                if !pool.has(key) && pool.free_count() == 0 {
                    return Ok(false);
                }
            }
        }
        let mut need = Vec::with_capacity(self.ledgers.len());
        for (g, ledger) in self.ledgers.iter().enumerate() {
            let held = if known {
                self.table.num_blocks(key, g)?
            } else {
                shared
            };
            let extra = wanted.saturating_sub(held);
            let reused_free = prefix.map_or(0, |p| {
                p.blocks[g]
                    .iter()
                    .filter(|&&bid| ledger.is_free(bid).unwrap_or(false))
                    .count()
            });
            if (ledger.free_count() as usize) < extra + reused_free {
                return Ok(false);
            }
            need.push(extra);
        }

        if !known {
            self.table.acquire(key)?;
            if let Some(pool) = &mut self.state_slots {
                if pool.allocate(key).is_none() {
                    self.table.release(key)?;
                    return Ok(false);
                }
            }
            self.committed.insert(key, 0);
            if let (Some(p), Some(_)) = (prefix, &self.prefix) {
                self.lookups += 1;
                self.hit_tokens += p.num_tokens as u64;
                self.chains.insert(
                    key,
                    RequestChain {
                        parent: p.root,
                        digests: p.digests.clone(),
                        registered: shared,
                    },
                );
            }
        }

        if let Some(p) = prefix {
            if shared > 0 {
                for (g, ledger) in self.ledgers.iter_mut().enumerate() {
                    for &bid in &p.blocks[g] {
                        ledger.touch(bid)?;
                    }
                    self.table.append(key, g, &p.blocks[g])?;
                }
                self.committed.insert(key, p.num_tokens as u32);
            }
        }

        let mut newly_allocated: Vec<BlockId> = Vec::new();
        for (g, &extra) in need.iter().enumerate() {
            if extra > 0 {
                newly_allocated.clear();
                self.ledgers[g].allocate_batch(extra, &mut newly_allocated)?;
                self.table.append(key, g, &newly_allocated)?;
            }
        }
        Ok(true)
    }

    fn commit_kv(&mut self, key: ReqKey, num_tokens: u32) -> Result<(), CoreError> {
        let committed = self.committed[&key] + num_tokens;
        let room = (self.table.num_blocks(key, 0)? as u32) * self.config.block_size;
        if committed > room {
            return Err(CoreError::Engine(format!(
                "request {key:?} commits {committed} tokens but holds room for {room}"
            )));
        }
        self.committed.insert(key, committed);
        Ok(())
    }

    fn cache_full_blocks(&mut self, key: ReqKey) -> Result<(), CoreError> {
        let Some(matcher) = &self.prefix else {
            return Ok(());
        };
        let Some(chain) = self.chains.get_mut(&key) else {
            return Ok(());
        };
        let block_size = self.config.block_size as usize;
        let lookahead = matcher.lookahead();
        let committed = self.committed[&key] as usize;
        let full = committed.saturating_sub(lookahead) / block_size;
        let start = chain.registered;
        if full <= start {
            return Ok(());
        }
        let known = chain.digests.len();
        if known < full {
            let parent = if known > 0 {
                chain.digests[known - 1]
            } else {
                chain.parent
            };
            let tokens = &self
                .roster
                .get(key)
                .ok_or_else(|| {
                    CoreError::Engine("request missing during cache_full_blocks".into())
                })?
                .tokens;
            let end_tok = full * block_size + lookahead;
            if end_tok <= tokens.len() {
                let extra = matcher.digests(parent, &tokens[known * block_size..end_tok]);
                chain.digests.extend(extra);
            }
        }
        let available = chain.digests.len().min(full);
        let mut group_blocks = Vec::with_capacity(self.ledgers.len());
        for g in 0..self.ledgers.len() {
            group_blocks.push(self.table.blocks(key, g)?);
        }
        for idx in start..available {
            let digest = chain.digests[idx];
            if self.ledgers.iter().any(|l| l.lookup(digest).is_some()) {
                continue;
            }
            for (g, ledger) in self.ledgers.iter_mut().enumerate() {
                ledger.register(group_blocks[g][idx], digest)?;
            }
        }
        chain.registered = available;
        Ok(())
    }

    fn free_kv(&mut self, key: ReqKey) {
        if self.committed.remove(&key).is_none() {
            return;
        }
        for (g, ledger) in self.ledgers.iter_mut().enumerate() {
            if let Ok(blocks) = self.table.blocks(key, g) {
                let _ = ledger.free_chain(&blocks);
            }
        }
        let _ = self.table.release(key);
        if let Some(pool) = &mut self.state_slots {
            pool.release(key);
        }
        self.chains.remove(&key);
    }

    fn accept_tokens(
        &mut self,
        key: ReqKey,
        produced: &[u32],
    ) -> Result<(Vec<u32>, Option<FinishReason>), CoreError> {
        let eos = &self.config.eos_token_ids;
        let max_model_len = self.config.max_model_len;
        let slot: &mut RequestSlot = self
            .roster
            .get_mut(key)
            .ok_or_else(|| CoreError::Engine("request missing in accept_tokens".to_string()))?;
        let mut emitted = Vec::with_capacity(produced.len());
        let mut reason = None;
        for &tok in produced {
            slot.tokens.push(tok);
            slot.output_len += 1;
            slot.pending_token = Some(tok);
            emitted.push(tok);
            if slot.output_len > slot.min_tokens
                && (slot.stop_token_ids.contains(&tok) || (!slot.ignore_eos && eos.contains(&tok)))
            {
                reason = Some(FinishReason::Stop);
                break;
            }
            if slot.tokens_left(max_model_len) == 0 {
                reason = Some(FinishReason::Length);
                break;
            }
        }
        Ok((emitted, reason))
    }

    fn finish_request(&mut self, key: ReqKey, reason: FinishReason, emitted: Vec<u32>) {
        if let Some(slot) = self.roster.get(key) {
            if slot.status == RequestStatus::Waiting {
                self.queue.remove(key);
            }
        }
        self.free_kv(key);
        if let Some(slot) = self.roster.finish(key, reason) {
            self.events.push(StepEvent {
                ext_id: slot.ext_id,
                token_ids: emitted,
                finish_reason: Some(reason),
                cached_tokens: slot.cached_tokens,
            });
        }
    }

    fn finish_request_deferred(&mut self, key: ReqKey, reason: FinishReason, emitted: Vec<u32>) {
        if let Some(slot) = self.roster.get(key) {
            if slot.status == RequestStatus::Waiting {
                self.queue.remove(key);
            }
        }
        self.deferred_free.insert(key);
        if let Some(slot) = self.roster.finish(key, reason) {
            self.events.push(StepEvent {
                ext_id: slot.ext_id,
                token_ids: emitted,
                finish_reason: Some(reason),
                cached_tokens: slot.cached_tokens,
            });
        }
    }

    /// Expose checkpoint store reference if configured.
    pub fn state_checkpoints(&self) -> Option<&StateCheckpointStore> {
        self.state_checkpoints.as_ref()
    }

    /// Expose prefix hit metrics.
    pub const fn prefix_stats(&self) -> (u64, u64) {
        (self.lookups, self.hit_tokens)
    }
}
