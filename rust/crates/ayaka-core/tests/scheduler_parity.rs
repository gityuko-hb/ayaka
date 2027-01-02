#![forbid(unsafe_code)]

//! Differential parity tests comparing Rust `SchedulerCore` against Python `Scheduler`
//! on randomized event streams (arrivals, prefix hits, chunked prefill, decode, preemption,
//! mixed budget, priority & SLO-slack queues, and aborts).

use ayaka_core::{
    ChainRoot, ComposerConfig, FinishReason, ForwardMode, HashPrefixMatcher, NewRequest,
    PreemptionPolicy, QueuePolicy, SchedulerCore, SchedulerCoreConfig,
};
use rustc_hash::FxHashMap;

struct Lcg(u64);

impl Lcg {
    fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct TraceStep {
    step_id: u64,
    mode: &'static str,
    prefill_count: usize,
    entries: Vec<(String, u32, u32, u32, bool)>,
}

fn mode_name(mode: ForwardMode) -> &'static str {
    match mode {
        ForwardMode::Prefill => "PREFILL",
        ForwardMode::Decode => "DECODE",
        ForwardMode::Verify => "VERIFY",
        ForwardMode::Mixed => "MIXED",
    }
}

fn run_rust_random_trace(
    seed: u64,
    policy: QueuePolicy,
    composer: ComposerConfig,
    num_blocks: u32,
) -> (Vec<TraceStep>, Vec<(String, usize, FinishReason)>) {
    let block_size = 4u32;
    let root = ChainRoot::new("parity-model", "bf16", "raw", block_size).unwrap();
    let matcher = HashPrefixMatcher::new(root).unwrap();
    let cfg = SchedulerCoreConfig {
        num_groups: 2,
        num_blocks_per_group: vec![num_blocks, num_blocks],
        block_size,
        max_running: 4,
        max_blocks_per_request: 16,
        max_waiting: 64,
        max_tokens_per_step: 12,
        max_model_len: Some(64),
        policy,
        max_bypasses: if policy == QueuePolicy::SloSlack {
            Some(3)
        } else {
            None
        },
        composer,
        preemption_policy: PreemptionPolicy::Newest,
        pressure_high: 0.90,
        queue_timeout_us: None,
        preemption_timeout_us: None,
        eos_token_ids: vec![2],
    };
    let mut sched = SchedulerCore::new(cfg, Some(matcher), None, None).unwrap();
    let mut rng = Lcg(seed);
    let shared_prefix: Vec<u32> = vec![10, 11, 12, 13, 14, 15, 16, 17];

    let total_reqs = 16usize;
    let mut next_arrive = 0usize;
    let mut now_us = 0i64;
    let lookahead = FxHashMap::default();
    let mut trace = Vec::new();
    let mut finished: Vec<(String, usize, FinishReason)> = Vec::new();
    let mut emitted_counts: FxHashMap<String, usize> = FxHashMap::default();

    // Seed initial 4 requests before first step.
    for _ in 0..4 {
        let i = next_arrive;
        next_arrive += 1;
        let mut tokens = Vec::new();
        if i.is_multiple_of(2) {
            tokens.extend_from_slice(&shared_prefix);
        }
        let extra = (rng.next_u32() % 8) + 3;
        for _ in 0..extra {
            tokens.push(100 + (rng.next_u32() % 50));
        }
        let max_tokens = (rng.next_u32() % 4) + 2;
        let priority = (rng.next_u32() % 3) as i32;
        let deadline_us = if policy == QueuePolicy::SloSlack && i % 2 == 1 {
            Some(now_us + 50_000_000 + i64::from(rng.next_u32() % 5_000_000))
        } else {
            None
        };
        sched
            .add_request(NewRequest {
                ext_id: format!("r{i}"),
                tokens,
                max_tokens,
                priority,
                arrival_us: now_us,
                deadline_us,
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
        now_us += 1_000;
    }

    let mut step_num = 0usize;
    while sched.has_unfinished() || next_arrive < total_reqs {
        if next_arrive < total_reqs && step_num.is_multiple_of(2) {
            let i = next_arrive;
            next_arrive += 1;
            let mut tokens = Vec::new();
            if i.is_multiple_of(2) {
                tokens.extend_from_slice(&shared_prefix);
            }
            let extra = (rng.next_u32() % 8) + 3;
            for _ in 0..extra {
                tokens.push(100 + (rng.next_u32() % 50));
            }
            let max_tokens = (rng.next_u32() % 4) + 2;
            let priority = (rng.next_u32() % 3) as i32;
            let deadline_us = if policy == QueuePolicy::SloSlack && i % 2 == 1 {
                Some(now_us + 50_000_000 + i64::from(rng.next_u32() % 5_000_000))
            } else {
                None
            };
            sched
                .add_request(NewRequest {
                    ext_id: format!("r{i}"),
                    tokens,
                    max_tokens,
                    priority,
                    arrival_us: now_us,
                    deadline_us,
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
            now_us += 1_000;
        }
        if step_num == 3 {
            let _ = sched.abort("r5", FinishReason::Cancelled);
        }
        let Some(plan) = sched.schedule_step(now_us, &lookahead).unwrap() else {
            break;
        };
        step_num += 1;
        trace.push(TraceStep {
            step_id: plan.step_id,
            mode: mode_name(plan.mode),
            prefill_count: plan.prefill_count,
            entries: plan
                .entries
                .iter()
                .map(|e| (e.ext_id.clone(), e.row, e.rows, e.start_pos, e.need_logits))
                .collect(),
        });
        let mut outputs = Vec::with_capacity(plan.entries.len());
        for entry in &plan.entries {
            if entry.need_logits {
                let tok = 50 + (rng.next_u32() % 40);
                outputs.push(vec![tok]);
            } else {
                outputs.push(Vec::new());
            }
        }
        now_us += 1_000;
        sched.update_step(plan.step_id, &outputs, now_us).unwrap();
        for ev in sched.take_events() {
            *emitted_counts.entry(ev.ext_id.clone()).or_insert(0) += ev.token_ids.len();
            if let Some(reason) = ev.finish_reason {
                finished.push((
                    ev.ext_id.clone(),
                    emitted_counts.get(&ev.ext_id).copied().unwrap_or(0),
                    reason,
                ));
            }
        }
    }

    for ledger in sched.ledgers() {
        ledger.check_integrity().unwrap();
        assert_eq!(ledger.free_count(), ledger.usable_blocks());
    }
    (trace, finished)
}

#[test]
fn strict_split_and_mixed_budget_complete_all_requests_without_leaks() {
    let (trace_split, fin_split) = run_rust_random_trace(
        0x1234_5678,
        QueuePolicy::Priority,
        ComposerConfig::StrictSplit {
            max_consecutive_prefills: 2,
        },
        24,
    );
    assert!(!trace_split.is_empty());
    assert_eq!(fin_split.len(), 16);
    assert!(fin_split
        .iter()
        .any(|(id, _, r)| id == "r5" && *r == FinishReason::Cancelled));

    let (trace_mixed, fin_mixed) = run_rust_random_trace(
        0x1234_5678,
        QueuePolicy::SloSlack,
        ComposerConfig::MixedBudget {
            tpot_slo_ms: 50.0,
            ewma_alpha: 0.2,
            base_decode_ms: 5.0,
            decode_per_req_ms: 0.25,
            prefill_ms_per_token: 0.05,
        },
        24,
    );
    assert!(trace_mixed.iter().any(|s| s.mode == "MIXED"));
    assert_eq!(fin_mixed.len(), 16);
}

#[test]
fn tight_kv_triggers_preemption_and_recovers_cleanly() {
    let (trace, finished) = run_rust_random_trace(
        0xDEAD_BEEF,
        QueuePolicy::Fcfs,
        ComposerConfig::StrictSplit {
            max_consecutive_prefills: 2,
        },
        10,
    );
    assert!(!trace.is_empty());
    assert_eq!(finished.len(), 16);
}

#[test]
fn differential_parity_against_python_scheduler_strict_split() {
    // Run the exact same deterministic event sequence in Python `Scheduler` + `KVCacheManager`
    // and assert 100% step-by-step parity with Rust `SchedulerCore`.
    let (rust_trace, rust_finished) = run_rust_random_trace(
        0xCAFE_BABE,
        QueuePolicy::Priority,
        ComposerConfig::StrictSplit {
            max_consecutive_prefills: 2,
        },
        24,
    );

    let repo_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .and_then(|p| p.parent())
        .expect("repo root");

    let py_script = r#"
import json
from ayaka.configs.scheduler import SchedulerConfig
from ayaka.core.params import SamplingParams
from ayaka.core.request import TokenizedRequest
from ayaka.core.types import FinishReason, KVLayoutKind
from ayaka.kvcache.manager import KVCacheManager
from ayaka.kvcache.prefix.hash_cache import HashPrefixCache
from ayaka.kvcache.prefix.hashing import ChainRoot
from ayaka.kvcache.storage.spec import KVGroup, KVSpec
from ayaka.scheduler.scheduler import Scheduler
from ayaka.scheduler.step import StepOutput
from ayaka.utils.dtypes import DType

class Lcg:
    def __init__(self, seed):
        self.s = seed & ((1 << 64) - 1)
    def next_u32(self):
        self.s = (self.s * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
        return (self.s >> 32) & 0xFFFFFFFF

block_size = 4
spec = KVSpec(num_layers=1, num_kv_heads=1, head_dim=16, block_size=block_size, dtype=DType.BF16, layout=KVLayoutKind.NHD)
groups = (KVGroup((0,), spec), KVGroup((1,), spec))
prefix = HashPrefixCache(ChainRoot(model_id="parity-model", dtype="bf16", codec="raw", block_size=block_size))
kv = KVCacheManager(groups, (24, 24), max_requests=4, max_blocks_per_request=16, prefix=prefix)

now_us = 0
cfg = SchedulerConfig(
    max_running=4,
    max_waiting=64,
    max_tokens_per_step=12,
    policy="priority",
    max_consecutive_prefills=2,
    preemption_policy="newest",
    pressure_high=0.90,
    pressure_critical=0.95,
    prefix_wait_timeout=1e-9,
)
sched = Scheduler(cfg, kv, max_model_len=64, eos_token_ids=(2,), clock=lambda: now_us / 1_000_000.0)
rng = Lcg(0xCAFE_BABE)
shared_prefix = [10, 11, 12, 13, 14, 15, 16, 17]

def add_one(i):
    global now_us
    tokens = []
    if i % 2 == 0:
        tokens.extend(shared_prefix)
    extra = (rng.next_u32() % 8) + 3
    for _ in range(extra):
        tokens.append(100 + (rng.next_u32() % 50))
    max_tokens = (rng.next_u32() % 4) + 2
    priority = rng.next_u32() % 3
    req = TokenizedRequest(
        request_id=f"r{i}",
        prompt_token_ids=tuple(tokens),
        sampling=SamplingParams(max_tokens=max_tokens),
        priority=priority,
        prefix_cache=True,
    )
    sched.add_request(req)
    now_us += 1000

total_reqs = 16
next_arrive = 0
for _ in range(4):
    add_one(next_arrive)
    next_arrive += 1

trace = []
finished = []
emitted_counts = {}
step_num = 0
while sched.has_unfinished or next_arrive < total_reqs:
    if next_arrive < total_reqs and step_num % 2 == 0:
        add_one(next_arrive)
        next_arrive += 1
    if step_num == 3:
        sched.abort("r5", FinishReason.CANCELLED)
    step = sched.schedule()
    if step is None:
        break
    step_num += 1
    entries = [
        [rid, row, rows, pos, logits]
        for rid, row, rows, pos, logits in zip(
            step.request_ids, step.batch_rows, step.rows_per_request, step.start_positions, step.need_logits, strict=True
        )
    ]
    prefill_count = len(step.request_ids) if step.mode.name == "PREFILL" else 0
    trace.append([step.step_id, step.mode.name, prefill_count, entries])
    outputs = []
    for logits in step.need_logits:
        if logits:
            outputs.append((50 + (rng.next_u32() % 40),))
        else:
            outputs.append(())
    now_us += 1000
    sched.update(StepOutput(step_id=step.step_id, request_ids=step.request_ids, tokens=tuple(outputs)))
    for ev in sched.take_events():
        emitted_counts[ev.request_id] = emitted_counts.get(ev.request_id, 0) + len(ev.token_ids)
        if ev.finish_reason is not None:
            finished.append([ev.request_id, emitted_counts[ev.request_id], ev.finish_reason.name])

print(json.dumps({"trace": trace, "finished": finished}))
"#;

    let output = std::process::Command::new("uv")
        .args(["run", "python", "-c", py_script])
        .current_dir(repo_root)
        .output();

    let Ok(out) = output else {
        // If uv is unavailable in an isolated cargo-only environment, basic structural checks already ran.
        return;
    };
    assert!(
        out.status.success(),
        "python parity harness failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let py_json = String::from_utf8(out.stdout).expect("valid utf8");

    // Serialize Rust trace into the exact same canonical JSON string and compare 100%.
    let mut rust_json = String::from("{\"trace\": [");
    for (ti, s) in rust_trace.iter().enumerate() {
        if ti > 0 {
            rust_json.push_str(", ");
        }
        rust_json.push_str(&format!(
            "[{}, \"{}\", {}, [",
            s.step_id, s.mode, s.prefill_count
        ));
        for (ei, (id, row, rows, pos, logits)) in s.entries.iter().enumerate() {
            if ei > 0 {
                rust_json.push_str(", ");
            }
            rust_json.push_str(&format!("[\"{id}\", {row}, {rows}, {pos}, {logits}]"));
        }
        rust_json.push_str("]]");
    }
    rust_json.push_str("], \"finished\": [");
    for (fi, (id, cnt, reason)) in rust_finished.iter().enumerate() {
        if fi > 0 {
            rust_json.push_str(", ");
        }
        let rname = match reason {
            FinishReason::Stop => "STOP",
            FinishReason::Length => "LENGTH",
            FinishReason::Cancelled => "CANCELLED",
            FinishReason::Timeout => "TIMEOUT",
            FinishReason::Error => "ERROR",
        };
        rust_json.push_str(&format!("[\"{id}\", {cnt}, \"{rname}\"]"));
    }
    rust_json.push_str("]}");

    assert_eq!(rust_json.trim(), py_json.trim());
}

#[test]
fn next_chunk_stays_within_a_sub_block_budget() {
    assert_eq!(ayaka_core::next_chunk(20, 1, 2, 4), 2);
    assert_eq!(ayaka_core::next_chunk(20, 3, 2, 4), 1);
    assert_eq!(ayaka_core::next_chunk(5, 3, 2, 4), 2);
    for computed in 0..32 {
        for budget in 1..16 {
            let chunk = ayaka_core::next_chunk(32, computed, budget, 16);
            assert!((1..=budget.min(32 - computed)).contains(&chunk));
        }
    }
}

#[test]
fn mixed_budget_respects_per_request_tbt_slo_and_observe() {
    let cfg = SchedulerCoreConfig {
        num_groups: 1,
        num_blocks_per_group: vec![32],
        block_size: 4,
        max_running: 4,
        max_blocks_per_request: 16,
        max_waiting: 16,
        max_tokens_per_step: 64,
        max_model_len: Some(64),
        policy: QueuePolicy::Fcfs,
        max_bypasses: None,
        composer: ComposerConfig::MixedBudget {
            tpot_slo_ms: 50.0,
            ewma_alpha: 0.5,
            base_decode_ms: 5.0,
            decode_per_req_ms: 0.25,
            prefill_ms_per_token: 0.5,
        },
        preemption_policy: PreemptionPolicy::Newest,
        pressure_high: 0.90,
        queue_timeout_us: None,
        preemption_timeout_us: None,
        eos_token_ids: vec![999],
    };
    let mut sched = SchedulerCore::new(cfg, None, None, None).unwrap();
    let lookahead = FxHashMap::default();

    // Tight per-request tbt_slo_ms (4ms < 5.25ms decode estimate) blocks mixed prefill chunks.
    sched
        .add_request(NewRequest {
            ext_id: "tight".to_string(),
            tokens: vec![1, 2, 3, 4],
            max_tokens: 4,
            priority: 0,
            arrival_us: 0,
            deadline_us: None,
            tbt_slo_ms: Some(4.0),
            ttft_target_us: None,
            est_prefill_us: None,
            prefix_cache: false,
            cache_salt: None,
            ignore_eos: false,
            min_tokens: 0,
            stop_token_ids: vec![],
        })
        .unwrap();
    let s1 = sched.schedule_step(0, &lookahead).unwrap().unwrap();
    sched.update_step(s1.step_id, &[vec![42]], 1_000).unwrap();

    sched
        .add_request(NewRequest {
            ext_id: "waiter".to_string(),
            tokens: vec![10, 11, 12, 13, 14, 15, 16, 17],
            max_tokens: 2,
            priority: 0,
            arrival_us: 1_000,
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
    let s2 = sched.schedule_step(1_000, &lookahead).unwrap().unwrap();
    assert_eq!(s2.mode, ForwardMode::Decode);
    assert_eq!(s2.entries.len(), 1);
    assert_eq!(s2.entries[0].ext_id, "tight");

    // Slow observe() reduces prefill_chunk_budget cleanly; non-finite is ignored.
    let before = sched.prefill_chunk_budget(1, 1, 64);
    sched.composer_mut().observe(1, 0, f64::NAN);
    assert_eq!(sched.prefill_chunk_budget(1, 1, 64), before);
    for _ in 0..8 {
        sched.composer_mut().observe(1, 0, 48.0);
    }
    assert!(sched.prefill_chunk_budget(1, 1, 64) < before);
}

#[test]
fn slo_slack_orders_by_ttft_target_and_est_prefill_and_reports_preemption() {
    let cfg = SchedulerCoreConfig {
        num_groups: 1,
        num_blocks_per_group: vec![5],
        block_size: 4,
        max_running: 2,
        max_blocks_per_request: 16,
        max_waiting: 16,
        max_tokens_per_step: 4,
        max_model_len: Some(64),
        policy: QueuePolicy::SloSlack,
        max_bypasses: Some(8),
        composer: ComposerConfig::StrictSplit {
            max_consecutive_prefills: 2,
        },
        preemption_policy: PreemptionPolicy::Newest,
        pressure_high: 0.90,
        queue_timeout_us: None,
        preemption_timeout_us: None,
        eos_token_ids: vec![999],
    };
    let mut sched = SchedulerCore::new(cfg, None, None, None).unwrap();
    let lookahead = FxHashMap::default();

    // Order should be: long_tight (300k - 160k = 140k) before short_loose (250k - 40k = 210k).
    sched
        .add_request(NewRequest {
            ext_id: "short_loose".to_string(),
            tokens: vec![1, 2, 3, 4],
            max_tokens: 12,
            priority: 0,
            arrival_us: 0,
            deadline_us: None,
            tbt_slo_ms: None,
            ttft_target_us: Some(250_000),
            est_prefill_us: Some(40_000),
            prefix_cache: false,
            cache_salt: None,
            ignore_eos: false,
            min_tokens: 0,
            stop_token_ids: vec![],
        })
        .unwrap();
    sched
        .add_request(NewRequest {
            ext_id: "long_tight".to_string(),
            tokens: vec![5, 6, 7, 8],
            max_tokens: 12,
            priority: 0,
            arrival_us: 100,
            deadline_us: None,
            tbt_slo_ms: None,
            ttft_target_us: Some(300_000),
            est_prefill_us: Some(160_000),
            prefix_cache: false,
            cache_salt: None,
            ignore_eos: false,
            min_tokens: 0,
            stop_token_ids: vec![],
        })
        .unwrap();

    let s1 = sched.schedule_step(0, &lookahead).unwrap().unwrap();
    assert_eq!(s1.entries[0].ext_id, "long_tight");
    sched.update_step(s1.step_id, &[vec![10]], 1_000).unwrap();

    let mut saw_preempted = false;
    let mut now = 2_000i64;
    for _ in 0..25 {
        let Some(plan) = sched.schedule_step(now, &lookahead).unwrap() else {
            break;
        };
        let preempted = sched.take_preempted();
        if !preempted.is_empty() {
            saw_preempted = true;
            assert!(preempted[0].1 >= 4);
            break;
        }
        let outputs: Vec<Vec<u32>> = plan
            .entries
            .iter()
            .map(|e| if e.need_logits { vec![42] } else { vec![] })
            .collect();
        now += 1_000;
        sched.update_step(plan.step_id, &outputs, now).unwrap();
    }
    assert!(saw_preempted);
}
