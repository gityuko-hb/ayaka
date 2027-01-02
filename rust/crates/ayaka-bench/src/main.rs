#![forbid(unsafe_code)]

//! Benchmark and checksum runner for `ayaka-core` vs Python.
//!
//! Run with: `cargo run --release -p ayaka-bench`

use std::time::Instant;

use ayaka_core::{
    chain_digests, root_digest, BlockLedger, ChainRoot, ComposerConfig, ForwardMode,
    HashPrefixMatcher, NewRequest, PreemptionPolicy, QueuePolicy, SchedulerCore,
    SchedulerCoreConfig,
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

fn fnv1a_update(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

fn bench_hashing() {
    let root = ChainRoot::new("bench-qwen3", "bf16", "raw", 16).expect("valid root");
    let d_root = root_digest(&root, Some("tenant-0"));
    let tokens: Vec<u32> = (0..100_000u32).collect();

    let t0 = Instant::now();
    let digests = chain_digests(d_root, &tokens, 16, 0, b"", None);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let last_hex = digests.last().map_or_else(String::new, |d| d.to_hex());
    println!(
        "[hash 100K tok] blocks={} elapsed={elapsed_ms:.3}ms last={last_hex}",
        digests.len()
    );
}

fn bench_ledger() {
    let num_blocks = 32_768u32;
    let mut ledger = BlockLedger::new(num_blocks).expect("valid ledger");
    let t0 = Instant::now();
    let mut batch = Vec::with_capacity(64);
    let mut checksum = 0xcbf29ce484222325u64;
    for round in 0..500u32 {
        batch.clear();
        ledger.allocate_batch(32, &mut batch).expect("alloc batch");
        for (i, &bid) in batch.iter().enumerate() {
            let mut d = [0u8; 16];
            d[0..4].copy_from_slice(&round.to_le_bytes());
            d[4..8].copy_from_slice(&(i as u32).to_le_bytes());
            let _ = ledger.register(bid, ayaka_core::Digest16(d));
        }
        checksum = fnv1a_update(checksum, &ledger.cached_count().to_le_bytes());
        checksum = fnv1a_update(checksum, &ledger.free_count().to_le_bytes());
        ledger.free_chain(&batch).expect("free chain");
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "[ledger 32K] rounds=500 elapsed={elapsed_ms:.3}ms cached={} free={} checksum={checksum:016x}",
        ledger.cached_count(),
        ledger.free_count()
    );
}

fn bench_scheduler_loop(num_requests: usize) {
    let block_size = 4u32;
    let root = ChainRoot::new("bench-sched", "bf16", "raw", block_size).expect("valid root");
    let matcher = HashPrefixMatcher::new(root).expect("valid matcher");
    let cfg = SchedulerCoreConfig {
        num_groups: 2,
        num_blocks_per_group: vec![128, 128],
        block_size,
        max_running: 16,
        max_blocks_per_request: 32,
        max_waiting: num_requests + 16,
        max_tokens_per_step: 64,
        max_model_len: Some(128),
        policy: QueuePolicy::Priority,
        max_bypasses: None,
        composer: ComposerConfig::StrictSplit {
            max_consecutive_prefills: 2,
        },
        preemption_policy: PreemptionPolicy::Newest,
        pressure_high: 0.90,
        queue_timeout_us: None,
        preemption_timeout_us: None,
        eos_token_ids: vec![2],
    };
    let mut sched = SchedulerCore::new(cfg, Some(matcher), None, None).expect("valid scheduler");
    let mut rng = Lcg(0x5EED_CAFE_1234_5678);
    let shared_prefix: Vec<u32> = (100..112).collect();

    let t0 = Instant::now();
    for i in 0..num_requests {
        let mut tokens = Vec::new();
        if i.is_multiple_of(3) {
            tokens.extend_from_slice(&shared_prefix);
        }
        let extra = (rng.next_u32() % 20) + 4;
        for _ in 0..extra {
            tokens.push(1000 + (rng.next_u32() % 500));
        }
        let max_tokens = (rng.next_u32() % 6) + 2;
        let priority = (rng.next_u32() % 3) as i32;
        sched
            .add_request(NewRequest {
                ext_id: format!("req-{i}"),
                tokens,
                max_tokens,
                priority,
                arrival_us: (i as i64) * 1000,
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
            .expect("add request");
    }

    let lookahead = FxHashMap::default();
    let mut checksum = 0xcbf29ce484222325u64;
    let mut now_us = (num_requests as i64) * 1000;
    let mut steps = 0u64;

    while let Some(plan) = sched.schedule_step(now_us, &lookahead).expect("schedule") {
        steps += 1;
        checksum = fnv1a_update(checksum, &plan.step_id.to_le_bytes());
        checksum = fnv1a_update(checksum, &[plan.mode as u8]);
        let mut outputs = Vec::with_capacity(plan.entries.len());
        for entry in &plan.entries {
            checksum = fnv1a_update(checksum, entry.ext_id.as_bytes());
            checksum = fnv1a_update(checksum, &entry.rows.to_le_bytes());
            checksum = fnv1a_update(checksum, &entry.start_pos.to_le_bytes());
            if entry.need_logits {
                let tok = 50 + (rng.next_u32() % 100);
                outputs.push(vec![tok]);
            } else {
                outputs.push(Vec::new());
            }
        }
        now_us += 500;
        sched
            .update_step(plan.step_id, &outputs, now_us)
            .expect("update");
        let _ = sched.take_events();
        if plan.mode == ForwardMode::Decode && steps > 100_000 {
            break;
        }
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let steps_per_sec = (steps as f64) / (elapsed_ms / 1000.0).max(1e-9);
    let snap = sched.snapshot();
    println!(
        "[scheduler {num_requests} reqs] steps={steps} elapsed={elapsed_ms:.3}ms rate={steps_per_sec:.0} steps/s free={:?} checksum={checksum:016x}",
        snap.free_blocks
    );
}

fn main() {
    bench_hashing();
    bench_ledger();
    bench_scheduler_loop(200);
}
