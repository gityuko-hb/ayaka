#![forbid(unsafe_code)]

//! Pure-Rust KV cache bookkeeping, 16-byte BLAKE2b prefix hashing, flat block table,
//! recurrent state pools, generational slab roster, 4-ary priority queue, and step composer.
//!
//! Zero `unsafe` code and zero `Rc<RefCell>` across the entire crate.

pub mod arena;
pub mod error;
pub mod hashing;
pub mod ledger;
pub mod planner;
pub mod prefix;
pub mod queue;
pub mod roofline;
pub mod roster;
pub mod state;
pub mod table;
pub mod types;

pub use arena::{ArenaStats, BandKind, MoveOp, UnifiedArena};
pub use error::CoreError;
pub use hashing::{
    chain_digests, chain_digests_into, image_span_block_aux, root_digest, root_digest_v1,
    ChainRoot, CACHE_FORMAT_VERSION, DIGEST_SIZE,
};
pub use ledger::BlockLedger;
pub use planner::{
    next_chunk, select_victim, ComposerConfig, ForwardMode, PlannedEntry, PreemptionPolicy,
    SchedulerCore, SchedulerCoreConfig, SchedulerSnapshot, StepComposer, StepEvent, StepPlan,
};
pub use prefix::{HashPrefixMatcher, PrefixMatch};
pub use queue::{DaryQueue, QueueKey, QueuePolicy};
pub use roofline::{
    crossover_batch_size, ExecutionPath, HardwareProfile, OnlineRooflineSwitcher, RooflineDecision,
    SpilledSegment,
};
pub use roster::{FinishReason, NewRequest, RequestSlot, RequestStatus, SlabRoster, SlotBitSet};
pub use state::{StateCheckpointStore, StateSlotPool, PADDING_STATE_SLOT};
pub use table::{BlockTable, DirtyRange};
pub use types::{BlockId, Digest16, ReqKey};
