//! Error types for `ayaka-core`.

use thiserror::Error;

/// Errors raised by KV ledger, block table, hashing, and scheduler core operations.
#[derive(Debug, Error, Clone, Eq, PartialEq)]
pub enum CoreError {
    /// A pool, table, or queue ran out of capacity.
    #[error("capacity exhausted: {0}")]
    Capacity(String),

    /// A caller supplied an invalid block id, slot id, or parameter.
    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    /// An internal bookkeeping invariant or precondition was violated.
    #[error("engine invariant violation: {0}")]
    Engine(String),
}
