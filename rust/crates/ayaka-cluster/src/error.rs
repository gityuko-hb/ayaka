//! Error types for `ayaka-cluster`.

use thiserror::Error;

/// Errors raised by cluster coordination engines (`PdMutexEngine`, PD FSM, L3, Peer).
#[derive(Debug, Error, Clone, Eq, PartialEq)]
pub enum ClusterError {
    /// Invalid configuration or argument.
    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    /// Fence epoch mismatch or stale owner attempted a state transition.
    #[error("fenced operation rejected: {0}")]
    Fenced(String),

    /// Invalid state machine transition.
    #[error("invalid state transition: {0}")]
    InvalidTransition(String),
}
