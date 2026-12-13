//! Monotonic fencing-epoch floor persistence for `PdMutexEngine`.
//!
//! Reserves contiguous epoch blocks (e.g., 10,000 epochs per `fsync`) so hot-path
//! lease allocation performs zero disk I/O while guaranteeing that a restarted
//! coordinator NEVER issues a `fence_epoch` <= any epoch handed out before a crash.

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

use crate::error::ClusterError;

/// File-backed write-ahead floor storing the upper bound of reserved fence epochs.
#[derive(Clone, Debug)]
pub struct FileWalEpochStore {
    path: PathBuf,
    block_size: u64,
    persisted_end: u64,
}

impl FileWalEpochStore {
    /// Open or create a WAL epoch floor at `path`, advancing past any previously reserved block.
    ///
    /// Returns `(store, next_safe_epoch)` where `next_safe_epoch` is strictly greater than
    /// any epoch that could have been granted prior to a crash.
    pub fn open(path: impl AsRef<Path>, block_size: u64) -> Result<(Self, u64), ClusterError> {
        if block_size == 0 {
            return Err(ClusterError::InvalidArgument(
                "wal block_size must be >= 1".to_string(),
            ));
        }
        let path_buf = path.as_ref().to_path_buf();
        if let Some(parent) = path_buf.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| {
                    ClusterError::InvalidArgument(format!("failed to create WAL dir: {e}"))
                })?;
            }
        }
        let previous_end = if path_buf.exists() {
            let text = fs::read_to_string(&path_buf).map_err(|e| {
                ClusterError::InvalidArgument(format!("failed to read WAL epoch file: {e}"))
            })?;
            text.trim().parse::<u64>().map_err(|e| {
                ClusterError::InvalidArgument(format!("corrupt WAL epoch file: {e}"))
            })?
        } else {
            0
        };
        let next_safe = previous_end.saturating_add(1);
        let new_end = next_safe.saturating_add(block_size - 1);
        Self::write_floor_durable(&path_buf, new_end)?;
        Ok((
            Self {
                path: path_buf,
                block_size,
                persisted_end: new_end,
            },
            next_safe,
        ))
    }

    #[inline]
    pub const fn persisted_end(&self) -> u64 {
        self.persisted_end
    }

    /// Ensure `epoch` is covered by the durably persisted block; syncs disk only on block rollover.
    pub fn ensure_covered(&mut self, epoch: u64) -> Result<(), ClusterError> {
        if epoch <= self.persisted_end {
            return Ok(());
        }
        let new_end = epoch.saturating_add(self.block_size - 1);
        Self::write_floor_durable(&self.path, new_end)?;
        self.persisted_end = new_end;
        Ok(())
    }

    fn write_floor_durable(path: &Path, floor_end: u64) -> Result<(), ClusterError> {
        let mut tmp = path.as_os_str().to_os_string();
        tmp.push(".tmp");
        let tmp_path = PathBuf::from(tmp);
        {
            let mut file = OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(&tmp_path)
                .map_err(|e| {
                    ClusterError::InvalidArgument(format!("failed to open WAL temp file: {e}"))
                })?;
            writeln!(file, "{floor_end}").map_err(|e| {
                ClusterError::InvalidArgument(format!("failed to write WAL epoch: {e}"))
            })?;
            file.sync_all().map_err(|e| {
                ClusterError::InvalidArgument(format!("failed to fsync WAL epoch: {e}"))
            })?;
        }
        fs::rename(&tmp_path, path).map_err(|e| {
            ClusterError::InvalidArgument(format!("failed to commit WAL epoch file: {e}"))
        })?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wal_epoch_floor_is_strictly_monotonic_across_restarts() {
        let dir = std::env::temp_dir().join("ayaka_wal_epoch_test");
        let _ = fs::remove_dir_all(&dir);
        let wal = dir.join("fence_floor.wal");

        let (mut store1, start1) = FileWalEpochStore::open(&wal, 100).unwrap();
        assert_eq!(start1, 1);
        assert_eq!(store1.persisted_end(), 100);
        store1.ensure_covered(50).unwrap();
        assert_eq!(store1.persisted_end(), 100);
        store1.ensure_covered(101).unwrap();
        assert_eq!(store1.persisted_end(), 200);
        drop(store1);

        // Simulated coordinator crash & restart: must start strictly above 200.
        let (store2, start2) = FileWalEpochStore::open(&wal, 100).unwrap();
        assert_eq!(start2, 201);
        assert_eq!(store2.persisted_end(), 300);

        let _ = fs::remove_dir_all(&dir);
    }
}
