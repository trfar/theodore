//! Advisory locks between Project processes.
//!
//! Project processes can share checkout directories and state files. Holding a
//! kernel lock across a full read-modify-write keeps concurrent updates from
//! replacing each other. The kernel releases the lock when the process exits.

use std::fs::{self, File, OpenOptions, TryLockError};
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, Instant};

/// How hard [`Lock::acquire_retrying`] retries before reporting a legitimately
/// held lock. A close-then-reacquire can transiently report as held if a
/// concurrent fork/posix_spawn duplicated the lock fd: flock lives on the open
/// file description, so a child that inherited the fd keeps the lock until it
/// hits exec. project-pack spawns git, which fits. A real concurrent holder
/// outlives the deadline (a clone can take tens of seconds), so a ~250ms retry
/// absorbs the inheritance window without ever appearing to wait on a genuine
/// lock.
const LOCK_RETRY_DEADLINE: Duration = Duration::from_millis(250);
const LOCK_RETRY_SLEEP: Duration = Duration::from_millis(5);

/// Held for as long as the operation runs. Dropping it releases the lock.
#[derive(Debug)]
pub struct Lock {
    _file: File,
}

#[derive(Debug, thiserror::Error)]
pub enum LockError {
    #[error("{path} is locked by another Project process")]
    Held { path: PathBuf },
    #[error("cannot lock {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
}

impl Lock {
    /// Takes the lock without waiting, so a caller that cannot proceed can name
    /// who is in the way instead of hanging on a lock nobody is watching.
    /// Callers that treat `Held` as ordinary control flow want this one.
    pub fn acquire(path: &Path) -> Result<Self, LockError> {
        Self::open_and_lock(path, File::try_lock)
    }

    pub fn acquire_shared(path: &Path) -> Result<Self, LockError> {
        Self::open_and_lock(path, File::try_lock_shared)
    }

    /// For the paths where a `Held` is a failure rather than a skip and that run
    /// alongside spawning git: a bounded retry (see [`LOCK_RETRY_DEADLINE`])
    /// absorbs the transient fd-inheritance hold without waiting on a genuine
    /// lock.
    pub fn acquire_retrying(path: &Path) -> Result<Self, LockError> {
        let deadline = Instant::now() + LOCK_RETRY_DEADLINE;
        loop {
            match Self::acquire(path) {
                Err(LockError::Held { .. }) if Instant::now() < deadline => {
                    thread::sleep(LOCK_RETRY_SLEEP);
                }
                result => return result,
            }
        }
    }

    /// [`Self::acquire_retrying`] for async callers.
    pub async fn acquire_retrying_async(path: PathBuf) -> Result<Self, LockError> {
        Self::acquire_within(&path, LOCK_RETRY_DEADLINE, LOCK_RETRY_SLEEP).await
    }

    /// Takes the lock, retrying a held one every `poll` on the timer until
    /// `wait` runs out.
    pub async fn acquire_within(
        path: &Path,
        wait: Duration,
        poll: Duration,
    ) -> Result<Self, LockError> {
        let io_error = |source| LockError::Io {
            path: path.to_path_buf(),
            source,
        };
        if let Some(parent) = path.parent() {
            tokio::fs::create_dir_all(parent).await.map_err(io_error)?;
        }
        let file = tokio::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)
            .await
            .map_err(io_error)?
            .into_std()
            .await;
        let deadline = tokio::time::Instant::now() + wait;
        loop {
            match lock_held(path, &file, File::try_lock) {
                Err(LockError::Held { .. }) if tokio::time::Instant::now() < deadline => {
                    tokio::time::sleep(poll).await;
                }
                result => return result.map(|()| Self { _file: file }),
            }
        }
    }

    fn open_and_lock(
        path: &Path,
        lock: fn(&File) -> Result<(), TryLockError>,
    ) -> Result<Self, LockError> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|source| LockError::Io {
                path: path.to_path_buf(),
                source,
            })?;
        }
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)
            .map_err(|source| LockError::Io {
                path: path.to_path_buf(),
                source,
            })?;
        lock_held(path, &file, lock).map(|()| Self { _file: file })
    }
}

fn lock_held(
    path: &Path,
    file: &File,
    lock: fn(&File) -> Result<(), TryLockError>,
) -> Result<(), LockError> {
    lock(file).map_err(|e| match e {
        TryLockError::WouldBlock => LockError::Held {
            path: path.to_path_buf(),
        },
        TryLockError::Error(source) => LockError::Io {
            path: path.to_path_buf(),
            source,
        },
    })
}
