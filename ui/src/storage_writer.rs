//! Coalescing write-behind cache with incremental JSONL persistence.
//!
//! Apps post session snapshots keyed by session id; the writer task drains
//! the newest snapshot of every session per wake and performs O(delta)
//! appends. Deletes travel through the same per-session slot as saves, so
//! whichever the app asked for last is what reaches disk.
//!
//! Every entry carries the claim it is written under, and the writer holds
//! none of its own. A session stays locked exactly while a tab has it open or
//! a write for it is still queued, so a tab that lets go frees it the moment
//! its last snapshot lands. There is no release message that could overtake
//! that snapshot.
//!
//! Other state files have no session to coalesce under, so they ride the
//! wake itself as one-off jobs and land in the order they were queued.

use std::collections::{HashMap, HashSet};
use std::io;
use std::mem;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use storage::id::ProjectId;
use storage::sessions::{SessionClaim, SessionError};
use storage::{StateDir, StorageError, blocking};
use tokio::sync::mpsc::{UnboundedSender, unbounded_channel};
use tokio::task::JoinHandle;
use tokio::time::timeout;
use tracing::warn;

use crate::AppSession;

const SAVE_FAILED_PREFIX: &str = "Session save failed";
const SAVE_RECOVERED: &str = "Session save recovered";

type Pending = Arc<Mutex<HashMap<ProjectId, Entry>>>;

type DeleteCallback = Box<dyn FnOnce(Result<(), SessionError>) + Send>;

type Job = Box<dyn FnOnce(&StateDir) + Send>;

enum Wake {
    Flush,
    Run(Job),
}

/// One slot per session, holding whatever the app asked for last. Deletes
/// used to ride a side channel, where a flush queued before a delete could
/// drain a save enqueued after it, so the delete unlinked a session the app
/// had just saved.
enum Entry {
    Save(Arc<AppSession>, SessionClaim),
    /// The claim when the caller holds one. Acquiring it again here would
    /// conflict with that holder, since a lock is per open file.
    Delete(Option<SessionClaim>, DeleteCallback),
}

pub struct StorageWriter {
    pending: Pending,
    wake: UnboundedSender<Wake>,
    /// Not aborted on drop: a writer let go without [`Self::shutdown`] still
    /// drains what was queued, as long as the runtime lives.
    task: JoinHandle<Vec<ProjectId>>,
}

impl StorageWriter {
    /// Spawns the writer task, so it needs a runtime.
    pub fn new(dir: StateDir, warn_tx: UnboundedSender<String>) -> Self {
        let pending: Pending = Arc::default();
        let writer_pending = Arc::clone(&pending);
        let (wake, mut wake_rx) = unbounded_channel::<Wake>();

        let task = tokio::spawn(async move {
            let mut writer = Writer {
                dir,
                warn_tx,
                failing: HashSet::new(),
            };
            while let Some(wake) = wake_rx.recv().await {
                match wake {
                    Wake::Flush => writer = writer.flushed(&writer_pending).await,
                    Wake::Run(job) => {
                        let dir = writer.dir.clone();
                        blocking(move || job(&dir)).await;
                    }
                }
            }
            writer
                .flushed(&writer_pending)
                .await
                .failing
                .into_iter()
                .collect()
        });

        Self {
            pending,
            wake,
            task,
        }
    }

    pub fn send(&self, session: Arc<AppSession>, claim: SessionClaim) {
        self.enqueue(session.id, Entry::Save(session, claim));
    }

    /// Delete a session's files on the writer task; `done` fires there, so
    /// callers never block on disk. Deleting a session that was never written
    /// reports success, and a save enqueued afterwards supersedes the delete.
    /// A caller with the session open passes its claim. Any other session is
    /// claimed here and refused if another process has it.
    pub fn delete(
        &self,
        id: ProjectId,
        claim: Option<SessionClaim>,
        done: impl FnOnce(Result<(), SessionError>) + Send + 'static,
    ) {
        self.enqueue(id, Entry::Delete(claim, Box::new(done)));
    }

    /// Runs `job` on the writer task after every job queued before it, and
    /// before [`Self::shutdown`] returns.
    pub fn persist(&self, job: impl FnOnce(&StateDir) + Send + 'static) {
        let _ = self.wake.send(Wake::Run(Box::new(job)));
    }

    fn enqueue(&self, id: ProjectId, entry: Entry) {
        lock(&self.pending).insert(id, entry);
        if self.wake.send(Wake::Flush).is_err()
            && let Some(Entry::Delete(_, done)) = lock(&self.pending).remove(&id)
        {
            done(Err(writer_gone()));
        }
    }

    /// Returns the sessions whose last write never reached disk. The caller
    /// reports them, since the screen is still up here.
    #[must_use]
    pub async fn shutdown(self, limit: Duration) -> Vec<ProjectId> {
        drop(self.wake);
        match timeout(limit, self.task).await {
            Ok(Ok(failing)) => failing,
            // The rest of the shutdown still has to run, so a writer that
            // died only loses its own report.
            Ok(Err(error)) => {
                warn!(%error, "storage writer stopped before it drained");
                Vec::new()
            }
            Err(_) => {
                warn!("storage writer did not drain within {limit:?}");
                Vec::new()
            }
        }
    }
}

fn lock(pending: &Pending) -> std::sync::MutexGuard<'_, HashMap<ProjectId, Entry>> {
    pending.lock().unwrap_or_else(|e| e.into_inner())
}

fn writer_gone() -> SessionError {
    StorageError::Io(io::Error::other("storage writer unavailable")).into()
}

/// Everything the writer task owns. One flush has it at a time, so nothing
/// here needs a lock.
struct Writer {
    dir: StateDir,
    warn_tx: UnboundedSender<String>,
    /// Sessions whose last write failed, so a sick disk warns once instead of
    /// once per frame.
    /// Whatever is still in here when the task ends never reached disk.
    failing: HashSet<ProjectId>,
}

impl Writer {
    /// The session files are written by sync code, so a whole flush is one
    /// hop to the blocking pool.
    async fn flushed(mut self, pending: &Pending) -> Self {
        if lock(pending).is_empty() {
            return self;
        }
        let pending = Arc::clone(pending);
        blocking(move || {
            self.flush(&pending);
            self
        })
        .await
    }

    fn flush(&mut self, pending: &Pending) {
        // Bound first: a `for` head temporary lives for the whole loop, so
        // iterating the guard directly would deadlock the re-insert below.
        let batch = mem::take(&mut *lock(pending));
        for (id, entry) in batch {
            match entry {
                Entry::Save(session, claim) => {
                    let result = claim.persist(&*session);
                    if result.is_err() {
                        // `checkpoint` never resends an unchanged revision, so
                        // a dropped snapshot would miss disk for good.
                        // `or_insert` lets a newer op win; the shutdown flush
                        // is the last retry. The claim stays queued with it, so
                        // the session stays locked while a write is owed.
                        lock(pending)
                            .entry(id)
                            .or_insert(Entry::Save(session, claim));
                    }
                    self.report(id, result);
                }
                Entry::Delete(claim, done) => {
                    self.failing.remove(&id);
                    done(self.remove(id, claim));
                }
            }
        }
    }

    fn remove(&self, id: ProjectId, claim: Option<SessionClaim>) -> Result<(), SessionError> {
        let claim = match claim {
            Some(claim) => claim,
            None => SessionClaim::acquire(id, &self.dir)?,
        };
        match AppSession::delete(&claim, &self.dir) {
            Err(e) if e.is_not_found() => Ok(()),
            result => result,
        }
    }

    fn report(&mut self, id: ProjectId, result: Result<(), SessionError>) {
        match result {
            Ok(()) => {
                if self.failing.remove(&id) {
                    let _ = self.warn_tx.send(SAVE_RECOVERED.to_string());
                }
            }
            Err(e) => {
                warn!(error = %e, %id, "session write failed");
                if self.failing.insert(id) {
                    let _ = self.warn_tx.send(format!("{SAVE_FAILED_PREFIX}: {e}"));
                }
            }
        }
    }
}
