//! Runs syntect on one dedicated thread to bound its regex cache memory.
//!
//! The cache is not syntect's own, it is regex-automata's `Pool<Cache>`. When a
//! thread wants to highlight while another already holds the cache, it gets a
//! fresh set of its own, one per compiled `Regex` in the syntax, and that memory
//! is never given back, not even when the thread exits. It is charged per
//! language too: against a warmed `SyntaxSet` every extra concurrent thread
//! retains about 2.7 MB for `rust` and 1.7 MB for `markdown`, so a session
//! touching several syntaxes pays the bill several times. Nothing caps the
//! total: the 8 stacks the pool keeps per regex only spread contention, each
//! one is an uncapped `Vec`, so every thread that ever contended stays charged.
//! That is how the old render pool, which let workers idle out and respawn
//! every 5s, ended a session at +113 MB after 48 threads had come and gone one
//! at a time.
//!
//! Compiling a syntax's regexes the first time costs a further ~10 MB, but that
//! one is global and paid once, so no amount of single-threading wins it back.
//!
//! One thread also means one line for everyone. Resuming a big session once
//! queued thousands of restore jobs there, and the live transcript waited
//! behind all of them. That is why the thread serves two [`Lane`]s.

use std::any::Any;
use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Condvar, LazyLock, Mutex, MutexGuard, PoisonError};
use std::thread;

use tokio::sync::oneshot;
use tracing::error;

const UNKNOWN_PANIC: &str = "<non-string panic payload>";
const HIGHLIGHT_THREAD: &str = "highlight";
const THREAD_GONE: &str = "the highlight thread is gone";

pub type Job = Box<dyn FnOnce() + Send + 'static>;

static LANES: LazyLock<Arc<Lanes>> = LazyLock::new(lanes_thread);

/// Which queue a highlight job waits in, declared in the order the thread
/// serves them. Background work only gets the thread when nothing else waits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lane {
    Foreground,
    Background,
}

#[derive(Default)]
struct Lanes {
    queues: Mutex<[VecDeque<Job>; 2]>,
    ready: Condvar,
}

impl Lanes {
    fn lock(&self) -> MutexGuard<'_, [VecDeque<Job>; 2]> {
        self.queues.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn push(&self, lane: Lane, job: Job) {
        self.lock()[lane as usize].push_back(job);
        self.ready.notify_one();
    }

    fn next(&self) -> Job {
        let mut queues = self.lock();
        loop {
            if let Some(job) = queues.iter_mut().find_map(VecDeque::pop_front) {
                return job;
            }
            queues = self
                .ready
                .wait(queues)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }
}

fn lanes_thread() -> Arc<Lanes> {
    let lanes = Arc::new(Lanes::default());
    let worker = Arc::clone(&lanes);
    spawn_named(HIGHLIGHT_THREAD, move || {
        loop {
            run_job(HIGHLIGHT_THREAD, worker.next());
        }
    });
    lanes
}

/// Spawns a thread named {name} that runs the jobs sent to it one at a time,
/// in order. A job that panics is logged and the thread goes on with the next.
pub fn job_thread(name: &str) -> Sender<Job> {
    let (jobs, queued) = channel::<Job>();
    let thread_name = name.to_owned();
    spawn_named(name, move || {
        while let Ok(job) = queued.recv() {
            run_job(&thread_name, job);
        }
    });
    jobs
}

fn spawn_named(name: &str, body: impl FnOnce() + Send + 'static) {
    thread::Builder::new()
        .name(name.to_owned())
        .spawn(body)
        .unwrap_or_else(|e| panic!("failed to spawn the {name} thread: {e}"));
}

fn run_job(thread_name: &str, job: Job) {
    if let Err(payload) = catch_unwind(AssertUnwindSafe(job)) {
        error!(thread = %thread_name, panic = panic_message(&*payload), "job panicked");
    }
}

fn panic_message(payload: &(dyn Any + Send)) -> &str {
    payload
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
        .unwrap_or(UNKNOWN_PANIC)
}

/// Runs `f` on the highlight thread and waits without occupying a blocking
/// worker. Dropping the future discards queued work; a job already running
/// cannot be interrupted.
pub async fn run_async<T: Send + 'static>(lane: Lane, f: impl FnOnce() -> T + Send + 'static) -> T {
    let (done_tx, done_rx) = oneshot::channel();
    LANES.push(
        lane,
        Box::new(move || {
            if !done_tx.is_closed() {
                let _ = done_tx.send(catch_unwind(AssertUnwindSafe(f)));
            }
        }),
    );
    match done_rx.await {
        Ok(Ok(value)) => value,
        Ok(Err(payload)) => resume_unwind(payload),
        Err(_) => panic!("{THREAD_GONE}"),
    }
}

pub fn spawn(f: impl FnOnce() + Send + 'static) {
    LANES.push(Lane::Foreground, Box::new(f));
}
