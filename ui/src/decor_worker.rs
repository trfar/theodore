//! Where the chat input's decorations are worked out off the UI thread, and
//! where a finished job wakes the event loop, so a result is drawn on the
//! next frame instead of at the next idle poll.
//!
//! Tree-sitter parses on a thread of its own. Syntax colors of long code run
//! on the highlight thread, which syntect wants to itself to bound its regex
//! cache. Tree-sitter keeps no such cache, and a parse of a big prompt can
//! take tens of milliseconds, which would hold up the transcript's colors
//! and every Lua `pool::run_async` queued behind it.

use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::mpsc::Sender;
use std::sync::{Arc, LazyLock, Mutex, PoisonError};

use agent::UiWaker;
use highlight::pool::{Job, job_thread};

const PARSE_THREAD: &str = "input-parse";

static WAKER: LazyLock<UiWaker> = LazyLock::new(UiWaker::default);

static PARSES: LazyLock<Sender<Job>> = LazyLock::new(|| job_thread(PARSE_THREAD));

/// Ready once a job has finished since the loop last looked.
pub fn wakes() -> &'static UiWaker {
    &WAKER
}

/// Runs {job} on the highlight thread.
pub fn spawn(job: impl FnOnce() + Send + 'static) {
    send(job, highlight::pool::spawn);
}

/// One input's parse waiting for the parse thread. A newer one takes the
/// place of one that has not started, so a burst of rule changes on a big
/// prompt costs one parse, not one each.
#[derive(Default)]
pub struct ParseSlot(Mutex<Option<Job>>);

impl ParseSlot {
    fn put(&self, job: Job) -> Option<Job> {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .replace(job)
    }

    fn take(&self) -> Option<Job> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner).take()
    }
}

/// Runs {job} on the parse thread, in place of the one {slot} still waits
/// with.
pub fn spawn_parse(slot: &Arc<ParseSlot>, job: impl FnOnce() + Send + 'static) {
    if slot.put(Box::new(job)).is_some() {
        return;
    }
    let slot = Arc::clone(slot);
    let run = move || {
        if let Some(job) = slot.take() {
            job();
        }
    };
    send(run, |job| {
        let _ = PARSES.send(job);
    });
}

fn send(job: impl FnOnce() + Send + 'static, run: impl FnOnce(Job)) {
    // A job that panicked has finished too, and its input waits to hear it.
    let job: Job = Box::new(move || {
        let finished = catch_unwind(AssertUnwindSafe(job));
        WAKER.wake();
        if let Err(panic) = finished {
            resume_unwind(panic);
        }
    });
    run(job);
}
