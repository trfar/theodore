use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use agent::{CancelToken, CancelTrigger};

/// Esc and teardown for one agent loop, kept apart.
///
/// The loop runs one thing at a time and run ids only grow, so esc is a
/// watermark. `min_run_id` is the oldest run still allowed to proceed, and
/// stopping the run in flight, refusing a run esc beat to the start and
/// dropping what is queued behind it all come off that one number. No second
/// copy of "the user pressed esc" to keep in step.
///
/// Teardown is a separate signal and never a run id, because the two mean
/// opposite things: esc ends a run and the loop moves on, teardown ends the
/// loop. Startup work like instructions belongs to the
/// loop, so it watches [`teardown`](Self::teardown). Filed as a run it would
/// have been the oldest one there is, and every esc would have killed the loop
/// mid-handshake.
pub(super) struct RunCancels {
    state: Mutex<State>,
    teardown: CancelToken,
}

struct State {
    min_run_id: u64,
    /// The run in flight, held by its [`LiveRun`]. The id tells a late esc for
    /// a run that already finished from one meant for this one.
    live: Option<(u64, CancelTrigger)>,
    /// Dropped by [`cancel_all`](RunCancels::cancel_all), which is what fires
    /// the token.
    teardown: Option<CancelTrigger>,
}

impl State {
    /// Moves the line queued work has to clear, and stops the run in flight if
    /// that leaves it below the line.
    fn raise(&mut self, min_run_id: u64) {
        self.min_run_id = self.min_run_id.max(min_run_id);
        let min_run_id = self.min_run_id;
        // Taking it out drops the trigger, which fires the run's token.
        self.live.take_if(|&mut (id, _)| id < min_run_id);
    }
}

impl RunCancels {
    pub(super) fn new() -> Arc<Self> {
        let (trigger, teardown) = CancelToken::new();
        Arc::new(Self {
            state: Mutex::new(State {
                min_run_id: 0,
                live: None,
                teardown: Some(trigger),
            }),
            teardown,
        })
    }

    /// Fires when the loop is done for good. Work that belongs to no single run
    /// watches this instead of esc.
    pub(super) fn teardown(&self) -> &CancelToken {
        &self.teardown
    }

    /// The oldest run id that may still start. Queued work older than this was
    /// cancelled before the loop reached it.
    pub(super) fn min_run_id(&self) -> u64 {
        self.lock().min_run_id
    }

    /// Hands {run_id} the token that stops it. If esc got here first the token
    /// comes back already cancelled, which closes the gap between queueing a run
    /// and starting it.
    pub(super) fn start(self: &Arc<Self>, run_id: u64) -> LiveRun {
        let (trigger, token) = CancelToken::new();
        let mut state = self.lock();
        if run_id < state.min_run_id {
            // Dropped instead of stored, so the run is born cancelled.
            drop(trigger);
        } else {
            state.live = Some((run_id, trigger));
        }
        drop(state);
        LiveRun {
            cancels: Arc::clone(self),
            token,
        }
    }

    /// Cancels {run_id} and everything older, in flight or still queued. The
    /// loop lives on and takes the next run.
    pub(super) fn cancel(&self, run_id: u64) {
        self.lock().raise(run_id.saturating_add(1));
    }

    /// The loop is being torn down (respawn, shutdown), so nothing may start
    /// under it again.
    pub(super) fn cancel_all(&self) {
        let mut state = self.lock();
        state.raise(u64::MAX);
        drop(state.teardown.take());
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// The run in flight. Dropping it fires the run's token, so work holding a
/// clone stops when the run does, and clears the registration, so an esc aimed
/// at this run cannot reach whatever starts after it.
pub(super) struct LiveRun {
    cancels: Arc<RunCancels>,
    token: CancelToken,
}

impl LiveRun {
    pub(super) fn token(&self) -> &CancelToken {
        &self.token
    }
}

impl Drop for LiveRun {
    fn drop(&mut self) {
        // By trigger identity, not by run id. A queued run carries the id it
        // was typed under, so ids repeat, and matching on one would let a
        // finished run retire the registration of the one running now.
        self.cancels
            .lock()
            .live
            .take_if(|(_, trigger)| trigger.fires(&self.token));
    }
}
