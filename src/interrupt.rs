//! SIGINT and SIGTERM in the modes without a terminal UI. By default a signal
//! kills project on the spot: the processes its tools started keep running as
//! orphans, and no result is printed. Here the first signal stops the
//! session instead, which stops that work, and project exits as the signal would
//! have once it is torn down. A second signal exits at once, in case the stop
//! wedges. A signal the parent started project with ignored stays ignored, as
//! with `project -p ... &` in a script.

use std::process;
use std::sync::{Arc, OnceLock};

use futures::future::select_all;
use agent::{CancelToken, CancelTrigger};
#[cfg(unix)]
use tokio::signal::unix::{Signal, SignalKind, signal};
#[cfg(not(unix))]
use tokio::signal::windows::{CtrlC, ctrl_c};
use tracing::{info, warn};

#[cfg(unix)]
const WATCHED: [SignalKind; 2] = [SignalKind::interrupt(), SignalKind::terminate()];
/// Windows has no signal numbers; a Ctrl-C exits as SIGINT does elsewhere.
#[cfg(not(unix))]
const CTRL_C_NUMBER: i32 = 2;
/// A shell reports a process a signal killed as 128 plus the signal number.
const SIGNAL_EXIT_BASE: i32 = 128;
const FORCED_EXIT: &str = "project: signalled again, exiting without stopping background work";

#[cfg(unix)]
type SignalStream = Signal;
#[cfg(not(unix))]
type SignalStream = CtrlC;

pub struct Interrupt {
    stop: CancelToken,
    /// The number of the signal caught first.
    caught: Arc<OnceLock<i32>>,
}

impl Interrupt {
    pub fn install() -> Self {
        let (trigger, stop) = CancelToken::new();
        let caught = Arc::new(OnceLock::new());
        let signals = watched();
        if !signals.is_empty() {
            tokio::spawn(watch(signals, trigger, Arc::clone(&caught)));
        }
        Self { stop, caught }
    }

    /// Fires on the first signal.
    pub fn stop(&self) -> CancelToken {
        self.stop.clone()
    }

    /// Call once everything is torn down: exits as the caught signal would
    /// have, and returns when none was caught.
    pub fn exit_if_caught(&self) {
        if let Some(&signal) = self.caught.get() {
            process::exit(exit_code(signal));
        }
    }
}

/// The signal streams to watch, each with its number for the exit code.
#[cfg(unix)]
fn watched() -> Vec<(i32, SignalStream)> {
    WATCHED
        .into_iter()
        .filter(|&kind| !inherited_ignore(kind))
        .filter_map(|kind| match signal(kind) {
            Ok(stream) => Some((kind.as_raw_value(), stream)),
            Err(error) => {
                warn!(%error, signal = kind.as_raw_value(), "cannot catch the signal, it kills project at once");
                None
            }
        })
        .collect()
}

#[cfg(not(unix))]
fn watched() -> Vec<(i32, SignalStream)> {
    match ctrl_c() {
        Ok(stream) => vec![(CTRL_C_NUMBER, stream)],
        Err(error) => {
            warn!(%error, "cannot catch Ctrl-C, it kills project at once");
            Vec::new()
        }
    }
}

async fn watch(
    mut signals: Vec<(i32, SignalStream)>,
    trigger: CancelTrigger,
    caught: Arc<OnceLock<i32>>,
) {
    let Some(first) = next_signal(&mut signals).await else {
        return;
    };
    info!(signal = first, "signal caught, stopping the session");
    let _ = caught.set(first);
    trigger.cancel();
    if let Some(second) = next_signal(&mut signals).await {
        eprintln!("{FORCED_EXIT}");
        process::exit(exit_code(second));
    }
}

/// `None` once a stream closes, which ends the watch.
async fn next_signal(signals: &mut [(i32, SignalStream)]) -> Option<i32> {
    let waits = signals
        .iter_mut()
        .map(|(number, stream)| Box::pin(async move { stream.recv().await.map(|()| *number) }));
    let (caught, _, _) = select_all(waits).await;
    caught
}

/// Non-interactive shells start background jobs with SIGINT ignored, and
/// installing a handler would replace that.
#[cfg(unix)]
fn inherited_ignore(kind: SignalKind) -> bool {
    // SAFETY: a null `act` only reads the current action into `current`.
    unsafe {
        let mut current: libc::sigaction = std::mem::zeroed();
        libc::sigaction(kind.as_raw_value(), std::ptr::null(), &mut current) == 0
            && current.sa_sigaction == libc::SIG_IGN
    }
}

fn exit_code(signal: i32) -> i32 {
    SIGNAL_EXIT_BASE + signal
}
