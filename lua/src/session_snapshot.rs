//! The one shape `theodore.session.read()` returns. The UI and the headless
//! drivers all serialize this struct, so a plugin sees the same keys wherever
//! it runs and a new field is one edit instead of three `json!` blobs.

use std::sync::{Arc, Mutex, MutexGuard};

use agent::session::{SessionHeader, StoredSession};
use agent::{AgentEvent, Envelope};
use providers::TokenUsage;
use storage::id::ProjectId;
use storage::sessions::StoredMode;
use serde::Serialize;

use crate::EventHandle;

pub const MODE_BUILD: &str = "build";
pub const MODE_PLAN: &str = "plan";
pub const STATUS_IDLE: &str = "idle";
pub const STATUS_WORKING: &str = "working";
pub const STATUS_NEEDS_INPUT: &str = "needs_input";
/// A session no runtime here has open, read from disk.
pub const STATUS_STORED: &str = "stored";

#[derive(Serialize)]
pub struct SessionSnapshot {
    pub id: String,
    /// Working directory the session runs against.
    pub cwd: String,
    /// Left out when the host has no title to give. Never filled with the
    /// session id, so a plugin can tell "no title" from a real one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    /// Model spec as shown in the status bar (`provider/id`).
    pub model: String,
    /// [`MODE_BUILD`] or [`MODE_PLAN`].
    pub mode: &'static str,
    /// Spelled like the thinking setting. Left out by hosts that do not
    /// track it (the headless drivers).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thinking: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fast: Option<bool>,
    /// [`STATUS_IDLE`], [`STATUS_WORKING`], [`STATUS_NEEDS_INPUT`], or
    /// [`STATUS_STORED`].
    pub status: &'static str,
    /// Whether this is the session the user is looking at. Always true
    /// for the single-session headless drivers.
    pub focused: bool,
    /// Unix seconds.
    pub updated_at: u64,
    /// Omitted by hosts that hold no queue of their own. An sdk client can
    /// pipeline messages that wait outside the driver's sight, so leaving
    /// this out beats reporting a zero the plugin would trust.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub queue: Option<SessionQueueSnapshot>,
    /// Subagent turns included, their tokens are real spend on this session
    /// too.
    pub usage: TokenUsage,
    /// Main session only. A subagent fills its own window, not ours.
    pub context_size: u32,
    /// Left out for a stored session: the window belongs to a model that is
    /// only resolved when the session opens.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context_window: Option<u32>,
}

impl SessionSnapshot {
    /// What the file says. Nothing runs it here, so no cost: that is settled
    /// against the model's rates when the session opens.
    pub fn stored(session: &StoredSession) -> Self {
        Self::unhosted(session.id, SessionHeader::of(session), STATUS_STORED)
    }

    /// A session a headless driver runs, answered from what it publishes
    /// rather than from a file it may not have written yet.
    pub fn live_headless(id: ProjectId, header: SessionHeader) -> Self {
        let status = if header.working {
            STATUS_WORKING
        } else {
            STATUS_IDLE
        };
        Self::unhosted(id, header, status)
    }

    /// A session this host holds no runtime for: no window, cost or queue.
    fn unhosted(id: ProjectId, header: SessionHeader, status: &'static str) -> Self {
        Self {
            id: id.to_string(),
            cwd: header.cwd,
            title: Some(header.title),
            model: header.model,
            mode: match header.mode {
                Some(StoredMode::Plan) => MODE_PLAN,
                _ => MODE_BUILD,
            },
            thinking: header.thinking.map(|thinking| thinking.to_string()),
            fast: Some(header.fast),
            status,
            focused: false,
            updated_at: header.updated_at,
            queue: None,
            usage: header.usage,
            context_size: header.context_size,
            context_window: None,
        }
    }
}

#[derive(Serialize)]
pub struct SessionQueueSnapshot {
    /// Pending user text only. A queued `/compact` is housekeeping, not human
    /// input a supervisor should yield to.
    pub count: usize,
}

/// What a headless driver knows about its session before it runs.
pub struct HeadlessMeta {
    pub id: String,
    pub cwd: String,
    /// Model spec (`provider/id`).
    pub model: String,
}

#[derive(Default)]
struct Totals {
    usage: TokenUsage,
    context_size: u32,
    context_window: u32,
    working: bool,
}

/// A poisoned lock only means some other run panicked mid-update. The
/// numbers are still whole, so read them instead of losing the session's
/// whole accounting over it.
fn lock(totals: &Mutex<Totals>) -> MutexGuard<'_, Totals> {
    totals.lock().unwrap_or_else(|e| e.into_inner())
}

/// Backs `theodore.session.read` for the single session headless drivers
/// (`project -p`, sdk mode). The driver writes while the Lua thread reads, hence
/// the lock, though the two rarely meet.
#[derive(Clone, Default)]
pub struct HeadlessSnapshot(Arc<Mutex<Totals>>);

impl HeadlessSnapshot {
    /// Fold one envelope in. The drivers already loop over the stream, so
    /// they hand every envelope here and keep no bookkeeping of their own.
    pub fn observe(&self, envelope: &Envelope) {
        let event = &envelope.event;
        let mut totals = lock(&self.0);
        // Envelopes only flow while a run is alive, so anything that is not
        // an ending means the agent is busy. Only the main run's envelopes
        // own the flag: a backgrounded subagent can end after the main
        // run's Done, and the session must stay idle until the next prompt.
        // Sdk mode runs many turns and no driver has to remember to clear a
        // flag between them.
        if envelope.subagent.is_none() {
            totals.working = !matches!(event, AgentEvent::Done { .. } | AgentEvent::Error { .. });
        }
        // Each run ending carries that run's whole bill, subagents and
        // compaction included, so summing them lands on the exact session
        // total. A failed run paid for its rounds too. Summing `TurnComplete`
        // would miss compaction.
        match event {
            AgentEvent::Done {
                usage,
                context_size,
                context_window,
                ..
            } => {
                totals.usage += *usage;
                // The bill sums across runs, but the gauge belongs to the
                // run that ended: a subagent's final numbers must not land
                // as the session's own context.
                if envelope.subagent.is_none() {
                    totals.context_size = *context_size;
                    totals.context_window = *context_window;
                }
            }
            AgentEvent::TurnComplete(turn) if envelope.subagent.is_none() => {
                totals.context_size = turn.context_size.unwrap_or(totals.context_size);
                totals.context_window = turn.context_window;
            }
            _ => {}
        }
    }

    /// Install as the provider `theodore.session.read` answers from. `mode`
    /// is a callback because sdk mode can flip between build and plan
    /// mid-run.
    ///
    /// There is no stored session and no rename path under either driver,
    /// so `title` stays nil rather than echoing the id back as a fake one.
    pub fn install(
        &self,
        handle: &EventHandle,
        meta: HeadlessMeta,
        mode: impl Fn() -> &'static str + Send + Sync + 'static,
    ) {
        let totals = Arc::clone(&self.0);
        handle.install_session_snapshot(Box::new(move |id| {
            // One session here, so any other id names a tab that is not ours.
            if let Some(want) = id
                && want != meta.id
            {
                return Err(format!("session {want} not live"));
            }
            let mode = mode();
            let totals = lock(&totals);
            serde_json::to_value(SessionSnapshot {
                id: meta.id.clone(),
                cwd: meta.cwd.clone(),
                title: None,
                model: meta.model.clone(),
                mode,
                thinking: None,
                fast: None,
                status: if totals.working {
                    STATUS_WORKING
                } else {
                    STATUS_IDLE
                },
                focused: true,
                updated_at: storage::now_epoch(),
                queue: None,
                usage: totals.usage,
                context_size: totals.context_size,
                context_window: Some(totals.context_window),
            })
            .map_err(|e| e.to_string())
        }));
    }
}
