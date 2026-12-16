//! The one vocabulary every driver uses to talk about a persisted session.

use std::sync::Arc;

use arc_swap::ArcSwap;
use providers::{ContextGauge, Message, TokenUsage};
use storage::StateDir;
use storage::frame::StoredFrame;
use storage::id::{ProjectId, SessionRef};
use storage::sessions::{
    SAVE_FAILED, Session, SessionClaim, SessionError, SessionMeta, StoredMode, StoredThinking,
};
use thiserror::Error;
use tracing::warn;

use crate::agent::{
    History, HistorySnapshot, RunContextBuilder, SharedHeader, SharedMessages, publish_live_session,
};
use crate::types::EventSender;
use crate::{
    AgentInput, AgentMode, AgentRunParams, SessionMailbox, ToolOutput,
};

pub const NOTHING_TO_STORE: &str = "session has no messages, nothing to store";

/// The one spelling of a persisted project session. It cannot live in
/// project-storage: [`ToolOutput`] is ours, and project-storage must not depend on us.
pub type StoredSession = Session<Message, TokenUsage, ToolOutput>;

#[derive(Debug, Error)]
pub enum StoreError {
    #[error("{NOTHING_TO_STORE}")]
    Empty,
    #[error(transparent)]
    Session(#[from] SessionError),
}

/// Writes a session nobody holds yet, under its own claim, which drops once
/// it is on disk.
pub fn store_new(session: StoredSession, dir: &StateDir) -> Result<ProjectId, StoreError> {
    let claim = SessionClaim::acquire(session.id, dir)?;
    save_new(session, &claim, dir)
}

/// Every new session reaches the disk through here. One with no messages is
/// refused, since the picker and `--continue` would offer it as a dead entry.
/// The check runs on what is about to be written, so a history that repaired
/// down to nothing is caught too.
pub fn save_new(
    mut session: StoredSession,
    claim: &SessionClaim,
    dir: &StateDir,
) -> Result<ProjectId, StoreError> {
    if session.messages().is_empty() {
        return Err(StoreError::Empty);
    }
    session.save(claim, dir)?;
    Ok(session.id)
}

/// What a session says about itself besides its transcript: what export and
/// `project.session.read` answer with.
#[derive(Debug, Clone, PartialEq)]
pub struct SessionHeader {
    pub cwd: String,
    /// Empty until a turn picks one.
    pub model: String,
    pub title: String,
    pub mode: Option<StoredMode>,
    pub thinking: Option<StoredThinking>,
    pub fast: bool,
    pub usage: TokenUsage,
    pub context_size: u32,
    pub updated_at: u64,
    /// A turn is running. Always false for a session read from disk.
    pub working: bool,
}

impl SessionHeader {
    pub fn of(session: &StoredSession) -> Self {
        Self {
            cwd: session.cwd.clone(),
            model: session.model.clone(),
            title: session.title.clone(),
            mode: session.meta.mode,
            thinking: session.meta.thinking,
            fast: session.meta.fast,
            usage: session.token_usage,
            context_size: session.meta.context_size,
            updated_at: session.updated_at,
            working: false,
        }
    }
}

/// A transcript a driver starts from. The id comes from the caller, because
/// every entry point resolves one and reports it before the run starts, and a
/// second answer minted here would not be the one the user was told.
pub struct Resumed {
    pub id: SessionRef,
    /// The transcript to run on. It is moved out of [`Self::session`] when
    /// there is one, so the two never hold two copies of it.
    pub history: Vec<Message>,
    /// The provider's last prompt count for `history`, so a resumed run budgets
    /// from a measurement instead of an estimate.
    pub context_size: u32,
    /// The prefix `history` was sent under, so the next request can extend it
    /// instead of starting the cache and the model's reasoning over.
    pub frame: Option<Arc<StoredFrame>>,
    /// The stored session `history` came out of, if the driver read one. The
    /// run writes back into it, so the title, spending and meta survive without
    /// a second parse of the file. `None` when nothing is stored under the id
    /// yet, or when the driver owns the session and persists it itself.
    pub session: Option<StoredSession>,
}

impl Resumed {
    /// A session nothing has been stored for yet. Not [`Default`], because
    /// minting an id is a decision, and reaching for it by accident writes a
    /// transcript under an id nobody reported.
    pub fn fresh() -> Self {
        Self::empty(SessionRef::generate())
    }

    /// A run under `id` with nothing read from disk for it.
    pub fn empty(id: SessionRef) -> Self {
        Self {
            id,
            history: Vec::new(),
            context_size: 0,
            frame: None,
            session: None,
        }
    }

    /// A run continuing a session the driver already loaded.
    pub fn stored(id: SessionRef, mut session: StoredSession) -> Self {
        Self {
            id,
            history: session.drain_messages(),
            context_size: session.meta.context_size,
            frame: session.frame().cloned(),
            session: Some(session),
        }
    }
}

/// Everything a session run owns: what it said, how big that is, what it
/// spent, and where it is written. [`AgentRunParams`] already wants `history`
/// and `gauge` under one owner, and the store joins them so a driver cannot
/// hold a transcript it never persists.
///
/// The transcript is only reachable through [`Self::turn`] or
/// [`Self::turn_as_before`], whose guard writes it back when it drops, so
/// "built an agent and forgot to persist it" is not a mistake a driver can
/// make.
///
/// Work moved off a turn can keep spending after the last turn ended.
/// Dropping the track writes that spend, so a driver drops it once the work
/// is stopped.
pub struct SessionTrack {
    history: History,
    gauge: ContextGauge,
    store: SessionStore,
    /// What the session had spent before this process opened it.
    opened_usage: TokenUsage,
    /// Cumulative usage across all turns in this process.
    session_usage: TokenUsage,
}

impl SessionTrack {
    /// Built once the provider resolves, so a run that never started leaves no
    /// file behind.
    ///
    /// Takes the claim by value, so nobody else can write the session for as
    /// long as this track can. It also names the dir the run writes to, the
    /// one its history was read from.
    ///
    /// Holds `mailbox`, so the live session outlives the last write, which
    /// stores the receipts still in it.
    ///
    /// Publishes the transcript and the settings under the session's id, so
    /// `project.session.messages`, `export` and `read` work under a headless
    /// driver too, before anything is saved.
    ///
    /// Bills the session to `spend`, which the driver keeps to read what this
    /// process spent once nothing can add to it.
    pub fn open(
        resumed: Resumed,
        claim: SessionClaim,
        mailbox: SessionMailbox,
        cwd: &str,
    ) -> Self {
        let mirror: SharedMessages = Arc::new(ArcSwap::from_pointee(HistorySnapshot::default()));
        let store = SessionStore::open(claim, mailbox, resumed.session, cwd);
        publish_live_session(resumed.id.id(), &mirror, &store.header);
        Self {
            opened_usage: store.session.token_usage,
            store,
            history: History::restored(resumed.history)
                .with_frame(resumed.frame)
                .with_mirror(mirror),
            gauge: ContextGauge::restored(resumed.context_size),
            session_usage: TokenUsage::default(),
        }
    }

    /// One turn against this transcript. The returned guard is the only way to
    /// reach [`AgentRunParams`] and it persists on drop. An
    /// [`Agent`](crate::Agent) built from it borrows the guard, so borrowck
    /// puts the write after the run without the driver arranging it.
    ///
    /// The spec lands here rather than at the end because a driver picks its
    /// model before it builds the agent. Since this is the only path to a
    /// write, no stored session can carry a spec no turn ran on.
    ///
    /// The settings come from `input` for the same reason: they are what the
    /// turn really runs under, so readers and the saved file never report a
    /// mode the driver switched away from.
    ///
    /// The turn's ledger opens with what moved work spent that no turn
    /// reported yet. Moved work sends no events a frontend sees, so this
    /// turn's `Done` is where that spend shows up.
    pub fn turn(&mut self, model_spec: String, input: &AgentInput) -> SessionTurn<'_> {
        let meta = &mut Arc::make_mut(&mut self.store.session).meta;
        meta.mode = Some(match input.mode {
            AgentMode::Build => StoredMode::Build,
            AgentMode::Plan(_) => StoredMode::Plan,
        });
        meta.thinking = Some(input.thinking.into());
        meta.fast = input.fast;
        self.turn_as_before(model_spec)
    }

    /// A [`Self::turn`] with no input, like a `/compact`, so the settings
    /// stay what the last turn ran under.
    pub fn turn_as_before(&mut self, model_spec: String) -> SessionTurn<'_> {
        Arc::make_mut(&mut self.store.session).set_model(model_spec);
        self.store.publish_header(true);
        SessionTurn {
            track: self,
        }
    }

    /// Puts what the session spent on it, and writes it when that or the
    /// transcript moved since the last write. A turn that changed nothing
    /// writes nothing: a write would move `updated_at`, which reorders
    /// `--continue`, stamp a model no turn ran on, and commit the
    /// restore-time repair over the only copy of the transcript.
    fn settle(&mut self) {
        let mut usage = self.opened_usage;
        usage += self.session_usage;
        if usage == self.store.session.token_usage && !self.history.has_unsaved() {
            return;
        }
        let history = &mut self.history;
        let store = &mut self.store;
        match store.record_turn(history.snapshot(), self.gauge.size(), usage) {
            Ok(()) => history.mark_saved(),
            // Only headless runs save through here (the TUI has its own
            // writer), so printing cannot tear a drawn frame.
            Err(e) => {
                warn!(error = %e, session_id = %store.session.id, "failed to persist session");
                eprintln!("{SAVE_FAILED}{}: {e}", store.session.id);
            }
        }
    }
}

impl Drop for SessionTrack {
    fn drop(&mut self) {
        self.settle();
    }
}

/// A turn in progress. See [`SessionTrack::turn`].
pub struct SessionTurn<'a> {
    track: &'a mut SessionTrack,
}

impl SessionTurn<'_> {
    pub fn run_params(
        &mut self,
        event_tx: EventSender,
        context: RunContextBuilder,
    ) -> AgentRunParams<'_> {
        AgentRunParams {
            history: &mut self.track.history,
            gauge: &mut self.track.gauge,
            event_tx,
            context,
        }
    }
}

impl Drop for SessionTurn<'_> {
    fn drop(&mut self) {
        self.track.settle();
        self.track.store.publish_header(false);
    }
}

struct SessionStore {
    claim: SessionClaim,
    mailbox: SessionMailbox,
    /// An `Arc` because [`Session::checkpoint`] adopts into one. Nothing else
    /// holds it between turns, so editing it copies nothing.
    session: Arc<StoredSession>,
    /// `session`'s header as readers see it, republished whenever it moves.
    header: SharedHeader,
}

impl SessionStore {
    /// Opening touches no file: the driver either read the session already or
    /// there is nothing under the id to read. A session nothing was written for
    /// yet is held in memory until [`Self::record_turn`] has something to
    /// store, so every file on disk has a transcript in it. The blank model
    /// spec is [`SessionTrack::turn`]'s to fill, and it runs before any write.
    fn open(
        claim: SessionClaim,
        mailbox: SessionMailbox,
        stored: Option<StoredSession>,
        cwd: &str,
    ) -> Self {
        let session = stored.unwrap_or_else(|| {
            let mut session = StoredSession::new("", cwd);
            session.id = claim.id();
            session
        });
        Self {
            claim,
            mailbox,
            header: Arc::new(ArcSwap::from_pointee(SessionHeader::of(&session))),
            session: Arc::new(session),
        }
    }

    fn publish_header(&self, working: bool) {
        self.header.store(Arc::new(SessionHeader {
            working,
            ..SessionHeader::of(&self.session)
        }));
    }

    /// `context_size` travels with the messages, since a resumed session seeds
    /// its gauge from it. Stored without one, the next process is back to
    /// estimating a transcript this one had measured.
    ///
    /// An empty transcript is not a session, the same rule [`save_new`]
    /// holds a new one to. An empty log is one the picker offers and `--continue`
    /// resolves to, so a run killed before its first turn would leave a dead
    /// entry behind for good. The same guard stops a history that sanitized
    /// down to nothing from replacing the copy it was restored from.
    ///
    /// The receipts still unsettled go with the transcript that holds them,
    /// so a process that dies with work out leaves a resume something to
    /// tell the model.
    ///
    /// The transcript is adopted the way the TUI's writer adopts it, so after
    /// this process's first write a turn that only grew it is an append.
    fn record_turn(
        &mut self,
        snapshot: &HistorySnapshot,
        context_size: u32,
        usage: TokenUsage,
    ) -> Result<(), SessionError> {
        if snapshot.messages.is_empty() {
            Arc::make_mut(&mut self.session).token_usage = usage;
            return Ok(());
        }
        let meta = SessionMeta {
            context_size,
            pending_background: self.mailbox.unsettled(),
            ..self.session.meta.clone()
        };
        StoredSession::checkpoint(&mut self.session, Some(snapshot), meta, usage, |m| {
            m.tool_uses().map(|(id, _, _)| id.to_owned()).collect()
        });
        self.claim.persist(&self.session)
    }
}
