//! What `-c`, `-r`, `--fork-session` and `--session-id` mean. One definition,
//! so the TUI, the SDK and `--print` cannot disagree about a flag again.

use std::fmt::Display;
use std::str::FromStr;

use color_eyre::Result;
use color_eyre::eyre::eyre;
use agent::session::{Resumed, StoredSession};
use storage::StateDir;
use storage::id::{ProjectId, SessionRef};
use storage::sessions::{SessionClaim, SessionError};
use ui::OpenSession;

use crate::cli::Cli;

const NO_PREVIOUS_SESSION: &str = "no previous session found for this directory, starting new";
const LATEST_UNREADABLE: &str = "failed to load latest session, starting new";
const ID_IN_USE: &str = "--session-id names a session that already exists";
const ID_IN_USE_HINT: &str = "pass -r/--resume to continue it, or --fork-session to copy it";
/// For a run that already passed `--fork-session`. Suggesting the flag they
/// just used reads like we did not listen.
const ID_IN_USE_FORK_HINT: &str = "pass -r/--resume to continue it, or drop --session-id";
/// Both ways out, since neither is obviously right: a copy keeps the history
/// but splits off from it, and dropping the flag starts over here.
const BUSY_HINT: &str = "  --fork-session  work on a copy of it
  or drop -c/-r to start a new session here";

pub struct Resolved {
    /// The id this run writes under: the resumed one, `--session-id`, a fresh
    /// fork id, or a generated one. Always concrete, so every caller can report
    /// it before the run starts, and always spelled the way whoever named it
    /// spelled it, since every `session_id` the run reports is this reference.
    pub id: SessionRef,
    /// The right to write [`Self::id`], and nothing else: the session a copy
    /// was read from stays free. A second run on the same session is refused
    /// right here, before any request goes out.
    claim: SessionClaim,
    /// The transcript to restore, under [`Self::id`] either way: the stored
    /// session itself when the run continues it in place, or the copy a fork or
    /// a redirecting `--session-id` already wrote under the new id.
    session: Option<StoredSession>,
}

impl Resolved {
    /// A session no flag asked for: the replacement tab `/reload` opens when a
    /// reload closed the last one. Minting the id here keeps every session id
    /// in the process coming from the same place, claim included.
    pub fn fresh(storage: &StateDir) -> Self {
        let claim = SessionClaim::fresh(storage);
        Self {
            id: SessionRef::from(claim.id()),
            claim,
            session: None,
        }
    }

    /// What the agent needs: the transcript, what it measured and the session
    /// it came out of, under the id the run writes to.
    pub fn into_resumed(self) -> (Resumed, SessionClaim) {
        let resumed = match self.session {
            Some(session) => Resumed::stored(self.id, session),
            None => Resumed::empty(self.id),
        };
        (resumed, self.claim)
    }

    /// What the TUI needs: the stored session itself, or a fresh one. Either
    /// way it carries [`Self::id`], so a tab cannot open under one id while the
    /// run writes another.
    pub fn into_session(self, model_spec: &str, cwd: &str) -> OpenSession {
        let session = self.session.unwrap_or_else(|| {
            let mut fresh = StoredSession::new(model_spec, cwd);
            fresh.id = self.id.id();
            fresh
        });
        OpenSession {
            session,
            claim: self.claim,
        }
    }
}

/// What `-r` or `-c` points at, settled before anything is claimed or read.
enum Source {
    /// The caller's own spelling of the id. [`ProjectId`] renders canonical
    /// base58, so rebuilding this from the id would answer a client that
    /// resumed by hex uuid with a different string for the session it just
    /// named, and correlating by that string is the whole reason [`SessionRef`]
    /// keeps a raw form at all.
    Named(SessionRef),
    Latest(ProjectId),
}

impl Source {
    fn from_flags(cli: &Cli, cwd: &str, storage: &StateDir) -> Result<Option<Self>> {
        if let Some(raw) = &cli.resume {
            return parse_id(raw).map(|reference| Some(Self::Named(reference)));
        }
        if !cli.continue_session {
            return Ok(None);
        }
        match StoredSession::latest_id(cwd, storage) {
            Ok(Some(id)) => return Ok(Some(Self::Latest(id))),
            Ok(None) => tracing::info!(NO_PREVIOUS_SESSION),
            Err(e) => tracing::warn!(error = %e, "{LATEST_UNREADABLE}"),
        }
        Ok(None)
    }

    fn reference(&self) -> SessionRef {
        match self {
            Self::Named(reference) => reference.clone(),
            // Nobody spelled this id, so canonical is the only spelling of it.
            Self::Latest(id) => SessionRef::from(*id),
        }
    }

    /// Starting over suits a latest session that is missing or will not
    /// parse. A busy one is intact and just belongs to someone else, and
    /// quietly opening another session would hide that. A session named by id
    /// has to open or fail loudly.
    fn unreadable(&self, e: SessionError) -> Result<()> {
        match self {
            Self::Latest(_) if !e.is_busy() => {
                tracing::warn!(error = %e, "{LATEST_UNREADABLE}");
                Ok(())
            }
            _ => Err(with_busy_hint(e)),
        }
    }
}

/// Everything here follows from one question: is the id this run writes under
/// the one it loaded its transcript from? Only then is the run continuing that
/// transcript *in place*, which is what decides the one stored transcript it
/// may write over. A fork answers no by
/// construction, and so does a `--session-id` naming anything but the session
/// being resumed, which is why both land on a transcript of their own and
/// find the original as off limits as any other session's.
///
/// A run claims only the id it writes. The source of a copy is read without a
/// claim, so another run holding it open does not stop the copy.
pub fn resolve(cli: &Cli, cwd: &str, storage: &StateDir) -> Result<Resolved> {
    let source = Source::from_flags(cli, cwd, storage)?;
    // `--fork-session` promises to leave the original alone, so its transcript
    // is never a candidate to write over, however the id lands.
    let in_place = source
        .as_ref()
        .filter(|_| !cli.fork_session)
        .map(Source::reference);
    let id = target_id(cli, in_place.clone())?;

    let Some(source) = source else {
        return unwritten(id, cli.fork_session, storage);
    };
    if continues_in_place(in_place.as_ref(), &id) {
        match StoredSession::claim_and_load(id.id(), storage) {
            Ok((mut session, claim)) => {
                session.set_cwd(cwd.to_owned());
                return Ok(Resolved {
                    id,
                    claim,
                    session: Some(session),
                });
            }
            Err(e) => source.unreadable(e)?,
        }
        return unwritten(target_id(cli, None)?, cli.fork_session, storage);
    }

    // The target is claimed before the source is read, so `--fork-session`
    // onto its own source id fails as an id already in use.
    let claim = claim_unused(&id, cli.fork_session, storage)?;
    let session = match StoredSession::read_only(source.reference().id(), storage) {
        Ok(session) => Some(copy(session, &claim, cwd, storage)?),
        Err(e) => {
            source.unreadable(e)?;
            None
        }
    };
    Ok(Resolved {
        id,
        claim,
        session,
    })
}

/// `--session-id` when given, else the session continued in place, else a
/// new one.
fn target_id(cli: &Cli, in_place: Option<SessionRef>) -> Result<SessionRef> {
    match &cli.session_id {
        Some(raw) => parse_id(raw),
        None => Ok(in_place.unwrap_or_else(SessionRef::generate)),
    }
}

/// A run with no transcript to restore, under an id nothing was written for.
fn unwritten(id: SessionRef, forking: bool, storage: &StateDir) -> Result<Resolved> {
    let claim = claim_unused(&id, forking, storage)?;
    Ok(Resolved {
        id,
        claim,
        session: None,
    })
}

/// A copy is a session of its own from the moment it resolves, written before
/// the run starts rather than at the end of its first turn. Every consumer then
/// reads the fork from one place: the TUI opens the file it was handed, a
/// headless turn writes back to the same one instead of creating a blank
/// session under the new id, and a fork whose run dies early is still there.
fn copy(
    session: StoredSession,
    claim: &SessionClaim,
    cwd: &str,
    storage: &StateDir,
) -> Result<StoredSession> {
    let id = claim.id();
    let mut copy = session
        .fork(id, cwd, storage)
        .map_err(|e| eyre!("failed to fork into session {id}: {e}"))?;
    copy.save(claim, storage)
        .map_err(|e| eyre!("failed to write session {id}: {e}"))?;
    Ok(copy)
}

/// The one question [`Resolved`] is built on, so the transcript it is allowed
/// to replace cannot disagree about whether it is the same session.
fn continues_in_place(in_place: Option<&SessionRef>, id: &SessionRef) -> bool {
    in_place.is_some_and(|original| original.id() == id.id())
}

/// An id this run is about to write from scratch: a generated one, or the
/// `--session-id` a fork or a redirect lands on. A run replaces the transcript
/// it writes to, so finding one there is refused rather than silently emptied.
/// The lock comes before the `exists` check, so two runs naming the same new
/// `--session-id` cannot both pass it.
fn claim_unused(id: &SessionRef, forking: bool, storage: &StateDir) -> Result<SessionClaim> {
    let claim = SessionClaim::acquire(id.id(), storage).map_err(with_busy_hint)?;
    if StoredSession::exists(id.id(), storage) {
        let hint = match forking {
            true => ID_IN_USE_FORK_HINT,
            false => ID_IN_USE_HINT,
        };
        return Err(eyre!("{ID_IN_USE}: {id}\n{hint}"));
    }
    Ok(claim)
}

/// A busy session is the one failure with more than one sensible way out, so
/// its message lists them.
fn with_busy_hint(e: SessionError) -> color_eyre::Report {
    match e.is_busy() {
        true => eyre!("{e}\n{BUSY_HINT}"),
        false => eyre!("{e}"),
    }
}

fn parse_id<T: FromStr<Err: Display>>(raw: &str) -> Result<T> {
    raw.parse()
        .map_err(|e| eyre!("invalid session id {raw:?}: {e}"))
}
