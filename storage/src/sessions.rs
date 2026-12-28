//! Session persistence with append-only JSONL log format.
//!
//! Each session is stored as `{uuid}.jsonl`, one JSON record per line. The format is
//! crash-safe: on load, any trailing run of unparseable lines is discarded (a partial
//! flush may corrupt multiple trailing records). `SessionLog` tracks cursor state to
//! enable O(delta) incremental saves.

use std::cmp::Reverse;
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, ErrorKind, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::UNIX_EPOCH;

use serde_json::Value;
use tracing::{info, warn};
use uuid::Uuid;

use crate::frame::StoredFrame;
use crate::id::{ProjectId, ProjectIdParseError};
use crate::paths::{canonical_key, session_task_logs_dir};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use crate::lock::{Lock, LockError};
use crate::{StateDir, StorageError, atomic_write, now_epoch, plans};

const SESSION_VERSION: u32 = 1;
/// 3: messages write `kind` as a bare tag with `facts` beside it, records a
/// v2 reader would skip. Bump it only when an older build would lose data
/// reading the new shape. Additive changes (new fields, new block types) need
/// no bump.
const LOG_FORMAT_VERSION: u32 = 3;
/// v2 only nests `kind` differently, and messages still read that.
const OLDEST_LOG_FORMAT_VERSION: u32 = 2;
/// The refusal is all a user who rolled back across a format bump gets, so
/// it says which way to go and which format it found.
const NEWER_LOG_FORMAT: &str = "written by a newer project, log format";
pub const SESSIONS_DIR: &str = "sessions";
const CWD_INDEX_FILE: &str = "cwd_latest.json";
const SCAN_CACHE_FILE: &str = "scan_cache.json";
/// Printed on stderr when a transcript never reached disk. Nobody reads a
/// `warn!` in a scripted run or a status bar that is about to close, and the
/// next `-c` would quietly continue a session missing a turn.
pub const SAVE_FAILED: &str = "project: failed to save session ";
const DEFAULT_TITLE: &str = "New session";
const MAX_TITLE_LEN: usize = 60;
const EPOCH_CHANGED: &str = "messages were rewritten";
const FILE_CHANGED_UNDERNEATH: &str = "file changed underneath";
const CURSOR_AHEAD: &str = "cursor ahead of session";
const FRAME_DROPPED: &str = "frame was dropped";
const LOG_BLOATED: &str = "too many stale meta records";
/// Every append leaves a whole meta record behind and only the last one is ever
/// read. Past this many, the log is rewritten and they all go away at once.
const MAX_APPENDS: usize = 512;
/// Where plugins keep session-scoped data, as `data/<id>/<plugin>/`, swept on
/// delete without knowing the contents, installed plugin or not.
pub const DATA_DIR: &str = "data";
/// Where [`SessionClaim`] keeps its lock files, as `locks/<id>`. Not `<id>.lock`
/// next to the log, because [`session_entries`] reads the sessions dir on every
/// scan and would wade through one lock file per session.
const LOCKS_DIR: &str = "locks";
/// The two thinking modes that are neither an effort level nor a token count.
/// `Display`, `parse_setting` and the provider's thinking picker all spell
/// them from here, so every surface offers exactly the strings the parser accepts.
pub const THINKING_OFF: &str = "off";
pub const THINKING_ADAPTIVE: &str = "adaptive";

/// Hands out the token that tags one append-only run of a message list.
/// Process wide, so two runs never pick the same number.
static EPOCH: AtomicU64 = AtomicU64::new(1);

pub fn next_epoch() -> u64 {
    EPOCH.fetch_add(1, Ordering::Relaxed)
}

#[derive(Debug, thiserror::Error)]
pub enum SessionError {
    #[error(transparent)]
    Storage(#[from] StorageError),
    #[error("incompatible session version {found} (expected {expected})")]
    VersionMismatch { found: u32, expected: u32 },
    #[error(
        "session log {newer} {found}; this build reads up to {latest}",
        newer = NEWER_LOG_FORMAT,
        latest = LOG_FORMAT_VERSION
    )]
    NewerLogFormat { found: u32 },
    #[error("session ID mismatch: log owns {log_id}, got {given_id}")]
    IdMismatch { log_id: ProjectId, given_id: ProjectId },
    #[error("session log {path} has header id {raw_id:?} that is not a valid id: {source}")]
    CorruptHeaderId {
        path: String,
        raw_id: String,
        source: ProjectIdParseError,
    },
    #[error("session log {path} has no header record")]
    MissingHeader { path: String },
    #[error("session log diverged ({reason}); rewrite required")]
    LogDiverged { reason: &'static str },
    #[error("session {id} is open in another project process")]
    Busy { id: ProjectId },
    #[error("session {given_id} cannot be written while holding the claim on {claim_id}")]
    ClaimMismatch { claim_id: ProjectId, given_id: ProjectId },
}

impl SessionError {
    /// "Nothing was ever written here", as opposed to "something is there and
    /// this process could not read it". A caller that creates a session when
    /// the load fails has to tell the two apart, or it answers an unreadable
    /// session by overwriting it.
    pub fn is_not_found(&self) -> bool {
        matches!(self, Self::Storage(StorageError::NotFound(_)))
    }

    /// Another project owns this session. Unlike other read failures, the caller
    /// must not answer this one by starting a new session: the transcript is
    /// fine, it just belongs to someone else, and moving on quietly would hide
    /// the conflict.
    pub fn is_busy(&self) -> bool {
        matches!(self, Self::Busy { .. })
    }
}

/// The right to write one session. Every write takes one and reads the id out
/// of it, so "which session may I replace" has exactly one answer.
///
/// Take it before reading the transcript, not just before writing. Two runs
/// that both read first would still take turns clobbering each other, and the
/// second would build a whole conversation on a stale copy. That is why
/// [`Session::claim_and_load`] and [`Session::claim_latest`] do both in one go.
///
/// Clones share one lock, released when the last clone drops. That is how a
/// snapshot queued for the writer thread keeps its session locked until it
/// lands, without the process ever claiming the same id twice.
///
/// The lock is `flock(2)` on unix and `LockFileEx` on windows, through `fs4`.
/// Both belong to the open file, not the process, so claiming twice in one
/// process conflicts just like two processes do. That is why holders clone
/// instead of claiming again, and why the tests need no second process. With
/// per-process `fcntl` locks those tests would pass without proving anything.
#[derive(Clone)]
pub struct SessionClaim(Arc<ClaimInner>);

struct ClaimInner {
    id: ProjectId,
    /// Lets [`Drop`] check whether the id ever got a transcript.
    dir: PathBuf,
    /// `None` where the filesystem cannot lock (some NFS, 9p, a read-only state
    /// dir). Refusing to run there would break setups that work today, so the
    /// claim still gates every write but protects nothing.
    lock: Option<Lock>,
    origin: ClaimOrigin,
    /// Where [`SessionClaim::persist`] appends next. It lives on the claim
    /// because a cursor is only safe while nobody else can write the file. Kept
    /// past its claim, it could append to a file another process replaced.
    cursor: Mutex<Option<SessionLog>>,
}

/// Every write goes to [`jsonl_path`], so only an id an older project wrote can
/// have a legacy-named transcript. A minted id never has one, and its last
/// claim can skip scanning the sessions dir for it.
enum ClaimOrigin {
    Fresh,
    Existing,
}

impl fmt::Debug for SessionClaim {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SessionClaim")
            .field("id", &self.0.id)
            .field("locked", &self.0.lock.is_some())
            .finish()
    }
}

impl SessionClaim {
    fn new(id: ProjectId, dir: PathBuf, lock: Option<Lock>, origin: ClaimOrigin) -> Self {
        Self(Arc::new(ClaimInner {
            id,
            dir,
            lock,
            origin,
            cursor: Mutex::default(),
        }))
    }

    pub fn acquire(id: ProjectId, dir: &StateDir) -> Result<Self, SessionError> {
        Self::acquire_in(id, &dir.ensure_subdir(SESSIONS_DIR)?)
    }

    /// Retries for a moment before calling the session busy. Claims are dropped
    /// and retaken all the time (a tab swaps sessions, a delete retakes what a
    /// closed tab let go), and a tool caught between fork and
    /// exec still holds a copy of the fd we just closed. A real holder outlasts
    /// the retry, see [`Lock::acquire_retrying`].
    pub fn acquire_in(id: ProjectId, dir: &Path) -> Result<Self, SessionError> {
        Self::from_lock(
            id,
            dir,
            Lock::acquire_retrying(&lock_path(dir, id)),
            ClaimOrigin::Existing,
        )
    }

    /// [`Self::acquire`] with the retry on the tokio timer instead of a
    /// sleeping thread.
    pub async fn acquire_async(id: ProjectId, dir: &StateDir) -> Result<Self, SessionError> {
        let sessions_dir = dir.path().join(SESSIONS_DIR);
        tokio::fs::create_dir_all(&sessions_dir)
            .await
            .map_err(StorageError::from)?;
        let lock = Lock::acquire_retrying_async(lock_path(&sessions_dir, id)).await;
        Self::from_lock(id, &sessions_dir, lock, ClaimOrigin::Existing)
    }

    fn from_lock(
        id: ProjectId,
        dir: &Path,
        lock: Result<Lock, LockError>,
        origin: ClaimOrigin,
    ) -> Result<Self, SessionError> {
        match lock {
            Ok(lock) => Ok(Self::new(id, dir.to_path_buf(), Some(lock), origin)),
            Err(LockError::Held { .. }) => Err(SessionError::Busy { id }),
            Err(LockError::Io { path, source }) => {
                warn!(
                    error = %source,
                    path = %path.display(),
                    session_id = %id,
                    "cannot lock session; concurrent writes to it are unprotected"
                );
                Ok(Self::new(id, dir.to_path_buf(), None, origin))
            }
        }
    }

    /// A claim on a newly minted id. Nobody else can hold an id nobody has seen,
    /// so this never fails.
    pub fn fresh(dir: &StateDir) -> Self {
        let id = ProjectId::generate();
        let sessions_dir = dir.path().join(SESSIONS_DIR);
        let lock = Lock::acquire(&lock_path(&sessions_dir, id));
        Self::from_lock(id, &sessions_dir, lock, ClaimOrigin::Fresh).unwrap_or_else(|e| {
            warn!(error = %e, session_id = %id, "fresh session left unprotected");
            Self::new(id, sessions_dir, None, ClaimOrigin::Fresh)
        })
    }

    /// Whether a writer holds `id` right now. Unlike [`Self::acquire`] it
    /// never waits and never takes the claim, so a reader asking is never
    /// slowed down and never gets in a writer's way.
    pub fn is_held(id: ProjectId, dir: &StateDir) -> bool {
        let path = lock_path(&dir.path().join(SESSIONS_DIR), id);
        matches!(Lock::acquire_shared(&path), Err(LockError::Held { .. }))
    }

    pub fn id(&self) -> ProjectId {
        self.0.id
    }

    /// Writes `session` the cheapest sound way: an append while the cursor this
    /// claim keeps still describes the file, a full rewrite otherwise.
    pub fn persist<M, U, T>(&self, session: &Session<M, U, T>) -> Result<(), SessionError>
    where
        M: Serialize + DeserializeOwned,
        U: Serialize,
        T: Serialize,
    {
        let mut cursor = self.0.cursor.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(log) = cursor.as_mut() {
            // A failed append rolls the file back to the last full record, so
            // the cursor still fits. Keeping it saves a second full write, the
            // last thing a failing disk needs. Only divergence makes it stale.
            match log.append(self, session) {
                Err(SessionError::LogDiverged { .. }) => {}
                appended => return appended,
            }
        }
        *cursor = None;
        *cursor = Some(SessionLog::rewrite_claimed(&self.0.dir, self, session)?);
        Ok(())
    }

    /// For writes that bypass [`Self::persist`], which leave the cursor
    /// pointing at a file that is gone.
    fn forget_cursor(&self) {
        *self.0.cursor.lock().unwrap_or_else(PoisonError::into_inner) = None;
    }

    /// The one check between a claim and a write.
    fn allows(&self, id: ProjectId) -> Result<(), SessionError> {
        match self.0.id == id {
            true => Ok(()),
            false => Err(SessionError::ClaimMismatch {
                claim_id: self.0.id,
                given_id: id,
            }),
        }
    }
}

impl Drop for ClaimInner {
    /// Every run claims an id before it knows if a turn will happen, so a project
    /// opened and quit leaves a lock file for an id with no session, and so
    /// does a delete. The last holder is the only one who knows nothing will
    /// write the id again, so it removes the file. Otherwise `locks/` grows by
    /// one file per session ever created.
    ///
    /// The flock is still held here, since fields drop after this body, so a
    /// process that opened the file before the unlink has to wait for us. It
    /// then locks a file nobody else can find. That is harmless, because only
    /// ids without a transcript get here and there is nothing to clobber.
    fn drop(&mut self) {
        if self.lock.is_some() && !self.has_transcript() {
            let _ = fs::remove_file(lock_path(&self.dir, self.id));
        }
    }
}

impl ClaimInner {
    fn has_transcript(&self) -> bool {
        match self.origin {
            ClaimOrigin::Fresh => jsonl_path(&self.dir, self.id).exists(),
            ClaimOrigin::Existing => locate_session_file(&self.dir, self.id).is_some(),
        }
    }
}

fn locks_dir(dir: &Path) -> PathBuf {
    dir.join(LOCKS_DIR)
}

fn lock_path(dir: &Path, id: ProjectId) -> PathBuf {
    locks_dir(dir).join(id.to_string())
}

/// Per-model token breakdown entry. Mirrors the four usage counters tracked by
/// the active provider; kept storage-local to avoid a circular dependency on
/// `project-providers`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StoredTokenUsage {
    #[serde(default)]
    pub input: u64,
    #[serde(default)]
    pub output: u64,
    #[serde(default)]
    pub cache_creation: u64,
    #[serde(default)]
    pub cache_read: u64,
}

impl StoredTokenUsage {
    pub fn total_input(&self) -> u64 {
        self.input
            .saturating_add(self.cache_read)
            .saturating_add(self.cache_creation)
    }

    pub fn total(&self) -> u64 {
        self.total_input().saturating_add(self.output)
    }
}

impl std::ops::AddAssign for StoredTokenUsage {
    fn add_assign(&mut self, rhs: Self) {
        self.input = self.input.saturating_add(rhs.input);
        self.output = self.output.saturating_add(rhs.output);
        self.cache_creation = self.cache_creation.saturating_add(rhs.cache_creation);
        self.cache_read = self.cache_read.saturating_add(rhs.cache_read);
    }
}


#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SessionMeta {
    #[serde(default)]
    pub mode: Option<StoredMode>,
    #[serde(default)]
    pub plan_path: Option<String>,
    /// The plan was shown for review. Older builds set it on the first write,
    /// and the name stays so their session files still load.
    #[serde(default)]
    pub plan_written: bool,
    #[serde(default)]
    pub session_rules: Vec<StoredRule>,
    #[serde(default)]
    pub context_size: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_draft: Option<String>,
    /// The plugins that changed `input_draft`, `None` when none did. Enter
    /// weighs them before it runs the draft as a command or a shell line.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_draft_writers: Option<StoredWriters>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub queued_messages: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking: Option<StoredThinking>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub fast: bool,
    /// `None` when the user never set yolo for this session, which is what
    /// makes `--yolo` a property of the invocation rather than of the log.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub yolo: Option<bool>,
    /// `None` when the user never set lockdown for this session. Lockdown has
    /// no flag or config seed, so `None` restores as off.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lockdown: Option<bool>,
    /// Background tasks the model holds a receipt for and has not read the
    /// result of. Whatever is left here on resume died with the process that
    /// ran it, and the model is told so instead of waiting forever.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pending_background: Vec<String>,
}

/// Messages plus the token of the run they belong to. Comparing tokens tells
/// an append from a rewrite, with no need to diff the lists.
#[derive(Clone)]
pub struct HistorySnapshot<M> {
    pub epoch: u64,
    pub messages: Arc<Vec<M>>,
    /// The prefix the messages were sent under. They are only valid together,
    /// so every owner of a transcript saves both.
    pub frame: Option<Arc<StoredFrame>>,
    /// In memory only: a resumed process rebuilds it from `frame`.
    pub tools: Option<SessionTools>,
    /// What the user typed for the first message, when a layer's rewrite of
    /// it still holds it whole. The default title names the session after
    /// this instead of the context a layer wrapped around it. In memory only:
    /// the title it produced is what gets saved.
    pub title_source: Option<Arc<str>>,
}

/// The `tools` array the messages went out with, so a reader sending its own
/// request on top of them lands on the same cache prefix. Only on the model it
/// was fitted for: another has no cache to hit, and may 400 on deferred entries.
#[derive(Clone)]
pub struct SessionTools {
    pub model: String,
    pub wire: Arc<Value>,
}

impl<M> HistorySnapshot<M> {
    pub fn new(messages: Vec<M>) -> Self {
        Self {
            epoch: next_epoch(),
            messages: Arc::new(messages),
            frame: None,
            tools: None,
            title_source: None,
        }
    }
}

impl<M> Default for HistorySnapshot<M> {
    fn default() -> Self {
        Self::new(Vec::new())
    }
}

/// The conversation collections are private so every change goes through a
/// mutator that classifies itself: `revision` says "this needs writing",
/// `epoch` says "append cursors into the log are void". The other fields stay
/// public because the meta record is rewritten in full on every append, so
/// they hold no cursor to spoil. `cwd` and `model` are the exception: they
/// live in the header record, which only a rewrite touches, so changes must
/// go through their setters.
///
/// [`SessionMeta`] is the part the owner mirrors from its own live state and
/// hands over whole on every checkpoint. Whatever the session maintains itself
/// gets a field of its own instead, so a checkpoint never copies it out and
/// back in only to compare it against itself.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Session<M, U, T> {
    pub version: u32,
    pub id: ProjectId,
    pub title: String,
    pub cwd: String,
    pub model: String,
    messages: Arc<Vec<M>>,
    pub token_usage: U,
    #[serde(default = "HashMap::new")]
    tool_outputs: HashMap<String, Arc<T>>,
    #[serde(default = "HashMap::new", skip_serializing_if = "HashMap::is_empty")]
    subagent_messages: HashMap<String, Arc<Vec<M>>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    subagents: Vec<StoredSubagent>,
    /// Per-model usage, keyed by the model `provider/id` spec so one id served
    /// by two providers stays two rows. Sessions written before spec keys kept
    /// bare ids in the meta record's `usage_by_model`; those rows are re-keyed
    /// when the session loads, so one key format is all anything ever reads.
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    usage_by_spec: HashMap<String, StoredTokenUsage>,
    #[serde(flatten)]
    pub meta: SessionMeta,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    frame: Option<Arc<StoredFrame>>,
    pub created_at: u64,
    pub updated_at: u64,
    /// Bumped by every mutation, so a checkpoint knows if there is anything
    /// to write.
    #[serde(skip)]
    revision: u64,
    /// Bumped by every mutation except `meta`, so a checkpoint can tell a tool
    /// result, which has to reach disk now, from a keystroke in the draft,
    /// which can wait for the keystrokes behind it.
    #[serde(skip)]
    content_revision: u64,
    /// The append-only run `messages` belongs to, adopted from the producer's
    /// snapshot or minted fresh when this session rewrites them itself. Once
    /// it changes, every append cursor into the log is void.
    #[serde(skip, default = "next_epoch")]
    epoch: u64,
    /// Bumped when this session rewrites a collection in place (replaced
    /// messages, tool outputs or subagent histories). Kept apart from
    /// `epoch` so `set_history` adopting a producer's snapshot can never
    /// erase a locally minted void: cursor validity is the pair.
    #[serde(skip)]
    rewrites: u64,
}

#[derive(Serialize)]
pub struct SessionSummary {
    pub id: ProjectId,
    pub title: String,
    pub cwd: String,
    pub updated_at: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum StoredEffect {
    Allow,
    Deny,
}

/// What the plugins that wrote a draft held, kept only as far as a reload
/// can vouch for it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum StoredWriters {
    /// Each of them could send a prompt, which takes `agent` and
    /// `session_write`, like the sender of a turn a rewind or a fork brought
    /// back.
    Agent,
    /// Their grants were lost, so they hold nothing. A value from a newer
    /// project lands here too, so it costs the draft its writers and not the
    /// whole meta line.
    #[serde(other)]
    Unknown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum StoredMode {
    Build,
    Plan,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoredRule {
    pub tool: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scope: Option<String>,
    pub effect: StoredEffect,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ThinkingParseError {
    #[error(
        "unknown thinking value {0:?} (use off, adaptive, minimal, low, medium, high, xhigh, max, or a token budget)"
    )]
    Unknown(String),
    #[error("thinking budget must be greater than zero")]
    BudgetZero,
}

/// Floor for every token budget sent to a provider; some APIs reject smaller values.
pub const MIN_THINKING_BUDGET: u32 = 1024;

/// Thinking effort level. Declaration order is intensity order: the `Ord`
/// derive and [`Effort::ALL`] rely on it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Effort {
    Minimal,
    Low,
    Medium,
    High,
    XHigh,
    Max,
}

impl Effort {
    pub const ALL: [Self; 6] = [
        Self::Minimal,
        Self::Low,
        Self::Medium,
        Self::High,
        Self::XHigh,
        Self::Max,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Minimal => "minimal",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::XHigh => "xhigh",
            Self::Max => "max",
        }
    }

    /// The way the /thinking picker spells this level: a capital first
    /// letter, and `xhigh` the one level that keeps a mid-word capital
    /// instead. The status bar tag matches the picker.
    pub const fn display_str(self) -> &'static str {
        match self {
            Self::Minimal => "Minimal",
            Self::Low => "Low",
            Self::Medium => "Medium",
            Self::High => "High",
            Self::XHigh => "xHigh",
            Self::Max => "Max",
        }
    }

    /// Percentage of the model's max thinking budget this level spends.
    pub const fn percent(self) -> u32 {
        match self {
            Self::Minimal => 10,
            Self::Low => 20,
            Self::Medium => 40,
            Self::High => 60,
            Self::XHigh => 80,
            Self::Max => 100,
        }
    }

    /// `percent` of `max`, clamped to `[MIN_THINKING_BUDGET, max]`.
    /// A `max` below the floor is raised to it.
    pub fn budget(self, max: u32) -> u32 {
        let max = max.max(MIN_THINKING_BUDGET);
        let tokens = (u64::from(max) * u64::from(self.percent()) / 100) as u32;
        tokens.clamp(MIN_THINKING_BUDGET, max)
    }

    /// Inverse of [`Self::budget`]: the lowest level whose percentage covers
    /// `n` tokens out of `max`. Budgets at or above `max` map to `Max`.
    pub fn from_budget(n: u32, max: u32) -> Self {
        let pct = u64::from(n).saturating_mul(100) / u64::from(max.max(1));
        Self::ALL
            .into_iter()
            .find(|e| u64::from(e.percent()) >= pct)
            .unwrap_or(Self::Max)
    }

    /// Nearest level a provider accepts: exact match keeps `self`, otherwise
    /// the closest lower supported level, otherwise the lowest supported.
    /// An empty `supported` list returns `self` unchanged (dynamic model
    /// listings may not declare supported efforts).
    pub fn snap(self, supported: &[Self]) -> Self {
        if supported.is_empty() || supported.contains(&self) {
            return self;
        }
        supported
            .iter()
            .rev()
            .find(|&&e| e < self)
            .copied()
            .unwrap_or(supported[0])
    }
}

impl fmt::Display for Effort {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Effort {
    type Err = ThinkingParseError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .into_iter()
            .find(|e| e.as_str() == s)
            .ok_or_else(|| ThinkingParseError::Unknown(s.to_string()))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase", tag = "kind")]
pub enum StoredThinking {
    Off,
    Adaptive,
    Effort { level: Effort },
    Budget { tokens: u32 },
}

impl StoredThinking {
    /// The one string-to-thinking parser: `/thinking`, `always_thinking`
    /// config, and the Lua agent API all delegate here.
    pub fn parse_setting(input: &str) -> Result<Self, ThinkingParseError> {
        match input.trim() {
            THINKING_OFF => Ok(Self::Off),
            THINKING_ADAPTIVE => Ok(Self::Adaptive),
            other => {
                if let Ok(level) = other.parse::<Effort>() {
                    return Ok(Self::Effort { level });
                }
                match other.parse::<u32>() {
                    Ok(0) => Err(ThinkingParseError::BudgetZero),
                    Ok(n) => Ok(Self::Budget { tokens: n }),
                    Err(_) => Err(ThinkingParseError::Unknown(other.to_string())),
                }
            }
        }
    }
}

/// Inverse of [`StoredThinking::parse_setting`].
impl fmt::Display for StoredThinking {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Off => f.write_str(THINKING_OFF),
            Self::Adaptive => f.write_str(THINKING_ADAPTIVE),
            Self::Effort { level } => f.write_str(level.as_str()),
            Self::Budget { tokens } => write!(f, "{tokens}"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StoredSubagent {
    pub tool_use_id: String,
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Absent on subagents written before this was recorded, and the one flag
    /// that says whether `fast` below is the subagent's or just a default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking: Option<StoredThinking>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub fast: bool,
    /// The plugin that opened it, absent on a task a tool call spawned.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plugin: Option<Arc<str>>,
    /// Unix seconds. Absent on subagents written before they were recorded,
    /// and `ended_at` on one killed mid-run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub started_at: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ended_at: Option<u64>,
}

pub trait TitleSource {
    fn first_user_text(&self) -> Option<&str>;
}

/// A pasted code block bakes `\n` into a title and skews width-based padding
/// in single-line UI like the picker, so every title entry point calls this.
/// Titles reach terminals as they are (`project session list`), and an imported
/// one may hold anything, so control characters split words too. An ESC or
/// BEL left in could write the clipboard (OSC 52) or fake a link.
pub fn normalize_title(title: &str) -> String {
    title
        .split(|c: char| c.is_whitespace() || c.is_control())
        .filter(|word| !word.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

pub fn generate_title<M: TitleSource>(messages: &[M]) -> String {
    title_from(messages.iter().find_map(|m| m.first_user_text()))
}

fn title_from(text: Option<&str>) -> String {
    let Some(text) = text.map(str::trim).filter(|t| !t.is_empty()) else {
        return DEFAULT_TITLE.into();
    };
    let text = normalize_title(text);

    if text.len() <= MAX_TITLE_LEN {
        return text;
    }

    let boundary = text.floor_char_boundary(MAX_TITLE_LEN);
    let truncated = &text[..boundary];
    match truncated.rfind(' ') {
        Some(pos) if pos > MAX_TITLE_LEN / 2 => format!("{}…", &truncated[..pos]),
        _ => format!("{truncated}…"),
    }
}

// -- JSONL record types --

// `Meta` is the log's full-metadata record; boxing it would fight the
// `#[serde(flatten)]` on `meta` and buys nothing on a deserialize-only type.
#[allow(clippy::large_enum_variant)]
#[derive(Serialize, Deserialize)]
#[serde(tag = "t")]
enum LogRecord<M, U, T> {
    #[serde(rename = "header")]
    Header {
        v: u32,
        id: ProjectId,
        model: String,
        cwd: String,
        created_at: u64,
    },
    #[serde(rename = "msg")]
    Msg { d: M },
    #[serde(rename = "out")]
    Out { id: String, d: T },
    #[serde(rename = "sub_msg")]
    SubMsg { sub: String, d: M },
    /// Written only when the frame changes. The last one wins on load.
    #[serde(rename = "frame")]
    Frame { d: Arc<StoredFrame> },
    #[serde(rename = "meta")]
    Meta {
        title: String,
        token_usage: U,
        updated_at: u64,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        subagents: Vec<StoredSubagent>,
        #[serde(default, skip_serializing_if = "HashMap::is_empty")]
        usage_by_spec: HashMap<String, StoredTokenUsage>,
        #[serde(default, skip_serializing)]
        usage_by_model: HashMap<String, StoredTokenUsage>,
        #[serde(flatten)]
        meta: SessionMeta,
    },
}

// -- SessionLog: append-only persistence --

pub struct SessionLog {
    session_id: ProjectId,
    file: File,
    /// The session's `(epoch, rewrites)` at the last write. Appending is
    /// sound only while both stay the same.
    saved_epoch: u64,
    saved_rewrites: u64,
    /// Length of the file after the last write. Anything else means someone
    /// truncated, deleted or wrote it, and an append would corrupt it.
    saved_len: u64,
    saved_msg_count: usize,
    appends: usize,
    saved_tool_ids: HashSet<String>,
    saved_sub_msg_counts: HashMap<String, usize>,
    /// Serialized trailing meta record; lets `append` persist meta-only
    /// changes (title, draft, updated_at) instead of dropping them.
    saved_meta: Vec<u8>,
    saved_frame: Option<Arc<StoredFrame>>,
}

fn sub_msg_snapshot<M>(map: &HashMap<String, Arc<Vec<M>>>) -> HashMap<String, usize> {
    map.iter().map(|(k, v)| (k.clone(), v.len())).collect()
}

impl SessionLog {
    /// Starts the file over: writes the whole log through a rename, so a crash
    /// mid-write leaves the old one intact, then claims the cwd index and
    /// sweeps pre-jsonl leftovers. The only way to get a usable cursor onto a
    /// file this process did not write: a cursor read back from disk describes
    /// the session that was loaded, never the live one.
    ///
    /// Drops the claim's own cursor, since its file is the one renamed over.
    pub fn rewrite<M, U, T>(
        dir: &Path,
        claim: &SessionClaim,
        session: &Session<M, U, T>,
    ) -> Result<Self, SessionError>
    where
        M: Serialize + DeserializeOwned,
        U: Serialize,
        T: Serialize,
    {
        claim.forget_cursor();
        Self::rewrite_claimed(dir, claim, session)
    }

    /// [`Self::rewrite`] for [`SessionClaim::persist`], which holds the cursor
    /// it is about to replace.
    fn rewrite_claimed<M, U, T>(
        dir: &Path,
        claim: &SessionClaim,
        session: &Session<M, U, T>,
    ) -> Result<Self, SessionError>
    where
        M: Serialize + DeserializeOwned,
        U: Serialize,
        T: Serialize,
    {
        claim.allows(session.id)?;
        let log = Self::write_canonical(dir, session)?;
        update_cwd_index(dir, &session.cwd, session.id)?;
        Ok(log)
    }

    /// [`Self::rewrite`] without claiming the cwd index: migrating a legacy
    /// file on load must not make that session the cwd's latest. Private, so a
    /// claim is the only way in.
    fn write_canonical<M, U, T>(
        dir: &Path,
        session: &Session<M, U, T>,
    ) -> Result<Self, SessionError>
    where
        M: Serialize + DeserializeOwned,
        U: Serialize,
        T: Serialize,
    {
        fs::create_dir_all(dir).map_err(StorageError::from)?;
        let path = jsonl_path(dir, session.id);
        let tmp = path.with_extension("jsonl.tmp");

        let mut tmp_file = File::create(&tmp).map_err(StorageError::from)?;
        write_full_session(&mut tmp_file, session)?;
        tmp_file.sync_data().map_err(StorageError::from)?;
        fs::rename(&tmp, &path).map_err(StorageError::from)?;
        crate::sync_parent_dir(&path);

        if let Err(e) = remove_legacy_files(dir, session.id) {
            warn!(error = %e, "legacy session files remain after rewrite");
        }
        let file = OpenOptions::new()
            .append(true)
            .open(&path)
            .map_err(StorageError::from)?;
        Ok(Self::cursor_from(session, file))
    }

    pub fn session_id(&self) -> ProjectId {
        self.session_id
    }

    /// The claim looks redundant, since a log only comes from [`Self::rewrite`],
    /// which took one. It is here so a log kept after its claim was dropped
    /// cannot append.
    pub fn append<M, U, T>(
        &mut self,
        claim: &SessionClaim,
        session: &Session<M, U, T>,
    ) -> Result<(), SessionError>
    where
        M: Serialize,
        U: Serialize,
        T: Serialize,
    {
        claim.allows(session.id)?;
        self.require_same_id(session)?;
        self.ensure_appendable(session)?;

        let mut buf = Vec::new();
        let mut new_msg_count = self.saved_msg_count;
        let mut new_tool_ids = Vec::new();

        for msg in &session.messages[self.saved_msg_count..] {
            append_record(&mut buf, &LogRecord::<&M, &U, &T>::Msg { d: msg })?;
            new_msg_count += 1;
        }

        for (id, output) in &session.tool_outputs {
            if !self.saved_tool_ids.contains(id) {
                append_record(
                    &mut buf,
                    &LogRecord::<&M, &U, &T>::Out {
                        id: id.clone(),
                        d: output,
                    },
                )?;
                new_tool_ids.push(id.clone());
            }
        }

        let mut new_sub_counts: Vec<(String, usize)> = Vec::new();
        for (sub_id, msgs) in &session.subagent_messages {
            let saved = self.saved_sub_msg_counts.get(sub_id).copied().unwrap_or(0);
            for msg in &msgs[saved..] {
                append_record(
                    &mut buf,
                    &LogRecord::<&M, &U, &T>::SubMsg {
                        sub: sub_id.clone(),
                        d: msg,
                    },
                )?;
            }
            if msgs.len() > saved {
                new_sub_counts.push((sub_id.clone(), msgs.len()));
            }
        }

        let frame_changed = session.frame != self.saved_frame;
        if frame_changed && let Some(frame) = &session.frame {
            append_frame::<M, U, T>(&mut buf, frame)?;
        }

        let meta = meta_record(session)?;
        if buf.is_empty() && meta == self.saved_meta {
            return Ok(());
        }
        buf.extend_from_slice(&meta);

        if let Err(e) = self
            .file
            .write_all(&buf)
            .and_then(|()| self.file.sync_data())
        {
            // A failed write can leave partial bytes; roll back to the last
            // record boundary so the file matches the unadvanced cursors and
            // a retry appends cleanly instead of duplicating records.
            let _ = self.file.set_len(self.saved_len);
            return Err(StorageError::from(e).into());
        }

        self.saved_len += buf.len() as u64;
        self.appends += 1;
        self.saved_msg_count = new_msg_count;
        self.saved_tool_ids.extend(new_tool_ids);
        for (sub_id, count) in new_sub_counts {
            self.saved_sub_msg_counts.insert(sub_id, count);
        }
        self.saved_meta = meta;
        if frame_changed {
            self.saved_frame = session.frame.clone();
        }

        Ok(())
    }

    fn cursor_from<M, U, T>(session: &Session<M, U, T>, file: File) -> Self
    where
        M: Serialize,
        U: Serialize,
        T: Serialize,
    {
        let saved_len = file.metadata().map(|m| m.len()).unwrap_or_default();
        Self {
            session_id: session.id,
            file,
            saved_epoch: session.epoch,
            saved_rewrites: session.rewrites,
            saved_len,
            saved_msg_count: session.messages.len(),
            appends: 0,
            saved_tool_ids: session.tool_outputs.keys().cloned().collect(),
            saved_sub_msg_counts: sub_msg_snapshot(&session.subagent_messages),
            saved_meta: meta_record(session).unwrap_or_default(),
            saved_frame: session.frame.clone(),
        }
    }

    fn require_same_id<M, U, T>(&self, session: &Session<M, U, T>) -> Result<(), SessionError> {
        if session.id != self.session_id {
            return Err(SessionError::IdMismatch {
                log_id: self.session_id,
                given_id: session.id,
            });
        }
        Ok(())
    }

    /// Ok only while every cursor still describes the file, which is what makes
    /// `saved_len` the file length and the rest of the cursors its content, and
    /// while appending is still cheaper than starting the file over.
    fn ensure_appendable<M, U, T>(&self, session: &Session<M, U, T>) -> Result<(), SessionError> {
        let reason = if session.epoch != self.saved_epoch || session.rewrites != self.saved_rewrites
        {
            EPOCH_CHANGED
        } else if self.file.metadata().map_err(StorageError::from)?.len() != self.saved_len {
            FILE_CHANGED_UNDERNEATH
        } else if self.appends >= MAX_APPENDS {
            LOG_BLOATED
        } else if session.frame.is_none() && self.saved_frame.is_some() {
            FRAME_DROPPED
        } else if self.cursor_ahead(session) {
            // Nothing shrinks a session without minting a new epoch, so this
            // should never fire. It stays because the slices in `append` would
            // panic instead of corrupting if it ever does.
            CURSOR_AHEAD
        } else {
            return Ok(());
        };
        Err(SessionError::LogDiverged { reason })
    }

    fn cursor_ahead<M, U, T>(&self, session: &Session<M, U, T>) -> bool {
        self.saved_msg_count > session.messages.len()
            || self
                .saved_tool_ids
                .iter()
                .any(|id| !session.tool_outputs.contains_key(id))
            || self.saved_sub_msg_counts.iter().any(|(sub, &count)| {
                session
                    .subagent_messages
                    .get(sub)
                    .is_none_or(|msgs| count > msgs.len())
            })
    }
}

fn append_frame<M, U, T>(buf: &mut Vec<u8>, frame: &Arc<StoredFrame>) -> Result<(), SessionError>
where
    M: Serialize,
    U: Serialize,
    T: Serialize,
{
    append_record(
        buf,
        &LogRecord::<&M, &U, &T>::Frame {
            d: Arc::clone(frame),
        },
    )
}

fn meta_record<M, U, T>(session: &Session<M, U, T>) -> Result<Vec<u8>, SessionError>
where
    M: Serialize,
    U: Serialize,
    T: Serialize,
{
    let mut buf = Vec::new();
    append_record(
        &mut buf,
        &LogRecord::<&M, &U, &T>::Meta {
            title: session.title.clone(),
            token_usage: &session.token_usage,
            updated_at: session.updated_at,
            subagents: session.subagents.clone(),
            usage_by_spec: session.usage_by_spec.clone(),
            usage_by_model: HashMap::new(),
            meta: session.meta.clone(),
        },
    )?;
    Ok(buf)
}

fn write_full_session<M, U, T>(
    file: &mut File,
    session: &Session<M, U, T>,
) -> Result<(), SessionError>
where
    M: Serialize,
    U: Serialize,
    T: Serialize,
{
    let mut buf = Vec::new();
    append_record(
        &mut buf,
        &LogRecord::<&M, &U, &T>::Header {
            v: LOG_FORMAT_VERSION,
            id: session.id,
            model: session.model.clone(),
            cwd: session.cwd.clone(),
            created_at: session.created_at,
        },
    )?;
    for msg in session.messages.iter() {
        append_record(&mut buf, &LogRecord::<&M, &U, &T>::Msg { d: msg })?;
    }
    for (id, output) in &session.tool_outputs {
        append_record(
            &mut buf,
            &LogRecord::<&M, &U, &T>::Out {
                id: id.clone(),
                d: output,
            },
        )?;
    }
    for (sub_id, msgs) in &session.subagent_messages {
        for msg in msgs.iter() {
            append_record(
                &mut buf,
                &LogRecord::<&M, &U, &T>::SubMsg {
                    sub: sub_id.clone(),
                    d: msg,
                },
            )?;
        }
    }
    if let Some(frame) = &session.frame {
        append_frame::<M, U, T>(&mut buf, frame)?;
    }
    buf.extend_from_slice(&meta_record(session)?);
    file.write_all(&buf).map_err(StorageError::from)?;
    Ok(())
}

fn append_record<R: Serialize>(buf: &mut Vec<u8>, record: &R) -> Result<(), SessionError> {
    serde_json::to_writer(&mut *buf, record).map_err(StorageError::from)?;
    buf.push(b'\n');
    Ok(())
}

/// Tag-only probe used to classify a line that failed the strict `LogRecord`
/// parse: distinguishes a header with a bad id from a genuinely unknown record.
#[derive(Deserialize)]
#[serde(tag = "t", rename_all = "lowercase")]
enum RawTag {
    Header {
        id: String,
    },
    #[serde(other)]
    Other,
}

/// A newer log is refused whole rather than read record by record: the
/// records this build cannot parse would be skipped, and its next rewrite
/// would make that loss permanent.
fn check_log_format(v: u32) -> Result<(), SessionError> {
    if v > LOG_FORMAT_VERSION {
        return Err(SessionError::NewerLogFormat { found: v });
    }
    if v < OLDEST_LOG_FORMAT_VERSION {
        return Err(SessionError::VersionMismatch {
            found: v,
            expected: LOG_FORMAT_VERSION,
        });
    }
    Ok(())
}

/// Rows written before spec keys used to sit next to their `provider/id`
/// twin and split one model's spend across two rows. The old field name is
/// the format marker - every key in it predates spec keys, even when the
/// model id itself contains a slash - so each one gains the session's own
/// provider, the same assumption the per-model cost always made. A spec with
/// no provider half keeps the rows verbatim rather than misattributing them.
fn rekey_bare_usage(
    model: &str,
    spec_rows: &mut HashMap<String, StoredTokenUsage>,
    bare_rows: HashMap<String, StoredTokenUsage>,
) {
    let Some((provider, _)) = model.split_once('/') else {
        spec_rows.extend(bare_rows);
        return;
    };
    for (id, usage) in bare_rows {
        *spec_rows.entry(format!("{provider}/{id}")).or_default() += usage;
    }
}

fn load_jsonl<M, U, T>(data: &[u8], display_path: &str) -> Result<Session<M, U, T>, SessionError>
where
    M: DeserializeOwned,
    U: DeserializeOwned + Default,
    T: DeserializeOwned,
{
    let mut line_count = 0usize;

    let mut id: Option<ProjectId> = None;
    let mut model = String::new();
    let mut cwd = String::new();
    let mut created_at = 0u64;
    let mut messages: Vec<M> = Vec::new();
    let mut tool_outputs = HashMap::new();
    let mut subagent_messages: HashMap<String, Vec<M>> = HashMap::new();
    let mut title = DEFAULT_TITLE.to_string();
    let mut token_usage = U::default();
    let mut updated_at = 0u64;
    let mut subagents = Vec::new();
    let mut usage_by_spec = HashMap::new();
    let mut usage_by_model = HashMap::new();
    let mut meta = SessionMeta::default();
    let mut frame = None;
    let mut got_header = false;

    for line in data.split(|&b| b == b'\n') {
        line_count += 1;
        if line.is_empty() {
            continue;
        }
        let record: LogRecord<M, U, T> = match serde_json::from_slice(line) {
            Ok(r) => r,
            Err(e) => {
                if !got_header
                    && let Ok(RawTag::Header { id: raw_id }) = serde_json::from_slice(line)
                    && let Err(source) = raw_id.parse::<ProjectId>()
                {
                    return Err(SessionError::CorruptHeaderId {
                        path: display_path.to_string(),
                        raw_id,
                        source,
                    });
                }
                warn!(
                    path = display_path,
                    error = %e,
                    line = line_count,
                    "skipping unrecognized JSONL record",
                );
                continue;
            }
        };
        match record {
            LogRecord::Header {
                v,
                id: h_id,
                model: h_model,
                cwd: h_cwd,
                created_at: h_created,
            } => {
                check_log_format(v)?;
                id = Some(h_id);
                model = h_model;
                cwd = h_cwd;
                created_at = h_created;
                got_header = true;
            }
            LogRecord::Msg { d } => messages.push(d),
            LogRecord::Out { id: out_id, d } => {
                tool_outputs.insert(out_id, Arc::new(d));
            }
            LogRecord::SubMsg { sub, d } => {
                subagent_messages.entry(sub).or_default().push(d);
            }
            LogRecord::Frame { d } => frame = Some(d),
            LogRecord::Meta {
                title: m_title,
                token_usage: m_usage,
                updated_at: m_updated,
                subagents: m_subagents,
                usage_by_spec: m_usage_by_spec,
                usage_by_model: m_usage_by_model,
                meta: m_meta,
            } => {
                title = m_title;
                token_usage = m_usage;
                updated_at = m_updated;
                subagents = m_subagents;
                usage_by_spec = m_usage_by_spec;
                usage_by_model = m_usage_by_model;
                meta = m_meta;
            }
        }
    }

    // Not `NotFound`: the file is there and this is the user's only copy of
    // whatever is in it. A caller that creates a session when nothing was ever
    // written must not take this for an empty slot.
    let id = id.ok_or_else(|| SessionError::MissingHeader {
        path: display_path.to_string(),
    })?;

    rekey_bare_usage(&model, &mut usage_by_spec, usage_by_model);

    Ok(Session {
        version: SESSION_VERSION,
        id,
        title,
        cwd,
        model,
        messages: Arc::new(messages),
        token_usage,
        tool_outputs,
        subagent_messages: subagent_messages
            .into_iter()
            .map(|(id, msgs)| (id, Arc::new(msgs)))
            .collect(),
        subagents,
        usage_by_spec,
        meta,
        frame,
        created_at,
        updated_at,
        revision: 0,
        content_revision: 0,
        epoch: next_epoch(),
        rewrites: 0,
    })
}

// -- CWD index --

fn load_cwd_index(dir: &Path) -> HashMap<String, String> {
    fs::read(dir.join(CWD_INDEX_FILE))
        .ok()
        .and_then(|data| serde_json::from_slice(&data).ok())
        .unwrap_or_default()
}

/// The directories sessions were recorded in, most recently used first and at
/// most `limit` of them.
///
/// The index is append only and the caller pays filesystem work per entry, so
/// a limit is what keeps a long history off a startup path. Order comes from
/// the session id, which is a UUIDv7 and carries the time it was made, so a
/// history over the limit keeps the directories somebody still works in. A
/// legacy v4 id has no time in it and sorts last.
///
/// Keys go through `canonical_key`, because the index holds whatever string a
/// session was saved with while callers compare against canonicalized paths: a
/// symlinked home would otherwise hide a folder's own history from it. A key
/// that is not valid UTF-8 is dropped, because the callers store what they get
/// back as text and a lossy path must never stand in for a real one.
pub(crate) fn recorded_cwds(sessions_dir: &Path, limit: usize) -> Vec<String> {
    let mut entries: Vec<(Option<(u64, u32)>, String)> = load_cwd_index(sessions_dir)
        .into_iter()
        .map(|(cwd, session_id)| (session_time(&session_id), cwd))
        .collect();
    entries.sort_unstable_by(|left, right| right.0.cmp(&left.0).then_with(|| left.1.cmp(&right.1)));
    entries.truncate(limit);
    entries
        .into_iter()
        .filter_map(|(_, cwd)| canonical_key(Path::new(&cwd)).to_str().map(str::to_owned))
        .collect()
}

/// The newest session for `cwd`, settled from the index and headers so no
/// transcript is parsed before the caller has claimed the right to write it.
fn latest_id_in(cwd: &str, dir: &Path) -> Result<Option<ProjectId>, SessionError> {
    let cached = load_cwd_index(dir)
        .remove(cwd)
        .and_then(|s| match s.parse::<ProjectId>() {
            Ok(id) => Some(id),
            Err(e) => {
                warn!(error = %e, cwd, "indexed session id unparseable; rescanning");
                None
            }
        });
    if let Some(id) = cached {
        match locate_session_file(dir, id).is_some() {
            true => return Ok(Some(id)),
            false => warn!(cwd, session_id = %id, "indexed session missing on disk; rescanning"),
        }
    }

    Ok(scan_headers(Some(cwd), dir)?
        .into_iter()
        .max_by_key(|s| s.updated_at)
        .map(|s| s.id))
}

fn session_time(session_id: &str) -> Option<(u64, u32)> {
    let id: ProjectId = session_id.parse().ok()?;
    Some(Uuid::from_bytes(*id.as_bytes()).get_timestamp()?.to_unix())
}

fn update_cwd_index(dir: &Path, cwd: &str, session_id: ProjectId) -> Result<(), StorageError> {
    let mut index = load_cwd_index(dir);
    let id_str = session_id.to_string();
    if index.get(cwd).is_some_and(|v| *v == id_str) {
        return Ok(());
    }
    index.insert(cwd.to_string(), id_str);
    atomic_write(&dir.join(CWD_INDEX_FILE), &serde_json::to_vec(&index)?)
}

fn jsonl_path(dir: &Path, id: ProjectId) -> PathBuf {
    dir.join(format!("{id}.jsonl"))
}

fn is_jsonl(path: &Path) -> bool {
    path.extension().is_some_and(|e| e == "jsonl")
}

fn remove_legacy_files(dir: &Path, id: ProjectId) -> Result<bool, SessionError> {
    let mut removed = false;
    for legacy in find_legacy_files(dir, id) {
        removed |= try_remove(&legacy)?;
    }
    Ok(removed)
}

/// Moving a legacy-named file to its canonical name is a write like any other,
/// so it needs a claim. A plain read has none to lend and takes its own. A
/// session another process owns is left for that process to migrate.
fn migrate_legacy<M, U, T>(dir: &Path, session: &Session<M, U, T>, held: Option<&SessionClaim>)
where
    M: Serialize + DeserializeOwned,
    U: Serialize,
    T: Serialize,
{
    let claim = match held {
        Some(claim) => claim.clone(),
        None => match SessionClaim::acquire_in(session.id, dir) {
            Ok(claim) => claim,
            Err(e) => {
                info!(error = %e, session_id = %session.id, "legacy session left for its writer to migrate");
                return;
            }
        },
    };
    if let Err(e) = claim
        .allows(session.id)
        .and_then(|()| SessionLog::write_canonical(dir, session).map(drop))
    {
        warn!(error = %e, "failed migrate to canonical jsonl; keeping legacy file");
    }
}

fn try_remove(path: &Path) -> Result<bool, StorageError> {
    match fs::remove_file(path) {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e.into()),
    }
}

fn remove_from_cwd_index(dir: &Path, session_id: ProjectId) -> Result<(), StorageError> {
    let mut index = load_cwd_index(dir);
    let before = index.len();
    index.retain(|_, v| v.parse::<ProjectId>() != Ok(session_id));
    if index.len() != before {
        atomic_write(&dir.join(CWD_INDEX_FILE), &serde_json::to_vec(&index)?)?;
    }
    Ok(())
}

// -- Header scanning for session list --

#[derive(Deserialize)]
struct JsonlHeader {
    v: u32,
    id: ProjectId,
    cwd: String,
    #[serde(default)]
    created_at: u64,
}

#[derive(Deserialize)]
#[serde(tag = "t", rename_all = "snake_case")]
enum ScanRecord {
    Meta {
        title: String,
        updated_at: u64,
    },
    #[serde(other)]
    Other,
}

/// Cached scan result for one session file, keyed by file name and validated
/// by (size, mtime): stale entries are rescanned, deleted files pruned.
/// `header: None` marks files that failed to scan (wrong version, foreign
/// format), so they are not re-read on every list either.
#[derive(Serialize, Deserialize)]
struct ScanCacheEntry {
    size: u64,
    mtime_ms: u64,
    header: Option<ScannedHeader>,
}

#[derive(Serialize, Deserialize)]
struct ScannedHeader {
    id: ProjectId,
    cwd: String,
    title: String,
    updated_at: u64,
}

type ScanCache = HashMap<String, ScanCacheEntry>;

fn load_scan_cache(dir: &Path) -> ScanCache {
    fs::read(dir.join(SCAN_CACHE_FILE))
        .ok()
        .and_then(|data| serde_json::from_slice(&data).ok())
        .unwrap_or_default()
}

fn file_signature(path: &Path) -> Option<(u64, u64)> {
    let meta = fs::metadata(path).ok()?;
    let mtime_ms = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_millis() as u64)?;
    Some((meta.len(), mtime_ms))
}

fn scan_headers(cwd: Option<&str>, dir: &Path) -> Result<Vec<SessionSummary>, StorageError> {
    let mut cache = load_scan_cache(dir);
    let mut fresh = ScanCache::new();
    let mut dirty = false;
    let mut out = Vec::new();
    for path in session_entries(dir)? {
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let Some((size, mtime_ms)) = file_signature(&path) else {
            continue;
        };
        let entry = match cache.remove(name) {
            Some(e) if e.size == size && e.mtime_ms == mtime_ms => e,
            _ => {
                dirty = true;
                ScanCacheEntry {
                    size,
                    mtime_ms,
                    header: scan_jsonl_header(&path),
                }
            }
        };
        if let Some(h) = &entry.header
            && cwd.is_none_or(|c| h.cwd == c)
        {
            out.push(SessionSummary {
                id: h.id,
                title: normalize_title(&h.title),
                cwd: h.cwd.clone(),
                updated_at: h.updated_at,
            });
        }
        fresh.insert(name.to_owned(), entry);
    }
    // Leftover cache entries belong to deleted files; rewriting prunes them.
    if (dirty || !cache.is_empty())
        && let Ok(data) = serde_json::to_vec(&fresh)
        && let Err(e) = atomic_write(&dir.join(SCAN_CACHE_FILE), &data)
    {
        warn!(error = %e, "failed to write session scan cache");
    }
    Ok(out)
}

const TAIL_BUF: u64 = 4096;

fn scan_jsonl_header(path: &Path) -> Option<ScannedHeader> {
    let mut file = File::open(path).ok()?;
    let header: JsonlHeader = {
        let mut reader = BufReader::new(&file);
        let mut line = String::new();
        reader.read_line(&mut line).ok()?;
        serde_json::from_str(line.trim_end()).ok()?
    };
    check_log_format(header.v).ok()?;

    let (title, updated_at) =
        read_last_meta(&mut file).unwrap_or_else(|| (DEFAULT_TITLE.to_string(), 0));

    Some(ScannedHeader {
        id: header.id,
        cwd: header.cwd,
        title,
        updated_at,
    })
}

fn read_last_meta(file: &mut File) -> Option<(String, u64)> {
    let len = file.seek(SeekFrom::End(0)).ok()?;
    let mut tail = TAIL_BUF.min(len);
    loop {
        file.seek(SeekFrom::End(-(tail as i64))).ok()?;
        let mut buf = vec![0u8; tail as usize];
        file.read_exact(&mut buf).ok()?;

        let content = buf.strip_suffix(b"\n").unwrap_or(&buf);
        if let Some(nl) = content.iter().rposition(|&b| b == b'\n') {
            let last_line = &content[nl + 1..];
            if let Ok(ScanRecord::Meta { title, updated_at }) = serde_json::from_slice(last_line) {
                return Some((title, updated_at));
            }
            return None;
        }

        if tail >= len {
            return None;
        }
        tail = (tail * 2).min(len);
    }
}

fn session_entries(dir: &Path) -> Result<Vec<PathBuf>, StorageError> {
    Ok(fs::read_dir(dir)?
        .map(|e| e.map(|e| e.path()))
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        .filter(|p| is_jsonl(p))
        .collect())
}

fn find_legacy_files(dir: &Path, id: ProjectId) -> Vec<PathBuf> {
    let canonical = id.to_string();
    session_entries(dir)
        .unwrap_or_default()
        .into_iter()
        .filter(|p| {
            p.file_stem()
                .and_then(|s| s.to_str())
                .is_some_and(|s| s != canonical && s.parse::<ProjectId>() == Ok(id))
        })
        .collect()
}

fn locate_session_file(dir: &Path, id: ProjectId) -> Option<PathBuf> {
    let path = jsonl_path(dir, id);
    if path.exists() {
        return Some(path);
    }
    find_legacy_files(dir, id).into_iter().next()
}

fn load_session_at<M, U, T>(path: &Path) -> Result<Session<M, U, T>, SessionError>
where
    M: DeserializeOwned,
    U: DeserializeOwned + Default,
    T: DeserializeOwned,
{
    let data = fs::read(path).map_err(StorageError::from)?;
    let _intern = crate::intern::Scope::enter();
    let mut session: Session<M, U, T> = load_jsonl(&data, &path.display().to_string())?;
    session.title = normalize_title(&session.title);
    Ok(session)
}

// -- Session impl --

impl<M, U, T> Session<M, U, T>
where
    M: Serialize + DeserializeOwned + TitleSource + Clone,
    U: Serialize + DeserializeOwned + Default,
    T: Serialize + DeserializeOwned,
{
    pub fn new(model: &str, cwd: &str) -> Self {
        let now = now_epoch();
        Self {
            version: SESSION_VERSION,
            id: ProjectId::generate(),
            title: DEFAULT_TITLE.into(),
            cwd: cwd.into(),
            model: model.into(),
            messages: Arc::default(),
            token_usage: U::default(),
            tool_outputs: HashMap::new(),
            subagent_messages: HashMap::new(),
            subagents: Vec::new(),
            usage_by_spec: HashMap::new(),
            meta: SessionMeta {
                mode: Some(StoredMode::Build),
                ..Default::default()
            },
            frame: None,
            created_at: now,
            updated_at: now,
            revision: 0,
            content_revision: 0,
            epoch: next_epoch(),
            rewrites: 0,
        }
    }

    pub fn messages(&self) -> &[M] {
        &self.messages
    }

    /// The transcript itself rather than a copy, for a reader that keeps it
    /// past the borrow.
    pub fn shared_messages(&self) -> &Arc<Vec<M>> {
        &self.messages
    }

    pub fn take_messages(self) -> Vec<M> {
        Arc::unwrap_or_clone(self.messages)
    }

    /// Takes the transcript and leaves the session empty. It is for a caller
    /// that runs on the messages and later writes back into the session, which
    /// would otherwise have to copy every message to hold both.
    pub fn drain_messages(&mut self) -> Vec<M> {
        Arc::unwrap_or_clone(std::mem::take(&mut self.messages))
    }

    pub fn tool_outputs(&self) -> &HashMap<String, Arc<T>> {
        &self.tool_outputs
    }

    pub fn frame(&self) -> Option<&Arc<StoredFrame>> {
        self.frame.as_ref()
    }

    /// For owners that write whole transcripts instead of mirroring a
    /// [`HistorySnapshot`].
    pub fn set_frame(&mut self, frame: Option<Arc<StoredFrame>>) {
        if self.frame == frame {
            return;
        }
        self.frame = frame;
        self.touch();
    }

    pub fn subagent_messages(&self) -> &HashMap<String, Arc<Vec<M>>> {
        &self.subagent_messages
    }

    pub fn revision(&self) -> u64 {
        self.revision
    }

    pub fn content_revision(&self) -> u64 {
        self.content_revision
    }

    fn touch(&mut self) {
        self.content_revision += 1;
        self.touch_soft();
    }

    /// Only UI state moved, so the write can wait for company. Everything a
    /// crash would lose for good goes through `touch`, which is the default a
    /// new mutator gets by not thinking about it.
    fn touch_soft(&mut self) {
        self.updated_at = now_epoch();
        self.revision += 1;
    }

    /// Puts `updated_at` back to a stamp a mutation just moved. A `/reload`
    /// checkpoint saves what the tab holds without making the session look
    /// freshly used, so the picker keeps the age it had before the reload.
    /// Revisions stay as the mutation left them: the write is still owed.
    pub fn restore_updated_at(&mut self, updated_at: u64) {
        self.updated_at = updated_at;
    }

    /// Every append cursor into the log is void from here on. Counted in
    /// `rewrites`, which snapshot adoption never touches, so a same-frame
    /// `set_history` cannot erase the void before the writer sees it.
    fn rewrite(&mut self) {
        self.rewrites += 1;
        self.touch();
    }

    /// [`Self::rewrite`] for local changes to `messages`: they also leave the
    /// producer's run, so the epoch is minted fresh. Once this state is
    /// saved, re-adopting a stale run snapshot keeps diverging instead of
    /// splicing its tail onto a rewound log.
    fn rewrite_messages(&mut self) {
        self.epoch = next_epoch();
        self.rewrite();
    }

    /// This transcript as a session of its own, under a new id and in the
    /// directory the forking run works in, so `--continue` there finds the fork
    /// and the original keeps its own place in the index.
    ///
    /// Everything the transcript needs to render travels along, tool outputs
    /// and subagent histories included. Spending does not: the fork is billed
    /// for the turns it runs, and counting the original's again would bill them
    /// twice. The epoch is minted fresh because no append cursor into the file
    /// this was read from says anything about the new one.
    ///
    /// The fork runs beside the original, so nothing the original still owns
    /// can be shared. Queued prompts stay behind, or both would run them. The
    /// plan is copied into a file of its own, or planning in one would write
    /// over the other's.
    pub fn fork(mut self, id: ProjectId, cwd: &str, storage: &StateDir) -> Result<Self, StorageError> {
        self.meta.queued_messages.clear();
        if let Some(plan_path) = &mut self.meta.plan_path {
            let own_path = plans::new_plan_path(storage)?;
            // A plan mode session that has not written its plan yet has no file.
            if let Err(e) = fs::copy(&*plan_path, &own_path)
                && e.kind() != ErrorKind::NotFound
            {
                return Err(e.into());
            }
            *plan_path = own_path.to_string_lossy().into_owned();
        }
        self.id = id;
        self.cwd = cwd.into();
        self.token_usage = U::default();
        self.usage_by_spec.clear();
        self.created_at = now_epoch();
        self.rewrite_messages();
        Ok(self)
    }

    pub fn push_message(&mut self, msg: M) {
        Arc::make_mut(&mut self.messages).push(msg);
        self.touch();
    }

    pub fn replace_messages(&mut self, messages: Vec<M>)
    where
        M: PartialEq,
    {
        self.messages = Arc::new(messages);
        self.rewrite_messages();
    }

    pub fn truncate_messages(&mut self, len: usize) {
        if len >= self.messages.len() {
            return;
        }
        Arc::make_mut(&mut self.messages).truncate(len);
        self.rewrite_messages();
    }

    /// Adopting a producer's snapshot inherits its run token, so the log's
    /// cursors survive exactly when the snapshot was an append.
    fn set_history(&mut self, snapshot: &HistorySnapshot<M>)
    where
        M: PartialEq,
    {
        self.messages = Arc::clone(&snapshot.messages);
        self.frame = snapshot.frame.clone();
        self.epoch = snapshot.epoch;
        self.touch();
    }

    /// Applies everything the owner mirrors from live state. It takes an `Arc`
    /// and checks for a real change first because `Arc::make_mut` deep-copies
    /// the whole session while the writer still holds the last snapshot, and an
    /// idle session should not pay for that every frame.
    pub fn checkpoint(
        this: &mut Arc<Self>,
        history: Option<&HistorySnapshot<M>>,
        meta: SessionMeta,
        token_usage: U,
        tool_ids: impl Fn(&M) -> Vec<String>,
    ) where
        M: Clone + PartialEq,
        U: PartialEq + Clone,
        T: Clone,
    {
        let history = history.filter(|h| {
            !Arc::ptr_eq(&this.messages, &h.messages)
                || this.frame.as_ref().map(Arc::as_ptr) != h.frame.as_ref().map(Arc::as_ptr)
        });
        if history.is_none() && this.meta == meta && this.token_usage == token_usage {
            return;
        }
        let dropped = history
            .map(|h| this.dropped_tool_ids(&h.messages, &tool_ids))
            .unwrap_or_default();
        let session = Arc::make_mut(this);
        if let Some(snapshot) = history {
            session.set_history(snapshot);
            // Compaction drops turns from the snapshot, so the state they
            // held goes with them. Only those ids are pruned: a run beside
            // the chat is not in the transcript yet and must survive the
            // appends its parent keeps projectng.
            session.drop_tool_state_of(&dropped, tool_ids);
            // The title comes from the messages, so it goes stale exactly when
            // they move.
            session.update_title_if_default(snapshot.title_source.as_deref());
        }
        session.set_meta(meta);
        session.set_token_usage(token_usage);
    }

    /// A change under an existing id is not expressible as an append, so it
    /// voids the cursors; a new id is a pure append.
    pub fn insert_tool_output(&mut self, id: String, output: Arc<T>) {
        if self.tool_outputs.insert(id, output).is_some() {
            self.rewrite();
        } else {
            self.touch();
        }
    }

    /// A transcript that only grew is appended like the main log. A plugin
    /// task hands its whole history over after every prompt, so without this
    /// each prompt would rewrite the session file. Anything else (a
    /// compaction, a rewritten turn) still starts the file over, and a
    /// replacement drops the outputs only the replaced copy used, the way a
    /// compaction of the main log drops the state of its dropped turns.
    pub fn set_subagent_messages(
        &mut self,
        id: String,
        msgs: Vec<M>,
        tool_ids: impl Fn(&M) -> Vec<String>,
    ) where
        M: PartialEq,
    {
        let grew = match self.subagent_messages.get(&id) {
            Some(old) if msgs.starts_with(old) => {
                if msgs.len() == old.len() {
                    return;
                }
                true
            }
            Some(old) => {
                // A subagent that compacted leaves its internal tool ids
                // behind, and nothing else ever reads a replaced transcript,
                // so their outputs go now.
                let stale = Self::lost_ids(old, &msgs, &tool_ids);
                self.tool_outputs.retain(|id, _| !stale.contains(id));
                false
            }
            None => true,
        };
        self.subagent_messages.insert(id, Arc::new(msgs));
        if grew { self.touch() } else { self.rewrite() }
    }

    fn set_token_usage(&mut self, usage: U)
    where
        U: PartialEq,
    {
        if self.token_usage == usage {
            return;
        }
        self.token_usage = usage;
        self.touch();
    }

    fn set_meta(&mut self, meta: SessionMeta) {
        if self.meta == meta {
            return;
        }
        self.meta = meta;
        self.touch_soft();
    }

    pub fn subagents(&self) -> &[StoredSubagent] {
        &self.subagents
    }

    pub fn set_subagents(&mut self, subagents: Vec<StoredSubagent>) {
        if self.subagents == subagents {
            return;
        }
        self.subagents = subagents;
        self.touch();
    }

    /// An append cannot take a transcript back out of the log, so this is a
    /// rewrite. The subagent's tool outputs live in the shared map and are
    /// most of its weight, so they go too.
    pub fn remove_subagent(&mut self, id: &str, tool_ids: impl Fn(&M) -> Vec<String>) {
        let removed = self.subagent_messages.remove(id);
        if let Some(msgs) = &removed {
            let stale: HashSet<String> = msgs.iter().flat_map(&tool_ids).collect();
            self.tool_outputs
                .retain(|tool_id, _| !stale.contains(tool_id));
        }
        let len = self.subagents.len();
        self.subagents.retain(|sa| sa.tool_use_id != id);
        if removed.is_some() || self.subagents.len() != len {
            self.rewrite();
        }
    }

    /// The tool ids `new` loses against `old`.
    fn lost_ids(old: &[M], new: &[M], tool_ids: &impl Fn(&M) -> Vec<String>) -> HashSet<String> {
        let kept: HashSet<String> = new.iter().flat_map(tool_ids).collect();
        old.iter()
            .flat_map(tool_ids)
            .filter(|id| !kept.contains(id))
            .collect()
    }

    /// The tool ids the turns behind `new` lose against this log. A pure
    /// append loses none, so only a compaction or a rewritten log ever
    /// yields a non-empty set.
    fn dropped_tool_ids(&self, new: &[M], tool_ids: impl Fn(&M) -> Vec<String>) -> HashSet<String> {
        Self::lost_ids(&self.messages, new, &tool_ids)
    }

    /// Drops the state the given calls held the way [`Self::remove_subagent`]
    /// does for one: their transcripts, the tool state those transcripts
    /// referenced, and their own outputs. Only ids that left the log are in
    /// scope, so runs living beside the chat (a task moved to the background,
    /// a plugin run whose transcript arrives when its prompt ends) keep their
    /// state while they are live. Does not touch the cursors; the caller's
    /// log replacement already voided them when it matters.
    fn drop_tool_state_of(
        &mut self,
        dropped: &HashSet<String>,
        tool_ids: impl Fn(&M) -> Vec<String>,
    ) {
        if dropped.is_empty() {
            return;
        }
        let mut stale = dropped.clone();
        for id in dropped {
            if let Some(msgs) = self.subagent_messages.remove(id) {
                stale.extend(msgs.iter().flat_map(&tool_ids));
            }
        }
        self.subagents
            .retain(|sa| !dropped.contains(&sa.tool_use_id));
        self.tool_outputs.retain(|id, _| !stale.contains(id));
    }

    pub fn usage_by_spec(&self) -> &HashMap<String, StoredTokenUsage> {
        &self.usage_by_spec
    }

    /// For mutation by callers that need direct access;
    /// every other write goes through [`Self::add_model_usage`].
    pub fn usage_by_spec_mut(&mut self) -> &mut HashMap<String, StoredTokenUsage> {
        self.touch();
        &mut self.usage_by_spec
    }

    pub fn set_title(&mut self, title: String) {
        if self.title == title {
            return;
        }
        self.title = title;
        self.touch();
    }

    /// Header field: appends never rewrite the header, so the change voids
    /// the cursors to force a full rewrite.
    pub fn set_cwd(&mut self, cwd: String) {
        if self.cwd == cwd {
            return;
        }
        self.cwd = cwd;
        self.rewrite();
    }

    /// Header field, see [`Self::set_cwd`].
    pub fn set_model(&mut self, model: String) {
        if self.model == model {
            return;
        }
        self.model = model;
        self.rewrite();
    }

    pub fn add_model_usage(&mut self, model: &str, provider: &str, usage: StoredTokenUsage) {
        let key = if provider.is_empty() {
            model.to_owned()
        } else {
            format!("{provider}/{model}")
        };
        *self.usage_by_spec.entry(key).or_default() += usage;
        self.touch();
    }

    /// After `messages` loses turns (rewind), state keyed by tool_use_id can
    /// point at calls that no longer exist. On restore that shows up as ghost
    /// subagent tabs and leaked tool outputs, so this drops everything not
    /// reachable from `messages`. A plugin task is never reachable from them:
    /// its plugin runs it beside the chat, so a rewind leaves it alone.
    ///
    /// If you add another field keyed by tool_use_id, prune it here too.
    pub fn prune_orphans(&mut self, tool_ids: impl Fn(&M) -> Vec<String>) {
        let mut kept: HashSet<String> = self.messages.iter().flat_map(&tool_ids).collect();
        kept.extend(
            self.subagents
                .iter()
                .filter(|sa| sa.plugin.is_some())
                .map(|sa| sa.tool_use_id.clone()),
        );
        self.subagent_messages.retain(|id, _| kept.contains(id));
        self.subagents.retain(|sa| kept.contains(&sa.tool_use_id));

        let live: HashSet<String> = self
            .subagent_messages
            .values()
            .flat_map(|msgs| msgs.iter())
            .flat_map(&tool_ids)
            .chain(kept)
            .collect();
        self.tool_outputs.retain(|id, _| live.contains(id));
        self.rewrite();
    }

    pub fn save(&mut self, claim: &SessionClaim, dir: &StateDir) -> Result<(), SessionError> {
        let sessions_dir = dir.ensure_subdir(SESSIONS_DIR)?;
        self.save_to(claim, &sessions_dir)
    }

    pub fn save_to(&mut self, claim: &SessionClaim, dir: &Path) -> Result<(), SessionError> {
        self.updated_at = now_epoch();
        SessionLog::rewrite(dir, claim, self)?;
        Ok(())
    }

    pub fn load(id: ProjectId, dir: &StateDir) -> Result<Self, SessionError> {
        let sessions_dir = dir.ensure_subdir(SESSIONS_DIR)?;
        Self::load_from(id, &sessions_dir)
    }

    /// Whether the id names a session on disk, without paying to parse it. A
    /// file that exists but no longer loads still answers `true`, because the
    /// question callers ask is "would writing here destroy something". Asking
    /// must not create the directory it looks in, so this is the one entry
    /// point that joins the path instead of ensuring it.
    pub fn exists(id: ProjectId, dir: &StateDir) -> bool {
        locate_session_file(&dir.path().join(SESSIONS_DIR), id).is_some()
    }

    /// When the session began, from its header record alone. `None` when the
    /// file is missing or its header no longer parses.
    pub fn started_at(id: ProjectId, dir: &StateDir) -> Option<u64> {
        Self::started_at_in(id, &dir.path().join(SESSIONS_DIR))
    }

    pub fn started_at_in(id: ProjectId, dir: &Path) -> Option<u64> {
        let path = locate_session_file(dir, id)?;
        let mut file = File::open(path).ok()?;
        let mut line = String::new();
        BufReader::new(&mut file).read_line(&mut line).ok()?;
        let header: JsonlHeader = serde_json::from_str(line.trim_end()).ok()?;
        Some(header.created_at)
    }

    pub fn load_from(id: ProjectId, dir: &Path) -> Result<Self, SessionError> {
        Self::read_from(id, dir, None)
    }

    /// Reads a session this process means to write, lock first. Reading first
    /// leaves a window for someone to replace the transcript before the claim.
    /// It also means a conflict shows up before the user has typed anything.
    pub fn claim_and_load(
        id: ProjectId,
        dir: &StateDir,
    ) -> Result<(Self, SessionClaim), SessionError> {
        Self::claim_and_load_from(id, &dir.ensure_subdir(SESSIONS_DIR)?)
    }

    pub fn claim_and_load_from(
        id: ProjectId,
        dir: &Path,
    ) -> Result<(Self, SessionClaim), SessionError> {
        let claim = SessionClaim::acquire_in(id, dir)?;
        let session = Self::read_from(id, dir, Some(&claim))?;
        Ok((session, claim))
    }

    /// Rereads a session under a claim this process already holds. Claiming
    /// again would conflict with ourselves, and letting go first would let
    /// another process in.
    pub fn load_claimed(claim: &SessionClaim, dir: &StateDir) -> Result<Self, SessionError> {
        Self::read_from(claim.id(), &dir.ensure_subdir(SESSIONS_DIR)?, Some(claim))
    }

    /// A held claim is passed down so a legacy migration, which is a write,
    /// does not try to take a lock this process already has.
    fn read_from(
        id: ProjectId,
        dir: &Path,
        claim: Option<&SessionClaim>,
    ) -> Result<Self, SessionError> {
        let Some(path) = locate_session_file(dir, id) else {
            return Err(StorageError::NotFound(id.to_string()).into());
        };
        let session = load_session_at::<M, U, T>(&path)?;
        if path != jsonl_path(dir, id) {
            migrate_legacy(dir, &session, claim);
        }
        Ok(session)
    }

    pub fn list(cwd: &str, dir: &StateDir) -> Result<Vec<SessionSummary>, SessionError> {
        let sessions_dir = dir.ensure_subdir(SESSIONS_DIR)?;
        Self::list_in(cwd, &sessions_dir)
    }

    pub fn list_in(cwd: &str, dir: &Path) -> Result<Vec<SessionSummary>, SessionError> {
        let mut summaries = scan_headers(Some(cwd), dir)?;
        summaries.sort_unstable_by_key(|s| Reverse(s.updated_at));
        Ok(summaries)
    }

    pub fn list_all(dir: &StateDir) -> Result<Vec<SessionSummary>, SessionError> {
        let sessions_dir = dir.ensure_subdir(SESSIONS_DIR)?;
        Self::list_all_in(&sessions_dir)
    }

    pub fn list_all_in(dir: &Path) -> Result<Vec<SessionSummary>, SessionError> {
        let mut summaries = scan_headers(None, dir)?;
        summaries.sort_unstable_by_key(|s| Reverse(s.updated_at));
        Ok(summaries)
    }

    /// What `--continue` resolves to. The id comes from headers alone, so the
    /// transcript is only parsed under the lock.
    pub fn claim_latest(
        cwd: &str,
        dir: &StateDir,
    ) -> Result<Option<(Self, SessionClaim)>, SessionError> {
        Self::claim_latest_in(cwd, &dir.ensure_subdir(SESSIONS_DIR)?)
    }

    pub fn claim_latest_in(
        cwd: &str,
        dir: &Path,
    ) -> Result<Option<(Self, SessionClaim)>, SessionError> {
        let Some(id) = latest_id_in(cwd, dir)? else {
            return Ok(None);
        };
        Self::claim_and_load_from(id, dir).map(Some)
    }

    /// The session `--continue` points at, claiming nothing. For a run that
    /// writes somewhere else and only needs to know what to copy.
    pub fn latest_id(cwd: &str, dir: &StateDir) -> Result<Option<ProjectId>, SessionError> {
        latest_id_in(cwd, &dir.ensure_subdir(SESSIONS_DIR)?)
    }

    /// Reads a session another process may be writing, to copy it. Takes no
    /// lock and never writes: a legacy file stays for its owner to migrate, and
    /// a torn last line is dropped in memory like on any load.
    pub fn read_only(id: ProjectId, dir: &StateDir) -> Result<Self, SessionError> {
        Self::read_only_from(id, &dir.path().join(SESSIONS_DIR))
    }

    pub fn read_only_from(id: ProjectId, dir: &Path) -> Result<Self, SessionError> {
        let path =
            locate_session_file(dir, id).ok_or_else(|| StorageError::NotFound(id.to_string()))?;
        load_session_at(&path)
    }

    /// `typed` stands in for the first message's text, which may hold a
    /// layer's rewrite of what the user typed.
    pub fn update_title_if_default(&mut self, typed: Option<&str>) {
        if self.title == DEFAULT_TITLE {
            let title = title_from(
                typed.or_else(|| self.messages.iter().find_map(|m| m.first_user_text())),
            );
            self.set_title(title);
        }
    }

    pub fn delete(claim: &SessionClaim, dir: &StateDir) -> Result<(), SessionError> {
        let sessions_dir = dir.ensure_subdir(SESSIONS_DIR)?;
        Self::delete_from(claim, &sessions_dir)?;
        // Bash logs moved under data/<id>. Sweep the old location too.
        let task_logs = session_task_logs_dir(dir.path(), claim.id());
        if let Err(e) = fs::remove_dir_all(&task_logs)
            && e.kind() != ErrorKind::NotFound
        {
            warn!(error = %e, session_id = %claim.id(), "task logs remain after delete");
        }
        Ok(())
    }

    pub fn delete_from(claim: &SessionClaim, dir: &Path) -> Result<(), SessionError> {
        let id = claim.id();
        // The lock file stays. Another holder of this claim may still write the
        // id, and the last one to let go removes it.
        claim.forget_cursor();
        let mut removed = try_remove(&jsonl_path(dir, id))?;
        removed |= remove_legacy_files(dir, id)?;
        // Backups and plugin data, not the session: failing to sweep them
        // must not fail a delete whose log is already gone, and their
        // presence alone does not make a session exist.
        // Plugin data, not the session: failing to sweep it must not fail a
        // delete whose log is already gone.
        if let Err(e) = fs::remove_dir_all(dir.join(DATA_DIR).join(id.to_string()))
            && e.kind() != ErrorKind::NotFound
        {
            warn!(error = %e, dir = DATA_DIR, session_id = %id, "session files remain after delete");
        }
        if !removed {
            return Err(StorageError::NotFound(id.to_string()).into());
        }
        remove_from_cwd_index(dir, id)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, PartialEq, Serialize, Deserialize)]
    struct TestMsg {
        text: String,
    }

    impl TitleSource for TestMsg {
        fn first_user_text(&self) -> Option<&str> {
            Some(&self.text)
        }
    }

    /// A checkpoint that only moves meta must still be able to land without
    /// re-stamping `updated_at`: that is what a `/reload` checkpoint does,
    /// and the picker reads the stamp as last-used.
    #[test]
    fn restored_stamp_survives_a_meta_only_persist() {
        let dir =
            std::env::temp_dir().join(format!("theodore-sessions-test-{}", ProjectId::generate()));
        let storage = StateDir::from_path(dir.clone());
        let claim = SessionClaim::fresh(&storage);
        let mut session = Session::<TestMsg, u32, String>::new("model", "/cwd");
        session.id = claim.id();
        session.updated_at = 1_000_000;
        claim.persist(&session).expect("initial persist");

        let mut arc = Arc::new(session);
        let meta = SessionMeta {
            context_size: 42,
            ..Default::default()
        };
        Session::checkpoint(&mut arc, None, meta, 0, |_| Vec::new());
        assert_ne!(
            arc.updated_at, 1_000_000,
            "the meta change alone moved the stamp"
        );
        Arc::make_mut(&mut arc).restore_updated_at(1_000_000);
        claim.persist(&*arc).expect("meta-only persist");

        let loaded =
            Session::<TestMsg, u32, String>::load(claim.id(), &storage).expect("reload session");
        assert_eq!(loaded.updated_at, 1_000_000);
        assert_eq!(loaded.meta.context_size, 42);
        let _ = fs::remove_dir_all(&dir);
    }
}
