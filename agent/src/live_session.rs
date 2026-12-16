use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, PoisonError, Weak};

use arc_swap::ArcSwap;
use config::ModelPolicy;
use providers::{Message, RequestOptions, TaskAnswer, TaskEnd, TaskSettled, Timeouts};
use storage::id::{ProjectId, SessionRef};
use thiserror::Error;
use tokio::sync::Notify;
use tokio::sync::mpsc::unbounded_channel;

use crate::agent::default_instruction_files;
use crate::cancel::CancelToken;
use crate::permissions::PermissionManager;
use crate::tools::registry::HeaderFuture;
use crate::tools::{BackgroundFor, FileAccess, ToolContext, ToolRegistry, interpreter_ctx};
use crate::{AgentConfig, AgentMode, EventSender, ModelSlot, ToolOutputLines};

pub const BACKGROUND_PLAN_WRITE_DENIED: &str =
    "the chat is in plan mode, so background sessions can't change files";
const MAILBOX_CAPACITY: usize = 100;
const NOTICE_DISPLAY_MAX_BYTES: usize = 256;
const NOTICE_HEAD: &str = "Background";
const NOTICE_BODY_SEP: &str = ":\n\n";
/// A fork can drop the call a receipt came from, and then nobody knows the tool.
const LOST_TOOL: &str = "task";
const LOST_NOTICE_BODY: &str =
    "Project exited or reloaded, or this session was forked, before it reported back.";
/// Nobody listens on an unattended context's events, so its run id is never read.
const UNATTENDED_RUN_ID: u64 = 0;

static LIVE_SESSIONS: LazyLock<Mutex<HashMap<ProjectId, Weak<LiveSession>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// Subagent mailboxes by task id, so a plugin that only sees the id in an
/// event can reach one. The session that opened the task guards it.
static LIVE_TASKS: LazyLock<Mutex<HashMap<String, TaskEntry>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

struct TaskEntry {
    parent: ProjectId,
    mailbox: SessionMailbox,
}

/// Every frontend registers the mailbox, but only an interactive agent loop
/// publishes a seed. The seed is held weakly, so it dies with its loop. The
/// mailbox lives on through a respawn, because the new loop registers before
/// the old one lets go.
#[derive(Default)]
struct LiveSession {
    mailbox: Mutex<Mailbox>,
    seed: Mutex<Weak<AgentSeed>>,
    /// Fires on every change a [`SessionMailbox::next_wake`] waiter waits for.
    changed: Notify,
}

/// Besides the notices, it tracks every background receipt the model holds
/// until the answer to it is in a run's history: [`Self::outstanding`] while
/// the work runs, then the `settles` mark of its queued notice. A queued
/// answer is not read yet, so it still counts. Whatever is unsettled when the
/// process ends is what the session meta keeps, so a resumed model learns the
/// result is lost instead of waiting for it.
#[derive(Default)]
struct Mailbox {
    pending: VecDeque<Message>,
    wake: bool,
    /// Compaction a plugin queued. Notice drains leave it alone.
    compact: Option<CompactRequest>,
    outstanding: Vec<String>,
    /// No run reads it again, so it takes no new receipts.
    closed: bool,
}

/// A compaction a plugin queued through `project.session.request_compact`.
#[derive(Debug)]
pub struct CompactRequest {
    pub instructions: Option<String>,
}

/// How a notice names a task: its tool, plus the call's summary when that
/// says more than the tool name. The summary is squeezed onto one line, so
/// the head of a notice never wraps. That is how [`notice_body`] finds where
/// the head stops.
pub struct TaskLabel {
    tool: String,
    summary: Option<String>,
}

impl TaskLabel {
    pub fn new(tool: &str, summary: Option<&str>) -> Self {
        Self {
            tool: tool.to_owned(),
            summary: summary
                .map(one_line)
                .filter(|summary| !summary.is_empty() && summary != tool),
        }
    }

    /// Names receipt `id` after its call in `history`. A plugin tool's header
    /// comes from the Lua thread, so it may still be on its way. Then it is
    /// handed back to wait for.
    fn of_receipt(history: &[Message], id: &str) -> (Self, Option<HeaderFuture>) {
        let call = history
            .iter()
            .flat_map(Message::tool_uses)
            .find(|(call_id, _, _)| *call_id == id);
        let Some((_, tool, input)) = call else {
            return (Self::new(LOST_TOOL, None), None);
        };
        match ToolRegistry::global().start_header(tool, input) {
            Some(HeaderFuture::Ready(header)) => (Self::new(tool, Some(&header.text())), None),
            late => (Self::new(tool, None), late),
        }
    }
}

/// Work that goes on without the user. Both flags come from one lock on
/// purpose. Settling trades a receipt for its wake in a single step, and two
/// separate reads could land on either side of it, see neither, and make the
/// session look idle for a moment.
#[derive(Debug, PartialEq, Eq)]
pub struct Backlog {
    /// Some receipt's work still runs.
    pub running: bool,
    /// A notice waits to start a run, see [`SessionMailbox::claim_wake`].
    pub wake: bool,
}

/// The result of a background task, for the run that holds its receipt.
pub struct BackgroundNotice<'a> {
    pub text: String,
    pub display: Option<&'a str>,
    pub wake: bool,
    pub end: TaskEnd,
    /// `text` is markdown, see [`Message::markdown`].
    pub markdown: bool,
}

impl Mailbox {
    /// A full mailbox drops its oldest notice that answers no receipt. One
    /// that answers a receipt, even in part, is never dropped: the model waits
    /// for it, and nothing would tell it the result was lost. Each one comes
    /// from a moved call, so there are never many.
    fn push(&mut self, notice: Message, wake: bool) {
        if self.pending.len() >= MAILBOX_CAPACITY
            && let Some(evicted) = self
                .pending
                .iter()
                .position(|queued| queued.answers.is_none())
        {
            self.pending.remove(evicted);
        }
        self.pending.push_back(notice);
        self.wake |= wake;
    }

    fn take(&mut self) -> Vec<Message> {
        self.wake = false;
        self.pending.drain(..).collect()
    }

    fn unsettled(&self) -> impl Iterator<Item = &String> {
        let queued = self.pending.iter().filter_map(Message::settles);
        self.outstanding
            .iter()
            .chain(queued.map(|settled| &settled.task))
    }

    /// Answers `id` with a quiet notice that its result is lost. It stays
    /// unsettled until a run drains it, so quitting before that keeps it.
    fn push_lost(&mut self, id: &str, label: &TaskLabel) {
        self.push(lost_notice(id, label), false);
    }

    /// A notice a run already read stays the way the model saw it.
    fn relabel_lost(&mut self, id: &str, label: &TaskLabel) {
        let queued = self.pending.iter_mut().find(|notice| {
            notice
                .settles()
                .is_some_and(|settled| settled.task == id && settled.end == TaskEnd::Lost)
        });
        if let Some(notice) = queued {
            *notice = lost_notice(id, label);
        }
    }

    fn tracks(&self, id: &str) -> bool {
        self.outstanding.iter().any(|tracked| tracked == id)
    }

    /// Stops tracking `id` as running work. False when nothing tracked it.
    fn untrack(&mut self, id: &str) -> bool {
        let Some(index) = self.outstanding.iter().position(|tracked| tracked == id) else {
            return false;
        };
        self.outstanding.swap_remove(index);
        true
    }
}

fn lost_notice(id: &str, label: &TaskLabel) -> Message {
    let (text, display) = notice(label, id, TaskEnd::Lost, TaskEnd::Lost, LOST_NOTICE_BODY);
    answering(
        TaskAnswer::Settles(settled(id, TaskEnd::Lost)),
        text,
        Some(&display),
        false,
    )
}

fn end_word(end: TaskEnd) -> &'static str {
    match end {
        TaskEnd::Finished => "finished",
        TaskEnd::Failed => "failed",
        TaskEnd::Cancelled => "cancelled",
        TaskEnd::Lost => "lost",
    }
}

/// Returns the text the model reads and the line the transcript shows. They
/// can disagree on the ending: a stopped command often exits with an error,
/// so the model reads `failed` while the user, who stopped it, sees
/// `cancelled`. [`notice_body`] parses the text back, so its shape lives
/// here alone.
fn notice(
    label: &TaskLabel,
    id: &str,
    read: TaskEnd,
    shown: TaskEnd,
    body: &str,
) -> (String, String) {
    let TaskLabel { tool, summary } = label;
    let (named, summarized) = summary
        .as_ref()
        .map(|summary| (format!(" ({summary})"), format!(": {summary}")))
        .unwrap_or_default();
    (
        format!(
            "{NOTICE_HEAD} {tool} {id}{named} {}{NOTICE_BODY_SEP}{body}",
            end_word(read)
        ),
        format!("{NOTICE_HEAD} {tool} {}{summarized}", end_word(shown)),
    )
}

/// The notice a moved call's final result becomes: the text the model reads,
/// the line the transcript shows, and how the task ended.
pub fn result_notice(
    label: &TaskLabel,
    id: &str,
    failed: bool,
    stopped: bool,
    output: &str,
) -> (String, String, TaskEnd) {
    let read = if failed {
        TaskEnd::Failed
    } else {
        TaskEnd::Finished
    };
    let shown = if stopped { TaskEnd::Cancelled } else { read };
    let (text, display) = notice(label, id, read, shown, output);
    (text, display, shown)
}

/// The part of a [`notice`] text after its head line, for a transcript line
/// that already names the task. Older builds did not squeeze the summary
/// onto one line, so a head that wraps is not trusted and the whole text
/// comes back.
pub fn notice_body(text: &str) -> &str {
    text.strip_prefix(NOTICE_HEAD)
        .and_then(|rest| rest.split_once(NOTICE_BODY_SEP))
        .filter(|(head, _)| !head.contains('\n'))
        .map_or(text, |(_, body)| body)
}

/// How a receipt names the task its call moved to.
pub fn receipt_tag(id: &str) -> String {
    format!("(task {id})")
}

fn observation(text: String, display: Option<&str>) -> Message {
    let mut message = Message::observation(text);
    message.display_text = display.and_then(notice_label);
    message
}

fn settled(task: &str, end: TaskEnd) -> TaskSettled {
    TaskSettled {
        task: task.to_owned(),
        end,
    }
}

fn answering(answer: TaskAnswer, text: String, display: Option<&str>, markdown: bool) -> Message {
    Message {
        answers: Some(answer),
        markdown,
        ..observation(text, display)
    }
}

#[derive(Debug, Error)]
pub enum MailboxError {
    #[error("session not live: {0}")]
    Session(ProjectId),
    #[error("no live subagent with id {0}")]
    Task(String),
    #[error("a compaction is already pending")]
    AlreadyPending,
}

#[derive(Clone)]
pub struct SessionMailbox {
    session_id: ProjectId,
    live: Arc<LiveSession>,
}

/// A plugin that starts a subagent outside of any tool call has no context
/// to clone, so it builds one from this.
pub struct AgentSeed {
    pub session_id: SessionRef,
    pub model_slot: Arc<ArcSwap<ModelSlot>>,
    pub config: AgentConfig,
    pub tool_output_lines: ToolOutputLines,
    pub permissions: Arc<PermissionManager>,
    /// The instruction file list background sessions resolve against. Starts
    /// at the built-in list and is swapped in by the owning loop's
    /// instruction reload.
    pub instruction_files: ArcSwap<Vec<String>>,
    pub timeouts: Timeouts,
    pub file_access: Arc<FileAccess>,
    pub model_policy: Arc<ModelPolicy>,
    /// The chat's thinking and whether it plans, as the user has them right
    /// now. The UI keeps them fresh even before the first message, so
    /// background work never thinks harder than the user asked. We keep a bool
    /// and not the mode on purpose. Handed to a background run, the mode would
    /// bring the plan prompt along, plus a free pass to write the plan file.
    chat_settings: Mutex<(RequestOptions, bool)>,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

fn one_line(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// One line, cut on a character boundary, or `None` when nothing is left.
fn notice_label(text: &str) -> Option<String> {
    let line = one_line(text);
    let label = line[..line.floor_char_boundary(NOTICE_DISPLAY_MAX_BYTES)].trim_end();
    (!label.is_empty()).then(|| label.to_owned())
}

impl SessionMailbox {
    pub fn register(session_id: ProjectId) -> Self {
        let mut sessions = lock(&LIVE_SESSIONS);
        if let Some(live) = sessions.get(&session_id).and_then(Weak::upgrade) {
            return Self { session_id, live };
        }

        let live = Arc::new(LiveSession::default());
        sessions.insert(session_id, Arc::downgrade(&live));
        Self { session_id, live }
    }

    /// `display` becomes the observation's transcript line, shown and saved
    /// once an agent run accepts it. The model only ever reads `text`.
    pub fn notify(
        session_id: ProjectId,
        text: String,
        display: Option<&str>,
        wake: bool,
    ) -> Result<(), MailboxError> {
        let mailbox = Self::open(session_id)?;
        mailbox.change(|state| state.push(observation(text, display), wake));
        Ok(())
    }

    /// Like [`Self::notify`], for the subagent behind `task_id`.
    pub fn notify_task(
        session_id: ProjectId,
        task_id: &str,
        text: String,
        display: Option<&str>,
        wake: bool,
    ) -> Result<(), MailboxError> {
        let tasks = lock(&LIVE_TASKS);
        let entry = tasks
            .get(task_id)
            .filter(|entry| entry.parent == session_id)
            .ok_or_else(|| MailboxError::Task(task_id.to_owned()))?;
        entry
            .mailbox
            .change(|state| state.push(observation(text, display), wake));
        Ok(())
    }

    /// Makes `task_id` reachable through [`Self::notify_task`].
    pub fn track_task(&self, task_id: &str, parent: ProjectId) {
        lock(&LIVE_TASKS).insert(
            task_id.to_owned(),
            TaskEntry {
                parent,
                mailbox: self.clone(),
            },
        );
    }

    /// Drops the entry only while it is this mailbox's: siblings can share a task id.
    pub fn untrack_task(&self, task_id: &str) {
        let mut tasks = lock(&LIVE_TASKS);
        if tasks
            .get(task_id)
            .is_some_and(|entry| Arc::ptr_eq(&entry.mailbox.live, &self.live))
        {
            tasks.remove(task_id);
        }
    }

    /// Queues a compaction for `session_id`. A running agent applies it
    /// between turns, an idle one at the start of its next run. While one
    /// sits unclaimed, a repeat request fails.
    pub fn request_compact(
        session_id: ProjectId,
        instructions: Option<String>,
    ) -> Result<(), MailboxError> {
        Self::open(session_id)?.queue_compact(CompactRequest { instructions })
    }

    /// [`Self::request_compact`] for a live subagent of `session_id`, whose
    /// own run then claims it.
    pub fn request_compact_task(
        session_id: ProjectId,
        task_id: &str,
        instructions: Option<String>,
    ) -> Result<(), MailboxError> {
        let tasks = lock(&LIVE_TASKS);
        let entry = tasks
            .get(task_id)
            .filter(|entry| entry.parent == session_id)
            .ok_or_else(|| MailboxError::Task(task_id.to_owned()))?;
        entry.mailbox.queue_compact(CompactRequest { instructions })
    }

    fn queue_compact(&self, request: CompactRequest) -> Result<(), MailboxError> {
        let mut mailbox = lock(&self.live.mailbox);
        if mailbox.closed {
            return Err(MailboxError::Session(self.session_id));
        }
        if mailbox.compact.is_some() {
            return Err(MailboxError::AlreadyPending);
        }
        mailbox.compact = Some(request);
        Ok(())
    }

    /// Takes the pending compaction request. One taker wins, so a host and
    /// a run cannot compact twice.
    pub fn take_compact(&self) -> Option<CompactRequest> {
        lock(&self.live.mailbox).compact.take()
    }

    /// The mailbox of a live session, never a new one.
    pub fn open(session_id: ProjectId) -> Result<Self, MailboxError> {
        let mut sessions = lock(&LIVE_SESSIONS);
        let Some(live) = sessions.get(&session_id).and_then(Weak::upgrade) else {
            sessions.remove(&session_id);
            return Err(MailboxError::Session(session_id));
        };
        Ok(Self { session_id, live })
    }

    pub fn session_id(&self) -> ProjectId {
        self.session_id
    }

    pub fn drain(&self) -> Vec<Message> {
        lock(&self.live.mailbox).take()
    }

    pub fn claim_wake(&self) -> Vec<Message> {
        let mut mailbox = lock(&self.live.mailbox);
        if !mailbox.wake {
            return Vec::new();
        }
        mailbox.take()
    }

    /// The model holds a receipt for `id` and waits for its result. `false`
    /// once [`Self::close`]d: nobody would read the result.
    pub fn track(&self, id: &str) -> bool {
        self.change(|state| {
            if !state.closed && !state.tracks(id) {
                state.outstanding.push(id.to_owned());
            }
            !state.closed
        })
    }

    pub fn close(&self) {
        lock(&self.live.mailbox).closed = true;
    }

    /// The work behind `id` ended. `None` when the model already has the
    /// answer (its own stop waited for it). A notice for a receipt nobody
    /// tracks is dropped, so a result never answers a call the model no
    /// longer made.
    pub fn settle(&self, id: &str, notice: Option<BackgroundNotice<'_>>) {
        self.change(|state| {
            if !state.untrack(id) {
                tracing::debug!(id, "result of a background task nobody waits for");
                return;
            }
            if let Some(notice) = notice {
                let answer = TaskAnswer::Settles(settled(id, notice.end));
                state.push(
                    answering(answer, notice.text, notice.display, notice.markdown),
                    notice.wake,
                );
            }
        });
    }

    /// Answers part of `id`'s work early, while the rest still runs. Like
    /// [`Self::settle`], it drops the answer when nobody tracks `id`, and then
    /// says `false`.
    pub fn report_part(&self, id: &str, notice: BackgroundNotice<'_>) -> bool {
        self.change(|state| {
            if !state.tracks(id) {
                tracing::debug!(id, "part of a background task nobody waits for");
                return false;
            }
            let answer = TaskAnswer::Part(settled(id, notice.end));
            state.push(
                answering(answer, notice.text, notice.display, notice.markdown),
                notice.wake,
            );
            true
        })
    }

    /// The receipt for `id` left the history (a rewind): nothing may answer it.
    pub fn forget(&self, id: &str) {
        self.change(|state| {
            state.untrack(id);
            state
                .pending
                .retain(|notice| notice.answered().is_none_or(|settled| settled.task != id));
            state.wake &= !state.pending.is_empty();
        });
    }

    /// Every receipt whose answer is not in a run's history yet.
    pub fn unsettled(&self) -> Vec<String> {
        lock(&self.live.mailbox).unsettled().cloned().collect()
    }

    /// How the answer still queued for `id` says its task ended. `None` while
    /// the work runs or once a run took the answer.
    pub fn queued_end(&self, id: &str) -> Option<TaskEnd> {
        lock(&self.live.mailbox)
            .pending
            .iter()
            .filter_map(Message::settles)
            .find(|settled| settled.task == id)
            .map(|settled| settled.end)
    }

    /// Background work still running for this mailbox's receipts.
    pub fn outstanding(&self) -> usize {
        lock(&self.live.mailbox).outstanding.len()
    }

    /// A copy, so nobody calls back into the mailbox while it is locked.
    pub fn outstanding_receipts(&self) -> Vec<String> {
        lock(&self.live.mailbox).outstanding.clone()
    }

    pub fn backlog(&self) -> Backlog {
        let mailbox = lock(&self.live.mailbox);
        Backlog {
            running: !mailbox.outstanding.is_empty(),
            wake: mailbox.wake,
        }
    }

    /// The receipts a stored session left unsettled, each answered with a
    /// quiet notice that its result is lost. One this process still tracks is
    /// skipped: its work runs here, or [`Self::lose`] already answered it.
    ///
    /// On a resume the plugins are still loading when this runs, so a plugin
    /// tool cannot name its call yet. The notice goes out with just the tool
    /// name and picks up the summary when the plugin answers. A host that
    /// goes away first answers with the tool name, so no task waits on a dead
    /// host.
    pub fn restore_lost(&self, ids: &[String], history: &[Message]) {
        let late = self.change(|state| {
            let mut late = Vec::new();
            for id in ids {
                if state.unsettled().any(|unsettled| unsettled == id) {
                    continue;
                }
                let (label, header) = TaskLabel::of_receipt(history, id);
                state.push_lost(id, &label);
                if let Some(header) = header {
                    late.push((id.clone(), label.tool, header));
                }
            }
            late
        });
        for (id, tool, header) in late {
            let mailbox = self.clone();
            tokio::spawn(async move {
                let label = TaskLabel::new(&tool, Some(&header.await.text()));
                mailbox.change(|state| state.relabel_lost(&id, &label));
            });
        }
    }

    /// The work behind `id` died without a result, with the plugin host that
    /// ran it (`/reload`, exit). Nothing else would ever settle it.
    pub fn lose(&self, id: &str, label: &TaskLabel) {
        self.change(|state| {
            if state.untrack(id) {
                state.push_lost(id, label);
            }
        });
    }

    /// The notices of the next wake, waiting for one while background work
    /// is outstanding. `None` once nothing is out and nothing woke: quiet
    /// notices stay queued for whatever run comes next.
    pub async fn next_wake(&self) -> Option<Vec<Message>> {
        self.wait_for_wake(false).await
    }

    /// [`Self::next_wake`] for an agent whose caller waits on its answer.
    /// Once nothing is out, no later run of it would read a quiet notice,
    /// like the cut output of a call the user stopped, so that is its last
    /// wake.
    pub async fn next_wake_before_answer(&self) -> Option<Vec<Message>> {
        self.wait_for_wake(true).await
    }

    async fn wait_for_wake(&self, take_quiet: bool) -> Option<Vec<Message>> {
        loop {
            let notified = self.live.changed.notified();
            {
                let mut mailbox = lock(&self.live.mailbox);
                if mailbox.wake {
                    return Some(mailbox.take());
                }
                if mailbox.outstanding.is_empty() {
                    return (take_quiet && !mailbox.pending.is_empty()).then(|| mailbox.take());
                }
            }
            notified.await;
        }
    }

    fn change<T>(&self, apply: impl FnOnce(&mut Mailbox) -> T) -> T {
        let changed = apply(&mut lock(&self.live.mailbox));
        self.live.changed.notify_waiters();
        changed
    }

    /// The registry only keeps a weak link, so the caller has to hold on to
    /// the seed. A rewind publishes a new seed, and it starts with the old chat
    /// settings, so background work never sees the defaults in the short gap
    /// before the UI sends them again. The file locks carry over too, because
    /// background sessions opened before the rewind still edit through the old
    /// ones, and their edits have to keep taking turns with the new loop's.
    pub fn publish_seed(&self, mut seed: AgentSeed) -> Arc<AgentSeed> {
        let mut published = lock(&self.live.seed);
        if let Some(previous) = published.upgrade() {
            *lock(&seed.chat_settings) = *lock(&previous.chat_settings);
            seed.file_access = previous.file_access.sharing_locks();
        }
        let seed = Arc::new(seed);
        *published = Arc::downgrade(&seed);
        seed
    }

    pub fn seed(&self) -> Option<Arc<AgentSeed>> {
        lock(&self.live.seed).upgrade()
    }
}

impl Drop for SessionMailbox {
    fn drop(&mut self) {
        if Arc::strong_count(&self.live) != 1 {
            return;
        }
        let weak = Arc::downgrade(&self.live);
        let mut sessions = lock(&LIVE_SESSIONS);
        if Arc::strong_count(&self.live) == 1
            && sessions
                .get(&self.session_id)
                .is_some_and(|registered| registered.ptr_eq(&weak))
        {
            sessions.remove(&self.session_id);
        }
    }
}

impl AgentSeed {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        session_id: SessionRef,
        model_slot: Arc<ArcSwap<ModelSlot>>,
        config: AgentConfig,
        tool_output_lines: ToolOutputLines,
        permissions: Arc<PermissionManager>,
        timeouts: Timeouts,
        model_policy: Arc<ModelPolicy>,
    ) -> Self {
        Self {
            session_id,
            model_slot,
            config,
            tool_output_lines,
            permissions,
            timeouts,
            file_access: FileAccess::fresh(),
            model_policy,
            chat_settings: Mutex::default(),
            instruction_files: ArcSwap::from_pointee(default_instruction_files()),
        }
    }

    /// `None` when the session is closed or has no interactive loop, like a
    /// headless or ACP run.
    pub fn live(session_id: ProjectId) -> Option<Arc<Self>> {
        let live = lock(&LIVE_SESSIONS).get(&session_id)?.upgrade()?;
        lock(&live.seed).upgrade()
    }

    pub fn set_chat_settings(&self, opts: RequestOptions, mode: &AgentMode) {
        *lock(&self.chat_settings) = (opts, mode.plan_path().is_some());
    }

    pub fn chat_opts(&self) -> RequestOptions {
        lock(&self.chat_settings).0
    }

    /// Why background work for `chat` may not change a file right now.
    ///
    /// That work always runs in build mode, but plan mode still means "leave
    /// my files alone". So every write asks here, and a switch to plan mode
    /// also covers the next write of a prompt that is already running. A chat
    /// that is gone can't say it isn't planning, so that is a no too.
    pub fn background_write_block(chat: ProjectId) -> Option<String> {
        let Some(seed) = Self::live(chat) else {
            return Some(MailboxError::Session(chat).to_string());
        };
        let (_, planning) = *lock(&seed.chat_settings);
        planning.then(|| BACKGROUND_PLAN_WRITE_DENIED.to_owned())
    }

    /// No chat shows this work, so its events go to a channel nobody reads.
    /// Nobody can answer a permission prompt either, so there is no answer
    /// channel and `enforce` denies the call instead of waiting.
    pub fn tool_context(&self, cancel: CancelToken) -> ToolContext {
        let (sink, _) = unbounded_channel();
        let slot = self.model_slot.load();
        ToolContext {
            provider: Arc::clone(&slot.provider),
            model: Arc::new(slot.model.clone()),
            session_id: Some(self.session_id.clone()),
            background_for: BackgroundFor::Chat(self.session_id.id()),
            config: self.config.clone(),
            tool_output_lines: self.tool_output_lines,
            timeouts: self.timeouts,
            opts: self.chat_opts(),
            model_policy: Arc::clone(&self.model_policy),
            instruction_files: self.instruction_files.load_full(),
            ..interpreter_ctx(
                &AgentMode::Build,
                &EventSender::new(sink, UNATTENDED_RUN_ID),
                cancel,
                Arc::clone(&self.permissions),
                self.file_access.sharing_locks(),
                None,
                Arc::clone(ToolRegistry::global_arc()),
            )
        }
    }
}
