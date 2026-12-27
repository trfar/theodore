//! A task is a subagent chat, addressed by its `tool_use_id`. The main chat
//! goes by [`MAIN_TASK_ID`] and carries no status, since its work is the
//! session's own and `project.session.live()` already reports that.
//!
//! Both `project.task.list()` and the `TaskStatusChanged` autocmd serialize the
//! types below, so the two can never spell a status differently.

use std::mem;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use agent::tools::{MAIN_TASK_ID, ToolRegistry};
use agent::{AgentEvent, PartStatus, SessionMailbox, ToolDoneEvent, ToolPart};
use lua::MoveOutcome;
use storage::id::ProjectId;
use serde::Serialize;
use strum::IntoStaticStr;
use tokio::sync::oneshot::Receiver;
use tokio::sync::oneshot::error::TryRecvError;

use crate::app::{App, MAIN_CHAT};
use crate::chat::{CANCELLED_TEXT, Chat, DONE_TEXT, ERROR_TEXT, LOST_TEXT};
use crate::components::tool_display::without_timeout;
use crate::components::{
    Action, BackgroundBadge, BackgroundOutcome, DisplayMessage, DisplayRole, RecentStep, ToolRole,
    ToolStatus,
};
use crate::repaint::Dirty;

const UNKNOWN_TASK_ERR: &str = "unknown task: ";
const MAIN_DELETE_ERR: &str = "cannot delete the main chat";
const RUNNING_DELETE_ERR: &str = "task is still running: ";
const MAIN_STOP_ERR: &str = "cannot stop the main chat";
const NOT_RUNNING_ERR: &str = "task is not running: ";
const SESSION_CHANGED_ERR: &str = "task session is no longer focused: ";
const MOVED_ONE_MSG: &str = "Moved 1 call to the background";
const MOVED_PREFIX: &str = "Moved ";
const MOVED_MANY_SUFFIX: &str = " calls to the background";
pub(crate) const NOTHING_TO_MOVE_MSG: &str = "Nothing here can run in the background";
const AWAITING_PERMISSION_SUFFIX: &str = " is waiting for your permission answer";
const PART_SEP: char = '/';

/// How a chat ended, from the vaguest to the most specific. `SubagentHistory`
/// only sees the transcript close, and the `ToolDone` carrying `is_error`
/// lands after it, so [`Self::Unknown`] holds the place until then.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum TaskOutcome {
    /// Ended, and nobody said how. Reads as done unless a verdict follows.
    Unknown,
    Done,
    Error,
    /// Stopped by the user or the model. The work did not fail, so it must
    /// not read as an error in `/tasks`.
    Cancelled,
}

impl TaskOutcome {
    /// Only the placeholder gives way, so a late event cannot walk a finished
    /// task back to another ending.
    pub(crate) fn refines(self, previous: Self) -> bool {
        previous == Self::Unknown && self != Self::Unknown
    }

    /// The bubble that ends the transcript. Derived from the outcome rather
    /// than passed beside it, so a green marker cannot sit on a failed task.
    pub(crate) fn role(self) -> DisplayRole {
        match self {
            Self::Error | Self::Cancelled => DisplayRole::Error,
            Self::Unknown | Self::Done => DisplayRole::Done,
        }
    }

    /// What that bubble says when nothing more specific, like a loss, is
    /// known.
    pub(crate) fn text(self) -> &'static str {
        match self {
            Self::Unknown | Self::Done => DONE_TEXT,
            Self::Error => ERROR_TEXT,
            Self::Cancelled => CANCELLED_TEXT,
        }
    }
}

/// The moved call a task sits under in `/tasks`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum TaskParent {
    /// A subagent the call started: its work, and its stop, are its own.
    Started(Arc<str>),
    /// A piece of the call, see [`ToolPart`]. Only the call can stop it, and
    /// only [`App::sync_parts`] writes its tab.
    Part(Arc<str>),
}

impl TaskParent {
    pub(crate) fn call(&self) -> &Arc<str> {
        match self {
            Self::Started(call) | Self::Part(call) => call,
        }
    }
}

/// `Idle` is a plugin task alive but quiet between prompts: neither a spinner
/// nor "done" would be honest.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, IntoStaticStr)]
#[serde(rename_all = "lowercase")]
#[strum(serialize_all = "lowercase")]
pub(crate) enum TaskStatus {
    Working,
    Idle,
    Done,
    Error,
    Cancelled,
}

impl TaskStatus {
    fn is_live(self) -> bool {
        matches!(self, Self::Working | Self::Idle)
    }
}

impl From<TaskOutcome> for TaskStatus {
    fn from(outcome: TaskOutcome) -> Self {
        match outcome {
            TaskOutcome::Error => Self::Error,
            TaskOutcome::Cancelled => Self::Cancelled,
            TaskOutcome::Unknown | TaskOutcome::Done => Self::Done,
        }
    }
}

/// When a task started, or moved to the background, and when it ended. The
/// session file keeps both as Unix seconds, so a reloaded task still says
/// how long it ran; one written before that was recorded has no clock.
pub(crate) struct TaskClock {
    started: SystemTime,
    ended: Option<SystemTime>,
}

impl TaskClock {
    pub(crate) fn start() -> Self {
        Self::started_ago(Duration::ZERO)
    }

    pub(crate) fn from_unix(started_at: Option<u64>, ended_at: Option<u64>) -> Option<Self> {
        let at = |secs| UNIX_EPOCH + Duration::from_secs(secs);
        Some(Self {
            started: at(started_at?),
            ended: ended_at.map(at),
        })
    }

    pub(crate) fn started_at(&self) -> Option<u64> {
        unix_secs(self.started)
    }

    pub(crate) fn ended_at(&self) -> Option<u64> {
        self.ended.and_then(unix_secs)
    }

    /// A moved call's task counts from the call's start, as the call's own
    /// marks do, so `/tasks` and a stop's "after 40s" agree.
    pub(crate) fn started_ago(ran: Duration) -> Self {
        let now = SystemTime::now();
        Self {
            started: now.checked_sub(ran).unwrap_or(now),
            ended: None,
        }
    }

    pub(crate) fn stop(&mut self) {
        self.ended.get_or_insert_with(SystemTime::now);
    }

    pub(crate) fn resume(&mut self) {
        self.ended = None;
    }
}

fn unix_secs(time: SystemTime) -> Option<u64> {
    time.duration_since(UNIX_EPOCH)
        .ok()
        .map(|since| since.as_secs())
}

/// How the tab of a moved call ends, given how its row's badge did.
pub(super) fn tab_ending(outcome: BackgroundOutcome) -> (TaskOutcome, &'static str) {
    match outcome {
        BackgroundOutcome::Done => (TaskOutcome::Done, DONE_TEXT),
        BackgroundOutcome::Error => (TaskOutcome::Error, ERROR_TEXT),
        BackgroundOutcome::Cancelled => (TaskOutcome::Cancelled, CANCELLED_TEXT),
        BackgroundOutcome::Lost => (TaskOutcome::Error, LOST_TEXT),
    }
}

#[derive(Clone, Copy)]
pub(crate) struct TaskState<'a> {
    pub(crate) id: &'a Arc<str>,
    pub(crate) name: &'a str,
    pub(crate) status: TaskStatus,
    pub(crate) plugin: Option<&'a Arc<str>>,
}

/// The wire shape of `project.task.list()`. The main chat leaves `status`, the
/// times and `cost` unset, a tool task `plugin`.
#[derive(Serialize)]
pub(crate) struct TaskInfo {
    id: Arc<str>,
    session: ProjectId,
    name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    status: Option<TaskStatus>,
    #[serde(skip_serializing_if = "Option::is_none")]
    plugin: Option<Arc<str>>,
    /// The tool whose call the task runs: `task` for a subagent, moved or
    /// not, `bash` for a moved command. A session a plugin opened on its own
    /// has none.
    #[serde(skip_serializing_if = "Option::is_none")]
    tool: Option<Arc<str>>,
    /// See [`Chat::parent`].
    #[serde(skip_serializing_if = "Option::is_none")]
    parent: Option<Arc<str>>,
    /// A [`TaskParent::Part`], whose stop is its parent's.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    part: bool,
    /// See [`App::is_wrapper`].
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    wrapper: bool,
    focused: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    started_at: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    ended_at: Option<u64>,
    /// The model this chat runs on, for the `/tasks` row.
    #[serde(skip_serializing_if = "Option::is_none")]
    model: Option<String>,
    /// Last tool calls in this chat, capped at 24, for the live rows.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    recent: Vec<RecentStep>,
}

/// The answers to the last Ctrl+B, or click on a call's hint, folded as they
/// come in. One flash sums them up once the last one is in.
#[derive(Default)]
pub(crate) struct BackgroundMoves {
    pub(super) pending: Vec<Receiver<MoveOutcome>>,
    moved: usize,
    declined: Option<String>,
}

impl BackgroundMoves {
    fn record(&mut self, outcome: MoveOutcome) {
        match outcome {
            MoveOutcome::Moved => self.moved += 1,
            MoveOutcome::NotMovable(reason) => {
                self.declined.get_or_insert(reason);
            }
            MoveOutcome::NoHook => {}
        }
    }

    /// The flash, once every request has answered. A host that went away
    /// moved nothing.
    fn poll(&mut self) -> Option<String> {
        if self.pending.is_empty() {
            return None;
        }
        let mut pending = mem::take(&mut self.pending);
        pending.retain_mut(|reply| match reply.try_recv() {
            Ok(outcome) => {
                self.record(outcome);
                false
            }
            Err(TryRecvError::Empty) => true,
            Err(TryRecvError::Closed) => false,
        });
        self.pending = pending;
        self.pending.is_empty().then(|| self.summary())
    }

    fn summary(&mut self) -> String {
        let declined = self.declined.take();
        match mem::take(&mut self.moved) {
            0 => declined.unwrap_or_else(|| NOTHING_TO_MOVE_MSG.to_owned()),
            1 => MOVED_ONE_MSG.to_owned(),
            moved => format!("{MOVED_PREFIX}{moved}{MOVED_MANY_SUFFIX}"),
        }
    }
}

/// {one} when {count} is 1, else {count} followed by {many_suffix}.
pub(crate) fn count_phrase(count: usize, one: &str, many_suffix: &str) -> String {
    if count == 1 {
        one.to_owned()
    } else {
        format!("{count}{many_suffix}")
    }
}

/// Brings the tab of part {id} up to date, so it is safe to run on every
/// report. A part still working when its call ended ({call_end}) ends with
/// it: its last report travels apart from the call's result and may never
/// come.
fn show_part(chat: &mut Chat, id: &str, part: ToolPart, call_end: Option<TaskOutcome>) {
    if let Some(body) = part.body {
        chat.messages_panel.register_live_buf(id.to_owned(), body);
    }
    let ending = match part.status {
        PartStatus::Working => call_end,
        PartStatus::Done => Some(TaskOutcome::Done),
        PartStatus::Error => Some(TaskOutcome::Error),
        PartStatus::Cancelled => Some(TaskOutcome::Cancelled),
    };
    let Some(outcome) = ending else {
        return;
    };
    let status = match outcome {
        TaskOutcome::Unknown | TaskOutcome::Done => ToolStatus::Success,
        TaskOutcome::Error | TaskOutcome::Cancelled => ToolStatus::Error,
    };
    chat.messages_panel.settle_tool(id, status);
    chat.end_as(outcome, outcome.text());
}

fn part_task_id(call: &str, part: &str) -> String {
    format!("{call}{PART_SEP}{part}")
}

/// The plugin that registered {tool}, or the tool itself for one no plugin
/// owns, so the task still has an owner to show.
fn tool_owner(tool: &Arc<str>) -> Arc<str> {
    ToolRegistry::global()
        .get(tool)
        .map_or_else(|| Arc::clone(tool), |entry| entry.source.plugin)
}

impl App {
    /// Asks the running calls of [`Self::background_origin`] to move, {only}
    /// one of them when set. A call parked on a permission prompt has not
    /// started its work, so it is not asked. Whether any call was asked, so
    /// a key handler can try something else when nothing could.
    pub(super) fn move_to_background(&mut self, only: Option<&str>) -> bool {
        let origin = self.background_origin();
        let mut asked = false;
        for call in self.chats[origin]
            .running_calls()
            .iter()
            .filter(|call| only.is_none_or(|id| id == call.id))
        {
            asked = true;
            if self.permission_prompt.is_asking(&call.id) {
                self.background_moves
                    .record(MoveOutcome::NotMovable(format!(
                        "{}{AWAITING_PERMISSION_SUFFIX}",
                        call.tool
                    )));
            } else {
                self.background_moves
                    .pending
                    .push(self.lua_event_handle.request_background(call.id.clone()));
            }
        }
        if asked && self.background_moves.pending.is_empty() {
            let summary = self.background_moves.summary();
            self.flash(summary);
        }
        asked
    }

    /// The subagent tab in front while it runs calls of its own, else the
    /// main chat. A moved call reports to the agent that made it, and with
    /// nothing running in the tab the call to move is the main one that owns
    /// the subagent.
    fn background_origin(&mut self) -> usize {
        let idx = self.active_chat;
        let chat = &mut self.chats[idx];
        if idx != MAIN_CHAT && !chat.is_finished() && !chat.running_calls().is_empty() {
            idx
        } else {
            MAIN_CHAT
        }
    }

    pub(super) fn tick_background_moves(&mut self) -> Dirty {
        let Some(summary) = self.background_moves.poll() else {
            return Dirty::NO;
        };
        self.flash(summary);
        Dirty::YES
    }

    /// A moved call keeps streaming into the buf its row was drawing. So its
    /// task tab starts as a copy of that row, holding the same buf: nothing
    /// is replayed and nothing is lost. The row in {origin} keeps drawing the
    /// buf's head until its badge gets an outcome. A `task` call already has
    /// a tab, its subagent's, and that tab is adopted.
    pub(super) fn open_background_call(&mut self, origin: usize, done: &ToolDoneEvent) {
        let mut outcome = None;
        if let Ok(idx) = self.chat_of_task(&done.id) {
            self.adopt_subagent(idx, &tool_owner(&done.tool));
            self.chats[idx].backs_moved_call = true;
            // Its close can beat the receipt, and so can its final result
            // once its first plugin event adopted it.
            outcome = match self.chats[idx].task_status() {
                TaskStatus::Done => Some(BackgroundOutcome::Done),
                TaskStatus::Error => Some(BackgroundOutcome::Error),
                TaskStatus::Cancelled => Some(BackgroundOutcome::Cancelled),
                TaskStatus::Working | TaskStatus::Idle => None,
            };
        } else if let Some(mut row) = self.chats[origin].messages_panel.tool_message(&done.id) {
            row.movable = false;
            row.annotation = row.annotation.as_deref().and_then(without_timeout);
            // Esc may have failed the row just before a racing move landed,
            // as it may have ended a subagent's tab, see `adopt_subagent`.
            if let DisplayRole::Tool(tool) = &mut row.role {
                tool.status = ToolStatus::InProgress;
            }
            let name = row
                .text
                .lines()
                .next()
                .filter(|line| !line.is_empty())
                .unwrap_or(&*done.tool)
                .to_owned();
            let buf = self.chats[origin].messages_panel.live_buf(&done.id);
            let mut chat = Chat::new(
                self.state.session.id,
                Some(&done.id),
                name,
                self.ui_config.clone(),
                self.lua_event_handle.clone(),
            );
            chat.set_restore_channel(self.restore_event_tx.clone());
            chat.plugin = Some(tool_owner(&done.tool));
            chat.backs_moved_call = true;
            chat.clock = Some(TaskClock::started_ago(done.ran_for()));
            chat.load_messages(vec![row]);
            if let Some(buf) = buf {
                chat.messages_panel.register_live_buf(done.id.clone(), buf);
            }
            self.chats.push(chat);
        }
        let badge = BackgroundBadge {
            outcome,
            ..BackgroundBadge::moved(done)
        };
        self.chats[origin].messages_panel.set_tool_background(&done.id, badge);
        if let Some(early) = self.early_finals.remove(&done.id)
            && let Ok(idx) = self.chat_of_task(&done.id)
        {
            self.finish_background_call(idx, early);
        }
        self.sync_parts(&done.id);
    }

    /// The badge sits on the row the call moved out of. A subagent tab closed
    /// since took it along, and then there is nothing to update.
    pub(super) fn set_badge_outcome(&mut self, id: &str, outcome: BackgroundOutcome) {
        if let Some(chat) = self
            .chats
            .iter_mut()
            .find(|chat| chat.messages_panel.has_background_badge(id))
        {
            chat.messages_panel.set_background_outcome(id, outcome);
        }
    }

    /// The final result of a moved call ends its task. A stopped tab stays
    /// cancelled whatever the call says, see [`Self::end_task`]. An adopted
    /// subagent's session may close first, but a close carries no verdict,
    /// so the result still decides.
    pub(super) fn finish_background_call(&mut self, idx: usize, event: AgentEvent) {
        let AgentEvent::ToolDone(done) = &event else {
            return;
        };
        let id = done.id.clone();
        let chat = &mut self.chats[idx];
        let outcome = if chat.finish_outcome() == Some(TaskOutcome::Cancelled) {
            BackgroundOutcome::Cancelled
        } else if done.is_error {
            BackgroundOutcome::Error
        } else {
            BackgroundOutcome::Done
        };
        let (ending, text) = tab_ending(outcome);
        chat.handle_event(event);
        chat.mark_finished(ending, text);
        self.set_badge_outcome(&id, outcome);
    }

    /// Its parts get tabs only once the call has one, which a call that never
    /// moves never gets, see [`Self::forget_untasked_parts`].
    pub(super) fn set_parts(&mut self, call: String, parts: Vec<ToolPart>) {
        self.tool_parts.insert(call.clone(), parts);
        self.sync_parts(&call);
    }

    /// Makes the tabs of {call}'s parts match its last report: one per listed
    /// part while the call has a tab, and none otherwise. A part has no run of
    /// its own, so this is the only writer of its tab.
    pub(super) fn sync_parts(&mut self, call: &str) {
        let parts = match self.chat_of_task(call) {
            Ok(_) => self.tool_parts.get(call).cloned().unwrap_or_default(),
            Err(_) => Vec::new(),
        };
        let unlisted = |chat: &Chat| {
            chat.part_of().is_some_and(|of| **of == *call)
                && chat.task_id().is_some_and(|id| {
                    !parts
                        .iter()
                        .any(|part| **id == part_task_id(call, &part.id))
                })
        };
        self.remove_chats(unlisted);
        let Ok(parent) = self.chat_of_task(call) else {
            return;
        };
        let call_end = self.chats[parent].finish_outcome();
        let started = self.chats[parent].clock.as_ref().map(|clock| clock.started);
        for part in parts {
            let id = part_task_id(call, &part.id);
            if self.deleted_tasks.contains(&id) {
                continue;
            }
            let idx = match self.chat_of_task(&id) {
                Ok(idx) => idx,
                Err(_) => self.open_part(call, &id, &part, started),
            };
            show_part(&mut self.chats[idx], &id, part, call_end);
        }
    }

    /// A call ends or goes away on many paths: its result, a stop, a loss, a
    /// delete, a rewind. Chasing each one is how a part ends up spinning under
    /// a finished call forever. So every wake looks for parts left behind
    /// instead: one still going under a finished call, or one whose call is
    /// gone.
    pub(crate) fn settle_stranded_parts(&mut self) {
        let mut stranded: Vec<Arc<str>> = Vec::new();
        for chat in &self.chats {
            let Some(call) = chat.part_of() else {
                continue;
            };
            let left_behind = match self.chat_of_task(call) {
                Ok(idx) => self.chats[idx].is_finished() && !chat.is_finished(),
                Err(_) => true,
            };
            if left_behind && !stranded.contains(call) {
                stranded.push(Arc::clone(call));
            }
        }
        for call in stranded {
            self.sync_parts(&call);
        }
    }

    /// Runs at every run's end. A call that did not move by then never will,
    /// and its report holds on to the bodies of all its pieces.
    pub(super) fn forget_untasked_parts(&mut self) {
        let chats = &self.chats;
        self.tool_parts.retain(|call, _| {
            chats
                .iter()
                .any(|chat| chat.task_id().is_some_and(|task| **task == *call))
        });
    }

    fn open_part(
        &mut self,
        call: &str,
        id: &str,
        part: &ToolPart,
        started: Option<SystemTime>,
    ) -> usize {
        let mut chat = Chat::new(
            self.state.session.id,
            Some(id),
            part.name.clone(),
            self.ui_config.clone(),
            self.lua_event_handle.clone(),
        );
        chat.plugin = Some(tool_owner(&part.tool));
        chat.parent = Some(TaskParent::Part(Arc::from(call)));
        chat.clock = started.map(|started| TaskClock {
            started,
            ended: None,
        });
        chat.messages_panel.push(DisplayMessage::new(
            DisplayRole::Tool(Box::new(ToolRole {
                id: id.to_owned(),
                status: ToolStatus::InProgress,
                name: Arc::clone(&part.tool),
            })),
            part.name.clone(),
        ));
        self.chats.push(chat);
        self.chats.len() - 1
    }

    /// A subagent whose call moved on becomes a task of {plugin}. Off the
    /// turn's `chat_index`, neither the turn's end nor Esc in the main chat
    /// sweeps it, and it keeps working. A chat that has an owner keeps it, so
    /// the receipt and the subagent's first plugin event adopt in either
    /// order.
    ///
    /// A move racing Esc is adopted after the turn's sweep ended the chat and
    /// let go of it. Its own result waits for the adoption, see `deliver`, so
    /// an ending on a chat the turn no longer holds is the sweep's alone, and
    /// it is taken back.
    pub(super) fn adopt_subagent(&mut self, idx: usize, plugin: &Arc<str>) {
        let chat = &mut self.chats[idx];
        if idx == MAIN_CHAT || chat.plugin.is_some() {
            return;
        }
        chat.plugin = Some(Arc::clone(plugin));
        let on_turn = chat
            .task_id()
            .is_some_and(|id| self.chat_index.remove(&**id).is_some());
        if !on_turn {
            chat.reopen();
        }
    }

    /// The plugin a task answers to, for an event that came the run's way.
    /// A subagent still on the turn is in `chat_index`, which spares the walk.
    pub(super) fn task_plugin(&self, id: &str) -> Option<Arc<str>> {
        if self.chat_index.contains_key(id) {
            return None;
        }
        let idx = self.chat_of_task(id).ok()?;
        self.chats[idx].plugin.clone()
    }

    /// The tasks quitting, `/new` or a rewind would end, as opposed to the
    /// tool tasks a turn owns. Counted the way `/tasks` lists them.
    pub(crate) fn running_background_tasks(&self) -> impl Iterator<Item = &Chat> {
        self.chats.iter().filter(|chat| {
            chat.plugin.is_some()
                && chat.task_status() == TaskStatus::Working
                && !self.is_wrapper(chat)
        })
    }

    /// What the agent still waits on, counted the way `/tasks` lists it. Only
    /// receipts the model holds count, since a plugin's own sessions wake
    /// nobody. A moved batch is its running parts, and a receipt with no tab,
    /// like a moved `bash`, is still one.
    pub(crate) fn awaited_tasks(&self) -> usize {
        self.live_mailbox()
            .map(SessionMailbox::outstanding_receipts)
            .unwrap_or_default()
            .iter()
            .map(|receipt| {
                self.running_background_tasks()
                    .filter(|task| task.receipt().is_some_and(|call| **call == **receipt))
                    .count()
                    .max(1)
            })
            .sum()
    }

    /// One rule decides what `/tasks` lists and what every count counts, so
    /// they never disagree. A call that runs other tasks, like a moved batch,
    /// is shown through them, since each one reports to the model on its own.
    /// It counts as itself again when it still works but none of them does,
    /// like right before its final reply, so no count misses running work.
    fn is_wrapper(&self, chat: &Chat) -> bool {
        let Some(id) = chat.task_id() else {
            return false;
        };
        let working = |task: &Chat| task.task_status() == TaskStatus::Working;
        let mut children = self
            .chats
            .iter()
            .filter(|child| child.parent.as_ref().map(TaskParent::call) == Some(id))
            .peekable();
        children.peek().is_some() && (!working(chat) || children.any(working))
    }

    /// Subagent chats only, in chat order.
    pub(crate) fn task_states(&self) -> impl Iterator<Item = TaskState<'_>> {
        self.chats.iter().filter_map(|chat| {
            Some(TaskState {
                id: chat.task_id()?,
                name: &chat.name,
                status: chat.task_status(),
                plugin: chat.plugin.as_ref(),
            })
        })
    }

    /// The same walk widened to every chat, so the main chat at index 0 lands
    /// first on its own and no extra code path has to place it.
    pub(crate) fn tasks(&self) -> Vec<TaskInfo> {
        self.chats
            .iter()
            .enumerate()
            .map(|(idx, chat)| TaskInfo {
                id: chat.task_id_or_main(),
                session: self.state.session.id,
                name: chat.name.clone(),
                status: chat.task_id().map(|_| chat.task_status()),
                plugin: chat.plugin.clone(),
                tool: chat
                    .task_id()
                    .and_then(|id| self.chats[MAIN_CHAT].messages_panel.tool_name(id)),
                parent: chat.parent.as_ref().map(TaskParent::call).cloned(),
                part: chat.part_of().is_some(),
                wrapper: self.is_wrapper(chat),
                focused: idx == self.active_chat,
                started_at: chat.clock.as_ref().and_then(TaskClock::started_at),
                ended_at: chat.clock.as_ref().and_then(TaskClock::ended_at),
                model: chat.model_id.clone(),
                recent: chat.messages_panel.recent_steps(24),
            })
            .collect()
    }

    /// The task whose transcript is on screen, in the ids `project.task` uses.
    pub(crate) fn active_task_id(&self) -> Arc<str> {
        self.chats[self.active_chat].task_id_or_main()
    }

    pub(crate) fn focus_task(&mut self, id: &str) -> Result<(), String> {
        let idx = self.chat_of_task(id)?;
        self.set_active_chat(idx);
        Ok(())
    }

    /// A tool task can be stopped only while its turn still routes to it. A
    /// plugin task can be stopped any time it is alive, idle included. A part
    /// has no run of its own, so stopping it stops its whole call.
    pub(crate) fn stop_task(&mut self, id: &str) -> Result<Action, String> {
        let idx = self.chat_of_task(id)?;
        if let Some(call) = self.chats[idx].part_of() {
            let call = Arc::clone(call);
            return self.stop_task(&call);
        }
        if idx == 0 {
            return Err(MAIN_STOP_ERR.to_owned());
        }
        let chat = &mut self.chats[idx];
        let live = !chat.is_finished();
        let action = match &chat.plugin {
            Some(plugin) if live => Action::CancelPluginTask {
                id: id.to_owned(),
                plugin: Arc::clone(plugin),
            },
            None if live && self.chat_index.get(id) == Some(&idx) => Action::CancelSubagent {
                tool_use_id: id.to_owned(),
            },
            _ => return Err(format!("{NOT_RUNNING_ERR}{id}")),
        };
        self.end_task(id, BackgroundOutcome::Cancelled);
        Ok(action)
    }

    /// Ends task `id` before its final result, if one ever comes. The user or
    /// the model stopped it, or the host lost it (`UiAction::PluginTaskEnded`).
    /// The subagents it started go down with it, since their own end comes
    /// later and would read as a plain finish. The badge settles now too,
    /// because the tab and its final result may be gone before the call
    /// honours the stop.
    pub(crate) fn end_task(&mut self, id: &str, outcome: BackgroundOutcome) {
        let (ending, text) = tab_ending(outcome);
        for chat in &mut self.chats {
            let Some(task) = chat.task_id() else {
                continue;
            };
            let started_by_it =
                matches!(&chat.parent, Some(TaskParent::Started(call)) if **call == *id);
            if (**task == *id || started_by_it) && !chat.is_finished() {
                self.permission_prompt.drop_subagent(task);
                chat.end_early(ending, text);
            }
        }
        self.set_badge_outcome(id, outcome);
    }

    /// The picker sends the session its row came from. By the time the stop
    /// lands the user may have switched to another session, where the same
    /// task id can name a different task.
    pub(crate) fn stop_task_in_session(
        &mut self,
        id: &str,
        session: &str,
    ) -> Result<Action, String> {
        if self.state.session.id.to_string() != session {
            return Err(format!("{SESSION_CHANGED_ERR}{session}"));
        }
        self.stop_task(id)
    }

    /// Drops a finished subagent chat and its stored transcript, so a reload
    /// cannot bring it back. A running task is refused, since its agent would
    /// keep writing into a chat that is gone.
    pub(crate) fn remove_task(&mut self, id: &str) -> Result<(), String> {
        let pos = self.chat_of_task(id)?;
        if pos == 0 {
            return Err(MAIN_DELETE_ERR.to_owned());
        }
        if !self.chats[pos].is_finished() {
            return Err(format!("{RUNNING_DELETE_ERR}{id}"));
        }

        self.remove_chat_at(pos);
        self.state.session_mut().remove_subagent(id, |m| {
            m.tool_uses()
                .map(|(tool_id, _, _)| tool_id.to_owned())
                .collect()
        });
        self.deleted_tasks.insert(id.to_owned());
        self.tool_parts.remove(id);
        Ok(())
    }

    /// Takes out every chat {doomed} picks, the main chat never among them.
    fn remove_chats(&mut self, doomed: impl Fn(&Chat) -> bool) {
        for pos in (1..self.chats.len()).rev() {
            if doomed(&self.chats[pos]) {
                self.remove_chat_at(pos);
            }
        }
    }

    /// Keeps the active chat and `chat_index` on the chats they pointed at.
    fn remove_chat_at(&mut self, pos: usize) {
        // Step off through `set_active_chat`, or the box keeps the removed
        // chat's draft and the draft of the chat we land on stays parked.
        if self.active_chat == pos {
            self.set_active_chat(pos - 1);
        }
        self.chats.remove(pos);
        if self.active_chat > pos {
            self.active_chat -= 1;
        }
        self.chat_index.retain(|_, idx| {
            let keep = *idx != pos;
            if *idx > pos {
                *idx -= 1;
            }
            keep
        });
    }

    /// Tasks are looked up by id, never by position and never through
    /// `chat_index`, a routing cache wiped at the end of every turn and left
    /// by an adopted subagent.
    pub(super) fn chat_of_task(&self, id: &str) -> Result<usize, String> {
        if id == MAIN_TASK_ID {
            return Ok(0);
        }
        self.chats
            .iter()
            .position(|chat| chat.task_id().is_some_and(|task_id| &**task_id == id))
            .ok_or_else(|| format!("{UNKNOWN_TASK_ERR}{id}"))
    }
}

/// What the last frame saw of a task: enough to announce its end once its
/// tab is gone.
struct SeenTask {
    id: Arc<str>,
    name: String,
    status: TaskStatus,
    plugin: Option<Arc<str>>,
}

/// The tasks of one session as the last frame saw them, keyed by id, because
/// a session reset reuses positions.
#[derive(Default)]
pub(crate) struct TaskWatch {
    session: Option<ProjectId>,
    tasks: Vec<SeenTask>,
}

impl TaskWatch {
    /// Fires when a known task changes status, or when a new live task
    /// appears. A task first seen already finished is recorded quietly, so a
    /// restored session does not replay yesterday's tasks. A live task whose
    /// tab went in between, as a rewind's stop takes it, ends as cancelled:
    /// only a stop takes a live tab. A session swapped under the tab starts
    /// over quietly, since `SessionReset` already speaks for the old one.
    pub(crate) fn diff<'a>(
        &mut self,
        session: ProjectId,
        current: impl Iterator<Item = TaskState<'a>>,
        mut emit: impl FnMut(TaskState<'_>),
    ) {
        if self.session.replace(session) != Some(session) {
            self.tasks.clear();
        }
        let mut next = Vec::with_capacity(self.tasks.len());
        for task in current {
            let seen = self
                .tasks
                .iter()
                .position(|seen| seen.id == *task.id)
                .map(|at| self.tasks.swap_remove(at));
            let announce = seen
                .as_ref()
                .map_or_else(|| task.status.is_live(), |seen| seen.status != task.status);
            if announce {
                emit(task);
            }
            let mut seen = seen.unwrap_or_else(|| SeenTask {
                id: Arc::clone(task.id),
                name: String::new(),
                status: task.status,
                plugin: None,
            });
            if seen.name != task.name {
                task.name.clone_into(&mut seen.name);
            }
            seen.status = task.status;
            seen.plugin = task.plugin.cloned();
            next.push(seen);
        }
        for gone in self.tasks.drain(..).filter(|seen| seen.status.is_live()) {
            emit(TaskState {
                id: &gone.id,
                name: &gone.name,
                status: TaskStatus::Cancelled,
                plugin: gone.plugin.as_ref(),
            });
        }
        self.tasks = next;
    }
}
