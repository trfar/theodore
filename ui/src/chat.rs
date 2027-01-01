//! Rebuilds display messages from stored sessions. Tool outputs get syntax
//! highlighted, missing outputs fall back to plain text from `ToolResult`.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::mpsc::UnboundedSender;

use crate::app::tasks::{TaskClock, TaskOutcome, TaskParent, TaskStatus};
use crate::components::input::Draft;
use crate::components::messages::{MessagesPanel, PromptProgress};
use crate::components::tool_display::append_annotation;
use crate::components::{
    BackgroundOutcome, DisplayMessage, DisplayRole, NoticeDetail, ToolRole,
    ToolStatus,
};
use crate::markdown::truncate_output;


use agent::tools::{MAIN_TASK_ID, ToolInvocation, ToolRegistry};
use agent::types::ALLOWED_BY;
use agent::{
    AgentEvent, BufferSnapshot, DisplayItem, SessionControl, SteerKind, ToolDoneEvent,
    ToolOutput, ToolStartEvent, display_order, observation_detail,
};
use config::{ToolOutputLines, UiConfig};
use lua::{ChatItem, ChatItemStatus, LuaCommandInfo};
use providers::{ContentBlock, ImageSource, Message, RequestOptions, Role, format_tokens};
use storage::id::ProjectId;
use ratatui::Frame;
use ratatui::layout::Rect;




pub(crate) const DONE_TEXT: &str = "Done!";
pub(crate) const ERROR_TEXT: &str = "Error";
pub(crate) const CANCELLED_TEXT: &str = "Cancelled";
const COMPACTING_TEXT: &str = "Compacting...";
pub(crate) const LOST_TEXT: &str = "Lost";
/// One notice per streak: a wedged model can spend twenty nudges, and twenty
/// identical bubbles bury the conversation they are about.
const NUDGE_TEXT: &str = "Model stalled after tool calls, nudging...";
const REWRITTEN_PREFIX: &str = "A plugin rewrote this message. The model got:";
const DROPPED_PREFIX: &str = "A plugin kept this message from the model:";
const CONTINUED_PREFIX: &str = "A plugin kept the agent going:";
const COMPACT_DEFERRED_PREFIX: &str =
    "A plugin paused an automatic compaction. The model was told:";
const COMPACT_CONTINUED_PREFIX: &str = "A plugin told the model after the compaction:";
pub(crate) const INBOX_DROPPED_SUFFIX: &str =
    " queued message(s) dropped: the subagent finished first";

pub enum ChatEventResult {
    Continue,
    Done,
    Error(String),
}

/// A call this chat's agent started that has not reported done.
pub(crate) struct RunningCall {
    pub(crate) id: String,
    pub(crate) tool: Arc<str>,
}

pub struct Chat {
    pub name: String,
    /// The plugin that opened this task with `project.agent.session`. A tool task
    /// has none: it lives for one turn of the main chat and is swept with it,
    /// while a plugin task answers only to its plugin and to Esc in its tab.
    pub(crate) plugin: Option<Arc<str>>,
    /// A plugin task between runs: its run ended, its session did not. Kept
    /// by [`Self::track_run`] from the runs' own events.
    pub(crate) idle: bool,
    /// Its run waits on expired credentials for the user's Enter. Any later
    /// event of the run, or the chat's end, lifts it, so it never goes stale.
    pub(crate) auth_parked: bool,
    /// Shows a call moved off its turn. The call is out until its final
    /// result, whatever its runs do in between, so it never reads idle.
    pub(crate) backs_moved_call: bool,
    /// The moved call `/tasks` lists this task under.
    pub(crate) parent: Option<TaskParent>,
    pub(crate) clock: Option<TaskClock>,
    pub context_size: u32,
    pub model_id: Option<String>,
    /// A subagent's own settings; `None` on the main chat, which reads the
    /// session's.
    pub opts: Option<RequestOptions>,
    /// A running subagent's control, whose inbox takes messages typed in its
    /// chat. Taken when the chat finishes, since nothing would drain it after
    /// that.
    pub(crate) control: Option<Arc<SessionControl>>,
    /// Where a subagent's permission answers go. It lives until the chat
    /// finishes, not the turn, so a subagent moved off its turn can still be
    /// answered.
    pub(crate) answer_tx: Option<UnboundedSender<String>>,
    /// Parked while another chat is in front, see `App::set_active_chat`.
    pub(crate) draft: Draft,
    pending_turn_usage: Option<String>,
    pub(crate) messages_panel: MessagesPanel,
    /// The ending and the index of the bubble announcing it, so a later, better
    /// informed outcome can fix that bubble instead of appending a second one.
    finish: Option<(TaskOutcome, usize)>,
    /// Candidates only: a row can stop running without a `ToolDone` (a cancel,
    /// a retry), so [`Self::running_calls`] checks each against its row.
    running_calls: Vec<RunningCall>,
}

impl Chat {
    /// A chat belongs to one session for life: every path that changes
    /// `App::state.session` rebuilds the chats after the swap. `task_id` is
    /// `None` for the main chat, the subagent's `tool_use_id` otherwise.
    pub fn new(
        session_id: ProjectId,
        task_id: Option<&str>,
        name: String,
        ui_config: UiConfig,
        lua_event_handle: lua::EventHandle,
    ) -> Self {
        let mut messages_panel = MessagesPanel::new(ui_config, lua_event_handle);
        messages_panel.set_chat(session_id, task_id.map(Arc::from));
        Self {
            name,
            plugin: None,
            idle: false,
            auth_parked: false,
            backs_moved_call: false,
            parent: None,
            clock: None,
            context_size: 0,
            model_id: None,
            opts: None,
            control: None,
            answer_tx: None,
            draft: Draft::default(),
            pending_turn_usage: None,
            messages_panel,
            finish: None,
            running_calls: Vec::new(),
        }
    }

    /// The handle `project.task` addresses a task by, see `app::tasks`.
    pub(crate) fn task_id(&self) -> Option<&Arc<str>> {
        self.messages_panel.task_id()
    }

    pub(crate) fn request_restores(&mut self) {
        self.messages_panel.request_restores();
    }

    pub(crate) fn defer_restores(&mut self) {
        self.messages_panel.defer_restores();
    }

    pub(crate) fn task_id_or_main(&self) -> Arc<str> {
        self.task_id()
            .map_or_else(|| Arc::from(MAIN_TASK_ID), Arc::clone)
    }

    pub(crate) fn task_status(&self) -> TaskStatus {
        match self.finish {
            Some((outcome, _)) => outcome.into(),
            None if self.idle && !self.backs_moved_call => TaskStatus::Idle,
            None => TaskStatus::Working,
        }
    }

    /// A plugin task that still answers to its plugin. Its session lives in
    /// the Lua host, so neither a rewind nor a reload of the chrome ends it.
    pub(crate) fn is_live_plugin_task_of(&self, session: ProjectId) -> bool {
        self.plugin.is_some()
            && !self.is_finished()
            && self.messages_panel.session_id() == Some(session)
    }

    /// A run is working from any event of its own to its `Done` or `Error`.
    /// A run woken by a moved call's result opens without a prompt, so no
    /// single event marks the start. What trails a run, its transcript, its
    /// close and frozen renders, says nothing either way. Only a plugin task
    /// goes idle, but any run's own event means it no longer waits on auth.
    pub(crate) fn track_run(&mut self, event: &AgentEvent) {
        let idle = match event {
            AgentEvent::Done { .. } | AgentEvent::Error { .. } => true,
            AgentEvent::SubagentHistory { .. }
            | AgentEvent::StreamClosed
            | AgentEvent::ToolSnapshot { .. }
            | AgentEvent::ToolHeaderSnapshot { .. }
            | AgentEvent::LiveToolBuf { .. } => return,
            _ => false,
        };
        self.auth_parked = false;
        if self.plugin.is_some() {
            self.idle = idle;
        }
    }

    pub fn set_pending_turn_usage(&mut self, usage: String) {
        self.pending_turn_usage = Some(usage);
    }

    pub(crate) fn set_restore_channel(&mut self, event_tx: Option<agent::EventSender>) {
        self.messages_panel.set_restore_channel(event_tx);
    }

    pub fn handle_event(&mut self, event: AgentEvent) -> ChatEventResult {
        match event {
            AgentEvent::ThinkingDelta { text } => {
                self.messages_panel.set_prompt_progress(None);
                self.messages_panel.thinking_delta(&text);
            }
            AgentEvent::TextDelta { text } => {
                self.messages_panel.set_prompt_progress(None);
                self.messages_panel.text_delta(&text);
            }
            AgentEvent::ToolPending { id, name } => self.messages_panel.tool_pending(id, &name),
            AgentEvent::ToolStart(e) => {
                if !self.running_calls.iter().any(|call| call.id == e.id) {
                    self.running_calls.push(RunningCall {
                        id: e.id.clone(),
                        tool: Arc::clone(&e.tool),
                    });
                }
                self.messages_panel.tool_start(*e);
            }
            AgentEvent::ToolOutput { id, content } => {
                self.messages_panel.tool_output(&id, &content)
            }
            AgentEvent::ToolDone(e) => {
                self.running_calls.retain(|call| call.id != e.id);
                self.messages_panel.tool_done(*e);
            }
            AgentEvent::TurnComplete(turn) => {
                for block in turn.message.content {
                    if let ContentBlock::Image { source } = block {
                        self.messages_panel.flush();
                        self.messages_panel.push(DisplayMessage::with_images(
                            DisplayRole::Assistant,
                            String::new(),
                            vec![source],
                        ));
                    }
                }
            }
            AgentEvent::ToolResultsSubmitted { .. } => {
                if let Some(usage) = self.pending_turn_usage.take() {
                    self.messages_panel.set_turn_usage_on_last_tool(usage);
                }
            }
            AgentEvent::AutoCompacting { .. } => {}
            AgentEvent::CompactionStarted => {
                self.messages_panel.flush();
                self.messages_panel.push(DisplayMessage::new(
                    DisplayRole::Assistant,
                    COMPACTING_TEXT.into(),
                ));
            }
            AgentEvent::CompactionDone {
                context_size_before,
                context_size_after,
                duration_ms,
                ..
            } => {
                self.messages_panel.flush();
                self.messages_panel.push(DisplayMessage::new(
                    DisplayRole::Notice,
                    format!(
                        "Compacted in {:.1}s · context {} → {} tokens",
                        Duration::from_millis(duration_ms).as_secs_f64(),
                        format_tokens(context_size_before),
                        format_tokens(context_size_after),
                    ),
                ));
            }
            // The App takes these before they reach a chat.
            AgentEvent::QueueItemConsumed { .. }
            | AgentEvent::PermissionRequest { .. }
            | AgentEvent::QuestionRequest { .. }
            | AgentEvent::AuthRequired
            | AgentEvent::Retry { .. } => {}
            AgentEvent::QueueDrained => {}
            AgentEvent::ToolMovable { id, movable } => {
                self.messages_panel.set_tool_movable(&id, movable);
            }
            // Parts belong to `/tasks`, which the App keeps, never to a transcript.
            AgentEvent::ToolParts { .. } => {}
            AgentEvent::Done { .. } => {
                self.messages_panel.flush();
                return ChatEventResult::Done;
            }
            AgentEvent::Error { message, .. } => {
                self.messages_panel.flush();
                return ChatEventResult::Error(message);
            }
            AgentEvent::Steered { kind, text } => {
                let prefix = match kind {
                    SteerKind::MessageRewritten => REWRITTEN_PREFIX,
                    SteerKind::MessageDropped => DROPPED_PREFIX,
                    SteerKind::Continued => CONTINUED_PREFIX,
                    SteerKind::CompactDeferred => COMPACT_DEFERRED_PREFIX,
                    SteerKind::CompactContinued => COMPACT_CONTINUED_PREFIX,
                };
                self.messages_panel.flush();
                self.messages_panel.push(DisplayMessage::new(
                    DisplayRole::Assistant,
                    format!("{prefix}\n\n{text}"),
                ));
            }
            AgentEvent::AllowedByPlugin { id, plugin } => self
                .messages_panel
                .annotate_tool(&id, &format!("{ALLOWED_BY} {plugin}")),
            AgentEvent::ToolSnapshot {
                id,
                snapshot,
                theme_gen,
            } => {
                self.messages_panel.tool_snapshot(&id, snapshot, theme_gen);
            }
            AgentEvent::ToolHeaderSnapshot {
                id,
                snapshot,
                theme_gen,
            } => {
                self.messages_panel
                    .tool_header_snapshot(&id, snapshot, theme_gen);
            }
            AgentEvent::Nudge => {
                self.messages_panel.flush();
                if self.messages_panel.last_message_text() != NUDGE_TEXT {
                    self.messages_panel.push(DisplayMessage::new(
                        DisplayRole::Assistant,
                        NUDGE_TEXT.into(),
                    ));
                }
            }
            AgentEvent::Notice { text } => {
                self.messages_panel.flush();
                self.messages_panel
                    .push(DisplayMessage::new(DisplayRole::Notice, text));
            }
            AgentEvent::ObservationLine {
                text,
                detail,
                markdown,
                end,
            } => {
                self.messages_panel.flush();
                self.messages_panel.push(task_notice(
                    text,
                    detail.map(|text| NoticeDetail { text, markdown }),
                    end.map(BackgroundOutcome::from),
                ));
            }
            AgentEvent::SubagentHistory { .. } | AgentEvent::StreamClosed => {}
            AgentEvent::LiveToolBuf { id, body } => {
                self.messages_panel.register_live_buf(id, body);
            }
            AgentEvent::PromptProgress {
                processed,
                total,
                cache,
            } => {
                self.messages_panel
                    .set_prompt_progress((processed < total).then_some(PromptProgress {
                        processed,
                        total,
                        cache,
                    }));
            }
        }
        ChatEventResult::Continue
    }

    pub fn view(
        &mut self,
        frame: &mut Frame,
        area: Rect,
        has_selection: bool,
        images_visible: bool,
        lua_commands: &[LuaCommandInfo],
    ) {
        self.messages_panel
            .view(frame, area, has_selection, images_visible, lua_commands);
    }

    pub fn tool_snapshot(
        &mut self,
        tool_id: &str,
        snapshot: BufferSnapshot,
        theme_gen: Option<u64>,
    ) {
        self.messages_panel
            .tool_snapshot(tool_id, snapshot, theme_gen);
    }

    pub fn push(&mut self, msg: DisplayMessage) {
        self.messages_panel.push(msg);
    }

    /// Ends the task before its work says so, after a stop or a loss. Rows
    /// still in progress would never hear back, so they are cancelled here.
    pub(crate) fn end_early(&mut self, outcome: TaskOutcome, text: &str) {
        self.messages_panel.flush();
        self.messages_panel.cancel_in_progress();
        self.mark_finished(outcome, text);
    }

    /// Like [`Self::mark_finished`], but the latest word wins. A part's tab
    /// only mirrors reports, and a report that lands after its call ended
    /// knows better than the call did.
    pub(crate) fn end_as(&mut self, outcome: TaskOutcome, text: &str) {
        match self.finish {
            Some((previous, _)) if previous == outcome => {}
            Some((_, bubble)) => {
                self.finish = Some((outcome, bubble));
                self.messages_panel
                    .replace(bubble, DisplayMessage::new(outcome.role(), text.into()));
            }
            None => self.mark_finished(outcome, text),
        }
    }

    pub(crate) fn finish_outcome(&self) -> Option<TaskOutcome> {
        self.finish.map(|(outcome, _)| outcome)
    }

    /// The call this tab is a part of, see [`TaskParent::Part`].
    pub(crate) fn part_of(&self) -> Option<&Arc<str>> {
        match &self.parent {
            Some(TaskParent::Part(call)) => Some(call),
            _ => None,
        }
    }

    /// The call whose receipt the model holds for this task. A batch child
    /// goes by its batch, since only the batch has a receipt.
    pub(crate) fn receipt(&self) -> Option<&Arc<str>> {
        self.parent
            .as_ref()
            .map(TaskParent::call)
            .or(self.task_id())
    }

    /// Ends the transcript with the bubble [`TaskOutcome::role`] picks. A chat
    /// only ever grows one ending, but a caller who knows more than the one who
    /// got here first rewrites it in place. See [`TaskOutcome::refines`].
    pub(crate) fn mark_finished(&mut self, outcome: TaskOutcome, text: &str) {
        if let Some((previous, bubble)) = self.finish {
            if outcome.refines(previous) {
                self.finish = Some((outcome, bubble));
                self.messages_panel
                    .replace(bubble, DisplayMessage::new(outcome.role(), text.into()));
            }
            return;
        }
        self.messages_panel.flush();
        self.answer_tx = None;
        self.auth_parked = false;
        if let Some(clock) = &mut self.clock {
            clock.stop();
        }
        let undelivered = self.control.take().map_or(0, |control| control.len());
        if undelivered > 0 {
            self.messages_panel.push(DisplayMessage::new(
                DisplayRole::Error,
                format!("{undelivered}{INBOX_DROPPED_SUFFIX}"),
            ));
        }
        let bubble = self
            .messages_panel
            .push(DisplayMessage::new(outcome.role(), text.into()));
        self.finish = Some((outcome, bubble));
    }

    /// Takes back an ending the turn wrote for a task that outlived it. Its
    /// bubble stays as the record of that Esc. The next event naming the task
    /// brings back the senders the ending dropped.
    pub(crate) fn reopen(&mut self) {
        self.finish = None;
        if let Some(clock) = &mut self.clock {
            clock.resume();
        }
    }

    pub fn is_finished(&self) -> bool {
        self.finish.is_some()
    }

    /// A moved call's task has no inbox, a finished one nothing to read it.
    pub(crate) fn takes_messages(&self) -> bool {
        self.control.is_some() && !self.is_finished()
    }

    /// A plugin-owned transcript item: `running` creates or re-titles a
    /// spinner item, a terminal status closes it, creating the row when its
    /// running call never reached the transcript.
    pub(crate) fn apply_chat_item(&mut self, item: &ChatItem) {
        match item.status {
            ChatItemStatus::Running => self.messages_panel.plugin_item_start(item),
            ChatItemStatus::Done | ChatItemStatus::Failed | ChatItemStatus::Cancelled => {
                self.messages_panel.plugin_item_finish(item);
            }
        }
    }

    /// The calls still running now, oldest first.
    pub(crate) fn running_calls(&mut self) -> &[RunningCall] {
        let panel = &self.messages_panel;
        self.running_calls.retain(|call| {
            panel.tool_message(&call.id).is_some_and(|msg| {
                matches!(&msg.role, DisplayRole::Tool(t) if t.status == ToolStatus::InProgress)
            })
        });
        &self.running_calls
    }

    pub fn load_messages(&mut self, msgs: Vec<DisplayMessage>) {
        self.running_calls.clear();
        self.messages_panel.load_messages(msgs);
    }

    /// Whether the transcript already shows what the subagent was asked.
    pub fn push_user_message(&mut self, text: impl Into<String>) {
        self.messages_panel
            .push(DisplayMessage::new(DisplayRole::User, text.into()));
    }

    /// Flush, push, and re-pin scroll in one shot to avoid
    /// the one-frame hop where the bubble briefly lands in the wrong row.
    pub fn show_user_message(&mut self, text: impl Into<String>, images: Vec<ImageSource>) {
        self.messages_panel.flush();
        self.messages_panel.push(DisplayMessage::with_images(
            DisplayRole::User,
            text.into(),
            images,
        ));
        self.messages_panel.enable_auto_scroll();
    }

    pub fn shell_tool_start(&mut self, event: ToolStartEvent) {
        self.messages_panel.tool_start(event);
    }

    pub fn shell_tool_output(&mut self, id: &str, content: &str) {
        self.messages_panel.tool_output(id, content);
    }

    pub fn shell_tool_done(&mut self, event: ToolDoneEvent) {
        self.messages_panel.tool_done(event);
    }
}

pub fn history_to_display(
    messages: &[Message],
    tool_outputs: &HashMap<String, Arc<ToolOutput>>,
    tool_output_lines: &ToolOutputLines,
) -> Vec<DisplayMessage> {
    let results = build_tool_results_map(messages);
    let mut display = Vec::new();
    for item in display_order(messages) {
        let msg = match item {
            DisplayItem::Message(msg) => msg,
            DisplayItem::ObservationLine { index, text } => {
                let message = &messages[index];
                display.push(task_notice(
                    text.to_owned(),
                    observation_detail(message).map(|text| NoticeDetail {
                        text: text.to_owned(),
                        markdown: message.markdown,
                    }),
                    message.answered().map(|settled| settled.end.into()),
                ));
                continue;
            }
        };
        if msg.is_context_update() || msg.is_observation() {
            continue;
        }
        match msg.role {
            Role::User => {
                // An empty `display_text` marks a message the transcript never
                // shows, so its attachments must not sneak in either.
                if msg.display_text.as_deref() == Some("") {
                    continue;
                }
                let images = user_images(msg);
                let text = msg.user_text();
                if text.is_some() || !images.is_empty() {
                    display.push(DisplayMessage::with_images(
                        DisplayRole::User,
                        text.unwrap_or_default().to_owned(),
                        images,
                    ));
                }
            }
            Role::Assistant => {
                for block in &msg.content {
                    match block {
                        ContentBlock::Text { text } if !text.is_empty() => {
                            display.push(DisplayMessage::new(DisplayRole::Assistant, text.clone()));
                        }
                        ContentBlock::Image { source } => {
                            display.push(DisplayMessage::with_images(
                                DisplayRole::Assistant,
                                String::new(),
                                vec![source.clone()],
                            ));
                        }
                        ContentBlock::Thinking { thinking, .. } if !thinking.is_empty() => {
                            display
                                .push(DisplayMessage::new(DisplayRole::Thinking, thinking.clone()));
                        }
                        ContentBlock::ToolUse {
                            id, name, input, ..
                        } => {
                            let static_name = name.as_str();
                            let reg = ToolRegistry::global();
                            let tool_call: Option<Box<dyn ToolInvocation>> =
                                reg.get(name).and_then(|entry| entry.try_parse(input));
                            let summary = reg.resolve_header(name, input);
                            let (status, result_text) = results
                                .get(id.as_str())
                                .map(|(err, text)| {
                                    let s = if *err {
                                        ToolStatus::Error
                                    } else {
                                        ToolStatus::Success
                                    };
                                    (s, Some(&**text))
                                })
                                .unwrap_or((ToolStatus::Success, None));
                            let stored = tool_outputs.get(id.as_str());
                            let (text, truncated_lines, tool_output, mut annotation) =
                                build_loaded_tool(
                                    static_name,
                                    &summary,
                                    stored.cloned(),
                                    result_text,
                                    tool_output_lines,
                                );
                            if let Some(ta) =
                                tool_call.as_deref().and_then(|tc| tc.start_annotation())
                            {
                                append_annotation(&mut annotation, &ta);
                            }
                            display.push(DisplayMessage {
                                role: DisplayRole::Tool(Box::new(ToolRole {
                                    id: id.clone(),
                                    status,
                                    name: static_name.into(),
                                })),
                                text,
                                images: Vec::new(),
                                tool_input: None,
                                tool_raw_input: Some(Arc::new(input.clone())),
                                tool_output,
                                live_output: None,
                                annotation,
                                plan_path: None,
                                timestamp: None,
                                turn_usage: None,
                                truncated_lines,
                                render_snapshot: None,
                                render_header: None,
                                snapshot_theme_gen: 0,
                                thinking_expanded: false,
                                movable: false,
                                background: None,
                                detail: None,
                                detail_expanded: false,
                                task_end: None,
                            });
                        }
                        _ => {}
                    }
                }
            }
        }
    }
    display
}

fn task_notice(
    text: String,
    detail: Option<NoticeDetail>,
    task_end: Option<BackgroundOutcome>,
) -> DisplayMessage {
    DisplayMessage {
        detail,
        task_end,
        ..DisplayMessage::new(DisplayRole::Notice, text)
    }
}

/// `ToolResult` is gone after session load, so we rebuild from
/// whatever the `DisplayMessage` kept. A rerender: the transcript was
/// already replayed once, this asks for one call's buf again.
pub(crate) fn restore_item_for(
    msg: &DisplayMessage,
    tool_output_lines: config::ToolOutputLines,
    theme_gen: u64,
) -> Option<lua::RestoreItem> {
    let DisplayRole::Tool(role) = &msg.role else {
        return None;
    };
    let input = msg.tool_raw_input.as_deref()?;
    let stored = msg.tool_output.as_deref()?;
    // Rust draws structured outputs like a diff in full, and a Lua snapshot
    // would swap that for a poorer text view.
    if stored.structured_display_text().is_some() {
        return None;
    }
    let output = stored.as_text();
    let state = stored.state().cloned();
    Some(lua::RestoreItem {
        tool: role.name.clone(),
        tool_use_id: role.id.clone(),
        output,
        input: input.clone(),
        is_error: role.status == ToolStatus::Error,
        tool_output_lines,
        theme_gen: Some(theme_gen),
        clicks: Vec::new(),
        state,
        session_id: None,
        task_id: None,
        reason: lua::RestoreReason::Rerender,
    })
}

/// Mirrors the live `tool_done` path so restored sessions
/// look the same as streamed ones.
fn build_loaded_tool(
    tool: &str,
    summary: &str,
    reconstructed: Option<Arc<ToolOutput>>,
    result_text: Option<&str>,
    tool_output_lines: &ToolOutputLines,
) -> (String, usize, Option<Arc<ToolOutput>>, Option<String>) {
    match reconstructed {
        Some(output) => {
            let annotation = output.annotation();
            (summary.to_owned(), 0, Some(output), annotation)
        }
        None => {
            let result = result_text.unwrap_or("");
            if result.is_empty() {
                return (summary.to_owned(), 0, None, None);
            }
            // Kept like `tool_done` keeps it, so a restore can be built from
            // this message when it scrolls into view.
            let output = Arc::new(ToolOutput::Plain(result.into()));
            let annotation = output.annotation();
            let tr = truncate_output(result, tool_output_lines.get(tool));
            (
                format!("{summary}\n{}", tr.kept),
                tr.skipped,
                Some(output),
                annotation,
            )
        }
    }
}

/// Images the user attached. A tool result also rides in a user message, and
/// its images already render under the tool itself, so those stay out.
fn user_images(msg: &Message) -> Vec<ImageSource> {
    if msg
        .content
        .iter()
        .any(|block| matches!(block, ContentBlock::ToolResult { .. }))
    {
        return Vec::new();
    }
    msg.content
        .iter()
        .filter_map(|block| match block {
            ContentBlock::Image { source } => Some(source.clone()),
            _ => None,
        })
        .collect()
}

fn build_tool_results_map(messages: &[Message]) -> HashMap<&str, (bool, &str)> {
    let mut map = HashMap::new();
    for msg in messages {
        if !matches!(msg.role, Role::User) || msg.is_from_host() {
            continue;
        }
        for block in &msg.content {
            if let ContentBlock::ToolResult {
                tool_use_id,
                content,
                is_error,
                ..
            } = block
            {
                map.insert(tool_use_id.as_str(), (*is_error, content.as_str()));
            }
        }
    }
    map
}
