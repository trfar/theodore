use std::any::Any;
use std::fmt::Write;
use std::slice;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use futures::FutureExt;
use config::ToolKey;
use providers::{
    AgentError, ContentBlock, ImageSource, Message, RequestOptions, Role, StopReason, TaskEnd,
    TokenUsage,
};
use serde::de::Deserializer;
use serde::{Deserialize, Serialize};
use strum::Display;
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};
use tokio::sync::{Notify, watch};

use crate::SessionControl;
pub const NO_FILES_FOUND: &str = "No files found";


#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GrepFileEntry {
    pub path: String,
    pub groups: Vec<GrepMatchGroup>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GrepMatchGroup {
    pub lines: Vec<GrepLine>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GrepLine {
    pub line_nr: usize,
    pub text: String,
    pub is_match: bool,
    /// `text` lost its end to the line limit and closes with a marker the
    /// file does not have.
    #[serde(default)]
    pub cut: bool,
}

impl GrepLine {
    pub fn matched(line_nr: usize, text: impl Into<String>) -> Self {
        Self {
            line_nr,
            text: text.into(),
            is_match: true,
            cut: false,
        }
    }

    pub fn context(line_nr: usize, text: impl Into<String>) -> Self {
        Self {
            line_nr,
            text: text.into(),
            is_match: false,
            cut: false,
        }
    }
}

impl GrepMatchGroup {
    pub fn single(line_nr: usize, text: impl Into<String>) -> Self {
        Self {
            lines: vec![GrepLine::matched(line_nr, text)],
        }
    }

    pub fn match_count(&self) -> usize {
        self.lines.iter().filter(|l| l.is_match).count()
    }
}

impl GrepFileEntry {
    pub fn match_count(&self) -> usize {
        self.groups.iter().map(|g| g.match_count()).sum()
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TodoItem {
    pub content: String,
    pub status: TodoStatus,
    #[serde(default)]
    pub priority: TodoPriority,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum TodoStatus {
    Pending,
    InProgress,
    Completed,
    Cancelled,
}

impl TodoStatus {
    pub fn marker(self) -> &'static str {
        match self {
            Self::Completed => "[✓]",
            Self::InProgress => "[•]",
            Self::Pending => "[ ]",
            Self::Cancelled => "[x]",
        }
    }
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, strum::Display)]
#[serde(rename_all = "snake_case")]
#[strum(serialize_all = "snake_case")]
pub enum TodoPriority {
    High,
    #[default]
    Medium,
    Low,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ToolInput {
    Code {
        language: String,
        code: String,
    },
    /// Nothing produces this anymore (script rendering moved to Lua), but
    /// old persisted sessions still contain it and must keep loading.
    Script {
        language: String,
        code: String,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InstructionBlock {
    pub path: String,
    pub content: String,
}

fn append_instructions(out: &mut String, blocks: &[InstructionBlock]) {
    for block in blocks {
        out.push_str("\n\n---\nInstructions from: ");
        out.push_str(&block.path);
        out.push('\n');
        out.push_str(&block.content);
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct TextOutput {
    pub text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instructions: Option<Vec<InstructionBlock>>,
    /// Structured plugin state saved with the session, so `restore` never
    /// has to re-parse its own llm output.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state: Option<serde_json::Value>,
    /// Pixels the call returned beside its text, in the order `text` marks
    /// them. Each rides to the model as a [`ContentBlock::Image`].
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<ImageSource>,
}

impl From<String> for TextOutput {
    fn from(text: String) -> Self {
        Self {
            text,
            instructions: None,
            state: None,
            images: Vec::new(),
        }
    }
}

impl From<&str> for TextOutput {
    fn from(text: &str) -> Self {
        text.to_owned().into()
    }
}

impl<'de> Deserialize<'de> for TextOutput {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Raw {
            Legacy(String),
            Full {
                text: String,
                #[serde(default)]
                instructions: Option<Vec<InstructionBlock>>,
                #[serde(default)]
                state: Option<serde_json::Value>,
                #[serde(default)]
                images: Vec<ImageSource>,
            },
        }
        match Raw::deserialize(deserializer)? {
            Raw::Legacy(text) => Ok(text.into()),
            Raw::Full {
                text,
                instructions,
                state,
                images,
            } => Ok(Self {
                text,
                instructions,
                state,
                images,
            }),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ToolOutput {
    Plain(TextOutput),
    Markdown(TextOutput),
    ReadCode {
        path: String,
        start_line: usize,
        lines: Vec<String>,
        #[serde(default)]
        total_lines: usize,
        #[serde(default)]
        instructions: Option<Vec<InstructionBlock>>,
    },
    ReadDir(TextOutput),
    Diff {
        path: String,
        before: String,
        after: String,
        summary: String,
    },
    TodoList(Vec<TodoItem>),
    WriteCode {
        path: String,
        byte_count: usize,
        lines: Vec<String>,
    },

    GrepResult {
        entries: Vec<GrepFileEntry>,
    },
    /// Only here so legacy sessions still deserialize. Batch is a Lua
    /// plugin now and stores plain text plus a `state` payload, so the old
    /// per-child `entries` are dropped on load: nothing can render them.
    Batch {
        text: String,
    },
    Instructions {
        blocks: Vec<InstructionBlock>,
    },
    Image {
        source: providers::ImageSource,
        /// Caption for the tool_result block, e.g. "[image: slack.jpeg 222KB]";
        /// the pixels ride separately as a `ContentBlock::Image`.
        text: String,
    },
}

fn counted(n: usize, one: &str, many: &str) -> String {
    format!("{n} {}", if n == 1 { one } else { many })
}

/// Saturating arithmetic so callers can't overflow with any combination of inputs.
fn lines_remaining_after(total: usize, start_line: usize, shown: usize) -> usize {
    let end = start_line.saturating_add(shown).saturating_sub(1);
    total.saturating_sub(end)
}

impl ToolOutput {
    /// Short header suffix summarizing the output, e.g. `12 lines`.
    /// The UI uses it on tool completion, and `project.agent.call_tool` falls
    /// back to it when the tool's reply has no annotation of its own.
    pub fn annotation(&self) -> Option<String> {
        match self {
            Self::ReadCode {
                lines, total_lines, ..
            } => {
                let shown = lines.len();
                if *total_lines > shown {
                    Some(format!("{shown} of {total_lines} lines"))
                } else {
                    Some(counted(shown, "line", "lines"))
                }
            }
            Self::WriteCode { byte_count, .. } => Some(counted(*byte_count, "byte", "bytes")),
            Self::GrepResult { entries } => {
                let matches: usize = entries.iter().map(|e| e.match_count()).sum();
                Some(format!(
                    "{} in {}",
                    counted(matches, "match", "matches"),
                    counted(entries.len(), "file", "files")
                ))
            }
            Self::ReadDir(t) => Some(counted(t.text.lines().count(), "entry", "entries")),
            Self::Plain(text) | Self::Markdown(text) if !text.text.is_empty() => {
                Some(counted(text.text.lines().count(), "line", "lines"))
            }
            Self::Image { text, .. } => Some(
                text.strip_prefix("[image: ")
                    .and_then(|t| t.strip_suffix(']'))
                    .unwrap_or(text)
                    .to_string(),
            ),
            _ => None,
        }
    }

    /// Only here for old persisted sessions that still have `WriteCode`/`Diff` variants.
    /// New code should use `ToolDoneEvent::written_path` instead.
    pub fn written_path(&self) -> Option<&str> {
        match self {
            Self::WriteCode { path, .. } | Self::Diff { path, .. } => Some(path),
            _ => None,
        }
    }

    pub fn instructions(&self) -> Option<&[InstructionBlock]> {
        match self {
            Self::Plain(t) | Self::Markdown(t) | Self::ReadDir(t) => t.instructions.as_deref(),
            Self::ReadCode { instructions, .. } => instructions.as_deref(),
            _ => None,
        }
    }

    pub fn images(&self) -> &[ImageSource] {
        match self {
            Self::Plain(t) | Self::Markdown(t) | Self::ReadDir(t) => &t.images,
            Self::Image { source, .. } => slice::from_ref(source),
            _ => &[],
        }
    }

    pub fn owned_instructions(&self) -> Option<Vec<InstructionBlock>> {
        self.instructions()
            .filter(|b| !b.is_empty())
            .map(|b| b.to_vec())
    }

    pub fn is_markdown(&self) -> bool {
        matches!(self, Self::Markdown(_))
    }

    pub fn state(&self) -> Option<&serde_json::Value> {
        match self {
            Self::Plain(t) | Self::Markdown(t) | Self::ReadDir(t) => t.state.as_ref(),
            _ => None,
        }
    }

    pub fn structured_display_text(&self) -> Option<String> {
        match self {
            Self::Diff { .. }
            | Self::ReadCode { .. }
            | Self::ReadDir(_)
            | Self::WriteCode { .. }
            | Self::GrepResult { .. }
            | Self::TodoList(_) => Some(self.as_display_text()),
            _ => None,
        }
    }

    pub fn is_empty_result(&self) -> bool {
        match self {
            Self::GrepResult { entries } => entries.is_empty(),
            Self::Plain(t) | Self::Markdown(t) | Self::ReadDir(t) => t.text.is_empty(),
            _ => false,
        }
    }

    /// The text a [`HookStage::Output`] hook may read and rewrite, or `None`
    /// when the output has none to lend. Only a plain-text shape with no
    /// `state` qualifies: the other variants render from their own fields, and
    /// a `state` sidecar is saved with the session and re-rendered on restore,
    /// so text a hook redacted would come back verbatim after a restart.
    ///
    /// One accessor for both directions, so a getter and a setter can never
    /// drift into letting a hook read text it cannot write back.
    ///
    /// [`HookStage::Output`]: crate::tools::HookStage::Output
    pub fn filterable_text_mut(&mut self) -> Option<&mut String> {
        match self {
            Self::Plain(t) | Self::Markdown(t) | Self::ReadDir(t) if t.state.is_none() => {
                Some(&mut t.text)
            }
            _ => None,
        }
    }

    /// A hook that denies an output only ever saw its text, so the pixels
    /// beside it go too.
    pub fn drop_images(&mut self) {
        if let Self::Plain(t) | Self::Markdown(t) | Self::ReadDir(t) = self {
            t.images.clear();
        }
    }

    pub fn as_text(&self) -> String {
        let mut out = match self {
            Self::Diff { summary, .. } => summary.clone(),
            Self::TodoList(_) => "ok".into(),
            _ => self.as_display_text(),
        };
        if let Some(blocks) = self.instructions() {
            append_instructions(&mut out, blocks);
        }
        out
    }

    /// `None` for images and diffs, which have no slot for blocks.
    pub fn instructions_slot(&mut self) -> Option<&mut Option<Vec<InstructionBlock>>> {
        match self {
            Self::Plain(t) | Self::Markdown(t) | Self::ReadDir(t) => Some(&mut t.instructions),
            Self::ReadCode { instructions, .. } => Some(instructions),
            _ => None,
        }
    }

    pub fn as_display_text(&self) -> String {
        match self {
            Self::Plain(t) | Self::Markdown(t) | Self::ReadDir(t) => t.text.clone(),
            Self::ReadCode {
                start_line,
                lines,
                total_lines,
                ..
            } => {
                let mut out: String = lines
                    .iter()
                    .enumerate()
                    .map(|(i, line)| format!("{}: {line}", start_line + i))
                    .collect::<Vec<_>>()
                    .join("\n");
                let remaining = lines_remaining_after(*total_lines, *start_line, lines.len());
                if remaining > 0 {
                    out.push_str(&format!(
                        "\n\n...\n\nTruncated lines: {}-{}. Use offset={} to read further.",
                        start_line + lines.len(),
                        total_lines,
                        start_line + lines.len(),
                    ));
                }
                out
            }
            Self::Diff {
                path,
                before,
                after,
                summary,
            } => crate::diff::unified_text(
                before,
                after,
                summary,
                &crate::tools::relative_path(path),
            ),
            Self::TodoList(items) => {
                if items.is_empty() {
                    return "No todos.".into();
                }
                items
                    .iter()
                    .map(|t| format!("{} ({}) {}", t.status.marker(), t.priority, t.content))
                    .collect::<Vec<_>>()
                    .join("\n")
            }
            Self::WriteCode {
                path, byte_count, ..
            } => {
                let display = crate::tools::relative_path(path);
                format!("wrote {byte_count} bytes to {display}")
            }
            Self::GrepResult { entries } => {
                let mut out = String::new();
                for (i, entry) in entries.iter().enumerate() {
                    if i > 0 {
                        out.push('\n');
                    }
                    out.push_str(&entry.path);
                    out.push(':');
                    let has_context = entry.groups.iter().any(|g| g.lines.len() > 1);
                    for (gi, group) in entry.groups.iter().enumerate() {
                        if gi > 0 && has_context {
                            out.push_str("\n  --");
                        }
                        for line in &group.lines {
                            let sep = if line.is_match { ":" } else { " " };
                            let _ = write!(out, "\n  {}{sep} {}", line.line_nr, line.text);
                        }
                    }
                }
                out
            }
            Self::Batch { text } | Self::Image { text, .. } => text.clone(),
            Self::Instructions { blocks } => {
                let mut out = String::new();
                append_instructions(&mut out, blocks);
                out
            }
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ToolStartEvent {
    pub id: String,
    pub tool: Arc<str>,
    pub summary: String,
    pub render_header: Option<BufferSnapshot>,
    pub annotation: Option<String>,
    pub input: Option<ToolInput>,
    pub raw_input: Option<serde_json::Value>,
    pub output: Option<ToolOutput>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ToolDoneEvent {
    pub id: String,
    pub tool: Arc<str>,
    pub output: Arc<ToolOutput>,
    pub is_error: bool,
    pub annotation: Option<String>,
    pub written_path: Option<String>,
    /// Only dispatch fills this, so an event made up anywhere else (a
    /// doom-loop refusal, a restored transcript) has none.
    #[serde(skip)]
    pub call: Option<Box<CallRecord>>,
    /// The call moved to the background and `output` is its receipt. Travels
    /// live only: a restored transcript shows the receipt text alone.
    #[serde(skip)]
    pub backgrounded: bool,
}

#[derive(Debug, Clone)]
pub struct CallRecord {
    /// After every input hook had its say.
    pub input: serde_json::Value,
    pub duration: Duration,
}

const UNKNOWN_TOOL: &str = "unknown";

impl ToolDoneEvent {
    pub fn new(id: String, tool: Arc<str>, output: ToolOutput, is_error: bool) -> Self {
        Self {
            id,
            tool,
            output: Arc::new(output),
            is_error,
            annotation: None,
            written_path: None,
            call: None,
            backgrounded: false,
        }
    }

    pub fn error(id: String, message: impl Into<String>) -> Self {
        let message: String = message.into();
        Self::new(
            id,
            Arc::from(UNKNOWN_TOOL),
            ToolOutput::Plain(message.into()),
            true,
        )
    }

    /// How long the call ran before this result, a receipt's until the move.
    /// Zero when dispatch did not time it.
    pub fn ran_for(&self) -> Duration {
        self.call
            .as_ref()
            .map_or(Duration::ZERO, |call| call.duration)
    }

    pub fn written_path(&self) -> Option<&str> {
        if self.is_error {
            return None;
        }
        self.written_path
            .as_deref()
            .or_else(|| self.output.written_path())
    }
}

pub fn tool_results(results: Vec<ToolDoneEvent>) -> Message {
    let mut content = Vec::with_capacity(results.len());
    let mut images = Vec::new();
    let mut receipts = Vec::new();
    for r in results {
        if r.backgrounded {
            receipts.push(r.id.clone());
        }
        content.push(ContentBlock::ToolResult {
            tool_use_id: r.id,
            content: r.output.as_text(),
            is_error: r.is_error,
        });
        images.extend(r.output.images().iter().map(|source| ContentBlock::Image {
            source: source.clone(),
        }));
    }
    // Servers want every tool_result before other content in the user
    // message, so images go after all results.
    content.extend(images);
    Message {
        role: Role::User,
        content,
        receipts,
        ..Default::default()
    }
}

/// Why a run ended. The provider's `StopReason` describes one turn, this
/// describes the whole run, including the endings only the agent knows about.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Display)]
#[strum(serialize_all = "snake_case")]
#[serde(rename_all = "snake_case")]
pub enum DoneReason {
    EndTurn,
    MaxTokens,
    MaxTurns,
    Cancelled,
    /// A manual `/compact` ended the run, but no user turn ended with it, so
    /// a goal loop should not treat this as a turn boundary.
    Compact,
    /// Nothing new reached the model: an `agent.user_message` layer dropped
    /// the message, or [`crate::Agent::resume`] found nothing to answer.
    Dropped,
}

impl From<Option<StopReason>> for DoneReason {
    /// We only ask at the end of a turn that called no tool, so a tool-use stop
    /// and a provider that says nothing both mean the same thing: it is over.
    fn from(reason: Option<StopReason>) -> Self {
        match reason {
            Some(StopReason::MaxTokens) => Self::MaxTokens,
            Some(StopReason::EndTurn | StopReason::ToolUse) | None => Self::EndTurn,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SteerKind {
    MessageRewritten,
    MessageDropped,
    /// `agent.stop` kept the run going after the model ended its turn.
    Continued,
    /// `agent.compact.before` deferred an automatic compaction; the text is
    /// the nudge that becomes the model's next message.
    CompactDeferred,
    /// The layer's post-compaction words from `agent.compact.before`.
    CompactContinued,
}

/// Why a session ended, as `SessionEnd` handlers see it in `data.reason`.
/// `Shutdown`, `Reload`, `Replaced`, and `Completed` tear the host down: no
/// UI is left to talk to and every handler shares one grace period.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Display)]
#[strum(serialize_all = "snake_case")]
pub enum SessionEndReason {
    /// `/reset` cleared the transcript.
    Reset,
    /// Another session was loaded into this tab.
    Load,
    /// The tab was closed.
    Delete,
    /// The process is exiting.
    Shutdown,
    /// `/reload` is rebuilding the plugin host. The session carries on in the
    /// next generation, so a handler cleaning up for good wants `Shutdown`.
    Reload,
    /// An ACP client loaded this session again while it was open, and the
    /// reload took its place.
    Replaced,
    /// A headless run finished.
    Completed,
}

/// One spelling for the mark, whether the UI draws it on a row or
/// `project.agent.call_tool` hands it to a caller's `on_annotation`.
pub const ALLOWED_BY: &str = "allowed by";

/// Spelled the way `project.task.list()` spells a task's status, so a part reads
/// like any other task.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PartStatus {
    Working,
    Done,
    Error,
    Cancelled,
}

/// A piece of a call, like the `bash` child of a `batch`, that gets its own
/// task under the call once the call moves. A subagent child already has a
/// task of its own, so it is never a part.
#[derive(Debug, Clone, Serialize)]
pub struct ToolPart {
    /// Stable across reports, or the part opens a new tab each time.
    pub id: String,
    pub name: String,
    pub tool: Arc<str>,
    pub status: PartStatus,
    pub body: Option<Arc<SharedBuf>>,
}

#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AgentEvent {
    TextDelta {
        text: String,
    },
    ThinkingDelta {
        text: String,
    },
    ToolPending {
        id: String,
        name: String,
    },
    ToolStart(Box<ToolStartEvent>),
    /// `content` is the **full accumulated output** so far, not a delta.
    /// Producers must accumulate into a growing buffer and send the whole thing each flush.
    ToolOutput {
        id: String,
        content: String,
    },
    ToolDone(Box<ToolDoneEvent>),
    /// A running top-level call gained (`true`) or lost a background hook, so
    /// a Ctrl+B press would move it now.
    ToolMovable {
        id: String,
        movable: bool,
    },
    /// What a running top-level call is made of now, see [`ToolPart`].
    ToolParts {
        id: String,
        parts: Vec<ToolPart>,
    },
    TurnComplete(Box<TurnCompleteEvent>),
    ToolResultsSubmitted {
        message: Box<Message>,
    },
    QueueItemConsumed {
        text: String,
        images: Vec<ImageSource>,
    },
    QueueDrained,
    Done {
        usage: TokenUsage,
        context_size: u32,
        context_window: u32,
        num_turns: u32,
        reason: DoneReason,
    },
    AutoCompacting {
        context_size: u32,
        context_window: u32,
    },
    CompactionStarted,
    CompactionDone {
        context_size_before: u32,
        context_size_after: u32,
        context_window: u32,
        /// So a plugin can check the summary kept what matters.
        summary: String,
        duration_ms: u64,
    },
    Retry {
        attempt: u32,
        message: String,
        delay_ms: u64,
    },
    Error {
        message: String,
        /// The provider rejected the credentials, so a re-login is what fixes it.
        auth: bool,
        /// What the run spent before it failed, the same bill a `Done` carries,
        /// so a frontend settles either ending alike. Empty when no run started.
        usage: TokenUsage,
    },
    PermissionRequest {
        id: String,
        tool: ToolKey,
        scopes: Vec<String>,
        /// Why a plugin escalated this call to the user, if one did.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reason: Option<String>,
    },
    /// A headless/SDK `question` tool call waiting on the user. Only emitted
    /// when a user-response channel exists; the TUI answers it itself.
    QuestionRequest {
        id: String,
        questions: serde_json::Value,
    },
    /// A `permission.prompt` layer allowed a call that would have prompted.
    /// The prompt is where the user learns what the agent is about to do, so
    /// a frontend marks the row instead. `id` is the closest row the user can
    /// see: for a call inside `code_execution` that is the script's row.
    AllowedByPlugin {
        id: String,
        plugin: String,
    },
    AuthRequired,
    Nudge,
    /// One line for the user about something the host did that the transcript
    /// won't show, like telling the model the date changed or rebuilding the
    /// prompt.
    Notice {
        text: String,
    },
    /// The transcript line of an observation the loop just accepted, such as
    /// a background result. History keeps the observation, so a restore
    /// shows the same line.
    ObservationLine {
        text: String,
        /// What the line unfolds to, see `observation_detail`.
        detail: Option<String>,
        /// `detail` is markdown, see [`Message::markdown`].
        #[serde(skip_serializing_if = "std::ops::Not::not")]
        markdown: bool,
        /// Set when the line answers a background task, for its colored dot.
        #[serde(skip_serializing_if = "Option::is_none")]
        end: Option<TaskEnd>,
    },
    /// A plugin changed the run in a way the transcript alone would not show.
    /// `text` is the message as sent, the reason for a drop, or the message
    /// that kept the run going.
    Steered {
        kind: SteerKind,
        text: String,
    },
    SubagentHistory {
        tool_use_id: String,
        messages: Vec<Message>,
    },
    ToolSnapshot {
        id: String,
        snapshot: BufferSnapshot,
        /// Which theme baked these colors. `None` for live output.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        theme_gen: Option<u64>,
    },
    ToolHeaderSnapshot {
        id: String,
        snapshot: BufferSnapshot,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        theme_gen: Option<u64>,
    },
    LiveToolBuf {
        id: String,
        body: Arc<SharedBuf>,
    },
    PromptProgress {
        processed: u32,
        total: u32,
        cache: u32,
    },
    /// End of a session's event stream. Emitted only by
    /// [`EventStreamGuard::drop`] and swallowed by [`SessionEvents::next`], so
    /// a consumer sees `None` and never this variant.
    StreamClosed,
}

impl AgentEvent {
    pub fn error(error: &AgentError, usage: TokenUsage) -> Self {
        Self::Error {
            message: error.user_message(),
            auth: error.is_auth_error(),
            usage,
        }
    }
}

/// Wakes the UI loop so a change made on another thread is painted now, not on
/// the loop's next timed poll. Wakes pile up into one until the loop looks, so
/// a plugin writing in a tight loop costs one frame, not one per write.
#[derive(Clone, Default)]
pub struct UiWaker(Arc<Notify>);

impl UiWaker {
    pub fn wake(&self) {
        self.0.notify_one();
    }

    /// Resolves once a wake came in that the loop has not taken yet.
    pub async fn woken(&self) {
        self.0.notified().await;
    }

    /// Takes a pending wake without waiting for one.
    pub fn take_wake(&self) -> bool {
        self.woken().now_or_never().is_some()
    }
}

/// Append-only buffer for streaming tool output to the UI. Writers append
/// to a watch channel, readers get a cheap Arc clone through a [`BufWatch`].
pub struct SharedBuf {
    committed: watch::Sender<BufferSnapshot>,
    /// Never marks anything seen, so a watch cloned from it sees the buf's
    /// content once a write happened, and nothing on an untouched buf.
    unseen: watch::Receiver<BufferSnapshot>,
    /// Only a buffer shown in a plugin window gets one, since the UI reads
    /// those on a tick. A tool body is repainted by the agent events that
    /// carry it.
    waker: OnceLock<UiWaker>,
    on_change: Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
    /// Opaque click handler owned by the Lua layer. It lives on the buffer
    /// itself, not on any one handle, so every handle wrapping this buf,
    /// even a foreign wrapper in another task, reaches the same handler.
    click: Mutex<Option<Arc<dyn Any + Send + Sync>>>,
    notifying: AtomicBool,
}

impl SharedBuf {
    pub fn new() -> Self {
        let (committed, unseen) = watch::channel(BufferSnapshot::default());
        Self {
            committed,
            unseen,
            waker: OnceLock::new(),
            on_change: Mutex::new(None),
            click: Mutex::new(None),
            notifying: AtomicBool::new(false),
        }
    }

    pub fn set_click(&self, f: Arc<dyn Any + Send + Sync>) {
        *self.click.lock().unwrap_or_else(|e| e.into_inner()) = Some(f);
    }

    pub fn click(&self) -> Option<Arc<dyn Any + Send + Sync>> {
        self.click.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub fn clear_click(&self) {
        *self.click.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }

    /// Fires synchronously after every `append`/`set_lines`, on the
    /// mutating thread. The callback must not mutate this buffer; recursive
    /// notifications are silently dropped. One slot only: a second call
    /// replaces the previous watcher.
    pub fn set_on_change(&self, f: impl Fn() + Send + Sync + 'static) {
        *self.on_change.lock().unwrap_or_else(|e| e.into_inner()) = Some(Arc::new(f));
    }

    /// A watcher keeps everything it captured alive for as long as it is
    /// installed, so owners must clear it once the watching task retires.
    pub fn clear_on_change(&self) {
        *self.on_change.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }

    /// There is one waker per process, so the first window to show the buffer
    /// sets it for good.
    pub fn wake_on_change(&self, waker: &UiWaker) {
        let _ = self.waker.set(waker.clone());
    }

    fn notify_change(&self) {
        if let Some(waker) = self.waker.get() {
            waker.wake();
        }
        if self.notifying.swap(true, Ordering::AcqRel) {
            return;
        }
        let cb = self
            .on_change
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if let Some(cb) = cb {
            cb();
        }
        self.notifying.store(false, Ordering::Release);
    }

    pub fn append(&self, line: SnapshotLine) {
        self.committed
            .send_modify(|snapshot| Arc::make_mut(&mut snapshot.lines).push(line));
        self.notify_change();
    }

    pub fn set_lines(&self, lines: Vec<SnapshotLine>) {
        self.set_lines_with_head(lines, 0);
    }

    /// See [`BufferSnapshot::head`].
    pub fn set_lines_with_head(&self, lines: Vec<SnapshotLine>, head: usize) {
        self.committed.send_replace(BufferSnapshot {
            lines: Arc::new(lines),
            head,
        });
        self.notify_change();
    }

    pub fn len(&self) -> usize {
        self.committed.borrow().lines.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn read(&self) -> Arc<Vec<SnapshotLine>> {
        self.take().lines
    }

    pub fn take(&self) -> BufferSnapshot {
        self.committed.borrow().clone()
    }
}

/// One reader of a [`SharedBuf`]. A moved call streams into one buf that two
/// places draw, the row it left and its task tab. So every reader keeps its
/// own mark, and one reading never hides a change from the other.
pub struct BufWatch {
    buf: Arc<SharedBuf>,
    rx: watch::Receiver<BufferSnapshot>,
}

impl BufWatch {
    pub fn new(buf: Arc<SharedBuf>) -> Self {
        let rx = buf.unseen.clone();
        Self { buf, rx }
    }

    pub fn buf(&self) -> &Arc<SharedBuf> {
        &self.buf
    }

    /// The buf's lines, if they changed since this watch last looked.
    pub fn changed(&mut self) -> Option<BufferSnapshot> {
        self.rx
            .has_changed()
            .unwrap_or(false)
            .then(|| self.rx.borrow_and_update().clone())
    }
}

impl Default for SharedBuf {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for SharedBuf {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SharedBuf").finish_non_exhaustive()
    }
}

impl Serialize for SharedBuf {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_unit()
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct BufferSnapshot {
    pub lines: Arc<Vec<SnapshotLine>>,
    /// How many leading lines say what the buffer is about, like the command
    /// above a bash output. A tool row that moved to the background keeps
    /// only these, because the rest now streams in the task's tab.
    #[serde(skip)]
    pub head: usize,
}

impl BufferSnapshot {
    pub fn from_arc(lines: Arc<Vec<SnapshotLine>>) -> Self {
        Self { lines, head: 0 }
    }

    /// The [`Self::head`] lines alone, or `None` when there are none.
    pub fn head_only(&self) -> Option<Self> {
        let head = self.head.min(self.lines.len());
        (head > 0).then(|| Self {
            lines: Arc::new(self.lines[..head].to_vec()),
            head,
        })
    }

    pub fn plain_text(text: String) -> Self {
        Self::from_arc(Arc::new(vec![SnapshotLine::plain(text)]))
    }

    pub fn first_line_text(&self) -> String {
        self.lines
            .first()
            .map(|l| l.spans.iter().map(|s| s.text.as_str()).collect())
            .unwrap_or_default()
    }

    /// Search matches against this, so it must mirror exactly what the UI
    /// renders.
    pub fn text(&self) -> String {
        let mut out = String::new();
        for (i, line) in self.lines.iter().enumerate() {
            if i > 0 {
                out.push('\n');
            }
            for span in &line.spans {
                out.push_str(&span.text);
            }
        }
        out
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SnapshotLine {
    pub spans: Vec<SnapshotSpan>,
}

impl SnapshotLine {
    pub fn plain(text: String) -> Self {
        Self {
            spans: vec![SnapshotSpan {
                text,
                style: SpanStyle::Default,
            }],
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SnapshotSpan {
    pub text: String,
    pub style: SpanStyle,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub enum SpanStyle {
    #[default]
    Default,
    Named(String),
    Inline(InlineStyle),
}

/// A color a plugin can ask for. `Ansi` and `Default` keep terminal-owned
/// colors symbolic all the way to the renderer, so project never has to guess
/// what a given index looks like on the user's terminal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum SpanColor {
    /// Serializes as `[r, g, b]`, matching sessions written before palette
    /// colors existed.
    Rgb((u8, u8, u8)),
    Ansi(u8),
    /// Serializes as the string `"default"`, the same spelling themes use.
    Default(DefaultColor),
}

/// Gives [`SpanColor::Default`] a distinct serialized shape under
/// `#[serde(untagged)]`, which has no room for a unit variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DefaultColor {
    Default,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct InlineStyle {
    pub fg: Option<SpanColor>,
    pub bg: Option<SpanColor>,
    pub bold: bool,
    pub italic: bool,
    pub underline: bool,
    pub dim: bool,
    pub strikethrough: bool,
    pub reversed: bool,
}

#[derive(Debug, Serialize)]
pub struct TurnCompleteEvent {
    pub message: Message,
    pub usage: TokenUsage,
    pub model: String,
    /// The provider slug that served the turn. `model` is a bare id with no
    /// provider in it, so a provider reached only in earlier turns could not be
    /// named without this. Additive (`Serialize`-only event); empty when a
    /// fixture never set it.
    #[serde(default)]
    pub provider: Arc<str>,
    /// Tokens the next request would carry. This is the one context number
    /// the host reports, so `Done` and the compaction trigger agree with it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context_size: Option<u32>,
    /// The model's context window, so consumers can gauge `context_size`
    /// against the ceiling without resolving the model.
    pub context_window: u32,
}


#[derive(Debug, Clone, Serialize)]
pub struct SubagentInfo {
    pub parent_tool_use_id: String,
    #[serde(rename = "parent_name")]
    pub name: String,
    #[serde(rename = "parent_prompt", skip_serializing_if = "Option::is_none")]
    pub prompt: Option<String>,
    #[serde(rename = "parent_model", skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// What the subagent actually runs with, already reconciled against its
    /// model. `None` means unknown (a restore predating it), which reads as
    /// the parent's settings.
    #[serde(skip)]
    pub opts: Option<RequestOptions>,
    #[serde(skip)]
    pub answer_tx: Option<UnboundedSender<String>>,
    /// How a host reaches this subagent: its inbox, status and stop. Every
    /// subagent has one, so a chat without one has not heard from its
    /// subagent yet.
    #[serde(skip)]
    pub control: Arc<SessionControl>,
    /// The model's call this session runs under when that is not its own
    /// `task` call, like the `batch` it is a child of. Once that call moves,
    /// `/tasks` lists the session under it.
    #[serde(skip)]
    pub parent_call: Option<String>,
}

#[derive(Debug, Clone)]
pub struct EventSender {
    tx: UnboundedSender<Envelope>,
    run_id: u64,
}

impl EventSender {
    pub fn new(tx: UnboundedSender<Envelope>, run_id: u64) -> Self {
        Self { tx, run_id }
    }

    pub fn send(&self, event: impl Into<AgentEvent>) -> Result<(), AgentError> {
        self.tx
            .send(Envelope {
                event: event.into(),
                subagent: None,
                run_id: self.run_id,
            })
            .map_err(|_| AgentError::Channel)
    }

    pub fn send_envelope(&self, envelope: Envelope) -> Result<(), AgentError> {
        self.tx.send(envelope).map_err(|_| AgentError::Channel)
    }

    pub fn try_send(&self, event: impl Into<AgentEvent>) {
        let _ = self.tx.send(Envelope {
            event: event.into(),
            subagent: None,
            run_id: self.run_id,
        });
    }

    pub fn run_id(&self) -> u64 {
        self.run_id
    }

    /// Same stream, different run. Lets a session body stamp per-turn ids
    /// without keeping the [`EventStreamGuard`] in scope.
    pub fn with_run_id(&self, run_id: u64) -> Self {
        Self {
            tx: self.tx.clone(),
            run_id,
        }
    }
}

#[derive(Debug, Serialize)]
pub struct Envelope {
    #[serde(flatten)]
    pub event: AgentEvent,
    #[serde(flatten, skip_serializing_if = "Option::is_none")]
    pub subagent: Option<SubagentInfo>,
    pub run_id: u64,
}

/// The only way to create a session event stream.
///
/// Never key a loop off sender disconnect instead: Lua tool contexts retain
/// [`EventSender`] clones until the VM garbage-collects them, which never
/// happens on an idle VM.
pub fn event_stream() -> (EventStreamGuard, SessionEvents) {
    let (tx, rx) = unbounded_channel();
    (EventStreamGuard { tx }, SessionEvents { rx, closed: false })
}

/// Dropping this ends the stream, and it is the only thing that does. Handing
/// out [`EventSender`]s is free, none of them extend it.
///
/// Nothing here bounds *when* the drop happens, that is the owner's job. An
/// owner that parks the guard in a struct (the Lua subagent session does) is
/// promising that the struct dies on a path it controls, not on a garbage
/// collector's schedule.
#[derive(Debug)]
pub struct EventStreamGuard {
    tx: UnboundedSender<Envelope>,
}

impl EventStreamGuard {
    pub fn sender(&self, run_id: u64) -> EventSender {
        EventSender::new(self.tx.clone(), run_id)
    }
}

impl Drop for EventStreamGuard {
    fn drop(&mut self) {
        let _ = self.tx.send(Envelope {
            event: AgentEvent::StreamClosed,
            subagent: None,
            run_id: 0,
        });
    }
}

/// The single reader of a session's stream. Not `Clone`: two readers would
/// split the terminal item and one of them would wait forever.
#[derive(Debug)]
pub struct SessionEvents {
    rx: UnboundedReceiver<Envelope>,
    /// Kept instead of dropping `rx`, so a retained [`EventSender`] still
    /// reports success: the stream ends because the marker said so, never
    /// because a sender happened to notice a dead channel.
    closed: bool,
}

impl SessionEvents {
    /// `None` once the stream closed, forever after. The marker rides the same
    /// FIFO as the events, so everything sent before the guard dropped is
    /// delivered first and everything sent after it is lost. That is why a
    /// session drops its guard only once the run returned and history landed.
    ///
    /// Cancel-safe: the only suspension point is tokio's `recv`, which
    /// leaves a queued envelope in the queue when dropped.
    pub async fn next(&mut self) -> Option<Envelope> {
        if self.closed {
            return None;
        }
        match self.rx.recv().await {
            Some(envelope) if !matches!(envelope.event, AgentEvent::StreamClosed) => Some(envelope),
            _ => {
                self.closed = true;
                None
            }
        }
    }
}
