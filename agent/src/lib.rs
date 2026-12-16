//! Async agent loop with tools.

pub mod agent;
pub mod call_scope;
pub mod cancel;
pub mod child_guard;
pub use child_guard::ChildGuard;
pub mod docsearch;
pub mod file_index;
pub use file_index::{
    FILE_MATCH_CONFIG, FileIndex, FileMatch, FileQuery, FileReader, Ranked, WalkEnd,
    byte_highlights, cancel_walks, file_haystack, file_haystack_owned, file_index, file_pattern,
    invalidate_for, on_walk_end, resolved_index,
};
pub mod headless;
pub mod live_session;
pub mod session;
mod session_control;
pub use session_control::{Activity, Delivery, EndReason, SessionControl};
mod session_loop;
pub use agent::{
    Agent, AgentParams, AgentRunParams, CompactReason, Cutter, DisplayItem, History,
    HistorySnapshot, HostPrompt, Instructions, LoadedInstructions, ModelSlot, RunContext,
    RunContextBuilder, SharedMessages, Transcript, UNAVAILABLE_RESULT, USER_CANCEL_MARKER,
    close_dangling_tool_calls, display_order, find_subdirectory_instructions, is_instruction_file,
    observation_detail, observation_line, unbind_thinking,
};
pub use call_scope::{AlreadyMoved, CallGuard, CallScope, MovedTrigger, SessionStub, TaskHome};
pub use cancel::{CancelHandle, CancelMap, CancelToken, CancelTrigger};
pub use live_session::{
    AgentSeed, BackgroundNotice, CompactRequest, MailboxError, SessionMailbox, TaskLabel,
    receipt_tag, result_notice,
};
pub use config::{AgentConfig, PermissionsConfig, SessionDefaults, ToolOutputLines};
pub use session_loop::{CutShort, TurnHost, run_turns};
pub mod command;
pub mod diff;
pub mod permissions;
pub mod prompt;
pub mod template;
pub mod tools;
pub use tools::ToolFilter;
pub mod types;

use std::path::{Path, PathBuf};

pub use providers::AgentError;
use providers::Message;
pub use providers::{
    EMPTY_RESPONSE_MARKER, ImageMediaType, ImageSource, TaskEnd, ThinkingConfig,
};
pub use types::{
    AgentEvent, BufWatch, BufferSnapshot, CallRecord, DoneReason, Envelope, EventSender,
    EventStreamGuard, GrepFileEntry, GrepLine, GrepMatchGroup, InstructionBlock, NO_FILES_FOUND,
    PartStatus, SessionEndReason, SessionEvents, SharedBuf, SnapshotLine,
    SnapshotSpan, SpanColor, SpanStyle, SteerKind, SubagentInfo, TextOutput, ToolDoneEvent,
    ToolInput, ToolOutput, ToolPart, ToolStartEvent, TurnCompleteEvent, UiWaker, event_stream,
};

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub enum AgentMode {
    #[default]
    Build,
    Plan(PathBuf),
}

impl AgentMode {
    pub fn plan_path(&self) -> Option<&Path> {
        match self {
            Self::Plan(p) => Some(p),
            Self::Build => None,
        }
    }
}

pub enum ExtractedCommand {
    /// Every message the user queued back to back, so one turn answers them
    /// all. A source must stop there and hand anything else over on its own,
    /// since a command like `/compact` rewrites the history the later messages
    /// land in.
    Interrupt(Vec<AgentInput>),
    /// Carries the guidance from `/compact <instructions>`, for this one
    /// summary. {reason} tells a typed `/compact` from a plugin's
    /// `project.session.request_compact`.
    Compact {
        instructions: Option<String>,
        reason: CompactReason,
    },
}

pub trait InterruptSource: Send + Sync {
    fn poll(&self) -> Option<ExtractedCommand>;

    /// Who cut the run, asked only after its token fired.
    fn cut_by(&self) -> Cutter {
        Cutter::User
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum InputSource {
    Tui,
    Acp,
    /// `project -p` and sdk mode.
    Headless,
    /// A plugin prompting a session of its own, `task` subagents included.
    Plugin,
}

impl InputSource {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Tui => "tui",
            Self::Acp => "acp",
            Self::Headless => "headless",
            Self::Plugin => "plugin",
        }
    }
}

/// A message queued ahead of the one that drives a run. It stays apart from
/// the preamble so `agent.user_message` gets to judge it like any other.
pub struct EarlierInput {
    pub message: String,
    pub images: Vec<ImageSource>,
    pub preamble: Vec<Message>,
}

impl From<AgentInput> for EarlierInput {
    fn from(input: AgentInput) -> Self {
        Self {
            message: input.message,
            images: input.images,
            preamble: input.preamble,
        }
    }
}

pub struct AgentInput {
    pub message: String,
    pub mode: AgentMode,
    pub images: Vec<ImageSource>,
    pub preamble: Vec<Message>,
    /// The rest of a burst of queued messages, oldest first.
    pub earlier: Vec<EarlierInput>,
    pub thinking: ThinkingConfig,
    pub fast: bool,
    pub source: InputSource,
}

impl AgentInput {
    /// What a host with no toggle UI sends. `-p`, the SDK and ACP know nothing
    /// about the toggles beyond what config says, so they all build their input
    /// here and a knob added to [`SessionDefaults`] reaches every one of them.
    pub fn from_defaults(
        message: String,
        mode: AgentMode,
        images: Vec<ImageSource>,
        defaults: SessionDefaults,
        source: InputSource,
    ) -> Self {
        Self {
            message,
            mode,
            images,
            preamble: Vec::new(),
            earlier: Vec::new(),
            thinking: defaults.thinking.into(),
            fast: defaults.fast,
            source,
        }
    }
}
