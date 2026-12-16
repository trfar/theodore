//! Every event the host fires, and the one place that classifies its fields.
//! Agent events are turned into host events here too, shared by the UI app
//! loop, `project -p` and sdk mode, so a plugin sees the same events whichever
//! way project was started. `project-acp` drives the agent from its own loop and
//! does not call this yet, so plugins loaded under ACP get no turn events.

use std::fmt::Display;

use agent::{AgentEvent, DoneReason, Envelope};
use providers::{Message, TokenUsage};
use serde::Serialize;
use serde_json::Value;
use strum::{EnumDiscriminants, EnumString, IntoStaticStr, VariantArray};

use crate::EventHandle;

const SESSION_ID: &str = "session_id";

/// Where a `TurnComplete` reply lands, in the payload and in
/// [`HostEventKind::fields`] alike.
pub(crate) const MESSAGE_KEY: &str = "message";

/// Every event the host fires, one variant each, and [`EventHandle::fire`]
/// takes nothing else. Each field lands in the payload, so
/// `every_payload_key_is_classified_once` sees a new field before any plugin
/// does.
#[derive(Debug, Serialize, IntoStaticStr, EnumDiscriminants)]
#[serde(untagged)]
#[strum_discriminants(name(HostEventKind), derive(VariantArray, IntoStaticStr, EnumString))]
pub enum HostEvent<'a> {
    TurnStart {
        text: &'a str,
    },
    ToolStart {
        tool_id: &'a str,
        tool: &'a str,
    },
    ToolDone {
        tool_id: &'a str,
        tool: &'a str,
        is_error: bool,
        bytes: usize,
        #[serde(skip_serializing_if = "Option::is_none")]
        input: Option<&'a Value>,
        #[serde(skip_serializing_if = "Option::is_none")]
        duration_ms: Option<u64>,
    },
    TurnComplete {
        /// Beside the payload JSON, which would drop its nulls and inline
        /// base64 for every image. The Lua thread builds the table plugins know.
        #[serde(skip)]
        message: &'a Message,
        /// Absent when the host does not know the gauge.
        #[serde(skip_serializing_if = "Option::is_none")]
        context_size: Option<u32>,
        context_window: u32,
        /// The task id of the subagent that ran the turn, so a listener can
        /// tell whose context it is watching. Absent for the main session.
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<&'a str>,
    },
    AutoCompacting {
        context_size: u32,
        context_window: u32,
    },
    CompactionDone {
        context_size_before: u32,
        context_size_after: u32,
        context_window: u32,
        summary: &'a str,
    },
    TurnEnd {
        reason: &'static str,
        usage: &'a TokenUsage,
        context_size: u32,
        context_window: u32,
        num_turns: u32,
    },
    TurnError {
        message: &'a str,
    },
    PlanReady {
        path: &'a str,
    },
    SessionReset {},
    SessionEnd {
        reason: &'a str,
        deadline_ms: Option<u64>,
    },
    SessionFocusChanged {
        #[serde(skip_serializing_if = "Option::is_none")]
        previous_session_id: Option<String>,
    },
    SessionStatusChanged {
        title: &'a str,
        status: &'a str,
        #[serde(skip_serializing_if = "Option::is_none")]
        attention: Option<String>,
        focused: bool,
    },
    SessionTitleChanged {
        title: &'a str,
        focused: bool,
    },
    SessionCwdChanged {
        cwd: &'a str,
    },
    TaskStatusChanged {
        id: &'a str,
        name: &'a str,
        status: &'a str,
        #[serde(skip_serializing_if = "Option::is_none")]
        plugin: Option<&'a str>,
    },
    TaskStopped {
        id: &'a str,
        #[serde(skip_serializing_if = "Option::is_none")]
        plugin: Option<&'a str>,
    },
    TaskFocusChanged {
        id: &'a str,
    },
    JobStart {
        id: u32,
        plugin: &'a str,
        #[serde(skip_serializing_if = "Option::is_none")]
        name: Option<&'a str>,
        command: &'a str,
        shared: bool,
    },
    JobExit {
        id: u32,
        plugin: &'a str,
        exit_code: i32,
        shared: bool,
    },
    ModelChanged {
        model: Value,
        previous_spec: String,
    },
    InputChanged {
        text: &'a str,
        cursor: usize,
        anchor: Option<usize>,
        version: u64,
        source: Option<&'a str>,
        cursor_only: bool,
    },
    /// Not about a session: the mode is global.
    ModeChanged {
        old_mode: &'static str,
        new_mode: &'static str,
    },
    FileIndexReady {
        root: Option<&'a str>,
        files: usize,
        crashed: bool,
        truncated: bool,
    },
}

impl HostEvent<'_> {
    pub fn name(&self) -> &'static str {
        self.into()
    }

    /// The `ev.data` subscribers get. {session_id} is the session the event
    /// is about, absent only for one that is about no session.
    pub fn payload(&self, session_id: Option<&dyn Display>) -> Value {
        let mut data = serde_json::to_value(self).unwrap_or_else(|e| {
            tracing::warn!(event = self.name(), error = %e, "host event payload did not serialize");
            Value::Null
        });
        if let (Some(id), Some(map)) = (session_id, data.as_object_mut()) {
            map.insert(SESSION_ID.into(), Value::String(id.to_string()));
        }
        data
    }

    /// The reply the Lua thread sets under [`MESSAGE_KEY`]. No other event
    /// carries one.
    pub(crate) fn lua_message(&self) -> Option<&Message> {
        match self {
            Self::TurnComplete { message, .. } => Some(message),
            _ => None,
        }
    }
}

/// The keys of one host event's payload, sorted by whether they are
/// conversation content. A subscriber without `session_read` gets only the
/// metadata, so a key nobody sorted is left out rather than leaked.
pub struct EventFields {
    pub content: &'static [&'static str],
    pub metadata: &'static [&'static str],
}

impl EventFields {
    /// [`HostEvent::payload`] adds `session_id` to every event about a
    /// session, so no row has to list it.
    pub fn is_metadata(&self, key: &str) -> bool {
        key == SESSION_ID || self.metadata.contains(&key)
    }
}

impl HostEventKind {
    pub fn fields(self) -> EventFields {
        let (content, metadata): (&'static [&'static str], &'static [&'static str]) = match self {
            Self::TurnStart => (&["text"], &[]),
            Self::ToolStart => (&[], &["tool_id", "tool"]),
            Self::ToolDone => (
                &["input"],
                &["tool_id", "tool", "is_error", "bytes", "duration_ms"],
            ),
            Self::AutoCompacting => (&[], &["context_size", "context_window"]),
            Self::TurnComplete => (&[MESSAGE_KEY], &["context_size", "context_window", "id"]),
            Self::CompactionDone => (
                &["summary"],
                &[
                    "context_size_before",
                    "context_size_after",
                    "context_window",
                ],
            ),
            Self::TurnEnd => (
                &[],
                &[
                    "reason",
                    "usage",
                    "cost",
                    "context_size",
                    "context_window",
                    "num_turns",
                ],
            ),
            Self::TurnError => (&[], &["message"]),
            Self::PlanReady => (&[], &["path"]),
            Self::SessionReset => (&[], &[]),
            Self::SessionEnd => (&[], &["reason", "deadline_ms"]),
            Self::SessionFocusChanged => (&[], &["previous_session_id"]),
            Self::SessionStatusChanged => (&[], &["title", "status", "attention", "focused"]),
            Self::SessionTitleChanged => (&[], &["title", "focused"]),
            Self::SessionCwdChanged => (&[], &["cwd"]),
            Self::TaskStatusChanged => (&[], &["id", "name", "status", "plugin"]),
            Self::TaskStopped => (&[], &["id", "plugin"]),
            Self::TaskFocusChanged => (&[], &["id"]),
            Self::JobStart => (&["command"], &["id", "plugin", "name", "shared"]),
            Self::JobExit => (&[], &["id", "plugin", "exit_code", "shared"]),
            Self::ModelChanged => (&[], &["model", "previous_spec"]),
            Self::InputChanged => (
                &["text"],
                &["cursor", "anchor", "version", "source", "cursor_only"],
            ),
            Self::ModeChanged => (&[], &["old_mode", "new_mode"]),
            Self::FileIndexReady => (&[], &["root", "files", "crashed", "truncated"]),
        };
        EventFields { content, metadata }
    }
}

/// `None` for a name the host never fires, which is a plugin's own event and
/// nobody else's to classify.
pub fn host_event_fields(event: &str) -> Option<EventFields> {
    event.parse().ok().map(HostEventKind::fields)
}

pub fn dispatch(handle: &EventHandle, session_id: &dyn Display, envelope: &Envelope) {
    let task_id = envelope
        .subagent
        .as_ref()
        .map(|s| s.parent_tool_use_id.as_str());
    if let Some(event) = host_event_for(&envelope.event, task_id) {
        handle.fire(Some(session_id), event);
    }
}

/// Subagent envelopes carry the parent's `session_id`, so firing on them too
/// would double count every budget and every tool the parent already reported,
/// and a subagent compacting would look like the main context shrank. The one
/// exception is `TurnComplete`: it carries the subagent's own gauge, so
/// context can be watched mid-turn, and `data.id` says whose context it is
/// (absent for the main session's own turns).
///
/// This runs on every envelope, streaming deltas included, and almost all of
/// them map to nothing, so the event borrows and only a mapped one pays for
/// a payload.
pub fn host_event_for<'a>(
    event: &'a AgentEvent,
    task_id: Option<&'a str>,
) -> Option<HostEvent<'a>> {
    if task_id.is_some() && !matches!(event, AgentEvent::TurnComplete(_)) {
        return None;
    }
    match event {
        AgentEvent::ToolStart(e) => Some(HostEvent::ToolStart {
            tool_id: &e.id,
            tool: &e.tool,
        }),
        AgentEvent::ToolDone(e) => Some(HostEvent::ToolDone {
            tool_id: &e.id,
            tool: &e.tool,
            is_error: e.is_error,
            bytes: e.output.as_text().len(),
            input: e.call.as_ref().map(|call| &call.input),
            duration_ms: e.call.as_ref().map(|call| call.duration.as_millis() as u64),
        }),
        AgentEvent::TurnComplete(e) => Some(HostEvent::TurnComplete {
            message: &e.message,
            context_size: e.context_size,
            context_window: e.context_window,
            id: task_id,
        }),
        AgentEvent::AutoCompacting {
            context_size,
            context_window,
        } => Some(HostEvent::AutoCompacting {
            context_size: *context_size,
            context_window: *context_window,
        }),
        AgentEvent::CompactionDone {
            context_size_before,
            context_size_after,
            context_window,
            summary,
            ..
        } => Some(HostEvent::CompactionDone {
            context_size_before: *context_size_before,
            context_size_after: *context_size_after,
            context_window: *context_window,
            summary,
        }),
        AgentEvent::Done {
            reason,
            usage,
            context_size,
            context_window,
            num_turns,
        } => Some(HostEvent::TurnEnd {
            reason: turn_end_reason(*reason)?,
            usage,
            context_size: *context_size,
            context_window: *context_window,
            num_turns: *num_turns,
        }),
        AgentEvent::Error { message, .. } => Some(HostEvent::TurnError { message }),
        _ => None,
    }
}

/// Nothing for a manual `/compact`: it closes a run without ending a turn, and
/// a goal loop hearing TurnEnd there would inject "continue" mid cleanup.
fn turn_end_reason(reason: DoneReason) -> Option<&'static str> {
    match reason {
        DoneReason::EndTurn => Some("finished"),
        DoneReason::MaxTokens => Some("max_tokens"),
        DoneReason::MaxTurns => Some("max_turns"),
        DoneReason::Cancelled => Some("cancelled"),
        DoneReason::Dropped => Some("dropped"),
        DoneReason::Compact => None,
    }
}
