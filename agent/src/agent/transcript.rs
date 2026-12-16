//! The one portable form of a session: what `project session export` prints,
//! `project session import` reads, and `project.session.export` / `new` hand to and
//! take from plugins. Every one of them goes through here, so a plugin and a
//! server can never disagree on what a session is.
//!
//! It carries conversation, never authority: no system prompt, no tools, no
//! rules. A fresh frame is built on the first run, and whatever the origin's
//! prompt stated that no longer holds (cwd, date) is told then.

use std::collections::HashSet;
use std::mem;
use std::sync::Arc;

use providers::{ContentBlock, Message, Role, TokenUsage};
use storage::frame::{PromptFacts, StoredFrame};
use storage::sessions::{StoredMode, StoredThinking, ThinkingParseError, normalize_title};
use serde::de;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::Value;

use super::history::{HistorySnapshot, facts_told, sanitize_restored, strip_thinking};
use crate::session::{SessionHeader, StoredSession};

/// Versions the envelope only. Messages inside it grow additively forever,
/// so nothing here moves with the session log format.
const FORMAT: u32 = 1;
const CONTENT_KEY: &str = "content";

pub const NEWER_FORMAT: &str = "exported by a newer project";
const NO_TOOL_RESULT: &str = "has no tool_result in the next user message";
const MISPLACED_BLOCK: &str = "block is not allowed in a message with role";
const DUPLICATE_TOOL_ID: &str = "duplicate tool id";
const MALFORMED_CONTEXT_UPDATE: &str =
    "a context_update must be a user message with one text block and no display_text";
const INVALID_THINKING: &str = "invalid thinking setting";

/// A session as a document. Unknown top-level fields are ignored, which
/// means dropped: an importer keeps nothing it does not know. Everything but
/// `messages` may be left out, so a converter can hand over just those.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Transcript {
    /// Reading a higher one fails, since a newer envelope field that must
    /// not be ignored is exactly what bumps it.
    #[serde(default = "current_format", deserialize_with = "known_format")]
    pub format: u32,
    /// Stored as given and resolved when the session opens, like any resume.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<StoredMode>,
    /// Spelled like the thinking setting everywhere else.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking: Option<String>,
    /// Always written on export. Left out on import, the host's default holds.
    #[serde(default)]
    pub fast: Option<bool>,
    /// Left out, the title is generated from the history as usual.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    /// The date, working directory, model, instructions and hints the model
    /// was last told. Data, not authority: it only decides what the first run
    /// tells the model has moved.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub facts: Option<PromptFacts>,
    /// Skipped when empty only so [`SessionExport`] can write its shared
    /// messages under the same key. An empty document still parses.
    #[serde(
        default,
        deserialize_with = "located_messages",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub messages: Vec<Message>,
}

fn current_format() -> u32 {
    FORMAT
}

fn known_format<'de, D: Deserializer<'de>>(deserializer: D) -> Result<u32, D::Error> {
    let found = u32::deserialize(deserializer)?;
    if found > FORMAT {
        return Err(de::Error::custom(format!(
            "{NEWER_FORMAT} (format {found}, this build reads up to {FORMAT})"
        )));
    }
    Ok(found)
}

/// Where in `messages` something is wrong, as the path a reader of the
/// document would follow: `messages[12].content[2]`.
fn location(message: usize, block: Option<usize>) -> String {
    match block {
        Some(block) => format!("messages[{message}].{CONTENT_KEY}[{block}]"),
        None => format!("messages[{message}]"),
    }
}

/// What resume cannot repair. Message shape errors (facts on the wrong
/// message) are caught earlier, by deserializing, and are located the same
/// way.
#[derive(Debug, thiserror::Error)]
pub enum TranscriptError {
    #[error("{at}: tool_use {id:?} {NO_TOOL_RESULT}")]
    MissingToolResult { at: String, id: String },
    #[error("{at}: {block} {MISPLACED_BLOCK} {role}")]
    MisplacedBlock {
        at: String,
        block: &'static str,
        role: &'static str,
    },
    #[error("{at}: {DUPLICATE_TOOL_ID} {id:?}")]
    DuplicateToolId { at: String, id: String },
    #[error("{at}: {MALFORMED_CONTEXT_UPDATE}")]
    MalformedContextUpdate { at: String },
    /// A block a strict reader cannot take, though a load keeps it: one of
    /// a known type that does not parse, or one without a type.
    #[error("{at}: {detail}")]
    UnreadableBlock { at: String, detail: String },
    #[error("{INVALID_THINKING}: {0}")]
    Thinking(#[from] ThinkingParseError),
}

impl Transcript {
    /// Lays the document over `base`, the blank session its host would open
    /// (cwd, settings that outlive a turn), but does not store it. Whatever
    /// the document leaves out keeps the base's value. Spend comes from
    /// neither. A transcript carries no authority, and a host's standing
    /// permissions belong to the sessions the user opened, so a document
    /// with conversation drops the base's. One without is just a new
    /// session, so it keeps them the way a new tab does.
    ///
    /// Repairs exactly what a resume repairs and refuses the rest, so a plugin
    /// bug fails loudly instead of changing what the model saw. Thinking goes:
    /// it is bound to the origin's prefix, which no fresh frame can match.
    pub fn into_session(self, mut base: StoredSession) -> Result<StoredSession, TranscriptError> {
        let thinking = self
            .thinking
            .as_deref()
            .map(StoredThinking::parse_setting)
            .transpose()?;
        validate(&self.messages)?;
        let mut messages = self.messages;
        sanitize_restored(&mut messages);
        strip_thinking(&mut messages);

        if !messages.is_empty() {
            base.meta.yolo = None;
            base.meta.session_rules.clear();
        }
        base.replace_messages(messages);
        base.set_frame(
            self.facts
                .map(|facts| Arc::new(StoredFrame::facts_only(facts))),
        );
        if let Some(model) = self.model.filter(|model| !model.trim().is_empty()) {
            base.set_model(model);
        }
        let meta = &mut base.meta;
        meta.mode = self.mode.or(meta.mode);
        meta.thinking = thinking.or(meta.thinking);
        meta.fast = self.fast.unwrap_or(meta.fast);
        base.token_usage = TokenUsage::default();
        match self.title.map(|title| normalize_title(&title)) {
            Some(title) if !title.is_empty() => base.set_title(title),
            _ => base.update_title_if_default(None),
        }
        Ok(base)
    }
}

/// A session to export, its messages still shared with whoever holds them,
/// so reading a long live one copies nothing. Serializes as the
/// [`Transcript`] document.
pub struct SessionExport {
    pub header: SessionHeader,
    pub messages: Arc<Vec<Message>>,
    pub frame: Option<Arc<StoredFrame>>,
}

impl SessionExport {
    pub fn stored(session: StoredSession) -> Self {
        Self {
            header: SessionHeader::of(&session),
            frame: session.frame().cloned(),
            messages: Arc::new(session.take_messages()),
        }
    }

    /// A live session, whose transcript and frame run ahead of what its
    /// stored copy holds.
    pub fn live(header: SessionHeader, snapshot: &HistorySnapshot) -> Self {
        Self {
            header,
            messages: Arc::clone(&snapshot.messages),
            frame: snapshot.frame.clone(),
        }
    }

    /// The document without `messages`, which stay in [`Self::messages`].
    pub fn envelope(&self) -> Transcript {
        let header = &self.header;
        Transcript {
            format: FORMAT,
            model: (!header.model.is_empty()).then(|| header.model.clone()),
            mode: header.mode,
            thinking: header.thinking.map(|thinking| thinking.to_string()),
            fast: Some(header.fast),
            title: Some(header.title.clone()),
            facts: (self.frame.as_deref())
                .and_then(|frame| facts_told(frame, &self.messages).prompt),
            messages: Vec::new(),
        }
    }
}

#[derive(Serialize)]
struct ExportDocument<'a> {
    #[serde(flatten)]
    envelope: Transcript,
    messages: &'a [Message],
}

impl Serialize for SessionExport {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        ExportDocument {
            envelope: self.envelope(),
            messages: &self.messages,
        }
        .serialize(serializer)
    }
}

fn validate(messages: &[Message]) -> Result<(), TranscriptError> {
    let mut tool_uses = HashSet::new();
    let mut tool_results = HashSet::new();
    for (index, message) in messages.iter().enumerate() {
        if message.is_context_update() && !message.is_host_context_update() {
            return Err(TranscriptError::MalformedContextUpdate {
                at: location(index, None),
            });
        }
        let next = messages.get(index + 1);
        for (block_index, block) in message.content.iter().enumerate() {
            let at = location(index, Some(block_index));
            if let Some(detail) = block.strict_error() {
                return Err(TranscriptError::UnreadableBlock { at, detail });
            }
            if required_role(block).is_some_and(|role| message.role != role) {
                return Err(TranscriptError::MisplacedBlock {
                    at,
                    block: block.into(),
                    role: (&message.role).into(),
                });
            }
            let (seen, id) = match block {
                ContentBlock::ToolUse { id, .. } => (&mut tool_uses, id),
                ContentBlock::ToolResult { tool_use_id, .. } => (&mut tool_results, tool_use_id),
                _ => continue,
            };
            if !seen.insert(id.as_str()) {
                return Err(TranscriptError::DuplicateToolId { at, id: id.clone() });
            }
            // A trailing call is closed like on resume.
            if matches!(block, ContentBlock::ToolUse { .. })
                && next.is_some_and(|next| !answers(next, id))
            {
                return Err(TranscriptError::MissingToolResult { at, id: id.clone() });
            }
        }
    }
    Ok(())
}

fn answers(message: &Message, id: &str) -> bool {
    message.role == Role::User
        && message.content.iter().any(
            |block| matches!(block, ContentBlock::ToolResult { tool_use_id, .. } if tool_use_id == id),
        )
}

/// `None` for blocks either role may carry, unknown ones included.
fn required_role(block: &ContentBlock) -> Option<Role> {
    match block {
        ContentBlock::ToolUse { .. }
        | ContentBlock::Thinking { .. }
        | ContentBlock::RedactedThinking { .. } => Some(Role::Assistant),
        ContentBlock::ToolResult { .. } => Some(Role::User),
        _ => None,
    }
}

/// Parses each message, and each of its blocks, on its own, so a shape error
/// names the message and block it is in. Going through `Value` copies each
/// text string once more than a plain load does. Image data is not copied
/// again.
fn located_messages<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Vec<Message>, D::Error> {
    Vec::<Value>::deserialize(deserializer)?
        .into_iter()
        .enumerate()
        .map(|(index, raw)| parse_message(index, raw))
        .collect::<Result<_, _>>()
        .map_err(de::Error::custom)
}

fn parse_message(index: usize, mut raw: Value) -> Result<Message, String> {
    let blocks = match raw.get_mut(CONTENT_KEY) {
        Some(Value::Array(blocks)) => mem::take(blocks),
        _ => Vec::new(),
    };
    let mut message =
        Message::deserialize(raw).map_err(|e| format!("{}: {e}", location(index, None)))?;
    message.content = blocks
        .into_iter()
        .enumerate()
        .map(|(block, raw)| {
            <ContentBlock as Deserialize>::deserialize(raw)
                .map_err(|e| format!("{}: {e}", location(index, Some(block))))
        })
        .collect::<Result<_, _>>()?;
    Ok(message)
}
