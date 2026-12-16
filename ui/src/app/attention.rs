//! What a session waits on the user for, and the notifications the event loop
//! fires when that changes. The one list of prompts: the `needs_input` status,
//! the notifier, the OSC 7501 report and the `attention` plugins all read from
//! here.

use providers::{ContentBlock, Message};

const NOTIFICATION_PREVIEW_CHARS: usize = 200;

const REASON_PERMISSION: &str = "Permission requested";
const REASON_AUTH: &str = "Authentication required";
const REASON_PACK_REVIEW: &str = "Package review";
const REASON_PLAN_READY: &str = "Plan ready";
const REASON_QUESTION: &str = "Question requested";
const MSG_PACK_REVIEW: &str = "Package changes to review";
const REASON_TURN_COMPLETE: &str = "Turn complete";
const REASON_AGENT_ERROR: &str = "Agent error";
const MSG_TURN_COMPLETE: &str = "Agent turn complete";
const MSG_AGENT_ERROR: &str = "Agent stopped with an error";

/// What a session waits on the user for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Attention {
    Permission { tool: Option<String> },
    Authentication,
    PackReview,
    PlanReady,
    Question,
}

impl Attention {
    pub(crate) fn reason(&self) -> &'static str {
        match self {
            Self::Permission { .. } => REASON_PERMISSION,
            Self::Authentication => REASON_AUTH,
            Self::PackReview => REASON_PACK_REVIEW,
            Self::PlanReady => REASON_PLAN_READY,
            Self::Question => REASON_QUESTION,
        }
    }

    pub(crate) fn message(&self) -> String {
        match self {
            Self::Permission { tool: Some(tool) } => format!("{REASON_PERMISSION}: {tool}"),
            Self::Permission { tool: None } => REASON_PERMISSION.into(),
            Self::Authentication => REASON_AUTH.into(),
            Self::PackReview => MSG_PACK_REVIEW.into(),
            Self::PlanReady => REASON_PLAN_READY.into(),
            Self::Question => REASON_QUESTION.into(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Notification {
    TurnComplete { response: Option<String> },
    Attention(Attention),
    AgentError { message: String },
}

impl Notification {
    /// Prompts blocking the agent outrank turn completions.
    pub(crate) fn is_urgent(&self) -> bool {
        matches!(self, Self::Attention(_))
    }

    pub(crate) fn reason(&self) -> &'static str {
        match self {
            Self::TurnComplete { .. } => REASON_TURN_COMPLETE,
            Self::Attention(attention) => attention.reason(),
            Self::AgentError { .. } => REASON_AGENT_ERROR,
        }
    }

    pub(crate) fn message(&self) -> String {
        match self {
            Self::TurnComplete { response } => response
                .clone()
                .unwrap_or_else(|| MSG_TURN_COMPLETE.into()),
            Self::Attention(attention) => attention.message(),
            Self::AgentError { message } => message.clone(),
        }
    }

    pub(crate) fn error_completion() -> Self {
        Self::AgentError {
            message: MSG_AGENT_ERROR.into(),
        }
    }
}

/// Lazy, so a huge response only costs the first `NOTIFICATION_PREVIEW_CHARS`
/// characters.
pub(crate) fn notification_preview<'a>(chunks: impl Iterator<Item = &'a str>) -> Option<String> {
    let mut preview: String = chunks
        .flat_map(str::split_whitespace)
        .enumerate()
        .flat_map(|(i, word)| (i > 0).then_some(' ').into_iter().chain(word.chars()))
        .take(NOTIFICATION_PREVIEW_CHARS)
        .collect();
    if preview.ends_with(' ') {
        preview.pop();
    }
    (!preview.is_empty()).then_some(preview)
}

pub(crate) fn normalize_preview(text: &str) -> Option<String> {
    notification_preview(std::iter::once(text))
}

pub(crate) fn turn_response(message: &Message) -> Option<String> {
    if message.has_tool_calls() {
        return None;
    }

    notification_preview(message.content.iter().filter_map(|block| match block {
        ContentBlock::Text { text } => Some(text.as_str()),
        _ => None,
    }))
}