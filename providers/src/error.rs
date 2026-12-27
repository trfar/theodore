//! Provider error types with retry semantics.
//! Retryable: 429, 5xx, IO, HTTP transport. Non-retryable: other 4xx, JSON parse, config,
//! channel closed, user cancel. `retry_kind()` says which budget a retry draws
//! from, so a connection that was never made can stop while a connection that
//! dropped is waited out. `user_message()` returns human-readable text for each
//! variant.

use std::{io, time::Duration};

use reqwest::Response;

use tokio::sync::mpsc::error::SendError;

use crate::{
    headers::HeaderError,
    http::{error_chain, is_connect_failure},
    retry::RetryKind,
};

/// Request fields that cap the *output*. A 400 naming one of them is about the
/// cap we sent, never about the prompt being too big.
const OUTPUT_CAP_FIELDS: [&str; 3] = ["max_tokens", "max_completion_tokens", "max_output_tokens"];
/// Markers of the OpenAI/vLLM shape, which quotes the two halves separately:
/// `you requested 10000 tokens (6000 in the messages, 4000 in the completion)`.
const MESSAGES_HALF: &str = " in the messages";
const COMPLETION_HALF: &str = " in the completion";
const OPENAI_LIMIT: &str = "maximum context length is ";
const CONNECT_FAILED_MESSAGE: &str =
    "could not connect, check the server is running and the base URL is correct";
const NETWORK_ERROR_MESSAGE: &str = "connection error, check your network";
const THINKING_UNBOUND: &str = "bound to a different conversation";
const UNREADABLE_BODY_MESSAGE: &str = "unable to read error body";
const RETRY_AFTER_HEADER: &str = "retry-after";
/// How a server refuses a body it will not take. Servers answer 400, and
/// servers that validate with pydantic, like vLLM, answer 422.
/// Auth, permission, billing and routing failures have statuses of their own,
/// and nothing in the body causes them. There is no 413 here because every
/// 413 reads as an overflow.
const BODY_REFUSED_STATUSES: [u16; 2] = [400, 422];

/// Why a provider refused a request for size.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Overflow {
    /// The transcript alone does not fit. Dropping context is the only way
    /// through.
    Prompt,
    /// The transcript plus the output budget does not fit, though the
    /// transcript by itself may well. Asking for less output costs nothing, so
    /// this must never be answered by summarizing the transcript away.
    ///
    /// The fields are whatever the server quoted. A server that counts the
    /// halves out loud also hands over an exact measurement of a prompt project
    /// could only estimate.
    Budget {
        prompt: Option<u32>,
        limit: Option<u32>,
    },
}

fn trailing_number(text: &str) -> Option<u32> {
    let text = text.trim_end();
    let start = text.len() - text.bytes().rev().take_while(u8::is_ascii_digit).count();
    text[start..].parse().ok()
}

fn leading_number(text: &str) -> Option<u32> {
    let text = text.trim_start();
    let end = text.bytes().take_while(u8::is_ascii_digit).count();
    text[..end].parse().ok()
}

/// Digits just before `marker`, e.g. the `6000` of `6000 in the messages`.
fn number_before(text: &str, marker: &str) -> Option<u32> {
    trailing_number(text.split_once(marker)?.0)
}

/// Digits just after `marker`, e.g. the `8192` of
/// `maximum context length is 8192 tokens`.
fn number_after(text: &str, marker: &str) -> Option<u32> {
    leading_number(text.split_once(marker)?.1)
}

/// The arithmetic shape servers use to report the condition:
/// ``input length and `max_tokens` exceed context limit: 199773 + 8192 > 200000``.
/// All three numbers have to parse, or any prose with a `+` and a `>` would
/// match.
fn sum_over_limit(text: &str) -> Option<Overflow> {
    let (head, limit) = text.split_once(" > ")?;
    let (prompt, output) = head.rsplit_once(" + ")?;
    leading_number(output)?;
    Some(Overflow::Budget {
        prompt: Some(trailing_number(prompt)?),
        limit: Some(leading_number(limit)?),
    })
}

fn budget_overflow(m: &str) -> Option<Overflow> {
    sum_over_limit(m).or_else(|| {
        // A zero-token completion half means the prompt alone is the problem,
        // and no budget is small enough to fix that.
        (number_before(m, COMPLETION_HALF)? > 0).then(|| Overflow::Budget {
            prompt: number_before(m, MESSAGES_HALF),
            limit: number_after(m, OPENAI_LIMIT),
        })
    })
}

#[derive(Debug, thiserror::Error)]
pub enum AgentError {
    #[error("API error ({status}): {message}")]
    Api {
        status: u16,
        message: String,
        /// What the server's `Retry-After` header asked for, when it sent one.
        retry_after: Option<Duration>,
    },
    #[error("{message}")]
    Config { message: String },
    #[error("tool error in {tool}: {message}")]
    Tool { tool: String, message: String },
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error("http: {}", error_chain(.0))]
    Http(reqwest::Error),
    #[error("json: {0}")]
    Json(#[from] serde_json::Error),
    #[error("channel send failed")]
    Channel,
    #[error("cancelled")]
    Cancelled,
    #[error("stream timed out after {secs}s of inactivity")]
    Timeout { secs: u64 },
    #[error("compaction returned no summary")]
    EmptySummary,
}

/// Everything the retry loop and the compaction path can tell about an error,
/// and nothing else. Two errors that project the same behave the same, which
/// is the comparison replay goldens need out of a type that cannot be
/// `PartialEq` itself. The test at the bottom of this file is the proof, and it
/// is what lets each provider go without its own retry fixtures.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ErrorProjection {
    Api {
        status: u16,
        retry_after: Option<Duration>,
        /// The body is read only through these answers, so two wordings that
        /// classify alike are the same error here.
        overflow: Option<Overflow>,
        auth_error: bool,
        thinking_unbound: bool,
    },
    Config,
    Tool,
    /// The kind is all anyone reads off an io error.
    Io(io::ErrorKind),
    /// Transports split on whether a connection was ever made.
    Http {
        connect_failure: bool,
    },
    Json,
    Channel,
    Cancelled,
    Timeout,
    EmptySummary,
}

impl AgentError {
    pub fn projection(&self) -> ErrorProjection {
        match self {
            Self::Api {
                status,
                retry_after,
                ..
            } => ErrorProjection::Api {
                status: *status,
                retry_after: *retry_after,
                overflow: self.overflow(),
                auth_error: self.is_auth_error(),
                thinking_unbound: self.is_thinking_unbound(),
            },
            Self::Config { .. } => ErrorProjection::Config,
            Self::Tool { .. } => ErrorProjection::Tool,
            Self::Io(e) => ErrorProjection::Io(e.kind()),
            Self::Http(e) => ErrorProjection::Http {
                connect_failure: is_connect_failure(e),
            },
            Self::Json(_) => ErrorProjection::Json,
            Self::Channel => ErrorProjection::Channel,
            Self::Cancelled => ErrorProjection::Cancelled,
            Self::Timeout { .. } => ErrorProjection::Timeout,
            Self::EmptySummary => ErrorProjection::EmptySummary,
        }
    }

    /// An API error with no `Retry-After` behind it. Everything that is not a
    /// response we read the headers of lands here, SSE error frames included.
    pub fn api(status: u16, message: impl Into<String>) -> Self {
        Self::Api {
            status,
            message: message.into(),
            retry_after: None,
        }
    }

    /// Which budget trying again would draw from, or `None` when trying again
    /// is pointless. The kinds are priced differently, so the retry loop needs
    /// more than a yes or no.
    pub fn retry_kind(&self) -> Option<RetryKind> {
        if self.is_context_overflow() {
            return None;
        }
        match self {
            Self::Api { status: 429, .. } => Some(RetryKind::RateLimit),
            Self::Api { status, .. } if *status >= 500 => Some(RetryKind::Transient),
            Self::Api { .. } if self.is_transport_bad_request() => Some(RetryKind::Connect),
            Self::Http(e) if is_connect_failure(e) => Some(RetryKind::Connect),
            Self::Io(e) if e.kind() == io::ErrorKind::ConnectionRefused => Some(RetryKind::Connect),
            Self::Io(_) | Self::Http(_) => Some(RetryKind::Transient),
            Self::Timeout { .. } => Some(RetryKind::Timeout),
            Self::Api { .. }
            | Self::Config { .. }
            | Self::Tool { .. }
            | Self::Channel
            | Self::Json(_)
            | Self::Cancelled
            | Self::EmptySummary => None,
        }
    }

    /// A 400 whose message is the bare HTTP reason phrase, `Bad Request`.
    ///
    /// Some servers answer a request they never got to read — the HTTP layer
    /// stopped partway through the body, so the request never reached the
    /// application that would judge its contents — with the status line's
    /// reason phrase as the whole error. Nothing about the body was refused,
    /// so the identical request on a fresh connection is the fix, and the
    /// failure reads as a connection failure rather than a content refusal.
    pub fn is_transport_bad_request(&self) -> bool {
        matches!(self, Self::Api { status: 400, message, .. } if message.trim() == "Bad Request")
    }

    pub fn is_retryable(&self) -> bool {
        self.retry_kind().is_some()
    }

    /// Refused for size, either cause.
    pub fn is_context_overflow(&self) -> bool {
        self.overflow().is_some()
    }

    /// Why a provider refused the request for size, and what it said about the
    /// numbers. The two causes have opposite remedies: one is fixed by asking
    /// for less output, the other only by dropping context.
    ///
    /// Provider error formats:
    /// - OpenAI:     400 "maximum context length is X tokens"  <https://platform.openai.com/docs/guides/error-codes>
    /// - vLLM:       400 "... you requested N tokens (A in the messages, B in the completion)"
    /// - llama.cpp:  400 "exceeds the available context size"  <https://github.com/ggml-org/llama.cpp/blob/master/tools/server/server-context.cpp>
    pub fn overflow(&self) -> Option<Overflow> {
        let Self::Api {
            status, message, ..
        } = self
        else {
            return None;
        };
        if !matches!(status, 400 | 413) {
            return None;
        }
        let m = message.to_lowercase();
        // Before the output-cap guard below: servers that enforce
        // `prompt + max_tokens <= window` name `max_tokens` while reporting a
        // budget overflow, and reading that as "our cap was malformed" turns a
        // one-field fix into an unrecoverable error.
        if let Some(budget) = budget_overflow(&m) {
            return Some(budget);
        }
        if *status == 413 {
            return Some(Overflow::Prompt);
        }
        // `Invalid 'max_tokens': integer above maximum value` reads as "token"
        // plus "maximum" and would sail through the sniff below. The caller
        // answers a prompt overflow by summarizing the session away, and no
        // amount of that fixes a cap we guessed too high. Our own 100k default
        // for unknown OpenAI-kind models is how you hit this.
        if OUTPUT_CAP_FIELDS.iter().any(|field| m.contains(field)) {
            return None;
        }
        let is_scope = m.contains("context")
            || m.contains("token")
            || m.contains("prompt")
            || m.contains("input");
        let is_overflow = m.contains("exceeds")
            || m.contains("exceeded")
            || m.contains("too long")
            || m.contains("too many")
            || m.contains("maximum");
        (is_scope && is_overflow).then_some(Overflow::Prompt)
    }

    /// A thinking block was sent back under a prefix other than the one it
    /// was written under, and the account enforces that. The same body fails
    /// the same way every time, so only dropping the thinking gets past it.
    pub fn is_thinking_unbound(&self) -> bool {
        matches!(self, Self::Api { status: 400, message, .. } if message.contains(THINKING_UNBOUND))
    }

    /// The server will not take the body as it is, and none of the narrower
    /// checks knows why, so sending it again fails the same way every time.
    /// Overflow and unbound thinking are refusals too, but each has its own
    /// fix, so they stay out of here.
    pub fn is_body_refused(&self) -> bool {
        matches!(self, Self::Api { status, .. } if BODY_REFUSED_STATUSES.contains(status))
            && !self.is_context_overflow()
            && !self.is_thinking_unbound()
            && !self.is_transport_bad_request()
    }

    pub fn is_auth_error(&self) -> bool {
        matches!(self, Self::Api { status: 401, .. })
    }

    /// Every server words the refusal its own way (`parameters: ['thinking']`,
    /// `argument supplied: thinking`, `["body","thinking"]`), so we look for
    /// the name as a whole word. `-` and `_` count as part of a word, or the
    /// `kimi-k2-thinking` model id that servers echo back would match too.
    pub fn rejects_param(&self, param: &str) -> bool {
        let Self::Api {
            status, message, ..
        } = self
        else {
            return false;
        };
        BODY_REFUSED_STATUSES.contains(status)
            && message
                .split(|c: char| !(c.is_alphanumeric() || c == '_' || c == '-'))
                .any(|word| word == param)
    }

    pub fn user_message(&self) -> String {
        match self {
            Self::Config { message } => message.clone(),
            Self::Api { status: 429, .. } => "rate limited, try again in a moment".into(),
            Self::Api { status: 529, .. } => "provider is overloaded, try again later".into(),
            Self::Api { status, .. } if *status >= 500 => format!("server error ({status})"),
            Self::Api { status: 401, .. } => {
                "authentication failed, check the provider's API key in providers.toml".into()
            }
            Self::Api {
                status, message, ..
            } => format!("API error ({status}): {message}"),
            Self::Tool { tool, message } => format!("{tool}: {message}"),
            Self::Io(e) if e.kind() == io::ErrorKind::ConnectionRefused => {
                CONNECT_FAILED_MESSAGE.into()
            }
            Self::Io(e) => format!("I/O error: {e}"),
            Self::Http(e) if is_connect_failure(e) => CONNECT_FAILED_MESSAGE.into(),
            Self::Http(_) => NETWORK_ERROR_MESSAGE.into(),
            Self::Timeout { .. } => "stream timed out, retrying".into(),
            Self::Json(_) => "received an invalid response from the API".into(),
            Self::Channel => "internal error, try again".into(),
            Self::Cancelled => "cancelled".into(),
            Self::EmptySummary => "compaction returned no summary, history kept as is".into(),
        }
    }

    pub async fn from_response(response: Response) -> Self {
        let status = response.status().as_u16();
        let headers = response.headers().clone();
        let body = response
            .text()
            .await
            .unwrap_or_else(|_| UNREADABLE_BODY_MESSAGE.into());
        Self::from_parts(
            status,
            |name| headers.get(name).and_then(|v| v.to_str().ok()),
            body,
        )
    }

    /// The one classifier for a failed HTTP exchange, built from what any
    /// client can hand over: the status, a header lookup by lowercase name,
    /// and the body text. [`Self::from_response`] is this over reqwest, and a
    /// plugin's `project.net` response reaches it through the same parts, so a
    /// failure reads the same whichever side made the request.
    pub fn from_parts<'a>(
        status: u16,
        header: impl Fn(&str) -> Option<&'a str>,
        body: String,
    ) -> Self {
        Self::Api {
            status,
            message: body,
            retry_after: header(RETRY_AFTER_HEADER).and_then(parse_retry_after),
        }
    }

    /// How long the server asked us to wait, when it bothered to say. Always a
    /// positive duration: only [`Self::from_parts`] ever reads headers, and an
    /// error built any other way answers `None` and the caller falls back on
    /// its own backoff.
    pub fn retry_after(&self) -> Option<Duration> {
        match self {
            Self::Api { retry_after, .. } => *retry_after,
            _ => None,
        }
    }

    pub fn retry_message(&self) -> String {
        match self {
            Self::Api { status: 429, .. } => "Rate limited".into(),
            Self::Api { status: 529, .. } => "Provider is overloaded".into(),
            Self::Api { status, .. } if *status >= 500 => format!("Server error ({status})"),
            Self::Io(_) | Self::Http(_) => "Connection error".into(),
            Self::Timeout { .. } => "Stream timed out".into(),
            _ => self.to_string(),
        }
    }
}

impl<T> From<SendError<T>> for AgentError {
    fn from(_: SendError<T>) -> Self {
        Self::Channel
    }
}

impl From<storage::StorageError> for AgentError {
    fn from(e: storage::StorageError) -> Self {
        match e {
            storage::StorageError::Io(io) => Self::Io(io),
            storage::StorageError::Json(j) => Self::Json(j),
            other => Self::api(0, other.to_string()),
        }
    }
}

/// A header someone wrote that cannot go on a request, named in the message.
impl From<HeaderError> for AgentError {
    fn from(e: HeaderError) -> Self {
        Self::Config {
            message: e.to_string(),
        }
    }
}

/// The only way a reqwest error enters the type. The URL goes first: a key in
/// the query would otherwise reach project.log through
/// `error = %e`. A request that cannot be built, from a malformed URL or a
/// header value the wire cannot carry, is a config mistake that no retry fixes.
impl From<reqwest::Error> for AgentError {
    fn from(e: reqwest::Error) -> Self {
        if e.is_builder() {
            return Self::Config {
                message: format!("request error: {}", error_chain(&e)),
            };
        }
        Self::Http(e.without_url())
    }
}

/// Only the delta-seconds form ("30", "60"). The HTTP-date form is legal but
/// providers do not send it, and guessing a backoff beats parsing dates.
///
/// `0` is not a hint. A usage endpoint may answer a persistent 429
/// with `Retry-After: 0`, and sleeping for zero seconds before asking the same
/// rate limiter again is a tight loop, not a backoff.
fn parse_retry_after(value: &str) -> Option<Duration> {
    match value.trim().parse::<u64>() {
        Ok(secs) if secs > 0 => Some(Duration::from_secs(secs)),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::AgentError;
    use crate::retry::RetryKind;

    #[test]
    fn bare_bad_request_is_a_transport_failure_not_a_refusal() {
        let e = AgentError::api(400, "Bad Request");
        assert!(e.is_transport_bad_request());
        assert!(!e.is_body_refused());
        assert_eq!(e.retry_kind(), Some(RetryKind::Connect));
    }

    #[test]
    fn detailed_400_stays_a_body_refusal() {
        let e = AgentError::api(400, "messages: the model's chat template refused this conversation");
        assert!(!e.is_transport_bad_request());
        assert!(e.is_body_refused());
        assert_eq!(e.retry_kind(), None);
    }

    #[test]
    fn bad_request_phrase_in_a_longer_message_is_not_transport() {
        let e = AgentError::api(400, "Bad Request: unknown field `foo`");
        assert!(!e.is_transport_bad_request());
        assert!(e.is_body_refused());
        assert_eq!(e.retry_kind(), None);
    }

    #[test]
    fn bad_request_phrase_on_another_status_is_not_transport() {
        let e = AgentError::api(422, "Bad Request");
        assert!(!e.is_transport_bad_request());
        assert!(e.is_body_refused());
    }
}
