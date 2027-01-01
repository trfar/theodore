//! CP-facing event envelope, written as JSONL to `--cp-events-file`.
//!
//! Stdout stays pure SDK stream-json. This side channel is the only
//! vocabulary a Control Plane needs: `running`, `needs_decision`,
//! `completed`, and `error`. It is a translation of events the SDK mode
//! already emits, not a second event system.

use std::fs::OpenOptions;
use std::io::Write;
use std::path::Path;

use serde::Serialize;
use storage::now_millis;

/// Answers a `needs_decision` may carry, in the order a CP should offer
/// them. Kept in sync with `agent::permissions::PermissionAnswer`'s
/// headless-decodable variants.
pub const DECISION_OPTIONS: &[&str] = &[
    "allow_once",
    "allow_session",
    "deny",
    "deny_with_guidance",
];

#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum CpEvent {
    Running {
        ts: u64,
        session_id: String,
    },
    NeedsDecision {
        ts: u64,
        session_id: String,
        request_id: String,
        tool: String,
        options: &'static [&'static str],
        #[serde(skip_serializing_if = "Option::is_none")]
        kind: Option<&'static str>,
        #[serde(skip_serializing_if = "Option::is_none")]
        questions: Option<serde_json::Value>,
    },
    Completed {
        ts: u64,
        session_id: String,
        stop_reason: Option<String>,
    },
    Error {
        ts: u64,
        session_id: String,
        error: String,
    },
}

impl CpEvent {
    pub fn running(session_id: impl Into<String>) -> Self {
        Self::Running {
            ts: now_millis(),
            session_id: session_id.into(),
        }
    }

    pub fn needs_decision(
        session_id: impl Into<String>,
        request_id: impl Into<String>,
        tool: impl Into<String>,
    ) -> Self {
        Self::NeedsDecision {
            ts: now_millis(),
            session_id: session_id.into(),
            request_id: request_id.into(),
            tool: tool.into(),
            options: DECISION_OPTIONS,
            kind: Some("permission"),
            questions: None,
        }
    }

    pub fn needs_question(
        session_id: impl Into<String>,
        request_id: impl Into<String>,
        questions: serde_json::Value,
    ) -> Self {
        Self::NeedsDecision {
            ts: now_millis(),
            session_id: session_id.into(),
            request_id: request_id.into(),
            tool: "Question".into(),
            options: &[],
            kind: Some("question"),
            questions: Some(questions),
        }
    }

    pub fn completed(session_id: impl Into<String>, stop_reason: Option<String>) -> Self {
        Self::Completed {
            ts: now_millis(),
            session_id: session_id.into(),
            stop_reason,
        }
    }

    pub fn error(session_id: impl Into<String>, error: impl Into<String>) -> Self {
        Self::Error {
            ts: now_millis(),
            session_id: session_id.into(),
            error: error.into(),
        }
    }
}

/// Append one envelope line. Best effort at the call site: a failed
/// envelope write must never take the run down, so callers log and move on.
pub fn append_event(path: &Path, event: &CpEvent) -> std::io::Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let line = serde_json::to_string(event)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    let mut file = OpenOptions::new().create(true).append(true).open(path)?;
    writeln!(file, "{line}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn envelope_shapes_are_stable() {
        let running = serde_json::to_string(&CpEvent::running("s1")).unwrap();
        assert!(running.contains(r#""type":"running""#), "{running}");
        assert!(running.contains(r#""session_id":"s1""#), "{running}");

        let decision = serde_json::to_string(&CpEvent::needs_decision("s1", "req_1", "Bash"))
            .unwrap();
        assert!(decision.contains(r#""type":"needs_decision""#), "{decision}");
        assert!(decision.contains(r#""request_id":"req_1""#), "{decision}");
        assert!(decision.contains(r#""options":["allow_once","allow_session","deny","deny_with_guidance"]"#), "{decision}");

        let done = serde_json::to_string(&CpEvent::completed("s1", None)).unwrap();
        assert!(done.contains(r#""type":"completed""#), "{done}");

        let err = serde_json::to_string(&CpEvent::error("s1", "boom")).unwrap();
        assert!(err.contains(r#""type":"error""#), "{err}");
        assert!(err.contains(r#""error":"boom""#), "{err}");
    }
}
