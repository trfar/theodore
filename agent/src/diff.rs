//! Single source of truth for turning `(before, after)` file snapshots into
//! structured hunks and unified text. `ToolOutput::Diff` only stores the two
//! snapshots; display text, hunks, and syntax-aware rendering are all derived
//! from them, so they cannot drift out of sync with what was written to disk.

use std::fmt::Write;

use serde::{Deserialize, Serialize};
use similar::{ChangeTag, TextDiff};

const CONTEXT_LINES: usize = 3;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiffSpan {
    pub text: String,
    pub emphasized: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum DiffLine {
    Unchanged(String),
    Added(Vec<DiffSpan>),
    Removed(Vec<DiffSpan>),
}

/// A contiguous group of changes plus surrounding context. `before_start` and
/// `after_start` are 1-indexed and let the renderer position two highlighters
/// (one walking `before`, one walking `after`) so removed lines are highlighted
/// in the old file's parser state and added lines in the new file's.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiffHunk {
    pub before_start: usize,
    pub after_start: usize,
    pub lines: Vec<DiffLine>,
}

pub fn compute_hunks(before: &str, after: &str) -> Vec<DiffHunk> {
    let diff = TextDiff::from_lines(before, after);
    let mut hunks = Vec::new();

    for group in diff.grouped_ops(CONTEXT_LINES) {
        let Some(first) = group.first() else { continue };
        let before_start = first.old_range().start + 1;
        let after_start = first.new_range().start + 1;
        let mut lines = Vec::new();

        for op in &group {
            for change in diff.iter_inline_changes(op) {
                let spans: Vec<DiffSpan> = change
                    .iter_strings_lossy()
                    .map(|(emphasized, text)| DiffSpan {
                        text: text.trim_end_matches('\n').to_owned(),
                        emphasized,
                    })
                    .collect();
                lines.push(match change.tag() {
                    ChangeTag::Equal => {
                        DiffLine::Unchanged(spans.into_iter().map(|s| s.text).collect())
                    }
                    ChangeTag::Delete => DiffLine::Removed(spans),
                    ChangeTag::Insert => DiffLine::Added(spans),
                });
            }
        }

        hunks.push(DiffHunk {
            before_start,
            after_start,
            lines,
        });
    }

    hunks
}

pub fn unified_text(before: &str, after: &str, summary: &str, display_path: &str) -> String {
    let mut out = format!("{summary}\n--- {display_path}\n+++ {display_path}");
    let write_change = |out: &mut String, prefix: &str, spans: &[DiffSpan]| {
        let _ = write!(out, "\n{prefix}");
        for s in spans {
            out.push_str(&s.text);
        }
    };
    for hunk in compute_hunks(before, after) {
        out.push('\n');
        for dl in &hunk.lines {
            match dl {
                DiffLine::Unchanged(t) => {
                    let _ = write!(out, "\n  {t}");
                }
                DiffLine::Removed(spans) => write_change(&mut out, "- ", spans),
                DiffLine::Added(spans) => write_change(&mut out, "+ ", spans),
            }
        }
    }
    out
}
