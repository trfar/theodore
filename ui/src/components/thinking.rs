//! Drawing the model's reasoning. The live stream, saved messages and the
//! `/btw` modal all ask this module, so they never disagree on when thinking
//! is collapsed.

use crate::components::tool_display::thinking_style;
use crate::markdown::{
    EXPAND_HINT, MIN_TRUNCATABLE_LINES, TRUNCATION_PREFIX, paint_semantic, should_truncate,
};
use crate::theme;

use config::ThinkingLines;
use markdown::code_block_start;
use markdown::render::{Line as RLine, Renderer};
use ratatui::style::Style;
use ratatui::text::{Line, Span};

use std::iter;

/// How many rows collapsed thinking keeps under its header, or `None` to draw
/// it in full. A click (`expanded`) wins over the config.
pub(crate) fn tail_rows(mode: ThinkingLines, expanded: bool) -> Option<usize> {
    match mode {
        ThinkingLines::Tail(rows) if !expanded => Some(rows),
        _ => None,
    }
}

/// Only drawing moves a typewriter forward, and the header-only view never
/// draws the text. Waiting on that reveal anyway would spin the loop at full
/// frame rate for as long as the model thinks.
pub(crate) fn reveals_text(mode: ThinkingLines, expanded: bool) -> bool {
    tail_rows(mode, expanded) != Some(0)
}

/// A click closes what a click opened, and opens what is drawn collapsed.
/// Thinking short enough to fit its tail is never collapsed, so just like a
/// short tool result it ignores clicks.
pub(crate) fn click_toggles(expanded: bool, drawn_collapsed: bool) -> bool {
    expanded || drawn_collapsed
}

/// The header and tail that stand in for the thinking, or `None` to draw it in
/// full, which is also what `tail` answers when the cut would hide too little.
/// With zero rows `tail` is never called, so the header-only view never ticks
/// a typewriter it does not show.
pub(crate) fn collapsed_view(
    rows: Option<usize>,
    line_count: usize,
    expandable: bool,
    tail: impl FnOnce(usize) -> Option<Vec<Line<'static>>>,
) -> Option<Vec<Line<'static>>> {
    let tail = match rows? {
        0 => Vec::new(),
        rows => tail(rows)?,
    };
    Some(
        iter::once(header(line_count, expandable))
            .chain(tail)
            .collect(),
    )
}

pub(crate) fn line_count(text: &str) -> usize {
    if text.is_empty() {
        0
    } else {
        text.bytes().filter(|&b| b == b'\n').count() + 1
    }
}

fn header(line_count: usize, expandable: bool) -> Line<'static> {
    let style = thinking_style();
    let mut notice = format!("{TRUNCATION_PREFIX} ({line_count} lines)");
    if expandable {
        notice.push(' ');
        notice.push_str(EXPAND_HINT);
    }
    Line::from(vec![
        Span::styled(style.label, style.label_style()),
        Span::styled(notice, theme::current().tool_dim),
    ])
}

/// The tail of a live stream. When the cut lands in a code block the tail
/// starts at its fence and stays there while the block grows, so a streaming
/// renderer can highlight just the new lines instead of the whole block on
/// every frame. That only holds while the start stays put, so moving it
/// starts over with a fresh renderer.
pub(crate) struct LiveTail {
    start: usize,
    renderer: Renderer,
}

impl Default for LiveTail {
    fn default() -> Self {
        Self {
            start: 0,
            renderer: Renderer::streaming_wrapped(),
        }
    }
}

impl LiveTail {
    fn render(&mut self, text: &str, start: usize, width: u16) -> Vec<RLine> {
        if start != self.start {
            *self = Self {
                start,
                ..Self::default()
            };
        }
        self.renderer.render(&text[start..], width)
    }
}

/// The last `rows` screen rows of `text`, or `None` when the cut would hide
/// too little to be worth a click. Only the end of the text is rendered, so a
/// long stream stays cheap to draw. One source line can wrap into many rows,
/// so there is no telling up front how much text fills `rows`. We start small
/// and double until it is enough. The header already shows the role prefix,
/// so the rows go without it. Finished text has no `live` tail and goes
/// through the shared block cache instead.
pub(crate) fn render_tail(
    text: &str,
    rows: usize,
    width: u16,
    text_style: Style,
    mut live: Option<&mut LiveTail>,
) -> Option<Vec<Line<'static>>> {
    let mut source_lines = rows.saturating_add(MIN_TRUNCATABLE_LINES);
    loop {
        let start = tail_start(text, source_lines);
        let whole = start == 0;
        let semantic = match live.as_deref_mut() {
            Some(live) => live.render(text, start, width),
            None => Renderer::new().render(&text[start..], width),
        };
        let mut lines = paint_semantic(&semantic, "", text_style, Style::default());
        while lines.last().is_some_and(is_blank) {
            lines.pop();
        }
        let hidden = lines.len().saturating_sub(rows);
        let truncates = should_truncate(hidden);
        if truncates || whole {
            return truncates.then(|| lines.split_off(hidden));
        }
        source_lines = source_lines.saturating_mul(2);
    }
}

/// Where the end of `text` holding its last `min_lines` lines starts. If that
/// is inside a code block it starts at the opening fence instead, so the code
/// still renders as code.
fn tail_start(text: &str, min_lines: usize) -> usize {
    let Some((newline, _)) = text.rmatch_indices('\n').nth(min_lines.saturating_sub(1)) else {
        return 0;
    };
    code_block_start(text, newline + 1)
}

fn is_blank(line: &Line<'_>) -> bool {
    line.spans.iter().all(|s| s.content.trim().is_empty())
}
