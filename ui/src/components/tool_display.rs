use super::{BackgroundBadge, BackgroundOutcome, DisplayMessage, ToolStatus};

use super::code_view;
use crate::animation::spinner_str;
use crate::theme;
use code_view::RenderLimits;
use code_view::SectionFlags;
use config::{ClockFormat, ToolOutputLines};

use std::borrow::Cow;
use std::fmt::Write;
use std::ops::Range;
use std::sync::Arc;
use std::time::Instant;

use unicode_width::UnicodeWidthStr;

use jiff::Timestamp;
use jiff::tz::TimeZone;

use crate::markdown::{should_truncate, text_to_lines, truncate_output, truncation_notice};
use agent::tools::is_timeout_annotation;
use agent::{
    BufferSnapshot, InstructionBlock, SnapshotSpan, SpanColor, SpanStyle, ToolInput, ToolOutput,
};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};

use crate::render_worker::RenderWorker;

pub struct RenderCtx<'a> {
    pub started_at: Instant,
    pub width: u16,
    pub tool_output_lines: &'a ToolOutputLines,
}

pub const TOOL_INDICATOR: &str = "● ";
pub const BACKGROUND_INDICATOR: &str = "↗ ";
pub const MOVABLE_HINT: &str = "ctrl+b background";
const BACKGROUND_LABEL: &str = "background";
const BACKGROUND_CLICK_HINT: &str = "click to open";
const BACKGROUND_DONE_LABEL: &str = "done";
const BACKGROUND_FAILED_LABEL: &str = "failed";
const BACKGROUND_CANCELLED_LABEL: &str = "cancelled";
const BACKGROUND_LOST_LABEL: &str = "lost";
const SECS_PER_MINUTE: u64 = 60;
const SECS_PER_HOUR: u64 = 3600;
const RIGHT_INFO_GAP: &str = "  ";
const ASSISTANT_LABEL: &str = "Theodore> ";
const USER_LABEL: &str = "you> ";
const THINKING_LABEL: &str = "thinking> ";
pub(crate) const SPINNER_STYLE_NAME: &str = "spinner";
pub(crate) const SPINNER_STYLE_PREFIX: &str = "spinner:";

const CODE_OUTPUT_DIVIDER: &str = "────────────";
const ANNOTATION_SEP: &str = " · ";
/// Instruction blocks have no tool of their own, so they render under this name.
const INSTRUCTIONS_TOOL: &str = "load";
/// Stands in for a tool message whose role carries no name.
const UNNAMED_TOOL: &str = "?";

pub struct RoleStyle {
    pub accent: Style,
    pub label: &'static str,
    pub text_style: Style,
    pub use_markdown: bool,
    pub max_line_bytes: Option<usize>,
}

impl RoleStyle {
    pub fn label_style(&self) -> Style {
        self.accent.add_modifier(Modifier::BOLD)
    }
}

pub fn assistant_style() -> RoleStyle {
    RoleStyle {
        accent: theme::current().assistant_prefix,
        label: ASSISTANT_LABEL,
        text_style: theme::current().assistant,
        use_markdown: true,
        max_line_bytes: None,
    }
}

pub fn user_style() -> RoleStyle {
    RoleStyle {
        accent: theme::current().user,
        label: USER_LABEL,
        text_style: theme::current().user_text,
        use_markdown: false,
        max_line_bytes: None,
    }
}

pub fn thinking_style() -> RoleStyle {
    RoleStyle {
        accent: theme::current().thinking,
        label: THINKING_LABEL,
        text_style: theme::current().thinking,
        use_markdown: true,
        max_line_bytes: None,
    }
}

pub fn error_style() -> RoleStyle {
    RoleStyle {
        accent: theme::current().tool_error,
        label: "",
        text_style: theme::current().error,
        use_markdown: false,
        max_line_bytes: None,
    }
}

pub fn notice_style() -> RoleStyle {
    RoleStyle {
        accent: theme::current().tool_dim,
        label: "",
        text_style: theme::current().tool_dim,
        use_markdown: false,
        max_line_bytes: None,
    }
}

pub fn done_style() -> RoleStyle {
    RoleStyle {
        accent: theme::current().tool_success,
        label: "",
        text_style: theme::current().tool_success.add_modifier(Modifier::BOLD),
        use_markdown: false,
        max_line_bytes: None,
    }
}

pub struct ToolLines {
    pub lines: Vec<Line<'static>>,
    pub highlight: Option<HighlightRequest>,
    pub spinner_lines: Vec<(usize, usize)>,
    pub gutter: Span<'static>,
    pub gutter_spins: bool,
    /// Index of the first live-buffer snapshot line, recorded in the same
    /// pass that lays out `lines`, so click rows can never drift from them.
    pub snapshot_base: Option<usize>,
    pub truncation: SectionFlags,
    pub elapsed: Option<ElapsedSpan>,
}

/// The header span that shows how long a moved call has been running.
pub struct ElapsedSpan {
    pub span: usize,
    pub since: Instant,
    pub shown_secs: u64,
    pub width: u16,
}

impl ElapsedSpan {
    pub fn text(secs: u64) -> String {
        background_annotation(None, Some(secs))
    }

    /// Shows `secs` on the header. The text can grow, so the right info that
    /// follows it is re-fitted instead of being left to overflow and wrap.
    pub fn refit(&self, header: &mut Line<'static>, secs: u64) {
        let Some(span) = header.spans.get_mut(self.span) else {
            return;
        };
        span.content = Self::text(secs).into();
        refit_right_info(header, self.span + 1, self.width);
    }
}

pub struct HighlightRequest {
    pub range: (usize, usize),
    pub input: Option<Arc<ToolInput>>,
    pub output: Option<Arc<ToolOutput>>,
    pub limits: RenderLimits,
}

impl HighlightRequest {
    fn new(
        range: (usize, usize),
        input: Option<Arc<ToolInput>>,
        output: Option<Arc<ToolOutput>>,
        limits: RenderLimits,
    ) -> Option<Self> {
        if range.0 == range.1 {
            return None;
        }
        let output = output.and_then(|o| match *o {
            ToolOutput::ReadCode { .. }
            | ToolOutput::WriteCode { .. }
            | ToolOutput::Diff { .. }
            | ToolOutput::GrepResult { .. }
            | ToolOutput::Instructions { .. } => Some(o),
            ToolOutput::Plain(_)
            | ToolOutput::Markdown(_)
            | ToolOutput::ReadDir(_)
            | ToolOutput::TodoList(_)
            | ToolOutput::Batch { .. }
            | ToolOutput::Image { .. } => None,
        });
        if input.is_none() && output.is_none() {
            return None;
        }
        Some(Self {
            range,
            input,
            output,
            limits,
        })
    }
}

impl ToolLines {
    pub fn send_highlight(&self, worker: &RenderWorker) -> Option<u64> {
        let hl = self.highlight.as_ref()?;
        Some(worker.send(hl.input.clone(), hl.output.clone(), hl.limits))
    }
}

pub fn format_timestamp_now(format: ClockFormat) -> String {
    let zoned = Timestamp::now().to_zoned(TimeZone::system());
    zoned.strftime(crate::clock::hms(format)).to_string()
}

type RightPart<'a> = Option<(&'a str, Style)>;

fn right_parts_len(parts: &[RightPart]) -> Option<usize> {
    let (count, width) = parts
        .iter()
        .flatten()
        .fold((0, 0), |(count, width), (text, _)| {
            (count + 1, width + UnicodeWidthStr::width(*text))
        });
    (count > 0).then(|| width + RIGHT_INFO_GAP.len() * (count - 1) + 1)
}

fn spans_width(spans: &[Span]) -> usize {
    spans
        .iter()
        .map(|s| UnicodeWidthStr::width(s.content.as_ref()))
        .sum()
}

/// Right-aligns the hint, usage and timestamp on the header line. Whole
/// pieces are dropped from the left (hint, then usage) when there is no room
/// for all of them, so the header text never moves and nothing wraps.
pub fn append_right_info(
    line: &mut Line<'static>,
    hint: Option<&str>,
    usage: Option<&str>,
    timestamp: Option<&str>,
    width: u16,
) {
    let palette = theme::current();
    let parts: [RightPart; 3] = [
        hint.map(|h| (h, palette.tool_dim)),
        usage.map(|u| (u, palette.tool_dim)),
        timestamp.map(|t| (t, palette.timestamp)),
    ];
    let header_width = spans_width(&line.spans);
    let w = width as usize;
    let Some((parts, suffix_len)) = (0..parts.len()).find_map(|dropped| {
        let kept = &parts[dropped..];
        let len = right_parts_len(kept)?;
        (header_width + 1 + len <= w).then_some((kept, len))
    }) else {
        return;
    };
    line.spans
        .push(Span::raw(" ".repeat(w - header_width - suffix_len)));
    for (i, (text, style)) in parts.iter().flatten().enumerate() {
        if i > 0 {
            line.spans.push(Span::raw(RIGHT_INFO_GAP));
        }
        line.spans.push(Span::styled((*text).to_owned(), *style));
    }
}

/// Re-fits the right info laid out by `append_right_info` after the header
/// grew: `pad_idx` is its padding span. Re-pads when it still fits, otherwise
/// drops whole pieces from the left, and everything when none fit.
fn refit_right_info(line: &mut Line<'static>, pad_idx: usize, width: u16) {
    if pad_idx >= line.spans.len() {
        return;
    }
    let header_width = spans_width(&line.spans[..pad_idx]);
    let mut right_width = spans_width(&line.spans[pad_idx + 1..]) + 1;
    let w = width as usize;
    while header_width + 1 + right_width > w {
        let first = pad_idx + 1;
        if line.spans.len() <= first + 1 {
            line.spans.truncate(pad_idx);
            return;
        }
        right_width -= spans_width(&line.spans[first..first + 2]);
        line.spans.drain(first..first + 2);
    }
    line.spans[pad_idx].content = " ".repeat(w - header_width - right_width).into();
}

/// Columns the movable hint covers on a header line, if it was drawn.
pub fn hint_columns(header: &Line<'_>) -> Option<Range<u16>> {
    let mut col = 0usize;
    for span in &header.spans {
        let width = UnicodeWidthStr::width(span.content.as_ref());
        if span.content == MOVABLE_HINT {
            return Some(col as u16..(col + width) as u16);
        }
        col += width;
    }
    None
}

fn format_elapsed(secs: u64) -> String {
    if secs < SECS_PER_MINUTE {
        format!("{secs}s")
    } else if secs < SECS_PER_HOUR {
        format!("{}m{:02}s", secs / SECS_PER_MINUTE, secs % SECS_PER_MINUTE)
    } else {
        format!(
            "{}h{:02}m",
            secs / SECS_PER_HOUR,
            secs % SECS_PER_HOUR / SECS_PER_MINUTE
        )
    }
}

/// A running task says how long it has run and where to watch it. An ended
/// one says how it ended in words, since two endings share a color.
fn background_annotation(outcome: Option<BackgroundOutcome>, elapsed_secs: Option<u64>) -> String {
    let mut text = format!(" ({BACKGROUND_LABEL}");
    match outcome {
        None => {
            if let Some(secs) = elapsed_secs {
                text.push_str(ANNOTATION_SEP);
                text.push_str(&format_elapsed(secs));
            }
            text.push_str(ANNOTATION_SEP);
            text.push_str(BACKGROUND_CLICK_HINT);
        }
        Some(outcome) => {
            text.push_str(ANNOTATION_SEP);
            text.push_str(outcome_label(outcome));
        }
    }
    text.push(')');
    text
}

fn outcome_label(outcome: BackgroundOutcome) -> &'static str {
    match outcome {
        BackgroundOutcome::Done => BACKGROUND_DONE_LABEL,
        BackgroundOutcome::Error => BACKGROUND_FAILED_LABEL,
        BackgroundOutcome::Cancelled => BACKGROUND_CANCELLED_LABEL,
        BackgroundOutcome::Lost => BACKGROUND_LOST_LABEL,
    }
}

/// The dot a background task's result notice opens with, colored the way
/// the moved row's own dot ends.
pub fn outcome_glyph(outcome: BackgroundOutcome) -> Span<'static> {
    let indicator = Indicator::from(Some(outcome));
    Span::styled(finished_glyph(indicator), finished_style(indicator))
}

#[derive(Clone, Copy)]
enum Indicator {
    InProgress,
    Success,
    Error,
    Cancelled,
    Moved,
}

impl From<ToolStatus> for Indicator {
    fn from(s: ToolStatus) -> Self {
        match s {
            ToolStatus::InProgress => Self::InProgress,
            ToolStatus::Success => Self::Success,
            ToolStatus::Error => Self::Error,
        }
    }
}

impl From<Option<BackgroundOutcome>> for Indicator {
    fn from(outcome: Option<BackgroundOutcome>) -> Self {
        match outcome {
            None => Self::Moved,
            Some(BackgroundOutcome::Done) => Self::Success,
            Some(BackgroundOutcome::Error) => Self::Error,
            Some(BackgroundOutcome::Cancelled | BackgroundOutcome::Lost) => Self::Cancelled,
        }
    }
}

struct ResolvedOutput<'a> {
    text: Option<Cow<'a, str>>,
    skipped: usize,
}

fn resolve_output<'a>(
    output: Option<&'a ToolOutput>,
    body: Option<&'a str>,
    live_output: Option<&'a str>,
    pre_truncated: usize,
    limits: RenderLimits,
) -> ResolvedOutput<'a> {
    let full_text: Option<Cow<'a, str>> = output.and_then(plain_output_text).map(Cow::Borrowed);

    let expanded = limits.is_output_expanded();
    let (raw_text, already_truncated): (Option<Cow<'a, str>>, usize) = if expanded {
        match &full_text {
            Some(t) => (Some(t.clone()), 0),
            None if output.is_some() => {
                return ResolvedOutput {
                    text: None,
                    skipped: 0,
                };
            }
            None => match live_output {
                Some(live) => (Some(Cow::Borrowed(live)), 0),
                None => match body {
                    Some(b) => (Some(Cow::Borrowed(b)), pre_truncated),
                    None => (None, 0),
                },
            },
        }
    } else {
        match (body, &full_text) {
            (Some(b), _) => (Some(Cow::Borrowed(b)), pre_truncated),
            (None, Some(t)) => (Some(t.clone()), 0),
            (None, None) if output.is_some() => {
                return ResolvedOutput {
                    text: None,
                    skipped: 0,
                };
            }
            (None, None) => (None, 0),
        }
    };

    let (text, skipped) = match raw_text {
        Some(t) if !t.is_empty() => {
            let tr = truncate_output(&t, limits.output);
            let s = if tr.skipped > 0 {
                tr.skipped
            } else {
                already_truncated
            };
            (Some(Cow::Owned(tr.kept.into_owned())), s)
        }
        _ => (None, already_truncated),
    };

    ResolvedOutput { text, skipped }
}

struct ToolLineBuilder {
    lines: Vec<Line<'static>>,
    spinner_lines: Vec<(usize, usize)>,
    snapshot_base: Option<usize>,
    content_range: (usize, usize),
    width: u16,
    truncation: SectionFlags,
    limits: RenderLimits,
    markdown: bool,
    indicator: Indicator,
    elapsed: Option<ElapsedSpan>,
}

impl ToolLineBuilder {
    fn new(
        width: u16,
        expanded: SectionFlags,
        max_output_lines: usize,
        indicator: Indicator,
    ) -> Self {
        let limits = RenderLimits::new(expanded, max_output_lines);
        Self {
            lines: Vec::new(),
            spinner_lines: Vec::new(),
            snapshot_base: None,
            content_range: (0, 0),
            width,
            truncation: SectionFlags::default(),
            limits,
            markdown: false,
            indicator,
            elapsed: None,
        }
    }

    fn apply_output_format(&mut self, output: Option<&ToolOutput>) {
        if output.is_some_and(ToolOutput::is_markdown) {
            self.markdown = true;
        }
    }

    fn push_header(
        &mut self,
        tool_name: &str,
        header: &str,
        annotation: Option<&str>,
        render_header: Option<&BufferSnapshot>,
    ) {
        let mut spans = vec![Span::styled(
            header_prefix(tool_name, header),
            theme::current().tool_prefix,
        )];
        if let Some(snapshot) = render_header {
            if let Some(first_line) = snapshot.lines.first() {
                let line_idx = self.lines.len();
                let spinners = &mut self.spinner_lines;
                bake_spans(
                    &first_line.spans,
                    &mut spans,
                    spinner_str(0),
                    self.indicator,
                    |span_idx| {
                        spinners.push((line_idx, span_idx));
                    },
                );
            }
        } else {
            spans.push(Span::styled(header.to_owned(), theme::current().tool));
        }
        if let Some(ann) = annotation {
            spans.push(Span::styled(
                format!(" ({ann})"),
                theme::current().tool_annotation,
            ));
        }
        self.lines.push(Line::from(spans));
    }

    fn push_background_annotation(&mut self, badge: &BackgroundBadge) {
        let Some(header) = self.lines.first_mut() else {
            return;
        };
        let ticking = badge
            .started_at
            .filter(|_| badge.outcome.is_none())
            .map(|since| (since, since.elapsed().as_secs()));
        self.elapsed = ticking.map(|(since, shown_secs)| ElapsedSpan {
            span: header.spans.len(),
            since,
            shown_secs,
            width: self.width,
        });
        header.spans.push(Span::styled(
            background_annotation(badge.outcome, ticking.map(|(_, secs)| secs)),
            theme::current().tool_dim,
        ));
    }

    fn push_code_content(&mut self, input: Option<&ToolInput>, output: Option<&ToolOutput>) {
        let content = code_view::render_tool_content(input, output, false, self.limits);
        self.truncation.script |= content.truncation.script;
        self.truncation.output |= content.truncation.output;
        let start = self.lines.len();
        self.lines.extend(content.lines);
        self.content_range = (start, self.lines.len());
    }

    fn push_resolved_output(&mut self, resolved: &ResolvedOutput<'_>) {
        if resolved.text.is_none() {
            return;
        }

        if self.content_range.1 > self.content_range.0 {
            self.lines.push(Line::from(Span::styled(
                CODE_OUTPUT_DIVIDER,
                theme::current().tool_dim,
            )));
        }

        if let Some(text) = &resolved.text {
            if self.markdown {
                self.push_markdown_body(text);
            } else {
                push_text_lines(&mut self.lines, text);
            }
            self.push_truncation_count(resolved.skipped);
        }
    }

    fn push_markdown_body(&mut self, text: &str) {
        let style = theme::current().assistant;
        let md_lines = text_to_lines(
            text,
            "",
            style,
            style,
            self.width,
            Some(markdown::render::TOOL_OUTPUT_MAX_LINE_BYTES),
        );
        self.lines.extend(md_lines);
    }

    fn push_truncation_count(&mut self, skipped: usize) {
        if should_truncate(skipped) {
            self.truncation.output = true;
            let text = truncation_notice(skipped);
            self.lines
                .push(Line::from(Span::styled(text, theme::current().tool_dim)));
        }
    }

    fn push_snapshot(&mut self, snapshot: &BufferSnapshot, started_at: Instant) {
        let base = self.lines.len();
        self.snapshot_base = Some(base);
        let total = snapshot.lines.len();
        let frame = spinner_str(started_at.elapsed().as_millis());
        let (lines, spinners) = snapshot_to_lines_range(snapshot, 0..total, frame, self.indicator);
        self.lines.extend(lines);
        self.spinner_lines
            .extend(spinners.into_iter().map(|(line, span)| (base + line, span)));
    }

    fn finish(
        self,
        started_at: Instant,
        input: Option<Arc<ToolInput>>,
        output: Option<Arc<ToolOutput>>,
    ) -> ToolLines {
        let highlight = HighlightRequest::new(self.content_range, input, output, self.limits);
        let gutter = match self.indicator {
            Indicator::InProgress => Span::styled(
                spinner_str(started_at.elapsed().as_millis()),
                theme::current().spinner,
            ),
            finished => Span::styled(finished_glyph(finished), finished_style(finished)),
        };
        ToolLines {
            lines: self.lines,
            highlight,
            spinner_lines: self.spinner_lines,
            gutter,
            gutter_spins: matches!(self.indicator, Indicator::InProgress),
            snapshot_base: self.snapshot_base,
            truncation: self.truncation,
            elapsed: self.elapsed,
        }
    }
}

fn push_text_lines(lines: &mut Vec<Line<'static>>, text: &str) {
    let style = theme::current().tool;
    lines.extend(
        text.lines()
            .map(|line| Line::from(Span::styled(line.to_owned(), style))),
    );
}

/// Bakes snapshot spans onto `out`. `"spinner"`-styled spans bake to the
/// current frame while a tool is in progress, and `on_spinner` gets their
/// span index in the same pass, so animation offsets can never drift from
/// the baked spans. Finished tools bake a static dot instead and record no
/// spinner position, so a stale `"spinner"` span can never keep animating.
fn bake_spans(
    src: &[SnapshotSpan],
    out: &mut Vec<Span<'static>>,
    spinner_frame: &'static str,
    indicator: Indicator,
    mut on_spinner: impl FnMut(usize),
) {
    for span in src {
        if matches!(&span.style, SpanStyle::Named(n) if n == SPINNER_STYLE_NAME) {
            match indicator {
                Indicator::InProgress => {
                    on_spinner(out.len());
                    out.push(Span::styled(spinner_frame, theme::current().spinner));
                }
                finished => out.push(Span::styled(
                    finished_glyph(finished),
                    finished_style(finished),
                )),
            }
        } else {
            out.push(Span::styled(
                span.text.clone(),
                resolve_span_style(&span.style),
            ));
        }
    }
}

fn finished_glyph(indicator: Indicator) -> &'static str {
    if matches!(indicator, Indicator::Moved) {
        BACKGROUND_INDICATOR
    } else {
        TOOL_INDICATOR
    }
}

fn finished_style(indicator: Indicator) -> Style {
    match indicator {
        Indicator::Error => theme::current().tool_error,
        // The color of a cancelled todo, without its strike, which would run
        // through the space after the dot as a stray line.
        Indicator::Cancelled => theme::current()
            .todo_cancelled
            .remove_modifier(Modifier::CROSSED_OUT),
        Indicator::Moved => theme::current().tool_dim,
        Indicator::InProgress | Indicator::Success => theme::current().tool_success,
    }
}

fn snapshot_to_lines_range(
    snapshot: &BufferSnapshot,
    range: std::ops::Range<usize>,
    spinner_frame: &'static str,
    indicator: Indicator,
) -> (Vec<Line<'static>>, Vec<(usize, usize)>) {
    let mut spinners = Vec::new();
    let lines = snapshot.lines[range]
        .iter()
        .enumerate()
        .map(|(i, sline)| {
            let mut spans = Vec::new();
            bake_spans(
                &sline.spans,
                &mut spans,
                spinner_frame,
                indicator,
                |span_idx| {
                    spinners.push((i, span_idx));
                },
            );
            Line::from(spans)
        })
        .collect();
    (lines, spinners)
}

fn span_color(c: SpanColor) -> Option<Color> {
    theme::segment_slot(theme::segment_color_from_span(c))
}

pub(crate) fn resolve_span_style(style: &SpanStyle) -> Style {
    match style {
        SpanStyle::Default => theme::current().tool,
        SpanStyle::Named(name) => theme::style_by_name(name),
        SpanStyle::Inline(inline) => {
            let mut s = Style::default();
            if let Some(fg) = inline.fg.and_then(span_color) {
                s = s.fg(fg);
            }
            if let Some(bg) = inline.bg.and_then(span_color) {
                s = s.bg(bg);
            }
            if inline.bold {
                s = s.bold();
            }
            if inline.italic {
                s = s.italic();
            }
            if inline.underline {
                s = s.underlined();
            }
            if inline.dim {
                s = s.dim();
            }
            if inline.strikethrough {
                s = s.crossed_out();
            }
            if inline.reversed {
                s = s.reversed();
            }
            s
        }
    }
}

pub fn build_tool_lines(
    msg: &DisplayMessage,
    status: ToolStatus,
    rctx: &RenderCtx,
    expanded: SectionFlags,
) -> ToolLines {
    let tool_name = msg.role.tool_name().unwrap_or(UNNAMED_TOOL);
    let (header, body) = match msg.text.split_once('\n') {
        Some((h, b)) => (h, Some(b)),
        None => (msg.text.as_str(), None),
    };

    let mut b = ToolLineBuilder::new(
        rctx.width,
        expanded,
        rctx.tool_output_lines.get(tool_name),
        msg.background
            .as_ref()
            .map_or_else(|| status.into(), |badge| badge.outcome.into()),
    );
    // A moved row only points at its task. The output streams in the task's
    // tab and the result comes back as a notice. The row keeps the head, like
    // a bash command, so you can still tell what runs. The rest of its text is
    // the receipt, which is meant for the model, not for you.
    if let Some(badge) = &msg.background {
        b.push_header(tool_name, header, None, msg.render_header.as_ref());
        b.push_background_annotation(badge);
        if let Some(head) = msg
            .render_snapshot
            .as_ref()
            .and_then(BufferSnapshot::head_only)
        {
            b.push_snapshot(&head, rctx.started_at);
        }
        return b.finish(rctx.started_at, None, None);
    }
    b.apply_output_format(msg.tool_output.as_deref());
    b.push_header(
        tool_name,
        header,
        msg.annotation.as_deref(),
        msg.render_header.as_ref(),
    );
    let has_snapshot = msg.render_snapshot.is_some();
    b.push_code_content(
        msg.tool_input.as_deref(),
        if has_snapshot {
            None
        } else {
            msg.tool_output.as_deref()
        },
    );
    let show_output = if let Some(ref snapshot) = msg.render_snapshot {
        b.push_snapshot(snapshot, rctx.started_at);
        // A denial can land while the snapshot still shows only the
        // pre-permission script preview, so the error goes below it.
        // But a collapsed snapshot keeps just a window of the output,
        // so checking the full text would duplicate long outputs. The
        // last line is a reliable probe: a tail-keep view always shows
        // it, a bare script preview never does.
        matches!(status, ToolStatus::Error) && {
            let err_text = msg.tool_output.as_deref().map(|o| o.as_text());
            let tail = err_text
                .as_deref()
                .or(body)
                .map_or("", str::trim)
                .lines()
                .next_back()
                .map_or("", str::trim);
            !tail.is_empty() && !snapshot.text().contains(tail)
        }
    } else {
        true
    };
    if show_output {
        let resolved = resolve_output(
            msg.tool_output.as_deref(),
            body,
            msg.live_output.as_deref(),
            msg.truncated_lines,
            b.limits,
        );
        b.push_resolved_output(&resolved);
    }
    b.finish(
        rctx.started_at,
        msg.tool_input.clone(),
        msg.tool_output.clone(),
    )
}

/// What `/` searches for one tool message, built on demand instead of kept
/// beside every rendered segment. It follows the same order
/// [`build_tool_lines`] draws in, except the output is never truncated: a
/// collapsed tool would otherwise hide its own body from search, and a tool
/// still running is searched through its live buffer.
pub fn search_text_for(msg: &DisplayMessage) -> String {
    let (header, body) = match msg.text.split_once('\n') {
        Some((h, b)) => (h, Some(b)),
        None => (msg.text.as_str(), None),
    };
    let tool_name = msg.role.tool_name().unwrap_or(UNNAMED_TOOL);
    if msg.background.is_some() {
        let mut out = header_search_text(tool_name, header, None);
        if let Some(head) = msg
            .render_snapshot
            .as_ref()
            .and_then(BufferSnapshot::head_only)
        {
            push_section(&mut out, &head.text());
        }
        return out;
    }
    let mut out = header_search_text(tool_name, header, msg.annotation.as_deref());

    let output = msg.tool_output.as_deref();
    if let Some(ToolInput::Code { code, .. } | ToolInput::Script { code, .. }) =
        msg.tool_input.as_deref()
    {
        push_section(&mut out, code.trim_end());
    }
    if let Some(text) = output.and_then(ToolOutput::structured_display_text) {
        push_section(&mut out, &text);
    }
    if let Some(snapshot) = &msg.render_snapshot {
        push_section(&mut out, &snapshot.text());
    }
    if let Some(text) = output
        .and_then(plain_output_text)
        .or(body)
        .or(msg.live_output.as_deref())
    {
        push_section(&mut out, text);
    }
    out
}

/// An instruction segment sits beside its tool but draws its own blocks, so it
/// searches on its own text.
pub fn instructions_search_text(blocks: &[InstructionBlock]) -> String {
    let (header, annotation) = instructions_header(blocks);
    let mut out = header_search_text(INSTRUCTIONS_TOOL, header, annotation.as_deref());
    for block in blocks {
        push_section(&mut out, &block.content);
    }
    out
}

/// A bash call without a description has an empty title, and a trailing
/// space here would sit next to the one the annotation starts with.
fn header_prefix(tool: &str, header: &str) -> String {
    if header.is_empty() {
        format!("{tool}>")
    } else {
        format!("{tool}> ")
    }
}

fn header_search_text(tool: &str, header: &str, annotation: Option<&str>) -> String {
    let prefix = header_prefix(tool, header);
    match annotation {
        Some(ann) => format!("{prefix}{header} ({ann})"),
        None => format!("{prefix}{header}"),
    }
}

fn push_section(out: &mut String, text: &str) {
    out.push('\n');
    out.push_str(text);
}

/// The untruncated output text, for the variants that carry one.
fn plain_output_text(output: &ToolOutput) -> Option<&str> {
    match output {
        ToolOutput::Plain(t) | ToolOutput::Markdown(t) | ToolOutput::ReadDir(t) => {
            Some(t.text.as_str())
        }
        ToolOutput::Batch { text } => Some(text.as_str()),
        _ => None,
    }
}

pub fn truncate_to_header(text: &mut String) {
    text.truncate(header_end(text));
}

/// A restored row with no body view holds its only copy of the output below
/// the header.
pub fn replace_header(text: &mut String, header: &str) {
    text.replace_range(..header_end(text), header);
}

fn header_end(text: &str) -> usize {
    text.find('\n').unwrap_or(text.len())
}

/// A moved call has no deadline left, so its timeout note would mislead.
pub(crate) fn without_timeout(annotation: &str) -> Option<String> {
    let kept: Vec<&str> = annotation
        .split(ANNOTATION_SEP)
        .filter(|note| !is_timeout_annotation(note))
        .collect();
    (!kept.is_empty()).then(|| kept.join(ANNOTATION_SEP))
}

/// Skips a note the row already shows. A `code_execution` run sends the same
/// "allowed by" mark for every call a plugin let through.
pub(crate) fn append_annotation(ann: &mut Option<String>, note: &str) {
    match ann {
        Some(a) if a.split(ANNOTATION_SEP).any(|shown| shown == note) => {}
        Some(a) => write!(a, "{ANNOTATION_SEP}{note}").unwrap(),
        None => *ann = Some(note.to_owned()),
    }
}

fn instructions_header(blocks: &[InstructionBlock]) -> (&str, Option<String>) {
    let path = blocks.first().map_or("", |b| b.path.as_str());
    let extra = (blocks.len() > 1).then(|| format!("+{}", blocks.len() - 1));
    (path, extra)
}

pub fn build_instructions_lines(
    blocks: &[InstructionBlock],
    width: u16,
    expanded: bool,
) -> ToolLines {
    let (header, annotation) = instructions_header(blocks);
    let exp = SectionFlags {
        script: false,
        output: expanded,
    };
    let mut b = ToolLineBuilder::new(
        width,
        exp,
        code_view::instruction_limit(expanded),
        Indicator::Success,
    );
    b.push_header(INSTRUCTIONS_TOOL, header, annotation.as_deref(), None);

    let start = b.lines.len();
    let has_truncation =
        code_view::render_instructions(blocks, &mut b.lines, b.limits.output, false);
    b.truncation.output |= has_truncation;
    b.content_range = (start, b.lines.len());

    let output = Arc::new(ToolOutput::Instructions {
        blocks: blocks.to_vec(),
    });
    b.finish(Instant::now(), None, Some(output))
}
