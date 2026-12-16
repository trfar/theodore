use std::borrow::Cow;

use crate::theme;
use crate::theme::Theme;
use markdown::Emphasis;
use markdown::render::{self, Line as RLine, LineKind, Span as RSpan, StyleToken};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};

pub const TRUNCATION_PREFIX: &str = "...";
pub const EXPAND_HINT: &str = "click to expand";
pub(crate) const MIN_TRUNCATABLE_LINES: usize = 2;
/// Errors render here as plain text, and their header has no
/// line count. If a limit of 0 hid every line, the call would show nothing,
/// so the first line always stays.
const MIN_PLAIN_LINES: usize = 1;

/// Add `over`'s modifiers on top of `base`, keeping `base`'s colors.
fn apply_modifiers(base: Style, over: Style) -> Style {
    base.add_modifier(over.add_modifier)
        .remove_modifier(over.sub_modifier)
}

/// Recolor `base` with `over`'s colors and OR the modifiers.
fn overlay_style(base: Style, over: Style) -> Style {
    let mut out = base;
    if let Some(fg) = over.fg {
        out.fg = Some(fg);
    }
    if let Some(bg) = over.bg {
        out.bg = Some(bg);
    }
    apply_modifiers(out, over)
}

/// When `preserve_base_color` is set (headings), emphasis only adds modifiers
/// so the heading colour survives. Otherwise it recolors from the theme.
fn apply_emphasis(base: Style, emphasis: Emphasis, preserve_base_color: bool, t: &Theme) -> Style {
    let emph_style = match (emphasis.bold, emphasis.italic) {
        (true, true) => Some(t.bold_italic),
        (true, false) => Some(t.bold),
        (false, true) => Some(t.italic),
        (false, false) => None,
    };
    let combine = |s: Style, over: Style| {
        if preserve_base_color {
            apply_modifiers(s, over)
        } else {
            overlay_style(s, over)
        }
    };
    let mut style = base;
    if let Some(es) = emph_style {
        style = combine(style, es);
    }
    if emphasis.strike {
        style = combine(style, t.strikethrough);
    }
    style
}

fn style_for_token(
    token: &StyleToken,
    emphasis: Emphasis,
    base: Style,
    preserve_base_color: bool,
    t: &Theme,
) -> Style {
    match token {
        StyleToken::Text => apply_emphasis(base, emphasis, preserve_base_color, t),
        StyleToken::InlineCode => {
            let style = apply_emphasis(base, emphasis, preserve_base_color, t);
            overlay_style(style, t.inline_code)
        }
        StyleToken::Heading => apply_emphasis(t.heading, emphasis, true, t),
        StyleToken::Highlight {
            fg,
            bold,
            italic,
            underline,
        } => {
            let mut s = theme::segment_style(*fg);
            if *bold {
                s = s.add_modifier(Modifier::BOLD);
            }
            if *italic {
                s = s.add_modifier(Modifier::ITALIC);
            }
            if *underline {
                s = s.add_modifier(Modifier::UNDERLINED);
            }
            s
        }
        StyleToken::CodeBar => t.code_gutter,
        StyleToken::ListMarker => t.list_marker,
        StyleToken::TableBorder => t.table_border,
        StyleToken::HorizontalRule => t.horizontal_rule,
    }
}

/// Heading lines preserve heading colour through emphasis. Code lines start
/// from `Style::default()` so highlighter colours stand alone.
fn paint_line(line: &RLine, text_style: Style, t: &Theme) -> Line<'static> {
    let (base, preserve_color) = match line.kind {
        LineKind::Heading => (t.heading, true),
        LineKind::Code => (Style::default(), false),
        _ => (text_style, false),
    };
    let spans = line
        .spans
        .iter()
        .map(
            |RSpan {
                 text,
                 style,
                 emphasis,
             }| {
                Span::styled(
                    text.clone(),
                    style_for_token(style, *emphasis, base, preserve_color, t),
                )
            },
        )
        .collect::<Vec<_>>();
    Line::from(spans)
}

pub fn should_truncate(hidden: usize) -> bool {
    hidden >= MIN_TRUNCATABLE_LINES
}

pub fn truncation_notice(count: usize) -> String {
    debug_assert!(
        should_truncate(count),
        "truncation_notice called with count={count} below threshold"
    );
    format!("{TRUNCATION_PREFIX} ({count} lines) {EXPAND_HINT}")
}

pub struct Truncated<'a> {
    pub kept: &'a str,
    pub skipped: usize,
}

pub(crate) fn hr_line(width: u16, style: Style) -> Line<'static> {
    Line::from(Span::styled(render::hr_text(width), style))
}

fn prefix_span(prefix: &str, style: Style) -> Span<'static> {
    Span::styled(prefix.to_owned(), style.add_modifier(Modifier::BOLD))
}

/// Returns `Line::default()` when the prefix is empty so callers can use it
/// as a blank first line without an empty styled span sneaking in.
fn prefix_line(prefix: &str, style: Style) -> Line<'static> {
    if prefix.is_empty() {
        Line::default()
    } else {
        Line::from(prefix_span(prefix, style))
    }
}

/// Inline block kinds (paragraph, heading, list) share line 1 with their
/// prefix. Standalone kinds (code, table, hr) need a separate leader line.
fn shares_line_with_prefix(kind: &LineKind) -> bool {
    matches!(
        kind,
        LineKind::Paragraph | LineKind::Heading | LineKind::ListItem | LineKind::Blank
    )
}

pub fn plain_lines(
    text: &str,
    prefix: &str,
    text_style: Style,
    prefix_style: Style,
) -> Vec<Line<'static>> {
    let text = text.trim_start_matches('\n').trim_end();
    let mut lines: Vec<Line<'static>> = Vec::new();
    let mut first_line = true;

    for line in text.split('\n') {
        let mut spans: Vec<Span<'static>> = Vec::new();
        if first_line {
            if !prefix.is_empty() {
                spans.push(prefix_span(prefix, prefix_style));
            }
            first_line = false;
        }
        spans.push(Span::styled(line.to_owned(), text_style));
        lines.push(Line::from(spans));
    }

    if lines.is_empty() {
        lines.push(prefix_line(prefix, prefix_style));
    }

    lines
}

/// Paint semantic lines into ratatui lines, splicing the prefix onto
/// the first line (or as a standalone leader for non-inline blocks).
pub(crate) fn paint_semantic(
    semantic: &[RLine],
    prefix: &str,
    text_style: Style,
    prefix_style: Style,
) -> Vec<Line<'static>> {
    let t = theme::current();
    let mut lines: Vec<Line<'static>> = semantic
        .iter()
        .map(|l| paint_line(l, text_style, &t))
        .collect();

    if lines.is_empty() {
        lines.push(prefix_line(prefix, prefix_style));
        return lines;
    }

    if shares_line_with_prefix(&semantic[0].kind) {
        if !prefix.is_empty() {
            lines[0].spans.insert(0, prefix_span(prefix, prefix_style));
        }
    } else if !prefix.is_empty() {
        lines.insert(0, prefix_line(prefix, prefix_style));
    }

    lines
}

pub fn text_to_lines(
    text: &str,
    prefix: &str,
    text_style: Style,
    prefix_style: Style,
    width: u16,
    max_line_bytes: Option<usize>,
) -> Vec<Line<'static>> {
    let truncated;
    let text = match max_line_bytes {
        Some(limit) => {
            truncated = render::truncate_long_lines_at(text, limit);
            truncated.as_ref()
        }
        None => text,
    };
    let semantic = render::Renderer::unwrapped().render(text, width);
    paint_semantic(&semantic, prefix, text_style, prefix_style)
}

pub struct TruncatedOutput<'a> {
    pub kept: Cow<'a, str>,
    pub skipped: usize,
}

pub fn truncate_output(text: &str, max: usize) -> TruncatedOutput<'_> {
    let tr = truncate_lines(text, max);
    TruncatedOutput {
        kept: render::truncate_long_lines(tr.kept),
        skipped: tr.skipped,
    }
}

/// Keeps the head. Tools that want tail truncation do it in Lua instead
/// (ToolView `keep = "tail"`).
pub fn truncate_lines(s: &str, max: usize) -> Truncated<'_> {
    let Some((i, _)) = s.match_indices('\n').nth(max.max(MIN_PLAIN_LINES) - 1) else {
        return Truncated {
            kept: s,
            skipped: 0,
        };
    };
    let tail = &s[i..];
    let newlines = tail.matches('\n').count();
    let has_content = tail.bytes().any(|b| b != b'\n');
    let result = Truncated {
        kept: &s[..i],
        skipped: if has_content { newlines } else { 0 },
    };
    if result.skipped > 0 && !should_truncate(result.skipped) {
        return Truncated {
            kept: s,
            skipped: 0,
        };
    }
    result
}
