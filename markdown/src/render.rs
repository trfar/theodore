//! Width-aware markdown renderer. Theme-free: outputs semantic style
//! tokens that consumers (`project-ui`, `project-lua`) map to their own colours.
//!
//! Single source of truth for layout: tables, code bars, wrapping, blank
//! lines. Everyone consumes `Line` values from here.

use std::borrow::Cow;
use std::iter;
use std::mem;

use highlight::{CodeHighlighter, SegmentColor, StyledSegment};
use unicode_segmentation::UnicodeSegmentation;
use unicode_width::UnicodeWidthStr;

use crate::{
    Block, BlockKind, Emphasis, InlineSpan, LineBlock, SpanKind, block_prefix, parse, parse_inline,
};

pub const CODE_BAR: &str = "│ ";
pub const CODE_BAR_WRAP: &str = "│";
/// Lines longer than this get truncated with `...` to protect the parser
/// and terminal from runaway output.
pub const TOOL_OUTPUT_MAX_LINE_BYTES: usize = 1_500;
const HR_CHAR: char = '─';
const MIN_COL_WIDTH: usize = 5;
const LONG_LINE_SUFFIX: &str = "...";

/// Semantic style token. Emphasis (bold/italic/strike/underline) lives on
/// the `Span`, not here, so they compose independently.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum StyleToken {
    Text,
    InlineCode,
    /// Syntax-highlighted token. Carries the resolved color + modifiers so the
    /// consumer doesn't need to know the language.
    Highlight {
        fg: SegmentColor,
        bold: bool,
        italic: bool,
        underline: bool,
    },
    CodeBar,
    Heading,
    ListMarker,
    TableBorder,
    HorizontalRule,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Span {
    pub text: String,
    pub style: StyleToken,
    pub emphasis: Emphasis,
}

impl Span {
    pub fn new(text: impl Into<String>, style: StyleToken) -> Self {
        Self {
            text: text.into(),
            style,
            emphasis: Emphasis::default(),
        }
    }

    pub fn with_emphasis(text: impl Into<String>, style: StyleToken, emphasis: Emphasis) -> Self {
        Self {
            text: text.into(),
            style,
            emphasis,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum LineKind {
    Paragraph,
    Heading,
    ListItem,
    Code,
    TableBorder,
    TableRow,
    HorizontalRule,
    Blank,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Line {
    pub kind: LineKind,
    pub spans: Vec<Span>,
}

impl Line {
    pub fn blank() -> Self {
        Self {
            kind: LineKind::Blank,
            spans: Vec::new(),
        }
    }

    pub fn width(&self) -> usize {
        self.spans.iter().map(|s| s.text.width()).sum()
    }

    pub fn is_blank(&self) -> bool {
        self.spans.is_empty() || self.spans.iter().all(|s| s.text.is_empty())
    }
}

pub fn render(text: &str, width: u16) -> Vec<Line> {
    Renderer::new().render(text, width)
}

/// Reuses highlighter and table-width caches across calls so streaming
/// (successive prefixes of a growing message) doesn't re-highlight completed
/// code lines. Caches are flushed automatically when the syntax theme changes.
pub struct Renderer {
    highlighters: Vec<CodeHighlighter>,
    table_col_widths: Vec<Vec<usize>>,
    theme_gen: u64,
    wrap_paragraphs: bool,
    incremental: bool,
}

impl Default for Renderer {
    fn default() -> Self {
        Self {
            highlighters: Vec::new(),
            table_col_widths: Vec::new(),
            theme_gen: highlight::theme_generation(),
            wrap_paragraphs: true,
            incremental: false,
        }
    }
}

impl Renderer {
    pub fn new() -> Self {
        Self::default()
    }

    /// Skip paragraph/heading/list wrapping (ratatui re-wraps those at
    /// paint time). Code blocks and tables still wrap.
    pub fn unwrapped() -> Self {
        Self {
            wrap_paragraphs: false,
            ..Self::default()
        }
    }

    /// For successive prefixes of one growing message: keeps per-block
    /// highlighter state so a new token costs one line, not one block.
    pub fn streaming() -> Self {
        Self {
            wrap_paragraphs: false,
            incremental: true,
            ..Self::default()
        }
    }

    /// [`Self::streaming`] that still wraps paragraphs, for callers that
    /// count the rows they get back.
    pub fn streaming_wrapped() -> Self {
        Self {
            incremental: true,
            ..Self::default()
        }
    }

    pub fn render(&mut self, text: &str, width: u16) -> Vec<Line> {
        let theme_gen = highlight::theme_generation();
        if theme_gen != self.theme_gen {
            self.highlighters.clear();
            self.theme_gen = theme_gen;
        }
        let text = text.trim_start_matches('\n');
        let blocks = parse(text);
        let mut lines: Vec<Line> = Vec::new();
        let mut state = RenderState {
            code_idx: 0,
            table_idx: 0,
            highlighters: &mut self.highlighters,
            table_col_widths: &mut self.table_col_widths,
            incremental: self.incremental,
        };
        let ctx = RenderCtx {
            width,
            wrap_paragraphs: self.wrap_paragraphs,
        };

        for block in &blocks {
            render_block(block, &mut lines, &mut state, &ctx);
        }

        state.highlighters.truncate(state.code_idx);
        state.table_col_widths.truncate(state.table_idx);
        finalize_lines(&mut lines);
        lines
    }
}

struct RenderCtx {
    width: u16,
    wrap_paragraphs: bool,
}

struct RenderState<'a> {
    code_idx: usize,
    table_idx: usize,
    highlighters: &'a mut Vec<CodeHighlighter>,
    table_col_widths: &'a mut Vec<Vec<usize>>,
    incremental: bool,
}

impl RenderState<'_> {
    /// A streaming block keeps growing, so it advances its own highlighter and
    /// pays only for the lines that just arrived. Everyone else renders text
    /// that is already finished, where the shared content cache turns a
    /// re-render at a new width into a lookup.
    fn code_segments(&mut self, lang: &str, code: &str) -> Vec<Vec<StyledSegment>> {
        if !self.incremental {
            return highlight::highlight_block(lang, code).as_ref().clone();
        }
        if self.code_idx >= self.highlighters.len() {
            self.highlighters.push(CodeHighlighter::new(lang));
        }
        self.highlighters[self.code_idx].update(code).to_vec()
    }
}

/// Streaming can split tokens differently than a oneshot render because the
/// highlighter sees partial input. Merging identical neighbours keeps the
/// span shape stable.
fn coalesce_adjacent_spans(spans: &mut Vec<Span>) {
    if spans.len() < 2 {
        return;
    }
    let mut write = 0;
    for read in 1..spans.len() {
        if spans[write].style == spans[read].style && spans[write].emphasis == spans[read].emphasis
        {
            let tail = mem::take(&mut spans[read].text);
            spans[write].text.push_str(&tail);
        } else {
            write += 1;
            if write != read {
                spans.swap(write, read);
            }
        }
    }
    spans.truncate(write + 1);
}

fn render_block(
    block: &Block,
    lines: &mut Vec<Line>,
    state: &mut RenderState<'_>,
    ctx: &RenderCtx,
) {
    match block {
        Block::Lines(line_blocks) => {
            for lb in line_blocks {
                render_line_block(lb, lines, ctx);
            }
        }
        Block::Code { lang, code } => {
            ensure_blank_line(lines);
            let segments = state.code_segments(lang, code);
            let start = lines.len();
            for segs in segments {
                let mut spans = vec![Span::new(CODE_BAR, StyleToken::CodeBar)];
                for seg in segs {
                    spans.push(Span::new(
                        seg.text,
                        StyleToken::Highlight {
                            fg: seg.fg,
                            bold: seg.bold,
                            italic: seg.italic,
                            underline: seg.underline,
                        },
                    ));
                }
                coalesce_adjacent_spans(&mut spans);
                lines.push(Line {
                    kind: LineKind::Code,
                    spans,
                });
            }
            wrap_code_lines(lines, start, ctx.width);
            ensure_blank_line(lines);
            state.code_idx += 1;
        }
        Block::Table { rows, header_end } => {
            ensure_blank_line(lines);
            if state.table_idx >= state.table_col_widths.len() {
                state
                    .table_col_widths
                    .resize_with(state.table_idx + 1, Vec::new);
            }
            let pw = &mut state.table_col_widths[state.table_idx];
            lines.extend(render_table(rows, *header_end, ctx.width, pw));
            ensure_blank_line(lines);
            state.table_idx += 1;
        }
    }
}

fn render_line_block(lb: &LineBlock, lines: &mut Vec<Line>, ctx: &RenderCtx) {
    if matches!(lb.kind, BlockKind::HorizontalRule) {
        lines.push(Line {
            kind: LineKind::HorizontalRule,
            spans: vec![Span::new(hr_text(ctx.width), StyleToken::HorizontalRule)],
        });
        return;
    }

    let marker = block_prefix(&lb.kind).map(|p| Span::new(p, StyleToken::ListMarker));

    let is_heading = matches!(lb.kind, BlockKind::Heading(_));
    let kind = match &lb.kind {
        BlockKind::Heading(_) => LineKind::Heading,
        BlockKind::UnorderedListItem { .. } | BlockKind::OrderedListItem { .. } => {
            LineKind::ListItem
        }
        _ => LineKind::Paragraph,
    };

    let mut content_spans: Vec<Span> = Vec::new();
    for InlineSpan {
        text,
        kind: sk,
        emphasis,
    } in parse_inline(&lb.inline)
    {
        // Code keeps its own token inside headings so consumers can layer
        // code colours on top. The Lua bridge collapses to one name per span.
        let style = if sk == SpanKind::Code {
            StyleToken::InlineCode
        } else if is_heading {
            StyleToken::Heading
        } else {
            StyleToken::Text
        };
        content_spans.push(Span::with_emphasis(text, style, emphasis));
    }

    let marker_width = marker.as_ref().map_or(0, |m| m.text.width());
    let width = ctx.width as usize;

    if width == 0 || !ctx.wrap_paragraphs {
        let mut spans = Vec::new();
        if let Some(m) = marker {
            spans.push(m);
        }
        spans.extend(content_spans);
        lines.push(Line { kind, spans });
        return;
    }

    // If the marker is wider than the line, it gets its own row.
    // Otherwise it shares row 1 and continuations indent to align.
    let (first_row_marker, cont_indent, content_width) = if marker_width >= width {
        if let Some(mut mk) = marker {
            mk.text = mk.text.trim_start_matches(' ').to_owned();
            lines.push(Line {
                kind: kind.clone(),
                spans: vec![mk],
            });
        }
        (None, None, width)
    } else {
        let indent = marker
            .as_ref()
            .map(|_| Span::new(" ".repeat(marker_width), StyleToken::ListMarker));
        (marker, indent, width - marker_width)
    };

    let wrapped = wrap_spans(content_spans, content_width);

    if wrapped.is_empty() {
        if let Some(m) = first_row_marker {
            lines.push(Line {
                kind,
                spans: vec![m],
            });
        }
        return;
    }

    let mut first_row_marker = first_row_marker;
    for (i, row) in wrapped.into_iter().enumerate() {
        let mut spans = Vec::new();
        if i == 0 {
            if let Some(m) = first_row_marker.take() {
                spans.push(m);
            }
        } else if let Some(ref ind) = cont_indent {
            spans.push(ind.clone());
        }
        spans.extend(row);
        lines.push(Line {
            kind: kind.clone(),
            spans,
        });
    }
}

fn finalize_lines(lines: &mut Vec<Line>) {
    let mut write = 0;
    let mut prev_blank = false;
    for read in 0..lines.len() {
        let blank = lines[read].is_blank();
        if blank && prev_blank {
            continue;
        }
        if write != read {
            lines.swap(write, read);
        }
        write += 1;
        prev_blank = blank;
    }
    lines.truncate(write);
    while lines.last().is_some_and(Line::is_blank) {
        lines.pop();
    }
}

fn ensure_blank_line(lines: &mut Vec<Line>) {
    if !lines.last().is_some_and(Line::is_blank) {
        lines.push(Line::blank());
    }
}

/// Clusters, not chars: `⚠` + U+FE0F is two columns together but 1 + 0 apart,
/// and callers charge back the width of the whole slice, so counting per char
/// underflows their budget.
fn fit_width(text: &str, max_width: usize) -> usize {
    let mut width = 0;
    for (i, cluster) in text.grapheme_indices(true) {
        let cw = cluster.width();
        if width + cw > max_width {
            return i;
        }
        width += cw;
    }
    text.len()
}

/// Callers use this to force progress when nothing fits. Taking a whole
/// cluster keeps a base character with its selector and combining marks.
fn first_grapheme_len(text: &str) -> usize {
    text.graphemes(true).next().map_or(1, str::len)
}

fn wrap_code_lines(lines: &mut Vec<Line>, start: usize, width: u16) {
    let width = width as usize;
    if width == 0 {
        return;
    }
    let tail = lines.split_off(start);
    for line in tail {
        if line.width() <= width {
            lines.push(line);
        } else {
            lines.extend(split_line_with_bar(line, width));
        }
    }
}

fn split_line_with_bar(line: Line, width: usize) -> Vec<Line> {
    if line.spans.is_empty() {
        return vec![line];
    }

    let bar_span = line.spans[0].clone();
    let content_spans = &line.spans[1..];
    let first_avail = width.saturating_sub(CODE_BAR.width());
    let cont_avail = width.saturating_sub(CODE_BAR_WRAP.width());

    let mut result: Vec<Line> = Vec::new();
    let mut current_spans: Vec<Span> = vec![bar_span];
    let mut remaining = first_avail;

    for span in content_spans {
        let mut text = span.text.as_str();
        let style = span.style.clone();
        let emphasis = span.emphasis;

        while !text.is_empty() {
            let fits = fit_width(text, remaining);
            if fits == 0 {
                if current_spans.len() > 1 {
                    result.push(Line {
                        kind: LineKind::Code,
                        spans: mem::take(&mut current_spans),
                    });
                    current_spans = vec![Span::new(CODE_BAR_WRAP, StyleToken::CodeBar)];
                    remaining = cont_avail;
                    continue;
                }
                let head = first_grapheme_len(text);
                current_spans.push(Span::with_emphasis(
                    text[..head].to_owned(),
                    style.clone(),
                    emphasis,
                ));
                text = &text[head..];
                result.push(Line {
                    kind: LineKind::Code,
                    spans: mem::take(&mut current_spans),
                });
                current_spans = vec![Span::new(CODE_BAR_WRAP, StyleToken::CodeBar)];
                remaining = cont_avail;
                continue;
            }
            current_spans.push(Span::with_emphasis(
                text[..fits].to_owned(),
                style.clone(),
                emphasis,
            ));
            remaining -= text[..fits].width();
            text = &text[fits..];
            if !text.is_empty() {
                result.push(Line {
                    kind: LineKind::Code,
                    spans: mem::take(&mut current_spans),
                });
                current_spans = vec![Span::new(CODE_BAR_WRAP, StyleToken::CodeBar)];
                remaining = cont_avail;
            }
        }
    }

    if current_spans.len() > 1 || result.is_empty() {
        result.push(Line {
            kind: LineKind::Code,
            spans: current_spans,
        });
    }

    result
}

fn cell_display_width(cell: &str) -> usize {
    parse_inline(cell).iter().map(|s| s.text.width()).sum()
}

fn constrain_col_widths(col_widths: &mut [usize], available: usize) {
    let total: usize = col_widths.iter().sum();
    if total <= available {
        return;
    }
    for w in col_widths.iter_mut() {
        *w = (*w * available / total).max(MIN_COL_WIDTH).min(*w);
    }
    let mut excess = col_widths.iter().sum::<usize>().saturating_sub(available);
    while excess > 0 {
        let max_w = col_widths.iter().copied().max().unwrap_or(0);
        if max_w <= MIN_COL_WIDTH {
            break;
        }
        for w in col_widths.iter_mut() {
            if excess == 0 {
                break;
            }
            if *w == max_w && *w > MIN_COL_WIDTH {
                *w -= 1;
                excess -= 1;
            }
        }
    }
}

/// Soft-break on spaces, hard-break on cluster boundaries for long runs.
fn wrap_spans(spans: Vec<Span>, max_width: usize) -> Vec<Vec<Span>> {
    if max_width == 0 {
        return vec![spans];
    }
    let mut result: Vec<Vec<Span>> = Vec::new();
    let mut current: Vec<Span> = Vec::new();
    let mut remaining = max_width;

    for span in spans {
        let mut text = span.text.as_str();
        let style = span.style.clone();
        let emphasis = span.emphasis;

        while !text.is_empty() {
            let fits = fit_width(text, remaining);
            let word_end = if fits == text.len() || text.as_bytes()[fits] == b' ' {
                Some(fits)
            } else {
                text[..fits].rfind(' ').filter(|&sp| sp > 0)
            };
            // The row already holds earlier spans, so a word here that does
            // not fit whole (inline code, say) moves down instead of being cut.
            if fits == 0 || (word_end.is_none() && !current.is_empty()) {
                if current.is_empty() {
                    let head = first_grapheme_len(text);
                    current.push(Span::with_emphasis(
                        text[..head].to_owned(),
                        style.clone(),
                        emphasis,
                    ));
                    text = &text[head..];
                }
                result.push(mem::take(&mut current));
                remaining = max_width;
                text = text.strip_prefix(' ').unwrap_or(text);
                continue;
            }
            let take = word_end.unwrap_or(fits);
            let skip = take + usize::from(text[take..].starts_with(' '));
            current.push(Span::with_emphasis(
                text[..take].to_owned(),
                style.clone(),
                emphasis,
            ));
            remaining -= text[..take].width();
            text = &text[skip..];
            if take < fits && !text.is_empty() {
                result.push(mem::take(&mut current));
                remaining = max_width;
            }
        }
    }
    if !current.is_empty() || result.is_empty() {
        result.push(current);
    }
    result
}

fn spans_width(spans: &[Span]) -> usize {
    spans.iter().map(|s| s.text.width()).sum()
}

fn cell_spans(cell: &str, header: bool) -> Vec<Span> {
    parse_inline(cell)
        .into_iter()
        .map(
            |InlineSpan {
                 text,
                 kind,
                 emphasis,
             }| {
                let mut emphasis = emphasis;
                if header {
                    emphasis.bold = true;
                }
                let style = if kind == SpanKind::Code {
                    StyleToken::InlineCode
                } else {
                    StyleToken::Text
                };
                Span::with_emphasis(text, style, emphasis)
            },
        )
        .collect()
}

fn render_table(
    rows: &[Vec<String>],
    header_end: usize,
    width: u16,
    persistent_widths: &mut Vec<usize>,
) -> Vec<Line> {
    let col_count = rows.iter().map(|r| r.len()).max().unwrap_or(0);
    if col_count == 0 {
        return Vec::new();
    }

    let overhead = col_count * 3 + 1;
    let min_box_width = overhead + col_count * MIN_COL_WIDTH;
    if (width as usize) < min_box_width {
        return render_table_compact(rows, header_end, width);
    }

    let mut col_widths = vec![0usize; col_count];
    for row in rows {
        for (c, cell) in row.iter().enumerate() {
            col_widths[c] = col_widths[c].max(cell_display_width(cell));
        }
    }

    let available = (width as usize) - overhead;

    persistent_widths.resize(persistent_widths.len().max(col_count), 0);
    for (i, w) in col_widths.iter_mut().enumerate() {
        persistent_widths[i] = persistent_widths[i].max(*w);
        *w = persistent_widths[i];
    }

    constrain_col_widths(&mut col_widths, available);

    let mut lines = Vec::new();

    let border = |left: &str, mid: &str, right: &str, fill: &str| -> Line {
        let mut spans = vec![Span::new(left, StyleToken::TableBorder)];
        for (i, &w) in col_widths.iter().enumerate() {
            spans.push(Span::new(fill.repeat(w + 2), StyleToken::TableBorder));
            if i < col_count - 1 {
                spans.push(Span::new(mid, StyleToken::TableBorder));
            }
        }
        spans.push(Span::new(right, StyleToken::TableBorder));
        Line {
            kind: LineKind::TableBorder,
            spans,
        }
    };

    lines.push(border("╭", "┬", "╮", "─"));

    for (ri, row) in rows.iter().enumerate() {
        let header = ri < header_end;

        let wrapped_cells: Vec<Vec<Vec<Span>>> = (0..col_count)
            .map(|c| {
                let cell = row.get(c).map(String::as_str).unwrap_or("");
                wrap_spans(cell_spans(cell, header), col_widths[c])
            })
            .collect();

        let row_height = wrapped_cells.iter().map(|c| c.len()).max().unwrap_or(1);
        let row_emphasis = if header {
            Emphasis::BOLD
        } else {
            Emphasis::default()
        };

        for line_idx in 0..row_height {
            let mut spans = vec![Span::new("│ ", StyleToken::TableBorder)];
            for (c, &w) in col_widths.iter().enumerate() {
                let sub_line = wrapped_cells[c].get(line_idx);
                let content_width = sub_line.map_or(0, |sl| spans_width(sl));

                let pad = w.saturating_sub(content_width);

                if let Some(sl) = sub_line {
                    spans.extend(sl.iter().cloned());
                }
                spans.push(Span::with_emphasis(
                    " ".repeat(pad + 1),
                    StyleToken::Text,
                    row_emphasis,
                ));
                if c < col_count - 1 {
                    spans.push(Span::new("│ ", StyleToken::TableBorder));
                } else {
                    spans.push(Span::new("│", StyleToken::TableBorder));
                }
            }
            lines.push(Line {
                kind: LineKind::TableRow,
                spans,
            });
        }

        if ri + 1 < rows.len() {
            lines.push(border("├", "┼", "┤", "─"));
        }
    }

    lines.push(border("╰", "┴", "╯", "─"));

    lines
}

pub fn hr_text(width: u16) -> String {
    iter::repeat_n(HR_CHAR, width as usize).collect()
}

pub fn truncate_long_lines(text: &str) -> Cow<'_, str> {
    truncate_long_lines_at(text, TOOL_OUTPUT_MAX_LINE_BYTES)
}

pub fn truncate_long_lines_at(text: &str, max_bytes: usize) -> Cow<'_, str> {
    if !text.lines().any(|l| l.len() > max_bytes) {
        return Cow::Borrowed(text);
    }
    let mut result = String::with_capacity(text.len());
    for (i, line) in text.lines().enumerate() {
        if i > 0 {
            result.push('\n');
        }
        if line.len() > max_bytes {
            let mut boundary = max_bytes;
            while !line.is_char_boundary(boundary) {
                boundary -= 1;
            }
            result.push_str(&line[..boundary]);
            result.push_str(LONG_LINE_SUFFIX);
        } else {
            result.push_str(line);
        }
    }
    if text.ends_with('\n') {
        result.push('\n');
    }
    Cow::Owned(result)
}

/// Fallback when the terminal is too narrow for box-drawing borders.
fn render_table_compact(rows: &[Vec<String>], header_end: usize, width: u16) -> Vec<Line> {
    const CELL_SEP: &str = " | ";
    let mut lines = Vec::new();
    for (ri, row) in rows.iter().enumerate() {
        let header = ri < header_end;
        let mut spans: Vec<Span> = Vec::new();
        for (c, cell) in row.iter().enumerate() {
            if c > 0 {
                spans.push(Span::new(CELL_SEP, StyleToken::TableBorder));
            }
            spans.extend(cell_spans(cell, header));
        }
        for row_spans in wrap_spans(spans, width as usize) {
            lines.push(Line {
                kind: LineKind::TableRow,
                spans: row_spans,
            });
        }
    }
    lines
}
