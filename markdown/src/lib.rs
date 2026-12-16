//! Markdown parser and width-aware renderer.
//!
//! The parser separates two orthogonal axes: `SpanKind` (text vs code) and
//! `Emphasis` (bold, italic, strike). They compose freely, so `***x***` is
//! bold+italic, and code inside bold keeps both.

pub mod render;

const BULLET: &str = "• ";
const LIST_INDENT_STEP: usize = 2;
const MAX_HEADING_LEVEL: u8 = 6;
const FENCE_MIN: usize = 3;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Emphasis {
    pub bold: bool,
    pub italic: bool,
    pub strike: bool,
    pub underline: bool,
}

impl Emphasis {
    pub const BOLD: Self = Self {
        bold: true,
        italic: false,
        strike: false,
        underline: false,
    };
    pub const ITALIC: Self = Self {
        bold: false,
        italic: true,
        strike: false,
        underline: false,
    };
    pub const BOLD_ITALIC: Self = Self {
        bold: true,
        italic: true,
        strike: false,
        underline: false,
    };
    pub const STRIKE: Self = Self {
        bold: false,
        italic: false,
        strike: true,
        underline: false,
    };
    pub const UNDERLINE: Self = Self {
        bold: false,
        italic: false,
        strike: false,
        underline: true,
    };

    pub fn merge(self, other: Self) -> Self {
        Self {
            bold: self.bold || other.bold,
            italic: self.italic || other.italic,
            strike: self.strike || other.strike,
            underline: self.underline || other.underline,
        }
    }

    pub fn is_empty(self) -> bool {
        !self.bold && !self.italic && !self.strike && !self.underline
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SpanKind {
    Text,
    Code,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct InlineSpan {
    pub text: String,
    pub kind: SpanKind,
    pub emphasis: Emphasis,
}

impl InlineSpan {
    pub fn text(text: impl Into<String>, emphasis: Emphasis) -> Self {
        Self {
            text: text.into(),
            kind: SpanKind::Text,
            emphasis,
        }
    }

    pub fn code(text: impl Into<String>, emphasis: Emphasis) -> Self {
        Self {
            text: text.into(),
            kind: SpanKind::Code,
            emphasis,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum BlockKind {
    Paragraph,
    Heading(u8),
    UnorderedListItem { depth: usize },
    OrderedListItem { depth: usize, marker: String },
    HorizontalRule,
}

/// Inline delimiters are kept intact here. Emphasis and code parsing is
/// deferred to `parse_inline` so callers can wrap before deciding styles.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LineBlock {
    pub kind: BlockKind,
    pub inline: String,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Block {
    Lines(Vec<LineBlock>),
    Code {
        lang: String,
        code: String,
    },
    Table {
        rows: Vec<Vec<String>>,
        header_end: usize,
    },
}

pub fn parse(text: &str) -> Vec<Block> {
    let mut blocks = Vec::new();
    let mut fences = CodeFences { text, pos: 0 };
    for (base, fence) in &mut fences {
        let before = text[base..base + fence.before_end].trim_end_matches('\n');
        if !before.is_empty() {
            blocks.extend(split_normal_blocks(before));
        }
        blocks.push(Block::Code {
            lang: fence.lang.to_owned(),
            code: fence.code.to_owned(),
        });
    }
    let rest = &text[fences.pos..];
    if !rest.is_empty() {
        blocks.extend(split_normal_blocks(rest));
    }
    blocks
}

/// Moves `offset` back to the opening fence when it lands inside a code block.
/// Rendering from the middle of a block would turn its code into prose. It
/// walks the same fences as [`parse`], so the two always agree on where
/// blocks are.
pub fn code_block_start(text: &str, offset: usize) -> usize {
    for (base, fence) in (CodeFences { text, pos: 0 }) {
        let open = base + fence.before_end;
        if offset <= open {
            break;
        }
        if offset < base + fence.block_end {
            return open;
        }
    }
    offset
}

/// Yields each fence with its base offset, because [`CodeFence`] positions
/// count from where the search started, not from the start of the text.
struct CodeFences<'a> {
    text: &'a str,
    pos: usize,
}

impl<'a> Iterator for CodeFences<'a> {
    type Item = (usize, CodeFence<'a>);

    fn next(&mut self) -> Option<Self::Item> {
        let rest = &self.text[self.pos..];
        let fence = find_code_fence(rest)?;
        let base = self.pos;
        let after = &rest[fence.block_end..];
        self.pos += fence.block_end + after.len() - after.trim_start_matches('\n').len();
        Some((base, fence))
    }
}

fn split_normal_blocks(text: &str) -> Vec<Block> {
    let mut lines_with_offsets: Vec<(usize, &str)> = Vec::new();
    let mut offset = 0;
    for line in text.split('\n') {
        lines_with_offsets.push((offset, line));
        offset += line.len() + 1;
    }

    let mut blocks: Vec<Block> = Vec::new();
    let mut normal_start: Option<usize> = None;
    let mut i = 0;

    while i < lines_with_offsets.len() {
        let (_, line) = lines_with_offsets[i];
        if is_table_row(line) {
            let table_start = i;
            let header_cols = parse_table_cells(line).len();
            let mut sep_idx = None;
            let mut j = i;
            while j < lines_with_offsets.len() && is_table_row(lines_with_offsets[j].1) {
                if sep_idx.is_none()
                    && is_separator_row(lines_with_offsets[j].1)
                    && parse_table_cells(lines_with_offsets[j].1).len() >= header_cols
                {
                    sep_idx = Some(j - table_start);
                }
                j += 1;
            }
            if let Some(si) = sep_idx
                && j - table_start >= 2
            {
                if let Some(ns) = normal_start.take() {
                    let start = lines_with_offsets[ns].0;
                    let end = lines_with_offsets[table_start].0;
                    let slice = text[start..end].trim_matches('\n');
                    if !slice.is_empty() {
                        blocks.push(Block::Lines(lines_to_blocks(slice)));
                    }
                }

                let table_end = if j < lines_with_offsets.len()
                    && j == lines_with_offsets.len() - 1
                    && lines_with_offsets[j].1.trim_start().starts_with('|')
                {
                    j + 1
                } else {
                    j
                };

                let mut rows = Vec::new();
                for (k, &(_, line)) in lines_with_offsets[table_start..table_end]
                    .iter()
                    .enumerate()
                {
                    if k != si {
                        rows.push(parse_table_cells(line));
                    }
                }
                blocks.push(Block::Table {
                    rows,
                    header_end: si,
                });
                i = table_end;
                continue;
            }
        }

        if normal_start.is_none() {
            normal_start = Some(i);
        }
        i += 1;
    }

    if let Some(ns) = normal_start {
        let start = lines_with_offsets[ns].0;
        let content = text[start..].trim_start_matches('\n');
        if !content.is_empty() {
            blocks.push(Block::Lines(lines_to_blocks(content)));
        }
    }

    if blocks.is_empty() {
        blocks.push(Block::Lines(lines_to_blocks(text)));
    }

    blocks
}

fn lines_to_blocks(text: &str) -> Vec<LineBlock> {
    text.split('\n').map(classify_line).collect()
}

fn classify_line(line: &str) -> LineBlock {
    if is_horizontal_rule(line) {
        return LineBlock {
            kind: BlockKind::HorizontalRule,
            inline: String::new(),
        };
    }
    if let Some((level, content)) = parse_heading(line) {
        return LineBlock {
            kind: BlockKind::Heading(level),
            inline: content.to_owned(),
        };
    }
    if let Some((indent_spaces, rest)) = parse_unordered_marker(line) {
        return LineBlock {
            kind: BlockKind::UnorderedListItem {
                depth: indent_spaces / LIST_INDENT_STEP,
            },
            inline: rest.to_owned(),
        };
    }
    if let Some((indent_spaces, marker, rest)) = parse_ordered_marker(line) {
        return LineBlock {
            kind: BlockKind::OrderedListItem {
                depth: indent_spaces / LIST_INDENT_STEP,
                marker: marker.to_owned(),
            },
            inline: rest.to_owned(),
        };
    }
    LineBlock {
        kind: BlockKind::Paragraph,
        inline: line.to_owned(),
    }
}

pub fn block_prefix(kind: &BlockKind) -> Option<String> {
    match kind {
        BlockKind::UnorderedListItem { depth } => {
            Some(format!("{}{BULLET}", " ".repeat(depth * LIST_INDENT_STEP)))
        }
        BlockKind::OrderedListItem { depth, marker } => {
            Some(format!("{}{marker} ", " ".repeat(depth * LIST_INDENT_STEP)))
        }
        BlockKind::Paragraph | BlockKind::Heading(_) | BlockKind::HorizontalRule => None,
    }
}

fn parse_heading(line: &str) -> Option<(u8, &str)> {
    let hashes = line.bytes().take_while(|&b| b == b'#').count();
    if hashes == 0 || hashes > MAX_HEADING_LEVEL as usize {
        return None;
    }
    let rest = &line[hashes..];
    let level = hashes as u8;
    if let Some(stripped) = rest.strip_prefix(' ') {
        Some((level, stripped.trim_end()))
    } else if rest.is_empty() {
        Some((level, ""))
    } else {
        None
    }
}

fn parse_unordered_marker(line: &str) -> Option<(usize, &str)> {
    let indent = line.bytes().take_while(|&b| b == b' ').count();
    let rest = &line[indent..];
    let marker = rest.as_bytes().first()?;
    if !matches!(marker, b'-' | b'*' | b'+') {
        return None;
    }
    let after = &rest[1..];
    let stripped = after.strip_prefix(' ')?;
    Some((indent, stripped))
}

fn parse_ordered_marker(line: &str) -> Option<(usize, &str, &str)> {
    let indent = line.bytes().take_while(|&b| b == b' ').count();
    let rest = &line[indent..];
    let digits_end = rest.bytes().take_while(u8::is_ascii_digit).count();
    if digits_end == 0 {
        return None;
    }
    let after_digits = &rest[digits_end..];
    if !after_digits.starts_with(". ") {
        return None;
    }
    Some((indent, &rest[..=digits_end], &after_digits[2..]))
}

fn is_horizontal_rule(line: &str) -> bool {
    let trimmed = line.trim();
    let first = match trimmed.as_bytes().first() {
        Some(b'-' | b'*' | b'_') => trimmed.as_bytes()[0],
        _ => return false,
    };
    trimmed.bytes().all(|b| b == first || b == b' ')
        && trimmed.bytes().filter(|&b| b == first).count() >= 3
}

fn is_table_row(line: &str) -> bool {
    let t = line.trim();
    t.starts_with('|') && t.ends_with('|') && t.matches('|').count() >= 2
}

fn is_separator_row(line: &str) -> bool {
    if !is_table_row(line) {
        return false;
    }
    parse_table_cells(line)
        .iter()
        .all(|cell| cell.bytes().all(|b| matches!(b, b'-' | b':')) && cell.contains('-'))
}

fn parse_table_cells(line: &str) -> Vec<String> {
    let t = line.trim();
    let inner = t.strip_prefix('|').unwrap_or(t);
    let inner = inner.strip_suffix('|').unwrap_or(inner);

    let bytes = inner.as_bytes();
    let mut cells = Vec::new();
    let mut current = String::new();
    let mut i = 0;

    while i < bytes.len() {
        if bytes[i] == b'`' {
            let run_len = count_backtick_run(bytes, i);
            if let Some((_, _, close_end)) = find_code_span_close(bytes, i, run_len) {
                current.push_str(&inner[i..close_end]);
                i = close_end;
            } else {
                current.push_str(&inner[i..]);
                i = bytes.len();
            }
        } else if bytes[i] == b'\\' && i + 1 < bytes.len() && bytes[i + 1] == b'|' {
            current.push('|');
            i += 2;
        } else if bytes[i] == b'|' {
            cells.push(current.trim().to_owned());
            current.clear();
            i += 1;
        } else {
            let ch = inner[i..].chars().next().unwrap();
            current.push(ch);
            i += ch.len_utf8();
        }
    }

    cells.push(current.trim().to_owned());
    cells
}

struct CodeFence<'a> {
    before_end: usize,
    lang: &'a str,
    code: &'a str,
    block_end: usize,
}

fn find_code_fence(text: &str) -> Option<CodeFence<'_>> {
    let bytes = text.as_bytes();
    let mut search_from = 0;
    while search_from < bytes.len() {
        let pos = text[search_from..].find("```")?;
        let abs = search_from + pos;
        if abs != 0 && bytes[abs - 1] != b'\n' {
            search_from = abs + FENCE_MIN;
            continue;
        }
        let fence_len = FENCE_MIN
            + bytes[abs + FENCE_MIN..]
                .iter()
                .take_while(|&&b| b == b'`')
                .count();
        let after_ticks = abs + fence_len;
        let Some(nl) = text[after_ticks..].find('\n') else {
            search_from = abs + fence_len;
            continue;
        };
        let info = &text[after_ticks..after_ticks + nl];
        if info.contains('`') {
            search_from = abs + fence_len;
            continue;
        }
        let lang = info.trim();
        let code_start = after_ticks + nl + 1;
        let fence_str = "`".repeat(fence_len);
        let mut offset = 0;
        let mut close: Option<(usize, usize)> = None;
        for line in text[code_start..].split('\n') {
            let trimmed = line.trim_end();
            if trimmed.len() >= fence_len
                && trimmed.starts_with(&fence_str)
                && !trimmed[fence_len..].starts_with('`')
            {
                close = Some((offset, line.len()));
                break;
            }
            offset += line.len() + 1;
        }
        let (code, block_end) = if let Some((close_off, close_line_len)) = close {
            let raw_end = code_start + close_off;
            let code_end = if raw_end > code_start && bytes[raw_end - 1] == b'\n' {
                raw_end - 1
            } else {
                raw_end
            };
            let trailing_start = code_start + close_off + fence_len;
            let trailing_end = code_start + close_off + close_line_len;
            let block_end = if text[trailing_start..trailing_end].trim().is_empty() {
                trailing_end
            } else {
                trailing_start
            };
            (&text[code_start..code_end], block_end)
        } else {
            (&text[code_start..], text.len())
        };
        return Some(CodeFence {
            before_end: abs,
            lang,
            code,
            block_end,
        });
    }
    None
}

/// Emphasis composes additively. Code spans are atomic and carry the
/// surrounding emphasis as a separate modifier.
pub fn parse_inline(text: &str) -> Vec<InlineSpan> {
    parse_inline_impl(text, Emphasis::default(), ParseMode::WithCode)
}

/// `EmphasisOnly` is for rescanning a region the outer pass already split on
/// code, so we don't re-recognize backticks we've already consumed.
#[derive(Clone, Copy, Eq, PartialEq)]
enum ParseMode {
    WithCode,
    EmphasisOnly,
}

fn parse_inline_impl(text: &str, base: Emphasis, mode: ParseMode) -> Vec<InlineSpan> {
    let bytes = text.as_bytes();
    let mut spans = Vec::new();
    let mut pos = 0;
    let mut plain_start = 0;

    let flush_plain =
        |spans: &mut Vec<InlineSpan>, plain: &str, base: Emphasis, mode: ParseMode| {
            if plain.is_empty() {
                return;
            }
            match mode {
                ParseMode::WithCode => {
                    spans.extend(parse_inline_impl(plain, base, ParseMode::EmphasisOnly))
                }
                ParseMode::EmphasisOnly => spans.push(InlineSpan::text(plain.to_owned(), base)),
            }
        };

    while pos < bytes.len() {
        if mode == ParseMode::WithCode && bytes[pos] == b'`' {
            let run_len = count_backtick_run(bytes, pos);
            if let Some((cs, ce, close_end)) = find_code_span_close(bytes, pos, run_len)
                && ce > cs
            {
                flush_plain(&mut spans, &text[plain_start..pos], base, mode);
                spans.push(InlineSpan::code(text[cs..ce].to_owned(), base));
                pos = close_end;
                plain_start = pos;
                continue;
            }
            pos += run_len;
            continue;
        }

        let outcome = match bytes[pos] {
            b'*' => try_star_emphasis(bytes, pos),
            b'~' => try_strike_emphasis(bytes, pos),
            b'_' => try_underscore_emphasis(bytes, pos),
            _ => InlineMatch::None,
        };

        match outcome {
            InlineMatch::Found {
                emphasis,
                content_start,
                close,
                delim_len,
            } => {
                flush_plain(&mut spans, &text[plain_start..pos], base, mode);
                let inner = base.merge(emphasis);
                spans.extend(parse_inline_impl(&text[content_start..close], inner, mode));
                pos = close + delim_len;
                plain_start = pos;
            }
            InlineMatch::Skip(n) => pos += n,
            InlineMatch::None => pos += 1,
        }
    }

    if plain_start < bytes.len() {
        flush_plain(&mut spans, &text[plain_start..], base, mode);
    }
    spans
}

enum InlineMatch {
    Found {
        emphasis: Emphasis,
        content_start: usize,
        close: usize,
        delim_len: usize,
    },
    /// `**` with no closer: skip past the whole open run, not just one byte,
    /// otherwise the second `*` would re-trigger a match.
    Skip(usize),
    None,
}

fn count_run(bytes: &[u8], pos: usize, ch: u8) -> usize {
    bytes[pos..].iter().take_while(|&&b| b == ch).count()
}

fn count_backtick_run(bytes: &[u8], pos: usize) -> usize {
    count_run(bytes, pos, b'`')
}

fn find_code_span_close(bytes: &[u8], pos: usize, run_len: usize) -> Option<(usize, usize, usize)> {
    let content_start = pos + run_len;
    let mut i = content_start;
    while i < bytes.len() {
        if bytes[i] == b'`' {
            let close_run = count_backtick_run(bytes, i);
            if close_run == run_len {
                return Some((content_start, i, i + run_len));
            }
            i += close_run;
        } else {
            i += 1;
        }
    }
    None
}

fn find_emphasis_close(bytes: &[u8], start: usize, delim: &[u8]) -> Option<usize> {
    let mut pos = start;
    while pos + delim.len() <= bytes.len() {
        if bytes[pos] == b'`' {
            let run = count_backtick_run(bytes, pos);
            if let Some((_, _, close_end)) = find_code_span_close(bytes, pos, run) {
                pos = close_end;
            } else {
                pos += run;
            }
            continue;
        }
        if bytes[pos..].starts_with(delim) {
            return Some(pos);
        }
        pos += 1;
    }
    None
}

fn is_word_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn find_italic_close(bytes: &[u8], start: usize, ch: u8) -> Option<usize> {
    let mut pos = start;
    while pos < bytes.len() {
        if bytes[pos] == b'`' {
            let run = count_backtick_run(bytes, pos);
            if let Some((_, _, close_end)) = find_code_span_close(bytes, pos, run) {
                pos = close_end;
            } else {
                pos += run;
            }
            continue;
        }
        if bytes[pos] == ch {
            if (ch == b'*' && pos + 1 < bytes.len() && bytes[pos + 1] == b'*')
                || (pos > 0 && bytes[pos - 1] == ch)
            {
                pos += 1;
                continue;
            }
            if pos > start && !bytes[pos - 1].is_ascii_whitespace() {
                if ch == b'_' && pos + 1 < bytes.len() && is_word_char(bytes[pos + 1]) {
                    pos += 1;
                    continue;
                }
                return Some(pos);
            }
        }
        pos += 1;
    }
    None
}

fn is_valid_italic_open(bytes: &[u8], pos: usize) -> bool {
    if pos + 1 >= bytes.len() || bytes[pos + 1].is_ascii_whitespace() {
        return false;
    }
    let ch = bytes[pos];
    if ch == b'*' {
        if bytes[pos + 1] == b'*' {
            return false;
        }
        if pos > 0 && bytes[pos - 1] == b'*' {
            return false;
        }
        if pos > 0 && is_word_char(bytes[pos - 1]) {
            return false;
        }
    }
    !(ch == b'_' && pos > 0 && is_word_char(bytes[pos - 1]))
}

fn is_valid_strike_open(bytes: &[u8], pos: usize) -> bool {
    if pos + 2 >= bytes.len() {
        return false;
    }
    if bytes[pos + 2] == b'~' {
        return false;
    }
    if pos > 0 && bytes[pos - 1] == b'~' {
        return false;
    }
    !bytes[pos + 2].is_ascii_whitespace()
}

fn find_strike_close(bytes: &[u8], start: usize) -> Option<usize> {
    let mut pos = start;
    while pos + 1 < bytes.len() {
        if bytes[pos] == b'`' {
            let run = count_backtick_run(bytes, pos);
            if let Some((_, _, close_end)) = find_code_span_close(bytes, pos, run) {
                pos = close_end;
            } else {
                pos += run;
            }
            continue;
        }
        if bytes[pos] == b'~' && bytes[pos + 1] == b'~' {
            if pos + 2 < bytes.len() && bytes[pos + 2] == b'~' {
                pos += 1;
                continue;
            }
            if pos > start && bytes[pos - 1] == b'~' {
                pos += 1;
                continue;
            }
            if pos > start && !bytes[pos - 1].is_ascii_whitespace() {
                return Some(pos);
            }
        }
        pos += 1;
    }
    None
}

fn try_star_emphasis(bytes: &[u8], pos: usize) -> InlineMatch {
    let run = count_run(bytes, pos, b'*');
    if run >= 3
        && let Some(close) = find_emphasis_close(bytes, pos + 3, b"***")
        && close > pos + 3
    {
        return InlineMatch::Found {
            emphasis: Emphasis::BOLD_ITALIC,
            content_start: pos + 3,
            close,
            delim_len: 3,
        };
    }
    if run >= 2 {
        if let Some(close) = find_emphasis_close(bytes, pos + 2, b"**")
            && close > pos + 2
        {
            return InlineMatch::Found {
                emphasis: Emphasis::BOLD,
                content_start: pos + 2,
                close,
                delim_len: 2,
            };
        }
        return InlineMatch::Skip(2);
    }
    if is_valid_italic_open(bytes, pos)
        && let Some(close) = find_italic_close(bytes, pos + 1, b'*')
        && close > pos + 1
    {
        return InlineMatch::Found {
            emphasis: Emphasis::ITALIC,
            content_start: pos + 1,
            close,
            delim_len: 1,
        };
    }
    InlineMatch::Skip(1)
}

fn try_strike_emphasis(bytes: &[u8], pos: usize) -> InlineMatch {
    if pos + 1 >= bytes.len() || bytes[pos + 1] != b'~' {
        return InlineMatch::None;
    }
    if is_valid_strike_open(bytes, pos)
        && let Some(close) = find_strike_close(bytes, pos + 2)
        && close > pos + 2
    {
        return InlineMatch::Found {
            emphasis: Emphasis::STRIKE,
            content_start: pos + 2,
            close,
            delim_len: 2,
        };
    }
    InlineMatch::Skip(2)
}

fn try_underscore_emphasis(bytes: &[u8], pos: usize) -> InlineMatch {
    if !is_valid_italic_open(bytes, pos) {
        return InlineMatch::None;
    }
    if let Some(close) = find_italic_close(bytes, pos + 1, b'_')
        && close > pos + 1
    {
        return InlineMatch::Found {
            emphasis: Emphasis::ITALIC,
            content_start: pos + 1,
            close,
            delim_len: 1,
        };
    }
    InlineMatch::Skip(1)
}
