use std::collections::HashMap;
use std::fmt::Write;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, OnceLock, RwLock};

use arc_swap::ArcSwap;

use syntect::highlighting::{
    FontStyle, HighlightIterator, HighlightState, Highlighter as SynHighlighter, Style as SynStyle,
    Theme,
};
use syntect::parsing::{ParseState, ScopeStack, SyntaxReference, SyntaxSet};
use syntect::util::LinesWithEndings;

pub mod pool;

const TOKEN_ALIASES: &[(&str, &str)] = &[("jsx", "js")];
pub const TAB_SPACES: &str = "  ";
const BLOCK_CACHE_MAX_BYTES: usize = 16 * 1024 * 1024;
const MAX_HIGHLIGHT_PREFIX_BYTES: usize = 16 * 1024;

/// Bat encodes ANSI palette semantics in the syntect alpha channel, and
/// syntect passes the bytes through untouched. `a = 0` means `r` holds a
/// palette index, `a = 1` means the terminal default.
const ANSI_ALPHA_INDEX: u8 = 0x00;
const ANSI_ALPHA_DEFAULT: u8 = 0x01;
pub const DEFAULT_COLOR_NAME: &str = "default";
const HEX_RGB_LEN: usize = 6;

type Rgb = (u8, u8, u8);
pub type BlockSegments = Arc<Vec<Vec<StyledSegment>>>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SegmentColor {
    Rgb(Rgb),
    Ansi(u8),
    Default,
}

/// Shaped like a plugin span style, so a lookup goes straight back to Lua.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct UiStyle {
    pub fg: Option<SegmentColor>,
    pub bg: Option<SegmentColor>,
    pub bold: bool,
    pub italic: bool,
    pub underline: bool,
    pub dim: bool,
    pub strikethrough: bool,
    pub reversed: bool,
}

impl SegmentColor {
    pub fn from_syntect(c: syntect::highlighting::Color) -> Self {
        match c.a {
            ANSI_ALPHA_INDEX => Self::Ansi(c.r),
            ANSI_ALPHA_DEFAULT => Self::Default,
            _ => Self::Rgb((c.r, c.g, c.b)),
        }
    }

    pub fn to_syntect(self) -> syntect::highlighting::Color {
        let (r, g, b, a) = match self {
            Self::Rgb((r, g, b)) => (r, g, b, 0xFF),
            Self::Ansi(i) => (i, 0, 0, ANSI_ALPHA_INDEX),
            Self::Default => (0, 0, 0, ANSI_ALPHA_DEFAULT),
        };
        syntect::highlighting::Color { r, g, b, a }
    }

    /// The one reader of the `#rrggbb | index | name | default` grammar, so
    /// themes, syntax scopes and plugin spans cannot drift apart on what they
    /// accept.
    pub fn parse(s: &str) -> Option<Self> {
        if let Some(hex) = s.strip_prefix('#') {
            return parse_hex_rgb(hex).map(Self::Rgb);
        }
        if s == DEFAULT_COLOR_NAME {
            return Some(Self::Default);
        }
        if s.bytes().all(|b| b.is_ascii_digit()) {
            return s.parse().ok().map(Self::Ansi);
        }
        ansi_color_index(s).map(Self::Ansi)
    }
}

/// Rejects the `+4` and `-0` that `u8::from_str` would otherwise accept, and
/// any casing or separator sloppiness, so a spelling either resolves exactly
/// or not at all.
fn parse_hex_rgb(hex: &str) -> Option<Rgb> {
    if hex.len() != HEX_RGB_LEN || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let channel = |i: usize| u8::from_str_radix(&hex[i..i + 2], 16).ok();
    Some((channel(0)?, channel(2)?, channel(4)?))
}

/// Resolve a terminal color name to its palette index. These are Helix's
/// palette names, so its themes load unchanged. Spelling is exact:
/// `light-gray` resolves, `lightgray` and `LIGHT-GRAY` do not.
pub fn ansi_color_index(name: &str) -> Option<u8> {
    let index = match name {
        "black" => 0,
        "red" => 1,
        "green" => 2,
        "yellow" => 3,
        "blue" => 4,
        "magenta" => 5,
        "cyan" => 6,
        "gray" => 7,
        "light-gray" => 8,
        "light-red" => 9,
        "light-green" => 10,
        "light-yellow" => 11,
        "light-blue" => 12,
        "light-magenta" => 13,
        "light-cyan" => 14,
        "white" => 15,
        _ => return None,
    };
    Some(index)
}

static SYNTAX_SET: OnceLock<SyntaxSet> = OnceLock::new();
static THEME: LazyLock<ArcSwap<Theme>> = LazyLock::new(ArcSwap::default);
static UI_STYLES: LazyLock<ArcSwap<HashMap<String, UiStyle>>> = LazyLock::new(ArcSwap::default);
static BLOCK_CACHE: LazyLock<RwLock<BlockCache>> = LazyLock::new(RwLock::default);
static THEME_GEN: AtomicU64 = AtomicU64::new(0);

pub fn warmup() {
    syntax_set();
    LazyLock::force(&THEME);
    let mut hl = Highlighter::for_token("bash");
    hl.highlight_line("x");
}

pub fn is_ready() -> bool {
    SYNTAX_SET.get().is_some()
}

pub fn set_theme(theme: Theme) {
    THEME.store(Arc::new(theme));
    // Bump first: a highlight already in flight read the old generation, so its
    // insert lands under a key nobody will look up again.
    THEME_GEN.fetch_add(1, Ordering::Release);
    BLOCK_CACHE
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .clear();
}

/// Bumped by every [`set_theme`]. Anything derived from the theme, like an
/// incremental [`CodeHighlighter`] or a bag of painted lines, is stale once
/// this changes.
pub fn theme_generation() -> u64 {
    THEME_GEN.load(Ordering::Acquire)
}

/// The byte length rides along with the hash, so an accidental hit needs both
/// to collide. A miss only costs a re-highlight, a false hit costs wrong colors.
#[derive(Clone, Copy, Eq, Hash, PartialEq)]
struct BlockKey {
    hash: u64,
    code_bytes: usize,
    theme_gen: u64,
}

impl BlockKey {
    fn new(lang: &str, code: &str) -> Self {
        let mut hasher = DefaultHasher::new();
        lang.hash(&mut hasher);
        code.hash(&mut hasher);
        Self {
            hash: hasher.finish(),
            code_bytes: code.len(),
            theme_gen: theme_generation(),
        }
    }
}

fn segments_bytes(segments: &[Vec<StyledSegment>]) -> usize {
    segments
        .iter()
        .map(|line| {
            size_of::<Vec<StyledSegment>>()
                + line
                    .iter()
                    .map(|seg| size_of::<StyledSegment>() + seg.text.len())
                    .sum::<usize>()
        })
        .sum()
}

/// Budgeted in bytes, since entries range from a one-liner to a whole file.
///
/// Eviction picks an arbitrary entry on purpose. A resize walks the transcript
/// in order, so an LRU (or dropping a whole generation) always throws out
/// exactly what the walk asks for next and misses every time once the
/// transcript outgrows the budget. Arbitrary eviction keeps a stable subset
/// instead, and the hit rate settles near `budget / working set`.
#[derive(Default)]
struct BlockCache {
    entries: HashMap<BlockKey, (BlockSegments, usize)>,
    bytes: usize,
}

impl BlockCache {
    fn get(&self, key: BlockKey) -> Option<BlockSegments> {
        self.entries.get(&key).map(|(segs, _)| Arc::clone(segs))
    }

    /// Evicts before inserting, so the incoming entry is never its own victim.
    fn insert(&mut self, key: BlockKey, segments: BlockSegments, budget: usize) {
        let bytes = segments_bytes(&segments);
        if bytes > budget {
            return;
        }
        self.remove(key);
        while self.bytes + bytes > budget
            && let Some(&victim) = self.entries.keys().next()
        {
            self.remove(victim);
        }
        self.entries.insert(key, (segments, bytes));
        self.bytes += bytes;
    }

    fn remove(&mut self, key: BlockKey) {
        if let Some((_, bytes)) = self.entries.remove(&key) {
            self.bytes -= bytes;
        }
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.bytes = 0;
    }
}

pub fn theme() -> Arc<Theme> {
    THEME.load_full()
}

pub fn set_ui_styles(styles: HashMap<String, UiStyle>) {
    UI_STYLES.store(Arc::new(styles));
}

pub fn ui_style(name: &str) -> Option<UiStyle> {
    UI_STYLES.load().get(name).cloned()
}

/// Colors the syntax theme names itself. UI styles live in [`ui_style`].
pub fn theme_color(name: &str) -> Option<SegmentColor> {
    let settings = &theme().settings;
    let map = serde_json::to_value(settings).ok()?;
    let obj = map.as_object()?.get(name)?.as_object()?;
    let channel = |k: &str| obj.get(k)?.as_u64().map(|v| v as u8);
    Some(SegmentColor::from_syntect(syntect::highlighting::Color {
        r: channel("r")?,
        g: channel("g")?,
        b: channel("b")?,
        a: channel("a")?,
    }))
}

pub fn syntax_set() -> &'static SyntaxSet {
    SYNTAX_SET.get_or_init(two_face::syntax::extra_newlines)
}

pub fn normalize_text(text: &str) -> String {
    text.trim_end_matches('\n').replace('\t', TAB_SPACES)
}

pub fn syntax_for_path(path: &str) -> &'static SyntaxReference {
    syntax_set()
        .find_syntax_for_file(path)
        .ok()
        .flatten()
        .unwrap_or_else(|| {
            let ext = path.rsplit('.').next().unwrap_or(path);
            syntax_for_token(ext)
        })
}

pub fn syntax_for_token(lang: &str) -> &'static SyntaxReference {
    let ss = syntax_set();
    ss.find_syntax_by_token(lang)
        .or_else(|| {
            TOKEN_ALIASES
                .iter()
                .find(|(from, _)| *from == lang)
                .and_then(|(_, to)| ss.find_syntax_by_token(to))
        })
        .unwrap_or_else(|| ss.find_syntax_plain_text())
}

pub struct Highlighter {
    theme: Arc<Theme>,
    parse_state: ParseState,
    highlight_state: HighlightState,
}

impl Highlighter {
    fn new(syntax: &SyntaxReference, theme: Arc<Theme>) -> Self {
        let syn_hl = SynHighlighter::new(&theme);
        Self {
            highlight_state: HighlightState::new(&syn_hl, ScopeStack::new()),
            parse_state: ParseState::new(syntax),
            theme,
        }
    }

    fn from_state(
        theme: Arc<Theme>,
        highlight_state: HighlightState,
        parse_state: ParseState,
    ) -> Self {
        Self {
            theme,
            highlight_state,
            parse_state,
        }
    }

    pub fn for_path(path: &str) -> Self {
        Self::new(syntax_for_path(path), theme())
    }

    pub fn for_syntax(syntax: &'static SyntaxReference) -> Self {
        Self::new(syntax, theme())
    }

    pub fn for_token(lang: &str) -> Self {
        Self::new(syntax_for_token(lang), theme())
    }

    fn raw_highlight_line<'a>(
        &mut self,
        text: &'a str,
    ) -> Result<Vec<(SynStyle, &'a str)>, syntect::Error> {
        let ops = self.parse_state.parse_line(text, syntax_set())?;
        let syn_hl = SynHighlighter::new(&self.theme);
        let iter = HighlightIterator::new(&mut self.highlight_state, &ops, text, &syn_hl);
        Ok(iter.collect())
    }

    pub fn highlight_line(&mut self, text: &str) -> Vec<StyledSegment> {
        match self.raw_highlight_line(text) {
            Ok(ranges) => ranges
                .into_iter()
                .map(|(style, text)| StyledSegment::from_syntect(style, normalize_text(text)))
                .collect(),
            Err(_) => vec![StyledSegment::fallback(normalize_text(text))],
        }
    }

    pub fn advance(&mut self, text: &str) {
        let _ = self.raw_highlight_line(text);
    }

    pub fn state(self) -> (HighlightState, ParseState) {
        (self.highlight_state, self.parse_state)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct StyledSegment {
    pub text: String,
    pub fg: SegmentColor,
    pub bold: bool,
    pub italic: bool,
    pub underline: bool,
}

impl StyledSegment {
    fn from_syntect(style: SynStyle, text: String) -> Self {
        Self {
            text,
            fg: SegmentColor::from_syntect(style.foreground),
            bold: style.font_style.contains(FontStyle::BOLD),
            italic: style.font_style.contains(FontStyle::ITALIC),
            underline: style.font_style.contains(FontStyle::UNDERLINE),
        }
    }

    fn fallback(text: String) -> Self {
        Self {
            text,
            fg: SegmentColor::Default,
            bold: false,
            italic: false,
            underline: false,
        }
    }
}

fn bounded_prefix(prefix: &str) -> &str {
    let start = prefix.len().saturating_sub(MAX_HIGHLIGHT_PREFIX_BYTES);
    if start == 0 || prefix.as_bytes()[start - 1] == b'\n' {
        return &prefix[start..];
    }
    // The byte cutoff may split UTF-8. A newline gives us both a character
    // boundary and a line start without parsing the discarded context.
    prefix.as_bytes()[start..]
        .iter()
        .position(|&byte| byte == b'\n')
        .map_or("", |newline| &prefix[start + newline + 1..])
}

/// `prefix` is the lines before `code`, with or without a trailing newline.
/// Only the nearest lines that fit in 16 KiB are parsed, so a comment or
/// string opened before them is missed.
pub fn highlight_code(lang: &str, code: &str, prefix: &str) -> Vec<Vec<StyledSegment>> {
    let mut hl = Highlighter::for_token(lang);
    for line in LinesWithEndings::from(bounded_prefix(prefix)) {
        // Syntaxes close a line comment on its `\n`. Without one, a comment
        // just above `code` would swallow the first line of `code` too.
        if line.ends_with('\n') {
            hl.advance(line);
        } else {
            hl.advance(&format!("{line}\n"));
        }
    }
    LinesWithEndings::from(code)
        .map(|raw| hl.highlight_line(raw))
        .collect()
}

/// Highlights a whole block, memoized on its content.
///
/// Highlighting is by far the most expensive part of a markdown render (syntect
/// burns ~270us of regex per line) and the result does not depend on terminal
/// width, so laying the same text out again after a resize should never pay for
/// it twice. Callers streaming a growing block stay on [`CodeHighlighter`]:
/// it is incremental, and would miss this cache on every token.
pub fn highlight_block(lang: &str, code: &str) -> BlockSegments {
    let key = BlockKey::new(lang, code);
    if let Some(hit) = BLOCK_CACHE
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .get(key)
    {
        return hit;
    }
    let segments: BlockSegments = Arc::new(highlight_code(lang, code, ""));
    BLOCK_CACHE
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .insert(key, Arc::clone(&segments), BLOCK_CACHE_MAX_BYTES);
    segments
}

pub fn highlight_lines_independent(lang: &str, code: &str) -> Vec<Vec<StyledSegment>> {
    let syntax = syntax_for_token(lang);
    LinesWithEndings::from(code)
        .map(|raw| Highlighter::for_syntax(syntax).highlight_line(raw))
        .collect()
}

pub fn highlight_ansi(lang: &str, code: &str, bg: SegmentColor) -> String {
    let bg_code = match bg {
        SegmentColor::Rgb((r, g, b)) => format!("\x1b[48;2;{r};{g};{b}m"),
        SegmentColor::Ansi(i) => format!("\x1b[48;5;{i}m"),
        SegmentColor::Default => "\x1b[49m".to_owned(),
    };
    let mut hl = Highlighter::for_token(lang);
    let mut out = String::new();
    for line in LinesWithEndings::from(code) {
        out.push_str(&bg_code);
        for seg in hl.highlight_line(line) {
            let bold = if seg.bold { "1;" } else { "" };
            match seg.fg {
                SegmentColor::Ansi(i) => {
                    let _ = write!(out, "\x1b[{bold}38;5;{i}m{}", seg.text);
                }
                SegmentColor::Default => {
                    let _ = write!(out, "\x1b[{bold}39m{}", seg.text);
                }
                SegmentColor::Rgb((r, g, b)) => {
                    let _ = write!(out, "\x1b[{bold}38;2;{r};{g};{b}m{}", seg.text);
                }
            }
        }
        out.push_str("\x1b[K\x1b[0m\n");
    }
    out
}

pub struct CodeHighlighter {
    start_parse: ParseState,
    start_highlight: HighlightState,
    checkpoint_parse: ParseState,
    checkpoint_highlight: HighlightState,
    completed_lines: usize,
    cached_segments: Vec<Vec<StyledSegment>>,
}

impl CodeHighlighter {
    pub fn new(lang: &str) -> Self {
        let syntax = syntax_for_token(lang);
        let t = theme();
        let highlighter = SynHighlighter::new(&t);
        let parse = ParseState::new(syntax);
        let highlight = HighlightState::new(&highlighter, ScopeStack::new());
        Self {
            start_parse: parse.clone(),
            start_highlight: highlight.clone(),
            checkpoint_parse: parse,
            checkpoint_highlight: highlight,
            completed_lines: 0,
            cached_segments: Vec::new(),
        }
    }

    fn set_or_push(&mut self, index: usize, segments: Vec<StyledSegment>) {
        if index < self.cached_segments.len() {
            self.cached_segments[index] = segments;
        } else {
            self.cached_segments.push(segments);
        }
    }

    pub fn update(&mut self, code: &str) -> &[Vec<StyledSegment>] {
        let raw_lines: Vec<&str> = LinesWithEndings::from(code).collect();
        let total = raw_lines.len();
        if total == 0 {
            self.cached_segments.clear();
            self.completed_lines = 0;
            return &[];
        }

        let new_completed = if code.ends_with('\n') {
            total
        } else {
            total - 1
        };

        // The input can shrink. Closing a fence drops the newline before it,
        // so a line that was complete turns back into the partial tail, and the
        // checkpoint already stands past it with no way back to an earlier one.
        // Replaying from the block's start is the cheap way out, and it happens
        // once per block.
        if new_completed < self.completed_lines {
            self.checkpoint_parse = self.start_parse.clone();
            self.checkpoint_highlight = self.start_highlight.clone();
            self.completed_lines = 0;
        }

        if new_completed > self.completed_lines {
            let mut hl = Highlighter::from_state(
                theme(),
                self.checkpoint_highlight.clone(),
                self.checkpoint_parse.clone(),
            );

            for raw in &raw_lines[self.completed_lines..new_completed] {
                self.set_or_push(self.completed_lines, hl.highlight_line(raw));
                self.completed_lines += 1;
            }

            let (hs, ps) = hl.state();
            self.checkpoint_parse = ps;
            self.checkpoint_highlight = hs;
        }

        let line_count = new_completed + usize::from(new_completed < total);
        self.cached_segments.truncate(line_count);

        if new_completed < total {
            let mut hl = Highlighter::from_state(
                theme(),
                self.checkpoint_highlight.clone(),
                self.checkpoint_parse.clone(),
            );
            self.set_or_push(new_completed, hl.highlight_line(raw_lines[new_completed]));
        }

        &self.cached_segments
    }
}
