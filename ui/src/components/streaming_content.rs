use crate::animation::Typewriter;
use crate::components::thinking::{self, LiveTail};
use crate::markdown::paint_semantic;
use crate::theme;

use markdown::render::Renderer;
use ratatui::style::Style;
use ratatui::text::Line;
use std::hash::{DefaultHasher, Hash, Hasher};

const STREAMING_MAX_LINE_BYTES: usize = 5_000;

/// Block-level streaming markdown cache.
///
/// Memoizes the rendered line tree under a content-addressed key so
/// repaints during streaming are free when nothing changed. The key
/// combines a 64-bit hash of the visible text, its byte length, the
/// render width, and the theme generation. Length is part of the key
/// alongside the hash because hashing alone could in principle collide;
/// requiring both makes accidental reuse on different buffers
/// astronomically unlikely.
#[derive(Default)]
struct StreamingCache {
    key: Option<CacheKey>,
    lines: Vec<Line<'static>>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct CacheKey {
    hash: u64,
    byte_len: usize,
    width: u16,
    theme_gen: u64,
}

impl CacheKey {
    fn for_text(text: &str, width: u16, theme_gen: u64) -> Self {
        let mut hasher = DefaultHasher::new();
        text.hash(&mut hasher);
        Self {
            hash: hasher.finish(),
            byte_len: text.len(),
            width,
            theme_gen,
        }
    }
}

impl StreamingCache {
    fn invalidate(&mut self) {
        self.key = None;
        self.lines.clear();
    }

    /// Returns `true` when the cache was repopulated. The caller passes a
    /// renderer so the highlighter/table-width state persists across calls
    /// for a stable streamed view.
    fn get_or_update(
        &mut self,
        renderer: &mut Renderer,
        visible: &str,
        prefix: &str,
        text_style: Style,
        prefix_style: Style,
        width: u16,
    ) -> bool {
        let key = CacheKey::for_text(visible, width, theme::generation());
        if self.key == Some(key) {
            return false;
        }
        let text = markdown::render::truncate_long_lines_at(visible, STREAMING_MAX_LINE_BYTES);
        let semantic = renderer.render(text.as_ref(), width);
        self.lines = paint_semantic(&semantic, prefix, text_style, prefix_style);
        self.key = Some(key);
        true
    }
}

/// Memoized [`thinking::render_tail`] keyed by its row count, `None` result
/// included, so a collapsed stream with nothing new to show repaints for free.
type TailCache = Option<((CacheKey, usize), Option<Vec<Line<'static>>>)>;

pub(crate) struct StreamingContent {
    typewriter: Typewriter,
    cache: StreamingCache,
    tail: TailCache,
    live_tail: LiveTail,
    renderer: Renderer,
    prefix: &'static str,
    text_style: Style,
    prefix_style: Style,
}

impl StreamingContent {
    pub fn new(
        prefix: &'static str,
        text_style: Style,
        prefix_style: Style,
        ms_per_char: u64,
    ) -> Self {
        Self {
            typewriter: Typewriter::with_speed(ms_per_char),
            cache: StreamingCache::default(),
            tail: None,
            live_tail: LiveTail::default(),
            renderer: Renderer::streaming(),
            prefix,
            text_style,
            prefix_style,
        }
    }

    pub fn push(&mut self, text: &str) {
        self.typewriter.push(text);
    }

    pub fn clear(&mut self) {
        self.typewriter.clear();
        self.cache.invalidate();
        self.tail = None;
        self.live_tail = LiveTail::default();
        self.renderer = Renderer::streaming();
    }

    pub fn take_all(&mut self) -> String {
        self.cache.invalidate();
        self.tail = None;
        self.live_tail = LiveTail::default();
        self.renderer = Renderer::streaming();
        self.typewriter.take_all()
    }

    pub fn is_empty(&self) -> bool {
        self.typewriter.is_empty()
    }

    /// Everything streamed so far, revealed or not.
    pub fn text(&self) -> &str {
        self.typewriter.buffer()
    }

    /// Counts everything streamed so far, revealed or not.
    pub fn line_count(&self) -> usize {
        thinking::line_count(self.typewriter.buffer())
    }

    pub fn is_animating(&self) -> bool {
        self.typewriter.is_animating()
    }

    pub fn set_style(&mut self, prefix: &'static str, text_style: Style, prefix_style: Style) {
        self.prefix = prefix;
        self.text_style = text_style;
        self.prefix_style = prefix_style;
        self.cache.invalidate();
        self.tail = None;
    }

    pub fn render_lines(&mut self, width: u16) -> &[Line<'static>] {
        self.typewriter.tick();
        self.cache.get_or_update(
            &mut self.renderer,
            self.typewriter.visible(),
            self.prefix,
            self.text_style,
            self.prefix_style,
            width,
        );
        &self.cache.lines
    }

    /// [`thinking::render_tail`] of what the typewriter has revealed.
    pub fn render_tail(&mut self, rows: usize, width: u16) -> Option<&[Line<'static>]> {
        self.typewriter.tick();
        let visible = self.typewriter.visible();
        let key = (
            CacheKey::for_text(visible, width, theme::generation()),
            rows,
        );
        if self.tail.as_ref().is_none_or(|(cached, _)| *cached != key) {
            let lines = thinking::render_tail(
                visible,
                rows,
                width,
                self.text_style,
                Some(&mut self.live_tail),
            );
            self.tail = Some((key, lines));
        }
        self.tail.as_ref().and_then(|(_, lines)| lines.as_deref())
    }
}

impl PartialEq<&str> for StreamingContent {
    fn eq(&self, other: &&str) -> bool {
        self.typewriter == *other
    }
}

impl std::fmt::Debug for StreamingContent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StreamingContent")
            .field("typewriter", &self.typewriter)
            .field("prefix", &self.prefix)
            .finish()
    }
}
