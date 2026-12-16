use crate::render_worker::RenderWorker;
use crate::repaint::Dirty;
use crate::terminal_image::InlineImage;
use crate::theme;
use crate::wrap;
use providers::ImageSource;
use std::sync::Arc;

use super::super::code_view::SectionFlags;
use super::super::tool_display::{ElapsedSpan, HighlightRequest, ToolLines};
use ratatui::text::{Line, Span};
use std::cell::Cell;
use std::mem;
use std::ops::Range;
use std::time::Duration;

pub(crate) const GUTTER_COLS: u16 = 2;
const INST_SUFFIX: &str = "__inst";
const ELAPSED_STEP: Duration = Duration::from_secs(1);

/// On a pane no wider than the gutter the body would get no room, so there
/// the gutter steps aside. Everything that wraps, draws, copies or clicks asks
/// here, so they always agree on where the body starts.
fn gutter_cols(width: u16) -> u16 {
    if width > GUTTER_COLS { GUTTER_COLS } else { 0 }
}

pub(crate) fn body_width(width: u16) -> u16 {
    width - gutter_cols(width)
}

pub fn is_instruction_segment(id: &str) -> bool {
    id.ends_with(INST_SUFFIX)
}

pub fn instruction_id(parent_id: &str) -> String {
    format!("{parent_id}{INST_SUFFIX}")
}

pub fn instruction_parent(id: &str) -> Option<&str> {
    id.strip_suffix(INST_SUFFIX)
}

#[derive(Clone, Copy, Default)]
struct CachedHeight {
    at_width: u16,
    height: u16,
}

#[derive(Default, PartialEq, Eq)]
struct HighlightKey {
    has_output: bool,
    theme_gen: u64,
}

impl HighlightKey {
    /// The generation is read here rather than passed in: a theme only swaps
    /// from `update`, never mid-`view`, and a missed call site would silently
    /// splice old-palette lines back in.
    fn from_request(hl: Option<&HighlightRequest>) -> Self {
        Self {
            has_output: hl.is_some_and(|h| h.output.is_some()),
            theme_gen: theme::generation(),
        }
    }
}

#[derive(Default)]
pub(super) struct Segment {
    lines: Vec<Line<'static>>,
    pub images: Vec<InlineImage>,
    pub tool_id: Option<String>,
    /// Drawn on the first row only, left of the body. The height cache does
    /// not see it, so set it before `set_lines`.
    pub gutter: Option<Span<'static>>,
    gutter_spins: bool,
    /// Backlink to `self.messages`, set only by `with_lines`. A click on a
    /// collapsed thinking view has no tool_id to route by, so this is how
    /// the click finds its message. Rendering also reads it to give user
    /// messages the `user_bg` base style.
    pub msg_index: Option<usize>,
    /// What a click can expand. On thinking, `output` means it is drawn
    /// collapsed: the click answers what the reader sees, not the config.
    pub truncation: SectionFlags,
    cached_height: Cell<Option<CachedHeight>>,
    pending_highlight: Option<u64>,
    highlight_range: Option<(usize, usize)>,
    highlight_key: HighlightKey,
    pub spinner_lines: Vec<(usize, usize)>,
    elapsed: Option<ElapsedSpan>,
    snapshot_base: Option<usize>,
    /// The lines were built for another width or theme, so code blocks and
    /// tables are still wrapped to the old width and spans carry the old
    /// palette. Only the content ages, never the height, so a segment the
    /// reflow window never reaches merely looks dated; it cannot desync the
    /// layout from what is painted.
    ///
    /// Cleared by `set_lines` (whole vector replaced) and up front by
    /// `reflow_segment`; partial splices (`apply_highlight_result`) leave it
    /// set so the segment still reflows later.
    pub(super) stale: bool,
}

impl Segment {
    pub fn with_tool(tool_id: String) -> Self {
        Self {
            tool_id: Some(tool_id),
            ..Self::default()
        }
    }

    pub fn spacer() -> Self {
        Self {
            lines: vec![Line::default()],
            ..Self::default()
        }
    }

    pub fn with_lines(lines: Vec<Line<'static>>, msg_index: Option<usize>) -> Self {
        Self {
            lines,
            msg_index,
            ..Self::default()
        }
    }

    pub fn lines(&self) -> &[Line<'static>] {
        &self.lines
    }

    pub fn set_lines(&mut self, lines: Vec<Line<'static>>) {
        self.lines = lines;
        self.stale = false;
        self.invalidate_height();
    }

    /// Rows the lines take at `width`, measured at that width whatever
    /// [`Self::stale`] says. Render, [`super::scroll::Layout`], the scrollbar
    /// and the copy path all read this one number, so none of them can
    /// disagree on how tall a segment is.
    pub fn height(&self, width: u16) -> u16 {
        self.images
            .iter()
            .fold(self.text_height(width), |height, image| {
                height.saturating_add(image.height())
            })
    }

    pub fn set_images(
        &mut self,
        sources: impl Iterator<Item = (ImageSource, Option<&'static str>)>,
    ) {
        let mut previous = mem::take(&mut self.images).into_iter();
        self.images = sources
            .map(|(source, fallback)| {
                previous
                    .next()
                    .filter(|image| Arc::ptr_eq(&image.source().data, &source.data))
                    .unwrap_or_else(|| InlineImage::new(source, fallback))
            })
            .collect();
    }

    pub fn poll_images(&mut self) -> Dirty {
        Dirty::any(self.images.iter_mut().map(InlineImage::poll))
    }

    pub fn release_images(&mut self) {
        for image in &mut self.images {
            image.release();
        }
    }

    pub fn gutter_cols(&self, width: u16) -> u16 {
        self.gutter.as_ref().map_or(0, |_| gutter_cols(width))
    }

    pub fn body_width(&self, width: u16) -> u16 {
        width - self.gutter_cols(width)
    }

    pub fn text_height(&self, width: u16) -> u16 {
        if let Some(c) = self.cached_height.get()
            && c.at_width == width
        {
            return c.height;
        }
        let h = wrap::total_rows(&self.lines, self.body_width(width));
        self.cached_height.set(Some(CachedHeight {
            at_width: width,
            height: h,
        }));
        h
    }

    /// Maps a display row (after wrapping) back to the source line index.
    pub fn source_line_at(&self, rel_row: u16, width: u16) -> Option<usize> {
        self.rows_from(rel_row, width).line()
    }

    /// A cursor parked on the source line that covers display row `start_row`.
    pub fn rows_from(&self, start_row: u16, width: u16) -> RowWalk<'_> {
        let mut walk = RowWalk {
            lines: &self.lines,
            measure: wrap::Measure::new(self.body_width(width)),
            next_line: 0,
            row: 0,
        };
        walk.seek(start_row);
        walk
    }

    /// Maps a source line to a 1-based row in the tool's live buffer, or 0
    /// for lines outside it (header etc.). The Lua click-row contract is
    /// computed here and nowhere else, from the base recorded when the
    /// buffer snapshot was laid out.
    pub fn buf_row(&self, source_line: usize) -> usize {
        match self.snapshot_base {
            Some(base) if source_line >= base => source_line - base + 1,
            _ => 0,
        }
    }

    fn invalidate_height(&self) {
        self.cached_height.set(None);
    }

    pub fn update_spinners(&mut self, span: &Span<'static>) {
        if self.gutter_spins {
            self.gutter = Some(span.clone());
        }
        for &(line_idx, span_idx) in &self.spinner_lines {
            if let Some(line) = self.lines.get_mut(line_idx)
                && line.spans.len() > span_idx
            {
                line.spans[span_idx] = span.clone();
            }
        }
    }

    /// How long until the elapsed time shown here goes stale: zero once it
    /// has, else the rest of the current second.
    pub fn elapsed_due(&self) -> Option<Duration> {
        let elapsed = self.elapsed.as_ref()?;
        let since = elapsed.since.elapsed();
        if since.as_secs() != elapsed.shown_secs {
            return Some(Duration::ZERO);
        }
        Some(ELAPSED_STEP.saturating_sub(Duration::from_nanos(u64::from(since.subsec_nanos()))))
    }

    /// Rewrites the elapsed time once per second. The text can change width,
    /// so the cached height goes with it.
    pub fn update_elapsed(&mut self) {
        let Some(elapsed) = &mut self.elapsed else {
            return;
        };
        let secs = elapsed.since.elapsed().as_secs();
        if secs == elapsed.shown_secs {
            return;
        }
        elapsed.shown_secs = secs;
        if let Some(header) = self.lines.first_mut() {
            elapsed.refit(header, secs);
        }
        self.invalidate_height();
    }

    fn reuse_highlight(
        &self,
        key: &HighlightKey,
        new_range: (usize, usize),
    ) -> Option<Vec<Line<'static>>> {
        if self.pending_highlight.is_some() || self.highlight_key != *key {
            return None;
        }
        let (s, e) = self.highlight_range?;
        if s > e || e > self.lines.len() {
            return None;
        }
        if (e - s) != (new_range.1 - new_range.0) {
            return None;
        }
        Some(self.lines[s..e].to_vec())
    }

    pub fn apply_highlight(&mut self, tl: ToolLines, worker: &RenderWorker) {
        self.pending_highlight = tl.send_highlight(worker);
        self.highlight_range = tl.highlight.as_ref().map(|h| h.range);
        self.highlight_key = HighlightKey::from_request(tl.highlight.as_ref());
        self.spinner_lines = tl.spinner_lines;
        self.gutter = Some(tl.gutter);
        self.gutter_spins = tl.gutter_spins;
        self.elapsed = tl.elapsed;
        self.snapshot_base = tl.snapshot_base;
        self.truncation = tl.truncation;
        self.set_lines(tl.lines);
    }

    pub fn update_with_reuse(&mut self, mut tl: ToolLines, worker: &RenderWorker) {
        let key = HighlightKey::from_request(tl.highlight.as_ref());
        let reused = tl.highlight.as_ref().and_then(|req| {
            let hl_lines = self.reuse_highlight(&key, req.range)?;
            let (s, _) = req.range;
            let new_end = s + hl_lines.len();
            tl.lines.splice(s..req.range.1, hl_lines);
            Some((s, new_end))
        });
        self.truncation = tl.truncation;
        if let Some((s, e)) = reused {
            self.gutter = Some(tl.gutter);
            self.gutter_spins = tl.gutter_spins;
            self.set_lines(tl.lines);
            self.highlight_range = Some((s, e));
            self.pending_highlight = None;
            self.spinner_lines = tl.spinner_lines;
            self.elapsed = tl.elapsed;
            self.snapshot_base = tl.snapshot_base;
        } else {
            self.apply_highlight(tl, worker);
        }
    }

    pub fn matches_pending_highlight(&self, id: u64) -> bool {
        self.pending_highlight == Some(id)
    }

    pub fn apply_highlight_result(&mut self, lines: Vec<Line<'static>>) {
        if let Some((start, end)) = self.highlight_range {
            let new_end = start + lines.len();
            self.lines.splice(start..end, lines);
            self.highlight_range = Some((start, new_end));
            self.shift_after(end, new_end as isize - end as isize);
            self.invalidate_height();
        }
        self.pending_highlight = None;
    }

    /// Keeps recorded line positions (spinners, buffer base) in step when
    /// a splice changes the number of lines before them.
    fn shift_after(&mut self, from: usize, delta: isize) {
        if delta == 0 {
            return;
        }
        let shift = |v: &mut usize| {
            if *v >= from {
                *v = v.saturating_add_signed(delta);
            }
        };
        for (line, _) in &mut self.spinner_lines {
            shift(line);
        }
        if let Some(base) = &mut self.snapshot_base {
            shift(base);
        }
    }
}

/// Cursor over a segment's display rows. It only moves forward and measures
/// each source line once, so re-rendering a tall segment in pieces costs one
/// measure of it, not one per piece.
pub struct RowWalk<'a> {
    lines: &'a [Line<'static>],
    measure: wrap::Measure,
    next_line: usize,
    /// Display row the line at `next_line` starts on.
    row: u16,
}

impl<'a> RowWalk<'a> {
    /// The source line the cursor sits on, or `None` past the last row.
    pub fn line(&self) -> Option<usize> {
        (self.next_line < self.lines.len()).then_some(self.next_line)
    }

    /// The next source lines, covering `max_rows` display rows or the single
    /// line that overshoots them, and the rows they cover. Wrapping is per
    /// source line, so drawing this slice at `rows.start` draws exactly what
    /// the whole segment would draw there.
    ///
    /// While a line is left one is always taken, so a loop over this moves and
    /// ends even at `max_rows` of zero.
    pub fn next_chunk(&mut self, max_rows: u16) -> Option<(&'a [Line<'static>], Range<u16>)> {
        let (start, top) = (self.next_line, self.row);
        while let Some(line) = self.lines.get(self.next_line) {
            self.next_line += 1;
            self.row = self.row.saturating_add(self.measure.rows(line));
            // Rows are u16 everywhere above this, so nothing past the
            // saturation point can be addressed, selected or copied anyway.
            if self.row == u16::MAX || self.row - top >= max_rows {
                break;
            }
        }
        (self.next_line > start).then(|| (&self.lines[start..self.next_line], top..self.row))
    }

    /// Backs up to the start of the line covering `target`, or off the end.
    fn seek(&mut self, target: u16) {
        while let Some(line) = self.lines.get(self.next_line) {
            let end = self.row.saturating_add(self.measure.rows(line));
            if end > target {
                break;
            }
            self.next_line += 1;
            self.row = end;
        }
    }
}

pub(super) struct SegmentCache {
    segments: Vec<Segment>,
    msg_count: usize,
}

impl SegmentCache {
    pub fn new() -> Self {
        Self {
            segments: Vec::new(),
            msg_count: 0,
        }
    }

    pub fn clear(&mut self) {
        self.segments.clear();
        self.msg_count = 0;
    }

    pub fn push(&mut self, seg: Segment) {
        self.segments.push(seg);
    }

    pub fn truncate(&mut self, len: usize) {
        self.segments.truncate(len);
    }

    /// Books the spacer and instruction slots a tool fills in later, when its
    /// output finally arrives. Splicing them in at that point would shift
    /// every segment after them, and plenty of things hold a segment index by
    /// then: the scroll position, the search highlight, the scroll a search
    /// restores, the anchors of a live selection. Empty segments take no rows,
    /// so a pair nobody fills stays invisible.
    pub fn reserve_instructions(&mut self, tool_id: &str) {
        self.segments.push(Segment::default());
        self.segments
            .push(Segment::with_tool(instruction_id(tool_id)));
    }

    pub fn needs_rebuild(&self, msg_len: usize) -> bool {
        self.msg_count != msg_len
    }

    pub fn mark_built(&mut self, count: usize) {
        self.msg_count = count;
    }

    pub fn msg_count(&self) -> usize {
        self.msg_count
    }

    pub fn segments(&self) -> &[Segment] {
        &self.segments
    }

    pub fn segments_mut(&mut self) -> &mut [Segment] {
        &mut self.segments
    }

    pub fn get(&self, idx: usize) -> Option<&Segment> {
        self.segments.get(idx)
    }

    pub fn get_mut(&mut self, idx: usize) -> Option<&mut Segment> {
        self.segments.get_mut(idx)
    }

    pub fn find_by_tool_id(&self, id: &str) -> Option<usize> {
        self.segments
            .iter()
            .rposition(|s| s.tool_id.as_deref() == Some(id))
    }

    /// The segment a message drew, so a message that changes in place can
    /// be drawn again.
    pub fn find_by_msg_index(&self, index: usize) -> Option<usize> {
        self.segments
            .iter()
            .position(|s| s.msg_index == Some(index))
    }

    pub fn len(&self) -> usize {
        self.segments.len()
    }

    pub fn push_spacer_if_needed(&mut self) {
        if !self.segments.is_empty() {
            self.segments.push(Segment::spacer());
        }
    }

    pub fn mark_all_stale(&mut self) {
        for seg in &mut self.segments {
            seg.stale = true;
        }
    }
}
