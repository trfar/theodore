//! Mouse selection + clipboard copy.
//!
//! Enabling mouse capture (for scroll) kills the terminal's native text
//! selection, so we reimplement it here. A few things that are easy to get
//! wrong:
//!
//! Positions are stored in doc space (`DocPos`), not screen space, because
//! screen coords go stale the moment the user scrolls.
//!
//! Copy runs inside `view()`, not on mouse-up. The terminal buffer only
//! holds valid cell data during rendering, so that is the only moment we
//! can scrape the text. Code bar prefixes (`│ `) are stripped during
//! scraping so you get clean source.
//!
//! While a selection is active, `has_selection` freezes auto-scroll in the
//! messages panel so the viewport stays put while the user drags.
//!
//! The rightmost column of each area is reserved for the scrollbar, so
//! `highlight_area()` / `msg_area()` are 1 column narrower than the full
//! area and all column math uses `width - 1`.
//!
//! When text is word-wrapped, ratatui eats the space at the break point,
//! so the copied text would lose that space unless we put it back. But we
//! should only add a space for word-boundary wraps, not mid-word ones
//! (where a long token just overflows the column). `LineBreaks` tracks
//! both line starts and word wraps: `from_lines()` replays ratatui's wrap
//! machine through [`crate::wrap`] and marks the rows that start after a
//! swallowed space, then `append_rows` calls `needs_space()`.

use std::cmp::Ordering;
use std::ops::Range;
use std::time::Instant;

use ratatui::buffer::Buffer;
use ratatui::layout::{Position, Rect};
use ratatui::style::Modifier;
use ratatui::text::Line;

use unicode_width::UnicodeWidthStr;

use crate::components::scrollbar::Thumbs;
use crate::repaint::Cadence;
use crate::theme;
use crate::wrap::{self, Break};
use markdown::render::{CODE_BAR, CODE_BAR_WRAP};

/// Position in the full logical document, not just the visible window. For
/// the messages zone `seg` is the transcript segment and `row` counts inside
/// it, which is what survives a resize; flat zones leave `seg` at 0. `col` is
/// a screen x coordinate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DocPos {
    pub seg: usize,
    pub row: u16,
    pub col: u16,
}

impl DocPos {
    /// A position in a zone whose document is one flat list of rows.
    pub fn flat(row: u16, col: u16) -> Self {
        Self { seg: 0, row, col }
    }
}

impl PartialOrd for DocPos {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for DocPos {
    fn cmp(&self, other: &Self) -> Ordering {
        (self.seg, self.row, self.col).cmp(&(other.seg, other.row, other.col))
    }
}

/// Where a [`DocPos`] falls relative to the viewport. `At` counts rows down
/// from the top of the zone's area, so it is not a screen row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowPos {
    Above,
    At(u16),
    Below,
}

impl RowPos {
    /// Projection for a zone whose document is one flat list of rows.
    pub fn flat(pos: DocPos, area: Rect, scroll: u16) -> Self {
        if pos.row < scroll {
            Self::Above
        } else if pos.row - scroll >= area.height {
            Self::Below
        } else {
            Self::At(pos.row - scroll)
        }
    }
}

/// Selection is locked to one zone for its entire lifetime.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SelectionZone {
    Messages,
    Input,
    Overlay,
}

#[derive(Clone, Copy, Debug)]
pub struct SelectableZone {
    pub area: Rect,
    pub zone: SelectionZone,
}

const ZONE_CAP: usize = 12;

const EMPTY_ZONE: SelectableZone = SelectableZone {
    area: Rect::new(0, 0, 0, 0),
    zone: SelectionZone::Messages,
};

pub struct ZoneRegistry {
    entries: [SelectableZone; ZONE_CAP],
    len: u8,
}

impl ZoneRegistry {
    pub fn new() -> Self {
        Self {
            entries: [EMPTY_ZONE; ZONE_CAP],
            len: 0,
        }
    }

    pub fn push(&mut self, zone: SelectableZone) {
        let i = self.len as usize;
        if i >= ZONE_CAP {
            return;
        }
        self.entries[i] = zone;
        self.len += 1;
    }

    pub fn push_overlay(&mut self, area: Rect) {
        self.push(SelectableZone {
            area,
            zone: SelectionZone::Overlay,
        });
    }

    pub fn zone_at(&self, row: u16, col: u16) -> Option<SelectableZone> {
        let pos = ratatui::layout::Position::new(col, row);
        self.entries[..self.len as usize]
            .iter()
            .rev()
            .find(|z| z.area.contains(pos))
            .copied()
    }

    pub fn find(&self, zone: SelectionZone) -> Option<&SelectableZone> {
        self.entries[..self.len as usize]
            .iter()
            .find(|z| z.zone == zone)
    }

    pub fn find_area(&self, area: Rect) -> Option<&SelectableZone> {
        self.entries[..self.len as usize]
            .iter()
            .find(|z| z.area == area)
    }
}

/// Anchor + cursor in doc space. `area` and `zone` are captured at mouse-down
/// so layout changes mid-drag don't break the selection.
#[derive(Clone, Copy, Debug)]
pub struct Selection {
    anchor: DocPos,
    cursor: DocPos,
    pub area: Rect,
    pub zone: SelectionZone,
}

/// Clamps a screen row into `area` and returns how far down it sits.
pub fn row_in_area(screen_row: u16, area: Rect) -> u16 {
    screen_row.clamp(area.y, area.y + area.height.saturating_sub(1)) - area.y
}

pub fn clamp_col(col: u16, area: Rect) -> u16 {
    col.clamp(area.x, area.x + area.width.saturating_sub(1))
}

impl Selection {
    pub fn start(pos: DocPos, area: Rect, zone: SelectionZone) -> Self {
        Self {
            anchor: pos,
            cursor: pos,
            area,
            zone,
        }
    }

    pub fn update(&mut self, pos: DocPos) {
        self.cursor = pos;
    }

    pub fn is_empty(&self) -> bool {
        self.anchor == self.cursor
    }

    pub fn highlight_area(&self) -> Rect {
        match self.zone {
            SelectionZone::Messages => Rect::new(
                self.area.x,
                self.area.y,
                self.area.width.saturating_sub(1),
                self.area.height,
            ),
            _ => self.area,
        }
    }

    pub fn normalized(&self) -> (DocPos, DocPos) {
        if self.anchor <= self.cursor {
            (self.anchor, self.cursor)
        } else {
            (self.cursor, self.anchor)
        }
    }

    /// Clips the selection to the viewport `project` describes. There is
    /// nothing to draw when all of it sits past one of the edges.
    pub fn to_screen(self, project: impl Fn(DocPos) -> RowPos) -> Option<ScreenSelection> {
        let (start, end) = self.normalized();
        if start == end {
            return None;
        }

        let (start_row, start_col) = match project(start) {
            RowPos::Below => return None,
            RowPos::Above => (self.area.y, self.area.x),
            RowPos::At(row) => (self.area.y + row, start.col),
        };
        let (end_row, end_col) = match project(end) {
            RowPos::Above => return None,
            RowPos::Below => (
                self.area.y + self.area.height.saturating_sub(1),
                self.area.x + self.area.width.saturating_sub(1),
            ),
            RowPos::At(row) => (self.area.y + row, end.col),
        };

        Some(ScreenSelection {
            start_row,
            start_col,
            end_row,
            end_col,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScreenSelection {
    pub start_row: u16,
    pub start_col: u16,
    pub end_row: u16,
    pub end_col: u16,
}

pub struct EdgeScroll {
    pub dir: i32,
    pub last_tick: Instant,
}

/// Two-phase lifecycle: `Dragging` while the mouse is held, then
/// `PendingCopy` on release so the next `view()` can scrape the buffer.
pub enum SelectionState {
    Dragging {
        sel: Selection,
        edge_scroll: Option<EdgeScroll>,
        last_drag_col: u16,
    },
    PendingCopy {
        sel: Selection,
    },
}

impl SelectionState {
    pub fn sel(&self) -> &Selection {
        match self {
            Self::Dragging { sel, .. } | Self::PendingCopy { sel } => sel,
        }
    }

    pub fn is_pending_copy(&self) -> bool {
        matches!(self, Self::PendingCopy { .. })
    }

    /// Edge scroll advances on a timer while a drag rests against the edge of
    /// the viewport, with no further mouse events to wake the loop.
    pub fn cadence(&self) -> Cadence {
        Cadence::when(self.is_edge_scrolling(), Cadence::SMOOTH)
    }

    pub fn is_edge_scrolling(&self) -> bool {
        matches!(
            self,
            Self::Dragging {
                edge_scroll: Some(_),
                ..
            }
        )
    }
}

#[derive(Clone, Debug, Default)]
pub enum LineBreaks {
    #[default]
    EveryRow,
    Bitmap {
        line_starts: Vec<u64>,
        word_wraps: Vec<u64>,
    },
}

fn set_bit(bits: &mut Vec<u64>, row: u16) {
    let idx = (row / 64) as usize;
    if idx >= bits.len() {
        bits.resize(idx + 1, 0u64);
    }
    bits[idx] |= 1 << (row % 64);
}

fn get_bit(bits: &[u64], row: u16) -> bool {
    bits.get((row / 64) as usize)
        .is_some_and(|word| word & (1 << (row % 64)) != 0)
}

impl LineBreaks {
    pub fn from_lines(lines: &[Line<'_>], width: u16) -> Self {
        if width == 0 {
            return Self::EveryRow;
        }
        let mut line_starts = Vec::new();
        let mut word_wraps = Vec::new();
        let mut row: u16 = 0;
        for line in lines {
            // Continuation rows belong to the line above, so they set no bits
            // of their own. They are still walked at their real height: a stale
            // segment holds code wrapped for a wider terminal, and counting one
            // row each slides every later bit off its row.
            let starts_line = !is_code_wrap_continuation(line);
            if starts_line {
                set_bit(&mut line_starts, row);
            }
            wrap::breaks(line, width, |kind| {
                row = row.saturating_add(1);
                if starts_line && kind == Break::Word {
                    set_bit(&mut word_wraps, row);
                }
            });
            row = row.saturating_add(1);
        }
        Self::Bitmap {
            line_starts,
            word_wraps,
        }
    }

    pub fn is_line_start(&self, row: u16) -> bool {
        match self {
            Self::EveryRow => true,
            Self::Bitmap { line_starts, .. } => get_bit(line_starts, row),
        }
    }

    pub fn needs_space(&self, row: u16) -> bool {
        match self {
            Self::EveryRow => false,
            Self::Bitmap { word_wraps, .. } => get_bit(word_wraps, row),
        }
    }
}

fn is_code_wrap_continuation(line: &Line<'_>) -> bool {
    line.spans
        .first()
        .is_some_and(|s| s.content.as_ref() == CODE_BAR_WRAP)
}

/// When `raw_text` is set and the region is fully selected we use the
/// source text verbatim instead of scraping cells.
#[derive(Default)]
pub struct ContentRegion<'a> {
    pub area: Rect,
    pub raw_text: &'a str,
    pub line_breaks: LineBreaks,
}

pub fn inset_border(area: Rect) -> Rect {
    Rect::new(
        area.x + 1,
        area.y + 1,
        area.width.saturating_sub(2),
        area.height.saturating_sub(2),
    )
}

impl ScreenSelection {
    /// Whether every cell of `area` is selected, so the caller can take its
    /// text wholesale instead of walking rows.
    pub fn covers_rect(&self, area: Rect) -> bool {
        if area.width == 0 || area.height == 0 {
            return false;
        }
        let bottom = area.bottom() - 1;
        let right = area.right() - 1;
        area.y >= self.start_row
            && bottom <= self.end_row
            && (area.y != self.start_row || self.start_col <= area.x)
            && (bottom != self.end_row || self.end_col >= right)
    }
}

#[inline]
pub(crate) fn col_range(ss: &ScreenSelection, left: u16, right: u16, row: u16) -> (u16, u16) {
    let col_start = if row == ss.start_row {
        ss.start_col.max(left)
    } else {
        left
    };
    let col_end = if row == ss.end_row {
        ss.end_col.min(right)
    } else {
        right
    };
    (col_start, col_end)
}

/// A selection carries the geometry of the frame it was dragged in, and by the
/// time we read it back that frame can be smaller, after a resize or a split
/// opening. Clipping once here is what lets the loops below index cells
/// without testing every one.
#[inline]
fn clip(buf: &Buffer, area: Rect) -> Rect {
    area.intersection(*buf.area())
}

/// Thumbs are not highlighted, since the copy takes the text hidden under
/// them and not the thumb itself.
pub fn apply_highlight(buf: &mut Buffer, area: Rect, ss: &ScreenSelection, thumbs: &Thumbs) {
    let area = clip(buf, area);
    if area.is_empty() {
        return;
    }
    let row_start = ss.start_row.max(area.y);
    let row_end = ss.end_row.min(area.bottom().saturating_sub(1));
    let right = area.right().saturating_sub(1);
    for row in row_start..=row_end {
        let (col_start, col_end) = col_range(ss, area.x, right, row);
        for col in col_start..=col_end {
            let pos = Position::new(col, row);
            if thumbs.covers(buf, pos) {
                continue;
            }
            let cell = &mut buf[pos];
            cell.set_style(cell.style().add_modifier(Modifier::REVERSED));
        }
    }
}

pub(crate) fn strip_code_bar_prefix(
    cell: &ratatui::buffer::Cell,
    out: &mut String,
    line_start: usize,
) -> usize {
    if cell.style().fg != theme::current().code_gutter.fg || cell.symbol() != "│" {
        return 0;
    }
    let line = &out[line_start..];
    let prefix_len = if line.starts_with(CODE_BAR) {
        CODE_BAR.len()
    } else if line.starts_with(CODE_BAR_WRAP) {
        CODE_BAR_WRAP.len()
    } else {
        return 0;
    };
    out.drain(line_start..line_start + prefix_len);
    prefix_len
}

/// What [`append_rows`] hands to itself when one block of text is copied in
/// several passes: whether anything was emitted yet, so a later pass does not
/// mistake its first row for the start of the text, and the blank lines still
/// held back in case content follows.
#[derive(Default)]
pub(crate) struct RowCarry {
    started: bool,
    pending_newlines: u16,
}

/// Trailing whitespace is trimmed per line. Consecutive blank lines are
/// collapsed so we don't emit a wall of empty newlines.
pub(crate) fn append_rows(
    buf: &Buffer,
    area: Rect,
    ss: &ScreenSelection,
    rows: Range<u16>,
    out: &mut String,
    breaks: &LineBreaks,
    carry: &mut RowCarry,
) {
    let top = area.y;
    let area = clip(buf, area);
    if area.is_empty() {
        return;
    }
    let right = area.right().saturating_sub(1);
    let row_start = rows.start.max(area.y);
    let row_end = rows.end.min(area.bottom());
    for row in row_start..row_end {
        let rel_row = row - top;
        let is_new_line = breaks.is_line_start(rel_row);

        let (col_start, col_end) = col_range(ss, area.x, right, row);
        let line_start = out.len();
        // Wide chars (CJK, emoji) leave continuation cells with " "; skip them.
        // An empty column range copies nothing from this row, so there is no
        // cell to its left worth measuring.
        let mut skip_next: usize = if col_start > area.x && col_start <= col_end {
            UnicodeWidthStr::width(buf[(col_start - 1, row)].symbol()).saturating_sub(1)
        } else {
            0
        };
        for col in col_start..=col_end {
            if skip_next > 0 {
                skip_next -= 1;
                continue;
            }
            let sym = buf[(col, row)].symbol();
            let w = UnicodeWidthStr::width(sym);
            out.push_str(sym);
            skip_next = w.saturating_sub(1);
        }

        let stripped = if col_start == area.x {
            strip_code_bar_prefix(&buf[(col_start, row)], out, line_start)
        } else {
            0
        };

        let trimmed_len = out[line_start..].trim_end().len() + line_start;
        out.truncate(trimmed_len);
        let has_content = out.len() > line_start;
        let is_first_row = !carry.started;
        carry.started |= has_content;

        if is_new_line {
            if !has_content && !is_first_row {
                carry.pending_newlines += 1;
            } else if !is_first_row {
                for _ in 0..carry.pending_newlines {
                    out.insert(line_start, '\n');
                }
                carry.pending_newlines = 0;
                out.insert(line_start, '\n');
            }
        } else if has_content && !is_first_row && stripped == 0 && breaks.needs_space(rel_row) {
            out.insert(line_start, ' ');
        }
    }
}

/// Searched in reverse so overlays win over what is behind them.
pub fn extract_selected_text(
    buf: &Buffer,
    ss: &ScreenSelection,
    regions: &[ContentRegion<'_>],
) -> String {
    let mut out = String::new();
    let mut row = ss.start_row;

    while row <= ss.end_row {
        let region = regions
            .iter()
            .rev()
            .find(|r| r.area.y <= row && row < r.area.bottom());

        let Some(region) = region else {
            row += 1;
            continue;
        };

        let region_end = region.area.bottom();
        let fully_selected = ss.covers_rect(region.area);

        if !out.is_empty() {
            out.push('\n');
        }
        if fully_selected && !region.raw_text.is_empty() {
            out.push_str(region.raw_text);
        } else {
            let chunk_end = region_end.min(ss.end_row + 1);
            append_rows(
                buf,
                region.area,
                ss,
                row..chunk_end,
                &mut out,
                &region.line_breaks,
                &mut RowCarry::default(),
            );
        }
        row = region_end;
    }
    out
}
