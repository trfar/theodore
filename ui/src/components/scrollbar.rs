use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};

use ratatui::Frame;
use ratatui::buffer::{Buffer, Cell};
use ratatui::layout::{Position, Rect};
use ratatui::style::Style;
use ratatui::widgets::{Scrollbar, ScrollbarOrientation, ScrollbarState, StatefulWidget};

use crate::theme;

pub const SCROLLBAR_THUMB: &str = "\u{2590}";
/// ListPicker paints highlighted rows across the scrollbar column, so the thumb
/// keeps its own bg instead of picking up the row background. The window's
/// colors keep the thumb on the theme bg; Reset showed the terminal's.
fn thumb_style() -> Style {
    theme::current().scrollbar_thumb
}

static ENABLED: AtomicBool = AtomicBool::new(true);

thread_local! {
    /// Scrollbars are drawn deep inside components that have no way to hand
    /// anything back, so they report here. Outside `Thumbs::record` it stays
    /// empty and nothing is kept.
    static RECORDING: RefCell<Option<Thumbs>> = const { RefCell::new(None) };
}

pub fn set_enabled(enabled: bool) {
    ENABLED.store(enabled, Ordering::Relaxed);
}

/// Lets a caller skip counting rows it would only hand to a scrollbar nobody
/// draws. Worth asking when the count is not already lying around.
pub fn is_enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

/// A thumb is painted on the last column of its content, often right on top
/// of text. Selection copies text straight off the frame, so it would grab the
/// thumb glyph and lose the letter under it. Each painted thumb keeps the cell
/// it hid, so the copy can get that letter back.
#[derive(Debug, Default)]
pub struct Thumbs(HashMap<Position, Cell>);

impl Thumbs {
    pub fn record<R>(draw: impl FnOnce() -> R) -> (R, Self) {
        RECORDING.set(Some(Self::default()));
        let drawn = draw();
        (drawn, RECORDING.take().unwrap_or_default())
    }

    pub fn covers(&self, buf: &Buffer, pos: Position) -> bool {
        buf.cell(pos).is_some_and(|cell| self.shows(cell, pos))
    }

    /// The frame as if no thumb was drawn, which is what a copy should read.
    pub fn uncovered(&self, buf: &Buffer) -> Buffer {
        let mut out = buf.clone();
        for (&pos, beneath) in &self.0 {
            if self.covers(buf, pos) {
                out[pos] = beneath.clone();
            }
        }
        out
    }

    /// Something drawn later, like a popup, can paint over a thumb. Then its
    /// text is what the user sees, and checking the glyph catches that.
    fn shows(&self, cell: &Cell, pos: Position) -> bool {
        cell.symbol() == SCROLLBAR_THUMB && self.0.contains_key(&pos)
    }

    /// Call before painting the thumb. When two scrollbars hit the same cell,
    /// the first one already saved the real content, so we keep that.
    fn cover(&mut self, cell: &Cell, pos: Position) {
        if !self.shows(cell, pos) {
            self.0.insert(pos, cell.clone());
        }
    }
}

pub fn render_vertical_scrollbar(frame: &mut Frame, area: Rect, content_len: u32, position: u32) {
    if !is_enabled() {
        return;
    }
    let Some(column) = area.columns().next_back() else {
        return;
    };
    let max_scroll = content_len.saturating_sub(u32::from(area.height));
    let mut state = ScrollbarState::default()
        .content_length(max_scroll as usize + 1)
        .position(position as usize);

    // ratatui works out where the thumb goes on a blank scratch column. Then
    // we paint it ourselves, so we can save each cell before it gets covered.
    let mut probe = Buffer::empty(column);
    Scrollbar::new(ScrollbarOrientation::VerticalRight)
        .thumb_symbol(SCROLLBAR_THUMB)
        .track_symbol(None)
        .begin_symbol(None)
        .end_symbol(None)
        .render(column, &mut probe, &mut state);

    let thumb = column
        .positions()
        .filter(|&pos| probe[pos].symbol() == SCROLLBAR_THUMB);
    let buf = frame.buffer_mut();
    RECORDING.with_borrow_mut(|recording| {
        for pos in thumb {
            let Some(cell) = buf.cell_mut(pos) else {
                continue;
            };
            if let Some(thumbs) = recording {
                thumbs.cover(cell, pos);
            }
            cell.set_symbol(SCROLLBAR_THUMB).set_style(thumb_style());
        }
    });
}
