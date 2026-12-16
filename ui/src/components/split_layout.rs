use lua::{Axis, Split};
use ratatui::layout::Rect;

/// Minimum interior columns the chat keeps after every column split is carved.
const MIN_CHAT_COLS: u16 = 20;
/// The one floor that protects the chat from vanishing: `carve` clamps row
/// splits against it, and the app clamps the bottom panel against it too, so no
/// feature can shrink the chat below this no matter how it grows.
pub const MIN_CHAT_ROWS: u16 = 2;

/// A split that wants `extent` cells along its edge.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitReq {
    pub split: Split,
    pub extent: u16,
}

/// The inner rect left for the chat, plus the rect granted to each carved
/// split. A split that clamped out to nothing simply does not appear, so
/// callers never have to handle an invalid rect.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitLayout {
    pub inner: Rect,
    rects: [Option<Rect>; 4],
}

impl SplitLayout {
    pub fn rect(&self, split: Split) -> Option<Rect> {
        Split::ALL
            .iter()
            .position(|s| *s == split)
            .and_then(|i| self.rects[i])
    }
}

/// Carve every requested split off `area`, clamped so the interior keeps at
/// least [`MIN_CHAT_COLS`] x [`MIN_CHAT_ROWS`]. [`Split::ALL`] fixes the order
/// (columns before rows) so geometry stays the same no matter what opened first.
pub fn carve(area: Rect, reqs: &[SplitReq]) -> SplitLayout {
    let mut inner = area;
    let mut rects = [None; 4];

    for (i, dir) in Split::ALL.iter().enumerate() {
        let Some(req) = reqs.iter().find(|r| r.split == *dir) else {
            continue;
        };
        let Some(edge) = dir.edge() else {
            continue;
        };

        let (available, min) = match edge.axis {
            Axis::Vertical => (inner.height, MIN_CHAT_ROWS),
            Axis::Horizontal => (inner.width, MIN_CHAT_COLS),
        };
        let band = req.extent.min(available.saturating_sub(min));
        if band == 0 {
            continue;
        }

        let (granted, rest) = split_edge(inner, edge.axis, edge.at_start, band);
        rects[i] = Some(granted);
        inner = rest;
    }

    SplitLayout { inner, rects }
}

/// Split `area` into `(band, rest)`. The band takes `extent` cells from the
/// start (top/left) or end (bottom/right) edge along `axis`; `rest` keeps the
/// remainder.
fn split_edge(area: Rect, axis: Axis, at_start: bool, extent: u16) -> (Rect, Rect) {
    match axis {
        Axis::Vertical => {
            if at_start {
                let band = Rect::new(area.x, area.y, area.width, extent);
                let rest = Rect::new(area.x, area.y + extent, area.width, area.height - extent);
                (band, rest)
            } else {
                let rest = Rect::new(area.x, area.y, area.width, area.height - extent);
                let band = Rect::new(area.x, area.y + area.height - extent, area.width, extent);
                (band, rest)
            }
        }
        Axis::Horizontal => {
            if at_start {
                let band = Rect::new(area.x, area.y, extent, area.height);
                let rest = Rect::new(area.x + extent, area.y, area.width - extent, area.height);
                (band, rest)
            } else {
                let rest = Rect::new(area.x, area.y, area.width - extent, area.height);
                let band = Rect::new(area.x + area.width - extent, area.y, extent, area.height);
                (band, rest)
            }
        }
    }
}
