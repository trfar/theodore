use super::segment::SegmentCache;

/// Top of the viewport as a place in the document. `seg` indexes the segment
/// cache, streaming segments included.
///
/// Nothing here depends on the width, so a resize is not a scroll.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct ScrollPos {
    pub seg: usize,
    pub row: u16,
}

/// One frame's document. Every row walk goes through here.
pub(super) struct Layout<'a> {
    cache: &'a SegmentCache,
    width: u16,
}

impl<'a> Layout<'a> {
    pub fn new(cache: &'a SegmentCache, width: u16) -> Self {
        Self { cache, width }
    }

    fn len(&self) -> usize {
        self.cache.len()
    }

    fn height(&self, i: usize) -> u16 {
        self.cache.get(i).map_or(0, |seg| seg.height(self.width))
    }

    /// One past the last addressable row, so `retreat` from here is "the last
    /// N rows of the document".
    fn end(&self) -> ScrollPos {
        ScrollPos {
            seg: self.len(),
            row: 0,
        }
    }

    /// Pulls `row` back inside its segment. A segment can shrink under a
    /// stored position, and the walkers here read a row past its end as
    /// "nothing left" while the renderer carries the excess into the segments
    /// below, so the two only agree while the row is in range.
    pub fn clamp(&self, pos: ScrollPos) -> ScrollPos {
        ScrollPos {
            seg: pos.seg,
            row: pos.row.min(self.height(pos.seg).saturating_sub(1)),
        }
    }

    /// Costs the number of segments crossed, not the number of rows, so a
    /// wheel tick stays cheap however tall the transcript is.
    pub fn advance(&self, mut pos: ScrollPos, mut rows: u32) -> ScrollPos {
        while pos.seg < self.len() {
            let left = u32::from(self.height(pos.seg).saturating_sub(pos.row));
            if rows < left {
                pos.row += rows as u16;
                return pos;
            }
            rows -= left;
            pos = ScrollPos {
                seg: pos.seg + 1,
                row: 0,
            };
        }
        self.end()
    }

    pub fn retreat(&self, mut pos: ScrollPos, mut rows: u32) -> ScrollPos {
        while rows > 0 {
            if u32::from(pos.row) >= rows {
                pos.row -= rows as u16;
                return pos;
            }
            rows -= u32::from(pos.row);
            if pos.seg == 0 {
                return ScrollPos::default();
            }
            pos.seg -= 1;
            pos.row = self.height(pos.seg);
        }
        pos
    }

    /// The lowest position that still fills the viewport.
    pub fn bottom(&self, viewport: u16) -> ScrollPos {
        self.retreat(self.end(), u32::from(viewport))
    }

    /// Rows between two positions, or 0 when `to` is not below `from`. Only
    /// the segments in between are walked, so projecting a position into the
    /// viewport costs what is on screen.
    pub fn rows_from(&self, from: ScrollPos, to: ScrollPos) -> u32 {
        if to <= from {
            return 0;
        }
        (from.seg..to.seg.min(self.len()))
            .map(|i| u32::from(self.height(i)))
            .fold(u32::from(to.row), u32::saturating_add)
            .saturating_sub(u32::from(from.row))
    }

    /// O(transcript): only the scrollbar and `winsaveview` need a document
    /// row, and both read cached heights rather than re-wrapping.
    pub fn doc_row(&self, pos: ScrollPos) -> u32 {
        self.rows_from(ScrollPos::default(), pos)
    }

    pub fn total_rows(&self) -> u32 {
        self.doc_row(self.end())
    }

    /// The inverse of [`Self::doc_row`], needed only by `winrestview`.
    pub fn at_row(&self, doc_row: u32) -> ScrollPos {
        self.advance(ScrollPos::default(), doc_row)
    }
}
