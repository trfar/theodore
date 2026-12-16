//! How the input's lines break into rows on screen. Drawing, the caret, clicks
//! and copying a selection all ask here, so they never disagree on where a row
//! starts.
//!
//! The row count of every line is kept for one width and caught up from the
//! buffer's change log, so a keystroke only recounts the line it touched.
//! Running totals over those counts find the line under any row without
//! walking the lines above it, so a frame only wraps the rows it draws.
//!
//! Inline virtual text from the marks takes columns too, so it is wrapped
//! along with the text. It never breaks across rows: it sticks to the
//! character after it, and a piece wider than the box is cut at the edge.
//!
//! A concealed range is one piece as wide as the text drawn over it. One
//! that hides a line break joins the lines on both sides into one display
//! line. Its rows are counted on its first line, and the lines it swallowed
//! count zero rows, which the running totals step over.

use std::iter::{self, repeat_n};
use std::mem;
use std::ops::Range;
use std::rc::Rc;

use agent::SnapshotSpan;
use unicode_width::UnicodeWidthChar;

use crate::text_buffer::TextBuffer;

/// A drawn row: bytes {bytes} of the display line at {text}, the {index}th
/// row that line wraps into. {line} is the line it starts on. {shape} is the
/// one the line was wrapped with, so drawing and clicks walk the row with
/// the same pieces.
pub(super) struct Row {
    pub line: usize,
    pub index: usize,
    pub bytes: Range<usize>,
    pub last: bool,
    pub text: Range<usize>,
    pub shape: Rc<Shape>,
}

#[derive(Default)]
pub(super) struct Layout {
    /// Never 0 once built, so a default layout always rebuilds on its first sync.
    width: usize,
    version: u64,
    decor_epoch: u64,
    /// Rows each line takes as drawn, the cursor's extra row included. A line
    /// a conceal joined to the one above takes none.
    counts: Vec<u32>,
    sums: RowSums,
    cursor: usize,
    /// The conceals the cursor revealed, where they were at the last sync.
    revealed: Vec<Range<usize>>,
    /// The first line of the display line the caret is drawn on.
    cursor_line: usize,
    /// A caret past a completely full last row gets a row of its own, so the
    /// count of {cursor_line} carries one more row than its text wraps into.
    cursor_extra_row: bool,
}

impl Layout {
    /// Brings the counts up to date with {buffer} at {width} text columns.
    /// Cheap when nothing moved, so every reader calls it first.
    pub fn sync(&mut self, buffer: &TextBuffer, width: usize) {
        let width = width.max(1);
        let same_decor = buffer.decor_epoch() == self.decor_epoch;
        let cursor = buffer.cursor_byte();
        if width == self.width
            && buffer.version() == self.version
            && cursor == self.cursor
            && same_decor
        {
            return;
        }
        // Taken off while the counts still match the old text, because the
        // splice below can move or drop the line it sits on.
        self.set_cursor_extra_row(false);
        let revealed = buffer.revealed();
        if width != self.width || !same_decor || self.apply_changes(buffer, &revealed).is_none() {
            self.rebuild(buffer, width);
        }
        self.revealed = revealed;
        self.cursor = cursor;
        self.place_caret(buffer);
        debug_assert_eq!(
            self.counts.len(),
            buffer.line_count(),
            "a count for every line"
        );
    }

    /// Recounts the lines of bytes {at}, after marks changed how they are
    /// drawn while the text stayed the same. The cursor stayed too, so a
    /// conceal it reveals now or no longer is one of the marks in {at}.
    pub fn relayout(&mut self, buffer: &TextBuffer, at: &[Range<usize>]) {
        if self.width == 0 || at.is_empty() {
            return;
        }
        self.sync(buffer, self.width);
        self.set_cursor_extra_row(false);
        for bytes in at {
            self.recount(buffer, lines_of(buffer, bytes), true);
        }
        self.revealed = buffer.revealed();
        self.place_caret(buffer);
    }

    pub fn total_rows(&self) -> u32 {
        self.sums.before(self.counts.len())
    }

    /// The row the caret is drawn on, counted from the top of the buffer.
    pub fn cursor_row(&self, buffer: &TextBuffer) -> u32 {
        let caret = buffer.cursor_byte();
        let lines = buffer.display_lines(buffer.line_of(caret));
        let text = buffer.lines_bytes(lines.clone());
        let in_line = self
            .line_rows(buffer, lines.start, &text, &shape_of(buffer, &text))
            .iter()
            .rposition(|row| row.start <= caret - text.start)
            .unwrap_or(0);
        self.sums.before(lines.start) + in_line as u32
    }

    /// The {count} drawn rows from row {first} down. Only the lines they
    /// fall in are wrapped, and their marks are looked up in one go.
    pub fn rows<'a>(
        &'a self,
        buffer: &'a TextBuffer,
        first: u32,
        count: u32,
    ) -> impl Iterator<Item = Row> + 'a {
        let lines = self.counts.len();
        let (start, skip) = self.sums.locate(first).unwrap_or((lines, 0));
        let end = self
            .sums
            .locate(first + count.max(1) - 1)
            .map_or(lines, |(y, _)| buffer.display_lines(y).end);
        let shapes = Shape::new(buffer, start..end);
        let mut next = start;
        iter::from_fn(move || {
            (next < end).then(|| {
                let lines = buffer.display_lines(next);
                next = lines.end;
                lines
            })
        })
        .flat_map(move |lines| {
            let text = buffer.lines_bytes(lines.clone());
            let shape = Rc::new(shapes.cut(&text));
            let rows = self.line_rows(buffer, lines.start, &text, &shape);
            let count = rows.len();
            rows.into_iter().enumerate().map(move |(index, bytes)| Row {
                line: lines.start,
                index,
                bytes,
                last: index + 1 == count,
                text: text.clone(),
                shape: Rc::clone(&shape),
            })
        })
        .skip(skip as usize)
        .take(count as usize)
    }

    fn line_rows(
        &self,
        buffer: &TextBuffer,
        y: usize,
        text: &Range<usize>,
        shape: &Shape,
    ) -> Vec<Range<usize>> {
        debug_assert!(
            self.version == buffer.version() && self.cursor == buffer.cursor_byte(),
            "layout read before sync"
        );
        let line = &buffer.value()[text.clone()];
        let mut rows = Vec::new();
        wrap(line, shape, self.width, |row| rows.push(row));
        if self.cursor_extra_row && y == self.cursor_line {
            rows.push(line.len()..line.len());
        }
        rows
    }

    /// Walks the changes since the last sync in order. Each one swaps the
    /// counts of the lines it replaced for placeholders, one per line it left,
    /// and marks them dirty. Dirty lines below it shift with it, and the ones
    /// it overlaps join it. Then only the dirty lines are recounted, on the
    /// final text, so the untouched text between two edits keeps its counts.
    /// The lines of a conceal the cursor came into or left are recounted too.
    /// `None` when the log does not reach back far enough.
    ///
    /// When no line came or went, each recount is one Fenwick update.
    /// Otherwise the counts shift and the sums are built again, one pass over
    /// plain integers, like the buffer does for its own line starts.
    fn apply_changes(&mut self, buffer: &TextBuffer, revealed: &[Range<usize>]) -> Option<()> {
        // Sorted and disjoint, in the numbering of the text seen so far.
        let mut dirty: Vec<Range<usize>> = Vec::new();
        let mut shifted = false;
        let mut was_revealed = mem::take(&mut self.revealed);
        for change in buffer.changes_since(self.version)? {
            let old = change.start_line..change.old_end_line + 1;
            let new = change.start_line..change.new_end_line + 1;
            if old.end > self.counts.len() {
                return None;
            }
            if old.len() != new.len() {
                self.counts.splice(old.clone(), repeat_n(0, new.len()));
                shifted = true;
            }
            let mut joined = new.clone();
            dirty.retain_mut(|lines| {
                if lines.end <= old.start {
                    return true;
                }
                let end = lines.end.max(old.end) - old.end + new.end;
                if lines.start >= old.end {
                    *lines = lines.start - old.end + new.end..end;
                    return true;
                }
                joined = joined.start.min(lines.start)..joined.end.max(end);
                false
            });
            let at = dirty.partition_point(|lines| lines.end <= joined.start);
            dirty.insert(at, joined);
            for bytes in &mut was_revealed {
                *bytes = change.map_range(bytes.clone());
            }
        }
        if was_revealed != revealed {
            let flipped = was_revealed.iter().chain(revealed);
            dirty.extend(flipped.map(|bytes| lines_of(buffer, bytes)));
        }
        for lines in dirty {
            self.recount(buffer, lines, !shifted);
        }
        if shifted {
            self.sums = RowSums::new(&self.counts);
        }
        self.version = buffer.version();
        Some(())
    }

    fn rebuild(&mut self, buffer: &TextBuffer, width: usize) {
        self.width = width;
        self.version = buffer.version();
        self.decor_epoch = buffer.decor_epoch();
        let lines = buffer.line_count();
        self.counts = vec![0; lines];
        self.recount(buffer, 0..lines, false);
        self.sums = RowSums::new(&self.counts);
    }

    /// Counts the display lines {lines} fall in again, updating the running
    /// totals when {update_sums}.
    ///
    /// A conceal that came or went changes which lines join, so the recount
    /// spreads to whole display lines both as they were and as they are now.
    /// The old ones are read off the counts, where a joined line has zero
    /// rows, and the new ones off the buffer.
    fn recount(&mut self, buffer: &TextBuffer, lines: Range<usize>, update_sums: bool) {
        let total = self.counts.len();
        let mut start = lines.start;
        while start > 0 && self.counts[start] == 0 {
            start -= 1;
        }
        let start = buffer.display_lines(start).start;
        let mut end = lines.end;
        loop {
            end = buffer.display_lines(end - 1).end;
            if end == total || self.counts[end] != 0 {
                break;
            }
            end += 1;
        }
        let shapes = Shape::new(buffer, start..end);
        let mut y = start;
        while y < end {
            let joined = buffer.display_lines(y);
            let text = buffer.lines_bytes(joined.clone());
            let rows = count_rows(
                &buffer.value()[text.clone()],
                &shapes.cut(&text),
                self.width,
            );
            self.set_count(y, rows, update_sums);
            for hidden in joined.start + 1..joined.end {
                self.set_count(hidden, 0, update_sums);
            }
            y = joined.end;
        }
    }

    fn set_count(&mut self, y: usize, rows: u32, update_sums: bool) {
        if update_sums {
            self.sums.add(y, rows as i32 - self.counts[y] as i32);
        }
        self.counts[y] = rows;
    }

    fn place_caret(&mut self, buffer: &TextBuffer) {
        let lines = buffer.display_lines(buffer.line_of(buffer.cursor_byte()));
        let text = buffer.lines_bytes(lines.clone());
        self.cursor_line = lines.start;
        let line = &buffer.value()[text.clone()];
        let full = wrap(line, &shape_of(buffer, &text), self.width, |_| {});
        self.set_cursor_extra_row(full);
    }

    fn set_cursor_extra_row(&mut self, on: bool) {
        if on == self.cursor_extra_row {
            return;
        }
        self.cursor_extra_row = on;
        let delta = if on { 1 } else { -1 };
        self.counts[self.cursor_line] = self.counts[self.cursor_line].wrapping_add_signed(delta);
        self.sums.add(self.cursor_line, delta);
    }
}

fn lines_of(buffer: &TextBuffer, bytes: &Range<usize>) -> Range<usize> {
    buffer.line_of(bytes.start)..buffer.line_of(bytes.end) + 1
}

fn char_width(c: char) -> usize {
    c.width().unwrap_or(1)
}

fn text_width(text: &str) -> usize {
    text.chars().map(char_width).sum()
}

fn virt_width(spans: &[SnapshotSpan]) -> usize {
    spans.iter().map(|span| text_width(&span.text)).sum()
}

/// What sits on display lines besides their own text.
#[derive(Default)]
pub(super) struct Shape {
    /// Concealed ranges and the columns of the text drawn over each, sorted
    /// and disjoint.
    conceals: Vec<(Range<usize>, usize)>,
    /// The columns of inline virtual text before a byte, sorted and one
    /// entry per byte.
    virts: Vec<(usize, usize)>,
}

/// What the wrapping never breaks: one char or one concealed range, and the
/// inline virtual text stuck before it.
pub(super) struct Piece {
    pub bytes: Range<usize>,
    pub virt: usize,
    pub width: usize,
    pub concealed: bool,
}

impl Shape {
    /// The shape of {lines}, which start and end on whole display lines, with
    /// offsets into the value. Looked up in one go and cut line by line with
    /// [`Self::cut`], since every lookup walks the marks.
    fn new(buffer: &TextBuffer, lines: Range<usize>) -> Self {
        if lines.is_empty() {
            return Self::default();
        }
        let bytes = buffer.lines_bytes(lines);
        let window = bytes.start..=bytes.end;
        let conceals = buffer
            .concealed(window.clone())
            .into_iter()
            .filter(|concealed| concealed.bytes.start >= bytes.start)
            .map(|concealed| (concealed.bytes, text_width(concealed.text)))
            .collect();
        let mut virts: Vec<(usize, usize)> = buffer
            .inline_virts(window)
            .filter(|mark| mark.bytes.start >= bytes.start)
            .map(|mark| (mark.bytes.start, virt_width(&mark.decoration.virt_text)))
            .collect();
        virts.sort_by_key(|&(at, _)| at);
        virts.dedup_by(|next, kept| {
            let same = next.0 == kept.0;
            if same {
                kept.1 += next.1;
            }
            same
        });
        Self { conceals, virts }
    }

    /// The part on the display line at bytes {text}, with offsets into it.
    fn cut(&self, text: &Range<usize>) -> Self {
        let first = self.conceals.partition_point(|(r, _)| r.start < text.start);
        let end = self.conceals.partition_point(|(r, _)| r.start < text.end);
        let conceals = self.conceals[first..end]
            .iter()
            .map(|(r, width)| (r.start - text.start..r.end - text.start, *width))
            .collect();
        let first = self.virts.partition_point(|&(at, _)| at < text.start);
        let end = self.virts.partition_point(|&(at, _)| at <= text.end);
        let virts = self.virts[first..end]
            .iter()
            .map(|&(at, width)| (at - text.start, width))
            .collect();
        Self { conceals, virts }
    }

    fn virt_before(&self, at: usize) -> usize {
        self.virts
            .binary_search_by_key(&at, |&(v, _)| v)
            .map_or(0, |i| self.virts[i].1)
    }

    /// The pieces of {line} in {bytes}, which starts where a piece does.
    /// Virtual text inside a concealed range is hidden with it. Wrapping,
    /// drawing and clicks all walk a row with this, so they never disagree
    /// on which row a piece is on.
    pub fn pieces<'a>(
        &'a self,
        line: &'a str,
        bytes: Range<usize>,
    ) -> impl Iterator<Item = Piece> + 'a {
        let mut at = bytes.start;
        iter::from_fn(move || {
            if at >= bytes.end {
                return None;
            }
            let start = at;
            let (width, concealed) = match self.conceals.binary_search_by_key(&at, |(r, _)| r.start)
            {
                Ok(i) => {
                    let (hidden, width) = &self.conceals[i];
                    at = hidden.end;
                    (*width, true)
                }
                Err(_) => {
                    let c = line[at..].chars().next()?;
                    at += c.len_utf8();
                    (char_width(c), false)
                }
            };
            Some(Piece {
                bytes: start..at,
                virt: self.virt_before(start),
                width,
                concealed,
            })
        })
    }
}

fn shape_of(buffer: &TextBuffer, text: &Range<usize>) -> Shape {
    Shape::new(buffer, lines_of(buffer, text)).cut(text)
}

/// The one place that knows how a line breaks into rows: greedy wrapping,
/// where a piece that no longer fits moves to the next row and leaves the gap
/// behind. A word that no longer fits moves whole instead, the row breaking
/// at the run of spaces before it, as long as the row holds a word of its
/// own; a word wider than the row still breaks through, piece by piece. The
/// spaces a word moves over leave no trace, and neither does a space that no
/// longer fits on its own. Dividing the columns by the width looks close
/// enough for plain text, but it cannot see those gaps, so with wide chars it
/// lands on the wrong row. See [`Shape::pieces`] for what never breaks.
///
/// Calls {emit} with the byte range of every row, and returns whether the last
/// row is full, where a caret after it needs a row of its own. The caret sits
/// before virtual text at the end of the line, so then it never does.
fn wrap(line: &str, shape: &Shape, width: usize, mut emit: impl FnMut(Range<usize>)) -> bool {
    let mut row_start = 0;
    let mut row_col = 0;
    // The last run of spaces in the line: its first byte, the byte after its
    // last one, and whether any of them carried virtual text. A word that
    // moves whole opens right after the run.
    let mut run: Option<(usize, usize, bool)> = None;
    for piece in shape.pieces(line, 0..line.len()) {
        let w = piece.virt + piece.width;
        let space = !piece.concealed && line.as_bytes()[piece.bytes.start] == b' ';
        if space {
            run = Some(match run {
                Some((start, end, virt)) if piece.bytes.start == end => {
                    (start, piece.bytes.end, virt || piece.virt > 0)
                }
                _ => (piece.bytes.start, piece.bytes.end, piece.virt > 0),
            });
        }
        if row_col + w > width && row_col > 0 {
            if space && piece.virt == 0 {
                // A space that no longer fits leaves no trace, unless it
                // carries virtual text, which only a row can draw.
                emit(row_start..piece.bytes.start);
                row_start = piece.bytes.end;
                row_col = 0;
                continue;
            }
            if let Some((start, end, _)) =
                run.filter(|&(start, _, virt)| !virt && start > row_start)
            {
                // The word no longer fits as a whole: the row breaks at the
                // run before it and the word moves down, the pieces of it
                // already placed on the new row counted from the word's
                // start.
                emit(row_start..start);
                row_col = shape
                    .pieces(line, end..piece.bytes.start)
                    .map(|piece| piece.virt + piece.width)
                    .sum();
                row_start = end;
            } else {
                // Nothing to move back to: the piece breaks through.
                emit(row_start..piece.bytes.start);
                row_start = piece.bytes.start;
                row_col = 0;
            }
        }
        row_col += w;
    }
    let tail = shape.virt_before(line.len());
    if tail > 0 && row_col + tail > width && row_col > 0 {
        emit(row_start..line.len());
        row_start = line.len();
        row_col = 0;
    }
    emit(row_start..line.len());
    tail == 0 && row_col >= width
}

fn count_rows(line: &str, shape: &Shape, width: usize) -> u32 {
    let mut rows = 0;
    wrap(line, shape, width, |_| rows += 1);
    rows
}

/// Running row totals as a Fenwick tree, so both the row a line starts on and
/// the line a row falls in cost `O(log lines)` and a recounted line is one
/// `O(log lines)` update. Slot `i` holds the sum of the `i & -i` counts that end
/// at line `i - 1`, and slot 0 stays empty so that math works out.
struct RowSums(Vec<u32>);

impl Default for RowSums {
    fn default() -> Self {
        Self(vec![0])
    }
}

impl RowSums {
    fn new(counts: &[u32]) -> Self {
        let mut tree = Vec::with_capacity(counts.len() + 1);
        tree.push(0);
        tree.extend_from_slice(counts);
        for i in 1..tree.len() {
            let parent = i + i.isolate_lowest_one();
            if parent < tree.len() {
                tree[parent] += tree[i];
            }
        }
        Self(tree)
    }

    fn add(&mut self, line: usize, delta: i32) {
        let mut i = line + 1;
        while i < self.0.len() {
            self.0[i] = self.0[i].wrapping_add_signed(delta);
            i += i.isolate_lowest_one();
        }
    }

    /// Rows above {line}.
    fn before(&self, line: usize) -> u32 {
        let mut sum = 0;
        let mut i = line;
        while i > 0 {
            sum += self.0[i];
            i -= i.isolate_lowest_one();
        }
        sum
    }

    /// The line {row} falls in and how many of that line's rows come before
    /// it. A line with no rows is never the answer, and nothing is past the
    /// last row.
    fn locate(&self, row: u32) -> Option<(usize, u32)> {
        let len = self.0.len() - 1;
        let mut line = 0;
        let mut rest = row;
        let mut step = (len + 1).next_power_of_two() / 2;
        while step > 0 {
            let next = line + step;
            if next <= len && self.0[next] <= rest {
                line = next;
                rest -= self.0[next];
            }
            step /= 2;
        }
        (line < len).then_some((line, rest))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(line: &str, width: usize) -> Vec<Range<usize>> {
        let shape = Shape::default();
        let mut rows = Vec::new();
        wrap(line, &shape, width, |row| rows.push(row));
        rows
    }

    #[test]
    fn a_word_that_no_longer_fits_moves_whole() {
        // The space before a moved word leaves no trace.
        assert_eq!(rows("aa bb cc", 5), [0..5, 6..8]);
        assert_eq!(rows("word word", 5), [0..4, 5..9]);
        // A word breaking with its first piece over the edge moves whole.
        assert_eq!(rows("abcd efgh", 5), [0..4, 5..9]);
    }

    #[test]
    fn a_word_wider_than_the_row_breaks_through() {
        // A piece that fits is carried to the next row with the word, and
        // the rest breaks through one piece at a time.
        assert_eq!(rows("ab cdefghij", 4), [0..2, 3..7, 7..11]);
        assert_eq!(rows("aaaaaaaaaa b", 4), [0..4, 4..8, 8..12]);
    }

    #[test]
    fn a_row_of_only_spaces_has_no_word_to_move_back_to() {
        assert_eq!(rows("  bb", 3), [0..3, 3..4]);
    }
}
