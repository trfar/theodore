use super::segment::SegmentCache;
use crate::selection::{self, LineBreaks, ScreenSelection, Selection};

use ratatui::buffer::Buffer;
use ratatui::layout::Rect;
use ratatui::widgets::{Paragraph, Widget, Wrap};

/// Rows re-rendered per pass of the copy path. A `Cell` is 40 bytes, so at a
/// usual terminal width this holds the scratch buffer near a megabyte however
/// tall the selected segment is.
const COPY_CHUNK_ROWS: u16 = 256;

/// Copies the segments the selection spans.
pub(super) fn extract_selection_text(
    cache: &SegmentCache,
    width: u16,
    sel: &Selection,
    msg_area: Rect,
) -> String {
    let (start, end) = sel.normalized();

    let mut out = String::new();
    for i in start.seg..end.seg.saturating_add(1).min(cache.len()) {
        let Some(seg) = cache.get(i) else { continue };
        if seg.lines().is_empty() {
            continue;
        }
        // The rows we copy come from this wrap at the real width, so clamp
        // against it: a reflow can shrink a segment under a stored row.
        let seg_rows = seg.height(width);
        let cols = seg.gutter_cols(width);
        let body = width - cols;
        let body_origin = msg_area.x + cols;

        let (rel_start, start_col) = if i == start.seg {
            (
                start.row.min(seg_rows),
                start.col.saturating_sub(body_origin),
            )
        } else {
            (0, 0)
        };
        let last_col = body.saturating_sub(1);
        let (rel_end, end_col) = if i != end.seg {
            (seg_rows, last_col)
        } else if end.col < body_origin {
            (end.row.min(seg_rows), last_col)
        } else {
            (
                end.row.saturating_add(1).min(seg_rows),
                (end.col - body_origin).min(last_col),
            )
        };
        if rel_end <= rel_start {
            continue;
        }
        if !out.is_empty() {
            out.push('\n');
        }

        let ss = ScreenSelection {
            start_row: rel_start,
            start_col,
            end_row: rel_end.saturating_sub(1),
            end_col,
        };

        // Only the selected rows are re-rendered, a chunk at a time. The
        // cursor measures the segment once for all the chunks it hands out.
        let mut carry = selection::RowCarry::default();
        let mut walk = seg.rows_from(rel_start, width);
        while let Some((lines, chunk)) = walk.next_chunk(COPY_CHUNK_ROWS) {
            if chunk.start >= rel_end {
                break;
            }
            // The buffer sits at the rows it draws, so `ss` keeps talking in
            // segment rows across every chunk.
            let area = Rect::new(0, chunk.start, body, chunk.end - chunk.start);
            // A double width grapheme landing on the last column makes ratatui
            // write one past the area it wrapped to, so the scratch buffer
            // holds a spare column for that write. `area` keeps the real width,
            // which is what decides the wrap and the columns copied.
            let mut tmp = Buffer::empty(Rect {
                width: body.saturating_add(1),
                ..area
            });
            Paragraph::new(lines.to_vec())
                .wrap(Wrap { trim: false })
                .render(area, &mut tmp);

            // The chunk runs to a line boundary, so it can reach past the
            // selection on either side. `append_rows` clips to the rows this
            // buffer actually holds.
            selection::append_rows(
                &tmp,
                area,
                &ss,
                rel_start..rel_end,
                &mut out,
                &LineBreaks::from_lines(lines, body),
                &mut carry,
            );
        }
    }
    out
}
