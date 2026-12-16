use agent::types::{InlineStyle, SpanColor};
use agent::{SnapshotLine, SnapshotSpan, SpanStyle};
use thiserror::Error;
use unicode_width::UnicodeWidthStr;

pub(crate) const DEFAULT_CELL: &str = "▀";

type Rgb = (u8, u8, u8);
type Run = (Rgb, Option<Rgb>, usize);

#[derive(Debug)]
pub(crate) struct FormatSpec {
    name: &'static str,
    bpp: usize,
    rgb_offsets: [usize; 3],
}

const FORMATS: &[FormatSpec] = &[
    FormatSpec {
        name: "rgb",
        bpp: 3,
        rgb_offsets: [0, 1, 2],
    },
    FormatSpec {
        name: "rgba",
        bpp: 4,
        rgb_offsets: [0, 1, 2],
    },
    FormatSpec {
        name: "bgra",
        bpp: 4,
        rgb_offsets: [2, 1, 0],
    },
];

pub(crate) const DEFAULT_FORMAT: &str = "rgb";

#[derive(Debug, PartialEq, Error)]
pub(crate) enum BlitError {
    #[error("blit: width and height must be > 0 (got {w}x{h})")]
    ZeroDimension { w: usize, h: usize },
    #[error("blit: buffer is {got} bytes but {w}x{h} {format} needs exactly {expected}")]
    SizeMismatch {
        got: usize,
        expected: usize,
        w: usize,
        h: usize,
        format: &'static str,
    },
    #[error("blit: unknown format {got:?}, valid formats: {valid}")]
    UnknownFormat { got: String, valid: String },
    #[error("blit: dimensions overflow ({w}x{h})")]
    Overflow { w: usize, h: usize },
    #[error("blit: char must be exactly one column wide, got {got:?}")]
    BadCell { got: String },
}

pub(crate) fn parse_format(name: &str) -> Result<&'static FormatSpec, BlitError> {
    FORMATS
        .iter()
        .find(|f| f.name == name)
        .ok_or_else(|| BlitError::UnknownFormat {
            got: name.to_owned(),
            valid: FORMATS
                .iter()
                .map(|f| f.name)
                .collect::<Vec<_>>()
                .join(", "),
        })
}

pub(crate) fn render(
    bytes: &[u8],
    w: usize,
    h: usize,
    fmt: &FormatSpec,
    cell: &str,
) -> Result<Vec<SnapshotLine>, BlitError> {
    if w == 0 || h == 0 {
        return Err(BlitError::ZeroDimension { w, h });
    }
    if cell.width() != 1 {
        return Err(BlitError::BadCell {
            got: cell.to_owned(),
        });
    }
    let expected = w
        .checked_mul(h)
        .and_then(|px| px.checked_mul(fmt.bpp))
        .ok_or(BlitError::Overflow { w, h })?;
    if bytes.len() != expected {
        return Err(BlitError::SizeMismatch {
            got: bytes.len(),
            expected,
            w,
            h,
            format: fmt.name,
        });
    }

    let pixel = |x: usize, y: usize| -> Rgb {
        let base = (y * w + x) * fmt.bpp;
        let [r, g, b] = fmt.rgb_offsets;
        (bytes[base + r], bytes[base + g], bytes[base + b])
    };

    let mut lines = Vec::with_capacity(h.div_ceil(2));
    for pair in 0..h.div_ceil(2) {
        let (top, bottom) = (pair * 2, pair * 2 + 1);
        let mut spans = Vec::new();
        let mut run: Option<Run> = None;
        for x in 0..w {
            let fg = pixel(x, top);
            let bg = (bottom < h).then(|| pixel(x, bottom));
            match &mut run {
                Some((rf, rb, count)) if (*rf, *rb) == (fg, bg) => *count += 1,
                _ => {
                    spans.extend(run.take().map(|r| run_span(r, cell)));
                    run = Some((fg, bg, 1));
                }
            }
        }
        spans.extend(run.map(|r| run_span(r, cell)));
        lines.push(SnapshotLine { spans });
    }
    Ok(lines)
}

fn run_span((fg, bg, count): Run, cell: &str) -> SnapshotSpan {
    SnapshotSpan {
        text: cell.repeat(count),
        style: SpanStyle::Inline(InlineStyle {
            fg: Some(SpanColor::Rgb(fg)),
            bg: bg.map(SpanColor::Rgb),
            ..InlineStyle::default()
        }),
    }
}
