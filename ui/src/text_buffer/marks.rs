//! Marks decorate the input without being part of its text: a highlight, a
//! language to color a range in, virtual text that is drawn but never sent.
//! They move with the text on every change, so a plugin that placed them once
//! does not have to place them again after every keystroke.
//!
//! A namespace keeps its marks in [`Chunks`]: an edit remaps the marks of the
//! chunks it reaches and only shifts the chunks after it, so a keystroke never
//! costs one step per mark.
//!
//! Marks with inline virtual text and marks that conceal share chunks of their
//! own. They change how a line wraps, so the layout asks for them often, and
//! it should not have to step over every highlight to find the few chips.

use std::cmp::Reverse;
use std::ops::{Range, RangeInclusive};

use lua::chunks::{Chunks, PIECE_LEN, Spot, shifted};
pub use lua::{Decoration, Mark, Reveal, VirtTextPos};

use super::Change;

/// Tests cut tiny chunks, so the few marks the fuzzer places span several.
const CHUNK_LEN: usize = if cfg!(test) { 2 } else { PIECE_LEN };
/// A rule mark uses its rule's place in the list as its rank. Ranks of
/// placed marks start above every such place, so a mark a plugin placed by
/// hand draws over one a rule made.
const LAST_RULE_RANK: u64 = u32::MAX as u64;

/// A mark where it sits now. A point mark has an empty range.
pub struct Placed<'a> {
    pub bytes: Range<usize>,
    pub decoration: &'a Decoration,
    rank: u64,
}

/// Text drawn over a range instead of it. Conceals that overlap are merged
/// into one, drawn as the one that starts first.
pub struct Concealed<'a> {
    pub bytes: Range<usize>,
    pub text: &'a str,
}

/// Every namespace's marks over the text of one input. A namespace belongs to
/// one plugin. None of it is saved: marks are a cache, rebuilt from the text
/// or by the plugin that placed them.
pub struct Marks {
    namespaces: Vec<Namespace>,
    /// Given to every mark set, so a later mark ranks after an earlier one.
    next_rank: u64,
}

impl Default for Marks {
    fn default() -> Self {
        Self {
            namespaces: Vec::new(),
            next_rank: LAST_RULE_RANK,
        }
    }
}

impl Marks {
    /// Replaces what {plugin} has in namespace {name}. Returns where marks
    /// that change how rows wrap came or went.
    pub fn set(&mut self, plugin: &str, name: &str, marks: Vec<Mark>) -> Vec<Range<usize>> {
        let mut moved = Vec::new();
        if let Some(at) = self
            .namespaces
            .iter()
            .position(|ns| ns.plugin == plugin && ns.name == name)
        {
            moved.extend(self.namespaces.swap_remove(at).shaping_ranges());
        }
        let ns = Namespace::new(plugin, name, marks, &mut self.next_rank);
        if !ns.is_empty() {
            moved.extend(ns.shaping_ranges());
            self.namespaces.push(ns);
        }
        moved
    }

    /// Drops every namespace of {plugin}. Returns where marks that change
    /// how rows wrap went.
    pub fn clear_plugin(&mut self, plugin: &str) -> Vec<Range<usize>> {
        let mut moved = Vec::new();
        for ns in self.namespaces.extract_if(.., |ns| ns.plugin == plugin) {
            moved.extend(ns.shaping_ranges());
        }
        moved
    }

    /// Moves every mark through {change}. Returns where the dropped marks
    /// that change how rows wrap would have landed, since that can be lines
    /// away from where the text changed.
    pub(super) fn map(&mut self, change: &Change) -> Vec<Range<usize>> {
        let mut dropped = Vec::new();
        for ns in &mut self.namespaces {
            map_chunks(&mut ns.plain, change, &mut Vec::new());
            map_chunks(&mut ns.shaping, change, &mut dropped);
        }
        self.namespaces.retain(|ns| !ns.is_empty());
        dropped
    }

    /// The marks touching {bytes}, ends included, in no particular order.
    pub fn touching(&self, bytes: RangeInclusive<usize>) -> impl Iterator<Item = Placed<'_>> {
        self.namespaces.iter().flat_map(move |ns| {
            touching(&ns.plain, bytes.clone()).chain(touching(&ns.shaping, bytes.clone()))
        })
    }

    /// Like [`Self::touching`] for the marks that change how rows wrap only:
    /// conceals and inline virtual text. They sit apart from the highlights,
    /// so the layout, which asks for them line by line, never walks those.
    pub(super) fn shaping(&self, bytes: RangeInclusive<usize>) -> impl Iterator<Item = Placed<'_>> {
        self.namespaces
            .iter()
            .flat_map(move |ns| touching(&ns.shaping, bytes.clone()))
    }
}

/// {marks} in the order they compose: the mark set later on top.
pub(super) fn composed(mut marks: Vec<Placed<'_>>) -> Vec<Placed<'_>> {
    marks.sort_by_key(|mark| mark.rank);
    marks
}

/// The ranges {marks} hide with the cursor at {cursor}, sorted and disjoint.
/// At one start the mark that composes on top wins. {cursor} is only asked
/// for when a conceal is found, since finding the cursor's byte walks its
/// line.
///
/// Overlapping conceals merge, so whether a byte is hidden never depends on
/// which bytes were asked about. A lookup over whole lines therefore agrees
/// with one over a single byte of them, which is what lets the layout and
/// the cursor work on different lookups.
pub(super) fn concealed<'a>(
    marks: impl Iterator<Item = Placed<'a>>,
    cursor: impl FnOnce() -> usize,
) -> Vec<Concealed<'a>> {
    let mut found: Vec<Placed> = marks.filter(Placed::conceals).collect();
    if found.is_empty() {
        return Vec::new();
    }
    let cursor = cursor();
    found.retain(|mark| !mark.reveals_at(cursor));
    found.sort_by_key(|mark| (mark.bytes.start, Reverse(mark.rank)));
    let mut merged: Vec<Concealed> = Vec::new();
    for mark in found {
        match merged.last_mut() {
            Some(last) if mark.bytes.start < last.bytes.end => {
                last.bytes.end = last.bytes.end.max(mark.bytes.end);
            }
            _ => merged.push(Concealed {
                bytes: mark.bytes,
                text: mark.decoration.conceal.as_deref().unwrap_or_default(),
            }),
        }
    }
    merged
}

/// The conceals among {marks} the cursor at {cursor} shows the text of,
/// sorted.
pub(super) fn revealed<'a>(
    marks: impl Iterator<Item = Placed<'a>>,
    cursor: usize,
) -> Vec<Range<usize>> {
    let mut found: Vec<Range<usize>> = marks
        .filter(|mark| mark.conceals() && mark.reveals_at(cursor))
        .map(|mark| mark.bytes)
        .collect();
    found.sort_by_key(|bytes| (bytes.start, bytes.end));
    found
}

impl<'a> Placed<'a> {
    pub(super) fn derived(bytes: Range<usize>, decoration: &'a Decoration, rank: usize) -> Self {
        Self {
            bytes,
            decoration,
            rank: rank as u64,
        }
    }

    /// A point mark hides nothing.
    fn conceals(&self) -> bool {
        self.decoration.conceal.is_some() && !self.bytes.is_empty()
    }

    fn reveals_at(&self, cursor: usize) -> bool {
        self.decoration.reveal == Reveal::Cursor
            && (self.bytes.start..=self.bytes.end).contains(&cursor)
    }
}

struct Namespace {
    plugin: String,
    name: String,
    plain: MarkChunks,
    /// The marks that change how rows wrap: inline virtual text and conceals.
    shaping: MarkChunks,
}

impl Namespace {
    /// An empty range is dropped right away, like one an edit emptied.
    fn new(plugin: &str, name: &str, marks: Vec<Mark>, next_rank: &mut u64) -> Self {
        let (shaping, plain): (Vec<Entry>, Vec<Entry>) = marks
            .into_iter()
            .filter(|mark| mark.stop != Some(mark.start))
            .map(|mark| {
                *next_rank += 1;
                Entry {
                    mark,
                    rank: *next_rank,
                }
            })
            .partition(|entry| entry.mark.decoration.shapes_rows());
        Self {
            plugin: plugin.to_owned(),
            name: name.to_owned(),
            plain: chunked(plain),
            shaping: chunked(shaping),
        }
    }

    fn is_empty(&self) -> bool {
        self.plain.is_empty() && self.shaping.is_empty()
    }

    fn shaping_ranges(&self) -> impl Iterator<Item = Range<usize>> + '_ {
        touching(&self.shaping, 0..=usize::MAX).map(|mark| mark.bytes)
    }
}

type MarkChunks = Chunks<Entry, CHUNK_LEN>;

fn chunked(mut entries: Vec<Entry>) -> MarkChunks {
    entries.sort_by_key(|entry| entry.mark.start);
    Chunks::from_sorted(entries)
}

/// Adds where each mark it drops would have landed to {dropped}.
fn map_chunks(chunks: &mut MarkChunks, change: &Change, dropped: &mut Vec<Range<usize>>) {
    chunks.remap(change.start, change.old_end, change.new_end, |entry| {
        let bytes = entry.mark.start..entry.mark.end();
        let kept = remap_mark(&mut entry.mark, change);
        if !kept {
            dropped.push(change.map_range(bytes));
        }
        kept
    });
}

fn touching(chunks: &MarkChunks, bytes: RangeInclusive<usize>) -> impl Iterator<Item = Placed<'_>> {
    let (from, to) = bytes.into_inner();
    chunks.touching(from, to).map(|(shift, entry)| {
        let at = |pos: usize| shifted(pos, shift);
        Placed {
            bytes: at(entry.mark.start)..at(entry.mark.end()),
            decoration: &entry.mark.decoration,
            rank: entry.rank,
        }
    })
}

#[derive(Clone)]
struct Entry {
    mark: Mark,
    rank: u64,
}

impl Spot for Entry {
    fn start(&self) -> usize {
        self.mark.start
    }

    fn end(&self) -> usize {
        self.mark.end()
    }

    fn shift(&mut self, by: isize) {
        let mark = &mut self.mark;
        mark.start = shifted(mark.start, by);
        mark.stop = mark.stop.map(|stop| shifted(stop, by));
    }
}

/// Where a mark with {decoration} over {bytes} sits after {change}, `None`
/// when it has to go. Placed marks and the marks of a parse that has not
/// caught up both move this way. An empty range is a point mark, which stays
/// after text typed at it, so ghost text keeps following the caret. A range
/// never grows at an edge, and goes when it is emptied or when the change
/// lands inside it and it conceals or is atomic.
pub(super) fn remap(
    bytes: Range<usize>,
    decoration: &Decoration,
    change: &Change,
) -> Option<Range<usize>> {
    if bytes.is_empty() {
        let at = change.map_pos(bytes.start, true);
        return Some(at..at);
    }
    let edited_inside = change.start < bytes.end && change.old_end > bytes.start;
    if edited_inside && (decoration.conceal.is_some() || decoration.atomic) {
        return None;
    }
    let start = change.map_pos(bytes.start, true);
    let end = change.map_pos(bytes.end, false);
    (start < end).then_some(start..end)
}

/// [`remap`] for a placed mark, `false` when it has to go.
pub(super) fn remap_mark(mark: &mut Mark, change: &Change) -> bool {
    let Some(bytes) = remap(mark.start..mark.end(), &mark.decoration, change) else {
        return false;
    };
    mark.start = bytes.start;
    mark.stop = mark.stop.map(|_| bytes.end);
    true
}
