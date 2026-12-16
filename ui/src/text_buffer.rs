mod marks;
mod rules;
mod syntax;

use std::cell::Cell;
use std::collections::VecDeque;
use std::mem;
use std::ops::{Range, RangeInclusive};
use std::sync::Arc;

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use lua::{InputMarks, PluginReach, SyntaxInput, TextEdit};

use crate::components::input::sent_text;
use crate::highlight::TAB_SPACES;

pub use self::marks::{Concealed, Mark, Marks, Placed, VirtTextPos};
use self::rules::RuleMarks;
pub use self::rules::RuleSet;
use self::syntax::{SyntaxMarks, edit_since};

/// How many versions back a reader can fall and still catch up through the
/// log. A reader that catches up every frame never falls far behind, and one
/// that falls off the end only pays for a rebuild from the whole value. A
/// plugin plans its edit a few keystrokes back at most, and a whole paste is
/// one version, so this leaves it plenty of room too.
const CHANGE_LOG_LEN: u64 = 256;

/// A step keeps the text its edit removed, so a long session of big deletes
/// would pile up forever without a cap. Nobody presses undo 64 times in a row.
const MAX_UNDO: usize = 64;

const NOTHING_TO_APPLY_ERR: &str = "nothing to apply: no edits, cursor, anchor or marks";
const PAST_END_ERR: &str = "is past the end of the input";
const INSIDE_CHAR_ERR: &str = "is inside a character";
const OVERLAPPING_EDITS_ERR: &str = "edits overlap or start at the same offset";
const VERSION_TOO_OLD_ERR: &str = "the input changed too many times to map the offsets";
pub(crate) const EDIT_CONFLICT_ERR: &str =
    "the input changed at or next to an edited range since the edit was planned";
pub(crate) const INPUT_REPLACED_ERR: &str =
    "the input was replaced (history, draft, $EDITOR or submit) since the offsets were read";
pub(crate) const CURSOR_CONFLICT_ERR: &str =
    "the cursor or anchor lands inside text changed since the edit was planned";
const UNCLEAN_TEXT_ERR: &str = "edit text has tabs, carriage returns or control characters \
                                that would shift its offsets, so clean the text first";

pub fn is_newline_key(key: &KeyEvent) -> bool {
    (matches!(key.code, KeyCode::Enter)
        && key.modifiers.intersects(
            KeyModifiers::SHIFT
                .union(KeyModifiers::CONTROL)
                .union(KeyModifiers::ALT),
        ))
        || (key.code == KeyCode::Char('j') && key.modifiers == KeyModifiers::CONTROL)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EditResult {
    Ignored,
    Moved,
    Changed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChangeKind {
    /// Typing, pasting and plugin writes. The text around the change did not
    /// move, so an offset outside it can simply be shifted past it.
    Edit,
    /// A whole prompt swapped in: history recall, a restored draft, `$EDITOR`,
    /// submit. Even when the diff is small or empty, an offset from before it
    /// points into a different prompt.
    Replace,
}

/// `start..old_end` of the value before it became `start..new_end`, and lines
/// `start_line..=old_end_line` became `start_line..=new_end_line`. Only
/// offsets, so a big paste costs the log as much as one keystroke.
///
/// A version that edits several ranges logs one change per range, all with
/// that version, in the order they were applied. Each one counts in the value
/// the ones before it left, so a position is mapped by walking them in order,
/// and the text between the ranges is never mistaken for changed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Change {
    version: u64,
    pub start: usize,
    pub old_end: usize,
    pub new_end: usize,
    pub start_line: usize,
    pub old_end_line: usize,
    pub new_end_line: usize,
    pub kind: ChangeKind,
}

impl Change {
    /// Where {pos} lands after this change, read as a delete followed by an
    /// insert: a position inside the removed text falls to where it started,
    /// and a position where text is inserted ends up after that text when
    /// {after}.
    pub fn map_pos(&self, pos: usize, after: bool) -> usize {
        if pos < self.start {
            pos
        } else if pos > self.old_end {
            pos - self.old_end + self.new_end
        } else if after {
            self.new_end
        } else {
            self.start
        }
    }

    /// Where {bytes} lands after this change, grown over text inserted at
    /// either end.
    pub fn map_range(&self, bytes: Range<usize>) -> Range<usize> {
        self.map_pos(bytes.start, false)..self.map_pos(bytes.end, true)
    }

    /// This change as it reads once {shrunk} bytes before it became {grown}
    /// bytes. Only its offsets move, since nothing maps a line through it.
    fn past(&self, grown: usize, shrunk: usize) -> Self {
        let at = |pos: usize| pos + grown - shrunk;
        Self {
            start: at(self.start),
            old_end: at(self.old_end),
            new_end: at(self.new_end),
            ..self.clone()
        }
    }
}

/// Which way the cursor leaves a range it may not stop inside.
#[derive(Clone, Copy)]
enum Toward {
    Start,
    End,
    Nearest,
}

/// Plain typing and plain backspaces run together into one step per word. A
/// paste, a word kill or a plugin write never joins a run, because each one is
/// already a step the user meant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EditGroup {
    Typing,
    Deleting,
}

/// Puts {text} back over `start..end` to undo one splice. It keeps only what
/// the splice removed, so typing and pasting store no text at all and a step
/// never costs the whole prompt.
struct Inverse {
    start: usize,
    end: usize,
    text: String,
}

impl Inverse {
    /// Whether {text} already reads what this puts back, as after writing
    /// the same text over itself, which is no change at all.
    fn restores(&self, text: &str) -> bool {
        text[self.start..self.end] == self.text
    }
}

struct UndoStep {
    /// Oldest first. Undo walks them back to front, because each range points
    /// into the text the edits before it left behind.
    inverses: Vec<Inverse>,
    /// Undo puts the caret back here, or the user goes looking for the text
    /// that just changed.
    cursor: usize,
    /// And the selection, so undoing a wrap selects the text it wrapped.
    anchor: Option<usize>,
    /// And who had written the text, so undoing past a clear brings a
    /// plugin's line back as the plugin's.
    writers: Writers,
    group: Option<EditGroup>,
}

impl UndoStep {
    /// Folds {next} into this step when it continues the same run, a character
    /// typed where the last one ended or a backspace right before the last one.
    /// Only position counts, so moving the cursor away and back keeps the run.
    /// A run breaks after whitespace, which makes undo go a word at a time.
    fn absorb(&mut self, next: &UndoStep, text: &str) -> bool {
        let (Some(group), [last], [new]) = (self.group, &mut self.inverses[..], &next.inverses[..])
        else {
            return false;
        };
        if next.group != Some(group) {
            return false;
        }
        match group {
            // A key typed over a selection also removes the selected text,
            // and a run only grows at its end with no room to keep it. So
            // that key starts a new run, or undo would lose the text.
            EditGroup::Typing => {
                if new.start != last.end
                    || !new.text.is_empty()
                    || text[..new.start].ends_with(char::is_whitespace)
                {
                    return false;
                }
                last.end = new.end;
            }
            EditGroup::Deleting => {
                if new.start + new.text.len() != last.start
                    || new.text.starts_with(char::is_whitespace)
                {
                    return false;
                }
                last.start = new.start;
                last.end = new.end;
                last.text.insert_str(0, &new.text);
            }
        }
        true
    }
}

#[derive(Default)]
struct UndoHistory {
    steps: VecDeque<UndoStep>,
    /// What undo took back, newest last, for redo. Undo and redo only move
    /// steps between the two, so together they never pass [`MAX_UNDO`].
    undone: Vec<UndoStep>,
    /// The step the action in progress records into.
    open: Option<UndoStep>,
}

impl UndoHistory {
    /// An action that changed nothing leaves no step, so every undo rewinds
    /// something the user can see. One that did change something forgets
    /// what redo could bring back, whose ranges point into the text from
    /// before it.
    fn push(&mut self, step: UndoStep, text: &str) {
        // Only the newest inverse is sure to point into {text}. When it holds,
        // the text before it was {text} too, so the one before can be checked
        // next, and all of them holding means the step changed nothing.
        if step
            .inverses
            .iter()
            .rev()
            .all(|inverse| inverse.restores(text))
        {
            return;
        }
        self.undone.clear();
        if let Some(last) = self.steps.back_mut()
            && last.absorb(&step, text)
        {
            return;
        }
        self.keep(step);
    }

    fn keep(&mut self, step: UndoStep) {
        if self.steps.len() == MAX_UNDO {
            self.steps.pop_front();
        }
        self.steps.push_back(step);
    }
}

/// The plugins that changed a prompt's text, each held to the grants it had
/// in all of its changes. A user edit inside the text takes nobody out, so
/// retyping a character never makes a plugin's line the user's. Only a blank
/// text, a user edit over all of it or another prompt starts the set over.
#[derive(Clone, Default)]
pub struct Writers(Arc<[PluginReach]>);

impl Writers {
    /// One entry per plugin. A write with grants the entry lacks, as inside
    /// an action another plugin ran, keeps only what both hold.
    fn add(&mut self, writer: &PluginReach) {
        match self
            .0
            .iter()
            .position(|held| held.owner() == writer.owner())
        {
            Some(index) if writer.first_missing(&self.0[index]).is_none() => {}
            Some(index) => {
                let mut held = self.0.to_vec();
                held[index] = held[index].intersect(writer);
                self.0 = held.into();
            }
            None => self.0 = self.0.iter().cloned().chain([writer.clone()]).collect(),
        }
    }

    pub fn iter(&self) -> impl Iterator<Item = &PluginReach> {
        self.0.iter()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

/// One prompt the input can hold: its text, the marks plugins placed on it
/// and the plugins that wrote it. They only make sense on that text, so a
/// prompt put away keeps them and brings them back when it returns.
#[derive(Default)]
pub struct Prompt {
    pub text: String,
    pub marks: Marks,
    pub writers: Writers,
}

pub struct TextBuffer {
    text: String,
    /// Byte offset where each line starts. An empty value is still one empty
    /// line, so this always holds at least the first 0 and
    /// `line_count() - 1` never underflows.
    line_starts: Vec<usize>,
    raw_x: usize,
    cursor_y: usize,
    /// [`Self::cursor_byte`] at `(cursor_y, raw_x)`, which every tick and
    /// frame asks for and which costs a scan of the line. A splice clears it.
    cursor_cache: Cell<Option<((usize, usize), usize)>>,
    /// The end of the selection the cursor is not on. `None` when nothing is
    /// selected, and never the cursor itself. Only [`Self::select`] sets one,
    /// moved out of atomic ranges, though a mark placed later may land around
    /// it. Plain cursor moves leave it alone, so their callers drop it.
    ///
    /// Never mapped through a change: every change either takes the
    /// selection or says where it goes, see [`Self::edit`] and
    /// [`Self::apply_edits`].
    anchor: Option<usize>,
    version: u64,
    /// Oldest first, so `changes_since` can binary search for a version.
    changes: VecDeque<Change>,
    undo: UndoHistory,
    /// Mapped in [`Self::splice`], so they move with every edit. A prompt
    /// swapped in brings its own, see [`Self::swap_prompt`].
    marks: Marks,
    /// Never mapped like {marks}. [`Self::splice`] just forgets the lines it
    /// changed, and they are matched again from the text.
    rules: RuleMarks,
    /// Never mapped either: each lookup maps the worker's last result
    /// forward through {changes}.
    syntax: SyntaxMarks,
    /// Bumped when the marks change how wide a line is drawn in a way the
    /// change log cannot point at: a mark with inline virtual text or a
    /// conceal dropped far from the edit, another draft's marks swapped in,
    /// conceals turned on or off, new rules.
    decor_epoch: u64,
    /// Shows the text under every conceal, for checking what is really sent.
    raw: bool,
    /// A plugin's change adds to it, see [`Self::written_by`]. A prompt
    /// swapped in brings its own, and an undo step puts back the set it began
    /// with.
    writers: Writers,
}

/// Refuses an offset that splits a character. Rounding it would move an edit
/// a plugin asked for onto text it never read.
fn check_boundary(on_boundary: bool, what: &str, idx: usize) -> Result<(), String> {
    if on_boundary {
        return Ok(());
    }
    Err(format!("{what} {idx} {INSIDE_CHAR_ERR}"))
}

/// {edits} are sorted by start. Two ranges sharing an offset are fine, one
/// ending where the next starts, unless both start there: an insert next to
/// another edit at the same offset could go on either side of it.
fn check_ranges(edits: &[TextEdit]) -> Result<(), String> {
    if let Some(edit) = edits.iter().find(|edit| edit.start > edit.stop) {
        return Err(format!("start {} is past stop {}", edit.start, edit.stop));
    }
    match edits
        .windows(2)
        .find(|pair| pair[0].stop > pair[1].start || pair[0].start == pair[1].start)
    {
        Some([a, b]) => Err(format!(
            "{OVERLAPPING_EDITS_ERR}: {}..{} and {}..{}",
            a.start, a.stop, b.start, b.stop
        )),
        _ => Ok(()),
    }
}

/// An offset at an insertion lands after the inserted text, and one strictly
/// inside replaced text has nowhere to go, which answers `None`.
fn map_offset(changes: &[Change], mut at: usize) -> Option<usize> {
    for change in changes {
        if at >= change.old_end {
            at = at + change.new_end - change.old_end;
        } else if at > change.start {
            return None;
        }
    }
    Some(at)
}

/// Moves {marks} through {changes} the way the store moves its own, drops
/// the ones that would not have made it, and checks the rest fit a value
/// {len} bytes long whose char boundaries {on_boundary} answers. A reversed
/// range is refused first, since mapping would quietly drop it.
fn fit_marks(
    changes: &[Change],
    marks: &mut Vec<Mark>,
    len: usize,
    on_boundary: impl Fn(usize) -> bool,
) -> Result<(), String> {
    if let Some(mark) = marks.iter().find(|mark| mark.start > mark.end()) {
        return Err(format!("start {} is past stop {}", mark.start, mark.end()));
    }
    marks.retain_mut(|mark| changes.iter().all(|change| marks::remap_mark(mark, change)));
    for mark in marks.iter() {
        let stop = mark.end();
        if stop > len {
            return Err(format!("stop {stop} {PAST_END_ERR} ({len})"));
        }
        check_boundary(on_boundary(mark.start), "start", mark.start)?;
        check_boundary(on_boundary(stop), "stop", stop)?;
    }
    Ok(())
}

/// A tab is one column to the width math and [`TAB_SPACES`] wide to the
/// terminal, and a bare `\r` is a line break the wrapping never sees, so both
/// are spent here before they throw the caret cell off. Every other control
/// character goes the same way: the terminal draws it as nothing while the
/// width math counts it as one column, which shifts every later cell on the
/// row and lands a click on the wrong character. It would also reach the
/// model inside text nobody could see.
///
/// Text a plugin writes and text the user pastes go through this. Text the
/// user composed elsewhere, in `$EDITOR` or a restored draft, lands verbatim
/// through [`TextBuffer::set_value`]: expanding the tabs of a tab-indented
/// prompt on its way back in would send the model something the user never
/// wrote.
pub(crate) fn sanitize(text: &str) -> String {
    normalize_line_endings(text)
        .replace('\t', TAB_SPACES)
        .replace(|c: char| c.is_control() && c != '\n', "")
}

pub(crate) fn normalize_line_endings(text: &str) -> String {
    text.replace("\r\n", "\n").replace('\r', "\n")
}

fn hull(a: Range<usize>, b: Range<usize>) -> Range<usize> {
    a.start.min(b.start)..a.end.max(b.end)
}

fn line_starts_in(text: &str, offset: usize) -> impl Iterator<Item = usize> {
    text.match_indices('\n').map(move |(i, _)| offset + i + 1)
}

/// The smallest span where {old} and {new} differ, as
/// `(start, old_end, new_end)`. Two different characters can share their
/// first or last byte, so both ends are pushed out to a character boundary
/// before the span is sliced.
fn changed_span(old: &str, new: &str) -> (usize, usize, usize) {
    let prefix = old.bytes().zip(new.bytes()).take_while(|(a, b)| a == b);
    let start = old.floor_char_boundary(prefix.count());
    let max_suffix = old.len().min(new.len()) - start;
    let suffix = old
        .bytes()
        .rev()
        .zip(new.bytes().rev())
        .take(max_suffix)
        .take_while(|(a, b)| a == b)
        .count();
    let old_end = old.ceil_char_boundary(old.len() - suffix);
    (start, old_end, new.len() - (old.len() - old_end))
}

impl TextBuffer {
    pub fn new(text: String) -> Self {
        let line_starts: Vec<usize> = [0].into_iter().chain(line_starts_in(&text, 0)).collect();
        Self {
            rules: RuleMarks::new(Arc::default(), line_starts.len()),
            syntax: SyntaxMarks::new(Arc::default()),
            text,
            line_starts,
            raw_x: 0,
            cursor_y: 0,
            cursor_cache: Cell::default(),
            anchor: None,
            version: 0,
            changes: VecDeque::new(),
            undo: UndoHistory::default(),
            marks: Marks::default(),
            decor_epoch: 0,
            raw: false,
            writers: Writers::default(),
        }
    }

    pub fn value(&self) -> &str {
        &self.text
    }

    pub fn is_empty(&self) -> bool {
        self.text.is_empty()
    }

    /// Puts {prompt} in place of the one here and hands that one back, text
    /// and marks together. The text lands verbatim and the cursor goes to
    /// the start.
    ///
    /// It is always one new version, logged as a [`ChangeKind::Replace`],
    /// even when both prompts read the same. So an edit or marks planned on
    /// the prompt put away are refused instead of landing on the one that
    /// came in, and no mark is mapped across. Only the part of the text that
    /// differs is spliced, so the lines both prompts share keep their layout.
    ///
    /// The undo history goes with the old prompt. Walking back across a
    /// submit, a draft swap or a history recall would bring back a prompt the
    /// user already put away. A step that is still open goes too, because its
    /// ranges point into the old text.
    pub fn swap_prompt(&mut self, prompt: Prompt) -> Prompt {
        let old = Prompt {
            text: self.text.clone(),
            marks: mem::take(&mut self.marks),
            writers: mem::replace(&mut self.writers, prompt.writers),
        };
        let (start, old_end, new_end) = changed_span(&self.text, &prompt.text);
        self.splice(
            start..old_end,
            &prompt.text[start..new_end],
            ChangeKind::Replace,
        );
        self.commit();
        self.marks = prompt.marks;
        let shapes_rows = |marks: &Marks| marks.shaping(0..=usize::MAX).next().is_some();
        if shapes_rows(&old.marks) || shapes_rows(&self.marks) {
            self.decor_epoch += 1;
        }
        self.undo = UndoHistory::default();
        self.raw_x = 0;
        self.cursor_y = 0;
        self.anchor = None;
        old
    }

    /// [`Self::swap_prompt`] with a prompt no plugin marked yet, dropping the
    /// one put away.
    pub fn set_value(&mut self, value: &str) {
        self.swap_prompt(Prompt {
            text: value.to_owned(),
            ..Prompt::default()
        });
    }

    /// Runs one action as one undo step, however many edits it makes. Called
    /// inside another action, it joins that action's step.
    pub fn undoable<R>(&mut self, action: impl FnOnce(&mut Self) -> R) -> R {
        self.undo_step(None, action)
    }

    fn undo_step<R>(&mut self, group: Option<EditGroup>, action: impl FnOnce(&mut Self) -> R) -> R {
        if self.undo.open.is_some() {
            return action(self);
        }
        self.undo.open = Some(UndoStep {
            inverses: Vec::new(),
            cursor: self.cursor_byte(),
            anchor: self.anchor,
            writers: self.writers.clone(),
            group,
        });
        let out = action(self);
        // Gone when the action swapped the prompt, which drops it with the history.
        if let Some(step) = self.undo.open.take() {
            self.undo.push(step, &self.text);
        }
        out
    }

    /// `false` when there is nothing left to undo. The step comes back as one
    /// version, like the action that made it.
    pub fn undo(&mut self) -> bool {
        debug_assert!(
            self.undo
                .open
                .as_ref()
                .is_none_or(|s| s.inverses.is_empty()),
            "undo inside an action that already edited"
        );
        let Some(step) = self.undo.steps.pop_back() else {
            return false;
        };
        let redo = self.revert(step);
        self.undo.undone.push(redo);
        true
    }

    /// Puts back what the last undo took, as one version. `false` when there
    /// is nothing to redo: no undo yet, or an edit made since.
    pub fn redo(&mut self) -> bool {
        let Some(step) = self.undo.undone.pop() else {
            return false;
        };
        let undo = self.revert(step);
        self.undo.keep(undo);
        true
    }

    /// Applies {step} and returns the step that reverts it in turn, which
    /// leaves the caret and the selection where they are now. Each inverse
    /// keeps the text it replaces, so undo and redo stay O(edit) like the
    /// edit itself.
    fn revert(&mut self, step: UndoStep) -> UndoStep {
        let (cursor, anchor) = (self.cursor_byte(), self.anchor);
        let writers = mem::replace(&mut self.writers, step.writers);
        let inverses = step
            .inverses
            .into_iter()
            .rev()
            .map(|Inverse { start, end, text }| {
                let removed = self.text[start..end].to_owned();
                self.splice(start..end, &text, ChangeKind::Edit);
                Inverse {
                    start,
                    end: start + text.len(),
                    text: removed,
                }
            })
            .collect();
        self.commit();
        self.place_cursor(step.cursor);
        self.settle_cursor();
        self.select(step.anchor);
        UndoStep {
            inverses,
            cursor,
            anchor,
            writers,
            group: None,
        }
    }

    /// Counts every change to the value, never a cursor move. `project.ui.input`
    /// hands it to Lua so an edit planned against an older value fails instead
    /// of landing on text the user has typed since.
    pub fn version(&self) -> u64 {
        self.version
    }

    pub fn writers(&self) -> &Writers {
        &self.writers
    }

    /// Adds {writer} when the text changed since version {since}, for a
    /// change made for a plugin rather than by the user.
    pub fn written_by(&mut self, writer: &PluginReach, since: u64) {
        if self.version != since {
            self.add_writer(writer);
        }
    }

    /// Adds {writer} unless the text is blank, whatever changed to get it
    /// here.
    pub fn add_writer(&mut self, writer: &PluginReach) {
        if !sent_text(&self.text).is_empty() {
            self.writers.add(writer);
        }
    }

    /// The changes that led from {version} to now, in the order they were
    /// applied. `None` when {version} is older than the log reaches back, or
    /// newer than the buffer.
    pub fn changes_since(
        &self,
        version: u64,
    ) -> Option<impl DoubleEndedIterator<Item = &Change> + Clone> {
        let oldest = self
            .changes
            .front()
            .map_or(self.version, |change| change.version - 1);
        if !(oldest..=self.version).contains(&version) {
            return None;
        }
        let skip = self
            .changes
            .partition_point(|change| change.version <= version);
        Some(self.changes.range(skip..))
    }

    pub fn line(&self, y: usize) -> &str {
        &self.text[self.line_range(y)]
    }

    pub fn lines(&self) -> impl Iterator<Item = &str> {
        self.text.split('\n')
    }

    /// The line that byte {idx} of the value sits on.
    pub fn line_of(&self, idx: usize) -> usize {
        self.line_starts.partition_point(|&s| s <= idx) - 1
    }

    pub fn line_range(&self, y: usize) -> Range<usize> {
        let end = self
            .line_starts
            .get(y + 1)
            .map_or(self.text.len(), |next| next - 1);
        self.line_starts[y]..end
    }

    pub fn x(&self) -> usize {
        self.raw_x.min(self.current_line_len())
    }

    pub fn y(&self) -> usize {
        self.cursor_y
    }

    pub fn line_count(&self) -> usize {
        self.line_starts.len()
    }

    fn current_line(&self) -> &str {
        self.line(self.cursor_y)
    }

    fn current_line_len(&self) -> usize {
        self.current_line().chars().count()
    }

    pub fn char_to_byte(s: &str, char_idx: usize) -> usize {
        s.char_indices()
            .nth(char_idx)
            .map_or(s.len(), |(byte_idx, _)| byte_idx)
    }

    fn value_byte_at_column(&self, char_x: usize) -> usize {
        self.line_starts[self.cursor_y] + Self::char_to_byte(self.current_line(), char_x)
    }

    /// Every change to the value goes through here, so the text, the line
    /// index and the log always agree. The change is logged under the next
    /// version, and [`Self::commit`] makes that version current, so all the
    /// splices of one transaction share it. An empty edit is dropped, so a
    /// no-op like `Ctrl+K` at the end of a line leaves the version alone. An
    /// empty replace is not, see [`Self::swap_prompt`].
    fn splice(&mut self, range: Range<usize>, text: &str, kind: ChangeKind) -> bool {
        if kind == ChangeKind::Edit && range.is_empty() && text.is_empty() {
            return false;
        }
        let Range {
            start,
            end: old_end,
        } = range;
        let new_end = start + text.len();
        self.text.replace_range(start..old_end, text);
        self.cursor_cache.set(None);

        // A line starting in `start + 1..=old_end` lost the newline before it.
        let start_line = self.line_of(start);
        let old_end_line = self.line_of(old_end);
        for line_start in &mut self.line_starts[old_end_line + 1..] {
            *line_start = *line_start - old_end + new_end;
        }
        self.line_starts.splice(
            start_line + 1..old_end_line + 1,
            line_starts_in(text, start),
        );

        let new_end_line = self.line_of(new_end);
        self.rules
            .splice(start_line..old_end_line + 1, new_end_line + 1 - start_line);
        let change = Change {
            version: self.version + 1,
            start,
            old_end,
            new_end,
            start_line,
            old_end_line,
            new_end_line,
            kind,
        };
        // A chip deleted whole sits on the lines the change already points
        // the layout at. Only a mark dropped lines away from them needs a
        // full recount, and that goes for the marks of the last parse too.
        let lines = start_line..=new_end_line;
        let syntax_dropped = self.syntax_dropped(&change);
        let dropped_away = self
            .marks
            .map(&change)
            .into_iter()
            .chain(syntax_dropped)
            .any(|bytes| {
                !lines.contains(&self.line_of(bytes.start))
                    || !lines.contains(&self.line_of(bytes.end))
            });
        if dropped_away {
            self.decor_epoch += 1;
        }
        self.changes.push_back(change);
        true
    }

    pub fn decor_epoch(&self) -> u64 {
        self.decor_epoch
    }

    /// Replaces what {plugin} has in namespace {ns}, with offsets into the
    /// value at {version}. Returns where marks that change how rows wrap
    /// came or went. Refused whole when one mark does not fit the text, like
    /// an edit is.
    ///
    /// Marks from an older version move through every change since, as if
    /// they had been placed back then, so a plugin racing the user's typing
    /// gets the same marks it would have had by being quick. Whatever that
    /// drops is dropped. Unlike an edit, nothing is refused for sitting next
    /// to the typing: that is where ghost text lives.
    pub fn set_marks(
        &mut self,
        version: u64,
        plugin: &str,
        ns: &str,
        mut marks: Vec<Mark>,
    ) -> Result<Vec<Range<usize>>, String> {
        let changes = self.rebase(version, &mut [])?;
        fit_marks(&changes, &mut marks, self.text.len(), |pos| {
            self.text.is_char_boundary(pos)
        })?;
        let moved = self.marks.set(plugin, ns, marks);
        self.settle_decor();
        Ok(moved)
    }

    /// Returns where marks that change how rows wrap went.
    pub fn clear_plugin_marks(&mut self, plugin: &str) -> Vec<Range<usize>> {
        self.marks.clear_plugin(plugin)
    }

    pub fn toggle_raw(&mut self) {
        self.raw = !self.raw;
        self.decor_epoch += 1;
        self.settle_decor();
    }

    pub fn set_rules(&mut self, rules: Arc<RuleSet>) {
        self.syntax.set_rules(Arc::clone(rules.syntax()));
        self.rules = RuleMarks::new(rules, self.line_count());
        self.decor_epoch += 1;
        self.settle_decor();
    }

    /// Takes in what the worker finished, and hands it the text when it lags
    /// behind. Returns where the tree-sitter marks changed in the text now,
    /// or `None` when no result came in. A result that cannot say where
    /// recounts every line, and so does one replacing a result the log no
    /// longer reaches back to: none of that one was shown, so even lines
    /// where both results agree changed on screen.
    pub fn poll_syntax(&mut self) -> Option<Vec<Range<usize>>> {
        let was_shown = self.syntax_changes().is_some();
        let changed = self.syntax.receive();
        if self.syntax.wants_parse(self.version) {
            let edit = self.syntax_changes().and_then(edit_since);
            let input = match edit {
                Some(edit) => SyntaxInput::Edit {
                    inserted: self.text[edit.start..edit.new_end].to_owned(),
                    start_row: self.line_of(edit.start),
                    edit,
                },
                None => SyntaxInput::Whole(self.text.clone()),
            };
            self.syntax.parse(input, self.version);
        }
        let changed = changed?;
        self.settle_decor();
        let now = changed.filter(|_| was_shown).and_then(|ranges| {
            let changes = self.syntax_changes()?;
            let moved = ranges.into_iter().map(|bytes| {
                changes
                    .clone()
                    .fold(bytes, |bytes, change| change.map_range(bytes))
            });
            Some(moved.collect())
        });
        Some(now.unwrap_or_else(|| {
            self.decor_epoch += 1;
            Vec::new()
        }))
    }

    /// Whether the tree-sitter marks are for the text as it is now. Without
    /// rules there is nothing to wait for. Only the benches ask, so it stays
    /// gated with the `bench` feature.
    #[cfg(feature = "bench")]
    pub fn syntax_is_current(&self) -> bool {
        self.syntax.is_current(self.version)
    }

    /// Where the tree-sitter marks that shape rows and that {change}, not
    /// logged yet, drops would have landed.
    fn syntax_dropped(&self, change: &Change) -> Vec<Range<usize>> {
        if !self.rules.shapes_rows() {
            return Vec::new();
        }
        self.syntax
            .touching(change.start..=change.old_end, self.syntax_changes())
            .filter(|mark| {
                mark.decoration.shapes_rows()
                    && marks::remap(mark.bytes.clone(), mark.decoration, change).is_none()
            })
            .map(|mark| change.map_range(mark.bytes))
            .collect()
    }

    fn derived(&self, bytes: RangeInclusive<usize>) -> impl Iterator<Item = Placed<'_>> {
        let (from, to) = (*bytes.start(), *bytes.end());
        let changes = self.syntax_changes();
        (self.line_of(from)..=self.line_of(to))
            .flat_map(move |y| self.rules.line(y, &self.text, self.line_range(y)))
            .filter(move |mark| mark.bytes.start <= to && mark.bytes.end >= from)
            .chain(self.syntax.touching(bytes, changes))
    }

    /// Placed and rule marks touching {bytes}, ends included, unsorted.
    fn touching(&self, bytes: RangeInclusive<usize>) -> impl Iterator<Item = Placed<'_>> {
        self.marks
            .touching(bytes.clone())
            .chain(self.derived(bytes))
    }

    /// The layout asks this for every line it counts, so when no rule can
    /// change how rows wrap, it skips matching altogether.
    fn shaping(&self, bytes: RangeInclusive<usize>) -> impl Iterator<Item = Placed<'_>> {
        let derived = self
            .rules
            .shapes_rows()
            .then(|| self.derived(bytes.clone()));
        self.marks.shaping(bytes).chain(
            derived
                .into_iter()
                .flatten()
                .filter(|mark| mark.decoration.shapes_rows()),
        )
    }

    /// The marks touching {bytes}, ends included, in the order they compose.
    pub fn overlapping(&self, bytes: RangeInclusive<usize>) -> Vec<Placed<'_>> {
        marks::composed(self.touching(bytes).collect())
    }

    pub fn inline_virts(&self, bytes: RangeInclusive<usize>) -> impl Iterator<Item = Placed<'_>> {
        self.shaping(bytes)
            .filter(|mark| mark.decoration.is_inline_virt())
    }

    /// The concealed ranges touching {bytes} as they are drawn now, sorted
    /// and disjoint. None while the raw text is shown, and none the cursor
    /// reveals.
    pub fn concealed(&self, bytes: RangeInclusive<usize>) -> Vec<Concealed<'_>> {
        if self.raw {
            return Vec::new();
        }
        marks::concealed(self.shaping(bytes), || self.cursor_byte())
    }

    /// The conceals the cursor shows the text of. Moving the cursor in or
    /// out of one changes how its lines wrap.
    pub fn revealed(&self) -> Vec<Range<usize>> {
        if self.raw {
            return Vec::new();
        }
        let cursor = self.cursor_byte();
        marks::revealed(self.shaping(cursor..=cursor), cursor)
    }

    fn hidden_at(&self, at: usize) -> Option<Range<usize>> {
        self.concealed(at..=at)
            .into_iter()
            .map(|concealed| concealed.bytes)
            .find(|bytes| bytes.contains(&at))
    }

    /// The lines drawn as one with line {y}. A concealed range over a line
    /// break hides it, which joins the lines on both sides, so a conceal
    /// spanning lines takes them all onto the line where it starts.
    pub fn display_lines(&self, y: usize) -> Range<usize> {
        let mut first = y;
        while first > 0
            && let Some(hidden) = self.hidden_at(self.line_starts[first] - 1)
        {
            first = self.line_of(hidden.start);
        }
        let mut last = y;
        while let Some(hidden) = self.hidden_at(self.line_range(last).end) {
            last = self.line_of(hidden.end);
        }
        first..last + 1
    }

    /// Where lines {lines} sit in the value, line breaks between them
    /// included.
    pub fn lines_bytes(&self, lines: Range<usize>) -> Range<usize> {
        self.line_starts[lines.start]..self.line_range(lines.end - 1).end
    }

    fn atomic(&self, bytes: RangeInclusive<usize>) -> impl Iterator<Item = Range<usize>> + '_ {
        self.touching(bytes)
            .filter(|mark| mark.decoration.atomic)
            .map(|mark| mark.bytes)
    }

    /// The range around byte {at} the cursor may not stop inside: an atomic
    /// range, or a concealed one, which shows nothing to stand on.
    fn blocked_at(&self, at: usize) -> Option<Range<usize>> {
        self.atomic(at..=at)
            .chain(self.hidden_at(at))
            .filter(|bytes| bytes.start < at && at < bytes.end)
            .reduce(hull)
    }

    /// Moves the cursor out of a range it may not stop inside. The way out
    /// is picked once, so ranges that overlap cannot bounce it back and forth.
    fn snap_cursor(&mut self, toward: Toward) {
        let mut at = self.cursor_byte();
        let Some(blocked) = self.blocked_at(at) else {
            return;
        };
        let forward = match toward {
            Toward::Start => false,
            Toward::End => true,
            Toward::Nearest => at - blocked.start > blocked.end - at,
        };
        let mut next = Some(blocked);
        while let Some(blocked) = next {
            at = if forward { blocked.end } else { blocked.start };
            next = self.blocked_at(at);
        }
        self.place_cursor(at);
        self.anchor = self.anchor.filter(|&anchor| anchor != at);
    }

    /// Keeps the cursor out of every range it may not stop inside. A motion
    /// snaps the way it was going, and a key's edit as [`Self::edit`] says.
    /// An undo and a plugin edit that puts the cursor down end here.
    /// Otherwise the caret would be drawn at the edge of a conceal while the
    /// keys act on bytes inside it that the user cannot see.
    fn settle_cursor(&mut self) {
        self.snap_cursor(Toward::Nearest);
    }

    /// [`Self::settle_cursor`] after a change of what is drawn: new marks,
    /// rules or tree-sitter results, the raw text shown or hidden. The
    /// cursor only moves on past the range, so text typed next lands after
    /// what was typed, and a mark placed over the caret cannot send it back
    /// to the start of the input.
    fn settle_decor(&mut self) {
        self.snap_cursor(Toward::End);
    }

    /// Grows {range} over every atomic range it cuts into, so a delete takes
    /// a chip whole instead of leaving half of it behind.
    fn widen(&self, mut range: Range<usize>) -> Range<usize> {
        if range.is_empty() {
            return range;
        }
        loop {
            let grown = self
                .atomic(range.start..=range.end)
                .filter(|bytes| bytes.start < range.end && bytes.end > range.start)
                .fold(range.clone(), hull);
            if grown == range {
                return range;
            }
            range = grown;
        }
    }

    fn commit(&mut self) {
        let pending = self
            .changes
            .back()
            .is_some_and(|change| change.version > self.version);
        if !pending {
            return;
        }
        self.version += 1;
        if sent_text(&self.text).is_empty() {
            self.writers = Writers::default();
        }
        let syntax_shown = self.syntax_shapes_rows();
        while self
            .changes
            .front()
            .is_some_and(|change| change.version + CHANGE_LOG_LEN <= self.version)
        {
            self.changes.pop_front();
        }
        if syntax_shown && !self.syntax_shapes_rows() {
            self.decor_epoch += 1;
        }
    }

    /// Whether some rule can shape rows, which the rule set knows, and the log
    /// still reaches back to the last parse, so its marks are on screen. Once
    /// it no longer does, none of them can be moved to the text, so they all
    /// go at once, lines away from any change.
    fn syntax_shapes_rows(&self) -> bool {
        self.rules.shapes_rows() && self.syntax_changes().is_some()
    }

    /// What led from the text of the last parse to now, which its marks need
    /// to be shown at all.
    fn syntax_changes(&self) -> Option<impl DoubleEndedIterator<Item = &Change> + Clone> {
        self.changes_since(self.syntax.shown_version()?)
    }

    /// The edits the keys make. With text selected, every one of them puts
    /// {text} over the selection instead, so typing replaces it and any
    /// delete key takes just the selection. One that cuts into an atomic
    /// range takes all of it, which a plugin edit never does: a plugin asks
    /// for exact bytes.
    ///
    /// A caret that lands inside a range after an insert leaves past it, like
    /// the `$` that makes `$s:go` a chip, so typed text keeps its order even
    /// when a chip grows to take some of it in. After a delete it goes to the
    /// nearer edge, so a Backspace that joins two words into one chip does
    /// not jump past the chip.
    fn edit(&mut self, range: Range<usize>, text: &str, caret: usize) {
        let (range, caret) = match self.selection() {
            Some(selected) => (selected.clone(), selected.start + text.len()),
            None => (range, caret),
        };
        let whole = self.widen(range.clone());
        let caret = if whole == range {
            caret
        } else {
            whole.start + text.len()
        };
        let toward = if text.is_empty() {
            Toward::Nearest
        } else {
            Toward::End
        };
        let replaces_all = whole == (0..self.text.len());
        self.undoable(|buf| {
            // No byte a plugin wrote is left, so the text is the user's now.
            // Done inside the step, so undo brings the plugin's text back as
            // the plugin's.
            if replaces_all {
                buf.writers = Writers::default();
            }
            buf.edit_all([(whole, text)], caret);
        });
        self.snap_cursor(toward);
    }

    /// Replaces sorted, disjoint ranges of the current value as one version,
    /// so a reader catching up never sees the value half edited.
    ///
    /// An edit made outside any action still becomes a step of its own. Left
    /// out, it would move the text under every older step and their ranges
    /// would point at the wrong place.
    fn edit_all<'a>(
        &mut self,
        edits: impl IntoIterator<Item = (Range<usize>, &'a str), IntoIter: DoubleEndedIterator>,
        caret: usize,
    ) {
        self.undoable(|buf| {
            // Back to front, so no range moves before its turn comes.
            for (range, text) in edits.into_iter().rev() {
                let start = range.start;
                let removed = buf.text[range.clone()].to_owned();
                if buf.splice(range, text, ChangeKind::Edit)
                    && let Some(step) = &mut buf.undo.open
                {
                    step.inverses.push(Inverse {
                        start,
                        end: start + text.len(),
                        text: removed,
                    });
                }
            }
            buf.commit();
            buf.place_cursor(caret);
            buf.anchor = None;
        });
    }

    fn insert(&mut self, text: &str) {
        let at = self.cursor_byte();
        self.edit(at..at, text, at + text.len());
    }

    /// {idx} must be a char boundary within the value.
    fn place_cursor(&mut self, idx: usize) {
        self.cursor_y = self.line_of(idx);
        self.raw_x = self.text[self.line_starts[self.cursor_y]..idx]
            .chars()
            .count();
    }

    pub fn push_char(&mut self, c: char) {
        self.insert(c.encode_utf8(&mut [0; 4]));
    }

    pub fn insert_text(&mut self, text: &str) {
        self.insert(&sanitize(text));
    }

    pub fn add_line(&mut self) {
        self.insert("\n");
    }

    /// At the start of a line the character before the cursor is the newline,
    /// so removing it joins the two lines with no special case.
    ///
    /// At the very start there is nothing to remove, but the edit still runs
    /// so a selection there is deleted.
    pub fn remove_char(&mut self) {
        let at = self.cursor_byte();
        let from = self.text[..at]
            .chars()
            .next_back()
            .map_or(at, |c| at - c.len_utf8());
        self.edit(from..at, "", from);
    }

    /// At the end of a line the character after the cursor is the newline, so
    /// deleting it pulls the next line up.
    pub fn delete_char(&mut self) {
        let at = self.cursor_byte();
        let end = self.text[at..]
            .chars()
            .next()
            .map_or(at, |c| at + c.len_utf8());
        self.edit(at..end, "", at);
    }

    fn wrap_to_prev_line(&mut self) -> bool {
        if self.cursor_y > 0 {
            self.cursor_y -= 1;
            self.raw_x = self.current_line_len();
            true
        } else {
            false
        }
    }

    fn wrap_to_next_line(&mut self) -> bool {
        if self.cursor_y < self.line_count() - 1 {
            self.cursor_y += 1;
            self.raw_x = 0;
            true
        } else {
            false
        }
    }

    fn find_prev_word_boundary(&self, char_x: usize) -> usize {
        let chars: Vec<char> = self.current_line().chars().collect();
        let mut i = char_x;
        while i > 0 && chars[i - 1].is_ascii_whitespace() {
            i -= 1;
        }
        while i > 0 && !chars[i - 1].is_ascii_whitespace() {
            i -= 1;
        }
        i
    }

    fn find_next_word_boundary(&self, char_x: usize) -> usize {
        let chars: Vec<char> = self.current_line().chars().collect();
        let len = chars.len();
        let mut i = char_x;
        while i < len && chars[i].is_ascii_whitespace() {
            i += 1;
        }
        while i < len && !chars[i].is_ascii_whitespace() {
            i += 1;
        }
        i
    }

    pub fn delete_word_after_cursor(&mut self) {
        let x = self.x();
        if x == self.current_line_len() {
            self.delete_char();
            return;
        }
        let at = self.cursor_byte();
        let end = self.value_byte_at_column(self.find_next_word_boundary(x));
        self.edit(at..end, "", at);
    }

    pub fn kill_to_end_of_line(&mut self) {
        let at = self.cursor_byte();
        let end = self.lines_bytes(self.display_lines(self.cursor_y)).end;
        self.edit(at..end, "", at);
    }

    pub fn remove_word_before_cursor(&mut self) {
        let x = self.x();
        if x == 0 {
            self.remove_char();
            return;
        }
        let from = self.value_byte_at_column(self.find_prev_word_boundary(x));
        let at = self.cursor_byte();
        self.edit(from..at, "", from);
    }

    pub fn move_word_left(&mut self) {
        let x = self.x();
        if x == 0 {
            self.wrap_to_prev_line();
        } else {
            self.raw_x = self.find_prev_word_boundary(x);
        }
        self.snap_cursor(Toward::Start);
    }

    pub fn move_word_right(&mut self) {
        let x = self.x();
        if x == self.current_line_len() {
            self.wrap_to_next_line();
        } else {
            self.raw_x = self.find_next_word_boundary(x);
        }
        self.snap_cursor(Toward::End);
    }

    pub fn move_left(&mut self) {
        let x = self.x();
        if x > 0 {
            self.raw_x = x - 1;
        } else {
            self.wrap_to_prev_line();
        }
        self.snap_cursor(Toward::Start);
    }

    pub fn move_right(&mut self) {
        let x = self.x();
        if x < self.current_line_len() {
            self.raw_x = x + 1;
        } else {
            self.wrap_to_next_line();
        }
        self.snap_cursor(Toward::End);
    }

    /// Lines joined by a conceal are one line on screen, so up goes to the
    /// first line of the one drawn above.
    pub fn move_up(&mut self) {
        let first = self.display_lines(self.cursor_y).start;
        if first > 0 {
            self.cursor_y = self.display_lines(first - 1).start;
            self.snap_cursor(Toward::Nearest);
        }
    }

    pub fn move_down(&mut self) {
        let end = self.display_lines(self.cursor_y).end;
        if end < self.line_count() {
            self.cursor_y = end;
            self.snap_cursor(Toward::Nearest);
        }
    }

    pub fn move_home(&mut self) {
        self.cursor_y = self.display_lines(self.cursor_y).start;
        self.raw_x = 0;
        self.snap_cursor(Toward::Start);
    }

    pub fn move_end(&mut self) {
        self.cursor_y = self.display_lines(self.cursor_y).end - 1;
        self.raw_x = self.current_line_len();
        self.snap_cursor(Toward::End);
    }

    pub fn clear(&mut self) {
        self.set_value("");
    }

    /// The cursor as a byte offset into [`Self::value`]. Bytes, not
    /// characters, because Lua string functions index bytes, so a plugin can
    /// slice the value it read with the offsets `project.ui.input` hands it.
    pub fn cursor_byte(&self) -> usize {
        let at = (self.cursor_y, self.raw_x);
        if let Some((cached_at, byte)) = self.cursor_cache.get()
            && cached_at == at
        {
            return byte;
        }
        let byte = self.value_byte_at_column(self.x());
        self.cursor_cache.set(Some((at, byte)));
        byte
    }

    /// Applies {edits}, all planned against the value at {version}, as one
    /// version and one undo step, and returns where the cursor landed: at
    /// {cursor} if given, an offset into the value the edits produce, else at
    /// the end of the text of the edit with the highest start. A cursor past
    /// the end is clamped to it, and one inside a range it may not stop in
    /// moves to the nearer edge. Marks alone only move it on past the range,
    /// like any change of what is drawn, see [`Self::settle_decor`].
    ///
    /// Errors instead of clamping a range: these come from async plugin
    /// handlers, so a range that no longer fits means the buffer moved under
    /// the caller and the edit would land somewhere it was never meant to.
    /// Everything is checked before the first byte changes, so a refused
    /// transaction leaves nothing half applied.
    ///
    /// The text is sanitized the way typed and pasted text is, so the default
    /// cursor counts what was really inserted. With {cursor}, {anchor} or
    /// {marks} given, text sanitizing would change is refused instead: they
    /// count bytes of the text as sent, which would no longer be there.
    ///
    /// {anchor} selects from there to the cursor, counted like {cursor} and
    /// widened over an atomic range it lands in, as a selection made with
    /// the keys would be. Without it nothing stays selected.
    ///
    /// {marks}, when given, replace what the plugin named first has in their
    /// namespace. They count in the same value as {cursor} and land in the
    /// same change as the text, or refuse it with them. Where marks that
    /// change how rows wrap came or went is returned next to the cursor.
    ///
    /// No {edits} with a {cursor}, an {anchor} or {marks} leaves the text
    /// alone, which makes neither a version nor an undo step. The cursor then
    /// stays where it is unless {cursor} moves it or {marks} hide it. {marks}
    /// alone leave the selection too.
    pub fn apply_edits(
        &mut self,
        version: u64,
        mut edits: Vec<TextEdit>,
        cursor: Option<usize>,
        anchor: Option<usize>,
        mut marks: Option<(&str, InputMarks)>,
    ) -> Result<(usize, Vec<Range<usize>>), String> {
        let marks_only = edits.is_empty() && cursor.is_none() && anchor.is_none();
        if marks_only && marks.is_none() {
            return Err(NOTHING_TO_APPLY_ERR.into());
        }
        edits.sort_by_key(|edit| edit.start);
        check_ranges(&edits)?;
        let counts_offsets = cursor.is_some() || anchor.is_some() || marks.is_some();
        for edit in &mut edits {
            let clean = sanitize(&edit.text);
            if counts_offsets && clean != edit.text {
                return Err(UNCLEAN_TEXT_ERR.into());
            }
            edit.text = clean;
        }
        let changes = self.rebase(version, &mut edits)?;
        let mapped = |at: Option<usize>| {
            at.map(|at| {
                map_offset(&changes, at).ok_or_else(|| {
                    format!(
                        "{CURSOR_CONFLICT_ERR} (planned on version {version}, now {})",
                        self.version
                    )
                })
            })
            .transpose()
        };
        let (cursor, anchor) = (mapped(cursor)?, mapped(anchor)?);

        let len = self.text.len();
        for &TextEdit { start, stop, .. } in &edits {
            if stop > len {
                return Err(format!("stop {stop} {PAST_END_ERR} ({len})"));
            }
            check_boundary(self.text.is_char_boundary(start), "start", start)?;
            check_boundary(self.text.is_char_boundary(stop), "stop", stop)?;
        }

        let grown: usize = edits.iter().map(|edit| edit.text.len()).sum();
        let shrunk: usize = edits.iter().map(|edit| edit.stop - edit.start).sum();
        let new_len = len + grown - shrunk;
        let caret = match (cursor, edits.last()) {
            (Some(at), _) => at,
            (None, Some(last)) => last.stop + grown - shrunk,
            (None, None) => self.cursor_byte(),
        }
        .min(new_len);
        check_boundary(self.is_boundary_after(&edits, caret), "cursor", caret)?;
        let anchor = if marks_only {
            self.anchor
        } else {
            anchor.map(|anchor| anchor.min(new_len))
        };
        if let Some(anchor) = anchor {
            check_boundary(self.is_boundary_after(&edits, anchor), "anchor", anchor)?;
        }
        if let Some((_, pushed)) = &mut marks {
            fit_marks(&changes, &mut pushed.marks, new_len, |pos| {
                self.is_boundary_after(&edits, pos)
            })?;
        }
        let places_caret = cursor.is_some() || !edits.is_empty();
        self.edit_all(
            edits
                .iter()
                .map(|edit| (edit.start..edit.stop, edit.text.as_str())),
            caret,
        );
        let moved = marks.map_or_else(Vec::new, |(plugin, pushed)| {
            self.marks.set(plugin, &pushed.ns, pushed.marks)
        });
        if places_caret {
            self.settle_cursor();
        } else {
            self.settle_decor();
        }
        self.select(anchor);
        Ok((self.cursor_byte(), moved))
    }

    /// Moves {edits}, planned against {version}, past every change made
    /// since. Returns those changes as they read in the value the edits
    /// would have made of the old one, each shifted past the edits before
    /// it. That is the value a plugin counts its cursor and marks in, so
    /// they are mapped forward through these.
    ///
    /// A change that overlaps or touches a range refuses the lot: the user
    /// typed right where the edit lands, and there is no telling whether that
    /// text belongs before it, after it or under it. A whole-value replace
    /// refuses it too, because the offsets point into another prompt.
    fn rebase(&self, version: u64, edits: &mut [TextEdit]) -> Result<Vec<Change>, String> {
        let changes = self.changes_since(version).ok_or_else(|| {
            format!(
                "{VERSION_TOO_OLD_ERR} (planned on version {version}, now {})",
                self.version
            )
        })?;
        changes
            .map(|change| {
                if change.kind == ChangeKind::Replace {
                    return Err(INPUT_REPLACED_ERR.into());
                }
                let (mut grown, mut shrunk) = (0, 0);
                for edit in edits.iter_mut() {
                    if edit.stop < change.start {
                        grown += edit.text.len();
                        shrunk += edit.stop - edit.start;
                    } else if edit.start > change.old_end {
                        edit.start = edit.start + change.new_end - change.old_end;
                        edit.stop = edit.stop + change.new_end - change.old_end;
                    } else {
                        return Err(format!(
                            "{EDIT_CONFLICT_ERR} (planned on version {version}, now {})",
                            self.version
                        ));
                    }
                }
                Ok(change.past(grown, shrunk))
            })
            .collect()
    }

    /// Whether {caret}, an offset into the value {edits} would make of this
    /// one, falls on a character boundary there.
    fn is_boundary_after(&self, edits: &[TextEdit], caret: usize) -> bool {
        let (mut grown, mut shrunk) = (0, 0);
        for edit in edits {
            let start = edit.start + grown - shrunk;
            if caret < start {
                break;
            }
            if caret <= start + edit.text.len() {
                return edit.text.is_char_boundary(caret - start);
            }
            grown += edit.text.len();
            shrunk += edit.stop - edit.start;
        }
        self.text.is_char_boundary(caret + shrunk - grown)
    }

    /// Puts the cursor on line {y}, column {x}, or at the nearer edge of a
    /// range it may not stop inside.
    pub fn set_cursor(&mut self, y: usize, x: usize) {
        self.cursor_y = y.min(self.line_count() - 1);
        self.raw_x = x.min(self.current_line_len());
        self.snap_cursor(Toward::Nearest);
    }

    pub fn move_to_end(&mut self) {
        self.cursor_y = self.line_count() - 1;
        self.raw_x = self.current_line_len();
    }

    pub fn kill_to_start_of_line(&mut self) {
        let from = self.line_starts[self.display_lines(self.cursor_y).start];
        let at = self.cursor_byte();
        self.edit(from..at, "", from);
    }

    /// A backspace that deletes a selection is a step of its own, like a word
    /// kill, so it never joins the backspaces around it.
    pub fn handle_key(&mut self, key: KeyEvent) -> EditResult {
        if self.handle_motion_key(key, false) == EditResult::Moved {
            return EditResult::Moved;
        }
        let (ctrl, alt, sup) = modifiers(key);
        let group = match key.code {
            _ if ctrl || alt || sup => None,
            KeyCode::Char(_) => Some(EditGroup::Typing),
            KeyCode::Backspace if self.anchor.is_none() => Some(EditGroup::Deleting),
            _ => None,
        };
        self.undo_step(group, |buf| buf.apply_edit_key(key.code, ctrl, alt, sup))
    }

    /// Only the keys of [`Self::handle_key`] that move the cursor. Normal mode
    /// uses this, so the text never changes under a vim plugin. With {select}
    /// the motion stretches the selection from where the cursor was, and
    /// without it the selection goes.
    pub fn handle_motion_key(&mut self, key: KeyEvent, select: bool) -> EditResult {
        let (ctrl, alt, sup) = modifiers(key);
        let Some(motion) = motion(key.code, ctrl, alt, sup) else {
            return EditResult::Ignored;
        };
        let anchor = select.then(|| self.anchor.unwrap_or_else(|| self.cursor_byte()));
        motion(self);
        self.select(anchor);
        EditResult::Moved
    }

    pub fn anchor(&self) -> Option<usize> {
        self.anchor
    }

    pub fn selection(&self) -> Option<Range<usize>> {
        let cursor = self.cursor_byte();
        self.anchor
            .map(|anchor| anchor.min(cursor)..anchor.max(cursor))
    }

    /// `false` when nothing was selected.
    pub fn deselect(&mut self) -> bool {
        self.anchor.take().is_some()
    }

    /// Selects from {anchor} to the cursor. An anchor inside an atomic range
    /// moves to its far edge, so the selection takes the range whole, and an
    /// anchor on the cursor selects nothing.
    fn select(&mut self, anchor: Option<usize>) {
        let cursor = self.cursor_byte();
        self.anchor = anchor.filter(|&at| at != cursor).map(|anchor| {
            let whole = self.widen(anchor.min(cursor)..anchor.max(cursor));
            if anchor < cursor {
                whole.start
            } else {
                whole.end
            }
        });
    }

    fn apply_edit_key(&mut self, code: KeyCode, ctrl: bool, alt: bool, sup: bool) -> EditResult {
        match code {
            KeyCode::Backspace | KeyCode::Char('w') if ctrl => self.remove_word_before_cursor(),
            KeyCode::Delete if ctrl => self.delete_word_after_cursor(),
            KeyCode::Char('k') if ctrl => self.kill_to_end_of_line(),
            KeyCode::Backspace if alt => self.remove_word_before_cursor(),
            KeyCode::Delete | KeyCode::Char('d') if alt => self.delete_word_after_cursor(),
            _ if ctrl || alt => return EditResult::Ignored,
            KeyCode::Backspace if sup => self.kill_to_start_of_line(),
            // Cmd+Z only arrives on terminals that speak the kitty keyboard
            // protocol. Most never send it, which is why the app binds Alt+Z.
            KeyCode::Char('z') if sup => {
                return if self.undo() {
                    EditResult::Changed
                } else {
                    EditResult::Ignored
                };
            }
            _ if sup => return EditResult::Ignored,
            KeyCode::Char(c) => self.push_char(c),
            KeyCode::Backspace => self.remove_char(),
            KeyCode::Delete => self.delete_char(),
            _ => return EditResult::Ignored,
        }
        EditResult::Changed
    }
}

/// `(ctrl, alt, super)`, with Ctrl and Alt held together counting as neither.
fn modifiers(key: KeyEvent) -> (bool, bool, bool) {
    let m = key.modifiers;
    (
        m.contains(KeyModifiers::CONTROL) && !m.contains(KeyModifiers::ALT),
        m.contains(KeyModifiers::ALT) && !m.contains(KeyModifiers::CONTROL),
        m.contains(KeyModifiers::SUPER),
    )
}

/// A held modifier claims its key even when it has no motion for it, so
/// `Ctrl+Home` does nothing instead of acting like a plain `Home`.
fn motion(code: KeyCode, ctrl: bool, alt: bool, sup: bool) -> Option<fn(&mut TextBuffer)> {
    Some(match code {
        KeyCode::Left if ctrl || alt => TextBuffer::move_word_left,
        KeyCode::Right if ctrl || alt => TextBuffer::move_word_right,
        KeyCode::Char('a') if ctrl => TextBuffer::move_home,
        KeyCode::Char('e') if ctrl => TextBuffer::move_end,
        KeyCode::Char('b') if alt => TextBuffer::move_word_left,
        KeyCode::Char('f') if alt => TextBuffer::move_word_right,
        _ if ctrl || alt => return None,
        KeyCode::Left if sup => TextBuffer::move_home,
        KeyCode::Right if sup => TextBuffer::move_end,
        _ if sup => return None,
        KeyCode::Left => TextBuffer::move_left,
        KeyCode::Right => TextBuffer::move_right,
        KeyCode::Home => TextBuffer::move_home,
        KeyCode::End => TextBuffer::move_end,
        KeyCode::Up => TextBuffer::move_up,
        KeyCode::Down => TextBuffer::move_down,
        _ => return None,
    })
}
