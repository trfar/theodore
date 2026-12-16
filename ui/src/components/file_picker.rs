use std::mem;
use std::path::Path;
use std::sync::{Arc, LazyLock};
use std::time::Instant;

use crossterm::event::{KeyCode, KeyEvent};
use agent::file_index::MAX_ENTRIES;
use agent::{FILE_MATCH_CONFIG, FileReader, file_haystack_owned, file_index};
use nucleo::pattern::{CaseMatching, Normalization};
use nucleo::{Matcher, Nucleo};
use ratatui::Frame;
use ratatui::layout::{Constraint, Layout, Position, Rect};
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;
use tracing::warn;
use unicode_segmentation::UnicodeSegmentation;
use unicode_width::UnicodeWidthStr;

use crate::animation::spinner_frame;
use crate::components::keybindings::key;
use crate::components::modal::Modal;
use crate::components::scrollbar::render_vertical_scrollbar;
use crate::components::{Overlay, chevron_span, render_field};
use crate::repaint::{Cadence, Dirty};
use crate::text_buffer::TextBuffer;
use crate::theme;

const TITLE: &str = " Files ";
const TITLE_WALKING: &str = " Files (scanning…) ";
const WIDTH_PERCENT: u16 = 60;
const MAX_HEIGHT_PERCENT: u16 = 80;
const SEARCH_ROW: u16 = 1;
const NO_MATCHES: &str = "  No matches";
const LABEL_INDENT: &str = "  ";
/// Not "empty": a directory full of ignored files walks up just as short.
const NOTHING_TO_PICK_MSG: &str = "Nothing to pick in the current directory";
pub(crate) const UNREADABLE_DIR_MSG: &str = "Cannot list the current directory";
const WALKER_CRASHED_MSG: &str = "File scanner crashed";
const PENDING_DEBOUNCE_MS: u128 = 100;
const MAX_MATERIALIZED: u32 = 640;
/// Paths handed to the matcher in one tick. A generation swap starts the
/// cursor over, so without a ceiling one tick on the render thread owns an
/// allocation and a haystack per path in the whole corpus.
const INJECT_BATCH: usize = 2048;

static TITLE_CAPPED: LazyLock<String> =
    LazyLock::new(|| format!(" Files (showing the first {MAX_ENTRIES} entries) "));

/// An empty directory, a fully ignored one and one that could not be opened
/// all look identical from the injector's side, so how the walk ended is what
/// tells them apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Walk {
    Running,
    Listed,
    /// The walk stopped at `MAX_ENTRIES`, so the list is a prefix of the tree
    /// and which prefix differs from one walk to the next.
    Capped,
    Unreadable,
    Crashed,
}

impl Walk {
    /// What to tell the user when the walk is over and the list is still empty.
    /// Total over the state, so no ending can be forgotten.
    fn nothing_found_msg(self) -> Option<&'static str> {
        match self {
            Self::Running => None,
            Self::Listed | Self::Capped => Some(NOTHING_TO_PICK_MSG),
            Self::Unreadable => Some(UNREADABLE_DIR_MSG),
            Self::Crashed => Some(WALKER_CRASHED_MSG),
        }
    }

    fn title(self) -> &'static str {
        match self {
            Self::Running => TITLE_WALKING,
            Self::Capped => &TITLE_CAPPED,
            Self::Listed | Self::Unreadable | Self::Crashed => TITLE,
        }
    }
}

pub enum FilePickerModalAction {
    Consumed,
    Select(String),
    Close,
}

struct Match {
    /// The path exactly as the walk found it. Never read back off the match
    /// column: a haystack holds the first codepoint of each grapheme, so
    /// `src/e\u{301}dit.rs` comes back out of it as `src/edit.rs`, a name the
    /// filesystem that handed us the first one does not have. This is what
    /// Enter inserts and what the editor is asked to open.
    path: String,
    /// The haystack units the query matched: bytes for an ASCII path,
    /// grapheme clusters for any other, which is what
    /// [`agent::byte_highlights`] turns into byte ranges of
    /// [`Self::path`].
    indices: Vec<u32>,
}

struct Session {
    /// Carries the original path as item data, because the matcher column it
    /// is scored through cannot give it back (see [`Match::path`]).
    nucleo: Nucleo<String>,
    matcher: Matcher,
    matches: Vec<Match>,
    total_matches: u32,

    search: TextBuffer,
    selected: usize,
    /// The path the user had selected when a re-walk swapped the list under
    /// them, held until that path turns up in the rebuilt list or the user
    /// picks a row themselves.
    reselect: Option<String>,
    scroll_offset: usize,
    viewport_height: usize,
    inner_area: Rect,

    /// The walk this picker draws. Shared with every other file ranking in
    /// the process, so opening the picker twice walks the tree once, and held
    /// as a reader so closing the picker only stops the walk when nothing
    /// else is reading it.
    index: FileReader,
    /// Entries already handed to the matcher, so a tick only picks up what
    /// the walk added since the last one. Only meaningful against the
    /// generation below: a re-walk replaces the list rather than extending it,
    /// and a cursor into the old one then names different entries.
    injected: usize,
    /// The corpus generation `injected` counts into.
    generation: u64,
    /// Whether the root could be listed at all, asked once when the picker
    /// opened rather than read off a corpus that can be twenty seconds old.
    readable: bool,
    started_at: Instant,

    walk: Walk,
    /// The matcher owes an answer. Nothing delivers it, so `tick` has to look.
    matching: bool,
    visible: bool,
}

pub struct FilePickerModal {
    session: Option<Session>,
}

impl FilePickerModal {
    pub fn new() -> Self {
        Self { session: None }
    }

    pub fn open(&mut self, cwd: &str) {
        self.close();
        let root = Path::new(cwd);
        let index = file_index(root);
        // `Ctrl+S` is the user asking to see the tree as it is now, and the
        // last walk can be twenty seconds old. The fresh walk builds
        // alongside the list the last one left rather than over it, so the
        // rows the picker opens on are the rows it keeps until the whole new
        // tree is ready to take their place in one go.
        index.rescan();
        self.session = Some(session(index.reader(), readable(root)));
    }

    pub fn close(&mut self) {
        self.session = None;
    }

    pub fn is_open(&self) -> bool {
        self.session.is_some()
    }

    pub fn contains(&self, pos: Position) -> bool {
        self.session
            .as_ref()
            .is_some_and(|s| s.visible && s.inner_area.contains(pos))
    }

    pub fn scroll(&mut self, delta: i32) {
        let Some(s) = &mut self.session else { return };
        if delta > 0 {
            move_selection(s, -(delta as isize));
        } else {
            move_selection(s, delta.unsigned_abs() as isize);
        }
    }

    pub fn handle_paste(&mut self, text: &str) {
        let Some(s) = &mut self.session else {
            return;
        };
        s.search.insert_text(text);
        reparse_pattern(s);
    }

    pub fn handle_key(&mut self, key: KeyEvent) -> FilePickerModalAction {
        let Some(s) = &mut self.session else {
            return FilePickerModalAction::Close;
        };

        match key.code {
            KeyCode::Esc => return FilePickerModalAction::Close,
            KeyCode::Enter => {
                if !s.visible {
                    return FilePickerModalAction::Consumed;
                }
                if let Some(m) = s.matches.get(s.selected) {
                    return FilePickerModalAction::Select(m.path.clone());
                }
                return FilePickerModalAction::Close;
            }
            KeyCode::Up => move_selection(s, -1),
            KeyCode::Down => move_selection(s, 1),
            KeyCode::Backspace => {
                s.search.remove_char();
                reparse_pattern(s);
            }
            KeyCode::Left => s.search.move_left(),
            KeyCode::Right => s.search.move_right(),
            KeyCode::Home => s.search.move_home(),
            KeyCode::End => s.search.move_end(),
            _ if key::DELETE_WORD.matches(key) => {
                s.search.remove_word_before_cursor();
                reparse_pattern(s);
            }
            _ if key::SCROLL_HALF_UP.matches(key) => {
                move_selection(s, -((s.viewport_height / 2).max(1) as isize))
            }
            _ if key::SCROLL_HALF_DOWN.matches(key) => {
                move_selection(s, (s.viewport_height / 2).max(1) as isize)
            }
            _ if key::SCROLL_LINE_UP.matches(key) => move_selection(s, -1),
            _ if key::SCROLL_LINE_DOWN.matches(key) => move_selection(s, 1),
            _ if super::is_ctrl(&key) => {}
            KeyCode::Char(c) => {
                s.search.push_char(c);
                reparse_pattern(s);
            }
            _ => {}
        }
        FilePickerModalAction::Consumed
    }

    pub fn cadence(&self) -> Cadence {
        let Some(s) = self.session.as_ref() else {
            return Cadence::IDLE;
        };
        Cadence::any([
            Cadence::when(s.visible && s.walk == Walk::Running, Cadence::SPINNER),
            // Results stream in all through the walk, and the spinner above is
            // already bringing the loop back for them. Once it ends, every
            // keystroke leaves one last answer in flight, and the list sits on
            // the old query until someone looks.
            Cadence::when(s.matching && s.walk != Walk::Running, Cadence::PENDING),
            // A corpus is handed over a batch per tick, so the loop has to
            // come back for the rest of it however quiet everything else is.
            Cadence::when(s.injected < s.index.corpus().len(), Cadence::PENDING),
        ])
    }

    /// Returns the frame owed plus a message to flash if the picker gave up.
    pub fn tick(&mut self) -> (Dirty, Option<String>) {
        let Some(s) = self.session.as_mut() else {
            return (Dirty::NO, None);
        };

        let walked = pull(s);
        let status = s.nucleo.tick(0);
        s.matching = status.running;
        // The title says "scanning…" while walking, so finishing redraws too.
        let mut dirty = Dirty::from(status.changed) | Dirty::from(walked);

        // Counted here rather than off the injector: `injected_items` only
        // grows, so a re-walk that swapped in an empty or unreadable corpus
        // would be masked by whatever the previous one had found.
        let has_files = s.injected > 0;

        // A walk slow enough to cross the debounce is already on screen when it
        // answers, so the close cannot sit behind the visibility gate below.
        if !has_files && let Some(msg) = s.walk.nothing_found_msg() {
            self.session = None;
            return (Dirty::YES, Some(msg.into()));
        }

        if !s.visible && (has_files || s.started_at.elapsed().as_millis() >= PENDING_DEBOUNCE_MS) {
            s.visible = true;
            dirty = Dirty::YES;
        }

        if status.changed {
            refresh_matches(s);
            restore_selection(s);
            clamp_selection(s);
        }

        (dirty, None)
    }

    pub fn view(&mut self, frame: &mut Frame, area: Rect) -> (Rect, Option<Position>) {
        let s = match &mut self.session {
            Some(s) if s.visible => s,
            _ => return (Rect::default(), None),
        };

        let match_count = s.matches.len() as u16;

        let has_query_without_matches = s.matches.is_empty() && !s.search.value().is_empty();
        let max_visible = area.height.saturating_sub(SEARCH_ROW + 2);
        let content_rows = if has_query_without_matches {
            1
        } else {
            match_count.min(max_visible)
        };

        let modal = Modal {
            title: s.walk.title(),
            width_percent: WIDTH_PERCENT,
            min_width: 0,
            max_height_percent: MAX_HEIGHT_PERCENT,
        };
        let (popup, inner) = modal.render(frame, area, content_rows + SEARCH_ROW);
        s.inner_area = inner;
        s.viewport_height = inner.height.saturating_sub(SEARCH_ROW) as usize;
        ensure_visible(s);

        let [list_area, search_area] =
            Layout::vertical([Constraint::Min(1), Constraint::Length(1)]).areas(inner);

        render_list(frame, list_area, s);
        let caret = render_search(frame, search_area, s);

        if match_count > s.viewport_height as u16 {
            render_vertical_scrollbar(
                frame,
                list_area,
                u32::from(match_count),
                s.scroll_offset as u32,
            );
        }

        (popup, caret)
    }
}

impl Overlay for FilePickerModal {
    fn is_prompting(&self) -> bool {
        false
    }

    fn is_open(&self) -> bool {
        self.is_open()
    }

    fn close(&mut self) {
        self.close();
    }

    fn cadence(&self) -> Cadence {
        self.cadence()
    }
}

/// Only the directory itself can say whether an empty walk means "nothing to
/// pick" or "I could not even look", and the answer has to be about now rather
/// than about whenever the last walk happened to end.
fn readable(root: &Path) -> bool {
    match root.read_dir() {
        Ok(_) => true,
        Err(e) => {
            warn!("{UNREADABLE_DIR_MSG}: {}: {e}", root.display());
            false
        }
    }
}

/// A picker over {index}, hidden until the walk has something to show.
fn session(index: FileReader, readable: bool) -> Session {
    let notify = Arc::new(|| {});
    Session {
        nucleo: Nucleo::new(FILE_MATCH_CONFIG, notify, None, 1),
        matcher: Matcher::new(FILE_MATCH_CONFIG),
        matches: Vec::new(),
        total_matches: 0,
        search: TextBuffer::new(String::new()),
        selected: 0,
        reselect: None,
        scroll_offset: 0,
        viewport_height: 0,
        inner_area: Rect::default(),
        index,
        injected: 0,
        generation: 0,
        readable,
        started_at: Instant::now(),
        walk: Walk::Running,
        matching: false,
        visible: false,
    }
}

/// Hands the matcher whatever the shared walk has found since the last tick.
/// Returns whether that changed anything worth a frame, which for a walk
/// still running is the spinner and the title tracking it.
///
/// A re-walk replaces the list in an order no previous walk can predict, so a
/// cursor carried across that swap pushes an arbitrary suffix of the new list
/// on top of the old one. The matcher cannot take an item back, so a new
/// generation has to start the matcher over.
fn pull(s: &mut Session) -> bool {
    let corpus = s.index.corpus();
    // Two halves of one question: a walk is still owed this picker a list,
    // which is what `Ctrl+S` and a tool writing a file both leave behind, or
    // one is filling the list right now. Asking first is the point: a walk
    // another reader cancelled a moment before this picker opened, and a walk
    // the host had no slot to start, are both walks that happen only because
    // the reader waiting for one says so. A list that has landed and has not
    // been marked stale since answers no and starts nothing.
    let owed = s.index.scanning() || !corpus.complete;
    if corpus.generation() != s.generation {
        // The path on the selected row has to come back by name: the new list
        // is a different list, re-ranked and re-numbered, so row N of it is a
        // different file. Row 0 included, because with an empty query it is
        // whatever the fresh walk happened to reach first, and it is the row
        // the user reads and the row Enter takes without arrowing at all.
        s.reselect = s.matches.get(s.selected).map(|m| m.path.clone());
        // Not `restart(true)`: that empties the snapshot there and then, and
        // the list would collapse to nothing and grow back a batch a tick
        // while the user is looking at it. The rows on show stay the old
        // ones until the new match run has an answer to put in their place.
        s.nucleo.restart(false);
        s.generation = corpus.generation();
        s.injected = 0;
    }
    let injector = s.nucleo.injector();
    let mut pushed = 0;
    // A batch per tick. A swap starts the cursor over, and a whole corpus
    // pushed in one tick is up to `MAX_ENTRIES` owned paths and haystacks
    // built on the render thread.
    for path in corpus.tail(s.injected).take(INJECT_BATCH) {
        // Built where `project.fs.fuzzy_files` builds its own, because a
        // haystack of different units is a different score and a different
        // order for the same path over the same corpus.
        injector.push(path.to_owned(), |path, cols| {
            cols[0] = file_haystack_owned(path)
        });
        pushed += 1;
    }
    s.injected += pushed;
    // Handing the corpus over is part of the scan as far as the user is
    // concerned: a path the matcher has not been told about yet cannot match,
    // and a title that says the scan is done over a list reading "No matches"
    // is a lie they act on. Read after the injection above, so the tick that
    // hands over the last batch is the tick the title settles on.
    let walk = match (owed || s.injected < corpus.len(), corpus.crashed) {
        (true, _) => Walk::Running,
        // Ahead of a crash: a dead re-walk keeps the capped list it had.
        (false, _) if corpus.truncated => Walk::Capped,
        (false, true) => Walk::Crashed,
        (false, false) if s.readable => Walk::Listed,
        (false, false) => Walk::Unreadable,
    };
    let moved = mem::replace(&mut s.walk, walk) != walk;
    moved || pushed > 0
}

fn reparse_pattern(s: &mut Session) {
    let query = s.search.value();
    s.nucleo
        .pattern
        .reparse(0, query, CaseMatching::Smart, Normalization::Smart, false);
    s.selected = 0;
    s.scroll_offset = 0;
    s.reselect = None;
}

fn refresh_matches(s: &mut Session) {
    let snapshot = s.nucleo.snapshot();
    s.total_matches = snapshot.matched_item_count();
    let count = s.total_matches.min(MAX_MATERIALIZED);

    s.matches.clear();

    let pattern = snapshot.pattern();
    let has_pattern = !pattern.column_pattern(0).atoms.is_empty();
    let mut indices_buf = Vec::new();

    for item in snapshot.matched_items(0..count) {
        let indices = if has_pattern {
            indices_buf.clear();
            pattern.column_pattern(0).indices(
                item.matcher_columns[0].slice(..),
                &mut s.matcher,
                &mut indices_buf,
            );
            mem::take(&mut indices_buf)
        } else {
            Vec::new()
        };

        s.matches.push(Match {
            path: item.data.clone(),
            indices,
        });
    }
}

/// Puts the selection back on the path a generation swap took it off, once
/// the rebuilt list has that path again. By name rather than by index: the
/// new list is a different list, and row N of it is a different file.
fn restore_selection(s: &mut Session) {
    let Some(path) = s.reselect.take() else {
        return;
    };
    let Some(at) = s.matches.iter().position(|m| m.path == path) else {
        s.reselect = Some(path);
        return;
    };
    s.selected = at;
    ensure_visible(s);
}

fn move_selection(s: &mut Session, delta: isize) {
    if s.matches.is_empty() {
        return;
    }
    // The user moving is the user choosing, which outranks a row a swap was
    // still trying to get back to.
    s.reselect = None;
    let new = (s.selected as isize + delta).clamp(0, s.matches.len() as isize - 1);
    s.selected = new as usize;
    ensure_visible(s);
}

fn clamp_selection(s: &mut Session) {
    if s.matches.is_empty() {
        s.selected = 0;
        s.scroll_offset = 0;
    } else {
        s.selected = s.selected.min(s.matches.len() - 1);
        ensure_visible(s);
    }
}

fn ensure_visible(s: &mut Session) {
    let len = s.matches.len();
    if len > s.viewport_height {
        s.scroll_offset = s.scroll_offset.min(len - s.viewport_height);
    } else {
        s.scroll_offset = 0;
    }

    if s.selected < s.scroll_offset {
        s.scroll_offset = s.selected;
    } else if s.selected >= s.scroll_offset + s.viewport_height {
        s.scroll_offset = s.selected + 1 - s.viewport_height;
    }
}

fn render_list(frame: &mut Frame, area: Rect, s: &Session) {
    let t = theme::current();

    if s.matches.is_empty() {
        if !s.search.value().is_empty() {
            frame.render_widget(
                Paragraph::new(vec![Line::from(Span::styled(NO_MATCHES, t.item_desc))]),
                area,
            );
        }
        return;
    }

    let more = s.total_matches > MAX_MATERIALIZED;
    let at_bottom = s.scroll_offset + s.viewport_height >= s.matches.len();
    let hint_row = usize::from(more && at_bottom);
    // A viewport one row tall spends it all on the hint, and `end` below would
    // then slice backwards from `scroll_offset`.
    let visible_rows = s.viewport_height.saturating_sub(hint_row);

    let max_label_width = area.width.saturating_sub(LABEL_INDENT.len() as u16) as usize;
    let end = (s.scroll_offset + visible_rows).min(s.matches.len());

    let mut lines: Vec<Line> = s.matches[s.scroll_offset..end]
        .iter()
        .enumerate()
        .map(|(i, m)| {
            let selected = s.scroll_offset + i == s.selected;
            build_highlighted_line(&m.path, &m.indices, max_label_width, selected, &t)
        })
        .collect();

    if hint_row > 0 {
        let n = s.total_matches - MAX_MATERIALIZED;
        lines.push(Line::from(Span::styled(
            format!("{LABEL_INDENT}+{n} more files (not shown)"),
            t.item_desc,
        )));
    }

    frame.render_widget(Paragraph::new(lines), area);
}

fn render_search(frame: &mut Frame, area: Rect, s: &Session) -> Option<Position> {
    let t = theme::current();
    let mut prefix = vec![chevron_span()];
    if s.walk == Walk::Running {
        let ch = spinner_frame(s.started_at.elapsed().as_millis());
        prefix.push(Span::styled(format!("{ch} "), t.item_desc));
    }
    render_field(
        frame,
        area,
        prefix,
        s.search.value(),
        s.search.cursor_byte(),
        t.cursor,
    )
}

fn build_highlighted_line<'a>(
    text: &str,
    indices: &[u32],
    max_width: usize,
    selected: bool,
    t: &'a theme::Theme,
) -> Line<'a> {
    let (base, highlight) = match selected {
        true => (t.item_selected, t.item_match_selected),
        false => (t.item, t.item_match),
    };

    let mut spans = vec![Span::styled(LABEL_INDENT, base)];
    let mut in_match = false;
    let mut run = String::new();
    let mut width = 0usize;

    // By grapheme rather than by char, because that is what {indices} counts
    // for a path that is not ASCII. Stepping per char would slide every
    // highlight one place right of the mark it belongs to for each combining
    // mark before it, and could cut a cluster in half.
    for (i, unit) in text.graphemes(true).enumerate() {
        let unit_width = unit.width();
        if width + unit_width > max_width {
            break;
        }
        width += unit_width;

        let is_match = indices.binary_search(&(i as u32)).is_ok();
        if is_match != in_match && !run.is_empty() {
            spans.push(Span::styled(
                mem::take(&mut run),
                if in_match { highlight } else { base },
            ));
        }
        in_match = is_match;
        run.push_str(unit);
    }

    if !run.is_empty() {
        spans.push(Span::styled(run, if in_match { highlight } else { base }));
    }

    Line::from(spans)
}
