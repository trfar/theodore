use std::sync::Arc;

use crossterm::event::KeyEvent;
use agent::{BufWatch, SharedBuf, SnapshotLine, SpanStyle};
use lua::{Anchor, Axis, Border, FloatConfig, Key, Split, TitlePos, WinCommand, WinEvent};
use ratatui::Frame;
use ratatui::layout::{HorizontalAlignment, Position, Rect};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, BorderType, Clear, Paragraph};
use tokio::sync::mpsc::UnboundedReceiver;
use tokio::sync::mpsc::UnboundedSender;
use tokio::sync::mpsc::error::TryRecvError;
use unicode_width::UnicodeWidthStr;

use crate::animation::{animation_elapsed_ms, spinner_str};
use crate::components::split_layout::SplitReq;
use crate::components::{
    Caret, Overlay, hint_footer, painted_caret, painted_width,
    scrollbar::render_vertical_scrollbar,
    tool_display::{SPINNER_STYLE_NAME, SPINNER_STYLE_PREFIX, resolve_span_style},
};
use crate::repaint::{Cadence, Dirty};
use crate::theme;

/// Blank rows kept between two windows of the same stack.
const STACK_GAP: u16 = 1;
/// Cells a border takes from a row, one at each end.
const BORDER_CELLS: u16 = 2;
/// Plugins paint their caret with this span style.
pub(crate) const CURSOR_STYLE_NAME: &str = "cursor";

/// A top band, a bottom band, and the scrollable middle. When the window is too
/// short for both bands the bottom wins, so footers like keybind hints survive
/// even when the header gets squeezed out.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct Layout {
    reserved_top: usize,
    reserved_bot: usize,
    scrollable: usize,
}

impl Layout {
    fn new(reserved_top: usize, reserved_bottom: usize, line_count: usize) -> Self {
        let reserved_bot = reserved_bottom.min(line_count);
        let reserved_top = reserved_top.min(line_count - reserved_bot);
        Self {
            reserved_top,
            reserved_bot,
            scrollable: line_count - reserved_top - reserved_bot,
        }
    }

    fn max_offset(self, viewport_h: u16) -> usize {
        self.scrollable.saturating_sub(viewport_h as usize)
    }
}

/// A floating window managed by lua.
///
/// Every public method leaves these promises intact:
///
/// 1. `cursor` stays in bounds while `cached_lines` is non-empty.
/// 2. `scroll_offset` stays at or below `layout().max_offset(viewport_h)`.
/// 3. [`set_cursor`] and [`bring_cursor_into_view`] place the cursor inside
///    the visible band whenever there is anything to scroll.
/// 4. [`refresh_layout`] only ever clamps the offset down to fit. It never
///    drags it back toward the cursor, which is the bug that ate wheel input
///    on every frame.
struct FloatWindow {
    id: u32,
    buf: BufWatch,
    config: FloatConfig,
    scroll_offset: usize,
    cached_lines: Arc<Vec<SnapshotLine>>,
    /// Locked at the last render. Only [`refresh_layout`] writes here, so
    /// scroll math stays consistent between frames.
    viewport_h: u16,
    last_content: Rect,
    cursor: usize,
    visible: bool,
    /// Whether the window asked for focus when it opened. A window that did
    /// not is never handed focus later either: it is up while the user types
    /// somewhere else, and focusing it would turn it into a key sink.
    opened_focused: bool,
    /// Set by [`render_window`] while the frame paints this window into a
    /// rect with cells in it, and moved to `on_screen` when the frame ends.
    painting: bool,
    /// Whether the last frame really put this window on screen, `None` until
    /// a frame has ended since it opened or was last shown. `visible` is the
    /// plugin's own switch and says nothing about geometry: a plugin-supplied
    /// width or height of zero paints nothing, and a claim on a window nobody
    /// can see is a key taken from the user with no footer to tell them where
    /// it went.
    on_screen: Option<bool>,
    event_tx: UnboundedSender<WinEvent>,
    cmd_rx: UnboundedReceiver<WinCommand>,
}

impl FloatWindow {
    fn needs_input(&self) -> bool {
        self.visible && self.config.needs_input
    }

    fn layout(&self) -> Layout {
        Layout::new(
            self.config.reserved_top,
            self.config.reserved_bottom,
            self.cached_lines.len(),
        )
    }

    /// Positive `delta` scrolls up (closer to the top of the buffer, smaller
    /// `scroll_offset`), negative scrolls down. The cursor is left alone on
    /// purpose so the user can scroll past it and scroll back.
    fn scroll_by(&mut self, delta: i32) {
        let max_offset = self.layout().max_offset(self.viewport_h);
        if delta >= 0 {
            self.scroll_offset = self.scroll_offset.saturating_sub(delta as usize);
        } else {
            self.scroll_offset =
                (self.scroll_offset + delta.unsigned_abs() as usize).min(max_offset);
        }
    }

    fn set_cursor(&mut self, row: usize) {
        self.cursor = row;
        self.bring_cursor_into_view();
    }

    /// Called once per frame from the render path. Only shrinks the offset
    /// when it falls off the end, never nudges it toward the cursor. That
    /// restraint is what keeps mouse wheel scroll from snapping back.
    fn refresh_layout(&mut self, viewport_h: u16) -> Layout {
        self.viewport_h = viewport_h;
        let layout = self.layout();
        let max_offset = layout.max_offset(viewport_h);
        if self.scroll_offset > max_offset {
            self.scroll_offset = max_offset;
        }
        layout
    }

    /// Pulls the cursor into the scrollable band and then slides the offset
    /// to follow it. Use this after the cursor moves or the buffer changes,
    /// never on a plain redraw.
    fn bring_cursor_into_view(&mut self) {
        let layout = self.layout();
        let effective_cursor = self.cursor.saturating_sub(layout.reserved_top);
        let clamped = effective_cursor.min(layout.scrollable.saturating_sub(1));
        self.cursor = clamped + layout.reserved_top;
        self.scroll_offset = adjust_scroll(
            clamped,
            self.scroll_offset,
            layout.scrollable,
            self.viewport_h,
        );
    }
}

pub(crate) struct FloatManager {
    windows: Vec<FloatWindow>,
    focused_id: Option<u32>,
    focused_rect: Option<Rect>,
    /// Where the focused window painted its caret on the last frame.
    focused_caret: Option<Position>,
    /// This frame's, swapped in by [`Self::view`] the way `painting` becomes
    /// `on_screen`, so a window that stops painting a caret leaves none behind.
    painting_caret: Option<Position>,
    next_id: u32,
    /// How many times a window started waiting on the user, by opening,
    /// showing or being reconfigured to need input.
    prompts_opened: u64,
}

impl FloatManager {
    pub fn new() -> Self {
        Self {
            windows: Vec::new(),
            focused_id: None,
            focused_rect: None,
            focused_caret: None,
            painting_caret: None,
            next_id: 0,
            prompts_opened: 0,
        }
    }

    pub fn prompts_opened(&self) -> u64 {
        self.prompts_opened
    }

    pub fn focused_id(&self) -> Option<u32> {
        self.focused_id
    }

    pub fn focused_caret(&self) -> Option<Position> {
        self.focused_caret
    }

    /// The windows this frame lays out. A hidden one takes no cells and is
    /// never painted, so `on_screen` clears at the end of the frame and its
    /// keys stop being claimed too.
    ///
    /// Commands, ticks and events do not go through here. A plugin can keep
    /// working on a window nobody can see.
    ///
    /// Every layout pass should use this. When each pass checked `visible` on
    /// its own, two of them forgot and a hidden split kept its cells.
    fn laid_out(&self) -> impl Iterator<Item = (usize, &FloatWindow)> {
        self.windows.iter().enumerate().filter(|(_, w)| w.visible)
    }

    fn split_window_idx(&self, dir: Split) -> Option<usize> {
        self.laid_out()
            .find(|(_, w)| w.config.split == dir)
            .map(|(i, _)| i)
    }

    /// The one path windows take to leave the manager. Routing every removal
    /// here is what keeps the close event, the window list, and `focused_id`
    /// from ever drifting apart.
    ///
    /// Focus given up by a closing window goes to the topmost window that
    /// asked for focus when it opened, and to nothing if there is none. A
    /// window opened `focus = false` is up while the user works somewhere
    /// else: handing it the keyboard would turn a popup that takes five keys
    /// into one that takes every key and drops the rest.
    fn remove_windows(&mut self, should_remove: impl Fn(&FloatWindow) -> bool) {
        let focus_lost = self
            .focused_id
            .and_then(|fid| self.windows.iter().find(|w| w.id == fid))
            .is_some_and(&should_remove);

        self.windows.retain(|w| {
            let remove = should_remove(w);
            if remove {
                let _ = w.event_tx.send(WinEvent::Close);
            }
            !remove
        });

        if focus_lost {
            self.focused_id = self
                .windows
                .iter()
                .rev()
                .find(|w| w.opened_focused && w.config.split != Split::Panel)
                .map(|w| w.id);
            self.focused_rect = None;
        }
    }

    pub fn open(
        &mut self,
        buf: Arc<SharedBuf>,
        config: FloatConfig,
        focus: bool,
        event_tx: UnboundedSender<WinEvent>,
        cmd_rx: UnboundedReceiver<WinCommand>,
    ) {
        let mut buf = BufWatch::new(buf);
        let cached_lines = buf
            .changed()
            .map(|snapshot| snapshot.lines)
            .unwrap_or_default();
        let id = self.next_id;
        self.next_id += 1;

        // One split per direction, so evicting the old same-direction window
        // goes through the same removal path that guarantees it hears its close.
        if config.split != Split::None && config.split != Split::Panel {
            let dir = config.split;
            self.remove_windows(|w| w.config.split == dir);
        }

        let visible = config.visible;
        let win = FloatWindow {
            id,
            buf,
            config,
            scroll_offset: 0,
            cached_lines,
            viewport_h: 1,
            last_content: Rect::default(),
            cursor: 0,
            visible,
            opened_focused: focus,
            painting: false,
            on_screen: None,
            event_tx,
            cmd_rx,
        };
        self.prompts_opened += u64::from(win.needs_input());

        self.windows.push(win);
        self.windows.sort_by_key(|w| w.config.zindex);

        if focus {
            self.focused_id = Some(id);
        }
    }

    /// Runs for backgrounded sessions too, or a plugin writing to a window
    /// nobody is looking at would lose its output.
    pub fn tick(&mut self) -> Dirty {
        let mut dirty = Dirty::NO;
        for win in &mut self.windows {
            if let Some(snapshot) = win.buf.changed() {
                win.cached_lines = snapshot.lines;
                win.bring_cursor_into_view();
                dirty = Dirty::YES;
            }
        }
        dirty | self.drain_commands()
    }

    /// Applies what the plugins asked of their windows since the last look and
    /// removes the ones that asked to close.
    ///
    /// Run before key dispatch as well as on tick: a plugin closes its window
    /// on the Lua thread, and until that command is drained the window is
    /// still here, still claiming its keys, and the next key would be taken
    /// from the user by a window that is on its way out and hands it to a loop
    /// that has already stopped reading. A key handler's done report and its
    /// `ev.fallback()` drain too, since nothing orders them with the window's
    /// own channel.
    ///
    /// A patch that carried a `zindex` re-sorts the list, because z-order is
    /// what decides both who is drawn in front and who answers a claimed key:
    /// a window raised over another and left where it was opened would be drawn
    /// in front while the one underneath went on taking the key. The sort is
    /// stable, so windows sharing a `zindex` keep open order.
    pub fn drain_commands(&mut self) -> Dirty {
        let mut closed_ids = Vec::new();
        let mut dirty = Dirty::NO;
        let mut restack = false;

        for win in &mut self.windows {
            let needed_input = win.needs_input();
            loop {
                match win.cmd_rx.try_recv() {
                    Ok(WinCommand::SetConfig(patch)) => {
                        restack |= patch.zindex.is_some();
                        win.config.apply_patch(patch);
                    }
                    Ok(WinCommand::SetCursor(row)) => {
                        win.set_cursor(row);
                    }
                    Ok(WinCommand::SetVisible(v)) => {
                        if v && !win.visible {
                            win.on_screen = None;
                        }
                        win.visible = v;
                    }
                    Ok(WinCommand::Close) | Err(TryRecvError::Disconnected) => {
                        closed_ids.push(win.id);
                        break;
                    }
                    Err(TryRecvError::Empty) => break,
                }
                dirty = Dirty::YES;
            }
            self.prompts_opened += u64::from(!needed_input && win.needs_input());
        }

        if restack {
            self.windows.sort_by_key(|w| w.config.zindex);
        }

        if !closed_ids.is_empty() {
            self.remove_windows(|w| closed_ids.contains(&w.id));
            dirty = Dirty::YES;
        }
        dirty
    }

    /// Float snapshots bake spinner spans at render time, so an open float has
    /// to keep painting for plugin spinners to turn.
    pub fn cadence(&self) -> Cadence {
        Cadence::when(self.is_open(), Cadence::SPINNER)
    }

    /// Whether a window on screen is waiting on the user. It checks `visible`
    /// itself instead of using [`Self::laid_out`], because this is about who
    /// can answer, not about layout. Nobody can answer a window they cannot see.
    pub fn needs_input(&self) -> bool {
        self.windows.iter().any(FloatWindow::needs_input)
    }

    /// The focused window is handed every key the app routes to it: it is the
    /// thing the user is looking at and typing into. The app decides which
    /// overlays answer first: an alert always does, the bottom panel prompts
    /// do for a focused split, and a permission prompt keeps `<C-c>` even
    /// under a focused float.
    ///
    /// A press no notation names, like `Super+Enter`, is still spent here with
    /// nothing sent. Letting it through would run a built-in binding on the
    /// chat hidden behind the window.
    pub fn handle_focused_key(&self, key: KeyEvent) -> bool {
        let Some(win) = self.focused() else {
            return false;
        };
        if let Some(key) = Key::from_event(key) {
            send_key(win, key);
        }
        true
    }

    fn focused(&self) -> Option<&FloatWindow> {
        let fid = self.focused_id?;
        self.windows.iter().find(|w| w.id == fid)
    }

    /// Whether the focused window is visible and the last frame painted it,
    /// or no frame has had the chance to yet. `win:hide()` and
    /// `visible = false` keep the focus, so focus alone would let a window
    /// nobody can see eat the keys meant for a prompt on screen.
    pub fn focused_on_screen(&self) -> bool {
        self.focused()
            .is_some_and(|w| w.visible && w.on_screen != Some(false))
    }

    pub fn focused_buf(&self) -> Option<Arc<SharedBuf>> {
        self.focused().map(|w| Arc::clone(w.buf.buf()))
    }

    /// Front first, so a popup opened over another popup gets the key.
    /// `windows` is sorted by `zindex`, which is why this walks it backwards.
    ///
    /// Being on screen is the whole gate, and it means the last frame painted
    /// this window into a rect with cells in it. A window sized to nothing, one
    /// that has not painted yet and a float the plugin hid all paint nothing,
    /// so none of them takes a key. Otherwise a window nobody can see would
    /// hold keys for the rest of the run while drawing no footer to say so.
    pub fn on_screen_bufs(&mut self) -> Vec<(u32, Arc<SharedBuf>)> {
        // The frame this key was pressed in repaints whatever this drops, so
        // the debt is already owed and there is nothing to report.
        let _ = self.drain_commands();
        self.windows
            .iter()
            .rev()
            .filter(|w| w.on_screen == Some(true))
            .map(|w| (w.id, Arc::clone(w.buf.buf())))
            .collect()
    }

    /// Hands {key} to window {id} if it declared it in its `keys` at open. A
    /// claimed key is consumed here and never also reaches the chat input
    /// under it, a global binding, or a built-in key.
    ///
    /// Nothing has to be released. The claim list lives on the window, so it
    /// goes when the window does, through the one removal path, and a list can
    /// never outlive what the user can see.
    pub fn take_claimed(&self, id: u32, key: Key) -> bool {
        let Some(win) = self
            .windows
            .iter()
            .find(|w| w.id == id && w.config.keys.contains(&key))
        else {
            return false;
        };
        send_key(win, key);
        true
    }

    pub fn handle_paste(&self, text: &str) -> bool {
        let Some(win) = self.focused() else {
            return false;
        };
        let _ = win.event_tx.send(WinEvent::Paste {
            text: text.to_owned(),
        });
        true
    }

    /// A stacked window sits below (or above, for the south anchors and a
    /// caret the host placed above) every stacked window laid out before it in
    /// the same corner, so its offset can only be known here, where the whole
    /// list is in scope. Recomputing it each frame is what makes survivors
    /// close the hole left by a window that went away, with nothing to keep
    /// in sync.
    ///
    /// The rows summed are the ones each earlier window really takes: a caret
    /// anchor trims its height to the side it landed on, and summing the
    /// request would leave a gap as tall as the rows that were cut.
    fn stack_offset(&self, idx: usize, area: Rect, caret: Option<Position>) -> u16 {
        let win = &self.windows[idx];
        if !stacks(win) {
            return 0;
        }
        self.laid_out()
            .map(|(_, w)| w)
            .filter(|w| stacks(w) && w.config.anchor == win.config.anchor && w.id < win.id)
            .fold(0, |acc, w| {
                acc.saturating_add(effective_height(&w.config, area, caret))
                    .saturating_add(STACK_GAP)
            })
    }

    /// {caret} is the cell the frame being painted put the chat input caret
    /// on, so an [`Anchor::InputCaret`] window follows it through wraps and
    /// resizes with nobody re-placing it.
    ///
    /// The last float pass of the frame, so it is also where the frame's
    /// painting is settled: the splits and panels drawn earlier have already
    /// marked themselves, and what every window did this frame becomes what it
    /// did on the last one, which is what a claim is weighed against.
    pub fn view(&mut self, frame: &mut Frame, area: Rect, caret: Option<Position>) -> Rect {
        let floats: Vec<usize> = self
            .laid_out()
            .filter(|(_, w)| w.config.split == Split::None)
            .map(|(i, _)| i)
            .collect();
        let mut union = Rect::default();

        for idx in floats {
            let popup = resolve_rect(
                &self.windows[idx].config,
                area,
                self.stack_offset(idx, area, caret),
                caret,
            );
            if popup.width == 0 || popup.height == 0 {
                continue;
            }
            self.render_window(frame, idx, popup);
            union = union_rect(union, popup);
        }

        for win in &mut self.windows {
            win.on_screen = Some(std::mem::take(&mut win.painting));
        }
        self.focused_caret = std::mem::take(&mut self.painting_caret);

        union
    }

    /// Turns each split this frame lays out into a cell count. `carve` then
    /// clamps that against the chat minimum.
    pub fn split_reqs(&self, area: Rect) -> Vec<SplitReq> {
        self.laid_out()
            .filter_map(|(_, w)| {
                let split = w.config.split;
                let edge = split.edge()?;
                let extent = match edge.axis {
                    Axis::Vertical => w.config.height.resolve(area.height),
                    Axis::Horizontal => w.config.width.resolve(area.width),
                };
                Some(SplitReq { split, extent })
            })
            .collect()
    }

    /// The layout owns the geometry; we only fill the rect it carved.
    /// render_window records focused_rect for the focused window alone, so a
    /// mouse click never lands on an unfocused split.
    pub fn view_split(&mut self, frame: &mut Frame, dir: Split, rect: Rect) {
        let Some(idx) = self.split_window_idx(dir) else {
            return;
        };
        if rect.width == 0 || rect.height == 0 {
            return;
        }
        self.render_window(frame, idx, rect);
    }

    pub fn panel_reqs(&self) -> Vec<(usize, u16)> {
        let mut reqs: Vec<(usize, u16)> = self
            .laid_out()
            .filter(|(_, w)| w.config.split == Split::Panel)
            .map(|(i, w)| (i, w.config.height.resolve(100)))
            .collect();
        reqs.sort_by_key(|(i, _)| self.windows[*i].config.order);
        reqs
    }

    pub fn view_panel(&mut self, frame: &mut Frame, idx: usize, rect: Rect) {
        if rect.width == 0 || rect.height == 0 {
            return;
        }
        self.render_window(frame, idx, rect);
    }

    /// Every caller resolves {popup} first and skips a window it left with no
    /// cells, so reaching here is what puts a window on screen this frame.
    fn render_window(&mut self, frame: &mut Frame, idx: usize, popup: Rect) {
        let t = theme::current();
        let win = &mut self.windows[idx];
        win.painting = true;

        frame.render_widget(Clear, popup);

        let border_type = match win.config.border {
            Border::None => None,
            Border::Single => Some(BorderType::Plain),
            Border::Double => Some(BorderType::Double),
            Border::Rounded => Some(BorderType::Rounded),
        };

        let block = if let Some(bt) = border_type {
            let mut b = Block::bordered()
                .border_type(bt)
                .border_style(t.panel_border)
                .style(ratatui::style::Style::new().bg(t.background));

            if !win.config.title.is_empty() {
                let alignment = match win.config.title_pos {
                    TitlePos::Left => HorizontalAlignment::Left,
                    TitlePos::Center => HorizontalAlignment::Center,
                    TitlePos::Right => HorizontalAlignment::Right,
                };
                b = b
                    .title(win.config.title.as_str())
                    .title_alignment(alignment)
                    .title_style(t.panel_title);
            }
            if !win.config.footer.is_empty() {
                b = b.title_bottom(hint_footer(&win.config.footer));
            }
            b
        } else {
            Block::new().style(ratatui::style::Style::new().bg(t.background))
        };

        let inner = block.inner(popup);
        frame.render_widget(block, popup);

        let content_area = inner;

        if win.last_content != content_area {
            let _ = win.event_tx.send(WinEvent::Resize {
                width: content_area.width,
                height: content_area.height,
            });
            win.last_content = content_area;
        }

        let layout = win.layout();
        let reserved_top_h = layout.reserved_top as u16;
        let reserved_bot_h = layout.reserved_bot as u16;
        let chrome_h = reserved_top_h + reserved_bot_h;

        let (pinned_top_area, scroll_area, pinned_bot_area) =
            if chrome_h > 0 && content_area.height > chrome_h {
                let top_area = (layout.reserved_top > 0).then_some(Rect {
                    x: content_area.x,
                    y: content_area.y,
                    width: content_area.width,
                    height: reserved_top_h,
                });
                let sa = Rect {
                    x: content_area.x,
                    y: content_area.y + reserved_top_h,
                    width: content_area.width,
                    height: content_area.height - chrome_h,
                };
                let bot_area = (layout.reserved_bot > 0).then_some(Rect {
                    x: content_area.x,
                    y: sa.y + sa.height,
                    width: content_area.width,
                    height: reserved_bot_h,
                });
                (top_area, sa, bot_area)
            } else {
                (None, content_area, None)
            };

        win.refresh_layout(scroll_area.height);
        let top = layout.reserved_top;
        let scrollable = layout.scrollable;

        let vh = win.viewport_h as usize;
        let end = (top + win.scroll_offset + vh).min(top + scrollable);
        let visible = &win.cached_lines[top + win.scroll_offset..end];

        let lines: Vec<Line<'_>> = visible
            .iter()
            .enumerate()
            .map(|(i, sline)| {
                let mut line = snapshot_to_line(sline);
                if win.config.cursor_line && top + win.scroll_offset + i == win.cursor {
                    line = line.style(t.item_selected);
                }
                line
            })
            .collect();

        let focused = Some(win.id) == self.focused_id;
        let spot_of = |snapshot: &[SnapshotLine], lines: &[Line<'_>], area| {
            focused.then(|| caret_spot(snapshot, lines, area)).flatten()
        };
        let scroll_spot = spot_of(visible, &lines, scroll_area);
        frame.render_widget(Paragraph::new(lines), scroll_area);

        let mut top_spot = None;
        if let Some(pa) = pinned_top_area {
            let snapshot = &win.cached_lines[..top];
            let pinned: Vec<Line<'_>> = snapshot.iter().map(snapshot_to_line).collect();
            top_spot = spot_of(snapshot, &pinned, pa);
            frame.render_widget(Paragraph::new(pinned), pa);
        }

        let mut bottom_spot = None;
        if let Some(pa) = pinned_bot_area {
            let snapshot = &win.cached_lines[top + scrollable..];
            let pinned: Vec<Line<'_>> = snapshot.iter().map(snapshot_to_line).collect();
            bottom_spot = spot_of(snapshot, &pinned, pa);
            frame.render_widget(Paragraph::new(pinned), pa);
        }

        if scrollable as u16 > win.viewport_h {
            render_vertical_scrollbar(
                frame,
                scroll_area,
                scrollable as u32,
                win.scroll_offset as u32,
            );
        }

        if focused {
            self.focused_rect = Some(popup);
            self.painting_caret = top_spot.or(scroll_spot).or(bottom_spot).and_then(|spot| {
                painted_caret(frame.buffer_mut(), spot.area, &spot.caret, spot.row)
            });
        }
    }

    pub fn contains(&self, pos: ratatui::layout::Position) -> bool {
        self.focused_rect.is_some_and(|r| r.contains(pos))
    }

    pub fn scroll(&mut self, delta: i32) {
        let Some(fid) = self.focused_id else {
            return;
        };
        let Some(win) = self.windows.iter_mut().find(|w| w.id == fid) else {
            return;
        };
        win.scroll_by(delta);
    }

    pub fn is_open(&self) -> bool {
        !self.windows.is_empty()
    }

    pub fn close_all(&mut self) {
        self.remove_windows(|_| true);
    }
}

fn send_key(win: &FloatWindow, key: Key) {
    let _ = win.event_tx.send(WinEvent::Key { key });
}

fn stacks(win: &FloatWindow) -> bool {
    win.config.stack && win.config.split == Split::None
}

/// Sits a window of {w} by {h} on the caret cell, and reports whether it
/// landed above the caret.
///
/// The roomier side of the caret wins: a caret near the top of the screen has
/// two rows above it and the whole transcript below. The height is trimmed to
/// that side, and the column pulled left far enough that the whole width lands
/// on screen.
///
/// A stack of these windows grows along the side reported, away from the
/// caret, so the second window clears the first instead of landing back on the
/// input box both were placed off.
fn caret_rect(caret: Position, w: u16, h: u16, area: Rect) -> (Rect, bool) {
    let above = caret.y.saturating_sub(area.y);
    let below = (area.y + area.height).saturating_sub(caret.y + 1);
    let height = h.min(above.max(below));
    let sits_above = above >= below;
    let y = if sits_above {
        caret.y - height
    } else {
        caret.y + 1
    };
    let x = caret.x.clamp(area.x, area.x + area.width - w);
    (Rect::new(x, y, w, height), sits_above)
}

/// The rows {config} really takes on this frame, which is its request for
/// every anchor but [`Anchor::InputCaret`]: that one is trimmed to the side
/// of the caret it sits on.
fn effective_height(config: &FloatConfig, area: Rect, caret: Option<Position>) -> u16 {
    let h = config.height.resolve(area.height).min(area.height);
    match caret {
        Some(caret) if config.anchor == Anchor::InputCaret => {
            caret_rect(caret, float_width(config, area), h, area)
                .0
                .height
        }
        _ => h,
    }
}

/// Widened to fit the title and footer. The footer is often the only place a
/// popup lists its keys, and a key cut off there is one the user never learns.
/// Doing it here also spares every plugin from measuring our footer layout.
fn float_width(config: &FloatConfig, area: Rect) -> u16 {
    config
        .width
        .resolve(area.width)
        .max(chrome_width(config))
        .min(area.width)
}

/// Title and footer are drawn on the border, so a borderless window has none.
fn chrome_width(config: &FloatConfig) -> u16 {
    if config.border == Border::None {
        return 0;
    }
    let footer = match config.footer.is_empty() {
        true => 0,
        false => hint_footer(&config.footer).width(),
    };
    let widest = config.title.as_str().width().max(footer);
    u16::try_from(widest)
        .unwrap_or(u16::MAX)
        .saturating_add(BORDER_CELLS)
}

/// Widened to `i32` before the shift: a column near `u16::MAX` plus a
/// positive {delta} overflows an `i16` and panics in debug, and the clamp
/// that follows brings the result back into `u16` anyway.
fn shift(coord: u16, delta: i16, lo: u16, hi: u16) -> u16 {
    (i32::from(coord) + i32::from(delta)).clamp(i32::from(lo), i32::from(hi)) as u16
}

/// `stack_offset` slides the window along the anchor's vertical direction
/// after `config.row` has been applied, so `row` stays the point the stack
/// grows from. Stacks grow downwards except from the southern anchors and from
/// an [`Anchor::InputCaret`] the host put above the caret: stacking downwards
/// from there would walk the next window back over the caret and into the
/// input box.
///
/// {caret} is where this frame put the chat input caret. Without one,
/// [`Anchor::InputCaret`] falls back to the centred default, because a form, a
/// prompt or a `below` split takes the input box away often enough that
/// erroring would make the anchor unusable.
///
/// `row` and `col` shift the window off whatever origin its anchor picked. For
/// the caret that origin is the corner beside it, or the centre of the screen
/// when there is no caret.
fn resolve_rect(
    config: &FloatConfig,
    area: Rect,
    stack_offset: u16,
    caret: Option<Position>,
) -> Rect {
    let w = float_width(config, area);
    let h = config.height.resolve(area.height).min(area.height);
    let (left, top) = (area.x, area.y);
    let (right, bottom) = (area.x + area.width, area.y + area.height);
    let centred = || {
        (
            left + area.width.saturating_sub(w) / 2,
            top + area.height.saturating_sub(h) / 2,
        )
    };

    let placed = match caret {
        Some(caret) if config.anchor == Anchor::InputCaret => Some(caret_rect(caret, w, h, area)),
        _ => None,
    };
    let stacks_up = match placed {
        Some((_, sits_above)) => sits_above,
        None => matches!(config.anchor, Anchor::SW | Anchor::SE),
    };

    let (x, y, h) = if config.anchor == Anchor::InputCaret {
        let (origin, h) = match placed {
            Some((rect, _)) => ((rect.x, rect.y), rect.height),
            None => (centred(), h),
        };
        (
            shift(origin.0, config.col.unwrap_or(0), left, right),
            shift(origin.1, config.row.unwrap_or(0), top, bottom),
            h,
        )
    } else if config.col.is_none() && config.row.is_none() {
        let (x, y) = centred();
        (x, y, h)
    } else {
        let (c, r) = (config.col.unwrap_or(0), config.row.unwrap_or(0));
        let x = match config.anchor {
            Anchor::NE | Anchor::SE => shift(right - w, c, left, right),
            _ => shift(left, c, left, right),
        };
        let y = match config.anchor {
            Anchor::SW | Anchor::SE => shift(bottom - h, r, top, bottom),
            _ => shift(top, r, top, bottom),
        };
        (x, y, h)
    };

    let y = if stacks_up {
        y.saturating_sub(stack_offset)
    } else {
        y.saturating_add(stack_offset)
    }
    .clamp(top, bottom);

    Rect::new(x, y, w.min(right - x), h.min(bottom - y))
}

fn adjust_scroll(
    cursor: usize,
    scroll_offset: usize,
    scrollable_count: usize,
    viewport_h: u16,
) -> usize {
    let vh = viewport_h as usize;
    if vh == 0 {
        return scroll_offset;
    }
    let max_offset = scrollable_count.saturating_sub(vh);
    let mut offset = scroll_offset.min(max_offset);
    if cursor < offset {
        offset = cursor;
    } else if cursor >= offset + vh {
        offset = cursor + 1 - vh;
    }
    offset
}

/// Same convention as tool snapshots: spinner-named spans bake to the live
/// animation frame, so plugins animate without redrawing (floats already
/// repaint every tick while open). `"spinner:<style>"` takes `<style>`, so
/// rows can keep the glyph on e.g. their selection background.
fn snapshot_to_line(sline: &SnapshotLine) -> Line<'_> {
    Line::from(
        sline
            .spans
            .iter()
            .map(|span| match &span.style {
                SpanStyle::Named(n)
                    if n == SPINNER_STYLE_NAME || n.starts_with(SPINNER_STYLE_PREFIX) =>
                {
                    Span::styled(
                        spinner_str(animation_elapsed_ms()),
                        theme::style_by_name(n.strip_prefix(SPINNER_STYLE_PREFIX).unwrap_or(n)),
                    )
                }
                style => Span::styled(span.text.clone(), resolve_span_style(style)),
            })
            .collect::<Vec<_>>(),
    )
}

/// Where a caret span should land: its {caret} on {row} of {area}.
struct CaretSpot {
    area: Rect,
    row: usize,
    caret: Caret,
}

/// Finds the first caret span among {snapshot}'s rows, painted as {lines}
/// into {area}. The column comes from the baked line, where a spinner is
/// already the glyph it paints.
fn caret_spot(snapshot: &[SnapshotLine], lines: &[Line<'_>], area: Rect) -> Option<CaretSpot> {
    let (row, idx) = snapshot.iter().enumerate().find_map(|(row, sline)| {
        let idx = sline.spans.iter().position(
            |span| matches!(&span.style, SpanStyle::Named(n) if n == CURSOR_STYLE_NAME),
        )?;
        Some((row, idx))
    })?;
    let spans = &lines.get(row)?.spans;
    let span = &spans[idx];
    let caret = Caret {
        col: painted_width(&spans[..idx]),
        span: Span::styled(span.content.to_string(), span.style),
    };
    Some(CaretSpot { area, row, caret })
}

fn union_rect(a: Rect, b: Rect) -> Rect {
    if a.width == 0 || a.height == 0 {
        return b;
    }
    if b.width == 0 || b.height == 0 {
        return a;
    }
    let x = a.x.min(b.x);
    let y = a.y.min(b.y);
    let x2 = (a.x + a.width).max(b.x + b.width);
    let y2 = (a.y + a.height).max(b.y + b.height);
    Rect::new(x, y, x2 - x, y2 - y)
}

impl Drop for FloatManager {
    fn drop(&mut self) {
        self.close_all();
    }
}

impl Overlay for FloatManager {
    fn is_prompting(&self) -> bool {
        self.needs_input()
    }

    // Unlike the inherent `is_open`, which counts any window, this asks for focus:
    // an unfocused popup never holds the keys.
    fn is_open(&self) -> bool {
        self.focused_id.is_some()
    }

    fn is_modal(&self) -> bool {
        self.focused_id
            .and_then(|id| self.windows.iter().find(|win| win.id == id))
            .is_some_and(|win| win.config.split == Split::None)
    }

    fn close(&mut self) {
        self.close_all();
    }

    fn cadence(&self) -> Cadence {
        self.cadence()
    }
}
