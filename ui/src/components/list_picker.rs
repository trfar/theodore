use std::collections::HashSet;

use nucleo_matcher::pattern::{AtomKind, CaseMatching, Normalization, Pattern};
use nucleo_matcher::{Config, Matcher};

use crate::animation::{animation_elapsed_ms, spinner_str};
use crate::components::Overlay;
use crate::components::keybindings::key;
use crate::components::modal::{BORDER, Modal};
use crate::components::scrollbar::render_vertical_scrollbar;
use crate::components::{chevron_span, hint_footer, is_ctrl, render_field};
use crate::repaint::Cadence;
use crate::text_buffer::TextBuffer;
use crate::theme;

use crossterm::event::{KeyCode, KeyEvent};
use ratatui::Frame;
use ratatui::layout::{Constraint, Layout, Position, Rect};
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

const NO_MATCHES: &str = "No matches";
const ERROR_LABEL: &str = "Error: ";
const MIN_WIDTH_PERCENT: u16 = 65;
/// Fits a long model id next to its tier and price columns.
const MIN_WIDTH_COLS: u16 = 72;
const MAX_HEIGHT_PERCENT: u16 = 80;
const SEARCH_ROW: u16 = 1;
const DETAIL_RIGHT_PAD: u16 = 1;

/// Key and action pairs for the bottom border, empty for none.
type Hints = &'static [(&'static str, &'static str)];

pub trait PickerItem {
    fn label(&self) -> &str;
    fn suffix(&self) -> Option<&str> {
        None
    }
    fn detail(&self) -> Option<&str> {
        None
    }
    fn section(&self) -> Option<&str> {
        None
    }
    fn is_spinning(&self) -> bool {
        false
    }
    fn is_highlighted(&self) -> bool {
        false
    }
    /// Drawn in place of its section header, so the cursor can land on the
    /// section itself. It stands out by style, so it gets no spacer above.
    fn is_section_row(&self) -> bool {
        false
    }
    /// Left out of the list until a search reaches for it.
    fn is_hidden(&self) -> bool {
        false
    }
}

impl PickerItem for String {
    fn label(&self) -> &str {
        self
    }
}

pub enum PickerAction<T> {
    Consumed,
    Select(T),
    Close,
}

pub struct ListPicker<T> {
    state: Option<State<T>>,
    title: String,
    max_visible: Option<u16>,
    footer: Hints,
    error_text: Option<String>,
}

struct State<T> {
    items: Vec<T>,
    filtered: Vec<usize>,
    selected: usize,
    search: TextBuffer,
    scroll_offset: usize,
    viewport_height: usize,
    inner_area: Rect,
    matcher: Matcher,
    notice: Option<&'static str>,
}

impl<T: PickerItem> State<T> {
    fn new(items: Vec<T>) -> Self {
        let mut state = Self {
            items,
            filtered: Vec::new(),
            selected: 0,
            search: TextBuffer::new(String::new()),
            scroll_offset: 0,
            viewport_height: 20,
            inner_area: Rect::default(),
            matcher: Matcher::new(Config::DEFAULT),
            notice: None,
        };
        state.rebuild_filter();
        state
    }

    fn replace_items(&mut self, items: Vec<T>) {
        self.items = items;
        self.rebuild_filter();
        self.clamp_selection();
    }

    fn rebuild_filter(&mut self) {
        let query = self.search.value();
        if query.is_empty() {
            self.filtered = (0..self.items.len())
                .filter(|&idx| !self.items[idx].is_hidden())
                .collect();
        } else {
            let pattern = Pattern::new(
                query,
                CaseMatching::Smart,
                Normalization::Smart,
                AtomKind::Fuzzy,
            );
            // Create labels with their original indices
            let labeled: Vec<(usize, &str)> = self
                .items
                .iter()
                .enumerate()
                .map(|(idx, item)| (idx, item.label()))
                .collect();
            let matches: HashSet<&str> = pattern
                .match_list(labeled.iter().map(|(_, label)| *label), &mut self.matcher)
                .into_iter()
                .map(|(matched_str, _score)| matched_str)
                .collect();
            // Find back all indices that have matching labels
            self.filtered = labeled
                .into_iter()
                .filter(|(_, label)| matches.contains(label))
                .map(|(idx, _)| idx)
                .collect();
        }
    }

    fn clamp_selection(&mut self) {
        if self.filtered.is_empty() {
            self.selected = 0;
            self.scroll_offset = 0;
        } else {
            self.selected = self.selected.min(self.filtered.len() - 1);
            self.scroll_offset = self.scroll_offset.min(self.selected);
        }
    }

    fn update_search_and_clamp(&mut self) {
        self.rebuild_filter();
        self.clamp_selection();
    }

    fn move_up(&mut self) {
        let len = self.filtered.len();
        if len == 0 {
            return;
        }
        self.selected = if self.selected == 0 {
            len - 1
        } else {
            self.selected - 1
        };
        self.ensure_visible();
    }

    fn page_up(&mut self) {
        let len = self.filtered.len();
        if len == 0 {
            return;
        }
        let step = self.viewport_height.max(1);
        self.selected = self.selected.saturating_sub(step);
        self.ensure_visible();
    }

    fn page_down(&mut self) {
        let len = self.filtered.len();
        if len == 0 {
            return;
        }
        let step = self.viewport_height.max(1);
        self.selected = (self.selected + step).min(len - 1);
        self.ensure_visible();
    }

    fn move_down(&mut self) {
        let len = self.filtered.len();
        if len == 0 {
            return;
        }
        self.selected = if self.selected == len - 1 {
            0
        } else {
            self.selected + 1
        };
        self.ensure_visible();
    }

    fn ensure_visible(&mut self) {
        if self.filtered.is_empty() {
            return;
        }
        if self.selected < self.scroll_offset {
            self.scroll_offset = self.selected;
        }
        let visual = visual_rows_in_range(
            &self.filtered,
            &self.items,
            self.scroll_offset,
            self.selected + 1,
        );
        if visual > self.viewport_height {
            self.scroll_offset = find_scroll_offset_for(
                &self.filtered,
                &self.items,
                self.selected,
                self.viewport_height,
            );
        }
        let max_offset =
            find_scroll_offset_for_bottom(&self.filtered, &self.items, self.viewport_height);
        self.scroll_offset = self.scroll_offset.min(max_offset);
    }

    fn selected_item_index(&self) -> Option<usize> {
        self.filtered.get(self.selected).copied()
    }
}

impl<T: PickerItem> ListPicker<T> {
    pub fn new() -> Self {
        Self {
            state: None,
            title: String::new(),
            max_visible: None,
            footer: &[],
            error_text: None,
        }
    }

    pub fn with_max_visible(mut self, max: u16) -> Self {
        self.max_visible = Some(max);
        self
    }

    pub fn with_footer(mut self, hints: Hints) -> Self {
        self.footer = hints;
        self
    }

    pub fn open(&mut self, items: Vec<T>, title: impl Into<String>) {
        self.title = title.into();
        self.state = Some(State::new(items));
    }

    pub fn select(&mut self, index: usize) {
        if let Some(s) = self.state.as_mut() {
            s.selected = index.min(s.filtered.len().saturating_sub(1));
            s.ensure_visible();
        }
    }

    pub fn select_item_by(&mut self, predicate: impl Fn(&T) -> bool) -> bool {
        let Some(s) = self.state.as_mut() else {
            return false;
        };
        let Some(selected) = s
            .filtered
            .iter()
            .position(|&item_idx| predicate(&s.items[item_idx]))
        else {
            return false;
        };
        s.selected = selected;
        s.ensure_visible();
        true
    }

    pub fn set_error_text(&mut self, text: Option<String>) {
        self.error_text = text.map(|text| format!("{ERROR_LABEL}{text}"));
    }

    /// A line in the error style that is not a failure, such as a question
    /// to confirm before acting.
    pub fn set_alert_text(&mut self, text: Option<String>) {
        self.error_text = text;
    }

    /// A dim line under the list, for state that is not an item.
    pub fn set_notice(&mut self, notice: Option<&'static str>) {
        if let Some(s) = self.state.as_mut() {
            s.notice = notice;
        }
    }

    pub fn replace_items(&mut self, items: Vec<T>) {
        if let Some(s) = self.state.as_mut() {
            s.replace_items(items);
        }
    }

    pub fn is_open(&self) -> bool {
        self.state.is_some()
    }

    pub fn cadence(&self) -> Cadence {
        Cadence::when(
            self.state
                .as_ref()
                .is_some_and(|s| s.items.iter().any(PickerItem::is_spinning)),
            Cadence::SPINNER,
        )
    }

    pub fn close(&mut self) {
        self.state = None;
    }

    pub fn contains(&self, pos: Position) -> bool {
        self.state
            .as_ref()
            .is_some_and(|s| s.inner_area.contains(pos))
    }

    pub fn handle_key(&mut self, key: KeyEvent) -> PickerAction<T> {
        if self.state.is_none() {
            return PickerAction::Close;
        }
        self.handle_ready_key(key)
    }

    fn handle_ready_key(&mut self, key: KeyEvent) -> PickerAction<T> {
        let s = self
            .state
            .as_mut()
            .expect("handle_ready_key called without state");

        if key::QUIT.matches(key) {
            self.state = None;
            return PickerAction::Close;
        }
        if key::DELETE_WORD.matches(key) {
            s.search.remove_word_before_cursor();
            s.update_search_and_clamp();
            return PickerAction::Consumed;
        }
        if key::SCROLL_HALF_UP.matches(key) {
            s.page_up();
            return PickerAction::Consumed;
        }
        if key::SCROLL_HALF_DOWN.matches(key) {
            s.page_down();
            return PickerAction::Consumed;
        }
        if is_ctrl(&key) {
            return PickerAction::Consumed;
        }
        match key.code {
            KeyCode::Up => {
                s.move_up();
                PickerAction::Consumed
            }
            KeyCode::Down => {
                s.move_down();
                PickerAction::Consumed
            }
            KeyCode::PageUp => {
                s.page_up();
                PickerAction::Consumed
            }
            KeyCode::PageDown => {
                s.page_down();
                PickerAction::Consumed
            }
            KeyCode::Enter => {
                let idx = s.selected_item_index();
                match idx {
                    Some(idx) => {
                        let mut state = self.state.take().unwrap();
                        PickerAction::Select(state.items.swap_remove(idx))
                    }
                    None => PickerAction::Consumed,
                }
            }
            KeyCode::Esc => {
                self.state = None;
                PickerAction::Close
            }
            KeyCode::Char(c) => {
                s.search.push_char(c);
                s.update_search_and_clamp();
                PickerAction::Consumed
            }
            KeyCode::Backspace => {
                s.search.remove_char();
                s.update_search_and_clamp();
                PickerAction::Consumed
            }
            KeyCode::Left => {
                s.search.move_left();
                PickerAction::Consumed
            }
            KeyCode::Right => {
                s.search.move_right();
                PickerAction::Consumed
            }
            KeyCode::Home => {
                s.search.move_home();
                PickerAction::Consumed
            }
            KeyCode::End => {
                s.search.move_end();
                PickerAction::Consumed
            }
            _ => PickerAction::Consumed,
        }
    }

    pub fn selected_item(&self) -> Option<&T> {
        let s = self.state.as_ref()?;
        s.selected_item_index().map(|i| &s.items[i])
    }

    pub fn selected_index(&self) -> Option<usize> {
        self.state.as_ref().and_then(|s| s.selected_item_index())
    }

    /// Closes with the selected item, for pickers that commit on more than
    /// Enter. Stays open when nothing is selected.
    pub fn take_selected(&mut self) -> Option<T> {
        let idx = self.selected_index()?;
        let mut state = self.state.take()?;
        Some(state.items.swap_remove(idx))
    }

    pub fn handle_paste(&mut self, text: &str) {
        let Some(s) = self.state.as_mut() else {
            return;
        };
        s.search.insert_text(text);
        s.update_search_and_clamp();
    }

    pub fn scroll(&mut self, delta: i32) {
        let Some(s) = self.state.as_mut() else {
            return;
        };
        if delta > 0 {
            s.scroll_offset = s.scroll_offset.saturating_sub(delta as usize);
        } else {
            let total_visual = visual_rows_in_range(&s.filtered, &s.items, 0, s.filtered.len());
            let max_offset = if total_visual <= s.viewport_height {
                0
            } else {
                find_scroll_offset_for_bottom(&s.filtered, &s.items, s.viewport_height)
            };
            s.scroll_offset = (s.scroll_offset + delta.unsigned_abs() as usize).min(max_offset);
        }
    }

    pub fn view(&mut self, frame: &mut Frame, area: Rect) -> (Rect, Option<Position>) {
        let footer = self.footer;
        match self.state.as_mut() {
            None => (Rect::default(), None),
            Some(s) => render_ready(
                frame,
                area,
                s,
                &self.title,
                self.max_visible,
                footer,
                self.error_text.as_deref(),
            ),
        }
    }
}

impl<T: PickerItem> Overlay for ListPicker<T> {
    fn is_prompting(&self) -> bool {
        false
    }

    fn is_open(&self) -> bool {
        self.is_open()
    }

    fn close(&mut self) {
        self.close()
    }

    fn cadence(&self) -> Cadence {
        self.cadence()
    }
}

fn render_ready<T: PickerItem>(
    frame: &mut Frame,
    area: Rect,
    s: &mut State<T>,
    title: &str,
    max_visible: Option<u16>,
    footer: Hints,
    error_text: Option<&str>,
) -> (Rect, Option<Position>) {
    let notice = s.notice;
    let content_rows = if s.filtered.is_empty() {
        1
    } else {
        let rows = visual_rows_in_range(&s.filtered, &s.items, 0, s.filtered.len()) as u16;
        match max_visible {
            Some(max) => rows.min(max),
            None => rows,
        }
    };
    let error_rows = error_text.is_some() as u16;
    let notice_rows = notice.is_some() as u16;
    let modal = Modal {
        title,
        width_percent: MIN_WIDTH_PERCENT,
        min_width: MIN_WIDTH_COLS + BORDER,
        max_height_percent: MAX_HEIGHT_PERCENT,
    };
    let (popup, inner) = modal.render_with_footer(
        frame,
        area,
        content_rows + SEARCH_ROW + error_rows + notice_rows,
        (!footer.is_empty()).then(|| hint_footer(footer)),
    );
    let viewport_h = inner
        .height
        .saturating_sub(error_rows + notice_rows + SEARCH_ROW);
    s.viewport_height = viewport_h as usize;
    s.ensure_visible();

    let mut constraints: Vec<Constraint> =
        Vec::with_capacity(3 + error_text.is_some() as usize + notice.is_some() as usize);
    if error_text.is_some() {
        constraints.push(Constraint::Length(1)); // error line
    }
    constraints.push(Constraint::Min(1)); // list
    if notice.is_some() {
        constraints.push(Constraint::Length(1));
    }
    constraints.push(Constraint::Length(1)); // search

    let areas = Layout::vertical(constraints).split(inner);
    let mut area_idx = 0;

    if let Some(err) = error_text {
        let line = Line::from(Span::styled(format!("  {err}"), theme::current().error));
        frame.render_widget(Paragraph::new(vec![line]), areas[area_idx]);
        area_idx += 1;
    }

    let list_area = areas[area_idx];
    area_idx += 1;

    if let Some(notice) = notice {
        let line = Line::from(Span::styled(
            format!("  {notice}"),
            theme::current().tool_dim,
        ));
        frame.render_widget(Paragraph::new(vec![line]), areas[area_idx]);
        area_idx += 1;
    }

    let search_area = areas[area_idx];

    render_list(
        frame,
        list_area,
        &s.filtered,
        &s.items,
        s.selected,
        s.scroll_offset,
        s.viewport_height,
    );
    let caret = render_search(frame, search_area, &s.search);

    let total_visual = visual_rows_in_range(&s.filtered, &s.items, 0, s.filtered.len());
    if total_visual as u16 > viewport_h {
        let visual_offset = visual_rows_in_range(&s.filtered, &s.items, 0, s.scroll_offset);
        render_vertical_scrollbar(frame, list_area, total_visual as u32, visual_offset as u32);
    }

    s.inner_area = inner;
    (popup, caret)
}

fn section_gap<T: PickerItem>(filtered: &[usize], items: &[T], idx: usize, start: usize) -> usize {
    let item = &items[filtered[idx]];
    let Some(sec) = item.section().filter(|_| !item.is_section_row()) else {
        return 0;
    };
    if idx == start {
        return 1;
    }
    let is_break = items[filtered[idx - 1]]
        .section()
        .is_none_or(|prev| prev != sec);
    if is_break { 2 } else { 0 }
}

fn visual_rows_in_range<T: PickerItem>(
    filtered: &[usize],
    items: &[T],
    start: usize,
    end: usize,
) -> usize {
    let item_count = end.saturating_sub(start);
    let section_rows: usize = (start..end)
        .map(|i| section_gap(filtered, items, i, start))
        .sum();
    item_count + section_rows
}

fn find_scroll_offset_for<T: PickerItem>(
    filtered: &[usize],
    items: &[T],
    target: usize,
    viewport_height: usize,
) -> usize {
    for start in (0..=target).rev() {
        let rows = visual_rows_in_range(filtered, items, start, target + 1);
        if rows > viewport_height {
            return (start + 1).min(target);
        }
    }
    0
}

fn find_scroll_offset_for_bottom<T: PickerItem>(
    filtered: &[usize],
    items: &[T],
    viewport_height: usize,
) -> usize {
    let len = filtered.len();
    if len == 0 {
        return 0;
    }
    find_scroll_offset_for(filtered, items, len - 1, viewport_height)
}

fn truncate_label(label: &str, max_width: usize) -> String {
    if label.width() <= max_width {
        return label.to_string();
    }
    let target = max_width.saturating_sub(1);
    let mut width = 0;
    let mut result = String::with_capacity(label.len());
    for ch in label.chars() {
        let cw = ch.width().unwrap_or(0);
        if width + cw > target {
            break;
        }
        width += cw;
        result.push(ch);
    }
    result.push('\u{2026}');
    result
}

#[allow(clippy::too_many_arguments)]
fn render_list<T: PickerItem>(
    frame: &mut Frame,
    area: Rect,
    filtered: &[usize],
    items: &[T],
    selected: usize,
    scroll_offset: usize,
    viewport_height: usize,
) {
    if filtered.is_empty() {
        let line = Line::from(Span::styled(
            format!("  {NO_MATCHES}"),
            theme::current().item_desc,
        ));
        frame.render_widget(Paragraph::new(vec![line]), area);
        return;
    }

    let mut lines: Vec<Line> = Vec::new();
    let mut i = scroll_offset;
    let mut last_section: Option<&str> = None;

    while lines.len() < viewport_height && i < filtered.len() {
        let item_idx = filtered[i];
        let item = &items[item_idx];

        if let Some(sec) = item.section()
            && last_section.is_none_or(|prev| prev != sec)
        {
            if !item.is_section_row() {
                if !lines.is_empty() && lines.len() < viewport_height {
                    lines.push(Line::raw(""));
                }
                if lines.len() < viewport_height {
                    lines.push(Line::from(Span::styled(
                        format!("  {sec}"),
                        theme::current().keybind_section,
                    )));
                }
            }
            last_section = Some(sec);
        }

        if lines.len() >= viewport_height {
            break;
        }

        let highlighted = item.is_highlighted();
        let t = theme::current();
        let (style, detail_style) = match (i == selected, highlighted) {
            (true, true) => {
                let s = t.item_selected.fg(t.accent.fg.unwrap_or_default());
                (s, theme::dim_style(s, 0.4))
            }
            (true, false) => (t.item_selected, t.item_selected),
            (false, true) => (t.accent, theme::dim_style(t.accent, 0.4)),
            (false, false) if item.is_section_row() => {
                (t.keybind_section, theme::dim_style(t.keybind_section, 0.4))
            }
            (false, false) => (t.item, t.item_desc),
        };
        let label = format!("  {}", item.label());
        let suffix = item.suffix();
        let detail: Option<&str> = if item.is_spinning() {
            Some(spinner_str(animation_elapsed_ms()))
        } else {
            item.detail()
        };
        let suffix_gap = 2usize;
        let suffix_w = suffix.map(|s| s.width()).unwrap_or(0);
        let trailing_gap = suffix_w + if suffix_w > 0 { suffix_gap } else { 0 };
        let line = match detail {
            Some(detail) => {
                let max_label = area.width.saturating_sub(
                    detail.width() as u16 + trailing_gap as u16 + 1 + DETAIL_RIGHT_PAD,
                ) as usize;
                let label = truncate_label(&label, max_label);
                let pad = (area.width as usize).saturating_sub(
                    label.width() + trailing_gap + detail.width() + DETAIL_RIGHT_PAD as usize + 1,
                );
                let mut spans = Vec::with_capacity(7);
                spans.push(Span::styled(label, style));
                if let Some(s) = suffix {
                    spans.push(Span::styled(" ".repeat(suffix_gap), style));
                    spans.push(Span::styled(s.to_string(), theme::dim_style(style, 0.4)));
                }
                spans.push(Span::styled(" ".repeat(pad), style));
                spans.push(Span::styled(detail.to_string(), detail_style));
                spans.push(Span::styled(" ".repeat(DETAIL_RIGHT_PAD as usize), style));
                Line::from(spans)
            }
            None => {
                let mut spans: Vec<Span> = Vec::with_capacity(4);
                spans.push(Span::styled(label, style));
                if let Some(s) = suffix {
                    spans.push(Span::styled(" ".repeat(suffix_gap), style));
                    spans.push(Span::styled(s.to_string(), theme::dim_style(style, 0.4)));
                }
                Line::from(spans)
            }
        };
        lines.push(line);
        i += 1;
    }

    frame.render_widget(Paragraph::new(lines), area);
}

fn render_search(frame: &mut Frame, area: Rect, search: &TextBuffer) -> Option<Position> {
    render_field(
        frame,
        area,
        vec![chevron_span()],
        search.value(),
        search.cursor_byte(),
        theme::current().cursor,
    )
}
