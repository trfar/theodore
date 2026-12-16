use crate::components::form::{render_form, selected_prefix};
use crate::components::hint_line;
use crate::components::keybindings::key;
use crate::theme;

use crossterm::event::{KeyCode, KeyEvent};
use lua::{PlanFormRow, PlanMenu, PlanRowAction};
use ratatui::Frame;
use ratatui::layout::Rect;
use ratatui::style::Style;
use ratatui::text::{Line, Span};
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

const FORM_LABEL: &str = " Plan complete ";

const DISMISS_KEYS: &str = if cfg!(target_os = "macos") {
    "⌃T/Esc"
} else {
    "Ctrl+T/Esc"
};
const HINT_PAIRS: &[(&str, &str)] = &[
    ("↑↓", "select"),
    ("Space", "toggle parallel"),
    ("Enter", "confirm"),
    (key::OPEN_EDITOR.label, "edit plan"),
    (DISMISS_KEYS, "dismiss"),
];

/// The rows the host proposes, i.e. the menu on a stock install. They are
/// what the `ui.plan_form.actions` chain starts from and what the form falls
/// back to when no Lua host answers, so the two cannot drift apart. The id is
/// what a layer targets a row by, so it is part of the contract and outlives
/// any relabelling.
const BUILTIN_ROWS: &[(&str, &str, &str, PlanRowAction)] = &[
    (
        "refine",
        "Refine plan",
        "Dismiss and keep editing the plan",
        PlanRowAction::Refine,
    ),
    (
        "clear_and_implement",
        "Clear context and implement",
        "Start fresh session, then implement the plan",
        PlanRowAction::ClearAndImplement,
    ),
    (
        "implement",
        "Implement plan",
        "Keep current context, implement the plan",
        PlanRowAction::Implement,
    ),
];

/// Rows drawn at once. Past this the list scrolls with the selection instead
/// of growing a form taller than the chat it sits under.
const MAX_VISIBLE_ROWS: usize = 8;
/// Sits between a row's label and its description. Render geometry belongs to
/// the form, not to the rows the `ui.plan_form.actions` chain hands around, so
/// a plugin's description lines up with the built-in ones without knowing this
/// exists.
const DESC_GUTTER: &str = "  ";
/// What a row too wide for the box ends with, so a cut label reads as cut.
const ELLIPSIS: &str = "…";

pub fn builtin_rows() -> Vec<PlanFormRow> {
    BUILTIN_ROWS
        .iter()
        .map(|(id, label, desc, action)| PlanFormRow {
            id: (*id).to_owned(),
            label: (*label).to_owned(),
            desc: (*desc).to_owned(),
            action: Some(*action),
            plugin: None,
        })
        .collect()
}

/// The built-in menu, for every path that opens the form without a chain
/// behind it. Generation zero is the one no pick can echo a handler out of,
/// and these rows have none.
pub fn builtin_menu() -> PlanMenu {
    PlanMenu {
        generation: 0,
        rows: builtin_rows(),
    }
}

// 2 borders + 1 empty line + 1 hint bar
const CHROME_LINES: u16 = 4;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlanFormAction {
    Consumed,
    Passthrough,
    ClearAndImplement,
    Implement,
    OpenEditor,
    Hide,
    /// Plugin row picked, named by its position in the menu the
    /// `ui.plan_form.actions` chain built and the generation that menu was
    /// published with. App dispatches it to Lua. `then` is the built-in
    /// outcome the row kept, which runs once the handler answers. The form
    /// hides after emitting this, like the built-in outcomes.
    Plugin {
        row: usize,
        generation: u64,
        then: Option<PlanRowAction>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Visibility {
    Shown,
    Hidden,
    UserDismissed,
}

pub struct PlanForm {
    visibility: Visibility,
    selected: usize,
    parallel: bool,
    /// The menu the `ui.plan_form.actions` chain answered with for the
    /// current draft, or the host's own rows when nothing layered it, plus
    /// the generation a pick carries back so the handlers it reaches are the
    /// ones behind the rows on screen.
    menu: PlanMenu,
}

impl PlanForm {
    pub fn new() -> Self {
        Self {
            visibility: Visibility::Hidden,
            selected: 0,
            parallel: false,
            menu: builtin_menu(),
        }
    }

    pub fn is_visible(&self) -> bool {
        self.visibility == Visibility::Shown
    }

    pub fn on_plan_ready(&mut self) {
        self.visibility = Visibility::Shown;
        self.selected = 0;
    }

    pub fn toggle(&mut self) {
        self.visibility = if self.is_visible() {
            Visibility::UserDismissed
        } else {
            self.selected = 0;
            Visibility::Shown
        };
    }

    pub fn hide(&mut self) {
        if self.is_visible() {
            self.visibility = Visibility::UserDismissed;
        }
    }

    pub fn parallel(&self) -> bool {
        self.parallel
    }

    /// Show the form with the menu the `ui.plan_form.actions` chain built
    /// for this draft. Empty answers fall back to the host's own rows: a
    /// plugin that wants no form keeps `ui.plan_form` closed instead.
    pub fn open_with(&mut self, menu: PlanMenu) {
        self.menu = if menu.rows.is_empty() {
            builtin_menu()
        } else {
            menu
        };
        self.on_plan_ready();
    }

    /// Drop the menu of a draft that is no longer the one on screen, without
    /// touching whether the form is showing. A handler behind a stale row
    /// answers for the path its own draft had, so the plan-toggle key must
    /// not be able to reach one. What is left is the rows the host can always
    /// run.
    pub fn forget_menu(&mut self) {
        self.menu = builtin_menu();
        self.selected = 0;
    }

    pub fn reset(&mut self) {
        self.visibility = Visibility::Hidden;
        self.selected = 0;
        self.menu = builtin_menu();
    }

    pub fn hint_line(&self) -> Option<Line<'static>> {
        if self.visibility != Visibility::UserDismissed {
            return None;
        }
        let t = theme::current();
        Some(Line::from(vec![
            Span::styled(" Plan ", Style::new().fg(t.foreground)),
            Span::styled(key::PLAN_TOGGLE.label, t.keybind_key),
            Span::raw(" "),
        ]))
    }

    /// Rows on screen at once: the menu, up to the cap, and never more than
    /// {available} leaves room for once the borders, the blank line and the
    /// hint bar are paid for. Every height and every draw goes through this,
    /// so a short terminal cannot clip off the selected row and the hints.
    fn visible_rows(&self, available: u16) -> usize {
        self.menu
            .rows
            .len()
            .min(MAX_VISIBLE_ROWS)
            .min(available.saturating_sub(CHROME_LINES) as usize)
    }

    /// Lines the form needs, given the {available} ones the caller has left.
    pub fn height(&self, available: u16) -> u16 {
        if self.is_visible() {
            self.visible_rows(available) as u16 + CHROME_LINES
        } else {
            0
        }
    }

    pub fn handle_key(&mut self, key_event: KeyEvent) -> PlanFormAction {
        if key::QUIT.matches(key_event)
            || key_event.code == KeyCode::Esc
            || key::PLAN_TOGGLE.matches(key_event)
        {
            return PlanFormAction::Hide;
        }
        if key::OPEN_EDITOR.matches(key_event) {
            return PlanFormAction::OpenEditor;
        }
        match key_event.code {
            KeyCode::Up => {
                self.selected = self.selected.saturating_sub(1);
                PlanFormAction::Consumed
            }
            KeyCode::Down => {
                let max = self.menu.rows.len().saturating_sub(1);
                self.selected = (self.selected + 1).min(max);
                PlanFormAction::Consumed
            }
            KeyCode::Char(' ') => {
                self.parallel = !self.parallel;
                PlanFormAction::Consumed
            }
            KeyCode::Enter => self.row_action(self.selected),
            KeyCode::Tab => PlanFormAction::Passthrough,
            _ => PlanFormAction::Consumed,
        }
    }

    /// A row with a handler goes to its plugin first, carrying the built-in
    /// outcome it kept so the host can run that after. A row with neither is
    /// one the chain should have rejected, so it dismisses.
    fn row_action(&self, row: usize) -> PlanFormAction {
        let Some(entry) = self.menu.rows.get(row) else {
            return PlanFormAction::Hide;
        };
        if entry.plugin.is_some() {
            return PlanFormAction::Plugin {
                row,
                generation: self.menu.generation,
                then: entry.action,
            };
        }
        match entry.action {
            Some(PlanRowAction::ClearAndImplement) => PlanFormAction::ClearAndImplement,
            Some(PlanRowAction::Implement) => PlanFormAction::Implement,
            // Refine dismisses, and so does a row nobody can run.
            Some(PlanRowAction::Refine) | None => PlanFormAction::Hide,
        }
    }

    /// The window the selection sits at the bottom of, so navigating past the
    /// last drawn row scrolls the menu instead of moving a selection nobody
    /// can see.
    fn first_visible(&self, available: u16) -> usize {
        self.selected
            .saturating_sub(self.visible_rows(available).saturating_sub(1))
    }

    pub fn view(&self, frame: &mut Frame, area: Rect) {
        if !self.is_visible() {
            return;
        }

        let t = theme::current();
        let visible = self.visible_rows(area.height);
        let mut lines: Vec<Line<'static>> = Vec::with_capacity(visible + 2);

        // The form measures one line per row, so a wide row is cut instead of
        // wrapping into a second line the box never reserved.
        let width = area.width.saturating_sub(2) as usize;
        let first = self.first_visible(area.height);
        for (i, row) in self.menu.rows.iter().enumerate().skip(first).take(visible) {
            let (prefix, style) = selected_prefix(&t, i == self.selected);
            let mut spans = vec![
                Span::styled(prefix, t.tool_dim),
                Span::styled(row.label.clone(), style),
            ];
            if !row.desc.is_empty() {
                spans.push(Span::styled(
                    format!("{DESC_GUTTER}{}", row.desc),
                    t.tool_dim,
                ));
            }
            if self.parallel {
                spans.push(Span::styled(" (parallel)", t.tool_dim.bold()));
            }
            lines.push(fit(spans, width));
        }
        lines.push(Line::default());
        lines.push(fit(hint_line(HINT_PAIRS).spans, width));

        render_form(&t, FORM_LABEL, frame, area, lines, (0, 0));
    }
}

/// {spans} cut to {width} columns, ending in an ellipsis when anything had to
/// go. One line in, one line out: the form reserves a row per menu entry and
/// cannot afford a second.
fn fit(spans: Vec<Span<'static>>, width: usize) -> Line<'static> {
    if spans.iter().map(|s| s.content.width()).sum::<usize>() <= width {
        return Line::from(spans);
    }
    let budget = width.saturating_sub(ELLIPSIS.width());
    let mut used = 0;
    let mut out = Vec::with_capacity(spans.len());
    for span in spans {
        let span_width = span.content.width();
        if used + span_width <= budget {
            used += span_width;
            out.push(span);
            continue;
        }
        let mut cut = String::with_capacity(span.content.len());
        for ch in span.content.chars() {
            let char_width = ch.width().unwrap_or(0);
            if used + char_width > budget {
                break;
            }
            used += char_width;
            cut.push(ch);
        }
        out.push(Span::styled(cut, span.style));
        break;
    }
    out.push(Span::raw(ELLIPSIS));
    Line::from(out)
}
