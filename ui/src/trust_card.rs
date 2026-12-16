//! The folder-trust question, drawn once before the main UI opens.
//!
//! Not an `App` overlay: it runs while the process is still single-threaded, so
//! a grant can load the project environment through `set_var` before anything
//! long-lived exists. It renders in normal flow rather than the alternate
//! screen, so the main UI opens over it and a declined question stays in
//! scrollback.

use std::io::{self, stdout};
use std::process::exit;

use crossterm::event::{self, Event, KeyCode, KeyEvent, KeyEventKind};
use crossterm::terminal;
use config::project::{TrustAnswer, TrustQuestion, trust_question_lines};
use ratatui::backend::{Backend, CrosstermBackend};
use ratatui::layout::Rect;
use ratatui::style::Style;
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, BorderType, Paragraph, Wrap};
use ratatui::{Frame, Terminal, TerminalOptions, Viewport};

use crate::components::{hint_line, is_ctrl};
use crate::theme;

const TITLE: &str = " Folder Trust ";
const HINTS: &[(&str, &str)] = &[
    ("t/y", "Trust"),
    ("n", "Not now"),
    ("↑/↓", "Select"),
    ("Enter", "Confirm"),
];
/// Ctrl-C at the old stderr prompt killed project, and continuing into a
/// restricted UI would only make the user quit twice.
const INTERRUPTED_EXIT_CODE: i32 = 130;
const SELECTED_MARKER: &str = "> ";
const UNSELECTED_MARKER: &str = "  ";
const INDENT: &str = "  ";
const BORDER_LINES: u16 = 2;
const FALLBACK_WIDTH: u16 = 80;

struct Choice {
    answer: TrustAnswer,
    label: &'static str,
    effect: &'static str,
}

/// "Not now" sits in the middle and is preselected, so Enter and Esc are both
/// safe. "Never" is reachable only by selecting it: a permanent no should cost
/// a deliberate keystroke, not a mistyped one.
const CHOICES: &[Choice] = &[
    Choice {
        answer: TrustAnswer::Trust,
        label: "Trust this folder",
        effect: "load its shared config now and on every later start",
    },
    Choice {
        answer: TrustAnswer::NotNow,
        label: "Not now",
        effect: "stay restricted this run, ask again next start",
    },
    Choice {
        answer: TrustAnswer::Never,
        label: "Never",
        effect: "remember the no and stop asking",
    },
];
const DEFAULT_CHOICE: usize = 1;

/// Asks, and answers `NotNow` if anything at all goes wrong. There is no path
/// through this module that yields `Trust` without a keypress that says so.
pub fn ask_trust(question: &TrustQuestion) -> TrustAnswer {
    let mut card = TrustCard::new(question);
    match draw_and_read(&mut card) {
        Ok(answer) => answer,
        Err(error) => {
            tracing::warn!(%error, "could not draw the folder trust card, staying restricted");
            TrustAnswer::NotNow
        }
    }
}

struct TrustCard {
    body: Vec<String>,
    selected: usize,
}

impl TrustCard {
    fn new(question: &TrustQuestion) -> Self {
        Self {
            body: trust_question_lines(question),
            selected: DEFAULT_CHOICE,
        }
    }

    /// Pure, so the key handling is testable without a terminal. Ctrl-C is
    /// deliberately not an answer; the caller turns it into an exit.
    fn handle_key(&mut self, key: KeyEvent) -> Option<TrustAnswer> {
        match key.code {
            KeyCode::Char('t' | 'T' | 'y' | 'Y') => Some(TrustAnswer::Trust),
            KeyCode::Char('n' | 'N') | KeyCode::Esc => Some(TrustAnswer::NotNow),
            KeyCode::Enter => Some(CHOICES[self.selected].answer),
            KeyCode::Up | KeyCode::BackTab => {
                self.selected = (self.selected + CHOICES.len() - 1) % CHOICES.len();
                None
            }
            KeyCode::Down | KeyCode::Tab => {
                self.selected = (self.selected + 1) % CHOICES.len();
                None
            }
            _ => None,
        }
    }

    fn lines(&self) -> Vec<Line<'static>> {
        let theme = theme::current();
        let mut lines = vec![Line::raw("")];
        lines.extend(
            self.body
                .iter()
                .map(|line| Line::raw(format!("{INDENT}{line}"))),
        );
        lines.push(Line::raw(""));
        for (index, choice) in CHOICES.iter().enumerate() {
            let selected = index == self.selected;
            let marker = if selected {
                SELECTED_MARKER
            } else {
                UNSELECTED_MARKER
            };
            let label = if selected {
                theme.item_selected
            } else {
                theme.item
            };
            lines.push(Line::from(vec![
                Span::raw(INDENT),
                Span::styled(marker, label),
                Span::styled(choice.label, label),
                Span::styled(format!(": {}", choice.effect), theme.item_desc),
            ]));
        }
        lines.push(Line::raw(""));
        lines.push(hint_line(HINTS));
        lines
    }

    fn height(&self, width: u16) -> u16 {
        Paragraph::new(self.lines())
            .wrap(Wrap { trim: false })
            .line_count(width.saturating_sub(BORDER_LINES)) as u16
            + BORDER_LINES
    }

    fn view(&self, frame: &mut Frame, area: Rect) {
        let theme = theme::current();
        let block = Block::bordered()
            .border_type(BorderType::Rounded)
            .border_style(theme.panel_border)
            .title(TITLE)
            .title_style(theme.panel_title)
            .style(Style::new().bg(theme.background));
        let inner = block.inner(area);
        frame.render_widget(block, area);
        frame.render_widget(
            Paragraph::new(self.lines()).wrap(Wrap { trim: false }),
            inner,
        );
    }
}

fn draw_and_read(card: &mut TrustCard) -> io::Result<TrustAnswer> {
    let width = terminal::size().map_or(FALLBACK_WIDTH, |(width, _)| width);
    let height = card.height(width);
    terminal::enable_raw_mode()?;
    let result = run(card, height);
    terminal::disable_raw_mode().ok();
    result
}

fn run(card: &mut TrustCard, height: u16) -> io::Result<TrustAnswer> {
    let mut terminal = Terminal::with_options(
        CrosstermBackend::new(stdout()),
        TerminalOptions {
            viewport: Viewport::Inline(height),
        },
    )?;
    terminal.hide_cursor()?;

    let answer = loop {
        terminal.draw(|frame| card.view(frame, frame.area()))?;
        match event::read()? {
            Event::Key(key) if key.kind == KeyEventKind::Press => {
                if is_ctrl(&key) && matches!(key.code, KeyCode::Char('c' | 'C')) {
                    terminal.show_cursor().ok();
                    terminal::disable_raw_mode().ok();
                    exit(INTERRUPTED_EXIT_CODE);
                }
                if let Some(answer) = card.handle_key(key) {
                    break answer;
                }
            }
            Event::Resize(..) => terminal.autoresize()?,
            _ => {}
        }
    };

    terminal.draw(|frame| card.view(frame, frame.area()))?;
    terminal.show_cursor()?;
    // Leaves the answered card above the cursor, so the shell prompt after the
    // session does not land on top of it.
    terminal.backend_mut().append_lines(height)?;
    Ok(answer)
}
