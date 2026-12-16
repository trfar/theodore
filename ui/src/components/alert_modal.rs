use crate::components::keybindings::key;
use crate::components::modal::{BORDER, Modal, inset};
use crate::components::{Overlay, hint_line};

use crossterm::event::{KeyCode, KeyEvent};
use ratatui::Frame;
use ratatui::layout::Rect;
use ratatui::text::Line;
use ratatui::widgets::{Paragraph, Wrap};

const TITLE: &str = " Action Required ";
const HINTS: &[(&str, &str)] = &[("Enter/Esc", "Dismiss")];
const H_PAD: u16 = 2;
const WIDTH_PERCENT: u16 = 60;
const MAX_HEIGHT_PERCENT: u16 = 80;

/// A message too important for a flash: it stays up until dismissed.
pub struct AlertModal {
    message: Option<String>,
}

impl AlertModal {
    pub fn new() -> Self {
        Self { message: None }
    }

    pub fn open(&mut self, message: String) {
        self.message = Some(message);
    }

    pub fn is_open(&self) -> bool {
        self.message.is_some()
    }

    pub fn close(&mut self) {
        self.message = None;
    }

    pub fn handle_key(&mut self, key_event: KeyEvent) {
        if matches!(key_event.code, KeyCode::Esc | KeyCode::Enter) || key::QUIT.matches(key_event) {
            self.close();
        }
    }

    pub fn view(&self, frame: &mut Frame, area: Rect) -> Rect {
        let Some(message) = &self.message else {
            return Rect::default();
        };
        let lines: Vec<Line> = [Line::default()]
            .into_iter()
            .chain(message.lines().map(Line::raw))
            .chain([Line::default(), hint_line(HINTS), Line::default()])
            .collect();
        let paragraph = Paragraph::new(lines).wrap(Wrap { trim: false });
        let modal = Modal {
            title: TITLE,
            width_percent: WIDTH_PERCENT,
            min_width: 0,
            max_height_percent: MAX_HEIGHT_PERCENT,
        };
        let padded_width = modal.width(area.width).saturating_sub(BORDER + H_PAD * 2);
        let (popup, inner) = modal.render(frame, area, paragraph.line_count(padded_width) as u16);
        let padded = inset(inner, H_PAD);
        frame.render_widget(paragraph, padded);
        popup
    }
}

impl Overlay for AlertModal {
    fn is_prompting(&self) -> bool {
        self.is_open()
    }

    fn is_open(&self) -> bool {
        self.is_open()
    }

    fn close(&mut self) {
        self.close()
    }
}
