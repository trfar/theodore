use crate::components::ModalScroll;
use crate::components::Overlay;
use crate::components::modal::{BORDER, Modal, inset};
use crate::components::scrollbar::render_vertical_scrollbar;
use crate::components::streaming_content::StreamingContent;
use crate::components::thinking;
use crate::components::tool_display::{assistant_style, thinking_style};
use crate::theme;

use config::ThinkingLines;

use crossterm::event::{KeyCode, KeyEvent};
use ratatui::Frame;
use ratatui::layout::Rect;
use ratatui::text::{Line, Span};
use ratatui::widgets::{Paragraph, Wrap};
use tokio::sync::mpsc::Receiver;

use crate::repaint::{Cadence, Dirty};

const TITLE: &str = " /btw ";
const H_PAD: u16 = 2;
const WIDTH_PERCENT: u16 = 65;
const MAX_HEIGHT_PERCENT: u16 = 80;
/// Clicks never reach the modal, so its thinking stays the way the config
/// draws it and never promises to open.
const CLICK_EXPANDED: bool = false;
const CLICKABLE: bool = false;

#[derive(Debug, PartialEq)]
pub enum BtwEvent {
    TextDelta(String),
    ThinkingDelta(String),
    Done,
    Error(String),
}

pub struct BtwModal {
    open: bool,
    question: String,
    answer: StreamingContent,
    thinking: StreamingContent,
    /// Same setting as the transcript, so thinking looks the same in both.
    thinking_lines: ThinkingLines,
    /// `StreamingContent` keeps its styles by value and the modal outlives any
    /// number of theme switches, so this is what tells us to hand it new ones.
    theme_generation: u64,
    scroll: ModalScroll,
    rx: Option<Receiver<BtwEvent>>,
}

impl BtwModal {
    pub fn new(ms_per_char: u64, thinking_lines: ThinkingLines) -> Self {
        let thinking = thinking_style();
        let answer = assistant_style();
        Self {
            open: false,
            question: String::new(),
            answer: StreamingContent::new("", answer.text_style, answer.label_style(), ms_per_char),
            thinking: StreamingContent::new(
                thinking.label,
                thinking.text_style,
                thinking.label_style(),
                ms_per_char,
            ),
            thinking_lines,
            theme_generation: theme::generation(),
            scroll: ModalScroll::new(),
            rx: None,
        }
    }

    pub fn open(&mut self, question: &str, rx: Receiver<BtwEvent>) {
        self.close();
        self.open = true;
        self.question = question.to_string();
        self.rx = Some(rx);
    }

    pub fn close(&mut self) {
        self.open = false;
        self.question.clear();
        self.answer.clear();
        self.thinking.clear();
        self.scroll.reset();
        self.rx = None;
    }

    /// Only the typewriter moves on its own, and only while it is on screen.
    /// A pending stream is drained by [`Self::poll`], which reports its own
    /// [`Dirty`].
    pub fn cadence(&self) -> Cadence {
        let smooth = self.answer.is_animating()
            || (thinking::reveals_text(self.thinking_lines, CLICK_EXPANDED)
                && self.thinking.is_animating());
        Cadence::when(self.open && smooth, Cadence::SMOOTH)
    }

    pub fn is_open(&self) -> bool {
        self.open
    }

    pub fn poll(&mut self) -> Dirty {
        let Some(ref mut rx) = self.rx else {
            return Dirty::NO;
        };
        let mut dirty = Dirty::NO;
        while let Ok(event) = rx.try_recv() {
            dirty = Dirty::YES;
            match event {
                BtwEvent::TextDelta(text) => self.answer.push(&text),
                BtwEvent::ThinkingDelta(text) => self.thinking.push(&text),
                BtwEvent::Done => {
                    self.rx = None;
                    break;
                }
                BtwEvent::Error(msg) => {
                    self.answer.clear();
                    self.answer.push(&msg);
                    self.rx = None;
                    break;
                }
            }
        }
        dirty
    }

    pub fn scroll(&mut self, delta: i32) {
        self.scroll.scroll(delta);
    }

    pub fn handle_key(&mut self, key_event: KeyEvent) {
        match key_event.code {
            KeyCode::Esc | KeyCode::Enter | KeyCode::Char(' ') => {
                self.close();
            }
            _ => {
                self.scroll.handle_key(key_event);
            }
        }
    }

    pub fn view(&mut self, frame: &mut Frame, area: Rect) -> Rect {
        if !self.open {
            return Rect::default();
        }

        let modal = Modal {
            title: TITLE,
            width_percent: WIDTH_PERCENT,
            min_width: 0,
            max_height_percent: MAX_HEIGHT_PERCENT,
        };
        let padded_width = modal.width(area.width).saturating_sub(BORDER + H_PAD * 2);

        let lines = self.body_lines(padded_width);
        let total = Paragraph::new(lines.clone())
            .wrap(Wrap { trim: false })
            .line_count(padded_width) as u16;
        let (popup, inner) = modal.render(frame, area, total);
        let padded = inset(inner, H_PAD);
        let viewport_h = padded.height;
        self.scroll.update_dimensions(total, viewport_h);
        let scroll = self.scroll.offset();

        let paragraph = Paragraph::new(lines)
            .wrap(Wrap { trim: false })
            .scroll((scroll, 0));
        frame.render_widget(paragraph, padded);

        if total > viewport_h {
            render_vertical_scrollbar(frame, inner, u32::from(total), u32::from(scroll));
        }

        popup
    }

    /// Question, then the reasoning, then the answer. Kept out of [`Self::view`]
    /// because the height pass and the paint pass have to agree on the lines.
    fn body_lines(&mut self, width: u16) -> Vec<Line<'static>> {
        self.restyle_on_theme_change();
        let theme = theme::current();
        let mut lines = vec![
            Line::from(Span::styled(
                format!("Q: {}", self.question),
                theme.tool_dim,
            )),
            Line::default(),
        ];
        if !self.thinking.is_empty() {
            let collapsed = thinking::collapsed_view(
                thinking::tail_rows(self.thinking_lines, CLICK_EXPANDED),
                self.thinking.line_count(),
                CLICKABLE,
                |rows| self.thinking.render_tail(rows, width).map(<[_]>::to_vec),
            );
            match collapsed {
                Some(collapsed) => lines.extend(collapsed),
                None => lines.extend_from_slice(self.thinking.render_lines(width)),
            }
            lines.push(Line::default());
        }
        lines.extend_from_slice(self.answer.render_lines(width));
        lines
    }

    fn restyle_on_theme_change(&mut self) {
        let generation = theme::generation();
        if self.theme_generation == generation {
            return;
        }
        self.theme_generation = generation;
        let thinking = thinking_style();
        let answer = assistant_style();
        self.thinking
            .set_style(thinking.label, thinking.text_style, thinking.label_style());
        self.answer
            .set_style("", answer.text_style, answer.label_style());
    }
}

impl Overlay for BtwModal {
    fn is_prompting(&self) -> bool {
        self.is_open()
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
