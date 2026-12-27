use crate::components::ModalScroll;
use crate::components::Overlay;
use crate::components::hint_footer;
use crate::components::input::{InputAction, InputBox, Placeholder};
use crate::components::modal::{BORDER, Modal, inset};
use crate::components::scrollbar::render_vertical_scrollbar;
use crate::components::streaming_content::StreamingContent;
use crate::components::thinking;
use crate::components::tool_display::{assistant_style, thinking_style};
use crate::theme;

use config::ThinkingLines;

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use lua::InputMode;
use ratatui::Frame;
use ratatui::layout::{Position, Rect};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Paragraph, Wrap};
use storage::input_history::InputHistory;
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
const VIEW_HINTS: &[(&str, &str)] = &[("Enter", "follow up"), ("q", "close"), ("↑/↓", "scroll")];
const TYPING_HINTS: &[(&str, &str)] = &[("Enter", "send"), ("Esc", "back")];
const QUEUE_HINTS: &[(&str, &str)] = &[("Enter", "queue"), ("Esc", "back")];
const STREAMING_HINTS: &[(&str, &str)] = &[("Esc", "back")];

#[derive(Debug, PartialEq)]
pub enum BtwEvent {
    TextDelta(String),
    ThinkingDelta(String),
    Done,
    Error(String),
}

struct BtwTurn {
    question: String,
    answer: StreamingContent,
    thinking: StreamingContent,
    /// An error answer is shown, but never replayed as history for a
    /// follow-up: the model did not say it.
    failed: bool,
}

pub struct BtwModal {
    open: bool,
    turns: Vec<BtwTurn>,
    ms_per_char: u64,
    /// The follow-up box, shown only while typing. The same [`InputBox`] as
    /// the chat, so it draws the same top and bottom lines.
    input: InputBox,
    typing: bool,
    /// A follow-up sent while the current answer was still streaming. It
    /// goes out as soon as that answer finishes, instead of being dropped.
    pending: Option<String>,
    /// Same setting as the transcript, so thinking looks the same in both.
    thinking_lines: ThinkingLines,
    /// `StreamingContent` keeps its styles by value and the modal outlives any
    /// number of theme switches, so this is what tells us to hand it new ones.
    theme_generation: u64,
    scroll: ModalScroll,
    rx: Option<Receiver<BtwEvent>>,
}

impl BtwModal {
    pub fn new(ms_per_char: u64, thinking_lines: ThinkingLines, max_input_lines: u32) -> Self {
        Self {
            open: false,
            turns: Vec::new(),
            ms_per_char,
            input: InputBox::new(InputHistory::default(), max_input_lines),
            typing: false,
            pending: None,
            thinking_lines,
            theme_generation: theme::generation(),
            scroll: ModalScroll::new(),
            rx: None,
        }
    }

    fn turn(question: &str, ms_per_char: u64) -> BtwTurn {
        let thinking = thinking_style();
        let answer = assistant_style();
        BtwTurn {
            question: question.to_string(),
            answer: StreamingContent::new("", answer.text_style, answer.label_style(), ms_per_char),
            thinking: StreamingContent::new(
                thinking.label,
                thinking.text_style,
                thinking.label_style(),
                ms_per_char,
            ),
            failed: false,
        }
    }

    pub fn open(&mut self, question: &str, rx: Receiver<BtwEvent>) {
        self.close();
        self.open = true;
        self.turns.push(Self::turn(question, self.ms_per_char));
        self.rx = Some(rx);
    }

    /// Starts the next exchange, returning the finished ones to replay as
    /// context. Only called once the current answer is done, so every
    /// earlier turn is complete.
    pub fn begin_followup(
        &mut self,
        question: &str,
        rx: Receiver<BtwEvent>,
    ) -> Vec<(String, String)> {
        let prior = self
            .turns
            .iter()
            .filter(|turn| !turn.failed)
            .map(|turn| (turn.question.clone(), turn.answer.text().to_string()))
            .collect();
        self.typing = false;
        self.input.discard();
        self.scroll.reset();
        self.turns.push(Self::turn(question, self.ms_per_char));
        self.rx = Some(rx);
        prior
    }

    pub fn close(&mut self) {
        self.open = false;
        self.turns.clear();
        self.typing = false;
        self.pending = None;
        self.input.discard();
        self.scroll.reset();
        self.rx = None;
    }

    /// Only the typewriter moves on its own, and only while it is on screen.
    /// A pending stream is drained by [`Self::poll`], which reports its own
    /// [`Dirty`].
    pub fn cadence(&self) -> Cadence {
        let smooth = self.turns.iter().any(|turn| {
            turn.answer.is_animating()
                || (thinking::reveals_text(self.thinking_lines, CLICK_EXPANDED)
                    && turn.thinking.is_animating())
        });
        Cadence::when(self.open && smooth, Cadence::SMOOTH)
    }

    pub fn is_open(&self) -> bool {
        self.open
    }

    pub fn is_typing(&self) -> bool {
        self.typing
    }

    /// The queued follow-up, taken once the current answer is done. Until
    /// then it stays queued, so a second Enter cannot send past it.
    pub fn take_pending(&mut self) -> Option<String> {
        if self.open && !self.is_streaming() {
            self.pending.take()
        } else {
            None
        }
    }

    fn is_streaming(&self) -> bool {
        self.rx.is_some()
    }

    pub fn poll(&mut self) -> Dirty {
        let Some(ref mut rx) = self.rx else {
            return Dirty::NO;
        };
        let mut dirty = Dirty::NO;
        while let Ok(event) = rx.try_recv() {
            dirty = Dirty::YES;
            match event {
                BtwEvent::TextDelta(text) => {
                    if let Some(turn) = self.turns.last_mut() {
                        turn.answer.push(&text);
                    }
                }
                BtwEvent::ThinkingDelta(text) => {
                    if let Some(turn) = self.turns.last_mut() {
                        turn.thinking.push(&text);
                    }
                }
                BtwEvent::Done => {
                    self.rx = None;
                    break;
                }
                BtwEvent::Error(msg) => {
                    if let Some(turn) = self.turns.last_mut() {
                        turn.answer.clear();
                        turn.answer.push(&msg);
                        turn.failed = true;
                    }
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

    pub fn handle_paste(&mut self, text: &str) {
        if self.typing {
            self.input.handle_paste(text);
        }
    }

    /// `Some` is a follow-up to send; the draft is already taken, so the
    /// caller only has to start the request.
    pub fn handle_key(&mut self, key_event: KeyEvent) -> Option<String> {
        if self.typing {
            if key_event.code == KeyCode::Esc {
                self.typing = false;
                return None;
            }
            return match self.input.handle_key(key_event, InputMode::Insert) {
                // One is already queued: keep this draft, it is not lost.
                InputAction::Submit if self.is_streaming() && self.pending.is_some() => None,
                InputAction::Submit => match self.input.submit() {
                    Some(submission) if !self.is_streaming() => Some(submission.text),
                    Some(submission) => {
                        self.pending = Some(submission.text);
                        self.typing = false;
                        None
                    }
                    None => None,
                },
                _ => None,
            };
        }
        match key_event.code {
            KeyCode::Enter => {
                self.typing = true;
                None
            }
            KeyCode::Esc => {
                self.close();
                None
            }
            KeyCode::Char('q') if key_event.modifiers == KeyModifiers::NONE => {
                self.close();
                None
            }
            _ => {
                self.scroll.handle_key(key_event);
                None
            }
        }
    }

    pub fn view(&mut self, frame: &mut Frame, area: Rect) -> (Rect, Option<Position>) {
        if !self.open {
            return (Rect::default(), None);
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
        let input_h = if self.typing {
            self.input.height(padded_width)
        } else {
            0
        };
        let (popup, inner) = modal.render_with_footer(
            frame,
            area,
            total.saturating_add(input_h),
            Some(hint_footer(self.footer_hints())),
        );
        let padded = inset(inner, H_PAD);
        let input_h = input_h.min(padded.height);
        let transcript_h = padded.height.saturating_sub(input_h);
        self.scroll.update_dimensions(total, transcript_h);
        let scroll = self.scroll.offset();

        let transcript = Rect {
            height: transcript_h,
            ..padded
        };
        let paragraph = Paragraph::new(lines)
            .wrap(Wrap { trim: false })
            .scroll((scroll, 0));
        frame.render_widget(paragraph, transcript);

        if total > transcript_h {
            let scrollbar_area = Rect {
                height: transcript_h,
                ..inner
            };
            render_vertical_scrollbar(frame, scrollbar_area, u32::from(total), u32::from(scroll));
        }

        let caret = if self.typing && input_h > 0 {
            self.input.view(
                frame,
                Rect {
                    y: padded.y + transcript_h,
                    height: input_h,
                    ..padded
                },
                Placeholder::Blank,
                theme::current().input_border,
                None,
            )
        } else {
            None
        };
        (popup, caret)
    }

    fn footer_hints(&self) -> &[(&str, &str)] {
        if !self.typing {
            VIEW_HINTS
        } else if self.is_streaming() && self.pending.is_none() {
            QUEUE_HINTS
        } else if self.is_streaming() {
            STREAMING_HINTS
        } else {
            TYPING_HINTS
        }
    }

    /// Every exchange, oldest first, then the reasoning, then the answer.
    /// Kept out of [`Self::view`] because the height pass and the paint pass
    /// have to agree on the lines.
    fn body_lines(&mut self, width: u16) -> Vec<Line<'static>> {
        self.restyle_on_theme_change();
        let theme = theme::current();
        let mut lines = Vec::new();
        for (i, turn) in self.turns.iter_mut().enumerate() {
            if i > 0 {
                lines.push(Line::default());
            }
            lines.push(Line::from(Span::styled(
                format!("Q: {}", turn.question),
                theme.tool_dim,
            )));
            lines.push(Line::default());
            if !turn.thinking.is_empty() {
                let collapsed = thinking::collapsed_view(
                    thinking::tail_rows(self.thinking_lines, CLICK_EXPANDED),
                    turn.thinking.line_count(),
                    CLICKABLE,
                    |rows| turn.thinking.render_tail(rows, width).map(<[_]>::to_vec),
                );
                match collapsed {
                    Some(collapsed) => lines.extend(collapsed),
                    None => lines.extend_from_slice(turn.thinking.render_lines(width)),
                }
                lines.push(Line::default());
            }
            lines.extend_from_slice(turn.answer.render_lines(width));
        }
        if let Some(pending) = &self.pending {
            lines.push(Line::default());
            lines.push(Line::from(Span::styled(
                format!("Queued: {pending}"),
                theme.tool_dim,
            )));
        }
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
        for turn in &mut self.turns {
            turn.thinking
                .set_style(thinking.label, thinking.text_style, thinking.label_style());
            turn.answer
                .set_style("", answer.text_style, answer.label_style());
        }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
    use tokio::sync::mpsc::channel;

    fn key(code: KeyCode) -> KeyEvent {
        KeyEvent::new(code, KeyModifiers::NONE)
    }

    #[test]
    fn enter_opens_the_follow_up_box_and_q_closes() {
        let mut modal = BtwModal::new(0, ThinkingLines::Never, 5);
        let (tx, rx) = channel(8);
        modal.open("why?", rx);

        assert!(modal.handle_key(key(KeyCode::Enter)).is_none());
        assert!(modal.is_typing());

        modal.handle_key(key(KeyCode::Char('q')));
        // Still streaming: Enter queues the draft instead of sending it.
        assert!(modal.handle_key(key(KeyCode::Enter)).is_none());
        assert!(!modal.is_typing());
        assert!(modal.take_pending().is_none());

        tx.try_send(BtwEvent::Done).unwrap();
        assert_eq!(modal.poll(), Dirty::YES);
        assert_eq!(modal.take_pending(), Some("q".to_string()));
        assert!(modal.take_pending().is_none());

        modal.handle_key(key(KeyCode::Char('q')));
        assert!(!modal.is_open());
    }

    #[test]
    fn enter_sends_immediately_once_the_answer_is_done() {
        let mut modal = BtwModal::new(0, ThinkingLines::Never, 5);
        let (tx, rx) = channel(8);
        modal.open("why?", rx);
        tx.try_send(BtwEvent::Done).unwrap();
        assert_eq!(modal.poll(), Dirty::YES);

        modal.handle_key(key(KeyCode::Enter));
        modal.handle_key(key(KeyCode::Char('m')));
        assert_eq!(modal.handle_key(key(KeyCode::Enter)), Some("m".to_string()));
        assert!(modal.take_pending().is_none());
    }
}