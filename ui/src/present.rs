//! Draws one frame and parks the hidden cursor on the input caret.
//!
//! macOS puts IME preedit text at the hardware cursor, so the cursor must sit
//! on the caret. It stays hidden, because a visible one would flip the already
//! reversed caret cell back. While the diff writes cells, the cursor walks over
//! every one of them and the IME follows. So the diff and the park share one
//! synchronized update, and on terminals that honor it the IME only sees the
//! final position. If a frame dies midway, teardown closes the update.
//!
//! The cursor is hidden right after the update begins. The previous frame may
//! have left it shown, and ratatui writes the diff before it hides it, so on
//! terminals that ignore the update a visible cursor would run over every
//! cell.
//!
//! `Frame::set_cursor_position` cannot do the park, since ratatui shows the
//! cursor whenever a frame sets one. So we move it after the draw.
//!
//! Where nothing paints a caret, the chat input, the parked cursor is shown
//! instead, in the shape a plugin asked for if one did.

use std::io::{self, Write};

use crossterm::cursor::{Hide, SetCursorStyle, Show};
use crossterm::terminal::{BeginSynchronizedUpdate, EndSynchronizedUpdate};
use crossterm::{execute, queue};
use ratatui::backend::CrosstermBackend;
use ratatui::layout::Position;
use ratatui::{Frame, Terminal};

use crate::terminal::mark_cursor_styled;

/// Where the cursor goes after a frame. Not `shown` where the caret is
/// painted, so the cursor stays parked out of sight. `style` is None until a
/// plugin sets a shape, so the terminal keeps its own.
pub(crate) struct Caret {
    pub position: Position,
    pub shown: bool,
    pub style: Option<SetCursorStyle>,
}

pub(crate) fn present<W: Write>(
    terminal: &mut Terminal<CrosstermBackend<W>>,
    render: impl FnOnce(&mut Frame) -> Option<Caret>,
) -> io::Result<()> {
    queue!(terminal.backend_mut(), BeginSynchronizedUpdate, Hide)?;
    let mut caret = None;
    terminal.draw(|frame| caret = render(frame))?;
    if let Some(caret) = caret {
        terminal.set_cursor_position(caret.position)?;
        if caret.shown {
            if let Some(style) = caret.style {
                queue!(terminal.backend_mut(), style)?;
                mark_cursor_styled();
            }
            queue!(terminal.backend_mut(), Show)?;
        }
    }
    execute!(terminal.backend_mut(), EndSynchronizedUpdate)
}
