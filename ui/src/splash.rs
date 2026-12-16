use crate::components::keybindings::key;
use crate::theme;
use ratatui::buffer::Buffer;
use ratatui::layout::Rect;
use ratatui::style::{Color, Modifier, Style};

const LOGO: &str = "Theodore";
const TAGLINE: &str = "A Lean Agent";
const HELP_SEGMENTS: &[(&str, bool)] = &[
    (key::HELP.label, true),
    (" Help", false),
];

pub struct Splash;

impl Default for Splash {
    fn default() -> Self {
        Self
    }
}

impl Splash {
    pub fn new(_animate: bool) -> Self {
        Self
    }

    pub fn poll_update(&mut self, _latest: Option<&'static str>) -> crate::repaint::Dirty {
        crate::repaint::Dirty::NO
    }

    pub fn cadence(&self) -> crate::repaint::Cadence {
        crate::repaint::Cadence::IDLE
    }

    pub fn render(
        &self,
        area: Rect,
        buf: &mut Buffer,
        accent: Color,
        _lua_commands: &[lua::LuaCommandInfo],
    ) {
        if area.width < 20 || area.height < 5 {
            return;
        }

        let logo_x = area.x + area.width.saturating_sub(LOGO.len() as u16) / 2;
        let logo_y = area.y + area.height / 2;
        let tag_y = logo_y + 1;
        let help_y = tag_y + 2;

        let theme = theme::current();
        let bg = theme.background;
        let logo_style = Style::new().fg(accent).bg(bg).add_modifier(Modifier::BOLD);
        let tag_style = Style::new().fg(theme.foreground).bg(bg);
        let help_style = Style::new().fg(theme.foreground).bg(bg);

        for (col, ch) in LOGO.chars().enumerate() {
            let x = logo_x + col as u16;
            if x < area.x + area.width && logo_y < area.y + area.height
                && let Some(cell) = buf.cell_mut((x, logo_y)) {
                    cell.set_char(ch).set_style(logo_style);
                }
        }

        for (col, ch) in TAGLINE.chars().enumerate() {
            let x = area.x + area.width.saturating_sub(TAGLINE.chars().count() as u16) / 2 + col as u16;
            if x < area.x + area.width && tag_y < area.y + area.height
                && let Some(cell) = buf.cell_mut((x, tag_y)) {
                    cell.set_char(ch).set_style(tag_style);
                }
        }

        let total_width: u16 = HELP_SEGMENTS.iter().map(|(s, _)| s.len() as u16).sum();
        let help_x = area.x + area.width.saturating_sub(total_width) / 2;
        let mut x = help_x;
        for &(text, highlighted) in HELP_SEGMENTS {
            let style = if highlighted {
                Style::new().fg(accent).bg(bg)
            } else {
                help_style
            };
            for ch in text.chars() {
                if x >= area.x + area.width || help_y >= area.y + area.height {
                    break;
                }
                if let Some(cell) = buf.cell_mut((x, help_y)) {
                    cell.set_char(ch).set_style(style);
                }
                x += 1;
            }
        }
    }
}
