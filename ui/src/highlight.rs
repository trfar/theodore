use crate::theme;

use highlight::StyledSegment;
use ratatui::style::{Modifier, Style};
use ratatui::text::Span;

pub use highlight::TAB_SPACES;

pub(crate) fn warmup() {
    refresh_syntax_theme();
    highlight::warmup();
}

pub(crate) fn is_ready() -> bool {
    highlight::is_ready()
}

/// Also publishes every named style to Lua, behind `project.ui.theme_style`.
pub(crate) fn refresh_syntax_theme() {
    let theme = theme::current();
    highlight::set_theme(theme.syntax.clone());
    highlight::set_ui_styles(
        theme::STYLE_NAMES
            .iter()
            .map(|name| ((*name).to_owned(), ui_style(theme::style_by_name(name))))
            .collect(),
    );
}

fn ui_style(style: Style) -> highlight::UiStyle {
    let has = |m: Modifier| style.add_modifier.contains(m);
    highlight::UiStyle {
        fg: style.fg.map(theme::segment_color),
        bg: style.bg.map(theme::segment_color),
        bold: has(Modifier::BOLD),
        italic: has(Modifier::ITALIC),
        underline: has(Modifier::UNDERLINED),
        dim: has(Modifier::DIM),
        strikethrough: has(Modifier::CROSSED_OUT),
        reversed: has(Modifier::REVERSED),
    }
}

pub fn highlight_line(hl: &mut highlight::Highlighter, text: &str) -> Vec<Span<'static>> {
    hl.highlight_line(text)
        .into_iter()
        .map(|seg| {
            let style = convert_segment(&seg);
            Span::styled(seg.text, style)
        })
        .collect()
}

pub fn fallback_span(text: &str) -> Span<'static> {
    Span::styled(
        highlight::normalize_text(text),
        theme::current().code_block,
    )
}

pub fn highlight_ansi(lang: &str, code: &str) -> String {
    let theme = theme::current();
    highlight::set_theme(theme.syntax.clone());
    highlight::highlight_ansi(lang, code, theme::segment_color(theme.background))
}

fn convert_segment(seg: &StyledSegment) -> Style {
    let mut style = theme::segment_style(seg.fg);
    if seg.bold {
        style = style.add_modifier(Modifier::BOLD);
    }
    if seg.italic {
        style = style.add_modifier(Modifier::ITALIC);
    }
    if seg.underline {
        style = style.add_modifier(Modifier::UNDERLINED);
    }
    style
}
