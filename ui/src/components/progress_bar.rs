use ratatui::Frame;
use ratatui::layout::Rect;
use ratatui::style::{Color, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;

const BAR_CHAR: &str = "━";
const UNFILLED_COLOR: Color = Color::DarkGray;

pub struct ProgressBarConfig<'a> {
    pub ratio: f64,
    pub style: Style,
    pub cache_ratio: f64,
    pub cache_style: Style,
    pub label: Option<&'a str>,
    pub label_style: Option<Style>,
    pub bar_width: u16,
}

pub fn render(frame: &mut Frame, area: Rect, config: &ProgressBarConfig<'_>) {
    if area.is_empty() {
        return;
    }

    let ratio = config.ratio.clamp(0.0, 1.0);
    let cache_ratio = config.cache_ratio.clamp(0.0, 1.0);
    let width = config.bar_width as usize;
    let filled = (ratio * width as f64).round() as usize;
    let cache_filled = (cache_ratio * width as f64).round() as usize;
    let cache_filled = cache_filled.min(filled);

    let mut spans = Vec::with_capacity(width);

    if let Some(label) = config.label {
        let style = config.label_style.unwrap_or_default();
        spans.push(Span::styled(label, style));
    }

    for i in 0..width {
        let style = if i < cache_filled {
            config.cache_style
        } else if i < filled {
            config.style
        } else {
            Style::new().fg(UNFILLED_COLOR)
        };
        spans.push(Span::styled(BAR_CHAR, style));
    }

    frame.render_widget(Paragraph::new(Line::from(spans)), area);
}
