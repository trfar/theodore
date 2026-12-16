use std::cmp::Reverse;
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use arc_swap::ArcSwapOption;

use crossterm::event::{KeyCode, KeyEvent};
use config::ClockFormat;
use providers::{Model, TokenUsage, format_tokens};
use storage::sessions::StoredTokenUsage;
use ratatui::Frame;
use ratatui::layout::Rect;
use ratatui::style::Style;
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;

use crate::components::ModalScroll;
use crate::components::keybindings::key;
use crate::components::modal::Modal;
use crate::components::scrollbar::render_vertical_scrollbar;
use crate::repaint::{Dirty, Watch};
use crate::theme;

const TITLE: &str = " Token usage ";
const PREFIX: &str = "  ";
const QUOTA_LABEL: &str = "quota";
const SESSION_LABEL: &str = "this session";
/// Marks the provider the session runs on now, so the bare-id fallback and
/// the selected model's pricing in its section are legible.
const ACTIVE_MARK: &str = " (active)";
const SUB_LABEL_GAP: &str = "   ";
/// Continuation indent aligning quota lines under the value after `quota`.
const QUOTA_CONT: &str = "          ";
const MODEL_COL_MIN: usize = 16;
const NUM_COL: usize = 7;
const COL_GAP: usize = 2;
const NO_USAGE_ENDPOINT: &str = "no usage endpoint";

/// Live provider quota fetch, shared from the event loop. A detached task
/// drops the answer into the slot, and [`UsageModal::poll`] is what notices.
#[derive(Clone)]
pub enum UsageFetchState {
    Unsupported,
}

/// One provider's quota, keyed by slug, so `/usage` can show a balance for every
/// provider a session billed, not just the active one.
#[derive(Clone)]
pub struct ProviderQuota {
    pub slug: Arc<str>,
    pub state: UsageFetchState,
}

pub struct UsageModalContext<'a> {
    pub total: &'a TokenUsage,
    pub by_model: &'a HashMap<String, StoredTokenUsage>,
    pub model: &'a Model,
    pub clock_format: ClockFormat,
}

pub struct UsageModal {
    open: bool,
    scroll: ModalScroll,
    quota: Watch<Vec<ProviderQuota>>,
}

impl UsageModal {
    pub fn new() -> Self {
        Self {
            open: false,
            scroll: ModalScroll::new_top(),
            quota: Watch::default(),
        }
    }

    /// Picks up a finished quota fetch. Nothing wakes the loop when the task
    /// stores its result, so an unpolled modal sits on `Loading` until the
    /// user happens to press a key.
    pub fn poll(&mut self, slot: &ArcSwapOption<Vec<ProviderQuota>>) -> Dirty {
        if !self.open {
            return Dirty::NO;
        }
        self.quota.poll(slot.load_full())
    }

    pub fn is_open(&self) -> bool {
        self.open
    }

    /// Keeps the last answer: `/usage` refetches on every open, and until that
    /// lands it beats a blank panel.
    pub fn close(&mut self) {
        self.open = false;
        self.scroll.reset();
    }

    pub fn scroll(&mut self, delta: i32) {
        self.scroll.scroll(delta);
    }

    pub fn handle_key(&mut self, key_event: KeyEvent) {
        if key_event.code == KeyCode::Esc || key::QUIT.matches(key_event) {
            self.close();
        }
        self.scroll.handle_key(key_event);
    }

    pub fn view(&mut self, frame: &mut Frame, area: Rect, ctx: &UsageModalContext) -> Rect {
        if !self.open {
            return Rect::default();
        }

        let theme = theme::current();
        let lines = build_lines(ctx, self.quota.get(), &theme);

        let total = lines.len() as u16;
        let modal = Modal {
            title: TITLE,
            width_percent: 60,
            min_width: 0,
            max_height_percent: 70,
        };
        let (popup, inner) = modal.render(frame, area, total);
        let viewport_h = inner.height;
        self.scroll.update_dimensions(total, viewport_h);
        let scroll = self.scroll.offset();

        frame.render_widget(Paragraph::new(lines).scroll((scroll, 0)), inner);

        if total > viewport_h {
            render_vertical_scrollbar(frame, inner, u32::from(total), u32::from(scroll));
        }

        let hint = Line::from(vec![
            Span::raw(" "),
            Span::styled("Ctrl+R", theme.keybind_key),
            Span::styled(" reload ", theme.tool_dim),
        ]);
        let hint_w = hint.width() as u16;
        let hint_area = Rect {
            x: popup.x + popup.width.saturating_sub(hint_w + 1),
            y: popup.y + popup.height.saturating_sub(1),
            width: hint_w,
            height: 1,
        };
        frame.render_widget(Paragraph::new(hint), hint_area);

        popup
    }
}

fn build_lines(
    ctx: &UsageModalContext,
    quotas: Option<&Vec<ProviderQuota>>,
    theme: &crate::theme::Theme,
) -> Vec<Line<'static>> {
    let mut lines: Vec<Line> = Vec::new();
    let fg = Style::new().fg(theme.foreground);

    lines.push(Line::from(Span::styled(
        format!("{PREFIX}Session total"),
        theme.keybind_section,
    )));

    lines.push(Line::from(totals_row(ctx.total, theme)));

    let current = ctx.model.provider.as_ref();

    // One section per provider: the `quota` sub-section lives under the
    // provider name, the model table follows after a blank line. The provider
    // comes from the `provider/id` row key; only a provider-less
    // `add_model_usage` (never a real turn) can leave a slash-less key, which
    // reads as the current provider's.
    let mut groups: BTreeMap<&str, Vec<(&String, &StoredTokenUsage)>> = BTreeMap::new();
    for (id, usage) in ctx.by_model {
        let provider = id.split_once('/').map_or(current, |(p, _)| p);
        groups.entry(provider).or_default().push((id, usage));
    }

    let mut order: Vec<&str> = Vec::new();
    if let Some(quotas) = quotas {
        for q in quotas {
            let slug: &str = &q.slug;
            if !order.contains(&slug) {
                order.push(slug);
            }
        }
    }
    for provider in groups.keys().copied() {
        if !order.contains(&provider) {
            order.push(provider);
        }
    }
    order.sort_by_key(|provider| provider_display(provider));

    for provider in order {
        let quota = quotas.and_then(|qs| qs.iter().find(|q| &*q.slug == provider));
        let rows = groups.get_mut(provider).filter(|rows| !rows.is_empty());
        if quota.is_none() && rows.is_none() {
            continue;
        }
        let active = provider == current;
        lines.push(Line::default());
        lines.push(Line::from(Span::styled(
            format!(
                "{PREFIX}{}{}",
                provider_display(provider),
                if active { ACTIVE_MARK } else { "" }
            ),
            theme.keybind_section,
        )));

        if let Some(q) = quota {
            lines.extend(quota_block(&q.state, theme, ctx.clock_format));
        }

        let Some(rows) = rows else { continue };
        rows.sort_by_key(|(_, usage)| Reverse(usage.total()));
        let model_w = model_col_width(rows.iter().map(|(id, _)| model_display(id)));
        lines.push(Line::default());
        lines.push(sublabel(SESSION_LABEL, theme));
        lines.push(Line::from(header_row(model_w, theme)));
        for (id, usage) in rows.iter() {
            lines.push(Line::from(model_row(
                model_display(id),
                usage,
                model_w,
                fg,
                theme.status_dim,
            )));
        }
    }

    lines
}

/// The provider's quota under its `quota` sub-label: the label rides the
/// first line, later lines align under the value column.
fn quota_block(
    state: &UsageFetchState,
    theme: &crate::theme::Theme,
    _clock: ClockFormat,
) -> Vec<Line<'static>> {
    let mut block = quota_lines(state, theme);
    if let Some(first) = block.first_mut() {
        let spans = std::mem::take(&mut first.spans);
        if let Some(head) = spans.first() {
            let rest = head.content.strip_prefix(PREFIX).unwrap_or(&head.content);
            let mut labelled = vec![
                Span::styled(format!("{PREFIX}{QUOTA_LABEL}"), theme.status_dim),
                Span::styled(format!("{SUB_LABEL_GAP}{rest}"), head.style),
            ];
            labelled.extend(spans.into_iter().skip(1));
            *first = Line::from(labelled);
        }
        for line in block.iter_mut().skip(1) {
            line.spans.insert(0, Span::raw(QUOTA_CONT));
        }
    }
    block
}

fn sublabel(name: &str, theme: &crate::theme::Theme) -> Line<'static> {
    Line::from(Span::styled(format!("{PREFIX}{name}"), theme.status_dim))
}

fn totals_row(
    total: &TokenUsage,
    theme: &crate::theme::Theme,
) -> Vec<Span<'static>> {
    vec![
        Span::raw(PREFIX),
        Span::styled(
            format!(
                "in {:<7} out {:<7} cache read {:<7} cache write {:<7} total {:<7}",
                format_tokens(total.input),
                format_tokens(total.output),
                format_tokens(total.cache_read),
                format_tokens(total.cache_creation),
                format_tokens(total.context_tokens()),
            ),
            Style::new().fg(theme.foreground),
        ),
    ]
}

fn model_col_width(names: impl IntoIterator<Item = impl AsRef<str>>) -> usize {
    names
        .into_iter()
        .map(|name| name.as_ref().chars().count())
        .max()
        .unwrap_or(0)
        .max(MODEL_COL_MIN)
}

fn header_row(model_w: usize, theme: &crate::theme::Theme) -> Vec<Span<'static>> {
    let h = |label: &str| Span::styled(format!("{label:>NUM_COL$}"), theme.status_dim);
    let gap = || Span::raw(" ".repeat(COL_GAP));
    vec![
        Span::raw(PREFIX),
        Span::styled(
            format!("{:width$}", "model", width = model_w),
            theme.status_dim,
        ),
        gap(),
        h("in"),
        gap(),
        h("out"),
        gap(),
        h("cache"),
        gap(),
        h("total"),
    ]
}

fn provider_display(slug: &str) -> &str {
    providers::custom::base_spec(slug).map_or(slug, |spec| spec.display_name)
}

/// A row key is a `provider/id` spec; the section heading already names the
/// provider, so the row shows just the model half. A legacy bare id shows whole.
fn model_display(key: &str) -> &str {
    key.split_once('/').map_or(key, |(_, model)| model)
}

fn model_row(
    id: &str,
    usage: &StoredTokenUsage,
    model_w: usize,
    fg: Style,
    _dim: Style,
) -> Vec<Span<'static>> {
    let num = |v: u64| Span::styled(format!("{:>NUM_COL$}", format_tokens(v)), fg);
    let gap = || Span::raw(" ".repeat(COL_GAP));
    vec![
        Span::raw(PREFIX),
        Span::styled(format!("{id:<model_w$}"), fg),
        gap(),
        num(usage.input),
        gap(),
        num(usage.output),
        gap(),
        num(usage.cache_read),
        gap(),
        num(usage.total()),
    ]
}

impl crate::components::Overlay for UsageModal {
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

fn quota_lines(
    state: &UsageFetchState,
    theme: &crate::theme::Theme,
) -> Vec<Line<'static>> {
    let dim = theme.status_dim;
    match state {
        UsageFetchState::Unsupported => vec![Line::from(Span::styled(
            format!("{PREFIX}{NO_USAGE_ENDPOINT}"),
            dim,
        ))],
    }
}
