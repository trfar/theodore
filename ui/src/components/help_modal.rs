use crate::components::ModalScroll;
use crate::components::Overlay;
use crate::components::keybindings::{
    ALT_SEP, KEYBINDS, KeybindContext, ResolvedLabel, all_contexts, key,
};
use crate::components::modal::{BORDER, Modal};
use crate::components::scrollbar::render_vertical_scrollbar;
use crate::theme;

use crossterm::event::{KeyCode, KeyEvent};
use lua::{BuiltinAction, InputMode, KeymapEntry, KeymapReader};
use ratatui::Frame;
use ratatui::layout::Rect;
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;
use strum::VariantNames;
use unicode_width::UnicodeWidthStr;

const TITLE: &str = " Keybindings ";
const KEY_COL_GAP: usize = 2;
/// Every section title and row starts here, so no section sits further right
/// than another.
const PREFIX: &str = "  ";
const PLUGIN_KEYS_TITLE: &str = "Plugin Keys";
const ACTIONS_TITLE: &str = "Actions";
const BUILTIN_OWNER: &str = "built-in";
const NO_DESC: &str = "-";
const BOTH_MODES: &str = "n i";
const MODES_WIDTH: usize = BOTH_MODES.len();

const INPUT_PREFIXES: &[(&str, &str)] = &[
    ("!", "Run shell command (visible to agent)"),
    ("!!", "Run shell command (hidden from agent)"),
];

pub struct HelpModal {
    open: bool,
    scroll: ModalScroll,
}

/// The one description column every list in the modal renders into: names are
/// padded so every description starts at `desc_col`, whatever the widest name
/// in the modal turns out to be. Sections ask the column instead of computing
/// a width of their own, so no list can drift.
#[derive(Clone, Copy)]
struct KeyColumn {
    /// The column every description starts at, counted from the start of a row.
    desc_col: usize,
}

impl KeyColumn {
    /// Sits one gap past the widest name any list holds, counted after the
    /// row prefix every section starts at.
    fn new(longest_name: usize) -> Self {
        Self {
            desc_col: longest_name + KEY_COL_GAP + UnicodeWidthStr::width(PREFIX),
        }
    }

    /// How wide the name column is for rows starting at [`PREFIX`].
    fn name_width(&self) -> usize {
        self.desc_col.saturating_sub(UnicodeWidthStr::width(PREFIX))
    }
}

/// A section title, at the one prefix every section shares.
fn section_line(title: &str) -> Line<'static> {
    Line::from(Span::styled(
        format!("{PREFIX}{title}"),
        theme::current().keybind_section,
    ))
}

/// A row's description span: the text that follows the name column.
fn desc_span(desc: &str) -> Span<'static> {
    Span::styled(desc.to_owned(), theme::current().keybind_desc)
}

/// A keybind row: its label padded to the one key column, its description on
/// the shared column after it.
fn keybind_line(column: KeyColumn, label: ResolvedLabel, desc: &str) -> Line<'static> {
    let theme = theme::current();
    let pad = column.name_width();
    let mut spans = match label {
        ResolvedLabel::Single(s) => {
            let trailing = pad.saturating_sub(UnicodeWidthStr::width(s));
            vec![Span::styled(
                format!("{PREFIX}{s}{:trailing$}", ""),
                theme.keybind_key,
            )]
        }
        ResolvedLabel::Alt(a, b) => multi_key_spans(&[a, b], pad, &theme),
        ResolvedLabel::Multi(keys) => multi_key_spans(keys, pad, &theme),
    };
    spans.push(desc_span(desc));
    Line::from(spans)
}

fn multi_key_spans(
    keys: &[&'static str],
    pad: usize,
    theme: &crate::theme::Theme,
) -> Vec<Span<'static>> {
    let sep_w = UnicodeWidthStr::width(ALT_SEP);
    let content_w: usize = keys
        .iter()
        .map(|k| UnicodeWidthStr::width(*k))
        .sum::<usize>()
        + sep_w * keys.len().saturating_sub(1);
    let trailing = pad.saturating_sub(content_w);
    let mut spans = Vec::with_capacity(keys.len() * 2);
    for (i, k) in keys.iter().enumerate() {
        if i > 0 {
            spans.push(Span::styled(ALT_SEP, theme.keybind_desc));
        }
        let text = if i == 0 && i == keys.len() - 1 {
            format!("{PREFIX}{k}{:trailing$}", "")
        } else if i == 0 {
            format!("{PREFIX}{k}")
        } else if i == keys.len() - 1 {
            format!("{k}{:trailing$}", "")
        } else {
            (*k).to_string()
        };
        spans.push(Span::styled(text, theme.keybind_key));
    }
    spans
}

/// A plugin list row: its name padded to the one key column, its text — the
/// modes and owner, or the action's owner — on the shared column after it.
fn entry_line(column: KeyColumn, name: &str, rest: &str) -> Line<'static> {
    let trailing = column.name_width().saturating_sub(UnicodeWidthStr::width(name));
    Line::from(vec![
        Span::styled(
            format!("{PREFIX}{name}{:trailing$}", ""),
            theme::current().keybind_key,
        ),
        desc_span(rest),
    ])
}

/// A key a plugin holds, in the modes where its binding is the one that fires.
struct PluginKey<'a> {
    entry: &'a KeymapEntry,
    normal: bool,
    insert: bool,
}

impl PluginKey<'_> {
    fn modes(&self) -> &'static str {
        match (self.normal, self.insert) {
            (true, true) => BOTH_MODES,
            (true, false) => InputMode::Normal.letter(),
            _ => InputMode::Insert.letter(),
        }
    }
}

/// The global bindings that win their key in each mode, newest first like
/// dispatch, so a key two plugins bind shows only the one that fires. One
/// binding set in several modes is one row.
fn plugin_keys(entries: &[KeymapEntry]) -> Vec<PluginKey<'_>> {
    let mut keys: Vec<PluginKey> = Vec::new();
    for entry in entries.iter().filter(|e| e.is_global()) {
        let normal = matches!(entry.mode, InputMode::Normal);
        let taken = |k: &PluginKey| if normal { k.normal } else { k.insert };
        if keys.iter().any(|k| k.entry.key == entry.key && taken(k)) {
            continue;
        }
        let same_binding = |k: &PluginKey| {
            k.entry.key == entry.key && k.entry.plugin == entry.plugin && k.entry.desc == entry.desc
        };
        let at = keys.iter().position(same_binding).unwrap_or_else(|| {
            keys.push(PluginKey {
                entry,
                normal: false,
                insert: false,
            });
            keys.len() - 1
        });
        let row = &mut keys[at];
        row.normal |= normal;
        row.insert |= !normal;
    }
    keys
}

/// A list row: its name, and the text that follows it on the description
/// column — a key's notation and modes, or an action's owner.
type PluginRow = (String, String);

/// Who answers each key plugins took, and every action `project.ui.action`
/// can run, with its owner. Built from the published snapshots on every frame
/// the modal is open, which is a walk over a few dozen bindings. Their names
/// feed the modal's one key column, so a long plugin name widens every list,
/// never just one.
fn plugin_rows(keymaps: &KeymapReader) -> (Vec<PluginRow>, Vec<PluginRow>) {
    let snapshot = keymaps.load();
    let keys: Vec<PluginRow> = plugin_keys(&snapshot.entries)
        .into_iter()
        .map(|key| {
            let desc = Some(key.entry.desc.as_str())
                .filter(|desc| !desc.is_empty())
                .unwrap_or(NO_DESC);
            let owner = &key.entry.plugin;
            (
                key.entry.key.notation(),
                format!("{:<MODES_WIDTH$} {desc} ({owner})", key.modes()),
            )
        })
        .collect();
    let actions = keymaps.actions();
    let builtins = BuiltinAction::VARIANTS
        .iter()
        .map(|name| (*name, BUILTIN_OWNER));
    let plugins = actions.iter().map(|a| (a.name.as_ref(), a.plugin.as_ref()));
    let actions: Vec<PluginRow> = builtins
        .chain(plugins)
        .map(|(name, owner)| (name.to_owned(), owner.to_owned()))
        .collect();
    (keys, actions)
}

/// The two plugin lists, each a title and its rows on the modal's one key
/// column.
fn plugin_lines(
    keys: &[PluginRow],
    actions: &[PluginRow],
    column: KeyColumn,
) -> Vec<Line<'static>> {
    let mut lines = Vec::new();
    for (title, rows) in [(PLUGIN_KEYS_TITLE, keys), (ACTIONS_TITLE, actions)] {
        if rows.is_empty() {
            continue;
        }
        lines.push(Line::default());
        lines.push(section_line(title));
        for (name, rest) in rows {
            lines.push(entry_line(column, name, rest));
        }
    }
    lines
}

/// Every line the modal renders: the keybind sections, then the plugin lists.
/// All of them pad through one [`KeyColumn`], built from the widest name in
/// the whole modal, so every description starts on the same column and no
/// section sits further right than another.
fn modal_lines(keymaps: &KeymapReader) -> (Vec<Line<'static>>, KeyColumn) {
    let (keys, actions) = plugin_rows(keymaps);
    let longest = KEYBINDS
        .iter()
        .filter(|kb| kb.platform.is_visible())
        .map(|kb| kb.label.resolve().display_width())
        .chain(
            keys.iter()
                .chain(&actions)
                .map(|(name, _)| UnicodeWidthStr::width(name.as_str())),
        )
        .max()
        .unwrap_or(0);
    let column = KeyColumn::new(longest);

    let mut lines = Vec::new();
    let mut first = true;
    for ctx in all_contexts() {
        if ctx.parent().is_some() {
            continue;
        }
        if !first {
            lines.push(Line::default());
        }
        first = false;

        lines.push(section_line(ctx.label()));

        for kb in KEYBINDS
            .iter()
            .filter(|kb| kb.context == ctx && kb.platform.is_visible())
        {
            lines.push(keybind_line(column, kb.label.resolve(), kb.description));
        }

        for child in all_contexts() {
            if child.parent() != Some(ctx) {
                continue;
            }
            let child_binds: Vec<_> = KEYBINDS
                .iter()
                .filter(|kb| kb.context == child && kb.platform.is_visible())
                .collect();
            if child_binds.is_empty() {
                continue;
            }
            lines.push(Line::default());
            lines.push(section_line(child.label()));
            for kb in child_binds {
                lines.push(keybind_line(column, kb.label.resolve(), kb.description));
            }
        }

        if ctx == KeybindContext::Editing {
            lines.push(Line::default());
            lines.push(section_line("Input Prefixes"));
            for &(pfx, desc) in INPUT_PREFIXES {
                lines.push(keybind_line(column, ResolvedLabel::Single(pfx), desc));
            }
        }
    }

    lines.extend(plugin_lines(&keys, &actions, column));
    (lines, column)
}

impl HelpModal {
    pub fn new() -> Self {
        Self {
            open: false,
            scroll: ModalScroll::new_top(),
        }
    }

    pub fn is_open(&self) -> bool {
        self.open
    }

    pub fn toggle(&mut self) {
        self.open = !self.open;
        self.scroll.reset();
    }

    pub fn close(&mut self) {
        self.open = false;
        self.scroll.reset();
    }

    pub fn scroll(&mut self, delta: i32) {
        self.scroll.scroll(delta);
    }

    pub fn handle_key(&mut self, key_event: KeyEvent) -> bool {
        let close = key_event.code == KeyCode::Esc
            || key::HELP.matches(key_event)
            || key::QUIT.matches(key_event);
        if close {
            self.close();
            return true;
        }
        self.scroll.handle_key(key_event);
        true
    }

    pub fn view(&mut self, frame: &mut Frame, area: Rect, keymaps: &KeymapReader) -> Rect {
        if !self.open {
            return Rect::default();
        }

        let (lines, _) = modal_lines(keymaps);

        let total = lines.len() as u16;
        let content_cols = lines.iter().map(Line::width).max().unwrap_or(0) as u16;
        let modal = Modal {
            title: TITLE,
            width_percent: 50,
            min_width: content_cols + BORDER,
            max_height_percent: 80,
        };
        let (popup, inner) = modal.render(frame, area, total);
        let viewport_h = inner.height;
        self.scroll.update_dimensions(total, viewport_h);
        let scroll = self.scroll.offset();

        let paragraph = Paragraph::new(lines).scroll((scroll, 0));
        frame.render_widget(paragraph, inner);

        if total > viewport_h {
            render_vertical_scrollbar(frame, inner, u32::from(total), u32::from(scroll));
        }

        popup
    }
}

impl Overlay for HelpModal {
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

#[cfg(test)]
mod tests {
    use super::*;
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;

    /// The column a line's first description text starts at, or None when the
    /// text is not on the line. Descriptions all render in `keybind_desc`,
    /// after the key column, so every list must agree on this column.
    fn desc_column(buf: &ratatui::buffer::Buffer, needle: &str) -> Option<u16> {
        for y in 0..buf.area.height {
            let mut line = String::new();
            for x in 0..buf.area.width {
                line.push_str(buf[(x, y)].symbol());
            }
            if let Some(byte) = line.find(needle) {
                return Some(line[..byte].chars().count() as u16);
            }
        }
        None
    }

    /// The column a rendered row's description starts at: everything before
    /// its last span. Section titles hold a single span and are not rows.
    fn row_desc_col(line: &Line) -> Option<usize> {
        if line.spans.len() < 2 {
            return None;
        }
        Some(line.spans[..line.spans.len() - 1].iter().map(Span::width).sum())
    }

    #[test]
    fn plugin_sections_share_the_keybind_description_column() {
        let backend = TestBackend::new(140, 120);
        let mut terminal = Terminal::new(backend).unwrap();
        let mut modal = HelpModal::new();
        modal.toggle();
        let keymaps = KeymapReader::empty();
        terminal
            .draw(|frame| {
                modal.view(frame, frame.area(), &keymaps);
            })
            .unwrap();
        let buf = terminal.backend().buffer().clone();

        let keybind_col = desc_column(&buf, "Show keybindings").expect("keybind desc");
        let action_col = desc_column(&buf, "built-in").expect("action desc");
        assert_eq!(
            keybind_col, action_col,
            "the Actions list must sit on the same description column as the keybind sections"
        );
    }

    #[test]
    fn every_row_sits_on_the_one_key_column() {
        let (lines, column) = modal_lines(&KeymapReader::empty());
        let desc_col = column.desc_col;
        let mut rows = 0;
        for line in &lines {
            if let Some(col) = row_desc_col(line) {
                assert_eq!(
                    col, desc_col,
                    "a row's description drifted off the shared column: {:?}",
                    line.spans.last().map(|s| s.content.as_ref())
                );
                rows += 1;
            }
        }
        assert!(rows > 0, "no rows rendered at all");
    }

    #[test]
    fn every_section_sits_at_the_one_prefix() {
        let (lines, _) = modal_lines(&KeymapReader::empty());
        for line in &lines {
            let Some(first) = line.spans.first() else {
                continue;
            };
            let text = first.content.as_ref();
            assert!(
                text.starts_with(PREFIX) && !text.starts_with(&format!("{PREFIX} ")),
                "a section sits further right than the others: {text:?}"
            );
        }
    }

    #[test]
    fn a_long_plugin_name_widens_every_section_together() {
        let long = "x".repeat(80);
        let column = KeyColumn::new(UnicodeWidthStr::width(long.as_str()));

        let keybind_rows: Vec<Line> = KEYBINDS
            .iter()
            .filter(|kb| kb.platform.is_visible())
            .map(|kb| keybind_line(column, kb.label.resolve(), kb.description))
            .collect();
        let plugin_rows = plugin_lines(
            &[(long.clone(), "n i does a thing (plugin)".to_string())],
            &[(long, BUILTIN_OWNER.to_string())],
            column,
        );

        let desc_col = column.desc_col;
        for line in keybind_rows.iter().chain(&plugin_rows) {
            if let Some(col) = row_desc_col(line) {
                assert_eq!(
                    col, desc_col,
                    "a section kept its own column when a plugin name widened the modal"
                );
            }
        }
    }

    #[test]
    fn an_empty_modal_pads_without_underflow() {
        let column = KeyColumn::new(0);
        assert_eq!(column.name_width(), KEY_COL_GAP);
        assert_eq!(column.desc_col, UnicodeWidthStr::width(PREFIX) + KEY_COL_GAP);
    }
}
