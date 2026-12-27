use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock};

use arc_swap::{ArcSwap, Guard};
use agent::SpanColor;
use highlight::SegmentColor;
use storage::StateDir;
use ratatui::style::{Color, Modifier, Style};
use serde::Deserialize;
use syntect::highlighting::{
    Color as SynColor, FontStyle, ScopeSelectors, StyleModifier, ThemeItem, ThemeSettings,
};

const DEFAULT_THEME: &str = "cendre";
const BUNDLED_DEFAULT_THEME_LOADS: &str = "the bundled default theme must parse";
const THEMES_DIR: &str = "themes";
const RESERVED_KEYS: &[&str] = &["palette", "ui", "inherits"];

const HELIX_TO_TEXTMATE: &[(&str, &str)] = &[
    ("comment", "comment, comment punctuation.definition.comment"),
    (
        "comment.line",
        "comment.line, comment.line punctuation.definition.comment",
    ),
    (
        "comment.block",
        "comment.block, comment.block punctuation.definition.comment",
    ),
    (
        "comment.line.documentation",
        "comment.line.documentation, comment.line.documentation punctuation.definition.comment",
    ),
    (
        "comment.block.documentation",
        "comment.block.documentation, comment.block.documentation punctuation.definition.comment",
    ),
    ("string", "string, string punctuation.definition.string"),
    (
        "string.regexp",
        "string.regexp, string.regexp punctuation.definition.string",
    ),
    (
        "string.special",
        "string.special, string.quoted.single punctuation.definition.string, string.quoted.double.raw punctuation.definition.string",
    ),
    ("function", "entity.name.function, variable.function"),
    ("function.builtin", "support.function"),
    (
        "function.call",
        "entity.name.function, variable.function, support.function",
    ),
    (
        "function.macro",
        "entity.name.function.macro, support.macro",
    ),
    (
        "function.method",
        "entity.name.function, meta.function-call",
    ),
    ("constructor", "entity.name.function.constructor"),
    (
        "type",
        "entity.name.type, entity.name.class, entity.name.struct, entity.name.enum, entity.name.trait, entity.name.union, entity.name.impl, support.type, support.class, meta.generic",
    ),
    ("type.builtin", "support.type, storage.type.primitive"),
    ("type.enum.variant", "entity.name.type.enum"),
    ("tag", "entity.name.tag"),
    ("tag.attribute", "entity.other.attribute-name"),
    ("tag.delimiter", "punctuation.definition.tag"),
    ("variable", "variable.other"),
    ("variable.builtin", "variable.language"),
    ("variable.parameter", "variable.parameter"),
    (
        "variable.other.member",
        "variable.other.member, variable.other.property",
    ),
    (
        "constant",
        "constant, variable.other.constant, entity.name.constant",
    ),
    ("constant.builtin", "constant.language"),
    (
        "constant.builtin.boolean",
        "constant.language.boolean, constant.language",
    ),
    (
        "constant.character.escape",
        "constant.character.escape, constant.character.escaped",
    ),
    (
        "keyword.storage.type",
        "storage.type, keyword.declaration, keyword.declaration.function, keyword.declaration.class, keyword.declaration.struct, keyword.declaration.enum, keyword.declaration.trait, keyword.declaration.impl",
    ),
    ("keyword.storage.modifier", "storage.modifier"),
    (
        "keyword.function",
        "keyword.declaration.function, storage.type.function",
    ),
    (
        "keyword.control.import",
        "keyword.control.import, keyword.other",
    ),
    ("keyword.return", "keyword.control.return, keyword.control"),
    ("keyword.directive", "meta.preprocessor"),
    ("keyword.control.exception", "keyword.control.exception"),
    ("punctuation", "punctuation, punctuation.accessor.dot"),
    (
        "punctuation.special",
        "punctuation.section.embedded, punctuation.section.interpolation, punctuation.separator.namespace, punctuation.accessor",
    ),
    ("label", "entity.name.label, storage.modifier.lifetime"),
    (
        "attribute",
        "entity.other.attribute-name, meta.annotation, variable.annotation, meta.annotation punctuation.definition.annotation, meta.annotation punctuation.section.group",
    ),
    (
        "namespace",
        "entity.name.namespace, entity.name.module, meta.path",
    ),
    (
        "markup.raw",
        "markup.raw, markup.raw.inline, markup.raw.block",
    ),
    ("markup.link.url", "markup.underline.link"),
    ("operator", "keyword.operator"),
];

pub struct ThemeEntry {
    pub name: &'static str,
    pub toml: &'static str,
}

pub static BUNDLED_THEMES: &[ThemeEntry] = &[ThemeEntry {
    name: "cendre",
    toml: include_str!("themes/cendre.toml"),
}];

static THEME: LazyLock<ArcSwap<Theme>> = LazyLock::new(|| {
    ArcSwap::from_pointee(Theme::load_or_bundled(
        user_themes_dir().as_deref(),
        read_theme_name(),
    ))
});

static GENERATION: AtomicU64 = AtomicU64::new(0);

pub fn current() -> Guard<Arc<Theme>> {
    THEME.load()
}

pub fn set(theme: Theme) {
    // Order matters: install colors before bumping the counter, otherwise a
    // reader could see the new generation but bake with the old palette.
    THEME.store(Arc::new(theme));
    crate::highlight::refresh_syntax_theme();
    GENERATION.fetch_add(1, Ordering::Release);
}

pub fn generation() -> u64 {
    GENERATION.load(Ordering::Acquire)
}

pub fn load_by_name(name: &str) -> Result<Theme, String> {
    load_from(user_themes_dir().as_deref(), name)
}

fn load_from(user_dir: Option<&Path>, name: &str) -> Result<Theme, String> {
    let theme = if let Some(path) = user_dir.map(|dir| dir.join(format!("{name}.toml")))
        && path.is_file()
        && let Ok(toml) = std::fs::read_to_string(&path)
    {
        Theme::from_toml(&toml).map_err(|e| format!("{}: {e}", path.display()))
    } else {
        BUNDLED_THEMES
            .iter()
            .find(|e| e.name == name)
            .map(|e| Theme::from_toml(e.toml))
            .unwrap_or_else(|| Err(format!("unknown theme: {name}")))
    }?;
    Ok(Theme {
        name: name.to_owned(),
        ..theme
    })
}

fn user_themes_dir() -> Option<PathBuf> {
    storage::paths::config_dir()
        .ok()
        .map(|dir| dir.join(THEMES_DIR))
}

pub fn all_theme_names() -> Vec<String> {
    let mut names: Vec<String> = BUNDLED_THEMES.iter().map(|e| e.name.to_owned()).collect();
    if let Some(dir) = user_themes_dir()
        && let Ok(entries) = std::fs::read_dir(&dir)
    {
        let mut user: Vec<String> = entries
            .filter_map(|entry| entry.ok())
            .filter(|entry| entry.path().extension().is_some_and(|ext| ext == "toml"))
            .filter_map(|entry| {
                entry.path().file_stem().map(|stem| stem.to_string_lossy().into_owned())
            })
            .filter(|name| !names.contains(name))
            .collect();
        user.sort();
        names.extend(user);
    }
    names
}

pub fn persist_theme(name: &str) {
    if let Ok(dir) = StateDir::resolve() {
        storage::theme::persist_theme_name(&dir, name);
    }
}

fn read_theme_name() -> Option<String> {
    let dir = StateDir::resolve().ok()?;
    storage::theme::read_theme_name(&dir)
}

pub fn current_theme_name() -> String {
    current().name.clone()
}

/// One list of names feeds both the span lookup and what Lua sees, so a name a
/// plugin can write in a span is always one it can look up too.
macro_rules! named_styles {
    ($t:ident => { $($($name:literal)|+ => $style:expr),+ $(,)? }) => {
        pub const STYLE_NAMES: &[&str] = &[$($($name),+),+];

        pub fn style_by_name(name: &str) -> Style {
            let $t = current();
            match name {
                $($($name)|+ => $style,)+
                _ => Style::default(),
            }
        }
    };
}

named_styles!(t => {
    "dim" | "tool_dim" => t.tool_dim,
    "path" | "tool_path" => t.tool_path,
    "tool" => t.tool,
    "tool_prefix" => t.tool_prefix,
    "tool_success" => t.tool_success,
    "tool_error" => t.tool_error,
    "tool_annotation" => t.tool_annotation,
    "spinner" => t.spinner,
    "thinking" => t.thinking,
    "user_bg" => t.user_bg,
    "user_text" => t.user_text,
    "error" => t.error,
    "bold" => t.bold,
    "italic" => t.italic,
    "bold_italic" => t.bold_italic,
    "inline_code" => t.inline_code,
    "strikethrough" => t.strikethrough,
    "heading" => t.heading,
    "list_marker" => t.list_marker,
    "horizontal_rule" => t.horizontal_rule,
    "code_gutter" => t.code_gutter,
    "table_border" => t.table_border,
    "keyword" | "index_keyword" => t.index_keyword,
    "section" | "index_section" => t.index_section,
    "line_nr" | "index_line_nr" => t.index_line_nr,
    "diff_old" => t.diff_old,
    "diff_new" => t.diff_new,
    "diff_old_sign" => t.diff_old_sign,
    "diff_new_sign" => t.diff_new_sign,
    "diff_line_nr" => t.diff_line_nr,
    "diff_old_line_nr" => t.diff_old_line_nr,
    "diff_new_line_nr" => t.diff_new_line_nr,
    "item" => t.item,
    "item_desc" => t.item_desc,
    "item_selected" | "selected" => t.item_selected,
    "item_match" | "match" => t.item_match,
    "item_match_selected" | "match_selected" => t.item_match_selected,
    "cursor" => t.cursor,
    "background" => Style::new().bg(t.background),
    "foreground" => Style::new().fg(t.foreground),
    "accent" => t.accent,
    "shell_prefix" => t.shell_prefix,
    "active" => t.active,
    "keybind_key" => t.keybind_key,
    "keybind_desc" => t.keybind_desc,
    "keybind_section" => t.keybind_section,
    "success" | "todo_completed" => t.todo_completed,
    "warning" | "todo_in_progress" => t.todo_in_progress,
    "todo_pending" | "pending" => t.todo_pending,
    "todo_cancelled" | "cancelled" => t.todo_cancelled,
});

#[derive(Debug)]
pub struct Theme {
    name: String,
    pub background: Color,
    pub foreground: Color,

    pub user: Style,
    pub user_bg: Style,
    pub user_text: Style,
    pub assistant: Style,
    pub assistant_prefix: Style,
    pub thinking: Style,
    pub tool_bg: Style,
    pub tool: Style,
    pub tool_path: Style,
    pub tool_annotation: Style,
    pub tool_prefix: Style,
    pub tool_success: Style,
    pub tool_error: Style,
    pub tool_dim: Style,
    pub error: Style,
    pub status_dim: Style,
    pub bold: Style,
    pub italic: Style,
    pub bold_italic: Style,
    pub inline_code: Style,
    pub code_block: Style,
    pub code_gutter: Style,
    pub strikethrough: Style,
    pub heading: Style,
    pub list_marker: Style,
    pub horizontal_rule: Style,
    pub plan_rule: Style,
    pub table_border: Style,
    pub diff_old: Style,
    pub diff_new: Style,
    pub diff_old_sign: Style,
    pub diff_new_sign: Style,
    pub diff_old_emphasis: Style,
    pub diff_new_emphasis: Style,
    pub diff_line_nr: Style,
    pub diff_old_line_nr: Style,
    pub diff_new_line_nr: Style,
    pub todo_completed: Style,
    pub todo_in_progress: Style,
    pub todo_pending: Style,
    pub todo_cancelled: Style,
    pub item_selected: Style,
    pub item: Style,
    pub item_desc: Style,
    pub item_match: Style,
    pub item_match_selected: Style,
    pub panel_border: Style,
    pub panel_title: Style,
    pub cursor: Style,
    pub input_border: Style,
    pub accent: Style,
    pub active: Style,
    pub keybind_key: Style,
    pub keybind_desc: Style,
    pub keybind_section: Style,
    pub mode_build: Color,
    pub mode_plan: Color,
    pub mode_bash: Color,
    pub queue: Style,
    pub plan_path: Style,
    pub status_notice: Style,
    pub status_retry_error: Style,
    pub status_retry_info: Style,
    pub input_placeholder: Style,
    pub queue_delete: Style,
    pub timestamp: Style,
    pub spinner: Style,
    pub index_section: Style,
    pub index_line_nr: Style,
    pub index_keyword: Style,
    pub shell_prefix: Style,
    pub progress_bar: Style,
    pub scrollbar_thumb: Style,

    pub syntax: syntect::highlighting::Theme,
}

#[derive(Deserialize)]
struct StyleDef {
    fg: Option<String>,
    bg: Option<String>,
    #[serde(default)]
    modifiers: Vec<String>,
}

fn helix_to_textmate_scope(key: &str) -> &str {
    for &(helix, tm) in HELIX_TO_TEXTMATE {
        if key == helix {
            return tm;
        }
    }
    key
}

fn parse_color(s: &str) -> Option<Color> {
    SegmentColor::parse(s).map(to_color)
}

/// Named variants beat `Indexed(0..=7)` because terminals treat the bold
/// attribute differently for the two, and ANSI themes expect named behaviour.
fn indexed_to_color(i: u8) -> Color {
    match i {
        0 => Color::Black,
        1 => Color::Red,
        2 => Color::Green,
        3 => Color::Yellow,
        4 => Color::Blue,
        5 => Color::Magenta,
        6 => Color::Cyan,
        7 => Color::Gray,
        8 => Color::DarkGray,
        9 => Color::LightRed,
        10 => Color::LightGreen,
        11 => Color::LightYellow,
        12 => Color::LightBlue,
        13 => Color::LightMagenta,
        14 => Color::LightCyan,
        15 => Color::White,
        n => Color::Indexed(n),
    }
}

fn parse_syn_color(s: &str, palette: &HashMap<String, String>) -> Option<SynColor> {
    let resolved = if s.starts_with('#') {
        s
    } else {
        palette.get(s).map(String::as_str).unwrap_or(s)
    };
    SegmentColor::parse(resolved).map(SegmentColor::to_syntect)
}

/// The highlighter speaks [`SegmentColor`], ratatui speaks [`Color`]. Anything
/// the terminal resolves itself (named, indexed, reset) crosses over as a
/// palette index so it stays symbolic.
pub(crate) fn segment_color(c: Color) -> SegmentColor {
    match c {
        Color::Rgb(r, g, b) => SegmentColor::Rgb((r, g, b)),
        Color::Indexed(i) => SegmentColor::Ansi(i),
        Color::Reset => SegmentColor::Default,
        Color::Black => SegmentColor::Ansi(0),
        Color::Red => SegmentColor::Ansi(1),
        Color::Green => SegmentColor::Ansi(2),
        Color::Yellow => SegmentColor::Ansi(3),
        Color::Blue => SegmentColor::Ansi(4),
        Color::Magenta => SegmentColor::Ansi(5),
        Color::Cyan => SegmentColor::Ansi(6),
        Color::Gray => SegmentColor::Ansi(7),
        Color::DarkGray => SegmentColor::Ansi(8),
        Color::LightRed => SegmentColor::Ansi(9),
        Color::LightGreen => SegmentColor::Ansi(10),
        Color::LightYellow => SegmentColor::Ansi(11),
        Color::LightBlue => SegmentColor::Ansi(12),
        Color::LightMagenta => SegmentColor::Ansi(13),
        Color::LightCyan => SegmentColor::Ansi(14),
        Color::White => SegmentColor::Ansi(15),
    }
}

/// Inverse of [`segment_color`]. `Default` becomes [`Color::Reset`] rather
/// than a guess, so the terminal keeps deciding.
pub(crate) fn to_color(c: SegmentColor) -> Color {
    match c {
        SegmentColor::Rgb((r, g, b)) => Color::Rgb(r, g, b),
        SegmentColor::Ansi(i) => indexed_to_color(i),
        SegmentColor::Default => Color::Reset,
    }
}

/// Plugin spans speak [`SpanColor`] because their crate is a wire format that
/// must not pull in the highlighter. Both types are foreign here, so the
/// orphan rule rules out a `From` impl.
pub(crate) fn segment_color_from_span(c: SpanColor) -> SegmentColor {
    match c {
        SpanColor::Rgb(rgb) => SegmentColor::Rgb(rgb),
        SpanColor::Ansi(i) => SegmentColor::Ansi(i),
        SpanColor::Default(_) => SegmentColor::Default,
    }
}

/// A segment asking for the terminal default leaves the slot unset so the
/// enclosing style still shows through, which [`Color::Reset`] would override.
pub(crate) fn segment_slot(c: SegmentColor) -> Option<Color> {
    (c != SegmentColor::Default).then(|| to_color(c))
}

pub(crate) fn segment_style(c: SegmentColor) -> Style {
    segment_slot(c).map_or(Style::new(), |c| Style::new().fg(c))
}

fn resolve_color(name: &str, palette: &HashMap<String, Color>) -> Option<Color> {
    palette.get(name).copied().or_else(|| parse_color(name))
}

fn resolve_modifier(name: &str) -> Modifier {
    match name {
        "bold" => Modifier::BOLD,
        "italic" => Modifier::ITALIC,
        "underlined" => Modifier::UNDERLINED,
        "crossed_out" => Modifier::CROSSED_OUT,
        "dim" => Modifier::DIM,
        "reversed" => Modifier::REVERSED,
        _ => Modifier::empty(),
    }
}

fn resolve_style(def: &StyleDef, palette: &HashMap<String, Color>) -> Style {
    let mut style = Style::new();
    if let Some(fg) = def.fg.as_ref().and_then(|n| resolve_color(n, palette)) {
        style = style.fg(fg);
    }
    if let Some(bg) = def.bg.as_ref().and_then(|n| resolve_color(n, palette)) {
        style = style.bg(bg);
    }
    for m in &def.modifiers {
        style = style.add_modifier(resolve_modifier(m));
    }
    style
}

fn scope_fg(
    full_table: &toml::Table,
    palette: &HashMap<String, Color>,
    scope: &str,
) -> Option<Color> {
    let table = full_table.get(scope)?.as_table()?;
    resolve_color(table.get("fg")?.as_str()?, palette)
}

fn resolve_font_style(modifiers: &[String]) -> FontStyle {
    let mut fs = FontStyle::empty();
    for m in modifiers {
        match m.as_str() {
            "bold" => fs |= FontStyle::BOLD,
            "italic" => fs |= FontStyle::ITALIC,
            "underlined" => fs |= FontStyle::UNDERLINE,
            _ => {}
        }
    }
    fs
}

fn style_def_to_syn(def: &StyleDef, raw_palette: &HashMap<String, String>) -> StyleModifier {
    let has_color = def.fg.is_some() || def.bg.is_some();
    StyleModifier {
        foreground: def
            .fg
            .as_ref()
            .and_then(|n| parse_syn_color(n, raw_palette)),
        background: def
            .bg
            .as_ref()
            .and_then(|n| parse_syn_color(n, raw_palette)),
        font_style: if def.modifiers.is_empty() {
            if has_color {
                Some(FontStyle::empty())
            } else {
                None
            }
        } else {
            Some(resolve_font_style(&def.modifiers))
        },
    }
}

fn build_syntax_theme(
    toml_table: &toml::Table,
    raw_palette: &HashMap<String, String>,
) -> syntect::highlighting::Theme {
    let fg = parse_syn_color("foreground", raw_palette);
    let bg = parse_syn_color("background", raw_palette);

    let settings = ThemeSettings {
        foreground: fg,
        background: bg,
        caret: fg,
        line_highlight: parse_syn_color("current_line", raw_palette)
            .or_else(|| parse_syn_color("selection", raw_palette)),
        selection: parse_syn_color("selection", raw_palette)
            .or_else(|| parse_syn_color("current_line", raw_palette)),
        ..Default::default()
    };

    let mut scopes = Vec::new();

    for (key, value) in toml_table {
        if RESERVED_KEYS.contains(&key.as_str()) || key.starts_with("ui.") {
            continue;
        }

        let Some(table) = value.as_table() else {
            continue;
        };

        let def: StyleDef = match toml::Value::Table(table.clone()).try_into() {
            Ok(d) => d,
            Err(_) => continue,
        };

        let tm_scope = helix_to_textmate_scope(key);

        let Ok(scope) = tm_scope.parse::<ScopeSelectors>() else {
            continue;
        };

        scopes.push(ThemeItem {
            scope,
            style: style_def_to_syn(&def, raw_palette),
        });
    }

    syntect::highlighting::Theme {
        name: None,
        author: None,
        settings,
        scopes,
    }
}

impl Theme {
    pub(crate) fn from_toml(toml_str: &str) -> Result<Self, String> {
        let full_table: toml::Table = toml::from_str(toml_str).map_err(|e| e.to_string())?;

        let raw_palette: HashMap<String, String> = full_table
            .get("palette")
            .and_then(|v| v.as_table())
            .map(|t| {
                t.iter()
                    .filter_map(|(k, v)| v.as_str().map(|s| (k.clone(), s.to_owned())))
                    .collect()
            })
            .unwrap_or_default();

        let palette: HashMap<String, Color> = raw_palette
            .iter()
            .filter_map(|(k, v)| parse_color(v).map(|c| (k.clone(), c)))
            .collect();

        let ui: HashMap<String, StyleDef> = full_table
            .get("ui")
            .and_then(|v| v.as_table())
            .map(|t| {
                t.iter()
                    .filter_map(|(k, v)| {
                        let def: StyleDef = v.clone().try_into().ok()?;
                        Some((k.clone(), def))
                    })
                    .collect()
            })
            .unwrap_or_default();

        let style = |key: &str| -> Style {
            ui.get(key)
                .map(|d| resolve_style(d, &palette))
                .unwrap_or_default()
        };
        let style_or = |key: &str, fallback: &str| -> Style { style(fallback).patch(style(key)) };

        let derived_color = |ui_key: &str, scopes: &[&str]| -> Color {
            if let Some(c) = palette.get(ui_key) {
                return *c;
            }
            for scope in scopes {
                if let Some(c) = scope_fg(&full_table, &palette, scope) {
                    return c;
                }
            }
            Color::Reset
        };

        let derived_style = |ui_key: &str, scopes: &[&str], mods: Modifier| -> Style {
            if let Some(d) = ui.get(ui_key) {
                return resolve_style(d, &palette);
            }
            for scope in scopes {
                if let Some(c) = scope_fg(&full_table, &palette, scope) {
                    return Style::new().fg(c).add_modifier(mods);
                }
            }
            Style::default()
        };

        let syntax = build_syntax_theme(&full_table, &raw_palette);

        let color = |key: &str| -> Color { palette.get(key).copied().unwrap_or(Color::Reset) };

        let bold_style = derived_style(
            "bold",
            &["markup.bold", "variable.parameter"],
            Modifier::BOLD,
        );

        // The pickers and plugins paint their own carets with `cursor`, so a
        // theme that leaves it unset still gets a visible one.
        let cursor = match style("cursor") {
            s if s == Style::default() => Style::new().reversed(),
            s => s,
        };

        let tool_bg = style("tool_bg");
        // Themes that never set `user_bg` (every theme shipped before this
        // one) would otherwise paint user messages with the default style,
        // i.e. no rectangle at all. Lift the tool background a little toward
        // the foreground instead, so user messages stay a step more
        // prominent than tool calls even without an explicit entry.
        let user_bg = match style("user_bg") {
            explicit if explicit != Style::default() => explicit,
            _ => brighten_bg_toward(tool_bg, color("foreground"), 0.2),
        };

        Ok(Self {
            name: String::new(),
            background: color("background"),
            foreground: color("foreground"),

            user: style("user"),
            user_bg,
            user_text: style_or("user_text", "assistant"),
            assistant: style("assistant"),
            assistant_prefix: style("assistant_prefix"),
            thinking: brighten_toward(
                style("thinking"),
                color("comment"),
                color("foreground"),
                0.3,
            ),
            tool_bg,
            tool: style("tool"),
            tool_path: style("tool_path"),
            tool_annotation: style("tool_annotation"),
            tool_prefix: style("tool_prefix"),
            tool_success: style("tool_success"),
            tool_error: style("tool_error"),
            tool_dim: style("tool_dim"),
            error: style("error"),
            status_dim: style("status_dim"),
            bold: bold_style,
            italic: ui
                .get("italic")
                .map(|d| resolve_style(d, &palette))
                .unwrap_or_else(|| Style::default().add_modifier(Modifier::ITALIC)),
            bold_italic: ui
                .get("bold_italic")
                .map(|d| resolve_style(d, &palette))
                .unwrap_or_else(|| bold_style.add_modifier(Modifier::ITALIC)),
            inline_code: derived_style(
                "inline_code",
                &["function.call", "function"],
                Modifier::empty(),
            ),
            code_block: style("code_block"),
            code_gutter: derived_style(
                "code_gutter",
                &["variable.parameter", "string"],
                Modifier::empty(),
            ),
            strikethrough: style("strikethrough"),
            heading: derived_style(
                "heading",
                &["keyword.storage.type", "keyword"],
                Modifier::BOLD,
            ),
            list_marker: derived_style(
                "list_marker",
                &["keyword.storage.type", "keyword"],
                Modifier::empty(),
            ),
            horizontal_rule: style("horizontal_rule"),
            plan_rule: style("plan_rule"),
            table_border: style("table_border"),
            diff_old: style("diff_old"),
            diff_new: style("diff_new"),
            diff_old_sign: style_or("diff_old_sign", "diff_old"),
            diff_new_sign: style_or("diff_new_sign", "diff_new"),
            diff_old_emphasis: style("diff_old_emphasis"),
            diff_new_emphasis: style("diff_new_emphasis"),
            diff_line_nr: style("diff_line_nr"),
            diff_old_line_nr: style_or("diff_old_line_nr", "diff_line_nr"),
            diff_new_line_nr: style_or("diff_new_line_nr", "diff_line_nr"),
            todo_completed: style("todo_completed"),
            todo_in_progress: style("todo_in_progress"),
            todo_pending: style("todo_pending"),
            todo_cancelled: style("todo_cancelled"),
            item_selected: style("item_selected"),
            item: style("item"),
            item_desc: style("item_desc"),
            item_match: {
                let s = style("item_match");
                if s == Style::default() {
                    style("item")
                        .fg(style("accent").fg.unwrap_or_default())
                        .add_modifier(Modifier::BOLD)
                } else {
                    s
                }
            },
            item_match_selected: {
                let s = style("item_match_selected");
                if s == Style::default() {
                    style("item_selected")
                        .fg(style("accent").fg.unwrap_or_default())
                        .add_modifier(Modifier::BOLD)
                } else {
                    s
                }
            },
            panel_border: style("panel_border"),
            panel_title: style("panel_title"),
            cursor,
            input_border: style("input_border"),
            accent: style("accent"),
            active: {
                let s = style("active");
                if s == Style::default() {
                    style("accent")
                } else {
                    s
                }
            },
            keybind_key: style("keybind_key"),
            keybind_desc: style("keybind_desc"),
            keybind_section: style("keybind_section"),
            mode_build: derived_color("mode_build", &["keyword.storage.type", "keyword"]),
            mode_plan: derived_color("mode_plan", &["keyword", "keyword.storage.type"]),
            mode_bash: derived_color("mode_bash", &["function.builtin", "function"]),
            queue: style("queue"),
            plan_path: style("plan_path"),
            status_notice: style("status_notice"),
            status_retry_error: style("status_retry_error"),
            status_retry_info: style("status_retry_info"),
            input_placeholder: style("input_placeholder"),
            queue_delete: style("queue_delete"),
            timestamp: style("timestamp"),
            spinner: style("spinner"),
            index_section: derived_style(
                "index_section",
                &["keyword.storage.type", "keyword"],
                Modifier::BOLD,
            ),
            index_line_nr: derived_style("index_line_nr", &["comment"], Modifier::empty()),
            index_keyword: derived_style("index_keyword", &["keyword"], Modifier::empty()),
            shell_prefix: derived_style("shell_prefix", &["string"], Modifier::BOLD),
            progress_bar: {
                let s = style("progress_bar");
                if s == Style::default() {
                    style("accent")
                } else {
                    s
                }
            },
            scrollbar_thumb: {
                // ListPicker paints highlighted rows over the scrollbar track,
                // so the thumb carries its own bg instead of inheriting row
                // backgrounds. Defaults to the window's own fg/bg colors.
                let s = style("scrollbar_thumb");
                s.fg(s.fg.unwrap_or(color("foreground")))
                    .bg(s.bg.unwrap_or(color("background")))
            },
            syntax,
        })
    }

    fn load_or_bundled(user_dir: Option<&Path>, saved_name: Option<String>) -> Self {
        saved_name
            .and_then(|name| load_from(user_dir, &name).ok())
            .or_else(|| load_from(user_dir, DEFAULT_THEME).ok())
            .unwrap_or_else(|| load_from(None, DEFAULT_THEME).expect(BUNDLED_DEFAULT_THEME_LOADS))
    }
}

pub(crate) fn lerp_u8(a: u8, b: u8, t: f32) -> u8 {
    (a as f32 + (b as f32 - a as f32) * t.clamp(0.0, 1.0)) as u8
}

/// A palette color has no numeric value to blend toward the background, so
/// those themes fall back to the terminal's own dim attribute.
pub(crate) fn dim_style(style: Style, factor: f32) -> Style {
    match (style.fg, current().background) {
        (Some(Color::Rgb(fr, fg, fb)), Color::Rgb(br, bg, bb)) => style.fg(Color::Rgb(
            lerp_u8(fr, br, factor),
            lerp_u8(fg, bg, factor),
            lerp_u8(fb, bb, factor),
        )),
        _ => style.add_modifier(Modifier::DIM),
    }
}

fn brighten_toward(style: Style, from: Color, to: Color, t: f32) -> Style {
    match (from, to) {
        (Color::Rgb(fr, fg, fb), Color::Rgb(tr, tg, tb)) => style.fg(Color::Rgb(
            lerp_u8(fr, tr, t),
            lerp_u8(fg, tg, t),
            lerp_u8(fb, tb, t),
        )),
        _ => style,
    }
}

/// Background counterpart of [`brighten_toward`]: lifts `style`'s bg toward
/// `to`, leaving styles without an RGB background untouched.
fn brighten_bg_toward(style: Style, to: Color, t: f32) -> Style {
    match (style.bg, to) {
        (Some(Color::Rgb(r, g, b)), Color::Rgb(tr, tg, tb)) => style.bg(Color::Rgb(
            lerp_u8(r, tr, t),
            lerp_u8(g, tg, t),
            lerp_u8(b, tb, t),
        )),
        _ => style,
    }
}
#[cfg(test)]
mod tests {
    use super::{BUNDLED_THEMES, Theme};
    use ratatui::style::Color;

    #[test]
    fn bundled_theme_gives_user_messages_their_own_background() {
        let theme = Theme::from_toml(BUNDLED_THEMES[0].toml).unwrap();
        // Halfway between tool_bg's bg1 and bg2: user messages read as a
        // rectangle slightly more prominent than tool calls.
        assert_eq!(theme.user_bg.bg, Some(Color::Rgb(0x25, 0x20, 0x1e)));
        assert_ne!(theme.user_bg.bg, theme.tool_bg.bg);
    }

    #[test]
    fn theme_without_user_bg_lifts_the_tool_background() {
        let toml = r##"
            [palette]
            background = "#171311"
            foreground = "#e6d5c2"
            [ui]
            tool_bg = { bg = "#201b19" }
        "##;
        let theme = Theme::from_toml(toml).unwrap();
        assert_eq!(theme.tool_bg.bg, Some(Color::Rgb(0x20, 0x1b, 0x19)));
        // Derived, not left at the default style: a visible bg, brighter
        // than the tool background it was lifted from.
        let Some(Color::Rgb(r, g, b)) = theme.user_bg.bg else {
            panic!("user_bg should derive a background from tool_bg");
        };
        assert!(r > 0x20 && g > 0x1b && b > 0x19);
    }
}