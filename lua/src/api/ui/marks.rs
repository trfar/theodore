//! The UI draws these marks, but they are built and checked here, on the Lua
//! side. That way a plugin hears about a bad mark right when it sets it, and
//! not later during a draw, where there is nobody to tell.

use std::iter;
use std::ops::Range;
use std::sync::Arc;

use arc_swap::ArcSwap;
use agent::{SnapshotSpan, SpanStyle};
use mlua::{Result as LuaResult, Table, Value};
use regex::{Captures, Regex};

use super::buf::{parse_line, parse_style};
use super::syntax::SyntaxRule;
use crate::api::util::convert::{TableExt, reject_unknown_fields, required};

/// A pushed mark says where it goes, while a rule's mark goes on each match.
const PUSHED_MARK_FIELDS: &[&str] = &[
    "start",
    "stop",
    "hl",
    "conceal",
    "reveal",
    "atomic",
    "virt_text",
    "virt_text_pos",
    "lang",
];
/// `start` and `stop`, which only a pushed mark has.
const PLACEMENT_FIELDS: usize = 2;
const MARK_FIELDS: &[&str] = PUSHED_MARK_FIELDS.split_at(PLACEMENT_FIELDS).1;
const REVEAL_CURSOR: &str = "cursor";
const POS_EOL: &str = "eol";
const POS_INLINE: &str = "inline";
const GROUP_SIGIL: char = '$';
const MARK: &str = "mark";
pub(crate) const CONTROL_CHAR_ERR: &str = "holds a control character";
const BAD_PATTERN_ERR: &str = "bad pattern";
const MISSING_GROUP_ERR: &str = "names a group the pattern does not have";
const FIXED_FIELD_ERR: &str = "`$N` is only filled in inside conceal and virt_text";

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum VirtTextPos {
    /// After the end of the line, like Neovim's default.
    #[default]
    Eol,
    /// Right before the character at the mark's start.
    Inline,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Reveal {
    #[default]
    Never,
    /// While the cursor is inside the range or on either edge of it. Edges
    /// count, because there the caret would sit right next to hidden text and
    /// the user could not tell which side of it they type on.
    Cursor,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Decoration {
    pub hl: Option<SpanStyle>,
    /// Drawn in place of the range, and `""` hides it. A range over line
    /// breaks joins the lines it spans into one. An edit inside the range
    /// drops the mark, because what the text stood for is gone.
    pub conceal: Option<String>,
    pub reveal: Reveal,
    /// The cursor steps over the range and a delete that cuts into it takes
    /// all of it, so an edit only lands inside from a plugin, and that drops
    /// the mark.
    pub atomic: bool,
    pub virt_text: Vec<SnapshotSpan>,
    pub virt_text_pos: VirtTextPos,
    pub lang: Option<String>,
}

#[derive(Debug, Clone)]
pub struct Mark {
    pub start: usize,
    /// `None` makes a point mark.
    pub stop: Option<usize>,
    /// Shared, so a rule stamping one look over many ranges stores it once.
    pub decoration: Arc<Decoration>,
}

impl Mark {
    pub fn end(&self) -> usize {
        self.stop.unwrap_or(self.start)
    }
}

impl Decoration {
    pub fn is_inline_virt(&self) -> bool {
        self.virt_text_pos == VirtTextPos::Inline && !self.virt_text.is_empty()
    }

    /// Conceals and inline virtual text change how many rows a line takes.
    pub fn shapes_rows(&self) -> bool {
        self.conceal.is_some() || self.is_inline_virt()
    }

    /// The layout counts every char of drawn text as a column, and a newline
    /// or an escape would take none or break the row.
    pub fn check_drawn_text(&self) -> Result<(), String> {
        match self
            .drawn_text()
            .find(|(_, text)| text.contains(char::is_control))
        {
            Some((field, _)) => Err(format!("{field} {CONTROL_CHAR_ERR}")),
            None => Ok(()),
        }
    }

    fn drawn_text(&self) -> impl Iterator<Item = (&'static str, &str)> {
        self.conceal
            .iter()
            .map(|conceal| ("conceal", conceal.as_str()))
            .chain(
                self.virt_text
                    .iter()
                    .map(|span| ("virt_text", span.text.as_str())),
            )
    }
}

/// `$$` is a plain `$`, and a `$` before anything but a digit stays as it is,
/// so a template like `$skill` that names no group reads as written.
enum Piece<'a> {
    Text(&'a str),
    Group(usize),
}

fn pieces(template: &str) -> impl Iterator<Item = Piece<'_>> {
    let mut rest = template;
    iter::from_fn(move || {
        if rest.is_empty() {
            return None;
        }
        let Some(after) = rest.strip_prefix(GROUP_SIGIL) else {
            let end = rest.find(GROUP_SIGIL).unwrap_or(rest.len());
            let (text, tail) = rest.split_at(end);
            rest = tail;
            return Some(Piece::Text(text));
        };
        let digits = after
            .find(|c: char| !c.is_ascii_digit())
            .unwrap_or(after.len());
        if digits > 0 {
            rest = &after[digits..];
            return Some(Piece::Group(after[..digits].parse().unwrap_or(usize::MAX)));
        }
        let sigil = &rest[..GROUP_SIGIL.len_utf8()];
        rest = after.strip_prefix(GROUP_SIGIL).unwrap_or(after);
        Some(Piece::Text(sigil))
    })
}

#[derive(Clone)]
pub enum InputRule {
    Pattern(PatternRule),
    Syntax(Arc<SyntaxRule>),
}

#[derive(Clone)]
pub struct PatternRule {
    regex: Regex,
    mark: Arc<Decoration>,
    /// Without a `$` in any template every match shares {mark}, so a plain
    /// highlight rule clones nothing per match.
    substitutes: bool,
}

impl PatternRule {
    /// Everything that could go wrong is refused here, since a rule only runs
    /// later inside a draw, where an error has nowhere to go.
    pub fn new(pattern: &str, mark: Decoration) -> Result<Self, String> {
        let regex = Regex::new(pattern).map_err(|e| format!("{BAD_PATTERN_ERR}: {e}"))?;
        mark.check_drawn_text()?;
        let groups = regex.captures_len() - 1;
        for (field, template) in mark.drawn_text() {
            if let Some(n) = pieces(template).find_map(|piece| match piece {
                Piece::Group(n) if n > groups => Some(n),
                _ => None,
            }) {
                return Err(format!(
                    "`${n}` in {field} {MISSING_GROUP_ERR} (it has {groups})"
                ));
            }
        }
        let style_names = iter::once(&mark.hl)
            .flatten()
            .chain(mark.virt_text.iter().map(|span| &span.style))
            .filter_map(|style| match style {
                SpanStyle::Named(name) => Some(("hl", name.as_str())),
                _ => None,
            });
        let fixed = mark.lang.iter().map(|lang| ("lang", lang.as_str()));
        if let Some((field, _)) = fixed
            .chain(style_names)
            .find(|(_, text)| pieces(text).any(|piece| matches!(piece, Piece::Group(_))))
        {
            return Err(format!("{FIXED_FIELD_ERR}, not {field}"));
        }
        let substitutes = mark
            .drawn_text()
            .any(|(_, text)| text.contains(GROUP_SIGIL));
        Ok(Self {
            regex,
            mark: Arc::new(mark),
            substitutes,
        })
    }

    pub fn mark(&self) -> &Decoration {
        &self.mark
    }

    /// A match never runs past the end of {line}, but the pattern still sees
    /// the text before it. So `\A` is the start of the whole input and only
    /// the first line can match it, while `$` is the end of the line.
    pub fn matches<'a>(
        &'a self,
        text: &'a str,
        line: Range<usize>,
    ) -> impl Iterator<Item = (Range<usize>, Arc<Decoration>)> + 'a {
        let haystack = &text[..line.end];
        let mut at = Some(line.start);
        let mut last_end = None;
        iter::from_fn(move || {
            loop {
                let groups = self.regex.captures_at(haystack, at?)?;
                let range = groups.get(0)?.range();
                at = if range.is_empty() {
                    haystack[range.end..]
                        .chars()
                        .next()
                        .map(|c| range.end + c.len_utf8())
                } else {
                    Some(range.end)
                };
                // Like the regex crate's own iterators, an empty match right
                // where the last one ended is not a match of its own.
                if range.is_empty() && last_end == Some(range.start) {
                    continue;
                }
                last_end = Some(range.end);
                return Some((range, self.mark_for(&groups)));
            }
        })
    }

    fn mark_for(&self, groups: &Captures<'_>) -> Arc<Decoration> {
        if !self.substitutes {
            return Arc::clone(&self.mark);
        }
        let fill = |template: &str| -> String {
            pieces(template)
                .map(|piece| match piece {
                    Piece::Text(text) => text,
                    Piece::Group(n) => groups.get(n).map_or("", |found| found.as_str()),
                })
                .flat_map(str::chars)
                // A tab that came in through `$EDITOR` can sit in a group,
                // and drawn it would throw off every column after it.
                .filter(|c| !c.is_control())
                .collect()
        };
        let mut mark = (*self.mark).clone();
        mark.conceal = mark.conceal.as_deref().map(fill);
        for span in &mut mark.virt_text {
            span.text = fill(&span.text);
        }
        Arc::new(mark)
    }
}

pub(crate) fn parse_mark(tbl: &Table) -> LuaResult<Decoration> {
    reject_unknown_fields(tbl, MARK_FIELDS, MARK)?;
    parse_decoration(tbl)
}

/// Drawn text is checked here, while the offsets can only be checked by the
/// UI against the text they point into.
pub(crate) fn parse_pushed_mark(tbl: &Table) -> LuaResult<Mark> {
    reject_unknown_fields(tbl, PUSHED_MARK_FIELDS, MARK)?;
    let decoration = parse_decoration(tbl)?;
    decoration
        .check_drawn_text()
        .map_err(|msg| mlua::Error::runtime(format!("{MARK}: {msg}")))?;
    Ok(Mark {
        start: required(tbl, MARK, "start")?,
        stop: tbl.opt("stop")?,
        decoration: Arc::new(decoration),
    })
}

fn parse_decoration(tbl: &Table) -> LuaResult<Decoration> {
    let reveal = match tbl.opt::<String>("reveal")?.as_deref() {
        None => Reveal::Never,
        Some(REVEAL_CURSOR) => Reveal::Cursor,
        Some(other) => {
            return Err(mlua::Error::runtime(format!(
                "reveal must be \"{REVEAL_CURSOR}\", got {other:?}"
            )));
        }
    };
    let virt_text_pos = match tbl.opt::<String>("virt_text_pos")?.as_deref() {
        None | Some(POS_EOL) => VirtTextPos::Eol,
        Some(POS_INLINE) => VirtTextPos::Inline,
        Some(other) => {
            return Err(mlua::Error::runtime(format!(
                "virt_text_pos must be \"{POS_EOL}\" or \"{POS_INLINE}\", got {other:?}"
            )));
        }
    };
    let hl = match tbl.get::<Value>("hl")? {
        Value::Nil => None,
        style => Some(parse_style(&style)?),
    };
    let virt_text = match tbl.get::<Value>("virt_text")? {
        Value::Nil => Vec::new(),
        spans => parse_line(&spans)?.spans,
    };
    Ok(Decoration {
        hl,
        conceal: tbl.opt("conceal")?,
        reveal,
        atomic: tbl.opt::<bool>("atomic")?.unwrap_or_default(),
        virt_text,
        virt_text_pos,
        lang: tbl.opt("lang")?,
    })
}

/// Rules are kept in the order their namespaces were first set, because that
/// order decides which rule draws on top.
pub(crate) struct InputRuleStore {
    rules: Vec<(Arc<str>, String, InputRule)>,
    shared: Arc<ArcSwap<Vec<InputRule>>>,
}

impl InputRuleStore {
    pub fn new() -> (Self, InputRulesReader) {
        let shared = Arc::new(ArcSwap::from_pointee(Vec::new()));
        let reader = InputRulesReader(Arc::clone(&shared));
        (
            Self {
                rules: Vec::new(),
                shared,
            },
            reader,
        )
    }

    /// `None` removes the rule. A replaced rule keeps its place, so it still
    /// draws over and under the same rules as before.
    pub fn set(&mut self, plugin: Arc<str>, ns: String, rule: Option<InputRule>) {
        let at = self
            .rules
            .iter()
            .position(|(owner, name, _)| *owner == plugin && *name == ns);
        match (at, rule) {
            (Some(at), Some(rule)) => self.rules[at].2 = rule,
            (Some(at), None) => {
                self.rules.remove(at);
            }
            (None, Some(rule)) => self.rules.push((plugin, ns, rule)),
            (None, None) => return,
        }
        self.publish();
    }

    pub fn clear_plugin(&mut self, plugin: &str) {
        let before = self.rules.len();
        self.rules.retain(|(owner, _, _)| &**owner != plugin);
        if self.rules.len() != before {
            self.publish();
        }
    }

    fn publish(&self) {
        let rules = self.rules.iter().map(|(_, _, rule)| rule.clone()).collect();
        self.shared.store(Arc::new(rules));
    }
}

/// The UI's end of [`InputRuleStore`]. A new `Arc` means the rules changed.
#[derive(Clone)]
pub struct InputRulesReader(Arc<ArcSwap<Vec<InputRule>>>);

impl InputRulesReader {
    pub fn empty() -> Self {
        Self(Arc::new(ArcSwap::from_pointee(Vec::new())))
    }

    pub fn load_full(&self) -> Arc<Vec<InputRule>> {
        self.0.load_full()
    }
}
