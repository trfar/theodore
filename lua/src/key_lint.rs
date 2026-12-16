//! Checks the key strings a plugin compares against at load time.
//!
//! `theodore.keymap.set` and a window's `keys` parse every key and fail loudly.
//! But in `ev.key == "<Esc>"` the comparison happens inside Lua and the host
//! never sees the string, so a typo there just compares false forever. So we
//! read the source. Only string literals count, found through the Lua grammar,
//! so a key named in a comment is left alone. A finding is a bracketed string
//! that does not parse, but would one edit away. `"<Escc>"` is a finding.
//! `"<path>"` is not, because nothing one edit from it is a key, and that is
//! what keeps placeholders quiet.
//!
//! Findings are warnings and never refuse a load, since a false positive
//! should cost a line of output, not a plugin that will not start. User Lua is
//! linted as it enters the VM (`runtime::load_user_source`), modules included.
//! Bundled Lua is linted by a test instead, so users never pay for our typos.
//!
//! The same status bar line carries one check that reads the keymap instead
//! of the source: a plugin whose global bindings are in normal mode only, see
//! `KeymapStore::normal_only_key`.

use std::collections::HashSet;
use std::sync::{Arc, LazyLock, Mutex};

use tree_sitter::Parser;

use crate::key::{Key, candidate_spellings};

/// Two edits already reaches real words, so one it is.
const MAX_EDIT_DISTANCE: usize = 1;

const STRING_CONTENT_KIND: &str = "string_content";
pub const KEY_WARNING: &str = "key spelling";
pub(crate) const MODE_WARNING: &str = "keymap mode";
const NORMAL_ONLY_HINT: &str = "in \"n\" only, so it does not fire while you type";
pub(crate) const MISSPELLED_HINT: &str = "is not a key; did you mean";
pub(crate) const MORE_IN_LOG: &str = "more in the log";

static CANDIDATES: LazyLock<Vec<(String, Key)>> = LazyLock::new(candidate_spellings);

/// Shared by the Lua thread that lints and the host that reports.
#[derive(Clone, Default)]
pub struct KeyLint(Arc<Mutex<KeyLintState>>);

#[derive(Default)]
struct KeyLintState {
    /// A module two plugins `require` is one file, and reporting it twice
    /// would look like two problems.
    linted: HashSet<String>,
    /// Plugins already told about a normal mode only key, so a reload does
    /// not repeat it.
    mode_warned: HashSet<String>,
    unreported: Vec<String>,
}

impl KeyLint {
    pub(crate) fn check(&self, chunk: &str, source: &str) {
        let first_read = self
            .0
            .lock()
            .is_ok_and(|mut state| state.linted.insert(chunk.to_owned()));
        if !first_read {
            return;
        }
        let findings = lint(chunk, source);
        for finding in &findings {
            tracing::warn!(chunk, finding = %finding, "{KEY_WARNING}");
        }
        if let Ok(mut state) = self.0.lock() {
            let findings = findings
                .iter()
                .map(|finding| format!("{KEY_WARNING}: {finding}"));
            state.unreported.extend(findings);
        }
    }

    /// Once per plugin, for the key `KeymapStore::normal_only_key` found.
    pub(crate) fn check_normal_only(&self, plugin: &str, key: Key) {
        let Ok(mut state) = self.0.lock() else {
            return;
        };
        if !state.mode_warned.insert(plugin.to_owned()) {
            return;
        }
        let key = key.notation();
        tracing::warn!(plugin, key = %key, "{MODE_WARNING}");
        state.unreported.push(format!(
            "{MODE_WARNING}: {plugin} binds {key} {NORMAL_ONLY_HINT}"
        ));
    }

    /// One status bar line for every finding since the last take: the first
    /// in full and a count of the rest, which are in the log.
    pub fn take_summary(&self) -> Option<String> {
        let findings = self
            .0
            .lock()
            .map(|mut state| std::mem::take(&mut state.unreported))
            .unwrap_or_default();
        let (first, rest) = findings.split_first()?;
        Some(match rest.len() {
            0 => first.clone(),
            more => format!("{first} (+{more} {MORE_IN_LOG})"),
        })
    }
}

/// Each wrong key spelling in {source} as `chunk:line: problem`, in source
/// order.
pub(crate) fn lint(chunk: &str, source: &str) -> Vec<String> {
    let mut parser = Parser::new();
    if parser
        .set_language(&tree_sitter_lua::LANGUAGE.into())
        .is_err()
    {
        return Vec::new();
    }
    let Some(tree) = parser.parse(source, None) else {
        return Vec::new();
    };

    let mut findings = Vec::new();
    let mut cursor = tree.walk();
    let mut stack = vec![tree.root_node()];
    while let Some(node) = stack.pop() {
        if node.kind() == STRING_CONTENT_KIND {
            if let Ok(text) = node.utf8_text(source.as_bytes())
                && let Some(problem) = check(text)
            {
                findings.push((node.start_position().row + 1, problem));
            }
            continue;
        }
        stack.extend(node.children(&mut cursor));
    }
    findings.sort();
    findings
        .into_iter()
        .map(|(line, problem)| format!("{chunk}:{line}: {problem}"))
        .collect()
}

/// `None` when {text} is a key, or does not look meant to be one.
fn check(text: &str) -> Option<String> {
    if Key::parse(text).is_ok() {
        return None;
    }
    let bracketed = text.starts_with('<') && text.ends_with('>') && text.len() > 2;
    let suggestion = bracketed.then(|| nearest(text)).flatten()?;
    Some(format!("{text:?} {MISSPELLED_HINT} {suggestion:?}?"))
}

/// The key {text} was probably meant to be, if exactly one is close enough.
/// A tie between two keys gives `None`, because guessing between `<C-a>` and
/// `<C-b>` is worse than saying nothing. Two spellings of one key are not a
/// tie.
fn nearest(text: &str) -> Option<String> {
    let mut best: Option<Key> = None;
    for (spelling, key) in CANDIDATES.iter() {
        if edit_distance(text, spelling) > MAX_EDIT_DISTANCE {
            continue;
        }
        match best {
            Some(found) if found != *key => return None,
            _ => best = Some(*key),
        }
    }
    best.map(|key| key.notation())
}

/// Levenshtein distance. The length check bails out early on almost every
/// candidate.
fn edit_distance(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    if a.len().abs_diff(b.len()) > MAX_EDIT_DISTANCE {
        return MAX_EDIT_DISTANCE + 1;
    }
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut row = vec![0; b.len() + 1];
    for (i, ca) in a.iter().enumerate() {
        row[0] = i + 1;
        for (j, cb) in b.iter().enumerate() {
            let cost = usize::from(ca != cb);
            row[j + 1] = (prev[j] + cost).min(prev[j + 1] + 1).min(row[j] + 1);
        }
        std::mem::swap(&mut prev, &mut row);
    }
    prev[b.len()]
}
