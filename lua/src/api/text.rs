use std::cell::RefCell;
use std::cmp::Reverse;
use std::io;
use std::iter::successors;

use htmd::HtmlToMarkdown;
use htmd::node::{Node, NodeType, Tree};
use htmd::options::{BulletListMarker, Options};
use lua_macro::{lua_fn, lua_table};
use mlua::{Lua, LuaString, Result as LuaResult, Table};
use nucleo_matcher::pattern::{AtomKind, CaseMatching, Normalization, Pattern};
use nucleo_matcher::{Config, Matcher, Utf32Str};
use tokio::task::spawn_blocking;

use super::util::convert::TableExt;
use super::util::pair::{Pair, pair};

const PRE_TAG: &str = "pre";
/// Elements that sit inside a line of text. Every other element starts and
/// ends a line.
const INLINE_TAGS: [&str; 32] = [
    "a", "abbr", "b", "bdi", "bdo", "big", "cite", "code", "data", "del", "dfn", "em", "font", "i",
    "ins", "kbd", "label", "mark", "q", "s", "samp", "small", "span", "strike", "strong", "sub",
    "sup", "time", "tt", "u", "var", "wbr",
];
const LIST_MARKER_SPACING: u8 = 1;

thread_local! {
    /// `Matcher::new` allocates a score matrix of about 135KB, so building one
    /// per call would make the obvious loop over candidates allocate once per
    /// candidate. Its config is overwritten on every borrow, which is the only
    /// thing that differs between callers.
    static MATCHER: RefCell<Matcher> = RefCell::new(Matcher::new(Config::DEFAULT));
}

/// The first element with one of `root_tags`, or the whole document when the
/// page has none.
fn content_root<'a>(tree: &'a Tree, root_tags: &[String]) -> Node<'a> {
    let document = tree.root();
    document
        .find(|node| {
            node.tag_name()
                .is_some_and(|tag| root_tags.iter().any(|root| root == tag))
        })
        .unwrap_or(document)
}

/// Convert an HTML string to Markdown.
/// Useful for cleaning up web content fetched with `theodore.webfetch`.
/// Invalid UTF-8 becomes U+FFFD.
///
/// @param html string HTML source text.
/// @param opts table? `skip_tags` (string[]) elements dropped together with their content, like `script` or `nav`.
///   `root_tags` (string[]) convert only the first element with one of these tags, like `main`, and the whole page when it has none.
/// @return (string?, string?) Markdown text on success, or nil plus an error message.
/// @example
/// local md, err = theodore.text.html_to_markdown("<h1>Hello</h1><p>world</p>")
/// if err then return end
/// print(md) -- "# Hello\n\nworld"
///
/// local article = theodore.text.html_to_markdown(page, { skip_tags = { "script", "style", "nav" } })
#[lua_fn]
async fn html_to_markdown(
    _lua: Lua,
    html: LuaString,
    opts: Option<Table>,
) -> LuaResult<Pair<String>> {
    let html = html.to_string_lossy();
    let skip_tags: Vec<String> = opts.as_ref().opt("skip_tags")?.unwrap_or_default();
    let root_tags: Vec<String> = opts.as_ref().opt("root_tags")?.unwrap_or_default();
    Ok(pair(
        spawn_blocking(move || {
            let mut builder = HtmlToMarkdown::builder().options(Options {
                bullet_list_marker: BulletListMarker::Dash,
                ul_bullet_spacing: LIST_MARKER_SPACING,
                ol_number_spacing: LIST_MARKER_SPACING,
                pad_table_cells: false,
                ..Options::default()
            });
            // htmd asserts on an empty tag list.
            if !skip_tags.is_empty() {
                builder = builder.skip_tags(skip_tags.iter().map(String::as_str).collect());
            }
            let converter = builder.build();
            let tree = converter.html_to_tree(&html)?;
            converter.convert(content_root(&tree, &root_tags))
        })
        .await
        .map_err(mlua::Error::external)?
        .map_err(|e| format!("html_to_markdown: {e}")),
    ))
}

/// Convert an HTML string to plain text.
/// Entities are decoded and whitespace is collapsed outside `pre`. Inline elements such as
/// `b` or `a` leave no trace, and every other element starts a new line.
/// Invalid UTF-8 becomes U+FFFD.
///
/// @param html string HTML source text.
/// @param opts table? `skip_tags` (string[]) elements dropped together with their content, like `script` or `nav`.
///   `root_tags` (string[]) convert only the first element with one of these tags, like `main`, and the whole page when it has none.
/// @return (string?, string?) Plain text on success, or nil plus an error message.
/// @example
/// local text, err = theodore.text.html_to_text("<h1>Fish &amp; chips</h1><p>to <b>go</b></p>")
/// if err then return end
/// print(text) -- "Fish & chips\nto go"
#[lua_fn]
async fn html_to_text(_lua: Lua, html: LuaString, opts: Option<Table>) -> LuaResult<Pair<String>> {
    let html = html.to_string_lossy();
    let skip_tags: Vec<String> = opts.as_ref().opt("skip_tags")?.unwrap_or_default();
    let root_tags: Vec<String> = opts.as_ref().opt("root_tags")?.unwrap_or_default();
    Ok(pair(
        spawn_blocking(move || visible_text(&html, &skip_tags, &root_tags))
            .await
            .map_err(mlua::Error::external)?
            .map_err(|e| format!("html_to_text: {e}")),
    ))
}

/// What separates the next visible character from the text before it.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Gap {
    None,
    Space,
    Line,
}

enum Step<'a> {
    Visit(Node<'a>),
    EndLine,
    EndPre,
}

fn visible_text(html: &str, skip_tags: &[String], root_tags: &[String]) -> io::Result<String> {
    let mut text = String::new();
    let mut gap = Gap::None;
    let mut pre_depth = 0usize;
    let tree = HtmlToMarkdown::new().html_to_tree(html)?;
    let mut steps = vec![Step::Visit(content_root(&tree, root_tags))];
    while let Some(step) = steps.pop() {
        let node = match step {
            Step::Visit(node) => node,
            Step::EndLine => {
                gap = Gap::Line;
                continue;
            }
            Step::EndPre => {
                pre_depth -= 1;
                text.truncate(text.trim_end_matches('\n').len());
                continue;
            }
        };
        if let Some(contents) = node.text() {
            for c in contents.chars() {
                if pre_depth == 0 && c.is_whitespace() {
                    gap = gap.max(Gap::Space);
                    continue;
                }
                match gap {
                    _ if text.is_empty() => {}
                    Gap::None => {}
                    Gap::Space => text.push(' '),
                    Gap::Line => text.push('\n'),
                }
                gap = Gap::None;
                text.push(c);
            }
            continue;
        }
        match node.tag_name() {
            Some(tag) if skip_tags.iter().any(|skipped| skipped == tag) => continue,
            Some(tag) => {
                if !INLINE_TAGS.contains(&tag) {
                    gap = Gap::Line;
                    steps.push(Step::EndLine);
                }
                if tag == PRE_TAG {
                    pre_depth += 1;
                    steps.push(Step::EndPre);
                }
            }
            None if node.node_type() == NodeType::Document => {}
            None => continue,
        }
        let first_child = steps.len();
        steps.extend(successors(node.first_child(), Node::next_sibling).map(Step::Visit));
        steps[first_child..].reverse();
    }
    Ok(text)
}

/// Return {s} as valid UTF-8, with every invalid byte sequence replaced by
/// U+FFFD. Lua strings are bytes, and `theodore.net` and `theodore.fs` hand them over
/// as-is, so decode before measuring or cutting a body as text. An invalid
/// byte can grow to 3 bytes, so a cut made before decoding can triple in size.
///
/// Needs no plugin permission.
///
/// @param s string Bytes to decode.
/// @return (string) Valid UTF-8 text, `s` itself when it already is.
/// @example
/// local resp = theodore.net.request(url)
/// local text = theodore.text.to_utf8(resp.body)
#[lua_fn]
fn to_utf8(lua: &Lua, s: LuaString) -> LuaResult<LuaString> {
    if s.to_str().is_ok() {
        return Ok(s);
    }
    lua.create_string(s.to_string_lossy())
}

/// `Config::DEFAULT.match_paths()` is what the file picker ranks with, and
/// plain `Config::DEFAULT` is what the model, command and list pickers use.
const fn config(paths: bool) -> Config {
    match paths {
        true => Config::DEFAULT.match_paths(),
        false => Config::DEFAULT,
    }
}

fn compile(needle: &str) -> Pattern {
    Pattern::new(
        needle,
        CaseMatching::Smart,
        Normalization::Smart,
        AtomKind::Fuzzy,
    )
}

fn want(opts: Option<&Table>, key: &str) -> bool {
    opts.and_then(|o| o.opt_bool(key)).unwrap_or(false)
}

/// Where the match landed in {text}, in the shape `theodore.fs.fuzzy_files`
/// reports: 1-based inclusive byte ranges, runs of touching characters
/// coalesced, so `text:sub(from, to)` is the matched text.
///
/// Both ranking APIs answer the same question, so a caller drawing a
/// highlight must not have to remember which of them it asked.
fn highlights_table(
    lua: &Lua,
    pattern: &Pattern,
    matcher: &mut Matcher,
    text: &str,
    buf: &mut Vec<char>,
    scratch: &mut Vec<u32>,
) -> LuaResult<Table> {
    scratch.clear();
    let haystack = Utf32Str::new(text, buf);
    let _ = pattern.indices(haystack, matcher, scratch);
    let ranges = agent::byte_highlights(text, haystack, scratch);
    let out = lua.create_table_with_capacity(ranges.len(), 0)?;
    for (from, to) in ranges {
        out.push(lua.create_sequence_from([from, to])?)?;
    }
    Ok(out)
}

/// Scores {needle} against {haystack} with the fuzzy matcher the built-in
/// pickers use. {needle} is one pattern, spaces included.
///
/// Higher is better. Scores are only comparable across haystacks scored
/// against the same needle. An empty needle matches everything with score 0.
///
/// The second return value lists where the match landed, in the same shape
/// as `theodore.fs.fuzzy_files`: 1-based inclusive `{ from, to }` byte ranges,
/// ascending, with adjacent characters merged. `haystack:sub(from, to)` is
/// the matched text.
///
/// Needs no plugin permission.
///
/// @param needle string What the user typed.
/// @param haystack string The candidate to score it against.
/// @param opts table? Options:
///   `paths` (boolean) rank {haystack} as a path, favouring the last segment, like the file picker. Off by default, like the model, command and list pickers.
/// @return (integer|nil, table|nil) Score and matched byte ranges, or nil when the needle does not match.
/// @example
/// local score, at = theodore.text.fuzzy("mrs", "project-ui/src/main.rs", { paths = true })
/// if score then print(("project-ui/src/main.rs"):sub(at[1][1], at[1][2])) end
#[lua_fn]
fn fuzzy(
    lua: &Lua,
    needle: String,
    haystack: String,
    opts: Option<Table>,
) -> LuaResult<(Option<u32>, Option<Table>)> {
    let pattern = compile(&needle);
    let paths = want(opts.as_ref(), "paths");
    MATCHER.with_borrow_mut(|matcher| {
        matcher.config = config(paths);
        let mut buf = Vec::new();
        let Some(score) = pattern.score(Utf32Str::new(&haystack, &mut buf), matcher) else {
            return Ok((None, None));
        };
        let at = highlights_table(lua, &pattern, matcher, &haystack, &mut buf, &mut Vec::new())?;
        Ok((Some(score), Some(at)))
    })
}

/// Scores {needle} against every entry of {haystacks} and returns the
/// matches, best first.
///
/// Ties keep their input order, so candidates you pre-sorted (by mtime, say)
/// stay in that order for an empty needle. `index` is the 1-based position in
/// {haystacks}, and `highlights` uses the byte ranges of `fuzzy`. Entries
/// that are not valid UTF-8 are skipped.
///
/// To rank files, use `theodore.fs.fuzzy_files` instead. It queries the index
/// the host already keeps, so no candidate list crosses into Lua.
///
/// Needs no plugin permission.
///
/// @param needle string What the user typed.
/// @param haystacks table Array of candidate strings.
/// @param opts table? Options:
///   `limit` (integer) keep at most this many results.
///   `paths` (boolean) rank candidates as paths, like the file picker. Off by default.
///   `highlights` (boolean) also return where the query matched, off by default since it costs a second pass.
/// @return (table) Array of `{ text, index, score, highlights? }`, best first.
/// @example
/// for _, m in ipairs(theodore.text.fuzzy_list(query, names, { limit = 10 })) do
///   print(m.text, m.score)
/// end
#[lua_fn]
fn fuzzy_list(
    lua: &Lua,
    needle: String,
    haystacks: Table,
    opts: Option<Table>,
) -> LuaResult<Table> {
    let limit = opts
        .as_ref()
        .and_then(|o| o.get::<usize>("limit").ok())
        .unwrap_or(usize::MAX);
    let want_highlights = want(opts.as_ref(), "highlights");
    let paths = want(opts.as_ref(), "paths");

    let pattern = compile(&needle);
    MATCHER.with_borrow_mut(|matcher| {
        matcher.config = config(paths);
        let mut buf = Vec::new();
        // The Lua strings are held rather than copied into Rust ones: a
        // picker calls this on every keystroke over the same list.
        let mut scored: Vec<(usize, u32, LuaString)> = Vec::new();
        for (i, entry) in haystacks.sequence_values::<LuaString>().enumerate() {
            let Ok(text) = entry else { continue };
            let score = match text.to_str() {
                Ok(utf8) => pattern.score(Utf32Str::new(&utf8, &mut buf), matcher),
                Err(_) => None,
            };
            if let Some(score) = score {
                scored.push((i + 1, score, text));
            }
        }
        // A stable sort is what keeps equal scores in the caller's order.
        scored.sort_by_key(|(_, score, _)| Reverse(*score));
        scored.truncate(limit);

        let out = lua.create_table_with_capacity(scored.len(), 0)?;
        let mut scratch = Vec::new();
        for (index, score, text) in scored {
            let entry = lua.create_table_with_capacity(0, 3 + usize::from(want_highlights))?;
            entry.set("text", &text)?;
            entry.set("index", index)?;
            entry.set("score", score)?;
            if want_highlights && let Ok(utf8) = text.to_str() {
                let ranges =
                    highlights_table(lua, &pattern, matcher, &utf8, &mut buf, &mut scratch)?;
                entry.set("highlights", ranges)?;
            }
            out.push(entry)?;
        }
        Ok(out)
    })
}

lua_table! {
    /// Text utilities: format conversion, UTF-8 decoding and the fuzzy matcher
    /// the built-in pickers use.
    ///
    /// ```lua
    /// local md = theodore.text.html_to_markdown(html)
    /// local plain = theodore.text.html_to_text(html)
    /// local text = theodore.text.to_utf8(bytes)
    /// local hits = theodore.text.fuzzy_list("mrs", names, { limit = 10 })
    /// ```
    "theodore.text" => pub(crate) fn create_text_table(), DOCS [
        html_to_markdown, html_to_text, to_utf8, fuzzy, fuzzy_list,
    ]
}
