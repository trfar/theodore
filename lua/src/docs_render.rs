//! Renders the builtin `theodore-plugin-dev` skill straight from `api_docs()`
//! at runtime, so no generated files live in the repo. The plugin
//! `require()` sandbox serves [`virtual_module`] to the skill plugin.

use std::iter;

use mlua::{Lua, Table};

use crate::docs::{DocKind, FnDoc, ModuleDoc, api_docs};
use crate::loader::lib_dir;
use crate::plugin_permissions::Permission;

const SKILL_MODULE: &str = "plugin_dev";
const REFERENCE_MODULE: &str = "plugin_dev_reference";

const NAME: &str = "theodore-plugin-dev";
const DESCRIPTION: &str = "Write or modify project plugins or init.lua config in Lua: custom tools, slash commands, keymaps, UI, providers. Authoring guide, real example, indexed project Lua API reference. Load before any project plugin work.";
const REFERENCE_PLACEHOLDER: &str = "__PROJECT_REFERENCE_PATH__";

const EXAMPLE: &str = include_str!("../../plugins/glob/init.lua");

/// Generated from [`Permission::ALL`] so the reference can never drift from
/// the real gate set.
fn permissions_section() -> String {
    const TEMPLATE: &str = r#"## Permissions and plugin.toml

Sensitive APIs are gated per plugin file, and every gated function's entry in
this reference names the permission it needs. A gated call without its
permission raises `permission denied: '<name>' not granted for this plugin`.
Inside an action of your plugin, a call also raises when the `capability`
of the action leaves its permission out, see
`theodore.api.register_action`.

{NAMES}

Grants come from a `plugin.toml` next to the Lua file (for
`~/.config/theodore/init.lua` that is `~/.config/theodore/plugin.toml`):

```toml
min_project_version = "0.4.12"

[permissions]
{KEYS}```

The rules:

- No `plugin.toml` at all: every permission is denied, and project logs a
  warning at load time.
- `plugin.toml` exists: permissions default to granted. Set a key to
  `false` to revoke it. An empty file grants everything.
- Invalid TOML: everything denied, with a warning in the log.
- A package, or a plugin project ships, is read the other way round: a key it
  does not name is not requested, so its `plugin.toml` lists everything it
  uses. Only a `plugin.toml` you wrote yourself defaults to granted.
- `net_hosts` narrows `net = true` to a host allowlist, such as
  `["api.acme.com", "*.acme.dev"]`. Without it, `net` reaches any public
  host. A plugin that registers a provider must set it. See
  [Plugin egress](/docs/permissions/#plugin-egress-net-hosts).
- `min_project_version` is optional and takes a plain semantic version as a lower
  bound, so ranges do not work. When the field is invalid or the running
  version is older, Project skips the Lua in that directory and warns at startup
  instead of failing. The same floor applies to an installed package, which is
  skipped while the rest keep loading. `--no-plugins` still skips every user
  plugin at once.
"#;
    let names = Permission::ALL
        .iter()
        .map(|p| format!("- `{}`: {}\n", p.manifest_key(), p.describes()))
        .collect::<String>();
    let keys = Permission::ALL
        .iter()
        .map(|p| format!("{} = true\n", p.manifest_key()))
        .collect::<String>();
    TEMPLATE
        .replace("{NAMES}", names.trim_end())
        .replace("{KEYS}", &keys)
}

const GUIDE: &str = r#"# Writing project plugins

Project plugins are plain Lua files (Luau) that run inside project. A plugin can
register tools the LLM calls, slash commands, keymaps, prompt hints,
LLM providers, and custom UI. Everything
lives under the global `theodore` table. The full API reference is at the end of
this document.

## Where plugin code goes

Plugins live in the project config dir. There are two of them, same layout:

- `~/.config/theodore/` - global, every project
- `<project>/.project/` - this project only

```
init.lua        the only file project runs; require()s plugins, calls theodore.setup()
lua/<name>.lua  plugin modules, loaded by require("<name>")
plugin.toml     permission grants for every Lua file in the dir
```

Nothing under `lua/` loads on its own. A module name is its path under `lua/`
without the extension: `lua/browser.lua` is `require("browser")`,
`lua/acme/tools.lua` is `require("acme.tools")`. `require` cannot reach files
outside that directory.

A module can call `theodore.fs` and the other async APIs at its top level. In a
`require` cycle, the `require` that closes the cycle returns `true` rather than
the module.

## Creating a plugin

1. Write the code in `~/.config/theodore/lua/<name>.lua`. The `theodore` global is
   already there, nothing to import. For a project-only plugin use
   `<project>/.project/` here and in every step below.

```lua
theodore.api.register_tool({
  name = "hello",
  description = "Say hello to a name.",
  parameters = { type = "object", properties = { name = { type = "string" } }, required = { "name" } },
  handler = function(args)
    return { llm_output = "hello " .. args.name }
  end,
})
```

2. Load it from `~/.config/theodore/init.lua`, creating that file if missing:

```lua
require("hello")
```

3. Grant the permissions it needs in `~/.config/theodore/plugin.toml`, creating
   that file if missing. Without the file every gated call is denied.

```toml
[permissions]
fs_read = true
run = true
```

4. Run `/reload`, then read the log as described below, to see that it loaded
   and what it printed.

Leave `theodore.api.register_options` to bundled plugins: project rejects a
`plugins.<name>` table for a plugin it does not ship, and startup fails. Keep
settings in a local table, or export a `setup(opts)` function `init.lua` calls.

{PERMISSIONS}

## Development loop

`/reload` rebuilds plugins and config in place, no restart needed. Until it
runs, an edited plugin is still the old one.

To debug, add `theodore.log.info|warn|error(...)` calls. They write to `theodore.log`
in the dir `theodore.env.logs_dir()` returns (Linux: `~/.local/logs/project/`). The
log keeps `info` and above. Set `PROJECT_LOG=debug` to also keep `theodore.log.debug`,
or `PROJECT_LOG=lua=trace` to narrow it to one target. When a backtrace comes
out useless, start project with `--no-jit`: plugins then run on the interpreter,
with full debug info.

{AGENT_NOTES}## Conventions

- Fallible runtime calls return a `(value, err)` pair. Check `err` before using `value`.
- Tool handlers report failures with `{ llm_output = "error: ...", is_error = true }`, not by raising.
- The model picks tools by reading `description`, so state precisely what the tool does and when to use it.
- Give each parameter its own schema field. Models copy a usage line like `` `write path content` `` into a string field.
- Reusable helpers ship with project; see "Shared helper modules" in the API reference.

## A complete real example

The bundled `glob` tool, verbatim: schema, header and restore hooks, error
handling, LLM output truncation, collapsible UI view. It is a bundled plugin,
so it opens with `register_options`, which your own plugin skips:

```lua
"#;

/// Everything that only makes sense to the agent lives here. The blank line
/// at the end belongs to the block: the slot sits flush against the next
/// heading, so leaving it out leaves no hole.
const AGENT_NOTES: &str = r#"## Notes for the agent

- Never write a plugin into project's own source tree. The `plugins/` directory
  of the project repo holds the plugins that ship with project, compiled into the
  binary, so a file dropped there does nothing until project is rebuilt. That
  holds even when the project you have open is a project checkout.
- The config dir sits outside the project, but it is an ordinary directory:
  create files there with the normal write and edit tools.
- You cannot run slash commands or restart project, so ask the user to run
  `/reload` and to reproduce the problem, then read the log yourself.
"#;

const COMPACT_HEADER: &str = r#"# Lua API

Every module, function, and method, generated from source.

The API mirrors Neovim where possible (`theodore.fs`, `theodore.uv`, `theodore.treesitter`,
`theodore.keymap`, `theodore.base64`); signatures are identical so code can be
copy-pasted between the two.

Signatures use Neovim notation: `{path}` is required, `{opts?}` is optional,
`{...}` is variadic. Lua errors are reserved for programmer mistakes, like
passing a number where a string belongs.
"#;

const HELPERS_INTRO: &str = "## Shared helper modules\n\nThese ship inside project; `require` them from any plugin. Small modules are\nshown as full source, larger ones as their public interface.\n\n";

const FULL_SOURCE_MAX_BYTES: usize = 1024;

/// The skill's guide: the permission rules and the agent-only notes slots.
fn guide(permissions: &str, agent_notes: &str) -> String {
    let body = GUIDE
        .replace("{PERMISSIONS}", permissions)
        .replace("{AGENT_NOTES}", agent_notes);
    format!("{body}{EXAMPLE}```\n")
}

/// The skill carries the guide, example, and a line-numbered index into
/// {reference}; the skill plugin writes the full reference to disk so the
/// model reads only the sections it needs.
fn skill_content(reference: &str) -> String {
    format!(
        "{guide}\n# Full API reference\n\n\
         The complete Lua API reference - every function with parameters, return\n\
         values, and examples, plus shared helper module sources - is on disk at:\n\n\
         `{REFERENCE_PLACEHOLDER}`\n\n\
         The index below maps every function to its line in that file. Before using\n\
         a function you are not certain about, read its section (read tool with\n\
         offset = line number) or grep the file for its name. Never guess a\n\
         signature or parameter table from the index alone.\n\n\
         Signatures use Neovim notation: `{{path}}` is required, `{{opts?}}` is\n\
         optional, `{{...}}` is variadic.\n{}",
        reference_index(reference),
        guide = guide(permissions_section().trim_end(), AGENT_NOTES),
    )
}

/// Rust-backed `require()` modules: the skill plugin loads the builtin
/// `theodore-plugin-dev` skill from here instead of generated files on disk.
/// Rendering repeats per runtime, but Lua's `loaded` table caches the result
/// and the cost is a one-shot string build at plugin load.
pub(crate) fn virtual_module(lua: &Lua, modname: &str) -> Option<mlua::Result<Table>> {
    if modname != SKILL_MODULE && modname != REFERENCE_MODULE {
        return None;
    }
    let build = || {
        let table = lua.create_table()?;
        if modname == SKILL_MODULE {
            table.set("name", NAME)?;
            table.set("description", DESCRIPTION)?;
            table.set("reference_placeholder", REFERENCE_PLACEHOLDER)?;
            table.set("content", skill_content(&reference()))?;
        } else {
            table.set("content", reference())?;
        }
        Ok(table)
    };
    Some(build())
}

/// The full API reference plus the shared helper modules: the exact document
/// the skill plugin writes to disk.
fn reference() -> String {
    format!("{}\n---\n\n{}", render(), helpers_section())
}

/// Index of {reference}: every `##`/`###` heading with its 1-based line
/// number, plus a first-sentence summary for functions and helper modules.
fn reference_index(reference: &str) -> String {
    let lines: Vec<&str> = reference.lines().collect();
    let mut out = String::new();
    for (i, line) in lines.iter().enumerate() {
        if let Some(sig) = line.strip_prefix("### ") {
            let summary = index_summary(&lines[i + 1..]);
            out.push_str(&format!("- L{} {sig}{summary}\n", i + 1));
        } else if let Some(module) = line.strip_prefix("## ") {
            out.push_str(&format!("\n## {module} - L{}\n", i + 1));
        }
    }
    out
}

fn index_summary(rest: &[&str]) -> String {
    let mut it = rest.iter().map(|l| l.trim()).filter(|l| !l.is_empty());
    let first = match it.next() {
        Some(l) if l.starts_with("```") => match it.next().and_then(|l| l.strip_prefix("-- ")) {
            Some(comment) => comment,
            None => return String::new(),
        },
        Some(l) if !l.starts_with('#') && !l.starts_with("**") => l,
        _ => return String::new(),
    };
    format!(" - {}", first_sentence(first))
}

fn is_public_fn(line: &str) -> bool {
    line.strip_prefix("function ")
        .and_then(|rest| rest.split_once(['.', ':']))
        .and_then(|(_, method)| method.chars().next())
        .is_some_and(|c| c != '_')
}

fn is_export(line: &str) -> bool {
    let Some((lhs, rhs)) = line.split_once(" = ") else {
        return false;
    };
    if rhs.is_empty() {
        return false;
    }
    let Some((table, field)) = lhs.split_once('.') else {
        return false;
    };
    let ident = |s: &str| {
        let mut chars = s.chars();
        chars.next().is_some_and(|c| c.is_ascii_alphabetic())
            && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
    };
    ident(table) && ident(field)
}

/// A table export keeps its body, so a preset like `ListNav.KEYS` shows its
/// keys to the reader. The body ends at the first `}` in column 0.
fn skeleton(src: &str) -> String {
    fn flush(out: &mut String, pending: &mut Vec<&str>) {
        for line in pending.drain(..) {
            out.push_str(line);
            out.push('\n');
        }
    }
    let mut out = String::new();
    let mut pending: Vec<&str> = Vec::new();
    let mut leading = true;
    let mut in_table = false;
    for line in src.lines() {
        if in_table {
            out.push_str(line);
            out.push('\n');
            in_table = !line.starts_with('}');
            continue;
        }
        if line.starts_with("--") {
            pending.push(line);
            continue;
        }
        if leading {
            flush(&mut out, &mut pending);
            leading = false;
        }
        if is_public_fn(line) || is_export(line) {
            if !pending.is_empty() && !out.is_empty() {
                out.push('\n');
            }
            flush(&mut out, &mut pending);
            out.push_str(line);
            out.push('\n');
            in_table = line.ends_with('{');
        } else {
            pending.clear();
        }
    }
    out
}

fn helpers() -> Vec<(String, &'static str)> {
    let project = lib_dir()
        .get_dir("theodore")
        .expect("plugins/lib/theodore embedded");
    let mut helpers: Vec<(String, &'static str)> = project
        .files()
        .filter_map(|file| {
            let path = file.path();
            let stem = path.file_stem()?.to_str()?;
            (path.extension()? == "lua")
                .then(|| (format!("theodore.{stem}"), file.contents_utf8().unwrap()))
        })
        .collect();
    helpers.sort();
    helpers
}

fn helpers_section() -> String {
    let mut out = String::from(HELPERS_INTRO);
    for (name, src) in helpers() {
        let body = if src.len() <= FULL_SOURCE_MAX_BYTES {
            src.to_owned()
        } else {
            skeleton(src)
        };
        out.push_str(&format!(
            "### `require(\"{name}\")`\n\n```lua\n{body}```\n\n"
        ));
    }
    out
}

fn instance_name(module: &ModuleDoc) -> &'static str {
    module.name.rsplit('.').next().unwrap_or(module.name)
}

fn first_sentence(desc: &str) -> String {
    let paragraph = desc
        .lines()
        .map(str::trim)
        .take_while(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    match paragraph.find(". ") {
        Some(i) => paragraph[..=i].to_owned(),
        None => paragraph,
    }
}

fn link_ty(ty: &str) -> String {
    format!("`{ty}`")
}

fn format_returns(returns: &str) -> String {
    let Some((types, desc)) = returns
        .strip_prefix('(')
        .and_then(|rest| rest.split_once(')'))
    else {
        return returns.to_owned();
    };
    let types = types
        .split(", ")
        .map(link_ty)
        .collect::<Vec<_>>()
        .join(", ");
    format!("({types}){desc}")
}

fn field_item(text: &str) -> Option<String> {
    let rest = text.strip_prefix("- ").unwrap_or(text);
    let (name, rest) = match rest.strip_prefix('`') {
        Some(r) => r.split_once('`')?,
        None => {
            let end = rest.find(|c: char| !c.is_ascii_alphanumeric() && c != '_')?;
            if end == 0 {
                return None;
            }
            rest.split_at(end)
        }
    };
    let (ty, desc) = rest
        .strip_prefix(' ')?
        .trim_start()
        .strip_prefix('(')?
        .split_once(')')?;
    if ty.is_empty() || ty.contains('(') {
        return None;
    }
    let desc = match desc.chars().next() {
        None => "",
        Some(' ') => {
            let d = desc.trim_start();
            d.strip_prefix("- ").map_or(d, str::trim_start)
        }
        Some(':') => desc[1..].trim_start(),
        _ => return None,
    };
    Some(format!("`{name}` (`{ty}`) {desc}"))
}

fn push_fields_block<'a>(out: &mut String, block: impl Iterator<Item = &'a str>, depth: usize) {
    let mut levels: Vec<usize> = Vec::new();
    let mut after_list = false;
    for raw in block {
        let line = raw.strip_prefix("  ").unwrap_or(raw);
        let text = line.trim_start();
        if text.is_empty() {
            continue;
        }
        let indent = line.len() - text.len();
        if let Some(item) = field_item(text) {
            if after_list {
                out.push('\n');
                after_list = false;
            }
            while levels.last().is_some_and(|&i| i > indent) {
                levels.pop();
            }
            if levels.last() != Some(&indent) {
                levels.push(indent);
            }
            let pad = "  ".repeat(depth + levels.len() - 1);
            out.push_str(&format!("{pad}- {item}\n"));
        } else if levels.last().is_some_and(|&i| indent > i) {
            let pad = "  ".repeat(depth + levels.len());
            out.push_str(&format!("{pad}{text}\n"));
        } else {
            let pad = "  ".repeat(depth);
            if !levels.is_empty() {
                levels.clear();
                out.push('\n');
                after_list = true;
            }
            out.push_str(&format!("{pad}{text}\n"));
        }
    }
    if after_list {
        out.push('\n');
    }
}

fn push_desc(out: &mut String, desc: &str) {
    let mut lines = desc.lines().peekable();
    while let Some(line) = lines.next() {
        if line.starts_with(' ') && field_item(line.trim_start()).is_some() {
            let block = iter::from_fn(|| lines.next_if(|l| l.starts_with(' ')));
            push_fields_block(out, iter::once(line).chain(block), 0);
        } else {
            out.push_str(line);
            out.push('\n');
        }
    }
}

fn push_fn(out: &mut String, module: &ModuleDoc, f: &FnDoc) {
    let (owner, sep) = match module.kind {
        DocKind::Table => (module.name, '.'),
        DocKind::Class => (instance_name(module), ':'),
    };
    let path = format!("{owner}{sep}{}", f.name);
    let sig = if f.value {
        path.clone()
    } else {
        format!("{path}({})", f.args)
    };
    out.push_str(&format!("### `{sig}`\n\n"));
    if !f.desc.is_empty() {
        push_desc(out, f.desc);
        out.push('\n');
    }
    if let Some(guard) = f.guard {
        let keys = guard
            .iter()
            .map(|perm| format!("`{perm}`"))
            .collect::<Vec<_>>()
            .join(" and ");
        let noun = if guard.len() == 1 {
            "permission"
        } else {
            "permissions"
        };
        out.push_str(&format!("Requires the {keys} plugin {noun}.\n\n"));
    }
    if !f.params.is_empty() {
        out.push_str("**Parameters:**\n\n");
        for p in f.params {
            let (first, rest) = p.desc.split_once('\n').unwrap_or((p.desc, ""));
            out.push_str(&format!("- `{}` ({}) {first}\n", p.name, link_ty(p.ty)));
            push_fields_block(out, rest.lines(), 1);
        }
        out.push('\n');
    }
    if !f.returns.is_empty() {
        out.push_str(&format!("**Returns:** {}\n\n", format_returns(f.returns)));
    }
    if !f.example.is_empty() {
        out.push_str(&format!("**Example:**\n\n```lua\n{}\n```\n\n", f.example));
    }
}

fn render() -> String {
    let mut merged: Vec<(&str, Vec<&'static ModuleDoc>)> = Vec::new();
    for module in api_docs() {
        match merged.iter_mut().find(|(name, _)| *name == module.name) {
            Some((_, modules)) => modules.push(module),
            None => merged.push((module.name, vec![module])),
        }
    }

    let mut out = String::from(COMPACT_HEADER);

    for (name, modules) in merged {
        out.push_str(&format!("\n## {name}\n\n"));
        for module in &modules {
            if !module.desc.is_empty() {
                out.push_str(module.desc);
                out.push_str("\n\n");
            }
        }
        for module in &modules {
            for f in module.fns {
                push_fn(&mut out, module, f);
            }
        }
    }
    out
}
