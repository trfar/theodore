use std::collections::HashMap;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

use serde::Deserialize;
use tracing::{debug, warn};


const COMMANDS_DIR: &str = "commands";
const PROJECT_COMMAND_DIRS: &[&str] = &[".project/commands", ".claude/commands"];
const GLOBAL_THIRD_PARTY_COMMAND_DIRS: &[&str] = &[".claude/commands"];
const ARGUMENTS_PLACEHOLDER: &str = "$ARGUMENTS";
pub const APPENDED_ARGUMENTS_LABEL: &str = "ARGUMENTS:";
const PROJECT_SCOPE: &str = "project";
const USER_SCOPE: &str = "user";
const SCOPE_SEPARATOR: char = ':';
pub const COMMAND_PREFIX: char = ':';
pub const COMPACT_NAME: &str = "compact";
pub const COMPACT_DESCRIPTION: &str =
    "Summarize and compact conversation history (optional guidance)";

#[derive(Debug, Default, Deserialize)]
struct Frontmatter {
    name: Option<String>,
    description: Option<String>,
    #[serde(rename = "argument-hint")]
    argument_hint: Option<String>,
}

/// Walks up from `cwd` and stops at the first Git checkout, so a command in the
/// repository root is found from anywhere inside it without leaking into
/// whatever sits above the checkout.
pub(crate) fn project_ancestor_dirs(cwd: &Path) -> impl Iterator<Item = PathBuf> {
    let mut current = Some(cwd.to_path_buf());
    std::iter::from_fn(move || {
        let dir = current.take()?;
        if !dir.join(".git").exists() {
            current = dir.parent().map(Path::to_path_buf);
        }
        Some(dir)
    })
}

/// Every `remote.*.url` configured for the checkout at `root`, or empty when
/// git cannot answer (not a checkout, git missing). Only feeds `projects`
/// remote matching, so a failure to read one reads as "no match".
pub(crate) fn git_remote_urls(root: &Path) -> Vec<String> {
    let Ok(output) = std::process::Command::new("git")
        .args(["config", "--null", "--get-regexp", r"^remote\..+\.url$"])
        .current_dir(root)
        .output()
    else {
        return Vec::new();
    };
    if !output.status.success() {
        return Vec::new();
    }
    String::from_utf8_lossy(&output.stdout)
        .split('\0')
        .filter_map(|entry| entry.split_once('\n').map(|(_, url)| url.to_owned()))
        .collect()
}

fn parse_frontmatter(content: &str) -> (Frontmatter, &str) {
    let content = content.trim_start();

    let Some(rest) = content.strip_prefix("---") else {
        return (Frontmatter::default(), content);
    };

    let Some(end) = rest.find("\n---") else {
        return (Frontmatter::default(), content);
    };

    let yaml = &rest[1..end + 1];
    let body = rest[end + 4..].trim();

    let fm = serde_saphyr::from_str(yaml).unwrap_or_default();
    (fm, body)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CommandScope {
    Project,
    User,
}

impl CommandScope {
    fn label(&self) -> &'static str {
        match self {
            Self::Project => PROJECT_SCOPE,
            Self::User => USER_SCOPE,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CustomCommand {
    pub name: String,
    pub description: String,
    pub content: String,
    pub scope: CommandScope,
    pub accepts_args: bool,
    pub argument_hint: Option<String>,
}

impl CustomCommand {
    pub fn display_name(&self) -> String {
        PromptCommand::Custom(self).slash_name()
    }

    /// A body without `$ARGUMENTS` still gets {args}, appended on a labeled
    /// line, so an `argument-hint` alone never swallows what the user typed.
    pub fn render(&self, args: &str) -> String {
        if self.content.contains(ARGUMENTS_PLACEHOLDER) {
            self.content.replace(ARGUMENTS_PLACEHOLDER, args)
        } else if args.is_empty() {
            self.content.clone()
        } else {
            format!("{}\n\n{APPENDED_ARGUMENTS_LABEL} {args}", self.content)
        }
    }

    fn is_named(&self, typed: &str) -> bool {
        typed
            .split_once(SCOPE_SEPARATOR)
            .is_some_and(|(scope, name)| {
                scope.eq_ignore_ascii_case(self.scope.label())
                    && name.eq_ignore_ascii_case(&self.name)
            })
    }

    fn summary(&self) -> &str {
        non_blank(&self.description)
            .or_else(|| self.content.lines().find_map(non_blank))
            .unwrap_or(&self.name)
    }
}

fn non_blank(text: &str) -> Option<&str> {
    Some(text.trim()).filter(|text| !text.is_empty())
}

/// A command that becomes a prompt, besides each front end's built-ins. The
/// TUI palette and ACP both read it, so a name typed in one runs the same
/// command in the other. `Display` is the name after the `/`.
#[derive(Clone, Copy)]
pub enum PromptCommand<'a> {
    Custom(&'a CustomCommand),
}

impl<'a> PromptCommand<'a> {
    /// Custom commands, each with its index in the slice.
    pub fn catalog(custom: &'a [CustomCommand]) -> impl Iterator<Item = (usize, Self)> + 'a {
        custom.iter().map(Self::Custom).enumerate()
    }

    pub fn slash_name(&self) -> String {
        format!("{COMMAND_PREFIX}{self}")
    }

    /// {typed} is the name without its `/`, compared case-blind.
    pub fn is_named(&self, typed: &str) -> bool {
        match self {
            Self::Custom(cmd) => cmd.is_named(typed),
        }
    }

    pub fn takes_args(&self) -> bool {
        match self {
            Self::Custom(cmd) => cmd.accepts_args,
        }
    }

    /// Never blank: a custom command falls back to the first line of its
    /// body.
    pub fn description(&self) -> &'a str {
        match *self {
            Self::Custom(cmd) => cmd.summary(),
        }
    }
}

impl fmt::Display for PromptCommand<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Custom(cmd) => write!(f, "{}{SCOPE_SEPARATOR}{}", cmd.scope.label(), cmd.name),
        }
    }
}

pub fn discover_commands(cwd: &Path) -> Vec<CustomCommand> {
    discover_commands_inner(
        cwd,
        storage::paths::home().as_deref(),
        storage::paths::config_dir().ok().as_deref(),
    )
}

fn discover_commands_inner(
    cwd: &Path,
    home: Option<&Path>,
    global_config: Option<&Path>,
) -> Vec<CustomCommand> {
    let mut commands: HashMap<String, CustomCommand> = HashMap::new();

    if let Some(dir) = global_config {
        scan_command_dir(&dir.join(COMMANDS_DIR), CommandScope::User, &mut commands);
    }
    if let Some(home) = home {
        for dir in GLOBAL_THIRD_PARTY_COMMAND_DIRS {
            scan_command_dir(&home.join(dir), CommandScope::User, &mut commands);
        }
    }

    for dir in project_ancestor_dirs(cwd) {
        for cmd_dir in PROJECT_COMMAND_DIRS {
            scan_command_dir(&dir.join(cmd_dir), CommandScope::Project, &mut commands);
        }
    }

    let mut result: Vec<_> = commands.into_values().collect();
    result.sort_by(|a, b| a.name.cmp(&b.name));
    debug!(count = result.len(), "commands discovered");
    result
}

fn scan_command_dir(
    dir: &Path,
    scope: CommandScope,
    commands: &mut HashMap<String, CustomCommand>,
) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };

    for entry in entries.flatten() {
        let path = entry.path();
        let Some(ext) = path.extension() else {
            continue;
        };
        if ext != "md" {
            continue;
        }
        if let Ok(content) = fs::read_to_string(&path)
            && let Some(cmd) = parse_command(&content, &path, scope.clone())
            && let Some(existing) = commands.insert(cmd.name.clone(), cmd)
        {
            debug!(
                command = existing.name,
                path = ?path,
                "command overridden by later priority"
            );
        }
    }
}

fn parse_command(content: &str, path: &Path, scope: CommandScope) -> Option<CustomCommand> {
    let name_from_file = path.file_stem()?.to_string_lossy().into_owned();
    let (fm, body) = parse_frontmatter(content);

    if body.is_empty() {
        let name = fm.name.as_deref().unwrap_or(&name_from_file);
        warn!(command = name, path = ?path, "command file has no content, skipping");
        return None;
    }

    let argument_hint = fm.argument_hint.filter(|hint| !hint.trim().is_empty());
    let accepts_args = argument_hint.is_some() || body.contains(ARGUMENTS_PLACEHOLDER);

    Some(CustomCommand {
        name: fm.name.unwrap_or(name_from_file),
        description: fm.description.unwrap_or_default(),
        content: body.to_string(),
        scope,
        accepts_args,
        argument_hint,
    })
}
