use std::fmt;
use std::path::PathBuf;
use std::time::Duration;

use clap::{value_parser, ArgGroup, Args, Parser, Subcommand, ValueEnum};
use color_eyre::eyre::bail;
use color_eyre::Result;
use thiserror::Error;

use agent::tools::{all_builtin_tool_names, is_builtin_tool};
use agent::HostPrompt;
use config::AgentConfig;

use crate::print::OutputFormat;

const DEFAULT_BACKGROUND_TIMEOUT_SECS: u64 = 600;
/// A week. The deadline is an `Instant`, which panics on overflow.
const MAX_BACKGROUND_TIMEOUT_SECS: u64 = 7 * 24 * 60 * 60;
const HOST_PROMPT_PATHS: &[RunPath] = &[
    RunPath::Tui,
    RunPath::Print,
    RunPath::Sdk,
    RunPath::SystemPromptPreview,
];

/// Where a run goes, for flags only some paths read.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum RunPath {
    Tui,
    Print,
    Sdk,
    SystemPromptPreview,
    Other,
}

impl fmt::Display for RunPath {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Tui => "the TUI",
            Self::Print => "--print",
            Self::Sdk => "SDK mode (--print --input-format stream-json)",
            Self::SystemPromptPreview => "project prompt system (without --tools)",
            Self::Other => "this subcommand",
        })
    }
}

struct ScopedFlag {
    name: &'static str,
    set: bool,
    paths: &'static [RunPath],
}

#[derive(Debug, Error)]
#[error("--{flag} has no effect with {path}. It applies to: {supported}")]
pub struct UnsupportedFlag {
    flag: &'static str,
    path: RunPath,
    supported: String,
}

#[derive(Clone, ValueEnum, Default)]
pub enum PromptVariant {
    #[default]
    System,
    Research,
    General,
}

#[derive(Clone, ValueEnum, Default)]
pub enum InputFormat {
    #[default]
    Text,
    StreamJson,
}

#[derive(Parser)]
#[command(name = "td", version, about = "AI coding agent for the terminal")]
// Only one way to name the session to load, or the resolver would quietly pick
// one. `--fork-session` requires it, since forking nothing used to start a
// blank session.
#[command(group = ArgGroup::new("loaded").args(["continue_session", "resume"]))]
pub struct Cli {
    #[command(subcommand)]
    pub command: Option<Command>,

    /// Non-interactive mode. Runs the prompt and exits. Compatible with the SDK's --print flag
    #[arg(short, long)]
    pub print: bool,

    /// Attach an image to the prompt in --print mode as vision content (repeatable)
    #[arg(long = "image", value_name = "PATH")]
    pub images: Vec<PathBuf>,

    /// Model spec (provider/model-id). Defaults to last used model, then configured default_model, then auto-detected
    #[arg(short, long)]
    pub model: Option<String>,

    /// Include full turn-by-turn messages in --print output
    #[arg(long)]
    pub verbose: bool,

    /// Resume the most recent session in this directory
    #[arg(short = 'c', long = "continue")]
    pub continue_session: bool,

    /// Resume a specific session by its ID
    #[arg(
        short = 'r',
        long,
        visible_short_alias = 's',
        visible_alias = "session"
    )]
    pub resume: Option<String>,

    /// Output format for --print mode
    #[arg(long, value_enum, default_value_t = OutputFormat::Text)]
    pub output_format: OutputFormat,

    /// Input format (text or stream-json for SDK mode)
    #[arg(long, value_enum, default_value_t = InputFormat::Text)]
    pub input_format: InputFormat,

    /// Skip loading custom commands from project and global command directories.
    #[arg(long)]
    pub no_commands: bool,

    /// Skip user `init.lua` files (global and project) but keep the Lua
    /// host and every builtin plugin running, so tools and the default
    /// keymap still load. Use this to recover from a broken `init.lua`
    /// or keymap override. Only Lua `init.lua` files are affected;
    /// `permissions.toml`, custom commands, and env files load as usual.
    #[arg(long)]
    pub no_plugins: bool,

    /// Run plugin Lua on the interpreter with full debug info (no native codegen)
    #[arg(long)]
    pub no_jit: bool,

    /// Skip all permission prompts (allow everything)
    #[arg(long, alias = "dangerously-skip-permissions")]
    pub yolo: bool,

    /// Load shared project `.project` config for this run without asking and
    /// without recording an answer. For containers and CI, where the state
    /// directory is thrown away anyway. Only use it on a project you trust.
    #[arg(long)]
    pub trust: bool,

    /// Exit after the agent completes (for automation workflows)
    #[arg(long)]
    pub exit_on_done: bool,

    /// Pre-approve tools (comma-separated). Accepts PascalCase or snake_case.
    #[arg(long, value_delimiter = ',', visible_alias = "allowedTools")]
    pub allowed_tools: Vec<String>,

    /// Disallowed tools (comma-separated).
    #[arg(long, value_delimiter = ',', visible_alias = "disallowedTools")]
    pub disallowed_tools: Vec<String>,

    /// Write this run under a chosen session ID, unless one already exists there
    #[arg(long)]
    pub session_id: Option<String>,

    /// Fork the loaded session under a new ID
    #[arg(long, requires = "loaded")]
    pub fork_session: bool,

    /// Maximum number of agent turns
    #[arg(long)]
    pub max_turns: Option<u32>,

    /// Replace the main agent's system prompt
    #[arg(long)]
    pub system_prompt: Option<String>,

    /// Append text to the main agent's system prompt
    #[arg(long)]
    pub append_system_prompt: Option<String>,

    /// Permission mode for SDK
    #[arg(long)]
    pub permission_mode: Option<String>,

    /// Include partial streaming messages in SDK output
    #[arg(long)]
    pub include_partial_messages: bool,

    #[arg(
        long,
        value_name = "SECS",
        value_parser = value_parser!(u64).range(..=MAX_BACKGROUND_TIMEOUT_SECS),
    )]
    pub background_timeout: Option<u64>,

    /// Seconds a permission `control_request` may stay unanswered in SDK
    /// mode before it is denied. 0 waits indefinitely. Defaults to 300.
    #[arg(long, value_name = "SECS")]
    pub decision_timeout: Option<u64>,

    /// Append a CP-facing JSONL event envelope (running / needs_decision /
    /// completed / error) to this file in SDK mode. Stdout stays pure SDK
    /// stream-json; the envelope is a side channel for the Control Plane.
    #[arg(long, value_name = "PATH")]
    pub cp_events_file: Option<PathBuf>,

    /// Permission prompt tool (accepted for compat, used in SDK mode)
    #[arg(long, hide = true)]
    pub permission_prompt_tool: Option<String>,

    // Accepted but ignored, so SDK callers don't break.
    #[arg(long, hide = true)]
    pub fallback_model: Option<String>,
    #[arg(long, hide = true)]
    pub settings: Option<String>,
    #[arg(long, hide = true)]
    pub setting_sources: Option<String>,
    #[arg(long, hide = true)]
    pub add_dir: Option<String>,
    #[arg(long, hide = true)]
    pub strict_mcp_config: bool,
    #[arg(long, hide = true)]
    pub include_hook_events: bool,
    #[arg(long, hide = true)]
    pub mcp_config: Option<String>,
    #[arg(long, hide = true)]
    pub tools: Option<String>,
    #[arg(long, hide = true)]
    pub betas: Option<String>,
    #[arg(long, hide = true)]
    pub max_thinking_tokens: Option<String>,
    #[arg(long, hide = true)]
    pub effort: Option<String>,
    #[arg(long, hide = true)]
    pub json_schema: Option<String>,
    #[arg(long, hide = true)]
    pub thinking: Option<String>,
    #[arg(long, hide = true)]
    pub thinking_display: Option<String>,

    /// Initial prompt (reads stdin if piped)
    #[arg(value_name = "PROMPT")]
    pub initial_prompt: Option<String>,
}

impl Cli {
    pub fn warn_ignored_flags(&self) {
        let ignored = [
            ("fallback-model", self.fallback_model.is_some()),
            ("settings", self.settings.is_some()),
            ("setting-sources", self.setting_sources.is_some()),
            ("add-dir", self.add_dir.is_some()),
            ("strict-mcp-config", self.strict_mcp_config),
            ("include-hook-events", self.include_hook_events),
            ("mcp-config", self.mcp_config.is_some()),
            ("tools", self.tools.is_some()),
            ("betas", self.betas.is_some()),
            ("max-thinking-tokens", self.max_thinking_tokens.is_some()),
            ("effort", self.effort.is_some()),
            ("json-schema", self.json_schema.is_some()),
            ("thinking", self.thinking.is_some()),
            ("thinking-display", self.thinking_display.is_some()),
        ];
        for (flag, set) in &ignored {
            if *set {
                eprintln!("warning: --{flag} is accepted but ignored");
            }
        }
    }

    /// `--allowed-tools` replaces the allowlist and rejects an unknown name;
    /// `--disallowed-tools` adds to the denylist and skips one.
    pub fn apply_tool_flags(&self, agent: &mut AgentConfig) -> Result<()> {
        if !self.allowed_tools.is_empty() {
            agent.allowed_tools = self
                .allowed_tools
                .iter()
                .map(|t| normalize_tool_name(t))
                .collect::<Result<Vec<_>>>()?;
        }
        agent.disabled_tools.extend(
            self.disallowed_tools
                .iter()
                .filter_map(|t| normalize_tool_name(t).ok()),
        );
        Ok(())
    }

    pub fn is_sdk_mode(&self) -> bool {
        self.print && matches!(self.input_format, InputFormat::StreamJson)
    }

    pub fn host_prompt(&self) -> HostPrompt {
        HostPrompt::new(
            self.system_prompt.as_deref(),
            self.append_system_prompt.as_deref(),
        )
    }

    fn run_path(&self) -> RunPath {
        match self.command {
            Some(Command::Prompt(PromptArgs {
                variant: PromptVariant::System,
                tools: false,
                ..
            })) => RunPath::SystemPromptPreview,
            Some(_) => RunPath::Other,
            None if self.is_sdk_mode() => RunPath::Sdk,
            None if self.print => RunPath::Print,
            None => RunPath::Tui,
        }
    }

    /// The one list of which run paths read which flag. Only flags whose
    /// silent drop changes what the agent does are here. Output flags like
    /// `--verbose` stay out, because SDK wrappers pass them on every
    /// path. `every_visible_flag_is_placed` makes each new flag pick a side,
    /// and the matrix in `site/docs/content/cli/_index.md` is a copy by hand.
    fn scoped_flags(&self) -> [ScopedFlag; 7] {
        let host_prompt = self.host_prompt();
        [
            ScopedFlag {
                name: "system-prompt",
                set: host_prompt.replaces(),
                paths: HOST_PROMPT_PATHS,
            },
            ScopedFlag {
                name: "append-system-prompt",
                set: host_prompt.appends(),
                paths: HOST_PROMPT_PATHS,
            },
            ScopedFlag {
                name: "max-turns",
                set: self.max_turns.is_some(),
                paths: &[RunPath::Print, RunPath::Sdk],
            },
            ScopedFlag {
                name: "permission-mode",
                set: self.permission_mode.is_some(),
                paths: &[RunPath::Sdk],
            },
            ScopedFlag {
                name: "image",
                set: !self.images.is_empty(),
                paths: &[RunPath::Print],
            },
            ScopedFlag {
                name: "decision-timeout",
                set: self.decision_timeout.is_some(),
                paths: &[RunPath::Sdk],
            },
            ScopedFlag {
                name: "cp-events-file",
                set: self.cp_events_file.is_some(),
                paths: &[RunPath::Sdk],
            },
        ]
    }

    /// Runs before anything else, so a run path can read these flags as they
    /// are without checking again which path it is on.
    pub fn check_run_path_flags(&self) -> Result<(), UnsupportedFlag> {
        let path = self.run_path();
        let Some(flag) = self
            .scoped_flags()
            .into_iter()
            .find(|flag| flag.set && !flag.paths.contains(&path))
        else {
            return Ok(());
        };
        Err(UnsupportedFlag {
            flag: flag.name,
            path,
            supported: flag
                .paths
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", "),
        })
    }

    /// How long an SDK permission request may go unanswered before it is
    /// denied. `None` waits indefinitely (explicit `--decision-timeout 0`).
    /// The default bounds CP runs so a mobile approval that never arrives
    /// cannot park the agent forever.
    pub fn decision_timeout(&self) -> Option<Duration> {
        match self.decision_timeout {
            Some(0) => None,
            Some(secs) => Some(Duration::from_secs(secs)),
            None => Some(Duration::from_secs(300)),
        }
    }
    /// `None` when background tasks are off. `-p` promises one answer. An SDK
    /// client reads each result as finished work, and no turn wakes while its
    /// stdin is open, so a turn that ends with tasks still out looks done
    /// when it is not. Both only wait when asked to.
    pub fn background_wait(&self) -> Option<Duration> {
        let secs = self.background_timeout.unwrap_or(if self.print {
            0
        } else {
            DEFAULT_BACKGROUND_TIMEOUT_SECS
        });
        (secs > 0).then(|| Duration::from_secs(secs))
    }
}

#[derive(Subcommand)]
pub enum Command {
    /// List all available models
    Models,
    /// Manage sessions
    Session {
        #[command(subcommand)]
        action: SessionAction,
    },
    /// Run the index tool on a file to see how it looks like
    Index {
        path: String,
    },
    /// Update theodore to the latest version
    Update {
        /// Skip confirmation prompt
        #[arg(short = 'y', long)]
        yes: bool,
        /// Disable syntax highlighting
        #[arg(long)]
        no_color: bool,
    },
    /// Restore the previous version saved by the last update
    Rollback,
    Prompt(PromptArgs),
    /// Data migration utilities
    Migrate {
        #[command(subcommand)]
        action: MigrateAction,
    },
    /// Manage projects that may load automatic shared project configuration
    Trust {
        #[command(subcommand)]
        action: TrustAction,
    },
}

#[derive(Args)]
pub struct PromptArgs {
    /// Prompt variant: system (default), research, general
    #[arg(value_enum, default_value_t = PromptVariant::System)]
    pub variant: PromptVariant,
    /// Append the plan mode reminder to the system prompt
    #[arg(long)]
    pub plan: bool,
    /// Show tool definitions (JSON) instead of prompt text
    #[arg(long)]
    pub tools: bool,
    /// With --tools: show only tool names, one per line
    #[arg(long, requires = "tools")]
    pub names: bool,
}

#[derive(Subcommand)]
pub enum TrustAction {
    /// Trust a project to load automatic shared .project configuration
    Add {
        /// Project to trust. Defaults to the current directory
        path: Option<PathBuf>,
        /// Skip the confirmation prompt
        #[arg(long)]
        yes: bool,
    },
    /// Remove a stored project trust decision
    Remove {
        /// Project to remove. Defaults to the current directory
        path: Option<PathBuf>,
    },
    /// List stored project trust decisions
    List,
}

#[derive(Subcommand)]
pub enum SessionAction {
    /// List sessions
    List {
        /// Show sessions from all projects
        #[arg(short, long)]
        global: bool,
        /// Print machine-readable session summaries, one JSON array
        #[arg(long)]
        json: bool,
    },
    /// Delete a session
    Delete {
        /// Session ID (see `td session list`)
        #[arg(value_name = "SESSION_ID")]
        session_id: String,
        /// Skip the confirmation prompt
        #[arg(short, long)]
        force: bool,
    },
    /// Write a session as a portable JSON transcript to stdout
    Export {
        /// Session ID (see `td session list`)
        #[arg(value_name = "SESSION_ID")]
        session_id: String,
    },
    /// Store a JSON transcript as a new session in this directory and print its ID
    Import {
        /// Transcript file, or stdin when omitted or `-`
        #[arg(value_name = "FILE")]
        file: Option<PathBuf>,
    },
}

#[derive(Subcommand)]
pub enum MigrateAction {
    /// Move ~/.project/ to the XDG directories (project also does this on startup)
    Xdg,
}

fn normalize_tool_name(name: &str) -> Result<String> {
    let mut result = String::with_capacity(name.len() + 4);
    for (i, c) in name.chars().enumerate() {
        if c.is_ascii_uppercase() {
            if i > 0 {
                result.push('_');
            }
            result.push(c.to_ascii_lowercase());
        } else {
            result.push(c);
        }
    }
    if !is_builtin_tool(&result) {
        bail!(
            "unknown tool '{}'. Valid tools: {}",
            name,
            all_builtin_tool_names().join(", ")
        );
    }
    Ok(result)
}
