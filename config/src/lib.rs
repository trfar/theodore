use std::collections::HashMap;
use std::fs;
use std::num::NonZeroU16;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};
use std::time::Duration;

use globset::{GlobBuilder, GlobMatcher, GlobSet, GlobSetBuilder};
use config_macro::{ConfigSection, Merge};
use storage::paths;
use storage::sessions::{SessionMeta, StoredThinking, ThinkingParseError};
use serde::de::Error as DeError;
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Map as JsonMap, Value as JsonValue};
use strum::VariantArray;
use thiserror::Error;
use tracing::warn;

const PROJECT_DIR: &str = ".theodore";
const PERMISSIONS_FILE: &str = "permissions.toml";
const ENV_FILE: &str = ".env";
pub const UNTRUSTED_PROJECT_WRITE: &str =
    "folder is not trusted, so nothing was saved to .theodore/permissions.toml";

/// Held across `append_permission_rule`'s read-modify-write, so always-answers
/// from any session or tab of this process land one after another instead of
/// the last write dropping the others.
static PERMISSION_WRITE: Mutex<()> = Mutex::new(());

pub mod project;
pub use project::{GatedFile, TheodoreConfig, policy_grant};

pub mod providers;

pub const DEFAULT_MAX_OUTPUT_BYTES: usize = 50 * 1024;
pub const DEFAULT_MAX_OUTPUT_LINES: usize = 2000;
pub const DEFAULT_FLASH_DURATION_MS: u64 = 1500;
pub const DEFAULT_TYPEWRITER_MS_PER_CHAR: u64 = 4;
/// macOS terminals already send more wheel events the faster you scroll, so
/// one line per event is enough there.
pub const DEFAULT_MOUSE_SCROLL_LINES: u32 = if cfg!(target_os = "macos") { 1 } else { 3 };
pub const DEFAULT_MAX_INPUT_LINES: u32 = 20;
pub const DEFAULT_THINKING_LINES: usize = 3;
const NEVER_COLLAPSE_THINKING: i64 = -1;
const THINKING_LINES_RANGE: &str =
    "thinking_lines must be -1 (never collapse), 0 (header only) or a row count";

pub const MIN_MAX_INPUT_LINES: u32 = 1;

pub const DEFAULT_MAX_CONTINUATION_TURNS: u32 = 3;
pub const DEFAULT_COMPACTION_BUFFER: CompactionBuffer = CompactionBuffer::Percent(20);
/// What one turn asks to generate. A number of project's own choosing rather than
/// "whatever the window can spare", because the latter ties the output cap to a
/// prompt estimate, and an estimate that reads low buys a rejection from every
/// server enforcing `prompt + max_tokens <= context_window`.
///
/// An answer allowance, not a ceiling on the request: a turn asks for more
/// where an effort level needs the room.
pub const DEFAULT_MAX_TURN_OUTPUT: u32 = 32_768;

pub const DEFAULT_CONNECT_TIMEOUT_SECS: u64 = 10;
pub const DEFAULT_LOW_SPEED_TIMEOUT_SECS: u64 = 120;
pub const DEFAULT_STREAM_TIMEOUT_SECS: u64 = 300;

pub const DEFAULT_RETRY_BASE_MS: u64 = 2_000;
/// Server errors are retried for as long as they last, so this cap sets the
/// pace of a long outage: a minute between tries is around 180 requests over
/// three hours, where the old eight seconds would have sent around 1350.
pub const DEFAULT_RETRY_MAX_MS: u64 = 60_000;
pub const DEFAULT_MAX_TIMEOUT_RETRIES: u32 = 10;
/// Spent only on rate limits the server sent no `Retry-After` for, which is how
/// a spend cap reads, and that one does not clear for the rest of the billing
/// period.
pub const DEFAULT_MAX_RETRIES: u32 = 5;

pub const DEFAULT_MAX_LOG_BYTES_MB: u64 = 200;
pub const DEFAULT_MAX_LOG_FILES: u32 = 10;
pub const DEFAULT_INPUT_HISTORY_SIZE: usize = 100;

pub const MIN_OUTPUT_BYTES: usize = 1024;
pub const MIN_OUTPUT_LINES: usize = 10;
pub const MIN_MAX_CONTINUATION_TURNS: u32 = 1;
pub const MIN_COMPACTION_BUFFER: u32 = 1_000;
pub const MIN_MAX_TURN_OUTPUT: u32 = 1_024;
const MAX_COMPACTION_PERCENT: u8 = 99;
const COMPACTION_BUFFER_EXPECTED: &str =
    r#"a token count (e.g. 12000) or a percent of the context window (e.g. "20%")"#;
pub const MIN_MOUSE_SCROLL_LINES: u32 = 1;
pub const MIN_MAX_LOG_BYTES_MB: u64 = 1;
pub const MIN_MAX_LOG_FILES: u32 = 1;
pub const MIN_INPUT_HISTORY_SIZE: usize = 10;
pub const MIN_CONNECT_TIMEOUT_SECS: u64 = 1;
pub const MIN_LOW_SPEED_TIMEOUT_SECS: u64 = 1;
pub const MIN_STREAM_TIMEOUT_SECS: u64 = 10;

pub const MIN_RETRY_BASE_MS: u64 = 1;
pub const MIN_RETRY_MAX_MS: u64 = 1;

pub const DEFAULT_BUILTINS: &[&str] = &[
    "bash",
    "batch",
    "code_execution",
    "completion",
    "edit",
    "glob",
    "grep",
    "index",
    "list",
    "memory",
    "permissions",
    "question",
    "read",
    "sessions",
    "skill",
    "task",
    "thinking",
    "todo_write",
    "view_image",
    "webfetch",
    "websearch",
    "write",
];

/// All bundled plugins, including opt-in ones not in DEFAULT_BUILTINS.
/// Used by validation to allow `plugins.<name>` keys for bundled plugins.
pub const ALL_BUNDLED_PLUGINS: &[&str] = &[
    "bash", "batch", "code_execution", "completion", "edit", "glob", "grep",
    "index", "lib", "list", "memory", "permissions", "question", "read", "sessions", "skill",
    "task", "thinking", "todo_write", "view_image", "webfetch", "websearch",
    "write", "docsearch", "lazygit",
];

/// The [`DEFAULT_BUILTINS`] that declare a provider and register no tool, so
/// their names stay free.
pub const PROVIDER_BUILTINS: &[&str] = &[];

/// The [`DEFAULT_BUILTINS`] that only add UI or commands and register no tool,
/// so their names stay free.
pub const NON_TOOL_BUILTINS: &[&str] = &["completion", "permissions", "sessions", "thinking"];

/// Tools the edit plugin provides alongside `edit`, toggled through its options.
pub const EDIT_SUB_TOOLS: &[&str] = &["edit_lines", "insert_lines", "multiedit"];

pub const FILE_WRITE_TOOLS: &[&str] = &["write", "edit", "multiedit", "edit_lines", "insert_lines"];

const WILDCARD_LABEL: &str = "*.";
const LABEL_SEPARATOR: char = '.';
const WILDCARD: char = '*';
const PORT_SEPARATOR: char = ':';

/// A capability a lua plugin can hold. Declared in `plugin.toml`, recorded in
/// the package approval store, and named on every guarded `project.*` function.
///
/// It lives here rather than in `project-lua` so the tool layer can name the
/// permission a tool exposes without pulling in the lua runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, VariantArray)]
pub enum Permission {
    FsRead,
    FsWrite,
    Net,
    Run,
    Env,
    Agent,
    SessionRead,
    SessionWrite,
    SessionSettings,
    Input,
    Permissions,
}

impl Permission {
    /// Derived from the enum, because reading a manifest, rendering the docs
    /// and sizing a permission set all walk this, and a hand-written list is
    /// the one place a new variant gets forgotten.
    pub const ALL: &'static [Permission] = <Permission as VariantArray>::VARIANTS;

    /// A permission set is an array this long, indexed by `Permission as
    /// usize`, which is the position in [`Permission::ALL`] since both follow
    /// declaration order.
    pub const COUNT: usize = Permission::ALL.len();

    /// Parses the name used in `plugin.toml` and in the approval store.
    ///
    /// Both use one spelling on purpose. If an approval were recorded under a
    /// different name from the request, `intersect` would silently never
    /// match, and every managed package would run with nothing granted.
    pub fn from_key(key: &str) -> Option<Self> {
        Permission::ALL
            .iter()
            .copied()
            .find(|p| p.manifest_key() == key)
    }

    pub const fn manifest_key(self) -> &'static str {
        match self {
            Permission::FsRead => "fs_read",
            Permission::FsWrite => "fs_write",
            Permission::Net => "net",
            Permission::Run => "run",
            Permission::Env => "env",
            Permission::Agent => "agent",
            Permission::SessionRead => "session_read",
            Permission::SessionWrite => "session_write",
            Permission::SessionSettings => "session_settings",
            Permission::Input => "input",
            Permission::Permissions => "permissions",
        }
    }

    /// What the permission covers, in the words the reference renders. The
    /// boundaries live here so there is one answer to "which guard does this
    /// function belong under".
    pub const fn describes(self) -> &'static str {
        match self {
            Permission::FsRead => "reading files, and locating the directories project keeps them in",
            Permission::FsWrite => "creating, changing, and removing files",
            Permission::Net => "outbound network requests",
            Permission::Run => "starting processes",
            Permission::Env => "reading the process environment, where secrets live",
            Permission::Agent => {
                "starting model turns: prompting a chat, or running its own sessions"
            }
            Permission::SessionRead => {
                "reading conversation content: session history, the chat input draft, and the content fields of events"
            }
            Permission::SessionWrite => {
                "adding to, removing, or creating conversation content: new sessions, prompts, notices, and deleting sessions or task transcripts"
            }
            Permission::SessionSettings => {
                "changing how a session runs without touching its content: mode, title, model, thinking, fast mode, working directory"
            }
            Permission::Input => "changing the chat input, which is what your next Enter sends",
            Permission::Permissions => {
                "listing and removing permission rules, which decides what the agent may do without asking"
            }
        }
    }
}

impl std::fmt::Display for Permission {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.manifest_key())
    }
}

/// Matches a host and port against a plugin manifest's `net_hosts`. It lives
/// next to [`Permission`] because the network sandbox and the provider
/// registry both read the same list, and they must never disagree about it.
///
/// A pattern is an exact host, or a leading `*.` meaning "any subdomain of".
/// The wildcard never covers the bare domain or half a label, so
/// `*.example.com` takes `api.example.com` but not `example.com` or
/// `evilexample.com`. A pattern may end in `:port` to allow only that port.
/// Without one it allows every port, which is what lists written before ports
/// existed meant.
///
/// Both sides are canonicalised first, so `evil.test.` and `evil.test` are
/// the same host no matter which side spells it with the trailing dot.
pub fn host_allowed(host: &str, port: u16, patterns: &[String]) -> bool {
    let host = canonical_host(host);
    patterns
        .iter()
        .filter_map(|pattern| host_pattern(pattern))
        .any(|(pattern, allowed_port)| {
            allowed_port.is_none_or(|allowed| allowed == port)
                && match pattern.strip_prefix(WILDCARD_LABEL) {
                    Some(domain) => is_subdomain_of(host, domain),
                    None => host == pattern,
                }
        })
}

pub fn is_valid_host_pattern(pattern: &str) -> bool {
    host_pattern(pattern).is_some()
}

/// `None` means the pattern grants nothing. A bare `*.` would read as
/// "anywhere" and a `*` inside a name can never match a real host. Both look
/// like typos, and a list is a grant, so a typo must not open anything.
fn host_pattern(pattern: &str) -> Option<(&str, Option<u16>)> {
    let (host, port) = split_host_port(pattern)?;
    let host = canonical_host(host);
    let domain = host.strip_prefix(WILDCARD_LABEL).unwrap_or(host);
    (!domain.is_empty() && !domain.contains(WILDCARD)).then_some((host, port))
}

/// Reads `host`, `host:port` or `[v6]:port`, the one grammar both `net_hosts`
/// and `net.allowed_private_hosts` use. A bare `::1` has too many colons to
/// carry a port, so it is all host.
///
/// A broken port (`x`, `0`, empty) fails the whole entry. Dropping just the
/// port would quietly turn a typo into "every port".
pub fn split_host_port(entry: &str) -> Option<(&str, Option<u16>)> {
    let (host, port) = match entry.strip_prefix('[') {
        Some(rest) => match rest.split_once(']')? {
            (host, "") => (host, None),
            (host, tail) => (host, Some(tail.strip_prefix(PORT_SEPARATOR)?)),
        },
        None => match entry.rsplit_once(PORT_SEPARATOR) {
            Some((host, port)) if !host.contains(PORT_SEPARATOR) => (host, Some(port)),
            _ => (entry, None),
        },
    };
    if host.is_empty() {
        return None;
    }
    let port = match port {
        Some(port) => Some(port.parse::<NonZeroU16>().ok()?.get()),
        None => None,
    };
    Some((host, port))
}

/// `url::Url` already lowercases and punycodes hosts, so only two spellings
/// are left to fold: the trailing root dot, and the brackets a URL puts
/// around an IPv6 address.
fn canonical_host(host: &str) -> &str {
    let host = host
        .strip_prefix('[')
        .and_then(|host| host.strip_suffix(']'))
        .unwrap_or(host);
    host.strip_suffix(LABEL_SEPARATOR).unwrap_or(host)
}

fn is_subdomain_of(host: &str, domain: &str) -> bool {
    host.strip_suffix(domain)
        .is_some_and(|label| label.len() > 1 && label.ends_with(LABEL_SEPARATOR))
}

#[derive(Debug, Clone, Copy)]
pub enum ConfigValue {
    Bool(bool),
    U64(u64),
    Str(&'static str),
}

impl ConfigValue {
    pub fn format_default(&self) -> String {
        match self {
            Self::Bool(b) => if *b { "true" } else { "false" }.to_string(),
            Self::U64(v) => v.to_string(),
            Self::Str(s) => (*s).to_string(),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ConfigField {
    pub name: &'static str,
    pub ty: &'static str,
    pub default: ConfigValue,
    pub min: Option<u64>,
    pub env: Option<&'static str>,
    pub description: &'static str,
}

pub const TOP_LEVEL_FIELDS: &[ConfigField] = &[
    ConfigField {
        name: "always_yolo",
        ty: "bool",
        default: ConfigValue::Bool(false),
        min: None,
        env: None,
        description: "Start every session with YOLO mode (skip permission prompts, deny rules still apply)",
    },
    ConfigField {
        name: "always_fast",
        ty: "bool",
        default: ConfigValue::Bool(false),
        min: None,
        env: None,
        description: "Start every session with fast mode (per-model; ignored where the model has no fast tier)",
    },
    ConfigField {
        name: "always_thinking",
        ty: "bool | string",
        default: ConfigValue::Str("none"),
        min: None,
        env: None,
        description: "Pin the thinking level of every new session: true/\"adaptive\", false/\"off\", \"minimal\" to \"max\", or a token budget. Unset, new sessions start at the last `/thinking` level, or adaptive when that was never set",
    },
];

/// Expand `${VAR}` references in a config value from the process environment.
/// A variable that is unset OR set to empty fails with `Err(var)`, so callers
/// reject the whole value instead of sending a partially expanded one (e.g.
/// `Bearer ` with nothing after it). An unterminated `${` passes through
/// literally; there is no escape syntax for a literal `${`.
pub fn expand_env(value: &str) -> Result<String, String> {
    let mut out = String::with_capacity(value.len());
    let mut rest = value;
    while let Some(start) = rest.find("${") {
        out.push_str(&rest[..start]);
        let after = &rest[start + 2..];
        match after.find('}') {
            Some(end) => {
                let var = &after[..end];
                match std::env::var(var) {
                    Ok(v) if !v.is_empty() => out.push_str(&v),
                    _ => return Err(var.to_string()),
                }
                rest = &after[end + 1..];
            }
            None => {
                out.push_str(&rest[start..]);
                rest = "";
            }
        }
    }
    out.push_str(rest);
    Ok(out)
}

/// The variable names [`expand_env`] would look up in `value`.
pub fn env_var_refs(value: &str) -> impl Iterator<Item = &str> {
    value
        .split("${")
        .skip(1)
        .filter_map(|part| part.split_once('}').map(|(var, _)| var))
}

#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("invalid config: {section}.{field} = {value} is below minimum ({min})")]
    BelowMinimum {
        section: &'static str,
        field: &'static str,
        value: u64,
        min: u64,
    },
    #[error("invalid config: always_thinking: {0}")]
    Thinking(#[from] ThinkingParseError),
    #[error(
        "invalid config: plugins.{plugin}: no bundled plugin or installed \
         package is named \"{plugin}\" (available: {valid})"
    )]
    UnknownPlugin { plugin: String, valid: String },
    #[error("invalid config: provider.{field} contains invalid glob pattern `{pattern}`: {source}")]
    InvalidModelPattern {
        field: &'static str,
        pattern: String,
        #[source]
        source: globset::Error,
    },
    #[error("invalid config: trust.paths contains invalid glob pattern `{pattern}`: {source}")]
    InvalidTrustPattern {
        pattern: String,
        #[source]
        source: globset::Error,
    },
    #[error(
        "invalid config: instructions.overrides contains invalid glob pattern `{pattern}`: {source}"
    )]
    InvalidOverridePattern {
        pattern: String,
        #[source]
        source: globset::Error,
    },
}

fn check(
    section: &'static str,
    field: &'static str,
    value: u64,
    min: u64,
) -> Result<(), ConfigError> {
    if value < min {
        return Err(ConfigError::BelowMinimum {
            section,
            field,
            value,
            min,
        });
    }
    Ok(())
}

#[derive(Deserialize, Debug, Clone, PartialEq, Eq)]
#[serde(untagged)]
pub enum AlwaysThinking {
    Toggle(bool),
    Budget(u32),
    Mode(String),
}

impl AlwaysThinking {
    fn resolve(self) -> Result<StoredThinking, ThinkingParseError> {
        match self {
            Self::Toggle(true) => Ok(StoredThinking::Adaptive),
            Self::Toggle(false) => Ok(StoredThinking::Off),
            Self::Budget(n) => StoredThinking::parse_setting(&n.to_string()),
            Self::Mode(s) => StoredThinking::parse_setting(&s),
        }
    }
}

/// The `always_*` knobs that seed a session's own toggles.
///
/// One value, so every entry point that starts a session (TUI, `-p`, the SDK,
/// ACP) takes the whole set at once. A knob that lives here cannot be honoured
/// by one frontend and dropped by another, which is how `always_thinking` once
/// reached the TUI and nobody else.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SessionDefaults {
    pub fast: bool,
    pub thinking: Option<StoredThinking>,
}

impl SessionDefaults {
    /// Seeds a session that has not spoken yet. An unset knob means "no
    /// opinion" and leaves the session's own toggle alone, so a `/fast` from an
    /// earlier run survives a config that never mentions it.
    ///
    /// The model is nobody's business here. `RequestOptions::clamped` is the
    /// single gate for what the model can actually do, and the model can still
    /// change after this runs.
    pub fn seed(self, meta: &mut SessionMeta) {
        meta.fast |= self.fast;
        if self.thinking.is_some() {
            meta.thinking = self.thinking;
        }
    }
}

#[derive(Deserialize, Default, Debug, Merge)]
#[serde(default, deny_unknown_fields)]
pub struct RawConfig {
    pub always_yolo: Option<bool>,
    pub always_fast: Option<bool>,
    pub always_thinking: Option<AlwaysThinking>,
    #[serde(default)]
    #[merge(nested)]
    pub ui: UiFileConfig,
    #[merge(nested)]
    pub agent: AgentFileConfig,
    #[merge(nested)]
    pub provider: ProviderFileConfig,
    #[merge(nested)]
    pub storage: StorageFileConfig,
    #[merge(nested)]
    pub net: NetFileConfig,
    #[merge(nested)]
    pub trust: TrustFileConfig,
    #[merge(nested)]
    pub instructions: InstructionsFileConfig,
    // Old configs with a `telemetry` table still load: it is discarded here,
    // never read. Merge default (overlay wins) and it is dropped in `into_config`.
    #[serde(default)]
    pub telemetry: Option<toml::Table>,
    #[merge(with = merge_plugins)]
    pub plugins: HashMap<String, PluginFileConfig>,
}

fn merge_plugins(
    base: &mut HashMap<String, PluginFileConfig>,
    overlay: HashMap<String, PluginFileConfig>,
) {
    for (name, plugin) in overlay {
        let entry = base.entry(name).or_default();
        if plugin.enabled.is_some() {
            entry.enabled = plugin.enabled;
        }
        entry.opts.extend(plugin.opts);
    }
}

impl RawConfig {
    /// `packages` are the external package names discovery found. They are
    /// passed in rather than stored, because an installed package is host
    /// state: it is not written in any config file and must not survive a
    /// merge between two of them.
    pub fn into_config(self, packages: &[String]) -> Result<Config, ConfigError> {
        self.validate_plugin_tables(packages)?;
        let mut agent = AgentConfig::from_file(self.agent);
        agent.instructions = InstructionsConfig::from_file(self.instructions)?;
        let plugins = PluginsConfig::from_plugins_and_packages(self.plugins, packages);
        let mut net = NetConfig::from_file(self.net);
        // The websearch plugin fetches only the origin the user named as its
        // SearXNG base, so that one host:port is exempt from the SSRF guard
        // without a second, hand-synced allowlist entry. Deriving it here
        // keeps `net.allowed_private_hosts` the single list `load_plugins`
        // installs.
        if let Some(host) = searxng_allowed_private_host(&plugins)
            && !net.allowed_private_hosts.contains(&host)
        {
            net.allowed_private_hosts.push(host);
        }
        Ok(Config {
            always_yolo: self.always_yolo.unwrap_or(false),
            session_defaults: SessionDefaults {
                fast: self.always_fast.unwrap_or(false),
                thinking: self
                    .always_thinking
                    .map(AlwaysThinking::resolve)
                    .transpose()?,
            },
            ui: UiConfig::from_file(self.ui),
            agent,
            provider: ProviderConfig::from_file(self.provider)?,
            storage: StorageConfig::from_file(self.storage),
            net,
            trust: TrustConfig::from_file(self.trust)?,
            permissions: PermissionsConfig::default(),
            plugins,
        })
    }

    /// A `plugins.<name>` key that matches no bundled plugin is a typo or an
    /// old config, so fail loudly instead of letting it silently drift.
    fn validate_plugin_tables(&self, packages: &[String]) -> Result<(), ConfigError> {
        let mut unknown: Vec<&String> = self
            .plugins
            .keys()
            .filter(|name| !ALL_BUNDLED_PLUGINS.contains(&name.as_str()) && !packages.contains(name))
            .collect();
        unknown.sort();
        if let Some(&plugin) = unknown.first() {
            let mut valid: Vec<&str> = ALL_BUNDLED_PLUGINS.to_vec();
            valid.extend(packages.iter().map(String::as_str));
            valid.sort_unstable();
            return Err(ConfigError::UnknownPlugin {
                plugin: plugin.clone(),
                valid: valid.join(", "),
            });
        }
        Ok(())
    }
}

#[derive(Deserialize, Default, Debug)]
#[serde(default)]
pub struct PluginFileConfig {
    pub enabled: Option<bool>,
    /// Plugin-specific options passed through opaquely; each plugin declares
    /// and validates its own via `project.api.register_options`.
    #[serde(flatten)]
    pub opts: JsonMap<String, JsonValue>,
}

/// `ui.theme`: a theme for each terminal background. A single name is
/// shorthand for the same theme on both.
#[derive(Deserialize, Debug, Clone)]
#[serde(from = "ThemeSpec")]
pub struct ThemePair {
    pub light: String,
    pub dark: String,
}

#[derive(Deserialize)]
#[serde(untagged, deny_unknown_fields)]
enum ThemeSpec {
    Name(String),
    Pair { light: String, dark: String },
}

impl From<ThemeSpec> for ThemePair {
    fn from(spec: ThemeSpec) -> Self {
        match spec {
            ThemeSpec::Name(name) => Self {
                light: name.clone(),
                dark: name,
            },
            ThemeSpec::Pair { light, dark } => Self { light, dark },
        }
    }
}

impl ThemePair {
    pub fn name(&self, light_background: bool) -> &str {
        if light_background {
            &self.light
        } else {
            &self.dark
        }
    }

    pub fn follows_background(&self) -> bool {
        self.light != self.dark
    }
}

#[derive(Deserialize, Default, Debug, Merge)]
#[serde(default, deny_unknown_fields)]
pub struct UiFileConfig {
    pub splash_animation: Option<bool>,
    pub scrollbar: Option<bool>,
    pub inline_images: Option<bool>,
    pub notifications: Option<NotificationMethod>,
    pub program_status: Option<bool>,
    pub flash_duration_ms: Option<u64>,
    pub typewriter_ms_per_char: Option<u64>,
    pub mouse_scroll_lines: Option<u32>,
    pub thinking_lines: Option<ThinkingLines>,
    pub theme: Option<ThemePair>,
    pub clock_format: Option<ClockFormat>,
    #[merge(nested_option)]
    pub tool_output_lines: Option<ToolOutputLinesFile>,
    pub max_input_lines: Option<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThinkingLines {
    Never,
    /// Rows as wrapped on screen, not source lines, so a long paragraph
    /// cannot sneak past the limit.
    Tail(usize),
}

impl<'de> Deserialize<'de> for ThinkingLines {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        match i64::deserialize(deserializer)? {
            NEVER_COLLAPSE_THINKING => Ok(Self::Never),
            rows => usize::try_from(rows)
                .map(Self::Tail)
                .map_err(|_| D::Error::custom(THINKING_LINES_RANGE)),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum NotificationMethod {
    #[default]
    Auto,
    Osc9,
    Bell,
    Notify,
    Off,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompactionBuffer {
    Tokens(u32),
    Percent(u8),
}

impl CompactionBuffer {
    pub fn resolve(self, context_window: u32) -> u32 {
        match self {
            Self::Tokens(n) => n,
            Self::Percent(p) => (u64::from(context_window) * u64::from(p) / 100) as u32,
        }
    }
}

impl Serialize for CompactionBuffer {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Tokens(n) => s.serialize_u32(*n),
            Self::Percent(p) => s.collect_str(&format_args!("{p}%")),
        }
    }
}

impl<'de> Deserialize<'de> for CompactionBuffer {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct BufferVisitor;

        impl serde::de::Visitor<'_> for BufferVisitor {
            type Value = CompactionBuffer;

            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str(COMPACTION_BUFFER_EXPECTED)
            }

            fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<Self::Value, E> {
                u32::try_from(v)
                    .ok()
                    .filter(|n| *n >= MIN_COMPACTION_BUFFER)
                    .map(CompactionBuffer::Tokens)
                    .ok_or_else(|| {
                        E::custom(format!(
                            "compaction_buffer must be at least {MIN_COMPACTION_BUFFER} tokens"
                        ))
                    })
            }

            fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<Self::Value, E> {
                self.visit_u64(u64::try_from(v).unwrap_or(0))
            }

            fn visit_str<E: serde::de::Error>(self, s: &str) -> Result<Self::Value, E> {
                s.strip_suffix('%')
                    .and_then(|n| n.trim().parse::<u8>().ok())
                    .filter(|p| (1..=MAX_COMPACTION_PERCENT).contains(p))
                    .map(CompactionBuffer::Percent)
                    .ok_or_else(|| {
                        E::custom(format!(
                            "invalid compaction_buffer {s:?}: expected {COMPACTION_BUFFER_EXPECTED}"
                        ))
                    })
            }
        }

        d.deserialize_any(BufferVisitor)
    }
}

#[derive(Deserialize, Default, Debug, Merge)]
#[serde(default, deny_unknown_fields)]
pub struct AgentFileConfig {
    pub max_output_bytes: Option<usize>,
    pub max_output_lines: Option<usize>,
    pub max_continuation_turns: Option<u32>,
    pub max_turn_output: Option<u32>,
    pub compaction_buffer: Option<CompactionBuffer>,
    pub compaction_instructions: Option<String>,
    pub compaction_keep_recent: Option<u32>,
    pub post_compaction_instructions: Option<String>,
    pub stale_read_check: Option<bool>,
    pub rtk: Option<bool>,
    pub shell: Option<ShellPreference>,
}

#[derive(Deserialize, Default, Debug, Merge)]
#[serde(default, deny_unknown_fields)]
pub struct ProviderFileConfig {
    pub default_model: Option<String>,
    pub allowed_models: Option<Vec<String>>,
    pub excluded_models: Option<Vec<String>>,
    pub connect_timeout_secs: Option<u64>,
    pub low_speed_timeout_secs: Option<u64>,
    pub stream_timeout_secs: Option<u64>,
    pub retry_base_ms: Option<u64>,
    pub retry_max_ms: Option<u64>,
    pub max_retries: Option<u32>,
    pub max_timeout_retries: Option<u32>,
}

#[derive(Deserialize, Default, Debug, Merge)]
#[serde(default, deny_unknown_fields)]
pub struct NetFileConfig {
    pub allowed_private_hosts: Option<Vec<String>>,
}

/// Folder trust answered ahead of time. Only the global `init.lua` may set
/// this: a folder cannot vouch for itself, and `project-lua` strips the table
/// from every other scope before it reaches here.
#[derive(Deserialize, Default, Debug, Merge)]
#[serde(default, deny_unknown_fields)]
pub struct TrustFileConfig {
    pub paths: Option<Vec<String>>,
    pub prompt: Option<bool>,
}

impl TrustFileConfig {
    /// Whether the file mentioned trust at all, so the scope that is not
    /// allowed to set it can warn about exactly the configs that tried.
    pub fn is_set(&self) -> bool {
        self.paths.is_some() || self.prompt.is_some()
    }
}

/// Which instruction files Project loads. Only the global `init.lua` may set
/// this: a project file that could pick its own instructions would be
/// trusting itself, and `project-lua` strips the table from every other scope
/// before it reaches here.
#[derive(Deserialize, Default, Debug, Clone, Merge)]
#[serde(default, deny_unknown_fields)]
pub struct InstructionsFileConfig {
    /// Replaces the built-in file list. An empty list loads no project
    /// instruction files at all; `AGENTS.local.md` still loads.
    pub files: Option<Vec<String>>,
    /// Per-checkout overrides of `files`, matched by local `path` glob, git
    /// `remote` glob, or both. The first matching entry wins.
    #[merge(with = replace_if_non_empty)]
    pub overrides: Vec<ProjectOverrideFileConfig>,
}

impl InstructionsFileConfig {
    /// Whether the file mentioned instructions at all, so the scope that is
    /// not allowed to set them can warn about exactly the configs that tried.
    pub fn is_set(&self) -> bool {
        self.files.is_some() || !self.overrides.is_empty()
    }
}

fn replace_if_non_empty<T>(base: &mut Vec<T>, overlay: Vec<T>) {
    if !overlay.is_empty() {
        *base = overlay;
    }
}

/// One entry of the `instructions.overrides` list: a per-checkout file list,
/// matched by local `path` glob, git `remote` glob, or both.
#[derive(Deserialize, Default, Debug, Clone)]
#[serde(default, deny_unknown_fields)]
pub struct ProjectOverrideFileConfig {
    /// Glob matched against the canonical project root, like `trust.paths`.
    pub path: Option<String>,
    /// Glob matched against every git remote URL of the project, normalized
    /// to `host/path` (scheme, user, port and `.git` suffix removed).
    pub remote: Option<String>,
    /// The file list that applies when this entry matches. `None` keeps the
    /// global `files`.
    pub files: Option<Vec<String>>,
}

#[derive(Deserialize, Default, Debug, Merge)]
#[serde(default, deny_unknown_fields)]
pub struct StorageFileConfig {
    pub max_log_bytes_mb: Option<u64>,
    pub max_log_files: Option<u32>,
    pub input_history_size: Option<usize>,
}

#[derive(Default)]
struct PermissionsFileConfig {
    default: Option<DefaultEffect>,
    tools: HashMap<String, ToolPermissions>,
}

impl PermissionsFileConfig {
    /// An untrusted project may only restrict the agent, never widen it: keep
    /// explicit deny scopes and drop allow scopes plus every default, so the
    /// repository cannot set a fallback effect of its own.
    fn restrict_to_deny_scopes(&mut self) {
        self.default = None;
        for perms in self.tools.values_mut() {
            perms.allow = None;
            perms.default = None;
        }
    }
}

impl<'de> Deserialize<'de> for PermissionsFileConfig {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let table = toml::Table::deserialize(deserializer)?;
        let default = table
            .get("default")
            .and_then(|v| DefaultEffect::deserialize(v.clone()).ok());

        let mut tools = HashMap::new();

        for (k, v) in table.iter() {
            if k.is_empty() || k == "default" {
                continue;
            }
            if k == "mcp" {
                tracing::warn!(
                    "[mcp] tables are no longer read: MCP servers were removed; ignoring"
                );
                continue;
            }
            if let Ok(tp) = v.clone().try_into::<ToolPermissions>() {
                if k.contains('.') {
                    tracing::warn!(
                        key = k.as_str(),
                        "tool section [{k}] contains a dot: skipping"
                    );
                } else {
                    tools.insert(k.clone(), tp);
                }
            }
        }

        Ok(Self { default, tools })
    }
}

#[derive(Deserialize)]
struct ToolPermissions {
    allow: Option<ScopeSet>,
    deny: Option<ScopeSet>,
    default: Option<DefaultEffect>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum ScopeSet {
    All(bool),
    Scopes(Vec<String>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Effect {
    Allow,
    Deny,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DefaultEffect {
    Allow,
    Deny,
    #[default]
    Prompt,
}

impl From<Effect> for DefaultEffect {
    fn from(e: Effect) -> Self {
        match e {
            Effect::Allow => DefaultEffect::Allow,
            Effect::Deny => DefaultEffect::Deny,
        }
    }
}

#[derive(Debug, Clone)]
pub enum PermissionTarget {
    Global,
    Project(TheodoreConfig),
}

use std::sync::Arc;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ToolKey {
    Wildcard,
    Native(Arc<str>),
}

/// NOTE: `ToolKey` deliberately does not implement `serde::Deserialize`.
/// Use `ToolKey::parse(&str)` at deserialization boundaries — it performs
/// validation (wire format, server name, length) that a blanket Deserialize
/// would skip. All current deserialization paths go through `parse`.
impl serde::Serialize for ToolKey {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

/// Check if a name matches the LLM wire format: `^[a-zA-Z0-9_-]{1,64}$`.
/// Tool names with dots, over 64 chars, or special characters are rejected.
pub fn is_valid_wire_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 64
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

impl ToolKey {
    /// Parse a tool name into a `ToolKey`.
    ///
    /// Returns `Err` for malformed input (empty names, or names that don't
    /// match the wire format `^[a-zA-Z0-9_-]{1,64}$`).
    /// Use this at config/dispatch boundaries where input is untrusted.
    pub fn parse(name: &str) -> Result<Self, ToolKeyParseError> {
        if name.is_empty() {
            return Err(ToolKeyParseError::EmptyName);
        }
        if name == "*" {
            return Ok(Self::Wildcard);
        }
        if !is_valid_wire_name(name) {
            return Err(ToolKeyParseError::InvalidToolName(name.to_string()));
        }
        Ok(Self::Native(name.into()))
    }

    /// Create a `ToolKey` from a known-valid native tool name.
    ///
    /// # Panics
    ///
    /// Panics if `name` is empty or contains dots. Use `ToolKey::parse` for
    /// untrusted input.
    pub fn native(name: &str) -> Self {
        match name {
            "*" => Self::Wildcard,
            _ => {
                assert!(!name.is_empty(), "native tool name must not be empty");
                assert!(
                    !name.contains('.'),
                    "native tool name must not contain dots: {name:?} - use ToolKey::parse for untrusted input"
                );
                Self::Native(name.into())
            }
        }
    }
}

impl std::fmt::Display for ToolKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Wildcard => write!(f, "*"),
            Self::Native(name) => write!(f, "{name}"),
        }
    }
}

/// Error returned when a tool key string fails validation.
#[derive(Debug, thiserror::Error)]
pub enum ToolKeyParseError {
    #[error("tool name is empty")]
    EmptyName,
    #[error("invalid tool name {0:?}: must match [a-zA-Z0-9_-]{{1,64}}")]
    InvalidToolName(String),
}

#[derive(Debug, Clone)]
pub struct PermissionRule {
    pub tool: ToolKey,
    pub scope: Option<String>,
    pub effect: Effect,
}

#[derive(Debug, Clone, Default)]
pub struct PermissionsConfig {
    pub default: DefaultEffect,
    pub tool_defaults: HashMap<ToolKey, DefaultEffect>,
    pub rules: Vec<PermissionRule>,
    pub yolo: bool,
}

#[derive(Clone)]
pub struct Config {
    pub always_yolo: bool,
    pub session_defaults: SessionDefaults,
    pub ui: UiConfig,
    pub agent: AgentConfig,
    pub provider: ProviderConfig,
    pub storage: StorageConfig,
    pub net: NetConfig,
    pub trust: TrustConfig,
    pub permissions: PermissionsConfig,
    pub plugins: PluginsConfig,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
pub enum ClockFormat {
    #[serde(rename = "12h")]
    Hour12,
    #[serde(rename = "24h")]
    Hour24,
    #[default]
    #[serde(rename = "system")]
    System,
}

#[derive(Debug, Clone, ConfigSection)]
#[config(section = "ui")]
pub struct UiConfig {
    #[config(default = true, desc = "Show splash animation on startup")]
    pub splash_animation: bool,

    #[config(default = true, desc = "Show vertical scrollbar in scrollable areas")]
    pub scrollbar: bool,

    #[config(
        default = true,
        desc = "Render inline images in terminals with graphics support, falling back to an [image] line where nothing else names the image"
    )]
    pub inline_images: bool,

    #[config(
        default = NotificationMethod::Auto,
        ty = "string",
        default_doc = "auto",
        desc = "Notification method: auto, osc9, bell, notify, or off"
    )]
    pub notifications: NotificationMethod,

    #[config(
        default = true,
        desc = "Report session state (idle, working, blocked, done, error) to the terminal with OSC 7501"
    )]
    pub program_status: bool,

    #[config(default = DEFAULT_FLASH_DURATION_MS, desc = "Duration of flash messages (ms)")]
    pub flash_duration_ms: u64,

    #[config(default = DEFAULT_TYPEWRITER_MS_PER_CHAR, desc = "Typewriter effect speed (ms/char)")]
    pub typewriter_ms_per_char: u64,

    #[config(
        default = DEFAULT_MOUSE_SCROLL_LINES,
        min = MIN_MOUSE_SCROLL_LINES,
        default_doc = "1 on macOS, 3 elsewhere",
        desc = "Lines per mouse wheel scroll. Use 1 when your terminal runs on a Mac and Project runs remotely, e.g. over SSH"
    )]
    pub mouse_scroll_lines: u32,

    #[config(default = DEFAULT_MAX_INPUT_LINES, min = MIN_MAX_INPUT_LINES, desc = "Maximum visible input lines")]
    pub max_input_lines: u32,

    #[config(
        default = ThinkingLines::Tail(DEFAULT_THINKING_LINES),
        ty = "integer",
        default_doc = "3",
        desc = "Collapse model reasoning to its header and last N lines. Click to toggle. 0 shows only the header, -1 never collapses"
    )]
    pub thinking_lines: ThinkingLines,

    #[config(default = ClockFormat::System, ty = "String", default_doc = "system", desc = "Clock format for timestamps: \"12h\", \"24h\", or \"system\" (follow the OS preference, 24h when unknown)")]
    pub clock_format: ClockFormat,

    #[config(skip, default = "None")]
    pub theme: Option<ThemePair>,

    #[config(skip, default = "ToolOutputLines::default()")]
    pub tool_output_lines: ToolOutputLines,
}

impl UiConfig {
    pub fn flash_duration(&self) -> Duration {
        Duration::from_millis(self.flash_duration_ms)
    }

    fn from_file(f: UiFileConfig) -> Self {
        Self {
            splash_animation: f.splash_animation.unwrap_or(true),
            scrollbar: f.scrollbar.unwrap_or(true),
            inline_images: f.inline_images.unwrap_or(true),
            notifications: f.notifications.unwrap_or_default(),
            program_status: f.program_status.unwrap_or(true),
            flash_duration_ms: f.flash_duration_ms.unwrap_or(DEFAULT_FLASH_DURATION_MS),
            typewriter_ms_per_char: f
                .typewriter_ms_per_char
                .unwrap_or(DEFAULT_TYPEWRITER_MS_PER_CHAR),
            mouse_scroll_lines: f.mouse_scroll_lines.unwrap_or(DEFAULT_MOUSE_SCROLL_LINES),
            max_input_lines: f.max_input_lines.unwrap_or(DEFAULT_MAX_INPUT_LINES),
            thinking_lines: f
                .thinking_lines
                .unwrap_or(ThinkingLines::Tail(DEFAULT_THINKING_LINES)),
            clock_format: f.clock_format.unwrap_or_default(),
            theme: f.theme,
            tool_output_lines: ToolOutputLines::from_file(f.tool_output_lines),
        }
    }
}

/// Declares every `ui.tool_output_lines` key once: the file struct, the
/// resolved struct, its defaults and the lookup by field all come from this
/// list.
macro_rules! tool_output_lines {
    ($($field:ident = $default:expr),+ $(,)?) => {
        #[derive(Deserialize, Default, Debug, Merge)]
        #[serde(default, deny_unknown_fields)]
        pub struct ToolOutputLinesFile {
            $(pub $field: Option<usize>,)+
        }

        #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
        #[serde(default)]
        pub struct ToolOutputLines {
            $(pub $field: usize,)+
        }

        impl ToolOutputLines {
            pub const DEFAULT: Self = Self { $($field: $default),+ };

            pub const FIELD_DEFAULTS: &[(&'static str, usize)] =
                &[$((stringify!($field), Self::DEFAULT.$field)),+];

            fn from_file(f: Option<ToolOutputLinesFile>) -> Self {
                let f = f.unwrap_or_default();
                Self { $($field: f.$field.unwrap_or(Self::DEFAULT.$field)),+ }
            }

            pub fn get(&self, tool: &str) -> usize {
                match Self::field_for(tool) {
                    $(stringify!($field) => self.$field,)+
                    _ => self.other,
                }
            }
        }
    };
}

tool_output_lines! {
    bash = 3,
    code_execution = 3,
    task = 3,
    index = 0,
    grep = 3,
    read = 0,
    write = 5,
    web = 3,
    other = 3,
}

impl ToolOutputLines {
    pub fn field_for(tool: &str) -> &'static str {
        match tool {
            "bash" => "bash",
            "code_execution" => "code_execution",
            "task" => "task",
            "index" => "index",
            "grep" | "glob" => "grep",
            "read" | "list" => "read",
            "memory" => "write",
            tool if FILE_WRITE_TOOLS.contains(&tool) => "write",
            "webfetch" | "websearch" => "web",
            _ => "other",
        }
    }
}

impl Default for ToolOutputLines {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Only Windows reads this, Unix always runs `bash -c`. There is no `Cmd`
/// variant because `cmd` is just a program too, one that wants `/C`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ShellPreference {
    #[default]
    #[serde(rename = "auto")]
    Auto,
    #[serde(untagged)]
    Program(PathBuf),
}

#[derive(Debug, Clone, ConfigSection, Serialize)]
#[config(section = "agent")]
pub struct AgentConfig {
    #[config(default = DEFAULT_MAX_OUTPUT_BYTES, min = MIN_OUTPUT_BYTES, desc = "Max bytes of tool output the model sees")]
    pub max_output_bytes: usize,

    #[config(default = DEFAULT_MAX_OUTPUT_LINES, min = MIN_OUTPUT_LINES, desc = "Max lines of tool output the model sees")]
    pub max_output_lines: usize,

    #[config(default = DEFAULT_MAX_CONTINUATION_TURNS, min = MIN_MAX_CONTINUATION_TURNS, desc = "Max automatic continuation turns")]
    pub max_continuation_turns: u32,

    #[config(default = DEFAULT_MAX_TURN_OUTPUT, min = MIN_MAX_TURN_OUTPUT, desc = "Output tokens one turn asks for, raised where an effort level needs the room and capped by the model's own limit")]
    pub max_turn_output: u32,

    #[config(default = DEFAULT_COMPACTION_BUFFER, ty = "u32 | string", default_doc = "20%", desc = "Context reserved for compaction: token count or percent of the context window (e.g. \"20%\")")]
    pub compaction_buffer: CompactionBuffer,

    #[config(
        ty = "String",
        default = "None",
        desc = "Extra instructions appended to the compaction summary prompt"
    )]
    pub compaction_instructions: Option<String>,

    #[config(skip, default = "None")]
    pub compaction_keep_recent: Option<u32>,

    #[config(
        ty = "String",
        default = "None",
        desc = "Extra instructions the agent receives after any compaction (e.g. re-read plan.md)"
    )]
    pub post_compaction_instructions: Option<String>,

    #[config(
        default = true,
        desc = "Require re-reading a file that changed on disk before editing it"
    )]
    pub stale_read_check: bool,

    #[config(
        default = true,
        desc = "Rewrite the model's bash commands with [rtk](https://github.com/rtk-ai/rtk) when it is installed"
    )]
    pub rtk: bool,

    #[config(
        default = ShellPreference::Auto,
        ty = "string",
        default_doc = "auto",
        desc = "Shell for string commands on Windows (`jobstart`, UI `!`): `auto` (Git Bash if installed, else `cmd.exe`), `cmd`, or a path to an executable"
    )]
    pub shell: ShellPreference,

    #[config(skip, default = "None")]
    pub max_turns: Option<u32>,

    #[config(skip, default = "Vec::new()")]
    pub allowed_tools: Vec<String>,

    /// Only from the CLI's `--disallowed-tools`. A disabled plugin never
    /// registers its tool, so its name stays free for another plugin to claim.
    #[config(skip, default = "Vec::new()")]
    pub disabled_tools: Vec<String>,

    /// Which instruction files load, and the per-project overrides. Set from
    /// the top-level `instructions` table in `into_config`, not from the
    /// `[agent]` section, because only the global `init.lua` may set them.
    #[config(skip, default = "InstructionsConfig::default()")]
    pub instructions: InstructionsConfig,
}

impl AgentConfig {
    fn from_file(file: AgentFileConfig) -> Self {
        Self {
            max_output_bytes: file.max_output_bytes.unwrap_or(DEFAULT_MAX_OUTPUT_BYTES),
            max_output_lines: file.max_output_lines.unwrap_or(DEFAULT_MAX_OUTPUT_LINES),
            max_continuation_turns: file
                .max_continuation_turns
                .unwrap_or(DEFAULT_MAX_CONTINUATION_TURNS),
            max_turn_output: file.max_turn_output.unwrap_or(DEFAULT_MAX_TURN_OUTPUT),
            compaction_buffer: file.compaction_buffer.unwrap_or(DEFAULT_COMPACTION_BUFFER),
            compaction_instructions: file.compaction_instructions,
            compaction_keep_recent: file.compaction_keep_recent,
            post_compaction_instructions: file.post_compaction_instructions,
            stale_read_check: file.stale_read_check.unwrap_or(true),
            rtk: file.rtk.unwrap_or(true),
            shell: file.shell.unwrap_or_default(),
            max_turns: None,
            allowed_tools: Vec::new(),
            disabled_tools: Vec::new(),
            instructions: InstructionsConfig::default(),
        }
    }
}

#[derive(Debug, Clone, ConfigSection)]
#[config(section = "provider", fields_only)]
pub struct ProviderConfig {
    #[config(ty = "String", desc = "Default model identifier (e.g. `radiance/Qwen4-35B-A3B`)")]
    pub default_model: Option<String>,

    #[config(
        ty = "string[]",
        default_doc = "[]",
        desc = "Glob patterns for permitted qualified model specs; empty permits all models"
    )]
    pub allowed_models: Vec<String>,

    #[config(
        ty = "string[]",
        default_doc = "[]",
        desc = "Glob patterns for excluded qualified model specs; exclusions take precedence"
    )]
    pub excluded_models: Vec<String>,

    #[config(skip)]
    pub model_policy: ModelPolicy,

    #[config(key = "connect_timeout_secs", ty = "u64", default = DEFAULT_CONNECT_TIMEOUT_SECS,
             min = MIN_CONNECT_TIMEOUT_SECS, val = "self.connect_timeout.as_secs()",
             desc = "HTTP connect timeout (seconds)")]
    pub connect_timeout: Duration,

    #[config(key = "low_speed_timeout_secs", ty = "u64", default = DEFAULT_LOW_SPEED_TIMEOUT_SECS,
             min = MIN_LOW_SPEED_TIMEOUT_SECS, val = "self.low_speed_timeout.as_secs()",
             desc = "Low speed timeout (seconds with less than 1 byte received)")]
    pub low_speed_timeout: Duration,

    #[config(key = "stream_timeout_secs", ty = "u64", default = DEFAULT_STREAM_TIMEOUT_SECS,
             min = MIN_STREAM_TIMEOUT_SECS, val = "self.stream_timeout.as_secs()",
             desc = "Streaming response timeout (seconds)")]
    pub stream_timeout: Duration,

    #[config(key = "retry_base_ms", ty = "u64", default = DEFAULT_RETRY_BASE_MS,
             min = MIN_RETRY_BASE_MS,
             desc = "Base delay between retries (milliseconds, grows per attempt)")]
    pub retry_base_ms: u64,

    #[config(key = "retry_max_ms", ty = "u64", default = DEFAULT_RETRY_MAX_MS,
             min = MIN_RETRY_MAX_MS,
             desc = "Cap on the guessed retry backoff (milliseconds)")]
    pub retry_max_ms: u64,

    #[config(key = "max_retries", ty = "u32", default = DEFAULT_MAX_RETRIES,
             desc = "Max retries on a rate limit the server sent no Retry-After for, 0 to never retry them")]
    pub max_retries: u32,

    #[config(key = "max_timeout_retries", ty = "u32", default = DEFAULT_MAX_TIMEOUT_RETRIES,
             desc = "Max retries on stream timeouts")]
    pub max_timeout_retries: u32,
}

impl Default for ProviderConfig {
    fn default() -> Self {
        Self {
            default_model: None,
            allowed_models: Vec::new(),
            excluded_models: Vec::new(),
            model_policy: ModelPolicy::allow_all(),
            connect_timeout: Duration::from_secs(DEFAULT_CONNECT_TIMEOUT_SECS),
            low_speed_timeout: Duration::from_secs(DEFAULT_LOW_SPEED_TIMEOUT_SECS),
            stream_timeout: Duration::from_secs(DEFAULT_STREAM_TIMEOUT_SECS),
            retry_base_ms: DEFAULT_RETRY_BASE_MS,
            retry_max_ms: DEFAULT_RETRY_MAX_MS,
            max_retries: DEFAULT_MAX_RETRIES,
            max_timeout_retries: DEFAULT_MAX_TIMEOUT_RETRIES,
        }
    }
}

impl ProviderConfig {
    fn from_file(f: ProviderFileConfig) -> Result<Self, ConfigError> {
        let allowed_models = f.allowed_models.unwrap_or_default();
        let excluded_models = f.excluded_models.unwrap_or_default();
        let model_policy = ModelPolicy::new(&allowed_models, &excluded_models)?;
        Ok(Self {
            default_model: f.default_model,
            allowed_models,
            excluded_models,
            model_policy,
            connect_timeout: Duration::from_secs(
                f.connect_timeout_secs
                    .unwrap_or(DEFAULT_CONNECT_TIMEOUT_SECS),
            ),
            low_speed_timeout: Duration::from_secs(
                f.low_speed_timeout_secs
                    .unwrap_or(DEFAULT_LOW_SPEED_TIMEOUT_SECS),
            ),
            stream_timeout: Duration::from_secs(
                f.stream_timeout_secs.unwrap_or(DEFAULT_STREAM_TIMEOUT_SECS),
            ),
            retry_base_ms: f.retry_base_ms.unwrap_or(DEFAULT_RETRY_BASE_MS),
            retry_max_ms: f.retry_max_ms.unwrap_or(DEFAULT_RETRY_MAX_MS),
            max_retries: f.max_retries.unwrap_or(DEFAULT_MAX_RETRIES),
            max_timeout_retries: f.max_timeout_retries.unwrap_or(DEFAULT_MAX_TIMEOUT_RETRIES),
        })
    }
}

#[derive(Debug, Clone)]
pub struct ModelPolicy {
    allowed: GlobSet,
    excluded: GlobSet,
    has_allowed_models: bool,
}

impl Default for ModelPolicy {
    fn default() -> Self {
        Self::allow_all()
    }
}

impl ModelPolicy {
    fn allow_all() -> Self {
        Self::new(&[], &[]).expect("empty model policy is valid")
    }

    pub fn new(allowed_models: &[String], excluded_models: &[String]) -> Result<Self, ConfigError> {
        Ok(Self {
            allowed: Self::compile("allowed_models", allowed_models)?,
            excluded: Self::compile("excluded_models", excluded_models)?,
            has_allowed_models: !allowed_models.is_empty(),
        })
    }

    fn compile(field: &'static str, patterns: &[String]) -> Result<GlobSet, ConfigError> {
        let mut globset = GlobSetBuilder::new();
        for pattern in patterns {
            let glob = GlobBuilder::new(pattern)
                .literal_separator(false)
                .build()
                .map_err(|source| ConfigError::InvalidModelPattern {
                    field,
                    pattern: pattern.clone(),
                    source,
                })?;
            globset.add(glob);
        }
        globset
            .build()
            .map_err(|source| ConfigError::InvalidModelPattern {
                field,
                pattern: String::new(),
                source,
            })
    }

    pub fn is_restrictive(&self) -> bool {
        self.has_allowed_models || !self.excluded.is_empty()
    }

    pub fn allows(&self, spec: &str) -> bool {
        (!self.has_allowed_models || self.allowed.is_match(spec)) && !self.excluded.is_match(spec)
    }
}

#[derive(Debug, Clone, Copy, ConfigSection)]
#[config(section = "storage", fields_only)]
pub struct StorageConfig {
    #[config(key = "max_log_bytes_mb", ty = "u64", default = DEFAULT_MAX_LOG_BYTES_MB,
             min = MIN_MAX_LOG_BYTES_MB, val = "self.max_log_bytes / (1024 * 1024)",
             desc = "Max total log size (MB)")]
    pub max_log_bytes: u64,

    #[config(default = DEFAULT_MAX_LOG_FILES, min = MIN_MAX_LOG_FILES,
             desc = "Max number of log files to keep")]
    pub max_log_files: u32,

    #[config(default = DEFAULT_INPUT_HISTORY_SIZE, min = MIN_INPUT_HISTORY_SIZE,
             desc = "Number of input history entries to retain")]
    pub input_history_size: usize,
}

impl Default for StorageConfig {
    fn default() -> Self {
        Self {
            max_log_bytes: DEFAULT_MAX_LOG_BYTES_MB * 1024 * 1024,
            max_log_files: DEFAULT_MAX_LOG_FILES,
            input_history_size: DEFAULT_INPUT_HISTORY_SIZE,
        }
    }
}

impl StorageConfig {
    fn from_file(f: StorageFileConfig) -> Self {
        Self {
            max_log_bytes: f.max_log_bytes_mb.unwrap_or(DEFAULT_MAX_LOG_BYTES_MB) * 1024 * 1024,
            max_log_files: f.max_log_files.unwrap_or(DEFAULT_MAX_LOG_FILES),
            input_history_size: f.input_history_size.unwrap_or(DEFAULT_INPUT_HISTORY_SIZE),
        }
    }
}

/// Escape hatches for the SSRF guard in `project.net`, which every HTTP tool
/// goes through. The model picks the URL, so private and metadata addresses
/// are refused unless the user named the host here.
#[derive(Debug, Clone, ConfigSection)]
#[config(section = "net")]
pub struct NetConfig {
    #[config(
        ty = "string[]",
        default = "Vec::new()",
        default_doc = "[]",
        desc = "Hosts allowed to resolve to a private or loopback address, as `host`, `host:port`, or a CIDR range. Plain `http://` is kept for them instead of being upgraded to `https://`"
    )]
    pub allowed_private_hosts: Vec<String>,
}

impl NetConfig {
    fn from_file(f: NetFileConfig) -> Self {
        Self {
            allowed_private_hosts: f.allowed_private_hosts.unwrap_or_default(),
        }
    }
}

/// The `host:port` the websearch plugin's SearXNG backend fetches, derived
/// from the user's own `plugins.websearch` options. Only the `searxng`
/// provider needs a private-address exemption: the other backends are
/// public endpoints. The base URL option wins over the `SEARXNG_BASE_URL`
/// env var, mirroring `searxng.resolve_base` in the plugin, and the entry
/// is always port-pinned so an HTTPS front on a non-default port and a
/// plain-HTTP LAN address are each exempt only on their own port.
fn searxng_allowed_private_host(plugins: &PluginsConfig) -> Option<String> {
    if !plugins.names.iter().any(|name| name == "websearch") {
        return None;
    }
    let opts = plugins.opts.get("websearch")?;
    if opts.get("provider").and_then(JsonValue::as_str) != Some("searxng") {
        return None;
    }
    let base = opts
        .get("searxng_base_url")
        .and_then(JsonValue::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .or_else(|| {
            std::env::var("SEARXNG_BASE_URL")
                .ok()
                .map(|v| v.trim().to_owned())
                .filter(|s| !s.is_empty())
        })?;
    host_port_from_base_url(&base)
}

/// `https://host:10015/path` -> `host:10015`; a bare host gets its scheme's
/// default port. Anything that is not a plain http(s) origin with no
/// userinfo is refused rather than guessed at.
fn host_port_from_base_url(base: &str) -> Option<String> {
    let (scheme, rest) = base.split_once("://")?;
    let default_port = match scheme.to_ascii_lowercase().as_str() {
        "http" => 80,
        "https" => 443,
        _ => return None,
    };
    let authority = rest.split(['/', '?', '#']).next()?;
    if authority.is_empty() || authority.contains('@') {
        return None;
    }
    if let Some(bracketed) = authority.strip_prefix('[') {
        let (host, after) = bracketed.split_once(']')?;
        if host.is_empty() {
            return None;
        }
        let port = match after {
            "" => default_port,
            rest if rest.starts_with(':') => {
                let port: u16 = rest[1..].parse().ok()?;
                if port == 0 {
                    return None;
                }
                port
            }
            _ => return None,
        };
        return Some(format!("[{host}]:{port}"));
    }
    if authority.matches(':').count() > 1 {
        return None;
    }
    if let Some((host, port)) = authority.rsplit_once(':')
        && !host.is_empty()
        && !port.is_empty()
        && port.bytes().all(|b| b.is_ascii_digit())
    {
        let port: u16 = port.parse().ok()?;
        if port == 0 {
            return None;
        }
        return Some(format!("{host}:{port}"));
    }
    Some(format!("{authority}:{default_port}"))
}

/// Compiled `trust.paths`, matched against the canonical project root the
/// trust store keys on. The patterns are kept next to the [`GlobSet`] so a
/// grant can name the one that produced it.
///
/// Reading this from the global `init.lua` adds no power: that file already
/// runs arbitrary Lua in this process. Ask through
/// [`project::policy_grant`](crate::project::policy_grant) so a match is
/// recorded like any other yes.
#[derive(Debug, Clone)]
pub struct TrustConfig {
    matcher: GlobSet,
    patterns: Vec<String>,
    pub prompt: bool,
}

impl Default for TrustConfig {
    fn default() -> Self {
        Self {
            matcher: GlobSet::empty(),
            patterns: Vec::new(),
            prompt: true,
        }
    }
}

impl TrustConfig {
    pub fn from_file(f: TrustFileConfig) -> Result<Self, ConfigError> {
        let patterns = f.paths.unwrap_or_default();
        Ok(Self {
            matcher: Self::compile(&patterns)?,
            patterns,
            prompt: f.prompt.unwrap_or(true),
        })
    }

    /// `literal_separator` is on, unlike [`ModelPolicy`]: a path is segmented,
    /// so `~/src/*` must mean the projects directly under it and `~/src/**`
    /// the whole tree.
    fn compile(patterns: &[String]) -> Result<GlobSet, ConfigError> {
        let mut globset = GlobSetBuilder::new();
        for pattern in patterns {
            let glob = GlobBuilder::new(&expand_home(pattern))
                .literal_separator(true)
                .build()
                .map_err(|source| ConfigError::InvalidTrustPattern {
                    pattern: pattern.clone(),
                    source,
                })?;
            globset.add(glob);
        }
        globset
            .build()
            .map_err(|source| ConfigError::InvalidTrustPattern {
                pattern: String::new(),
                source,
            })
    }

    /// The pattern as the user wrote it, not the expanded form, since it is
    /// what they would search their `init.lua` for.
    pub(crate) fn matched_pattern(&self, root: &Path) -> Option<&str> {
        let matched = *self.matcher.matches(root).first()?;
        self.patterns.get(matched).map(String::as_str)
    }
}

/// Globs are matched against absolute canonical paths, so a leading `~` has to
/// become one. An unknown home leaves the pattern alone, where it simply
/// matches nothing. `~user` is not a home reference and is left alone too.
fn expand_home(pattern: &str) -> String {
    let Some(rest) = pattern
        .strip_prefix('~')
        .filter(|rest| rest.is_empty() || rest.starts_with('/'))
    else {
        return pattern.to_owned();
    };
    match paths::home() {
        Some(home) => format!("{}{rest}", home.display()),
        None => pattern.to_owned(),
    }
}

/// Resolved `instructions` config. Carried on [`AgentConfig`] so every
/// instruction load sees the same answer.
#[derive(Debug, Clone, Default, Serialize)]
pub struct InstructionsConfig {
    /// `None` loads the built-in file list.
    pub files: Option<Vec<String>>,
    pub overrides: Vec<ProjectOverride>,
}

impl InstructionsConfig {
    pub fn from_file(file: InstructionsFileConfig) -> Result<Self, ConfigError> {
        let mut resolved = Vec::with_capacity(file.overrides.len());
        for entry in file.overrides {
            resolved.push(ProjectOverride {
                path_matcher: compiled_matcher(entry.path.as_deref(), compile_path_glob)?,
                remote_matcher: compiled_matcher(entry.remote.as_deref(), compile_remote_glob)?,
                path: entry.path,
                remote: entry.remote,
                files: entry.files,
            });
        }
        Ok(Self {
            files: file.files,
            overrides: resolved,
        })
    }

    /// Whether any `overrides` entry matches on `remote`, so the caller knows
    /// it has to read the project's git remotes before resolving.
    pub fn needs_remotes(&self) -> bool {
        self.overrides.iter().any(|entry| entry.remote.is_some())
    }

    /// The file list that applies to the project at `project_root`, whose git
    /// remotes are `remotes`. The first matching `overrides` entry wins;
    /// `default` applies when nothing configured does.
    pub fn resolve_files(
        &self,
        project_root: &Path,
        remotes: &[String],
        default: &[&str],
    ) -> Vec<String> {
        let mut files = self.files.clone();
        for entry in &self.overrides {
            if entry.matches(project_root, remotes) {
                if let Some(entry_files) = &entry.files {
                    files = Some(entry_files.clone());
                }
                break;
            }
        }
        files.unwrap_or_else(|| default.iter().map(|file| file.to_string()).collect())
    }
}

/// One `instructions.overrides` entry, with its matchers precompiled at load.
#[derive(Debug, Clone, Serialize)]
pub struct ProjectOverride {
    pub path: Option<String>,
    pub remote: Option<String>,
    pub files: Option<Vec<String>>,
    #[serde(skip)]
    path_matcher: Option<GlobMatcher>,
    #[serde(skip)]
    remote_matcher: Option<GlobMatcher>,
}

fn compiled_matcher(
    pattern: Option<&str>,
    compile: fn(&str) -> Result<GlobMatcher, globset::Error>,
) -> Result<Option<GlobMatcher>, ConfigError> {
    let Some(pattern) = pattern else {
        return Ok(None);
    };
    compile(pattern)
        .map(Some)
        .map_err(|source| ConfigError::InvalidOverridePattern {
            pattern: pattern.to_owned(),
            source,
        })
}

/// `path` patterns name local directories, so `~` expands like
/// `trust.paths`; `remote` patterns match the normalized URL instead.
fn compile_path_glob(pattern: &str) -> Result<GlobMatcher, globset::Error> {
    GlobBuilder::new(&expand_home(pattern))
        .literal_separator(true)
        .build()
        .map(|glob| glob.compile_matcher())
}

fn compile_remote_glob(pattern: &str) -> Result<GlobMatcher, globset::Error> {
    GlobBuilder::new(pattern)
        .literal_separator(true)
        .build()
        .map(|glob| glob.compile_matcher())
}

impl ProjectOverride {
    /// Both matchers must match when both are set; an entry with neither
    /// matches every project.
    fn matches(&self, project_root: &Path, remotes: &[String]) -> bool {
        if let Some(matcher) = &self.path_matcher
            && !matcher.is_match(project_root)
        {
            return false;
        }
        if let Some(matcher) = &self.remote_matcher
            && !remotes
                .iter()
                .any(|url| matcher.is_match(normalize_remote_url(url)))
        {
            return false;
        }
        true
    }
}

/// A remote URL reduced to `host/path`, so a `remote` glob names the project
/// and not the transport: `https://host/a/b.git`, `ssh://git@host/a/b.git`
/// and `git@host:a/b.git` all become `host/a/b`.
fn normalize_remote_url(url: &str) -> String {
    let mut s = url.trim();
    let has_scheme = s.contains("://");
    if let Some((_, rest)) = s.split_once("://") {
        s = rest;
    }
    // `user@` goes next: `ssh://git@host/...` and scp-like `git@host:...`
    if let Some((user, rest)) = s.split_once('@')
        && !user.contains('/')
        && (has_scheme || !user.contains(':'))
    {
        s = rest;
    }
    let mut normalized = s.trim_end_matches('/').to_owned();
    // What is left is `host/path`, `host:port/path` or scp-like `host:path`.
    // A drive letter (`C:\...`) is a single character, an intranet host may
    // have no dot, so only that one stays alone.
    if let Some((host, rest)) = normalized.split_once(':')
        && host.len() > 1
        && !host.contains('/')
    {
        match rest.split_once('/') {
            // `host:port/path`: the port is dropped
            Some((port, path)) if !port.is_empty() && port.bytes().all(|b| b.is_ascii_digit()) => {
                normalized = format!("{host}/{path}");
            }
            // scp-like `host:path`
            _ => normalized = format!("{host}/{rest}"),
        }
    }
    if let Some(stripped) = normalized.strip_suffix(".git") {
        normalized = stripped.to_owned();
    }
    normalized
}

#[derive(Debug, Clone, Default)]
pub struct PluginsConfig {
    pub enabled: bool,
    /// Enabled bundled plugins. Deliberately does not include packages: the
    /// host loads the two from different places, and mixing them here made
    /// `load_builtins` reject every installed package by name.
    pub names: Vec<String>,
    /// Enabled external packages.
    pub packages: Vec<String>,
    /// Per-plugin option tables, without `enabled`. Each plugin validates its
    /// own via `project.api.register_options` at load time.
    pub opts: HashMap<String, JsonMap<String, JsonValue>>,
}

impl PluginsConfig {
    pub fn from_plugins(plugins: HashMap<String, PluginFileConfig>) -> Self {
        Self::from_plugins_and_packages(plugins, &[])
    }

    /// Installed packages default to enabled like Neovim `start/` packages.
    pub fn from_plugins_and_packages(
        plugins: HashMap<String, PluginFileConfig>,
        packages: &[String],
    ) -> Self {
        let enabled = |name: &String| plugins.get(name).and_then(|t| t.enabled).unwrap_or(true);

        let mut all: Vec<String> = DEFAULT_BUILTINS
            .iter()
            .map(|s| (*s).to_owned())
            .filter(|name| enabled(name))
            .collect();

        let mut enabled_packages: Vec<String> = packages
            .iter()
            .filter(|name| !DEFAULT_BUILTINS.contains(&name.as_str()))
            .filter(|name| enabled(name))
            .cloned()
            .collect();
        enabled_packages.sort();
        enabled_packages.dedup();

        let mut extra: Vec<&String> = plugins
            .iter()
            .filter(|(name, cfg)| {
                !DEFAULT_BUILTINS.contains(&name.as_str())
                    && !packages.contains(name)
                    && cfg.enabled.unwrap_or(false)
            })
            .map(|(name, _)| name)
            .collect();
        extra.sort();
        all.extend(extra.into_iter().cloned());

        let opts = plugins
            .iter()
            .filter(|(_, cfg)| !cfg.opts.is_empty())
            .map(|(name, cfg)| (name.clone(), cfg.opts.clone()))
            .collect();

        Self {
            enabled: true,
            names: all,
            packages: enabled_packages,
            opts,
        }
    }
}

impl Config {
    pub fn validate(&self) -> Result<(), ConfigError> {
        self.ui.validate()?;
        self.agent.validate()?;
        self.provider.validate()?;
        self.storage.validate()?;
        Ok(())
    }
}

fn push_rules(
    rules: &mut Vec<PermissionRule>,
    tools: &HashMap<String, ToolPermissions>,
    effect: Effect,
) {
    for (tool, perms) in tools {
        let scope_set = match effect {
            Effect::Deny => &perms.deny,
            Effect::Allow => &perms.allow,
        };
        let Some(scope_set) = scope_set else {
            continue;
        };
        match scope_set {
            ScopeSet::All(true) => rules.push(PermissionRule {
                tool: ToolKey::native(tool),
                scope: None,
                effect,
            }),
            ScopeSet::Scopes(scopes) => {
                for s in scopes {
                    rules.push(PermissionRule {
                        tool: ToolKey::native(tool),
                        scope: Some(s.clone()),
                        effect,
                    });
                }
            }
            ScopeSet::All(false) => {}
        }
    }
}

fn child_table<'a>(
    table: &'a mut toml_edit::Table,
    key: &str,
) -> Result<&'a mut toml_edit::Table, String> {
    table
        .entry(key)
        .or_insert_with(|| toml_edit::Item::Table(toml_edit::Table::new()))
        .as_table_mut()
        .ok_or_else(|| format!("[{key}] is not a table"))
}

fn push_unique(table: &mut toml_edit::Table, key: &str, value: &str) -> Result<(), String> {
    let arr = table
        .entry(key)
        .or_insert_with(|| toml_edit::Item::Value(toml_edit::Value::Array(toml_edit::Array::new())))
        .as_array_mut()
        .ok_or_else(|| format!("{key} is not an array"))?;
    if !arr.iter().any(|v| v.as_str() == Some(value)) {
        arr.push(value);
        arr.set_trailing("\n");
        arr.set_trailing_comma(true);
        for item in arr.iter_mut() {
            item.decor_mut().set_prefix("\n    ");
        }
    }
    Ok(())
}

fn build_permissions(
    global: PermissionsFileConfig,
    project: PermissionsFileConfig,
) -> PermissionsConfig {
    let global_default = global.default.unwrap_or(DefaultEffect::Prompt);
    let default = match project.default {
        Some(DefaultEffect::Allow) => global_default,
        Some(d) => d,
        None => global_default,
    };

    let mut tool_defaults = HashMap::new();
    for (tool, perms) in &global.tools {
        if let Some(d) = perms.default {
            let key = ToolKey::native(tool);
            if matches!(key, ToolKey::Wildcard) {
                tracing::warn!(
                    tool = tool,
                    "ignoring [\"*\"].default: use the top-level `default` field instead \
                     for global fallback behavior"
                );
            } else {
                tool_defaults.insert(key, d);
            }
        }
    }
    for (tool, perms) in &project.tools {
        if let Some(d) = perms.default
            && d != DefaultEffect::Allow
        {
            let key = ToolKey::native(tool);
            if matches!(key, ToolKey::Wildcard) {
                tracing::warn!(
                    tool = tool,
                    "ignoring project [\"*\"].default: use the top-level `default` field instead"
                );
            } else {
                tool_defaults.insert(key, d);
            }
        }
    }

    let mut rules = Vec::new();
    for tools in [&global.tools, &project.tools] {
        push_rules(&mut rules, tools, Effect::Deny);
        push_rules(&mut rules, tools, Effect::Allow);
    }
    PermissionsConfig {
        default,
        tool_defaults,
        rules,
        yolo: false,
    }
}

pub fn load_env_files(config: &TheodoreConfig) {
    load_env_files_with_global(paths::find_config_path(ENV_FILE).as_deref(), config);
}

fn load_env_files_with_global(global_env: Option<&Path>, config: &TheodoreConfig) {
    let mut vars = HashMap::new();
    if let Some(path) = global_env {
        collect_env_vars(path, &mut vars);
    }
    if let Some(path) = config.gated_path(GatedFile::Env) {
        collect_env_vars(&path, &mut vars);
    }

    for (key, value) in vars {
        if std::env::var_os(&key).is_none() {
            // SAFETY: single-threaded at startup, before any async runtime
            unsafe { std::env::set_var(&key, &value) };
        }
    }
}

fn collect_env_vars(path: &Path, vars: &mut HashMap<String, String>) {
    let Ok(iter) = dotenvy::from_path_iter(path) else {
        return;
    };
    for item in iter.flatten() {
        vars.insert(item.0, item.1);
    }
}

pub fn load_permissions(config: &TheodoreConfig) -> PermissionsConfig {
    load_permissions_inner(paths::config_dir().ok().as_deref(), config)
}

fn load_permissions_inner(
    global_dir: Option<&Path>,
    config: &TheodoreConfig,
) -> PermissionsConfig {
    let global_perms = global_dir
        .and_then(|dir| read_permissions_file(&dir.join(PERMISSIONS_FILE)))
        .unwrap_or_default();

    // The one deliberate exception to the gate: read at any trust level so a
    // repository can narrow the agent inside it, then stripped down to its deny
    // scopes when nobody vouched for the folder.
    let mut project_perms =
        read_permissions_file(&config.project_file(GatedFile::Permissions))
            .unwrap_or_default();
    if !config.is_trusted() {
        project_perms.restrict_to_deny_scopes();
    }

    build_permissions(global_perms, project_perms)
}

fn read_permissions_file(path: &Path) -> Option<PermissionsFileConfig> {
    let content = fs::read_to_string(path).ok()?;
    match toml::from_str(&content) {
        Ok(p) => Some(p),
        Err(e) => {
            warn!(path = %path.display(), error = %e, "failed to parse permissions");
            None
        }
    }
}

pub fn global_config_dir() -> Option<PathBuf> {
    paths::config_dir().ok()
}

pub fn append_permission_rule(
    tool: &ToolKey,
    scope: Option<&str>,
    effect: Effect,
    target: &PermissionTarget,
) -> Result<(), String> {
    let dir = paths::config_dir().ok();
    append_permission_rule_with_global(tool, scope, effect, target, dir)
}

pub fn remove_permission_rule(
    tool: &ToolKey,
    scope: Option<&str>,
    effect: Effect,
    target: &PermissionTarget,
) -> Result<bool, String> {
    let _write = PERMISSION_WRITE
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    match target {
        PermissionTarget::Global => {
            let global = paths::config_dir().ok();
            remove_global_permission(tool, scope, effect, global)
        }
        PermissionTarget::Project(config) => remove_project_permission(tool, scope, effect, config),
    }
}

fn remove_global_permission(
    tool: &ToolKey,
    scope: Option<&str>,
    effect: Effect,
    global: Option<PathBuf>,
) -> Result<bool, String> {
    let path = global
        .ok_or_else(|| "cannot determine config directory".to_string())?
        .join(PERMISSIONS_FILE);
    let Ok(content) = std::fs::read_to_string(&path) else {
        return Ok(false);
    };
    let mut doc: toml_edit::DocumentMut = content
        .parse()
        .map_err(|e| format!("failed to parse permissions: {e}"))?;
    if !remove_permission_entry(&mut doc, tool, scope, effect)? {
        return Ok(false);
    }
    storage::atomic_write(&path, doc.to_string().as_bytes())
        .map_err(|e| format!("cannot write permissions: {e}"))?;
    Ok(true)
}

fn remove_project_permission(
    tool: &ToolKey,
    scope: Option<&str>,
    effect: Effect,
    config: &TheodoreConfig,
) -> Result<bool, String> {
    let Some(path) = config.gated_path(GatedFile::Permissions) else {
        return Err(UNTRUSTED_PROJECT_WRITE.to_string());
    };
    let Ok(content) = fs::read_to_string(&path) else {
        return Ok(false);
    };
    let mut doc: toml_edit::DocumentMut = content
        .parse()
        .map_err(|e| format!("failed to parse .project/{PERMISSIONS_FILE}: {e}"))?;
    if !remove_permission_entry(&mut doc, tool, scope, effect)? {
        return Ok(false);
    }
    storage::atomic_write(&path, doc.to_string().as_bytes())
        .map_err(|e| format!("cannot write .project/{PERMISSIONS_FILE}: {e}"))?;
    Ok(true)
}

fn remove_permission_entry(
    doc: &mut toml_edit::DocumentMut,
    tool: &ToolKey,
    scope: Option<&str>,
    effect: Effect,
) -> Result<bool, String> {
    let name = match tool {
        ToolKey::Wildcard => "*".to_string(),
        ToolKey::Native(name) => name.to_string(),
    };
    let Some(tool_table) = doc.get_mut(&name).and_then(|item| item.as_table_mut()) else {
        return Ok(false);
    };
    let key = match effect {
        Effect::Allow => "allow",
        Effect::Deny => "deny",
    };
    match scope {
        Some(scope) => {
            let Some(arr) = tool_table.get_mut(key).and_then(|item| item.as_array_mut()) else {
                return Ok(false);
            };
            let Some(idx) = arr.iter().position(|v| v.as_str() == Some(scope)) else {
                return Ok(false);
            };
            arr.remove(idx);
            Ok(true)
        }
        None => {
            let is_bool = tool_table
                .get(key)
                .is_some_and(|item| item.as_bool() == Some(true));
            if is_bool {
                tool_table.remove(key);
                Ok(true)
            } else {
                Ok(false)
            }
        }
    }
}

fn append_permission_rule_with_global(
    tool: &ToolKey,
    scope: Option<&str>,
    effect: Effect,
    target: &PermissionTarget,
    global: Option<PathBuf>,
) -> Result<(), String> {
    let _write = PERMISSION_WRITE
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    match target {
        PermissionTarget::Global => append_global_permission(tool, scope, effect, global),
        PermissionTarget::Project(config) => {
            append_project_permission(tool, scope, effect, config)
        }
    }
}

fn append_global_permission(
    tool: &ToolKey,
    scope: Option<&str>,
    effect: Effect,
    global: Option<PathBuf>,
) -> Result<(), String> {
    let path = global
        .ok_or_else(|| "cannot determine config directory".to_string())?
        .join(PERMISSIONS_FILE);
    let content = std::fs::read_to_string(&path).unwrap_or_default();
    let mut doc: toml_edit::DocumentMut = content
        .parse()
        .map_err(|e| format!("failed to parse permissions: {e}"))?;

    insert_permission_entry(&mut doc, tool, scope, effect)?;

    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("cannot create config dir: {e}"))?;
    }
    storage::atomic_write(&path, doc.to_string().as_bytes())
        .map_err(|e| format!("cannot write permissions: {e}"))?;
    Ok(())
}

fn append_project_permission(
    tool: &ToolKey,
    scope: Option<&str>,
    effect: Effect,
    config: &TheodoreConfig,
) -> Result<(), String> {
    // Declining to trust a repository must not leave Project editing files in it,
    // and an allow rule saved here would be stripped again on the next start.
    let Some(path) = config.gated_path(GatedFile::Permissions) else {
        return Err(UNTRUSTED_PROJECT_WRITE.to_string());
    };
    let existing = fs::read_to_string(&path).ok();
    let mut doc: toml_edit::DocumentMut = existing
        .as_deref()
        .unwrap_or_default()
        .parse()
        .map_err(|e| format!("failed to parse .project/{PERMISSIONS_FILE}: {e}"))?;

    insert_permission_entry(&mut doc, tool, scope, effect)?;

    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("cannot create .project dir: {e}"))?;
    }
    storage::atomic_write(&path, doc.to_string().as_bytes())
        .map_err(|e| format!("cannot write .project/{PERMISSIONS_FILE}: {e}"))?;
    if existing.is_none() {
        project::record_written_file(config, PERMISSIONS_FILE);
    }
    Ok(())
}

fn insert_permission_entry(
    doc: &mut toml_edit::DocumentMut,
    tool_key: &ToolKey,
    scope: Option<&str>,
    effect: Effect,
) -> Result<(), String> {
    let key = match effect {
        Effect::Allow => "allow",
        Effect::Deny => "deny",
    };

    match tool_key {
        ToolKey::Wildcard => {
            // Wildcard rules are config-only; runtime never writes them.
            return Err("cannot write wildcard permission rule to config".to_string());
        }
        ToolKey::Native(name) => {
            let tool_table = child_table(doc.as_table_mut(), name)?;
            match scope {
                Some(s) => push_unique(tool_table, key, s)?,
                None => {
                    tool_table.insert(key, toml_edit::value(true));
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_doc(text: &str) -> toml_edit::DocumentMut {
        text.parse().expect("fixture parses")
    }

    #[test]
    fn remove_scoped_entry_leaves_siblings() {
        let mut doc = parse_doc(
            "[bash]\nallow = [\"/tmp/**\"]\ndeny = [\"/etc/**\", \"/home/**\"]\n",
        );
        let tool = ToolKey::native("bash");
        assert!(remove_permission_entry(&mut doc, &tool, Some("/etc/**"), Effect::Deny).unwrap());
        let out = doc.to_string();
        assert!(out.contains("/home/**"), "sibling kept: {out}");
        assert!(!out.contains("/etc/**"), "entry removed: {out}");
        // Second removal finds nothing.
        assert!(!remove_permission_entry(&mut doc, &tool, Some("/etc/**"), Effect::Deny).unwrap());
    }

    #[test]
    fn remove_whole_tool_bool_entry() {
        let mut doc = parse_doc("[write]\nallow = true\ndeny = false\n");
        let tool = ToolKey::native("write");
        assert!(remove_permission_entry(&mut doc, &tool, None, Effect::Allow).unwrap());
        assert!(!doc.to_string().contains("allow"), "{}", doc.to_string());
        // A false bool is not a rule, so there is nothing to remove.
        assert!(!remove_permission_entry(&mut doc, &tool, None, Effect::Deny).unwrap());
    }

    #[test]
    fn remove_missing_tool_is_false() {
        let mut doc = parse_doc("[bash]\nallow = true\n");
        assert!(!remove_permission_entry(&mut doc, &ToolKey::native("read"), None, Effect::Allow).unwrap());
    }

    #[test]
    fn searxng_host_port_pins_explicit_and_default_ports() {
        assert_eq!(
            host_port_from_base_url("https://search.example.org:10015").as_deref(),
            Some("search.example.org:10015")
        );
        assert_eq!(
            host_port_from_base_url("http://192.168.1.10:1025").as_deref(),
            Some("192.168.1.10:1025")
        );
        assert_eq!(
            host_port_from_base_url("https://search.example.org").as_deref(),
            Some("search.example.org:443")
        );
        assert_eq!(
            host_port_from_base_url("http://192.168.1.10/").as_deref(),
            Some("192.168.1.10:80")
        );
        assert_eq!(
            host_port_from_base_url("http://[fd00::1]:8080").as_deref(),
            Some("[fd00::1]:8080")
        );
    }

    #[test]
    fn searxng_host_port_refuses_unparseable_origins() {
        assert_eq!(host_port_from_base_url("ftp://example.org"), None);
        assert_eq!(host_port_from_base_url("https://user:pass@example.org"), None);
        assert_eq!(host_port_from_base_url("https://example.org:0"), None);
        assert_eq!(host_port_from_base_url("example.org:8080"), None);
        assert_eq!(host_port_from_base_url(""), None);
    }

    #[test]
    fn searxng_allowlist_only_for_searxng_provider() {
        let mut plugins = PluginsConfig::default();
        plugins.names = vec!["websearch".to_owned()];
        let mut opts = JsonMap::new();
        opts.insert("provider".to_owned(), JsonValue::String("exa".to_owned()));
        opts.insert(
            "searxng_base_url".to_owned(),
            JsonValue::String("http://192.168.1.10:1025".to_owned()),
        );
        plugins.opts.insert("websearch".to_owned(), opts);
        assert_eq!(searxng_allowed_private_host(&plugins), None);

        plugins
            .opts
            .get_mut("websearch")
            .unwrap()
            .insert("provider".to_owned(), JsonValue::String("searxng".to_owned()));
        assert_eq!(
            searxng_allowed_private_host(&plugins).as_deref(),
            Some("192.168.1.10:1025")
        );
    }
}
