use std::collections::{HashMap, HashSet};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use config::{
    DefaultEffect, Effect, FILE_WRITE_TOOLS, PermissionRule, PermissionTarget, PermissionsConfig,
    TheodoreConfig, ToolKey, append_permission_rule,
};
use storage::blocking;
use storage::id::SessionRef;
use thiserror::Error;
use tokio::sync::Mutex as AsyncMutex;
use tokio::sync::mpsc::UnboundedReceiver;
use tracing::{info, warn};

use crate::tools::PermissionScopes;
use crate::tools::registry::BoxFuture;
use crate::{AgentEvent, CancelToken, EventSender};

pub const DEFAULT_DENY_GUIDANCE: &str =
    "Do not retry. Try a different approach or ask the user for guidance.";

/// Tests assert on this exact prefix; a wording tweak here updates them in one place.
pub const PERMISSION_DENIED_PREFIX: &str = "Permission denied for";

const TASK_TOOL: &str = "task";
const BASH_TOOL: &str = "bash";
/// The bash plugin's directory under a session's plugin data dir.
const BASH_PLUGIN_DIR: &str = "bash";
const WEBFETCH_PLUGIN_DIR: &str = "webfetch";
/// Plugins whose replies point the model at a file in their session data dir.
const OUTPUT_PLUGIN_DIRS: [&str; 2] = [BASH_PLUGIN_DIR, WEBFETCH_PLUGIN_DIR];
const READ_TOOL: &str = "read";

/// Splits the ask id from the encoded answer on the answer channel. A control
/// character cannot appear in a tool-use id, and the answer is the tail, so
/// deny guidance holding one still round-trips.
const ANSWER_ID_SEPARATOR: char = '\u{1f}';

/// Words that open a block the bash plugin keeps as one scope. Their first
/// token names no program, so wildcarding it would cover every command the
/// block can hold. See [`generalize_bash_segment`].
const SHELL_KEYWORDS: [&str; 15] = [
    "if", "then", "elif", "else", "fi", "for", "while", "until", "do", "done", "case", "esac",
    "select", "function", "time",
];

/// Tools that only exist to reach the network. Lockdown denies them by name,
/// whatever their reach declaration says.
const NETWORK_TOOLS: [&str; 2] = ["websearch", "webfetch"];
/// Why lockdown denied a call. Shown to the model verbatim, so it names the
/// mode and the way out instead of leaving the model to probe for one.
const LOCKDOWN_REASON: &str =
    "lockdown: network access is disabled, do not try a different tool or command to reach the network";

/// Programs whose job is to open a network connection. Any one of them in a
/// bash scope denies the call under lockdown, including against loopback: the
/// mode is harsh on purpose, and a local listener is still a network path.
const NETWORK_PROGRAMS: &[&str] = &[
    "curl", "wget", "nc", "netcat", "ncat", "socat", "ssh", "scp", "sftp", "ftp", "ftps", "telnet",
    "ping", "ping6", "dig", "nslookup", "host", "traceroute", "aria2c", "axel", "http", "https",
    "get", "post", "rclone", "aria2",
];

/// Subcommands that fetch or push over the network, keyed by program.
fn network_subcommand(program: &str, sub: &str) -> bool {
    match program {
        "git" => matches!(
            sub,
            "clone" | "fetch" | "pull" | "push" | "ls-remote" | "remote"
        ),
        "npm" | "pnpm" | "yarn" | "bun" => matches!(sub, "install" | "add" | "update" | "fetch"),
        "pip" | "pip3" => matches!(sub, "install" | "download"),
        "cargo" => matches!(sub, "fetch" | "update"),
        "go" => sub == "get",
        "docker" | "podman" => matches!(sub, "pull" | "push"),
        "apt" | "apt-get" => matches!(sub, "install" | "update" | "upgrade"),
        _ => false,
    }
}

/// Words inside an interpreter one-liner that mean it opens a connection.
const NETWORK_CODE_MARKERS: &[&str] = &[
    "socket", "urllib", "requests", "http.client", "httpx", "TcpStream", "UdpSocket", "net::",
    "fetch(", "curl", "wget",
];

/// The program name behind a path, so `/usr/bin/curl` counts as `curl`.
fn program_basename(word: &str) -> &str {
    word.rsplit('/').next().unwrap_or(word)
}

/// Whether one bash scope (a single parsed command segment) touches the
/// network. Heuristic on purpose: it reads the words the bash plugin parsed,
/// so `curl https://x` and `python3 -c 'import socket'` are caught, while an
/// encoded or dynamically built command can still slip past. Lockdown's hard
/// guarantee for shells would need OS-level isolation; this is friction plus
/// the model being told plainly, not a sandbox.
fn bash_scope_touches_network(scope: &str) -> bool {
    if scope.contains("://") || scope.contains("git@") {
        return true;
    }
    let words: Vec<&str> = scope
        .split(|c: char| c.is_whitespace() || matches!(c, '|' | '&' | ';' | '(' | ')' | '<' | '>'))
        .filter(|w| !w.is_empty())
        .collect();
    for (i, word) in words.iter().enumerate() {
        let program = program_basename(word);
        if NETWORK_PROGRAMS.contains(&program) {
            return true;
        }
        if words
            .get(i + 1)
            .is_some_and(|sub| network_subcommand(program, sub))
        {
            return true;
        }
        if matches!(program, "python" | "python3" | "ruby" | "perl" | "node" | "php" | "sh" | "bash")
            && words[i + 1..]
                .iter()
                .any(|w| matches!(*w, "-c" | "-e" | "--eval"))
            && NETWORK_CODE_MARKERS.iter().any(|m| scope.contains(m))
        {
            return true;
        }
    }
    false
}

fn builtin_rules(cwd: &Path) -> Vec<PermissionRule> {
    let cwd_glob = format!(
        "{}/**",
        storage::paths::canonicalize_clean(cwd).display()
    );
    let allow = |tool: &str, scope: &str| PermissionRule {
        tool: ToolKey::native(tool),
        scope: Some(scope.into()),
        effect: Effect::Allow,
    };
    let mut rules: Vec<PermissionRule> = FILE_WRITE_TOOLS
        .iter()
        .map(|tool| allow(tool, &cwd_glob))
        .collect();
    rules.push(allow(TASK_TOOL, "*"));
    rules
}

pub const BOUNDARY_UNVERIFIABLE_PREFIX: &str = "Cannot verify project boundary for";

/// Whether the builtin defaults treat `tool` specially. File write tools get
/// the cwd allow and the plan mode allow, `task` gets a blanket allow, and an
/// "allow always" for `bash` is stored under the first word of the command.
/// Rules are keyed by name alone, so a plugin taking one of these names
/// inherits all of it.
pub fn carries_builtin_defaults(tool: &str) -> bool {
    FILE_WRITE_TOOLS.contains(&tool) || matches!(tool, TASK_TOOL | BASH_TOOL)
}

#[derive(Debug)]
pub enum PermissionCheck {
    Allowed,
    /// Denied, with the reason shown to the model: which deny rule matched
    /// and where it came from, or which default answered.
    Denied(String),
    NeedsPrompt {
        tool: ToolKey,
        scopes: Vec<String>,
        force_prompt: bool,
    },
}

#[derive(Debug, Error)]
pub struct PermissionError {
    tool: String,
    scope: String,
    reason: String,
    guidance: Option<String>,
    /// Set when a plugin denied the call. Its guidance can echo the very input
    /// it judged, so the agent must not take it for the user's words.
    plugin: Option<Arc<str>>,
}

impl std::fmt::Display for PermissionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} `{}` ({}): {}.",
            PERMISSION_DENIED_PREFIX, self.tool, self.scope, self.reason
        )?;
        match (&self.plugin, &self.guidance) {
            (Some(p), Some(g)) => write!(f, " Plugin `{p}` denied it: {g}"),
            (Some(p), None) => write!(f, " Plugin `{p}` denied it. {DEFAULT_DENY_GUIDANCE}"),
            (None, Some(g)) => write!(f, " User guidance: {g}"),
            (None, None) => write!(f, " {DEFAULT_DENY_GUIDANCE}"),
        }
    }
}

impl PermissionError {
    fn denied(
        tool: &str,
        scope: &str,
        reason: String,
        guidance: Option<String>,
        plugin: Option<Arc<str>>,
    ) -> Self {
        Self {
            tool: tool.to_string(),
            scope: scope.to_string(),
            reason,
            guidance,
            plugin,
        }
    }
}

/// Where a matched rule came from, named in the denial reason so the model
/// can tell a session grant's counterpart from a persisted config rule.
const ORIGIN_SESSION: &str = "session rules";
const ORIGIN_CONFIG: &str = "the permissions config";
const ORIGIN_BUILTIN: &str = "the built-in defaults";
const ORIGIN_PLUGIN: &str = "a Lua plugin";

const USER_REJECTED_REASON: &str = "rejected by the user";
const PROMPT_UNANSWERED_REASON: &str = "permission prompt cancelled, unanswered";
const UNATTENDED_REASON: &str =
    "no one can answer a permission prompt in this session, so this call needs an allow rule";
const PLUGIN_DENIED_REASON: &str = "denied by a plugin answering the prompt";

fn deny_rule_reason(origin: &str, rule: &PermissionRule) -> String {
    match &rule.scope {
        Some(scope) => format!("deny rule `{scope}` for `{}` in {origin}", rule.tool),
        None => format!("blanket deny rule for `{}` in {origin}", rule.tool),
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PermissionAnswer {
    AllowOnce,
    AllowSession,
    AllowAlwaysProject,
    AllowAlwaysGlobal,
    Deny,
    DenyWithGuidance(String),
    DenyAlwaysProject,
    DenyAlwaysGlobal,
    /// Nobody can see the prompt, so nobody will ever answer it: the asker
    /// moved off its turn where no one watches.
    Unattended,
}

impl PermissionAnswer {
    pub fn is_allow(&self) -> bool {
        matches!(
            self,
            Self::AllowOnce
                | Self::AllowSession
                | Self::AllowAlwaysProject
                | Self::AllowAlwaysGlobal
        )
    }

    pub fn encode(&self) -> String {
        match self {
            Self::AllowOnce => "allow".to_string(),
            Self::AllowSession => "allow_session".to_string(),
            Self::AllowAlwaysProject => "allow_always_project".to_string(),
            Self::AllowAlwaysGlobal => "allow_always_global".to_string(),
            Self::Deny => "deny".to_string(),
            Self::DenyWithGuidance(g) => format!("deny:{g}"),
            Self::DenyAlwaysProject => "deny_always_project".to_string(),
            Self::DenyAlwaysGlobal => "deny_always_global".to_string(),
            Self::Unattended => "unattended".to_string(),
        }
    }

    pub fn decode(s: &str) -> Option<Self> {
        match s {
            "allow" => Some(Self::AllowOnce),
            "allow_session" => Some(Self::AllowSession),
            "allow_always_project" => Some(Self::AllowAlwaysProject),
            "allow_always_global" => Some(Self::AllowAlwaysGlobal),
            "deny" => Some(Self::Deny),
            "deny_always_project" => Some(Self::DenyAlwaysProject),
            "deny_always_global" => Some(Self::DenyAlwaysGlobal),
            "unattended" => Some(Self::Unattended),
            _ if s.starts_with("deny:") => {
                let guidance = s.strip_prefix("deny:").unwrap();
                if guidance.is_empty() {
                    Some(Self::Deny)
                } else {
                    Some(Self::DenyWithGuidance(guidance.to_string()))
                }
            }
            _ => None,
        }
    }

    pub fn guidance(&self) -> Option<&str> {
        match self {
            Self::DenyWithGuidance(g) => Some(g),
            _ => None,
        }
    }
}

/// An answer together with the id of the ask it answers.
///
/// The name is what makes a late answer harmless. The answer channel is a
/// queue with no receiver parked between turns, so an answer to a cancelled
/// turn's ask can sit there until the next turn's first permission wait pops
/// it. Untagged, that stale answer is applied to a different tool and scope,
/// and an `allow_always_*` then installs a rule for something the user never
/// saw. Tagged, the waiter can tell it apart and drop it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TaggedAnswer {
    pub request_id: String,
    pub answer: PermissionAnswer,
}

impl TaggedAnswer {
    pub fn new(request_id: impl Into<String>, answer: PermissionAnswer) -> Self {
        Self {
            request_id: request_id.into(),
            answer,
        }
    }

    pub fn encode(&self) -> String {
        format!(
            "{}{ANSWER_ID_SEPARATOR}{}",
            self.request_id,
            self.answer.encode()
        )
    }

    pub fn decode(raw: &str) -> Option<Self> {
        let (request_id, answer) = raw.split_once(ANSWER_ID_SEPARATOR)?;
        Some(Self::new(request_id, PermissionAnswer::decode(answer)?))
    }
}

/// A plugin answering the prompt can only allow or deny this one call. The
/// prompt's own answers save rules, and allowing `git status` for the session
/// leaves a `git *` rule behind. A plugin giving that answer would let through
/// a later `git push --force` it never got to see.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LayerVerdict {
    Allow,
    Deny { guidance: Option<String> },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerAnswer {
    pub plugin: Arc<str>,
    pub verdict: LayerVerdict,
}

/// The plugins sitting in front of the permission prompt. `None` leaves the
/// call to the prompt.
pub trait PromptLayers: Sync {
    fn answer<'a>(&'a self, scopes: &'a [String]) -> BoxFuture<'a, Option<LayerAnswer>>;
}

/// Permission rules declared by Lua plugins via
/// `project.api.register_permission_rule`, keyed by plugin name. Shared between
/// the Lua runtime (writer, on plugin load/unload) and every
/// [`PermissionManager`] (reader).
#[derive(Default)]
pub struct PluginRuleStore(Mutex<HashMap<Arc<str>, Vec<PermissionRule>>>);

impl PluginRuleStore {
    fn lock(&self) -> std::sync::MutexGuard<'_, HashMap<Arc<str>, Vec<PermissionRule>>> {
        self.0.lock().unwrap_or_else(|e| {
            warn!("plugin rule mutex was poisoned, recovering");
            e.into_inner()
        })
    }

    /// An empty `rules` removes the entry, so a reload that registers
    /// nothing clears the stale rules.
    pub fn replace(&self, plugin: &str, rules: Vec<PermissionRule>) {
        let mut map = self.lock();
        if rules.is_empty() {
            map.remove(plugin);
        } else {
            map.insert(Arc::from(plugin), rules);
        }
    }

    pub fn remove(&self, plugin: &str) {
        self.lock().remove(plugin);
    }

    pub fn snapshot(&self) -> Vec<PermissionRule> {
        self.lock().values().flatten().cloned().collect()
    }
}

pub struct PermissionManager {
    session_rules: Mutex<Vec<PermissionRule>>,
    config_rules: Mutex<Vec<PermissionRule>>,
    builtin_rules: Vec<PermissionRule>,
    /// Config roots whose edits always prompt: the project's own `.theodore`,
    /// the global config dir, and the pack site. The builtin cwd allow would
    /// otherwise cover `.theodore` silently, and a repo could ship code that
    /// rewrites its own startup config without ever asking.
    guarded_roots: Vec<PathBuf>,
    yolo: AtomicBool,
    /// Whether the user set yolo for this session themselves, which is what
    /// makes it worth persisting.
    yolo_explicit: AtomicBool,
    /// What `--yolo` / `always_yolo` seeded `yolo` with, so a session with no
    /// stored intent falls back to the flag instead of to off.
    seed_yolo: bool,
    /// Lockdown: the user asked for no network access at all. Unlike yolo it
    /// only ever denies, and it denies before yolo can allow.
    lockdown: AtomicBool,
    /// Whether the user set lockdown for this session themselves, which is
    /// what makes it worth persisting.
    lockdown_explicit: AtomicBool,
    default: DefaultEffect,
    tool_defaults: HashMap<ToolKey, DefaultEffect>,
    cwd: PathBuf,
    theodore_config: TheodoreConfig,
    plugin_rules: Arc<PluginRuleStore>,
    /// Canonical root of the per-session plugin data dirs. It usually does
    /// not exist yet, so a plain canonicalize would keep a symlinked state
    /// dir as spelled. See [`Self::plugin_output_rules`].
    plugin_data: Option<PathBuf>,
}

fn guarded_roots(cwd: &Path) -> Vec<PathBuf> {
    let mut roots = vec![storage::paths::canonical_key(&cwd.join(".theodore"))];
    if let Ok(dir) = storage::paths::config_dir() {
        roots.push(storage::paths::canonical_key(&dir));
    }
    if let Ok(dir) = storage::paths::data_dir() {
        roots.push(storage::paths::canonical_key(&dir.join("site")));
    }
    roots
}

impl PermissionManager {
    pub fn new(
        config: PermissionsConfig,
        cwd: PathBuf,
        theodore_config: TheodoreConfig,
        plugin_rules: Arc<PluginRuleStore>,
    ) -> Self {
        let config_rules = config.rules;
        let builtin_rules = builtin_rules(&cwd);

        // Warn if wildcard deny is present — it blocks ALL tools including builtins.
        let has_wildcard_deny = config_rules
            .iter()
            .any(|r| matches!(r.tool, ToolKey::Wildcard) && r.effect == Effect::Deny);
        if has_wildcard_deny {
            warn!(
                "wildcard deny detected: this blocks ALL tools including \
                 builtins (write/edit/multiedit/task). Use per-tool rules \
                 instead if you want selective access."
            );
        }
        // Warn if wildcard allow is present — it permits ALL tools including write/edit/task.
        let has_wildcard_allow = config_rules
            .iter()
            .any(|r| matches!(r.tool, ToolKey::Wildcard) && r.effect == Effect::Allow);
        if has_wildcard_allow {
            warn!(
                "wildcard allow detected: this permits ALL tools including \
                 write/edit/multiedit/task. Use per-tool rules \
                 instead if you want selective access."
            );
        }

        Self {
            builtin_rules,
            guarded_roots: guarded_roots(&cwd),
            session_rules: Mutex::new(Vec::new()),
            config_rules: Mutex::new(config_rules),
            yolo: AtomicBool::new(config.yolo),
            yolo_explicit: AtomicBool::new(false),
            seed_yolo: config.yolo,
            lockdown: AtomicBool::new(false),
            lockdown_explicit: AtomicBool::new(false),
            default: config.default,
            tool_defaults: config.tool_defaults,
            cwd,
            theodore_config,
            plugin_rules,
            plugin_data: storage::paths::sessions_data_dir()
                .ok()
                .map(|dir| storage::paths::canonical_key(&dir)),
        }
    }

    /// Fresh manager for a new session runtime: shares config and builtin
    /// rules plus the current yolo state, but owns empty session rules so
    /// restoring one session never clobbers another's grants.
    pub fn fork(&self) -> Self {
        Self {
            session_rules: Mutex::new(Vec::new()),
            config_rules: Mutex::new(self.config_rules().clone()),
            builtin_rules: self.builtin_rules.clone(),
            guarded_roots: self.guarded_roots.clone(),
            yolo: AtomicBool::new(self.is_yolo()),
            yolo_explicit: AtomicBool::new(self.yolo_explicit.load(Ordering::Relaxed)),
            seed_yolo: self.seed_yolo,
            lockdown: AtomicBool::new(self.is_lockdown()),
            lockdown_explicit: AtomicBool::new(self.lockdown_explicit.load(Ordering::Relaxed)),
            default: self.default,
            tool_defaults: self.tool_defaults.clone(),
            cwd: self.cwd.clone(),
            theodore_config: self.theodore_config.clone(),
            plugin_rules: Arc::clone(&self.plugin_rules),
            plugin_data: self.plugin_data.clone(),
        }
    }

    /// Lets `read` into the calling session's own bash logs and fetched
    /// pages, which those tools' replies point the model at. A subagent
    /// shares its parent's session, so either side reads what the other
    /// started. Other sessions' files, from this project or any other, get
    /// the usual outside-project handling.
    fn plugin_output_rules(
        &self,
        tool: &ToolKey,
        session: Option<&SessionRef>,
    ) -> Vec<PermissionRule> {
        let (ToolKey::Native(name), Some(data), Some(session)) = (tool, &self.plugin_data, session)
        else {
            return Vec::new();
        };
        if name.as_ref() != READ_TOOL {
            return Vec::new();
        }
        let session_dir = data.join(session.id().to_string());
        OUTPUT_PLUGIN_DIRS
            .iter()
            .map(|plugin| PermissionRule {
                tool: tool.clone(),
                scope: Some(format!("{}/**", session_dir.join(plugin).display())),
                effect: Effect::Allow,
            })
            .collect()
    }

    /// Whether a write scope lands in a config root. Such writes prompt
    /// unless an explicit session, config, or plugin allow covers them;
    /// the builtin cwd allow never does.
    fn is_guarded_scope(&self, scope: &str) -> bool {
        let landing = normalize_scope_prefix(scope);
        self.guarded_roots.iter().any(|root| landing.starts_with(root))
    }

    fn session_rules(&self) -> std::sync::MutexGuard<'_, Vec<PermissionRule>> {
        self.session_rules.lock().unwrap_or_else(|e| {
            warn!("permission mutex was poisoned, recovering");
            e.into_inner()
        })
    }

    fn config_rules(&self) -> std::sync::MutexGuard<'_, Vec<PermissionRule>> {
        self.config_rules.lock().unwrap_or_else(|e| {
            warn!("permission mutex was poisoned, recovering");
            e.into_inner()
        })
    }

    /// The order of the checks below is the policy itself, not an accident of
    /// how it was written: denies first, then yolo, then explicit allows, the
    /// plan file write, and last the defaults. Moving one moves the rules.
    fn check_inner(
        &self,
        tool: &ToolKey,
        scopes: &[&str],
        force_prompt: bool,
        plan_path: Option<&Path>,
        session_id: Option<&SessionRef>,
    ) -> PermissionCheck {
        // Lockdown first, ahead of deny rules, yolo and every allow: it is a
        // mode the user switched on to be kept off the network, so nothing a
        // rule or a prompt could say reopens it.
        if self.lockdown.load(Ordering::Relaxed) && let ToolKey::Native(name) = tool {
            let denied = NETWORK_TOOLS.contains(&name.as_ref())
                || (name.as_ref() == BASH_TOOL
                    && scopes.iter().any(|scope| bash_scope_touches_network(scope)));
            if denied {
                info!(tool = %tool, "denied by lockdown");
                return PermissionCheck::Denied(LOCKDOWN_REASON.to_string());
            }
        }
        let session = self.session_rules();
        let config = self.config_rules();
        let plugin = self.plugin_rules.snapshot();
        let plugin_outputs = self.plugin_output_rules(tool, session_id);

        // Any matching deny wins, however broadly it was aimed. Only approvals
        // are ranked by how squarely they name the tool, and only plan mode
        // reads that rank.
        let mut unclaimed_scopes: Vec<&str> = if force_prompt {
            Vec::new()
        } else {
            Vec::with_capacity(scopes.len())
        };

        for scope in scopes {
            let mut has_allow = false;
            for (origin, r) in session
                .iter()
                .map(|r| (ORIGIN_SESSION, r))
                .chain(config.iter().map(|r| (ORIGIN_CONFIG, r)))
                .chain(
                    self.builtin_rules
                        .iter()
                        .chain(&plugin_outputs)
                        .map(|r| (ORIGIN_BUILTIN, r)),
                )
                .chain(plugin.iter().map(|r| (ORIGIN_PLUGIN, r)))
            {
                if !rule_reach(&r.tool, tool) {
                    continue;
                }
                // Config roots prompt even inside cwd: only an explicit
                // session, config, or plugin allow covers them.
                if origin == ORIGIN_BUILTIN
                    && r.effect == Effect::Allow
                    && matches!(tool, ToolKey::Native(name) if FILE_WRITE_TOOLS.contains(&name.as_ref()))
                    && self.is_guarded_scope(scope)
                {
                    continue;
                }
                if !rule_matches_scope(r, scope) {
                    continue;
                }
                match r.effect {
                    Effect::Deny => {
                        info!(tool = %tool, scope = %scope, rule = ?r, "permission denied");
                        return PermissionCheck::Denied(deny_rule_reason(origin, r));
                    }
                    Effect::Allow => has_allow = true,
                }
            }

            // force_prompt: all scopes will be prompted anyway
            if !has_allow && !force_prompt {
                unclaimed_scopes.push(scope);
            }
        }

        if self.yolo.load(Ordering::Relaxed) {
            return PermissionCheck::Allowed;
        }

        let pending: Vec<&str> = if force_prompt {
            scopes.to_vec()
        } else {
            unclaimed_scopes
        };

        if pending.is_empty() {
            return PermissionCheck::Allowed;
        }

        // Plan file auto-allow: fires AFTER deny rules have been evaluated.
        // Only triggers if ALL pending scopes match the plan file path.
        // A single non-plan scope means we must prompt for the rest.
        // Compared the way the write lands: `link/../plan.md` is the plan
        // file lexically but somewhere else once `link` is followed.
        if !force_prompt {
            let is_plan_write = plan_path.is_some_and(|pp| {
                matches!(tool, ToolKey::Native(name) if FILE_WRITE_TOOLS.contains(&name.as_ref()))
                    && {
                        let plan = normalize_scope_prefix(pp);
                        pending.iter().all(|s| normalize_scope_prefix(s) == plan)
                    }
            });
            if is_plan_write {
                return PermissionCheck::Allowed;
            }
        }

        let tool_default = self.tool_defaults.get(tool).copied();
        let eff = tool_default.unwrap_or(self.default);
        match eff {
            DefaultEffect::Deny => {
                info!(tool = %tool, "denied by default");
                PermissionCheck::Denied(match tool_default {
                    Some(_) => format!("deny default for `{tool}`"),
                    None => "deny default from permissions config".to_string(),
                })
            }
            DefaultEffect::Allow => PermissionCheck::Allowed,
            DefaultEffect::Prompt => PermissionCheck::NeedsPrompt {
                tool: tool.clone(),
                scopes: pending.into_iter().map(|s| s.to_string()).collect(),
                force_prompt,
            },
        }
    }

    pub fn check(&self, tool: &ToolKey, scope: &str, plan_path: Option<&Path>) -> PermissionCheck {
        self.check_inner(tool, &[scope], false, plan_path, None)
    }

    pub fn check_multi(
        &self,
        tool: &ToolKey,
        scopes: &[&str],
        force_prompt: bool,
        plan_path: Option<&Path>,
    ) -> PermissionCheck {
        self.check_inner(tool, scopes, force_prompt, plan_path, None)
    }

    pub fn add_session_rule(&self, rule: PermissionRule) {
        let mut rules = self.session_rules();
        let exists = rules
            .iter()
            .any(|r| r.tool == rule.tool && r.scope == rule.scope && r.effect == rule.effect);
        if !exists {
            rules.push(rule);
        }
    }

    /// The explicit toggle, so it also claims the session's intent: `/yolo` off
    /// under `--yolo` genuinely turns the session off and is remembered.
    pub fn toggle_yolo(&self) -> bool {
        let enabled = !self.yolo.fetch_xor(true, Ordering::Relaxed);
        self.yolo_explicit.store(true, Ordering::Relaxed);
        enabled
    }

    /// Replaces whatever this session was running with: `Some` is the user's
    /// stored intent, `None` means they never expressed one and the seed
    /// applies again.
    pub fn set_session_yolo(&self, stored: Option<bool>) {
        self.yolo
            .store(stored.unwrap_or(self.seed_yolo), Ordering::Relaxed);
        self.yolo_explicit
            .store(stored.is_some(), Ordering::Relaxed);
    }

    pub fn is_yolo(&self) -> bool {
        self.yolo.load(Ordering::Relaxed)
    }

    /// What the session may persist. A one-shot `--yolo` is a property of the
    /// invocation, so on its own it stores nothing.
    pub fn persisted_yolo(&self) -> Option<bool> {
        self.yolo_explicit
            .load(Ordering::Relaxed)
            .then(|| self.is_yolo())
    }

    /// The explicit toggle, like yolo: it claims the session's intent, so a
    /// lockdown set once is remembered on resume.
    pub fn toggle_lockdown(&self) -> bool {
        let enabled = !self.lockdown.fetch_xor(true, Ordering::Relaxed);
        self.lockdown_explicit.store(true, Ordering::Relaxed);
        enabled
    }

    /// Restores whatever a session stored. `None` means the user never set
    /// lockdown for it, which is off: there is no flag or config that seeds
    /// lockdown, it only ever comes from `:lockdown`.
    pub fn set_session_lockdown(&self, stored: Option<bool>) {
        self.lockdown.store(stored.unwrap_or(false), Ordering::Relaxed);
        self.lockdown_explicit.store(stored.is_some(), Ordering::Relaxed);
    }

    pub fn is_lockdown(&self) -> bool {
        self.lockdown.load(Ordering::Relaxed)
    }

    /// What the session may persist, like [`Self::persisted_yolo`].
    pub fn persisted_lockdown(&self) -> Option<bool> {
        self.lockdown_explicit
            .load(Ordering::Relaxed)
            .then(|| self.is_lockdown())
    }

    /// Outside-cwd paths are not blocked here. They flow through the normal
    /// permission prompt (which uses the same canonicalization via
    /// [`scope_matches`]). Only unresolvable boundaries are hard-blocked.
    pub fn boundary_block_reason(&self, path: &Path) -> Option<String> {
        match physical_boundary_check(&self.cwd, path) {
            Some(_) => None,
            None => Some(format!(
                "{BOUNDARY_UNVERIFIABLE_PREFIX} {} \
                 (project root could not be resolved)",
                path.display()
            )),
        }
    }

    pub fn session_rules_snapshot(&self) -> Vec<PermissionRule> {
        self.session_rules().clone()
    }

    /// Drop one session rule. The next checkpoint writes the session
    /// without it, so the removal survives a reload.
    pub fn remove_session_rule(&self, rule: &PermissionRule) -> bool {
        let mut rules = self.session_rules();
        let before = rules.len();
        rules.retain(|r| !(r.tool == rule.tool && r.scope == rule.scope && r.effect == rule.effect));
        rules.len() != before
    }

    pub fn config_rules_snapshot(&self) -> Vec<PermissionRule> {
        self.config_rules().clone()
    }

    /// Drop one config rule from memory. The caller edits the file too;
    /// without this the rule stays live until restart.
    pub fn remove_config_rule(&self, rule: &PermissionRule) -> bool {
        let mut rules = self.config_rules();
        let before = rules.len();
        rules.retain(|r| !(r.tool == rule.tool && r.scope == rule.scope && r.effect == rule.effect));
        rules.len() != before
    }

    pub fn theodore_config(&self) -> &TheodoreConfig {
        &self.theodore_config
    }

    pub fn builtin_rules_snapshot(&self) -> Vec<PermissionRule> {
        self.builtin_rules.clone()
    }

    pub fn load_session_rules(&self, rules: Vec<PermissionRule>) {
        *self.session_rules() = rules;
    }

    pub fn project_is_trusted(&self) -> bool {
        self.theodore_config.is_trusted()
    }

    /// Where an always-answer gets written, or `None` when it only holds for
    /// this session. An untrusted folder gets nothing, for a different reason
    /// on each side. An allow saved there is stripped on the next start, so it
    /// would only look forgotten. A deny would survive, because an untrusted
    /// project still contributes its deny scopes, but saving it means Project
    /// writing `.project/permissions.toml` into a checkout the user declined to
    /// trust, and the next start would then ask them about a gated file Project
    /// created itself. The durable deny is the global one, which lands in the
    /// user's own config and no repository can touch.
    fn persist_target(&self, answer: &PermissionAnswer) -> Option<PermissionTarget> {
        match answer {
            PermissionAnswer::AllowAlwaysProject | PermissionAnswer::DenyAlwaysProject => self
                .theodore_config
                .is_trusted()
                .then(|| PermissionTarget::Project(self.theodore_config.clone())),
            _ => Some(PermissionTarget::Global),
        }
    }

    /// Adds the answer's session rules and hands back what an always-answer
    /// still has to write, so the caller can do that off the async workers.
    fn apply_decision(
        &self,
        tool: &ToolKey,
        scopes: &[String],
        answer: &PermissionAnswer,
    ) -> Option<PendingRules> {
        let resolved = if answer.is_allow() {
            generalized_scopes(tool, scopes)
        } else {
            scopes.to_vec()
        };

        match answer {
            PermissionAnswer::AllowOnce
            | PermissionAnswer::Deny
            | PermissionAnswer::DenyWithGuidance(_)
            | PermissionAnswer::Unattended => None,
            PermissionAnswer::AllowSession => {
                for s in &resolved {
                    self.add_session_rule(PermissionRule {
                        tool: tool.clone(),
                        scope: Some(s.clone()),
                        effect: Effect::Allow,
                    });
                }
                None
            }
            PermissionAnswer::AllowAlwaysProject
            | PermissionAnswer::AllowAlwaysGlobal
            | PermissionAnswer::DenyAlwaysProject
            | PermissionAnswer::DenyAlwaysGlobal => {
                let effect = if answer.is_allow() {
                    Effect::Allow
                } else {
                    Effect::Deny
                };
                for s in &resolved {
                    self.add_session_rule(PermissionRule {
                        tool: tool.clone(),
                        scope: Some(s.clone()),
                        effect,
                    });
                }
                let Some(target) = self.persist_target(answer) else {
                    info!(
                        tool = %tool,
                        "project answer stays in this session because the folder is not trusted, the global answer is the one that lasts"
                    );
                    return None;
                };
                Some(PendingRules {
                    tool: tool.clone(),
                    scopes: resolved,
                    effect,
                    target,
                })
            }
        }
    }

    /// For a call a plugin escalated. Allow rules, defaults and yolo all turn
    /// into a question for the user. Only a deny still answers on its own, so
    /// escalating can make a call harder to run but never easier.
    fn check_escalated(
        &self,
        tool: &ToolKey,
        scopes: &[&str],
        plan_path: Option<&Path>,
    ) -> PermissionCheck {
        match self.check_inner(tool, scopes, true, plan_path, None) {
            PermissionCheck::Denied(reason) => PermissionCheck::Denied(reason),
            PermissionCheck::Allowed | PermissionCheck::NeedsPrompt { .. } => {
                PermissionCheck::NeedsPrompt {
                    tool: tool.clone(),
                    scopes: scopes.iter().map(|s| s.to_string()).collect(),
                    force_prompt: true,
                }
            }
        }
    }

    /// `ask` is a plugin's reason to show this call to the user whatever the
    /// rules say. See [`Self::check_escalated`]. `layers` may answer in the
    /// user's place before the prompt opens, and the plugin that allowed the
    /// call comes back so the caller can mark it.
    ///
    /// No `user_response_rx` means nobody is there to answer, like in `project -p`
    /// or a background session, so a prompt is denied instead of waiting forever.
    #[allow(clippy::too_many_arguments)]
    pub async fn enforce(
        &self,
        tool: &ToolKey,
        scopes: &PermissionScopes,
        session: Option<&SessionRef>,
        event_tx: &EventSender,
        user_response_rx: Option<&AsyncMutex<UnboundedReceiver<String>>>,
        request_id: &str,
        cancel: &CancelToken,
        plan_path: Option<&Path>,
        ask: Option<&str>,
        layers: Option<&dyn PromptLayers>,
    ) -> Result<Option<Arc<str>>, PermissionError> {
        let check = |tool: &ToolKey, scopes: &[&str], force_prompt: bool| match ask {
            Some(_) => self.check_escalated(tool, scopes, plan_path),
            None => self.check_inner(tool, scopes, force_prompt, plan_path, session),
        };
        let scope_refs: Vec<&str> = scopes.scopes.iter().map(|s| s.as_str()).collect();
        let tool_string = tool.to_string();
        let scope_display = || scopes.scopes.join("; ");
        // Every deny is built here and every approval passes through
        // `allowed`, so what the caller gets cannot drift from what is checked.
        let deny = |reason: String,
                    guidance: Option<String>,
                    plugin: Option<Arc<str>>| {
            PermissionError::denied(&tool_string, &scope_display(), reason, guidance, plugin)
        };
        let allowed = || Ok(None);

        let (pt, ps, force_prompt) = match check(tool, &scope_refs, scopes.force_prompt) {
            PermissionCheck::Allowed => return allowed(),
            PermissionCheck::Denied(reason) => {
                return Err(deny(reason, None, None));
            }
            PermissionCheck::NeedsPrompt {
                tool,
                scopes,
                force_prompt,
            } => (tool, scopes, force_prompt),
        };

        // Asked before the prompt lock, so a slow layer never holds up a prompt
        // the user could already answer, and before the missing channel check,
        // since a run nobody watches is where a layer helps the most.
        //
        // An escalated call skips the layers. Another plugin's `tool.*.input`
        // sent it to a human on purpose, and under yolo these are the only
        // calls that get this far. Nothing is recorded, see `LayerVerdict`.
        if ask.is_none()
            && let Some(layers) = layers
            && let Ok(Some(LayerAnswer { plugin, verdict })) = cancel.race(layers.answer(&ps)).await
        {
            return match verdict {
                LayerVerdict::Allow => allowed().map(|_| Some(plugin)),
                LayerVerdict::Deny { guidance } => Err(deny(
                    PLUGIN_DENIED_REASON.to_owned(),
                    guidance,
                    Some(plugin),
                )),
            };
        }

        let Some(rx) = user_response_rx else {
            warn!(
                tool = %tool,
                scope = %scope_display(),
                session = ?session,
                request_id,
                "denied a permission prompt nobody can answer"
            );
            return Err(deny(
                UNATTENDED_REASON.to_owned(),
                None,
                None,
            ));
        };

        // A call moved to the background can stay parked on its ask across
        // turns, so waiting for the channel must end with ours.
        let Ok(mut guard) = cancel.race(rx.lock()).await else {
            return Err(deny(
                PROMPT_UNANSWERED_REASON.to_owned(),
                None,
                None,
            ));
        };
        let refs: Vec<&str> = ps.iter().map(|s| s.as_str()).collect();
        let (t2, s2) = match check(&pt, &refs, force_prompt) {
            PermissionCheck::Allowed => return allowed(),
            PermissionCheck::Denied(reason) => {
                return Err(deny(reason, None, None));
            }
            PermissionCheck::NeedsPrompt { tool, scopes, .. } => (tool, scopes),
        };

        let _ = event_tx.send(AgentEvent::PermissionRequest {
            id: request_id.to_owned(),
            tool: t2.clone(),
            scopes: s2.clone(),
            reason: ask.map(str::to_owned),
        });
        // Only the answer naming this ask may be applied. Anything else is a
        // leftover from a cancelled or reassigned ask, so it is dropped and the
        // wait continues: consuming it would approve or deny this tool on a
        // decision the user made about another one.
        let answer = loop {
            let response = cancel.race(guard.recv()).await;
            match response {
                Ok(Some(raw)) => match TaggedAnswer::decode(&raw) {
                    Some(tagged) if tagged.request_id == request_id => break tagged.answer,
                    tagged => warn!(
                        tool = %tool,
                        scope = %scope_display(),
                        request_id,
                        answered = tagged.map(|t| t.request_id).unwrap_or_default(),
                        "discarding a permission answer that does not name this request"
                    ),
                },
                Ok(None) => {
                    drop(guard);
                    warn!(tool = %tool, scope = %scope_display(), "permission channel closed");
                    return Err(deny(
                        PROMPT_UNANSWERED_REASON.to_owned(),
                        None,
                        None,
                    ));
                }
                Err(_) => {
                    drop(guard);
                    return Err(deny(
                        PROMPT_UNANSWERED_REASON.to_owned(),
                        None,
                        None,
                    ));
                }
            }
        };

        if answer == PermissionAnswer::Unattended {
            return Err(deny(
                UNATTENDED_REASON.to_owned(),
                None,
                None,
            ));
        }
        // The session rules go in before the next ask can take the channel,
        // so its re-check already sees them.
        let saved = self.apply_decision(&t2, &s2, &answer);
        drop(guard);
        if let Some(saved) = saved {
            saved.write().await;
        }
        if answer.is_allow() {
            allowed()
        } else {
            Err(deny(
                USER_REJECTED_REASON.to_owned(),
                answer.guidance().map(String::from),
                None,
            ))
        }
    }
}

/// The rules an always-answer still has to save to a permissions file.
struct PendingRules {
    tool: ToolKey,
    scopes: Vec<String>,
    effect: Effect,
    target: PermissionTarget,
}

impl PendingRules {
    async fn write(self) {
        blocking(move || {
            for scope in &self.scopes {
                if let Err(e) =
                    append_permission_rule(&self.tool, Some(scope), self.effect, &self.target)
                {
                    warn!(
                        error = %e,
                        tool = %self.tool,
                        scope = %scope,
                        effect = ?self.effect,
                        target = ?self.target,
                        "failed to persist permission rule"
                    );
                }
            }
        })
        .await;
    }
}

/// Whether a rule reaches this tool.
fn rule_reach(rule_key: &ToolKey, actual: &ToolKey) -> bool {
    match (rule_key, actual) {
        (ToolKey::Wildcard, _) => true,
        (ToolKey::Native(a), ToolKey::Native(b)) => a == b,
        _ => false,
    }
}

/// A deny fails closed: a pattern refused as a blanket allow also denies
/// every scope, even where [`scope_matches`] reads it as a narrower subtree.
fn rule_matches_scope(rule: &PermissionRule, scope: &str) -> bool {
    match &rule.scope {
        None => true,
        Some(pattern) => {
            (rule.effect == Effect::Deny && is_universal_scope(pattern))
                || scope_matches(pattern, scope)
        }
    }
}

/// A rule and the path it is matched against have to agree on what file they
/// name, including for a relative rule like `dist/**` written before the dir
/// exists — both are `canonical_key`'s job.
fn normalize_scope_prefix(path: impl AsRef<Path>) -> PathBuf {
    storage::paths::canonical_key(path.as_ref())
}

/// Whether a pattern might cover every scope, the question behind refusing a
/// plugin allow. `*`, `**`, `/*` and `/**` do by their text. A `/**` prefix
/// counts when either reading of it is the root: the canonical one
/// (`canonical_key`: expands `~`, follows symlinks), which is how
/// [`scope_matches`] grants, or the lexical one (`normalize_path`: collapses
/// `.` and `..` textually), which catches `//**`, `/./**` and `/tmp/../**`
/// even where `/tmp` is a symlink and the canonical reading lands elsewhere.
///
/// Refusing is the safe direction, so this reads broadly on purpose. The
/// invariant is one way: a pattern [`scope_matches`] treats as matching
/// everything is always universal here, a pattern universal here need not
/// match everything there.
pub fn is_universal_scope(pattern: &str) -> bool {
    match pattern.strip_suffix("/**") {
        Some(prefix) => {
            is_root(&normalize_scope_prefix(prefix))
                || is_root(&storage::paths::normalize_path(Path::new(prefix)))
        }
        None => {
            let stem = pattern.trim_end_matches('*');
            stem.len() < pattern.len() && matches!(stem, "" | "/")
        }
    }
}

fn is_root(path: &Path) -> bool {
    path.parent().is_none()
}

/// Glob matcher for permission scopes. The boundary suffixes (`/**`, `" *"`)
/// must be tried before the bare `*`, otherwise a plain prefix would swallow
/// them. `" *"` is the bash form `<command> *`: it has to match the bare
/// command too (`pwd *` covers `pwd` and `pwd -L`, but not `pwdx`).
///
/// For the `/**` path pattern, `Path::starts_with` is used to compare
/// components rather than characters, which handles both `/` and `\`
/// transparently on all platforms.
///
/// A `/**` prefix is read one way only, canonically, the way the write tools
/// follow symlinks. A lexical root like `link/../../**` is the subtree the
/// filesystem resolves it to here, never everything; [`is_universal_scope`]
/// still refuses it.
pub fn scope_matches(pattern: &str, value: &str) -> bool {
    if let Some(prefix) = pattern.strip_suffix("/**") {
        let norm_prefix = normalize_scope_prefix(prefix);
        // A root prefix covers every scope, bash commands included. Those are
        // not paths, so a plain prefix test would miss them.
        return is_root(&norm_prefix) || normalize_scope_prefix(value).starts_with(&norm_prefix);
    }
    if is_universal_scope(pattern) {
        return true;
    }
    if let Some(prefix) = pattern.strip_suffix(" *") {
        return value == prefix || value.starts_with(&format!("{prefix} "));
    }
    if let Some(prefix) = pattern.strip_suffix('*') {
        return value.starts_with(prefix);
    }
    pattern == value
}

/// Check whether `child` is physically inside `parent`, following symlinks.
///
/// Uses incremental left-to-right canonicalization: each component is
/// resolved through the filesystem (including symlinks) *before* any
/// subsequent `..` component can act on it. This prevents symlink-based
/// boundary escapes where a symlink followed by `..` resolves to a
/// location outside the parent.
///
/// Returns `true` only when the resolved filesystem location of `child`
/// is under `parent`. Returns `None` if the parent itself cannot be resolved.
pub fn physical_boundary_check(parent: &Path, child: &Path) -> Option<bool> {
    let parent_canon = storage::paths::incremental_canonicalize(parent)?;
    let child_canon =
        storage::paths::incremental_canonicalize(child).unwrap_or_else(|| child.to_path_buf());
    Some(child_canon.starts_with(&parent_canon))
}

/// A `<cmd> *` rule is only safe when `<cmd>` names one program. The bash
/// plugin keeps block forms whole on purpose, so `for f in *.rs; do wc -l $f;
/// done` arrives as one scope and its first token is `for`; wildcarding that
/// hands out every loop the model can write. Same for a bodiless `> log`,
/// whose first token is the redirect. Those scopes stay literal: remembering
/// one exact command is worth little, but it is never a blank cheque.
fn generalize_bash_segment(segment: &str) -> String {
    let first_token = segment.split_whitespace().next().unwrap_or(segment);
    let is_command_word = !first_token.is_empty()
        && first_token
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || "_.:/@+-".contains(c))
        && !SHELL_KEYWORDS.contains(&first_token);
    if is_command_word {
        format!("{first_token} *")
    } else {
        segment.to_string()
    }
}

pub fn generalized_scopes(tool: &ToolKey, scopes: &[String]) -> Vec<String> {
    let mut seen = HashSet::new();
    scopes
        .iter()
        .map(|s| generalize_scope(tool, s))
        .filter(|g| seen.insert(g.clone()))
        .collect()
}

fn generalize_scope(tool: &ToolKey, scope: &str) -> String {
    match tool {
        ToolKey::Native(name) if name.as_ref() == BASH_TOOL => generalize_bash_segment(scope),
        ToolKey::Native(name) if FILE_WRITE_TOOLS.contains(&name.as_ref()) => {
            format!("{}/**", write_rule_dir(scope).display())
        }
        _ => scope.to_string(),
    }
}

/// The directory a write rule names: where the write lands, resolved the way
/// [`scope_matches`] resolves it, so the rule never holds `..` for the lexical
/// reading to collapse into something wider. The path as the model spelled it
/// is kept when its parent already names that directory, so ordinary rules
/// stay readable (`node_modules/react/**`, relative or through a symlink).
fn write_rule_dir(scope: &str) -> PathBuf {
    let landing = normalize_scope_prefix(scope);
    let landing_dir = landing.parent().unwrap_or(&landing);
    match Path::new(scope).parent() {
        Some(spelled)
            if !spelled.as_os_str().is_empty()
                && !spelled.components().any(|c| c == Component::ParentDir)
                && normalize_scope_prefix(spelled) == landing_dir =>
        {
            spelled.to_path_buf()
        }
        _ => landing_dir.to_path_buf(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn manager(yolo: bool) -> PermissionManager {
        PermissionManager::new(
            PermissionsConfig {
                default: DefaultEffect::Prompt,
                rules: vec![],
                yolo,
                ..Default::default()
            },
            PathBuf::from("/tmp"),
            TheodoreConfig::discover(Path::new("/tmp")),
            Arc::default(),
        )
    }

    fn native(name: &str) -> ToolKey {
        ToolKey::Native(name.into())
    }

    #[test]
    fn lockdown_denies_web_tools_under_yolo() {
        let pm = manager(true);
        assert!(pm.toggle_lockdown());
        for tool in ["websearch", "webfetch"] {
            assert!(
                matches!(
                    pm.check(&native(tool), "https://example.com", None),
                    PermissionCheck::Denied(ref reason) if reason.contains("lockdown")
                ),
                "{tool} must be denied under lockdown even with yolo on"
            );
        }
    }

    #[test]
    fn lockdown_denies_network_bash_but_allows_local() {
        let pm = manager(true);
        pm.toggle_lockdown();
        for command in [
            "curl https://example.com",
            "wget -qO- http://example.com",
            "git clone https://example.com/repo.git",
            "ssh user@host",
            "python3 -c 'import socket; socket.create_connection((\"h\", 80))'",
        ] {
            assert!(
                matches!(
                    pm.check(&native(BASH_TOOL), command, None),
                    PermissionCheck::Denied(ref reason) if reason.contains("lockdown")
                ),
                "{command} must be denied under lockdown"
            );
        }
        assert!(matches!(
            pm.check(&native(BASH_TOOL), "cargo build", None),
            PermissionCheck::Allowed
        ));
        assert!(matches!(
            pm.check(&native("read"), "src/main.rs", None),
            PermissionCheck::Allowed
        ));
    }

    #[test]
    fn lockdown_off_restores_yolo() {
        let pm = manager(true);
        pm.toggle_lockdown();
        assert!(matches!(
            pm.check(&native("websearch"), "rust", None),
            PermissionCheck::Denied(_)
        ));
        assert!(!pm.toggle_lockdown());
        assert!(matches!(
            pm.check(&native("websearch"), "rust", None),
            PermissionCheck::Allowed
        ));
    }

    #[test]
    fn lockdown_persists_only_when_explicit() {
        let pm = manager(false);
        assert_eq!(pm.persisted_lockdown(), None);
        pm.toggle_lockdown();
        assert_eq!(pm.persisted_lockdown(), Some(true));
        pm.set_session_lockdown(None);
        assert!(!pm.is_lockdown());
        assert_eq!(pm.persisted_lockdown(), None);
        pm.set_session_lockdown(Some(true));
        assert!(pm.is_lockdown());
        assert_eq!(pm.persisted_lockdown(), Some(true));
    }
}
