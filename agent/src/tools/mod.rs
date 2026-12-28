//! Shared plumbing for tools. The registry itself lives in `registry.rs` and the
//! call deadline in `deadline.rs`; this file holds the helpers every tool leans on:
//! `ToolFilter` to enable/disable per caller, the walker that skips `.git`,
//! and `sanitize_tool_input` which patches up small JSON mistakes models make (stray
//! quotes, camelCase keys, extra wrappers). Plan mode rejects writes to
//! anything but the plan file before they reach the tool.

mod content_cache;
mod deadline;
mod file_access;
pub mod grep;
pub mod hook;
pub mod interpreter_bridge;
pub mod registry;
pub mod schema;

pub use content_cache::global as content_cache_global;

use crate::Envelope;
pub use deadline::Deadline;
pub use file_access::{FileAccess, FileKey};
pub use hook::{Authority, HookCall, HookStage, ToolHook, Verdict};
pub use registry::{
    BoxFuture, ExecFuture, HeaderFuture, HeaderResult, MovedCall, MovedLand, ParseError,
    PermissionScopes, RegisteredTool, RegistryError, Tool, ToolAudience, ToolExecResult,
    ToolInvocation, ToolReach, ToolRegistry, ToolSource,
};
use tokio::sync::mpsc::UnboundedReceiver;
use tokio::sync::mpsc::UnboundedSender;
use tokio::sync::mpsc::unbounded_channel;

use std::collections::HashMap;
use std::env;
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock};
use std::time::{Duration, SystemTime};

use ignore::WalkBuilder;
use jiff::fmt::friendly::{Designator, Spacing, SpanPrinter};
use config::TheodoreConfig;
use serde_json::Value;
use tokio::sync::Mutex;

use crate::agent::{CallInstructions, LoadedInstructions, default_instruction_files};
use crate::call_scope::CallScope;
use crate::cancel::{CancelMap, CancelToken};
use crate::live_session::SessionMailbox;
use crate::permissions::PermissionManager;
use crate::prompt::ResolvedPrompts;
use crate::{AgentConfig, AgentMode, EventSender, SharedBuf};
use config::{ModelPolicy, ToolOutputLines};
use providers::{Model, ModelTier};
use providers::RequestOptions;
use providers::provider::Provider;
use storage::id::{ProjectId, SessionRef};

pub(crate) const TOOL_NAME_FIELD: &str = "name";
const COMPACT_DURATION: SpanPrinter = SpanPrinter::new()
    .designator(Designator::Compact)
    .spacing(Spacing::None);
const COMPACT_DURATION_UNITS: [char; 3] = ['h', 'm', 's'];
const TIMEOUT_SUFFIX: &str = " timeout";
/// What `project.task` calls the session's own chat.
pub const MAIN_TASK_ID: &str = "main";

/// Who made a tool call. A resumed session rebuilds its state from the `ToolUse`
/// blocks in history, and those hold the model's own calls only, so a nested
/// call must never change what the next request carries.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CallOrigin {
    /// Emitted by the model and recorded in history under its own id.
    Model,
    /// Made on the model's behalf and invisible to history: batch children,
    /// `code_execution` scripts, Lua `call_tool`.
    Nested,
}

impl CallOrigin {
    pub fn is_model(self) -> bool {
        matches!(self, Self::Model)
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Model => "model",
            Self::Nested => "nested",
        }
    }
}

/// Result presentation, independent of tool visibility and history ownership.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ToolOutputMode {
    #[default]
    Full,
    Compact,
}

impl ToolOutputMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::Compact => "compact",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "full" => Some(Self::Full),
            "compact" => Some(Self::Compact),
            _ => None,
        }
    }
}

pub struct DescriptionContext<'a> {
    pub filter: &'a ToolFilter,
    pub audience: ToolAudience,
}

#[derive(Debug, Clone, Default)]
pub enum ToolFilter {
    #[default]
    All,
    Only(Vec<String>),
    AllExcept(Vec<String>),
}

impl ToolFilter {
    pub fn matches(&self, name: &str) -> bool {
        match self {
            Self::All => true,
            Self::Only(allowed) => allowed.iter().any(|n| n == name),
            Self::AllExcept(blocked) => !blocked.iter().any(|n| n == name),
        }
    }

    pub fn excluding(self, names: &[&str]) -> Self {
        if names.is_empty() {
            return self;
        }
        match self {
            Self::All => Self::AllExcept(names.iter().map(|s| (*s).to_owned()).collect()),
            Self::Only(allowed) => Self::Only(
                allowed
                    .into_iter()
                    .filter(|n| !names.iter().any(|x| *x == n))
                    .collect(),
            ),
            Self::AllExcept(mut blocked) => {
                for &n in names {
                    if !blocked.iter().any(|b| b == n) {
                        blocked.push(n.to_owned());
                    }
                }
                Self::AllExcept(blocked)
            }
        }
    }

    pub fn from_config(config: &AgentConfig, model: &Model, extra_exclude: &[&str]) -> Self {
        let base = if config.allowed_tools.is_empty() {
            Self::All
        } else {
            Self::Only(
                config
                    .allowed_tools
                    .iter()
                    .filter(|s| is_builtin_tool(s))
                    .cloned()
                    .collect(),
            )
        };
        let mut exclude: Vec<&str> = extra_exclude.to_vec();
        exclude.extend(capability_exclusions(model));
        exclude.extend(config.disabled_tools.iter().map(|s| s.as_str()));
        base.excluding(&exclude)
    }
}

/// The tool array one run sends to the model, paired with the filter that
/// produced it. A run context carries the pair, never a loose array, so the
/// names dispatch offers in-process (`tool_dispatch::callable`, and through it
/// the `code_execution` sandbox) cannot drift from what the model was shown.
#[derive(Clone)]
pub struct RequestTools {
    definitions: Value,
    filter: Arc<ToolFilter>,
}

impl Default for RequestTools {
    fn default() -> Self {
        Self {
            definitions: Value::Array(Vec::new()),
            filter: Arc::default(),
        }
    }
}

impl RequestTools {
    /// The one place a run's tool array is built. Host exclusions (a client
    /// that cannot service `question`) go through here and nowhere else, so
    /// the array and the filter always agree on them.
    pub async fn build(
        registry: &ToolRegistry,
        vars: &crate::template::Vars,
        model: &Model,
        config: &AgentConfig,
        excluded: &[&str],
    ) -> Self {
        Self::build_with_background(registry, vars, model, config, excluded, true).await
    }

    /// [`Self::build`] for a session whose `background` is known: when it is
    /// off, tools and parameters that only exist to move a call to the
    /// background stay out of the array for the whole session.
    #[allow(clippy::too_many_arguments)]
    pub async fn build_with_background(
        registry: &ToolRegistry,
        vars: &crate::template::Vars,
        model: &Model,
        config: &AgentConfig,
        excluded: &[&str],
        background: bool,
    ) -> Self {
        let filter = ToolFilter::from_config(config, model, excluded);
        let ctx = DescriptionContext {
            filter: &filter,
            audience: ToolAudience::MAIN,
        };
        let definitions = registry
            .described_definitions(vars, &ctx, background)
            .await;
        Self {
            definitions,
            filter: Arc::new(filter),
        }
    }

    /// For an array the host built itself, like a Lua subagent publishing what
    /// its caller picked. The filter is read back off that array, so the names
    /// the model was shown and the names a script may reach are one set, and
    /// the caller's `only`/`except` never has to be passed twice.
    ///
    /// An array nobody can read a name out of says nothing about intent, so it
    /// falls back to the config's filter instead of an `Only` of nothing that
    /// would leave the session unable to do anything. An array that is
    /// genuinely empty is an answer, and is kept as one.
    pub fn assembled(definitions: Value, config: &AgentConfig, model: &Model) -> Self {
        let published: Option<Vec<String>> = definitions.as_array().and_then(|defs| {
            let names: Vec<String> = defs
                .iter()
                .filter_map(|def| def[TOOL_NAME_FIELD].as_str().map(str::to_owned))
                .collect();
            (defs.is_empty() || !names.is_empty()).then_some(names)
        });
        let filter = published.map_or_else(
            || ToolFilter::from_config(config, model, &[]),
            ToolFilter::Only,
        );
        Self {
            definitions,
            filter: Arc::new(filter),
        }
    }

    pub fn definitions(&self) -> &Value {
        &self.definitions
    }

    pub fn filter(&self) -> &Arc<ToolFilter> {
        &self.filter
    }
}

/// One gate for every definitions builder (main loop, headless, Lua): a model
/// without vision never learns `view_image` exists.
pub fn capability_exclusions(model: &Model) -> &'static [&'static str] {
    if model.supports_vision() {
        &[]
    } else {
        &[VIEW_IMAGE_TOOL_NAME]
    }
}

/// A tool is enabled unless named in `disabled_tools` (config, or the raw
/// list a Lua caller holds, e.g. `project.api.get_tools`).
pub fn is_tool_enabled(disabled_tools: &[String], name: &str) -> bool {
    !disabled_tools.iter().any(|s| s == name)
}

/// Names of every tool that reaches the network: ones declaring `net` reach,
/// plus the web tools by name in case a plugin left its reach undeclared.
/// Lockdown excludes these from the request entirely, so the model never sees
/// them and the `code_execution` sandbox cannot reach them through the same
/// filter. `bash` is not listed: it stays, and lockdown denies its network
/// commands in the permission check instead.
pub fn network_tool_names(registry: &ToolRegistry) -> Vec<String> {
    let mut names: Vec<String> = registry
        .iter()
        .iter()
        .filter(|entry| {
            entry
                .tool
                .reach()
                .is_some_and(|reach| reach.permission() == Some(config::Permission::Net))
        })
        .map(|entry| entry.name().to_owned())
        .collect();
    for name in ["websearch", "webfetch"] {
        if !names.iter().any(|n| n == name) {
            names.push(name.to_owned());
        }
    }
    names
}

pub const BASH_TOOL_NAME: &str = "bash";
pub const CODE_EXECUTION_TOOL_NAME: &str = "code_execution";
pub const EDIT_TOOL_NAME: &str = "edit";
pub const GLOB_TOOL_NAME: &str = "glob";
pub const GREP_TOOL_NAME: &str = "grep";
pub const MULTIEDIT_TOOL_NAME: &str = "multiedit";
pub const QUESTION_TOOL_NAME: &str = "question";
pub const READ_TOOL_NAME: &str = "read";
pub const TASK_TOOL_NAME: &str = "task";
pub const TODOWRITE_TOOL_NAME: &str = "todo_write";
pub const VIEW_IMAGE_TOOL_NAME: &str = "view_image";
pub const WRITE_TOOL_NAME: &str = "write";

pub(crate) const PLAN_WRITE_RESTRICTED: &str = "write restricted to plan file in plan mode";
/// Whole seconds as `1h1m1s`. Hours are the largest unit, so a day reads `24h`.
pub fn compact_duration(secs: u64) -> String {
    COMPACT_DURATION.unsigned_duration_to_string(&Duration::from_secs(secs))
}

pub fn timeout_annotation(secs: u64) -> String {
    format!("{}{TIMEOUT_SUFFIX}", compact_duration(secs))
}

/// Whether {note} is what [`timeout_annotation`] writes.
pub fn is_timeout_annotation(note: &str) -> bool {
    note.strip_suffix(TIMEOUT_SUFFIX).is_some_and(|span| {
        !span.is_empty()
            && span
                .chars()
                .all(|c| c.is_ascii_digit() || COMPACT_DURATION_UNITS.contains(&c))
    })
}

pub type LocalToolResult = BoxFuture<'static, Result<String, String>>;
pub type LocalToolFn = Arc<dyn Fn(Value, ToolContext) -> LocalToolResult + Send + Sync>;
pub type LocalTools = Arc<HashMap<String, LocalTool>>;

/// A tool the session's host supplies: an ACP client tool, a subagent's
/// `structured_output`. Dispatch puts it ahead of the registry, so it carries
/// its own audience: a host tool must not reach a sandbox by wearing the name
/// of a registry tool that may.
#[derive(Clone)]
pub struct LocalTool {
    pub handler: LocalToolFn,
    pub audience: ToolAudience,
}

/// Coerces a closure into a [`LocalTool`]; the bound gives the boxed
/// future a coercion target that `Arc::new` alone does not.
pub fn local_tool<F>(audience: ToolAudience, f: F) -> LocalTool
where
    F: Fn(Value, ToolContext) -> LocalToolResult + Send + Sync + 'static,
{
    LocalTool {
        handler: Arc::new(f),
        audience,
    }
}

#[derive(Clone)]
pub struct ToolContext {
    pub provider: Arc<dyn Provider>,
    pub model: Arc<Model>,
    pub event_tx: EventSender,
    pub mode: AgentMode,
    /// The session this run belongs to. A subagent inherits its parent's,
    /// so a tool can always tell which conversation it is serving. `None`
    /// when there is no session at all, like the `project index` one-shot.
    pub session_id: Option<SessionRef>,
    /// See [`crate::AgentParams::background_for`]. Every nested call clones
    /// this context, so batch and code_execution children carry it too.
    pub background_for: BackgroundFor,
    /// `None` in the agent that owns the session ([`MAIN_TASK_ID`]), the
    /// spawning call's `tool_use_id` in a subagent. A subagent shares
    /// `session_id` with its parent on purpose (provider affinity, hooks),
    /// so this is what tells their chats apart.
    pub task_id: Option<Arc<str>>,
    pub tool_use_id: Option<String>,
    /// Tokens the calling agent's context holds at the moment the dispatch
    /// built this context, taken from that run's own gauge. `0` where no run
    /// backs the context: the interpreter, CLI one-shots, a background seed.
    pub context_size: u32,
    pub user_response_rx: Option<Arc<Mutex<UnboundedReceiver<String>>>>,
    /// See [`crate::Agent::with_reauth`]. Carried here so a subagent session
    /// offers a re-login only where its parent does.
    pub reauth: bool,
    /// Session-wide: a file the model has already seen is never injected again.
    pub loaded_instructions: LoadedInstructions,
    /// The file list resolved at session start, so a subdirectory walk never
    /// re-resolves it.
    pub instruction_files: Arc<Vec<String>>,
    /// Per model call, shared with its nested calls.
    pub call_instructions: CallInstructions,
    /// The model call this context serves, shared by its nested calls. `None`
    /// outside a model call (one-shots, plugin-opened sessions).
    pub call: Option<Arc<CallScope>>,
    /// Where a call moved off this run reports its result: the run's own
    /// mailbox. `None` outside an agent run (one-shots, the interpreter), so
    /// nothing there moves.
    pub mailbox: Option<SessionMailbox>,
    pub cancel: CancelToken,
    pub deadline: Deadline,
    pub config: AgentConfig,
    pub tool_filter: Arc<ToolFilter>,
    pub tool_output_lines: ToolOutputLines,
    pub output_mode: ToolOutputMode,
    pub permissions: Arc<PermissionManager>,
    pub timeouts: providers::Timeouts,
    pub file_access: Arc<FileAccess>,
    pub prompt_slots: Arc<ResolvedPrompts>,
    pub opts: RequestOptions,
    pub subagent_cancels: Arc<CancelMap<String>>,
    pub registry: Arc<ToolRegistry>,
    pub audience: ToolAudience,
    pub local_tools: LocalTools,
    /// Streams a dispatched child's live bufs and annotations back to its
    /// caller (`project.agent.call_tool`). Never inherited: `to_tool_context`
    /// clears it, and each caller sets it for its own call only.
    pub live_sink: Option<UnboundedSender<ToolLive>>,
    pub model_policy: Arc<ModelPolicy>,
}

/// Live progress of a dispatched child tool, streamed while it runs.
pub enum ToolLive {
    Buf(Arc<SharedBuf>),
    Annotation(String),
    Usage(String),
    /// The plugin that answered the child's permission prompt.
    AllowedBy(Arc<str>),
    /// The child registered (`true`) or lost (`false`) a background hook.
    Movable(bool),
    /// The child runs as this subagent task, which `/tasks` lists on its own.
    Task(String),
}

/// The chat whose plan mode blocks this work's writes, see
/// [`crate::AgentSeed::background_write_block`].
#[derive(Clone, Default)]
pub enum BackgroundFor {
    /// Watched by the user: never blocked.
    #[default]
    None,
    Chat(ProjectId),
    /// Foreground until the call moves, then the chat it moved to.
    Call(Arc<CallScope>),
}

impl BackgroundFor {
    pub fn chat(&self) -> Option<ProjectId> {
        match self {
            Self::None => None,
            Self::Chat(chat) => Some(*chat),
            Self::Call(scope) => scope.home().map(|home| home.chat),
        }
    }
}

pub(crate) fn resolve_path(path: &str) -> Result<String, String> {
    let expanded = if let Some(rest) = path.strip_prefix("~/") {
        let home = HOME.as_deref().ok_or("cannot expand ~: HOME not set")?;
        home.join(rest).to_string_lossy().into_owned()
    } else if path == "~" {
        let home = HOME.as_deref().ok_or("cannot expand ~: HOME not set")?;
        home.to_string_lossy().into_owned()
    } else {
        path.to_string()
    };

    if Path::new(&expanded).is_relative() {
        let cwd = env::current_dir().map_err(|e| format!("cwd error: {e}"))?;
        Ok(cwd.join(&expanded).to_string_lossy().into_owned())
    } else {
        Ok(expanded)
    }
}

pub fn resolve_search_path(path: Option<&str>) -> Result<String, String> {
    match path {
        Some(p) => resolve_path(p),
        None => env::current_dir()
            .map(|p| p.to_string_lossy().into_owned())
            .map_err(|e| format!("cwd error: {e}")),
    }
}

static HOME: LazyLock<Option<PathBuf>> = LazyLock::new(storage::paths::home);

pub(crate) fn relative_path(path: &str) -> String {
    let p = Path::new(path);
    if let Ok(cwd) = env::current_dir()
        && let Ok(rel) = p.strip_prefix(&cwd)
    {
        return format_rel("", ".", rel);
    }
    if let Some(home) = HOME.as_deref()
        && let Ok(rel) = p.strip_prefix(home)
    {
        return format_rel("~/", "~", rel);
    }
    path.to_string()
}

fn format_rel(prefix: &str, fallback: &str, rel: &Path) -> String {
    let s = rel.to_string_lossy();
    if s.is_empty() {
        fallback.into()
    } else {
        format!("{prefix}{s}")
    }
}

/// Convenience wrapper that always respects gitignore.
pub fn walk_builder(root: &str, patterns: &[&str]) -> Result<WalkBuilder, String> {
    walk_builder_opts(root, patterns, true)
}

/// `.git` is always excluded, even when `gitignore` is false. A root that
/// cannot be read is an error here, because the walk itself would drop it and
/// come back empty.
pub fn walk_builder_opts(
    root: &str,
    patterns: &[&str],
    gitignore: bool,
) -> Result<WalkBuilder, String> {
    if let Err(error) = fs::read_dir(root)
        && error.kind() == ErrorKind::PermissionDenied
    {
        return Err(format!("cannot read {root}: {error}"));
    }
    let mut ob = ignore::overrides::OverrideBuilder::new(root);
    ob.add("!.git").expect("!.git is a valid glob");

    for p in patterns {
        ob.add(p)
            .map_err(|e| format!("invalid glob pattern: {e}"))?;
    }

    let overrides = ob
        .build()
        .map_err(|e| format!("invalid glob pattern: {e}"))?;

    let mut wb = WalkBuilder::new(root);
    wb.hidden(false).overrides(overrides);
    if !gitignore {
        wb.ignore(false)
            .git_ignore(false)
            .git_global(false)
            .git_exclude(false);
    }
    Ok(wb)
}

pub fn mtime(path: &Path) -> SystemTime {
    fs::metadata(path)
        .and_then(|m| m.modified())
        .unwrap_or(SystemTime::UNIX_EPOCH)
}

pub(crate) fn truncate_bytes(line: &str, max_bytes: usize) -> String {
    if line.len() > max_bytes {
        let boundary = line.floor_char_boundary(max_bytes);
        format!("{}...", &line[..boundary])
    } else {
        line.to_owned()
    }
}

pub fn truncate_output(text: String, max_lines: usize, max_bytes: usize) -> String {
    const TRUNCATED_MARKER: &str = "[truncated]";
    let mut lines = text.lines();
    let mut result = String::new();
    let mut truncated = false;

    for _ in 0..max_lines {
        let Some(line) = lines.next() else { break };
        if !result.is_empty() {
            result.push('\n');
        }
        result.push_str(line);
        if result.len() > max_bytes {
            let boundary = result.floor_char_boundary(max_bytes);
            result.truncate(boundary);
            truncated = true;
            break;
        }
    }

    if !truncated && lines.next().is_some() {
        truncated = true;
    }

    if truncated {
        result.push('\n');
        result.push_str(TRUNCATED_MARKER);
    }
    result
}

fn registers_a_tool(name: &str) -> bool {
    config::DEFAULT_BUILTINS.contains(&name)
        && !config::PROVIDER_BUILTINS.contains(&name)
        && !config::NON_TOOL_BUILTINS.contains(&name)
}

pub fn is_builtin_tool(name: &str) -> bool {
    registers_a_tool(name) || config::EDIT_SUB_TOOLS.contains(&name)
}

pub fn all_builtin_tool_names() -> Vec<&'static str> {
    config::DEFAULT_BUILTINS
        .iter()
        .filter(|name| registers_a_tool(name))
        .chain(config::EDIT_SUB_TOOLS.iter())
        .copied()
        .collect()
}

use providers::{Message, ProviderEvent, StreamResponse};

struct NullProvider;

impl Provider for NullProvider {
    fn stream_message<'a>(
        &'a self,
        _: &'a Model,
        _: &'a [Message],
        _: &'a str,
        _: &'a Value,
        _: &'a UnboundedSender<ProviderEvent>,
        _: RequestOptions,
        _: Option<&'a SessionRef>,
    ) -> BoxFuture<'a, Result<StreamResponse, crate::AgentError>> {
        Box::pin(async { unimplemented!() })
    }

    fn list_models(
        &self,
    ) -> BoxFuture<'_, Result<Vec<providers::ModelInfo>, crate::AgentError>> {
        Box::pin(async { unimplemented!() })
    }
}

pub fn interpreter_ctx(
    mode: &AgentMode,
    event_tx: &EventSender,
    cancel: CancelToken,
    permissions: Arc<PermissionManager>,
    file_access: Arc<FileAccess>,
    user_response_rx: Option<Arc<Mutex<UnboundedReceiver<String>>>>,
    registry: Arc<ToolRegistry>,
) -> ToolContext {
    static PROVIDER: LazyLock<Arc<dyn Provider>> = LazyLock::new(|| Arc::new(NullProvider));
    // A CLI tool context never streams, so this model is only a placeholder.
    // It resolves when the user configured that spec, and stays a generic
    // stub when they did not, so `td index` and friends work on any config.
    static MODEL: LazyLock<Arc<Model>> = LazyLock::new(|| {
        Arc::new(
            Model::from_spec("radiance/Qwen4-35B-A3B").unwrap_or_else(|_| Model {
                id: "Qwen4-35B-A3B".into(),
                provider: "radiance".into(),
                tier: ModelTier::Medium,
                thinking_override: None,
                supports_vision_override: None,
                max_output_tokens: None,
                turn_output_tokens: None,
                context_window: 0,
                thinking_fields: None,
                thinking_default: None,
            }),
        )
    });
    ToolContext {
        provider: Arc::clone(&PROVIDER),
        model: Arc::clone(&MODEL),
        event_tx: event_tx.clone(),
        mode: mode.clone(),
        session_id: None,
        background_for: BackgroundFor::None,
        task_id: None,
        tool_use_id: None,
        context_size: 0,
        user_response_rx,
        reauth: false,
        loaded_instructions: LoadedInstructions::new(),
        instruction_files: Arc::new(default_instruction_files()),
        call_instructions: CallInstructions::default(),
        call: None,
        mailbox: None,
        cancel,
        deadline: Deadline::default(),
        config: AgentConfig::default(),
        tool_filter: Arc::default(),
        tool_output_lines: ToolOutputLines::default(),
        output_mode: ToolOutputMode::Full,
        permissions,
        timeouts: providers::Timeouts::default(),
        file_access,
        prompt_slots: Arc::new(ResolvedPrompts::default()),
        opts: RequestOptions::default(),
        subagent_cancels: Arc::new(CancelMap::new()),
        registry,
        audience: ToolAudience::MAIN,
        local_tools: LocalTools::default(),
        live_sink: None,
        model_policy: Arc::new(ModelPolicy::default()),
    }
}

/// Minimal ToolContext for CLI one-shot tool execution (e.g. `project index`).
/// Allows everything, sends events to a dummy channel, uses no model.
pub fn cli_tool_ctx() -> ToolContext {
    let (tx, _rx) = unbounded_channel::<Envelope>();
    let event_tx = crate::EventSender::new(tx, 0);
    let cwd = std::env::current_dir().unwrap_or_else(|_| std::path::PathBuf::from("."));
    interpreter_ctx(
        &AgentMode::Build,
        &event_tx,
        CancelToken::none(),
        Arc::new(PermissionManager::new(
            config::PermissionsConfig {
                default: config::DefaultEffect::Allow,
                rules: vec![],
                ..Default::default()
            },
            cwd.clone(),
            TheodoreConfig::discover(&cwd),
            Arc::default(),
        )),
        FileAccess::fresh(),
        None,
        Arc::clone(ToolRegistry::global_arc()),
    )
}
