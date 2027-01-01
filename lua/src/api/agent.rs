//! `theodore.agent` exposes subagent primitives to Lua plugins. Policy (retries,
//! validation, concurrency) lives in the task plugin, not here.

use std::collections::{HashMap, HashSet};
use std::future::ready;
use std::path::PathBuf;
use std::pin::pin;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use agent::agent::{LoadedInstructions, tool_dispatch};
use agent::cancel::{CancelMap, CancelSlot, CancelToken};
use agent::permissions::{PermissionAnswer, TaggedAnswer};
use agent::tools::interpreter_bridge;
use agent::tools::registry::ToolRegistry;
use agent::tools::schema::sanitize_tool_input_schema;
use agent::tools::{
    Authority, BackgroundFor, CallOrigin, Deadline, DescriptionContext, LocalTool, LocalTools,
    RequestTools, ToolAudience, ToolContext, ToolFilter, ToolLive, ToolOutputMode,
};
use agent::types::ALLOWED_BY;
use agent::{
    Activity, Agent, AgentEvent, AgentInput, AgentMode, AgentParams, AgentRunParams, AgentSeed,
    CallScope, Delivery, DoneReason, EMPTY_RESPONSE_MARKER, EndReason, Envelope, EventSender,
    EventStreamGuard, History, InputSource, RunContext, RunContextBuilder,
    SessionControl, SessionEvents, SessionMailbox, SessionStub, SubagentInfo, TaskHome,
    ToolDoneEvent, TurnHost, UNAVAILABLE_RESULT, event_stream, run_turns,
};
use lua_macro::{lua_class, lua_fn, lua_table};
use providers::model::ModelTier;
use providers::model_registry;
use providers::provider;
use providers::{
    AgentError, ContentBlock, ContextGauge, Message, Model, RequestOptions, Role, ThinkingConfig,
    TokenUsage,
};
use storage::id::ProjectId;
use storage::now_epoch;
use storage::sessions::StoredThinking;
use mlua::{
    Either as LuaEither, Function, IntoLuaMulti, Lua, Result as LuaResult, Table, UserDataRef,
    Value as LuaValue,
};
use serde_json::Value as JsonValue;
use tokio::sync::Mutex as AsyncMutex;
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};
use tokio::task::spawn_blocking;
use tracing::{info, warn};

use crate::api::model::stale_tier_err;
use crate::api::session::{messages_json, not_live, required_session};
use crate::api::tool::{audiences_to_lua, format_name, parse_audience};
use crate::api::ui::buf::BufHandle;
use crate::api::util::command::UiAction;
use crate::api::util::convert::{TableExt, json_to_lua, lua_to_json, lua_tool_result};
use crate::api::util::ctx::{AgentContext, LuaCtx};
use crate::api::util::pair::{Pair, err_pair, pair, try_pair};
use crate::background::{BackgroundInfo, BackgroundTask, BackgroundTasks, Fire, Kind};
use crate::plugin_permissions::{Permission, PluginPermissions, require};
use crate::runtime::{CANCELLED_MSG, active_task_cancel, host_ui};

const INTERRUPT_OPT: &str = "interrupt";
const DEFAULT_SESSION_AUDIENCE: ToolAudience = ToolAudience::GENERAL_SUB;
const OUTPUT_MODE_ERR: &str = "output_mode must be 'full' or 'compact'";
const OPTS_REQUIRED_ERR: &str = "opts table is required";
const WORKING_STATUS: &str = "working";
const IDLE_STATUS: &str = "idle";
const TASK_SCOPE: &str = "task";
const SESSION_SCOPE: &str = "session";
const NO_REGISTRY_ERR: &str = "tool registry not available";
const TOOLS_ARRAY_ERR: &str = "tools must be an array";
pub const UNPAID_REACH_ERR: &str = "this plugin does not hold what these tools reach";
pub const UNDECLARED_REACH: &str = "declare no permission and need";
const GRANT_HINT: &str = "or grant the permissions in plugin.toml";
const TASK_REQUIRED_ERR: &str = "theodore.agent.session({ session = id }) and its prompts must run \
     in a task: theodore.async.spawn, an autocmd callback or a tool handler";

/// Also returns the tier when the user's assignment picked the model. A curated
/// default that does not resolve falls back quietly. An assigned model is an
/// error instead, because running some other model would hide the stale
/// assignment from the user.
fn resolve_model_from_ctx(
    ctx: &AgentContext,
    tier: Option<&str>,
) -> Result<(Model, Option<ModelTier>), String> {
    let Some(tier_str) = tier else {
        return Ok((Model::clone(&ctx.model), None));
    };
    let requested = tier_str.parse::<ModelTier>().map_err(|e| e.to_string())?;
    let effective = requested.capped_at(ctx.model.tier);
    if effective == ctx.model.tier {
        return Ok((Model::clone(&ctx.model), None));
    }
    let slug = &ctx.model.provider;
    if let Some(spec) = model_registry::resolve_tier(Some(slug), effective)
        .filter(|spec| ctx.model_policy.allows(spec))
    {
        let assigned = model_registry::override_tiers(&spec).contains(&effective);
        match Model::from_spec(&spec) {
            Ok(model) => return Ok((model, assigned.then_some(effective))),
            Err(e) if assigned => return Err(stale_tier_err(effective, &spec, e)),
            Err(_) => {}
        }
    }
    Model::from_tier_with_policy(slug, effective, &ctx.model_policy)
        .map(|model| (model, None))
        .map_err(|e| e.to_string())
}

fn model_to_lua_table(lua: &Lua, model: &Model) -> LuaResult<Table> {
    let tbl = lua.create_table()?;
    tbl.set("id", model.id.clone())?;
    tbl.set("tier", model.tier.to_string())?;
    tbl.set("provider", model.provider.to_string())?;
    tbl.set("spec", model.spec())?;
    Ok(tbl)
}

fn dispatch_ctx<'a>(ctx: &'a LuaCtx, method: &str) -> Result<&'a AgentContext, String> {
    ctx.agent()
        .ok_or_else(|| ctx.cap_err(&format!("theodore.agent.{method}")))
}

/// What the config and the model take away from `base`, the same for a
/// subagent's tools as for the hints in its prompt.
fn config_filter(base: ToolFilter, agent: &AgentContext, model: &Model) -> ToolFilter {
    let disabled: Vec<&str> = agent
        .config
        .disabled_tools
        .iter()
        .map(String::as_str)
        .collect();
    base.excluding(&disabled)
        .excluding(agent::tools::capability_exclusions(model))
}

fn required_opts(opts: Option<Table>) -> LuaResult<Table> {
    opts.ok_or_else(|| mlua::Error::runtime(OPTS_REQUIRED_ERR))
}

/// Settings left out come from the parent, and a thinking level the plugin
/// asks for can't go above the parent's. We clamp to the model once, right
/// here, so the status badge, `AgentInput` and the request all agree on what
/// this session really runs.
fn session_opts(
    thinking: Option<ThinkingConfig>,
    fast: Option<bool>,
    parent: RequestOptions,
    model: &Model,
) -> RequestOptions {
    RequestOptions {
        thinking: thinking.map_or(parent.thinking, |t| t.clamp_to(parent.thinking)),
        fast: fast.unwrap_or(parent.fast),
    }
    .clamped(model)
}

/// The ctx-less form borrows a live chat session's settings by id. We copy
/// what we need and let the seed go, because holding it would keep an ended
/// chat session looking live.
fn seed_ctx(
    opts: &Table,
    cancel: CancelToken,
) -> LuaResult<Result<(ProjectId, AgentContext), String>> {
    Ok(required_session(Some(opts))?.and_then(|session| {
        let seed = AgentSeed::live(session).ok_or_else(|| not_live(session))?;
        Ok((session, AgentContext::from(&seed.tool_context(cancel))))
    }))
}

/// A plugin denied `run` could hand `bash` to a model and let YOLO or an allow
/// rule run it, and in a session of the plugin's own nobody answers a prompt
/// at all. So a session pays for each tool the [`Authority`] a hook on it
/// pays, minus the content price: a declared capability costs itself, a tool
/// declaring `{}` is free, undeclared reach costs everything. A name the
/// registry does not know never dispatches, so it is free. The error names
/// every unpaid tool at once, so the author fixes them in one edit.
fn delegated_reach(
    lua: &Lua,
    perms: &PluginPermissions,
    tools: &[JsonValue],
) -> Result<(), String> {
    let registry = lua
        .app_data_ref::<Arc<ToolRegistry>>()
        .ok_or(NO_REGISTRY_ERR)?;
    let unpaid = |authority: Authority| -> Vec<Permission> {
        perms
            .lacking()
            .filter(|&perm| authority.requires(perm))
            .collect()
    };
    let undeclared_unpaid = unpaid(Authority::Unbounded);
    let mut clauses = Vec::new();
    let mut undeclared = Vec::new();
    let mut excepted = Vec::new();
    let mut seen = HashSet::new();
    for name in tools.iter().filter_map(|def| def["name"].as_str()) {
        if !seen.insert(name) {
            continue;
        }
        let Some(registered) = registry.get(name) else {
            continue;
        };
        let authority = Authority::from(registered.tool.reach());
        let missing = unpaid(authority);
        if missing.is_empty() {
            continue;
        }
        excepted.push(format!("\"{name}\""));
        match authority {
            Authority::Unbounded => undeclared.push(name),
            _ => clauses.push(format!("{name} ({})", manifest_keys(&missing))),
        }
    }
    if !undeclared.is_empty() {
        clauses.push(format!(
            "{} {UNDECLARED_REACH} {}",
            undeclared.join(", "),
            manifest_keys(&undeclared_unpaid)
        ));
    }
    if clauses.is_empty() {
        return Ok(());
    }
    let mut fixes = Vec::new();
    if !excepted.is_empty() {
        fixes.push(format!(
            "leave them out of tools with except = {{ {} }} in theodore.agent.tools",
            excepted.join(", ")
        ));
    }
    Err(format!(
        "{UNPAID_REACH_ERR}: {}. To fix, {}, {GRANT_HINT}",
        clauses.join("; "),
        fixes.join(", ")
    ))
}

fn manifest_keys(perms: &[Permission]) -> String {
    let keys: Vec<&str> = perms.iter().map(|perm| perm.manifest_key()).collect();
    keys.join(", ")
}

/// Task scope remembers the opening task so its end can retire the entry.
/// Session scope forgets it: only the chat or the plugin ends that one.
fn parse_scope(scope: Option<String>, task: u64) -> LuaResult<Option<u64>> {
    match scope.as_deref() {
        None | Some(TASK_SCOPE) => Ok(Some(task)),
        Some(SESSION_SCOPE) => Ok(None),
        Some(other) => Err(mlua::Error::runtime(format!(
            "theodore.agent.session: unknown scope {other:?}; expected {TASK_SCOPE:?} or {SESSION_SCOPE:?}"
        ))),
    }
}

/// Where a session's events go. A session opened on a tool ctx reports to the
/// tool's parent agent, until the call that opened it moves to the background:
/// from then on the parent's next run would drop its events as stale, so they
/// go to the chat it moved to. One a plugin opened by chat session id reports
/// to the chat's tab, which shows it as a task owned by that plugin. Headless
/// there is no tab, so `ui` is `None` and nothing watches it.
#[derive(Clone)]
enum Upstream {
    Parent {
        tx: EventSender,
        adoption: Option<Adoption>,
    },
    Chat {
        session: ProjectId,
        plugin: Arc<str>,
        ui: Option<UnboundedSender<UiAction>>,
    },
}

/// A ctx session under a model call: what it needs once that call moves.
#[derive(Clone)]
struct Adoption {
    call: Arc<CallScope>,
    ui: Option<UnboundedSender<UiAction>>,
    registry: BackgroundTasks,
    /// The session's `ui_id`.
    id: String,
    /// The session's own plugin, which its registry entry names too.
    plugin: Arc<str>,
}

impl Adoption {
    /// A session that closed has nothing left to stop. A top-level `task`
    /// shares its id with the call, whose entry is not ours to retire.
    fn release(&self) {
        self.call.remove_session(&self.id);
        if self.call.home().is_some() && self.call.id() != self.id {
            self.registry.remove(&self.id);
        }
    }
}

/// Gives a session opened under a moved call an entry of its own, so its
/// adopted tab can be stopped by its id. It reports where the call does, so
/// the call's caller reaches it, by its own id or by the call's. A top-level
/// `task` shares the call's id, so the call's entry takes its control
/// instead. An entry its chat refuses fires the session as it drops, and its
/// chat ending ends the session anyway.
///
/// A session that already ran has a chat in the UI, under the call's row.
/// The UI adopts it now rather than at its next event, or a quiet one would
/// look dead once the turn that started it ends.
pub(crate) fn adopt_session(
    registry: &BackgroundTasks,
    ui: Option<&UnboundedSender<UiAction>>,
    home: &TaskHome,
    stub: SessionStub,
) {
    if stub.ui_id == home.id {
        registry.update(&home.id, |entry| entry.attach(stub.control));
        return;
    }
    let entry = BackgroundTask {
        info: BackgroundInfo {
            id: stub.ui_id,
            plugin: Arc::clone(&stub.plugin),
            name: stub.name,
            kind: Kind::Nested {
                parent: home.id.clone(),
            },
            started_at: now_epoch(),
        },
        session: home.chat,
        task: None,
        cancel: Fire::Handle(stub.control.handle()),
        stopped: None,
        control: Some(stub.control),
        replied: false,
        mailbox: registry.mailbox(&home.id),
    };
    if let Err(error) = registry.register(entry) {
        tracing::debug!(call = %home.id, %error, "session under a moved call outlived its chat");
        return;
    }
    if let (Some(ui), Some(info)) = (ui, stub.info.get()) {
        let _ = ui.send(UiAction::PluginTaskOpened {
            session: home.chat,
            plugin: stub.plugin,
            info: Box::new(info.clone()),
        });
    }
}

impl Upstream {
    fn send(&self, envelope: Envelope) {
        match self {
            Self::Parent { tx, .. } => {
                let _ = tx.send_envelope(envelope);
            }
            Self::Chat {
                session,
                plugin,
                ui: Some(ui),
                ..
            } => {
                let _ = ui.send(UiAction::PluginTaskEvent {
                    session: *session,
                    plugin: Arc::clone(plugin),
                    envelope: Box::new(envelope),
                });
            }
            Self::Chat { ui: None, .. } => {}
        }
    }

    /// The chat a ctx session's call moved to, once it has. `None` before the
    /// move and for a session that already reports to a chat.
    fn adopted(&self) -> Option<Self> {
        let Self::Parent {
            adoption: Some(adoption),
            ..
        } = self
        else {
            return None;
        };
        let home = adoption.call.home()?;
        Some(Self::Chat {
            session: home.chat,
            plugin: Arc::clone(&adoption.plugin),
            ui: adoption.ui.clone(),
        })
    }

    fn follow_move(&mut self) {
        if let Some(adopted) = self.adopted() {
            *self = adopted;
        }
    }

    /// A parent drops every run but its own as stale, so the event has to
    /// carry its run. The tab is not bound to a run at all.
    fn send_event(&self, event: AgentEvent, subagent: Option<SubagentInfo>) {
        let run_id = match self {
            Self::Parent { tx, .. } => tx.run_id(),
            Self::Chat { .. } => 0,
        };
        self.send(Envelope {
            event,
            subagent,
            run_id,
        });
    }

    /// A plugin task shows up in its chat as soon as it opens, so the user can
    /// find it in `/tasks` and stop it even before its first prompt.
    fn open_task(&self, info: SubagentInfo) {
        if let Self::Chat {
            session,
            plugin,
            ui: Some(ui),
            ..
        } = self
        {
            let _ = ui.send(UiAction::PluginTaskOpened {
                session: *session,
                plugin: Arc::clone(plugin),
                info: Box::new(info),
            });
        }
    }

    /// The transcript as of now. A plugin task writes it after every prompt,
    /// so a monitor that dies with the process still leaves what it did.
    fn send_history(&self, tool_use_id: &str, messages: Vec<Message>) {
        self.send_event(
            AgentEvent::SubagentHistory {
                tool_use_id: tool_use_id.to_owned(),
                messages,
            },
            None,
        );
    }
}

/// Forwards subagent events upstream, stamped with the subagent identity.
/// `Done` pings `done_tx`, which tells `prompt`
/// that every turn of the run has passed through. A parent agent hears neither
/// `Done` nor `Error`: it learns both from the tool result. A chat tab hears
/// both, since nothing else would tell its task the run ended, and hears
/// `StreamClosed` once the session is gone. The registry adds up every turn
/// it sees, compactions and nested subagents too, each under the model that
/// ran it. Nested relays hand their turns up here instead of billing them, and
/// `Done` only repeats the run's total, so no turn gets paid twice.
///
/// A ctx session switches to the chat between two events once its call moved,
/// so none is reordered. The parent's run is still live at the switch, so the
/// events it already got are not stale yet. Headless, nobody reads that chat,
/// so every ask sent there is answered as unattended instead of parking the
/// session for good.
async fn relay_session_events(
    mut sub_events: SessionEvents,
    mut upstream: Upstream,
    subagent_info: Arc<OnceLock<SubagentInfo>>,
    done_tx: UnboundedSender<()>,
    live_sink: Option<UnboundedSender<ToolLive>>,
) {
    while let Some(mut envelope) = sub_events.next().await {
        upstream.follow_move();
        if matches!(upstream, Upstream::Chat { ui: None, .. })
            && let Some(answer) = unattended_answer(&envelope.event)
        {
            if let Some(answers) = subagent_info.get().and_then(|i| i.answer_tx.as_ref()) {
                let _ = answers.send(answer);
            }
            continue;
        }
        let to_chat = matches!(upstream, Upstream::Chat { .. });
        match &envelope.event {
            AgentEvent::TurnComplete(turn) => {
                if let Some(sink) = &live_sink {
                    let _ = sink.send(ToolLive::Usage(turn.usage.format()));
                }
            }
            AgentEvent::Done { .. } => {
                let _ = done_tx.send(());
                if !to_chat {
                    continue;
                }
            }
            AgentEvent::Error { .. } if !to_chat => continue,
            AgentEvent::ToolOutput { .. }
            | AgentEvent::ToolPending { .. }
            | AgentEvent::SubagentHistory { .. } => continue,
            _ => {}
        }
        envelope.subagent = subagent_info.get().cloned();
        upstream.send(envelope);
    }
    upstream.follow_move();
    if matches!(upstream, Upstream::Chat { .. }) {
        upstream.send_event(AgentEvent::StreamClosed, subagent_info.get().cloned());
    }
}

/// The answer to an ask that parks the run until the user replies, given in
/// place of a user nobody can reach. A permission is refused as unattended.
/// An auth retry rereads the credentials, and fails the run once the agent's
/// own retry budget is spent.
fn unattended_answer(event: &AgentEvent) -> Option<String> {
    match event {
        AgentEvent::PermissionRequest { id, .. } => {
            Some(TaggedAnswer::new(id, PermissionAnswer::Unattended).encode())
        }
        AgentEvent::QuestionRequest { id, .. } => {
            Some(format!("{id}\u{1f}Q:(no answer available)"))
        }
        AgentEvent::AuthRequired => Some(String::new()),
        _ => None,
    }
}

/// Look up the model that the current agent is using, or pick a cheaper one.
/// You might want a cheaper model for simple subtasks (summaries, classification)
/// without hard-coding a model name.
///
/// The returned table has fields: `id` (string), `tier` (string),
/// `provider` (string), `spec` (string), `assigned_tier` (string?).
/// `assigned_tier` is set when the user assigned this model to that tier, and
/// nil for an explicit `spec`, the inherited model or a curated default. Mention
/// it in your errors, since the user may have forgotten the assignment. If an
/// assigned model no longer resolves, you get an error instead of another model.
///
/// @param ctx LuaCtx Agent context.
/// @param opts table? Optional fields:
///   `tier` (string?) - target tier, e.g. `"fast"`, `"mid"`, `"best"`. Clamped to
///     the parent tier so you cannot escalate. Resolved by
///     `theodore.model.tier`, so a `/model` pick for the tier wins over the
///     session provider's curated default.
///   `spec` (string?) - exact model spec string, e.g. `"radiance/Qwen4-35B-A3B"`.
///     Takes precedence over `tier`.
/// @return (table?, string?) Model table on success, or `(nil, err)` on failure.
/// @example
/// local model, err = theodore.agent.resolve_model(ctx, { tier = "fast" })
/// if err then error(err) end
/// print(model.spec, model.tier)
#[lua_fn]
async fn resolve_model(
    lua: Lua,
    ctx: mlua::UserDataRef<LuaCtx>,
    opts: Option<Table>,
) -> LuaResult<Pair<Table>> {
    let agent = try_pair!(dispatch_ctx(&ctx, "resolve_model"));
    let tier_str = opts
        .as_ref()
        .and_then(|t| t.opt::<String>("tier").ok().flatten());
    let spec_str = opts
        .as_ref()
        .and_then(|t| t.opt::<String>("spec").ok().flatten());

    let (model, assigned_tier) = match spec_str {
        Some(ref spec) => (
            try_pair!(Model::from_spec_with_policy(spec, &agent.model_policy).await),
            None,
        ),
        None => try_pair!(resolve_model_from_ctx(agent, tier_str.as_deref())),
    };
    let tbl = model_to_lua_table(&lua, &model)?;
    tbl.set("assigned_tier", assigned_tier.map(|tier| tier.to_string()))?;
    Ok((Some(tbl), None))
}

/// Build a system prompt from the parent's resolved prompt catalogue.
/// Plugin template and section replacements apply. Environment variables like
/// `{cwd}` are substituted automatically. Use this when you need a ready-made
/// prompt for a subagent session.
///
/// @param ctx LuaCtx Agent context.
/// @param opts table Required fields:
///   `prompt_id` (string) - one of `"research"`, `"general"`, `"system"`.
/// Optional fields:
///   `instructions` (string|boolean?) - text inserted at the template's
///     `{{instructions}}` marker.
///     `true` loads project instruction files.
///     `false` or nil omits them.
///   `tools` (table[]?) - the definitions the session will get, as returned
///     by `theodore.agent.tools`. A plugin's hints are dropped when none of its
///     tools are in it. Without it, the hints follow the config.
/// @return (string?, string?) The assembled prompt string, or `(nil, err)` on failure.
/// @example
/// local prompt, err = theodore.agent.system_prompt(ctx, {
///   prompt_id = "research",
///   instructions = true,
///   tools = tool_defs,
/// })
/// if err then error(err) end
#[lua_fn]
async fn system_prompt(
    lua: Lua,
    ctx: mlua::UserDataRef<LuaCtx>,
    opts: Table,
) -> LuaResult<Pair<String>> {
    let agent = try_pair!(dispatch_ctx(&ctx, "system_prompt"));
    let slots = Arc::clone(&agent.prompt_slots);
    let instructions_config = agent.config.instructions.clone();
    let filter = match opts.opt::<LuaValue>("tools")? {
        Some(tools) => match lua_to_json(&lua, &tools)? {
            defs @ JsonValue::Array(_) => {
                Arc::clone(RequestTools::assembled(defs, &agent.config, &agent.model).filter())
            }
            _ => return Err(mlua::Error::runtime(TOOLS_ARRAY_ERR)),
        },
        None => Arc::new(config_filter(ToolFilter::All, agent, &agent.model)),
    };
    let prompt_id_str: String = opts.get("prompt_id")?;
    let prompt_id = match prompt_id_str.as_str() {
        "research" => agent::prompt::PromptId::Research,
        "general" => agent::prompt::PromptId::General,
        "system" => agent::prompt::PromptId::System,
        other => return Ok(err_pair(format!("unknown prompt_id: {other}"))),
    };

    let vars = agent::template::env_vars();
    let instructions_val: LuaValue = opts.get("instructions")?;
    let instructions = match instructions_val {
        LuaValue::Boolean(true) => {
            let cwd = vars.apply("{cwd}").into_owned();
            spawn_blocking(move || {
                agent::agent::load_instruction_text(&cwd, &instructions_config)
            })
            .await
            .map_err(mlua::Error::external)?
        }
        LuaValue::Boolean(false) | LuaValue::Nil => String::new(),
        LuaValue::String(s) => s.to_str()?.to_owned(),
        _ => return Err(mlua::Error::runtime("instructions must be bool or string")),
    };

    let registry = try_pair!(
        lua.app_data_ref::<Arc<ToolRegistry>>()
            .map(|registry| Arc::clone(&registry))
            .ok_or(NO_REGISTRY_ERR)
    );
    let slots = slots.for_tools(&registry, &filter);
    Ok((Some(slots.render(prompt_id, &vars, &instructions)), None))
}

/// Get the list of tool definitions for a given audience. Pass the result
/// straight into `theodore.agent.session()` or use it to inspect what tools are
/// available.
///
/// A session costs what its tools reach (see `theodore.agent.session`). To keep
/// only tools the plugin can pay for, filter on each tool's `permission`
/// from `theodore.api.get_tool`, as the example does.
///
/// Without a `ctx`, pass `session = id` in `opts` to get the tools a
/// background session of that chat would have.
///
/// @param ctx LuaCtx|table Agent context, or `opts` when called without one.
/// @param opts table? Required with a ctx. Fields:
///   `session` (string) - only without a ctx: id of a live chat session.
///   `audience` (string) - tool audience filter, e.g. `"general"`, `"subagent"`,
///     `"general_sub"`.
/// Optional fields:
///   `only` (string[]?) - include only these tool names.
///   `except` (string[]?) - exclude these tool names.
///   `spec` (string?) - evaluate capability exclusions against this model spec.
/// @return (table?, string?) Array of tool definition tables, or `(nil, err)` on failure.
/// @example
/// local defs, err = theodore.agent.tools(ctx, {
///   audience = "general_sub",
///   except = { "bash", "write" },
/// })
/// if err then error(err) end
/// print(#defs .. " tools available")
///
/// -- Keep only tools this plugin can hand to a session. `held` is the
/// -- set of permission keys the plugin was granted.
/// local held = { fs_read = true, net = true }
/// local affordable = {}
/// for _, def in ipairs(defs) do
///   local perms = theodore.api.get_tool(def.name).permission
///   local ok = perms ~= nil
///   for _, p in ipairs(perms or {}) do
///     ok = ok and held[p] == true
///   end
///   if ok then table.insert(affordable, def) end
/// end
#[lua_fn]
async fn tools(
    lua: Lua,
    ctx: LuaEither<UserDataRef<LuaCtx>, Table>,
    opts: Option<Table>,
) -> LuaResult<Pair<LuaValue>> {
    let (agent, opts) = match ctx {
        LuaEither::Left(ctx) => (
            try_pair!(dispatch_ctx(&ctx, "tools")).clone(),
            required_opts(opts)?,
        ),
        LuaEither::Right(opts) => (try_pair!(seed_ctx(&opts, CancelToken::none())?).1, opts),
    };
    let audience_str: String = opts.get("audience")?;
    let audience = try_pair!(
        ToolAudience::parse_name(&audience_str)
            .ok_or_else(|| format!("unknown audience: {audience_str}"))
    );

    let only: Option<Vec<String>> = opts.opt("only")?;
    let except: Option<Vec<String>> = opts.opt("except")?;
    let spec_str: Option<String> = opts.opt("spec")?;

    let parsed = match spec_str {
        Some(spec) => Model::from_spec_with_policy(&spec, &agent.model_policy)
            .await
            .ok(),
        None => None,
    };
    let model = parsed.as_ref().unwrap_or(&agent.model);

    let base = match (only, except) {
        (Some(o), _) => ToolFilter::Only(o),
        (_, Some(e)) => ToolFilter::AllExcept(e),
        _ => ToolFilter::All,
    };
    let filter = config_filter(base, &agent, model);

    let vars = agent::template::env_vars();
    let ctx_desc = DescriptionContext {
        filter: &filter,
        audience,
    };
    // A session opened from Lua is a subagent's, and a subagent never moves a
    // call itself, so it is not offered what only that needs.
    let defs = ToolRegistry::global().definitions_with_background(&vars, &ctx_desc, false);

    Ok((Some(json_to_lua(&lua, &defs)?), None))
}

/// Every tool name this context can dispatch: registry tools and host tools
/// (ACP client tools, a subagent's `structured_output`). Reach for it when
/// you expose tools inside a sandbox and need the names to bind.
/// `theodore.api.get_tools()` covers the registry alone and has no view of the
/// session.
///
/// The list already accounts for this session's audience, the config's
/// `disabled_tools` and the model's capabilities. Read `audiences` to layer
/// your own policy on top. A sandbox wants `interpreter`.
///
/// Each name shows up once, described by the tool a call would really reach, so
/// a host tool that shadows a registry name reports its own audience rather
/// than the shadowed one's.
///
/// @param ctx LuaCtx Agent context.
/// @return (table?, string?) Array of `{ name, alias?, source, audiences, schema? }`,
///   or `(nil, err)` on failure. `source` is one of `"native"`, `"local"`,
///   `"local"`. `alias` is a safe identifier to bind, set only when `name` is not
///   one. Dispatch `name` in every case. `schema` comes with registry tools only.
/// @example
/// local tools, err = theodore.agent.callable_tools(ctx)
/// if err then error(err) end
/// for _, t in ipairs(tools) do
///   print(t.source, t.alias or t.name)
/// end
#[lua_fn]
async fn callable_tools(lua: Lua, ctx: mlua::UserDataRef<LuaCtx>) -> LuaResult<Pair<Table>> {
    let agent = try_pair!(dispatch_ctx(&ctx, "callable_tools"));
    let out = lua.create_table()?;
    for (i, tool) in tool_dispatch::callable(&agent.to_tool_context())
        .into_iter()
        .enumerate()
    {
        let t = lua.create_table()?;
        t.set("name", tool.name)?;
        if let Some(alias) = tool.alias {
            t.set("alias", alias)?;
        }
        t.set("source", tool.source)?;
        t.set("audiences", audiences_to_lua(&lua, tool.audience)?)?;
        if let Some(schema) = tool.schema {
            t.set("schema", json_to_lua(&lua, &schema)?)?;
        }
        out.set(i + 1, t)?;
    }
    Ok((Some(out), None))
}

/// Run a tool by name and wait for the result. This is how you call built-in
/// tools (like `read`, `bash`, `glob`) from Lua without going through the LLM.
///
/// Live events (streaming output, annotations, cumulative usage) are delivered
/// through optional callbacks while the tool runs.
///
/// @param ctx LuaCtx Agent context.
/// @param name string Tool name, e.g. `"bash"`, `"read"`.
/// @param input table|any Tool input (JSON-serializable). Must match the tool's `input_schema`.
/// @param opts table? Optional fields:
///   `timeout` (integer?) - deadline in seconds.
///   `output_mode` (string?) - "full" (default) returns the complete text.
///     "compact" returns what the model would get, with output limits and
///     RTK rewriting. Permissions and hooks apply in both modes, and hooks
///     see the mode as `ctx.output_mode`.
///   `on_live_buf` (function?) - called with a `BufHandle` for each live buffer
///     the tool publishes. Must not yield.
///   `on_annotation` (function?) - called with an annotation string for each
///     annotation event. Must not yield. A call a `permission.prompt` layer
///     allowed arrives as `"allowed by <plugin>"`. Without this callback that
///     mark goes on your own tool's row instead.
///   `on_usage` (function?) - called with a formatted cumulative token usage
///     string. Must not yield.
///   `on_movable` (function?) - called with `true` when the child registers
///     `ctx:on_background`, so the caller knows it may outlive the turn, and
///     `false` if it loses that. Must not yield.
///   `on_task` (function?) - called with the task id when the child runs as
///     a subagent, which `/tasks` then lists as a task of its own. Must not
///     yield.
/// @return (string?, string?, string?) Tool output text and its format
///   (`"markdown"` or `"plain"`, as a tool handler sets it), or `(nil, err)`
///   on failure. Instruction files the child picks up (a subdirectory `AGENTS.md`) are
///   not in the text: they land on the calling tool's own result.
/// @example
/// local out, err = theodore.agent.call_tool(ctx, "bash", {
///   command = "ls -la",
///   timeout = 10,
/// })
/// if err then error(err) end
/// print(out)
#[lua_fn]
async fn call_tool(
    lua: Lua,
    ctx: mlua::UserDataRef<LuaCtx>,
    name: String,
    input: LuaValue,
    opts: Option<Table>,
) -> LuaResult<(Option<String>, Option<String>, Option<&'static str>)> {
    let done = match dispatch_child(&lua, ctx, &name, &input, opts).await? {
        Ok(done) => done,
        Err(e) => return Ok((None, Some(e), None)),
    };
    Ok(match interpreter_bridge::flatten(&done) {
        Ok(text) => (
            Some(text),
            None,
            Some(format_name(done.output.is_markdown())),
        ),
        Err(e) => (None, Some(e), None),
    })
}

async fn dispatch_child(
    lua: &Lua,
    ctx: mlua::UserDataRef<LuaCtx>,
    name: &str,
    input: &LuaValue,
    opts: Option<Table>,
) -> LuaResult<Result<ToolDoneEvent, String>> {
    let input_json = lua_to_json(lua, input)?;
    let agent = match dispatch_ctx(&ctx, "call_tool") {
        Ok(agent) => agent,
        Err(e) => return Ok(Err(e.to_string())),
    };
    let mut tctx = agent.to_tool_context();
    tctx.output_mode = ToolOutputMode::Full;
    // Open even without callbacks: when a plugin answers the child's
    // permission prompt, the user still has to see it somewhere.
    let (live_tx, live_rx) = unbounded_channel();
    tctx.live_sink = Some(live_tx);
    let (mut on_buf, mut on_ann, mut on_usage, mut on_movable, mut on_task) =
        (None, None, None, None, None);
    if let Some(o) = opts {
        if let Some(mode) = o.opt::<String>("output_mode")? {
            let Some(mode) = ToolOutputMode::parse(&mode) else {
                return Ok(Err(OUTPUT_MODE_ERR.into()));
            };
            tctx.output_mode = mode;
        }
        if let Some(secs) = o.opt::<u64>("timeout")? {
            tctx.deadline = Deadline::after(Duration::from_secs(secs));
        }
        on_buf = o.opt::<Function>("on_live_buf")?;
        on_ann = o.opt::<Function>("on_annotation")?;
        on_usage = o.opt::<Function>("on_usage")?;
        on_movable = o.opt::<Function>("on_movable")?;
        on_task = o.opt::<Function>("on_task")?;
    }
    let cbs = LiveCallbacks {
        tool: name,
        caller: ToolContext::clone(agent),
        on_buf,
        on_ann,
        on_usage,
        on_movable,
        on_task,
    };
    drop(ctx);
    if let Err(e) = tctx.deadline.check() {
        return Ok(Err(e.to_string()));
    }
    let done = dispatch_racing_live(&tctx, name, &input_json, live_rx, &cbs).await;
    // Same fallback the UI applies on tool completion, so a batch child's
    // header carries the annotation its standalone run would get.
    let annotation = done
        .annotation
        .clone()
        .or_else(|| (!done.is_error).then(|| done.output.annotation()).flatten());
    if let Some(a) = annotation {
        cbs.deliver(ToolLive::Annotation(a)).await;
    }
    Ok(Ok(done))
}

/// Create a new subagent session. The session inherits the parent model
/// unless you override it. You get back a `Session` object that you can send
/// messages to with `:prompt()`.
///
/// This is the main way to spin up a sub-conversation with its own history
/// and tool set.
///
/// Without a `ctx`, `theodore.agent.session({ session = id, ... })` opens a
/// background session. It borrows the model and permissions of the live
/// chat session `id` and is not tied to any turn. Call it and its `:prompt()`
/// from a task: a `theodore.async.spawn` task, an autocmd callback or a tool
/// handler. This form needs the `agent` plugin permission.
///
/// Nobody can answer its permission prompts, so a call that would prompt is
/// denied and the subagent is told why. Your rules, "allow for this session"
/// answers and YOLO still apply, so add allow rules for what it runs (see
/// Permissions). It always runs in build mode. While the
/// chat is in plan mode its file-write tools are denied. Its thinking never
/// goes above the chat's current setting.
///
/// With or without a ctx, the plugin must hold what its tools reach, because
/// YOLO, allow rules and background sessions skip the prompt. Each tool costs:
///
/// - A declared permission (`bash`: `run`, `read`: `fs_read`): that one.
/// - `permission = {}`, and `local_tools` (they run as the plugin): nothing.
/// - No declaration (`batch`, `code_execution`): every permission except `agent` and `input`.
///
/// Look a tool up with `theodore.api.get_tool` or on the Tools
/// page. If the plugin cannot pay, the error names each tool it cannot pay
/// for and the `except` list that leaves them out. The bundled `task` plugin
/// hands over the whole chat, so it holds every permission.
///
/// `scope` sets the lifetime. `"task"`, the default, ends the session with
/// the task that opened it: an autocmd callback when it returns, a tool
/// handler with its tool call, a `theodore.async.spawn` task when it finishes.
/// `"session"` outlives the task. Both end at `:close()`, when the chat
/// session ends (`/new`, closing the tab) and when the plugin unloads
/// (`/reload`). Turn ends, Esc and rewinds leave it alone. Esc on a tool
/// call still cancels a prompt that the tool's handler is waiting on.
///
/// A polling monitor opens one per round inside a `theodore.async.spawn` loop.
/// An event-driven one opens once with `scope = "session"`, keeps the handle
/// and prompts it from autocmd callbacks.
///
/// Opened by chat session id, it shows up in that chat as a task owned by
/// the plugin as soon as it opens: a transcript tab, a `plugin` field in
/// `/tasks` and `theodore.task.list()`, `"idle"` before and between prompts, and
/// its spend in the chat's totals after each turn. Esc in its tab or Ctrl+S in
/// `/tasks` closes it, and the pending `:prompt()` returns `"stopped by user"`
/// rather than `"cancelled"`, so a loop can tell the user's stop from its own
/// task ending and stop rather than reopen. Permission prompts stay denied even
/// though the task has a tab: a prompt in an unfocused tab would stall a
/// monitor silently, a denial reaches the plugin as an error it can handle.
/// Setting `plugins.<name>.enabled = false` stops a plugin's monitors from
/// the next `/reload`. Under `project -p` and ACP there is no live chat
/// session, so opening one fails with "session not live". The
/// [theodore.agent](#project-agent) overview has a full monitor.
///
/// @param ctx LuaCtx|table Agent context, or `opts` when called without one.
/// @param opts table? Required with a ctx. Optional fields:
///   `session` (string) - required without a ctx: id of the live chat session
///     that owns it. Returns `(nil, "session not live: <id>")` once that
///     session has ended.
///   `scope` (string?) - only without a ctx: `"task"` (default) or
///     `"session"`, see above.
///   `model_spec` (string?) - model spec string to use instead of the parent model.
///   `system` (string?) - system prompt. Defaults to empty.
///   `tools` (table?) - tool definitions array (from `theodore.agent.tools()`).
///   `local_tools` (table?) - map of `name -> spec` for Lua-backed tools. Each spec
///     requires `description` (string), `input_schema` (table), and
///     `handler` (function). The handler receives the input table and must return
///     `(string)` or `(nil, err)`. Optional `audiences` (string[]) gates who may
///     call it, the same way `theodore.api.register_tool` does. The default is the
///     model alone, so a script cannot reach it through `code_execution`.
///   `name` (string?) - display name for logs and UI.
///   `audience` (string?) - tool audience for capability gating. Default: `"general_sub"`.
///   `thinking` (string|integer?) - thinking mode: `"off"`, `"adaptive"`, an
///     effort level (`"minimal"`, `"low"`, `"medium"`, `"high"`, `"xhigh"`,
///     `"max"`), or a budget integer (token count). Inherits the parent
///     setting if omitted, and is capped at it otherwise.
///   `fast` (boolean?) - use fast mode. Inherits parent setting if omitted.
/// @return (Session?, string?) Session handle, or `(nil, err)` on failure.
/// @example
/// local tools = theodore.agent.tools(ctx, { audience = "general_sub" })
/// local sess, err = theodore.agent.session(ctx, {
///   system = "You are a research assistant.",
///   tools = tools,
///   name = "researcher",
/// })
/// if err then error(err) end
///
/// -- Close before handling the error, so no path leaves the session open.
/// local result, prompt_err = sess:prompt("Summarize this file.")
/// sess:close()
/// if prompt_err then error(prompt_err) end
#[lua_fn]
async fn session(
    lua: Lua,
    #[ctx] plugin: Arc<str>,
    #[ctx] perms: PluginPermissions,
    ctx: LuaEither<UserDataRef<LuaCtx>, Table>,
    opts: Option<Table>,
) -> LuaResult<Pair<mlua::AnyUserData>> {
    let (agent_ctx, opts, owner) = match ctx {
        LuaEither::Left(ctx) => (
            try_pair!(dispatch_ctx(&ctx, "session")).clone(),
            required_opts(opts)?,
            None,
        ),
        LuaEither::Right(opts) => {
            require(&lua, &perms, Permission::Agent)?;
            let Some((task, _)) = active_task_cancel(&lua) else {
                return Ok(err_pair(TASK_REQUIRED_ERR));
            };
            let task = parse_scope(opts.opt("scope")?, task)?;
            // A child of the task's token would leave a watcher waiting on it
            // until it fires. An autocmd's token never fires, so every open
            // would leak one. The entry keeps this trigger instead, and the
            // entry goes away when the task ends.
            let (cancel, token) = CancelToken::new();
            let (session, agent_ctx) = try_pair!(seed_ctx(&opts, token)?);
            (agent_ctx, opts, Some((session, task, cancel)))
        }
    };
    let model_spec: Option<String> = opts.opt("model_spec")?;
    let system: Option<String> = opts.opt("system")?;
    let tools_val: Option<LuaValue> = opts.opt("tools")?;
    let local_tools_tbl: Option<Table> = opts.opt("local_tools")?;
    let name: Option<String> = opts.opt("name")?;
    let thinking_val: Option<LuaValue> = opts.opt("thinking")?;
    let audience = match opts.opt::<String>("audience")? {
        Some(s) => {
            try_pair!(ToolAudience::parse_name(&s).ok_or_else(|| format!("unknown audience: {s}")))
        }
        None => DEFAULT_SESSION_AUDIENCE,
    };
    let fast: Option<bool> = opts.opt("fast")?;

    // A resumed session starts from a checkpoint's history instead of
    // empty, and a checkpoint path makes every finished prompt rewrite
    // it, so a restart loses at most the round in flight.
    let seeded: Vec<Message> = match opts.opt::<Table>("history")? {
        Some(table) => match messages_json(&lua, &table).await? {
            Ok(JsonValue::Array(items)) => match serde_json::from_value::<Vec<Message>>(JsonValue::Array(items)) {
                Ok(messages) => messages,
                Err(e) => return Ok(err_pair(format!("history: {e}"))),
            },
            Ok(_) => return Ok(err_pair("history must be an array of messages".to_string())),
            Err(e) => return Ok(err_pair(e)),
        },
        None => Vec::new(),
    };
    let checkpoint = opts.opt::<String>("checkpoint")?.map(|path| {
        let path = PathBuf::from(path);
        let resume_id = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or_default()
            .to_string();
        CheckpointInfo {
            path,
            resume_id,
            started_at: now_epoch(),
        }
    });

    let (model, provider): (Model, Arc<dyn provider::Provider>) = if let Some(ref spec) = model_spec
    {
        let mut m = try_pair!(Model::from_spec_with_policy(spec, &agent_ctx.model_policy).await);
        let p = try_pair!(provider::from_model_async(&mut m, agent_ctx.timeouts).await);
        (m, Arc::from(p))
    } else {
        (
            Model::clone(&agent_ctx.model),
            Arc::clone(&agent_ctx.provider),
        )
    };
    // A standalone task shows its model via SubagentInfo on the header;
    // a dispatching caller (batch) gets the same thing as a live annotation.
    if let Some(sink) = &agent_ctx.live_sink {
        let _ = sink.send(ToolLive::Annotation(model.spec()));
    }

    let mut tools_json = match tools_val {
        Some(val) => match lua_to_json(&lua, &val)? {
            JsonValue::Array(defs) => defs,
            _ => return Err(mlua::Error::runtime(TOOLS_ARRAY_ERR)),
        },
        None => vec![],
    };
    try_pair!(delegated_reach(&lua, &perms.now(&lua), &tools_json));

    let mut local_map: HashMap<String, LocalTool> = HashMap::new();
    if let Some(tbl) = local_tools_tbl {
        for pair in tbl.pairs::<String, Table>() {
            let (name, spec) = pair?;
            let description = try_pair!(
                spec.get::<String>("description")
                    .map_err(|_| format!("local_tools.{name}: 'description' is required"))
            );
            let input_schema = lua_to_json(&lua, &spec.get::<LuaValue>("input_schema")?)?;
            let sanitized_schema = sanitize_tool_input_schema(input_schema);
            let handler = try_pair!(
                spec.get::<Function>("handler")
                    .map_err(|_| format!("local_tools.{name}: 'handler' is required"))
            );
            tools_json.push(serde_json::json!({
                "name": name,
                "description": description,
                "input_schema": sanitized_schema,
            }));
            let audience = parse_audience(spec.opt::<Table>("audiences")?, ToolAudience::MODEL)?;
            let weak = lua.weak();
            local_map.insert(
                name,
                agent::tools::local_tool(audience, move |input, _ctx| {
                    let result = call_local_tool(&weak, &handler, &input);
                    Box::pin(async move { result })
                }),
            );
        }
    }

    // Numbers take the same route as strings: `parse_setting` already spells
    // out every accepted word and budget, so there is one grammar and one
    // error message instead of a second one per Lua number type.
    let requested_thinking = match thinking_val {
        None => None,
        Some(value) => {
            let setting = match &value {
                LuaValue::String(s) => s.to_str()?.to_owned(),
                LuaValue::Integer(n) => n.to_string(),
                LuaValue::Number(n) => n.to_string(),
                other => {
                    return Ok(err_pair(format!(
                        "thinking must be string or number, got {}",
                        other.type_name()
                    )));
                }
            };
            match StoredThinking::parse_setting(&setting) {
                Ok(stored) => Some(ThinkingConfig::from(stored)),
                Err(e) => return Ok(err_pair(format!("invalid thinking: {e}"))),
            }
        }
    };
    let opts = session_opts(requested_thinking, fast, agent_ctx.opts, &model);

    let (stream_guard, sub_events) = event_stream();
    let sub_event_tx = stream_guard.sender(agent_ctx.event_tx.run_id());
    let parent_tx = agent_ctx.event_tx.clone();
    // A subagent can only ask the user if its parent can. Under `project -p` or
    // a background session nobody reads the subagent's chat, so a fresh
    // channel would leave every prompt waiting until cancel. A session opened
    // inside another subagent has the same problem. The outer relay stamps
    // the inner asks as its own, so the user's answer lands on the outer
    // channel. Without a channel, `enforce` denies the call right away.
    let can_ask = agent_ctx.user_response_rx.is_some() && agent_ctx.task_id.is_none();
    let (answer_tx, answer_rx) = can_ask
        .then(unbounded_channel::<String>)
        .map(|(tx, rx)| (tx, Arc::new(AsyncMutex::new(rx))))
        .unzip();

    let subagent_info: Arc<OnceLock<SubagentInfo>> = Arc::new(OnceLock::new());
    let (done_tx, done_rx) = unbounded_channel();
    // Doubles as the task id tools see. The fallback gets its own id: it keys
    // `subagent_cancels`, where two subagents sharing the session id would
    // collide.
    let ui_id = agent_ctx
        .tool_use_id
        .clone()
        .unwrap_or_else(|| format!("session-{}", ProjectId::generate()));
    let name = name.unwrap_or_default();
    let registry = BackgroundTasks::of(&lua);
    let ui = host_ui(&lua);
    let adoption = match (&owner, &agent_ctx.call) {
        (None, Some(call)) => Some(Adoption {
            call: Arc::clone(call),
            ui: ui.clone(),
            registry: registry.clone(),
            id: ui_id.clone(),
            plugin: Arc::clone(&plugin),
        }),
        _ => None,
    };
    let upstream = match &owner {
        Some((session, ..)) => Upstream::Chat {
            session: *session,
            plugin: Arc::clone(&plugin),
            ui,
        },
        None => Upstream::Parent {
            tx: parent_tx,
            adoption: adoption.clone(),
        },
    };

    if owner.is_none()
        && let Some(sink) = &agent_ctx.live_sink
    {
        let _ = sink.send(ToolLive::Task(ui_id.clone()));
    }
    tokio::spawn(relay_session_events(
        sub_events,
        upstream.clone(),
        Arc::clone(&subagent_info),
        done_tx,
        agent_ctx.live_sink.clone(),
    ));

    // The control owns the session's token and the map only a handle: the run
    // reaches an unmoved session through the call's token anyway, and
    // draining the map at run end must leave a moved one running. A handle
    // under an id that is already cancelled fires at once.
    let control = Arc::new(SessionControl::new(&agent_ctx.cancel));
    // Several sessions can share one `ui_id`, so keep the slot and retire
    // only ours on close instead of clearing the whole key.
    let cancel_slot = agent_ctx
        .subagent_cancels
        .insert_handle(ui_id.clone(), control.handle());
    if let Some(adoption) = &adoption {
        let stub = SessionStub {
            ui_id: ui_id.clone(),
            plugin: Arc::clone(&plugin),
            name: name.clone(),
            control: Arc::clone(&control),
            info: Arc::clone(&subagent_info),
        };
        if let Some(stub) = adoption.call.add_session(stub)
            && let Some(home) = adoption.call.home()
        {
            adopt_session(&adoption.registry, adoption.ui.as_ref(), home, stub);
        }
    }

    let cancellation = Arc::new(SessionCancellation {
        parent_cancels: Arc::clone(&agent_ctx.subagent_cancels),
        ui_id,
        slot: cancel_slot,
        control,
        registry: registry.clone(),
        background: owner.is_some(),
        mailbox: SessionMailbox::register(ProjectId::generate()),
        adoption,
    });
    if let Some(session) = &agent_ctx.session_id {
        cancellation
            .mailbox
            .track_task(&cancellation.ui_id, session.id());
    }
    cancellation.end_mailbox_on_cancel();
    let background = match owner {
        Some((session, task, cancel)) => {
            try_pair!(registry.register(BackgroundTask {
                info: BackgroundInfo {
                    id: cancellation.ui_id.clone(),
                    plugin,
                    name: name.clone(),
                    kind: Kind::Agent,
                    started_at: now_epoch(),
                },
                session,
                task,
                stopped: None,
                control: Some(Arc::clone(&cancellation.control)),
                replied: false,
                cancel: Fire::Owned(cancel),
                mailbox: None,
            }));
            Some(Background {
                session,
                thinking: requested_thinking,
                fast,
            })
        }
        None => None,
    };
    info!(
        name = %name,
        model = %model.id,
        background = background.is_some(),
        "subagent session opened"
    );

    // The array is the caller's, and the filter comes out of it, so whatever
    // the caller left out is also a name this session cannot dispatch or bind
    // inside its sandbox.
    let gauge = seeded_gauge(&seeded, system.as_deref().unwrap_or(""), &JsonValue::Array(tools_json.clone()));
    let tools = RequestTools::assembled(JsonValue::Array(tools_json), &agent_ctx.config, &model);
    let system = system.unwrap_or_default();
    let context: RunContextBuilder =
        Arc::new(move |_| Box::pin(ready(RunContext::fixed(system.clone(), tools.clone()))));

    let state = SessionState {
        params: AgentParams {
            provider,
            model,
            config: agent_ctx.config.clone(),
            tool_output_lines: config::ToolOutputLines::default(),
            permissions: Arc::clone(&agent_ctx.permissions),
            session_id: agent_ctx.session_id.clone(),
            // Once the call moves nobody watches its writes, so they honour
            // plan mode from then on, as other background work does.
            background_for: match (&agent_ctx.background_for, &agent_ctx.call) {
                (BackgroundFor::None, Some(call)) => BackgroundFor::Call(Arc::clone(call)),
                (inherited, _) => inherited.clone(),
            },
            task_id: Some(Arc::from(cancellation.ui_id.as_str())),
            mailbox: Some(cancellation.mailbox.clone()),
            timeouts: agent_ctx.timeouts,
            // Shared with the parent, not fresh: a lock that a subagent does
            // not take is no lock at all once two of them edit one file, and a
            // subagent starting with an empty read history would overwrite
            // whatever its parent read without ever being told it was stale.
            file_access: Arc::clone(&agent_ctx.file_access),
            prompt_slots: Arc::clone(&agent_ctx.prompt_slots),
            subagent_cancels: Arc::new(CancelMap::new()),
            audience,
            model_policy: Arc::clone(&agent_ctx.model_policy),
        },
        context,
        opts,
        history: History::restored(seeded.clone())
            .with_mirror(Arc::clone(cancellation.control.transcript())),
        gauge,
        checkpoint,
        rounds: 0,
        loaded_instructions: LoadedInstructions::new(),
        instruction_files: Arc::clone(&agent_ctx.instruction_files),
        sub_event_tx,
        stream_guard: Some(stream_guard),
        answer_rx,
        answer_tx,
        reauth: agent_ctx.reauth,
        cancellation: Arc::clone(&cancellation),
        upstream,
        subagent_info,
        local_tools: Arc::new(local_map),
        name,
        dones: RunDones::new(done_rx),
        background,
    };

    if state.background.is_some() {
        let info = SubagentInfo {
            parent_tool_use_id: state.cancellation.ui_id.clone(),
            name: state.name.clone(),
            prompt: None,
            model: Some(state.params.model.spec()),
            opts: Some(state.opts),
            answer_tx: None,
            control: Arc::clone(&state.cancellation.control),
            parent_call: None,
        };
        state.upstream.open_task(info.clone());
        let _ = state.subagent_info.set(info);
    }

    let sess = lua.create_userdata(LuaSession {
        inner: Arc::new(AsyncMutex::new(state)),
        cancellation,
    })?;
    Ok((Some(sess), None))
}

/// Read a subagent checkpoint written by `session(..., { checkpoint = path })`.
/// Returns a table with `resume_id`, `name`, `model_spec`, `started_at`,
/// `rounds` and `messages` (the saved transcript, in message-table shape),
/// or `(nil, err)` when the file is missing or unreadable.
///
/// @param path string Checkpoint file path.
/// @return (table?, string?) Checkpoint table on success, or nil and an error.
/// @example
/// local cp, err = theodore.agent.load_checkpoint(path)
/// if err then error(err) end
/// local sess = theodore.agent.session(ctx, { history = cp.messages, checkpoint = path })
#[lua_fn]
async fn load_checkpoint(lua: Lua, path: String) -> LuaResult<Pair<Table>> {
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(e) => return Ok(err_pair(format!("checkpoint not found: {e}"))),
    };
    let doc: JsonValue = match serde_json::from_str(&text) {
        Ok(doc) => doc,
        Err(e) => return Ok(err_pair(format!("invalid checkpoint: {e}"))),
    };
    if doc.get("version").and_then(JsonValue::as_u64) != Some(1) {
        return Ok(err_pair("unsupported checkpoint version".to_string()));
    }
    let table = lua.create_table()?;
    for key in ["resume_id", "name", "model_spec", "started_at", "rounds"] {
        if let Some(value) = doc.get(key) {
            table.set(key, json_to_lua(&lua, value)?)?;
        }
    }
    let history = doc
        .get("history")
        .cloned()
        .unwrap_or(JsonValue::Array(Vec::new()));
    table.set("messages", json_to_lua(&lua, &history)?)?;
    Ok((Some(table), None))
}

/// List the sessions plugins opened on a chat session without a `ctx`, see
/// [theodore.agent.session](#project-agent-session).
///
/// Each entry has these fields:
///   `id` (string) Session id.
///   `session` (string) Chat session it belongs to.
///   `plugin` (string) Plugin that opened it.
///   `name` (string) Name given at open.
///   `status` (string) `"working"` while a `:prompt()` runs a turn or waits
///     on calls moved to the background, otherwise `"idle"`.
///   `started_at` (integer) Unix seconds.
///
/// @param opts table Required fields:
///   `session` (string) - id of the chat session.
/// @return (table?, string?) Array of entries, or `(nil, err)` on failure.
/// @example
/// for _, s in ipairs(theodore.agent.list({ session = id })) do
///   print(s.plugin, s.name, s.status, os.time() - s.started_at)
/// end
#[lua_fn]
fn list(lua: &Lua, opts: Table) -> LuaResult<Pair<Table>> {
    let session = try_pair!(required_session(Some(&opts))?);
    let out = lua.create_table()?;
    for (entry, activity) in BackgroundTasks::of(lua).list_agents(session) {
        let status = match activity {
            Activity::Running | Activity::Waiting => WORKING_STATUS,
            Activity::Idle => IDLE_STATUS,
        };
        let t = lua.create_table()?;
        t.set("status", status)?;
        t.set("id", entry.id)?;
        t.set("session", session.to_string())?;
        t.set("plugin", &*entry.plugin)?;
        t.set("name", entry.name)?;
        t.set("started_at", entry.started_at)?;
        out.push(t)?;
    }
    Ok((Some(out), None))
}

lua_table! {
    /// Subagent primitives for plugins that need to talk to an LLM.
    ///
    /// This module gives you the building blocks: resolve which model to use,
    /// build a system prompt, list available tools, call a tool directly, or
    /// open a full session with its own conversation history.
    ///
    /// Policy like retries, validation, and concurrency lives in the calling
    /// plugin, not here.
    ///
    /// ```lua
    /// local tools = theodore.agent.tools(ctx, { audience = "general_sub" })
    /// local sess = theodore.agent.session(ctx, {
    ///   system = "You are a helpful assistant.",
    ///   tools = tools,
    /// })
    /// local r = sess:prompt("Hello!")
    /// print(r.text)
    /// sess:close()
    /// ```
    ///
    /// A CI monitor for each chat session the user opens. It wakes the agent
    /// once when CI turns red and stays quiet until CI is green again. Each
    /// wake costs a full agent turn, and the model words the same failure
    /// differently every round, so comparing replies would wake it every time.
    /// `SessionFocusChanged` also fires after `/reload`, so the monitor comes
    /// back on its own.
    ///
    /// ```lua
    /// local tasks, failing = {}, {}
    ///
    /// local function start(sid)
    ///   if tasks[sid] then return end
    ///   tasks[sid] = theodore.async.spawn(function()
    ///     while true do
    ///       theodore.async.sleep(5 * 60 * 1000)
    ///       -- Prompts are denied here, so this needs an allow rule like `gh run list *`.
    ///       local sess = theodore.agent.session({
    ///         session = sid,
    ///         name = "ci-monitor",
    ///         system = "Run `gh run list -L 3`. Reply exactly OK if all runs passed, else a 3-line failure summary.",
    ///         tools = (theodore.agent.tools({ session = sid, audience = "general_sub", only = { "bash" } })),
    ///       })
    ///       -- nil once the chat session is gone. SessionEnd below stops the loop.
    ///       if sess then
    ///         local r, err = sess:prompt("Check CI now.")
    ///         sess:close()
    ///         local text = not err and r.text:match("^%s*(.-)%s*$")
    ///         if text == "OK" or text == "OK." then
    ///           failing[sid] = nil
    ///         elseif text and text ~= "" and not failing[sid] then
    ///           failing[sid] = true
    ///           theodore.session.notify("[ci-monitor] " .. text, { session = sid, wake = true })
    ///         end
    ///       end
    ///     end
    ///   end)
    /// end
    ///
    /// theodore.api.create_autocmd("SessionFocusChanged", {
    ///   callback = function(ev) start(ev.data.session_id) end,
    /// })
    /// theodore.api.create_autocmd("SessionEnd", {
    ///   callback = function(ev)
    ///     local sid = ev.data.session_id
    ///     if tasks[sid] then tasks[sid]:cancel() end
    ///     tasks[sid], failing[sid] = nil, nil
    ///   end,
    /// })
    /// ```
    "theodore.agent" => pub(crate) fn create_agent_table(plugin: Arc<str>, perms: PluginPermissions), DOCS [
        resolve_model, system_prompt, tools, callable_tools, call_tool,
        session(plugin, perms), load_checkpoint, list,
    ]
}

/// Must use `call_async`, not `call`: callbacks that yield (highlight,
/// markdown) hit the C-call boundary otherwise.
struct LiveCallbacks<'a> {
    tool: &'a str,
    /// The tool that called `call_tool`. A child's "allowed by" mark goes on
    /// its row when there is no `on_annotation` to show it.
    caller: ToolContext,
    on_buf: Option<Function>,
    on_ann: Option<Function>,
    on_usage: Option<Function>,
    on_movable: Option<Function>,
    on_task: Option<Function>,
}

impl LiveCallbacks<'_> {
    async fn deliver(&self, ev: ToolLive) {
        let res = match ev {
            ToolLive::Buf(buf) => call_opt(&self.on_buf, BufHandle::foreign(buf)).await,
            ToolLive::Annotation(ann) => call_opt(&self.on_ann, ann).await,
            ToolLive::Usage(usage) => call_opt(&self.on_usage, usage).await,
            ToolLive::AllowedBy(plugin) if self.on_ann.is_some() => {
                call_opt(&self.on_ann, format!("{ALLOWED_BY} {plugin}")).await
            }
            ToolLive::AllowedBy(plugin) => {
                tool_dispatch::mark_allowed_by(&self.caller, plugin);
                None
            }
            ToolLive::Movable(movable) => call_opt(&self.on_movable, movable).await,
            ToolLive::Task(id) => call_opt(&self.on_task, id).await,
        };
        if let Some(Err(e)) = res {
            tracing::warn!(tool = self.tool, error = %e, "call_tool callback failed");
        }
    }
}

async fn call_opt(f: &Option<Function>, arg: impl IntoLuaMulti) -> Option<LuaResult<()>> {
    match f {
        Some(f) => Some(f.call_async::<()>(arg).await),
        None => None,
    }
}

/// Like `interpreter_bridge::dispatch`, but keeps the full `ToolDoneEvent`
/// (the annotation lives there) and feeds live events to `cbs` while the
/// child runs.
async fn dispatch_racing_live(
    tctx: &ToolContext,
    name: &str,
    input: &JsonValue,
    mut rx: UnboundedReceiver<ToolLive>,
    cbs: &LiveCallbacks<'_>,
) -> ToolDoneEvent {
    let mut run = pin!(tool_dispatch::run(
        String::new(),
        name,
        input,
        tctx,
        CallOrigin::Nested
    ));
    loop {
        tokio::select! {
            biased;
            done = &mut run => {
                while let Ok(ev) = rx.try_recv() {
                    cbs.deliver(ev).await;
                }
                return done;
            }
            // Once the sender is gone this arm is off and only the run is left.
            Some(ev) = rx.recv() => cbs.deliver(ev).await,
        }
    }
}

struct CheckpointInfo {
    path: PathBuf,
    resume_id: String,
    started_at: u64,
}

/// A seeded session's first request is guarded by the gauge from the
/// start, instead of going out unmeasured until the first response.
fn seeded_gauge(messages: &[Message], system: &str, tools: &JsonValue) -> ContextGauge {
    let mut gauge = ContextGauge::default();
    if !messages.is_empty() {
        gauge.reset(messages, system, tools);
    }
    gauge
}

/// Rewrites the checkpoint after a finished prompt. Only a complete
/// round is ever written, so a restart resumes from the last round
/// that actually ran.
fn write_checkpoint(state: &SessionState) {
    let Some(info) = &state.checkpoint else {
        return;
    };
    let doc = serde_json::json!({
        "version": 1,
        "resume_id": info.resume_id,
        "name": state.name,
        "model_spec": state.params.model.spec(),
        "started_at": info.started_at,
        "rounds": state.rounds,
        "history": state.history.as_slice(),
    });
    let Ok(bytes) = serde_json::to_vec(&doc) else {
        return;
    };
    if let Err(e) = storage::atomic_write(&info.path, &bytes) {
        warn!(path = %info.path.display(), error = %e, "failed to write subagent checkpoint");
    }
}

struct SessionState {
    params: AgentParams,
    /// The caller's prompt and tools, fixed for the session's life.
    context: RunContextBuilder,
    /// Already reconciled against `params.model`, so every reader agrees.
    opts: RequestOptions,
    history: History,
    /// Travels with `history`: a subagent session spans many runs, and a gauge
    /// rebuilt per run would forget every measurement it made.
    gauge: ContextGauge,
    /// Checkpoint file rewritten after every finished prompt, when set.
    checkpoint: Option<CheckpointInfo>,
    /// Finished prompts since this session opened.
    rounds: u32,
    /// Fresh per session, not per prompt: the parent's set would hide files
    /// this model never saw, and a per-run set would inject the same file on
    /// every turn.
    loaded_instructions: LoadedInstructions,
    instruction_files: Arc<Vec<String>>,
    sub_event_tx: EventSender,
    /// Dropped on close, which ends the relay task. Tool contexts keep
    /// [`EventSender`] clones alive past the run, so the relay cannot key off
    /// sender disconnect. `None` once closed.
    stream_guard: Option<EventStreamGuard>,
    answer_rx: Option<Arc<AsyncMutex<UnboundedReceiver<String>>>>,
    answer_tx: Option<UnboundedSender<String>>,
    reauth: bool,
    cancellation: Arc<SessionCancellation>,
    upstream: Upstream,
    subagent_info: Arc<OnceLock<SubagentInfo>>,
    local_tools: LocalTools,
    name: String,
    dones: RunDones,
    background: Option<Background>,
}

/// Every run that ends `Ok` leaves exactly one `Done` on the relay's channel,
/// and one that errs or is dropped mid-flight leaves none. A prompt cut short
/// does not wait for its `Done`, and neither does one dropped while waiting.
/// Events carry no prompt tag, so the next prompt can't tell a leftover from
/// its own. It counts how many it is owed instead and reads past the old ones.
struct RunDones {
    rx: UnboundedReceiver<()>,
    unread: usize,
}

impl RunDones {
    fn new(rx: UnboundedReceiver<()>) -> Self {
        Self { rx, unread: 0 }
    }

    fn expect_one(&mut self) {
        self.unread += 1;
    }

    /// Safe to drop mid-wait, because a `Done` only stops being owed once it
    /// has been read.
    async fn caught_up(&mut self) -> Option<()> {
        while self.unread > 0 {
            self.rx.recv().await?;
            self.unread -= 1;
        }
        Some(())
    }
}

struct Background {
    session: ProjectId,
    /// What the plugin asked for at open. We keep it because every prompt caps
    /// it again against the chat as it is at that moment.
    thinking: Option<ThinkingConfig>,
    fast: Option<bool>,
}

/// Tells the tab of a background prompt how its last run ended, once the
/// prompt drops. A cancelled task drops the prompt future in the middle of the
/// run, so the code after its `await` never runs. It can drop while Lua is
/// tearing down the cancelled coroutine, so it only touches Rust state and
/// never calls into Lua.
///
/// The run only sends `Done` when it comes back `Ok`. A run that failed or got
/// dropped sends nothing, and its tab would keep its tools spinning until the
/// session closes. So we tell the tab `outcome` ourselves. It goes through the
/// relay, so it lands after the run's own events. It is never a `Done`, because
/// the relay counts every `Done` against the ones `prompt` waits for.
struct PromptSettle {
    event_tx: EventSender,
    outcome: Option<AgentEvent>,
}

impl PromptSettle {
    fn new(event_tx: EventSender) -> Self {
        Self {
            event_tx,
            outcome: Some(cancelled_run()),
        }
    }
}

/// What a run ends on in its tab until it ends on its own.
fn cancelled_run() -> AgentEvent {
    AgentEvent::Error {
        message: CANCELLED_MSG.to_owned(),
        auth: false,
        usage: providers::TokenUsage::default(),
    }
}

impl Drop for PromptSettle {
    fn drop(&mut self) {
        if let Some(outcome) = self.outcome.take() {
            let _ = self.event_tx.send(outcome);
        }
    }
}

impl SessionState {
    /// Only the first close sends the history upstream.
    fn close(&mut self) {
        if self.stream_guard.take().is_none() {
            return;
        }
        self.cancellation.close();
        let usage = TokenUsage::default();
        let history = std::mem::replace(&mut self.history, History::new(Vec::new()));
        // Every handle and tab holding the control would keep the whole
        // transcript alive, and nothing reads an ended session's. Cleared
        // first, so `into_vec` owns the messages instead of copying them.
        self.cancellation.control.transcript().store(Arc::default());
        let messages = history.into_vec();
        let adopted = self.upstream.adopted();
        adopted
            .as_ref()
            .unwrap_or(&self.upstream)
            .send_history(&self.cancellation.ui_id, messages);
        info!(
            name = %self.name,
            duration_ms = self.cancellation.control.opened().elapsed().as_millis() as u64,
            input_tokens = usage.total_input(),
            output_tokens = usage.output,
            "subagent session closed",
        );
    }

    fn agent(&mut self) -> Agent<'_> {
        let agent = Agent::new(
            self.params.clone(),
            AgentRunParams {
                history: &mut self.history,
                gauge: &mut self.gauge,
                event_tx: self.sub_event_tx.clone(),
                context: Arc::clone(&self.context),
            },
        )
        .with_reauth(self.reauth)
        .with_loaded_instructions(
            self.loaded_instructions.clone(),
            Arc::clone(&self.instruction_files),
        )
        .with_local_tools(Arc::clone(&self.local_tools));
        match &self.answer_rx {
            Some(rx) => agent.with_user_response_rx(Arc::clone(rx)),
            None => agent,
        }
    }
}

/// Auto-compaction can shrink the history mid-run, so the start is clamped.
/// After a rewrite the tail is this call's output either way.
fn messages_since(history: &History, start: usize) -> &[Message] {
    &history.as_slice()[start.min(history.len())..]
}

/// Hooks one `:prompt()` into [`run_turns`]. For a background session it also
/// keeps the tab told how each run went.
struct PromptHost<'a> {
    state: &'a mut SessionState,
    settle: Option<PromptSettle>,
}

impl TurnHost for PromptHost<'_> {
    fn agent(&mut self) -> Agent<'_> {
        if let Some(settle) = &mut self.settle {
            settle.outcome = Some(cancelled_run());
        }
        self.state.agent()
    }

    /// Before the run is judged, so a prompt Esc or an error cut short still
    /// leaves what it streamed in the tab's transcript. A monitor nobody
    /// closes would otherwise keep it in memory until the plugin unloads.
    fn run_ended(&mut self, finished: Option<&Result<DoneReason, AgentError>>) {
        // A run that lost the race keeps the `cancelled` it started with.
        if let (Some(settle), Some(result)) = (&mut self.settle, finished) {
            settle.outcome = result
                .as_ref()
                .err()
                .map(|e| AgentEvent::error(e, providers::TokenUsage::default()));
        }
        let state = &mut *self.state;
        if let Some(Ok(_)) = finished {
            state.dones.expect_one();
            state.rounds += 1;
            write_checkpoint(state);
        }
        if state.background.is_some() {
            state
                .upstream
                .send_history(&state.cancellation.ui_id, state.history.as_slice().to_vec());
        }
    }
}

struct LuaSession {
    inner: Arc<AsyncMutex<SessionState>>,
    /// Kept outside the lock, which a running prompt holds for the whole run,
    /// so `send` and `close` still reach the session.
    cancellation: Arc<SessionCancellation>,
}

struct SessionCancellation {
    parent_cancels: Arc<CancelMap<String>>,
    ui_id: String,
    slot: CancelSlot,
    /// How everyone reaches the session: its inbox, its status and the one
    /// record of how it ended. The host gets it through [`SubagentInfo`], the
    /// model through the registry.
    control: Arc<SessionControl>,
    registry: BackgroundTasks,
    /// Opened by chat session id, so `registry` holds an entry under `ui_id`.
    background: bool,
    /// Where calls moved off this session's runs report, for the session's
    /// whole life, so a later prompt still hears of a call an earlier one moved.
    mailbox: SessionMailbox,
    adoption: Option<Adoption>,
}

impl SessionCancellation {
    /// See [`SubagentInfo::parent_call`].
    fn parent_call(&self) -> Option<String> {
        let call = self.adoption.as_ref()?.call.id();
        (call != self.ui_id).then(|| call.to_owned())
    }

    /// Ends the session as closed, unless something ended it first.
    fn close(&self) {
        self.control.end(EndReason::Closed);
        self.parent_cancels.retire(&self.ui_id, self.slot);
        if self.background {
            self.registry.remove(&self.ui_id);
        }
        self.end_mailbox();
        if let Some(adoption) = &self.adoption {
            adoption.release();
        }
    }

    /// No run of this session reads its mailbox again, so the calls it moved
    /// stop instead of reporting to nobody.
    fn end_mailbox(&self) {
        self.registry.end_mailbox(&self.mailbox);
        self.mailbox.untrack_task(&self.ui_id);
    }

    /// The session's token can fire with no prompt left to notice: the task
    /// that opened it ends between prompts, or the prompt waiting on it was
    /// dropped. Closing the session fires it too, so this never outlives it.
    fn end_mailbox_on_cancel(&self) {
        let token = self.control.token();
        let registry = self.registry.clone();
        let mailbox = self.mailbox.clone();
        let task_id = self.ui_id.clone();
        tokio::spawn(async move {
            token.cancelled().await;
            registry.end_mailbox(&mailbox);
            mailbox.untrack_task(&task_id);
        });
    }
}

impl Drop for SessionCancellation {
    fn drop(&mut self) {
        self.close();
    }
}

impl Drop for LuaSession {
    fn drop(&mut self) {
        self.cancellation.close();
        match self.inner.try_lock() {
            Ok(mut s) => s.close(),
            // Prompt still in flight: close asynchronously so history
            // and cancel entry are never silently leaked.
            Err(_) => {
                let inner = Arc::clone(&self.inner);
                tokio::spawn(async move { inner.lock().await.close() });
            }
        }
    }
}

pub(crate) fn plugin_input(message: String, opts: RequestOptions) -> AgentInput {
    AgentInput {
        message,
        mode: AgentMode::Build,
        images: Vec::new(),
        preamble: Vec::new(),
        earlier: Vec::new(),
        thinking: opts.thinking,
        fast: opts.fast,
        source: InputSource::Plugin,
    }
}

/// How a sent message reaches the subagent, from `{ interrupt = bool }`.
pub(crate) fn delivery(opts: Option<&Table>) -> Delivery {
    if opts.and_then(|opts| opts.opt_bool(INTERRUPT_OPT)) == Some(true) {
        Delivery::Interrupt
    } else {
        Delivery::NextTurn
    }
}

/// Send a message to the subagent and wait for its full response. The agent
/// loop runs to completion, calling tools as needed. Conversation history is
/// kept across calls, so you can have a multi-turn conversation.
///
/// The returned table has fields: `text` (string), `duration_ms` (integer),
/// `input_tokens` (integer), `output_tokens` (integer). `text` is an empty
/// string when the subagent produced no text block (e.g. it only called
/// tools).
///
/// A tool call the user moves to the background (Ctrl+B in the session's tab)
/// keeps the prompt waiting. When the call finishes, the subagent gets its
/// result and runs another turn, and `text` is that last turn's. Closing the
/// session, or the end of the task that opened it, stops such calls.
///
/// @param message string User message to send.
/// @return (table?, string?) Result table on success, or `(nil, err)` on
/// failure. A run cut short after streaming some text hands you both: the
/// error and a `{ text = <what it streamed> }` table. `"cancelled"` means the
/// task that opened or prompted the session ended. `"session closed"` means
/// `:close()` ended it. `"stopped by user"` means Esc in its tab stopped it,
/// and `"stopped by parent agent"` that the model stopped the background task
/// it runs in. Every later prompt answers the same.
/// @example
/// local r, err = sess:prompt("What files are in this project?")
/// if err then error(err) end
/// print(r.text)
/// print(r.input_tokens .. " input, " .. r.output_tokens .. " output tokens")
#[lua_fn]
async fn prompt(
    lua: Lua,
    this: mlua::UserDataRef<LuaSession>,
    message: String,
) -> LuaResult<Pair<Table>> {
    // The session's own token fires only when the task that opened it ends.
    // Esc on a tool handler fires that handler's token, and the handler may not
    // be the opener. So a background prompt races the caller's token, from the
    // wait for the session lock to the end of the run, or the handler would sit
    // there until the host gives up on it. Only the caller's own stack knows
    // which task it is, so this has to happen before the first await.
    let caller_cancel = match (this.cancellation.background, active_task_cancel(&lua)) {
        (false, _) => None,
        (true, Some((_, cancel))) => Some(cancel),
        (true, None) => return Ok(err_pair(TASK_REQUIRED_ERR)),
    };
    let inner = Arc::clone(&this.inner);
    let cancellation = Arc::clone(&this.cancellation);
    drop(this);
    let mut guard = match &caller_cancel {
        Some(cancel) => match cancel.race(inner.lock()).await {
            Ok(guard) => guard,
            Err(_) => return Ok(err_pair(CANCELLED_MSG)),
        },
        None => inner.lock().await,
    };
    let s = &mut *guard;
    let control = &cancellation.control;
    if let Some(reason) = control.ended() {
        return Ok(err_pair(reason));
    }
    // The user can lower the effort while a monitor sits idle, so we ask the
    // seed again on every prompt. Plan mode is left out on purpose. Each write
    // checks it instead, see `AgentSeed::background_write_block`.
    let settle = match &s.background {
        Some(background) => {
            let Some(seed) = AgentSeed::live(background.session) else {
                return Ok(err_pair(not_live(background.session)));
            };
            s.opts = session_opts(
                background.thinking,
                background.fast,
                seed.chat_opts(),
                &s.params.model,
            );
            Some(PromptSettle::new(
                s.sub_event_tx.clone(),
            ))
        }
        None => None,
    };
    if s.background.is_none() && s.subagent_info.get().is_none() {
        let _ = s.subagent_info.set(SubagentInfo {
            parent_tool_use_id: cancellation.ui_id.clone(),
            name: s.name.clone(),
            prompt: Some(message.clone()),
            model: Some(s.params.model.spec()),
            opts: Some(s.opts),
            answer_tx: s.answer_tx.take(),
            control: Arc::clone(control),
            parent_call: cancellation.parent_call(),
        });
    }
    // The run only reads the inbox after a turn, so a message sent while we
    // sat idle would cost a reply that ignores it plus one more turn. It rides
    // in front of the prompt instead.
    let earlier = control.take_waiting(&s.sub_event_tx);
    // The tab opened with the session, so every prompt shows up the way a
    // queued message does.
    if s.background.is_some() {
        let _ = s.sub_event_tx.send(AgentEvent::QueueItemConsumed {
            text: message.clone(),
            images: Vec::new(),
        });
    }

    // A cancel drops the run future, here in the race or with the whole task,
    // so the last run never got to clean up after itself. It may have left tool
    // calls without results, and the provider rejects those. The session lives
    // on, so we close them before going again.
    s.history.close_dangling_tool_calls(UNAVAILABLE_RESULT);
    let history_len = s.history.len();
    let input = AgentInput {
        earlier,
        ..plugin_input(message, s.opts)
    };
    let mut host = PromptHost {
        state: &mut *s,
        settle,
    };
    let turns = run_turns(
        control,
        &cancellation.mailbox,
        caller_cancel.as_ref(),
        &mut host,
        input,
    )
    .await;
    drop(host);
    // Its own token fired, so no run of this session will read what its moved
    // calls report. A caller's cancel alone leaves them for the next prompt.
    if control.ended().is_some() {
        cancellation.end_mailbox();
    }
    // Only this call's messages count: older turns may hold stale preamble
    // text.
    let mut replies = messages_since(&s.history, history_len)
        .iter()
        .filter(|m| matches!(m.role, Role::Assistant));
    if let Err(cut_short) = turns {
        // The agent loop's empty-response retry leaves a synthetic "(empty)"
        // assistant marker that must not pass for a real response.
        let partial = replies
            .flat_map(|m| m.content.iter())
            .filter_map(|b| match b {
                ContentBlock::Text { text } if text != EMPTY_RESPONSE_MARKER => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n");
        let tbl = if partial.is_empty() {
            None
        } else {
            let tbl = lua.create_table()?;
            tbl.set("text", partial)?;
            Some(tbl)
        };
        return Ok((tbl, Some(cut_short.to_string())));
    }
    // The relay reaches `Done` only after every `TurnComplete`, so once it has,
    // all our `ToolLive::Usage` messages sit in the live channel before
    // `dispatch_racing_live` drains it for the last time.
    if s.dones.caught_up().await.is_none() {
        tracing::warn!(name = %s.name, "subagent event relay stopped, live usage may lag");
    }
    let usage = TokenUsage::default();

    // The last reply is the answer: a resume with nothing new to answer
    // leaves the one before it standing.
    let text = replies.next_back().and_then(|m| {
        m.content.iter().find_map(|b| match b {
            ContentBlock::Text { text } => Some(text.as_str()),
            _ => None,
        })
    });
    let text = text.map_or_else(String::new, str::to_owned);

    let tbl = lua.create_table()?;
    tbl.set("text", text)?;
    tbl.set("duration_ms", control.opened().elapsed().as_millis() as u64)?;
    tbl.set("input_tokens", usage.total_input())?;
    tbl.set("output_tokens", usage.output)?;
    Ok((Some(tbl), None))
}

/// Hand the subagent a message without waiting, delivered the same way as a
/// message typed in its tab. A running `:prompt()` picks it up at its next
/// turn boundary, once the current reply and its tool calls finish, and the
/// model reads it as an interrupt from its parent, not the user. The tab
/// draws it when it lands. Messages sent in a burst land together.
///
/// With no prompt running, or one already past its last turn, the message
/// waits. The next `:prompt()` sends it in the same request as its own
/// message, just before it, so the first reply already reads it.
///
/// With `interrupt`, a running `:prompt()` does not wait for the turn to end,
/// nor for moved calls. The reply stops and running tools are cancelled (bash
/// returns what it printed so far). The subagent then reads the message and
/// carries on with its history intact, and `:prompt()` returns its answer as
/// usual. If an `agent.user_message` layer drops the message, the subagent
/// picks up the cut work instead. With no prompt running, the message waits
/// like any other.
///
/// @param message string Message to deliver.
/// @param opts table? Optional fields:
///   `interrupt` (boolean?) - cut the running turn short. Default: `false`.
/// @return (boolean?, string?) `true`, or `(nil, err)` when the session takes
/// no more messages. The errors are the ones `:prompt()` refuses with. `true`
/// means queued, not delivered: a message still waiting when the session
/// closes is dropped.
/// @example
/// -- From another task, while `sess:prompt()` is still running.
/// local ok, err = sess:send("New finding: the bug is in parser.rs, focus there.")
/// if not ok then theodore.log.warn(err) end
/// -- Stop a subagent heading the wrong way, mid tool call.
/// sess:send("Stop, the bug is in lexer.rs, not parser.rs.", { interrupt = true })
#[lua_fn]
fn send(
    _lua: &Lua,
    this: &LuaSession,
    message: String,
    opts: Option<Table>,
) -> LuaResult<Pair<bool>> {
    let delivery = delivery(opts.as_ref());
    // A sent message never picks the run's settings, so these are inert.
    let input = plugin_input(message, RequestOptions::default());
    Ok(pair(
        this.cancellation
            .control
            .send(input, delivery)
            .map(|()| true),
    ))
}

/// Close the session and flush its history back to the parent agent. Calling
/// it more than once is safe.
///
/// Close on every path, error paths included. Dropping the session instead
/// leaves the work to the Lua garbage collector, which may never run while
/// the VM sits idle, and the subagent's event relay stays alive until it does.
///
/// Close cancels a running prompt before waiting to flush its history. That
/// prompt returns `"session closed"` and any partial text.
///
/// {result} tells headless clients how the subagent ended and what it found.
///
/// @param result table? `{ llm_output, is_error }`, the shape a tool handler returns.
/// @return
#[lua_fn]
async fn close(
    _lua: Lua,
    this: mlua::UserDataRef<LuaSession>,
    result: Option<Table>,
) -> LuaResult<()> {
    if let Some(result) = result {
        let text = result.opt::<String>("llm_output")?.unwrap_or_default();
        let result = if result.opt_bool("is_error") == Some(true) {
            Err(text)
        } else {
            Ok(text)
        };
        this.cancellation.control.report(result);
    }
    this.cancellation.close();
    let inner = Arc::clone(&this.inner);
    drop(this);
    let mut s = inner.lock().await;
    s.close();
    Ok(())
}

/// The task id of this session. A session opened by chat session id goes by
/// this id in `theodore.task.list()` and the `"TaskStopped"` event, so a plugin
/// can tell which of those are its own.
///
/// @return (string) Session task id.
#[lua_fn]
fn id(_lua: &Lua, this: &LuaSession) -> LuaResult<String> {
    Ok(this.cancellation.ui_id.clone())
}

lua_class! {
    /// A subagent session with its own conversation history.
    ///
    /// Create one with `theodore.agent.session()`, then send messages with
    /// `:prompt()`. The session remembers previous turns, so you can have
    /// a multi-step conversation. `:send()` nudges a prompt that is still
    /// running.
    ///
    /// Always call `:close()` when you are done, on error paths too. The
    /// garbage collector is a fallback that may never run while the VM sits
    /// idle, so a session you only drop can stay open for the rest of the run.
    "theodore.agent.Session" => LuaSession, SESSION_DOCS [prompt, send, close, id]
}

/// Weak Lua ref avoids a reference cycle when the session is stored in userdata.
fn call_local_tool(
    weak: &mlua::WeakLua,
    f: &Function,
    input: &JsonValue,
) -> Result<String, String> {
    let lua = weak.try_upgrade().ok_or("Lua runtime shut down")?;
    let arg = json_to_lua(&lua, input).map_err(|e| e.to_string())?;
    let values = f.call::<mlua::MultiValue>(arg).map_err(|e| e.to_string())?;
    lua_tool_result(values)
}
