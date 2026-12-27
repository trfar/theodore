//! `theodore.task`. The host keeps the subagent transcripts, so a plugin only needs
//! to list the tasks and show one.

use std::sync::Arc;

use agent::SessionMailbox;
use lua_macro::{lua_fn, lua_table};
use providers::RequestOptions;
use storage::id::ProjectId;
use mlua::{Either as LuaEither, Lua, LuaSerdeExt, Result as LuaResult, Table, UserDataRef, Value};
use tokio::sync::mpsc::UnboundedSender;

use crate::api::agent::{delivery, plugin_input};
use crate::api::session::newest_messages_table;
use crate::api::util::command::{TaskRequest, UiAction, ui_json_roundtrip};
use crate::api::util::convert::TableExt;
use crate::api::util::ctx::LuaCtx;
use crate::api::util::pair::{Pair, err_pair, try_pair};
use crate::background::BackgroundTasks;
use crate::plugin_permissions::PluginPermissions;
use crate::runtime::{CANCEL_ABANDON_AFTER, is_user_action};

const USER_ACTION_ERR: &str = "stopping a task requires a user command or keybind";
const TASK_ID_ERR: &str = "stop(ctx, id): id must be a string";
const STOP_OPTS_ERR: &str = "stop(id, opts): opts must be a table";
const LAST_KEY: &str = "last";
const NAME_KEY: &str = "name";
const NAMES_SEP: &str = ", ";

async fn roundtrip(
    lua: Lua,
    tx: Option<UnboundedSender<UiAction>>,
    req: TaskRequest,
) -> LuaResult<Pair<Value>> {
    ui_json_roundtrip(&lua, tx.as_ref(), |reply_tx| UiAction::Task {
        req,
        reply_tx,
    })
    .await
}

/// Lists the focused session's chats in chat order. Entry 1 is always the main
/// chat, with id `"main"` and no `status`: its work is the session's own, and
/// `theodore.session.live()` already reports that. The rest are subagents: one a
/// tool spawned has its tool call's id, one a plugin opened with
/// [theodore.agent.session](#project-agent-session) has its session id and a
/// `plugin` field.
///
/// @return (table|nil, string|nil) Array of `{id, session, name, focused, status?, plugin?,
///   tool?, parent?, part?, wrapper?, started_at?, ended_at?, model?, recent?}`, or nil and an error.
///   `recent` is the last tool calls in the chat, oldest first, each `{tool, header, is_error, running}`.
///   `status` is `"working"`, `"idle"` (a plugin task between prompts), `"done"`,
///   `"error"` or `"cancelled"`. `session` is the chat session that `stop()` asks for.
///   `tool` is the tool whose call the task runs, like `"task"` or `"bash"`, and is
///   absent on a session a plugin opened on its own. `parent` is the id of the call
///   the task runs under, like a `batch`, which is listed only once it moved. `part`
///   is true for a piece listed with `ctx:set_parts()`: stopping it stops its whole
///   call, while a subagent the call started stops alone. `wrapper` is true for a
///   call that `/tasks` replaces with the tasks under it, so it gets no row and does
///   not count as running. `started_at` and `ended_at` are Unix seconds: when the
///   task started or moved, and when it finished. Tasks saved before they were
///   recorded lack them.
/// @example
/// for _, t in ipairs(theodore.task.list() or {}) do
///   print(t.name, t.status or "main")
/// end
#[lua_fn]
async fn list(lua: Lua, #[ctx] tx: Option<UnboundedSender<UiAction>>) -> LuaResult<Pair<Value>> {
    roundtrip(lua, tx, TaskRequest::List).await
}

/// Shows a task's transcript, the way the chat cycling keys do. An id from
/// another session returns an error instead of landing on the wrong task.
///
/// @param id string Task id, as returned by `list()`. `"main"` is the main chat.
/// @return (boolean|nil, string|nil) true on success, or nil and an error.
/// @example
/// local _, err = theodore.task.focus("main")
#[lua_fn]
async fn focus(
    lua: Lua,
    #[ctx] tx: Option<UnboundedSender<UiAction>>,
    id: String,
) -> LuaResult<Pair<Value>> {
    roundtrip(lua, tx, TaskRequest::Focus { id }).await
}

/// Deletes a finished task and its saved transcript. Refuses the main chat and
/// running tasks. Deleting the focused task moves focus to the chat before it.
///
/// @param id string Task id, as returned by `list()`.
/// @return (boolean|nil, string|nil) true on success, or nil and an error.
/// @example
/// local _, err = theodore.task.remove("toolu_01")
#[lua_fn(guard = SessionWrite)]
async fn remove(
    lua: Lua,
    #[ctx] tx: Option<UnboundedSender<UiAction>>,
    id: String,
) -> LuaResult<Pair<Value>> {
    roundtrip(lua, tx, TaskRequest::Remove { id }).await
}

/// Stops a task in the focused session, the same way Esc in its tab does. A
/// plugin task can be stopped while idle, even before its first prompt. The
/// main chat, a finished task, or an unknown id returns an error.
///
/// Only the user may stop a task, so this works in a command the user typed
/// or a key they pressed. Tools, hooks, autocmds, `theodore.async` tasks, and
/// commands run through `theodore.api.run_command` get an error instead, or any
/// plugin could stop work that is not its own.
///
/// From a tool handler, `stop(ctx, id)` is the model's stop. It stops a
/// background task (a command or subagent) that the calling agent moved,
/// which is allowed because the tool call belongs to a turn the user started.
/// A subagent stopped this way ends its pending `:prompt()` with
/// `"stopped by parent agent"`.
///
/// It waits up to 5 seconds for the final reply and returns it, and the agent
/// gets no notice of the end. A later reply reaches the agent as a quiet
/// notice instead. A subagent nested in a moved call, like a `task` in a
/// `batch`, stops alone and returns at once, because that call's result
/// reports what it did. A task another agent moved, a finished task or an
/// unknown id returns an error that lists the agent's running tasks.
///
/// @param id string|LuaCtx Task id, as returned by `list()`. Or the handler's
///   ctx, for the model's stop.
/// @param opts table|string `session` (string), the chat session of the
///   `list()` row. If the user switched sessions since, this returns an error
///   rather than stopping a task with the same id in the other session. With a
///   ctx: the background task id.
/// @return (boolean|table|nil, string|nil) true on success, or nil and an
///   error. With a ctx, success is `{name, output?, parent?}`: the task's
///   name in `/tasks`, the final reply unless it was late, and the id of the
///   call a nested subagent ran in.
/// @example
/// local _, err = theodore.task.stop(task.id, { session = task.session })
/// -- in a tool handler
/// local stopped, err = theodore.task.stop(ctx, input.id)
#[lua_fn]
async fn stop(
    lua: Lua,
    #[ctx] tx: Option<UnboundedSender<UiAction>>,
    id: LuaEither<UserDataRef<LuaCtx>, String>,
    opts: Value,
) -> LuaResult<Pair<Value>> {
    let id = match id {
        LuaEither::Left(ctx) => {
            let Value::String(task_id) = opts else {
                return Err(mlua::Error::runtime(TASK_ID_ERR));
            };
            let task_id = String::from(&*task_id.to_str()?);
            let asker = try_pair!(asker(&ctx, "theodore.task.stop"));
            drop(ctx);
            let stopped = try_pair!(
                BackgroundTasks::of(&lua)
                    .stop_by_model(asker, &task_id, CANCEL_ABANDON_AFTER)
                    .await
            );
            return Ok((Some(lua.to_value(&stopped)?), None));
        }
        LuaEither::Right(id) => id,
    };
    if !is_user_action(&lua) {
        return Ok(err_pair(USER_ACTION_ERR));
    }
    let Value::Table(opts) = opts else {
        return Err(mlua::Error::runtime(STOP_OPTS_ERR));
    };
    let session = opts.get::<String>("session")?;
    roundtrip(lua, tx, TaskRequest::Stop { id, session }).await
}

/// Whose tasks `stop`, `send` and `messages` may touch from a tool handler:
/// the mailbox its agent reads. `None` outside a run.
fn asker(ctx: &LuaCtx, method: &str) -> Result<Option<ProjectId>, String> {
    let agent = ctx.agent().ok_or_else(|| ctx.cap_err(method))?;
    Ok(agent.mailbox.as_ref().map(SessionMailbox::session_id))
}

/// Messages a background subagent that the calling agent moved, the way the
/// `task_message` tool does. The subagent reads it as an interrupt from its
/// parent once its current turn ends, and one still waiting for a slot reads
/// it with its first prompt.
///
/// With `interrupt` it does not wait for the turn to end, nor for the calls
/// the subagent moved. The reply stops and running tools are cancelled (bash
/// returns what it printed so far), then the subagent reads the message and
/// carries on with its history intact. With no turn running the message
/// waits like any other.
///
/// {id} can also name a subagent nested in a call the agent moved, like a
/// `task` in a `batch`. The id of the call itself messages every subagent
/// still running in it.
///
/// @param ctx LuaCtx The tool handler's ctx.
/// @param id string Task id, from its receipt.
/// @param text string The message.
/// @param opts table? Optional fields:
///   `interrupt` (boolean?) - cut its current turn short. Default: `false`.
/// @return (table|nil, string|nil) `{name}`, the task's name in `/tasks`
///   (comma-separated when it reached several), or nil and
///   `"no running background subagent with id <id>; running: ..."`.
/// @example
/// local sent, err = theodore.task.send(ctx, input.id, input.message)
/// if not sent then return { llm_output = err, is_error = true } end
/// return "Message queued for " .. sent.name .. "."
#[lua_fn]
async fn send(
    lua: Lua,
    ctx: UserDataRef<LuaCtx>,
    id: String,
    text: String,
    opts: Option<Table>,
) -> LuaResult<Pair<Table>> {
    let delivery = delivery(opts.as_ref());
    let asker = try_pair!(asker(&ctx, "theodore.task.send"));
    // A sent message never picks the run's settings, so these are inert.
    let input = || plugin_input(text.clone(), RequestOptions::default());
    let names = try_pair!(BackgroundTasks::of(&lua).send(asker, &id, input, delivery));
    let sent = lua.create_table()?;
    sent.set(NAME_KEY, names.join(NAMES_SEP))?;
    Ok((Some(sent), None))
}

/// Reads the transcript of a background subagent that the calling agent
/// moved, oldest first, while it works. The messages have the shape
/// `theodore.session.messages` returns. It takes the ids `send(ctx, id)` takes,
/// except the id of a call, since it reads one subagent. Works without an
/// interactive UI.
///
/// @param ctx LuaCtx The tool handler's ctx.
/// @param id string Task id, from its receipt.
/// @param opts table? `last` (integer?) only the newest `last` messages.
/// @return (table|nil, string|nil) Array of messages, or nil and
///   `"no running background subagent with id <id>; running: ..."`.
/// @example
/// local msgs = theodore.task.messages(ctx, input.id, { last = 1 })
/// local last = msgs and msgs[1]
/// if last and last.content[1].type == "text" then
///   print(last.content[1].text)
/// end
#[lua_fn(guard = SessionRead)]
async fn messages(
    lua: Lua,
    ctx: UserDataRef<LuaCtx>,
    id: String,
    opts: Option<Table>,
) -> LuaResult<Pair<Table>> {
    let last = opts
        .map(|opts| opts.opt::<usize>(LAST_KEY))
        .transpose()?
        .flatten();
    let asker = try_pair!(asker(&ctx, "theodore.task.messages"));
    drop(ctx);
    let control = try_pair!(BackgroundTasks::of(&lua).subagent(asker, &id));
    let history = Arc::clone(&control.transcript().load().messages);
    Ok((
        Some(newest_messages_table(&lua, &history, last).await?),
        None,
    ))
}

lua_table! {
    /// The subagents of the focused session and their transcripts. Tasks are
    /// spawned by the `task` tool and addressed by an id that survives a reload.
    /// Without an interactive UI every function returns
    /// `nil, "no interactive UI attached"`, except the ones that take a tool
    /// handler's ctx: they reach the background tasks its agent moved.
    "theodore.task" => pub(crate) fn create_task_table(
        tx: Option<UnboundedSender<UiAction>>,
        perms: &PluginPermissions,
    ),
    DOCS [list(tx), focus(tx), remove(perms, tx), stop(tx), send, messages(perms)]
}
