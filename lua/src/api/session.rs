//! `theodore.session`: host session primitives. Session management round-trips to
//! the UI event loop, which owns live runtimes and storage. `notify` posts
//! directly to the agent mailbox so synchronous callbacks can use it.
//!
//! Transcripts cross into Lua in the serde shape of [`Message`], the same
//! document `project session export` prints. The one difference is an image
//! block's `source`, which is a `theodore.image.Image` sharing the payload.

use std::collections::HashSet;
use std::sync::Arc;

use agent::agent::{SessionExport, live_header, live_history, live_snapshot};
use agent::session::{StoredSession, store_new};
use agent::{SessionMailbox, Transcript};
use lua_macro::{lua_fn, lua_table};
use providers::{ContentBlock, Message, Role};
use storage::StateDir;
use storage::id::ProjectId;
use storage::paths::session_data_dir;
use mlua::{IntoLua, Lua, LuaSerdeExt, Result as LuaResult, Table, Value};
use serde_json::{Map, Value as JsonValue};
use tokio::sync::mpsc::UnboundedSender;
use tokio::task::{spawn_blocking, yield_now};

use crate::api::image::LuaImage;
use crate::api::util::command::{
    NO_UI_ERR, SessionRequest, UiAction, ui_json_roundtrip, ui_reachable, ui_roundtrip,
};
use crate::api::util::convert::{TableExt, json_to_lua, json_to_lua_exact, lua_to_json};
use crate::api::util::pair::{Pair, err_pair, pair, try_pair};
use crate::plugin_permissions::{Permission, PluginPermissions, require};
use crate::runtime::Lineage;
use crate::session_snapshot::SessionSnapshot;

/// Answers `theodore.session.read` for a driver that has no UI to ask. Takes the
/// optional session id from Lua and returns a serialized
/// [`crate::SessionSnapshot`].
pub type SessionSnapshotFn =
    Box<dyn Fn(Option<&str>) -> Result<serde_json::Value, String> + Send + Sync + 'static>;

pub struct SessionSnapshotSlot(pub SessionSnapshotFn);

const BLANK_NOTIFY_ERR: &str = "text must not be blank";
const SESSION_REQUIRED_ERR: &str = "session is required";
const NOT_LIVE_ERR: &str = "session not live";
const NO_FOCUSED_ERR: &str = "no focused session";
const EMPTY_ARRAY_ERR: &str =
    "expected an array, got an empty table (copy with theodore.deepcopy to keep it a list)";
/// Tables built between two yields, so a long history never holds the
/// shared Lua thread near its budget.
const MESSAGES_PER_YIELD: usize = 256;
const MESSAGES_KEY: &str = "messages";
const CONTENT_KEY: &str = "content";
const SOURCE_KEY: &str = "source";
const TYPE_KEY: &str = "type";
const BLOCK_IMAGE: &str = "image";

const ID_KEY: &str = "id";
const NR_KEY: &str = "nr";
const NAME_KEY: &str = "name";
const FALLBACK_SUBAGENT_NAME: &str = "subagent";
const CWD_KEY: &str = "cwd";
const PROMPT_KEY: &str = "prompt";
const FOCUS_KEY: &str = "focus";
/// What makes the chat input run a line on Enter rather than send it.
const RUN_PREFIXES: [char; 2] = ['/', '!'];
const QUIT_WORD: &str = "quit";
/// What `new` takes from the export document. Anything else is ignored, like
/// an importer ignores unknown envelope fields, so a newer export still goes
/// back in.
const DOCUMENT_KEYS: [&str; 8] = [
    "format",
    "model",
    "mode",
    "thinking",
    "fast",
    "title",
    "facts",
    MESSAGES_KEY,
];

/// Rewind and fork put a user turn back in the chat input, and Enter runs it
/// as if a plugin that could send prompts wrote it. So a turn that runs
/// needs what sending it took, which an import alone does not prove.
fn runs_on_enter(message: &Message) -> bool {
    message.role == Role::User
        && !message.is_from_host()
        && !message.is_context_update()
        && message.user_text().is_some_and(|text| {
            let text = text.trim();
            text.starts_with(RUN_PREFIXES) || text == QUIT_WORD
        })
}

pub(crate) fn not_live(session: ProjectId) -> String {
    format!("{NOT_LIVE_ERR}: {session}")
}

/// Some calls must name their session. Falling back to the focused tab would
/// make them follow the user from tab to tab.
pub(crate) fn required_session(opts: Option<&Table>) -> LuaResult<Result<ProjectId, String>> {
    let Some(raw) = opts
        .map(|t| t.opt::<String>("session"))
        .transpose()?
        .flatten()
    else {
        return Ok(Err(SESSION_REQUIRED_ERR.to_owned()));
    };
    Ok(raw.parse::<ProjectId>().map_err(|e| e.to_string()))
}

/// The UI answers stored reads from its own state dir. Without one, an
/// embedder may pin it as app data, else it resolves like the CLI's.
fn state_dir(lua: &Lua) -> Result<StateDir, String> {
    match lua.app_data_ref::<StateDir>() {
        Some(dir) => Ok(dir.clone()),
        None => StateDir::resolve().map_err(|e| e.to_string()),
    }
}

/// Reads a stored session off the Lua thread without claiming it, so one
/// another project has open still answers. `answer` runs off the thread too, so
/// a long transcript is never dropped on it.
async fn from_disk<T: Send + 'static>(
    lua: &Lua,
    id: ProjectId,
    answer: impl FnOnce(StoredSession) -> Result<T, String> + Send + 'static,
) -> Result<T, String> {
    let dir = state_dir(lua)?;
    spawn_blocking(move || answer(StoredSession::read_only(id, &dir).map_err(|e| e.to_string())?))
        .await
        .map_err(|e| e.to_string())
        .flatten()
}

async fn roundtrip(
    lua: Lua,
    tx: Option<UnboundedSender<UiAction>>,
    req: SessionRequest,
) -> LuaResult<Pair<Value>> {
    ui_json_roundtrip(&lua, tx.as_ref(), |reply_tx| UiAction::Session {
        req,
        reply_tx,
    })
    .await
}

/// Lists sessions stored for the current project. Answered from a
/// background scan, so a slow disk never blocks the UI.
///
/// @return (table|nil, string|nil) Array of `{id, title, updated_at}`, or nil and an error.
/// @example
/// local stored, err = theodore.session.list()
#[lua_fn]
async fn list(lua: Lua, #[ctx] tx: Option<UnboundedSender<UiAction>>) -> LuaResult<Pair<Value>> {
    roundtrip(lua, tx, SessionRequest::List).await
}

/// Lists the sessions currently running in this UI. Status is "working",
/// "needs_input", or "idle". Background work a turn moved out keeps the
/// session "working" until its result is in, with no "idle" in between.
/// A "needs_input" session has `attention`, text that says what it waits
/// on, like "Permission requested: bash". The wording can change between
/// releases, so show it and do not parse it. Other sessions have none.
/// `resumable` is true once the session has a transcript `project -r <id>` can
/// open.
///
/// @return (table|nil, string|nil) Array of `{id, title, status, attention, resumable, updated_at, focused}`, or nil and an error.
/// @example
/// local live, err = theodore.session.live()
#[lua_fn]
async fn live(lua: Lua, #[ctx] tx: Option<UnboundedSender<UiAction>>) -> LuaResult<Pair<Value>> {
    roundtrip(lua, tx, SessionRequest::Live).await
}

/// A session no host here answers for: one a headless driver runs from what
/// it publishes, any other from disk without claiming it.
async fn unhosted_snapshot(lua: &Lua, raw: &str) -> Result<JsonValue, String> {
    let id = raw.parse::<ProjectId>().map_err(|e| e.to_string())?;
    let snapshot = match live_header(id) {
        Some(header) => SessionSnapshot::live_headless(id, Arc::unwrap_or_clone(header)),
        None => from_disk(lua, id, |session| Ok(SessionSnapshot::stored(&session))).await?,
    };
    serde_json::to_value(snapshot).map_err(|e| e.to_string())
}

/// One-call snapshot of a session: queue, usage, context, mode, and
/// status. Reads the focused session, or the one you name in `session`: a
/// background tab, or a stored session nothing has open.
///
/// Metadata only, so it needs no permission. Not to be confused with the
/// `session_read` permission, which guards transcript content
/// (`theodore.session.export`, `theodore.session.messages`).
///
/// The returned table:
/// ```text
/// {
///   id, cwd, model, mode = "build" | "plan",
///   thinking, fast,    -- nil under headless drivers
///   status = "idle" | "working" | "needs_input" | "stored",
///   focused, updated_at,
///   usage = { input_tokens, output_tokens, cache_creation_input_tokens, cache_read_input_tokens },
///   context_size,
///   context_window,    -- nil for a stored session
///   queue = { count }, -- nil under headless drivers and for a stored session
///   title,             -- nil under headless drivers
/// }
/// ```
///
/// `status` is `"stored"` for a session nothing here runs. Its `model` is the
/// one it was saved with, resolved only when it opens.
///
/// `usage` includes subagent spend. `context_size` is the main
/// session's own, since a subagent runs its own window.
///
/// @param opts table? `session` (string?) Session id, live or stored. Defaults to the focused one.
/// @return (table|nil, string|nil) Snapshot table, or nil and an error.
/// @example
/// local s = theodore.session.read()
/// if s.context_size > s.context_window * 0.8 then
///   theodore.notify("context is nearly full")
/// end
#[lua_fn]
async fn read(
    lua: Lua,
    #[ctx] tx: Option<UnboundedSender<UiAction>>,
    opts: Option<Table>,
) -> LuaResult<Pair<Value>> {
    let id = match opts {
        Some(t) => t.opt::<String>("session")?,
        None => None,
    };
    // A headless driver installs a provider for the one session it runs. The
    // UI leaves the slot empty and answers from its event loop, which owns
    // the live runtimes. The slot is asked in its own statement, so its
    // borrow ends before anything below parks the task.
    let headless = lua
        .app_data_ref::<SessionSnapshotSlot>()
        .map(|slot| (slot.0)(id.as_deref()));
    // An id no host answers for may still be another driver's, or stored.
    let reply = match (headless, id) {
        (Some(Err(_)), Some(id)) => unhosted_snapshot(&lua, &id).await,
        (Some(reply), _) => reply,
        (None, id) => {
            let asked = ui_roundtrip(tx.as_ref(), |reply_tx| UiAction::Session {
                req: SessionRequest::Read { id: id.clone() },
                reply_tx,
            })
            .await;
            match (asked, id) {
                (Ok(reply), _) => reply,
                (Err(NO_UI_ERR), Some(id)) => unhosted_snapshot(&lua, &id).await,
                (Err(e), _) => Err(e.to_owned()),
            }
        }
    };
    let snapshot = try_pair!(reply);
    Ok((Some(json_to_lua(&lua, &snapshot)?), None))
}

/// The focused tab, or under a headless driver the one session it runs.
async fn focused_session(
    lua: &Lua,
    tx: Option<&UnboundedSender<UiAction>>,
) -> Result<String, String> {
    // Asked in its own statement, so the borrow of the app data ends before
    // the roundtrip below parks the task.
    let headless = lua
        .app_data_ref::<SessionSnapshotSlot>()
        .map(|slot| (slot.0)(None));
    let snapshot = match headless {
        Some(snapshot) => snapshot?,
        None => {
            ui_roundtrip(tx, |reply_tx| UiAction::Session {
                req: SessionRequest::Current,
                reply_tx,
            })
            .await??
        }
    };
    // The UI answers with the bare id, a headless driver with its snapshot.
    snapshot
        .get("id")
        .unwrap_or(&snapshot)
        .as_str()
        .map(str::to_owned)
        .ok_or_else(|| NO_FOCUSED_ERR.to_owned())
}

async fn named_or_focused(
    lua: &Lua,
    tx: Option<&UnboundedSender<UiAction>>,
    id: Option<String>,
) -> Result<ProjectId, String> {
    let raw = match id {
        Some(id) => id,
        None => focused_session(lua, tx).await?,
    };
    raw.parse::<ProjectId>().map_err(|e| e.to_string())
}

/// A live session from memory, unsaved messages included, any other from
/// disk. The UI answers for its tabs. A headless driver publishes its
/// session's settings next to the transcript, so a session it has not saved
/// yet reads too.
async fn session_export(
    lua: &Lua,
    tx: Option<&UnboundedSender<UiAction>>,
    id: ProjectId,
) -> Result<SessionExport, String> {
    match ui_roundtrip(tx, |reply_tx| UiAction::ExportSession { id, reply_tx }).await {
        Ok(reply) => return reply,
        Err(e) if e != NO_UI_ERR => return Err(e.to_owned()),
        Err(_) => {}
    }
    if let Some(snapshot) = live_snapshot(id)
        && let Some(header) = live_header(id)
    {
        return Ok(SessionExport::live(Arc::unwrap_or_clone(header), &snapshot));
    }
    from_disk(lua, id, |stored| Ok(SessionExport::stored(stored))).await
}

/// The serde shape, nulls as `theodore.NIL`. An image block is built around a
/// handle on its payload, which is never copied, not even into JSON.
pub(crate) fn message_table(lua: &Lua, message: &Message) -> LuaResult<Value> {
    let envelope = message.with_content(Vec::new());
    let json = serde_json::to_value(&envelope).map_err(mlua::Error::external)?;
    let table = lua.unpack::<Table>(json_to_lua_exact(lua, &json)?)?;
    let content = lua.create_table_with_capacity(message.content.len(), 0)?;
    for (index, block) in message.content.iter().enumerate() {
        content.raw_set(index + 1, block_table(lua, block)?)?;
    }
    content.set_metatable(Some(lua.array_metatable()))?;
    table.set(CONTENT_KEY, content)?;
    Ok(Value::Table(table))
}

fn block_table(lua: &Lua, block: &ContentBlock) -> LuaResult<Value> {
    let ContentBlock::Image { source } = block else {
        let json = serde_json::to_value(block).map_err(mlua::Error::external)?;
        return json_to_lua_exact(lua, &json);
    };
    let table = lua.create_table_with_capacity(0, 2)?;
    table.set(TYPE_KEY, BLOCK_IMAGE)?;
    table.set(
        SOURCE_KEY,
        lua.create_userdata(LuaImage::from_source(source.clone()))?,
    )?;
    Ok(Value::Table(table))
}

/// Tagged as an array, so an empty history still encodes as `[]`.
async fn messages_table(lua: &Lua, messages: &[Message]) -> LuaResult<Table> {
    let out = lua.create_table_with_capacity(messages.len(), 0)?;
    for (index, message) in messages.iter().enumerate() {
        if index > 0 && index % MESSAGES_PER_YIELD == 0 {
            yield_now().await;
        }
        out.raw_set(index + 1, message_table(lua, message)?)?;
    }
    out.set_metatable(Some(lua.array_metatable()))?;
    Ok(out)
}

/// The newest `last` of {messages}, or all of them.
pub(crate) async fn newest_messages_table(
    lua: &Lua,
    messages: &[Message],
    last: Option<usize>,
) -> LuaResult<Table> {
    let skip = last.map_or(0, |n| messages.len().saturating_sub(n));
    messages_table(lua, &messages[skip..]).await
}

async fn transcript_table(lua: &Lua, export: SessionExport) -> LuaResult<Table> {
    let envelope = serde_json::to_value(export.envelope()).map_err(mlua::Error::external)?;
    let table = lua.unpack::<Table>(json_to_lua_exact(lua, &envelope)?)?;
    table.set(MESSAGES_KEY, messages_table(lua, &export.messages).await?)?;
    Ok(table)
}

/// Reads a session as the document `project session export` prints, the same
/// table `theodore.session.new` takes back:
///
/// ```text
/// { format, model, mode, thinking, fast, title, facts, messages }
/// ```
///
/// `messages` is what `theodore.session.messages` returns. `facts` is the date,
/// working directory, model, instructions and hints the model was last told,
/// nil when the session never ran. A live session is read from memory,
/// unsaved messages included, any other from disk without claiming it, so a
/// session another project has open can be read too.
///
/// JSON null comes back as `theodore.NIL` and arrays are tagged, so
/// `theodore.session.export(...)` encodes to the same document as the CLI file.
/// Copy it with `theodore.deepcopy` before editing, which keeps both intact.
///
/// @param opts table? `session` (string?) Session id, live or stored. Defaults to the focused one.
/// @return (table|nil, string|nil) The document, or nil and an error.
/// @example
/// local doc = assert(theodore.session.export({ session = theodore.session.current() }))
/// theodore.fs.write("/tmp/session.json", theodore.json.encode(doc))
#[lua_fn(guard = SessionRead)]
async fn export(
    lua: Lua,
    #[ctx] tx: Option<UnboundedSender<UiAction>>,
    opts: Option<Table>,
) -> LuaResult<Pair<Table>> {
    let id = match &opts {
        Some(opts) => opts.opt::<String>("session")?,
        None => None,
    };
    let session = try_pair!(named_or_focused(&lua, tx.as_ref(), id).await);
    let session_export = try_pair!(session_export(&lua, tx.as_ref(), session).await);
    Ok((Some(transcript_table(&lua, session_export).await?), None))
}

/// Reads a session's transcript, oldest first: everything the model has
/// been sent so far, tool calls and results included. Read only.
///
/// Each message has the same shape as in the session file:
///
/// ```text
/// { role = "user" | "assistant", kind, facts?, display_text?, receipts?, settles?, partial?, created_at?, content = { blocks } }
/// ```
///
/// `kind` is `"turn"` for something the user or the model said,
/// `"observation"` for a report sent to the model as a user message, like
/// `theodore.session.notify`, and `"context_update"` for a change since the
/// system prompt was built (date, model, plan mode, ...), which carries the
/// changed `facts`. `display_text` is what the UI shows instead of the
/// content: nil shows the content, `""` hides the message (a nudge, a
/// compaction note). `receipts` lists the calls whose results in this
/// message moved to the background, and `settles` = `{ task, end }` marks the
/// notice that answered one, with `end` one of `"finished"`, `"failed"`,
/// `"cancelled"` or `"lost"`. `partial` has the same shape and marks a notice
/// that answered one piece early, like one call of a moved batch, and left
/// the receipt open. `created_at` is when the message was appended, in epoch
/// milliseconds, and nil for messages saved before the field existed.
/// `content` lists blocks:
///
/// ```text
/// { type = "text", text }
/// { type = "thinking", thinking, signature? }
/// { type = "redacted_thinking", data }
/// { type = "tool_use", id, name, input, thought_signature? }
/// { type = "tool_result", tool_use_id, content, is_error? }
/// { type = "image", source = theodore.image.Image }
/// ```
///
/// `signature`, `thought_signature` and `data` are opaque:
/// pass them through untouched. A block type this build does not know comes
/// as its raw table. JSON null is `theodore.NIL`.
///
/// A live session is read from memory, unsaved messages included, any other
/// from disk.
///
/// @param opts table? Options:
///   `session` (string?) Session id, live or stored. Defaults to the focused one.
///   `window` (string?) `"current"` or an archive id from `theodore.session.windows`.
///     Defaults to the current window.
///   `last` (integer?) only the newest `last` messages.
/// @return (table|nil, string|nil) Array of messages, or nil and an error.
/// @example
/// local msgs = theodore.session.messages({ last = 1 })
/// local last = msgs and msgs[1]
/// if last and last.role == "assistant" and last.content[1].type == "text" then
///   print(last.content[1].text)
/// end
#[lua_fn(guard = SessionRead)]
async fn messages(
    lua: Lua,
    #[ctx] tx: Option<UnboundedSender<UiAction>>,
    opts: Option<Table>,
) -> LuaResult<Pair<Table>> {
    let (id, last) = match &opts {
        Some(opts) => (
            opts.opt::<String>("session")?,
            opts.opt::<usize>("last")?,
        ),
        None => (None, None),
    };
    let session = try_pair!(named_or_focused(&lua, tx.as_ref(), id).await);
    let history = match live_history(session) {
        Some(history) => history,
        None => try_pair!(session_export(&lua, tx.as_ref(), session).await).messages,
    };
    Ok((
        Some(newest_messages_table(&lua, &history, last).await?),
        None,
    ))
}

/// Returns the id of the focused session. Under `project -p` and the sdk,
/// that is the one session they run.
///
/// @return (string|nil, string|nil) Session id, or nil and an error.
/// @example
/// local id = theodore.session.current()
#[lua_fn]
async fn current(
    lua: Lua,
    #[ctx] tx: Option<UnboundedSender<UiAction>>,
) -> LuaResult<Pair<String>> {
    Ok(pair(focused_session(&lua, tx.as_ref()).await))
}

/// Returns this plugin's data directory for a session,
/// `state/sessions/data/<session>/<plugin>/`. Deleting the session deletes
/// it. The directory may not exist yet, so create it with `theodore.fs.mkdir`
/// before the first write. Writing there needs `fs_write` like any other path.
///
/// @param opts table? Options:
///   `session` (string?) Session id. Defaults to the session the calling
///     agent serves (so a tool in a background tab gets that tab's
///     directory), else the focused one.
/// @return (string|nil, string|nil) The directory path, or nil and an error.
/// @example
/// local dir, err = theodore.session.data_dir()
/// if dir then
///   theodore.fs.mkdir(dir, { parents = true })
///   theodore.fs.write(theodore.fs.joinpath(dir, "scratch.md"), text)
/// end
#[lua_fn]
async fn data_dir(
    lua: Lua,
    #[ctx] plugin: Arc<str>,
    #[ctx] tx: Option<UnboundedSender<UiAction>>,
    opts: Option<Table>,
) -> LuaResult<Pair<String>> {
    let named = match &opts {
        Some(opts) => opts.opt::<String>("session")?,
        None => None,
    };
    let path: Result<String, String> = async {
        let named = named
            .map(|raw| raw.parse::<ProjectId>().map_err(|e| e.to_string()))
            .transpose()?;
        let session = match named.or_else(|| Lineage::current(&lua).session) {
            Some(id) => id,
            None => focused_session(&lua, tx.as_ref())
                .await?
                .parse::<ProjectId>()
                .map_err(|e| e.to_string())?,
        };
        let state = state_dir(&lua)?;
        Ok(session_data_dir(state.path(), session)
            .join(&*plugin)
            .display()
            .to_string())
    }
    .await;
    Ok(pair(path))
}

/// Reads the subagent transcripts, in spawn order.
///
/// Each entry is:
/// ```text
/// {
///   id,       -- the `tool_use` id that spawned it, unique in the session
///   nr,       -- 1-based number in the stored subagent list
///   name,     -- the task description that spawned it, or "subagent"
///   messages, -- same shape as `theodore.session.messages`
/// }
/// ```
///
/// Only the TUI stores subagent transcripts. Sessions run by `project -p`, the
/// SDK or ACP give an empty list. Transcripts come from disk, so a running
/// subagent shows only the turns saved so far.
///
/// @param opts table? Options:
///   `session` (string?) Session id, live or stored. Defaults to the focused one.
/// @return (table|nil, string|nil) Array of subagents, or nil and an error.
/// @example
/// for _, sub in ipairs(assert(theodore.session.subagents())) do
///   print(sub.id, sub.nr, sub.name, #sub.messages)
/// end
#[lua_fn(guard = SessionRead)]
async fn subagents(
    lua: Lua,
    #[ctx] tx: Option<UnboundedSender<UiAction>>,
    opts: Option<Table>,
) -> LuaResult<Pair<Table>> {
    let id = match &opts {
        Some(opts) => opts.opt::<String>("session")?,
        None => None,
    };
    let session = try_pair!(named_or_focused(&lua, tx.as_ref(), id).await);
    let live = live_history(session);
    let live_exists = live.is_some();
    let dir = try_pair!(state_dir(&lua));
    let read = spawn_blocking(move || {
        StoredSession::read_only(session, &dir).map_err(|e| e.to_string()).ok()
    })
    .await
    .map_err(mlua::Error::external)?;
    let session_stored = read;
    if session_stored.is_none() && !live_exists {
        return Ok(err_pair(format!("session not found: {session}")));
    }
    let window = session_stored.as_ref();
    let table = subagents_table(&lua, window, &[]).await?;
    Ok((Some(table), None))
}

async fn subagents_table(
    lua: &Lua,
    window: Option<&StoredSession>,
    attach: &[String],
) -> LuaResult<Table> {
    let out = lua.create_table_with_capacity(attach.len(), 0)?;
    let attached: HashSet<&str> = attach.iter().map(String::as_str).collect();
    let meta = window.map(StoredSession::subagents).unwrap_or_default();
    let mut index = 1;
    for (position, subagent) in meta.iter().enumerate() {
        if !attached.contains(subagent.tool_use_id.as_str()) {
            continue;
        }
        let Some(messages) = window.and_then(|s| s.subagent_messages().get(&subagent.tool_use_id))
        else {
            continue;
        };
        out.raw_set(
            index,
            subagent_table(
                lua,
                &subagent.tool_use_id,
                position + 1,
                &subagent.name,
                messages,
            )
            .await?,
        )?;
        index += 1;
    }
    let mut unlisted: Vec<&str> = attach
        .iter()
        .map(String::as_str)
        .filter(|id| !meta.iter().any(|subagent| subagent.tool_use_id == *id))
        .collect();
    unlisted.sort_unstable();
    for (position, id) in unlisted.into_iter().enumerate() {
        let Some(messages) = window.and_then(|s| s.subagent_messages().get(id)) else {
            continue;
        };
        out.raw_set(
            index,
            subagent_table(
                lua,
                id,
                meta.len() + position + 1,
                FALLBACK_SUBAGENT_NAME,
                messages,
            )
            .await?,
        )?;
        index += 1;
    }
    out.set_metatable(Some(lua.array_metatable()))?;
    Ok(out)
}

async fn subagent_table(
    lua: &Lua,
    id: &str,
    nr: usize,
    name: &str,
    messages: &[Message],
) -> LuaResult<Table> {
    let table = lua.create_table_with_capacity(0, 4)?;
    table.set(ID_KEY, id)?;
    table.set(NR_KEY, nr)?;
    table.set(NAME_KEY, name)?;
    table.set(MESSAGES_KEY, messages_table(lua, messages).await?)?;
    Ok(table)
}

/// Switches the UI to the session with {id}.
///
/// @param id string Session id, as returned by `list()` or `live()`.
/// @return (boolean|nil, string|nil) true on success, or nil and an error.
/// @example
/// local _, err = theodore.session.focus(id)
#[lua_fn]
async fn focus(
    lua: Lua,
    #[ctx] tx: Option<UnboundedSender<UiAction>>,
    id: String,
) -> LuaResult<Pair<Value>> {
    roundtrip(lua, tx, SessionRequest::Focus { id }).await
}

/// Deletes a session and its stored history, cancelling it first if it
/// is running. The focused session cannot be deleted.
///
/// @param id string Session id to delete.
/// @return (boolean|nil, string|nil) true on success, or nil and an error.
/// @example
/// local _, err = theodore.session.delete(id)
#[lua_fn(guard = SessionWrite)]
async fn delete(
    lua: Lua,
    #[ctx] tx: Option<UnboundedSender<UiAction>>,
    id: String,
) -> LuaResult<Pair<Value>> {
    roundtrip(lua, tx, SessionRequest::Delete { id }).await
}

fn is_untagged_empty(lua: &Lua, table: &Table) -> bool {
    table.is_empty() && table.metatable().as_ref() != Some(&lua.array_metatable())
}

/// An untagged `{}` cannot say whether it was a list, and guessing one
/// wrong reaches the model, so it is refused with its path.
pub(crate) async fn messages_json(lua: &Lua, messages: &Table) -> LuaResult<Result<JsonValue, String>> {
    if is_untagged_empty(lua, messages) {
        return Ok(Err(format!("{MESSAGES_KEY}: {EMPTY_ARRAY_ERR}")));
    }
    let len = messages.raw_len();
    // Not a list. The conversion keeps every key, and the transcript parser
    // names what is wrong with it.
    if messages.pairs::<Value, Value>().count() != len {
        return Ok(Ok(lua_to_json(lua, &Value::Table(messages.clone()))?));
    }
    let mut out = Vec::with_capacity(len);
    for index in 0..len {
        if index > 0 && index % MESSAGES_PER_YIELD == 0 {
            yield_now().await;
        }
        let message: Value = messages.raw_get(index + 1)?;
        if let Value::Table(fields) = &message
            && let Value::Table(content) = fields.get::<Value>(CONTENT_KEY)?
            && is_untagged_empty(lua, &content)
        {
            return Ok(Err(format!(
                "{MESSAGES_KEY}[{index}].{CONTENT_KEY}: {EMPTY_ARRAY_ERR}"
            )));
        }
        out.push(lua_to_json(lua, &message)?);
    }
    Ok(Ok(JsonValue::Array(out)))
}

/// Exactly the export document's fields. The run options stay behind.
async fn document_json(lua: &Lua, opts: &Table) -> LuaResult<Result<JsonValue, String>> {
    let mut doc = Map::new();
    for key in DOCUMENT_KEYS {
        let value: Value = opts.get(key)?;
        let json = match &value {
            Value::Nil => continue,
            Value::Table(messages) if key == MESSAGES_KEY => {
                match messages_json(lua, messages).await? {
                    Ok(json) => json,
                    Err(e) => return Ok(Err(e)),
                }
            }
            _ => lua_to_json(lua, &value)?,
        };
        doc.insert(key.to_owned(), json);
    }
    Ok(Ok(JsonValue::Object(doc)))
}

/// Where a session lands without a UI: the project of the one session a
/// single-session driver (`project -p`, sdk) runs, so the project list and
/// `project -r` find it there, else where project runs. ACP holds many sessions, so
/// it gets the process's directory too, never one of its sessions picked by
/// how many happen to be open.
fn headless_cwd(lua: &Lua) -> Result<String, String> {
    let driver = lua
        .app_data_ref::<SessionSnapshotSlot>()
        .and_then(|slot| (slot.0)(None).ok())
        .and_then(|snapshot| snapshot.get(CWD_KEY)?.as_str().map(str::to_owned));
    if let Some(cwd) = driver {
        return Ok(cwd);
    }
    let cwd = std::env::current_dir().map_err(|e| e.to_string())?;
    Ok(cwd.to_string_lossy().into_owned())
}

/// Creates a session from the document `theodore.session.export` returns, or
/// from nothing.
///
/// Whatever the document leaves out is what a new tab would get: in the TUI
/// the focused tab's project, mode, thinking and fast, and the `default_model`
/// of the focused tab's provider from `providers.toml` (the focused tab's
/// model when that provider declares none), under `project -p`
/// `project -p` and sdk mode the project of the session they run, under ACP the
/// directory project runs in. Outside the TUI no model is stored, so the session
/// opens on the default model. A document with messages gets no permissions
/// (`yolo`, session rules) from either side. Without messages it is a new tab
/// like `Ctrl-N`, which keeps the focused tab's `yolo`.
///
/// Without `prompt` or `focus` the session is only stored, and
/// `theodore.session.focus(id)` opens it later. With either it opens in a tab.
/// A session is only stored once it has messages, so storing a document
/// with none left after repair fails. Pass `focus` to open a blank one
/// instead.
/// Headless drivers (`project -p`, ACP) have nothing to open it in, so there
/// `prompt` and `focus` answer `nil, "no interactive UI attached"` and store
/// nothing.
///
/// History is repaired the way a resume repairs it (orphan tool results go,
/// a dangling final tool call is closed) and anything else wrong is refused
/// with its location, like `messages[12].content[2]: ...` (0-based, as in
/// the JSON document). A block of a known type that does not parse, or one
/// without a `type`, is refused too, while one of a type this build does not
/// know is kept. Thinking blocks and `thought_signature` are dropped: they
/// are bound to a system prompt the new session will not have. `model` is
/// stored as given and resolved when the session opens, falling back with a
/// warning like any resume.
///
/// Image sources may be a `theodore.image.Image` or the
/// `{ type = "base64", media_type, data }` table `theodore.json` gives. An empty
/// table where a list belongs (`messages`, a message's `content`) is refused,
/// since nothing tells it from an empty object: copy with `theodore.deepcopy`,
/// which keeps the tag. Fields `new` does not know are ignored.
///
/// @param opts table? Optional fields:
///   `messages` (table) what `export` or `messages` return. A user turn
///     that starts with `/` or `!`, or is `exit`, needs the `agent`
///     permission too, since a rewind puts it back in the input for Enter
///     to run.
///   `facts` (table) what `export` returns: the date, working directory,
///     model, instructions and hints the model was last told.
///   `model` (string) model spec. Defaults to the `default_model` of the
///     focused tab's provider in `providers.toml` (the focused tab's model
///     when that provider declares none), else the default model when the
///     session opens.
///   `mode` (string) "build" or "plan".
///   `thinking` (string) spelled like the thinking setting.
///   `fast` (boolean) fast output mode, where the model supports it.
///   `title` (string) else generated from the history.
///   `prompt` (string) first user message to submit right away. Needs the
///     `agent` permission.
///   `focus` (boolean) switch the UI to the new session.
/// @return (string|nil, string|nil) New session id, or nil and an error.
/// @example
/// -- copy a session, keeping it in the background
/// local doc = assert(theodore.session.export({ session = id }))
/// local copy, err = theodore.session.new(doc)
///
/// -- start a fresh one right away
/// local id, err = theodore.session.new({ prompt = "fix the tests", focus = true })
#[lua_fn(guard = SessionWrite)]
async fn new(
    lua: Lua,
    #[ctx] tx: Option<UnboundedSender<UiAction>>,
    #[ctx] grants: PluginPermissions,
    opts: Option<Table>,
) -> LuaResult<Pair<Value>> {
    let opts = match opts {
        Some(opts) => opts,
        None => lua.create_table()?,
    };
    let prompt: Option<String> = opts.opt(PROMPT_KEY)?;
    let focus = opts.opt_bool(FOCUS_KEY).unwrap_or(false);
    if prompt.is_some() {
        require(&lua, &grants, Permission::Agent)?;
    }
    let opens = prompt.is_some() || focus;
    // Asked once: a UI that detaches after this fails the roundtrip below
    // instead of having an opening call quietly stored.
    let has_ui = ui_reachable(tx.as_ref());
    if opens && !has_ui {
        return Ok(err_pair(NO_UI_ERR));
    }
    let doc = try_pair!(document_json(&lua, &opts).await?);
    // Off the Lua thread, since parsing a long history is real work.
    let parsed = spawn_blocking(move || serde_json::from_value::<Transcript>(doc))
        .await
        .map_err(mlua::Error::external)?;
    let transcript = try_pair!(parsed.map_err(|e| e.to_string()));
    if transcript.messages.iter().any(runs_on_enter) {
        require(&lua, &grants, Permission::Agent)?;
    }
    if has_ui {
        let req = SessionRequest::New {
            transcript: Box::new(transcript),
            prompt,
            focus,
        };
        return roundtrip(lua, tx, req).await;
    }
    let base = StoredSession::new("", &try_pair!(headless_cwd(&lua)));
    let dir = try_pair!(state_dir(&lua));
    let id = try_pair!(
        spawn_blocking(move || {
            let session = transcript.into_session(base).map_err(|e| e.to_string())?;
            store_new(session, &dir).map_err(|e| e.to_string())
        })
        .await
        .map_err(mlua::Error::external)?
    );
    Ok((Some(id.to_string().into_lua(&lua)?), None))
}

/// Sends {text} as a regular user prompt to a live session. The text is
/// never interpreted: slash commands, `exit`, and `!` shell prefixes are
/// all sent to the model verbatim. If the session is currently streaming,
/// the prompt is queued and picked up when the agent reaches it.
///
/// @param text string The prompt to send. Must not be blank.
/// @param opts table? Optional fields: session (string) id of a live
///   session; defaults to the focused one.
/// @return (string|nil, string|nil) "started" or "queued", or nil and an error.
/// @example
/// local state, err = theodore.session.prompt("run the tests", { session = id })
#[lua_fn(guard = [Agent, SessionWrite])]
async fn prompt(
    lua: Lua,
    #[ctx] tx: Option<UnboundedSender<UiAction>>,
    text: String,
    opts: Option<Table>,
) -> LuaResult<Pair<Value>> {
    let id = match opts {
        Some(opts) => opts.opt("session")?,
        None => None,
    };
    roundtrip(lua, tx, SessionRequest::Prompt { id, text }).await
}

/// Reports {text} to a live session or one of its subagents without creating
/// a user turn. The observation waits for the target's next agent run.
///
/// @param text string What to report. Must not be blank.
/// @param opts table Options:
///   `session` (string) id of a live session.
///   `task` (string?) send to this live subagent of `session` instead, by
///     the `data.id` that `TurnComplete` reports.
///   `wake` (boolean) start a TUI turn when it next becomes idle (default
///     false). Needs the `agent` permission.
///   `display` (string?) one-line note for the transcript, shown and saved
///     when the session's agent run accepts the report. Whitespace collapses
///     to single spaces and the note is cut to 256 bytes. Defaults to
///     nothing; the model reads only {text}.
/// @return (boolean|nil, string|nil) true, or nil and an error.
/// @example
/// theodore.session.notify("[monitor] deploy failed", { session = id, wake = true })
#[lua_fn(guard = SessionWrite)]
fn notify(
    lua: &Lua,
    #[ctx] grants: PluginPermissions,
    text: String,
    opts: Option<Table>,
) -> LuaResult<Pair<bool>> {
    let wake = opts
        .as_ref()
        .and_then(|t| t.opt_bool("wake"))
        .unwrap_or(false);
    if wake {
        require(lua, &grants, Permission::Agent)?;
    }
    if text.trim().is_empty() {
        return Ok(err_pair(BLANK_NOTIFY_ERR));
    }
    let session_id = try_pair!(required_session(opts.as_ref())?);
    let display = opts
        .as_ref()
        .map(|t| t.opt::<String>("display"))
        .transpose()?
        .flatten();
    let task = opts
        .as_ref()
        .map(|t| t.opt::<String>("task"))
        .transpose()?
        .flatten();
    let notified = match task {
        Some(task) => {
            SessionMailbox::notify_task(session_id, &task, text, display.as_deref(), wake)
        }
        None => SessionMailbox::notify(session_id, text, display.as_deref(), wake),
    };
    match notified {
        Ok(()) => Ok((Some(true), None)),
        Err(error) => Ok(err_pair(error)),
    }
}

/// Switches a live session between plan and build mode. Entering plan mode
/// allocates the session's plan file if it has none.
///
/// A session that is mid-plan answers the next prompt with another draft of
/// the plan. Set `"build"` first and that prompt implements it.
///
/// @param mode string "build" or "plan".
/// @param opts table? Options:
///   session (string) id of a live session, defaults to the focused one.
/// @return (boolean|nil, string|nil) true, or nil and an error.
/// @example
/// theodore.session.set_mode("build", { session = opts.session })
/// theodore.session.prompt("Implement the plan at `" .. opts.path .. "`.", { session = opts.session })
#[lua_fn(guard = SessionSettings)]
async fn set_mode(
    lua: Lua,
    #[ctx] tx: Option<UnboundedSender<UiAction>>,
    mode: String,
    opts: Option<Table>,
) -> LuaResult<Pair<Value>> {
    let id = match opts {
        Some(opts) => opts.opt("session")?,
        None => None,
    };
    roundtrip(lua, tx, SessionRequest::SetMode { id, mode }).await
}

/// Asks a live session to compact its history, like `/compact`.
///
/// Returns once the request is queued. A running agent compacts before its
/// next model request. The TUI compacts an idle session right away, and
/// other hosts wait for its next run. A second request fails until the
/// first is taken. `agent.compact.before` sees it with reason `requested`
/// and can still steer or skip it. `"CompactionDone"` reports the result.
///
/// @param opts table Options:
///   session (string) id of a live session.
///   task (string?) compact this live subagent of `session` instead, by
///     the `data.id` that `TurnComplete` reports.
///   instructions (string?) guidance for this one summary, like
///     `/compact <text>`.
/// @return (boolean|nil, string|nil) true once queued, or nil and an error.
/// @example
/// theodore.session.request_compact({
///   session = ctx:session_id(),
///   instructions = "keep the failing test names",
/// })
#[lua_fn(guard = [Agent, SessionWrite])]
fn request_compact(_lua: &Lua, opts: Option<Table>) -> LuaResult<Pair<bool>> {
    let session_id = try_pair!(required_session(opts.as_ref())?);
    let task = opts
        .as_ref()
        .map(|t| t.opt::<String>("task"))
        .transpose()?
        .flatten();
    let instructions = opts
        .as_ref()
        .map(|t| t.opt::<String>("instructions"))
        .transpose()?
        .flatten();
    let queued = match task {
        Some(task) => SessionMailbox::request_compact_task(session_id, &task, instructions),
        None => SessionMailbox::request_compact(session_id, instructions),
    };
    match queued {
        Ok(()) => Ok((Some(true), None)),
        Err(error) => Ok(err_pair(error)),
    }
}

/// Renames a session, live or stored.
///
/// @param opts table Required fields: id (string) session to rename;
///   title (string) the new title.
/// @return (boolean|nil, string|nil) true on success, or nil and an error.
/// @example
/// local _, err = theodore.session.set_title({ id = id, title = "refactor" })
#[lua_fn(guard = SessionSettings)]
async fn set_title(
    lua: Lua,
    #[ctx] tx: Option<UnboundedSender<UiAction>>,
    opts: Table,
) -> LuaResult<Pair<Value>> {
    let req = SessionRequest::SetTitle {
        id: opts.get::<String>("id")?,
        title: opts.get::<String>("title")?,
    };
    roundtrip(lua, tx, req).await
}

lua_table! {
    /// Host session primitives. The interactive UI can run several sessions
    /// at once. These functions list, create, focus, rename, and delete them.
    ///
    /// Without a UI, most functions return `nil, "no interactive UI attached"`.
    /// `current`, `read`, `export`, `messages`, `windows`, `subagents`,
    /// `notify` and `new` without `prompt` or `focus` still work. ACP has no
    /// focused session, so there `current` fails and the read functions need
    /// `session`. Hook and event payloads carry it as `session_id`.
    "theodore.session" => pub(crate) fn create_session_table(
        tx: Option<UnboundedSender<UiAction>>,
        perms: &PluginPermissions,
        grants: PluginPermissions,
        plugin: Arc<str>,
    ),
    DOCS [
        list(tx), live(tx), current(tx), read(tx), export(perms, tx), messages(perms, tx),
        subagents(perms, tx), focus(tx), delete(perms, tx),
        new(perms, tx, grants), prompt(perms, tx), notify(perms, grants), set_mode(perms, tx),
        request_compact(perms), set_title(perms, tx), data_dir(plugin, tx),
    ]
}
