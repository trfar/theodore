//! Top-level entries directly on the `project` global: `defer_fn` (a
//! UI-scoped timer for "run this after N ms, not tied to my task") and
//! `notify` (a one-line notice whose default any plugin can swap via
//! `theodore.set_notify_handler`).

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use lua_macro::{lua_class, lua_fn, lua_table};
use mlua::{Function, Lua, RegistryKey, Result as LuaResult, Table, Value};
use tokio::sync::mpsc::UnboundedSender;
use tokio_util::sync::CancellationToken;

use crate::api::util::command::{UiAction, ui_send};
use crate::api::util::convert::TableExt;
use crate::docs::FnDoc;
use crate::plugin_permissions::Ceiling;
use crate::runtime::{DeferQueue, DeferredCallback};

/// How deep `theodore.deepcopy` follows nested tables before it gives up, so it
/// never overflows the stack. With `noref` set, this is also where a cycle
/// stops. Matches Lua's own limit on nested C calls.
const MAX_DEEPCOPY_DEPTH: usize = 200;
const DEEPCOPY_TOO_DEEP_ERR: &str = "deepcopy: tables nested deeper than";

/// The one `theodore.notify` override for the whole process. `create_theodore_global`
/// runs per plugin load, so an override stored on the `project` table itself would
/// only ever reach the plugin that installed it. The owner's name rides along
/// so [`clear_notify_handler`] can hand the slot back when that plugin is
/// unloaded, instead of leaving everyone calling into a dead env.
#[derive(Default)]
pub(crate) struct NotifyHandler(Option<(Arc<str>, RegistryKey)>);

/// Run {callback} once after {ms} milliseconds. It fires even if the tool
/// call that scheduled it has ended or was cancelled, which is what a
/// self-dismissing toast needs. For repeating work, use a
/// `theodore.async.sleep` loop inside `theodore.async.spawn`.
///
/// You get back a handle. Its `:stop()` cancels a callback that has not
/// fired yet, which is how you debounce: schedule, then stop and
/// reschedule on every new event. An error raised by the callback is
/// logged and dropped, since nobody is waiting for a result.
///
/// @param callback function Called with no arguments.
/// @param ms integer Delay in milliseconds. Zero fires on the next tick.
/// @return (theodore.Timer) Handle with `:stop()` to cancel before it fires.
/// @example
/// -- A toast that dismisses itself 4 seconds later:
/// local buf = theodore.ui.buf({ scratch = true })
/// buf:line("copied!")
/// local win = theodore.ui.open_win(buf, { split = "right", width = 20, height = 3 })
/// theodore.defer_fn(function() win:close() end, 4000)
///
/// -- Repaint only after the user has stopped typing for half a second:
/// local pending
/// local function repaint_soon()
///   if pending then
///     pending:stop()
///   end
///   pending = theodore.defer_fn(repaint, 500)
/// end
#[lua_fn]
fn defer_fn(lua: &Lua, #[ctx] plugin: Arc<str>, callback: Function, ms: u64) -> LuaResult<Timer> {
    let queue = lua
        .app_data_ref::<DeferQueue>()
        .ok_or_else(|| mlua::Error::runtime("defer queue not initialized"))?;
    let func = lua.create_registry_value(callback)?;
    let cancel = queue.timer_token(&plugin);
    let ceiling = Ceiling::current_for(lua, &plugin);
    if let Err(rejected) = queue.push(DeferredCallback {
        func,
        delay: Duration::from_millis(ms),
        plugin,
        cancel: cancel.clone(),
        ceiling,
    }) {
        // Reclaim the registry slot, the runtime never got the callback.
        let _ = lua.remove_registry_value(rejected.func);
        return Err(mlua::Error::runtime("defer queue closed"));
    }
    Ok(Timer { cancel })
}

/// Handle returned by `theodore.defer_fn`. Stopping it ends the timer's wait, so
/// the callback never runs.
pub(crate) struct Timer {
    cancel: CancellationToken,
}

/// Cancel the pending callback. Safe to call more than once, and does
/// nothing once the callback has already run.
///
/// @return
/// @example
/// local h = theodore.defer_fn(function() rebuild() end, 300)
/// h:stop()
#[lua_fn]
fn stop(_lua: &Lua, this: &Timer) -> LuaResult<()> {
    this.cancel.cancel();
    Ok(())
}

lua_class! {
    /// Handle returned by `theodore.defer_fn`. Its `:stop()` cancels the
    /// callback before it fires, which is what debouncing is built on.
    "theodore.Timer" => Timer, TIMER_DOCS [stop]
}

/// Show a one line notice. By default it goes to `theodore.ui.flash`, with
/// `{opts.title}` in front of the message when you pass one. Without a UI
/// (`project -p`, the sdk, ACP), the notice goes to the log.
///
/// There is one handler for the whole process. Once a plugin calls
/// `theodore.set_notify_handler`, notices from every plugin go through it.
/// That is how a UI plugin turns flashes into stacked toasts without
/// any of the callers knowing about it.
///
/// {level} reaches the handler untouched, and the default ignores it.
///
/// @param msg string Notice text.
/// @param level string? Optional. Severity name such as "info", "warn" or "error".
/// @param opts table? Optional. `title` (string) labels the notice. Free form otherwise.
/// @return
/// @example
/// theodore.notify("saved!")
/// theodore.notify("build failed", "error", { title = "make" })
#[lua_fn]
fn notify(
    lua: &Lua,
    #[ctx] tx: Option<UnboundedSender<UiAction>>,
    #[ctx] plugin: Arc<str>,
    msg: String,
    level: Option<String>,
    opts: Option<Table>,
) -> LuaResult<()> {
    let title = match &opts {
        Some(t) => t.opt::<String>("title")?,
        None => None,
    };
    let handler_fn = lua.app_data_ref::<NotifyHandler>().and_then(|slot| {
        let (_, key) = slot.0.as_ref()?;
        lua.registry_value::<Function>(key).ok()
    });
    if let Some(func) = handler_fn {
        // A broken override must not swallow the message, so fall through.
        match func.call::<()>((msg.clone(), level.clone(), opts)) {
            Ok(()) => return Ok(()),
            Err(e) => {
                tracing::warn!(error = %e, "theodore.notify handler failed; falling through to flash");
            }
        }
    }
    let text = match title {
        Some(title) => format!("{title}: {msg}"),
        None => msg,
    };
    if ui_send(tx.as_ref(), UiAction::Flash(text.clone())).is_err() {
        tracing::info!(plugin = %plugin, level = level.as_deref(), "{text}");
    }
    Ok(())
}

/// Install the handler that every `theodore.notify` call in the process goes
/// through, in place of the default flash. Pass `nil` to put the default
/// back.
///
/// The handler runs on the Lua thread, so keep it short and hand real
/// work to `theodore.async.run`. If it raises an error, the error is logged
/// and the notice falls back to `theodore.ui.flash`, so the user still sees
/// it. Unloading the plugin that installed the handler also restores the
/// default.
///
/// @param handler function|nil Handler `function(msg, level?, opts?)`, or nil.
/// @return
/// @example
/// local Toast = require("theodore.toast")
/// theodore.set_notify_handler(function(msg, level, opts)
///   Toast.show(msg, { title = opts and opts.title, level = level })
/// end)
#[lua_fn]
fn set_notify_handler(lua: &Lua, #[ctx] plugin: Arc<str>, handler: Value) -> LuaResult<()> {
    install_notify_handler(lua, plugin, handler)
}

/// Install a `theodore.notify` override into the shared slot. Reached both by
/// `set_notify_handler` and by the `theodore.notify = fn` sugar that the `project`
/// global's `__newindex` routes here.
pub(crate) fn install_notify_handler(lua: &Lua, plugin: Arc<str>, handler: Value) -> LuaResult<()> {
    // Validate the argument before touching the slot: a wrong-typed
    // handler must not silently clear a previously installed one.
    let new_key = match handler {
        Value::Nil => None,
        Value::Function(f) => Some((plugin, lua.create_registry_value(f)?)),
        _ => {
            return Err(mlua::Error::runtime(
                "set_notify_handler expects a function or nil",
            ));
        }
    };
    let mut slot = lua
        .app_data_mut::<NotifyHandler>()
        .ok_or_else(|| mlua::Error::runtime("notify handler slot not initialized"))?;
    let old = std::mem::replace(&mut slot.0, new_key);
    if let Some((_, key)) = old {
        let _ = lua.remove_registry_value(key);
    }
    Ok(())
}

/// Hand the slot back when {plugin} is unloaded. Its handler closes over an
/// env that is going away, and nobody else knows to clean up after it.
pub(crate) fn clear_notify_handler(lua: &Lua, plugin: &str) {
    let Some(mut slot) = lua.app_data_mut::<NotifyHandler>() else {
        return;
    };
    if let Some((_, key)) = slot.0.take_if(|(owner, _)| &**owner == plugin) {
        let _ = lua.remove_registry_value(key);
    }
}

/// Copy {orig} and every table inside it, keeping each table's metatable.
/// That is what lets a copied empty array still encode as `[]` instead of
/// `{}`. Use it instead of a hand-rolled copy for anything you pass back to
/// project. Table keys are copied too. Functions, userdata (including
/// `theodore.NIL`) and other non-table values are shared, not copied.
///
/// A table reachable twice is copied once, so shared references and cycles
/// survive. Pass {noref} to copy such a table every time it is reached. That
/// is faster for trees, but a cycle then fails with an error.
///
/// @param orig any Value to copy.
/// @param noref boolean? Optional. When true, shared references are not tracked.
/// @return (any) The copy.
/// @example
/// local input = theodore.json.decode('{"files": []}')
/// local copy = theodore.deepcopy(input)
/// copy.mode = "strict"
/// print(theodore.json.encode(copy)) -- {"files":[],"mode":"strict"}
#[lua_fn]
fn deepcopy(lua: &Lua, orig: Value, noref: Option<bool>) -> LuaResult<Value> {
    let seen = (noref != Some(true)).then(HashMap::new);
    DeepCopy { lua, seen }.copy(orig, 0)
}

struct DeepCopy<'lua> {
    lua: &'lua Lua,
    seen: Option<HashMap<usize, Table>>,
}

impl DeepCopy<'_> {
    fn copy(&mut self, value: Value, depth: usize) -> LuaResult<Value> {
        let Value::Table(source) = value else {
            return Ok(value);
        };
        let identity = source.to_pointer() as usize;
        if let Some(done) = self.seen.as_ref().and_then(|seen| seen.get(&identity)) {
            return Ok(Value::Table(done.clone()));
        }
        if depth >= MAX_DEEPCOPY_DEPTH {
            return Err(mlua::Error::runtime(format!(
                "{DEEPCOPY_TOO_DEEP_ERR} {MAX_DEEPCOPY_DEPTH} (with noref set a cycle never ends)"
            )));
        }
        let copy = self.lua.create_table()?;
        if let Some(seen) = &mut self.seen {
            seen.insert(identity, copy.clone());
        }
        for pair in source.pairs::<Value, Value>() {
            let (key, val) = pair?;
            copy.raw_set(self.copy(key, depth + 1)?, self.copy(val, depth + 1)?)?;
        }
        copy.set_metatable(source.metatable())?;
        Ok(Value::Table(copy))
    }
}

#[allow(non_upper_case_globals)]
const NIL__doc: FnDoc = FnDoc {
    name: "NIL",
    args: "",
    desc: "`theodore.NIL` is a value that stands for JSON null, like `vim.NIL`. \
`theodore.json.decode` returns it for every null unless `luanil` says otherwise. \
Every conversion to JSON turns it back into null. So a decode, change, \
encode pass loses no key. It is truthy and not equal to nil, so test \
`x == theodore.NIL` for null. Tool handler arguments and event payloads use \
nil instead. The one exception is `data.message` of `TurnComplete`, which \
has the shape `theodore.session.messages` returns.",
    params: &[],
    returns: "",
    guard: None,
    value: true,
    example: "local t = theodore.json.decode('{\"a\": null}')\nassert(t.a == theodore.NIL)\nprint(theodore.json.encode(t)) -- {\"a\":null}",
};

lua_table! {
    extend "theodore" => pub(crate) fn add_top_methods(
        plugin: Arc<str>,
    ), DOCS [
        defer_fn(plugin), manual notify, set_notify_handler(plugin), deepcopy, manual NIL,
    ]
}
