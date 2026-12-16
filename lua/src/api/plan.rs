//! `theodore.plan`: the plan-mode surface. Plugins read the current plan state,
//! layer `ui.plan_form.actions` to shape the form's menu, and layer
//! `ui.plan_form` to take the form over.

use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use lua_macro::{lua_fn, lua_table};
use mlua::{Function, Lua, RegistryKey, Result as LuaResult, Table, Value};
use tokio::sync::mpsc::UnboundedSender;

use crate::api::util::command::{
    PlanFormRow, PlanRequest, PlanRowAction, UiAction, ui_json_roundtrip,
};
use crate::api::util::convert::TableExt;
use crate::api::util::pair::Pair;
use crate::plugin_permissions::PluginPermissions;

const ID_KEY: &str = "id";
const LABEL_KEY: &str = "label";
const DESC_KEY: &str = "desc";
const ACTION_KEY: &str = "action";
const HANDLER_KEY: &str = "handler";

/// Rows past this are dropped, so a runaway layer costs its own overflow and
/// not the built-in rows the user knows.
const MAX_ROWS: usize = 32;
/// The form draws one line per row, so a runaway label cannot push the rows
/// below it, and the hint bar, off the bottom of the box.
const MAX_LABEL_CHARS: usize = 64;
const MAX_DESC_CHARS: usize = 96;

/// Which plugin's handler a row carries, collected hop by hop as the
/// `ui.plan_form.actions` chain answers.
///
/// Keyed by the handler, not by row id, so a layer stays free to relabel and
/// reorder rows. A handler is attributed the first time the chain sees it,
/// and after that only the plugin that introduced it may file it under
/// further ids, or an unload would reap a key under the wrong plugin.
#[derive(Default)]
pub(crate) struct RowOwners(HashMap<usize, RowOwner>);

struct RowOwner {
    plugin: Arc<str>,
    /// The ids this handler has been filed under, by the plugin that owns it.
    ids: HashSet<String>,
    /// Held so the collector cannot recycle the address the map keys by while
    /// the chain is still running.
    _handler: Function,
}

impl RowOwners {
    /// One hop of the chain: {plugin} answered with {table}, so every handler
    /// in it the chain has not seen before is {plugin}'s from here on.
    pub fn observe(&mut self, plugin: &Arc<str>, table: &Table) {
        for entry in table.sequence_values::<Table>().flatten() {
            let (Ok(id), Ok(Some(handler))) = (
                entry.get::<String>(ID_KEY),
                entry.opt::<Function>(HANDLER_KEY),
            ) else {
                continue;
            };
            match self.0.entry(handler.to_pointer() as usize) {
                Entry::Occupied(mut seen) => {
                    let owner = seen.get_mut();
                    if owner.plugin == *plugin {
                        owner.ids.insert(id);
                    } else if !owner.ids.contains(&id) {
                        tracing::warn!(
                            plugin = %plugin,
                            owner = %owner.plugin,
                            row = %id,
                            "plan form layer filed another plugin's row handler under a new id"
                        );
                    }
                }
                Entry::Vacant(slot) => {
                    slot.insert(RowOwner {
                        plugin: Arc::clone(plugin),
                        ids: HashSet::from([id]),
                        _handler: handler,
                    });
                }
            }
        }
    }

    fn owner(&self, id: &str, handler: &Function) -> Option<&Arc<str>> {
        let owner = self.0.get(&(handler.to_pointer() as usize))?;
        owner.ids.contains(id).then_some(&owner.plugin)
    }

    /// The plugin a handler belongs to whatever id it ended up under, for the
    /// log line about a row the host is dropping.
    fn introduced_by(&self, handler: &Function) -> Option<&Arc<str>> {
        Some(&self.0.get(&(handler.to_pointer() as usize))?.plugin)
    }
}

/// A row's handler and the plugin it answers for, kept together so an unload
/// can reap the key.
pub(crate) struct RowHandler {
    pub plugin: Arc<str>,
    pub key: RegistryKey,
}

/// The menu one session is drawing, and the generation the form echoes back
/// on a pick. The generation is the UI's request number, unique per session
/// within one `App`.
struct SessionMenu {
    generation: u64,
    rows: Vec<Option<RowHandler>>,
}

/// The handlers behind the plugin rows of the plan form each session has
/// open. A session draws one form at a time, so a new menu replaces the last
/// one's keys.
#[derive(Default)]
pub(crate) struct PlanRowHandlers {
    menus: HashMap<String, SessionMenu>,
}

impl PlanRowHandlers {
    /// The handler for a pick, or why there is none. A {generation} mismatch
    /// means the form the user picked from is not the menu these handlers
    /// belong to.
    pub fn handler(
        &self,
        session: &str,
        generation: u64,
        row: usize,
    ) -> Result<&RowHandler, &'static str> {
        let menu = self.menus.get(session).ok_or(NO_MENU_ERR)?;
        if menu.generation != generation {
            return Err(STALE_MENU_ERR);
        }
        menu.rows
            .get(row)
            .and_then(Option::as_ref)
            .ok_or(NO_HANDLER_ERR)
    }
}

pub(crate) const NO_MENU_ERR: &str = "no plan form menu for this session";
pub(crate) const STALE_MENU_ERR: &str = "plan form menu is no longer the one on screen";
pub(crate) const NO_HANDLER_ERR: &str = "plan form row has no handler";

/// Publish the menu a session is about to draw, dropping the handlers of the
/// menu it replaces so a long-lived session does not accumulate registry
/// keys. The request is what the form echoes back on a pick.
pub(crate) fn install_row_handlers(
    lua: &Lua,
    session: String,
    request: u64,
    rows: Vec<Option<RowHandler>>,
) {
    let Some(mut store) = lua.app_data_mut::<PlanRowHandlers>() else {
        drop_keys(lua, rows.into_iter());
        return;
    };
    let replaced = store.menus.insert(
        session,
        SessionMenu {
            generation: request,
            rows,
        },
    );
    drop(store);
    drop_keys(lua, replaced.into_iter().flat_map(|m| m.rows));
}

/// Reap the handlers a plugin owns. The rows stay on screen and go on naming
/// outcomes the host can still run, and only the revoked code goes away.
pub(crate) fn clear_plugin_rows(lua: &Lua, plugin: &str) {
    let Some(mut store) = lua.app_data_mut::<PlanRowHandlers>() else {
        return;
    };
    let mut dropped = Vec::new();
    for menu in store.menus.values_mut() {
        for slot in &mut menu.rows {
            if slot.as_ref().is_some_and(|h| h.plugin.as_ref() == plugin) {
                dropped.extend(slot.take());
            }
        }
    }
    drop(store);
    drop_keys(lua, dropped.into_iter().map(Some));
}

/// Reap a session's menu, or its handlers outlive every tab that could run
/// them.
pub(crate) fn clear_session_rows(lua: &Lua, session: &str) {
    let Some(mut store) = lua.app_data_mut::<PlanRowHandlers>() else {
        return;
    };
    let removed = store.menus.remove(session);
    drop(store);
    drop_keys(lua, removed.into_iter().flat_map(|m| m.rows));
}

fn drop_keys(lua: &Lua, handlers: impl Iterator<Item = Option<RowHandler>>) {
    for handler in handlers.flatten() {
        if let Err(e) = lua.remove_registry_value(handler.key) {
            tracing::warn!(plugin = %handler.plugin, error = %e, "failed to drop plan row handler key");
        }
    }
}

/// The rows the host proposes, as the table the bottom of the
/// `ui.plan_form.actions` chain answers with.
pub(crate) fn rows_to_table(lua: &Lua, rows: &[PlanFormRow]) -> LuaResult<Table> {
    let out = lua.create_table()?;
    for row in rows {
        let t = lua.create_table()?;
        t.set(ID_KEY, row.id.as_str())?;
        t.set(LABEL_KEY, row.label.as_str())?;
        t.set(DESC_KEY, row.desc.as_str())?;
        t.set(ACTION_KEY, row.action.map(PlanRowAction::tag))?;
        out.push(t)?;
    }
    Ok(out)
}

/// Why the host will not draw a row, one rule per constant, so the log line
/// about a dropped row can name the rule.
const NO_ID_ERR: &str = "row needs a non-empty 'id'";
const DUPLICATE_ID_ERR: &str = "row id is used twice";
const NO_LABEL_ERR: &str = "row needs a non-empty 'label'";
const UNKNOWN_ACTION_ERR: &str = "row names an action the host does not have";
const UNATTRIBUTED_HANDLER_ERR: &str =
    "row carries a handler the host cannot attribute to the layer that filed it";
const NOTHING_TO_RUN_ERR: &str = "row needs a 'handler', an 'action', or both";

/// One line of plugin text, cut to {max} chars with control characters folded
/// to spaces, so a newline cannot add a line the form never measured.
fn one_line(text: &str, max: usize) -> String {
    let mut out: String = text
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .take(max)
        .collect();
    if text.chars().nth(max).is_some() {
        out.push('…');
    }
    out
}

/// A row's handler as the chain answered with it, before a registry key is
/// taken: the plugin the host attributed it to, and the function itself.
type OwnedHandler = (Arc<str>, Function);

/// One row of the answered menu, or the rule it broke.
fn row_from_table(
    entry: &Table,
    owners: &RowOwners,
    seen: &mut HashSet<String>,
) -> Result<(PlanFormRow, Option<OwnedHandler>), &'static str> {
    let id = entry
        .get::<String>(ID_KEY)
        .ok()
        .filter(|id| !id.is_empty())
        .ok_or(NO_ID_ERR)?;
    if !seen.insert(id.clone()) {
        return Err(DUPLICATE_ID_ERR);
    }
    let label = entry
        .get::<String>(LABEL_KEY)
        .ok()
        .filter(|label| !label.is_empty())
        .ok_or(NO_LABEL_ERR)?;
    let action = match entry.opt::<String>(ACTION_KEY).unwrap_or_default() {
        Some(tag) => Some(PlanRowAction::from_tag(&tag).ok_or(UNKNOWN_ACTION_ERR)?),
        None => None,
    };
    let handler = match entry.opt::<Function>(HANDLER_KEY).unwrap_or_default() {
        Some(handler) => {
            let plugin = owners
                .owner(&id, &handler)
                .cloned()
                .ok_or(UNATTRIBUTED_HANDLER_ERR)?;
            Some((plugin, handler))
        }
        None => None,
    };
    if action.is_none() && handler.is_none() {
        return Err(NOTHING_TO_RUN_ERR);
    }
    Ok((
        PlanFormRow {
            id,
            label: one_line(&label, MAX_LABEL_CHARS),
            desc: one_line(
                &entry.get::<String>(DESC_KEY).unwrap_or_default(),
                MAX_DESC_CHARS,
            ),
            action,
            plugin: handler.as_ref().map(|(plugin, _)| Arc::clone(plugin)),
        },
        handler,
    ))
}

/// The menu the chain answered with. A row's `handler` runs first and its
/// `action` after, so copying a built-in row and adding a handler extends the
/// built-in outcome. A handler returning `false` drops the action, and a row
/// with neither is one nobody can run.
///
/// A row the host cannot run costs that row and nothing else. The menu is the
/// work of every layer in the chain, so dropping the whole menu over one bad
/// row would hand any plugin a way to suppress every other plugin's.
pub(crate) fn rows_from_table(
    lua: &Lua,
    table: Table,
    owners: &RowOwners,
) -> LuaResult<(Vec<PlanFormRow>, Vec<Option<RowHandler>>)> {
    let mut rows = Vec::new();
    let mut funcs = Vec::new();
    let mut seen = HashSet::new();
    for entry in table.sequence_values::<Table>() {
        if rows.len() == MAX_ROWS {
            tracing::warn!(max = MAX_ROWS, "plan form menu truncated to the row cap");
            break;
        }
        let Ok(entry) = entry else {
            tracing::warn!("plan form menu holds something that is not a row, dropping it");
            continue;
        };
        match row_from_table(&entry, owners, &mut seen) {
            Ok((row, func)) => {
                rows.push(row);
                funcs.push(func);
            }
            Err(reason) => {
                let blamed = entry
                    .opt::<Function>(HANDLER_KEY)
                    .ok()
                    .flatten()
                    .and_then(|h| owners.introduced_by(&h).cloned());
                tracing::warn!(
                    row = entry.get::<String>(ID_KEY).unwrap_or_default(),
                    plugin = blamed.as_deref().unwrap_or("<host>"),
                    reason,
                    "dropping a plan form row the host cannot run"
                );
            }
        }
    }
    let mut handlers = Vec::with_capacity(funcs.len());
    for func in funcs {
        handlers.push(match func {
            Some((plugin, handler)) => Some(RowHandler {
                plugin,
                key: lua.create_registry_value(handler)?,
            }),
            None => None,
        });
    }
    Ok((rows, handlers))
}

/// The table a plugin row's handler is called with when the user picks it.
pub(crate) fn row_handler_opts(
    lua: &Lua,
    session: &str,
    path: &str,
    parallel: bool,
) -> LuaResult<Table> {
    let opts = lua.create_table()?;
    opts.set("session", session)?;
    opts.set("path", path)?;
    opts.set("parallel", parallel)?;
    Ok(opts)
}

/// Read the current plan state. Returns `{ mode, path, content, ready }`:
/// - `mode` is `"plan"` or `"build"`.
/// - `path` is the absolute plan path once the session has one, else `nil`.
/// - `ready` is `true` once the user has been shown the plan for review. That
///   happens when the agent is done and the plan changed since it was last
///   shown, or on `<C-t>`. It stays `true` while later turns refine the plan.
/// - `content` is the file contents, `nil` when the plan is not ready or the
///   read failed. While a turn runs it may be half edited. Implementing uses
///   the file as it is at that moment, and shows it again first if it changed.
///
/// @param opts table? `session` (string?) Session id, defaults to focused.
/// @return (table|nil, string|nil) Plan snapshot table, or nil and an error.
/// @example
/// local plan, err = theodore.plan.read({ session = id })
/// if plan and plan.ready then
///   print(plan.path, plan.content)
/// end
#[lua_fn(guard = SessionRead)]
async fn read(
    lua: Lua,
    #[ctx] tx: Option<UnboundedSender<UiAction>>,
    opts: Option<Table>,
) -> LuaResult<Pair<Value>> {
    let session = match opts {
        Some(opts) => opts.opt("session")?,
        None => None,
    };
    ui_json_roundtrip(&lua, tx.as_ref(), |reply_tx| UiAction::Plan {
        req: PlanRequest::Read { session },
        reply_tx,
    })
    .await
}

lua_table! {
    /// Plan-mode surface for plugins.
    ///
    /// Read the plan, and shape the plan form by layering the two slots project
    /// fires around it. Plan state is per session, so every call takes an
    /// optional `session` and defaults to the focused tab.
    ///
    /// `ui.plan_form.actions` is the menu. The default answers with the
    /// built-in rows, each `{ id, label, desc, action }`, and a layer
    /// appends, reorders or drops them before returning the list. Every row
    /// needs an `id` no other row uses, since that is how a later layer finds
    /// it. Anything past the 32nd row is dropped.
    ///
    /// A row carrying a `handler` has that function called on the Lua thread
    /// with `{ session, path, parallel }` when the user picks it. The row's
    /// `action` runs after the handler returns, unless the handler returned
    /// `false` or failed, so copying a built-in row and adding a handler
    /// keeps the built-in outcome. Drop the `action` to replace it.
    ///
    /// `ui.plan_form` is the form itself. A layer that answers `false` keeps
    /// it closed and renders the plan however it likes.
    ///
    /// Layering either slot costs every permission, the price of steering a
    /// call whose reach nobody declared: a row decides what pressing Enter
    /// does, up to a build-mode turn with every tool behind it.
    ///
    /// Unloading your plugin hands the form back and reaps its row handlers.
    ///
    /// ```lua
    /// -- A row of your own, next to the built-in ones:
    /// theodore.api.set_slot("ui.plan_form.actions", function(prev, ev)
    ///   local rows = prev(ev)
    ///   table.insert(rows, {
    ///     id = "commit_and_implement",
    ///     label = "Commit and implement",
    ///     desc = "Commit the plan file first, then implement it",
    ///     handler = function(opts)
    ///       theodore.fn.system({ "git", "commit", "-am", "plan" })
    ///       theodore.session.set_mode("build", { session = opts.session })
    ///       theodore.session.prompt("Implement " .. opts.path, { session = opts.session })
    ///     end,
    ///   })
    ///   return rows
    /// end)
    ///
    /// -- Render the plan yourself for as long as this plugin is loaded:
    /// theodore.api.set_slot("ui.plan_form", function(prev, ev)
    ///   local plan = theodore.plan.read({ session = ev.session })
    ///   return false
    /// end)
    /// ```
    "theodore.plan" => pub(crate) fn create_plan_table(
        tx: Option<UnboundedSender<UiAction>>,
        perms: &PluginPermissions,
    ),
    DOCS [read(perms, tx)]
}
