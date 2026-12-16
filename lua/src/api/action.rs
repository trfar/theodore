use std::collections::BTreeMap;
use std::sync::Arc;

use lua_macro::{lua_fn, lua_table};
use mlua::{Function, Lua, Result as LuaResult, Table};
use strum::VariantNames;
use tokio::sync::mpsc::UnboundedSender;

use crate::api::keymap::KeymapWriter;
use crate::api::slot::parse_capability;
use crate::api::util::command::{BuiltinAction, UiAction, ui_send};
use crate::api::util::pair::{Pair, err_pair, pair};
use crate::plugin_permissions::PluginReach;
use crate::runtime::{ConfigScope, Narrowed, any_plugin_loaded, plugin_loaded, strip_traceback};

pub(crate) const UNKNOWN_ACTION_ERR: &str = "unknown action";
const USER_PLUGIN_ERR: &str =
    "register_action: a plugin named 'user' cannot register actions, `user.` belongs to init.lua";
const ACTION_FAILED_ERR: &str = "failed";
const OWNER_NOT_LOADED_ERR: &str = "no loaded plugin provides action";
const USER_PREFIX: &str = "user";
const REGISTER_ACTION: &str = "register_action";
const ACTION_NAME_ERR: &str = "an action name must be non-empty and have no `.`";

/// A plugin action, as the help screen lists it.
#[derive(Clone, Debug)]
pub struct ActionInfo {
    pub name: Arc<str>,
    pub plugin: Arc<str>,
}

struct ActionEntry {
    plugin: Arc<str>,
    /// The price: the owner's whole reach, or the part of it the owner
    /// declared, as far as the code registering it could use. A caller has to
    /// hold it, and the callback holds no more.
    reach: PluginReach,
    callback: Function,
}

/// Ordered by name, which is the order the help screen lists them in. A name
/// holds one entry per load that registered it, which only the two
/// `init.lua` files can share, so each of them can reload or unload without
/// touching the other's.
#[derive(Default)]
pub(crate) struct ActionStore(BTreeMap<Arc<str>, Vec<ActionEntry>>);

impl ActionStore {
    /// The project `init.lua` wins over the global one.
    fn get(&self, name: &str) -> Option<&ActionEntry> {
        self.0
            .get(name)?
            .iter()
            .max_by_key(|entry| entry.plugin.as_ref() == ConfigScope::Project.label())
    }
}

fn publish(lua: &Lua) {
    let Some(store) = lua.app_data_ref::<ActionStore>() else {
        return;
    };
    let infos = store
        .0
        .keys()
        .filter_map(|name| {
            Some(ActionInfo {
                name: Arc::clone(name),
                plugin: Arc::clone(&store.get(name)?.plugin),
            })
        })
        .collect();
    if let Some(writer) = lua.app_data_ref::<KeymapWriter>() {
        writer.publish_actions(infos);
    }
}

pub(crate) fn clear_plugin_actions(lua: &Lua, plugin: &str) {
    if let Some(mut store) = lua.app_data_mut::<ActionStore>() {
        store.0.retain(|_, entries| {
            entries.retain(|entry| entry.plugin.as_ref() != plugin);
            !entries.is_empty()
        });
    }
    publish(lua);
}

/// The prefix {plugin}'s action names start with. Both `init.lua` files
/// share one, so a user's actions keep their names when they move from one
/// file to the other. A plugin named `user` has none: the keys a user
/// composes in `init.lua` call `user.` actions, and a plugin must not be
/// able to take them over.
fn action_prefix(plugin: &str) -> Option<&str> {
    if plugin == ConfigScope::Global.label() || plugin == ConfigScope::Project.label() {
        Some(USER_PREFIX)
    } else {
        (plugin != USER_PREFIX).then_some(plugin)
    }
}

/// Runs right here inside the caller's task, with no trip to the UI. The
/// function closes over its own plugin's env, so it already runs as that
/// plugin for `require`, for `project` and for the watchdog's blame.
///
/// When the action fails, that is not the caller's bug. So it answers
/// `nil, err` and the caller's handler can go on to its fallback. Any value
/// but `nil` and `false` counts as handled, the same as in a Lua `if`.
///
/// A name no loaded plugin claims answers `nil, err` too: the plugin may be
/// disabled, missing or unloaded, and a key composed in `init.lua` should
/// still work without it. A name its loaded owner never registered is a
/// typo, and throws.
///
/// A {caller}, the reach of plugin {plugin}, that falls short of what the
/// action needs, checked the way `theodore.api.run_command` checks a plugin's
/// command, answers `nil, err` too.
/// The refusal is flashed as well: a key composed in `init.lua` goes on to
/// its fallback, and the user would never learn which grant was missing.
///
/// The callback reads whatever the caller set up, like the input and its
/// selection, so it runs under a [`Ceiling`] of the price alone, also when
/// the owner calls it. Grants of the owner beyond it would be the caller's
/// to steer.
///
/// [`Ceiling`]: crate::plugin_permissions::Ceiling
pub(crate) async fn run_plugin_action(
    lua: &Lua,
    tx: Option<&UnboundedSender<UiAction>>,
    name: &str,
    plugin: &str,
    caller: &PluginReach,
) -> LuaResult<Pair<bool>> {
    let entry = lua.app_data_ref::<ActionStore>().and_then(|store| {
        store
            .get(name)
            .map(|entry| (entry.callback.clone(), entry.reach.clone()))
    });
    let Some((callback, price)) = entry else {
        let owned_by = |owner: &str| {
            action_prefix(owner)
                .and_then(|prefix| name.strip_prefix(prefix))
                .is_some_and(|rest| rest.starts_with('.'))
        };
        return if name.contains('.') && !any_plugin_loaded(lua, owned_by) {
            Ok(err_pair(format!("{OWNER_NOT_LOADED_ERR} '{name}'")))
        } else {
            Err(mlua::Error::runtime(unknown_action(lua, name)))
        };
    };
    if let Some(missing) = caller.now(lua).first_missing(&price) {
        let refusal = missing.refusal(name);
        tracing::warn!(action = name, caller = plugin, "{refusal}");
        let _ = ui_send(tx, UiAction::Flash(refusal.clone()));
        return Ok(err_pair(refusal));
    }
    let call = callback.call_async::<bool>(());
    Ok(pair(
        Narrowed::to(lua, price.permissions(), call)
            .await
            .map_err(|e| {
                let error = strip_traceback(&e);
                tracing::warn!(action = name, error = %error, "plugin action failed");
                format!("action '{name}' {ACTION_FAILED_ERR}: {error}")
            }),
    ))
}

fn unknown_action(lua: &Lua, name: &str) -> String {
    let mut known = BuiltinAction::VARIANTS.join(", ");
    if let Some(store) = lua.app_data_ref::<ActionStore>() {
        for action in store.0.keys() {
            known.push_str(", ");
            known.push_str(action);
        }
    }
    format!("{UNKNOWN_ACTION_ERR} '{name}' (known: {known})")
}

/// Registers {callback} as an action that `theodore.ui.action` runs. This is
/// how a user's `init.lua` reaches your plugin, since `require` only sees
/// the calling plugin's own files.
///
/// The action is named after your plugin: `register_action("accept", ...)`
/// in a plugin installed as `completion` registers `"completion.accept"`. In
/// the global or project `init.lua` the prefix is `user`, like
/// `"user.paste_plain"`. A plugin named `user` cannot register actions, so no
/// plugin can replace the ones a user's keys call.
///
/// The callback runs as your plugin, inside the caller's key handler, and
/// `theodore.ui.action` returns its value. Return `true` when it handled the
/// request, and `false` or nothing so the caller can try something else.
/// Registering a name again replaces the callback, and the action goes away
/// when your plugin unloads. When both `init.lua` files register a name, the
/// project one wins until it is gone.
///
/// `opts.capability` is the price of the action: the permissions a caller
/// must hold. Without it, the price is every permission your plugin holds.
/// With `{}`, any caller gets in, and the callback holds no permission. A
/// caller that falls short gets `nil` and an error naming the missing
/// permission.
///
/// The price also caps the callback, whoever calls it, so list everything
/// it uses. A call that needs a permission outside the price fails as it
/// would in a plugin without that permission. The cap covers the tasks,
/// timers and jobs the callback starts, and the tools, permission rules,
/// slot layers and actions it registers. Keymaps and autocmds it sets run
/// later with all your grants. Code of other plugins that runs meanwhile,
/// like their autocmds, keeps its own grants. For example,
/// `completion.accept` writes file paths into the input that Enter then
/// sends, so it lists `fs_read`, `input`, `session_read`, `agent` and
/// `session_write`.
///
/// Also bind a default key for users who do not
/// compose keys, preferably an Alt chord,
/// since your binding shadows theirs
/// on the same key.
///
/// Throws when `capability` lists a permission your plugin does not hold, or
/// when {name} is empty or has a `.`.
///
/// @param name string The name after the prefix, like `"accept"`.
/// @param callback function Called with no arguments. Return `true` when handled.
/// @param opts table|nil `{ capability = { "fs_read", ... } }`: what a caller must hold. Default: every permission your plugin holds.
/// @return (string) The full name to pass to `theodore.ui.action`, like `"completion.accept"`.
/// @example
/// -- Writes a file path into the input, so a caller must hold what that takes:
/// theodore.api.register_action("accept", function()
///   if not Menu.open() then return false end
///   Menu.accept()
///   return true
/// end, { capability = { "fs_read", "input", "session_read", "agent", "session_write" } })
#[lua_fn]
fn register_action(
    lua: &Lua,
    #[ctx] plugin: Arc<str>,
    #[ctx] reach: PluginReach,
    name: String,
    callback: Function,
    opts: Option<Table>,
) -> LuaResult<String> {
    let Some(prefix) = action_prefix(&plugin) else {
        return Err(mlua::Error::runtime(USER_PLUGIN_ERR));
    };
    // A package name can hold dots too, so a dotted name could pose as
    // another plugin's action, like `user.paste` registering `plain`.
    if name.is_empty() || name.contains('.') {
        return Err(mlua::Error::runtime(ACTION_NAME_ERR));
    }
    let name = format!("{prefix}.{name}");
    let reach = reach.now(lua);
    let needed = parse_capability(opts.as_ref(), REGISTER_ACTION, &name, reach.permissions())?;
    let reach = match needed {
        Some(perms) => reach.only(&perms),
        None => reach,
    };
    // A handler from a load that is already gone would leave an action that
    // nothing ever takes away.
    if !plugin_loaded(lua, &plugin) {
        tracing::debug!(action = %name, plugin = %plugin, "action dropped: plugin unloaded");
        return Ok(name);
    }
    if let Some(mut store) = lua.app_data_mut::<ActionStore>() {
        let entries = store.0.entry(Arc::from(name.as_str())).or_default();
        entries.retain(|entry| entry.plugin != plugin);
        entries.push(ActionEntry {
            plugin,
            reach,
            callback,
        });
    }
    publish(lua);
    Ok(name)
}

lua_table! {
    extend "theodore.api" => pub(crate) fn add_action_methods(plugin: Arc<str>, reach: PluginReach), DOCS [
        register_action(plugin, reach),
    ]
}
