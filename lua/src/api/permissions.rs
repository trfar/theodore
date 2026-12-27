//! `theodore.permissions`. The host owns the rule sets, so a plugin lists
//! and removes rules through a roundtrip instead of touching config files.

use mlua::{Lua, Result as LuaResult, Value};
use tokio::sync::mpsc::UnboundedSender;

use lua_macro::{lua_fn, lua_table};

use crate::api::util::command::{PermissionOrigin, PermissionsRequest, UiAction, ui_json_roundtrip};
use crate::api::util::pair::{Pair, err_pair};
use crate::plugin_permissions::PluginPermissions;

async fn roundtrip(
    lua: Lua,
    tx: Option<UnboundedSender<UiAction>>,
    req: PermissionsRequest,
) -> LuaResult<Pair<Value>> {
    ui_json_roundtrip(&lua, tx.as_ref(), |reply_tx| UiAction::Permissions {
        req,
        reply_tx,
    })
    .await
}

/// Lists the focused session's permission rules by origin: `session` (grants
/// and denials made this session, saved with it), `config` (merged from the
/// project and global `permissions.toml` files) and `builtin` (built in,
/// read-only). Each rule is `{ tool, scope?, effect }`, where `scope` is
/// absent for a rule that covers the whole tool and `effect` is `"allow"` or
/// `"deny"`.
///
/// @return (table|nil, string|nil) `{ session = [...], config = [...], builtin = [...] }`, or nil and an error.
/// @example
/// for _, r in ipairs(theodore.permissions.list().config) do
///   print(r.tool, r.scope or "*", r.effect)
/// end
#[lua_fn]
async fn list(lua: Lua, #[ctx] tx: Option<UnboundedSender<UiAction>>) -> LuaResult<Pair<Value>> {
    roundtrip(lua, tx, PermissionsRequest::List).await
}

/// Removes one rule from the `session` or `config` set, identified by its
/// `tool`, `scope` (omit for a whole-tool rule) and `effect` (`"allow"` or
/// `"deny"`). A session rule disappears from the next checkpoint; a config
/// rule is edited out of whichever `permissions.toml` holds it and dropped
/// from memory at once, so the next prompt sees the removal. Built-in rules
/// cannot be removed.
///
/// @param origin string `"session"` or `"config"`.
/// @param tool string Tool name, or `"*"` for a wildcard rule.
/// @param scope string? Scope the rule names, omitted for a whole-tool rule.
/// @param effect string `"allow"` or `"deny"`.
/// @return (boolean|nil, string|nil) true on success, or nil and an error.
/// @example
/// local _, err = theodore.permissions.remove("config", "bash", nil, "deny")
#[lua_fn(guard = Permissions)]
async fn remove(
    lua: Lua,
    #[ctx] tx: Option<UnboundedSender<UiAction>>,
    origin: String,
    tool: String,
    scope: Option<String>,
    effect: String,
) -> LuaResult<Pair<Value>> {
    let origin = match origin.as_str() {
        "session" => PermissionOrigin::Session,
        "config" => PermissionOrigin::Config,
        _ => {
            return Ok(err_pair(format!(
                "remove: origin must be \"session\" or \"config\", got {origin:?}"
            )));
        }
    };
    roundtrip(
        lua,
        tx,
        PermissionsRequest::Remove {
            origin,
            tool,
            scope,
            effect,
        },
    )
    .await
}

lua_table! {
    /// The permission rules deciding what the agent may do without asking.
    /// Rules are per focused session; removing a config rule edits the file
    /// it came from, so the change survives a restart.
    "theodore.permissions" => pub(crate) fn create_permissions_table(
        tx: Option<UnboundedSender<UiAction>>,
        perms: &PluginPermissions,
    ),
    DOCS [list(tx), remove(perms, tx)]
}