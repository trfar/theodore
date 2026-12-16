use std::path::PathBuf;

use lua_macro::{lua_fn, lua_table};
use mlua::Lua;

use crate::plugin_permissions::PluginPermissions;

fn utf8(p: PathBuf) -> Option<String> {
    p.into_os_string().into_string().ok()
}

/// Return the directory where project stores runtime state (sessions, auth tokens, etc.).
/// Typically something like `~/.local/state/project`.
///
/// @return (string?) State directory path, or nil if it cannot be determined.
/// @example
/// local dir = theodore.env.state_dir()
#[lua_fn(guard = FsRead)]
fn state_dir(_lua: &Lua) -> mlua::Result<Option<String>> {
    Ok(storage::paths::state_dir().ok().and_then(utf8))
}

/// Return the directory where project looks for user configuration files.
/// Typically something like `~/.config/project`.
///
/// @return (string?) Config directory path, or nil if it cannot be determined.
/// @example
/// local dir = theodore.env.config_dir()
#[lua_fn(guard = FsRead)]
fn config_dir(_lua: &Lua) -> mlua::Result<Option<String>> {
    Ok(storage::paths::config_dir().ok().and_then(utf8))
}

/// Return the directory where project writes its log files (`theodore.log`).
/// Typically something like `~/.local/logs/project`.
///
/// @return (string?) Logs directory path, or nil if it cannot be determined.
/// @example
/// local dir = theodore.env.logs_dir()
#[lua_fn(guard = FsRead)]
fn logs_dir(_lua: &Lua) -> mlua::Result<Option<String>> {
    Ok(storage::paths::logs_dir().ok().and_then(utf8))
}

/// Return the legacy config path (`~/.project`), if it exists on disk.
/// Useful for migration logic. Returns nil when there is no legacy directory.
///
/// @return (string?) Legacy directory path, or nil if not present.
#[lua_fn(guard = FsRead)]
fn legacy_dir(_lua: &Lua) -> mlua::Result<Option<String>> {
    Ok(storage::paths::legacy_home_dir().and_then(utf8))
}

lua_table! {
    /// Paths to project's own directories (config, state, logs, legacy).
    ///
    /// Use these to locate config files or persistent state without hard-coding paths.
    ///
    /// These answer where project keeps its files, so they need `fs_read`, which a
    /// plugin needs to read anything there anyway. Asking for a path must not
    /// cost a plugin `env`, which covers the process environment alone
    /// (`theodore.uv.os_getenv`), where secrets live.
    ///
    /// ```lua
    /// local cfg = theodore.env.config_dir()
    /// ```
    "theodore.env" => pub(crate) fn create_env_table(perms: &PluginPermissions), DOCS [
        state_dir(perms), config_dir(perms), logs_dir(perms), legacy_dir(perms),
    ]
}
