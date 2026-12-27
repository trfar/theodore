pub(crate) mod action;
pub(crate) mod agent;
pub(crate) mod r#async;
pub(crate) mod autocmd;
pub(crate) mod base64;
pub(crate) mod docsearch;
pub(crate) mod env;
pub(crate) mod r#fn;
pub(crate) mod fs;
pub(crate) mod image;
pub(crate) mod interpreter;
pub(crate) mod json;
pub(crate) mod keymap;
pub(crate) mod log;
pub(crate) mod model;
pub(crate) mod net;
pub(crate) mod options;
pub(crate) mod pack;
pub(crate) mod permissions;
pub(crate) mod plan;
pub(crate) mod session;
pub(crate) mod slot;
pub(crate) mod split;
pub(crate) mod task;
pub(crate) mod text;
pub(crate) mod tool;
pub(crate) mod top;
pub(crate) mod treesitter;
pub(crate) mod ui;
pub(crate) mod util;
pub(crate) mod uv;
pub(crate) mod version;
pub(crate) mod yaml;

use std::sync::Arc;

use mlua::{Lua, Result as LuaResult, Table, Value};
use tokio::sync::mpsc::UnboundedSender;

use crate::api::options::PluginOpts;
use crate::api::tool::{PendingRules, PendingTools};
use crate::api::util::command::UiAction;
use crate::plugin_permissions::{Permission, PluginReach, warn_invalid_net_hosts};

pub(crate) fn create_theodore_global(
    lua: &Lua,
    pending: PendingTools,
    pending_rules: PendingRules,
    plugin: Arc<str>,
    ui_action_tx: Option<UnboundedSender<UiAction>>,
    reach: &PluginReach,
    opts: PluginOpts,
) -> LuaResult<Table> {
    let theodore = lua.create_table()?;
    let reach = &reach.owned_by(Arc::clone(&plugin));
    let permissions = reach.permissions();

    let api = tool::create_api_table(
        lua,
        pending,
        pending_rules,
        reach.clone(),
        Arc::clone(&plugin),
        opts,
        ui_action_tx.clone(),
    )?;
    autocmd::add_autocmd_methods(
        &api,
        lua,
        Arc::clone(&plugin),
        permissions.is_allowed(Permission::SessionRead),
    )?;
    action::add_action_methods(&api, lua, Arc::clone(&plugin), reach.clone())?;
    slot::add_slot_methods(&api, lua, Arc::clone(&plugin), permissions.clone())?;
    theodore.set("api", api)?;
    theodore.set("env", env::create_env_table(lua, permissions)?)?;
    theodore.set(
        "fs",
        fs::create_fs_table(lua, permissions, Arc::clone(&plugin))?,
    )?;
    theodore.set("log", log::create_log_table(lua, Arc::clone(&plugin))?)?;
    theodore.set("docsearch", docsearch::create_docsearch_table(lua)?)?;
    theodore.set("treesitter", treesitter::create_treesitter_table(lua)?)?;
    theodore.set("uv", uv::create_uv_table(lua, permissions)?)?;
    theodore.set("base64", base64::create_base64_table(lua)?)?;
    theodore.set("image", image::create_image_table(lua)?)?;
    theodore.set("json", json::create_json_table(lua)?)?;
    theodore.set("yaml", yaml::create_yaml_table(lua)?)?;
    theodore.set("version", version::create_version_table(lua)?)?;
    warn_invalid_net_hosts(&plugin, reach.egress().declared());
    let net = net::create_net_table(lua, permissions, reach.egress().clone(), Arc::clone(&plugin))?;
    #[cfg(unix)]
    net::unix::add_unix_methods(&net, lua, permissions, Arc::clone(&plugin))?;
    theodore.set("net", net)?;
    theodore.set(
        "plan",
        plan::create_plan_table(lua, ui_action_tx.clone(), permissions)?,
    )?;
    theodore.set("text", text::create_text_table(lua)?)?;
    theodore.set(
        "session",
        session::create_session_table(
            lua,
            ui_action_tx.clone(),
            permissions,
            permissions.clone(),
            Arc::clone(&plugin),
        )?,
    )?;
    theodore.set(
        "model",
        model::create_model_table(lua, ui_action_tx.clone(), permissions)?,
    )?;
    theodore.set(
        "task",
        task::create_task_table(lua, ui_action_tx.clone(), permissions)?,
    )?;
    theodore.set(
        "permissions",
        permissions::create_permissions_table(lua, ui_action_tx.clone(), permissions)?,
    )?;
    theodore.set(
        "ui",
        ui::create_ui_table(
            lua,
            ui_action_tx.clone(),
            Arc::clone(&plugin),
            reach.clone(),
        )?,
    )?;
    theodore.set(
        "fn",
        r#fn::create_fn_table(
            lua,
            Arc::clone(&plugin),
            permissions,
            permissions.clone(),
            ui_action_tx.clone(),
        )?,
    )?;
    split::split__register(&theodore, lua)?;
    top::add_top_methods(&theodore, lua, Arc::clone(&plugin))?;
    theodore.set("NIL", Value::NULL)?;
    theodore.set(
        "async",
        r#async::create_async_table(lua, Arc::clone(&plugin))?,
    )?;
    theodore.set(
        "interpreter",
        interpreter::create_interpreter_table(
            lua,
            permissions,
            permissions.is_allowed(Permission::FsRead),
        )?,
    )?;
    theodore.set(
        "agent",
        agent::create_agent_table(lua, Arc::clone(&plugin), permissions.clone())?,
    )?;
    theodore.set(
        "keymap",
        keymap::create_keymap_table(lua, Arc::clone(&plugin), permissions.clone())?,
    )?;
    pack::add_packadd(lua, &theodore)?;
    theodore.set("pack", pack::create_pack_read_table(lua)?)?;

    // `notify` sits on the metatable's `__index` rather than on the table
    // itself, because Lua only fires `__newindex` for keys missing from the
    // raw table. That is what gives `theodore.notify = fn` somewhere to be caught
    // and routed into the one shared slot, instead of quietly shadowing notify
    // for the assigning plugin alone.
    let index = lua.create_table()?;
    top::notify__register(&index, lua, ui_action_tx, Arc::clone(&plugin))?;
    let notify_router = lua.create_function(
        move |lua, (t, k, v): (Table, String, Value)| match k.as_str() {
            "notify" => top::install_notify_handler(lua, Arc::clone(&plugin), v),
            _ => t.raw_set(k, v),
        },
    )?;
    let meta = lua.create_table()?;
    meta.set("__index", index)?;
    meta.set("__newindex", notify_router)?;
    theodore.set_metatable(Some(meta))?;

    Ok(theodore)
}
