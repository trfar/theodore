//! `theodore.model`. The event loop owns the model slot and the per-session
//! request options, so most calls round-trip to it; `info` resolves
//! locally and works without a UI.

use std::fmt::Display;

use lua_macro::{lua_fn, lua_table};
use providers::{Model, ModelTier, model_registry};
use mlua::{Error as LuaError, Lua, LuaSerdeExt, Result as LuaResult, Table, Value};
use tokio::sync::mpsc::UnboundedSender;

use crate::api::util::command::{ModelRequest, UiAction, ui_json_roundtrip};
use crate::api::util::convert::TableExt;
use crate::api::util::pair::{Pair, err_pair};
use crate::plugin_permissions::PluginPermissions;

const SET_ARG_ERR: &str = "expected a model spec string or an options table";

/// Shared with `theodore.agent.resolve_model`, so a tier assignment that no longer
/// resolves reads the same wherever it surfaces.
pub(crate) fn stale_tier_err(tier: ModelTier, spec: &str, cause: impl Display) -> String {
    format!("tier {tier} points at {spec}: {cause}")
}

async fn roundtrip(
    lua: Lua,
    tx: Option<UnboundedSender<UiAction>>,
    req: ModelRequest,
) -> LuaResult<Pair<Value>> {
    ui_json_roundtrip(&lua, tx.as_ref(), |reply_tx| UiAction::Model {
        req,
        reply_tx,
    })
    .await
}

fn model_info_table(lua: &Lua, model: &Model) -> LuaResult<Table> {
    let tbl = lua.create_table()?;
    tbl.set("spec", model.spec())?;
    tbl.set("id", model.id.clone())?;
    tbl.set("provider", model.provider.to_string())?;
    tbl.set("provider_display", model.provider_display_name())?;
    tbl.set("tier", model.tier.to_string())?;
    tbl.set("family", lua.to_value(&model.family)?)?;
    tbl.set("context_window", model.context_window)?;
    if let Some(max) = model.max_output_tokens {
        tbl.set("max_output_tokens", max)?;
    }
    tbl.set("supports_thinking", model.supports_thinking())?;
    tbl.set("supports_vision", model.supports_vision())?;
    Ok(tbl)
}

/// Resolve a model spec to everything project knows about it: identity, tier,
/// limits and capabilities. The provider's own adjustments apply, as they do
/// for a session. Purely local -- no UI round-trip, no network -- so it also
/// works from slash commands and headless embeddings.
///
/// @param spec string `"provider/id"`, as listed by `available()`.
/// @return (table|nil, string|nil) `{spec, id, provider, provider_display,
///   tier, family, context_window, max_output_tokens?, supports_thinking,
///   supports_vision}`, or nil and an error.
///
///   `family` is `"generic"`, `"claude"`, `"gpt"`, `"gemini"`, `"glm"` or
///   `"synthetic"`.
/// @example
/// local m, err = theodore.model.info("ollama/qwen3")
#[lua_fn]
fn info(lua: &Lua, spec: String) -> LuaResult<Pair<Table>> {
    match Model::from_spec(&spec) {
        Ok(model) => Ok((Some(model_info_table(lua, &model)?), None)),
        Err(e) => Ok(err_pair(e)),
    }
}

/// The model project uses for a tier, the same one a subagent asking for that
/// tier gets. The first match wins:
///
/// 1. The user's pick for that tier in the `/model` picker, from any provider.
/// 2. The tier default within `provider`, curated or set in `providers.toml`.
/// 3. The tier default of any provider.
///
/// `assigned` tells a pick apart from a default. Pass `provider` the way
/// subagents pass the session's provider.
///
/// @param name string `"weak"`, `"medium"`, `"strong"`, or `"compaction"`.
/// @param provider string|nil Provider slug to resolve within first.
/// @return (table|nil, string|nil) The model in the shape `info` returns, plus
///   `assigned` (boolean), true when you picked it for this tier. nil and nil
///   when no model fits the tier, nil and an error when the spec no longer
///   resolves.
/// @example
/// local m = theodore.model.tier("weak", theodore.model.get().provider)
/// if m then theodore.model.set(m.spec) end
#[lua_fn]
fn tier(lua: &Lua, name: String, provider: Option<String>) -> LuaResult<Pair<Table>> {
    let tier: ModelTier = match name.parse() {
        Ok(tier) => tier,
        Err(e) => return Ok(err_pair(e)),
    };
    let spec = match model_registry::resolve_tier(provider.as_deref(), tier) {
        Some(spec) => spec,
        None => return Ok((None, None)),
    };
    let model = match Model::from_spec(&spec) {
        Ok(model) => model,
        Err(e) => return Ok(err_pair(stale_tier_err(tier, &spec, e))),
    };
    let tbl = model_info_table(lua, &model)?;
    tbl.set(
        "assigned",
        model_registry::override_tiers(&spec).contains(&tier),
    )?;
    Ok((Some(tbl), None))
}

/// Reads the focused session's model, thinking level, and fast mode.
/// `thinking` comes back in the spelling `set` accepts, so a table from here
/// can go straight back in.
///
/// `thinking_options` lists named thinking choices, cheapest first, as
/// `{name, tokens?, sends}` per row. Request paths that use named `thinking_fields`
/// expose those levels without token counts. Toggle-only fields expose
/// `adaptive` and, when allowed, `off`. Otherwise the generic budget ladder applies.
/// `tokens` is absent on `off` and `adaptive` too. `sends` is the row the
/// request goes out as: the row's own name, or the level a model that does
/// not take this one snaps it to. The list is empty exactly when
/// `supports_thinking` is false.
///
/// `thinking` keeps the session's intent and delegation ceiling.
/// `thinking_shown` names the effective row to highlight, including snapped
/// effort levels and budgets sent as native levels or toggles. With declared
/// fields, a budget stays numeric only where the adapter forwards the count.
/// On the generic ladder, a model whose API has no adaptive mode leaves
/// `adaptive` out and shows its fixed level.
/// Declared effort fields keep `adaptive` separate because their fragments can
/// differ from the provider fallback.
///
/// @return (table|nil, string|nil) `{spec, id, provider, thinking,
///   thinking_shown, thinking_options, fast, supports_thinking}`, or nil and an
///   error.
/// @example
/// local m = theodore.model.get()
/// if m.spec ~= "ollama/qwen3" then ... end
/// for _, option in ipairs(m.thinking_options) do
///   print(option.name, option.tokens, option.sends)
/// end
#[lua_fn]
async fn get(lua: Lua, #[ctx] tx: Option<UnboundedSender<UiAction>>) -> LuaResult<Pair<Value>> {
    roundtrip(lua, tx, ModelRequest::Get).await
}

/// Lists the model specs you can switch to: what the providers you are logged
/// into offer, minus what your model policy blocks. The list fills in the
/// background at startup, so right after launch it can still be empty.
///
/// @return (table|nil, string|nil) Array of `"provider/id"` specs, or nil and an error.
/// @example
/// local specs = theodore.model.available()
#[lua_fn]
async fn available(
    lua: Lua,
    #[ctx] tx: Option<UnboundedSender<UiAction>>,
) -> LuaResult<Pair<Value>> {
    roundtrip(lua, tx, ModelRequest::Available).await
}

/// Switches the focused session's model, thinking level, or fast mode. Fields
/// you leave out stay as they are, so this doubles as a thinking-only switch.
/// Answers with the new state, in the same shape `get` returns.
///
/// @param opts string|table A model spec, or a table with any of:
///   `spec` (string) `"provider/id"`, as listed by `available()`;
///   `thinking` (string|number) `"off"`, `"adaptive"`, an effort level
///   (`"minimal"` to `"max"`), a token budget, or `""` to toggle it on and off;
///   `fast` (boolean) Fast mode, where the model supports it.
/// @return (table|nil, string|nil) The new state, or nil and an error.
/// @example
/// theodore.model.set("ollama/qwen3")
/// theodore.model.set({ spec = "ollama/qwen3", thinking = "high" })
/// theodore.keymap.set({ "n", "i" }, "<M-t>", function() theodore.model.set({ thinking = "" }) end)
#[lua_fn(guard = SessionSettings)]
async fn set(
    lua: Lua,
    #[ctx] tx: Option<UnboundedSender<UiAction>>,
    opts: Value,
) -> LuaResult<Pair<Value>> {
    let req = match opts {
        Value::String(spec) => ModelRequest::Set {
            spec: Some(spec.to_str()?.to_owned()),
            thinking: None,
            fast: None,
        },
        Value::Table(opts) => ModelRequest::Set {
            spec: opts.opt("spec")?,
            thinking: opts.opt("thinking")?,
            fast: opts.opt("fast")?,
        },
        other => {
            return Err(LuaError::runtime(format!(
                "{SET_ARG_ERR}, got {}",
                other.type_name()
            )));
        }
    };
    roundtrip(lua, tx, req).await
}

lua_table! {
    /// The model behind the focused session. Good for a keybind that flips
    /// between your two go-to models, or lifts thinking for one hard question.
    /// Without an interactive UI every function returns
    /// `nil, "no interactive UI attached"`.
    "theodore.model" => pub(crate) fn create_model_table(
        tx: Option<UnboundedSender<UiAction>>,
        perms: &PluginPermissions,
    ),
    DOCS [get(tx), available(tx), set(perms, tx), tier(), info()]
}
