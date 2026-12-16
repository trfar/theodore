//! Self-documenting Lua API. `api` modules define functions and userdata
//! methods with `#[lua_macro::lua_fn]` (Lua name from the fn ident, args
//! from the signature, `@param`/`@return` tags validated against real
//! parameters at compile time) and assemble registration plus the `DOCS`
//! consts with `lua_macro::lua_table!` / `lua_class!`. The few functions
//! that cannot fit (raw `MultiValue`, Lua chunks, conditional registration)
//! and `theodore.setup` keep hand-written `FnDoc`s. `api_docs()` aggregates
//! everything for the `theodore-plugin-dev` skill plugin, which renders it at
//! runtime and writes it to disk.

use crate::plugin_permissions::Permission;

pub struct ModuleDoc {
    /// Dotted path, e.g. "theodore.base64". Classes use a type name, e.g.
    /// "theodore.treesitter.Node".
    pub name: &'static str,
    pub kind: DocKind,
    pub desc: &'static str,
    pub fns: &'static [FnDoc],
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum DocKind {
    /// A real Lua table.
    Table,
    /// Methods on userdata handles.
    Class,
}

pub struct FnDoc {
    pub name: &'static str,
    /// Argument list in Neovim notation, e.g. "{path}, {opts?}".
    pub args: &'static str,
    pub desc: &'static str,
    pub params: &'static [ParamDoc],
    /// E.g. "(string) encoded text" or "" when nothing is returned.
    pub returns: &'static str,
    /// Lua snippet rendered as a fenced code block, or "" when absent.
    pub example: &'static str,
    /// The plugin permissions gating this function, all of them required,
    /// from the `guard =` attribute. Rendered into the docs so the reference
    /// can never drift from the actual gate.
    pub guard: Option<&'static [Permission]>,
    /// A plain value such as `theodore.NIL`, documented without a call signature.
    pub value: bool,
}

pub struct ParamDoc {
    /// E.g. "{path}".
    pub name: &'static str,
    /// E.g. "string|buffer".
    pub ty: &'static str,
    pub desc: &'static str,
}

pub fn api_docs() -> Vec<&'static ModuleDoc> {
    use crate::api;
    vec![
        &api::util::setup::DOCS,
        &api::pack::DOCS,
        &api::tool::DOCS,
        &api::autocmd::DOCS,
        &api::action::DOCS,
        &api::plan::DOCS,
        &api::slot::DOCS,
        &api::agent::DOCS,
        &api::agent::SESSION_DOCS,
        &api::r#async::DOCS,
        &api::r#async::SEMAPHORE_DOCS,
        &api::r#async::PERMIT_DOCS,
        &api::r#async::TASK_DOCS,
        &api::base64::DOCS,
        &api::env::DOCS,
        &api::r#fn::DOCS,
        &api::fs::DOCS,
        &api::image::DOCS,
        &api::image::IMAGE_DOCS,
        &api::interpreter::DOCS,
        &api::json::DOCS,
        &api::json::VALIDATOR_DOCS,
        &api::keymap::DOCS,
        &api::log::DOCS,
        &api::model::DOCS,
        &api::net::DOCS,
        &api::net::CONN_DOCS,
        #[cfg(unix)]
        &api::net::unix::DOCS,
        #[cfg(unix)]
        &api::net::unix::LISTENER_DOCS,
        &api::session::DOCS,
        &api::top::DOCS,
        &api::top::TIMER_DOCS,
        &api::task::DOCS,
        &api::text::DOCS,
        &api::treesitter::DOCS,
        &api::treesitter::language::DOCS,
        &api::treesitter::query::DOCS,
        &api::treesitter::query::QUERY_DOCS,
        &api::treesitter::tree::DOCS,
        &api::treesitter::node::DOCS,
        &api::treesitter::language_tree::DOCS,
        &api::ui::DOCS,
        &api::ui::win::DOCS,
        &api::ui::buf::DOCS,
        &api::uv::DOCS,
        &api::version::DOCS,
        &api::yaml::DOCS,
    ]
}
