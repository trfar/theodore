use lua_macro::lua_fn;
use mlua::{Function, Lua, LuaString, Result as LuaResult, Table, Value};

use crate::api::util::convert::TableExt;

const OPTS_TYPE_MSG: &str = "split: opts must be a table or boolean";
const INFINITE_LOOP_MSG: &str = "split: separator matched an empty string (infinite loop)";

/// Split {s} at each occurrence of {sep} and return the pieces as a
/// list. Mirrors Neovim's `vim.split`, so code using it can be copied
/// between Neovim and project. {sep} is a Lua pattern unless `plain` is
/// set; an empty {sep} splits into single characters.
///
/// @param s string String to split.
/// @param sep string Separator: a Lua pattern, or literal text with `plain`.
/// @param opts table? Optional settings:
///   `plain` (boolean?) treat {sep} as literal text instead of a pattern.
///   `trimempty` (boolean?) drop empty pieces from the start and end of the result.
/// @return (table) List of split pieces.
/// @example
/// theodore.split("a,b,c", ",")                   -- { "a", "b", "c" }
/// theodore.split("x*y*z", "*", { plain = true }) -- { "x", "y", "z" }
/// theodore.split("\nhello\nworld\n", "\n", { trimempty = true }) -- { "hello", "world" }
#[lua_fn]
fn split(lua: &Lua, s: LuaString, sep: LuaString, opts: Option<Value>) -> LuaResult<Table> {
    let (plain, trimempty) = parse_opts(opts)?;
    let bytes = s.as_bytes();
    let mut parts: Vec<LuaString> = Vec::new();

    if sep.as_bytes().is_empty() {
        for i in 0..bytes.len() {
            parts.push(lua.create_string(&bytes[i..=i])?);
        }
        return lua.create_sequence_from(parts);
    }

    let find: Function = lua.globals().get::<Table>("string")?.get("find")?;
    let mut start = 1i64;
    while let (Some(i), Some(j)) =
        find.call::<(Option<i64>, Option<i64>)>((&s, &sep, start, plain))?
    {
        if j < start {
            return Err(mlua::Error::runtime(INFINITE_LOOP_MSG));
        }
        parts.push(lua.create_string(&bytes[start as usize - 1..i as usize - 1])?);
        start = j + 1;
    }
    parts.push(lua.create_string(&bytes[start as usize - 1..])?);

    if trimempty {
        while parts.last().is_some_and(|p| p.as_bytes().is_empty()) {
            parts.pop();
        }
        let leading = parts.iter().take_while(|p| p.as_bytes().is_empty()).count();
        parts.drain(..leading);
    }
    lua.create_sequence_from(parts)
}

fn parse_opts(opts: Option<Value>) -> LuaResult<(bool, bool)> {
    match opts {
        None | Some(Value::Nil) => Ok((false, false)),
        Some(Value::Boolean(plain)) => Ok((plain, false)),
        Some(Value::Table(t)) => Ok((
            t.opt_bool("plain").unwrap_or(false),
            t.opt_bool("trimempty").unwrap_or(false),
        )),
        Some(_) => Err(mlua::Error::runtime(OPTS_TYPE_MSG)),
    }
}
