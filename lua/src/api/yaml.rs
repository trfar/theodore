use lua_macro::{lua_fn, lua_table};
use mlua::{Lua, LuaSerdeExt, LuaString, Result as LuaResult, Value};
use serde_saphyr::NonFiniteFloatPolicy;

use super::util::pair::{Pair, pair, try_pair};

/// Turn a Lua value into a YAML string. Most Lua types work, but
/// circular references will return an error.
///
/// @param value any Lua value to encode.
/// @return (string?, string?) YAML string, or nil plus an error.
/// @example
/// local s, err = theodore.yaml.encode({ name = "project", tags = { "ai", "agent" } })
/// print(s)
#[lua_fn]
fn encode(_lua: &Lua, value: Value) -> LuaResult<Pair<String>> {
    Ok(pair(serde_saphyr::to_string(&value)))
}

/// Parse a YAML string into a Lua value. Mappings become tables and
/// sequences become 1-indexed arrays.
///
/// @param str string YAML string to decode.
/// @return (any?, string?) Decoded value, or nil plus an error.
/// @example
/// local t, err = theodore.yaml.decode("name: project\nversion: 1")
/// print(t.name) -- project
#[lua_fn]
fn decode(lua: &Lua, str: LuaString) -> LuaResult<Pair<Value>> {
    // The YAML 1.2 core schema: `yes` stays a string and `.inf` is a float.
    let options = serde_saphyr::options! {
        strict_booleans: true,
        non_finite_float_policy: NonFiniteFloatPolicy::PassThrough,
    };
    let value: serde_value::Value = try_pair!(serde_saphyr::from_slice_with_options(
        &str.as_bytes(),
        options
    ));
    Ok((Some(lua.to_value(&value)?), None))
}

lua_table! {
    /// YAML encoding and decoding. Works the same way as `theodore.json`,
    /// but for YAML formatted strings.
    ///
    /// ```lua
    /// local t = theodore.yaml.decode("greeting: hello")
    /// print(t.greeting)
    /// ```
    "theodore.yaml" => pub(crate) fn create_yaml_table(), DOCS [
        encode, decode,
    ]
}
