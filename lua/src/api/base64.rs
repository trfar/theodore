//! Base64 encoding and decoding, modelled after `vim.base64`.
//! Accepts both strings and Luau buffers, so you can pipe
//! `theodore.fs.read_bytes` output straight into `encode`.

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use lua_macro::{lua_fn, lua_table};
use mlua::{Lua, LuaString, Result as LuaResult, Value as LuaValue};

use crate::api::util::convert::bytes_arg;
use crate::api::util::pair::{Pair, try_pair};

/// Encode {data} to standard Base64. Like `vim.base64.encode`.
/// Accepts both strings and Luau buffers.
///
/// @param data string|buffer Data to encode.
/// @return (string) Base64-encoded string.
/// @example
/// theodore.base64.encode("hello") -- "aGVsbG8="
#[lua_fn]
fn encode(_lua: &Lua, data: LuaValue) -> LuaResult<String> {
    let bytes = bytes_arg(&data, "base64.encode")?;
    Ok(BASE64.encode(bytes))
}

/// Decode a Base64-encoded {str} back to its original bytes. Like `vim.base64.decode`.
///
/// @param str string|buffer Base64-encoded text.
/// @return (string?, string?) Decoded bytes as a string, or nil plus an error
///   message if {str} is not valid Base64.
/// @example
/// theodore.base64.decode("aGVsbG8=") -- "hello"
#[lua_fn]
fn decode(lua: &Lua, str: LuaValue) -> LuaResult<Pair<LuaString>> {
    let encoded = bytes_arg(&str, "base64.decode")?;
    let decoded = try_pair!(
        BASE64
            .decode(encoded)
            .map_err(|e| format!("base64.decode: {e}"))
    );
    Ok((Some(lua.create_string(decoded)?), None))
}

lua_table! {
    /// Base64 encoding and decoding, modelled after `vim.base64`.
    ///
    /// Both functions accept strings and Luau buffers, so you can round-trip
    /// binary data read with `theodore.fs.read_bytes`.
    ///
    /// ```lua
    /// local encoded = theodore.base64.encode("hello")
    /// local decoded = theodore.base64.decode(encoded)
    /// ```
    "theodore.base64" => pub(crate) fn create_base64_table(), DOCS [
        encode, decode,
    ]
}
