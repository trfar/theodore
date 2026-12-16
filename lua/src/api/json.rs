use lua_macro::{lua_fn, lua_table};
use mlua::{
    AnyUserData, Lua, LuaString, Result as LuaResult, Table, UserData, UserDataMethods, Value,
};

use super::util::convert::{Luanil, TableExt, json_to_lua_with, lua_to_json};
use super::util::pair::{Pair, pair, try_pair};

pub(crate) const VALIDATOR_DOCS: crate::docs::ModuleDoc = crate::docs::ModuleDoc {
    name: "theodore.json.SchemaValidator",
    kind: crate::docs::DocKind::Class,
    desc: "A compiled JSON Schema validator. Create one with \
`theodore.json.schema_validator()` and reuse it to validate many values \
without recompiling the schema each time.",
    fns: &[crate::docs::FnDoc {
        name: "validate",
        args: "{value}",
        desc: "Check {value} against the compiled schema. Returns nil \
when the value is valid. When validation fails, returns a list of \
human-readable error strings.",
        params: &[crate::docs::ParamDoc {
            name: "{value}",
            ty: "any",
            desc: "The Lua value to validate.",
        }],
        returns: "(table?) Array of error strings, or nil if valid.",
        guard: None,
        value: false,
        example: "local errs = validator:validate({ name = 123 })\n\
if errs then\n\
  for _, msg in ipairs(errs) do print(msg) end\n\
end",
    }],
};

/// Schema compile errors surface at creation time, before spending any tokens.
struct LuaSchemaValidator {
    validator: jsonschema::Validator,
}

impl UserData for LuaSchemaValidator {
    fn add_methods<M: UserDataMethods<Self>>(methods: &mut M) {
        methods.add_method("validate", |lua, this, value: Value| {
            let json = lua_to_json(lua, &value)?;
            let errors: Vec<String> = this
                .validator
                .iter_errors(&json)
                .map(|e| {
                    let path = e.instance_path().to_string();
                    if path.is_empty() {
                        e.to_string()
                    } else {
                        format!("at {path}: {e}")
                    }
                })
                .collect();
            if errors.is_empty() {
                return Ok(Value::Nil);
            }
            let tbl = lua.create_table()?;
            for (i, err) in errors.into_iter().enumerate() {
                tbl.set(i + 1, err)?;
            }
            Ok(Value::Table(tbl))
        });
    }
}

/// Turn a Lua value into a JSON string. Tables, strings, numbers,
/// booleans, nil, and `theodore.NIL` (which becomes null) all work. A
/// `theodore.image.Image` becomes `{ type = "base64", media_type, data }`.
/// Functions, threads, other userdata, and tables that contain themselves
/// cannot be encoded.
///
/// A table is an array when it came from a JSON array (`theodore.json.decode`,
/// `theodore.deepcopy` of one), or when all its keys are positive integers and
/// its largest key is at most 10 or at most twice the number of keys, with
/// null in the gaps like `vim.json.encode`. Any other table is an object,
/// with number and boolean keys written as strings.
///
/// @param value any Lua value to encode.
/// @return (string?, string?) JSON string, or nil plus an error.
/// @example
/// local s, err = theodore.json.encode({ name = "project", version = 1 })
/// print(s) -- {"name":"project","version":1}
#[lua_fn]
fn encode(lua: &Lua, value: Value) -> LuaResult<Pair<String>> {
    let json = try_pair!(lua_to_json(lua, &value));
    Ok(pair(serde_json::to_string(&json)))
}

/// Parse a JSON string into a Lua value. Objects become tables and
/// arrays become 1-indexed sequences. Every JSON null becomes `theodore.NIL`, so
/// a key holding null is still there and encoding the result gives the same
/// JSON back. `theodore.NIL` is a special value that stands for JSON null. It is
/// truthy, so test for null with `x == theodore.NIL`.
///
/// Pass `opts.luanil` to get plain nil instead, like `vim.json.decode`.
/// `luanil.object` does so for nulls inside objects and `luanil.array` for
/// nulls inside arrays. A null at the top level is always `theodore.NIL`.
///
/// @param str string JSON string to decode.
/// @param opts table? Optional. `luanil` (table with boolean `object` and `array`) turns those nulls into nil.
/// @return (any?, string?) Decoded value, or nil plus an error.
/// @example
/// local t, err = theodore.json.decode('{"x": 42, "y": null}')
/// print(t.x) -- 42
/// print(t.y == theodore.NIL) -- true
///
/// local u = theodore.json.decode('{"y": null}', { luanil = { object = true } })
/// print(u.y) -- nil
#[lua_fn]
fn decode(lua: &Lua, str: LuaString, opts: Option<Table>) -> LuaResult<Pair<Value>> {
    let luanil = match opts {
        Some(opts) => opts.opt::<Table>("luanil")?,
        None => None,
    };
    let luanil = luanil.map_or(Luanil::NONE, |luanil| Luanil {
        object: luanil.opt_bool("object").unwrap_or(false),
        array: luanil.opt_bool("array").unwrap_or(false),
    });
    let value = try_pair!(serde_json::from_slice::<serde_json::Value>(&str.as_bytes()));
    Ok((Some(json_to_lua_with(lua, &value, &luanil)?), None))
}

/// Compile a JSON Schema into a reusable validator object. Supports
/// draft-07, 2019-09, and 2020-12. Schema errors show up right away so
/// you catch mistakes before doing any real work.
///
/// @param schema table JSON Schema as a Lua table.
/// @return (theodore.json.SchemaValidator?, string?) Validator, or nil plus an error.
/// @example
/// local v, err = theodore.json.schema_validator({
///   type = "object",
///   properties = { name = { type = "string" } },
///   required = { "name" },
/// })
/// local errs = v:validate({ name = "project" })
/// assert(errs == nil)
#[lua_fn]
fn schema_validator(lua: &Lua, schema: Value) -> LuaResult<Pair<AnyUserData>> {
    let schema_json = try_pair!(lua_to_json(lua, &schema));
    let validator = try_pair!(jsonschema::validator_for(&schema_json));
    Ok((
        Some(lua.create_userdata(LuaSchemaValidator { validator })?),
        None,
    ))
}

lua_table! {
    /// JSON encoding, decoding, and schema validation. Encode Lua
    /// tables to JSON strings, decode JSON back into tables, and
    /// optionally validate data against a JSON Schema.
    ///
    /// ```lua
    /// local s = theodore.json.encode({ ok = true })
    /// local t = theodore.json.decode(s)
    /// ```
    "theodore.json" => pub(crate) fn create_json_table(), DOCS [
        encode, decode, schema_validator,
    ]
}
