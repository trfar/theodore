use std::ffi::c_void;

use mlua::{FromLua, Lua, LuaSerdeExt, Result as LuaResult, Table, Value};
use serde_json::{Number, Value as JsonValue};

use crate::api::image::LuaImage;

pub(crate) const NIL_TOOL_RESULT_ERR: &str = "tool returned nil without an error message";
pub(crate) const UNSUPPORTED_JSON_VALUE_ERR: &str = "cannot convert to JSON a value of type";
const UNSUPPORTED_JSON_KEY_ERR: &str = "cannot make a JSON object key from a key of type";
const RECURSIVE_TABLE_ERR: &str = "cannot convert to JSON a table that contains itself";
const TOO_DEEP_ERR: &str = "cannot convert to JSON tables nested deeper than";
pub(crate) const UNKNOWN_FIELD_ERR: &str = "unknown field";
pub(crate) const REQUIRED_ERR: &str = "is required";
const MAX_EXACT_INTEGER: f64 = 9_007_199_254_740_992.0;

/// How many nulls an array encoding may invent for keys the table does not
/// hold. A JSON null arrives as an absent Lua key, so a round trip has to be
/// able to put a few back, but nothing bounds the largest key a table carries.
/// Past this the table is a sparse map, not an array, and the object encoding
/// keeps every key while allocating per entry.
const MAX_ARRAY_HOLES: usize = 4096;
/// lua-cjson's `encode_sparse_array` defaults, so a table `vim.json.encode`
/// writes as an array is an array here too. Plugins copy that code over.
/// cjson errors on a table sparser than this, we write an object instead.
const SPARSE_ARRAY_SAFE_LEN: usize = 10;
const SPARSE_ARRAY_RATIO: usize = 2;
/// How deep a JSON conversion follows nested tables, so a deep structure
/// fails instead of overflowing the stack. Same as mlua's serde limit.
const MAX_JSON_DEPTH: usize = 128;

/// An `Option<T>` that reads `theodore.NIL` as `None`. mlua reads any non-nil
/// value as `Some`, so a field from `theodore.json.decode` that held null would
/// count as set, and an `Option<String>` would throw on it. `#[lua_fn]` reads
/// every `Option<T>` parameter through this.
pub(crate) struct NilAsNone<T>(pub(crate) Option<T>);

impl<T: FromLua> FromLua for NilAsNone<T> {
    fn from_lua(value: Value, lua: &Lua) -> LuaResult<Self> {
        if value.is_null() {
            return Ok(Self(None));
        }
        Option::<T>::from_lua(value, lua).map(Self)
    }
}

/// The way the host reads an optional key from a plugin's table. Absent, nil
/// and `theodore.NIL` all give `None`, so a table straight from `theodore.json.decode`
/// works and `{ focus = theodore.NIL }` never reads as `focus = true`.
/// `get::<Option<T>>` and `get::<bool>` miss that, and a test keeps them out.
pub(crate) trait TableExt {
    /// Errors only when the value is there and has the wrong type.
    fn opt<T: FromLua>(&self, key: &str) -> LuaResult<Option<T>>;

    /// mlua reads `bool` by Lua truthiness and never fails, so `get::<bool>`
    /// answers `Ok(false)` for a missing key and quietly kills whatever
    /// `unwrap_or(true)` sat behind it. `Option<bool>` keeps absent apart from
    /// an explicit `false`.
    fn opt_bool(&self, key: &str) -> Option<bool> {
        self.opt(key).ok().flatten()
    }

    /// A size or a timeout, where `0` means "use the default", so
    /// it gives `None` like a missing key. There is no ceiling here on purpose:
    /// sizes are capped where the buffer is taken, so no caller can forget it.
    /// The error names {key} because mlua's conversion error does not.
    fn opt_nonzero<T: FromLua + PartialEq + Default>(&self, key: &str) -> LuaResult<Option<T>> {
        let value = self
            .opt::<T>(key)
            .map_err(|e| mlua::Error::runtime(format!("invalid {key}: {e}")))?;
        Ok(value.filter(|v| *v != T::default()))
    }
}

impl TableExt for Table {
    fn opt<T: FromLua>(&self, key: &str) -> LuaResult<Option<T>> {
        Ok(self.get::<NilAsNone<T>>(key)?.0)
    }
}

/// A missing `opts` table reads like an empty one.
impl TableExt for Option<&Table> {
    fn opt<T: FromLua>(&self, key: &str) -> LuaResult<Option<T>> {
        match self {
            Some(table) => table.opt(key),
            None => Ok(None),
        }
    }
}

pub(crate) fn bytes_arg(val: &Value, what: &str) -> LuaResult<Vec<u8>> {
    match val {
        Value::String(s) => Ok(s.as_bytes().to_vec()),
        Value::Buffer(b) => Ok(b.to_vec()),
        _ => Err(mlua::Error::runtime(format!(
            "{what}: expected string or buffer, got {}",
            val.type_name()
        ))),
    }
}

pub(crate) fn required<T: mlua::FromLua>(opts: &Table, context: &str, key: &str) -> LuaResult<T> {
    opts.opt::<T>(key)?
        .ok_or_else(|| mlua::Error::runtime(format!("{context}: '{key}' {REQUIRED_ERR}")))
}

/// Throws on a key of {table} outside {allowed}, so a typo is an error
/// instead of an option that silently does nothing.
pub(crate) fn reject_unknown_fields(
    table: &Table,
    allowed: &[&str],
    context: &str,
) -> LuaResult<()> {
    for pair in table.pairs::<Value, Value>() {
        let (key, _) = pair?;
        let Value::String(key) = key else {
            return Err(mlua::Error::runtime(format!(
                "{context}: field names must be strings"
            )));
        };
        let key = key.to_str()?;
        if !allowed.contains(&key.as_ref()) {
            return Err(mlua::Error::runtime(format!(
                "{context}: {UNKNOWN_FIELD_ERR} {key:?}"
            )));
        }
    }
    Ok(())
}

pub(crate) fn lua_tool_result(values: mlua::MultiValue) -> Result<String, String> {
    let mut iter = values.into_iter();
    match iter.next() {
        Some(Value::String(s)) => Ok(s.to_string_lossy()),
        Some(Value::Nil) | None => match iter.next() {
            Some(Value::String(err)) => Err(err.to_string_lossy()),
            _ => Err(NIL_TOOL_RESULT_ERR.into()),
        },
        Some(other) => Err(format!(
            "tool returned {} (expected string)",
            other.type_name()
        )),
    }
}

/// Which JSON nulls become nil instead of [`Value::NULL`] (`theodore.NIL`) inside
/// a container, mirroring the `luanil` option of `vim.json.decode`.
pub(crate) struct Luanil {
    pub object: bool,
    pub array: bool,
}

impl Luanil {
    pub(crate) const NONE: Self = Self {
        object: false,
        array: false,
    };
    pub(crate) const ALL: Self = Self {
        object: true,
        array: true,
    };
}

/// Convert a [`serde_json::Value`] into a Lua value for the plugin to
/// consume: every null becomes nil, so a key holding null is simply absent.
///
/// Use this for host-built tables (handler arguments, event payloads, ctx
/// fields, provider tables), where `if opts.limit then` must keep working.
/// Use [`json_to_lua_exact`] for JSON a plugin may hand back to the host.
///
/// Converts by hand rather than with mlua's `to_value`: monty turns on
/// serde_json's `arbitrary_precision` feature for the whole workspace, and with
/// it a number serializes as a little tagged struct instead of a plain scalar,
/// so plugins would get a Lua table where they asked for a number.
pub(crate) fn json_to_lua(lua: &Lua, value: &JsonValue) -> LuaResult<Value> {
    if value.is_null() {
        return Ok(Value::Nil);
    }
    json_to_lua_with(lua, value, &Luanil::ALL)
}

/// [`json_to_lua`], except every null becomes `theodore.NIL`, so a Lua → JSON
/// round trip gives back the same JSON.
pub(crate) fn json_to_lua_exact(lua: &Lua, value: &JsonValue) -> LuaResult<Value> {
    json_to_lua_with(lua, value, &Luanil::NONE)
}

/// A top-level null stays `theodore.NIL`, as in `vim.json.decode`, since there is
/// no container for `luanil` to apply to.
pub(crate) fn json_to_lua_with(lua: &Lua, value: &JsonValue, luanil: &Luanil) -> LuaResult<Value> {
    Ok(match value {
        JsonValue::Null => Value::NULL,
        JsonValue::Bool(b) => Value::Boolean(*b),
        JsonValue::Number(n) => match (n.as_i64(), n.as_f64()) {
            (Some(i), _) => lua.pack(i)?,
            (_, Some(f)) => Value::Number(f),
            _ => Value::Nil,
        },
        JsonValue::String(s) => Value::String(lua.create_string(s)?),
        JsonValue::Array(items) => {
            let table = lua.create_table_with_capacity(items.len(), 0)?;
            for (idx, item) in items.iter().enumerate() {
                table.set(idx + 1, element(lua, item, luanil.array, luanil)?)?;
            }
            table.set_metatable(Some(lua.array_metatable()))?;
            Value::Table(table)
        }
        JsonValue::Object(map) => {
            let table = lua.create_table_with_capacity(0, map.len())?;
            for (key, val) in map {
                table.set(key.as_str(), element(lua, val, luanil.object, luanil)?)?;
            }
            Value::Table(table)
        }
    })
}

fn element(lua: &Lua, value: &JsonValue, null_is_nil: bool, luanil: &Luanil) -> LuaResult<Value> {
    if null_is_nil && value.is_null() {
        return Ok(Value::Nil);
    }
    json_to_lua_with(lua, value, luanil)
}

/// Convert a Lua value into a [`serde_json::Value`] by hand.
///
/// Symmetric counterpart to [`json_to_lua`]. We avoid mlua's `from_value`
/// for the same `arbitrary_precision` reason documented above. Both nil and
/// `theodore.NIL` become null, and a `theodore.image.Image` its storage shape. This is
/// the only Lua → JSON conversion, so `theodore.json.encode` and every host reader
/// agree. Anything else JSON cannot hold (functions, threads, other userdata,
/// buffers, tables that contain themselves) is an error, never a silent null.
pub(crate) fn lua_to_json(lua: &Lua, val: &Value) -> LuaResult<JsonValue> {
    within_template(lua, val, None, &mut Vec::new()).map_err(ConvertError::into_lua)
}

/// [`lua_to_json`], guided by the JSON that [`json_to_lua`] built `val` from:
/// whatever the Lua side produced wins, and a null the Lua side left absent is
/// restored from `template`.
///
/// A JSON null arrives as a Lua nil, and assigning nil to a table key is a
/// no-op, so a layer never sees a null and cannot hand one back. They have to
/// be carried across instead. Guiding stops wherever the two sides stop being
/// the same container kind, so a layer that swapped a subtree for a scalar owns
/// it outright. The price: a layer cannot delete a key whose value is null, it
/// comes back, while deleting a key holding a real value works.
pub(crate) fn lua_to_json_within(
    lua: &Lua,
    val: &Value,
    template: &JsonValue,
) -> LuaResult<JsonValue> {
    within_template(lua, val, Some(template), &mut Vec::new()).map_err(ConvertError::into_lua)
}

/// A conversion error and the keys leading to the value that failed,
/// innermost first, so the author can find the bad value in a big table.
/// Keys are only added while the error unwinds, so a conversion that
/// succeeds never pays for the path.
struct ConvertError {
    error: mlua::Error,
    path: Vec<String>,
}

impl From<mlua::Error> for ConvertError {
    fn from(error: mlua::Error) -> Self {
        Self {
            error,
            path: Vec::new(),
        }
    }
}

impl ConvertError {
    fn at(mut self, key: &Value) -> Self {
        self.path.push(key_path_segment(key));
        self
    }

    fn into_lua(self) -> mlua::Error {
        if self.path.is_empty() {
            return self.error;
        }
        let message = match self.error {
            mlua::Error::RuntimeError(message) => message,
            other => other.to_string(),
        };
        let path: String = self.path.iter().rev().map(String::as_str).collect();
        mlua::Error::runtime(format!("{message} at {path}"))
    }
}

/// How Lua code would index `key`: `.name` for identifier keys, `[3]` for
/// numbers, and a quoted `["a.b"]` for strings that `.` cannot reach.
fn key_path_segment(key: &Value) -> String {
    match key {
        Value::String(s) => {
            let s = s.to_string_lossy();
            let identifier = s.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_')
                && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
            if identifier {
                format!(".{s}")
            } else {
                format!("[{s:?}]")
            }
        }
        Value::Integer(i) => format!("[{i}]"),
        Value::Number(n) => format!("[{n}]"),
        Value::Boolean(b) => format!("[{b}]"),
        other => format!("[{}]", other.type_name()),
    }
}

/// `ancestors` holds the tables being converted around `val`, so a table
/// that contains itself fails instead of recursing forever.
fn within_template(
    lua: &Lua,
    val: &Value,
    template: Option<&JsonValue>,
    ancestors: &mut Vec<*const c_void>,
) -> Result<JsonValue, ConvertError> {
    Ok(match val {
        Value::Nil => JsonValue::Null,
        _ if val.is_null() => JsonValue::Null,
        Value::Boolean(b) => JsonValue::Bool(*b),
        Value::Integer(n) => JsonValue::Number((*n).into()),
        Value::Number(n) if n.fract() == 0.0 && n.abs() <= MAX_EXACT_INTEGER => {
            JsonValue::Number((*n as i64).into())
        }
        Value::Number(n) => Number::from_f64(*n)
            .map(JsonValue::Number)
            .unwrap_or(JsonValue::Null),
        Value::String(s) => JsonValue::String(s.to_str()?.to_owned()),
        Value::Table(tbl) => {
            let ptr = tbl.to_pointer();
            if ancestors.contains(&ptr) {
                return Err(mlua::Error::runtime(RECURSIVE_TABLE_ERR).into());
            }
            if ancestors.len() >= MAX_JSON_DEPTH {
                return Err(
                    mlua::Error::runtime(format!("{TOO_DEEP_ERR} {MAX_JSON_DEPTH}")).into(),
                );
            }
            ancestors.push(ptr);
            let json = table_to_json(lua, tbl, template, ancestors);
            ancestors.pop();
            json?
        }
        Value::UserData(ud) if ud.is::<LuaImage>() => {
            serde_json::to_value(ud.borrow::<LuaImage>()?.to_source())
                .map_err(mlua::Error::external)?
        }
        other => {
            return Err(mlua::Error::runtime(format!(
                "{UNSUPPORTED_JSON_VALUE_ERR} {}",
                other.type_name()
            ))
            .into());
        }
    })
}

fn table_to_json(
    lua: &Lua,
    tbl: &Table,
    template: Option<&JsonValue>,
    ancestors: &mut Vec<*const c_void>,
) -> Result<JsonValue, ConvertError> {
    // An untagged table serializes as a JSON array only when every key
    // is a positive integer, so no string key silently disappears. Gaps
    // become nulls by lua-cjson's rule, decided by the keys alone since
    // `lua_rawlen` borders are implementation-defined for sparse tables.
    // The array metatable outranks that, since `json_to_lua` writes it
    // on every JSON array and a null element leaves an absent key:
    // density cannot be re-derived, and the gaps are holes to fill with
    // null. Keys an array cannot express still fall back to the object
    // encoding, which keeps all of them. A fresh `{}` cannot say which
    // it is, so the template decides: a layer emptying a list with
    // `value.paths = {}` must not hand back an object.
    let mut has_non_int = false;
    let mut int_count = 0;
    let mut max_int = 0;
    let mut entries = Vec::new();
    for pair in tbl.pairs::<Value, Value>() {
        let (k, v) = pair?;
        match k {
            Value::Integer(i) if i > 0 => {
                int_count += 1;
                max_int = max_int.max(i as usize);
            }
            _ => has_non_int = true,
        }
        entries.push((k, v));
    }

    let tagged = tbl.metatable().as_ref() == Some(&lua.array_metatable());
    // Slots the entries do not pay for. The array encoding has to
    // materialize every one of them, and the largest key alone decides
    // how many, so this is the only thing standing between
    // `decoded[os.time()] = 1` and an allocation the size of a clock.
    let is_array = !has_non_int
        && if tagged {
            max_int - int_count <= MAX_ARRAY_HOLES
        } else if int_count == 0 {
            template.is_some_and(JsonValue::is_array)
        } else {
            max_int <= SPARSE_ARRAY_SAFE_LEN || max_int <= SPARSE_ARRAY_RATIO * int_count
        };
    if is_array {
        let template = template.and_then(JsonValue::as_array);
        // A trailing null never moved `max_int`, so only the template
        // knows the array ran on past the last key the Lua side kept.
        // A trailing non-null there was a real value the layer dropped.
        let mut len = max_int;
        while template.is_some_and(|t| t.get(len).is_some_and(JsonValue::is_null)) {
            len += 1;
        }
        let mut arr = vec![JsonValue::Null; len];
        for (k, v) in entries {
            let Value::Integer(i) = k else { unreachable!() };
            let idx = i as usize - 1;
            arr[idx] = within_template(lua, &v, template.and_then(|t| t.get(idx)), ancestors)
                .map_err(|e| e.at(&k))?;
        }
        return Ok(JsonValue::Array(arr));
    }

    let template = template.and_then(JsonValue::as_object);
    let mut map = serde_json::Map::new();
    for (k, v) in entries {
        let key = match &k {
            Value::String(s) => s.to_str()?.to_owned(),
            Value::Integer(i) => i.to_string(),
            Value::Number(n) => n.to_string(),
            Value::Boolean(b) => b.to_string(),
            other => {
                return Err(mlua::Error::runtime(format!(
                    "{UNSUPPORTED_JSON_KEY_ERR} {}",
                    other.type_name()
                ))
                .into());
            }
        };
        let child = template.and_then(|t| t.get(&key));
        let json = within_template(lua, &v, child, ancestors).map_err(|e| e.at(&k))?;
        map.insert(key, json);
    }
    for (key, _) in template.into_iter().flatten().filter(|(_, v)| v.is_null()) {
        map.entry(key.as_str()).or_insert(JsonValue::Null);
    }
    Ok(JsonValue::Object(map))
}
