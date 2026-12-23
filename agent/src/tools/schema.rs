//! Each tool has one `ParamSchema` that drives both the JSON Schema sent to the
//! LLM and the validator that checks its response. One source of truth keeps
//! them from drifting. A few keys (`alias`, `value_alias`, `accept_single`,
//! `hint`) deliberately widen the validator past the advertised schema, so a
//! model that sends the right thing in the wrong shape avoids a round trip.
//!
//! Validation errors are our own types with a single `Display` impl so the
//! model never sees a raw serde message we did not write.

use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};
use std::fmt::{self, Display, Formatter, Write};
use std::sync::{LazyLock, Mutex};

use jsonrepair::{Options as RepairOpts, loads as repair_loads};
use serde_json::{Value, json};
use tracing::{debug, warn};

pub(crate) const PARAM_PREVIEW_MAX: usize = 120;

const PREVIEW_SUFFIX: &str = "...";
const JSON_ENCODED_ARRAY_HINT: &str = "Pass a JSON array, not a JSON-encoded string.";
const JSON_ENCODED_OBJECT_HINT: &str = "Pass a JSON object, not a JSON-encoded string.";
const ARRAY_MISSING_ITEMS: &str = "array schema missing items";
/// Beyond this many, a missing-parameter error says how many were left out.
const UNKNOWN_KEYS_MAX: usize = 3;

/// Keyed by the schema's JSON text, not `Value` equality, which ignores key
/// order, so a hit always hands the model the property order the plugin wrote.
static SCHEMAS: LazyLock<Mutex<HashMap<String, &'static ParamSchema>>> =
    LazyLock::new(Mutex::default);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParamKind {
    Null,
    Bool,
    Integer,
    Number,
    String,
    Array,
    Object,
}

impl ParamKind {
    pub(crate) fn of(v: &Value) -> Self {
        match v {
            Value::Null => Self::Null,
            Value::Bool(_) => Self::Bool,
            Value::Number(n) if n.is_i64() || n.is_u64() => Self::Integer,
            Value::Number(_) => Self::Number,
            Value::String(_) => Self::String,
            Value::Array(_) => Self::Array,
            Value::Object(_) => Self::Object,
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Null => "null",
            Self::Bool => "boolean",
            Self::Integer => "integer",
            Self::Number => "number",
            Self::String => "string",
            Self::Array => "array",
            Self::Object => "object",
        }
    }
}

impl Display for ParamKind {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// `(name, schema, required, aliases, hint)`, where the hint is guidance for
/// the model when this required property is missing.
pub(crate) type Property = (
    &'static str,
    &'static ParamSchema,
    bool,
    &'static [&'static str],
    &'static str,
);

#[derive(Debug)]
pub enum ParamSchema {
    Primitive {
        kind: ParamKind,
        description: &'static str,
    },
    Enum {
        variants: &'static [&'static str],
        /// Synonym to variant. The model never sees these, so a schema can
        /// take what models say without inviting it.
        aliases: &'static [(&'static str, &'static str)],
        /// Guidance for the model when the value is not a variant.
        hint: &'static str,
        description: &'static str,
    },
    Array {
        items: &'static ParamSchema,
        /// Accept the item itself where the array should be, including at the
        /// parent level when this property is the one that is missing.
        accept_single: bool,
        description: &'static str,
    },
    Object {
        properties: &'static [Property],
        description: &'static str,
    },
    /// `{"type": "object"}` with no `properties`: any object, keys kept as
    /// they come. Unlike `Any`, the model sees the type and a stringified
    /// object still gets decoded.
    OpenObject {
        description: &'static str,
    },
    Any {
        description: &'static str,
    },
}

pub fn to_json_schema(s: &ParamSchema) -> Value {
    match s {
        ParamSchema::Primitive { kind, description } => {
            let mut v = json!({ "type": kind.to_string() });
            if !description.is_empty() {
                v["description"] = json!(description);
            }
            v
        }
        ParamSchema::Enum {
            variants,
            description,
            ..
        } => {
            let mut v = json!({ "type": "string", "enum": variants });
            if !description.is_empty() {
                v["description"] = json!(description);
            }
            v
        }
        ParamSchema::Array {
            items, description, ..
        } => {
            let mut v = json!({
                "type": "array",
                "items": to_json_schema(items),
            });
            if !description.is_empty() {
                v["description"] = json!(description);
            }
            v
        }
        ParamSchema::Object {
            properties,
            description,
        } => {
            let props: serde_json::Map<String, Value> = properties
                .iter()
                .map(|(name, sub, ..)| ((*name).into(), to_json_schema(sub)))
                .collect();
            let required: Vec<&&str> = properties
                .iter()
                .filter_map(|(name, _, req, ..)| req.then_some(name))
                .collect();
            let mut v = json!({
                "type": "object",
                "properties": props,
                "additionalProperties": false,
            });
            if !required.is_empty() {
                v["required"] = json!(required);
            }
            if !description.is_empty() {
                v["description"] = json!(description);
            }
            v
        }
        ParamSchema::OpenObject { description } => {
            let mut v = json!({ "type": "object", "additionalProperties": true });
            if !description.is_empty() {
                v["description"] = json!(description);
            }
            v
        }
        ParamSchema::Any { description } => {
            if description.is_empty() {
                json!({})
            } else {
                json!({ "description": description })
            }
        }
    }
}

/// Leaks everything to get `&'static` lifetimes for `ParamSchema`. Each
/// distinct schema leaks once and a `/reload` reuses it, so only an edited
/// schema leaks again. A broken one is not cached and fails on every load.
pub fn try_from_json(v: &Value) -> Result<&'static ParamSchema, String> {
    match SCHEMAS.lock().unwrap().entry(v.to_string()) {
        Entry::Occupied(cached) => Ok(*cached.get()),
        Entry::Vacant(slot) => Ok(*slot.insert(build_schema(v)?)),
    }
}

fn hint_of(schema: &Value) -> &'static str {
    schema
        .get("hint")
        .and_then(Value::as_str)
        .map(|s| -> &'static str { Box::leak(s.to_owned().into_boxed_str()) })
        .unwrap_or("")
}

fn build_schema(v: &Value) -> Result<&'static ParamSchema, String> {
    let description: &'static str = v
        .get("description")
        .and_then(|d| d.as_str())
        .map(|s| -> &'static str { Box::leak(s.to_owned().into_boxed_str()) })
        .unwrap_or("");

    let type_str = v.get("type").and_then(|t| t.as_str());

    let schema = match type_str {
        Some("string") if v.get("enum").is_some() => {
            let variants: &'static [&'static str] = Box::leak(
                v["enum"]
                    .as_array()
                    .ok_or("enum must be an array")?
                    .iter()
                    .map(|e| -> Result<&'static str, String> {
                        let s = e.as_str().ok_or("enum variant must be a string")?;
                        Ok(Box::leak(s.to_owned().into_boxed_str()))
                    })
                    .collect::<Result<Vec<_>, _>>()?
                    .into_boxed_slice(),
            );
            let aliases: &'static [(&'static str, &'static str)] = match v.get("value_alias") {
                None => &[],
                Some(value_alias) => {
                    let map = value_alias
                        .as_object()
                        .ok_or("value_alias must be an object")?;
                    Box::leak(
                        map.iter()
                            .map(
                                |(alias, target)| -> Result<(&'static str, &'static str), String> {
                                    let target = target
                                        .as_str()
                                        .ok_or("value_alias target must be a string")?;
                                    if !variants.contains(&target) {
                                        return Err(format!(
                                            "value_alias target '{target}' is not an enum variant"
                                        ));
                                    }
                                    Ok((
                                        Box::leak(alias.clone().into_boxed_str()),
                                        Box::leak(target.to_owned().into_boxed_str()),
                                    ))
                                },
                            )
                            .collect::<Result<Vec<_>, _>>()?
                            .into_boxed_slice(),
                    )
                }
            };
            ParamSchema::Enum {
                variants,
                aliases,
                hint: hint_of(v),
                description,
            }
        }
        Some("string") => ParamSchema::Primitive {
            kind: ParamKind::String,
            description,
        },
        Some("integer") => ParamSchema::Primitive {
            kind: ParamKind::Integer,
            description,
        },
        Some("number") => ParamSchema::Primitive {
            kind: ParamKind::Number,
            description,
        },
        Some("boolean") => ParamSchema::Primitive {
            kind: ParamKind::Bool,
            description,
        },
        Some("array") => {
            let items_val = v.get("items").ok_or(ARRAY_MISSING_ITEMS)?;
            let items: &'static ParamSchema = build_schema(items_val)?;
            let accept_single = v
                .get("accept_single")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            ParamSchema::Array {
                items,
                accept_single,
                description,
            }
        }
        Some("object") if v.get("properties").is_none() => ParamSchema::OpenObject { description },
        Some("object") => parse_object_schema(v, description)?,
        // A schema that spells out `properties` but forgets `type` is an object
        // and nothing else. Reading it as "any value" used to throw the whole
        // parameter list away, so the tool quietly arrived with no arguments.
        // This is still only a guess though, and the plugins that forget `type`
        // at the root are the same ones that write a sloppy nested schema, so a
        // failure here would newly refuse a plugin that used to load and take
        // all of its tools, commands and hooks with it. We keep the old "any
        // value" answer in that case, which is never worse than before.
        None if v.get("properties").is_some_and(Value::is_object) => {
            parse_object_schema(v, description).unwrap_or_else(|error| {
                warn!(
                    error,
                    "tool schema lists properties but one of them is malformed"
                );
                ParamSchema::Any { description }
            })
        }
        _ => ParamSchema::Any { description },
    };

    Ok(Box::leak(Box::new(schema)))
}

fn parse_object_schema(v: &Value, description: &'static str) -> Result<ParamSchema, String> {
    let props_map = v
        .get("properties")
        .and_then(|p| p.as_object())
        .ok_or("object schema missing properties")?;
    let required: Vec<&str> = v
        .get("required")
        .and_then(|r| r.as_array())
        .map(|arr| arr.iter().filter_map(|x| x.as_str()).collect())
        .unwrap_or_default();
    let properties: &'static [Property] = Box::leak(
        props_map
            .iter()
            .map(|(name, sub)| -> Result<Property, String> {
                let static_name: &'static str = Box::leak(name.clone().into_boxed_str());
                let inline_required = sub
                    .get("required")
                    .and_then(|r| r.as_bool())
                    .unwrap_or(false);
                let static_schema: &'static ParamSchema = build_schema(sub)?;
                let is_required = inline_required || required.contains(&name.as_str());
                let aliases: &'static [&'static str] = match sub.get("alias") {
                    Some(Value::String(s)) => {
                        let leaked: &'static str = Box::leak(s.clone().into_boxed_str());
                        Box::leak(vec![leaked].into_boxed_slice())
                    }
                    Some(Value::Array(arr)) => Box::leak(
                        arr.iter()
                            .filter_map(|v| v.as_str())
                            .map(|s| -> &'static str { Box::leak(s.to_owned().into_boxed_str()) })
                            .collect::<Vec<_>>()
                            .into_boxed_slice(),
                    ),
                    _ => &[],
                };
                Ok((
                    static_name,
                    static_schema,
                    is_required,
                    aliases,
                    hint_of(sub),
                ))
            })
            .collect::<Result<Vec<_>, _>>()?
            .into_boxed_slice(),
    );
    Ok(ParamSchema::Object {
        properties,
        description,
    })
}

#[derive(Debug, Clone)]
enum PathSeg {
    Field(&'static str),
    Index(usize),
}

#[derive(Debug, Default, Clone)]
pub struct JsonPath(Vec<PathSeg>);

impl JsonPath {
    pub(crate) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    fn with_field<R>(&mut self, name: &'static str, f: impl FnOnce(&mut Self) -> R) -> R {
        self.0.push(PathSeg::Field(name));
        let out = f(self);
        self.0.pop();
        out
    }

    fn with_index<R>(&mut self, i: usize, f: impl FnOnce(&mut Self) -> R) -> R {
        self.0.push(PathSeg::Index(i));
        let out = f(self);
        self.0.pop();
        out
    }
}

impl Display for JsonPath {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        let mut first = true;
        for seg in &self.0 {
            match seg {
                PathSeg::Field(name) => {
                    if !first {
                        f.write_char('.')?;
                    }
                    f.write_str(name)?;
                }
                PathSeg::Index(i) => write!(f, "[{i}]")?,
            }
            first = false;
        }
        Ok(())
    }
}

#[derive(Debug)]
pub struct ToolInputError {
    pub path: JsonPath,
    pub kind: ToolInputErrorKind,
    unknown: Vec<String>,
    hint: &'static str,
}

#[derive(Debug)]
pub enum ToolInputErrorKind {
    Missing {
        expected: &'static str,
        /// The properties of the object the parameter belongs to, so one
        /// error tells the model everything that object requires.
        siblings: &'static [Property],
    },
    TypeMismatch {
        expected: ParamKind,
        got: ParamKind,
        preview: Option<String>,
    },
    NotInEnum {
        expected: &'static [&'static str],
        got: String,
        suggested_variant: Option<&'static str>,
    },
    InternalBug {
        detail: String,
    },
}

impl ToolInputError {
    fn at(path: &JsonPath, kind: ToolInputErrorKind) -> Self {
        Self {
            path: path.clone(),
            kind,
            unknown: Vec::new(),
            hint: "",
        }
    }

    pub(crate) fn missing(
        path: &JsonPath,
        expected: &'static str,
        siblings: &'static [Property],
    ) -> Self {
        Self::at(path, ToolInputErrorKind::Missing { expected, siblings })
    }
}

impl Display for ToolInputError {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        if self.path.is_empty() {
            f.write_str("invalid tool input: ")?;
        } else {
            write!(f, "invalid parameter '{}': ", self.path)?;
        }
        match &self.kind {
            ToolInputErrorKind::Missing { expected, siblings } => {
                write!(f, "required, expected {expected}")?;
                let mut required = siblings
                    .iter()
                    .filter(|(_, _, required, _, _)| *required)
                    .map(|(name, ..)| *name);
                if let (Some(first), Some(second)) = (required.next(), required.next()) {
                    write!(f, ". Required: {first}, {second}")?;
                    required.try_for_each(|name| write!(f, ", {name}"))?;
                    f.write_str(".")?;
                }
                Ok(())
            }
            ToolInputErrorKind::TypeMismatch {
                expected,
                got,
                preview,
            } => {
                write!(f, "expected {expected}, got {got}")?;
                if let Some(p) = preview {
                    let encoded = match expected {
                        ParamKind::Array => Some(JSON_ENCODED_ARRAY_HINT),
                        ParamKind::Object => Some(JSON_ENCODED_OBJECT_HINT),
                        _ => None,
                    };
                    if let Some(encoded) = encoded {
                        write!(f, ". {encoded}")?;
                    }
                    write!(f, " Preview: {p}")?;
                }
                Ok(())
            }
            ToolInputErrorKind::NotInEnum {
                expected,
                got,
                suggested_variant,
            } => {
                f.write_str("expected one of [")?;
                for (i, v) in expected.iter().enumerate() {
                    if i > 0 {
                        f.write_str(", ")?;
                    }
                    f.write_str(v)?;
                }
                write!(f, "], got {got}")?;
                if let Some(variant) = suggested_variant {
                    write!(f, ". Use {} alone.", preview(variant))?;
                }
                Ok(())
            }
            ToolInputErrorKind::InternalBug { detail } => {
                write!(f, "internal validator bug: {detail}")
            }
        }?;
        if !self.unknown.is_empty() {
            f.write_str(" Unknown keys: ")?;
            for (i, key) in self.unknown.iter().take(UNKNOWN_KEYS_MAX).enumerate() {
                if i > 0 {
                    f.write_str(", ")?;
                }
                f.write_str(&preview(key))?;
            }
            let rest = self.unknown.len().saturating_sub(UNKNOWN_KEYS_MAX);
            if rest > 0 {
                write!(f, " and {rest} more")?;
            }
        }
        if !self.hint.is_empty() {
            write!(f, " {}", self.hint)?;
        }
        Ok(())
    }
}

pub(crate) fn preview(s: &str) -> String {
    let mut out = String::with_capacity(s.len().min(PARAM_PREVIEW_MAX) + 4);
    out.push('"');
    let mut written = 0usize;
    for ch in s.chars() {
        let escaped = match ch {
            '\n' => Some("\\n"),
            '\t' => Some("\\t"),
            '\r' => Some("\\r"),
            '\\' => Some("\\\\"),
            '"' => Some("\\\""),
            _ => None,
        };
        let chunk_len = escaped.map_or(ch.len_utf8(), str::len);
        if written + chunk_len > PARAM_PREVIEW_MAX {
            out.push_str(PREVIEW_SUFFIX);
            break;
        }
        match escaped {
            Some(s) => out.push_str(s),
            None => out.push(ch),
        }
        written += chunk_len;
    }
    out.push('"');
    out
}

pub fn validate(schema: &ParamSchema, input: Value) -> Result<Value, ToolInputError> {
    walk(schema, input, &mut JsonPath::default())
}

fn walk(schema: &ParamSchema, value: Value, path: &mut JsonPath) -> Result<Value, ToolInputError> {
    match schema {
        ParamSchema::Any { .. } => Ok(value),
        ParamSchema::Primitive { kind, .. } => validate_primitive(*kind, value, path),
        ParamSchema::Enum {
            variants,
            aliases,
            hint,
            ..
        } => validate_enum(variants, aliases, hint, value, path),
        ParamSchema::Array { items, .. } => validate_array(items, value, path),
        ParamSchema::Object { properties, .. } => validate_object(properties, value, path),
        ParamSchema::OpenObject { .. } => coerce_container(value, ParamKind::Object, path),
    }
}

fn validate_primitive(
    expected: ParamKind,
    value: Value,
    path: &mut JsonPath,
) -> Result<Value, ToolInputError> {
    let got = ParamKind::of(&value);
    if got == expected || (expected == ParamKind::Number && got == ParamKind::Integer) {
        return Ok(value);
    }
    if let Some(coerced) = coerce_primitive(&value, expected) {
        log_coercion(path, got, expected, &value, &coerced);
        return Ok(coerced);
    }
    if got == ParamKind::Number
        && expected == ParamKind::Integer
        && let Some(i) = value.as_f64().and_then(f64_as_i64)
    {
        let coerced = Value::from(i);
        log_coercion(path, got, expected, &value, &coerced);
        return Ok(coerced);
    }
    Err(ToolInputError::at(
        path,
        ToolInputErrorKind::TypeMismatch {
            expected,
            got,
            preview: None,
        },
    ))
}

fn validate_enum(
    variants: &'static [&'static str],
    aliases: &'static [(&'static str, &'static str)],
    hint: &'static str,
    value: Value,
    path: &mut JsonPath,
) -> Result<Value, ToolInputError> {
    match &value {
        Value::String(s) if variants.contains(&s.as_str()) => Ok(value),
        Value::String(s) => {
            if let Some((alias, canonical)) = aliases.iter().find(|(alias, _)| *alias == s.as_str())
            {
                warn!(path = %path, alias = %alias, canonical = %canonical, "resolved enum alias");
                return Ok(Value::String((*canonical).to_owned()));
            }
            let mut err = ToolInputError::at(
                path,
                ToolInputErrorKind::NotInEnum {
                    expected: variants,
                    got: preview(s),
                    suggested_variant: variants.iter().copied().find(|variant| {
                        s.strip_prefix(variant)
                            .is_some_and(|rest| rest.starts_with(char::is_whitespace))
                    }),
                },
            );
            err.hint = hint;
            Err(err)
        }
        other => Err(ToolInputError::at(
            path,
            ToolInputErrorKind::TypeMismatch {
                expected: ParamKind::String,
                got: ParamKind::of(other),
                preview: None,
            },
        )),
    }
}

fn validate_array(
    item_schema: &ParamSchema,
    value: Value,
    path: &mut JsonPath,
) -> Result<Value, ToolInputError> {
    let Value::Array(arr) = coerce_container(value, ParamKind::Array, path)? else {
        unreachable!("coerce_container(_, Array) returns an Array")
    };
    arr.into_iter()
        .enumerate()
        .map(|(i, item)| path.with_index(i, |p| walk(item_schema, item, p)))
        .collect::<Result<Vec<_>, _>>()
        .map(Value::Array)
}

fn schema_type_name(schema: &ParamSchema) -> &'static str {
    match schema {
        ParamSchema::Primitive { kind, .. } => kind.as_str(),
        ParamSchema::Enum { .. } => "string (enum)",
        ParamSchema::Array { .. } => "array",
        ParamSchema::Object { .. } | ParamSchema::OpenObject { .. } => "object",
        ParamSchema::Any { .. } => "any",
    }
}

fn validate_object(
    properties: &'static [Property],
    value: Value,
    path: &mut JsonPath,
) -> Result<Value, ToolInputError> {
    let Value::Object(mut map) = coerce_container(value, ParamKind::Object, path)? else {
        unreachable!("coerce_container(_, Object) returns an Object")
    };
    for &(name, _, _, aliases, _) in properties {
        if map.contains_key(name) {
            for alias in aliases {
                if map.remove(*alias).is_some() {
                    warn!(path = %path, alias = %alias, canonical = %name, "dropped alias (canonical present)");
                }
            }
            continue;
        }
        for alias in aliases {
            if let Some(v) = map.remove(*alias) {
                warn!(path = %path, alias = %alias, canonical = %name, "resolved alias to canonical key");
                map.insert(name.to_owned(), v);
                break;
            }
        }
    }
    let mut out = serde_json::Map::new();
    for (name, sub_schema, required, _, hint) in properties {
        match map.remove(*name) {
            Some(v) if v.is_null() && !required => {}
            Some(v) => {
                let validated = path.with_field(name, |p| walk(sub_schema, v, p))?;
                out.insert((*name).into(), validated);
            }
            None if *required => {
                if let Some(single) = single_item_array(sub_schema, &map) {
                    map.clear();
                    let validated = path.with_field(name, |p| walk(sub_schema, single, p))?;
                    out.insert((*name).into(), validated);
                    continue;
                }
                let expected = schema_type_name(sub_schema);
                let mut err =
                    path.with_field(name, |p| ToolInputError::missing(p, expected, properties));
                err.unknown = unknown_keys(&map, properties);
                err.hint = *hint;
                return Err(err);
            }
            None => {}
        }
    }
    for (extra_key, _) in map {
        warn!(path = %path, key = %extra_key, "dropped unknown tool parameter");
    }
    Ok(Value::Object(out))
}

/// Keys at this object that the schema does not know, named when a required
/// parameter is missing so the model can see what it sent instead.
fn unknown_keys(
    fields: &serde_json::Map<String, Value>,
    properties: &'static [Property],
) -> Vec<String> {
    fields
        .keys()
        .filter(|key| {
            !properties.iter().any(|(name, _, _, aliases, _)| {
                key.as_str() == *name || aliases.contains(&key.as_str())
            })
        })
        .cloned()
        .collect()
}

/// One item where the schema asks for an array of them, when the item's
/// required fields already sit at the parent level. Opted into per property,
/// so a call that forgot the array around one item still runs.
fn single_item_array(
    schema: &ParamSchema,
    fields: &serde_json::Map<String, Value>,
) -> Option<Value> {
    let ParamSchema::Array {
        items,
        accept_single: true,
        ..
    } = schema
    else {
        return None;
    };
    let ParamSchema::Object { properties, .. } = items else {
        return None;
    };
    let known = |key: &str| {
        properties
            .iter()
            .any(|(name, _, _, aliases, _)| key == *name || aliases.contains(&key))
    };
    let present = |name: &str, aliases: &[&str]| {
        fields.contains_key(name) || aliases.iter().any(|a| fields.contains_key(*a))
    };
    let complete = properties
        .iter()
        .filter(|(_, _, required, ..)| *required)
        .all(|(name, _, _, aliases, _)| present(name, aliases));
    (complete && !fields.is_empty() && fields.keys().all(|key| known(key)))
        .then(|| Value::Array(vec![Value::Object(fields.clone())]))
}

/// Models sometimes stringify arrays and objects, so we try parsing the
/// string as JSON before giving up.
fn coerce_container(
    value: Value,
    expected: ParamKind,
    path: &mut JsonPath,
) -> Result<Value, ToolInputError> {
    if ParamKind::of(&value) == expected {
        return Ok(value);
    }
    if let Value::String(s) = &value
        && let Some(parsed) = coerce_str_to(s, expected)
    {
        log_coercion(path, ParamKind::String, expected, &value, &parsed);
        return Ok(parsed);
    }
    if expected == ParamKind::Array {
        let single = match &value {
            v if ParamKind::of(v) == ParamKind::Object => Some(value.clone()),
            Value::String(s) => coerce_str_to(s, ParamKind::Object),
            _ => None,
        };
        if let Some(obj) = single {
            let wrapped = Value::Array(vec![obj]);
            log_coercion(
                path,
                ParamKind::of(&value),
                ParamKind::Array,
                &value,
                &wrapped,
            );
            return Ok(wrapped);
        }
    }
    let got = ParamKind::of(&value);
    let preview = if let Value::String(s) = &value {
        Some(preview(s))
    } else {
        None
    };
    Err(ToolInputError::at(
        path,
        ToolInputErrorKind::TypeMismatch {
            expected,
            got,
            preview,
        },
    ))
}

fn f64_as_i64(f: f64) -> Option<i64> {
    (f.fract() == 0.0 && f >= i64::MIN as f64 && f <= i64::MAX as f64).then_some(f as i64)
}

fn coerce_primitive(v: &Value, expected: ParamKind) -> Option<Value> {
    let s = v.as_str()?.trim();
    match expected {
        ParamKind::Integer => s
            .parse::<i64>()
            .ok()
            .or_else(|| f64_as_i64(s.parse::<f64>().ok()?))
            .map(Value::from),
        ParamKind::Number => s.parse::<f64>().ok().map(Value::from),
        ParamKind::Bool => parse_bool_like(s).map(Value::Bool),
        _ => None,
    }
}

/// Models stringify booleans, and some capitalize the word, so accept either
/// spelling in any case instead of bouncing the call back.
fn parse_bool_like(s: &str) -> Option<bool> {
    if s.eq_ignore_ascii_case("true") {
        Some(true)
    } else if s.eq_ignore_ascii_case("false") {
        Some(false)
    } else {
        None
    }
}

fn coerce_str_to(s: &str, expected: ParamKind) -> Option<Value> {
    let trimmed = s.trim();
    // A model may wrap a JSON-encoded container in a markdown code fence
    // (```json ... ```); the backtick lets `jsonrepair` skip the fence, so
    // admit it here instead of rejecting the string before repair runs.
    if !matches!(trimmed.as_bytes().first(), Some(b'[' | b'{' | b'`')) {
        return None;
    }

    if let Ok(parsed) = serde_json::from_str::<Value>(s)
        && ParamKind::of(&parsed) == expected
    {
        return Some(parsed);
    }

    let repaired = repair_loads(s, &RepairOpts::default()).ok()?;
    if ParamKind::of(&repaired) == expected {
        debug!(input = %preview(s), "repaired malformed JSON");
        Some(repaired)
    } else {
        None
    }
}

fn log_coercion(
    path: &JsonPath,
    from: ParamKind,
    to: ParamKind,
    original: &Value,
    coerced: &Value,
) {
    warn!(
        path = %path,
        from = %from,
        to = %to,
        original = %preview(&original.to_string()),
        coerced = %preview(&coerced.to_string()),
        "coerced tool param type"
    );
}

/// Sanitize a tool input schema to comply with OpenAI function-calling requirements.
///
/// OpenAI requires the top-level `parameters` of every function to be an object
/// schema with `properties` and `required` as an array.
/// Plugins can return schemas that break these rules, so this function repairs them
/// before they are sent to a provider.
///
/// A root without `type` is always made an object. The root describes the named
/// arguments of a function, so nothing else fits, and strict providers (MiniMax,
/// Kimi) reject a function whose `parameters` is `{}`. Nested schemas keep their
/// own shape, where an empty `{}` still means "any value".
pub fn sanitize_tool_input_schema(mut schema: Value) -> Value {
    let original = schema.clone();
    if let Value::Object(map) = &mut schema {
        map.entry("type").or_insert_with(|| json!("object"));
    } else {
        schema = json!({ "type": "object" });
    }
    sanitize_property_schema(&mut schema);
    if schema != original {
        tracing::debug!(
            from = %original,
            to = %schema,
            "sanitized tool input schema"
        );
    }
    schema
}

fn sanitize_object_schema(map: &mut serde_json::Map<String, Value>) {
    if !map.contains_key("type") {
        map.insert("type".to_string(), json!("object"));
    }
    if !map.contains_key("properties") {
        // A schema with no properties is an open object, not a closed empty
        // one: without `additionalProperties` a schema-following generator
        // can only ever emit `{}` for it.
        map.insert(
            "properties".to_string(),
            Value::Object(serde_json::Map::new()),
        );
        map.entry("additionalProperties")
            .or_insert_with(|| json!(true));
    }
    sanitize_required(map);

    if let Some(props) = map.get_mut("properties").and_then(|p| p.as_object_mut()) {
        for (_, prop_schema) in props {
            sanitize_property_schema(prop_schema);
        }
    }
}

fn sanitize_property_schema(schema: &mut Value) {
    match schema {
        Value::Object(map) => {
            let type_str = map.get("type").and_then(|v| v.as_str());

            if type_str == Some("object") || (type_str.is_none() && map.contains_key("properties"))
            {
                sanitize_object_schema(map);
            } else if type_str == Some("array") || map.contains_key("prefixItems") {
                if map.get("type").is_none_or(Value::is_string) {
                    map.insert("type".to_string(), json!("array"));
                }
                sanitize_array_schema(map);
            }
            // Anything else (primitives, enums, type unions, anyOf/$ref, ...)
            // is left untouched: OpenAI is called with strict:false, so
            // unusual schemas pass and guessing only corrupts them.
        }
        Value::Array(arr) => {
            for item in arr {
                sanitize_property_schema(item);
            }
        }
        _ => {}
    }
}

fn sanitize_array_schema(map: &mut serde_json::Map<String, Value>) {
    // OpenAI provider does not support tuple items (prefixItems).
    // Only the first element is kept; multi-element tuples are a non-goal
    // for the current tool schema boundary.
    if let Some(prefix) = map.remove("prefixItems") {
        let items = match prefix {
            Value::Array(mut arr) if !arr.is_empty() => {
                let mut first = arr.remove(0);
                sanitize_property_schema(&mut first);
                first
            }
            _ => Value::Object(serde_json::Map::new()),
        };
        map.insert("items".to_string(), items);
    }

    if let Some(items) = map.get_mut("items") {
        if items.is_array() {
            let old = std::mem::take(items);
            let mut arr = match old {
                Value::Array(arr) => arr,
                _ => Vec::new(),
            };
            let new_items = if arr.is_empty() {
                Value::Object(serde_json::Map::new())
            } else {
                let mut first = arr.remove(0);
                sanitize_property_schema(&mut first);
                first
            };
            *items = new_items;
        } else {
            sanitize_property_schema(items);
        }
    } else {
        map.insert("items".to_string(), Value::Object(serde_json::Map::new()));
    }
}

fn sanitize_required(map: &mut serde_json::Map<String, Value>) {
    let prop_keys: HashSet<String> = map
        .get("properties")
        .and_then(|p| p.as_object())
        .map(|p| p.keys().cloned().collect())
        .unwrap_or_default();

    match map.get_mut("required") {
        Some(req_val) if req_val.is_object() => {
            map["required"] = Value::Array(Vec::new());
        }
        Some(Value::Array(arr)) => {
            arr.retain(|v| v.as_str().is_some_and(|s| prop_keys.contains(s)));
        }
        Some(_) => {
            map["required"] = Value::Array(Vec::new());
        }
        None => {}
    }
}

#[cfg(test)]
mod tests {
    use super::{ParamKind, coerce_str_to};
    use serde_json::json;

    #[test]
    fn parses_stringified_array() {
        let v = coerce_str_to(r#"[{"tool":"read"}]"#, ParamKind::Array).unwrap();
        assert_eq!(v, json!([{"tool": "read"}]));
    }

    #[test]
    fn parses_fenced_array() {
        let fenced = "```json\n[{\"tool\": \"read\"}]\n```";
        let v = coerce_str_to(fenced, ParamKind::Array).unwrap();
        assert_eq!(v, json!([{"tool": "read"}]));
    }

    #[test]
    fn repairs_malformed_array() {
        let v = coerce_str_to(r#"[{"tool": "read",},]"#, ParamKind::Array).unwrap();
        assert_eq!(v, json!([{"tool": "read"}]));
    }

    #[test]
    fn parses_stringified_object() {
        let v = coerce_str_to(r#"{"a": 1}"#, ParamKind::Object).unwrap();
        assert_eq!(v, json!({"a": 1}));
    }

    #[test]
    fn rejects_non_json_string() {
        assert!(coerce_str_to("just some prose", ParamKind::Array).is_none());
    }

    #[test]
    fn rejects_wrong_type() {
        // A stringified object asked for as an array still errors.
        assert!(coerce_str_to(r#"{"a": 1}"#, ParamKind::Array).is_none());
    }
}
