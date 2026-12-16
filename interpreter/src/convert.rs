//! Bidirectional JSON <-> `MontyObject` conversion.
//! Lossy corners: NaN floats become `null` (JSON can't represent NaN),
//! BigInts that overflow `i64` become strings, tuples and bytes become arrays,
//! and everything else without a JSON shape (sets, class instances, ...) becomes
//! its Python `repr()`.

use monty_types::unstable::{self, MontyNode};
use monty_types::{MontyObject, ObjectRef};
use serde_json::{Map, Number, Value};

const NONE_TYPE: &str = "NoneType";
const BOOL_TYPE: &str = "bool";
const INT_TYPE: &str = "int";
const FLOAT_TYPE: &str = "float";
const STR_TYPE: &str = "str";
const LIST_TYPE: &str = "list";
const TUPLE_TYPE: &str = "tuple";
const DICT_TYPE: &str = "dict";
const BYTES_TYPE: &str = "bytes";
const REPR_TYPE: &str = "repr";

pub fn json_to_monty(value: Value) -> MontyObject {
    match value {
        Value::Null => MontyObject::none(),
        Value::Bool(b) => MontyObject::bool(b),
        Value::Number(n) => n.as_i64().map_or_else(
            || MontyObject::float(n.as_f64().unwrap_or(0.0)),
            MontyObject::int,
        ),
        Value::String(s) => MontyObject::string(s),
        Value::Array(arr) => MontyObject::list(arr.into_iter().map(json_to_monty)),
        Value::Object(map) => MontyObject::dict(
            map.into_iter()
                .map(|(k, v)| (MontyObject::string(k), json_to_monty(v))),
        ),
    }
}

pub fn monty_to_json(obj: ObjectRef<'_>) -> Value {
    match obj.type_name() {
        NONE_TYPE => Some(Value::Null),
        BOOL_TYPE => obj.as_bool().map(Value::Bool),
        INT_TYPE => Some(obj.as_int().map_or_else(
            || Value::String(obj.to_string()),
            |i| Value::Number(i.into()),
        )),
        FLOAT_TYPE => obj
            .as_float()
            .map(|f| Number::from_f64(f).map_or(Value::Null, Value::Number)),
        STR_TYPE => obj.as_str().map(|s| Value::String(s.to_owned())),
        LIST_TYPE | TUPLE_TYPE => obj
            .items()
            .map(|items| Value::Array(items.into_iter().map(monty_to_json).collect())),
        DICT_TYPE => obj.pairs().map(|pairs| {
            Value::Object(
                pairs
                    .into_iter()
                    .map(|(k, v)| (k.to_string(), monty_to_json(v)))
                    .collect::<Map<_, _>>(),
            )
        }),
        // No stable accessor reads these, and `py_repr` would wrap a `Repr` (the text
        // of a range, an iterator or an unawaited call) in a literal `Repr('...')`.
        BYTES_TYPE | REPR_TYPE => match unstable::node(obj) {
            MontyNode::Bytes(bytes) => Some(Value::Array(
                bytes
                    .iter()
                    .map(|&byte| Value::Number(byte.into()))
                    .collect(),
            )),
            MontyNode::Repr(text) => Some(Value::String(text.clone())),
            _ => None,
        },
        _ => None,
    }
    .unwrap_or_else(|| Value::String(obj.py_repr()))
}
