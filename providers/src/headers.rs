//! The one rule for every header project sends: each name goes out once.
//!
//! RFC 9110 (section 5.3) only lets a field repeat when its definition is a
//! list, and leaves two copies of any other field to the receiver's guess:
//! the first, the last, or a 400. So headers are kept in a [`HeaderMap`] and
//! layered by name, never appended. Where project, a declaration, the
//! credentials and the user all name one header, the most specific of them
//! wins: project's own defaults, then a declaration's static `headers`, then the
//! credentials, then `[<slug>.headers]` from `providers.toml`.

use std::str::from_utf8;

use reqwest::header::{HeaderMap, HeaderName, HeaderValue};

#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum HeaderError {
    #[error("'{0}' is not a valid header name")]
    Name(String),
    #[error("header '{0}' has a control character in its value")]
    Value(String),
    #[error("header '{0}' is given twice (header names are case-insensitive)")]
    Duplicate(String),
}

pub fn header_name(name: &str) -> Result<HeaderName, HeaderError> {
    HeaderName::from_bytes(name.as_bytes()).map_err(|_| HeaderError::Name(name.to_owned()))
}

pub fn header_value(name: &str, value: &str) -> Result<HeaderValue, HeaderError> {
    HeaderValue::from_str(value).map_err(|_| HeaderError::Value(name.to_owned()))
}

/// A header table as someone wrote it. `Authorization` and `authorization`
/// in one table are refused rather than letting the table's iteration order
/// pick a winner.
pub fn parse_headers<N: AsRef<str>, V: AsRef<str>>(
    pairs: impl IntoIterator<Item = (N, V)>,
) -> Result<HeaderMap, HeaderError> {
    let mut headers = HeaderMap::new();
    for (name, value) in pairs {
        let (name, value) = (name.as_ref(), value.as_ref());
        if headers
            .insert(header_name(name)?, header_value(name, value)?)
            .is_some()
        {
            return Err(HeaderError::Duplicate(name.to_owned()));
        }
    }
    Ok(headers)
}

/// Lays `layer` over `headers`: every name in `layer` replaces whatever
/// `headers` held under it. Spelled out because `HeaderMap`'s own `extend`
/// appends when handed pairs.
pub fn overlay(headers: &mut HeaderMap, layer: &HeaderMap) {
    for (name, value) in layer {
        headers.insert(name, value.clone());
    }
}

/// The names and values as text. [`header_value`] only admits text, so no
/// entry it parsed is lost.
pub fn header_pairs(headers: &HeaderMap) -> impl Iterator<Item = (&str, &str)> {
    headers
        .iter()
        .filter_map(|(name, value)| Some((name.as_str(), from_utf8(value.as_bytes()).ok()?)))
}
