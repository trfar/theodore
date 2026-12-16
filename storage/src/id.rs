use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use thiserror::Error;
use uuid::Uuid;

const UUID_BYTES: usize = 16;

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ProjectIdParseError {
    #[error("empty id")]
    Empty,
    #[error("invalid base58 character {0:?} at {1}")]
    InvalidBase58(char, usize),
    #[error("base58 string has a length that cannot decode to whole bytes")]
    InvalidBase58Length,
    #[error("id decoded to {0} bytes, expected {UUID_BYTES}")]
    InvalidByteLen(usize),
}

/// The canonical unique id for anything in project (sessions, and message
/// nodes once history is a tree): time-ordered, base58-encoded, backed by a
/// UUIDv7.
///
/// Serializes as base58. Accepts legacy v4-hex-uuid strings on parse
/// (either hyphenated 8-4-4-4-12 or the unhyphenated 32 hex variant)
/// so existing on-disk sessions resume; the canonical form is base58.
///
/// Note: base58 encoding is variable-length (21-22 chars for 16 bytes).
/// New v7 ids encode to a stable 21 chars, so lexical sort orders them
/// chronologically; legacy v4 ids (no embedded timestamp) mix 21-22 chars
/// and don't sort by time regardless. Nothing in project sorts by the string
/// form today; storage uses the embedded timestamp directly. See issue
/// #264 for future tree-ordered history work.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ProjectId([u8; UUID_BYTES]);

impl ProjectId {
    #[allow(clippy::disallowed_methods)]
    pub fn generate() -> Self {
        Self(Uuid::now_v7().into_bytes())
    }

    pub fn as_bytes(&self) -> &[u8; UUID_BYTES] {
        &self.0
    }
}

impl fmt::Display for ProjectId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&bs58::encode(&self.0).into_string())
    }
}

impl FromStr for ProjectId {
    type Err = ProjectIdParseError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        if s.is_empty() {
            return Err(ProjectIdParseError::Empty);
        }
        if let Ok(u) = Uuid::parse_str(s) {
            return Ok(Self(u.into_bytes()));
        }
        decode_base58(s)
    }
}

fn decode_base58(s: &str) -> Result<ProjectId, ProjectIdParseError> {
    let bytes = bs58::decode(s).into_vec().map_err(|e| match e {
        bs58::decode::Error::InvalidCharacter { character, index } => {
            ProjectIdParseError::InvalidBase58(character, index)
        }
        bs58::decode::Error::NonAsciiCharacter { index } => {
            ProjectIdParseError::InvalidBase58('\u{FFFD}', index)
        }
        _ => ProjectIdParseError::InvalidBase58Length,
    })?;
    if bytes.len() != UUID_BYTES {
        return Err(ProjectIdParseError::InvalidByteLen(bytes.len()));
    }
    let mut arr = [0u8; UUID_BYTES];
    arr.copy_from_slice(&bytes);
    Ok(ProjectId(arr))
}

impl Serialize for ProjectId {
    fn serialize<S: Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
        ser.collect_str(self)
    }
}

impl<'de> Deserialize<'de> for ProjectId {
    fn deserialize<D: Deserializer<'de>>(de: D) -> Result<Self, D::Error> {
        let s = String::deserialize(de)?;
        s.parse().map_err(serde::de::Error::custom)
    }
}

/// A reference to a session as provided at an application boundary (ACP,
/// session resume, SDK mode).
///
/// Preserves the caller's exact string verbatim (legacy hex ids resume
/// unchanged) so wire echo and client correlation hold. The parsed [`ProjectId`]
/// is cached so [`id`](Self::id) is infallible. Canonical when self-generated
/// via [`from_id`](Self::from_id) (base58).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SessionRef {
    id: ProjectId,
    raw: String,
}

impl SessionRef {
    pub fn from_id(id: ProjectId) -> Self {
        Self {
            id,
            raw: id.to_string(),
        }
    }

    pub fn generate() -> Self {
        Self::from_id(ProjectId::generate())
    }

    pub fn as_str(&self) -> &str {
        &self.raw
    }

    pub fn id(&self) -> ProjectId {
        self.id
    }
}

impl From<ProjectId> for SessionRef {
    fn from(id: ProjectId) -> Self {
        Self::from_id(id)
    }
}

impl fmt::Display for SessionRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.raw)
    }
}

impl FromStr for SessionRef {
    type Err = ProjectIdParseError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let id = s.parse::<ProjectId>()?;
        Ok(Self {
            id,
            raw: s.to_string(),
        })
    }
}

impl<'de> Deserialize<'de> for SessionRef {
    fn deserialize<D: Deserializer<'de>>(de: D) -> Result<Self, D::Error> {
        let s = String::deserialize(de)?;
        s.parse().map_err(serde::de::Error::custom)
    }
}

impl Serialize for SessionRef {
    fn serialize<S: Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
        ser.serialize_str(&self.raw)
    }
}
