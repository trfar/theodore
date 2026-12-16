//! Which permissions the user approved, for which package, from which source.
//!
//! Approvals live outside every checkout. A downloaded `plugin.toml` states
//! what a package *wants*; this file states what it may have. The manifest is
//! never authority over itself.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// An approval is bound to the source as well as the name.
///
/// Without the source in the key, deleting a package and adding an unrelated
/// repository under the same name would silently inherit the old grants. A
/// changed `src` is a new trust decision, so it must not match.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApprovalKey {
    pub name: String,
    pub src: String,
}

impl ApprovalKey {
    pub fn new(name: impl Into<String>, src: &str) -> Self {
        Self {
            name: name.into(),
            src: normalize_src(src),
        }
    }
}

/// Canonical form of a source, for keying an approval.
///
/// This deliberately does almost nothing. An earlier version folded a `.git`
/// suffix, a trailing slash, and scheme and host case, on the theory that those
/// name the same repository. They do not always: `/x/repo` and `/x/repo.git`
/// can both exist as separate local repositories, and lowercasing an authority
/// also lowercases any user information in an ssh URL. Every one of those
/// collisions hands a different repository someone else's permission grants.
///
/// Being too strict only costs a second prompt when a user writes the same URL
/// two ways. Being too loose grants access that was never approved, so this
/// errs strict and trims whitespace alone.
fn normalize_src(src: &str) -> String {
    src.trim().to_owned()
}

/// The approval store, as written to disk.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Approvals {
    #[serde(default)]
    entries: BTreeMap<String, Entry>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Entry {
    src: String,
    #[serde(default)]
    permissions: Vec<String>,
    /// Hosts the package may reach, as its manifest declared them when the
    /// user approved it, or `None` for every host: a manifest without a list,
    /// which is also what an approved `net` meant before lists existed. So a
    /// package that later drops its list is widening its reach and is asked
    /// again, while one that adds a list to an old approval is narrowing it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    net_hosts: Option<Vec<String>>,
}

impl Entry {
    pub fn permissions(&self) -> &[String] {
        &self.permissions
    }

    pub fn net_hosts(&self) -> Option<&[String]> {
        self.net_hosts.as_deref()
    }

}

impl Approvals {
    /// What was approved for this exact package and source. A package whose
    /// source changed has no approval, which is the point.
    pub fn get(&self, key: &ApprovalKey) -> Option<&Entry> {
        let entry = self.entries.get(&key.name)?;
        (entry.src == key.src).then_some(entry)
    }

    pub fn approve(
        &mut self,
        key: &ApprovalKey,
        permissions: Vec<String>,
        net_hosts: Option<Vec<String>>,
    ) {
        self.entries.insert(
            key.name.clone(),
            Entry {
                src: key.src.clone(),
                permissions,
                net_hosts,
            },
        );
    }

    /// Drops a package's approval, so reinstalling it asks again.
    pub fn revoke(&mut self, name: &str) -> bool {
        self.entries.remove(name).is_some()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}
