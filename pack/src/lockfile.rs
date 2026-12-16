//! The exact commit of every managed package.
//!
//! Committing this file and running an install reproduces a package set on
//! another machine, which is the whole reason it records commits rather than
//! the `version` that produced them.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// One recorded package. The source is stored alongside the revision so a
/// lockfile entry describes where its commit came from, not just what it was.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LockEntry {
    pub src: String,
    pub rev: String,
}

/// A `BTreeMap` rather than a hash map, so the file serializes in a stable
/// order and committing it does not produce noisy diffs.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Lockfile {
    #[serde(default)]
    packages: BTreeMap<String, LockEntry>,
}

impl Lockfile {
    pub fn get(&self, name: &str) -> Option<&LockEntry> {
        self.packages.get(name)
    }

    /// Records a package at a revision. Called only after the change on disk
    /// succeeded, so a failed fetch never moves a recorded revision.
    pub fn record(
        &mut self,
        name: impl Into<String>,
        src: impl Into<String>,
        rev: impl Into<String>,
    ) {
        self.packages.insert(
            name.into(),
            LockEntry {
                src: src.into(),
                rev: rev.into(),
            },
        );
    }

    pub fn remove(&mut self, name: &str) {
        self.packages.remove(name);
    }

    /// Every recorded name, alphabetically. Pruning and `pack.get` walk the
    /// lockfile this way, so neither depends on insertion order.
    pub fn install_order(&self) -> impl Iterator<Item = &str> {
        self.packages.keys().map(String::as_str)
    }

    pub fn is_empty(&self) -> bool {
        self.packages.is_empty()
    }
}
