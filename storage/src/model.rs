use std::collections::BTreeSet;
use std::fs;
use std::iter;

use serde::{Deserialize, Serialize};

use crate::sessions::StoredThinking;
use crate::{StateDir, atomic_write};

const MODEL_FILE: &str = "model";
const RECENT_FILE: &str = "recent-models";
const THINKING_FILE: &str = "thinking";
const EXPANDED_FILE: &str = "expanded-providers";
const MAX_RECENTS: usize = 6;

pub fn persist_model(dir: &StateDir, spec: &str) {
    let _ = atomic_write(&dir.path().join(MODEL_FILE), spec.as_bytes());
}

pub fn read_model(dir: &StateDir) -> Option<String> {
    let raw = fs::read_to_string(dir.path().join(MODEL_FILE)).ok()?;
    let spec = raw.trim();
    (!spec.is_empty()).then(|| spec.to_owned())
}

/// Written in the `/thinking` spelling so the file reads like the command
/// that produced it, and a hand-edited or stale value just fails to parse.
pub fn persist_thinking(dir: &StateDir, thinking: StoredThinking) {
    let _ = atomic_write(
        &dir.path().join(THINKING_FILE),
        thinking.to_string().as_bytes(),
    );
}

pub fn read_thinking(dir: &StateDir) -> Option<StoredThinking> {
    let raw = fs::read_to_string(dir.path().join(THINKING_FILE)).ok()?;
    StoredThinking::parse_setting(&raw).ok()
}

/// Providers the model picker lists unfolded, by slug, since it folds the rest.
/// Kept as a sorted set, so unfolding and folding the same provider leaves the
/// file as it was.
pub fn read_expanded_providers(dir: &StateDir) -> BTreeSet<String> {
    fs::read_to_string(dir.path().join(EXPANDED_FILE))
        .ok()
        .and_then(|raw| serde_json::from_str(&raw).ok())
        .unwrap_or_default()
}

pub fn persist_expanded_providers(dir: &StateDir, slugs: &BTreeSet<String>) {
    if let Ok(json) = serde_json::to_vec_pretty(slugs) {
        let _ = atomic_write(&dir.path().join(EXPANDED_FILE), &json);
    }
}

#[derive(Serialize, Deserialize, Default)]
struct RecentList(Vec<String>);

/// Merges onto the list on disk, so picks made by another project since this one
/// read it survive.
pub fn push_recent(dir: &StateDir, spec: &str) {
    write_recents(dir, &with_recent(&read_recents(dir), spec));
}

pub fn with_recent(recents: &[String], spec: &str) -> Vec<String> {
    iter::once(spec)
        .chain(recents.iter().map(String::as_str).filter(|s| *s != spec))
        .take(MAX_RECENTS)
        .map(str::to_owned)
        .collect()
}

/// Newest first, so a list written by a launch that predates the migration
/// does not bury the history it replaced. Identical to `with_recent` for one
/// spec, applied to a whole list.
pub fn merge_recents(new: &[String], old: &[String]) -> Vec<String> {
    let mut merged = new.to_vec();
    for spec in old {
        if !merged.contains(spec) {
            merged.push(spec.clone());
        }
    }
    merged.truncate(MAX_RECENTS);
    merged
}

pub fn read_recents(dir: &StateDir) -> Vec<String> {
    let Ok(raw) = fs::read_to_string(dir.path().join(RECENT_FILE)) else {
        return Vec::new();
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    match serde_json::from_str::<RecentList>(trimmed) {
        Ok(list) => list.0,
        Err(_) => Vec::new(),
    }
}

fn write_recents(dir: &StateDir, recents: &[String]) {
    let json = match serde_json::to_vec_pretty(&RecentList(recents.to_vec())) {
        Ok(v) => v,
        Err(_) => return,
    };
    let _ = atomic_write(&dir.path().join(RECENT_FILE), &json);
}
