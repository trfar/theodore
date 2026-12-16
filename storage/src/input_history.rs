use std::collections::VecDeque;
use std::fs;
use std::path::{Path, PathBuf};

use crate::paths::project_dir;
use crate::{StateDir, StorageError, atomic_write};

const HISTORY_FILE: &str = "input_history.json";
pub const MAX_ENTRIES: usize = 100;

fn history_path(dir: &StateDir, cwd: &Path) -> PathBuf {
    project_dir(dir, cwd).join(HISTORY_FILE)
}

#[derive(Debug)]
pub struct InputHistory {
    entries: VecDeque<String>,
    max_entries: usize,
    /// Where [`Self::save`] writes, fixed at load time. `/cd` loads a new
    /// history rather than re-deriving this, so the prompts typed here can
    /// never overwrite another project's file.
    file: Option<PathBuf>,
}

impl Default for InputHistory {
    fn default() -> Self {
        Self {
            entries: VecDeque::new(),
            max_entries: MAX_ENTRIES,
            file: None,
        }
    }
}

impl InputHistory {
    pub fn load(dir: &StateDir, cwd: &Path, max_entries: usize) -> Self {
        let file = history_path(dir, cwd);
        let mut history = Self {
            entries: VecDeque::with_capacity(max_entries),
            max_entries,
            file: Some(file),
        };
        let Some(data) = history.file.as_ref().and_then(|p| fs::read(p).ok()) else {
            return history;
        };
        let items: Vec<String> = serde_json::from_slice(&data).unwrap_or_default();
        for entry in items {
            history.push_inner(entry);
        }
        history
    }

    /// A history with no file behind it (the [`Default`] one tests build) has
    /// nowhere to go, so saving it is a no-op rather than an error.
    pub fn save(&self) -> Result<(), StorageError> {
        let Some(file) = &self.file else {
            return Ok(());
        };
        if let Some(parent) = file.parent() {
            fs::create_dir_all(parent)?;
        }
        atomic_write(file, &serde_json::to_vec(&self.entries)?)
    }

    pub fn push(&mut self, entry: String) {
        let trimmed = entry.trim().to_string();
        if trimmed.is_empty() {
            return;
        }
        self.push_inner(trimmed);
    }

    fn push_inner(&mut self, entry: String) {
        if self.entries.back().is_some_and(|last| *last == entry) {
            return;
        }
        if self.entries.len() == self.max_entries {
            self.entries.pop_front();
        }
        self.entries.push_back(entry);
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn get(&self, index: usize) -> Option<&str> {
        self.entries.get(index).map(String::as_str)
    }

    pub fn max_entries(&self) -> usize {
        self.max_entries
    }
}
