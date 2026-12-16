use std::fs;

use tracing::warn;

use crate::StateDir;

const THEME_FILE: &str = "theme";

pub fn persist_theme_name(dir: &StateDir, name: &str) {
    if let Err(e) = fs::write(dir.path().join(THEME_FILE), name) {
        warn!(error = %e, "failed to persist theme name");
    }
}

pub fn read_theme_name(dir: &StateDir) -> Option<String> {
    let name = fs::read_to_string(dir.path().join(THEME_FILE)).ok()?;
    let name = name.trim();
    (!name.is_empty()).then(|| name.to_owned())
}
