use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::LazyLock;

use etcetera::base_strategy::BaseStrategy;

use crate::StateDir;
use crate::id::ProjectId;

const FALLBACK_DIR: &str = ".theodore";
const APP_NAME: &str = "theodore";
const PROJECTS_DIR: &str = "projects";
const TASK_LOGS_DIR: &str = "tasks";
pub(crate) const GIT_MARKER: &str = ".git";
const UNNAMED_PROJECT: &str = "root";
const FNV_OFFSET_BASIS: u64 = 0xcbf29ce484222325;
const FNV_PRIME: u64 = 0x100000001b3;

static STRATEGY: LazyLock<Option<Paths>> = LazyLock::new(resolve);

struct Paths {
    config: PathBuf,
    data: PathBuf,
    state: PathBuf,
    logs: PathBuf,
    cache: PathBuf,
}

/// Lexical path normalization that never hits the filesystem.
///
/// Returns an absolute path with `..` and `.` components resolved, but without
/// calling `canonicalize`. This means no `\\?\` prefix on Windows and no symlink
/// resolution. Use this for display, logging, and scope matching.
pub fn normalize_path(path: &Path) -> PathBuf {
    let abs = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    normalize_abs_path(&abs)
}

fn normalize_abs_path(abs: &Path) -> PathBuf {
    let mut result = PathBuf::new();
    for component in abs.components() {
        match component {
            Component::ParentDir => {
                // Only pop if the trailing component is a normal directory,
                // never a root or prefix.
                if let Some(Component::Normal(_)) = result.components().next_back() {
                    result.pop();
                }
            }
            Component::CurDir => {}
            other => result.push(other.as_os_str()),
        }
    }
    result
}

/// Canonicalize a path (resolving symlinks) but strip the `\\?\` prefix
/// that Windows adds. Falls back to `normalize_path` if the path does not
/// exist yet.
///
/// Contract: the input is a "normal" path (no `\\?\` prefix). The output is
/// always display-friendly: no `\\?\`, no `..` components. On Windows UNC
/// paths (`\\?\UNC\server\share`), the result is `\\server\share`.
///
/// The result is for display, logging, and scope matching only. Do not pass
/// it to Win32 filesystem APIs if the path exceeds 260 characters (the
/// `\\?\` prefix is what bypasses that limit).
pub fn canonicalize_clean(path: &Path) -> PathBuf {
    match fs::canonicalize(path) {
        Ok(canon) => strip_windows_extended_prefix(&canon),
        Err(_) => normalize_path(path),
    }
}

/// Canonicalize a path by resolving each component left-to-right through
/// the filesystem.
///
/// At each step, the accumulated path is canonicalized so that symlinks
/// are resolved *before* a subsequent `..` component can traverse through
/// them. For non-existent tail components, falls back to lexical append.
///
/// This is the correct canonicalization for security-sensitive path checks
/// (boundary verification, scope matching) where symlink escapes matter.
/// Unlike `canonicalize_clean`, this never resolves `..` lexically when
/// a symlink is in play.
///
/// Returns `None` if the root/prefix portion of the path cannot be resolved.
pub fn incremental_canonicalize(path: &Path) -> Option<PathBuf> {
    let mut current = PathBuf::new();

    for component in path.components() {
        match component {
            Component::Prefix(_) | Component::RootDir => {
                current.push(component);
            }
            Component::CurDir => {}
            Component::ParentDir => {
                let next = current.join("..");
                if let Ok(canon) = next.canonicalize() {
                    current = strip_windows_extended_prefix(&canon);
                } else if let Some(Component::Normal(_)) = current.components().next_back() {
                    current.pop();
                }
            }
            Component::Normal(name) => {
                let next = current.join(name);
                match next.canonicalize() {
                    Ok(canon) => current = strip_windows_extended_prefix(&canon),
                    Err(_) => {
                        // `current` is already canonical from a prior iteration,
                        // so we can append the non-existent tail directly without
                        // re-resolving the parent.
                        current = next;
                    }
                }
            }
        }
    }

    if current.as_os_str().is_empty() {
        None
    } else {
        Some(current)
    }
}

/// Resolve a leading `~`. The one answer to what a tilde means, because a
/// spelling one layer expands and another does not is two names for one file.
pub fn expand_tilde(path: &Path) -> PathBuf {
    match (path.strip_prefix("~"), home()) {
        (Ok(rest), Some(home)) => home.join(rest),
        _ => path.to_path_buf(),
    }
}

/// The identity of a file, independent of how a path was spelled: relative or
/// absolute, with `..` or not, through a symlink or not, under `~` or spelled
/// out, existing or not yet.
///
/// Over-resolving is safe here; under-resolving is the bug, because two keys
/// for one file mean two locks for one file, or a staleness check that looks
/// up an entry nobody wrote.
pub fn canonical_key(path: &Path) -> PathBuf {
    let expanded = expand_tilde(path);
    let abs = std::path::absolute(&expanded).unwrap_or(expanded);
    incremental_canonicalize(&abs).unwrap_or_else(|| normalize_path(&abs))
}

/// Per-project state, laid out exactly like the memory plugin's
/// `projects/<id>/` so both land in one folder: the project is the nearest
/// ancestor of `cwd` holding a `.git`, else `cwd` itself, taken as spelled.
pub fn project_dir(state: &StateDir, cwd: &Path) -> PathBuf {
    let root = cwd
        .ancestors()
        .find(|dir| dir.join(GIT_MARKER).exists())
        .unwrap_or(cwd);
    state.path().join(PROJECTS_DIR).join(project_id(root))
}

fn project_id(root: &Path) -> String {
    let name = root
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or(UNNAMED_PROJECT);
    let hash = fnv1a_64(root.as_os_str().as_encoded_bytes());
    format!("{name}-{hash:016x}")
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    bytes.iter().fold(FNV_OFFSET_BASIS, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(FNV_PRIME)
    })
}

/// Strip the `\\?\` prefix that Windows `canonicalize` adds, using the
/// Rust `Prefix` enum for correct WTF-8 handling (no `.to_str()` lossy
/// conversion).
///
/// `\\?\C:\foo` becomes `C:\foo`.
/// `\\?\UNC\server\share\dir` becomes `\\server\share\dir`.
///
/// **Contract**: the result is for display, logging, and scope matching only.
/// Do not pass it to Win32 filesystem APIs if the path exceeds 260 characters
/// (the `\\?\` prefix is what bypasses that limit).
#[cfg(windows)]
fn strip_windows_extended_prefix(canon: &Path) -> PathBuf {
    use std::path::Prefix;

    let mut components = canon.components();
    let Some(Component::Prefix(pfx)) = components.next() else {
        return canon.to_path_buf();
    };
    let rest = components.as_path();
    match pfx.kind() {
        Prefix::VerbatimDisk(drive) => PathBuf::from(format!("{}:", drive as char)).join(rest),
        Prefix::VerbatimUNC(server, share) => {
            let mut base = PathBuf::from(r"\\");
            base.push(server);
            base.push(share);
            base.join(rest)
        }
        _ => canon.to_path_buf(),
    }
}

#[cfg(not(windows))]
fn strip_windows_extended_prefix(canon: &Path) -> PathBuf {
    canon.to_path_buf()
}

fn state_logs(s: &impl BaseStrategy, fallback: &Path) -> (PathBuf, PathBuf) {
    let state_base = s.state_dir();
    let state = state_base
        .as_ref()
        .map(|d| d.join(APP_NAME))
        .unwrap_or_else(|| fallback.to_path_buf());
    let logs = state_base
        .as_ref()
        .and_then(|d| d.parent().map(|p| p.join("logs").join(APP_NAME)))
        .unwrap_or_else(|| fallback.to_path_buf());
    (state, logs)
}

/// Environment overrides for the four directory roots. An explicit override
/// wins over the XDG/HOME-derived layout, so a scrubbed spoke (or a test)
/// can redirect Theodore's state without faking a whole home directory.
/// Empty values count as unset.
pub const ENV_CONFIG_DIR: &str = "THEODORE_CONFIG_DIR";
pub const ENV_DATA_DIR: &str = "THEODORE_DATA_DIR";
pub const ENV_STATE_DIR: &str = "THEODORE_STATE_DIR";
pub const ENV_CACHE_DIR: &str = "THEODORE_CACHE_DIR";

fn env_dir(get: impl Fn(&str) -> Option<String>, name: &str) -> Option<PathBuf> {
    get(name)
        .map(|v| v.trim().to_owned())
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

fn env_dir_from_process(name: &str) -> Option<PathBuf> {
    env_dir(|k| std::env::var(k).ok(), name)
}

/// Logs live beside the state root, the same derivation `state_logs` uses
/// for the XDG layout. An explicit state override keeps that relationship.
fn logs_for_state(state: &Path) -> PathBuf {
    state
        .parent()
        .map(|p| p.join("logs").join(APP_NAME))
        .unwrap_or_else(|| state.join("logs"))
}

fn resolve() -> Option<Paths> {
    let s = etcetera::choose_base_strategy().ok()?;
    let data = env_dir_from_process(ENV_DATA_DIR).unwrap_or_else(|| s.data_dir().join(APP_NAME));
    let (state, logs) = match env_dir_from_process(ENV_STATE_DIR) {
        Some(state) => {
            let logs = logs_for_state(&state);
            (state, logs)
        }
        None => state_logs(&s, &data),
    };
    Some(Paths {
        config: env_dir_from_process(ENV_CONFIG_DIR).unwrap_or_else(|| {
            // The installer seeds ~/.config/theodore and the docs point there, so
            // macOS uses it too instead of etcetera's ~/Library/Preferences.
            if cfg!(target_os = "macos") {
                s.home_dir().join(".config").join(APP_NAME)
            } else {
                s.config_dir().join(APP_NAME)
            }
        }),
        data,
        state,
        logs,
        cache: env_dir_from_process(ENV_CACHE_DIR).unwrap_or_else(|| s.cache_dir().join(APP_NAME)),
    })
}

fn err() -> std::io::Error {
    std::io::Error::new(
        std::io::ErrorKind::NotFound,
        "cannot determine base directories",
    )
}

fn ensure(path: &Path) -> Result<PathBuf, std::io::Error> {
    fs::create_dir_all(path)?;
    Ok(path.to_path_buf())
}

pub fn config_dir() -> Result<PathBuf, std::io::Error> {
    let p = STRATEGY.as_ref().ok_or_else(err)?;
    ensure(&p.config)
}

pub fn data_dir() -> Result<PathBuf, std::io::Error> {
    let p = STRATEGY.as_ref().ok_or_else(err)?;
    ensure(&p.data)
}

pub fn state_dir() -> Result<PathBuf, std::io::Error> {
    let p = STRATEGY.as_ref().ok_or_else(err)?;
    ensure(&p.state)
}

/// The root of the per-session plugin data dirs. Not created: callers only
/// compare paths against it.
pub fn sessions_data_dir() -> Result<PathBuf, std::io::Error> {
    let p = STRATEGY.as_ref().ok_or_else(err)?;
    Ok(p.state
        .join(crate::sessions::SESSIONS_DIR)
        .join(crate::sessions::DATA_DIR))
}

/// The pre-move location of the bash logs, swept on session delete.
pub fn session_task_logs_dir(state: &Path, session: ProjectId) -> PathBuf {
    state.join(TASK_LOGS_DIR).join(session.to_string())
}

/// The directory under `state` holding one session's plugin data.
/// Not created: plugins make their own `<plugin>/` in it.
pub fn session_data_dir(state: &Path, session: ProjectId) -> PathBuf {
    state
        .join(crate::sessions::SESSIONS_DIR)
        .join(crate::sessions::DATA_DIR)
        .join(session.to_string())
}

pub fn logs_dir() -> Result<PathBuf, std::io::Error> {
    let p = STRATEGY.as_ref().ok_or_else(err)?;
    ensure(&p.logs)
}

pub fn cache_dir() -> Result<PathBuf, std::io::Error> {
    let p = STRATEGY.as_ref().ok_or_else(err)?;
    ensure(&p.cache)
}

pub fn home() -> Option<PathBuf> {
    etcetera::home_dir().ok()
}

/// `path` as a user would type it, with the home directory as `~`.
pub fn tilde(path: &Path) -> String {
    match home().and_then(|home| path.strip_prefix(home).ok().map(Path::to_path_buf)) {
        Some(rest) => format!("~/{}", rest.display()),
        None => path.display().to_string(),
    }
}

/// The `~/.project` directory of the pre-XDG layout, if it exists. Every start
/// moves it to the XDG dirs; nothing else resolves paths under it.
pub fn legacy_home_dir() -> Option<PathBuf> {
    etcetera::home_dir()
        .ok()
        .map(|h| h.join(FALLBACK_DIR))
        .filter(|d| d.is_dir())
}

/// The global config file `name`, if it exists. Writes still go through
/// `config_dir()`, so a miss here means the file was never created.
pub fn find_config_path(name: &str) -> Option<PathBuf> {
    let path = config_dir().ok()?.join(name);
    path.exists().then_some(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_dir_ignores_empty_and_whitespace() {
        let get = |k: &str| match k {
            ENV_STATE_DIR => Some("  ".to_owned()),
            ENV_CONFIG_DIR => Some("/srv/td/config".to_owned()),
            _ => None,
        };
        assert_eq!(env_dir(get, ENV_STATE_DIR), None);
        assert_eq!(
            env_dir(get, ENV_CONFIG_DIR),
            Some(PathBuf::from("/srv/td/config"))
        );
        assert_eq!(env_dir(get, ENV_CACHE_DIR), None);
    }

    #[test]
    fn logs_for_state_sits_beside_state_root() {
        assert_eq!(
            logs_for_state(Path::new("/var/lib/td/state")),
            PathBuf::from("/var/lib/td/logs/theodore")
        );
    }
}
