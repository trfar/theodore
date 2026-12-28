#[cfg(unix)]
use std::io::Write;
#[cfg(unix)]
use std::path::Path;
#[cfg(unix)]
use std::path::PathBuf;

#[cfg(unix)]
use storage::paths::canonicalize_clean;
#[cfg(unix)]
use storage::stdin;
use storage::version;
#[cfg(unix)]
use storage::version::VersionError;
#[cfg(unix)]
use storage::StateDir;
#[cfg(unix)]
use storage::StorageError;

#[cfg(unix)]
const INSTALLER: Installer = Installer {
    lang: "bash",
    suffix: ".sh",
    program: "sh",
    args: &[],
};

#[cfg(unix)]
const BACKUP_FILENAME: &str = "theodore_backup";
#[cfg(unix)]
const INSTALL_DIR_ENV: &str = "THEODORE_INSTALL_DIR";

#[cfg(unix)]
struct Installer {
    lang: &'static str,
    suffix: &'static str,
    program: &'static str,
    args: &'static [&'static str],
}

#[derive(Debug, thiserror::Error)]
pub enum UpdateError {
    #[cfg(unix)]
    #[error("failed to fetch {url}: {source}")]
    Fetch {
        url: String,
        #[source]
        source: reqwest::Error,
    },

    #[cfg(unix)]
    #[error("failed to determine current binary path: {0}")]
    CurrentExe(std::io::Error),

    #[cfg(unix)]
    #[error("failed to backup binary to {path}: {source}")]
    Backup {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[cfg(unix)]
    #[error("failed to write install script: {0}")]
    WriteScript(std::io::Error),

    #[cfg(unix)]
    #[error("failed to execute install script: {0}")]
    ExecScript(std::io::Error),

    #[cfg(unix)]
    #[error("install script failed with exit code {0:?}")]
    InstallFailed(Option<i32>),

    #[cfg(unix)]
    #[error("no backup found at {0}")]
    NoBackup(PathBuf),

    #[cfg(unix)]
    #[error("failed to restore backup from {path}: {source}")]
    Restore {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[cfg(unix)]
    #[error("cannot access data directory: {0}")]
    Storage(#[from] StorageError),

    #[cfg(unix)]
    #[error("failed to check latest version: {0}")]
    VersionCheck(#[from] VersionError),

    #[error("theodore was installed through an external package manager and cannot {0} itself")]
    Disabled(&'static str),

    #[cfg(not(unix))]
    #[error("self-update is not supported on this platform; download a new release instead")]
    Unsupported,
}

#[cfg(unix)]
async fn fetch_script(tag: &str) -> Result<String, UpdateError> {
    // Fetch the installer from the release just checked, not `main`: the
    // script on main may target a different set of release assets than the
    // one being installed.
    let url = format!("https://raw.githubusercontent.com/trfar/theodore/v{tag}/install.sh");
    let fetch = |source| UpdateError::Fetch {
        url: url.clone(),
        source,
    };
    let response = version::client()
        .build()
        .map_err(fetch)?
        .get(&url)
        .send()
        .await
        .map_err(fetch)?;
    response.text().await.map_err(fetch)
}

/// Where `td update` keeps the binary it replaced, for `td rollback`.
#[cfg(unix)]
pub fn backup_path() -> Result<PathBuf, StorageError> {
    Ok(StateDir::resolve()?.path().join(BACKUP_FILENAME))
}

#[cfg(unix)]
fn backup_binary(exe_path: &Path, backup_path: &Path) -> Result<(), UpdateError> {
    std::fs::copy(exe_path, backup_path).map_err(|e| UpdateError::Backup {
        path: backup_path.to_path_buf(),
        source: e,
    })?;
    Ok(())
}

#[cfg(unix)]
fn execute_script(script: &str, install_dir: &Path, tag: &str) -> Result<(), UpdateError> {
    let mut tmp = tempfile::Builder::new()
        .suffix(INSTALLER.suffix)
        .tempfile()
        .map_err(UpdateError::WriteScript)?;
    tmp.write_all(script.as_bytes())
        .map_err(UpdateError::WriteScript)?;
    tmp.flush().map_err(UpdateError::WriteScript)?;

    // `sh` takes the script by path; TempPath deletes it when dropped.
    let tmp_path = tmp.into_temp_path();

    let status = std::process::Command::new(INSTALLER.program)
        .args(INSTALLER.args)
        .arg(tmp_path.as_os_str())
        .arg(format!("v{tag}"))
        .env(INSTALL_DIR_ENV, install_dir)
        .status()
        .map_err(UpdateError::ExecScript)?;

    if !status.success() {
        return Err(UpdateError::InstallFailed(status.code()));
    }
    Ok(())
}

#[cfg(unix)]
fn current_exe_resolved() -> Result<PathBuf, UpdateError> {
    // canonicalize_clean keeps the `\\?\` prefix out of THEODORE_INSTALL_DIR.
    std::env::current_exe()
        .map(|p| canonicalize_clean(&p))
        .map_err(UpdateError::CurrentExe)
}

#[cfg(unix)]
fn needs_sudo(path: &Path) -> bool {
    let Some(dir) = path.parent() else {
        return false;
    };
    rustix::fs::access(dir, rustix::fs::Access::WRITE_OK).is_err()
}

#[cfg(unix)]
fn restore_backup(backup_path: &Path, exe_path: &Path) -> Result<(), UpdateError> {
    let err = |e| UpdateError::Restore {
        path: backup_path.to_path_buf(),
        source: e,
    };

    let tmp = exe_path.with_extension("project_tmp");
    if needs_sudo(exe_path) {
        println!("Restoring to {} (requires sudo)...", exe_path.display());
        let status = std::process::Command::new("sudo")
            .args([
                "sh",
                "-c",
                r#"cp -- "$1" "$2" && mv -- "$2" "$3""#,
                "project-restore",
            ])
            .arg(backup_path)
            .arg(&tmp)
            .arg(exe_path)
            .status()
            .map_err(err)?;
        if !status.success() {
            return Err(err(std::io::Error::other("sudo restore failed")));
        }
    } else {
        std::fs::copy(backup_path, &tmp).map_err(err)?;
        if let Err(e) = std::fs::rename(&tmp, exe_path) {
            let _ = std::fs::remove_file(&tmp);
            return Err(err(e));
        }
    }
    Ok(())
}

#[cfg(unix)]
async fn prompt_yes(install_dir: &Path) -> bool {
    eprint!(
        "Install to {} and run this script? [y/N] ",
        install_dir.display()
    );
    let _ = std::io::stderr().flush();
    matches!(stdin::read_line().await, Ok(Some(answer)) if answer.trim().eq_ignore_ascii_case("y"))
}

#[cfg(unix)]
pub async fn update(skip_confirm: bool, no_color: bool) -> Result<(), UpdateError> {
    if version::UPDATE_DISABLED {
        return Err(UpdateError::Disabled("update"));
    }

    let latest = version::fetch_latest().await?;
    if !version::is_newer(&latest, version::CURRENT) {
        println!("Already up to date (v{})", version::CURRENT);
        return Ok(());
    }

    println!("Current version: v{}", version::CURRENT);
    println!("Latest version:  v{latest}");
    println!();

    let exe_path = current_exe_resolved()?;
    let install_dir = match std::env::var_os(INSTALL_DIR_ENV).filter(|d| !d.is_empty()) {
        Some(dir) => PathBuf::from(dir),
        None => exe_path
            .parent()
            .ok_or_else(|| {
                UpdateError::CurrentExe(std::io::Error::other(
                    "binary path has no parent directory",
                ))
            })?
            .to_path_buf(),
    };
    let backup_path = backup_path()?;

    let script = fetch_script(&latest).await?;

    if no_color {
        println!("{script}");
    } else {
        println!("{}", ui::highlight_ansi(INSTALLER.lang, &script));
    }

    if !skip_confirm && !prompt_yes(&install_dir).await {
        println!("Aborted.");
        return Ok(());
    }

    backup_binary(&exe_path, &backup_path)?;

    execute_script(&script, &install_dir, &latest)?;

    println!();
    println!("Updated successfully.");
    println!("Previous version saved to: {}", backup_path.display());
    println!("To restore: td rollback");

    Ok(())
}

#[cfg(not(unix))]
pub async fn update(_skip_confirm: bool, _no_color: bool) -> Result<(), UpdateError> {
    if version::UPDATE_DISABLED {
        return Err(UpdateError::Disabled("update"));
    }
    Err(UpdateError::Unsupported)
}

#[cfg(unix)]
pub fn rollback() -> Result<(), UpdateError> {
    if version::UPDATE_DISABLED {
        return Err(UpdateError::Disabled("roll back"));
    }

    let exe_path = current_exe_resolved()?;
    let backup_path = backup_path()?;

    if !backup_path.exists() {
        return Err(UpdateError::NoBackup(backup_path));
    }

    restore_backup(&backup_path, &exe_path)?;

    println!("Restored previous version.");

    Ok(())
}

#[cfg(not(unix))]
pub fn rollback() -> Result<(), UpdateError> {
    if version::UPDATE_DISABLED {
        return Err(UpdateError::Disabled("roll back"));
    }
    Err(UpdateError::Unsupported)
}