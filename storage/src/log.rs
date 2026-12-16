use std::fs::{self, File, Metadata, OpenOptions};
use std::io::{self, Write};
#[cfg(unix)]
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

use crate::paths;

const LOG_FILE_NAME: &str = "project.log";
const LOCK_FILE_NAME: &str = "project.log.lock";
const ROTATED_PREFIX: &str = "project.";
const ROTATED_SUFFIX: &str = ".log";
const MIN_MAX_FILES: u32 = 1;
const STDERR_LOG_FILE_NAME: &str = "stderr.log";

fn file_path(dir: &Path, index: u32) -> PathBuf {
    if index == 0 {
        dir.join(LOG_FILE_NAME)
    } else {
        dir.join(format!("project.{index}.log"))
    }
}

/// The one place that decides whether a file name belongs to us, so migration,
/// pruning and rotation cannot drift apart on what `project.2.log` means.
fn rotated_index(name: &str) -> Option<u32> {
    if name == LOG_FILE_NAME {
        return Some(0);
    }
    name.strip_prefix(ROTATED_PREFIX)?
        .strip_suffix(ROTATED_SUFFIX)?
        .parse()
        .ok()
}

fn open_append(path: &Path) -> io::Result<File> {
    OpenOptions::new().create(true).append(true).open(path)
}

/// Where fd 2 goes while the TUI owns the screen, so a dying project still leaves
/// its last words somewhere. Nothing rotates it, so it starts over once it
/// outgrows `max_bytes`, which only costs messages from sessions long gone.
pub fn open_stderr_log(dir: &Path, max_bytes: u64) -> io::Result<File> {
    let file = open_append(&dir.join(STDERR_LOG_FILE_NAME))?;
    if file.metadata()?.len() > max_bytes {
        file.set_len(0)?;
    }
    Ok(file)
}

fn flock_exclusive(file: &File) -> io::Result<()> {
    file.lock()
}

/// A handle whose last name was removed. Every write it accepts goes to an
/// inode no reader can open, so on unix this is the difference between logging
/// and only appearing to.
#[cfg(unix)]
fn is_unlinked(meta: &Metadata) -> bool {
    meta.nlink() == 0
}

/// Windows refuses to rename or delete a file another process holds open, so a
/// handle here cannot be pulled out from under us.
#[cfg(not(unix))]
fn is_unlinked(_meta: &Metadata) -> bool {
    false
}

/// Logs used to live in the state dir. Move any leftover `project.*.log` files
/// to the logs dir once. Never overwrites: on any conflict or rename failure
/// the source file stays where it is.
fn migrate_stale_logs(old_dir: &Path, new_dir: &Path) {
    if old_dir == new_dir {
        return;
    }
    let Ok(entries) = fs::read_dir(old_dir) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        if name == LOCK_FILE_NAME {
            fs::remove_file(entry.path()).ok();
            continue;
        }
        if rotated_index(name).is_none() {
            continue;
        }
        let dst = new_dir.join(name);
        if !dst.exists() {
            fs::rename(entry.path(), &dst).ok();
        }
    }
}

/// Delete every rotated file from `first` upwards. Rotation used to remove the
/// single index it was about to overwrite, so lowering `max_log_files` stranded
/// everything above the new ceiling on disk forever.
///
/// A file that will not go away is reported and skipped instead of failing the
/// rotation. `shift_up` is what frees `project.log`, so a leftover file costs disk
/// space while a refused rotation costs the log.
fn prune_from(dir: &Path, first: u32) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(index) = name.to_str().and_then(rotated_index) else {
            continue;
        };
        if index >= first
            && let Err(e) = fs::remove_file(entry.path())
            && e.kind() != io::ErrorKind::NotFound
        {
            report(format_args!(
                "cannot remove {}: {e}",
                entry.path().display()
            ));
        }
    }
}

/// Walk the chain downwards, so every file lands in the slot the one above it
/// just left and `project.log` moves last.
///
/// A refused rename comes back as an error, because the caller has to learn
/// that `project.log` is still the full file it was. Reporting it and carrying on
/// is what turned a log dir that will not accept renames into a directory scan
/// and a line of stderr per log event.
fn shift_up(dir: &Path, last: u32) -> io::Result<()> {
    for i in (0..last).rev() {
        let src = file_path(dir, i);
        if src.exists() {
            fs::rename(&src, file_path(dir, i + 1))?;
        }
    }
    Ok(())
}

/// How this file reports trouble, and the reason it is not `tracing::warn`.
/// `RotatingFileWriter` is the subscriber's own writer, so everything here runs
/// with its lock held, and a log line would take that same lock again on the
/// same thread and hang the process.
fn report(args: std::fmt::Arguments<'_>) {
    eprintln!("project: log rotation: {args}");
}

pub struct RotatingFileWriter {
    dir: PathBuf,
    file: File,
    max_bytes: u64,
    max_files: u32,
    /// Length the file has to reach before rotation is tried again.
    retry_above: u64,
}

impl RotatingFileWriter {
    pub fn new(max_bytes: u64, max_files: u32) -> io::Result<Self> {
        let logs = paths::logs_dir()?;
        if let Ok(state) = paths::state_dir() {
            migrate_stale_logs(&state, &logs);
        }
        Self::with_limits(&logs, max_bytes, max_files)
    }

    /// `max_files` is clamped rather than trusted: config validation rejects
    /// zero, but this is a public constructor, and zero used to underflow into
    /// four billion `exists` calls made while holding the rotation lock, which
    /// wedged every other project process on the machine along with this one.
    fn with_limits(dir: &Path, max_bytes: u64, max_files: u32) -> io::Result<Self> {
        let dir = dir.to_path_buf();
        let file = open_append(&file_path(&dir, 0))?;
        Ok(Self {
            dir,
            file,
            max_bytes,
            max_files: max_files.max(MIN_MAX_FILES),
            retry_above: 0,
        })
    }

    /// Asks the open handle, not a counter.
    ///
    /// A per-process byte count was both too small and too large: several project
    /// processes appending to one file each counted only their own bytes, so
    /// the file grew past `max_bytes` once per process, and a quiet process
    /// never reached its own limit at all, so it never looked at its handle
    /// again while peers rotated that handle out and eventually deleted it. One
    /// `fstat` per line costs far less than the write it guards.
    ///
    /// A file that lost its last name is due at any size, since every line it
    /// takes goes to an inode nobody can open. After a failed attempt both
    /// triggers wait for another `max_bytes` of writing, so a log dir that
    /// refuses renames costs one attempt per `max_bytes` instead of one per
    /// line.
    fn rotation_due(&self, meta: &Metadata) -> bool {
        meta.len() >= self.retry_above && (is_unlinked(meta) || meta.len() >= self.max_bytes)
    }

    /// Under the rotation lock, whether `project.log` still names our handle. A
    /// peer that rotated first already did the work and all we owe is a reopen.
    #[cfg(unix)]
    fn holds_primary(&self, primary: &Path) -> io::Result<bool> {
        let ours = self.file.metadata()?;
        if is_unlinked(&ours) {
            return Ok(false);
        }
        Ok(match fs::metadata(primary) {
            Ok(m) => m.ino() == ours.ino(),
            Err(_) => true,
        })
    }

    /// Windows has no stable way to count the names an open handle still has,
    /// so we assume ours and let the rename decide. That rename is refused as
    /// well, because `OpenOptions` never asks for `FILE_SHARE_DELETE`, so
    /// rotation always fails here and the log grows past `max_log_bytes`.
    /// Asking for the share mode is the real fix, and it wants a Windows box to
    /// test on, since it also lets a peer delete the file under us where
    /// `is_unlinked` is blind.
    #[cfg(not(unix))]
    fn holds_primary(&self, _primary: &Path) -> io::Result<bool> {
        Ok(true)
    }

    fn rotate(&mut self) -> io::Result<()> {
        self.file.flush()?;

        // People clearing their logs sometimes take the whole folder, and then
        // our handle has no name left and every attempt below dies on the
        // missing lock file, so the lines pile up in an inode nobody can open.
        fs::create_dir_all(&self.dir)?;

        let lock = OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(self.dir.join(LOCK_FILE_NAME))?;
        flock_exclusive(&lock)?;

        let primary = file_path(&self.dir, 0);
        if self.holds_primary(&primary)? {
            let last = self.max_files - 1;
            prune_from(&self.dir, last);
            shift_up(&self.dir, last)?;
        }

        self.file = open_append(&primary)?;

        Ok(())
    }

    /// The one `fstat` per write, lent to both the decision and the backoff. A
    /// second one would cost every log line for nothing.
    fn rotate_if_due(&mut self) {
        let Ok(meta) = self.file.metadata() else {
            return;
        };
        if !self.rotation_due(&meta) {
            return;
        }
        match self.rotate() {
            Ok(()) => self.retry_above = 0,
            Err(e) => {
                report(format_args!(
                    "{}: {e}, still writing to the open file",
                    self.dir.display()
                ));
                self.retry_above = meta.len().saturating_add(self.max_bytes);
            }
        }
    }
}

impl Write for RotatingFileWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.rotate_if_due();
        self.file.write(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.file.flush()
    }
}
