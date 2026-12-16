//! Installing, updating, pruning, and removing managed packages.
//!
//! The lockfile is the single source of truth for which revision of a package
//! is active. Nothing else records it, so nothing else can disagree with it,
//! and a package resolves straight to `core/<name>/<sha>` without the tree
//! having to be searched.

use std::fs;
use std::path::{Path, PathBuf};

use tokio::task::spawn_blocking;

use crate::git::{self, GitError};
use crate::lock::{Lock, LockError};
use crate::lockfile::Lockfile;
use crate::paths;
use crate::spec::Spec;

#[derive(Debug, thiserror::Error)]
pub enum ManagerError {
    #[error(transparent)]
    Git(#[from] GitError),
    #[error(transparent)]
    Lock(#[from] LockError),
    #[error("package name {name:?} (from {src:?}) is not a usable directory name")]
    UnsafeName { name: String, src: String },
    #[error("revision {rev:?} would be read by git as an option")]
    UnsafeRevision { rev: String },
    #[error(
        "package source {src:?} contains HTTP credentials; use a Git credential helper instead"
    )]
    UnsafeSource { src: String },
    #[error("package {name:?} is not installed")]
    NotInstalled { name: String },
    #[error("package {name:?} now declares a different source")]
    SourceChanged { name: String },
    #[error("package {name:?} changed while its update was being applied")]
    ConcurrentChange { name: String },
    #[error("io error on {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
}

/// A package that is on disk and ready to load.
#[derive(Debug, Clone)]
pub struct Installed {
    pub rev: String,
    /// Absolute path of the revision directory this session should load.
    pub dir: PathBuf,
    /// True when this call installed or moved the package.
    pub changed: bool,
}

enum Want<'a> {
    Commit(&'a str),
    Ref,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreparedUpdate {
    spec: Spec,
    pub old_rev: String,
    pub new_rev: String,
    /// False when the work clone no longer has the recorded revision, so a
    /// review cannot show what the package is moving away from.
    pub old_rev_available: bool,
    pub new_manifest: Option<String>,
    pub changed: bool,
}

#[derive(Debug, Default)]
struct PackageDirs {
    revisions: Vec<String>,
    staging: Vec<PathBuf>,
}

/// Where a clone keeps the refs that `git fetch` actually moves.
const REMOTE_PREFIX: &str = "refs/remotes/origin/";
/// What the default branch resolves against. See `resolve_revision`.
const REMOTE_HEAD: &str = "refs/remotes/origin/HEAD";

#[derive(Clone)]
pub struct Manager {
    site: PathBuf,
}

impl Manager {
    pub fn new(site: impl Into<PathBuf>) -> Self {
        Self { site: site.into() }
    }

    /// Where a package's revision lives, without touching the network.
    ///
    /// Startup uses this: a package already recorded in the lockfile resolves
    /// to a directory with no git call at all, which is what keeps a steady
    /// state start offline.
    pub fn resolve(&self, lock: &Lockfile, name: &str) -> Option<PathBuf> {
        self.recorded_dir(lock, name).filter(|dir| dir.is_dir())
    }

    /// [`Self::resolve`] for async callers.
    pub async fn resolve_async(&self, lock: &Lockfile, name: &str) -> Option<PathBuf> {
        let dir = self.recorded_dir(lock, name)?;
        is_dir(&dir).await.then_some(dir)
    }

    /// The revision directory the lockfile records, whether or not it exists.
    fn recorded_dir(&self, lock: &Lockfile, name: &str) -> Option<PathBuf> {
        // The lockfile is a file on disk that a user edits and commits, so its
        // contents are input, not fact. Both halves become path components, and
        // an absolute or traversing value would point this outside the site
        // directory entirely.
        if !crate::spec::name_is_safe(name) {
            return None;
        }
        let entry = lock.get(name)?;
        if !revision_is_safe_component(&entry.rev) {
            return None;
        }
        Some(paths::revision_dir(&self.site, name, &entry.rev))
    }

    /// Deletes stale immutable revisions that no running process is reading.
    pub fn prune(&self, lock: &Lockfile) -> Vec<ManagerError> {
        let mut failures = Vec::new();
        for name in lock.install_order() {
            let Some(entry) = lock.get(name) else {
                continue;
            };
            // Both halves become path components. A hand-edited lockfile is
            // input, and an unusable value here would point a recursive delete
            // outside the site directory.
            if crate::spec::name_is_safe(name) && revision_is_safe_component(&entry.rev) {
                self.prune_package(name, &entry.rev, &mut failures);
            }
        }
        failures
    }

    /// Every revision directory of a package, and whatever could not be read.
    ///
    /// A missing root yields nothing rather than an error: a package that is
    /// not installed simply has no revisions to act on.
    fn package_dirs(&self, name: &str) -> (PackageDirs, Vec<ManagerError>) {
        let root = paths::package_root(&self.site, name);
        let entries = match fs::read_dir(&root) {
            Ok(entries) => entries,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                return (PackageDirs::default(), Vec::new());
            }
            Err(source) => {
                return (
                    PackageDirs::default(),
                    vec![ManagerError::Io { path: root, source }],
                );
            }
        };
        let mut dirs = PackageDirs::default();
        let mut failures = Vec::new();
        for entry in entries {
            let entry = match entry {
                Ok(entry) => entry,
                Err(source) => {
                    failures.push(ManagerError::Io {
                        path: root.clone(),
                        source,
                    });
                    continue;
                }
            };
            match entry.file_type() {
                Ok(file_type) if file_type.is_dir() => {
                    let name = entry.file_name().to_string_lossy().into_owned();
                    if revision_is_safe_component(&name) {
                        dirs.revisions.push(name);
                    } else if name
                        .strip_suffix(".incoming")
                        .is_some_and(revision_is_safe_component)
                    {
                        dirs.staging.push(entry.path());
                    }
                }
                Ok(_) => {}
                Err(source) => failures.push(ManagerError::Io {
                    path: entry.path(),
                    source,
                }),
            }
        }
        dirs.revisions.sort();
        dirs.staging.sort();
        (dirs, failures)
    }

    /// Removes every revision directory of one package except the recorded one.
    ///
    /// A revision another process is reading keeps its shared lock, and the
    /// exclusive lock here fails rather than waits, so a live session's
    /// directory is skipped instead of deleted out from under it.
    fn prune_package(&self, name: &str, current: &str, failures: &mut Vec<ManagerError>) {
        let _package_guard = match Lock::acquire(&paths::package_lock(&self.site, name)) {
            Ok(guard) => guard,
            Err(LockError::Held { .. }) => {
                tracing::debug!(package = name, "package is being changed, skipping prune");
                return;
            }
            Err(error) => {
                failures.push(error.into());
                return;
            }
        };
        let (dirs, errors) = self.package_dirs(name);
        failures.extend(errors);
        for staging in dirs.staging {
            if let Err(source) = fs::remove_dir_all(&staging) {
                failures.push(ManagerError::Io {
                    path: staging,
                    source,
                });
            }
        }
        for revision in dirs
            .revisions
            .iter()
            .filter(|revision| *revision != current)
        {
            // The lock file outlives the directory it guards. Unlinking it while
            // holding it would let a reader caught between `open` and `flock`
            // keep the orphaned inode while the next process locks a fresh file
            // at the same path, and both would think they are alone. An empty
            // file per dead revision is the cheaper problem.
            match Lock::acquire(&paths::revision_lock(&self.site, name, revision)) {
                Ok(_guard) => {
                    let dir = paths::revision_dir(&self.site, name, revision);
                    if let Err(source) = fs::remove_dir_all(&dir) {
                        failures.push(ManagerError::Io { path: dir, source });
                    }
                }
                Err(LockError::Held { .. }) => {
                    tracing::debug!(package = name, %revision, "stale package revision is in use");
                }
                Err(error) => failures.push(error.into()),
            }
        }
    }

    /// Makes sure a package is on disk, cloning and checking out if needed.
    ///
    /// When the lockfile already records a revision, that revision is used and
    /// `version` is not consulted. That is what makes a committed lockfile
    /// reproduce a package set rather than re-resolving to something newer.
    pub async fn ensure_installed(
        &self,
        spec: &Spec,
        lock: &mut Lockfile,
    ) -> Result<Installed, ManagerError> {
        self.check_spec(spec)?;

        // The recorded source must match before an installed directory counts.
        // Pointing a name at a different repository has to fetch that
        // repository, not keep serving whatever was installed under the name.
        let source_matches = lock
            .get(&spec.name)
            .is_some_and(|entry| entry.src == spec.src);

        if source_matches && let Some(dir) = self.resolve_async(lock, &spec.name).await {
            let rev = lock
                .get(&spec.name)
                .expect("resolved from this entry")
                .rev
                .clone();
            return Ok(Installed {
                rev,
                dir,
                changed: false,
            });
        }

        let _guard =
            Lock::acquire_retrying_async(paths::package_lock(&self.site, &spec.name)).await?;
        let hooks = self.hooks_dir().await?;

        // A recorded revision wins over `version`, even when nothing is on disk
        // yet. That is the case a lockfile exists for: a fresh machine must get
        // the commit that was committed, not whatever `version` resolves to
        // today. Only a matching source counts, since a changed source makes
        // the old revision meaningless.
        let recorded = lock
            .get(&spec.name)
            .filter(|entry| entry.src == spec.src)
            .map(|entry| {
                if revision_is_safe_component(&entry.rev) {
                    Ok(entry.rev.clone())
                } else {
                    Err(ManagerError::UnsafeRevision {
                        rev: entry.rev.clone(),
                    })
                }
            })
            .transpose()?;

        let want = recorded.as_deref().map_or(Want::Ref, Want::Commit);
        let work = self.ensure_work(&hooks, spec, want).await?;
        let rev = match recorded {
            Some(rev) => rev,
            None => self.resolve_revision(&hooks, &work, spec).await?,
        };
        let dest = paths::revision_dir(&self.site, &spec.name, &rev);
        if !is_dir(&dest).await {
            self.materialize(&hooks, &work, &rev, &dest).await?;
        }

        lock.record(&spec.name, &spec.src, &rev);
        Ok(Installed {
            rev,
            dir: dest,
            changed: true,
        })
    }

    /// Resolve an update without changing the lockfile or materializing it.
    pub async fn prepare_update(
        &self,
        spec: &Spec,
        lock: &Lockfile,
        restore_lockfile: bool,
    ) -> Result<PreparedUpdate, ManagerError> {
        self.check_spec(spec)?;
        let current = lock
            .get(&spec.name)
            .ok_or_else(|| ManagerError::NotInstalled {
                name: spec.name.clone(),
            })?;
        if current.src != spec.src {
            return Err(ManagerError::SourceChanged {
                name: spec.name.clone(),
            });
        }
        if !revision_is_safe_component(&current.rev) {
            return Err(ManagerError::UnsafeRevision {
                rev: current.rev.clone(),
            });
        }

        let _guard =
            Lock::acquire_retrying_async(paths::package_lock(&self.site, &spec.name)).await?;
        let hooks = self.hooks_dir().await?;
        // Restoring already knows the commit it wants, so a clone that still has
        // it can skip the fetch. Resolving `version` always needs fresh refs.
        let want = if restore_lockfile {
            Want::Commit(&current.rev)
        } else {
            Want::Ref
        };
        let work = self.ensure_work(&hooks, spec, want).await?;
        let new_rev = if restore_lockfile {
            current.rev.clone()
        } else {
            self.resolve_revision(&hooks, &work, spec).await?
        };
        if !revision_is_safe_component(&new_rev) {
            return Err(ManagerError::UnsafeRevision { rev: new_rev });
        }
        let new_manifest = Self::read_manifest(&hooks, &work, &new_rev).await?;
        let old_rev_available = current.rev == new_rev
            || Self::revision_exists(&hooks, &work, &current.rev)
                .await
                .unwrap_or(false);
        Ok(PreparedUpdate {
            spec: spec.clone(),
            old_rev: current.rev.clone(),
            old_rev_available,
            new_manifest,
            changed: current.rev != new_rev
                || !is_dir(&paths::revision_dir(&self.site, &spec.name, &new_rev)).await,
            new_rev,
        })
    }

    /// Materialize and record a prepared update.
    pub async fn apply_update(
        &self,
        prepared: &PreparedUpdate,
        lock: &mut Lockfile,
    ) -> Result<Installed, ManagerError> {
        let current =
            lock.get(&prepared.spec.name)
                .ok_or_else(|| ManagerError::ConcurrentChange {
                    name: prepared.spec.name.clone(),
                })?;
        if current.src != prepared.spec.src || current.rev != prepared.old_rev {
            return Err(ManagerError::ConcurrentChange {
                name: prepared.spec.name.clone(),
            });
        }

        let _guard =
            Lock::acquire_retrying_async(paths::package_lock(&self.site, &prepared.spec.name))
                .await?;
        let hooks = self.hooks_dir().await?;
        let work = self
            .ensure_work(&hooks, &prepared.spec, Want::Commit(&prepared.new_rev))
            .await?;
        let dest = paths::revision_dir(&self.site, &prepared.spec.name, &prepared.new_rev);
        let existed = is_dir(&dest).await;
        if !existed {
            self.materialize(&hooks, &work, &prepared.new_rev, &dest)
                .await?;
        }
        lock.record(&prepared.spec.name, &prepared.spec.src, &prepared.new_rev);
        Ok(Installed {
            rev: prepared.new_rev.clone(),
            dir: dest,
            changed: !existed || prepared.old_rev != prepared.new_rev,
        })
    }

    /// Removes a package outright, once no process is reading any revision.
    ///
    /// Every revision lock is taken before anything is deleted, so a live
    /// session holding one leaves the package whole rather than half removed.
    ///
    /// The root is parked aside before it is emptied. A recursive delete can
    /// die half way through, and the rename is the only step that is all or
    /// nothing, so it is what keeps the lockfile from ever pointing at a gutted
    /// directory.
    pub async fn remove(&self, name: &str, lock: &mut Lockfile) -> Result<(), ManagerError> {
        self.check_name(name, "")?;
        let manager = self.clone();
        let package = name.to_owned();
        spawn_blocking(move || manager.remove_files(&package))
            .await
            .expect("package removal panicked")?;
        lock.remove(name);
        Ok(())
    }

    fn remove_files(&self, name: &str) -> Result<(), ManagerError> {
        let _package_guard = Lock::acquire(&paths::package_lock(&self.site, name))?;
        let (dirs, failures) = self.package_dirs(name);
        if let Some(failure) = failures.into_iter().next() {
            return Err(failure);
        }
        let revision_guards = dirs
            .revisions
            .iter()
            .map(|revision| Lock::acquire(&paths::revision_lock(&self.site, name, revision)))
            .collect::<Result<Vec<_>, _>>()?;
        let root = paths::package_root(&self.site, name);
        let trash = paths::package_trash(&self.site, name);
        // An earlier delete may have died holding this name, and a rename onto a
        // non-empty directory fails.
        let _ = fs::remove_dir_all(&trash);
        match fs::rename(&root, &trash) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(source) => return Err(ManagerError::Io { path: root, source }),
        }
        discard(&trash, "package files");
        drop(revision_guards);
        discard(
            &paths::revision_lock_dir(&self.site, name),
            "package revision locks",
        );
        Ok(())
    }

    /// Checks a spec before it reaches git. A credential in the source would be
    /// written to the lockfile and echoed back in errors, and an unusable name
    /// escapes the package root.
    fn check_spec(&self, spec: &Spec) -> Result<(), ManagerError> {
        if git::http_source_has_userinfo(&spec.src) {
            return Err(ManagerError::UnsafeSource {
                src: git::redact(&spec.src),
            });
        }
        self.check_name(&spec.name, &spec.src)
    }

    /// Rejects a name that would not stay inside the package root.
    ///
    /// Every path this type builds is `<site>/pack/core/<name>/...`, and an
    /// absolute or traversing name escapes that entirely, so this is checked
    /// before any directory is created or removed.
    fn check_name(&self, name: &str, src: &str) -> Result<(), ManagerError> {
        if crate::spec::name_is_safe(name) {
            Ok(())
        } else {
            Err(ManagerError::UnsafeName {
                name: name.to_owned(),
                src: git::redact(src),
            })
        }
    }

    /// Hands back a working copy that can answer for `want`.
    ///
    /// The clone is kept between runs, and on its own it never learns anything
    /// new. `refs/remotes/origin/*` move only on a fetch, so without this a
    /// `version` naming a branch stayed pinned to whatever that branch pointed
    /// at on the day of the first clone, and a tag pushed later never resolved
    /// at all. A commit is different. Objects do not move, so a clone that
    /// already has the one the lockfile names is current enough to skip the
    /// fetch.
    async fn ensure_work(
        &self,
        hooks: &Path,
        spec: &Spec,
        want: Want<'_>,
    ) -> Result<PathBuf, ManagerError> {
        let work = self.work_dir(&spec.name);

        // A cached working copy is only reusable if it is a copy of the source
        // being asked for. Reusing one by name alone would materialize the old
        // repository's code while recording the new source.
        if is_dir(&work.join(".git")).await && !self.work_matches_source(&work, &spec.src).await {
            tokio::fs::remove_dir_all(&work)
                .await
                .map_err(|source| ManagerError::Io {
                    path: work.clone(),
                    source,
                })?;
        }
        if !is_dir(&work.join(".git")).await {
            // A fresh clone already has everything a fetch would have brought.
            self.clone_into(hooks, &spec.src, &work).await?;
            return Ok(work);
        }

        let have = match want {
            Want::Commit(rev) => git::run(git::has_commit_args(hooks, rev), work.clone())
                .await
                .is_ok(),
            Want::Ref => false,
        };
        if !have {
            git::run(git::fetch_args(hooks), work.clone()).await?;
        }
        Ok(work)
    }

    /// Whether a cached working copy points at the source being asked for.
    ///
    /// A copy whose remote cannot be read is treated as not matching, so the
    /// safe outcome is a fresh clone rather than code from an unknown origin.
    async fn work_matches_source(&self, work: &Path, src: &str) -> bool {
        let args = vec![
            "remote".to_owned(),
            "get-url".to_owned(),
            "origin".to_owned(),
        ];
        match git::run(args, work.to_path_buf()).await {
            Ok(out) => out.stdout.trim() == src.trim(),
            Err(_) => false,
        }
    }

    /// The bare working copy git operates on. Revisions are copied out of it,
    /// so no session ever reads a directory git is mutating.
    fn work_dir(&self, name: &str) -> PathBuf {
        paths::package_root(&self.site, name).join(".work")
    }

    async fn hooks_dir(&self) -> Result<PathBuf, ManagerError> {
        let dir = paths::empty_hooks_dir(&self.site);
        tokio::fs::create_dir_all(&dir)
            .await
            .map_err(|source| ManagerError::Io {
                path: dir.clone(),
                source,
            })?;
        Ok(dir)
    }

    async fn clone_into(&self, hooks: &Path, src: &str, work: &Path) -> Result<(), ManagerError> {
        // The package root, and the directory the clone itself runs from, since
        // git reads the config of whatever repository it starts in and project's
        // own process directory is one the agent may be editing. `work` always
        // has a parent, the site dir standing in only so that no path shape can
        // ever hand the clone back to the cwd.
        let parent = work.parent().unwrap_or(self.site.as_path());
        tokio::fs::create_dir_all(parent)
            .await
            .map_err(|source| ManagerError::Io {
                path: parent.to_path_buf(),
                source,
            })?;
        // A clone killed halfway leaves a directory behind with no `.git` in
        // it, and git refuses to clone into a directory that is not empty. So
        // every attempt starts from nothing, not just the retry below.
        let clear = async || {
            let _ = tokio::fs::remove_dir_all(work).await;
        };
        // A blobless clone is much smaller, but an older server refuses the
        // filter outright, so fall back to a full clone rather than failing.
        clear().await;
        match git::run(
            git::clone_args(hooks, src, work, true),
            parent.to_path_buf(),
        )
        .await
        {
            Ok(_) => Ok(()),
            Err(_) => {
                clear().await;
                git::run(
                    git::clone_args(hooks, src, work, false),
                    parent.to_path_buf(),
                )
                .await?;
                Ok(())
            }
        }
    }

    async fn resolve_revision(
        &self,
        hooks: &Path,
        work: &Path,
        spec: &Spec,
    ) -> Result<String, ManagerError> {
        // Tried in order, first one that resolves wins.
        //
        // A branch name has the same problem the default branch has: `git
        // fetch` moves `refs/remotes/origin/<branch>` and leaves the local
        // branch where it was, so `version = "main"` would pin the commit that
        // was current at clone time for ever. A tag or a commit is not a
        // remote-tracking ref, and falls through to the literal name.
        let candidates: Vec<String> = match spec.version.as_deref() {
            // A clone with no `origin/HEAD` is unusual but legal, and then the
            // local head is the only answer there is.
            None => vec![REMOTE_HEAD.to_owned(), "HEAD".to_owned()],
            Some(revision) => remote_branch_ref(revision)
                .into_iter()
                .chain(std::iter::once(revision.to_owned()))
                .collect(),
        };

        let mut last = None;
        for candidate in &candidates {
            if !git::revision_is_safe(candidate) {
                return Err(ManagerError::UnsafeRevision {
                    rev: candidate.clone(),
                });
            }
            match git::run(git::rev_parse_args(hooks, candidate), work.to_path_buf()).await {
                Ok(out) => return Ok(out.stdout.trim().to_owned()),
                Err(e) => last = Some(e),
            }
        }
        Err(last.expect("at least one candidate is always tried").into())
    }

    /// Whether the work clone still holds this revision. A recorded one can go
    /// missing after the remote rewrote history, and a review that cannot name
    /// what the package is moving away from still has to be shown.
    async fn revision_exists(
        hooks: &Path,
        work: &Path,
        revision: &str,
    ) -> Result<bool, ManagerError> {
        match git::run(git::rev_parse_args(hooks, revision), work.to_path_buf()).await {
            Ok(_) => Ok(true),
            Err(GitError::Failed { .. }) => Ok(false),
            Err(error) => Err(error.into()),
        }
    }

    async fn read_manifest(
        hooks: &Path,
        work: &Path,
        revision: &str,
    ) -> Result<Option<String>, ManagerError> {
        let unsafe_revision = || ManagerError::UnsafeRevision {
            rev: revision.to_owned(),
        };
        let exists = git::manifest_exists_args(hooks, revision).ok_or_else(unsafe_revision)?;
        let found = git::run(exists, work.to_path_buf()).await?;
        if found.stdout.trim().is_empty() {
            return Ok(None);
        }
        let args = git::read_manifest_args(hooks, revision).ok_or_else(unsafe_revision)?;
        git::run(args, work.to_path_buf())
            .await
            .map(|output| Some(output.stdout))
            .map_err(Into::into)
    }

    /// Builds the revision directory. It is written under a temporary name and
    /// renamed, so a session never sees a half-populated revision.
    async fn materialize(
        &self,
        hooks: &Path,
        work: &Path,
        rev: &str,
        dest: &Path,
    ) -> Result<(), ManagerError> {
        git::run(git::checkout_args(hooks, rev), work.to_path_buf()).await?;

        let (work, dest) = (work.to_path_buf(), dest.to_path_buf());
        spawn_blocking(move || {
            let staging = dest.with_extension("incoming");
            let _ = fs::remove_dir_all(&staging);
            copy_tree(&work, &staging).map_err(|source| ManagerError::Io {
                path: staging.clone(),
                source,
            })?;
            fs::rename(&staging, &dest).map_err(|source| ManagerError::Io {
                path: dest.clone(),
                source,
            })?;
            Ok(())
        })
        .await
        .expect("materializing a revision panicked")
    }
}

fn remote_branch_ref(rev: &str) -> Option<String> {
    if let Some(name) = rev.strip_prefix("refs/heads/") {
        return Some(format!("{REMOTE_PREFIX}{name}"));
    }
    (!rev.starts_with("refs/") && rev != "HEAD").then(|| format!("{REMOTE_PREFIX}{rev}"))
}

/// Drops bytes nothing points at any more. Callers reach here once the package
/// is gone for every reader, so leftovers are worth a line in the log but not
/// worth failing a removal that already succeeded.
fn discard(path: &Path, what: &str) {
    if let Err(source) = fs::remove_dir_all(path)
        && source.kind() != std::io::ErrorKind::NotFound
    {
        tracing::warn!(path = %path.display(), %source, "could not remove {what}");
    }
}

async fn is_dir(path: &Path) -> bool {
    tokio::fs::metadata(path)
        .await
        .is_ok_and(|meta| meta.is_dir())
}

/// A revision directory name. Revisions are recorded from `git rev-parse`, so a
/// real one is a hex object id; anything else came from a hand-edited lockfile.
fn revision_is_safe_component(rev: &str) -> bool {
    matches!(rev.len(), 40 | 64) && rev.bytes().all(|byte| byte.is_ascii_hexdigit())
}

/// Copies a checkout without its `.git` directory, so a revision holds only the
/// package's files and nothing that git would later mutate.
fn copy_tree(from: &Path, to: &Path) -> std::io::Result<()> {
    let root = from.canonicalize()?;
    copy_tree_with_root(from, to, &root)
}

fn copy_tree_with_root(from: &Path, to: &Path, root: &Path) -> std::io::Result<()> {
    fs::create_dir_all(to)?;
    for entry in fs::read_dir(from)? {
        let entry = entry?;
        let name = entry.file_name();
        if name == ".git" {
            continue;
        }
        let src = entry.path();
        let dst = to.join(&name);
        let meta = fs::symlink_metadata(&src)?;
        if meta.file_type().is_symlink() {
            let target = fs::read_link(&src)?;
            let Some(parent) = src.parent() else {
                continue;
            };
            let Ok(resolved) = parent.join(&target).canonicalize() else {
                continue;
            };
            if target.is_absolute() || !resolved.starts_with(root) {
                // Dropped, not followed: a link out of the checkout would make
                // the package read or shadow a file the user never installed.
                // Reported, because a package silently missing a file is far
                // harder to diagnose than one that says what it left behind.
                tracing::warn!(
                    link = %src.display(),
                    target = %target.display(),
                    "package symlink leaves the package; it was not copied"
                );
                continue;
            }
            copy_symlink(&target, &dst, resolved.is_dir())?;
            continue;
        }
        if meta.is_dir() {
            copy_tree_with_root(&src, &dst, root)?;
        } else {
            fs::copy(&src, &dst)?;
        }
    }
    Ok(())
}

#[cfg(unix)]
fn copy_symlink(target: &Path, dest: &Path, _is_dir: bool) -> std::io::Result<()> {
    std::os::unix::fs::symlink(target, dest)
}

#[cfg(windows)]
fn copy_symlink(target: &Path, dest: &Path, is_dir: bool) -> std::io::Result<()> {
    if is_dir {
        std::os::windows::fs::symlink_dir(target, dest)
    } else {
        std::os::windows::fs::symlink_file(target, dest)
    }
}

#[cfg(not(any(unix, windows)))]
fn copy_symlink(_target: &Path, _dest: &Path, _is_dir: bool) -> std::io::Result<()> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "copying symbolic links is unsupported",
    ))
}
