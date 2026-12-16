use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::lock::{Lock, LockError};
use crate::paths::{canonicalize_clean, normalize_path};
use crate::sessions::{SESSIONS_DIR, recorded_cwds};
use crate::{StateDir, StorageError, atomic_write};

const DOCUMENT_FILE: &str = "trusted-folders.json";
const DOCUMENT_VERSION: u32 = 2;
const LOCK_FILE: &str = "trusted-folders.lock";
/// Lives next to the session index on purpose, see [`TrustedFolders::grandfathered_roots`].
const PRE_TRUST_FILE: &str = "pre-trust-roots.json";
/// The answer a damaged snapshot is settled as: no project root predates folder
/// trust. It is a real, parseable answer, so writing it retires the one-time
/// migration question for good, see [`TrustedFolders::grandfathered_roots`].
const EMPTY_SNAPSHOT: &[u8] = b"[]";
/// How many recorded working directories the snapshot is willing to resolve.
/// Resolving one costs a realpath per path component and a stat per ancestor,
/// and this runs on the first start after an upgrade, on the same thread ACP
/// answers its client on. A thousand distinct working directories is already a
/// long history, and the ones kept are the ones used most recently.
const MAX_FROZEN_CWDS: usize = 1024;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CanonicalFolder {
    path: PathBuf,
    entry: String,
}

impl CanonicalFolder {
    pub fn resolve(path: &Path) -> Result<Self, TrustedFoldersError> {
        let metadata = fs::metadata(path).map_err(|source| {
            if source.kind() == std::io::ErrorKind::NotFound {
                TrustedFoldersError::Missing {
                    path: path.to_path_buf(),
                }
            } else {
                TrustedFoldersError::Io {
                    path: path.to_path_buf(),
                    source,
                }
            }
        })?;
        if !metadata.is_dir() {
            return Err(TrustedFoldersError::NotDirectory {
                path: path.to_path_buf(),
            });
        }

        let canonical = fs::canonicalize(path).map_err(|source| TrustedFoldersError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        let canonical = canonicalize_clean(&canonical);
        let entry = path_entry(&canonical)?;
        Ok(Self {
            path: canonical,
            entry,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    fn as_str(&self) -> &str {
        &self.entry
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Change {
    Changed,
    Unchanged,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TrustStatus {
    Trusted,
    Rejected,
    Unknown,
}

/// How a recorded working directory maps to the folder a trust answer is about.
/// The project root rule (the git checkout that owns a directory, stopping below
/// the home directory) lives in `project-config`, which sits above this crate, so
/// the caller hands it in.
pub type ProjectRootOf<'a> = &'a dyn Fn(&Path) -> PathBuf;

/// What the store says about a folder, read against the gated files that folder
/// ships right now.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum TrustDecision {
    /// Trusted, and every kind of gated file present now was named in the
    /// question the user answered.
    Trusted,
    /// Trusted before, and now shipping kinds of gated file that answer never
    /// covered. `added` names them so the question can say what changed.
    Widened {
        added: Vec<String>,
    },
    /// No answer, but this is the project root of a folder that was already in
    /// use before folder trust existed, so its shared config used to load
    /// without a question.
    Grandfathered,
    Rejected,
    Unknown,
}

#[derive(Debug, Eq, PartialEq)]
pub struct FolderTrustDecision {
    pub path: PathBuf,
    pub status: TrustStatus,
}

#[derive(Debug, thiserror::Error)]
pub enum TrustedFoldersError {
    #[error("trusted folder does not exist: {path:?}")]
    Missing { path: PathBuf },
    #[error("trusted folder is not a directory: {path:?}")]
    NotDirectory { path: PathBuf },
    #[error("trusted folder path is not valid UTF-8: {path:?}")]
    NonUtf8 { path: PathBuf },
    #[error("trusted folder path contains a control character: {path:?}")]
    ControlCharacter { path: PathBuf },
    #[error("a missing folder must be removed by absolute path: {path:?}")]
    RelativeMissing { path: PathBuf },
    #[error("unsupported trusted folder store version {version} in {path:?}")]
    UnsupportedVersion { path: PathBuf, version: u32 },
    #[error("trusted folders are being changed by another Project process: {path:?}")]
    Locked { path: PathBuf },
    #[error("cannot access trusted folder state at {path:?}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("cannot parse trusted folder state at {path:?}: {source}")]
    Json {
        path: PathBuf,
        #[source]
        source: serde_json::Error,
    },
    #[error("cannot write trusted folder state at {path:?}: {source}")]
    Write {
        path: PathBuf,
        #[source]
        source: StorageError,
    },
}

/// A recorded yes, together with the kinds of gated file the user could see
/// named in the question. Keeping the set means a yes about
/// `.project/permissions.toml` never quietly covers an `.project/init.lua` that
/// arrives in a later pull. It is a set of file names, never a hash of their
/// contents, so editing a file the user already trusted asks nothing.
#[derive(Clone, Debug, Deserialize, Serialize)]
struct FolderEntry {
    path: String,
    files: Vec<String>,
}

#[derive(Debug, Deserialize, Serialize)]
struct Document {
    version: u32,
    folders: Vec<FolderEntry>,
    rejected: Vec<String>,
}

impl Default for Document {
    fn default() -> Self {
        Self {
            version: DOCUMENT_VERSION,
            folders: Vec::new(),
            rejected: Vec::new(),
        }
    }
}

#[derive(Debug)]
pub struct TrustedFolders {
    document_path: PathBuf,
    lock_path: PathBuf,
    sessions_dir: PathBuf,
}

impl TrustedFolders {
    pub fn new(state: &StateDir) -> Self {
        Self {
            document_path: state.path().join(DOCUMENT_FILE),
            lock_path: state.path().join(LOCK_FILE),
            sessions_dir: state.path().join(SESSIONS_DIR),
        }
    }

    pub fn contains(&self, folder: &CanonicalFolder) -> Result<bool, TrustedFoldersError> {
        Ok(self.status(folder)? == TrustStatus::Trusted)
    }

    pub fn status(&self, folder: &CanonicalFolder) -> Result<TrustStatus, TrustedFoldersError> {
        let document = self.load()?;
        Ok(document.status(folder))
    }

    /// `present` is the gated file kinds the folder ships now. Passing them in
    /// keeps this crate out of the business of knowing which files are gated.
    ///
    /// This is also where the grandfather snapshot gets frozen, because it is
    /// the one call every startup makes before it opens a session.
    pub fn decide(
        &self,
        folder: &CanonicalFolder,
        present: &[&str],
        project_root: ProjectRootOf,
    ) -> Result<TrustDecision, TrustedFoldersError> {
        let grandfathered = self.grandfathered_roots(project_root);
        Ok(self.load()?.decide(folder, present, &grandfathered))
    }

    /// Grandfathering answers a one-time migration question: which project
    /// roots already loaded their `.project` without anybody being asked, back
    /// before folder trust existed. So the set is taken once and then frozen.
    /// Reading the live session index on every start would instead let a run
    /// that was just denied write its own evidence, because every entry point
    /// records a session for the folder it was refused in, and come back
    /// trusted next time. A fresh install has no sessions yet, so its snapshot
    /// is empty and nothing is grandfathered.
    ///
    /// The snapshot lives beside the session index rather than in the trust
    /// store, and it is claimed with a create-new open rather than the store
    /// lock. That is what keeps the two in step: a run can only add a working
    /// directory to the index if it can write that directory, and if it can
    /// write that directory it could also have frozen the snapshot first. So
    /// there is no longer a run that is refused, records its own working
    /// directory anyway, and gets it grandfathered by the next start. A
    /// concurrent `project trust add` holding the store lock cannot delay the
    /// freeze either, because the freeze does not want that lock.
    ///
    /// Whatever ends up on disk is what this run uses, never the set it just
    /// computed, so a run only ever trusts a snapshot that is durable and that
    /// every later run will read the same way.
    ///
    /// A snapshot that cannot be parsed grandfathers nothing, here and on every
    /// later start, because it is replaced with an explicitly empty one rather
    /// than taken again. Taking it again would answer the migration question a
    /// second time against a session index that has moved on, and by then it
    /// holds the working directory of every run that was just refused. If the
    /// replacement cannot be written, this run still grandfathers nothing.
    fn grandfathered_roots(&self, project_root: ProjectRootOf) -> Vec<String> {
        let path = self.sessions_dir.join(PRE_TRUST_FILE);
        if !path.exists()
            && let Err(error) = self.freeze_pre_trust_roots(&path, project_root)
        {
            tracing::warn!(%error, path = %path.display(), "cannot record which folders predate folder trust");
        }
        let frozen = match fs::read(&path) {
            Ok(frozen) => frozen,
            Err(error) => {
                if error.kind() != std::io::ErrorKind::NotFound {
                    tracing::warn!(%error, path = %path.display(), "cannot read which folders predate folder trust, nothing is grandfathered this run");
                }
                return Vec::new();
            }
        };
        match serde_json::from_slice(&frozen) {
            Ok(roots) => roots,
            Err(error) => {
                tracing::warn!(%error, path = %path.display(), "the record of folders that predate folder trust is damaged, nothing is grandfathered from now on");
                if let Err(error) = atomic_write(&path, EMPTY_SNAPSHOT) {
                    tracing::warn!(%error, path = %path.display(), "cannot settle the damaged record of folders that predate folder trust");
                }
                Vec::new()
            }
        }
    }

    /// The snapshot is about project roots, so every recorded working directory
    /// goes through the same walk a start in that directory would do. A prefix
    /// test instead of this would hand a grant to every directory above a
    /// session, including one that only happens to contain somebody's checkout.
    /// Every one of those walks touches the disk, so how many a start pays for
    /// is capped, see [`MAX_FROZEN_CWDS`].
    ///
    /// The path is claimed with a create-new open before anything is written,
    /// so two starts racing here cannot freeze two different sets: the loser
    /// stops and reads what the winner wrote. The content then arrives through
    /// `atomic_write`, because a half-written snapshot would be read as an
    /// answer by every later start. A crash in the gap between the claim and
    /// the write leaves an empty file, which nobody can parse and which
    /// [`TrustedFolders::grandfathered_roots`] therefore settles as "nothing
    /// predates folder trust" rather than freezing a second, later set.
    fn freeze_pre_trust_roots(
        &self,
        path: &Path,
        project_root: ProjectRootOf,
    ) -> Result<(), StorageError> {
        fs::create_dir_all(&self.sessions_dir)?;
        fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)?;
        let mut roots: Vec<String> = recorded_cwds(&self.sessions_dir, MAX_FROZEN_CWDS)
            .iter()
            .filter_map(|cwd| path_entry(&project_root(Path::new(cwd))).ok())
            .collect();
        roots.sort();
        roots.dedup();
        atomic_write(path, &serde_json::to_vec(&roots)?)
    }

    /// Records a yes for `folder` covering `files`. An existing entry keeps
    /// what it already covered, so a file that is temporarily absent, say
    /// because another branch is checked out, does not cost the folder its
    /// answer for that file.
    pub fn add(
        &self,
        folder: &CanonicalFolder,
        files: &[&str],
    ) -> Result<Change, TrustedFoldersError> {
        let _lock = self.mutation_lock()?;
        let mut document = self.load()?;
        let index = document
            .folders
            .iter()
            .position(|entry| entry.path == folder.as_str());

        let mut covered: Vec<String> = files.iter().map(|file| (*file).to_owned()).collect();
        if let Some(index) = index {
            covered.extend_from_slice(&document.folders[index].files);
        }
        covered.sort();
        covered.dedup();

        let was_rejected = document
            .rejected
            .iter()
            .any(|entry| entry == folder.as_str());
        let already_covered = index.is_some_and(|index| document.folders[index].files == covered);
        if already_covered && !was_rejected {
            return Ok(Change::Unchanged);
        }

        document.rejected.retain(|entry| entry != folder.as_str());
        let entry = FolderEntry {
            path: folder.as_str().to_owned(),
            files: covered,
        };
        match index {
            Some(index) => document.folders[index] = entry,
            None => document.folders.push(entry),
        }
        self.save(&mut document)?;
        Ok(Change::Changed)
    }

    /// Adds a gated file Project wrote itself to a folder that is already
    /// trusted, so the next start does not read Project's own write as something
    /// the project added and ask about it.
    ///
    /// A folder with no answer keeps none: writing a file into a folder is not
    /// a reason to trust it.
    pub fn cover_written_file(
        &self,
        folder: &CanonicalFolder,
        file: &str,
    ) -> Result<Change, TrustedFoldersError> {
        let _lock = self.mutation_lock()?;
        let mut document = self.load()?;
        let Some(FolderEntry { files, .. }) = document
            .folders
            .iter_mut()
            .find(|entry| entry.path == folder.as_str())
        else {
            return Ok(Change::Unchanged);
        };
        if files.iter().any(|covered| covered == file) {
            return Ok(Change::Unchanged);
        }
        files.push(file.to_owned());
        files.sort();
        self.save(&mut document)?;
        Ok(Change::Changed)
    }

    pub fn reject(&self, folder: &CanonicalFolder) -> Result<Change, TrustedFoldersError> {
        let _lock = self.mutation_lock()?;
        let mut document = self.load()?;
        if document
            .rejected
            .iter()
            .any(|entry| entry == folder.as_str())
        {
            return Ok(Change::Unchanged);
        }
        document
            .folders
            .retain(|entry| entry.path != folder.as_str());
        document.rejected.push(folder.as_str().to_owned());
        self.save(&mut document)?;
        Ok(Change::Changed)
    }

    /// Matching on the normalized path rather than the exact stored spelling is
    /// what makes this the way out of a store somebody hand-edited. A stray
    /// trailing slash can never grant trust, because `status` compares exactly,
    /// but it must never be able to trap a decision in the file either.
    pub fn remove(&self, path: &Path) -> Result<Change, TrustedFoldersError> {
        let candidates = removal_entries(path)?;
        let _lock = self.mutation_lock()?;
        let mut document = self.load()?;
        let Some(candidate) = candidates.iter().find(|candidate| {
            document
                .folders
                .iter()
                .any(|entry| names_same_folder(&entry.path, candidate))
                || document
                    .rejected
                    .iter()
                    .any(|entry| names_same_folder(entry, candidate))
        }) else {
            return Ok(Change::Unchanged);
        };
        document
            .folders
            .retain(|entry| !names_same_folder(&entry.path, candidate));
        document
            .rejected
            .retain(|entry| !names_same_folder(entry, candidate));
        self.save(&mut document)?;
        Ok(Change::Changed)
    }

    pub fn list(&self) -> Result<Vec<FolderTrustDecision>, TrustedFoldersError> {
        let document = self.load()?;
        let mut decisions = document
            .folders
            .iter()
            .map(|entry| FolderTrustDecision {
                path: PathBuf::from(&entry.path),
                status: TrustStatus::Trusted,
            })
            .chain(document.rejected.iter().map(|path| FolderTrustDecision {
                path: PathBuf::from(path),
                status: TrustStatus::Rejected,
            }))
            .collect::<Vec<_>>();
        decisions.sort_by(|left, right| left.path.cmp(&right.path));
        Ok(decisions)
    }

    fn mutation_lock(&self) -> Result<Lock, TrustedFoldersError> {
        match Lock::acquire(&self.lock_path) {
            Ok(lock) => Ok(lock),
            Err(LockError::Held { path }) => Err(TrustedFoldersError::Locked { path }),
            Err(LockError::Io { path, source }) => Err(TrustedFoldersError::Io { path, source }),
        }
    }

    fn load(&self) -> Result<Document, TrustedFoldersError> {
        let contents = match fs::read_to_string(&self.document_path) {
            Ok(contents) => contents,
            Err(source) if source.kind() == std::io::ErrorKind::NotFound => {
                return Ok(Document::default());
            }
            Err(source) => {
                return Err(TrustedFoldersError::Io {
                    path: self.document_path.clone(),
                    source,
                });
            }
        };
        let document: Document =
            serde_json::from_str(&contents).map_err(|source| TrustedFoldersError::Json {
                path: self.document_path.clone(),
                source,
            })?;
        if document.version != DOCUMENT_VERSION {
            return Err(TrustedFoldersError::UnsupportedVersion {
                path: self.document_path.clone(),
                version: document.version,
            });
        }

        // A malformed entry cannot grant anything, because `status` compares
        // against a canonical absolute path and nothing else. Refusing to load
        // over one would only turn a cosmetic typo into a store nobody can fix
        // without a text editor, `project trust remove` included.
        Ok(document)
    }

    fn save(&self, document: &mut Document) -> Result<(), TrustedFoldersError> {
        document
            .folders
            .sort_by(|left, right| left.path.cmp(&right.path));
        document
            .folders
            .dedup_by(|left, right| left.path == right.path);
        document.rejected.sort();
        document.rejected.dedup();
        let mut bytes =
            serde_json::to_vec_pretty(document).map_err(|source| TrustedFoldersError::Json {
                path: self.document_path.clone(),
                source,
            })?;
        bytes.push(b'\n');
        atomic_write(&self.document_path, &bytes).map_err(|source| TrustedFoldersError::Write {
            path: self.document_path.clone(),
            source,
        })
    }
}

impl Document {
    fn entry(&self, folder: &CanonicalFolder) -> Option<&FolderEntry> {
        self.folders
            .iter()
            .find(|entry| entry.path == folder.as_str())
    }

    fn status(&self, folder: &CanonicalFolder) -> TrustStatus {
        if self.entry(folder).is_some() {
            TrustStatus::Trusted
        } else if self.rejected.iter().any(|entry| entry == folder.as_str()) {
            TrustStatus::Rejected
        } else {
            TrustStatus::Unknown
        }
    }

    /// `grandfathered` already holds project roots and `folder` is the project
    /// root the caller is deciding about, so this is an exact compare. Anything
    /// looser would grant a folder that never had a session of its own.
    fn decide(
        &self,
        folder: &CanonicalFolder,
        present: &[&str],
        grandfathered: &[String],
    ) -> TrustDecision {
        let Some(entry) = self.entry(folder) else {
            return match self.status(folder) {
                TrustStatus::Rejected => TrustDecision::Rejected,
                _ if grandfathered.iter().any(|root| root == folder.as_str()) => {
                    TrustDecision::Grandfathered
                }
                _ => TrustDecision::Unknown,
            };
        };
        let added: Vec<String> = present
            .iter()
            .filter(|file| !entry.files.iter().any(|recorded| recorded == *file))
            .map(|file| (*file).to_owned())
            .collect();
        if added.is_empty() {
            TrustDecision::Trusted
        } else {
            TrustDecision::Widened { added }
        }
    }
}

fn path_entry(path: &Path) -> Result<String, TrustedFoldersError> {
    let Some(value) = path.to_str() else {
        return Err(TrustedFoldersError::NonUtf8 {
            path: path.to_path_buf(),
        });
    };
    if value.chars().any(char::is_control) {
        return Err(TrustedFoldersError::ControlCharacter {
            path: path.to_path_buf(),
        });
    }
    Ok(value.to_owned())
}

/// `candidate` is already normalized, so normalizing the stored side is what
/// lets `remove` reach an entry somebody typed a trailing slash or a `..` into.
fn names_same_folder(entry: &str, candidate: &str) -> bool {
    normalize_path(Path::new(entry)) == Path::new(candidate)
}

fn removal_entries(path: &Path) -> Result<Vec<String>, TrustedFoldersError> {
    match fs::metadata(path) {
        Ok(metadata) => {
            let normalized = normalize_path(path);
            let mut entries = vec![path_entry(&normalized)?];
            if metadata.is_dir() {
                let canonical = CanonicalFolder::resolve(path)?;
                if !entries.iter().any(|entry| entry == canonical.as_str()) {
                    entries.push(canonical.as_str().to_owned());
                }
            }
            Ok(entries)
        }
        Err(source)
            if matches!(
                source.kind(),
                std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory
            ) =>
        {
            if !path.is_absolute() {
                return Err(TrustedFoldersError::RelativeMissing {
                    path: path.to_path_buf(),
                });
            }
            let normalized = normalize_path(path);
            Ok(vec![path_entry(&normalized)?])
        }
        Err(source) => Err(TrustedFoldersError::Io {
            path: path.to_path_buf(),
            source,
        }),
    }
}
