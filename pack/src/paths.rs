//! Where managed packages live on disk.
//!
//! Every revision gets its own directory and is never rewritten, so a session
//! that resolved one revision keeps reading it even while an update installs
//! another. There is no symlink to swap, which also means no Windows junction
//! or privilege question: the layout is identical on every platform.

use std::path::{Path, PathBuf};

/// Group name reserved for packages project installs. Manual discovery skips it,
/// so a managed package is never also found by walking the tree.
pub const MANAGED_GROUP: &str = "core";

/// `<site>/pack/core/<name>`, holding one directory per installed revision.
pub fn package_root(site: &Path, name: &str) -> PathBuf {
    site.join("pack").join(MANAGED_GROUP).join(name)
}

/// `<site>/pack/core/.<name>.removing`, where a package root is parked before it
/// is deleted.
///
/// A package name can never start with a dot, so a delete that dies half way
/// leaves something unreachable instead of a gutted package the next session
/// would load. The suffix keeps it clear of `.locks`, which a package named
/// `locks` would otherwise land on.
pub fn package_trash(site: &Path, name: &str) -> PathBuf {
    site.join("pack")
        .join(MANAGED_GROUP)
        .join(format!(".{name}.removing"))
}

/// `<site>/pack/core/<name>/<sha>`, the directory a session actually loads.
pub fn revision_dir(site: &Path, name: &str, sha: &str) -> PathBuf {
    package_root(site, name).join(sha)
}

/// An empty directory pointed at by `core.hooksPath`, so no repository hook can
/// run during a clone, a fetch, or a checkout.
pub fn empty_hooks_dir(site: &Path) -> PathBuf {
    site.join(".nohooks")
}

/// Lock covering one package's checkouts.
pub fn package_lock(site: &Path, name: &str) -> PathBuf {
    site.join("pack")
        .join(MANAGED_GROUP)
        .join(format!("{name}.lock"))
}

/// Stable sidecar lock for one immutable revision directory.
pub fn revision_lock(site: &Path, name: &str, revision: &str) -> PathBuf {
    revision_lock_dir(site, name).join(format!("{revision}.lock"))
}

pub fn revision_lock_dir(site: &Path, name: &str) -> PathBuf {
    site.join("pack")
        .join(MANAGED_GROUP)
        .join(".locks")
        .join(name)
}

/// Sidecar lock for a shared file, held across its whole read-modify-write.
pub fn sidecar_lock(file: &Path) -> PathBuf {
    let mut name = file.file_name().unwrap_or_default().to_os_string();
    name.push(".lock");
    file.with_file_name(name)
}
