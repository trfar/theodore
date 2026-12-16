//! What a user declares when they add a package.

/// One package, as declared by `project.pack.add`.
///
/// Field names and defaults follow Neovim's `vim.pack.Spec`, so a user moving
/// from a Neovim plugin list does not have to translate anything.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Spec {
    /// Any URI `git clone` accepts.
    pub src: String,
    /// Directory and owner name. Derived from `src` when not given.
    pub name: String,
    /// Branch, tag, or commit to resolve. `None` follows the default branch.
    pub version: Option<String>,
}

impl Spec {
    pub fn new(src: impl Into<String>) -> Self {
        let src = src.into();
        let name = derive_name(&src);
        Self {
            src,
            name,
            version: None,
        }
    }

    #[must_use]
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    #[must_use]
    pub fn with_version(mut self, version: impl Into<String>) -> Self {
        self.version = Some(version.into());
        self
    }
}

/// Whether a name is safe to use as a directory under the package root.
///
/// This is a security boundary, not a tidiness rule. A name becomes a path
/// component, and `Path::join` *replaces* the base when given an absolute path,
/// so a package called `/etc` would make the package root `/etc` and a removal
/// would delete it. A name containing `..` escapes upward the same way.
pub fn name_is_safe(name: &str) -> bool {
    !name.is_empty()
        && name != ".."
        && !name.starts_with('.')
        && !name.contains('/')
        && !name.contains('\\')
        && !name.contains('\0')
        // A Windows drive prefix would also escape, and names are shared
        // across platforms, so reject it everywhere rather than only there.
        && !name.contains(':')
        // Keep names usable as unambiguous command arguments.
        && !name.starts_with('-')
        && !name.starts_with('+')
        && !name
            .chars()
            .any(|character| character.is_whitespace() || character.is_control())
}

/// The repository name in a git URI.
///
/// Handles the forms git itself accepts: https URLs, scp-style `host:path`, and
/// plain paths, with or without a `.git` suffix or a trailing slash. An
/// unusable `src` yields an empty name, which the caller rejects rather than
/// guessing.
pub fn derive_name(src: &str) -> String {
    let trimmed = src.trim().trim_end_matches('/');
    let last = trimmed
        .rsplit(['/', ':'])
        .find(|part| !part.is_empty())
        .unwrap_or("");
    last.strip_suffix(".git").unwrap_or(last).to_owned()
}
