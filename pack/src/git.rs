//! Every git invocation project makes.
//!
//! Commands are built by the functions here and run by one runner, so no call
//! site can forget the hardening flags. Neovim shells out to `git` too, which
//! keeps credential helpers, SSH agents, and proxy settings working without
//! project owning any of that.

use std::path::{Path, PathBuf};
use std::process::Stdio;

use tokio::process::Command;

/// Peels whatever a ref names down to a commit.
const COMMIT_PEEL: &str = "^{commit}";
const PLUGIN_MANIFEST: &str = "plugin.toml";

/// `ext::` hands its argument to a shell, and it is what a hostile
/// `url.<base>.insteadOf` reaches for. Git already refuses it by default, but
/// that default sits in config a repository can override, while a `-c` on the
/// command line outranks every config file. Only this one protocol is pinned,
/// since `protocol.allow` would also move `file`, and that is how a local path
/// source gets cloned.
const EXT_TRANSPORT_DENIED: &str = "protocol.ext.allow=never";
const NO_TERMINAL_PROMPT: (&str, &str) = ("GIT_TERMINAL_PROMPT", "0");
const NO_ASKPASS: (&str, &str) = ("GIT_ASKPASS", "");
/// These pairs are meant to configure one invocation, so anything still set in
/// project's environment was put there by someone else. Zero pairs reads the same
/// as none, and unlike `GIT_CONFIG_NOSYSTEM` the user's own config is untouched.
const NO_INJECTED_CONFIG: (&str, &str) = ("GIT_CONFIG_COUNT", "0");
/// Bytes per second below which a transfer counts as stalled.
const LOW_SPEED_LIMIT: u32 = 1;
/// Seconds a transfer may stay under `LOW_SPEED_LIMIT` before git gives up.
const LOW_SPEED_TIME: u32 = 30;

/// Flags every invocation carries, whatever it is doing.
///
/// `core.hooksPath` points at a directory project keeps empty, so a repository
/// cannot run code during a clone, a fetch, or a checkout. Cloning does not
/// import hooks from a remote, so this is defence in depth for the case that
/// matters more: a checkout directory on this machine whose `.git/hooks`
/// something else has written.
///
/// No caller gives up on a running git, so the speed limits are what turn an
/// HTTP remote that connects and then goes quiet into a failure instead of a
/// wait with no end.
pub fn hardening_args(empty_hooks_dir: &Path) -> Vec<String> {
    vec![
        "-c".to_owned(),
        format!("core.hooksPath={}", empty_hooks_dir.display()),
        "-c".to_owned(),
        EXT_TRANSPORT_DENIED.to_owned(),
        "-c".to_owned(),
        format!("http.lowSpeedLimit={LOW_SPEED_LIMIT}"),
        "-c".to_owned(),
        format!("http.lowSpeedTime={LOW_SPEED_TIME}"),
    ]
}

/// Clone arguments. `partial` asks the server for a blobless clone, which is
/// much smaller; a server that refuses it makes the command fail, and the
/// caller retries without it.
/// `--` closes the option list, so a source beginning with `-` is treated as a
/// repository rather than as a git option. There is no shell here, so this is
/// argument injection, not command injection, but `--upload-pack=` alone is
/// enough to run a program.
pub fn clone_args(empty_hooks_dir: &Path, src: &str, dest: &Path, partial: bool) -> Vec<String> {
    let mut args = hardening_args(empty_hooks_dir);
    args.push("clone".to_owned());
    if partial {
        args.push("--filter=blob:none".to_owned());
    }
    args.push("--".to_owned());
    args.push(src.to_owned());
    args.push(dest.display().to_string());
    args
}

/// Whether a revision can be passed to git as a positional argument.
///
/// `git rev-parse --not-a-flag` would be read as an option, and revisions come
/// from a package specification, so they are checked rather than trusted.
pub fn revision_is_safe(rev: &str) -> bool {
    !rev.is_empty() && !rev.starts_with('-')
}

/// Whether an HTTP source embeds user information that Git would persist.
///
/// Tokens in clone URLs are commonly written as a username, a password, or
/// both. Git records the URL in `.git/config`, and project also records the source
/// in its lockfile. Reject that form and let Git's credential helper provide
/// credentials without putting them on disk as part of the repository URL.
pub fn http_source_has_userinfo(src: &str) -> bool {
    let Some((scheme, rest)) = src.trim().split_once("://") else {
        return false;
    };
    if !scheme.eq_ignore_ascii_case("http") && !scheme.eq_ignore_ascii_case("https") {
        return false;
    }
    let authority = rest.split(['/', '?', '#']).next().unwrap_or(rest);
    authority.contains('@')
}

/// `--tags` is explicit because a version names a tag as often as a branch, and
/// a plain fetch only brings in the tags reachable from the branches it
/// fetched. `--prune` drops the remote-tracking refs of branches that are gone,
/// so a deleted one cannot keep resolving here long after it went away.
pub fn fetch_args(empty_hooks_dir: &Path) -> Vec<String> {
    let mut args = hardening_args(empty_hooks_dir);
    args.extend([
        "fetch".to_owned(),
        "--tags".to_owned(),
        "--prune".to_owned(),
        "origin".to_owned(),
    ]);
    args
}

pub fn has_commit_args(empty_hooks_dir: &Path, rev: &str) -> Vec<String> {
    let mut args = hardening_args(empty_hooks_dir);
    args.extend([
        "cat-file".to_owned(),
        "-e".to_owned(),
        format!("{rev}{COMMIT_PEEL}"),
    ]);
    args
}

pub fn checkout_args(empty_hooks_dir: &Path, rev: &str) -> Vec<String> {
    let mut args = hardening_args(empty_hooks_dir);
    args.extend(["checkout".to_owned(), "--detach".to_owned(), rev.to_owned()]);
    args
}

/// Resolves a ref to a commit id. An annotated tag is an object of its own, so
/// a bare `rev-parse` would record the tag's id in the lockfile rather than the
/// commit that lockfile is supposed to reproduce.
pub fn rev_parse_args(empty_hooks_dir: &Path, rev: &str) -> Vec<String> {
    let mut args = hardening_args(empty_hooks_dir);
    args.extend(["rev-parse".to_owned(), format!("{rev}{COMMIT_PEEL}")]);
    args
}

/// The revision sits before `--`, where git still reads a leading dash as an
/// option, so an unsafe revision gets no arguments at all. Same rule as
/// [`read_manifest_args`].
pub(crate) fn manifest_exists_args(empty_hooks_dir: &Path, rev: &str) -> Option<Vec<String>> {
    if !revision_is_safe(rev) {
        return None;
    }
    let mut args = hardening_args(empty_hooks_dir);
    args.extend([
        "ls-tree".to_owned(),
        "--name-only".to_owned(),
        rev.to_owned(),
        "--".to_owned(),
        PLUGIN_MANIFEST.to_owned(),
    ]);
    Some(args)
}

pub(crate) fn read_manifest_args(empty_hooks_dir: &Path, rev: &str) -> Option<Vec<String>> {
    if !revision_is_safe(rev) {
        return None;
    }
    let mut args = hardening_args(empty_hooks_dir);
    args.extend([
        "show".to_owned(),
        format!("{rev}:{PLUGIN_MANIFEST}"),
        "--".to_owned(),
    ]);
    Some(args)
}

/// Environment every invocation runs with. Disabling the terminal prompt makes
/// a credential request fail immediately instead of hanging a startup on a
/// prompt nobody is watching.
pub fn hardening_env() -> [(&'static str, &'static str); 3] {
    [NO_TERMINAL_PROMPT, NO_ASKPASS, NO_INJECTED_CONFIG]
}

/// What one git invocation produced.
#[derive(Debug, Clone)]
pub struct GitOutput {
    pub stdout: String,
    pub stderr: String,
}

#[derive(Debug, thiserror::Error)]
pub enum GitError {
    #[error("git is not installed or not on PATH")]
    Missing,
    #[error("git {args} failed with status {status}: {stderr}")]
    Failed {
        args: String,
        status: String,
        stderr: String,
    },
}

/// Hides credentials embedded in a URL, so an error message can be shown or
/// logged without leaking a token that was only ever meant for git.
pub fn redact(text: &str) -> String {
    text.split_inclusive(char::is_whitespace)
        .map(|part| {
            let word = part.trim_end_matches(char::is_whitespace);
            let whitespace = &part[word.len()..];
            let redacted = match word.split_once("://") {
                Some((scheme, rest)) => match rest.rsplit_once('@') {
                    Some((_creds, host)) => format!("{scheme}://***@{host}"),
                    None => word.to_owned(),
                },
                None => word.to_owned(),
            };
            redacted + whitespace
        })
        .collect()
}

/// Runs git as a child the runtime waits on, so no thread blocks on it.
///
/// A first start's clone can take seconds, which a blocking wait would hold a
/// runtime worker for. Dropping the call kills git itself, not the helpers it started (`git-remote-https`, `ssh`,
/// `index-pack`), which exit once their pipes close.
///
/// Unlike std's, tokio's `output` leaves stdin inherited, and project's stdin is the
/// terminal or, in ACP and SDK mode, the protocol stream, so it is closed here.
///
/// The directory is required, never optional. Git reads the config of whatever
/// repository it stands in, a clone included, and the inherited process
/// directory is wherever the user launched project, usually a repository the agent
/// is editing. An `insteadOf` in its `.git/config` is enough to point a clone
/// at a transport that runs a command, so every caller names a directory project
/// owns and the question goes away.
pub async fn run(args: Vec<String>, cwd: PathBuf) -> Result<GitOutput, GitError> {
    let display = redact(&args.join(" "));
    let output = Command::new("git")
        .args(&args)
        .current_dir(cwd)
        .envs(hardening_env())
        .stdin(Stdio::null())
        .kill_on_drop(true)
        .output()
        .await;

    let output = match output {
        Ok(output) => output,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Err(GitError::Missing),
        Err(e) => {
            return Err(GitError::Failed {
                args: display,
                status: "not started".to_owned(),
                stderr: e.to_string(),
            });
        }
    };

    if output.status.success() {
        Ok(GitOutput {
            stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
            stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
        })
    } else {
        Err(GitError::Failed {
            args: display,
            status: output.status.to_string(),
            stderr: redact(String::from_utf8_lossy(&output.stderr).trim()),
        })
    }
}
