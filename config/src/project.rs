use std::fs;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};

use storage::StateDir;
use storage::paths::{canonicalize_clean, home};
use storage::trusted_folders::{CanonicalFolder, TrustDecision, TrustedFolders};
use strum::VariantArray;
use tracing::{info, warn};

use crate::{PROJECT_DIR, TrustConfig};

const SKIPPED: &str = "shared project config was skipped for this process";
const TRUST_NOT_SAVED: &str =
    "folder trust was not saved, but shared project config is enabled for this process";
pub const TRUST_QUESTION: &str = "Trust this folder?";
const TERMINAL_TRUST_QUESTION: &str = "Trust this folder? [y/N]";
const SHARED_FILE_POWERS: &str =
    "which can change the environment, start processes, and run Lua code";
const NO_SHARED_FILES_YET: &str =
    "This project ships no .project files yet, but any added later would ask again.";
const ADDED_SINCE_TRUSTED: &str = "since you trusted it";
const DECLINED: &str = "Shared project config was skipped.";
/// Every skip says how to undo itself. `--trust` is here because the runs that
/// cannot answer a question are the ones that see these warnings.
const HOW_TO_TRUST: &str =
    "run `project trust add --yes PATH` and restart Project, or pass `--trust` to load it for one run";
const CLEAR_THE_REJECTION: &str = "or `project trust remove PATH` to clear the decision";
const REJECTION_NOT_SAVED: &str = "folder rejection was not saved";

/// A file under `.project/` that only a trusted folder may hand to Project.
///
/// `config.toml` is deliberately absent. Project stopped reading it, so it can do
/// nothing, and asking about a file that has no powers is a question with no
/// honest answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, VariantArray)]
pub enum GatedFile {
    Env,
    Permissions,
    InitLua,
}

impl GatedFile {
    /// Derived from the enum, because the trust store, the question and the
    /// docs all walk this, and a hand-written list is the one place a new
    /// variant gets forgotten.
    pub const ALL: &'static [GatedFile] = <GatedFile as VariantArray>::VARIANTS;

    /// The name recorded in the trust store and shown in the question. One
    /// spelling on purpose: a yes recorded under a different name than the one
    /// compared against would silently never match.
    pub const fn file_name(self) -> &'static str {
        match self {
            GatedFile::Env => ".env",
            GatedFile::Permissions => "permissions.toml",
            GatedFile::InitLua => "init.lua",
        }
    }

    /// What the file can do, in the words the question and the docs use.
    pub const fn describes(self) -> &'static str {
        match self {
            GatedFile::Env => {
                "sets environment variables, including secrets, for Project and every process it starts"
            }
            GatedFile::Permissions => "decides which tools run without asking",
            GatedFile::InitLua => "runs Lua inside Project's own process at startup",
        }
    }
}

impl std::fmt::Display for GatedFile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{PROJECT_DIR}/{}", self.file_name())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TheodoreConfig {
    config_root: PathBuf,
    /// The home directory is the one folder that is never a project of its own,
    /// see [`TheodoreConfig::rooted`].
    at_home: bool,
    trusted: bool,
    /// The store the trust answer came from, so a gated file Project writes later
    /// can be added to that same answer. A config nobody resolved against a
    /// store has no answer to widen, so it records nothing, which also keeps
    /// tests off the real state directory.
    trust_store: Option<StateDir>,
}

impl TheodoreConfig {
    pub fn discover(cwd: &Path) -> Self {
        let home = home().map(|path| canonicalize_clean(&path));
        Self::rooted(cwd, home.as_deref())
    }

    /// The walk stops below `home`, and a start in `home` itself is the same
    /// rule seen from the other side: the home directory is the user's own
    /// space, not a repository that shipped anything, so there is no project
    /// to load and nothing to ask about.
    pub(crate) fn rooted(cwd: &Path, home: Option<&Path>) -> Self {
        let cwd = canonicalize_clean(cwd);
        let at_home = home == Some(cwd.as_path());
        Self {
            config_root: git_checkout_boundary(&cwd, home).unwrap_or(cwd),
            at_home,
            trusted: false,
            trust_store: None,
        }
    }

    pub fn config_root(&self) -> &Path {
        &self.config_root
    }

    pub fn is_trusted(&self) -> bool {
        self.trusted
    }

    /// The only route to a gated project file. `None` unless the folder is
    /// trusted, so a consumer cannot read one by forgetting a check.
    pub fn gated_path(&self, file: GatedFile) -> Option<PathBuf> {
        self.trusted.then(|| self.project_file(file))
    }

    /// Ungated, and private for that reason: `.project/permissions.toml` is read
    /// at any trust level so a repository can narrow the agent inside it, and
    /// [`crate::load_permissions`] is the only place that exception belongs.
    pub(crate) fn project_file(&self, file: GatedFile) -> PathBuf {
        self.config_root.join(PROJECT_DIR).join(file.file_name())
    }

    pub(crate) fn with_trust(mut self, trusted: bool) -> Self {
        self.trusted = trusted;
        self
    }

    pub(crate) fn with_trust_store(mut self, storage: &StateDir) -> Self {
        self.trust_store = Some(storage.clone());
        self
    }
}

/// The question a folder poses, and the only thing an answer is recorded
/// against. Passing it whole rather than loose arguments is what keeps a
/// recorded yes covering exactly the file kinds the user was shown.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrustQuestion {
    pub folder: CanonicalFolder,
    /// The kinds present now; what a yes is recorded against.
    pub present: Vec<GatedFile>,
    /// Kinds gained since a previous yes; empty when there is no decision yet.
    pub added: Vec<GatedFile>,
}

impl TrustQuestion {
    /// What a folder would be asked about right now, with no stored answer
    /// consulted. `project trust add` grants against this.
    pub fn for_folder(folder: &CanonicalFolder) -> Self {
        Self {
            present: gated_files(folder.path()),
            folder: folder.clone(),
            added: Vec::new(),
        }
    }

    /// The files the question is really about: what the project added since it
    /// was trusted, or everything it ships when there is no answer yet.
    fn named(&self) -> &[GatedFile] {
        if self.added.is_empty() {
            &self.present
        } else {
            &self.added
        }
    }
}

/// The whole answer about a folder. Every derived fact reads off this, so
/// "trusted" and "why" cannot drift apart.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TrustState {
    /// Project config loads: a recorded yes, a grandfathered or v1 folder just
    /// written down, or `--trust`.
    Trusted,
    /// Nothing loads and no answer can be given: the home directory, or a
    /// store or folder this run could not read.
    Inert,
    /// Nothing gated and no answer recorded. Nothing was skipped, so it stays
    /// quiet, but a yes typed on purpose still counts: it is what lets Project
    /// save project permission answers here.
    Vacant(TrustQuestion),
    /// Gated files present, no answer recorded. This is what the card asks.
    Unanswered(TrustQuestion),
    /// A recorded `Never`, even if the folder ships nothing now. Indicator and
    /// `/trust`, no card.
    Declined(TrustQuestion),
}

impl TrustState {
    /// `Some` when something was skipped or refused, which is what the
    /// `[restricted]` indicator and notice key off. Not `!is_trusted()`, which
    /// is also true in every folder with no `.project` at all.
    pub fn question(&self) -> Option<&TrustQuestion> {
        match self {
            TrustState::Unanswered(question) | TrustState::Declined(question) => Some(question),
            TrustState::Trusted | TrustState::Inert | TrustState::Vacant(_) => None,
        }
    }

    /// The question the card asks. A folder with nothing gated is never asked
    /// about, and a `Never` is never asked again.
    pub fn unanswered(&self) -> Option<&TrustQuestion> {
        match self {
            TrustState::Unanswered(question) => Some(question),
            TrustState::Trusted
            | TrustState::Inert
            | TrustState::Vacant(_)
            | TrustState::Declined(_) => None,
        }
    }

    /// What a typed `/trust` or `project trust add` says yes to. Typing the
    /// command is the consent, so it may overturn a `Never`.
    pub fn grantable(&self) -> Option<&TrustQuestion> {
        match self {
            TrustState::Unanswered(question)
            | TrustState::Vacant(question)
            | TrustState::Declined(question) => Some(question),
            TrustState::Trusted | TrustState::Inert => None,
        }
    }

    /// What the card or a `trust.paths` match may answer. A `Never` is left
    /// out, because [`grant`] would overwrite a rejection given on purpose.
    /// [`policy_grant`] and [`apply_answer`] check this themselves, so no
    /// caller can forget.
    fn unrecorded(&self) -> Option<&TrustQuestion> {
        match self {
            TrustState::Unanswered(question) | TrustState::Vacant(question) => Some(question),
            TrustState::Trusted | TrustState::Inert | TrustState::Declined(_) => None,
        }
    }

    /// What a run that cannot draw the card prints instead. Separate from
    /// [`ProjectDecision::warning`], which means "something broke": conflating
    /// the two is why a UI that shows the card would also print a redundant
    /// line about being restricted.
    pub fn restricted_warning(&self) -> Option<String> {
        let question = self.question()?;
        let folder = question.folder.path().display();
        let added = name_list(question.added.iter().map(|file| file.file_name()));
        let reason = match (self, added) {
            (TrustState::Declined(_), _) => {
                format!("folder trust was rejected; {HOW_TO_TRUST}, {CLEAR_THE_REJECTION}")
            }
            (_, Some(files)) => {
                format!("the project added {files} {ADDED_SINCE_TRUSTED}; {HOW_TO_TRUST}")
            }
            (_, None) => format!("the folder is not trusted; {HOW_TO_TRUST}"),
        };
        Some(format!(
            "skipped shared project config in {folder} because {reason}"
        ))
    }
}

/// The three answers the card offers. "Not now" is a no that records nothing,
/// not a session grant: `--trust` stays the only way to load project config
/// without writing a decision down.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrustAnswer {
    Trust,
    NotNow,
    Never,
}

#[derive(Debug)]
pub struct ProjectDecision {
    pub config: TheodoreConfig,
    pub state: TrustState,
    /// Failures only: store unreadable, folder unresolvable, answer not saved.
    pub warning: Option<String>,
}

impl ProjectDecision {
    /// The one site that decides whether a config is trusted, derived from the
    /// state so the verdict and the reason cannot disagree.
    fn new(config: TheodoreConfig, state: TrustState, warning: Option<String>) -> Self {
        let trusted = matches!(state, TrustState::Trusted);
        Self {
            config: config.with_trust(trusted),
            state,
            warning,
        }
    }

    fn inert(config: TheodoreConfig, warning: String) -> Self {
        Self::new(config, TrustState::Inert, Some(warning))
    }

    /// Everything a run that cannot ask has to report: what broke, and the
    /// restriction it was left with. One route on purpose, because a caller
    /// that reports [`ProjectDecision::warning`] alone skips an untrusted
    /// folder in complete silence. The UI takes the two apart instead, since it
    /// showed the card and does not need to be told the answer it just got.
    pub fn notices(&self) -> Vec<String> {
        self.warning
            .iter()
            .cloned()
            .chain(self.state.restricted_warning())
            .collect()
    }
}

/// How a run reaches its trust answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrustMode {
    /// Read the store and report what it says. Whether the resulting question
    /// can be asked is the caller's business, not this module's.
    Consult,
    /// Trust for this process only. `--trust`.
    Session,
}

pub fn resolve(storage: &StateDir, cwd: &Path, mode: TrustMode) -> ProjectDecision {
    match mode {
        TrustMode::Session => session_grant(TheodoreConfig::discover(cwd)),
        TrustMode::Consult => resolve_recorded(storage, TheodoreConfig::discover(cwd)),
    }
}

/// For commands that never open the state directory for anything else: a state
/// directory they cannot resolve costs them the shared project config, not the
/// whole command.
pub fn resolve_noninteractive(cwd: &Path, mode: TrustMode) -> ProjectDecision {
    if mode == TrustMode::Session {
        return session_grant(TheodoreConfig::discover(cwd));
    }
    match StateDir::resolve() {
        Ok(storage) => resolve(&storage, cwd, mode),
        Err(error) => ProjectDecision::inert(
            TheodoreConfig::discover(cwd),
            format!("cannot resolve folder trust state: {error}; {SKIPPED}"),
        ),
    }
}

/// `--trust` is the same grant as `project trust add --yes .` before the run, with
/// the state directory taken out of it. Nothing is read, so a stored no does not
/// override the flag the user just typed, and nothing is written, so a container
/// that mounts a state directory keeps no record of a folder it trusted once.
///
/// The config carries no store, so a gated file Project writes during the run
/// records nothing either, and the next start without the flag asks about it.
fn session_grant(config: TheodoreConfig) -> ProjectDecision {
    // The home directory is nobody's project, and no flag turns it into one.
    let state = if config.at_home {
        TrustState::Inert
    } else {
        TrustState::Trusted
    };
    ProjectDecision::new(config, state, None)
}

fn resolve_recorded(storage: &StateDir, config: TheodoreConfig) -> ProjectDecision {
    // Every config that leaves here carries the store its answer came from,
    // trusted or not, so a later write can find the same answer again.
    let config = config.with_trust_store(storage);
    // The home directory is nobody's project, so a start there has nothing a
    // repository shipped. Asking would be a question about the user's own
    // files.
    if config.at_home {
        return ProjectDecision::new(config, TrustState::Inert, None);
    }
    let folder = match CanonicalFolder::resolve(config.config_root()) {
        Ok(folder) => folder,
        Err(error) => return ProjectDecision::inert(config, format!("{error}; {SKIPPED}")),
    };
    let trusted_folders = TrustedFolders::new(storage);
    let present = gated_files(config.config_root());
    let decision = match trusted_folders.decide(&folder, &store_names(&present), &project_root) {
        Ok(decision) => decision,
        Err(error) => return ProjectDecision::inert(config, format!("{error}; {SKIPPED}")),
    };

    let question = |added: Vec<GatedFile>| TrustQuestion {
        folder: folder.clone(),
        present: present.clone(),
        added,
    };
    match decision {
        TrustDecision::Trusted => ProjectDecision::new(config, TrustState::Trusted, None),
        // A folder the user was already working in before folder trust existed
        // loaded its shared config without a question, and re-asking there only
        // teaches people to answer without reading. The set behind this is
        // frozen at the first start of this version, so nothing a later run
        // does can put a folder into it, and that is what makes it safe on a
        // path that cannot ask anybody. What the folder shipped back then is
        // unknowable, so the record covers what it ships today and nothing
        // more, and a file added after this asks like any other. That is why
        // it is recorded even when the folder ships nothing.
        TrustDecision::Grandfathered => {
            info!(folder = %folder.path().display(), "trusting folder that was in use before folder trust existed");
            record_trust(storage, &question(Vec::new()), config)
        }
        TrustDecision::Rejected => ProjectDecision::new(
            config,
            TrustState::Declined(question(Vec::new())),
            None,
        ),
        // Nothing to load means nothing to ask about, and asking anyway trains
        // people to click through.
        TrustDecision::Unknown if present.is_empty() => ProjectDecision::new(
            config,
            TrustState::Vacant(question(Vec::new())),
            None,
        ),
        TrustDecision::Unknown => ProjectDecision::new(
            config,
            TrustState::Unanswered(question(Vec::new())),
            None,
        ),
        TrustDecision::Widened { added } => ProjectDecision::new(
            config,
            TrustState::Unanswered(question(from_store_names(&added))),
            None,
        ),
    }
}

/// Records a yes. One of two writers of an interactive decision, shared by the
/// card, the `trust.paths` auto-grant, `/trust` and `project trust add`, so what
/// gets recorded can never drift from what was shown.
///
/// A failure is reported, not fatal: the folder stays trusted for this process,
/// which is what the user just asked for, and is asked again next start.
pub fn grant(storage: &StateDir, question: &TrustQuestion) -> Result<(), String> {
    TrustedFolders::new(storage)
        .add(&question.folder, &store_names(&question.present))
        .map(drop)
        .map_err(|error| format!("{error}; {TRUST_NOT_SAVED}"))
}

/// Answers a folder from policy alone, returning the `trust.paths` pattern
/// that matched. `None` when nothing matched or the folder already has an
/// answer, so a `Never` stays a `Never` however the globs are written. The
/// caller then asks, or stays restricted if it cannot.
///
/// The answer is only half of it: a caller that gets a pattern back records it
/// through [`grant`] like any other yes, so `project trust list` stays the single
/// source of truth and no later start has to evaluate globs before it can read
/// the store.
pub fn policy_grant<'policy>(
    state: &TrustState,
    policy: &'policy TrustConfig,
) -> Option<&'policy str> {
    policy.matched_pattern(state.unrecorded()?.folder.path())
}

/// Records a permanent no. The counterpart to [`grant`]; "not now" records
/// nothing and so goes through neither.
pub fn deny(storage: &StateDir, question: &TrustQuestion) -> Result<(), String> {
    TrustedFolders::new(storage)
        .reject(&question.folder)
        .map(drop)
        .map_err(|error| format!("{error}; {REJECTION_NOT_SAVED}"))
}

/// Records an answer and returns the decision the rest of the run uses. The
/// card and the policy auto-grant both land here, so what was written down and
/// what this process does cannot disagree. A folder that already has an answer
/// comes back untouched, so neither can overturn a `Never`. `/trust` and
/// `project trust add` may, and call [`grant`] directly.
///
/// A store that refused the write keeps the grant the user just gave for this
/// process and reports it, which is the one documented exception to "any
/// failure leaves the folder untrusted".
pub fn apply_answer(
    storage: &StateDir,
    decision: ProjectDecision,
    answer: TrustAnswer,
) -> ProjectDecision {
    let Some(question) = decision.state.unrecorded() else {
        return decision;
    };
    match answer {
        TrustAnswer::Trust => {
            let warning = grant(storage, question).err();
            ProjectDecision::new(decision.config, TrustState::Trusted, warning)
        }
        TrustAnswer::Never => {
            let question = question.clone();
            let warning = deny(storage, &question).err();
            ProjectDecision::new(
                decision.config,
                TrustState::Declined(question),
                warning,
            )
        }
        TrustAnswer::NotNow => decision,
    }
}

fn record_trust(
    storage: &StateDir,
    question: &TrustQuestion,
    config: TheodoreConfig,
) -> ProjectDecision {
    let warning = grant(storage, question).err();
    ProjectDecision::new(config, TrustState::Trusted, warning)
}

/// Project writing a gated file into a trusted project is not the project
/// shipping one, so the answer the user already gave has to learn about it at
/// the same moment. Without this the next start finds a file that answer never
/// named, and asks the user about a file Project created for them.
pub fn record_written_file(config: &TheodoreConfig, file: &str) {
    if let Some(storage) = config.trust_store.as_ref() {
        record_written_file_in(storage, config, file);
    }
}

fn record_written_file_in(storage: &StateDir, config: &TheodoreConfig, file: &str) {
    let root = config.config_root();
    let recorded = CanonicalFolder::resolve(root)
        .and_then(|folder| TrustedFolders::new(storage).cover_written_file(&folder, file));
    if let Err(error) = recorded {
        warn!(%error, file, folder = %root.display(), "cannot record a file Project wrote into a trusted project");
    }
}

/// The body of the trust question: every entry point shows these words, so what
/// the user agreed to never depends on which one they came through.
pub fn trust_question_lines(question: &TrustQuestion) -> Vec<String> {
    let mut lines = vec![format!(
        "Project can load shared project configuration from {}.",
        question.folder.path().display()
    )];
    lines.push(
        match name_list(question.named().iter().map(|file| file.file_name())) {
            Some(files) if question.added.is_empty() => {
                format!("This project ships {files}, {SHARED_FILE_POWERS}.")
            }
            Some(files) => {
                format!("This project added {files} {ADDED_SINCE_TRUSTED}, {SHARED_FILE_POWERS}.")
            }
            None => NO_SHARED_FILES_YET.to_owned(),
        },
    );
    lines.push(String::new());
    lines
}

/// The terminal form of the question, for `project trust add` outside the UI.
pub fn confirm_trust(
    input: &mut impl BufRead,
    output: &mut impl Write,
    question: &TrustQuestion,
) -> io::Result<bool> {
    for line in trust_question_lines(question) {
        writeln!(output, "{line}")?;
    }
    write!(output, "{TERMINAL_TRUST_QUESTION} ")?;
    output.flush()?;

    let mut answer = String::new();
    input.read_line(&mut answer)?;
    let trusted = matches!(answer.trim().to_ascii_lowercase().as_str(), "y" | "yes");
    if !trusted {
        writeln!(output, "{DECLINED}")?;
    }
    Ok(trusted)
}

/// Which gated files a project ships right now. This is the set a trust answer
/// is recorded against, so `project trust add` and `resolve` agree on what an
/// answer covers.
pub fn gated_files(config_root: &Path) -> Vec<GatedFile> {
    let project_dir = config_root.join(PROJECT_DIR);
    GatedFile::ALL
        .iter()
        .copied()
        .filter(|file| project_dir.join(file.file_name()).exists())
        .collect()
}

/// The trust store keeps plain names on disk: it is a wire format, and a name
/// written by a newer Project must load and simply never match. Conversion happens
/// here and nowhere else.
fn store_names(files: &[GatedFile]) -> Vec<&'static str> {
    files.iter().copied().map(GatedFile::file_name).collect()
}

/// The other direction. A name a newer Project wrote has no variant here and is
/// dropped, which is the same "never matches" the store already relies on.
fn from_store_names(names: &[String]) -> Vec<GatedFile> {
    GatedFile::ALL
        .iter()
        .copied()
        .filter(|file| names.iter().any(|name| name == file.file_name()))
        .collect()
}

fn name_list<'a>(files: impl IntoIterator<Item = &'a str>) -> Option<String> {
    let names: Vec<String> = files
        .into_iter()
        .map(|file| format!("{PROJECT_DIR}/{file}"))
        .collect();
    match names.split_last()? {
        (last, []) => Some(last.clone()),
        (last, rest) => Some(format!("{} and {last}", rest.join(", "))),
    }
}

/// The folder a start in `cwd` would decide trust about. The grandfather
/// snapshot resolves every working directory it remembers through this, so a
/// grant covers the checkout that held the session and nothing above it.
///
/// A directory that is gone by then has no `.git` anywhere it could still be
/// found, so it resolves to itself. That grants nothing until somebody recreates
/// exactly the directory that had the history.
pub fn project_root(cwd: &Path) -> PathBuf {
    TheodoreConfig::discover(cwd).config_root
}

/// The walk stops below `home`: a dotfiles repository at `$HOME` would otherwise
/// make every folder under home share one project root, and `PROJECT_DIR` there
/// is the user's own global config, not something a repository shipped.
fn git_checkout_boundary(cwd: &Path, home: Option<&Path>) -> Option<PathBuf> {
    cwd.ancestors()
        .take_while(|path| Some(*path) != home)
        .find(|path| fs::symlink_metadata(path.join(".git")).is_ok())
        .map(canonicalize_clean)
}
