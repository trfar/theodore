use std::process::Command;

use config::providers::{ProvidersConfig, resolve_api_key_env};
use config::{ShellPreference, env_var_refs};

/// Credentials other CLIs read too (gh, huggingface-cli, doctl, databricks,
/// wrangler, snowsql, wandb, vultr-cli). A models.dev entry or a header can
/// name one, and stripping it would break those tools in the bash tool with no
/// way for the user to put it back.
const SHARED_CREDENTIAL_VARS: &[&str] = &[
    "GITHUB_TOKEN",
    "GH_TOKEN",
    "HF_TOKEN",
    "DIGITALOCEAN_ACCESS_TOKEN",
    "DATABRICKS_HOST",
    "DATABRICKS_TOKEN",
    "CLOUDFLARE_ACCOUNT_ID",
    "CLOUDFLARE_API_KEY",
    "SNOWFLAKE_ACCOUNT",
    "WANDB_API_KEY",
    "VULTR_API_KEY",
];

/// A bash command could print a provider key into the model's context, so it
/// gets no keys project reads. Env set on `cmd` after this still goes through.
///
/// The list is built on every call, so an edit to `providers.toml` or a
/// catalog that warmed up late counts from the next spawn.
pub fn strip_provider_keys(cmd: &mut Command) -> &mut Command {
    let config = ProvidersConfig::load_or_default();
    for var in provider_key_vars(&config) {
        cmd.env_remove(var);
    }
    cmd
}

/// The `api_key_env` of every declared provider, plus the `${VAR}`s its
/// `headers` expand. Header refs count even for a declared-but-incomplete
/// provider, since the key is still the user's secret.
fn provider_key_vars(config: &ProvidersConfig) -> Vec<String> {
    let custom = config
        .providers
        .iter()
        .map(|(slug, def)| resolve_api_key_env(slug, Some(def)));
    let header_refs = config
        .providers
        .values()
        .flat_map(|def| def.headers.values())
        .flat_map(|value| env_var_refs(value))
        .map(str::to_owned);
    custom
        .chain(header_refs)
        .filter(|var| !SHARED_CREDENTIAL_VARS.contains(&var.as_str()))
        .collect()
}

pub fn shell_command(cmd: &str, shell: &ShellPreference) -> Command {
    #[cfg(unix)]
    {
        let _ = shell;
        let mut command = Command::new("bash");
        command.arg("-c").arg(cmd);
        command
    }
    #[cfg(windows)]
    {
        windows::shell_command(cmd, shell)
    }
}

#[cfg(windows)]
mod windows {
    use std::env;
    use std::path::{Path, PathBuf};
    use std::process::Command;

    use config::ShellPreference;

    const BASH_EXE: &str = "bash.exe";

    pub(super) fn shell_command(cmd: &str, shell: &ShellPreference) -> Command {
        let bash = match shell {
            ShellPreference::Auto => git_bash(),
            ShellPreference::Program(program) if is_cmd(program) => None,
            ShellPreference::Program(program) => Some(program.clone()),
        };
        let (program, flag) = match bash {
            Some(bash) => (bash, "-c"),
            None => (PathBuf::from("cmd.exe"), "/C"),
        };
        let mut command = Command::new(program);
        command.arg(flag).arg(cmd);
        command
    }

    fn is_cmd(program: &Path) -> bool {
        program
            .file_stem()
            .is_some_and(|stem| stem.eq_ignore_ascii_case("cmd"))
    }

    /// We never take `bash.exe` straight from PATH, because on many machines
    /// the first one is WSL's launcher in System32 and the command would run
    /// inside Linux. The `bash.exe` that ships with Git for Windows is the one
    /// we want, so we look for `git.exe` and walk over to it.
    fn git_bash() -> Option<PathBuf> {
        let on_path = env::var_os("PATH").and_then(|paths| {
            env::split_paths(&paths)
                .map(|dir| dir.join("git.exe"))
                .find(|git| git.is_file())
        });
        on_path.and_then(|git| bash_next_to_git(&git)).or_else(|| {
            let bash = PathBuf::from(env::var_os("ProgramFiles")?)
                .join("Git")
                .join("bin")
                .join(BASH_EXE);
            bash.is_file().then_some(bash)
        })
    }

    /// The Git installer puts `cmd\` (or `bin\`) on PATH, and bash lives in
    /// `bin\`. Scoop puts a `shims\git.exe` on PATH, and the real install sits
    /// in `apps\git\current\`.
    fn bash_next_to_git(git: &Path) -> Option<PathBuf> {
        let dir = git.parent()?;
        let root = dir.parent()?;
        let dir_name = dir.file_name()?;
        let bin = if dir_name.eq_ignore_ascii_case("cmd") || dir_name.eq_ignore_ascii_case("bin") {
            root.join("bin")
        } else if dir_name.eq_ignore_ascii_case("shims") {
            root.join("apps").join("git").join("current").join("bin")
        } else {
            return None;
        };
        let bash = bin.join(BASH_EXE);
        bash.is_file().then_some(bash)
    }
}
