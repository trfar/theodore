use std::env;
use std::io::{self, IsTerminal};
use std::path::{Path, PathBuf};

use color_eyre::Result;
use color_eyre::eyre::bail;
use config::TheodoreConfig;
use config::project::{self, TrustMode, TrustQuestion, confirm_trust};
use storage::StateDir;
use storage::trusted_folders::{CanonicalFolder, Change, TrustStatus, TrustedFolders};

const NEEDS_A_TERMINAL: &str = "trust add needs a terminal confirmation or --yes";

pub fn add(storage: &StateDir, path: Option<&Path>, yes: bool) -> Result<()> {
    let path = resolve_argument(path)?;
    let folder = CanonicalFolder::resolve(TheodoreConfig::discover(&path).config_root())?;
    // The same resolve a start in that folder would do, so the command and the
    // question agree on what is already covered and what changed.
    let decision = project::resolve(storage, &path, TrustMode::Consult);
    if let Some(warning) = decision.warning {
        bail!("{warning}");
    }
    if decision.config.is_trusted() {
        println!("Already trusted: {}", folder.path().display());
        return Ok(());
    }
    // A broken store or folder already bailed above, so only the home
    // directory gets here with nothing grantable.
    let question = decision
        .state
        .grantable()
        .cloned()
        .unwrap_or_else(|| TrustQuestion::for_folder(&folder));

    if !yes {
        if !io::stdin().is_terminal() || !io::stderr().is_terminal() {
            bail!(NEEDS_A_TERMINAL);
        }
        let stdin = io::stdin();
        let mut input = stdin.lock();
        let stderr = io::stderr();
        let mut output = stderr.lock();
        if !confirm_trust(&mut input, &mut output, &question)? {
            println!("Project was not trusted.");
            return Ok(());
        }
    }

    project::grant(storage, &question).map_err(|error| color_eyre::eyre::eyre!("{error}"))?;
    println!("Trusted: {}", folder.path().display());
    Ok(())
}

pub fn remove(storage: &StateDir, path: Option<&Path>) -> Result<()> {
    let path = resolve_argument(path)?;
    let target = if path.exists() {
        TheodoreConfig::discover(&path).config_root().to_path_buf()
    } else {
        path
    };
    match TrustedFolders::new(storage).remove(&target)? {
        Change::Changed => println!("Removed project trust decision."),
        Change::Unchanged => println!("Project has no stored trust decision."),
    }
    Ok(())
}

pub fn list(storage: &StateDir) -> Result<Vec<String>> {
    Ok(TrustedFolders::new(storage)
        .list()?
        .into_iter()
        .map(|decision| {
            let status = match decision.status {
                TrustStatus::Trusted => "trusted",
                TrustStatus::Rejected => "rejected",
                TrustStatus::Unknown => "unknown",
            };
            format!("{status}\t{}", decision.path.display())
        })
        .collect())
}

fn resolve_argument(path: Option<&Path>) -> Result<PathBuf> {
    match path {
        Some(path) => Ok(path.to_path_buf()),
        None => Ok(env::current_dir()?),
    }
}
