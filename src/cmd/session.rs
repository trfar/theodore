use std::borrow::Cow;
use std::env;
use std::fmt::Write as _;
use std::fs::File;
use std::io::{self, IsTerminal, Read, Write as _};
use std::path::Path;

use color_eyre::Result;
use color_eyre::eyre::{Context, Report, bail, eyre};
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

use agent::Transcript;
use agent::agent::SessionExport;
use agent::session::store_new;
use storage::id::ProjectId;
use storage::paths;
use storage::sessions::{SessionClaim, SessionSummary};
use storage::{StateDir, now_epoch};
use ui::AppSession;

/// Mirrors `AGE_UNITS` in the `sessions` picker plugin.
const AGE_UNITS: [(u64, &str); 6] = [
    (31_536_000, "y"),
    (2_592_000, "mo"),
    (604_800, "w"),
    (86_400, "d"),
    (3_600, "h"),
    (60, "m"),
];
const JUST_NOW: &str = "just now";
const HEADERS: [&str; 4] = ["Session ID", "Title", "Project", "Updated"];
const COLUMN_GAP: &str = "  ";
const RULE: char = '─';
const ELLIPSIS: &str = "…";
const MIN_TITLE_WIDTH: usize = 20;
const MIN_PROJECT_WIDTH: usize = 12;
const PROJECT_COLUMN: usize = 2;
const NO_SESSIONS: &str = "No sessions found";
const NO_SESSIONS_HERE: &str = "No sessions found in this directory (try --global)";
const NEEDS_TTY: &str = "refusing to delete without a terminal to confirm on, pass --force";
const CANCELLED: &str = "Cancelled";
const STDIN_MARKER: &str = "-";
const LIVE_SESSION_NOTICE: &str = "session is open in a running project; exported as last saved";
const INVALID_TRANSCRIPT: &str = "invalid transcript";
const CONTINUE_HINT: &str = "continue with: project -r";
const NOT_FOUND: &str = "not found";

pub fn list(global: bool, json: bool, storage: &StateDir) -> Result<()> {
    let summaries = if global {
        AppSession::list_all(storage)
    } else {
        let cwd = env::current_dir().context("read current directory")?;
        AppSession::list(&cwd.to_string_lossy(), storage)
    }
    .context("list sessions")?;

    if json {
        println!(
            "{}",
            serde_json::to_string(&summaries).context("serialize session summaries")?
        );
        return Ok(());
    }

    if summaries.is_empty() {
        if global {
            println!("{NO_SESSIONS}");
        } else {
            println!("{NO_SESSIONS_HERE}");
        }
        return Ok(());
    }
    let table = render_table(&summaries, now_epoch(), terminal_budget());
    print!("{table}");
    Ok(())
}

pub fn delete(session_id: &str, force: bool, storage: &StateDir) -> Result<()> {
    let id = parse_id(session_id)?;
    if !force && !confirm(id)? {
        println!("{CANCELLED}");
        return Ok(());
    }
    // Refusing to delete a session another project is writing beats unlinking the
    // file it keeps appending to.
    let claim = SessionClaim::acquire(id, storage).context("claim session")?;
    match AppSession::delete(&claim, storage) {
        Ok(()) => println!("Deleted session {id}"),
        Err(e) if e.is_not_found() => bail!("session {session_id} not found"),
        Err(e) => return Err(e).context("delete session"),
    }
    Ok(())
}

pub fn export(session_id: &str, storage: &StateDir) -> Result<()> {
    let id = parse_id(session_id)?;
    let (json, live) = export_json(id, storage)?;
    if live {
        eprintln!("{LIVE_SESSION_NOTICE}");
    }
    writeln!(io::stdout().lock(), "{json}").context("write transcript")
}

pub fn import(file: Option<&Path>, storage: &StateDir) -> Result<()> {
    let cwd = env::current_dir().context("read current directory")?;
    let cwd = cwd.to_string_lossy();
    let id = match file.filter(|path| path != &Path::new(STDIN_MARKER)) {
        Some(path) => {
            let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
            import_from(file, &cwd, storage)?
        }
        None => import_from(io::stdin().lock(), &cwd, storage)?,
    };
    println!("{id}");
    eprintln!("{CONTINUE_HINT} {id}");
    Ok(())
}

fn parse_id(session_id: &str) -> Result<ProjectId> {
    session_id
        .parse()
        .map_err(|e| eyre!("invalid session id {session_id:?}: {e}"))
}

/// Reads without a claim, so it also works for a session a running project
/// holds, and without resolving the model, so it works for one this machine
/// cannot run. The flag says whether that session is held right now.
fn export_json(id: ProjectId, storage: &StateDir) -> Result<(String, bool)> {
    let session = AppSession::read_only(id, storage).map_err(|e| {
        if e.is_not_found() {
            eyre!("session {id} {NOT_FOUND}")
        } else {
            Report::new(e).wrap_err("read session")
        }
    })?;
    let live = SessionClaim::is_held(id, storage);
    let json =
        serde_json::to_string(&SessionExport::stored(session)).context("serialize transcript")?;
    Ok((json, live))
}

fn import_from(mut reader: impl Read, cwd: &str, storage: &StateDir) -> Result<ProjectId> {
    let mut document = String::new();
    reader
        .read_to_string(&mut document)
        .context("read transcript")?;
    let transcript: Transcript = serde_json::from_str(&document).context(INVALID_TRANSCRIPT)?;
    let session = transcript
        .into_session(AppSession::new("", cwd))
        .context(INVALID_TRANSCRIPT)?;
    store_new(session, storage).context("store session")
}

/// A project that already has the session open cannot notice the delete: it holds
/// an open handle, keeps appending to the unlinked file, and loses every turn
/// after that. The `/sessions` picker asks twice for the same reason.
fn confirm(id: ProjectId) -> Result<bool> {
    let stdin = io::stdin();
    if !stdin.is_terminal() {
        bail!(NEEDS_TTY);
    }
    print!("Delete session {id}? [y/N] ");
    io::stdout().flush().context("prompt")?;
    let mut answer = String::new();
    stdin.read_line(&mut answer).context("read answer")?;
    Ok(matches!(answer.trim(), "y" | "Y" | "yes" | "YES"))
}

/// Table budget when writing to a terminal. `terminal_width` answers from the
/// controlling tty even when stdout is redirected, so piped output keeps full
/// titles.
fn terminal_budget() -> Option<usize> {
    std::io::stdout()
        .is_terminal()
        .then(ui::terminal_width)
        .flatten()
        .map(usize::from)
}

fn age(updated_at: u64, now: u64) -> String {
    let secs = now.saturating_sub(updated_at);
    for (unit_secs, suffix) in AGE_UNITS {
        if secs >= unit_secs {
            return format!("{}{} ago", secs / unit_secs, suffix);
        }
    }
    JUST_NOW.to_owned()
}

fn collapse_home(path: &str) -> String {
    match paths::home() {
        Some(home) => collapse_home_with(path, &home.to_string_lossy()),
        None => path.to_owned(),
    }
}

fn collapse_home_with(path: &str, home: &str) -> String {
    path.strip_prefix(home)
        .map(|rest| format!("~{rest}"))
        .unwrap_or_else(|| path.to_owned())
}

fn truncate_end(s: &str, max: usize) -> Cow<'_, str> {
    if s.width() <= max {
        return Cow::Borrowed(s);
    }
    let budget = max.saturating_sub(ELLIPSIS.width());
    let mut used = 0;
    let end = s
        .char_indices()
        .find_map(|(i, c)| {
            used += c.width().unwrap_or(0);
            (used > budget).then_some(i)
        })
        .unwrap_or(s.len());
    Cow::Owned(format!("{}{ELLIPSIS}", &s[..end]))
}

/// Keeps the tail, which is the part of a path that identifies the checkout.
fn truncate_start(s: &str, max: usize) -> Cow<'_, str> {
    if s.width() <= max {
        return Cow::Borrowed(s);
    }
    let budget = max.saturating_sub(ELLIPSIS.width());
    let mut used = 0;
    let start = s
        .char_indices()
        .rev()
        .find_map(|(i, c)| {
            used += c.width().unwrap_or(0);
            (used > budget).then_some(i + c.len_utf8())
        })
        .unwrap_or(0);
    Cow::Owned(format!("{ELLIPSIS}{}", &s[start..]))
}

/// Largest width that fits `allowed` without dropping below `floor`, unless
/// the natural width is already smaller than the floor.
fn fit(natural: usize, allowed: usize, floor: usize) -> usize {
    natural.min(allowed).max(natural.min(floor))
}

fn render_table(summaries: &[SessionSummary], now: u64, budget: Option<usize>) -> String {
    let rows: Vec<[String; 4]> = summaries.iter().map(|s| row_cells(s, now)).collect();
    let mut widths = HEADERS.map(UnicodeWidthStr::width);
    for row in &rows {
        for (w, cell) in widths.iter_mut().zip(row) {
            *w = (*w).max(cell.width());
        }
    }
    let gaps = COLUMN_GAP.len() * (HEADERS.len() - 1);
    if let Some(budget) = budget {
        let rest = budget.saturating_sub(widths[0] + widths[3] + gaps);
        let project = rest.saturating_sub(MIN_TITLE_WIDTH);
        widths[2] = fit(widths[2], project, MIN_PROJECT_WIDTH);
        let title = rest.saturating_sub(widths[2]);
        widths[1] = fit(widths[1], title, MIN_TITLE_WIDTH);
    }

    let total: usize = widths.iter().sum::<usize>() + gaps;
    let mut out = String::new();
    let _ = writeln!(out, "{}", format_row(HEADERS, &widths));
    let _ = writeln!(out, "{}", RULE.to_string().repeat(total));
    for row in &rows {
        let cells = std::array::from_fn(|i| row[i].as_str());
        let _ = writeln!(out, "{}", format_row(cells, &widths));
    }
    out
}

fn row_cells(s: &SessionSummary, now: u64) -> [String; 4] {
    [
        s.id.to_string(),
        s.title.clone(),
        collapse_home(&s.cwd),
        age(s.updated_at, now),
    ]
}

fn format_row(cells: [&str; 4], widths: &[usize; 4]) -> String {
    let mut line = String::new();
    let last = cells.len() - 1;
    for (i, (cell, w)) in cells.iter().zip(widths).enumerate() {
        if i > 0 {
            line.push_str(COLUMN_GAP);
        }
        let cell = if i == PROJECT_COLUMN {
            truncate_start(cell, *w)
        } else {
            truncate_end(cell, *w)
        };
        line.push_str(&cell);
        if i < last {
            for _ in cell.width()..*w {
                line.push(' ');
            }
        }
    }
    line
}
