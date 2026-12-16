//! Not every terminal speaks 24-bit color, and the ones that do not
//! (Terminal.app is the usual suspect) misparse RGB escape sequences and
//! fill the screen with garbage. So before drawing anything we find out
//! whether the terminal really does RGB, and if not, swap every RGB cell
//! for the nearest of the 256 classic xterm colors.
//!
//! Detection follows neovim: first the environment, then terminfo caps,
//! and as a last resort a DECRQSS probe of the live terminal. The probe is
//! what saves us over SSH, where env vars are often stripped.
//! `PROJECT_TRUECOLOR=1` or `=0` overrides everything.

use std::sync::LazyLock;

use ratatui::buffer::Buffer;
use ratatui::style::Color;

#[cfg(any(unix, test))]
use crate::tty_probe::find;

const CUBE_STEPS: [u8; 6] = [0, 95, 135, 175, 215, 255];
const TRUECOLOR_TERM_PROGRAMS: [&str; 7] = [
    "iTerm.app",
    "WezTerm",
    "ghostty",
    "vscode",
    "Hyper",
    "Tabby",
    "rio",
];
const TRUECOLOR_TERMS: [&str; 10] = [
    "kitty",
    "alacritty",
    "wezterm",
    "ghostty",
    "foot",
    "contour",
    "konsole",
    "iterm",
    "mintty",
    "rio",
];
const VTE_TRUECOLOR_VERSION: u32 = 3600;

static TRUECOLOR: LazyLock<bool> = LazyLock::new(detect);

/// Call in raw mode and before the input reader thread spawns: the DECRQSS
/// probe reads replies straight from the tty, and a running reader thread
/// would eat them.
pub(crate) fn init() {
    LazyLock::force(&TRUECOLOR);
}

pub(crate) fn downgrade_if_needed(buf: &mut Buffer) {
    if *TRUECOLOR {
        return;
    }
    for cell in &mut buf.content {
        cell.fg = downgrade(cell.fg);
        cell.bg = downgrade(cell.bg);
        cell.underline_color = downgrade(cell.underline_color);
    }
}

fn detect() -> bool {
    let (supported, source) = match truecolor_from_env(|var| std::env::var(var).ok()) {
        Some(v) => (v, "env"),
        None if terminfo_advertises() => (true, "terminfo"),
        None => (probe::terminal_supports_rgb(), "probe"),
    };
    tracing::info!(supported, source, "truecolor detection");
    supported
}

/// `Some` is a definite answer; `None` means the env does not say, so the
/// caller moves on to terminfo and the live probe.
fn truecolor_from_env(get: impl Fn(&str) -> Option<String>) -> Option<bool> {
    match get("PROJECT_TRUECOLOR").as_deref() {
        Some("1" | "true") => return Some(true),
        Some("0" | "false") => return Some(false),
        Some(other) => tracing::warn!(value = other, "ignoring invalid PROJECT_TRUECOLOR"),
        None => {}
    }
    let has =
        |var, needles: &[&str]| get(var).is_some_and(|v| needles.iter().any(|n| v.contains(n)));
    let advertised = has("COLORTERM", &["truecolor", "24bit"])
        || has("TERM", &["direct", "24bit"])
        || get("TERM").is_some_and(|t| {
            let t = t.to_ascii_lowercase();
            TRUECOLOR_TERMS.iter().any(|n| t.contains(n))
        })
        || get("TERM_PROGRAM").is_some_and(|p| {
            TRUECOLOR_TERM_PROGRAMS
                .iter()
                .any(|n| p.eq_ignore_ascii_case(n))
        })
        || get("KONSOLE_VERSION").is_some()
        || get("VTE_VERSION")
            .is_some_and(|v| v.parse::<u32>().is_ok_and(|v| v >= VTE_TRUECOLOR_VERSION));
    advertised.then_some(true)
}

fn terminfo_advertises() -> bool {
    let Ok(info) = termini::TermInfo::from_env() else {
        return false;
    };
    matches!(info.extended_cap("RGB"), Some(termini::Value::True))
        || matches!(info.extended_cap("Tc"), Some(termini::Value::True))
        || (info.extended_cap("setrgbf").is_some() && info.extended_cap("setrgbb").is_some())
}

/// A terminal that actually applied our RGB background echoes `48:2` (or
/// `48;2`) back in its DECRQSS report; one that ignored it leaves it out.
/// Only the `$r ... ST` payload counts, so interleaved input (mouse
/// reports, pastes) cannot spoof a match.
#[cfg(any(unix, test))]
fn decrqss_reply_supports_rgb(buf: &[u8]) -> bool {
    let Some(start) = find(buf, b"$r") else {
        return false;
    };
    let payload = &buf[start + 2..];
    let payload = find(payload, b"\x1b\\").map_or(payload, |end| &payload[..end]);
    find(payload, b"48:2").is_some() || find(payload, b"48;2").is_some()
}

#[cfg(unix)]
mod probe {
    use super::decrqss_reply_supports_rgb;
    use crate::tty_probe;

    /// Set an RGB background, read it back with DECRQSS, then reset.
    const QUERY: &[u8] = b"\x1b[48;2;1;2;3m\x1bP$qm\x1b\\\x1b[0m";

    pub(super) fn terminal_supports_rgb() -> bool {
        tty_probe::query(QUERY).is_some_and(|buf| decrqss_reply_supports_rgb(&buf))
    }
}

#[cfg(not(unix))]
mod probe {
    /// No tty to poke on non-unix. Windows Terminal does RGB and crossterm
    /// maps colors for the legacy console, so assuming truecolor is safe.
    pub(super) fn terminal_supports_rgb() -> bool {
        true
    }
}

fn downgrade(color: Color) -> Color {
    match color {
        Color::Rgb(r, g, b) => Color::Indexed(nearest_indexed(r, g, b)),
        c => c,
    }
}

fn nearest_indexed(r: u8, g: u8, b: u8) -> u8 {
    let step = |c: u8| match c {
        0..=47 => 0usize,
        48..=114 => 1,
        _ => (c as usize - 35) / 40,
    };
    let (ri, gi, bi) = (step(r), step(g), step(b));
    let sq = |a: u8, b: u8| (i32::from(a) - i32::from(b)).pow(2);
    let dist = |cr, cg, cb| sq(cr, r) + sq(cg, g) + sq(cb, b);
    let cube_dist = dist(CUBE_STEPS[ri], CUBE_STEPS[gi], CUBE_STEPS[bi]);
    let avg = (u32::from(r) + u32::from(g) + u32::from(b)) / 3;
    let gray_idx = (avg.saturating_sub(3) / 10).min(23) as u8;
    let gray = 8 + 10 * gray_idx;
    if dist(gray, gray, gray) < cube_dist {
        232 + gray_idx
    } else {
        (16 + 36 * ri + 6 * gi + bi) as u8
    }
}
