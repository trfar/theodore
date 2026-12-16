use shell_words::split;
use std::env;
use std::io::{Write, stdout};
use std::panic;
use std::path::Path;
use std::process::Stdio;
use std::sync::LazyLock;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use color_eyre::Result;
use crossterm::Command;
use crossterm::ExecutableCommand;
use crossterm::clipboard::CopyToClipboard;
use crossterm::cursor::{SetCursorStyle, Show};
use crossterm::event::{
    DisableBracketedPaste, DisableMouseCapture, EnableBracketedPaste, EnableMouseCapture,
    KeyboardEnhancementFlags, PopKeyboardEnhancementFlags, PushKeyboardEnhancementFlags,
};
#[cfg(not(windows))]
use crossterm::event::{DisableFocusChange, EnableFocusChange};
use crossterm::terminal::{
    self, EndSynchronizedUpdate, EnterAlternateScreen, LeaveAlternateScreen,
};
use config::NotificationMethod;
use lua::{CursorShape, CursorStyle};
use ratatui_image::picker::ProtocolType;
use tokio::process::Command as ProcessCommand;
use tokio::time::timeout;

const FALLBACK_NOTIFICATION_MESSAGE: &str = "Project needs attention";
const NOTIFICATION_TITLE: &str = "Project";
const BELL_SEQUENCE: &str = "\u{7}";
/// XTPUSHTITLE saves whatever title the shell left on the window, so the
/// matching XTPOPTITLE on exit or suspend hands it back and no plugin
/// title outlives the session. Terminals without a title stack ignore both.
const PUSH_WINDOW_TITLE_SEQUENCE: &str = "\u{1b}[22;2t";
const POP_WINDOW_TITLE_SEQUENCE: &str = "\u{1b}[23;2t";
/// Raw mode is already on when the tmux query runs, so a wedged tmux server
/// must not be able to hang startup with Ctrl-C disabled.
const TMUX_QUERY_TIMEOUT: Duration = Duration::from_millis(500);
const PROGRAM_STATUS_APP: &str = "project";
const PROGRAM_STATUS_TITLE_MAX_BYTES: usize = 192;
const PROGRAM_STATUS_MSG_MAX_BYTES: usize = 2048;
const PROGRAM_STATUS_CLEAR: &str = "state=clear";
const PROGRAM_STATUS_ID_MAX_LEN: usize = 32;
const PROGRAM_STATUS_ID_PUNCTUATION: &str = "_.+-";
const TMUX_PANE_VAR: &str = "TMUX_PANE";
const SCREEN_WINDOW_VAR: &str = "WINDOW";
const HERDR_TERM_PROGRAM: &str = "herdr";

static CAPS: LazyLock<TerminalCaps> = LazyLock::new(|| {
    TerminalCaps::from_env(|key| env::var_os(key).map(|value| value.to_string_lossy().into()))
});

pub(crate) struct TerminalGuard;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TerminalMux {
    Zellij,
    Tmux,
    Screen,
    Herdr,
    None,
}

/// Herdr forwards OSC 52 to the client you sit at, even over SSH, and that
/// client skips a write the native clipboard already made. So both go out
/// there: the native write covers a client without wl-copy, xclip or xsel on
/// a terminal that ignores OSC 52.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ClipboardRoute {
    NativeElseOsc52,
    NativeAndOsc52,
}

/// What the terminal Project writes to can do, read once from the environment.
/// A multiplexer is that terminal, so its entry wins over the one it runs in.
pub(crate) struct TerminalCaps {
    mux: TerminalMux,
    pub(crate) image_protocol: Option<ProtocolType>,
    pub(crate) clipboard: ClipboardRoute,
}

#[derive(Default)]
struct TerminalEnvironment<'a> {
    term_program: Option<&'a str>,
    wezterm: bool,
    iterm: bool,
    kitty: bool,
    term: Option<&'a str>,
}

struct TmuxClient {
    term_type: String,
    term_name: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ResolvedNotifier {
    Osc9,
    Bell,
    Notify,
}

pub(crate) struct TerminalNotifier {
    notifier: ResolvedNotifier,
    mux: TerminalMux,
}

impl TerminalNotifier {
    pub(crate) async fn new(configured: NotificationMethod) -> Option<Self> {
        let notifier = resolve_notifier(configured, detect_osc9_support).await?;
        Some(Self {
            notifier,
            mux: caps().mux,
        })
    }

    pub(crate) fn notifier(&self) -> ResolvedNotifier {
        self.notifier
    }

    pub(crate) fn notify(&self, message: &str, reason: &str) -> std::io::Result<()> {
        if matches!(self.notifier, ResolvedNotifier::Notify) {
            desktop_notification(message, reason);
            return Ok(());
        }
        write_sequence(&notification_sequence(self.notifier, self.mux, message))
    }
}

async fn detect_osc9_support() -> bool {
    let term_program = env::var("TERM_PROGRAM").ok();
    let term = env::var("TERM").ok();
    let env = TerminalEnvironment {
        term_program: term_program.as_deref(),
        wezterm: env::var_os("WEZTERM_VERSION").is_some(),
        iterm: env::var_os("ITERM_SESSION_ID").is_some()
            || env::var_os("ITERM_PROFILE").is_some()
            || env::var_os("ITERM_PROFILE_NAME").is_some(),
        kitty: env::var_os("KITTY_WINDOW_ID").is_some(),
        term: term.as_deref(),
    };
    let tmux = match env.term_program {
        Some(value) if normalize_terminal_id(value) == "tmux" => query_tmux_client().await,
        _ => None,
    };
    auto_supports_osc9(&env, tmux.as_ref())
}

fn normalize_terminal_id(value: &str) -> String {
    value
        .trim()
        .chars()
        .filter(|c| !matches!(c, ' ' | '-' | '_' | '.'))
        .collect::<String>()
        .to_ascii_lowercase()
}

fn supports_osc9(value: &str) -> bool {
    matches!(
        normalize_terminal_id(value).as_str(),
        "ghostty"
            | "iterm"
            | "iterm2"
            | "itermapp"
            | "kitty"
            | "warp"
            | "warpterminal"
            | "wezterm"
            | "xtermghostty"
            | "xtermkitty"
    )
}

async fn resolve_notifier(
    configured: NotificationMethod,
    auto_supports_osc9: impl AsyncFnOnce() -> bool,
) -> Option<ResolvedNotifier> {
    match configured {
        NotificationMethod::Off => None,
        NotificationMethod::Osc9 => Some(ResolvedNotifier::Osc9),
        NotificationMethod::Bell => Some(ResolvedNotifier::Bell),
        NotificationMethod::Auto => Some(if auto_supports_osc9().await {
            ResolvedNotifier::Osc9
        } else {
            ResolvedNotifier::Bell
        }),
        NotificationMethod::Notify => Some(ResolvedNotifier::Notify),
    }
}

fn auto_supports_osc9(env: &TerminalEnvironment<'_>, tmux: Option<&TmuxClient>) -> bool {
    if let Some(term_program) = env.term_program.filter(|value| !value.trim().is_empty()) {
        if normalize_terminal_id(term_program) == "tmux" {
            return tmux.is_some_and(|client| {
                client
                    .term_type
                    .split_whitespace()
                    .next()
                    .is_some_and(supports_osc9)
                    || supports_osc9(&client.term_name)
            });
        }
        return supports_osc9(term_program);
    }
    env.wezterm || env.iterm || env.kitty || env.term.is_some_and(supports_osc9)
}

async fn query_tmux_client() -> Option<TmuxClient> {
    let child = ProcessCommand::new("tmux")
        .args([
            "display-message",
            "-p",
            "#{client_termtype}\t#{client_termname}",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .spawn()
        .ok()?;
    let output = timeout(TMUX_QUERY_TIMEOUT, child.wait_with_output())
        .await
        .ok()?
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let output = String::from_utf8(output.stdout).ok()?;
    let (term_type, term_name) = output.trim_end().split_once('\t')?;
    Some(TmuxClient {
        term_type: term_type.into(),
        term_name: term_name.into(),
    })
}

fn sanitize_notification_message(message: &str) -> String {
    let sanitized = visible_text(message);
    if sanitized.is_empty() {
        FALLBACK_NOTIFICATION_MESSAGE.into()
    } else {
        sanitized
    }
}

/// Control bytes would terminate the OSC payload early or inject new
/// sequences; whitespace runs collapse so spinner frames stay tidy.
fn visible_text(text: &str) -> String {
    text.split(|c: char| c.is_whitespace() || c.is_control())
        .filter(|part| !part.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

/// OSC 2 sets the window title only; OSC 0 would stomp the icon name too.
fn window_title_sequence(mux: TerminalMux, title: &str) -> String {
    mux.wrap_for_mux(format!("\u{1b}]2;{}\u{7}", visible_text(title)))
}

pub(crate) fn set_window_title(title: &str) -> std::io::Result<()> {
    write_sequence(&window_title_sequence(caps().mux, title))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ProgramState {
    Idle,
    Working,
    Blocked(BlockedKind),
    Done,
    Error,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BlockedKind {
    Permission,
    Question,
    Auth,
}

impl ProgramState {
    fn fields(self) -> &'static str {
        match self {
            Self::Idle => "state=idle",
            Self::Working => "state=working",
            Self::Blocked(BlockedKind::Permission) => "state=blocked:kind=permission",
            Self::Blocked(BlockedKind::Question) => "state=blocked:kind=question",
            Self::Blocked(BlockedKind::Auth) => "state=blocked:kind=auth",
            Self::Done => "state=done",
            Self::Error => "state=error",
        }
    }
}

struct ProgramStatusReport {
    state: ProgramState,
    title: String,
    msg: Option<String>,
}

pub(crate) struct ProgramStatusReporter {
    mux: TerminalMux,
    id: Option<String>,
    last: Option<ProgramStatusReport>,
}

impl ProgramStatusReporter {
    pub(crate) fn new() -> Self {
        let mux = caps().mux;
        Self {
            mux,
            id: program_status_id(mux, |key| env::var(key).ok()),
            last: None,
        }
    }

    pub(crate) fn report(
        &mut self,
        state: ProgramState,
        title: &str,
        msg: Option<&str>,
    ) -> std::io::Result<()> {
        if self.last.as_ref().is_some_and(|last| {
            last.state == state && last.title == title && last.msg.as_deref() == msg
        }) {
            return Ok(());
        }
        let body = program_status_body(self.id.as_deref(), state, title, msg);
        write_sequence(&self.mux.wrap_for_mux(program_status_osc(&body)))?;
        self.last = Some(ProgramStatusReport {
            state,
            title: title.to_owned(),
            msg: msg.map(str::to_owned),
        });
        Ok(())
    }

    pub(crate) fn clear(&mut self) -> std::io::Result<()> {
        self.last = None;
        let body = program_status_clear_body(self.id.as_deref());
        write_sequence(&self.mux.wrap_for_mux(program_status_osc(&body)))
    }
}

fn program_status_id(mux: TerminalMux, var: impl Fn(&str) -> Option<String>) -> Option<String> {
    let raw = match mux {
        TerminalMux::Tmux => var(TMUX_PANE_VAR)?,
        TerminalMux::Screen => var(SCREEN_WINDOW_VAR)?,
        TerminalMux::Zellij | TerminalMux::Herdr | TerminalMux::None => return None,
    };
    let id = raw.trim_start_matches('%');
    let valid = !id.is_empty()
        && id.len() <= PROGRAM_STATUS_ID_MAX_LEN
        && id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || PROGRAM_STATUS_ID_PUNCTUATION.contains(c));
    valid.then(|| id.to_owned())
}

fn program_status_osc(body: &str) -> String {
    format!("\u{1b}]7501;{body}\u{7}")
}

fn program_status_clear_body(id: Option<&str>) -> String {
    let mut body = PROGRAM_STATUS_CLEAR.to_owned();
    push_program_status_id(&mut body, id);
    body
}

fn program_status_body(
    id: Option<&str>,
    state: ProgramState,
    title: &str,
    msg: Option<&str>,
) -> String {
    let mut body = state.fields().to_owned();
    push_program_status_id(&mut body, id);
    body.push_str(":app=");
    body.push_str(PROGRAM_STATUS_APP);
    push_program_status_text(&mut body, "title", title, PROGRAM_STATUS_TITLE_MAX_BYTES);
    if let Some(msg) = msg {
        push_program_status_text(&mut body, "msg", msg, PROGRAM_STATUS_MSG_MAX_BYTES);
    }
    body
}

fn push_program_status_id(body: &mut String, id: Option<&str>) {
    if let Some(id) = id {
        body.push_str(":id=");
        body.push_str(id);
    }
}

fn push_program_status_text(body: &mut String, key: &str, text: &str, max_bytes: usize) {
    let text = visible_text(text);
    let text = &text[..text.floor_char_boundary(max_bytes)];
    if text.is_empty() {
        return;
    }
    body.push(':');
    body.push_str(key);
    body.push('=');
    STANDARD.encode_string(text, body);
}

fn write_mux_sequence(sequence: &str) {
    let _ = write_sequence(&caps().mux.wrap_for_mux(sequence.into()));
}

fn write_sequence(sequence: &str) -> std::io::Result<()> {
    let mut stdout = stdout().lock();
    stdout
        .write_all(sequence.as_bytes())
        .and_then(|()| stdout.flush())
}

fn notification_sequence(notifier: ResolvedNotifier, mux: TerminalMux, message: &str) -> String {
    match notifier {
        ResolvedNotifier::Osc9 => {
            let message = sanitize_notification_message(message);
            mux.wrap_for_mux(format!("\u{1b}]9;{message}\u{7}"))
        }
        ResolvedNotifier::Bell => BELL_SEQUENCE.to_string(),
        ResolvedNotifier::Notify => {
            unreachable!("desktop notifications are sent in TerminalNotifier::notify")
        }
    }
}

fn desktop_notification(message: &str, reason: &str) {
    let message = sanitize_notification_message(message);
    let reason = reason.to_string();

    std::thread::spawn(move || {
        if let Err(error) = notify_rust::Notification::new()
            .appname(NOTIFICATION_TITLE)
            .summary(&reason)
            .body(&message)
            .show()
        {
            tracing::warn!(%error, "desktop notification failed");
        }
    });
}

pub(crate) fn caps() -> &'static TerminalCaps {
    &CAPS
}

impl TerminalCaps {
    /// tmux, GNU screen and Zellij pass no graphics through, so images there
    /// would paint escape bytes. Herdr draws kitty images placed with unicode
    /// placeholders, which is what ratatui-image sends, and leaves the cells
    /// blank on an outer terminal without graphics.
    fn from_env(get: impl Fn(&str) -> Option<String>) -> Self {
        let mux = TerminalMux::from_env(&get);
        let (image_protocol, clipboard) = match mux {
            TerminalMux::Zellij | TerminalMux::Tmux | TerminalMux::Screen => {
                (None, ClipboardRoute::NativeElseOsc52)
            }
            TerminalMux::Herdr => (Some(ProtocolType::Kitty), ClipboardRoute::NativeAndOsc52),
            TerminalMux::None => (outer_image_protocol(&get), ClipboardRoute::NativeElseOsc52),
        };
        Self {
            mux,
            image_protocol,
            clipboard,
        }
    }
}

/// An allowlist rather than trusting what the terminal advertises: one that
/// claims graphics it does not have paints escape bytes all over the UI. When
/// the guess is wrong anyway, `ui.inline_images = false` is the way out. An
/// unrecognized `TERM_PROGRAM` (some shell configs set it) falls through to
/// `TERM`, which kitty sets itself and forwards over ssh.
fn outer_image_protocol(get: impl Fn(&str) -> Option<String>) -> Option<ProtocolType> {
    match get("TERM_PROGRAM").as_deref() {
        Some("ghostty" | "kitty") => return Some(ProtocolType::Kitty),
        Some("iTerm.app" | "WezTerm") => return Some(ProtocolType::Iterm2),
        _ => {}
    }
    match get("TERM").as_deref() {
        Some("xterm-kitty" | "xterm-ghostty") => Some(ProtocolType::Kitty),
        _ => None,
    }
}

impl TerminalMux {
    /// Herdr scrubs ZELLIJ, TMUX and STY from its panes, so any of them seen
    /// here belongs to a multiplexer started inside herdr, the one we talk to.
    fn from_env(get: impl Fn(&str) -> Option<String>) -> Self {
        if get("ZELLIJ").is_some() {
            Self::Zellij
        } else if get("TMUX").is_some() {
            Self::Tmux
        } else if get("STY").is_some() {
            Self::Screen
        } else if get("TERM_PROGRAM").as_deref() == Some(HERDR_TERM_PROGRAM) {
            Self::Herdr
        } else {
            Self::None
        }
    }

    // tmux and screen need DCS-passthrough with every internal ESC doubled.
    // Without doubling, the `ESC \` in an OSC52 ST terminator would close
    // the DCS wrapper early and truncate the payload.
    // Zellij intercepts OSC52 natively, so we just emit the raw sequence.
    fn wrap_for_mux(&self, sequence: String) -> String {
        match self {
            Self::Zellij | Self::Herdr | Self::None => sequence,
            Self::Tmux | Self::Screen => {
                let escaped = sequence.replace('\u{1b}', "\u{1b}\u{1b}");
                let prefix = if matches!(self, Self::Tmux) {
                    "Ptmux;"
                } else {
                    "P"
                };
                format!("\u{1b}P{prefix}{escaped}\u{1b}\\")
            }
        }
    }
}

impl TerminalGuard {
    pub(crate) fn init(max_log_bytes: u64) -> Result<(Self, ratatui::DefaultTerminal)> {
        let terminal = ratatui::init();
        // Runs before the restore hook ratatui::init just chained, so its
        // errors and the panic message reach the screen.
        let restore_hook = panic::take_hook();
        panic::set_hook(Box::new(move |info| {
            stderr::unmute();
            restore_hook(info);
        }));
        write_mux_sequence(PUSH_WINDOW_TITLE_SEQUENCE);
        stdout().execute(EnableBracketedPaste)?;
        stdout().execute(EnableMouseCapture)?;
        enable_focus_change();
        push_keyboard_enhancement();
        stderr::mute(max_log_bytes);
        Ok((Self, terminal))
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        let started = Instant::now();
        pop_terminal_modes();
        stderr::unmute();
        ratatui::restore();
        tracing::info!(
            elapsed_ms = started.elapsed().as_millis() as u64,
            "terminal restored"
        );
    }
}

/// A job control shell gives each job its own process group. Left in the
/// session leader's group, like when a terminal runs project as its command,
/// nobody is there to resume us, so the kernel just drops the stop.
#[cfg(unix)]
pub(crate) fn can_suspend() -> bool {
    use rustix::process::{getpgrp, getsid};
    getsid(None).is_ok_and(|session| session != getpgrp())
}

#[cfg(not(unix))]
pub(crate) fn can_suspend() -> bool {
    true
}

pub(crate) fn suspend(terminal: &mut ratatui::DefaultTerminal) {
    teardown();
    #[cfg(unix)]
    {
        use rustix::process::{Signal, getpid, kill_process};
        let _ = kill_process(getpid(), Signal::TSTP);
    }
    resume(terminal);
}

pub(crate) fn teardown() {
    pop_terminal_modes();
    terminal::disable_raw_mode().ok();
    stdout().execute(LeaveAlternateScreen).ok();
    stdout().flush().ok();
}

/// Set once a shape was sent. xterm takes the reset for a blinking block, so
/// a terminal nobody changed the shape of must not be sent one on exit.
static CURSOR_STYLED: AtomicBool = AtomicBool::new(false);

/// Called where a shape is queued, not where one is picked, since a hidden
/// cursor is sent none.
pub(crate) fn mark_cursor_styled() {
    CURSOR_STYLED.store(true, Ordering::Relaxed);
}

pub(crate) fn cursor_style(style: CursorStyle) -> SetCursorStyle {
    match (style.shape, style.blink) {
        (CursorShape::Default, _) => SetCursorStyle::DefaultUserShape,
        (CursorShape::Block, false) => SetCursorStyle::SteadyBlock,
        (CursorShape::Block, true) => SetCursorStyle::BlinkingBlock,
        (CursorShape::Bar, false) => SetCursorStyle::SteadyBar,
        (CursorShape::Bar, true) => SetCursorStyle::BlinkingBar,
        (CursorShape::Underline, false) => SetCursorStyle::SteadyUnderScore,
        (CursorShape::Underline, true) => SetCursorStyle::BlinkingUnderScore,
    }
}

fn pop_terminal_modes() {
    write_mux_sequence(POP_WINDOW_TITLE_SEQUENCE);
    // An error or panic mid-frame leaves the synchronized update open, and the
    // terminal would hold its output until its own timeout.
    stdout().execute(EndSynchronizedUpdate).ok();
    if CURSOR_STYLED.load(Ordering::Relaxed) {
        stdout().execute(SetCursorStyle::DefaultUserShape).ok();
    }
    stdout().execute(Show).ok();
    stdout().execute(PopKeyboardEnhancementFlags).ok();
    disable_focus_change();
    stdout().execute(DisableMouseCapture).ok();
    stdout().execute(DisableBracketedPaste).ok();
}

pub(crate) fn resume(terminal: &mut ratatui::DefaultTerminal) {
    crate::terminal_image::invalidate();
    write_mux_sequence(PUSH_WINDOW_TITLE_SEQUENCE);
    stdout().execute(EnterAlternateScreen).ok();
    stdout().execute(EnableBracketedPaste).ok();
    stdout().execute(EnableMouseCapture).ok();
    enable_focus_change();
    terminal::enable_raw_mode().ok();
    push_keyboard_enhancement();
    let _ = terminal.clear();
}

#[cfg(not(windows))]
fn enable_focus_change() {
    stdout().execute(EnableFocusChange).ok();
}

#[cfg(windows)]
fn enable_focus_change() {}

#[cfg(not(windows))]
fn disable_focus_change() {
    stdout().execute(DisableFocusChange).ok();
}

#[cfg(windows)]
fn disable_focus_change() {}

/// Once a memory pressure event wakes it up, macOS libmalloc prints
/// "MallocStackLogging: can't turn off malloc stack logging" inside every
/// fork(), while the child's fd 2 is still our terminal, so the line lands
/// right on top of the TUI. Our spawns fork because they need setsid, which
/// only the fork path gives on stable Rust. So for the TUI's whole life fd 2
/// writes to a file in the logs dir, where a fatal error still leaves a trace.
/// It gets the terminal back on exit and panic, and the editor is handed
/// the terminal directly, so the agent's forks stay out of it too. A redirected
/// stderr was asked for and is left alone.
///
/// Built on every unix so Linux CI checks it, but muting only on macOS, the
/// one place with noise to hide.
#[cfg(unix)]
mod stderr {
    use std::fs::File;
    use std::io::{IsTerminal, stderr};
    use std::os::fd::{AsFd, OwnedFd};
    use std::process::Stdio;
    use std::sync::OnceLock;

    use storage::log::open_stderr_log;
    use storage::paths::logs_dir;
    use rustix::stdio::dup2_stderr;

    struct Fds {
        terminal: OwnedFd,
        log: File,
    }

    static FDS: OnceLock<Option<Fds>> = OnceLock::new();

    fn open(max_log_bytes: u64) -> Option<Fds> {
        if !cfg!(target_os = "macos") || !stderr().is_terminal() {
            return None;
        }
        let dir = logs_dir().ok()?;
        let log = open_stderr_log(&dir, max_log_bytes)
            .inspect_err(|error| {
                tracing::warn!(
                    dir = %dir.display(),
                    %error,
                    "cannot open stderr.log, fork noise can reach the TUI"
                );
            })
            .ok()?;
        let terminal = stderr().as_fd().try_clone_to_owned().ok()?;
        Some(Fds { terminal, log })
    }

    pub(super) fn mute(max_log_bytes: u64) {
        if let Some(fds) = FDS.get_or_init(|| open(max_log_bytes)) {
            let _ = dup2_stderr(&fds.log);
        }
    }

    pub(super) fn unmute() {
        if let Some(Some(fds)) = FDS.get() {
            let _ = dup2_stderr(&fds.terminal);
        }
    }

    pub(super) fn terminal() -> Stdio {
        match FDS.get() {
            Some(Some(fds)) => fds
                .terminal
                .try_clone()
                .map_or_else(|_| Stdio::inherit(), Stdio::from),
            _ => Stdio::inherit(),
        }
    }
}

#[cfg(not(unix))]
mod stderr {
    use std::process::Stdio;

    pub(super) fn mute(_max_log_bytes: u64) {}
    pub(super) fn unmute() {}
    pub(super) fn terminal() -> Stdio {
        Stdio::inherit()
    }
}

fn push_keyboard_enhancement() {
    if let Err(e) = stdout().execute(PushKeyboardEnhancementFlags(
        KeyboardEnhancementFlags::DISAMBIGUATE_ESCAPE_CODES,
    )) {
        tracing::warn!(error = %e, "failed to enable keyboard enhancement (Kitty protocol)");
    }
}

pub(crate) fn edit_temp_content(
    content: &str,
    terminal: &mut ratatui::DefaultTerminal,
) -> Result<String, String> {
    let tmp = tempfile::Builder::new()
        .prefix("project-input-")
        .suffix(".md")
        .tempfile()
        .map_err(|e| format!("Failed to create temp file: {e}"))?;

    std::fs::write(tmp.path(), content).map_err(|e| format!("Failed to write temp file: {e}"))?;

    open_in_editor(tmp.path(), terminal)?;

    std::fs::read_to_string(tmp.path()).map_err(|e| format!("Failed to read edited content: {e}"))
}

pub(crate) fn open_in_editor(
    path: &Path,
    terminal: &mut ratatui::DefaultTerminal,
) -> Result<i32, String> {
    let editor = env::var("VISUAL")
        .or_else(|_| env::var("EDITOR"))
        .map_err(|_| "Set $VISUAL or $EDITOR to open files".to_string())?;

    let args = split(&editor).map_err(|e| format!("Failed to parse $VISUAL or $EDITOR: {e}"))?;

    if args.is_empty() {
        return Err("Empty $VISUAL or $EDITOR".to_string());
    }

    teardown();

    let result = std::process::Command::new(&args[0])
        .args(&args[1..])
        .arg(path)
        .stdin(std::process::Stdio::inherit())
        .stdout(std::process::Stdio::inherit())
        .stderr(stderr::terminal())
        .status();

    resume(terminal);

    match result {
        Ok(status) => Ok(status.code().unwrap_or(-1)),
        Err(e) => Err(format!(
            "Failed to open {editor}: {e} - set $VISUAL or $EDITOR"
        )),
    }
}

/// Hands the terminal to an external program until it exits, the way
/// [`open_in_editor`] does for `$EDITOR`. The TUI is torn down, the program
/// inherits the tty, and the terminal is restored when it exits. Background
/// agent work keeps running meanwhile: it lives on the runtime's workers, not
/// this thread, so only the UI and event handling pause.
///
/// Returns the program's exit code, or an error when it could not start.
pub(crate) fn run_external(
    cmd: &[String],
    cwd: Option<&Path>,
    terminal: &mut ratatui::DefaultTerminal,
) -> Result<i32, String> {
    let Some(program) = cmd.first() else {
        return Err("Empty command".to_string());
    };

    teardown();

    let mut command = std::process::Command::new(program);
    command
        .args(&cmd[1..])
        .stdin(Stdio::inherit())
        .stdout(Stdio::inherit())
        .stderr(stderr::terminal());
    if let Some(dir) = cwd {
        command.current_dir(dir);
    }
    let result = command.status();

    resume(terminal);

    match result {
        Ok(status) => Ok(status.code().unwrap_or(-1)),
        Err(e) => Err(format!("Failed to run {program}: {e}")),
    }
}

pub(crate) fn copy_to_clipboard(text: &str) -> Result<(), String> {
    let mut sequence = String::new();
    CopyToClipboard::to_clipboard_from(text)
        .write_ansi(&mut sequence)
        .map_err(|e| e.to_string())?;
    let sequence = caps().mux.wrap_for_mux(sequence);
    write_sequence(&sequence).map_err(|e| e.to_string())
}
