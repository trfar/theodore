use std::borrow::Cow;
use std::collections::VecDeque;
use std::env;
use std::path::Path;
use std::sync::mpsc::{Receiver, sync_channel};
use std::time::{Duration, Instant};

use super::{RetryInfo, Status};

use crate::animation::spinner_frame;
use crate::theme;

use providers::format_tokens;
use notify::{Config, Error, Event, EventKindMask, RecommendedWatcher, RecursiveMode, Watcher};
use ratatui::Frame;
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::Style;
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;
use tracing::warn;
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

use crate::repaint::{Cadence, Dirty};

const TRUNCATE_PREFIX: &str = "..";
const CWD_MODEL_SEPARATOR: &str = "  ";
const FAST_LABEL: &str = " [fast]";
const RESTRICTED_LABEL: &str = " [restricted]";
const YOLO_LABEL: &str = " [Yolo]";
const YOLO_DIM_FACTOR: f32 = 0.15;
const LOCKDOWN_LABEL: &str = " [Lockdown]";

pub struct UsageStats {
    pub context_size: u32,
    pub context_window: u32,
}

/// Everything on the bar that moves with the clock. The view draws from it and
/// the cadence asks for frames from it, so a spinner can't freeze and an idle
/// bar can't keep painting.
pub struct Motion<'a> {
    pub working: bool,
    pub restoring: bool,
    pub retry: Option<&'a RetryInfo>,
}

pub struct StatusBarContext<'a> {
    pub status: &'a Status,
    pub motion: Motion<'a>,
    pub mode_label: Cow<'static, str>,
    pub mode_style: Style,
    pub model_id: &'a str,
    pub stats: UsageStats,
    pub auto_scroll: bool,
    pub chat_name: Option<&'a str>,
    pub thinking_label: Option<Cow<'static, str>>,
    pub fast: bool,
    /// The folder has a trust question nobody answered with a yes. Sourced from
    /// the question, not from `!is_trusted()`, which is true in every folder
    /// with no `.project` at all.
    pub restricted: bool,
    pub yolo: bool,
    /// Lockdown: the model is cut off from the network. Full error red, not
    /// dimmed like yolo, because it is a hard restriction, not a convenience.
    pub lockdown: bool,
    pub plugin_segments: Vec<(String, String)>,
}

pub struct StatusBar {
    flash: Option<(String, Instant)>,
    /// Messages waiting for the line, oldest first.
    queued: VecDeque<String>,
    started_at: Instant,
    cwd_branch: String,
    pub flash_duration: Duration,
    branch_update_rx: Option<Receiver<()>>,
    /// Nobody reads this. It is here so it dies with the bar, and dropping it
    /// stops notify's event thread and closes the inotify fd. Every session
    /// builds its own bar, so a watcher that outlives it leaks a thread.
    _branch_watcher: Option<RecommendedWatcher>,
}

impl StatusBar {
    pub fn new(flash_duration: Duration) -> Self {
        let (branch_update_rx, branch_watcher) = watch_branch().unzip();
        Self {
            flash: None,
            queued: VecDeque::new(),
            started_at: Instant::now(),
            cwd_branch: cwd_branch_label(),
            flash_duration,
            branch_update_rx,
            _branch_watcher: branch_watcher,
        }
    }

    /// Shows {msg} now, replacing whatever was showing. It answers something
    /// the user just did, and they want the latest state, not the one before.
    pub fn flash(&mut self, msg: String) {
        self.flash = Some((msg, Instant::now()));
    }

    /// Shows {msg} once the line is free, behind anything already waiting.
    /// Startup warnings come in a batch, and [`Self::flash`] would keep only
    /// the last of them.
    pub fn queue_flash(&mut self, msg: String) {
        if self.flash.is_some() {
            self.queued.push_back(msg);
            return;
        }
        self.flash = Some((msg, Instant::now()));
    }

    pub fn refresh_cwd(&mut self) {
        self.cwd_branch = cwd_branch_label();
        (self.branch_update_rx, self._branch_watcher) = watch_branch().unzip();
    }

    pub fn poll_branch_update(&mut self) -> Dirty {
        let Some(rx) = &self.branch_update_rx else {
            return Dirty::NO;
        };
        if rx.try_iter().next().is_none() {
            return Dirty::NO;
        }
        let branch = cwd_branch_label();
        let changed = branch != self.cwd_branch;
        self.cwd_branch = branch;
        Dirty::from(changed)
    }

    /// Takes down what is showing and hands the line to the next waiting
    /// message. The queue is kept on purpose: a turn ending makes a hint like
    /// "press esc again" stale, but not a startup warning nobody read yet.
    pub fn clear_flash(&mut self) {
        self.show_next();
    }

    pub fn clear_expired_hint(&mut self) -> Dirty {
        if self
            .flash
            .as_ref()
            .is_none_or(|(_, t)| t.elapsed() < self.flash_duration)
        {
            return Dirty::NO;
        }
        self.show_next();
        Dirty::YES
    }

    /// The one way a message leaves the line, so none can leave it without
    /// handing it to the next.
    fn show_next(&mut self) {
        self.flash = self.queued.pop_front().map(|msg| (msg, Instant::now()));
    }

    /// A queue claims frames too. Startup fills it and then the UI sits idle,
    /// so without frames the next message would never get its turn.
    pub fn cadence(&self, motion: &Motion) -> Cadence {
        Cadence::when(
            motion.working || motion.restoring || motion.retry.is_some() || !self.queued.is_empty(),
            Cadence::SPINNER,
        )
    }

    pub fn view(&self, frame: &mut Frame, area: Rect, ctx: &StatusBarContext) {
        let mut left_spans = Vec::new();

        if ctx.motion.working {
            let ch = spinner_frame(self.started_at.elapsed().as_millis());
            left_spans.push(Span::styled(format!(" {ch}"), theme::current().spinner));
        }

        if ctx.motion.restoring {
            let ch = spinner_frame(self.started_at.elapsed().as_millis());
            left_spans.push(Span::styled(
                format!(" {ch}"),
                theme::current().status_notice,
            ));
        }

        left_spans.push(Span::styled(format!(" {}", ctx.mode_label), ctx.mode_style));

        if let Some(name) = ctx.chat_name {
            left_spans.push(Span::styled(
                format!(" [{name}]"),
                theme::current().status_dim,
            ));
        }

        if ctx.yolo {
            left_spans.push(Span::styled(
                YOLO_LABEL,
                theme::dim_style(theme::current().error, YOLO_DIM_FACTOR),
            ));
        }

        if ctx.lockdown {
            left_spans.push(Span::styled(LOCKDOWN_LABEL, theme::current().error));
        }

        if !ctx.auto_scroll {
            left_spans.push(Span::styled(
                " auto-scroll paused",
                theme::current().status_dim,
            ));
        }

        if let Some(retry) = ctx.motion.retry {
            left_spans.push(Span::styled(
                format!(" {}", retry.message),
                theme::current().status_retry_error,
            ));
            // A fresh API key, or a smaller ask, waits for nothing. With no
            // countdown to run, a frozen "in 0s" would only look stuck, so the
            // banner just stands until the next attempt says something.
            let secs = retry
                .deadline
                .saturating_duration_since(Instant::now())
                .as_secs();
            let countdown = if secs > 0 {
                format!(" in {secs}s")
            } else {
                String::new()
            };
            left_spans.push(Span::styled(
                format!(" · retrying{countdown} (#{})", retry.attempt),
                theme::current().status_retry_info,
            ));
        }

        let mut right_spans = Vec::new();

        // A flash answers what the user just did, while the path and the
        // model sit there all day. So they shrink to make room for it, one
        // space away, or a cut path reads like the end of the message.
        let flash_span = self
            .flash
            .as_ref()
            .map(|(msg, _)| Span::styled(format!(" {msg} "), theme::current().status_notice));

        // An error takes the whole bar over.
        match ctx.status {
            Status::Error { message: e, .. } => {
                left_spans.push(Span::styled(format!(" {e}"), theme::current().error));
            }
            _ => {
                let pct = if ctx.stats.context_window > 0 {
                    (ctx.stats.context_size as f64 / ctx.stats.context_window as f64 * 100.0) as u32
                } else {
                    0
                };

                let mut rest_spans = Vec::new();

                if let Some(ref label) = ctx.thinking_label {
                    rest_spans.push(Span::styled(
                        format!(" [{label}]"),
                        theme::current().status_dim,
                    ));
                }

                if ctx.fast {
                    rest_spans.push(Span::styled(FAST_LABEL, theme::current().status_dim));
                }
                if ctx.restricted {
                    rest_spans.push(Span::styled(RESTRICTED_LABEL, theme::current().status_dim));
                }
                for (text, style) in &ctx.plugin_segments {
                    rest_spans.push(Span::styled(
                        format!(" [{text}]"),
                        theme::style_by_name(style),
                    ));
                }

                let context_text = format!(
                    "  {}/{} ({}%)",
                    format_tokens(ctx.stats.context_size),
                    format_tokens(ctx.stats.context_window),
                    pct,
                );
                let rest_text = format!("{context_text} ");
                rest_spans.push(Span::styled(
                    rest_text,
                    Style::new().fg(theme::current().foreground),
                ));

                let reserved = left_spans
                    .iter()
                    .chain(rest_spans.iter())
                    .chain(flash_span.iter())
                    .map(Span::width)
                    .sum::<usize>()
                    + CWD_MODEL_SEPARATOR.width();
                let available = (area.width as usize).saturating_sub(reserved);
            // Strip provider prefix from model display (e.g., "radiance/Qwen4-35b-A3b" -> "Qwen4-35b-A3b")
            let model_display = ctx.model_id.rsplit_once('/').map_or(ctx.model_id, |(_, name)| name);
            let model = truncate_tail(model_display, available / 2);
                let cwd = truncate_tail(&self.cwd_branch, available.saturating_sub(model.width()));

                right_spans.push(Span::styled(cwd, theme::current().status_dim));
                right_spans.push(Span::raw(CWD_MODEL_SEPARATOR));
                right_spans.push(Span::styled(model, theme::current().status_dim));
                right_spans.append(&mut rest_spans);
            }
        }

        left_spans.extend(flash_span);

        let [left_area, right_area] = Layout::horizontal([
            Constraint::Min(0),
            Constraint::Length(right_spans.iter().map(|s| s.width() as u16).sum()),
        ])
        .areas(area);

        frame.render_widget(Paragraph::new(Line::from(left_spans)), left_area);
        frame.render_widget(
            Paragraph::new(Line::from(right_spans)).right_aligned(),
            right_area,
        );
    }
}

fn truncate_tail(s: &str, max_width: usize) -> Cow<'_, str> {
    if s.width() <= max_width {
        return Cow::Borrowed(s);
    }
    let budget = max_width.saturating_sub(TRUNCATE_PREFIX.width());
    let mut used = 0;
    let mut start = s.len();
    for (i, c) in s.char_indices().rev() {
        let w = c.width().unwrap_or(0);
        if used + w > budget {
            break;
        }
        used += w;
        start = i;
    }
    Cow::Owned(format!("{TRUNCATE_PREFIX}{}", &s[start..]))
}

fn collapse_home(path: &str) -> String {
    let Some(home) = storage::paths::home() else {
        return path.to_string();
    };
    collapse_home_with(path, &home.to_string_lossy())
}

fn collapse_home_with(path: &str, home: &str) -> String {
    path.strip_prefix(home)
        .map(|rest| format!("~{rest}"))
        .unwrap_or_else(|| path.to_string())
}

fn cwd_branch_label() -> String {
    let cwd = env::current_dir()
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|_| ".".into());
    let label = collapse_home(&cwd);
    match detect_branch(&cwd) {
        Some(branch) => format!("{label}:{branch}"),
        None => label,
    }
}

fn detect_branch(cwd: &str) -> Option<String> {
    let head = std::fs::read_to_string(find_git_dir(Path::new(cwd))?.join("HEAD")).ok()?;
    let head = head.trim();
    head.strip_prefix("ref: refs/heads/")
        .map(str::to_string)
        .or_else(|| Some(head.get(..7)?.to_string()))
}

fn find_git_dir(cwd: &Path) -> Option<std::path::PathBuf> {
    let mut dir = cwd;
    loop {
        let git = dir.join(".git");
        if git.is_dir() {
            return Some(git);
        }
        if let Ok(contents) = std::fs::read_to_string(&git) {
            let path = contents.trim().strip_prefix("gitdir: ")?.trim_start();
            let path = Path::new(path);
            return Some(if path.is_absolute() {
                path.to_path_buf()
            } else {
                dir.join(path)
            });
        }
        dir = dir.parent()?;
    }
}

/// Access events are left out. Reading `HEAD` is one, so a watcher that
/// took them would wake the poll that reads it, and that read would wake
/// it again, every tick for as long as the app runs.
fn watch_branch() -> Option<(Receiver<()>, RecommendedWatcher)> {
    let cwd = env::current_dir().ok()?;
    let git_dir = find_git_dir(&cwd)?;
    let (tx, rx) = sync_channel(1);
    let on_event = move |res: Result<Event, _>| {
        if res.is_ok_and(|e| e.paths.iter().any(|p| p.ends_with("HEAD"))) {
            let _ = tx.try_send(());
        }
    };
    let config = Config::default().with_event_kinds(EventKindMask::CORE);
    let unavailable = |e: &Error| {
        warn!(error = %e, git_dir = %git_dir.display(), "git branch watcher unavailable");
    };
    let mut watcher = RecommendedWatcher::new(on_event, config)
        .inspect_err(unavailable)
        .ok()?;
    watcher
        .watch(&git_dir, RecursiveMode::NonRecursive)
        .inspect_err(unavailable)
        .ok()?;
    Some((rx, watcher))
}
