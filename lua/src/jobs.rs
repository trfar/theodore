use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::io::Result as IoResult;
use std::mem;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock, Mutex, PoisonError};
use std::time::Instant;

use arc_swap::ArcSwap;
use config::ShellPreference;
use providers::{shell_command, strip_provider_keys};
use storage::id::ProjectId;
use mlua::{Function, Lua, RegistryKey, Result as LuaResult};
use shell_words::join as shell_join;
use tokio::io::{AsyncBufReadExt, AsyncRead, BufReader};
use tokio::process::Command as AsyncCommand;
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};
use tokio::sync::{
    Mutex as AsyncMutex, OwnedMutexGuard, OwnedSemaphorePermit, Semaphore, TryAcquireError, watch,
};
use tokio::task::JoinHandle;

use crate::agent_autocmd::HostEvent;
use crate::api::fs::{Line, LineCutter, MAX_READ_BYTES, expand_tilde};
use crate::loader::EventHandle;
use crate::plugin_permissions::Ceiling;
use crate::runtime::{Narrowed, with_jobs};

const DEFAULT_TAIL: usize = 20;
pub(crate) const MAX_TAIL_LINES: usize = 1024;
const SHARED_SCOPE_ERR: &str = "jobstart: shared requires a session scope";
/// The wait thread reports unreapable children as -1; a killed job reuses it.
const JOB_KILLED_EXIT_CODE: i32 = -1;
const MAX_COMPLETED_SESSION_JOBS: usize = 256;

const READER_BUF_SIZE: usize = 8 * 1024;
/// Unread output a job may queue while Lua is busy. Past this its readers
/// wait, so the pipe fills and the child blocks on write until callbacks
/// catch up. Far above what a job normally has unread, so only a runaway
/// command ever meets it.
const JOB_QUEUE_BYTES: usize = 16 * 1024 * 1024;
/// The run of bytes a reader parked on a full queue waits for, then spends
/// line by line. Waking it for every freed line cost a cross-thread wake per
/// line, about a third of a saturated run's time.
const JOB_QUEUE_RESUME: u32 = JOB_QUEUE_BYTES as u32 / 2;
const STDOUT_STREAM: &str = "stdout";
const STDERR_STREAM: &str = "stderr";
const NO_PID_ERR: &str = "the spawned job has no pid";

/// `agent.shell`, set once from config at startup. Jobs get built far away
/// from any config, on whatever Lua thread runs the plugin, so they read it here.
static SHELL: LazyLock<ArcSwap<ShellPreference>> = LazyLock::new(ArcSwap::default);

pub fn set_shell_preference(shell: ShellPreference) {
    SHELL.store(Arc::new(shell));
}

/// The `JobStart` event for a session-owned job, or `None` for the transient
/// task and plugin jobs the autocmds skip.
fn job_started_event<'a>(
    job_id: u32,
    owner: &'a JobOwner,
    name: &'a Option<String>,
    command: &'a str,
    shared: bool,
) -> Option<(&'a ProjectId, HostEvent<'a>)> {
    let JobOwner::Session { session, plugin } = owner else {
        return None;
    };
    Some((
        session,
        HostEvent::JobStart {
            id: job_id,
            plugin,
            name: name.as_deref(),
            command,
            shared,
        },
    ))
}

/// The `JobExit` counterpart, same ownership rule.
fn job_exit_event<'a>(
    job_id: u32,
    owner: &'a JobOwner,
    code: i32,
    shared: bool,
) -> Option<(&'a ProjectId, HostEvent<'a>)> {
    let JobOwner::Session { session, plugin } = owner else {
        return None;
    };
    Some((
        session,
        HostEvent::JobExit {
            id: job_id,
            plugin,
            exit_code: code,
            shared,
        },
    ))
}

#[derive(Clone)]
pub(crate) enum JobEvent {
    Stdout(Line),
    Stderr(Line),
    Exit(i32),
}

#[derive(Clone, PartialEq, Eq)]
pub(crate) enum JobOwner {
    Task(u64),
    Plugin(Arc<str>),
    /// Lives until the session ends (or the host process exits). Survives
    /// plugin reload: the starting plugin can still inspect and stop it.
    Session {
        session: ProjectId,
        plugin: Arc<str>,
    },
}

/// A shell line, or an argv the plugin built itself so there are no quoting
/// rules to get wrong.
pub(crate) enum JobCommand {
    Shell(String),
    Argv(Vec<String>),
}

impl From<&str> for JobCommand {
    fn from(cmd: &str) -> Self {
        Self::Shell(cmd.to_string())
    }
}

impl JobCommand {
    fn build(&self) -> Command {
        match self {
            Self::Shell(cmd) => shell_command(cmd, &SHELL.load()),
            Self::Argv(argv) => {
                let mut command = Command::new(&argv[0]);
                command.args(&argv[1..]);
                command
            }
        }
    }

    /// Only for `jobinfo` / `joblist` rows: an argv job spawns from the vec,
    /// so nothing ever re-parses this.
    fn display(&self) -> String {
        match self {
            Self::Shell(cmd) => cmd.clone(),
            Self::Argv(argv) => shell_join(argv),
        }
    }
}

pub(crate) enum Redirect {
    /// Piped to a reader, so callbacks and tails see the lines.
    Capture,
    Discard,
    /// The child appends to the file on its own: no reader, no events,
    /// no tail.
    File(PathBuf),
}

impl Redirect {
    fn stdio(&self) -> Result<Stdio, String> {
        match self {
            Self::Capture => Ok(Stdio::piped()),
            Self::Discard => Ok(Stdio::null()),
            Self::File(path) => File::options()
                .create(true)
                .append(true)
                .open(path)
                .map(Stdio::from)
                .map_err(|e| format!("cannot open {}: {e}", path.display())),
        }
    }
}

pub(crate) struct JobSpec {
    pub owner: JobOwner,
    pub cmd: JobCommand,
    pub name: Option<String>,
    pub cwd: Option<String>,
    pub env: Option<HashMap<String, String>>,
    pub stdout: Redirect,
    pub stderr: Redirect,
    pub on_stdout: Option<RegistryKey>,
    pub on_stderr: Option<RegistryKey>,
    pub on_exit: Option<RegistryKey>,
    /// Other plugins may list and stop this job, so it can appear in a job
    /// picker it does not own. Session scope only.
    pub shared: bool,
    /// The [`Ceiling`] the job was started under, which its callbacks run
    /// under too.
    pub ceiling: Option<Ceiling>,
    /// Longest line a reader hands on. The rest of a longer line is skipped
    /// without being read into memory.
    pub max_line_bytes: u64,
}

impl JobSpec {
    pub(crate) fn new(owner: JobOwner, cmd: impl Into<JobCommand>) -> Self {
        Self {
            owner,
            cmd: cmd.into(),
            name: None,
            cwd: None,
            env: None,
            stdout: Redirect::Capture,
            stderr: Redirect::Capture,
            on_stdout: None,
            on_stderr: None,
            on_exit: None,
            shared: false,
            ceiling: None,
            max_line_bytes: MAX_READ_BYTES,
        }
    }
}

struct JobMeta {
    owner: JobOwner,
    command: String,
    /// A reloaded plugin looks its job up by this instead of matching on the
    /// command string. See [`JobStore::find_named`].
    name: Option<String>,
    pid: u32,
    started: Instant,
    on_stdout: Option<RegistryKey>,
    on_stderr: Option<RegistryKey>,
    on_exit: Option<RegistryKey>,
    /// Session jobs only: lets [`JobStore::list`] answer plugins other than
    /// the owner.
    shared: bool,
    ceiling: Option<Ceiling>,
    /// Locked while a `jobwait` holds it through its [`WaitLease`], which keeps
    /// the pumps off the job until the lease drops.
    events: JobEvents,
    _queue: QueueOwner,
    stdout_tail: VecDeque<String>,
    stderr_tail: VecDeque<String>,
    tail_cap: usize,
    /// Whether the tails ever lost a line, which is what `truncated` answers.
    /// True from the start for a stream sent to a file or dropped, since
    /// nothing ever reaches the tail there and an empty tail is no evidence
    /// the job stayed quiet.
    dropped_output: bool,
    /// Set by the job's task the moment the child is reaped, which is well
    /// before `exit_code`. Read by [`kill_job`].
    reaped: Arc<AtomicBool>,
    exit_code: Option<i32>,
    /// Recorded at exit so elapsed time stops counting once the process is gone.
    elapsed_secs: Option<u64>,
    /// Exit code owed to an `on_exit` attached after the process already died,
    /// served once by [`JobStore::next_matching`] as a synthetic event.
    replay_exit: Option<i32>,
}

impl JobMeta {
    fn session(&self) -> Option<ProjectId> {
        match self.owner {
            JobOwner::Session { session, .. } => Some(session),
            _ => None,
        }
    }

    /// Listed by plugins other than the owner. A session filter always has to
    /// name the job's own session, so sharing never reaches past it.
    fn shared_in(&self, session: Option<ProjectId>) -> bool {
        self.shared && session.is_some_and(|s| self.session() == Some(s))
    }

    fn lifecycle_started(&self, job_id: u32) -> Option<(&ProjectId, HostEvent<'_>)> {
        job_started_event(job_id, &self.owner, &self.name, &self.command, self.shared)
    }

    fn lifecycle_exit(&self, job_id: u32, code: i32) -> Option<(&ProjectId, HostEvent<'_>)> {
        job_exit_event(job_id, &self.owner, code, self.shared)
    }

    /// Owning plugin of a session job. Other owners drop their job on exit, so
    /// only these keep a history worth capping.
    fn session_plugin(&self) -> Option<&Arc<str>> {
        match &self.owner {
            JobOwner::Session { plugin, .. } => Some(plugin),
            _ => None,
        }
    }

    fn record_line(&mut self, stdout: bool, line: &str) {
        let cap = self.tail_cap;
        if cap == 0 {
            self.dropped_output = true;
            return;
        }
        let tail = if stdout {
            &mut self.stdout_tail
        } else {
            &mut self.stderr_tail
        };
        let evicting = tail.len() >= cap;
        if evicting {
            tail.pop_front();
        }
        tail.push_back(line.to_string());
        self.dropped_output |= evicting;
    }

    fn has_pending(&self) -> bool {
        self.replay_exit.is_some() || !self.events.is_empty()
    }
}

/// What a `jobattach` opts table says about one callback slot.
pub(crate) enum CallbackUpdate {
    Keep,
    Clear,
    Set(RegistryKey),
}

impl CallbackUpdate {
    fn apply(self, lua: &Lua, slot: &mut Option<RegistryKey>) {
        let replacement = match self {
            Self::Keep => return,
            Self::Clear => None,
            Self::Set(key) => Some(key),
        };
        if let Some(old) = mem::replace(slot, replacement) {
            lua.remove_registry_value(old).ok();
        }
    }
}

pub(crate) struct CallbackUpdates {
    pub on_stdout: CallbackUpdate,
    pub on_stderr: CallbackUpdate,
    pub on_exit: CallbackUpdate,
}

pub(crate) struct JobStore {
    jobs: HashMap<u32, JobMeta>,
    next_id: u32,
    /// Id served by the last [`JobStore::next_matching`], so the next scan
    /// starts past it.
    scan_cursor: u32,
    /// Bumped by anything a pump could act on, so pumps park instead of
    /// polling. A `watch`, because each pump keeps its own place in it: a bump
    /// landing while a pump is busy delivering still wakes it afterwards. The
    /// store outlives every pump, each one holds the `Lua` that owns it.
    changed: watch::Sender<()>,
    /// Tasks a [`JobReaper`] reported, reaped on the next access.
    ended: Arc<Mutex<Vec<u64>>>,
    /// Where the `JobStart` / `JobExit` autocmds go, the same request channel
    /// every other host autocmd rides.
    events: Option<EventHandle>,
}

impl JobStore {
    pub fn new(events: Option<EventHandle>) -> Self {
        Self {
            jobs: HashMap::new(),
            next_id: 1,
            scan_cursor: 0,
            changed: watch::Sender::new(()),
            ended: Arc::default(),
            events,
        }
    }

    pub fn reaper(&self) -> JobReaper {
        JobReaper {
            ended: Arc::clone(&self.ended),
            changed: self.changed.clone(),
        }
    }

    /// Kills and forgets the jobs of every task a [`JobReaper`] reported.
    /// Coming late is fine: only the dead scope's own pump delivered its
    /// `Task` jobs, so none of their callbacks can run in between.
    pub fn reap_ended(&mut self, lua: &Lua) {
        let ended = mem::take(&mut *self.ended.lock().unwrap_or_else(PoisonError::into_inner));
        for task in ended {
            let killed = self.kill_owner(lua, &JobOwner::Task(task));
            if !killed.is_empty() {
                tracing::warn!(
                    task,
                    jobs = ?killed,
                    "scope finished with live jobs; they were killed"
                );
            }
        }
    }

    /// Subscribe before the first scan: a change after this point wakes the
    /// next `changed()`, even if it landed before the scan finished.
    pub fn subscribe(&self) -> watch::Receiver<()> {
        self.changed.subscribe()
    }

    pub fn start(&mut self, spec: JobSpec) -> Result<u32, String> {
        if spec.shared && !matches!(spec.owner, JobOwner::Session { .. }) {
            return Err(SHARED_SCOPE_ERR.to_string());
        }
        let JobSpec {
            owner,
            cmd,
            name,
            cwd,
            env,
            stdout,
            stderr,
            on_stdout,
            on_stderr,
            on_exit,
            shared,
            ceiling,
            max_line_bytes,
        } = spec;
        let mut command = cmd.build();
        strip_provider_keys(&mut command)
            .stdout(stdout.stdio()?)
            .stderr(stderr.stdio()?)
            .stdin(Stdio::null());

        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            // SAFETY: setsid is async-signal-safe, so it is sound to call in pre_exec.
            unsafe {
                command.pre_exec(|| {
                    rustix::process::setsid()?;
                    Ok(())
                });
            }
        }

        if let Some(dir) = cwd.as_deref().map(expand_tilde) {
            if !dir.is_dir() {
                return Err(format!("cwd is not a directory: {}", dir.display()));
            }
            command.current_dir(dir);
        }
        if let Some(ref env_map) = env {
            for (k, v) in env_map {
                command.env(k, v);
            }
        }

        let mut child = AsyncCommand::from(command)
            .spawn()
            .map_err(|e| e.to_string())?;
        let pid = child.id().ok_or(NO_PID_ERR)?;
        let id = self.next_id;
        self.next_id += 1;

        let (mut sender, events, queue) = job_queue(self.changed.clone());
        let readers = [
            child
                .stdout
                .take()
                .map(|out| sender.spawn_reader(out, max_line_bytes, JobEvent::Stdout)),
            child
                .stderr
                .take()
                .map(|err| sender.spawn_reader(err, max_line_bytes, JobEvent::Stderr)),
        ];
        let reaped = Arc::new(AtomicBool::new(false));
        let wait_reaped = Arc::clone(&reaped);
        tokio::spawn(async move {
            // Reaping frees the pid, and that pid is the process group
            // `kill_job` signals. The readers only return once every
            // descendant dropped the pipes, so awaiting them first keeps a
            // kill target around for as long as the job is really alive.
            for reader in readers.into_iter().flatten() {
                if let Ok(Err(error)) = reader.await {
                    tracing::warn!(job_id = id, pid, %error, "job output reader failed");
                }
            }
            let code = child.wait().await.map_or(-1, |s| s.code().unwrap_or(-1));
            wait_reaped.store(true, Ordering::Relaxed);
            sender.send(JobEvent::Exit(code)).await;
        });

        self.jobs.insert(
            id,
            JobMeta {
                owner,
                command: cmd.display(),
                name,
                shared,
                pid,
                started: Instant::now(),
                on_stdout,
                on_stderr,
                on_exit,
                ceiling,
                events,
                _queue: queue,
                stdout_tail: VecDeque::new(),
                stderr_tail: VecDeque::new(),
                tail_cap: DEFAULT_TAIL,
                dropped_output: !matches!(
                    (&stdout, &stderr),
                    (Redirect::Capture, Redirect::Capture)
                ),
                reaped,
                exit_code: None,
                elapsed_secs: None,
                replay_exit: None,
            },
        );

        let notice = self.jobs.get(&id).and_then(|job| job.lifecycle_started(id));
        self.emit_lifecycle(notice);

        Ok(id)
    }

    pub fn set_tail(&mut self, id: u32, tail: Option<usize>) {
        if let Some(job) = self.jobs.get_mut(&id)
            && let Some(cap) = tail
        {
            job.tail_cap = cap.min(MAX_TAIL_LINES);
        }
    }

    pub fn is_empty(&self, owner: &JobOwner) -> bool {
        !self.jobs.values().any(|job| job.owner == *owner)
    }

    pub fn callback_key(&self, job_id: u32, event: &JobEvent) -> Option<&RegistryKey> {
        let meta = self.jobs.get(&job_id)?;
        match event {
            JobEvent::Stdout(_) => meta.on_stdout.as_ref(),
            JobEvent::Stderr(_) => meta.on_stderr.as_ref(),
            JobEvent::Exit(_) => meta.on_exit.as_ref(),
        }
    }

    pub fn ceiling(&self, job_id: u32) -> Option<Ceiling> {
        self.jobs.get(&job_id)?.ceiling.clone()
    }

    /// None for a job this caller can't see, or one another wait holds.
    pub fn lease_events(
        &self,
        job_id: u32,
        task_id: Option<u64>,
        plugin: &str,
    ) -> Option<WaitLease> {
        let job = self.jobs.get(&job_id)?;
        if !job.can_access(task_id, plugin) {
            return None;
        }
        Some(WaitLease {
            rx: Arc::clone(&job.events.rx).try_lock_owned().ok()?,
            queue: Arc::clone(&job.events.queue),
            _wake: WakePumps(self.changed.clone()),
        })
    }

    /// Pop one queued event. Deliberately one at a time: a batch pulled into
    /// a caller-owned buffer is lost if that caller is dropped mid-delivery,
    /// and with it the tail and exit code the event carries.
    pub fn next_event(&mut self, owner: &JobOwner) -> Option<(u32, JobEvent)> {
        self.next_matching(|job| job.owner == *owner)
    }

    /// Jobs the host pumps that hold events: plugin-owned ones and
    /// session-owned ones, which outlive the task that started them. The
    /// host delivers each on a task of its own.
    pub fn plugin_jobs_with_events(&self) -> Vec<u32> {
        self.jobs
            .iter()
            .filter(|(_, job)| {
                matches!(job.owner, JobOwner::Plugin(_) | JobOwner::Session { .. })
                    && job.has_pending()
            })
            .map(|(&id, _)| id)
            .collect()
    }

    /// Pop one queued event of {job_id}, a replayed exit first.
    pub fn next_event_of(&mut self, job_id: u32) -> Option<JobEvent> {
        let job = self.jobs.get_mut(&job_id)?;
        if let Some(code) = job.replay_exit.take() {
            return Some(JobEvent::Exit(code));
        }
        job.events.try_recv()
    }

    /// Round-robins over the jobs holding events: taking the first match every
    /// time would let a job printing faster than we deliver starve the rest.
    fn next_matching(&mut self, pred: impl Fn(&JobMeta) -> bool) -> Option<(u32, JobEvent)> {
        let mut past_cursor = None;
        let mut lowest = None;
        for (&id, job) in &self.jobs {
            if !pred(job) || !job.has_pending() {
                continue;
            }
            if id > self.scan_cursor {
                past_cursor = Some(past_cursor.map_or(id, |seen: u32| seen.min(id)));
            }
            lowest = Some(lowest.map_or(id, |seen: u32| seen.min(id)));
        }
        let id = past_cursor.or(lowest)?;
        self.scan_cursor = id;
        Some((id, self.next_event_of(id)?))
    }

    pub fn record_event(&mut self, job_id: u32, event: &JobEvent) {
        let Some(job) = self.jobs.get_mut(&job_id) else {
            return;
        };
        match event {
            JobEvent::Stdout(line) => job.record_line(true, &line.text),
            JobEvent::Stderr(line) => job.record_line(false, &line.text),
            // Termination is [`Self::complete`]'s business: it owns
            // `exit_code` and runs once per job.
            JobEvent::Exit(_) => {}
        }
    }

    /// Session-owned jobs stay inspectable after exit. Task/plugin jobs are
    /// removed the way they always were.
    pub fn complete(&mut self, lua: &Lua, job_id: u32, code: i32) {
        // A replayed exit reaches here a second time: the job is already
        // booked, only the callbacks the replay just used need releasing.
        if self
            .jobs
            .get(&job_id)
            .is_none_or(|job| job.exit_code.is_some())
        {
            if let Some(job) = self.jobs.get_mut(&job_id) {
                drop_callbacks(lua, job);
            }
            return;
        }
        let notice = self.jobs[&job_id].lifecycle_exit(job_id, code);
        self.emit_lifecycle(notice);
        let job = self.jobs.get_mut(&job_id).expect("the job is still here");
        job.exit_code = Some(code);
        job.elapsed_secs = Some(job.started.elapsed().as_secs());
        let session_plugin = job.session_plugin().cloned();
        drop_callbacks(lua, job);
        match session_plugin {
            Some(plugin) => self.evict_completed(lua, &plugin),
            None => self.finish(lua, job_id),
        }
    }

    /// Cap the exited session jobs {plugin} keeps, dropping the oldest ids
    /// first, so a chatty plugin only ever evicts its own history. Scanning
    /// `jobs` beats keeping a second list in sync with it.
    fn evict_completed(&mut self, lua: &Lua, plugin: &str) {
        let mut exited: Vec<u32> = self
            .jobs
            .iter()
            .filter(|(_, job)| {
                job.exit_code.is_some()
                    && job
                        .session_plugin()
                        .is_some_and(|owner| owner.as_ref() == plugin)
            })
            .map(|(&id, _)| id)
            .collect();
        if exited.len() <= MAX_COMPLETED_SESSION_JOBS {
            return;
        }
        exited.sort_unstable();
        for oldest in &exited[..exited.len() - MAX_COMPLETED_SESSION_JOBS] {
            self.remove(lua, *oldest, false);
        }
    }

    pub fn kill_session(&mut self, lua: &Lua, session: ProjectId) {
        let ids: Vec<u32> = self
            .jobs
            .iter()
            .filter(|(_, job)| job.session() == Some(session))
            .map(|(&id, _)| id)
            .collect();
        for id in ids {
            self.remove(lua, id, true);
        }
    }

    /// Drop Lua callbacks for session jobs started by {plugin} without
    /// killing the process. Used on plugin unload/reload.
    pub fn detach_plugin_callbacks(&mut self, lua: &Lua, plugin: &str) {
        for job in self.jobs.values_mut() {
            if let JobOwner::Session {
                plugin: owner_plugin,
                ..
            } = &job.owner
                && owner_plugin.as_ref() == plugin
            {
                drop_callbacks(lua, job);
            }
        }
    }

    /// Re-arm callbacks on an existing job, the way a reloaded plugin picks up
    /// a session job it started before. An `on_exit` attached to an already
    /// exited job is owed a replay, queued rather than fired inline so the
    /// attaching plugin finishes its own setup first.
    pub fn attach(
        &mut self,
        lua: &Lua,
        job_id: u32,
        task_id: Option<u64>,
        plugin: &str,
        updates: CallbackUpdates,
    ) -> bool {
        let Some(job) = self.jobs.get_mut(&job_id) else {
            return false;
        };
        if !job.can_access(task_id, plugin) {
            return false;
        }
        if matches!(updates.on_exit, CallbackUpdate::Set(_)) {
            job.replay_exit = job.exit_code;
            self.changed.send_replace(());
        }
        updates.on_stdout.apply(lua, &mut job.on_stdout);
        updates.on_stderr.apply(lua, &mut job.on_stderr);
        updates.on_exit.apply(lua, &mut job.on_exit);
        true
    }

    pub fn snapshot(&self, job_id: u32, task_id: Option<u64>, plugin: &str) -> Option<JobSnapshot> {
        let job = self.jobs.get(&job_id)?;
        job.can_access(task_id, plugin)
            .then(|| JobSnapshot::from_job(job_id, job, true))
    }

    /// Id of the live job this plugin can see holding `name`. An exited job
    /// keeps its name on the row but stops answering here, so a plugin that
    /// adopts by name restarts a job that died instead of taking over its id.
    pub fn find_named(&self, name: &str, task_id: Option<u64>, plugin: &str) -> Option<u32> {
        self.jobs
            .iter()
            .find(|(_, job)| {
                job.exit_code.is_none()
                    && job.name.as_deref() == Some(name)
                    && job.can_access(task_id, plugin)
            })
            .map(|(&id, _)| id)
    }

    /// List jobs this plugin can see. Task and plugin jobs leave the map on
    /// exit; session-owned jobs stay so exited ids stay findable. Tails live
    /// on `snapshot` / `jobinfo`. A session filter only ever widens to the
    /// session's shared jobs, so a plugin still never reads another's
    /// private command lines.
    pub fn list(
        &self,
        session: Option<ProjectId>,
        task_id: Option<u64>,
        plugin: &str,
    ) -> Vec<JobSnapshot> {
        self.jobs
            .iter()
            .filter(|(_, job)| job.can_access(task_id, plugin) || job.shared_in(session))
            .filter(|(_, job)| session.is_none_or(|s| job.session() == Some(s)))
            .map(|(&id, job)| JobSnapshot::from_job(id, job, false))
            .collect()
    }

    /// Drop an exited job this plugin can see. Running jobs are left alone.
    pub fn forget(&mut self, lua: &Lua, job_id: u32, task_id: Option<u64>, plugin: &str) {
        let Some(job) = self.jobs.get(&job_id) else {
            return;
        };
        if !job.can_access(task_id, plugin) || job.exit_code.is_none() {
            return;
        }
        self.remove(lua, job_id, false);
    }

    /// A plugin may stop another plugin's shared job only by naming the job's
    /// session, the same match [`Self::list`] uses to show it. A job this
    /// plugin owns needs no session, but a session it does name must still be
    /// the job's own, so an id from another session cannot be stopped by
    /// accident.
    pub fn kill(
        &mut self,
        job_id: u32,
        task_id: Option<u64>,
        plugin: &str,
        session: Option<ProjectId>,
    ) {
        if let Some(job) = self.jobs.get(&job_id) {
            let owned = job.can_access(task_id, plugin)
                && session.is_none_or(|s| job.session().is_none_or(|js| js == s));
            if owned || job.shared_in(session) {
                kill_job(job);
            }
        }
    }

    /// Fires the `JobStart` / `JobExit` autocmd a lifecycle notice carries,
    /// the way every other host event goes out.
    fn emit_lifecycle(&self, notice: Option<(&ProjectId, HostEvent<'_>)>) {
        if let (Some(events), Some((session, event))) = (&self.events, notice) {
            events.fire(Some(session), event);
        }
    }

    pub fn kill_owner(&mut self, lua: &Lua, owner: &JobOwner) -> Vec<u32> {
        let ids = self
            .jobs
            .iter()
            .filter_map(|(&id, job)| (job.owner == *owner).then_some(id))
            .collect::<Vec<_>>();
        for id in &ids {
            self.remove(lua, *id, true);
        }
        ids
    }

    pub fn finish(&mut self, lua: &Lua, job_id: u32) {
        self.remove(lua, job_id, false);
    }

    fn remove(&mut self, lua: &Lua, job_id: u32, kill: bool) {
        if let Some(job) = self.jobs.remove(&job_id) {
            // A killed or forgotten job never runs [`Self::complete`], so the
            // autocmd pair would be left without a close; already-booked exits
            // were reported there.
            if job.exit_code.is_none() {
                if kill {
                    kill_job(&job);
                }
                let notice = job.lifecycle_exit(job_id, JOB_KILLED_EXIT_CODE);
                self.emit_lifecycle(notice);
            } else if kill {
                kill_job(&job);
            }
            for key in [job.on_stdout, job.on_stderr, job.on_exit]
                .into_iter()
                .flatten()
            {
                lua.remove_registry_value(key).ok();
            }
            self.changed.send_replace(());
        }
    }

    fn kill_all(&self) {
        for job in self.jobs.values() {
            kill_job(job);
        }
    }
}

impl Drop for JobStore {
    fn drop(&mut self) {
        self.kill_all();
    }
}

/// A `jobwait`'s exclusive hold on one job's events: the lock on the job's
/// receiver, so the pumps cannot read it until the lease drops.
pub(crate) struct WaitLease {
    rx: OwnedMutexGuard<UnboundedReceiver<JobEvent>>,
    queue: Arc<JobQueue>,
    /// Declared after `rx`, since fields drop in order: the pumps are woken
    /// only once the receiver is free again.
    _wake: WakePumps,
}

impl WaitLease {
    pub async fn recv(&mut self) -> Option<JobEvent> {
        let event = self.rx.recv().await?;
        self.queue.popped(&event);
        Some(event)
    }
}

/// The GC runs this when it frees a coroutine parked in `jobwait`, so it
/// must stay Lua-free. The bump wakes a parked pump for the events the wait
/// left queued.
struct WakePumps(watch::Sender<()>);

impl Drop for WakePumps {
    fn drop(&mut self) {
        self.0.send_replace(());
    }
}

/// Hands a finished task's jobs to the store. A scope can end inside a GC
/// sweep, where neither the store nor the VM is in reach, so it leaves the
/// task here and [`JobStore::reap_ended`] does the rest.
pub(crate) struct JobReaper {
    ended: Arc<Mutex<Vec<u64>>>,
    changed: watch::Sender<()>,
}

impl JobReaper {
    pub fn task_ended(&self, task_id: u64) {
        self.ended
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(task_id);
        self.changed.send_replace(());
    }
}

pub(crate) struct JobSnapshot {
    pub id: u32,
    pub command: String,
    pub name: Option<String>,
    pub session: Option<ProjectId>,
    pub pid: u32,
    pub elapsed_secs: u64,
    pub exit_code: Option<i32>,
    pub stdout_lines: Vec<String>,
    pub stderr_lines: Vec<String>,
    /// Some output never reached the tails, so what they hold is a window
    /// onto a longer stream.
    pub dropped_output: bool,
}

impl JobSnapshot {
    fn from_job(id: u32, job: &JobMeta, tails: bool) -> Self {
        Self {
            id,
            command: job.command.clone(),
            name: job.name.clone(),
            session: job.session(),
            pid: job.pid,
            elapsed_secs: job
                .elapsed_secs
                .unwrap_or_else(|| job.started.elapsed().as_secs()),
            exit_code: job.exit_code,
            stdout_lines: if tails {
                job.stdout_tail.iter().cloned().collect()
            } else {
                Vec::new()
            },
            stderr_lines: if tails {
                job.stderr_tail.iter().cloned().collect()
            } else {
                Vec::new()
            },
            dropped_output: job.dropped_output,
        }
    }
}

impl JobMeta {
    fn can_access(&self, task_id: Option<u64>, plugin: &str) -> bool {
        match &self.owner {
            JobOwner::Task(owner_id) => task_id == Some(*owner_id),
            JobOwner::Plugin(owner_plugin) => owner_plugin.as_ref() == plugin,
            JobOwner::Session {
                plugin: owner_plugin,
                ..
            } => owner_plugin.as_ref() == plugin,
        }
    }
}

fn drop_callbacks(lua: &Lua, job: &mut JobMeta) {
    for key in [&mut job.on_stdout, &mut job.on_stderr, &mut job.on_exit]
        .into_iter()
        .filter_map(Option::take)
    {
        lua.remove_registry_value(key).ok();
    }
}

/// The bytes a job may have queued, as permits. Readers take a line's bytes
/// before sending it and park once [`JOB_QUEUE_BYTES`] are out, until
/// consumers have given [`JOB_QUEUE_RESUME`] back. Dropping the job closes
/// the semaphore, which frees them even while a `jobwait` lease keeps the
/// pump off a job whose waiter is not draining.
struct JobQueue {
    bytes: Arc<Semaphore>,
}

impl Default for JobQueue {
    fn default() -> Self {
        Self {
            bytes: Arc::new(Semaphore::new(JOB_QUEUE_BYTES)),
        }
    }
}

impl JobQueue {
    fn popped(&self, event: &JobEvent) {
        self.bytes.add_permits(permits(event) as usize);
    }
}

/// Capped at one run: a parked reader keeps the run it waited for, so a line
/// costing more than the half left to the other reader could never fit.
fn permits(event: &JobEvent) -> u32 {
    (queued_bytes(event) as u32).min(JOB_QUEUE_RESUME)
}

/// What an event holds in the queue. The fixed part keeps a flood of empty
/// lines from queueing without bound, as `read_line_page` charges per line.
fn queued_bytes(event: &JobEvent) -> usize {
    size_of::<JobEvent>()
        + match event {
            JobEvent::Stdout(line) | JobEvent::Stderr(line) => line.text.len(),
            JobEvent::Exit(_) => 0,
        }
}

/// A job's receiving end. Taking an event through it settles that event's
/// bytes with the [`JobQueue`], so no consumer can forget to and leave the
/// readers waiting on a queue that is long drained.
///
/// A [`WaitLease`] holds the receiver's lock while a `jobwait` reads, and the
/// pumps find it locked and leave the job alone.
pub(crate) struct JobEvents {
    rx: Arc<AsyncMutex<UnboundedReceiver<JobEvent>>>,
    queue: Arc<JobQueue>,
}

impl JobEvents {
    fn try_recv(&self) -> Option<JobEvent> {
        let event = self.rx.try_lock().ok()?.try_recv().ok()?;
        self.queue.popped(&event);
        Some(event)
    }

    /// A leased receiver counts as empty, as it does for [`Self::try_recv`]:
    /// what is queued there is the wait's to take.
    fn is_empty(&self) -> bool {
        self.rx.try_lock().ok().is_none_or(|rx| rx.is_empty())
    }
}

struct QueueOwner(Arc<JobQueue>);

impl Drop for QueueOwner {
    fn drop(&mut self) {
        self.0.bytes.close();
    }
}

/// The sending, receiving and owning ends of one job's queue.
fn job_queue(changed: watch::Sender<()>) -> (JobEventSender, JobEvents, QueueOwner) {
    let (tx, rx) = unbounded_channel();
    let queue = Arc::new(JobQueue::default());
    let sender = JobEventSender {
        tx,
        queue: Arc::clone(&queue),
        changed,
        reserve: None,
    };
    let events = JobEvents {
        rx: Arc::new(AsyncMutex::new(rx)),
        queue: Arc::clone(&queue),
    };
    (sender, events, QueueOwner(queue))
}

struct JobEventSender {
    tx: UnboundedSender<JobEvent>,
    queue: Arc<JobQueue>,
    changed: watch::Sender<()>,
    /// The run a parked reader waited for, spent line by line. Given back
    /// when the reader ends.
    reserve: Option<OwnedSemaphorePermit>,
}

/// Each reader starts without a reserve: permits are per reader.
impl Clone for JobEventSender {
    fn clone(&self) -> Self {
        Self {
            tx: self.tx.clone(),
            queue: Arc::clone(&self.queue),
            changed: self.changed.clone(),
            reserve: None,
        }
    }
}

impl JobEventSender {
    /// Returns false once the job is gone, so the reader can stop.
    async fn send(&mut self, event: JobEvent) -> bool {
        let cost = permits(&event);
        loop {
            if let Some(spent) = self
                .reserve
                .as_mut()
                .and_then(|run| run.split(cost as usize))
            {
                spent.forget();
                break;
            }
            match self.queue.bytes.try_acquire_many(cost) {
                Ok(taken) => {
                    taken.forget();
                    break;
                }
                // The job is gone, so nothing drains the queue and parking
                // would never end. What is left runs to EOF unbounded; a
                // dropped receiver fails the send below.
                Err(TryAcquireError::Closed) => break,
                Err(TryAcquireError::NoPermits) => {}
            }
            // Parks until a whole run is free and keeps it: one wake per
            // drained run instead of one per line, and nothing handed back
            // for the other stream's reader to race for. The leftover goes
            // back first: kept through the park, it plus the other reader's
            // idle run could leave the pool one line short of a run for good.
            self.reserve = None;
            if let Ok(run) = Arc::clone(&self.queue.bytes)
                .acquire_many_owned(JOB_QUEUE_RESUME)
                .await
            {
                self.reserve = Some(run);
            }
        }
        self.tx
            .send(event)
            .inspect(|()| self.changed.send_replace(()))
            .is_ok()
    }

    /// A reader of its own that sends the lines of a piped {stream} as
    /// {event}s until it ends or the job is gone.
    fn spawn_reader(
        &self,
        stream: impl AsyncRead + Unpin + Send + 'static,
        max_line_bytes: u64,
        event: fn(Line) -> JobEvent,
    ) -> JoinHandle<IoResult<()>> {
        let mut sender = self.clone();
        tokio::spawn(async move {
            let mut reader = BufReader::with_capacity(READER_BUF_SIZE, stream);
            let mut cutter = LineCutter::new(Some(max_line_bytes), true);
            loop {
                let buf = reader.fill_buf().await?;
                let line = if buf.is_empty() {
                    let Some(last) = cutter.finish()? else {
                        return Ok(());
                    };
                    last
                } else {
                    let (consumed, line) = cutter.feed(buf)?;
                    reader.consume(consumed);
                    let Some(line) = line else { continue };
                    line
                };
                if !sender.send(event(line)).await {
                    return Ok(());
                }
            }
        })
    }
}

/// Signalling a reaped pid would hit whoever the kernel handed it to next, so
/// skip the jobs their task already reaped. Until then the child is a
/// zombie, and a zombie group leader keeps its pid and pgid off the free list,
/// so the group is still the right target. The flag carries no data of its
/// own, hence `Relaxed`.
fn kill_job(job: &JobMeta) {
    if job.reaped.load(Ordering::Relaxed) {
        return;
    }
    #[cfg(unix)]
    {
        use rustix::process::{Pid, Signal, kill_process_group};
        if let Ok(raw) = i32::try_from(job.pid)
            && let Some(pid) = Pid::from_raw(raw)
        {
            let _ = kill_process_group(pid, Signal::KILL);
        }
    }
    #[cfg(windows)]
    {
        let _ = Command::new("taskkill")
            .args(["/T", "/F", "/PID", &job.pid.to_string()])
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn();
    }
}

/// Fire the job's Lua callback for {event} (if any) and mark the job
/// dead on exit. Shared by `jobwait` and the async dispatch loop so
/// both deliver events identically.
///
/// The callback runs through `call_async`, in a coroutine of its own, so it
/// may suspend (the `theodore.fs.*` helpers park on `spawn_blocking`). Resumed
/// inline from a poll loop, it would die with "attempt to yield across
/// metamethod / C-call boundary" on its first suspension.
pub(crate) async fn deliver_job_event(lua: &Lua, job_id: u32, event: &JobEvent) -> LuaResult<()> {
    let (callback, ceiling) = with_jobs(lua, |store| {
        store.record_event(job_id, event);
        let callback = store
            .callback_key(job_id, event)
            .and_then(|key| lua.registry_value::<Function>(key).ok());
        (callback, store.ceiling(job_id))
    });
    if let JobEvent::Exit(code) = event {
        with_jobs(lua, |store| store.complete(lua, job_id, *code));
    }
    if let Some(callback) = callback {
        let call = match event {
            JobEvent::Stdout(line) | JobEvent::Stderr(line) => {
                // The stream name sits third, where Neovim passes it.
                let stream = if matches!(event, JobEvent::Stdout(_)) {
                    STDOUT_STREAM
                } else {
                    STDERR_STREAM
                };
                let text = lua.create_string(&line.text)?;
                callback.call_async::<()>((job_id, text, stream, line.bytes))
            }
            JobEvent::Exit(code) => callback.call_async::<()>((job_id, *code)),
        };
        Narrowed::under(lua, ceiling, call).await?;
    }
    Ok(())
}
