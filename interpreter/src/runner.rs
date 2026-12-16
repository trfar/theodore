//! Drives the monty interpreter through its execution states.
//! Sync tool calls resolve immediately; async (`await`) calls are batched via `ResolveFutures`
//! and dispatched concurrently through [`AsyncResolver`], with results fed back one by one.
//! The sandbox never touches the OS itself. Every `OsCall` lands in [`OsHost`],
//! which hands file content and new directories to the host's [`FileFn`], and
//! reads metadata and listings from disk only for paths the host cleared.

use std::borrow::Cow;
use std::collections::HashMap;
use std::env::{current_dir, var};
use std::mem;
use std::path::{Component, Path, PathBuf, absolute};
use std::thread;
use std::time::{Duration, Instant};

use monty::{MontyRun, RunProgress};
use monty_types::{
    CompileOptions, ExcType, ExtFunctionResult, MkdirCallArgs, MontyException, MontyFileHandle,
    MontyObject, NameLookupResult, OpenCallArgs, OsFunctionCall, PathStringDataArgs, PrintWriter,
    PrintWriterCallback, ResourceLimits, ResourceTracker, normalize_virtual_path,
};
use serde_json::Value;
use tracing::{debug, warn};

use crate::alloc::SandboxScope;
use crate::convert::{json_to_monty, monty_to_json};
use crate::disk::{self, Cleared};
use crate::error::InterpreterError;

const DEFAULT_MAX_RECURSION: usize = 100;
const SCRIPT_NAME: &str = "agent.py";
const OS_CALLS_DENIED: &str = "OS calls are not permitted";
const BINARY_FILES_UNSUPPORTED: &str = "binary files are not supported, open in text mode";
const EXCLUSIVE_CREATE_UNSUPPORTED: &str = "exclusive creation is not supported, open with 'w'";
const REMOVAL_UNSUPPORTED: &str =
    "removing or renaming files is not supported in the sandbox, use the bash tool";
const HOST_TIME_EXCEEDED: &str =
    "time limit exceeded: sleeps and filesystem queries may add up to the script timeout at most";
const MAX_URANDOM_BYTES: usize = 1024 * 1024;
const VERBATIM_PREFIX: &str = r"\\?\";
/// Environment variables often hold secrets, and nobody approves what a script
/// reads, so it only sees these. The rest read as unset.
const ENV_ALLOWLIST: &[&str] = &[
    "HOME",
    "USER",
    "LOGNAME",
    "SHELL",
    "PATH",
    "LANG",
    "TERM",
    "TMPDIR",
    "USERPROFILE",
    "USERNAME",
    "TEMP",
    "TMP",
];

pub type ToolFn = Box<dyn Fn(&str, Vec<Value>, Vec<(String, Value)>) -> Result<Value, String>>;

pub struct FileWrite {
    pub path: String,
    pub content: String,
    pub append: bool,
}

pub struct DirCreate {
    pub path: String,
    pub parents: bool,
}

pub enum FileOp {
    Read(String),
    Write(FileWrite),
    /// May the script read metadata at this absolute path and list what is
    /// under it?
    Inspect(String),
    /// Always an absolute path that just passed `Inspect`.
    Mkdir(DirCreate),
}

/// `Ok` holds the content for a read and is ignored otherwise.
pub type FileFn = Box<dyn Fn(FileOp) -> Result<String, String>>;

pub struct PendingCall {
    pub call_id: u32,
    pub name: String,
    pub args: Vec<Value>,
    pub kwargs: Vec<(String, Value)>,
}

pub type AsyncResolver =
    Box<dyn Fn(Vec<PendingCall>) -> Result<Vec<(u32, Result<Value, String>)>, InterpreterError>>;

#[derive(Debug)]
pub struct InterpreterResult {
    pub output: Option<Value>,
    pub stdout: String,
}

struct StreamingWriter<'a> {
    buffer: String,
    flushed_pos: usize,
    on_line: &'a mut dyn FnMut(&str),
}

impl PrintWriterCallback for StreamingWriter<'_> {
    fn stdout_write(&mut self, output: Cow<'_, str>) -> Result<(), MontyException> {
        self.buffer.push_str(&output);
        Ok(())
    }

    fn stdout_push(&mut self, ch: char) -> Result<(), MontyException> {
        self.buffer.push(ch);
        if ch == '\n' {
            (self.on_line)(&self.buffer[self.flushed_pos..]);
            self.flushed_pos = self.buffer.len();
        }
        Ok(())
    }
}

/// `preamble` holds imports and helpers; it is compiled ahead of `code` as one
/// script, and tracebacks come back rebased so line 1 is `code` line 1.
pub fn run(
    code: &str,
    preamble: &str,
    tools: &HashMap<String, ToolFn>,
    resolver: Option<&AsyncResolver>,
    files: Option<&FileFn>,
    limits: ResourceLimits,
    on_output: &mut dyn FnMut(&str),
) -> Result<InterpreterResult, InterpreterError> {
    let mut writer = StreamingWriter {
        buffer: String::new(),
        flushed_pos: 0,
        on_line: on_output,
    };
    let preamble = preamble.trim_end_matches('\n');
    let script = if preamble.is_empty() {
        code.to_owned()
    } else {
        format!("{preamble}\n{code}")
    };
    let output = execute(
        script,
        tools,
        resolver,
        files,
        limits,
        &mut PrintWriter::Callback(&mut writer),
    )
    .map_err(|e| {
        let offset = preamble.lines().count();
        match e {
            InterpreterError::Parse(msg) => InterpreterError::Parse(rebase_traceback(&msg, offset)),
            InterpreterError::Runtime(msg) => {
                InterpreterError::Runtime(rebase_traceback(&msg, offset))
            }
            other => other,
        }
    })?;
    Ok(InterpreterResult {
        output,
        stdout: writer.buffer,
    })
}

fn execute(
    script: String,
    tools: &HashMap<String, ToolFn>,
    resolver: Option<&AsyncResolver>,
    files: Option<&FileFn>,
    limits: ResourceLimits,
    print_writer: &mut PrintWriter<'_>,
) -> Result<Option<Value>, InterpreterError> {
    let _sandbox = limits.max_memory.is_some().then(SandboxScope::enter);
    let mut host = OsHost {
        files,
        pending: Vec::new(),
        cwd: sandbox_cwd()?,
        clock: HostClock {
            spent: Duration::ZERO,
            limit: limits.max_total_sleep,
        },
    };
    let result = drive(script, tools, resolver, &mut host, limits, print_writer);
    // CPython closes open files when a script dies, so their writes land even then.
    match (result, host.flush_all()) {
        (result, Ok(())) => result,
        (Ok(_), Err(e)) => Err(e),
        (Err(e), Err(flush_err)) => {
            warn!(error = %flush_err, "buffered file write failed after the run failed");
            Err(e)
        }
    }
}

fn drive(
    script: String,
    tools: &HashMap<String, ToolFn>,
    resolver: Option<&AsyncResolver>,
    host: &mut OsHost<'_>,
    limits: ResourceLimits,
    print_writer: &mut PrintWriter<'_>,
) -> Result<Option<Value>, InterpreterError> {
    let mut runner = MontyRun::new(script, SCRIPT_NAME, vec![], CompileOptions::default())
        .map_err(|e| InterpreterError::Parse(e.to_string()))?;
    runner.set_cwd(&host.cwd);

    let tracker = ResourceTracker::new(limits);

    let mut progress = runner
        .start(vec![], tracker, print_writer.reborrow())
        .map_err(|e| InterpreterError::Runtime(e.to_string()))?;

    let mut pending_calls: HashMap<u32, PendingCall> = HashMap::new();

    loop {
        match progress {
            RunProgress::Complete(obj) => {
                return Ok((obj != MontyObject::none()).then(|| monty_to_json(obj.as_ref())));
            }
            RunProgress::FunctionCall(call) => {
                let name = call.function_name.clone();
                let args_json: Vec<Value> = call.args.args().map(monty_to_json).collect();
                let kwargs_json: Vec<(String, Value)> = call
                    .args
                    .kwargs()
                    .map(|(k, v)| (k.to_string(), monty_to_json(v)))
                    .collect();

                debug!(
                    function = %name,
                    num_args = args_json.len(),
                    num_kwargs = kwargs_json.len(),
                    "interpreter: function call"
                );

                if resolver.is_some() && tools.contains_key(name.as_str()) {
                    let call_id = call.call_id;
                    pending_calls.insert(
                        call_id,
                        PendingCall {
                            call_id,
                            name,
                            args: args_json,
                            kwargs: kwargs_json,
                        },
                    );
                    progress = call
                        .resume_pending(print_writer.reborrow())
                        .map_err(|e| InterpreterError::Runtime(e.to_string()))?;
                } else if let Some(tool_fn) = tools.get(name.as_str()) {
                    host.flush_all()?;
                    let result = tool_fn(&name, args_json, kwargs_json).map_err(|e| {
                        InterpreterError::ToolCall {
                            tool: name.clone(),
                            message: e,
                        }
                    })?;
                    progress = call
                        .resume(json_to_monty(result), print_writer.reborrow())
                        .map_err(|e| InterpreterError::Runtime(e.to_string()))?;
                } else {
                    progress = call
                        .resume(ExtFunctionResult::NotFound(name), print_writer.reborrow())
                        .map_err(|e| InterpreterError::Runtime(e.to_string()))?;
                }
            }
            RunProgress::NameLookup(lookup) => {
                let name = &lookup.name;
                debug!(name = %name, "interpreter: name lookup");

                let result = if tools.contains_key(name.as_str()) {
                    NameLookupResult::Value(MontyObject::function(name.clone(), None))
                } else {
                    NameLookupResult::Undefined
                };

                progress = lookup
                    .resume(result, print_writer.reborrow())
                    .map_err(|e| InterpreterError::Runtime(e.to_string()))?;
            }
            RunProgress::OsCall(mut call) => {
                if host.files.is_none() {
                    return Err(InterpreterError::Sandboxed(OS_CALLS_DENIED.into()));
                }
                // Not `resume_with`, because `serve` may end the run instead.
                // Taking the call out still moves a big write rather than
                // copying it, and `resume` never looks at the placeholder.
                let os_call = mem::replace(&mut call.function_call, OsFunctionCall::GetEnviron);
                let answer = host.serve(os_call)?;
                progress = call
                    .resume(answer, print_writer.reborrow())
                    .map_err(|e| InterpreterError::Runtime(e.to_string()))?;
            }
            RunProgress::ResolveFutures(state) => {
                let resolver = resolver.ok_or_else(|| {
                    InterpreterError::Sandboxed("async operations are not supported".into())
                })?;

                let ids = state.pending_call_ids().to_vec();
                let batch: Vec<PendingCall> = ids
                    .iter()
                    .filter_map(|id| pending_calls.remove(id))
                    .collect();

                host.flush_all()?;
                let resolved = resolver(batch)?;

                let results: Vec<(u32, ExtFunctionResult)> = resolved
                    .into_iter()
                    .map(|(id, result)| match result {
                        Ok(val) => (id, ExtFunctionResult::Return(json_to_monty(val))),
                        Err(msg) => (
                            id,
                            ExtFunctionResult::Error(MontyException::new(
                                ExcType::RuntimeError,
                                Some(msg),
                            )),
                        ),
                    })
                    .collect();

                progress = state
                    .resume(results, print_writer.reborrow())
                    .map_err(|e| InterpreterError::Runtime(e.to_string()))?;
            }
        }
    }
}

/// Keeps what the script writes with `open()` and `pathlib` in memory until
/// someone could look at the file: a tool call, a read, a metadata query at
/// or above it, or the end of the run. A loop of `f.write` then turns into a single host write,
/// and a cancelled run drops what is still waiting here. Paths are matched once
/// made absolute, so `a` and `./a` share one entry and the last write wins.
struct OsHost<'a> {
    files: Option<&'a FileFn>,
    pending: Vec<FileWrite>,
    cwd: String,
    clock: HostClock,
}

impl OsHost<'_> {
    /// `Err` ends the run before the script resumes, see [`Fault`].
    fn serve(&mut self, call: OsFunctionCall) -> Result<ExtFunctionResult, InterpreterError> {
        match self.dispatch(call) {
            Ok(value) => Ok(ExtFunctionResult::Return(value)),
            Err(Fault::Raise(exc)) => Ok(ExtFunctionResult::Error(exc)),
            Err(Fault::Abort(err)) => Err(err),
        }
    }

    fn dispatch(&mut self, call: OsFunctionCall) -> Result<MontyObject, Fault> {
        match call {
            OsFunctionCall::Open(args) => Ok(self.open(args).map_err(os_error)?),
            OsFunctionCall::ReadText(path) => Ok(self
                .read(self.host_path(path.into_string()))
                .map_err(os_error)?),
            OsFunctionCall::WriteText(args) => Ok(self.write(args, false)),
            OsFunctionCall::AppendText(args) => Ok(self.write(args, true)),
            OsFunctionCall::Exists(path) => self.query(&path, |p| disk::probe(p, Path::exists)),
            OsFunctionCall::IsFile(path) => self.query(&path, |p| disk::probe(p, Path::is_file)),
            OsFunctionCall::IsDir(path) => self.query(&path, |p| disk::probe(p, Path::is_dir)),
            OsFunctionCall::IsSymlink(path) => {
                self.query(&path, |p| disk::probe(p, Path::is_symlink))
            }
            OsFunctionCall::Stat(path) => self.query(&path, disk::stat),
            OsFunctionCall::Iterdir(path) => self.query(&path, disk::iterdir),
            OsFunctionCall::Scan(args) => self.query(&args.path, |p| disk::scan(p, &args)),
            OsFunctionCall::Resolve(path) => {
                self.query(&path, |p| Ok(MontyObject::path(resolved(p))))
            }
            OsFunctionCall::Mkdir(args) => self.mkdir(args),
            OsFunctionCall::Absolute(path) => Ok(MontyObject::path(path.into_string())),
            OsFunctionCall::Getenv(args) => {
                Ok(allowed_env_var(&args.key).map_or(args.default, MontyObject::string))
            }
            OsFunctionCall::GetEnviron => Ok(allowed_environ()),
            OsFunctionCall::Urandom(args) => Ok(random_bytes(args.size)?),
            OsFunctionCall::Sleep(delay)
            | OsFunctionCall::SystemSleep(delay)
            | OsFunctionCall::AsyncSleep(delay)
            | OsFunctionCall::AsyncSystemSleep(delay) => self.sleep(delay),
            OsFunctionCall::ReadBytes(_)
            | OsFunctionCall::WriteBytes(_)
            | OsFunctionCall::AppendBytes(_) => Err(runtime_error(BINARY_FILES_UNSUPPORTED).into()),
            OsFunctionCall::CreateExclusive(_) => {
                Err(runtime_error(EXCLUSIVE_CREATE_UNSUPPORTED).into())
            }
            call @ (OsFunctionCall::Unlink(_)
            | OsFunctionCall::Rmdir(_)
            | OsFunctionCall::Rename(_)) => {
                Err(runtime_error(format!("{call}: {REMOVAL_UNSUPPORTED}")).into())
            }
            // Listed by name, so a call that a new monty adds breaks the build
            // here rather than quietly getting a `PermissionError` a walk swallows.
            call @ (OsFunctionCall::DateToday
            | OsFunctionCall::DateTimeNow(_)
            | OsFunctionCall::Time(_)
            | OsFunctionCall::Import(_)
            | OsFunctionCall::ImportStubs(_)) => Err(call.on_no_handler().into()),
            // project sends no host functions or classes the script could ask
            // hints for, so the empty dict is the honest answer.
            OsFunctionCall::GetTypeHints(_) => Ok(MontyObject::dict([])),
        }
    }

    /// The only road to the disk. Waiting writes at or under the path land
    /// first, so the script sees the files it just wrote. The rest stay
    /// queued: flushing them all would turn a report written while checking
    /// files into one append per check. A refusal raises `RuntimeError`, because
    /// walks and globs swallow an `OSError` like CPython does and would show
    /// an empty tree. The host gets the absolute path rather than the script's
    /// spelling, since it would expand `~` or a relative path its own way and
    /// could approve a different file than the one we read.
    fn query<T>(
        &mut self,
        path: &str,
        read: impl FnOnce(&Cleared) -> Result<T, MontyException>,
    ) -> Result<T, Fault> {
        let disk_path = native_path(path, cfg!(windows)).to_owned();
        self.flush_within(&disk_path)?;
        let started = self.clock.admit(Duration::ZERO)?;
        let result = Cleared::new(path, disk_path, |disk| {
            self.call(FileOp::Inspect(disk.to_owned())).map(drop)
        })
        .map_err(runtime_error)
        .and_then(|cleared| read(&cleared));
        self.clock.charge(started);
        Ok(result?)
    }

    /// We look before we create, and that look needs clearance like any other
    /// query. Otherwise `exist_ok` would leak what is on disk behind the host.
    fn mkdir(&mut self, args: MkdirCallArgs) -> Result<MontyObject, Fault> {
        let Some(path) = self.query(&args.path, |p| disk::dir_to_make(p, args.exist_ok))? else {
            return Ok(MontyObject::none());
        };
        self.call(FileOp::Mkdir(DirCreate {
            path,
            parents: args.parents,
        }))
        .map(|_| MontyObject::none())
        .map_err(|e| os_error(e).into())
    }

    fn sleep(&mut self, delay: Duration) -> Result<MontyObject, Fault> {
        let started = self.clock.admit(delay)?;
        thread::sleep(delay);
        self.clock.charge(started);
        Ok(MontyObject::none())
    }

    fn call(&self, op: FileOp) -> Result<String, String> {
        self.files
            .map_or_else(|| Err(OS_CALLS_DENIED.into()), |files| files(op))
    }

    /// Monty leaves what `open()` does to the file up to us. A script can open
    /// with `w` and never write, and the file must still end up empty, so the
    /// open itself queues an empty replacement. A missing file for `r` only
    /// shows up at the first read, which saves reading it twice.
    fn open(&mut self, args: OpenCallArgs) -> Result<MontyObject, String> {
        if args.mode.is_binary() {
            return Err(BINARY_FILES_UNSUPPORTED.into());
        }
        let path = args.path.into_string();
        if args.mode.truncate() {
            self.buffer(FileWrite {
                path: self.host_path(path.clone()),
                content: String::new(),
                append: false,
            });
        }
        Ok(MontyObject::file_handle(MontyFileHandle {
            path,
            mode: args.mode,
            position: 0,
        }))
    }

    fn read(&mut self, path: String) -> Result<MontyObject, String> {
        if let Some(index) = self.pending.iter().position(|w| same_file(&w.path, &path)) {
            self.flush_at(index)?;
        }
        self.call(FileOp::Read(path)).map(MontyObject::string)
    }

    /// Monty moves the file position by the number we return, and text
    /// positions count chars, not bytes.
    fn write(&mut self, args: PathStringDataArgs, append: bool) -> MontyObject {
        let written = args.data.chars().count() as i64;
        self.buffer(FileWrite {
            path: self.host_path(args.path.into_string()),
            content: args.data,
            append,
        });
        MontyObject::int(written)
    }

    fn buffer(&mut self, write: FileWrite) {
        match self
            .pending
            .iter_mut()
            .find(|w| same_file(&w.path, &write.path))
        {
            Some(pending) if write.append => pending.content.push_str(&write.content),
            Some(pending) => *pending = write,
            None => self.pending.push(write),
        }
    }

    /// Stops at the first failure. The files after it stay queued, so the
    /// final flush at the end of the run still writes them.
    fn flush_all(&mut self) -> Result<(), InterpreterError> {
        while !self.pending.is_empty() {
            self.flush_at(0).map_err(InterpreterError::FileWrite)?;
        }
        Ok(())
    }

    fn flush_within(&mut self, dir: &str) -> Result<(), InterpreterError> {
        while let Some(index) = self.pending.iter().position(|w| is_within(&w.path, dir)) {
            self.flush_at(index).map_err(InterpreterError::FileWrite)?;
        }
        Ok(())
    }

    /// The error names the path because it often shows up far from the
    /// `write` that caused it.
    fn flush_at(&mut self, index: usize) -> Result<(), String> {
        let write = self.pending.remove(index);
        let path = write.path.clone();
        self.call(FileOp::Write(write))
            .map(drop)
            .map_err(|e| format!("{path}: {e}"))
    }

    fn host_path(&self, sandbox: String) -> String {
        written_path(&self.cwd, sandbox, cfg!(windows))
    }
}

/// How an OS call fails. A problem with the path the script asked about is
/// raised in the script, like CPython does. Anything else ends the run, since
/// the script could catch it, and a walk or glob would swallow it as an
/// `OSError` (`TimeoutError` is one) and quietly lose a failed buffered write.
enum Fault {
    Raise(MontyException),
    Abort(InterpreterError),
}

impl From<MontyException> for Fault {
    fn from(exc: MontyException) -> Self {
        Self::Raise(exc)
    }
}

impl From<InterpreterError> for Fault {
    fn from(err: InterpreterError) -> Self {
        Self::Abort(err)
    }
}

/// Monty's clock stands still while the host works, so sleeps and disk queries
/// would be free, and a loop of them could run forever. They share this budget
/// instead, and going over ends the run like the timeout does. Reads and writes
/// stay out of it because they go through tools, which keep their own time and
/// may sit on a permission prompt.
struct HostClock {
    spent: Duration,
    limit: Option<Duration>,
}

impl HostClock {
    /// A zero-length disk query is still refused once the budget is spent.
    fn admit(&self, upcoming: Duration) -> Result<Instant, InterpreterError> {
        let over = self.limit.is_some_and(|limit| {
            self.spent >= limit || self.spent.saturating_add(upcoming) > limit
        });
        if over {
            return Err(InterpreterError::Runtime(HOST_TIME_EXCEEDED.into()));
        }
        Ok(Instant::now())
    }

    fn charge(&mut self, started: Instant) {
        self.spent = self.spent.saturating_add(started.elapsed());
    }
}

/// Monty resolves relative paths against its own POSIX cwd, so it gets the
/// process cwd: `os.getcwd()` is then the real one.
fn sandbox_cwd() -> Result<String, InterpreterError> {
    current_dir()
        .map(|dir| to_sandbox_cwd(&dir.to_string_lossy(), cfg!(windows)))
        .map_err(|e| InterpreterError::Runtime(format!("cannot resolve cwd: {e}")))
}

/// Canonical like monty keeps it, so [`written_path`] can strip it. Windows
/// `C:\proj` becomes `/C:/proj`, which monty accepts as an absolute path.
fn to_sandbox_cwd(host: &str, windows: bool) -> String {
    let posix = if windows {
        Cow::Owned(format!("/{}", host.replace('\\', "/")))
    } else {
        Cow::Borrowed(host)
    };
    normalize_virtual_path(&posix).into_owned()
}

/// Monty prepends its cwd to every path not starting with `/`, without
/// normalizing, so cutting it back off gives the path as the script wrote it.
/// That is what the host tools expect: they expand `~`, resolve relative paths
/// and Windows drive paths themselves, and permission rules match the spelling.
fn written_path(cwd: &str, sandbox: String, windows: bool) -> String {
    let written = sandbox.strip_prefix(cwd).and_then(|rest| {
        if cwd.ends_with('/') {
            Some(rest)
        } else {
            rest.strip_prefix('/')
        }
    });
    match written {
        Some(written) => written.to_owned(),
        None => native_path(&sandbox, windows).to_owned(),
    }
}

/// The OS spelling of an absolute sandbox path: a Windows drive path loses
/// the `/` that [`to_sandbox_cwd`] put in front of it.
fn native_path(sandbox: &str, windows: bool) -> &str {
    match sandbox.strip_prefix('/') {
        Some(rest) if windows && is_drive_path(rest) => rest,
        _ => sandbox,
    }
}

fn resolved(path: &Cleared) -> String {
    let real = disk::resolve(path);
    let real = real.to_string_lossy();
    let real = real.strip_prefix(VERBATIM_PREFIX).unwrap_or(&real);
    to_sandbox_cwd(real, cfg!(windows))
}

fn allowed_env_var(key: &str) -> Option<String> {
    ENV_ALLOWLIST
        .contains(&key)
        .then(|| var(key).ok())
        .flatten()
}

fn allowed_environ() -> MontyObject {
    MontyObject::dict(ENV_ALLOWLIST.iter().filter_map(|&key| {
        let value = var(key).ok()?;
        Some((MontyObject::string(key), MontyObject::string(value)))
    }))
}

fn random_bytes(size: u64) -> Result<MontyObject, MontyException> {
    let len = usize::try_from(size)
        .ok()
        .filter(|&len| len <= MAX_URANDOM_BYTES)
        .ok_or_else(|| {
            MontyException::new(
                ExcType::ValueError,
                Some(format!(
                    "os.urandom returns at most {MAX_URANDOM_BYTES} bytes"
                )),
            )
        })?;
    let mut bytes = vec![0; len];
    getrandom::fill(&mut bytes).map_err(|e| os_error(e.to_string()))?;
    Ok(MontyObject::bytes(bytes))
}

fn os_error(message: String) -> MontyException {
    MontyException::new(ExcType::OSError, Some(message))
}

fn runtime_error(message: impl Into<String>) -> MontyException {
    MontyException::new(ExcType::RuntimeError, Some(message.into()))
}

fn is_drive_path(path: &str) -> bool {
    matches!(path.as_bytes(), [drive, b':', ..] if drive.is_ascii_alphabetic())
}

/// Lexical only, like the host tools resolve paths, so symlinks still differ.
fn same_file(a: &str, b: &str) -> bool {
    a == b || matches!((absolute(a), absolute(b)), (Ok(a), Ok(b)) if a == b)
}

/// Lexical too. The host expands a written `~` its own way, so such a path,
/// or one we cannot make absolute, counts as inside: a missed flush would show
/// the script a stale disk.
fn is_within(written: &str, dir: &str) -> bool {
    if written.starts_with('~') {
        return true;
    }
    match (lexical_absolute(written), lexical_absolute(dir)) {
        (Some(written), Some(dir)) => written.starts_with(dir),
        _ => true,
    }
}

fn lexical_absolute(path: &str) -> Option<PathBuf> {
    let mut normal = PathBuf::new();
    for component in absolute(path).ok()?.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                normal.pop();
            }
            other => normal.push(other),
        }
    }
    Some(normal)
}

/// Monty counts lines in the whole script, so user frames come back
/// `preamble_lines` too high. Preamble frames are dropped along with their
/// source excerpt: the caller never wrote those lines, so pointing at them only
/// sends it hunting through code it cannot see.
fn rebase_traceback(msg: &str, preamble_lines: usize) -> String {
    let prefix = format!("  File \"{SCRIPT_NAME}\", line ");
    let mut kept: Vec<Cow<'_, str>> = Vec::new();
    let mut in_preamble_frame = false;
    for line in msg.lines() {
        match line.strip_prefix(&prefix).and_then(split_line_number) {
            Some((number, rest)) => {
                in_preamble_frame = number <= preamble_lines;
                if !in_preamble_frame {
                    kept.push(format!("{prefix}{}{rest}", number - preamble_lines).into());
                }
            }
            None if in_preamble_frame && line.starts_with(' ') => {}
            None => {
                in_preamble_frame = false;
                kept.push(line.into());
            }
        }
    }
    kept.join("\n")
}

fn split_line_number(rest: &str) -> Option<(usize, &str)> {
    let end = rest
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(rest.len());
    rest[..end].parse().ok().map(|n| (n, &rest[end..]))
}

pub fn limits(timeout: Duration, max_memory: usize) -> ResourceLimits {
    ResourceLimits::default()
        .max_feed_duration(timeout)
        // Monty leaves enforcing this to the host, see `HostClock`.
        .max_total_sleep(timeout)
        .max_memory(max_memory)
        .max_recursion_depth(DEFAULT_MAX_RECURSION)
}
