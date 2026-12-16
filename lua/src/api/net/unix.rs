//! Unix domain sockets for `theodore.net`, built on Unix only.
//!
//! They need the `run` permission: a plugin that can start a process already
//! reaches every socket its user can, through `socat` or `nc -U`.

use std::cell::RefCell;
use std::collections::HashMap;
use std::fs;
use std::future::poll_fn;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, Weak};
use std::task::Poll;
use std::time::Duration;

use lua_macro::{lua_class, lua_fn, lua_table};
use mlua::{Lua, Result as LuaResult, Table, UserDataRef};
use tokio::net::{UnixListener, UnixStream};
use tokio::sync::{Mutex as AsyncMutex, Notify};
use tokio::time::timeout;

use super::{Conn, Stream, connect_timeout_secs};
use crate::api::fs::expand_tilde;
use crate::api::util::pair::{Pair, err_pair, try_pair};
use crate::plugin_permissions::PluginPermissions;

const ACCEPT_IN_PROGRESS: &str = "accept already in progress";

/// Every listener in this process, by path. `/reload` loads the new host's
/// plugins before the old host is gone, so a plugin listening on its usual
/// path would find it still taken by its own old copy: `listen_unix` takes
/// over a path the same plugin holds, and leaves anyone else's alone.
static LISTENING: LazyLock<Mutex<HashMap<PathBuf, Weak<ListenerState>>>> =
    LazyLock::new(Mutex::default);
/// Held from looking a path up to registering its new listener, so two hosts
/// listening on one path at once cannot both find it free and race to bind.
static TAKEOVER: Mutex<()> = Mutex::new(());

thread_local! {
    /// Like `PLUGIN_CONNS`: unload closes a listener a plugin keeps in a plain
    /// variable, and the refs are weak so the GC can still close it first.
    static PLUGIN_LISTENERS: RefCell<HashMap<Arc<str>, Vec<Weak<ListenerState>>>> = RefCell::default();
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

fn absolute(path: &str) -> Result<PathBuf, String> {
    let path = expand_tilde(path);
    if path.is_absolute() {
        Ok(path)
    } else {
        Err(format!("{} is not an absolute path", path.display()))
    }
}

/// Connect to the Unix socket at {path}.
///
/// {opts} fields:
///   `timeout` (integer) Connect timeout in seconds, max 60 (default 10).
///     0 means the default.
///
/// @param path string Absolute path of the socket, or one starting with `~/`.
/// @param opts table? Options (see above).
/// @return (theodore.net.Conn?, string?) The connection, or nil plus an error string.
/// @example
/// theodore.async.spawn(function()
///   local conn, err = theodore.net.connect_unix("/run/user/1000/app/control.sock")
///   if not conn then return theodore.log.error(err) end
///   conn:write("status\n")
///   print(conn:read())
///   conn:close()
/// end)
#[lua_fn(guard = Run)]
async fn connect_unix(
    _lua: Lua,
    #[ctx] plugin: Arc<str>,
    path: String,
    opts: Option<Table>,
) -> LuaResult<Pair<Conn>> {
    let secs = connect_timeout_secs(opts.as_ref())?;
    let path = try_pair!(absolute(&path));
    let stream = match timeout(Duration::from_secs(secs), UnixStream::connect(&path)).await {
        Ok(Ok(stream)) => stream,
        Ok(Err(e)) => {
            return Ok(err_pair(format!(
                "cannot connect to {}: {e}",
                path.display()
            )));
        }
        Err(_) => {
            return Ok(err_pair(format!(
                "connect to {} timed out after {secs}s",
                path.display()
            )));
        }
    };
    Ok((Some(Conn::track(plugin, Stream::Unix(stream))), None))
}

/// Listen on the Unix socket at {path}.
///
/// Fails if a file exists at {path}, so remove a stale socket first. The one
/// exception is a path this plugin already listens on, which it takes over,
/// so it can listen again after `/reload`. Keep the socket in a directory
/// only your user can write, so no other user can swap the file.
///
/// @param path string Absolute path of the socket, or one starting with `~/`.
/// @return (theodore.net.Listener?, string?) The listener, or nil plus an error string.
/// @example
/// theodore.async.spawn(function()
///   local listener = assert(theodore.net.listen_unix("/run/user/1000/app/inbox.sock"))
///   while true do
///     local conn = listener:accept()
///     if not conn then break end
///     print(conn:read())
///     conn:close()
///   end
/// end)
#[lua_fn(guard = Run)]
fn listen_unix(_lua: &Lua, #[ctx] plugin: Arc<str>, path: String) -> LuaResult<Pair<Listener>> {
    let path = try_pair!(absolute(&path));
    let _takeover = lock(&TAKEOVER);
    let previous = lock(&LISTENING).get(&path).and_then(Weak::upgrade);
    if let Some(previous) = previous.filter(|old| old.plugin == plugin) {
        previous.close();
    }
    let listener = try_pair!(
        UnixListener::bind(&path).map_err(|e| format!("cannot listen on {}: {e}", path.display()))
    );
    let identity = try_pair!(
        fs::symlink_metadata(&path)
            .map(|meta| (meta.dev(), meta.ino()))
            .map_err(|e| format!("cannot listen on {}: {e}", path.display()))
    );
    let state = Arc::new(ListenerState {
        socket: Mutex::new(Some(listener)),
        path,
        identity,
        plugin: Arc::clone(&plugin),
        wake: Notify::new(),
        accepting: AsyncMutex::new(()),
    });
    lock(&LISTENING).insert(state.path.clone(), Arc::downgrade(&state));
    PLUGIN_LISTENERS.with_borrow_mut(|listeners| {
        let open = listeners.entry(plugin).or_default();
        open.retain(|listener| listener.strong_count() > 0);
        open.push(Arc::downgrade(&state));
    });
    Ok((Some(Listener(state)), None))
}

pub(super) fn close_plugin_listeners(plugin: &str) {
    let listeners = PLUGIN_LISTENERS.with_borrow_mut(|listeners| listeners.remove(plugin));
    for listener in listeners.iter().flatten().filter_map(Weak::upgrade) {
        listener.close();
    }
}

struct ListenerState {
    /// `None` once closed. Held for the whole close: a new host taking the
    /// path over waits here until the old one's file is gone.
    socket: Mutex<Option<UnixListener>>,
    path: PathBuf,
    identity: (u64, u64),
    plugin: Arc<str>,
    wake: Notify,
    accepting: AsyncMutex<()>,
}

impl ListenerState {
    fn close(&self) {
        let mut socket = lock(&self.socket);
        if socket.take().is_none() {
            return;
        }
        self.wake.notify_waiters();
        remove_if_still_ours(&self.path, self.identity);
        let mut listening = lock(&LISTENING);
        if listening
            .get(&self.path)
            .is_some_and(|entry| std::ptr::eq(entry.as_ptr(), self))
        {
            listening.remove(&self.path);
        }
    }

    async fn accept(&self) -> Result<Option<UnixStream>, String> {
        let closed = || lock(&self.socket).is_none();
        if closed() {
            return Ok(None);
        }
        let Ok(_turn) = self.accepting.try_lock() else {
            return if closed() {
                Ok(None)
            } else {
                Err(ACCEPT_IN_PROGRESS.to_owned())
            };
        };
        let woken = self.wake.notified();
        tokio::pin!(woken);
        woken.as_mut().enable();
        if closed() {
            return Ok(None);
        }
        let accepted = poll_fn(|cx| match lock(&self.socket).as_ref() {
            Some(socket) => socket.poll_accept(cx).map(Some),
            None => Poll::Ready(None),
        });
        tokio::select! {
            () = &mut woken => Ok(None),
            accepted = accepted => match accepted {
                Some(Ok((stream, _))) => Ok(Some(stream)),
                Some(Err(_)) | None if closed() => Ok(None),
                Some(Err(e)) => Err(format!("accept failed: {e}")),
                None => Ok(None),
            },
        }
    }
}

/// Best effort: a process that swaps the path between this check and the
/// removal wins, which is why a listening plugin keeps its socket in a
/// directory only its user can write.
fn remove_if_still_ours(path: &Path, identity: (u64, u64)) {
    let ours = fs::symlink_metadata(path).is_ok_and(|meta| (meta.dev(), meta.ino()) == identity);
    if ours && let Err(error) = fs::remove_file(path) {
        tracing::warn!(path = %path.display(), %error, "cannot remove a closed socket file");
    }
}

pub(crate) struct Listener(Arc<ListenerState>);

impl Drop for Listener {
    fn drop(&mut self) {
        self.0.close();
    }
}

/// Wait for the next client and return its connection. Returns `nil, nil`
/// once the listener is closed, also when it closes during the wait.
/// Only one `accept` at a time: a second one while one waits returns an
/// error.
///
/// @return (theodore.net.Conn?, string?) The connection, nil plus an error string, or nil, nil once closed.
/// @example
/// local conn, err = listener:accept()
/// if err then return theodore.log.error(err) end
/// if not conn then print("listener closed") end
#[lua_fn]
async fn accept(_lua: Lua, this: UserDataRef<Listener>) -> LuaResult<Pair<Conn>> {
    let state = Arc::clone(&this.0);
    drop(this);
    match state.accept().await {
        Ok(Some(stream)) => {
            let conn = Conn::track(Arc::clone(&state.plugin), Stream::Unix(stream));
            Ok((Some(conn), None))
        }
        Ok(None) => Ok((None, None)),
        Err(e) => Ok(err_pair(e)),
    }
}

/// Stop listening and remove the socket file. A pending `accept` returns
/// `nil, nil`. Extra calls do nothing.
///
/// @return
#[lua_fn(name = "close")]
fn listener_close(_lua: &Lua, this: &Listener) -> LuaResult<()> {
    this.0.close();
    Ok(())
}

lua_class! {
    /// A Unix socket listener opened by `theodore.net.listen_unix`.
    ///
    /// It closes and removes its socket file on `:close()`, when the handle
    /// is garbage collected, and when the plugin unloads.
    "theodore.net.Listener" => Listener, LISTENER_DOCS [accept, listener_close]
}

lua_table! {
    extend "theodore.net" => pub(crate) fn add_unix_methods(perms: &PluginPermissions, plugin: Arc<str>), DOCS [
        connect_unix(perms, plugin),
        listen_unix(perms, plugin),
    ]
}
