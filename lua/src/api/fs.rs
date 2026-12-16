use std::cell::RefCell;
use std::cmp::Reverse;
use std::collections::{HashMap, HashSet};
use std::fs::{File, FileType, ReadDir};
use std::io::{
    BufRead, BufReader, Error as IoError, ErrorKind, Read, Result as IoResult, Seek, SeekFrom,
};
use std::mem;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::UNIX_EPOCH;

use agent::tools::grep::{GrepParams, GrepResults, grep_count, grep_search};
use agent::{FileQuery, FileReader, Ranked};
use lua_macro::{lua_fn, lua_table};
use mlua::{Buffer, Lua, Result as LuaResult, Table, Value};
use tokio::task::spawn_blocking;
use tracing::warn;

use crate::agent_autocmd::HostEvent;
use crate::api::util::convert::{TableExt, bytes_arg};
use crate::api::util::pair::{Pair, err_pair, pair, try_pair};
use crate::loader::EventHandle;
use crate::plugin_permissions::PluginPermissions;
use crate::runtime::LUA_MEMORY_LIMIT;

/// All plugins share one Lua heap, and callers often copy what they read. So a
/// big read fails here with a clear error, before it can run some other tool
/// out of memory.
pub(crate) const MAX_READ_BYTES: u64 = LUA_MEMORY_LIMIT as u64 / 8;
const _: () = assert!(
    MAX_READ_BYTES == 64 * 1024 * 1024,
    "the Lua API docs and plugin option descs say 64 MiB, change them too"
);
const NON_UTF8_CONTENT_ERR: &str = "non-utf8 content; use read_bytes";
const SCAN_CHUNK: usize = 64 * 1024;
pub(crate) const LINE_CUT_MARKER: &str = "...";

pub(crate) fn expand_tilde(path: &str) -> PathBuf {
    storage::paths::expand_tilde(Path::new(path))
}

fn make_absolute(path: &str) -> Result<PathBuf, String> {
    let p = expand_tilde(path);
    if p.is_absolute() {
        Ok(p)
    } else {
        std::env::current_dir()
            .map(|cwd| cwd.join(&p))
            .map_err(|e| format!("cannot resolve cwd: {e}"))
    }
}

fn path_to_string(p: &Path) -> LuaResult<String> {
    p.to_str()
        .map(|s| s.to_owned())
        .ok_or_else(|| mlua::Error::runtime("non-utf8 path"))
}

fn filetype_str(ft: &FileType) -> &'static str {
    if ft.is_file() {
        "file"
    } else if ft.is_dir() {
        "directory"
    } else if ft.is_symlink() {
        "link"
    } else {
        "unknown"
    }
}

fn collect_dir_entries(
    base: &Path,
    entries: ReadDir,
    depth: u32,
    max_depth: u32,
    visited: &mut HashSet<PathBuf>,
    out: &mut Vec<(String, &'static str)>,
) {
    for entry in entries.flatten() {
        let path = entry.path();
        let name = match path.strip_prefix(base).ok().and_then(|p| p.to_str()) {
            Some(s) => s.to_owned(),
            None => continue,
        };
        let (type_str, is_dir) = match entry.file_type() {
            Ok(ft) if ft.is_symlink() => match std::fs::metadata(&path) {
                Ok(meta) => (filetype_str(&meta.file_type()), meta.is_dir()),
                Err(_) => ("link", false),
            },
            Ok(ft) => (filetype_str(&ft), ft.is_dir()),
            Err(_) => ("unknown", false),
        };
        out.push((name, type_str));
        if is_dir && depth < max_depth {
            let canonical = match path.canonicalize() {
                Ok(c) => c,
                Err(_) => continue,
            };
            if visited.insert(canonical)
                && let Ok(children) = std::fs::read_dir(&path)
            {
                collect_dir_entries(base, children, depth + 1, max_depth, visited, out);
            }
        }
    }
}

async fn read_file(path: PathBuf, max_bytes: u64) -> IoResult<Vec<u8>> {
    spawn_blocking(move || {
        let too_large = || {
            IoError::new(
                ErrorKind::FileTooLarge,
                format!("file exceeds the {max_bytes}-byte read limit"),
            )
        };
        let file = File::open(path)?;
        let size = file.metadata()?.len();
        if size > max_bytes {
            return Err(too_large());
        }

        // Files can grow, and some streams report a size of zero.
        let mut bytes = Vec::with_capacity(size as usize);
        file.take(max_bytes + 1).read_to_end(&mut bytes)?;
        if bytes.len() as u64 > max_bytes {
            return Err(too_large());
        }
        Ok(bytes)
    })
    .await
    .map_err(IoError::other)?
}

fn too_large() -> IoError {
    IoError::new(
        ErrorKind::FileTooLarge,
        format!("file exceeds the {MAX_READ_BYTES}-byte read limit"),
    )
}

fn non_utf8() -> IoError {
    IoError::new(ErrorKind::InvalidData, NON_UTF8_CONTENT_ERR)
}

/// Read a window of bytes from the file at `path`.
///
/// A negative `offset` counts back from the end of the file. `len` caps how many
/// bytes are read; omit it to read to the end of the file.
fn read_byte_window(path: &Path, offset: i64, len: Option<u64>) -> IoResult<Vec<u8>> {
    let mut file = File::open(path)?;
    let start = if offset < 0 {
        file.metadata()?.len().saturating_sub(offset.unsigned_abs())
    } else {
        offset as u64
    };
    file.seek(SeekFrom::Start(start))?;

    let mut buf = Vec::new();
    file.take(len.unwrap_or(u64::MAX).min(MAX_READ_BYTES + 1))
        .read_to_end(&mut buf)?;
    if buf.len() as u64 > MAX_READ_BYTES {
        return Err(too_large());
    }
    Ok(buf)
}

/// Byte offset where the last `lines` lines of `file` start, found by scanning
/// back from the end in `chunk_size` reads. A trailing newline does not open a
/// new line, so the last line of `a\nb\n` is `b\n`.
fn tail_start(file: &mut File, size: u64, lines: u64, chunk_size: usize) -> IoResult<u64> {
    let mut buf = vec![0; chunk_size];
    let mut remaining = lines;
    let mut end = size;
    while end > 0 {
        let len = end.min(chunk_size as u64) as usize;
        let pos = end - len as u64;
        file.seek(SeekFrom::Start(pos))?;
        file.read_exact(&mut buf[..len])?;
        let mut chunk = &buf[..len];
        if end == size {
            chunk = chunk.strip_suffix(b"\n").unwrap_or(chunk);
        }
        while let Some(newline) = chunk.iter().rposition(|&b| b == b'\n') {
            remaining -= 1;
            if remaining == 0 {
                return Ok(pos + newline as u64 + 1);
            }
            chunk = &chunk[..newline];
        }
        end = pos;
    }
    Ok(0)
}

/// Read up to `limit` lines, failing once the returned text passes `MAX_READ_BYTES`.
fn take_lines(mut reader: impl BufRead, limit: Option<u64>) -> IoResult<String> {
    let mut out = Vec::new();
    let mut taken = 0u64;
    while limit.is_none_or(|l| taken < l) {
        let budget = MAX_READ_BYTES + 1 - out.len() as u64;
        if reader.by_ref().take(budget).read_until(b'\n', &mut out)? == 0 {
            break;
        }
        if out.len() as u64 > MAX_READ_BYTES {
            return Err(too_large());
        }
        taken += 1;
    }
    String::from_utf8(out).map_err(|_| non_utf8())
}

/// Skips up to `n` lines and returns how many it skipped. A trailing newline
/// ends the last line instead of starting a new one, so `a\nb\n` has 2 lines.
fn skip_lines(reader: &mut impl BufRead, n: u64) -> IoResult<u64> {
    let mut skipped = 0;
    while skipped < n && reader.skip_until(b'\n')? > 0 {
        skipped += 1;
    }
    Ok(skipped)
}

#[derive(Clone)]
#[cfg_attr(test, derive(Debug, PartialEq))]
pub(crate) struct Line {
    pub text: String,
    /// Its length before any cut, so a caller can say how much was dropped.
    pub bytes: u64,
}

impl From<String> for Line {
    fn from(text: String) -> Self {
        let bytes = text.len() as u64;
        Self { text, bytes }
    }
}

/// Cuts lines out of bytes fed in whatever slices a reader has at hand, so a
/// sync and an async reader cut them alike. A line comes without its `\n` or
/// `\r\n`. A line over `max_bytes` is cut and gets [`LINE_CUT_MARKER`]. Only
/// the kept bytes are buffered, so `max_bytes` is capped at [`MAX_READ_BYTES`]
/// here and no caller can ask for more. The rest of the line is skipped without
/// ever landing in memory, which is how a file that is one 300 MB line still
/// pages fine. Without `max_bytes`, a line over [`MAX_READ_BYTES`] fails.
/// Bytes that are not UTF-8 fail, or become U+FFFD when `lossy`.
pub(crate) struct LineCutter {
    /// `None` fails a line instead of cutting it.
    max_bytes: Option<usize>,
    lossy: bool,
    kept: Vec<u8>,
    /// The current line's bytes so far, kept or skipped.
    seen: u64,
    ends_in_cr: bool,
}

impl LineCutter {
    pub(crate) fn new(max_bytes: Option<u64>, lossy: bool) -> Self {
        Self {
            max_bytes: max_bytes.map(|max| max.min(MAX_READ_BYTES) as usize),
            lossy,
            kept: Vec::new(),
            seen: 0,
            ends_in_cr: false,
        }
    }

    fn keep(&self) -> usize {
        self.max_bytes.unwrap_or(MAX_READ_BYTES as usize)
    }

    /// Takes `buf` up to and including its first `\n`, and returns how many
    /// bytes it took and the line that `\n` ended.
    pub(crate) fn feed(&mut self, buf: &[u8]) -> IoResult<(usize, Option<Line>)> {
        let newline = buf.iter().position(|b| *b == b'\n');
        let rest = newline.map_or(buf, |newline| &buf[..newline]);
        let room = self.keep().saturating_sub(self.kept.len());
        self.kept.extend_from_slice(&rest[..room.min(rest.len())]);
        self.seen += rest.len() as u64;
        self.ends_in_cr = rest.last().map_or(self.ends_in_cr, |last| *last == b'\r');
        // Don't wait for a `\n` that `/dev/zero` never sends. One byte past the
        // cap can still be the `\r` of a `\r\n`, which does not count.
        if self.max_bytes.is_none() && self.seen > self.keep() as u64 + 1 {
            return Err(too_large());
        }
        match newline {
            Some(newline) => Ok((newline + 1, Some(self.take()?))),
            None => Ok((buf.len(), None)),
        }
    }

    /// The last line, when the bytes end without a `\n`.
    pub(crate) fn finish(&mut self) -> IoResult<Option<Line>> {
        (self.seen > 0).then(|| self.take()).transpose()
    }

    fn take(&mut self) -> IoResult<Line> {
        let bytes = self.seen - u64::from(self.ends_in_cr);
        let mut line = mem::take(&mut self.kept);
        (self.seen, self.ends_in_cr) = (0, false);
        if bytes > self.keep() as u64 {
            if self.max_bytes.is_none() {
                return Err(too_large());
            }
            // An error with no length is a char the cut split in half, so drop what is left of it.
            let split_char = line
                .utf8_chunks()
                .last()
                .map(|chunk| chunk.invalid())
                .filter(|tail| std::str::from_utf8(tail).is_err_and(|e| e.error_len().is_none()))
                .map_or(0, <[u8]>::len);
            line.truncate(line.len() - split_char);
            line.extend_from_slice(LINE_CUT_MARKER.as_bytes());
        } else {
            line.truncate(bytes as usize);
        }
        let text = match String::from_utf8(line) {
            Ok(text) => text,
            Err(e) if self.lossy => String::from_utf8_lossy(e.as_bytes()).into_owned(),
            Err(_) => return Err(non_utf8()),
        };
        Ok(Line { text, bytes })
    }
}

/// The next line from `reader`, cut by a [`LineCutter`], or `None` at the end
/// of the file.
fn next_line(
    reader: &mut impl BufRead,
    max_bytes: Option<u64>,
    lossy: bool,
) -> IoResult<Option<Line>> {
    let mut cutter = LineCutter::new(max_bytes, lossy);
    loop {
        let buf = match reader.fill_buf() {
            Ok(buf) => buf,
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        if buf.is_empty() {
            return cutter.finish();
        }
        let (consumed, line) = cutter.feed(buf)?;
        reader.consume(consumed);
        if line.is_some() {
            return Ok(line);
        }
    }
}

/// A line of a page that `max_line_bytes` cut.
#[derive(Debug, PartialEq)]
struct CutLine {
    /// 1-based, in the file.
    line: u64,
    /// Its length before the cut.
    bytes: u64,
}

#[derive(Debug)]
struct LinePage {
    lines: Vec<String>,
    cut: Vec<CutLine>,
    total: Option<u64>,
}

struct PageQuery {
    /// 1-based, so `0` also starts at the first line.
    offset: u64,
    limit: Option<u64>,
    max_line_bytes: Option<u64>,
    /// Reads on past the page to count every line in the file.
    count: bool,
}

impl Default for PageQuery {
    fn default() -> Self {
        Self {
            offset: 1,
            limit: None,
            max_line_bytes: None,
            count: true,
        }
    }
}

impl PageQuery {
    fn from_opts(opts: Option<&Table>) -> LuaResult<Self> {
        let Some(opts) = opts else {
            return Ok(Self::default());
        };
        Ok(Self {
            offset: opts.opt("offset")?.unwrap_or(1),
            limit: opts.opt::<u64>("limit")?.filter(|l| *l > 0),
            max_line_bytes: opts.opt_nonzero("max_line_bytes")?,
            count: opts.opt_bool("count").unwrap_or(true),
        })
    }
}

/// Returns the page and, when the query counts, the total lines in the file.
/// Both come from one pass, so they always agree even on a log that grows
/// while we read it. Only the page itself is ever held in memory.
fn read_line_page(mut reader: impl BufRead, query: &PageQuery) -> IoResult<LinePage> {
    let skipped = skip_lines(&mut reader, query.offset.saturating_sub(1))?;
    let mut lines = Vec::new();
    let mut cut = Vec::new();
    let mut bytes = 0;
    while query.limit.is_none_or(|l| (lines.len() as u64) < l)
        && let Some(Line {
            text: line,
            bytes: full_bytes,
        }) = next_line(&mut reader, query.max_line_bytes, false)?
    {
        // A line costs its `String` here and a string and a table slot in Lua,
        // so even a file of empty lines has to run into the limit.
        bytes += (line.len() + size_of::<String>()) as u64;
        if bytes > MAX_READ_BYTES {
            return Err(too_large());
        }
        lines.push(line);
        if query
            .max_line_bytes
            .is_some_and(|max| full_bytes > max.min(MAX_READ_BYTES))
        {
            cut.push(CutLine {
                line: skipped + lines.len() as u64,
                bytes: full_bytes,
            });
        }
    }
    let total = if query.count {
        Some(skipped + lines.len() as u64 + skip_lines(&mut reader, u64::MAX)?)
    } else {
        None
    };
    Ok(LinePage { lines, cut, total })
}

/// Read a window of lines from the file at `path`.
///
/// `offset` is a 1-based line number; a negative `offset` counts back from the last
/// line, so `-1` starts at the last line. `limit` caps how many lines are read;
/// omit it to read every line from `offset`. The result holds the file's own text
/// for those lines, so a window over the whole file equals a plain read. Skipped
/// lines never count toward the read limit.
fn read_line_window(
    path: &Path,
    offset: i64,
    limit: Option<u64>,
    tail_chunk_size: usize,
) -> IoResult<String> {
    let mut file = File::open(path)?;
    if offset < 0 {
        let size = file.metadata()?.len();
        let start = tail_start(&mut file, size, offset.unsigned_abs(), tail_chunk_size)?;
        file.seek(SeekFrom::Start(start))?;
        return take_lines(BufReader::new(file.take(size - start)), limit);
    }
    let mut reader = BufReader::new(file);
    skip_lines(&mut reader, (offset as u64).saturating_sub(1))?;
    take_lines(reader, limit)
}

/// Read the file at {path} as a UTF-8 string. Pass {opts} to read only some
/// lines, such as the end of a log.
/// Returns nil plus an error message if the text read is over 64 MiB or not
/// valid UTF-8. Skipped lines do not count, so tailing a huge log works.
/// Use `read_bytes` for binary files.
///
/// @param path string Absolute or relative file path. `~/` is expanded to the home directory.
/// @param opts table? `offset` is the 1-based line to start at (default 1). A negative value counts back from the end, so `-50` reads the last 50 lines. An offset past the end returns an empty string. `limit` is the max number of lines, `0` or omitted reads to the end.
/// @return (string?, string?) File contents, or nil plus an error message.
/// @example
/// local text, err = theodore.fs.read("config.toml")
/// if err then
///   theodore.log.warn("could not read config: " .. err)
///   return
/// end
/// local tail = theodore.fs.read("server.log", { offset = -50 })
#[lua_fn(guard = FsRead)]
async fn read(_lua: Lua, path: String, opts: Option<Table>) -> LuaResult<Pair<String>> {
    let abs = try_pair!(make_absolute(&path));
    let Some(opts) = opts.as_ref() else {
        let bytes = try_pair!(read_file(abs, MAX_READ_BYTES).await);
        return Ok(pair(
            String::from_utf8(bytes).map_err(|_| NON_UTF8_CONTENT_ERR),
        ));
    };
    let offset: i64 = opts.opt::<i64>("offset")?.unwrap_or(1);
    let limit: Option<u64> = opts.opt::<u64>("limit")?.filter(|l| *l > 0);
    let text = spawn_blocking(move || read_line_window(&abs, offset, limit, SCAN_CHUNK))
        .await
        .map_err(mlua::Error::external)?;
    Ok(pair(text))
}

/// Read the file at {path} as raw bytes in a Luau buffer. Pass {opts} to read
/// a byte range.
/// Returns nil plus an error message if the bytes read are over 64 MiB.
/// Use it for binary files or data headed for `theodore.base64.encode`.
///
/// @param path string Absolute or relative file path. `~/` is expanded to the home directory.
/// @param opts table? `offset` is the byte to start at (default 0). A negative value counts back from the end, so `-1024` reads the last 1024 bytes. `len` is the max number of bytes, omitted reads to the end.
/// @return (buffer?, string?) File bytes as a Luau buffer, or nil plus an error message.
/// @example
/// local buf, err = theodore.fs.read_bytes("image.png")
/// if err then return end
/// local encoded = theodore.base64.encode(buf)
/// local header = theodore.fs.read_bytes("image.png", { len = 8 })
#[lua_fn(guard = FsRead)]
async fn read_bytes(lua: Lua, path: String, opts: Option<Table>) -> LuaResult<Pair<Buffer>> {
    let abs = try_pair!(make_absolute(&path));
    let bytes = match opts.as_ref() {
        Some(opts) => {
            let offset: i64 = opts.opt::<i64>("offset")?.unwrap_or(0);
            let len: Option<u64> = opts.opt("len")?;
            try_pair!(
                spawn_blocking(move || read_byte_window(&abs, offset, len))
                    .await
                    .map_err(mlua::Error::external)?
            )
        }
        None => try_pair!(read_file(abs, MAX_READ_BYTES).await),
    };
    Ok((Some(lua.create_buffer(bytes)?), None))
}

/// Read a page of lines from the file at {path}, holding only that page, and
/// count every line of the file in the same pass. With `max_line_bytes`, a
/// file of any size pages fine, even one that is a single huge line.
/// Lines come without their `\n` or `\r\n`, and a trailing newline does not
/// start a new line: `a\nb\n` has 2 lines.
/// Returns nil plus an error message if the page is over 64 MiB or not valid
/// UTF-8.
///
/// @param path string Absolute or relative file path. `~/` is expanded to the home directory.
/// @param opts table? `offset` is the 1-based line to start at (default 1). `limit` is the max number of lines, `0` or omitted reads to the end. `max_line_bytes` cuts longer lines (at most 64 MiB) at a UTF-8 boundary and appends `...`, omitted or `0` keeps lines whole. `cut` lists every line it cut as `{ line, bytes }`: its number in the file and its full length. `count = false` stops reading after the page and leaves `total` nil.
/// @return (table?, string?) `{ lines = string[], cut = table[], total = integer? }`, or nil plus an error message.
/// @example
/// local page, err = theodore.fs.read_lines("server.log", { offset = 101, limit = 100, max_line_bytes = 500 })
/// if err then return end
/// print(("lines 101-%d of %d"):format(100 + #page.lines, page.total))
#[lua_fn(guard = FsRead)]
async fn read_lines(lua: Lua, path: String, opts: Option<Table>) -> LuaResult<Pair<Table>> {
    let abs = try_pair!(make_absolute(&path));
    let query = PageQuery::from_opts(opts.as_ref())?;
    let page = try_pair!(
        spawn_blocking(move || {
            let reader = BufReader::with_capacity(SCAN_CHUNK, File::open(abs)?);
            read_line_page(reader, &query)
        })
        .await
        .map_err(mlua::Error::external)?
    );
    let cut = lua.create_table()?;
    for entry in page.cut {
        let tbl = lua.create_table()?;
        tbl.set("line", entry.line)?;
        tbl.set("bytes", entry.bytes)?;
        cut.push(tbl)?;
    }
    let tbl = lua.create_table()?;
    tbl.set("lines", lua.create_sequence_from(page.lines)?)?;
    tbl.set("cut", cut)?;
    tbl.set("total", page.total)?;
    Ok((Some(tbl), None))
}

/// Get metadata for the file or directory at {path}.
/// Returns a table with `size` (integer), `is_file` (boolean), `is_dir` (boolean),
/// and `mtime` (number, fractional seconds since the Unix epoch; absent when the
/// filesystem does not report a modification time).
/// If {path} does not exist, returns nil with no error.
///
/// @param path string Absolute or relative path.
/// @return (table?, string?) Metadata table, nil if missing, or nil plus an error message.
/// @example
/// local meta = theodore.fs.metadata("src/main.rs")
/// if meta and meta.is_file then
///   print("size: " .. meta.size)
/// end
#[lua_fn(guard = FsRead)]
async fn metadata(lua: Lua, path: String) -> LuaResult<Pair<Table>> {
    let abs = try_pair!(make_absolute(&path));
    match tokio::fs::metadata(&abs).await {
        Ok(meta) => {
            let tbl = lua.create_table()?;
            tbl.set("size", meta.len())?;
            tbl.set("is_file", meta.is_file())?;
            tbl.set("is_dir", meta.is_dir())?;
            if let Ok(modified) = meta.modified()
                && let Ok(dur) = modified.duration_since(UNIX_EPOCH)
            {
                tbl.set("mtime", dur.as_secs_f64())?;
            }
            Ok((Some(tbl), None))
        }
        Err(e) if e.kind() == ErrorKind::NotFound => Ok((None, None)),
        Err(e) => Ok(err_pair(e)),
    }
}

/// Return the parent directory of {path}. Like `vim.fs.dirname`.
///
/// @param path string File path.
/// @return (string?) Parent directory, or nil if {path} has no parent.
/// @example
/// theodore.fs.dirname("/home/user/init.lua") -- "/home/user"
#[lua_fn]
fn dirname(_lua: &Lua, path: String) -> LuaResult<Option<String>> {
    Ok(Path::new(&path)
        .parent()
        .and_then(|p| p.to_str())
        .map(|s| s.to_owned()))
}

/// Return the final component (the file name) of {path}. Like `vim.fs.basename`.
///
/// @param path string File path.
/// @return (string?) File name, or nil for paths like `/`.
/// @example
/// theodore.fs.basename("/home/user/init.lua") -- "init.lua"
#[lua_fn]
fn basename(_lua: &Lua, path: String) -> LuaResult<Option<String>> {
    Ok(Path::new(&path)
        .file_name()
        .and_then(|n| n.to_str())
        .map(|s| s.to_owned()))
}

/// Join one or more path segments into a single path. Like `vim.fs.joinpath`.
///
/// @param parts string One or more path segments to join.
/// @return (string) The joined path.
/// @example
/// theodore.fs.joinpath("src", "api", "fs.rs") -- "src/api/fs.rs"
#[lua_fn]
fn joinpath(_lua: &Lua, parts: mlua::Variadic<String>) -> LuaResult<String> {
    let mut buf = PathBuf::new();
    for part in parts.iter() {
        buf.push(part);
    }
    path_to_string(&buf)
}

/// Clean up `.` and `..` segments and make {path} absolute. Like `vim.fs.normalize`.
/// This is purely string-based and does not touch the filesystem.
///
/// @param path string Path to normalize. `~/` is expanded.
/// @return (string) Normalized absolute path.
/// @example
/// theodore.fs.normalize("src/../src/api") -- "/home/user/project/src/api"
#[lua_fn]
fn normalize(_lua: &Lua, path: String) -> LuaResult<String> {
    let abs = make_absolute(&path).map_err(mlua::Error::runtime)?;
    let mut components = Vec::new();
    for comp in abs.components() {
        match comp {
            Component::ParentDir => {
                components.pop();
            }
            Component::CurDir => {}
            _ => components.push(comp),
        }
    }
    let result: PathBuf = components.iter().collect();
    path_to_string(&result)
}

/// Make {path} absolute by prepending the current working directory when needed.
/// Unlike `normalize`, this does not resolve `.` or `..` segments.
///
/// @param path string Relative or absolute path. `~/` is expanded.
/// @return (string) Absolute path.
/// @example
/// theodore.fs.abspath("src/main.rs") -- "/home/user/project/src/main.rs"
#[lua_fn]
fn abspath(_lua: &Lua, path: String) -> LuaResult<String> {
    path_to_string(&make_absolute(&path).map_err(mlua::Error::runtime)?)
}

/// Return all ancestor directories of {path}, from the immediate parent up to the root.
/// Handy for walking up a directory tree.
///
/// @param path string File or directory path.
/// @return (string[]) Array of ancestor directory paths.
/// @example
/// local dirs = theodore.fs.parents("/home/user/project/src")
/// -- { "/home/user/project", "/home/user", "/home", "/" }
#[lua_fn]
fn parents(lua: &Lua, path: String) -> LuaResult<Table> {
    let p = Path::new(&path);
    let tbl = lua.create_table()?;
    let mut i = 1;
    let mut current = p.parent();
    while let Some(parent) = current {
        if let Some(s) = parent.to_str() {
            tbl.set(i, s)?;
            i += 1;
        }
        current = parent.parent();
    }
    Ok(tbl)
}

/// Walk upward from {source} looking for a directory that contains one of the
/// {marker} files or directories. Like `vim.fs.root`. Useful for finding the
/// project root.
///
/// @param source string Starting file or directory path.
/// @param marker string|string[] Marker filename(s) to look for, e.g. `".git"` or `{"package.json", ".git"}`.
/// @return (string?, string?) Root directory path, or nil when not found.
/// @example
/// local root = theodore.fs.root("src/main.rs", { ".git", "Cargo.toml" })
/// if root then print("project root: " .. root) end
#[lua_fn(guard = FsRead)]
async fn root(_lua: Lua, source: String, marker: Value) -> LuaResult<Option<String>> {
    let markers: Vec<String> = match marker {
        Value::String(s) => vec![s.to_str()?.to_owned()],
        Value::Table(t) => {
            let mut v = Vec::new();
            for pair in t.sequence_values::<String>() {
                v.push(pair?);
            }
            v
        }
        _ => {
            return Err(mlua::Error::runtime(
                "fs.root: marker must be a string or list of strings",
            ));
        }
    };

    spawn_blocking(move || {
        let start = Path::new(&source);
        let start = if start.is_file() || !start.exists() {
            start.parent().unwrap_or(start)
        } else {
            start
        };

        let mut dir =
            make_absolute(start.to_str().unwrap_or_default()).map_err(mlua::Error::runtime)?;

        loop {
            for m in &markers {
                if dir.join(m).exists() {
                    return Ok(Some(path_to_string(&dir)?));
                }
            }
            if !dir.pop() {
                return Ok(None);
            }
        }
    })
    .await
    .map_err(mlua::Error::external)?
}

/// Compute a relative path from {base} to {target}.
///
/// @param base string Base directory path.
/// @param target string Target path.
/// @return (string) Relative path from {base} to {target}.
/// @example
/// theodore.fs.relpath("/home/user", "/home/user/project/src") -- "project/src"
#[lua_fn]
fn relpath(_lua: &Lua, base: String, target: String) -> LuaResult<String> {
    let base_comps: Vec<_> = Path::new(&base).components().collect();
    let target_comps: Vec<_> = Path::new(&target).components().collect();

    let common = base_comps
        .iter()
        .zip(target_comps.iter())
        .take_while(|(a, b)| a == b)
        .count();

    let mut result = PathBuf::new();
    for _ in common..base_comps.len() {
        result.push("..");
    }
    for comp in &target_comps[common..] {
        result.push(comp);
    }
    path_to_string(&result)
}

/// Return the file extension of {path}, without the leading dot.
///
/// @param path string File path.
/// @return (string?) Extension, or nil if the path has no extension.
/// @example
/// theodore.fs.ext("main.rs")   -- "rs"
/// theodore.fs.ext("Makefile")  -- nil
#[lua_fn]
fn ext(_lua: &Lua, path: String) -> LuaResult<Option<String>> {
    Ok(Path::new(&path)
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_owned()))
}

/// List the contents of the directory at {path}.
/// Each entry is a two-element array `{name, type}` where type is one of
/// `"file"`, `"directory"`, `"link"`, or `"unknown"`. Follows symlinks.
/// `name` is relative to {path}, so nested entries (`depth` > 1) keep their
/// directory, as in `"tests/lib.rs"`. A nested directory that cannot be read
/// is listed without its contents; an unreadable {path} is an error.
///
/// @param path string Directory path.
/// @param opts table? `depth` (integer, default 1): how many levels deep to recurse.
/// @return (table?, string?) Array of `{name, type}` entries, or nil plus an error message.
/// @example
/// local entries, err = theodore.fs.dir("src", { depth = 2 })
/// if err then return end
/// for _, e in ipairs(entries) do
///   print(e[1], e[2]) -- "main.rs" "file", "tests/lib.rs" "file"
/// end
#[lua_fn(guard = FsRead)]
async fn dir(lua: Lua, path: String, opts: Option<Table>) -> LuaResult<Pair<Table>> {
    let abs = try_pair!(make_absolute(&path));
    let max_depth: u32 = match &opts {
        Some(t) => t.get::<u32>("depth").unwrap_or(1),
        None => 1,
    };

    let result = spawn_blocking(move || -> Result<Vec<(String, &'static str)>, String> {
        let entries = std::fs::read_dir(&abs)
            .map_err(|e| format!("dir: cannot read {}: {e}", abs.display()))?;
        let mut out = Vec::new();
        let mut visited = HashSet::new();
        collect_dir_entries(&abs, entries, 1, max_depth, &mut visited, &mut out);
        Ok(out)
    })
    .await
    .map_err(mlua::Error::external)?;

    let entries = try_pair!(result);
    let tbl = lua.create_table()?;
    for (i, (name, typ)) in entries.iter().enumerate() {
        let entry = lua.create_table()?;
        entry.set(1, name.as_str())?;
        entry.set(2, *typ)?;
        tbl.set(i + 1, entry)?;
    }
    Ok((Some(tbl), None))
}

/// Write {content} to the file at {path}, creating it if it does not exist
/// or overwriting it if it does.
///
/// @param path string Destination file path. `~/` is expanded.
/// @param content string|buffer Bytes to write.
/// @return (true?, string?) `true` on success, or nil plus an error message.
/// @example
/// local ok, err = theodore.fs.write("out.txt", "hello world")
/// if err then print("write failed: " .. err) end
#[lua_fn(guard = FsWrite)]
async fn write(_lua: Lua, path: String, content: Value) -> LuaResult<Pair<bool>> {
    let content = bytes_arg(&content, "fs.write")?;
    let abs = try_pair!(make_absolute(&path));
    let result = tokio::fs::write(&abs, content).await;
    Ok(pair(touched(abs, result).await.map(|()| true)))
}

/// Append {content} to the file at {path}, creating it (but not its parent
/// directory) if it does not exist.
///
/// @param path string Destination file path. `~/` is expanded.
/// @param content string|buffer Bytes to append.
/// @return (true?, string?) `true` on success, or nil plus an error message.
/// @example
/// local ok, err = theodore.fs.append("out.log", "line\n")
/// if err then print("append failed: " .. err) end
#[lua_fn(guard = FsWrite)]
async fn append(_lua: Lua, path: String, content: Value) -> LuaResult<Pair<bool>> {
    let content = bytes_arg(&content, "fs.append")?;
    let abs = try_pair!(make_absolute(&path));
    let appended = abs.clone();
    let result = spawn_blocking(move || {
        use std::io::Write;
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&abs)
            .and_then(|mut f| f.write_all(&content))
    })
    .await
    .map_err(mlua::Error::external)?;
    Ok(pair(touched(appended, result).await.map(|()| true)))
}

/// Atomically replace {path} with {content}. The parent directory must exist.
/// Readers observe either the old file or the complete new file.
/// Existing file permissions are preserved. On Unix, new files use mode 0600.
///
/// @param path string Destination file path. `~/` is expanded.
/// @param content string|buffer Bytes to write.
/// @return (true?, string?) `true` on success, or nil plus an error message.
/// @example
/// local ok, err = theodore.fs.atomic_write("state.json", encoded)
/// if err then print("atomic write failed: " .. err) end
#[lua_fn(guard = FsWrite)]
async fn atomic_write(_lua: Lua, path: String, content: Value) -> LuaResult<Pair<bool>> {
    let content = bytes_arg(&content, "fs.atomic_write")?;
    let abs = try_pair!(make_absolute(&path));
    let written = abs.clone();
    let result = spawn_blocking(move || storage::atomic_write(&abs, &content))
        .await
        .map_err(mlua::Error::external)?;
    Ok(pair(touched(written, result).await.map(|()| true)))
}

/// Delete the file, symlink, or directory at {path}.
/// Pass `recursive = true` to remove a non-empty directory tree (like `rm -r`).
/// Unlike `vim.fs.rm`, this also removes an empty directory without `recursive`.
/// Symlinks are removed themselves, never followed.
///
/// @param path string Path to the file or directory to remove.
/// @param opts table? `recursive` (boolean, default false): remove a directory and its contents recursively. `force` (boolean, default false): silently ignore a missing path.
/// @return (true?, string?) `true` on success, or nil plus an error message.
/// @example
/// local ok, err = theodore.fs.rm("temp.txt")
/// if err then print("rm failed: " .. err) end
/// theodore.fs.rm("stale_dir", { recursive = true, force = true })
#[lua_fn(guard = FsWrite)]
async fn rm(_lua: Lua, path: String, opts: Option<Table>) -> LuaResult<Pair<bool>> {
    let abs = try_pair!(make_absolute(&path));
    let recursive = opts
        .as_ref()
        .and_then(|t| t.opt_bool("recursive"))
        .unwrap_or(false);
    let force = opts
        .as_ref()
        .and_then(|t| t.opt_bool("force"))
        .unwrap_or(false);
    let removed = abs.clone();
    let result = spawn_blocking(move || -> IoResult<()> {
        let meta = match std::fs::symlink_metadata(&abs) {
            Ok(m) => m,
            Err(e) if force && e.kind() == ErrorKind::NotFound => return Ok(()),
            Err(e) => return Err(e),
        };
        if meta.is_dir() {
            if recursive {
                std::fs::remove_dir_all(&abs)
            } else {
                std::fs::remove_dir(&abs)
            }
        } else {
            match std::fs::remove_file(&abs) {
                Ok(()) => Ok(()),
                Err(e) if meta.file_type().is_symlink() => std::fs::remove_dir(&abs).map_err(|_| e),
                Err(e) => Err(e),
            }
        }
    })
    .await
    .map_err(mlua::Error::external)?;
    Ok(pair(touched(removed, result).await.map(|()| true)))
}

/// Move the file or directory at {from} to {to}, replacing {to} if it is an
/// existing file. Both must be on the same filesystem. Nothing is copied, so
/// renaming a large file costs the same as a small one.
///
/// @param from string Path to move.
/// @param to string New path. `~/` is expanded.
/// @return (true?, string?) `true` on success, or nil plus an error message.
/// @example
/// local ok, err = theodore.fs.rename("out.log", "out.log.1")
/// if err then print("rename failed: " .. err) end
#[lua_fn(guard = FsWrite)]
async fn rename(_lua: Lua, from: String, to: String) -> LuaResult<Pair<bool>> {
    let from = try_pair!(make_absolute(&from));
    let to = try_pair!(make_absolute(&to));
    let result = tokio::fs::rename(&from, &to).await;
    let result = touched(from, result).await;
    Ok(pair(touched(to, result).await.map(|()| true)))
}

/// Create the directory at {path}. Set `parents = true` to create
/// intermediate directories, like `mkdir -p`.
///
/// @param path string Directory path to create.
/// @param opts table? `parents` (boolean, default false): create intermediate parent directories.
/// @return (true?, string?) `true` on success, or nil plus an error message.
/// @example
/// theodore.fs.mkdir("a/b/c", { parents = true })
#[lua_fn(guard = FsWrite)]
async fn mkdir(_lua: Lua, path: String, opts: Option<Table>) -> LuaResult<Pair<bool>> {
    let abs = try_pair!(make_absolute(&path));
    let parents = opts
        .as_ref()
        .and_then(|t| t.opt_bool("parents"))
        .unwrap_or(false);
    let result = if parents {
        tokio::fs::create_dir_all(&abs).await
    } else {
        tokio::fs::create_dir(&abs).await
    };
    Ok(pair(touched(abs, result).await.map(|()| true)))
}

/// The path {path} really names, for the prefix match the file index picks
/// its roots by.
///
/// [`make_absolute`] only joins the cwd, so `../sibling/f` keeps the `..`
/// that leaves it spelled as if it were still under the root it climbed out
/// of, and a root reached through a symlink is spelled nothing like the
/// canonical one the index is keyed on. The path itself is left as it is: a
/// deleted path is exactly when this matters most and it is no longer there
/// to resolve, and a removed symlink names the tree it sat in rather than
/// the one it pointed at. So the nearest ancestor that does exist is
/// resolved and the rest of the spelling is put back on the end of it, which
/// is what an `rm -r` of a whole directory leaves to work with.
///
/// Components rather than [`Path::file_name`], which has no answer for a
/// path whose last component is `..`: `rm("<dir>/..")` climbed nowhere at
/// all and was handed to the index with every symlink it started with.
fn resolved(path: &Path) -> PathBuf {
    let mut climbed = Vec::new();
    let mut at = path;
    while let (Some(parent), Some(tail)) = (at.parent(), at.components().next_back()) {
        climbed.push(tail);
        if let Ok(parent) = parent.canonicalize() {
            return climbed.iter().rev().fold(parent, descend);
        }
        at = parent;
    }
    path.to_path_buf()
}

/// Puts one component of the unresolved tail back on {base}, which is
/// canonical. Leaving a `..` in place would spell a path that prefix-matches
/// no root the index keeps.
///
/// `..` is the directory above whatever the path so far really names, so a
/// tail holding a component that does exist is resolved before climbing out
/// of it: `link/..` with `link -> /other/x` is `/other`, which is where the
/// kernel goes, and popping the spelling instead would name the tree the link
/// sits in and leave the one that moved stale. A component that is no longer
/// there has nothing to resolve and is climbed lexically, which is as much as
/// a spelling alone can say.
///
/// `.` never arrives here: `std::path::Components` keeps one only at the
/// front of a relative path, and every path this is reassembling came from
/// [`make_absolute`].
fn descend(mut base: PathBuf, component: &Component<'_>) -> PathBuf {
    match component {
        Component::ParentDir => {
            if let Ok(real) = base.canonicalize() {
                base = real;
            }
            base.pop();
        }
        named => base.push(named),
    }
    base
}

/// Passes {result} through, telling the file index that {path} came or went
/// when it says the call worked.
///
/// The write and edit tools are the reason the tree moves while project runs,
/// and the index is otherwise the tree as it was up to twenty seconds ago:
/// the picker would not offer a file the agent just wrote, and would offer
/// one it just deleted. A failed call changed nothing, so it says nothing.
///
/// Resolving the path is a realpath per ancestor and one more per `..` left
/// in the tail, and this runs on the one executor every plugin shares, so it
/// waits for a blocking thread the way the call it follows did. By then the
/// call has landed, so an invalidation that fails is only logged: the index
/// still catches up on its next walk.
async fn touched<E>(path: PathBuf, result: Result<(), E>) -> Result<(), E> {
    if result.is_ok() {
        let invalidated = path.clone();
        if let Err(error) =
            spawn_blocking(move || agent::invalidate_for(&resolved(&invalidated))).await
        {
            warn!(path = %path.display(), %error, "file index invalidation failed");
        }
        // Also invalidate content cache for grep
        agent::tools::content_cache_global().invalidate(&resolved(&path));
    }
    result
}

/// Find files matching one or more glob patterns, walked fresh on every call.
///
/// Reads any path the plugin is allowed to read and keeps nothing afterwards.
/// `theodore.fs.fuzzy_files` ranks a walk the host caches instead, which is
/// cheaper per keystroke but only covers the current working directory.
///
/// Respects `.gitignore` by default. Pass `sort = "mtime"` to get the most
/// recently modified files first.
///
/// @param pattern string|string[] Glob pattern or array of patterns.
/// @param opts table? `path` (string): search root. `limit` (integer): max results. `gitignore` (boolean, default true): respect .gitignore. `sort` (string): `"mtime"` sorts newest first.
/// @return (string[]?, string?) Array of absolute file paths, or nil plus an error message.
/// @example
/// local files, err = theodore.fs.glob("**/*.lua", { path = "plugins", limit = 10 })
/// if err then return end
/// for _, f in ipairs(files) do print(f) end
#[lua_fn(guard = FsRead)]
async fn glob(lua: Lua, pattern: Value, opts: Option<Table>) -> LuaResult<Pair<Table>> {
    let patterns: Vec<String> = match pattern {
        Value::String(s) => vec![s.to_str()?.to_owned()],
        Value::Table(t) => {
            let mut v = Vec::new();
            for val in t.sequence_values::<String>() {
                v.push(val?);
            }
            v
        }
        _ => {
            return Err(mlua::Error::runtime(
                "glob: patterns must be a string or array of strings",
            ));
        }
    };

    let path = opts.as_ref().and_then(|t| t.get::<String>("path").ok());
    let limit = opts.as_ref().and_then(|t| t.get::<usize>("limit").ok());
    let gitignore = opts
        .as_ref()
        .and_then(|t| t.opt_bool("gitignore"))
        .unwrap_or(true);
    let sort = opts.as_ref().and_then(|t| t.get::<String>("sort").ok());
    let sort_mtime = sort.as_deref() == Some("mtime");

    let result: Result<Vec<String>, String> = spawn_blocking(move || {
        let root = agent::tools::resolve_search_path(path.as_deref())?;
        let pattern_refs: Vec<&str> = patterns.iter().map(|s| s.as_str()).collect();

        let walker = agent::tools::walk_builder_opts(&root, &pattern_refs, gitignore)?.build();

        let iter = walker
            .flatten()
            .filter(|e| e.file_type().is_some_and(|ft| ft.is_file()));

        let paths: Vec<String> = if sort_mtime {
            let mut entries: Vec<_> = iter
                .filter_map(|e| {
                    let p = e.into_path();
                    let mt = agent::tools::mtime(&p);
                    p.to_str().map(|s| (mt, s.to_owned()))
                })
                .collect();
            entries.sort_unstable_by_key(|e| Reverse(e.0));
            if let Some(lim) = limit {
                entries.truncate(lim);
            }
            entries.into_iter().map(|(_, s)| s).collect()
        } else {
            let bounded: Box<dyn Iterator<Item = _>> = match limit {
                Some(lim) => Box::new(iter.take(lim)),
                None => Box::new(iter),
            };
            bounded
                .filter_map(|e| e.into_path().to_str().map(|s| s.to_owned()))
                .collect()
        };

        Ok(paths)
    })
    .await
    .map_err(mlua::Error::external)?;

    let paths = try_pair!(result.map_err(|e| format!("glob: {e}")));
    let tbl = lua.create_table()?;
    for (i, path) in paths.iter().enumerate() {
        tbl.set(i + 1, path.as_str())?;
    }
    Ok((Some(tbl), None))
}

/// Count the lines matching a regex {pattern} in each file, without
/// returning the lines.
///
/// @param pattern string Regular expression to search for.
/// @param opts table? `path` (string): search root. `include` (string): file glob filter (e.g. `"*.rs"`, or `"!**/tests/**"` to leave files out). `exclude` (string): regex, a match is left out when its line matches.
/// @return (table?, string?) Array of `{path, matches}` tables for the files with a match, newest first, or nil plus an error message.
/// @example
/// local counts, err = theodore.fs.grep_count("TODO", { path = "src" })
/// if err then return end
/// for _, file in ipairs(counts) do print(file.path .. ": " .. file.matches) end
#[lua_fn(guard = FsRead, name = "grep_count")]
async fn grep_counts(
    lua: Lua,
    pattern: String,
    opts: Option<Table>,
) -> LuaResult<(Option<Table>, Option<String>)> {
    let mut params = GrepParams::new(pattern);
    params.path = opts.as_ref().opt("path")?;
    params.include = opts.as_ref().opt("include")?;
    params.exclude = opts.as_ref().opt("exclude")?;
    let counts = match spawn_blocking(move || grep_count(&params))
        .await
        .map_err(mlua::Error::external)?
    {
        Ok(counts) => counts,
        Err(e) => return Ok((None, Some(e))),
    };
    let arr = lua.create_table()?;
    for (i, file) in counts.iter().enumerate() {
        let entry = lua.create_table()?;
        entry.set("path", file.path.to_string_lossy().as_ref())?;
        entry.set("matches", file.matches)?;
        arr.set(i + 1, entry)?;
    }
    Ok((Some(arr), None))
}

/// Search file contents for a regex {pattern}. Returns structured matches
/// grouped by file, similar to ripgrep output.
///
/// Each result entry has a `path` and a list of `groups`. Each group contains
/// `lines`, where every line has `line_nr`, `text`, and `is_match`. A line
/// `max_line_bytes` cut also has `cut = true`, and its `text` ends in `...`.
///
/// @param pattern string Regular expression to search for.
/// @param opts table? `path` (string): search root. `include` (string): file glob filter (e.g. `"*.rs"`, or `"!**/tests/**"` to leave files out). `exclude` (string): regex, a match is left out when its line matches. `context_before` / `context_after` (integer): context lines around matches. `limit` (integer): max match groups. `max_line_bytes` (integer): truncate lines longer than this (0 means unlimited).
/// @return (table?, string?, table?) Array of `{path, groups}` tables, or nil plus an error message. When `limit` cut results, a third value `{ groups, files }` counts the match groups left out and the files they came from.
/// @example
/// local hits, err, omitted = theodore.fs.grep("TODO", { path = "src", include = "*.rs", limit = 5 })
/// if err then return end
/// for _, file in ipairs(hits) do
///   for _, g in ipairs(file.groups) do
///     for _, line in ipairs(g.lines) do
///       if line.is_match then print(file.path .. ":" .. line.line_nr) end
///     end
///   end
/// end
/// if omitted then print(omitted.groups .. " more not shown") end
#[lua_fn(guard = FsRead)]
async fn grep(
    lua: Lua,
    pattern: String,
    opts: Option<Table>,
) -> LuaResult<(Option<Table>, Option<String>, Option<Table>)> {
    let mut params = GrepParams::new(pattern);
    if let Some(ref opts) = opts {
        if let Ok(v) = opts.get::<String>("path") {
            params.path = Some(v);
        }
        if let Ok(v) = opts.get::<String>("include") {
            params.include = Some(v);
        }
        if let Ok(v) = opts.get::<String>("exclude") {
            params.exclude = Some(v);
        }
        if let Ok(v) = opts.get::<usize>("context_before") {
            params.context_before = v;
        }
        if let Ok(v) = opts.get::<usize>("context_after") {
            params.context_after = v;
        }
        if let Ok(v) = opts.get::<usize>("limit") {
            params.limit = v;
        }
        if let Ok(v) = opts.get::<usize>("max_line_bytes") {
            params.max_line_bytes = v;
        }
    }

    let result = spawn_blocking(move || grep_search(params))
        .await
        .map_err(mlua::Error::external)?;

    let GrepResults {
        base,
        entries,
        omitted,
    } = match result {
        Ok(results) => results,
        Err(e) => return Ok((None, Some(e), None)),
    };
    let arr = lua.create_table()?;
    for (i, entry) in entries.iter().enumerate() {
        let etbl = lua.create_table()?;
        etbl.set("path", base.join(&entry.path).to_string_lossy().as_ref())?;
        let groups_tbl = lua.create_table()?;
        for (gi, group) in entry.groups.iter().enumerate() {
            let gtbl = lua.create_table()?;
            let lines_tbl = lua.create_table()?;
            for (li, line) in group.lines.iter().enumerate() {
                let ltbl = lua.create_table()?;
                ltbl.set("line_nr", line.line_nr)?;
                ltbl.set("text", line.text.as_str())?;
                ltbl.set("is_match", line.is_match)?;
                if line.cut {
                    ltbl.set("cut", true)?;
                }
                lines_tbl.set(li + 1, ltbl)?;
            }
            gtbl.set("lines", lines_tbl)?;
            groups_tbl.set(gi + 1, gtbl)?;
        }
        etbl.set("groups", groups_tbl)?;
        arr.set(i + 1, etbl)?;
    }
    let omitted = omitted
        .map(|o| lua.create_table_from([("groups", o.groups), ("files", o.files)]))
        .transpose()?;
    Ok((Some(arr), None, omitted))
}

/// Ranked paths asked for more than this at once stop being a completion and
/// start being a copy of the repo.
const MAX_FILE_RESULTS: usize = 500;
const DEFAULT_FILE_RESULTS: usize = 20;
/// Roots one plugin keeps indexed. Each one is a walk of a tree and a path
/// list the host keeps while the plugin is reading it, so a loop over the
/// subdirectories of the cwd would otherwise leave one of each behind per
/// iteration. Completing paths is one root, and a few spare cover a plugin
/// that follows the user into another directory; the one it asked for
/// longest ago is let go rather than refused, because a plugin that followed
/// the user through five directories would otherwise be stuck on the first
/// four for the rest of the session.
const MAX_PLUGIN_ROOTS: usize = 4;
const SUPERSEDED_ERR: &str = "a newer theodore.fs.fuzzy_files call took over";
const OUTSIDE_CWD_ERR: &str =
    "theodore.fs.fuzzy_files only indexes the current working directory and below";
/// The roots one plugin is reading, least recently asked for first.
type PluginRoots = Vec<(PathBuf, FileReader)>;

thread_local! {
    /// The cancel flag of each plugin's in-flight `fuzzy_files` call. A plugin
    /// filtering a list as the user types only ever wants the newest answer,
    /// so asking again gives up on the last one instead of letting the two
    /// race to paint.
    static FILE_QUERIES: RefCell<HashMap<Arc<str>, Arc<AtomicBool>>> =
        RefCell::new(HashMap::new());
    /// The roots each plugin is reading, least recently asked for first. The
    /// reader is what keeps the walk alive: the built-in picker closing
    /// cancels the walk it was reading, and a plugin holding one of these is
    /// the reason that cancel is not the end of it.
    static PLUGIN_ROOTS: RefCell<HashMap<Arc<str>, PluginRoots>> = RefCell::new(HashMap::new());
}

/// Cancels {plugin}'s previous query and returns the flag for the new one.
fn supersede(plugin: &Arc<str>) -> Arc<AtomicBool> {
    let token = Arc::new(AtomicBool::new(false));
    FILE_QUERIES.with_borrow_mut(|live| {
        if let Some(previous) = live.insert(Arc::clone(plugin), Arc::clone(&token)) {
            previous.store(true, Ordering::Relaxed);
        }
    });
    token
}

/// Forgets {token} unless a later call already replaced it, so the map holds
/// one flag per plugin with a query in flight rather than one per call.
fn retire(plugin: &Arc<str>, token: &Arc<AtomicBool>) {
    FILE_QUERIES.with_borrow_mut(|live| {
        if live
            .get(plugin)
            .is_some_and(|live| Arc::ptr_eq(live, token))
        {
            live.remove(plugin);
        }
    });
}

/// The root a `fuzzy_files` call may index, confined to {base}.
///
/// The host retains the full path list behind this answer for the session, so
/// a plugin naming `/`, or `..` its way out of the project, would pin a list
/// of every path on the machine in a process-wide index. Canonicalising first
/// also makes every spelling of one directory reach one index instead of one
/// walk per spelling, and what it returns is what the index is keyed on, so
/// the directory that was cleared is the directory that is walked.
fn search_root(path: Option<&str>, base: &Path) -> Result<PathBuf, String> {
    let Some(path) = path else {
        return Ok(base.to_path_buf());
    };
    let resolved = agent::tools::resolve_search_path(Some(path))?;
    let root = Path::new(&resolved)
        .canonicalize()
        .map_err(|e| format!("{path}: {e}"))?;
    if !root.starts_with(base) {
        return Err(OUTSIDE_CWD_ERR.to_owned());
    }
    Ok(root)
}

fn cwd_root() -> Result<PathBuf, String> {
    let cwd = std::env::current_dir().map_err(|e| format!("cwd error: {e}"))?;
    Ok(cwd.canonicalize().unwrap_or(cwd))
}

/// Records that {plugin} is reading {root} and keeps it to
/// `MAX_PLUGIN_ROOTS`: the reader it asked for longest ago is dropped, which
/// gives up its claim on that walk.
fn remember_root(plugin: &Arc<str>, root: PathBuf, reader: FileReader) {
    PLUGIN_ROOTS.with_borrow_mut(|indexed| {
        let roots = indexed.entry(Arc::clone(plugin)).or_default();
        roots.retain(|(indexed, _)| *indexed != root);
        roots.push((root, reader));
        if roots.len() > MAX_PLUGIN_ROOTS {
            roots.remove(0);
        }
    });
}

/// Drops everything {plugin} was holding of the file index.
///
/// Both maps are keyed by plugin name and nothing else ever takes a name out
/// of them, so an unloaded or reloaded plugin would go on holding readers
/// that keep its walks alive: the host could never evict those roots, and
/// each one pins a path list the size of the tree for the rest of the
/// session. The in-flight query is cancelled on the way out, because the Lua
/// side that was going to publish its answer is gone.
pub(crate) fn clear_plugin_files(plugin: &str) {
    FILE_QUERIES.with_borrow_mut(|live| {
        if let Some(token) = live.remove(plugin) {
            token.store(true, Ordering::Relaxed);
        }
    });
    PLUGIN_ROOTS.with_borrow_mut(|indexed| indexed.remove(plugin));
}

/// Turns every walk that lands into a `FileIndexReady` autocmd, so a plugin
/// ranking files waits for the list instead of polling for it. Installed once
/// per plugin host, because the walks outlive any one of them.
///
/// A root with no UTF-8 spelling is left out rather than sent as a lossy one:
/// the replacement characters make a name that is not a path, and two roots
/// that differ only where the replacement lands come through as one, so a
/// plugin comparing the event against its own root would match the wrong
/// tree. Absent, the comparison fails and the plugin asks again.
pub(crate) fn publish_walks(handle: EventHandle) {
    agent::on_walk_end(move |walk| {
        handle.fire(
            None,
            HostEvent::FileIndexReady {
                root: walk.root.to_str(),
                files: walk.files,
                crashed: walk.crashed,
                truncated: walk.truncated,
            },
        );
    });
}

/// What one `fuzzy_files` call brings back off the blocking thread: the root
/// it settled on, the reader that keeps that walk alive, and the ranking
/// itself, which is absent once a newer call has taken over.
type RankedRoot = Result<(PathBuf, FileReader, Option<Ranked>), String>;

/// Rank the files and directories under {opts.path} against {opts.query} and
/// return the best ones, best first, with the state of the walk behind them.
///
/// The host walks each root once and shares that walk with the built-in file
/// picker (`Ctrl+S`), so a call ranks an existing list instead of walking the
/// tree, and both rank alike. Use `theodore.fs.glob` for patterns, a path outside
/// the cwd, or a tree read fresh right now. Only `limit` items ever cross into
/// Lua whatever the size of the repo, paths come back relative to the root
/// with a trailing separator on the directories, and `.gitignore` and `.git`
/// are respected. `highlights` cost a second matcher pass, so ask for them
/// only to draw matches.
///
/// `complete` is false while a walk is filling the list, so an empty `items`
/// means "not found yet" and asking again is worth it. project walks a bounded
/// number of trees at once, so a first call can also answer before the walk it
/// asked for has started. `crashed` and `truncated` are the two ways a
/// complete list is still not the whole tree: a walker that died partway
/// through it, and a tree bigger than the host's ceiling. Listen for
/// `"FileIndexReady"` with `theodore.api.create_autocmd` to be told when a walk
/// lands rather than polling for it.
///
/// The tools that write, move and delete files mark the tree they touched, so
/// a call a moment after an edit re-walks and a file the agent just wrote is
/// findable. A file a `bash` command creates or deletes is not: a shell
/// command cannot say what it touched, and project does not try to guess. That
/// leaves the staleness window as the only guarantee, and it is this: a walk
/// is redone the first time anything asks for the index more than twenty
/// seconds after the last one landed, so a path may be missing from the list,
/// or offered after it is gone, for up to twenty seconds.
///
/// A second call from the same plugin cancels the one in flight, which answers
/// with nil plus an error. While the user types that is expected, so treat the
/// error as a stale answer. A plugin reading more than four roots keeps the
/// four it asked for most recently: the walk behind an older one is let go and
/// asking for it again walks it again.
///
/// @param opts table? Options:
///   `query` (string) what the user typed. Empty returns the first `limit` paths in walk order.
///   `limit` (integer) how many items to return, at most 500. Default 20.
///   `path` (string) the root to search, the cwd or below it. Default is the current working directory.
///   `highlights` (boolean) also return where the query matched each path. Default false.
/// @return (table?, string?) `{ root = string, complete = boolean, crashed = boolean, truncated = boolean, items = { { path = string, highlights = integer[][]? } } }`, or nil plus an error message. `root` is the resolved absolute directory the paths are relative to, spelled the way `"FileIndexReady"` spells it, so an event can be matched to the call that caused it. It is absent for a directory with no UTF-8 spelling, as it is on the event, so a plugin that gets no `root` treats every event as a reason to ask again rather than matching the wrong tree. `items` is a 1-based array, best first. `highlights` is only present when asked for, and holds `{ from, to }` byte ranges of `path`, ascending, 1-based and inclusive, so `path:sub(from, to)` is the matched text.
/// @example
/// local res, err = theodore.fs.fuzzy_files({ query = "src/mai", limit = 20, highlights = true })
/// if err then return end -- a newer call took over, this answer is stale
/// for _, item in ipairs(res.items) do
///   local r = item.highlights[1]
///   print(item.path, r and item.path:sub(r[1], r[2]))
/// end
/// if not res.complete then print("still scanning, ask again") end
#[lua_fn(guard = FsRead)]
async fn fuzzy_files(
    lua: Lua,
    #[ctx] plugin: Arc<str>,
    opts: Option<Table>,
) -> LuaResult<Pair<Table>> {
    let query = opts
        .as_ref()
        .and_then(|o| o.get::<String>("query").ok())
        .unwrap_or_default();
    let limit = opts
        .as_ref()
        .and_then(|o| o.get::<usize>("limit").ok())
        .unwrap_or(DEFAULT_FILE_RESULTS)
        .min(MAX_FILE_RESULTS);
    let highlights = opts
        .as_ref()
        .and_then(|o| o.opt_bool("highlights"))
        .unwrap_or(false);
    let path = opts.as_ref().and_then(|o| o.get::<String>("path").ok());

    let cancel = supersede(&plugin);
    let token = Arc::clone(&cancel);
    // Resolving the root stats the filesystem twice, so it waits for the
    // blocking thread with the ranking: on a network filesystem those two
    // syscalls per keystroke stall every other plugin on the Lua executor.
    let answer = spawn_blocking(move || -> RankedRoot {
        // `search_root` resolved this root to confine it, so the index is
        // keyed on that very path: resolving it again would be a second
        // answer, and a component swapped for a symlink between the two would
        // put the walk outside the directory the check cleared.
        let root = search_root(path.as_deref(), &cwd_root()?)?;
        // The reader comes first so the walk cannot be cancelled out from
        // under the ranking by another reader letting go mid-query.
        let reader = agent::resolved_index(root.clone()).reader();
        let found = reader.query(
            &FileQuery {
                query: &query,
                limit,
                highlights,
            },
            &token,
        );
        Ok((root, reader, found))
    })
    .await
    .map_err(mlua::Error::external)?;
    retire(&plugin, &cancel);
    let (root, reader, found) = try_pair!(answer);

    // Two calls from one plugin are two blocking tasks that resume in
    // completion order, so the overtaken one can come back last. `query` only
    // looks at the flag as it goes, so the last word on whether this answer
    // may be published has to be here, after the await.
    let Some(found) = found.filter(|_| !cancel.load(Ordering::Relaxed)) else {
        return Ok(err_pair(SUPERSEDED_ERR.to_owned()));
    };
    // Only now, because the root list is a least-recently-asked-for one: a
    // keystroke the user has already moved past re-inserting its root as the
    // newest can evict the root the plugin is actually completing against.
    let name = root.to_str().map(str::to_owned);
    remember_root(&plugin, root, reader);

    let items = lua.create_table_with_capacity(found.items.len(), 0)?;
    for item in &found.items {
        let entry = lua.create_table_with_capacity(0, 1 + usize::from(highlights))?;
        entry.set("path", item.path.as_str())?;
        if highlights {
            let ranges = lua.create_table_with_capacity(item.highlights.len(), 0)?;
            for (from, to) in &item.highlights {
                ranges.push(lua.create_sequence_from([*from, *to])?)?;
            }
            entry.set("highlights", ranges)?;
        }
        items.push(entry)?;
    }
    let tbl = lua.create_table_with_capacity(0, 5)?;
    // The event that says a walk landed names the canonical root, and Lua has
    // no way of its own to canonicalise, so without this a plugin that passed
    // a symlinked or relative spelling cannot tell whether the event is about
    // its own query. A root with no UTF-8 spelling is left out here as well,
    // so the two are either the same string or no match at all.
    tbl.set("root", name)?;
    tbl.set("complete", found.complete)?;
    tbl.set("crashed", found.crashed)?;
    tbl.set("truncated", found.truncated)?;
    tbl.set("items", items)?;
    Ok((Some(tbl), None))
}

lua_table! {
    /// File-system utilities, modelled after `vim.fs` and `vim.uv`.
    ///
    /// Fallible operations return `(value, err)` pairs and never throw.
    /// Paths support `~/` expansion. Relative paths resolve from the current working directory.
    ///
    /// ```lua
    /// local text, err = theodore.fs.read("init.lua")
    /// if err then return end
    /// ```
    "theodore.fs" => pub(crate) fn create_fs_table(perms: &PluginPermissions, plugin: Arc<str>), DOCS [
        read(perms), read_bytes(perms), read_lines(perms), metadata(perms), dirname, basename,
        joinpath, normalize, abspath, parents, root(perms), relpath, ext,
        dir(perms), write(perms), append(perms), atomic_write(perms), rename(perms),
        rm(perms), mkdir(perms), glob(perms), grep(perms), grep_counts(perms), fuzzy_files(perms, plugin),
    ]
}
