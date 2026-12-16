use std::cell::RefCell;
use std::collections::HashMap;
use std::error::Error as StdError;
use std::io;
use std::net::{IpAddr, Ipv4Addr, Shutdown, SocketAddr};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, Weak};
use std::time::{Duration, Instant};

use arc_swap::ArcSwap;
use config::split_host_port;
use lua_macro::{lua_class, lua_fn, lua_table};
use providers::headers::parse_headers;
use providers::http::{
    DNS_ATTEMPTS, HTTP_SCHEME, HTTPS_SCHEME, ProxyEnv, error_chain, extract_host_port, proxy_env,
    resolve,
};
use providers::client_builder;
use storage::blocking;
use mlua::{Lua, LuaString, Result as LuaResult, Table, UserDataRef, Value as LuaValue};
use regex::bytes::Regex;
use reqwest::header::{CONTENT_LENGTH, HeaderMap, HeaderValue, USER_AGENT as USER_AGENT_NAME};
use reqwest::{Client, Error as ReqwestError, Method, Request, Response};
use socket2::SockRef;
use thiserror::Error;
use tokio::net::TcpStream;
use tokio::sync::Mutex as AsyncMutex;
use tokio::time::timeout;
use url::Url;

use crate::api::fs::MAX_READ_BYTES;
use crate::api::util::convert::{TableExt, bytes_arg};
use crate::api::util::pair::{Pair, err_pair, try_pair};

use crate::plugin_permissions::{NetEgress, PluginPermissions};

#[cfg(unix)]
pub(crate) mod unix;

#[cfg(unix)]
use tokio::net::UnixStream;

const DEFAULT_TIMEOUT_SECS: u64 = 30;
const MAX_TIMEOUT_SECS: u64 = 120;
const DEFAULT_MAX_BYTES: u64 = 5 * 1024 * 1024;
const RESPONSE_TOO_LARGE: &str = "response too large";
const MAX_RETRIES: u32 = 3;
const GET: &str = "GET";
const NO_ATTEMPT: &str = "no request was attempted";
const MAX_REDIRECTS: u32 = 10;
const USER_AGENT: &str = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36";
const CF_MITIGATED: &str = "cf-mitigated";
const CF_CHALLENGE: &str = "challenge";
const FALLBACK_USER_AGENT: &str = "theodore";
/// Behind a proxy our lookup is only a second opinion, since the proxy
/// resolves the name itself. One try is enough, and in a sandbox with no DNS
/// every retry would just be a wait.
const PROXIED_DNS_ATTEMPTS: u32 = 1;
const SCHEME_SEPARATOR: &str = "://";
/// `socks4` and `socks5` are missing on purpose: with them the client looks the
/// name up itself and hands the proxy an address.
const NAME_RESOLVING_PROXY_SCHEMES: [&str; 4] = ["http", "https", "socks4a", "socks5h"];
const MAX_POOLED_CLIENTS: usize = 8;
/// A pooled client holds open sockets, so an endpoint nobody reads any more has
/// to give them back.
const CLIENT_IDLE_TTL: Duration = Duration::from_secs(120);
const CLIENT_ERROR: &str = "client error";
const INVALID_LINE_MATCH: &str = "invalid line_match";
/// Methods whose requests carry no body at all when the caller gave none.
const BODYLESS_METHODS: &[&str] = &["GET", "HEAD"];
const HEADER_VALUE_SEPARATOR: &str = ", ";
const ALLOWLIST_HINT: &str = "add it to `net.allowed_private_hosts` in your init.lua to allow it";
const UNDECLARED_HOST_HINT: &str = "add it to `net_hosts` under `[permissions]` in plugin.toml";
const CONNECT_NEEDS_NET_HOSTS: &str = "blocked: theodore.net.connect only reaches hosts listed in `net_hosts`, and this plugin lists none";
const DEFAULT_CONNECT_TIMEOUT_SECS: u64 = 10;
const MAX_CONNECT_TIMEOUT_SECS: u64 = 60;
/// Anything past this waits in the kernel, not in our memory. So a plugin
/// that stops reading slows the peer down instead of growing a buffer.
const READ_CHUNK: usize = 64 * 1024;
const READ_IN_PROGRESS: &str = "read already in progress";
const CONN_CLOSED: &str = "connection closed";
/// Reserved IPv4 ranges the standard library has no predicate for. Carrier
/// grade NAT is the one that bites: Alibaba Cloud parks its instance metadata
/// service on it at 100.100.100.200. Then protocol assignments, benchmarking,
/// and everything from 240.0.0.0 up, which takes in the broadcast address.
const RESERVED_V4_NETS: [(Ipv4Addr, u8); 4] = [
    (Ipv4Addr::new(100, 64, 0, 0), 10),
    (Ipv4Addr::new(192, 0, 0, 0), 24),
    (Ipv4Addr::new(198, 18, 0, 0), 15),
    (Ipv4Addr::new(240, 0, 0, 0), 4),
];
/// Credentials handed to one authority are not for whoever it redirects us to.
/// The same set reqwest scrubs when it follows a redirect itself.
const CROSS_AUTHORITY_HEADERS: [&str; 5] = [
    "authorization",
    "cookie",
    "cookie2",
    "proxy-authorization",
    "www-authenticate",
];

/// Hosts the user marked as safe to reach on a private address, from
/// `net.allowed_private_hosts`. Process-wide because the guard sits far below
/// the config: every `theodore.net` call, in any plugin, on any Lua thread, reads
/// the same list, and `/reload` swaps it.
static ALLOWED_PRIVATE_HOSTS: LazyLock<ArcSwap<HostAllowlist>> = LazyLock::new(ArcSwap::default);

thread_local! {
    /// Cancelling a plugin's tasks on unload misses a conn it keeps in a plain
    /// variable, so we remember every conn here. The refs are weak, so the GC
    /// can still close a dropped conn before that.
    static PLUGIN_CONNS: RefCell<HashMap<Arc<str>, Vec<Weak<ConnState>>>> = RefCell::default();
}

/// Applies `net.allowed_private_hosts`. Entries that parse as neither a host,
/// a `host:port`, nor a CIDR range are dropped with a warning.
pub fn set_allowed_private_hosts(entries: &[String]) {
    ALLOWED_PRIVATE_HOSTS.store(Arc::new(HostAllowlist::parse(entries)));
}

/// Split by how far a rule may be trusted: a name only ever answers for the
/// host written in the URL, a range answers for resolved addresses too.
#[derive(Debug, Default)]
struct HostAllowlist {
    /// Name and the port it is pinned to, `None` for any port.
    names: Vec<(String, Option<u16>)>,
    /// Network address, prefix length, and port as above.
    nets: Vec<(IpAddr, u8, Option<u16>)>,
}

impl HostAllowlist {
    fn parse(entries: &[String]) -> Self {
        let mut list = Self::default();
        for entry in entries {
            if list.add(entry.trim()).is_none() {
                tracing::warn!(
                    entry,
                    "ignoring unparseable net.allowed_private_hosts entry"
                );
            }
        }
        list
    }

    fn add(&mut self, entry: &str) -> Option<()> {
        if let Some((addr, prefix)) = entry.split_once('/') {
            let addr: IpAddr = addr.parse().ok()?;
            let prefix = prefix.parse().ok().filter(|p| *p <= address_bits(addr))?;
            self.nets.push((addr, prefix, None));
            return Some(());
        }
        let (host, port) = split_host_port(entry)?;
        match host.parse::<IpAddr>() {
            Ok(addr) => self.nets.push((addr, address_bits(addr), port)),
            Err(_) => self.names.push((host.to_string(), port)),
        }
        Some(())
    }

    /// Answers for the host in the URL, before any DNS lookup: a name the user
    /// wrote is trusted whatever it resolves to.
    fn allows_host(&self, host: &str, port: u16) -> bool {
        self.names
            .iter()
            .any(|(name, allowed)| port_matches(*allowed, port) && name.eq_ignore_ascii_case(host))
            || host.parse().is_ok_and(|ip| self.allows_ip(ip, port))
    }

    /// Once DNS has spoken only the ranges count, so a name the user did not
    /// write cannot borrow another name's exemption, though it is let through
    /// when it resolves into a range the user opened.
    fn allows_ip(&self, ip: IpAddr, port: u16) -> bool {
        self.nets.iter().any(|(net, prefix, allowed)| {
            port_matches(*allowed, port) && ip_in_net(ip, *net, *prefix)
        })
    }
}

fn port_matches(allowed: Option<u16>, port: u16) -> bool {
    allowed.is_none_or(|allowed| allowed == port)
}

/// Width of the address, which is also the prefix of a rule naming one host.
fn address_bits(ip: IpAddr) -> u8 {
    if ip.is_ipv4() { 32 } else { 128 }
}

/// An IPv4 range also covers the `::ffff:` spelling of an address in it, while
/// an IPv6 range never covers IPv4.
fn ip_in_net(ip: IpAddr, net: IpAddr, prefix: u8) -> bool {
    match (ip, net) {
        (IpAddr::V4(ip), IpAddr::V4(net)) => {
            leading_bits_match(ip.to_bits().into(), net.to_bits().into(), prefix, u32::BITS)
        }
        (IpAddr::V6(ip), IpAddr::V6(net)) => {
            leading_bits_match(ip.to_bits(), net.to_bits(), prefix, u128::BITS)
        }
        (IpAddr::V6(ip), IpAddr::V4(_)) => ip
            .to_ipv4_mapped()
            .is_some_and(|ip| ip_in_net(ip.into(), net, prefix)),
        (IpAddr::V4(_), IpAddr::V6(_)) => false,
    }
}

/// `add` refuses a prefix longer than the address, so the shift stays in
/// range, and a `/0` gets its own answer because shifting by the full width
/// would panic.
fn leading_bits_match(ip: u128, net: u128, prefix: u8, width: u32) -> bool {
    prefix == 0 || (ip ^ net) >> (width - u32::from(prefix)) == 0
}

/// Whether the proxy a URL goes through resolves the host name instead of us.
/// Sandboxes like nono block DNS and only let traffic out through their
/// proxy, so there the proxy has to resolve names for us.
fn resolves_remotely(proxy_env: &ProxyEnv, url: &str) -> bool {
    proxy_env.proxy_for(url).is_some_and(proxy_resolves_names)
}

/// A proxy without a scheme is read as http.
fn proxy_resolves_names(proxy: &str) -> bool {
    proxy
        .split_once(SCHEME_SEPARATOR)
        .is_none_or(|(scheme, _)| {
            NAME_RESOLVING_PROXY_SCHEMES
                .iter()
                .any(|known| scheme.eq_ignore_ascii_case(known))
        })
}

/// The address the SSRF guard actually vetted for the host in the URL.
///
/// Without it the name is looked up twice, once by the guard and once by the
/// client at connect time, and a record with a zero TTL can answer public to
/// the first and 169.254.169.254 to the second.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct DnsPin {
    host: String,
    port: u16,
    addr: IpAddr,
}

struct RequestParams {
    url: String,
    method: String,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
    /// The caller's own total bound, when it stated one.
    timeout: Option<Duration>,
    max_bytes: u64,
    retries: u32,
    /// Keep only response lines this matches. `None` disables the filter.
    line_match: Option<Regex>,
    /// The address the guard vetted, if any. `None` when the guard reached its
    /// verdict without DNS, so there is no address to pin.
    pin: Option<DnsPin>,
    /// Carried rather than passed, so every hop is vetted against the same
    /// reach the first one was.
    egress: NetEgress,
}

pub(crate) struct ResponseData {
    pub(crate) body: Vec<u8>,
    pub(crate) status: u16,
    content_type: String,
    pub(crate) headers: Vec<(String, String)>,
}

/// Why a request came back without a response, split the way a provider
/// classifies it: a transport failure reads as the codec's own would.
#[derive(Debug, Error)]
pub(crate) enum NetError {
    /// Refused by project before or between hops, or a response it will not read.
    #[error("{0}")]
    Refused(String),
    #[error("request failed: {}", error_chain(.0))]
    Transport(ReqwestError),
    #[error("read error: {}", error_chain(.0))]
    Read(ReqwestError),
}

impl From<String> for NetError {
    fn from(message: String) -> Self {
        Self::Refused(message)
    }
}

impl ResponseData {
    fn into_table(self, lua: &Lua) -> LuaResult<Table> {
        let tbl = lua.create_table()?;
        tbl.set("body", lua.create_string(self.body)?)?;
        tbl.set("status", self.status)?;
        tbl.set("content_type", self.content_type)?;
        tbl.set("headers", lua.create_table_from(self.headers)?)?;
        Ok(tbl)
    }
}

/// `http` already keeps names in lowercase. A header sent more than once is
/// joined into one value, as RFC 9110 allows, which mangles `set-cookie`
/// because its values hold commas. Bytes that are not UTF-8 become U+FFFD
/// rather than dropping the header, so a lookup does not quietly miss it.
fn collect_headers(headers: &HeaderMap) -> Vec<(String, String)> {
    headers
        .keys()
        .map(|name| {
            let value = headers
                .get_all(name)
                .iter()
                .map(|value| String::from_utf8_lossy(value.as_bytes()))
                .collect::<Vec<_>>()
                .join(HEADER_VALUE_SEPARATOR);
            (name.as_str().to_owned(), value)
        })
        .collect()
}

/// Make an HTTP request and return the response body. Plain `http://`
/// URLs are automatically upgraded to `https://`. Requests to private
/// or metadata IP addresses are blocked for safety, unless the host is
/// listed in `net.allowed_private_hosts`.
///
/// A request to the origin of a provider this plugin registered is sent
/// like the provider's chat requests: no address check, no https upgrade,
/// project's user agent, and connect and stall timeouts instead of a total
/// one. This holds only for an origin the user set (`<SLUG>_BASE_URL`,
/// `providers.toml`) or a built-in provider's default.
///
/// {opts} fields:
///   `method` (string) HTTP verb, in any case (default `"GET"`).
///   `headers` (table) Header name/value pairs.
///   `body` (string|buffer) Request body, sent as is.
///   `timeout` (integer) Total timeout in seconds, max 120 (default 30,
///     none on a provider's origin). 0 means the default.
///   `max_bytes` (integer) Max response size in bytes, max 64 MiB (default
///     5 MiB). 0 means the default. The whole body is held in memory, so a
///     bigger download belongs in a job such as `curl -o`.
///   `retry` (integer) Retries on 5xx errors (default 3).
///   `line_match` (string) Regex. Keep only the response lines it
///     matches. Filtering happens after the body is read, so `max_bytes`
///     still caps the transfer.
///
/// The response table has `body` (string), `status` (integer),
/// `content_type` (string) and `headers` (table). `headers` holds the final
/// response's headers under lowercase names, as in
/// `res.headers["retry-after"]`. Repeated headers are joined with `, `,
/// which breaks `set-cookie`. A compressed response arrives decoded, without
/// its `content-encoding` and `content-length`. A failed response can go
/// straight to `theodore.provider.http_error`.
/// `body` holds the raw bytes, so a binary download can go straight to
/// `theodore.fs.write`. Tool results and `theodore.text.html_to_markdown` turn
/// invalid UTF-8 into U+FFFD.
///
/// @param url string URL starting with `http://` or `https://`.
/// @param opts table? Request options (see above).
/// @return (table?, string?) Response table, or nil plus an error string.
/// @example
/// local res, err = theodore.net.request("https://httpbin.org/get")
/// if err then
///   print("failed: " .. err)
/// else
///   print(res.status, res.body)
/// end
#[lua_fn(guard = Net)]
async fn request(
    lua: Lua,
    #[ctx] egress: NetEgress,
    url: String,
    opts: Option<Table>,
) -> LuaResult<Pair<Table>> {
    let params = try_pair!(extract_request_params(&url, egress, opts.as_ref()).await);
    let resp = try_pair!(do_request(params).await);
    Ok((Some(resp.into_table(&lua)?), None))
}
/// Open a plain TCP connection to {host}:{port}, such as a dashboard or a
/// language server running on your machine. There is no TLS.
///
/// The plugin must list the host in `net_hosts`, best with its port
/// (`"127.0.0.1:7777"`): unlike `request`, `net = true` alone reaches
/// nothing. Private and loopback addresses are blocked like in `request`,
/// unless `net.allowed_private_hosts` allows them.
///
/// `read` and `write` yield, so a connection that stays open belongs in a
/// `theodore.async.spawn` task. It closes on `conn:close()`, when the handle is
/// garbage collected, and when the plugin unloads.
///
/// {opts} fields:
///   `timeout` (integer) Connect timeout in seconds, max 60 (default 10).
///     0 means the default.
///
/// @param host string Host name or IP address.
/// @param port integer Port to connect to.
/// @param opts table? Options (see above).
/// @return (theodore.net.Conn?, string?) The connection, or nil plus an error string.
/// @example
/// theodore.async.spawn(function()
///   local conn, err = theodore.net.connect("127.0.0.1", 7777)
///   if not conn then return theodore.log.error(err) end
///   conn:write("hello\n")
///   while true do
///     local chunk = conn:read()
///     if not chunk then break end
///     handle(chunk)
///   end
///   conn:close()
/// end)
#[lua_fn(guard = Net)]
async fn connect(
    _lua: Lua,
    #[ctx] egress: NetEgress,
    #[ctx] plugin: Arc<str>,
    host: String,
    port: u16,
    opts: Option<Table>,
) -> LuaResult<Pair<Conn>> {
    let secs = connect_timeout_secs(opts.as_ref())?;
    let allowed = ALLOWED_PRIVATE_HOSTS.load_full();
    let stream = try_pair!(
        timeout(
            Duration::from_secs(secs),
            open_stream(&host, port, &egress, &allowed)
        )
        .await
        .unwrap_or_else(|_| Err(format!("connect to {host}:{port} timed out after {secs}s")))
    );
    Ok((Some(Conn::track(plugin, Stream::Tcp(stream))), None))
}

/// The `timeout` option every connect takes, capped like the rest.
fn connect_timeout_secs(opts: Option<&Table>) -> LuaResult<u64> {
    Ok(opts
        .opt_nonzero("timeout")?
        .map_or(DEFAULT_CONNECT_TIMEOUT_SECS, |secs: u64| {
            secs.min(MAX_CONNECT_TIMEOUT_SECS)
        }))
}

async fn open_stream(
    host: &str,
    port: u16,
    egress: &NetEgress,
    allowed: &HostAllowlist,
) -> Result<TcpStream, String> {
    if egress.declared().is_none() {
        return Err(format!(
            "{CONNECT_NEEDS_NET_HOSTS} ({UNDECLARED_HOST_HINT})"
        ));
    }
    check_declared(host, port, egress)?;
    // No vetted addresses means a literal, which needs no real lookup, or an
    // allowlisted name, which the user trusts wherever it points.
    // Raw TCP is dialled directly, so no proxy can resolve the name for us.
    let addrs = match guard(host, port, allowed, false).await? {
        Some(vetted) => vetted,
        None => lookup(host, port).await?,
    };
    let stream = dial(&addrs)
        .await
        .map_err(|e| format!("cannot connect to {host}:{port}: {e}"))?;
    stream
        .set_nodelay(true)
        .map_err(|e| format!("cannot set TCP_NODELAY: {e}"))?;
    Ok(stream)
}

async fn dial(addrs: &[SocketAddr]) -> io::Result<TcpStream> {
    let mut last_err = io::Error::from(io::ErrorKind::AddrNotAvailable);
    for addr in addrs {
        match TcpStream::connect(*addr).await {
            Ok(stream) => return Ok(stream),
            Err(e) => last_err = e,
        }
    }
    Err(last_err)
}

/// The byte stream behind a `Conn`. Both kinds are driven through their
/// readiness API, so one read and one write can share the stream.
enum Stream {
    Tcp(TcpStream),
    #[cfg(unix)]
    Unix(UnixStream),
}

impl Stream {
    async fn readable(&self) -> io::Result<()> {
        match self {
            Self::Tcp(stream) => stream.readable().await,
            #[cfg(unix)]
            Self::Unix(stream) => stream.readable().await,
        }
    }

    fn try_read(&self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            Self::Tcp(stream) => stream.try_read(buf),
            #[cfg(unix)]
            Self::Unix(stream) => stream.try_read(buf),
        }
    }

    async fn writable(&self) -> io::Result<()> {
        match self {
            Self::Tcp(stream) => stream.writable().await,
            #[cfg(unix)]
            Self::Unix(stream) => stream.writable().await,
        }
    }

    fn try_write(&self, buf: &[u8]) -> io::Result<usize> {
        match self {
            Self::Tcp(stream) => stream.try_write(buf),
            #[cfg(unix)]
            Self::Unix(stream) => stream.try_write(buf),
        }
    }

    fn shutdown(&self) -> io::Result<()> {
        match self {
            Self::Tcp(stream) => SockRef::from(stream).shutdown(Shutdown::Both),
            #[cfg(unix)]
            Self::Unix(stream) => SockRef::from(stream).shutdown(Shutdown::Both),
        }
    }
}

/// A read or write in flight holds its own `Arc`, so the Lua handle can be
/// collected under it without closing the socket mid-call.
struct ConnState {
    stream: Stream,
    closed: AtomicBool,
    /// Reads don't wait in line like writes do. Two readers of one stream
    /// would each get a random slice of it, so a second read is refused.
    read_buf: AsyncMutex<Vec<u8>>,
    /// A tool handler and a spawned task may share the conn. Writes wait
    /// their turn here, so each one goes out whole and in call order.
    write_turn: AsyncMutex<()>,
}

impl ConnState {
    /// Another call may still hold the fd, so we only shut it down. That
    /// wakes any read or write parked on it, and the fd closes with the last
    /// `Arc`.
    fn close(&self) {
        if !self.closed.swap(true, Ordering::AcqRel)
            && let Err(e) = self.stream.shutdown()
        {
            tracing::debug!(error = %e, "socket shutdown failed");
        }
    }

    fn ensure_open(&self) -> Result<(), &'static str> {
        if self.closed.load(Ordering::Acquire) {
            return Err(CONN_CLOSED);
        }
        Ok(())
    }
}

/// A write that stops partway, cancelled or failed, leaves half a frame on
/// the wire. The next write would then look like the rest of it to the peer,
/// so we close the conn unless the write finished.
struct TornWrite<'a>(Option<&'a ConnState>);

impl Drop for TornWrite<'_> {
    fn drop(&mut self) {
        if let Some(conn) = self.0 {
            conn.close();
        }
    }
}

pub(crate) struct Conn(Arc<ConnState>);

impl Conn {
    fn track(plugin: Arc<str>, stream: Stream) -> Self {
        let state = Arc::new(ConnState {
            stream,
            closed: AtomicBool::new(false),
            read_buf: AsyncMutex::new(Vec::new()),
            write_turn: AsyncMutex::new(()),
        });
        PLUGIN_CONNS.with_borrow_mut(|conns| {
            let open = conns.entry(plugin).or_default();
            open.retain(|conn| conn.strong_count() > 0);
            open.push(Arc::downgrade(&state));
        });
        Self(state)
    }
}

pub(crate) fn close_plugin_conns(plugin: &str) {
    let conns = PLUGIN_CONNS.with_borrow_mut(|conns| conns.remove(plugin));
    for conn in conns.iter().flatten().filter_map(Weak::upgrade) {
        conn.close();
    }
    #[cfg(unix)]
    unix::close_plugin_listeners(plugin);
}

/// Wait for data and return what arrived, at most 64 KiB. Returns
/// `nil, nil` once the peer has closed its side.
///
/// Only one read at a time: a second `read()` while one is waiting returns
/// an error. A read and a write can run at the same time.
///
/// @return (string?, string?) Bytes read, or nil plus an error string, or nil, nil at end of stream.
/// @example
/// local chunk, err = conn:read()
/// if err then return theodore.log.error(err) end
/// if not chunk then print("peer closed") end
#[lua_fn]
async fn read(lua: Lua, this: UserDataRef<Conn>) -> LuaResult<Pair<LuaString>> {
    let conn = Arc::clone(&this.0);
    drop(this);
    let Ok(mut buf) = conn.read_buf.try_lock() else {
        return Ok(err_pair(READ_IN_PROGRESS));
    };
    try_pair!(conn.ensure_open());
    buf.resize(READ_CHUNK, 0);
    let read = read_some(&conn.stream, &mut buf[..]).await;
    try_pair!(conn.ensure_open());
    match read {
        Ok(0) => Ok((None, None)),
        Ok(n) => Ok((Some(lua.create_string(&buf[..n])?), None)),
        Err(e) => Ok(err_pair(format!("read failed: {e}"))),
    }
}

/// Send {data} and wait until all of it is written. Writes made while one
/// is in flight wait their turn, so each goes out whole and in call order.
/// A write that is cancelled or fails partway closes the connection,
/// because the peer would read the next write as the rest of the cut one.
///
/// @param data string Bytes to send.
/// @return (boolean?, string?) `true`, or nil plus an error string.
/// @example
/// local ok, err = conn:write(theodore.json.encode(msg) .. "\n")
/// if not ok then return theodore.log.error(err) end
#[lua_fn]
async fn write(_lua: Lua, this: UserDataRef<Conn>, data: LuaString) -> LuaResult<Pair<bool>> {
    let conn = Arc::clone(&this.0);
    drop(this);
    let data = data.as_bytes().to_vec();
    let _turn = conn.write_turn.lock().await;
    try_pair!(conn.ensure_open());
    let mut torn = TornWrite(Some(&conn));
    match write_all(&conn.stream, &data).await {
        Ok(()) => {
            torn.0 = None;
            Ok((Some(true), None))
        }
        Err(_) if conn.ensure_open().is_err() => Ok(err_pair(CONN_CLOSED)),
        Err(e) => Ok(err_pair(format!("write failed: {e}"))),
    }
}

/// The stream is shared by a read and a write at once, so both go through
/// its readiness API instead of the exclusive `AsyncRead`/`AsyncWrite` one.
async fn read_some(stream: &Stream, buf: &mut [u8]) -> io::Result<usize> {
    loop {
        stream.readable().await?;
        match stream.try_read(buf) {
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => continue,
            read => return read,
        }
    }
}

async fn write_all(stream: &Stream, mut data: &[u8]) -> io::Result<()> {
    while !data.is_empty() {
        stream.writable().await?;
        match stream.try_write(data) {
            Ok(0) => return Err(io::ErrorKind::WriteZero.into()),
            Ok(written) => data = &data[written..],
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// Close the connection. A read or write in flight ends with an error.
/// Extra calls do nothing.
///
/// @return
#[lua_fn]
fn close(_lua: &Lua, this: &Conn) -> LuaResult<()> {
    this.0.close();
    Ok(())
}

lua_class! {
    /// A TCP or Unix socket connection, from `theodore.net.connect`,
    /// `theodore.net.connect_unix` or `Listener:accept`.
    ///
    /// `read` and `write` yield until done and can run at the same time.
    /// The connection closes on `:close()`, when the handle is garbage
    /// collected, and when the plugin unloads.
    "theodore.net.Conn" => Conn, CONN_DOCS [read, write, close]
}

lua_table! {
    /// HTTP, plain TCP, and Unix sockets for plugins.
    ///
    /// `request` traffic goes over HTTPS (plain HTTP is upgraded). Private
    /// and metadata IP addresses are blocked to prevent SSRF, including
    /// after a redirect. Hosts listed in the `net.allowed_private_hosts` config
    /// option are exempt, and so is a provider plugin's own origin (see
    /// `theodore.net.request`). Failed requests (5xx) are retried automatically.
    ///
    /// Requests reuse a pool of clients, so calls to the same host share one
    /// keep-alive connection rather than pay a fresh handshake each time.
    ///
    /// `connect` follows the same rules, but only reaches hosts the plugin
    /// lists in `net_hosts`.
    ///
    /// `connect_unix` and `listen_unix` exist on Unix only. They need the
    /// `run` permission rather than `net`, because a plugin that can run
    /// `socat` already reaches every local socket.
    ///
    /// ```lua
    /// local res, err = theodore.net.request("https://example.com")
    /// if res then print(res.body) end
    /// ```
    "theodore.net" => pub(crate) fn create_net_table(perms: &PluginPermissions, egress: NetEgress, plugin: Arc<str>), DOCS [
        request(perms, egress),
        connect(perms, egress, plugin),
    ]
}

/// The plugin's own reach, checked once the SSRF guard has settled what the
/// URL really points at. See [`NetEgress`] for what a plugin may reach and
/// why the manifest is not the whole of it.
fn check_declared_host(url: &str, egress: &NetEgress) -> Result<(), String> {
    let (host, port) = extract_host_port(url).ok_or("cannot extract host from URL")?;
    check_declared(host, port, egress)
}

fn check_declared(host: &str, port: u16, egress: &NetEgress) -> Result<(), String> {
    if egress.allows(host, port) {
        return Ok(());
    }
    Err(format!(
        "blocked: {host} is not a host this plugin declared ({UNDECLARED_HOST_HINT})"
    ))
}

/// Every URL this client is about to open goes through here: scheme, SSRF and
/// the plugin's declared hosts, in that order, because the last one wants the
/// address the guard settled on. One door, so a redirect cannot reach what the
/// URL the caller wrote could not.
async fn vet(
    url: &str,
    allowed: &HostAllowlist,
    egress: &NetEgress,
) -> Result<(String, Option<DnsPin>), String> {
    let url = validate_and_upgrade_url(url, allowed)?;
    let pin = check_ssrf(&url, allowed, proxy_env()).await?;
    check_declared_host(&url, egress)?;
    Ok((url, pin))
}

async fn extract_request_params(
    url: &str,
    egress: NetEgress,
    opts: Option<&Table>,
) -> Result<RequestParams, String> {
    let allowed = ALLOWED_PRIVATE_HOSTS.load_full();
    let (url, pin) = vet(url, &allowed, &egress).await?;

    let method = opts
        .and_then(|o| o.get::<String>("method").ok())
        .map_or_else(|| GET.to_owned(), |method| method.to_ascii_uppercase());

    let headers = if let Some(tbl) = opts.and_then(|o| o.get::<Table>("headers").ok()) {
        let mut h = Vec::new();
        for pair in tbl.pairs::<String, String>() {
            let (k, v) = pair.map_err(|e| format!("invalid header: {e}"))?;
            h.push((k, v));
        }
        h
    } else {
        Vec::new()
    };

    let body = opts
        .map(|o| o.opt::<LuaValue>("body"))
        .transpose()
        .and_then(|body| match body.flatten() {
            Some(value) => bytes_arg(&value, "net.request body"),
            None => Ok(Vec::new()),
        })
        .map_err(|e| e.to_string())?;

    let timeout = opts
        .opt_nonzero::<u64>("timeout")
        .map_err(|e| e.to_string())?
        .map(|secs| Duration::from_secs(secs.min(MAX_TIMEOUT_SECS)));

    let max_bytes = opts
        .opt_nonzero("max_bytes")
        .map_err(|e| e.to_string())?
        .unwrap_or(DEFAULT_MAX_BYTES);

    let retries = opts
        .and_then(|o| o.get::<u32>("retry").ok())
        .unwrap_or(MAX_RETRIES);

    let line_match = opts
        .and_then(|o| o.get::<String>("line_match").ok())
        .map(|pattern| Regex::new(&pattern).map_err(|e| format!("{INVALID_LINE_MATCH}: {e}")))
        .transpose()?;

    Ok(RequestParams {
        url,
        method,
        headers,
        body,
        timeout,
        max_bytes,
        retries,
        line_match,
        pin,
        egress,
    })
}

fn build_request(
    client: &Client,
    url: &str,
    user_agent: &str,
    method: &str,
    headers: &[(String, String)],
    body: Vec<u8>,
) -> Result<Request, String> {
    let build_error = |e: &dyn StdError| format!("request build error: {e}");
    let parsed_method = Method::from_bytes(method.as_bytes()).map_err(|e| build_error(&e))?;
    // `User-Agent` and `user-agent` in one table are refused: which one won
    // would come down to the table's iteration order.
    let mut header_map =
        parse_headers(headers.iter().map(|(k, v)| (k, v))).map_err(|e| build_error(&e))?;
    if !header_map.contains_key(USER_AGENT_NAME) {
        let value = HeaderValue::from_str(user_agent).map_err(|e| build_error(&e))?;
        header_map.insert(USER_AGENT_NAME, value);
    }

    // hyper sends no `content-length` for an empty body, whatever the method.
    // That is how every other client sends a GET or HEAD, but servers answer a
    // POST without one with a 411, so the other methods state their zero.
    let bodyless = BODYLESS_METHODS
        .iter()
        .any(|bodyless| method.eq_ignore_ascii_case(bodyless));
    if body.is_empty() && !bodyless {
        header_map.insert(CONTENT_LENGTH, HeaderValue::from(0));
    }

    // reqwest turns the URL's `user:pass@` into Basic auth, decoding
    // percent-escapes. Setting the headers replaces what is there, so an
    // `Authorization` the caller passed wins over it.
    client
        .request(parsed_method, url)
        .headers(header_map)
        .body(body)
        .build()
        .map_err(|e| build_error(&e))
}

async fn send_with_retries(client: &Client, params: &RequestParams) -> Result<Response, NetError> {
    let is_get = params.method.eq_ignore_ascii_case(GET);
    let (user_agent, fallback_user_agent) = (USER_AGENT, Some(FALLBACK_USER_AGENT));
    let mut last_err = None;

    'retry: {
        for attempt in 0..=params.retries {
            let req = build_request(
                client,
                &params.url,
                user_agent,
                &params.method,
                &params.headers,
                params.body.clone(),
            )?;
            match client.execute(req).await {
                Ok(resp) => {
                    let status = resp.status().as_u16();
                    let is_cf_challenge = status == 403
                        && resp
                            .headers()
                            .get(CF_MITIGATED)
                            .and_then(|v| v.to_str().ok())
                            .is_some_and(|v| v.contains(CF_CHALLENGE));

                    if is_cf_challenge
                        && is_get
                        && let Some(fallback_user_agent) = fallback_user_agent
                    {
                        let req = build_request(
                            client,
                            &params.url,
                            fallback_user_agent,
                            &params.method,
                            &params.headers,
                            params.body.clone(),
                        )?;
                        match client.execute(req).await {
                            Ok(resp) => break 'retry Ok(resp),
                            Err(e) => last_err = Some(e),
                        }
                    } else if status >= 500 && attempt < params.retries {
                        continue;
                    } else {
                        break 'retry Ok(resp);
                    }
                }
                Err(e) => last_err = Some(e),
            }
        }
        Err(last_err.map_or_else(
            || NO_ATTEMPT.to_owned().into(),
            |e| NetError::Transport(e.without_url()),
        ))
    }
}

fn redirect_location(response: &Response) -> Option<String> {
    if !response.status().is_redirection() {
        return None;
    }
    let location = response.headers().get("location")?;
    if let Ok(location) = location.to_str() {
        return Some(location.to_string());
    }
    // Misconfigured servers put raw bytes in `Location` and browsers recover
    // from it, so encode them rather than drop the hop and return an empty body
    // as if the redirect had never been sent.
    let mut encoded = String::new();
    for &byte in location.as_bytes() {
        match byte {
            0x21..=0x7E => encoded.push(char::from(byte)),
            _ => encoded.push_str(&format!("%{byte:02X}")),
        }
    }
    Some(encoded)
}

/// One client per hop, because a DNS override is a property of the client and
/// cannot be attached to a single request. The pin changes with every
/// redirect, so the client has to as well.
fn build_client(key: &ClientKey) -> Result<Client, String> {
    // The providers' base, so a plugin's side requests trust the same CA
    // bundle and go through the same proxy as its chat requests.
    // Redirects stay off there too, which here means every hop goes through
    // the SSRF check instead of bouncing into 169.254.169.254.
    //
    // `User-Agent`, not `user-agent`, the way curl and browsers send it. A
    // few servers still match header names case-sensitively.
    let mut builder = client_builder().http1_title_case_headers();

    if let Some(timeout) = key.timeout {
        builder = builder.timeout(timeout);
    }
    if let Some(pin) = &key.pin {
        // Connect to the address the guard vetted instead of asking DNS again
        // and trusting whatever the second answer says.
        builder = builder.resolve(&pin.host, SocketAddr::new(pin.addr, pin.port));
    }

    builder.build().map_err(|e| format!("{CLIENT_ERROR}: {e}"))
}

/// Everything a client is built from, and so what a request can reuse one by.
/// [`build_client`] reads the key rather than the request, so a new client
/// option cannot be left out of it. If it could, a provider origin's stall
/// bounds or a pinned hop's resolve map would leak to a plain request that
/// happens to share its timeout.
#[derive(Clone, Eq, Hash, PartialEq)]
struct ClientKey {
    timeout: Option<Duration>,
    pin: Option<DnsPin>,
}

impl ClientKey {
    fn of(params: &RequestParams) -> Self {
        Self {
            timeout: params.timeout.or(Some(Duration::from_secs(DEFAULT_TIMEOUT_SECS))),
            pin: params.pin.clone(),
        }
    }
}

type PooledClient = (Arc<Client>, Instant);
type ClientPool = HashMap<ClientKey, PooledClient>;

/// The keep-alive connection cache lives inside the client, so rebuilding one
/// per call pays a handshake every time. A loop fetching the same endpoint hits the same key on every call.
/// A request holds an `Arc`, so freeing a slot only closes sockets once the
/// requests using that client are done with it.
static CLIENT_POOL: LazyLock<Mutex<ClientPool>> = LazyLock::new(Mutex::default);

fn lock_pool() -> MutexGuard<'static, ClientPool> {
    CLIENT_POOL
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn evict_idle(pool: &mut ClientPool, now: Instant) {
    pool.retain(|_, (_, seen)| now.duration_since(*seen) < CLIENT_IDLE_TTL);
}

/// Frees a slot for a newcomer, always: clients nobody has used for
/// `CLIENT_IDLE_TTL` first, then the least recently used one. Without the
/// idle sweep a host that was fetched once keeps a thread and a socket for
/// the rest of the session.
fn make_room(pool: &mut ClientPool, now: Instant) {
    evict_idle(pool, now);
    while pool.len() >= MAX_POOLED_CLIENTS {
        let Some(lru) = pool
            .iter()
            .min_by_key(|(_, (_, seen))| *seen)
            .map(|(lru, _)| lru.clone())
        else {
            break;
        };
        pool.remove(&lru);
    }
}

/// Hands out a client for `params`, reusing the pooled one when the key matches.
async fn pooled_client(params: &RequestParams) -> Result<Arc<Client>, String> {
    let key = ClientKey::of(params);
    let now = Instant::now();
    {
        let mut pool = lock_pool();
        evict_idle(&mut pool, now);
        if let Some((client, seen)) = pool.get_mut(&key) {
            *seen = now;
            return Ok(Arc::clone(client));
        }
    }
    // Built on the blocking pool: on Linux `build_client` reads and parses the
    // system's CA store, and this runs on the Lua thread's executor. Two
    // callers racing the same cold key each pay for a client, and the loser is
    // dropped when its request ends.
    let cold_key = key.clone();
    let client = Arc::new(blocking(move || build_client(&cold_key)).await?);
    let now = Instant::now();
    let mut pool = lock_pool();
    make_room(&mut pool, now);
    pool.insert(key, (Arc::clone(&client), now));
    Ok(client)
}

/// Gives back every pooled client, called when the Lua thread stops so that no
/// socket outlives the session that opened it.
pub fn clear_client_pool() {
    lock_pool().clear();
}

/// Keeps only the lines `pattern` matches, so a caller never carries the lines
/// it discards into the Lua VM. The line terminator is not part of the match,
/// so `$` anchors at the end of the line.
fn keep_lines_matching(body: &[u8], pattern: &Regex) -> Vec<u8> {
    let mut kept = Vec::new();
    for line in body.split_inclusive(|byte| *byte == b'\n') {
        let content = line.strip_suffix(b"\n").unwrap_or(line);
        let content = content.strip_suffix(b"\r").unwrap_or(content);
        if pattern.is_match(content) {
            kept.extend_from_slice(line);
        }
    }
    kept
}

async fn do_request(mut params: RequestParams) -> Result<ResponseData, NetError> {
    let allowed = ALLOWED_PRIVATE_HOSTS.load_full();
    let client = pooled_client(&params).await?;
    let mut response = send_with_retries(&client, &params).await?;

    for _ in 0..MAX_REDIRECTS {
        let Some(location) = redirect_location(&response) else {
            break;
        };
        params
            .follow_redirect(response.status().as_u16(), &location, &allowed)
            .await?;
        let client = pooled_client(&params).await?;
        response = send_with_retries(&client, &params).await?;
    }
    if redirect_location(&response).is_some() {
        return Err(format!("gave up after {MAX_REDIRECTS} redirects").into());
    }

    let status = response.status().as_u16();

    let content_type = response
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();

    let bytes = read_body(&mut response, params.max_bytes).await?;
    let bytes = match &params.line_match {
        Some(pattern) => keep_lines_matching(&bytes, pattern),
        None => bytes,
    };
    Ok(ResponseData {
        body: bytes,
        status,
        content_type,
        headers: collect_headers(response.headers()),
    })
}

/// `max_bytes` is what the caller can live with. This is where the body is
/// buffered, so [`MAX_READ_BYTES`] caps it here and no caller can get around
/// it. Asking for more is fine: every response that fits still comes through.
///
/// The buffer's capacity never goes past the limit either. A `Vec` left to
/// grow on its own can hold twice the body in capacity, which is how the
/// reporter of #1453 saw an 80 MiB body cost 200 MiB. So we size it from the
/// length hyper will stream, and without one we double only up to the limit.
/// We trust hyper's length and not the header, because a HEAD or a 304 names
/// the full size of a body that never comes.
async fn read_body(response: &mut Response, max_bytes: u64) -> Result<Vec<u8>, NetError> {
    let max_bytes = max_bytes.min(MAX_READ_BYTES);
    let declared = response.content_length();
    if let Some(len) = declared
        && len > max_bytes
    {
        return Err(
            format!("{RESPONSE_TOO_LARGE}: {len} bytes, over the {max_bytes}-byte limit").into(),
        );
    }

    let mut bytes = Vec::with_capacity(declared.unwrap_or(0) as usize);
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|e| NetError::Read(e.without_url()))?
    {
        let len = bytes.len() + chunk.len();
        if len as u64 > max_bytes {
            return Err(format!("{RESPONSE_TOO_LARGE}: over the {max_bytes}-byte limit").into());
        }
        if len > bytes.capacity() {
            let capacity = (bytes.capacity() * 2).clamp(len, max_bytes as usize);
            bytes.reserve_exact(capacity - bytes.len());
        }
        bytes.extend_from_slice(&chunk);
    }
    Ok(bytes)
}

impl RequestParams {
    /// Points the request at a redirect target after putting it through the
    /// same scheme, SSRF and declared-host rules as the URL the caller asked
    /// for.
    async fn follow_redirect(
        &mut self,
        status: u16,
        location: &str,
        allowed: &HostAllowlist,
    ) -> Result<(), String> {
        let base = Url::parse(&self.url).map_err(|e| format!("invalid URL {}: {e}", self.url))?;
        let target = base
            .join(location)
            .map_err(|e| format!("invalid redirect to {location}: {e}"))?;
        let (target, pin) = vet(target.as_str(), allowed, &self.egress).await?;

        let landed =
            Url::parse(&target).map_err(|e| format!("invalid redirect to {location}: {e}"))?;
        if authority(&base) != authority(&landed) {
            self.headers.retain(|(name, _)| {
                !CROSS_AUTHORITY_HEADERS
                    .iter()
                    .any(|sensitive| name.eq_ignore_ascii_case(sensitive))
            });
        }

        // 301, 302 and 303 turn anything that is not a read into a `GET`, the
        // way browsers and curl do it. 307 and 308 keep method and body.
        let is_read =
            self.method.eq_ignore_ascii_case("GET") || self.method.eq_ignore_ascii_case("HEAD");
        if matches!(status, 301..=303) && !is_read {
            self.method = "GET".to_string();
            self.body.clear();
        }
        self.url = target;
        self.pin = pin;
        Ok(())
    }
}

/// What decides whether a redirect stays within the same authority, the same
/// triple reqwest compares before dropping credentials.
fn authority(url: &Url) -> (&str, Option<&str>, Option<u16>) {
    (url.scheme(), url.host_str(), url.port_or_known_default())
}

async fn lookup(host: &str, port: u16) -> Result<Vec<SocketAddr>, String> {
    resolve(host, port, DNS_ATTEMPTS)
        .await
        .map_err(|e| format!("cannot resolve {host}: {e}"))
}

/// The address check for everything in `theodore.net` that opens a socket.
/// It answers `Some` when it had to ask DNS, with every address the name
/// resolved to (all passed, never empty, resolver order). The caller must use
/// those and not look the name up again. It answers `None` when DNS had no
/// say: a literal address, an allowlisted name, or a name only the proxy can
/// resolve.
async fn guard(
    host: &str,
    port: u16,
    allowed: &HostAllowlist,
    via_proxy: bool,
) -> Result<Option<Vec<SocketAddr>>, String> {
    if allowed.allows_host(host, port) {
        return Ok(None);
    }

    if let Ok(ip) = host.parse::<IpAddr>() {
        if is_private_ip(&ip) {
            return Err(format!(
                "blocked: {ip} is a private/metadata address ({ALLOWLIST_HINT})"
            ));
        }
        return Ok(None);
    }

    // A host we cannot resolve is a host we cannot vouch for, and that covers
    // being offline: the answer the guard would have judged never arrives. The
    // failure is the network's and not a verdict, so it is not worded as one.
    // Behind a proxy it is different. The proxy resolves the name, so our
    // failed lookup proves nothing. We still try, because a name that does
    // resolve to a private address must be refused either way.
    let addrs = if via_proxy {
        match resolve(host, port, PROXIED_DNS_ATTEMPTS).await {
            Ok(addrs) => addrs,
            Err(error) => {
                tracing::debug!(host, port, %error, "name lookup failed, leaving it to the proxy");
                return Ok(None);
            }
        }
    } else {
        lookup(host, port).await?
    };
    if let Some(sa) = addrs
        .iter()
        .find(|sa| is_private_ip(&sa.ip()) && !allowed.allows_ip(sa.ip(), port))
    {
        return Err(format!(
            "blocked: {host} resolves to private address {} ({ALLOWLIST_HINT})",
            sa.ip()
        ));
    }
    if addrs.is_empty() {
        return Err(format!(
            "blocked: {host} resolves to no addresses ({ALLOWLIST_HINT})"
        ));
    }
    Ok(Some(addrs))
}

/// Runs the guard and, when it had to resolve a name to reach its verdict,
/// hands back the address the request must then be pinned to.
async fn check_ssrf(
    url: &str,
    allowed: &HostAllowlist,
    proxy_env: &ProxyEnv,
) -> Result<Option<DnsPin>, String> {
    let (host, port) = extract_host_port(url).ok_or("cannot extract host from URL")?;
    let via_proxy = resolves_remotely(proxy_env, url);
    // One pinned address, the first, which is the one the client would have
    // tried first anyway.
    Ok(guard(host, port, allowed, via_proxy)
        .await?
        .map(|addrs| DnsPin {
            host: host.to_string(),
            port,
            addr: addrs[0].ip(),
        }))
}

fn is_private_ip(ip: &IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => {
            v4.is_loopback()
                || v4.is_private()
                || v4.is_link_local()
                || v4.is_unspecified()
                || is_reserved_v4(*v4)
        }
        IpAddr::V6(v6) => {
            if v6.is_loopback() || v6.is_unspecified() {
                return true;
            }
            if let Some(v4) = v6.to_ipv4_mapped() {
                return is_private_ip(&IpAddr::V4(v4));
            }
            if let Some(v4) = v6.to_ipv4() {
                return is_private_ip(&IpAddr::V4(v4));
            }
            let bytes = v6.octets();
            // fe80::/10 link-local and fec0::/10 site-local. Site-local was
            // deprecated rather than withdrawn, and stacks still route it.
            if bytes[0] == 0xfe && matches!(bytes[1] & 0xc0, 0x80 | 0xc0) {
                return true;
            }
            if bytes[0] & 0xfe == 0xfc {
                return true;
            }
            false
        }
    }
}

fn is_reserved_v4(v4: Ipv4Addr) -> bool {
    RESERVED_V4_NETS
        .iter()
        .any(|(net, prefix)| ip_in_net(v4.into(), (*net).into(), *prefix))
}

/// An allowlisted host keeps plain `http://`, because the local services
/// people put on that list rarely have a certificate.
///
/// Normalising through the WHATWG parser first is what makes the guard read the
/// host the client will dial: a trailing dot, an empty port and a percent encoded
/// zone id all survive a hand split of the authority but not this.
fn validate_and_upgrade_url(url: &str, allowed: &HostAllowlist) -> Result<String, String> {
    let parsed = Url::parse(url).map_err(|e| format!("invalid URL {url}: {e}"))?;
    let url = parsed.as_str();
    if let Some(rest) = url.strip_prefix(HTTP_SCHEME) {
        if extract_host_port(url).is_some_and(|(host, port)| allowed.allows_host(host, port)) {
            return Ok(url.to_string());
        }
        return Ok(format!("{HTTPS_SCHEME}{rest}"));
    }
    if url.starts_with(HTTPS_SCHEME) {
        return Ok(url.to_string());
    }
    Err(format!(
        "URL must start with http:// or https://, got: {url}"
    ))
}
