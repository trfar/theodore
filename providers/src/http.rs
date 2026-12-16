//! The proxy rules the provider client and project.net share, and the name lookup
//! project.net vets addresses with.

use std::env;
use std::error::Error;
use std::io;
use std::iter;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::sync::LazyLock;
use std::time::Duration;

use config::split_host_port;
use reqwest::{Error as ReqwestError, Proxy};
use tokio::net::lookup_host;
use tokio::time::sleep;

pub const HTTP_SCHEME: &str = "http://";
pub const HTTPS_SCHEME: &str = "https://";
const HTTP_PORT: u16 = 80;
const HTTPS_PORT: u16 = 443;
pub const DNS_ATTEMPTS: u32 = 3;
const NO_PROXY_ALL: &str = "*";
const NO_PROXY_SEPARATOR: char = ',';
const NO_PROXY_BLANKS: [char; 2] = [' ', '\t'];
const CIDR_SEPARATOR: char = '/';
const DNS_RETRY_DELAY: Duration = Duration::from_millis(150);

static PROXY_ENV: LazyLock<ProxyEnv> =
    LazyLock::new(|| ProxyEnv::from_env(|name| env::var(name).ok()));

/// The proxy settings read from the environment once, for the process.
pub fn proxy_env() -> &'static ProxyEnv {
    &PROXY_ENV
}

/// Which proxy a request goes through, and so whether the proxy resolves the
/// host name instead of us. Sandboxes like nono block DNS and only let traffic
/// out through their proxy, so there the proxy has to resolve names for us.
///
/// The guard and the client have to agree exactly. If we think the proxy
/// resolves a name but the client resolves it, the client connects to an
/// address the guard never checked. So the client is handed its proxy from
/// [`Self::proxy_for`] too, instead of reading the environment by its own rules.
#[derive(Debug, Default)]
pub struct ProxyEnv {
    http: Option<String>,
    https: Option<String>,
    no_proxy: String,
}

impl ProxyEnv {
    /// Same rules as curl. An empty variable counts as unset. Plain http only
    /// reads lowercase `http_proxy`, because under CGI a request's `Proxy:`
    /// header turns into `HTTP_PROXY` and would let a client pick our proxy.
    /// A proxy reqwest cannot parse counts as unset too, since the client goes
    /// direct past it.
    pub fn from_env(var: impl Fn(&str) -> Option<String>) -> Self {
        let var = |name: &str| var(name).filter(|value| !value.is_empty());
        let proxy = |name: &str| var(name).filter(|value| Proxy::all(value.as_str()).is_ok());
        let all = || proxy("all_proxy").or_else(|| proxy("ALL_PROXY"));
        Self {
            http: proxy("http_proxy").or_else(all),
            https: proxy("https_proxy")
                .or_else(|| proxy("HTTPS_PROXY"))
                .or_else(all),
            no_proxy: var("no_proxy")
                .or_else(|| var("NO_PROXY"))
                .unwrap_or_default(),
        }
    }

    pub fn proxy_for(&self, url: &str) -> Option<&str> {
        let (host, _) = extract_host_port(url)?;
        let proxy = if url.starts_with(HTTPS_SCHEME) {
            &self.https
        } else {
            &self.http
        };
        proxy
            .as_deref()
            .filter(|_| !no_proxy_matches(&self.no_proxy, host))
    }
}

/// curl's `NO_PROXY` rule for a host: an entry matches the name itself and
/// every subdomain, with leading and trailing dots ignored, and an address
/// matches an entry in CIDR notation that covers it.
fn no_proxy_matches(no_proxy: &str, host: &str) -> bool {
    if no_proxy == NO_PROXY_ALL {
        return true;
    }
    let host = host.trim_end_matches('.');
    let address = host.parse::<IpAddr>().ok();
    for segment in no_proxy.split(NO_PROXY_SEPARATOR) {
        let segment = segment.trim_matches(NO_PROXY_BLANKS);
        let entry = segment
            .split_once(NO_PROXY_BLANKS)
            .map_or(segment, |(entry, _)| entry);
        if domain_matches(entry.trim_matches('.').as_bytes(), host.as_bytes())
            || address.is_some_and(|address| cidr_matches(entry, address))
        {
            return true;
        }
        // curl stops reading the list at a blank inside an entry.
        if entry.len() < segment.len() {
            return false;
        }
    }
    false
}

/// `10.0.0.0/8` or `fe80::/10`: the address shares the network's leading
/// bits. An entry of the other address family never matches.
fn cidr_matches(entry: &str, address: IpAddr) -> bool {
    let Some((network, bits)) = entry.split_once(CIDR_SEPARATOR) else {
        return false;
    };
    let Ok(bits) = bits.parse::<u32>() else {
        return false;
    };
    let (network, address, width) = match (network.parse::<IpAddr>(), address) {
        (Ok(IpAddr::V4(network)), IpAddr::V4(address)) => (
            u128::from(u32::from(network)),
            u128::from(u32::from(address)),
            Ipv4Addr::BITS,
        ),
        (Ok(IpAddr::V6(network)), IpAddr::V6(address)) => {
            (u128::from(network), u128::from(address), Ipv6Addr::BITS)
        }
        _ => return false,
    };
    bits <= width && (network ^ address).checked_shr(width - bits).unwrap_or(0) == 0
}

fn domain_matches(entry: &[u8], host: &[u8]) -> bool {
    !entry.is_empty()
        && host.len().checked_sub(entry.len()).is_some_and(|split| {
            let (head, tail) = host.split_at(split);
            tail.eq_ignore_ascii_case(entry) && (head.is_empty() || head.ends_with(b"."))
        })
}

/// Host and port of an `http(s)` URL. Any userinfo is dropped, so
/// `https://example.com@127.0.0.1/` is seen for the loopback address it is.
pub fn extract_host_port(url: &str) -> Option<(&str, u16)> {
    let (rest, default_port) = url
        .strip_prefix(HTTPS_SCHEME)
        .map(|rest| (rest, HTTPS_PORT))
        .or_else(|| url.strip_prefix(HTTP_SCHEME).map(|rest| (rest, HTTP_PORT)))?;
    let authority = rest.split(['/', '?', '#']).next()?;
    let authority = authority.rsplit_once('@').map_or(authority, |(_, h)| h);
    let (host, port) = split_host_port(authority)?;
    Some((host, port.unwrap_or(default_port)))
}

/// A resolver saying "try again" (a cold cache, a link that just came back)
/// has not answered yet, so a few retries go out before the lookup counts as
/// a failure.
pub async fn resolve(host: &str, port: u16, attempts: u32) -> io::Result<Vec<SocketAddr>> {
    let mut attempt = 1;
    loop {
        match lookup_host((host, port)).await {
            Ok(addrs) => return Ok(addrs.collect()),
            Err(e) if attempt >= attempts => return Err(e),
            Err(e) => {
                tracing::debug!(host, port, attempt, error = %e, "name lookup failed, retrying")
            }
        }
        attempt += 1;
        sleep(DNS_RETRY_DELAY).await;
    }
}

/// reqwest's own message is only the outermost layer, "error sending request",
/// so the causes beneath it are spelled out. Each layer loses the ` for url
/// (..)` reqwest appends, since a URL can carry a key in the path or query.
pub fn error_chain(error: &(dyn Error + 'static)) -> String {
    causes(error)
        .map(
            |e| match e.downcast_ref::<ReqwestError>().and_then(ReqwestError::url) {
                Some(url) => e.to_string().replace(&format!(" for url ({url})"), ""),
                None => e.to_string(),
            },
        )
        .collect::<Vec<_>>()
        .join(": ")
}

/// The connection was never made: no socket listening, no route to it, a name
/// that does not resolve, a handshake that failed, or a proxy that refused the
/// tunnel.
///
/// A timeout stays out: both the connect timeout and the read timeout answer
/// `is_timeout()`, and an expired connect and a stall on a stream that was
/// already flowing want opposite budgets, which the error alone cannot say.
/// So a timeout retries as transient, unbounded, and a blackholed SYN keeps
/// trying where a refused port gives up in seconds. Splitting the two means
/// tracking whether any byte ever arrived.
pub fn is_connect_failure(error: &ReqwestError) -> bool {
    error.is_connect() && !error.is_timeout()
}

fn causes<'a>(error: &'a (dyn Error + 'static)) -> impl Iterator<Item = &'a (dyn Error + 'static)> {
    iter::successors(Some(error), |&e| e.source())
}
