use std::collections::BTreeMap;
use std::future::Future;
use std::io;
use std::iter;
use std::pin::Pin;
use std::str::from_utf8;
use std::time::Duration;

use bytes::Buf;
use futures::stream::try_unfold;
use futures::{Stream, TryStreamExt};
use reqwest::header::{HeaderMap, HeaderName};
use reqwest::redirect::Policy;
use reqwest::{Client, ClientBuilder, Proxy, Request, RequestBuilder, Response};
use serde::Deserialize;
use serde_json::Value;
use sse_stream::{Error as SseError, Sse, SseByteStream};
use tokio::time::timeout;
use tracing::{debug, warn};

use crate::AgentError;
use crate::headers::{
    HeaderError, header_pairs, overlay, parse_headers,
};
use crate::http::{error_chain, proxy_env};
use crate::retry::RetryPolicy;

pub(crate) mod codec;
pub mod custom;
pub(crate) mod openai_compat;

const UNMAPPED_SSE_ERROR_STATUS: u16 = 400;
const EMPTY_SSE_ERROR_MESSAGE: &str = "provider sent an error frame with no detail";
const AUTHORIZATION_HEADER: &str = "authorization";
const BEARER_PREFIX: &str = "Bearer ";

/// Boxed so [`ok_sse`] can name the events its parse closure takes.
pub(crate) type SseBody = Pin<Box<dyn Stream<Item = Result<Sse, AgentError>> + Send>>;

fn bearer_value(api_key: &str) -> String {
    format!("{BEARER_PREFIX}{api_key}")
}

pub fn user_agent() -> &'static str {
    concat!(
        "project/v",
        env!("CARGO_PKG_VERSION"),
        "-g",
        env!("GIT_SHORT_HASH")
    )
}

/// Decode a tool call's JSON arguments. Empty arguments are valid, since a
/// tool without parameters sends none. Models sometimes wrap the JSON in a
/// markdown code fence or emit slightly malformed JSON (trailing commas,
/// unescaped quotes, missing braces), so a plain `serde_json` parse is tried
/// first and `jsonrepair` — which skips fences and repairs the rest — is the
/// fallback. `Err` carries why the arguments are still not JSON, which
/// dispatch reports instead of validating an empty object.
pub(crate) fn parse_tool_input(tool: &str, arguments: &str) -> Result<Value, String> {
    let arguments = arguments.trim();
    if arguments.is_empty() {
        return Ok(Value::Object(Default::default()));
    }
    let input = if let Ok(input) = serde_json::from_str(arguments) {
        debug!(tool = %tool, json = %arguments, "tool input JSON");
        input
    } else if let Ok(input) = jsonrepair::loads(arguments, &jsonrepair::Options::default()) {
        warn!(tool = %tool, json = %arguments, "repaired malformed tool JSON");
        input
    } else {
        let error = serde_json::from_str::<Value>(arguments).unwrap_err();
        warn!(error = %error, tool = %tool, json = %arguments, "malformed tool JSON");
        return Err(error.to_string());
    };
    // A `null` input is valid JSON but not a tool call: left as-is it stays
    // in the history and the next request fails server-side. Report it
    // through the invalid-input path instead, so the model fixes it.
    if input.is_null() {
        return Err("tool input was null, not an object".to_string());
    }
    Ok(input)
}

#[derive(Debug, Clone, Copy)]
pub struct Timeouts {
    pub connect: Duration,
    pub stream: Duration,
    pub low_speed: Duration,
    pub retry: RetryPolicy,
}

impl Default for Timeouts {
    fn default() -> Self {
        Self {
            connect: Duration::from_secs(10),
            stream: Duration::from_secs(300),
            low_speed: Duration::from_secs(30),
            retry: RetryPolicy::default(),
        }
    }
}

impl From<&config::ProviderConfig> for Timeouts {
    fn from(config: &config::ProviderConfig) -> Self {
        Self {
            connect: config.connect_timeout,
            stream: config.stream_timeout,
            low_speed: config.low_speed_timeout,
            retry: config.into(),
        }
    }
}

/// The credentials and the headers that ride with them: what a plugin's
/// `auth` hook or a provider's own key produced, with `[<slug>.headers]`
/// over the top. Kept by name in a [`HeaderMap`], so nothing can append a
/// second copy of a header (see [`crate::headers`]).
#[derive(Clone)]
pub struct ResolvedAuth {
    pub base_url: Option<String>,
    headers: HeaderMap,
    /// Header names that came from `[<slug>.headers]`. They win over anything
    /// the provider sets afterwards, so a key rotation cannot drop a gateway
    /// credential that replaced the built-in auth header.
    config_headers: Vec<HeaderName>,
    /// `[<slug>] top_p`, carried with the auth so whoever the slug's
    /// credentials reach sends it.
    pub top_p: Option<f64>,
}

impl ResolvedAuth {
    /// The only way to build auth, so every provider picks up
    /// `[<slug>.headers]` from `providers.toml`. Skipping it would silently
    /// ignore the user's config, which is why there is no slug-less
    /// constructor outside of tests.
    pub fn new(slug: &str, headers: Vec<(String, String)>) -> Result<Self, AgentError> {
        let mut auth = Self {
            base_url: None,
            headers: parse_headers(headers).map_err(|e| header_error(slug, &e))?,
            config_headers: Vec::new(),
            top_p: None,
        };
        if let Some(def) = config::providers::ProvidersConfig::load().get(slug) {
            auth.apply_config_headers(slug, &def.headers)?;
            auth.top_p = def.top_p;
        }
        Ok(auth)
    }

    /// Fold `[<slug>.headers]` in, expanding `${VAR}` from the environment. An
    /// unset or empty variable fails the whole provider (see
    /// `config::expand_env`).
    fn apply_config_headers(
        &mut self,
        slug: &str,
        headers: &BTreeMap<String, String>,
    ) -> Result<(), AgentError> {
        let mut expanded = Vec::with_capacity(headers.len());
        for (name, value) in headers {
            let value = config::expand_env(value).map_err(|var| {
                AgentError::Config {
                    message: format!(
                        "provider '{slug}' header '{name}': environment variable '{var}' is unset or empty"
                    ),
                }
            })?;
            expanded.push((name, value));
        }
        let configured = parse_headers(expanded).map_err(|e| header_error(slug, &e))?;
        overlay(&mut self.headers, &configured);
        self.config_headers.extend(configured.keys().cloned());
        Ok(())
    }

    pub fn header(&self, name: &str) -> Option<&str> {
        from_utf8(self.headers.get(name)?.as_bytes()).ok()
    }

    pub fn headers(&self) -> impl Iterator<Item = (&str, &str)> {
        header_pairs(&self.headers)
    }

    pub fn bearer(slug: &str, api_key: &str) -> Result<Self, AgentError> {
        Self::new(
            slug,
            vec![(AUTHORIZATION_HEADER.into(), bearer_value(api_key))],
        )
    }

    pub fn with_base_url(mut self, base_url: Option<String>) -> Self {
        self.base_url = base_url;
        self
    }

    /// The request with these headers laid over everything the provider put
    /// on it. Last, and it hands back a built [`Request`], so nothing the
    /// provider adds can land on top of the user's value or beside it.
    pub fn finish(&self, builder: RequestBuilder) -> Result<Request, AgentError> {
        let mut request = builder.build()?;
        overlay(request.headers_mut(), &self.headers);
        Ok(request)
    }
}

fn header_error(slug: &str, error: &HeaderError) -> AgentError {
    AgentError::Config {
        message: format!("provider '{slug}': {error}"),
    }
}


#[derive(Deserialize)]
pub(crate) struct SseErrorPayload {
    pub error: SseErrorDetail,
}

/// Every field is optional because rejecting any one shape throws away the whole error, and a
/// half-filled error frame still tells us an outage happened. `code` in particular arrives as a
/// string, a number or `null` depending on the provider.
#[derive(Deserialize)]
pub(crate) struct SseErrorDetail {
    #[serde(default)]
    pub r#type: String,
    #[serde(default)]
    pub code: Value,
    #[serde(default)]
    pub message: String,
    #[serde(default)]
    pub metadata: Option<SseErrorMetadata>,
}

/// Some gateways put their machine-readable tag here rather than in `type`.
#[derive(Deserialize)]
pub(crate) struct SseErrorMetadata {
    #[serde(default)]
    pub error_type: String,
}

/// A streamed error rides inside a plain 200 response, so this tag is the only clue we get about
/// what went wrong and whether waiting will help.
pub(crate) fn sse_error_status(tag: &str) -> Option<u16> {
    Some(match tag {
        "server_is_overloaded" => 529,
        "provider_overloaded" => 503,
        "provider_unavailable" => 502,
        "server_error" => 500,
        "rate_limit_exceeded" | "rate_limit_error" | "rate_limit" | "rate_limited"
        | "too_many_requests" | "tokens" => 429,
        "request_too_large" => 413,
        "not_found_error" => 404,
        "permission_error" => 403,
        "insufficient_quota" => 402,
        "invalid_api_key" => 401,
        _ => return None,
    })
}

/// A numeric `code` is a literal HTTP status, which some routers send instead
/// of a tag. Reading it as a tag would discard the only signal about whether a
/// retry can help.
fn code_status(code: &Value) -> Option<u16> {
    let status = match code {
        Value::Number(n) => u16::try_from(n.as_u64()?).ok()?,
        Value::String(s) => s.parse().ok()?,
        _ => return None,
    };
    (100..600).contains(&status).then_some(status)
}

impl SseErrorPayload {
    pub fn into_agent_error(self) -> AgentError {
        let status = sse_error_status(self.error.code.as_str().unwrap_or_default())
            .or_else(|| code_status(&self.error.code))
            .or_else(|| sse_error_status(&self.error.r#type))
            .or_else(|| {
                self.error
                    .metadata
                    .as_ref()
                    .and_then(|m| sse_error_status(&m.error_type))
            })
            .unwrap_or(UNMAPPED_SSE_ERROR_STATUS);
        if self.error.message.trim().is_empty() {
            return AgentError::api(status, EMPTY_SSE_ERROR_MESSAGE);
        }
        AgentError::api(status, self.error.message)
    }
}

impl Timeouts {
    /// The connect and stall bounds every request to a provider runs under.
    /// No total cap: a slow but moving download is not a dead one. The read
    /// timeout is one window from the send to the response head, so sending
    /// the request body counts against it where curl counted those bytes as
    /// progress, and is then re-armed by every frame of the body, which
    /// stands in for curl's window of under a byte per second.
    pub fn bound(&self, builder: ClientBuilder) -> ClientBuilder {
        builder
            .connect_timeout(self.connect)
            .read_timeout(self.low_speed)
    }
}

/// Where every client in the crate starts, so a side request (OAuth, the
/// catalogs) shares the providers' redirect, proxy and trust rules. Redirects
/// stay off: a 3xx reaches [`AgentError::from_response`] and a key header is
/// never replayed cross-origin. HTTP/1.1 stays pinned in case a dependency
/// turns on reqwest's http2 feature. The user agent is the client's default,
/// which reqwest only adds to a request that names none, so a user agent anyone
/// else sets replaces project's instead of going out beside it.
pub fn client_builder() -> ClientBuilder {
    with_system_trust(
        Client::builder()
            .redirect(Policy::none())
            .http1_only()
            .user_agent(user_agent())
            .proxy(Proxy::custom(|url| proxy_env().proxy_for(url.as_str()))),
    )
}

/// Trust comes from the platform verifier, which on Linux reads
/// `SSL_CERT_FILE` the way curl did. There `crate::tls` also accepts a
/// self-signed CA certificate from the store as the server's own, as curl did.
/// A store it cannot load leaves the builder as it is, so the build fails the
/// same way and says why. Root certificates set on the builder afterwards are
/// ignored, so a client with its own CA bundle skips this.
pub fn with_system_trust(builder: ClientBuilder) -> ClientBuilder {
    #[cfg(webpki_store)]
    if let Some(config) = crate::tls::store_config() {
        return builder.tls_backend_preconfigured(config);
    }
    builder
}

/// A store that cannot be loaded (a stale `SSL_CERT_FILE`, a container
/// without CA roots) must not take project down at startup, so the client is
/// built without roots instead and every TLS connect fails with the reason,
/// as under curl.
pub(crate) fn http_client(timeouts: Timeouts) -> Client {
    timeouts
        .bound(client_builder())
        .build()
        .unwrap_or_else(|error| {
            warn!(%error, "no trust roots could be loaded, TLS connections will fail");
            timeouts
                .bound(client_builder())
                .tls_certs_only(iter::empty())
                .build()
                .expect("an HTTP client without trust roots always builds")
        })
}

/// `Client::execute` arms the timeouts as it is called, so the send and the
/// read of the response sit together here, the one place `execute` appears.
pub(crate) async fn send_request<T, F, Fut>(
    client: &Client,
    request: Request,
    read: F,
) -> Result<T, AgentError>
where
    F: FnOnce(Response) -> Fut,
    Fut: Future<Output = Result<T, AgentError>>,
{
    let response = client.execute(request).await?;
    read(response).await
}

/// The body of a 200, or the response read as an API error.
pub(crate) async fn ok_text(client: &Client, request: Request) -> Result<String, AgentError> {
    send_request(client, request, |response| async move {
        if response.status().as_u16() != 200 {
            return Err(AgentError::from_response(response).await);
        }
        Ok(response.text().await?)
    })
    .await
}

/// A 200 handed to the SSE parser, anything else read as an API error.
pub(crate) async fn ok_sse<T, F, Fut>(
    client: &Client,
    request: Request,
    stream_timeout: Duration,
    parse: F,
) -> Result<T, AgentError>
where
    F: FnOnce(SseBody) -> Fut,
    Fut: Future<Output = Result<T, AgentError>>,
{
    send_request(client, request, |response| async move {
        if response.status().as_u16() != 200 {
            return Err(AgentError::from_response(response).await);
        }
        parse(sse_events(body_chunks(response), stream_timeout)).await
    })
    .await
}

/// The body in the chunks it arrives in. A stall is an io timeout, so it
/// retries as transient and never as the stream deadline, and the URL is left
/// out before the error is worded.
fn body_chunks(
    response: Response,
) -> impl Stream<Item = Result<impl Buf + Send, AgentError>> + Send {
    response.bytes_stream().map_err(|e| {
        let kind = if e.is_timeout() {
            io::ErrorKind::TimedOut
        } else {
            io::ErrorKind::Other
        };
        io::Error::new(kind, error_chain(&e.without_url())).into()
    })
}

/// The events the SSE parsers take. Every chunk re-arms `stream_timeout`, also
/// one that completes no event, so a server's keep-alive comments hold a slow
/// stream open.
pub(crate) fn sse_events<S, B>(chunks: S, stream_timeout: Duration) -> SseBody
where
    S: Stream<Item = Result<B, AgentError>> + Send + 'static,
    B: Buf + Send + 'static,
{
    let chunks = try_unfold(Box::pin(chunks), move |mut chunks| async move {
        match timeout(stream_timeout, chunks.try_next()).await {
            Ok(chunk) => Ok(chunk?.map(|chunk| (chunk, chunks))),
            Err(_) => Err(AgentError::Timeout {
                secs: stream_timeout.as_secs(),
            }),
        }
    });
    Box::pin(SseByteStream::new(chunks).map_err(sse_error))
}

fn sse_error(error: SseError) -> AgentError {
    match error {
        SseError::Body(source) => source
            .downcast()
            .map_or_else(|other| io::Error::other(other).into(), |error| *error),
        malformed => io::Error::new(io::ErrorKind::InvalidData, malformed).into(),
    }
}

/// Sent when no key source has one. Local engines ignore the header, so the
/// value only needs to be non-empty; a server that enforces auth rejects it.
const PLACEHOLDER_KEY: &str = "local";

/// Resolves a provider's API key from env or `providers.toml`.
#[derive(Clone, Debug)]
pub struct KeyPool {
    key: String,
}

impl KeyPool {
    /// Always succeeds: a declaration with no key anywhere falls back to a
    /// placeholder, because local engines ignore the Authorization header.
    pub fn resolve(slug: &str, env_var: &str) -> Self {
        if let Some(key) = Self::key_from_env(env_var) {
            debug!(slug, "resolved API key from env");
            return Self { key };
        }
        if let Some(key) = Self::key_from_config(slug) {
            debug!(slug, "resolved API key from providers.toml");
            return Self { key };
        }
        debug!(slug, "no key found, using placeholder for local engine");
        Self {
            key: PLACEHOLDER_KEY.to_owned(),
        }
    }

    fn key_from_env(env_var: &str) -> Option<String> {
        let raw = std::env::var(env_var).ok()?;
        let key = raw.split(',').next()?.trim().to_string();
        (!key.is_empty()).then_some(key)
    }

    fn key_from_config(slug: &str) -> Option<String> {
        config::providers::ProvidersConfig::load()
            .get(slug)
            .and_then(|d| d.api_key.clone())
    }

    pub fn current(&self) -> &str {
        &self.key
    }
}

#[cfg(test)]
mod tests {
    use super::{parse_tool_input, sse_error_status, SseErrorPayload};
    use crate::retry::RetryKind;
    use serde_json::json;

    #[test]
    fn rate_limit_error_sse_frame_retries_instead_of_dying_as_a_400() {
        // Radiance reports a model stopping/leaving its cards as an SSE
        // `rate_limit_error` inside a 200. Unmapped, it fell back to 400,
        // which retry_kind() treats as a body refusal and never retries.
        assert_eq!(sse_error_status("rate_limit_error"), Some(429));
        let payload: SseErrorPayload = serde_json::from_value(json!({
            "error": {
                "type": "rate_limit_error",
                "message": "this model is stopping or leaving its cards; send the request again"
            }
        }))
        .unwrap();
        let e = payload.into_agent_error();
        assert_eq!(e.retry_kind(), Some(RetryKind::RateLimit));
    }

    #[test]
    fn parses_valid_json() {
        let input = parse_tool_input("batch", r#"{"tool_calls":[{"tool":"read"}]}"#).unwrap();
        assert_eq!(input, json!({"tool_calls": [{"tool": "read"}]}));
    }

    #[test]
    fn empty_arguments_become_empty_object() {
        assert_eq!(parse_tool_input("batch", "").unwrap(), json!({}));
        assert_eq!(parse_tool_input("batch", "   ").unwrap(), json!({}));
    }

    #[test]
    fn null_arguments_are_rejected() {
        assert!(parse_tool_input("batch", "null").is_err());
        assert!(parse_tool_input("batch", " null ").is_err());
    }

    #[test]
    fn repairs_trailing_comma() {
        let input = parse_tool_input("batch", r#"{"tool_calls": [{"tool": "read",}],}"#).unwrap();
        assert_eq!(input, json!({"tool_calls": [{"tool": "read"}]}));
    }

    #[test]
    fn strips_markdown_fence() {
        let fenced = "```json\n{\"tool_calls\": [{\"tool\": \"read\"}]}\n```";
        let input = parse_tool_input("batch", fenced).unwrap();
        assert_eq!(input, json!({"tool_calls": [{"tool": "read"}]}));
    }

    #[test]
    fn rejects_unrepairable_json() {
        assert!(parse_tool_input("batch", "{unclosed").is_err());
    }

    #[test]
    fn prose_becomes_a_string_for_schema_to_reject() {
        // jsonrepair quotes bare prose; the schema validator then reports
        // "expected object, got string" with the preview, which is clearer
        // than the old generic "not valid JSON".
        let v = parse_tool_input("batch", "not json at all").unwrap();
        assert_eq!(v, json!("not json at all"));
    }
}

