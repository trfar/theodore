use std::collections::{BTreeSet, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex, PoisonError};
use std::time::Duration;

use futures::TryStreamExt;
use storage::id::ProjectId;
use reqwest::header::HeaderMap;
use reqwest::{Client, Method, RequestBuilder};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::mpsc::UnboundedSender;
use tracing::{debug, warn};

use super::{ResolvedAuth, SseBody, parse_tool_input};
use crate::model::Model;
use crate::{
    AgentError, ContentBlock, Message, ProviderEvent, Role, StopReason, StreamResponse,
    TokenUsage,
};

const STREAM_DONE: &str = "[DONE]";
/// `tool_calls[].index` comes straight off the wire; a bogus huge value must
/// not size the accumulator vec.
const MAX_TOOL_CALLS_PER_MESSAGE: usize = 512;
const UNNAMED_TOOL_ID_PREFIX: &str = "project_unnamed_";
/// How much of the `ProjectId` ends up in every minted tool id. Taken off the
/// tail, where the UUIDv7 keeps its random bytes (the head is the timestamp),
/// and kept short so ids stay readable in logs.
const PROCESS_TAG_LEN: usize = 8;
/// The listing every OpenAI compatible API serves, relative to the base URL.
/// Providers with a second catalog pass their own path instead.
pub(crate) const MODELS_PATH: &str = "/models";
static NEXT_UNNAMED_TOOL_ID: AtomicU64 = AtomicU64::new(0);
/// Minted once per process: the counter alone restarts at 0 on every run, so a
/// session resumed with `--continue` would mint ids that already exist in its
/// own transcript.
static PROCESS_TAG: LazyLock<String> = LazyLock::new(|| {
    let id = ProjectId::generate().to_string();
    id[id.len() - PROCESS_TAG_LEN..].to_owned()
});
/// Gateways and models that refused the thinking fields project adds. It lives in
/// a static because providers get rebuilt, on a model switch for example, and
/// each new one would pay for the refusal again. Nothing is saved to disk, so a
/// gateway that learns the fields gets them back after a restart.
static THINKING_REFUSED: Mutex<BTreeSet<(String, String)>> = Mutex::new(BTreeSet::new());

#[derive(Clone)]
pub(crate) struct OpenAiCompatConfig {
    pub slug: String,
    pub base_url: String,
    pub max_tokens_field: String,
    pub include_stream_usage: bool,
    pub provider_name: String,
}

pub(crate) struct OpenAiCompatProvider {
    client: Client,
    config: OpenAiCompatConfig,
    stream_timeout: Duration,
    /// Env / `providers.toml` override, resolved once at construction. The
    /// static compat default stays the last resort because it can be more
    /// specific than the inventory one (`http://localhost:1024/v1` vs the
    /// bare host). Request-time `auth.base_url` still wins (custom,
    /// local, dynamic).
    resolved_base_url: Option<String>,
}

impl OpenAiCompatProvider {
    pub fn new(config: OpenAiCompatConfig, timeouts: super::Timeouts) -> Self {
        let resolved_base_url = if config.slug.is_empty() {
            None
        } else {
            let providers = config::providers::ProvidersConfig::load();
            config::providers::configured_base_url(&config.slug, providers.get(&config.slug))
        };
        Self {
            client: super::http_client(timeouts),
            config,
            stream_timeout: timeouts.stream,
            resolved_base_url,
        }
    }

    pub(crate) async fn get_text(
        &self,
        auth: &ResolvedAuth,
        url: &str,
    ) -> Result<String, AgentError> {
        let request = auth.finish(self.client.get(url))?;
        super::ok_text(&self.client, request).await
    }

    pub fn build_body(
        &self,
        model: &Model,
        messages: &[Message],
        system: &str,
        tools: &Value,
        top_p: Option<f64>,
    ) -> Value {
        let wire_messages = convert_messages(messages, system);
        let wire_tools = convert_tools(tools);

        let mut body = json!({
            "model": model.id,
            "messages": wire_messages,
            "stream": true,
        });
        if let Some(top_p) = top_p {
            body["top_p"] = json!(top_p);
        }
        if let Some(max_output) = model.output_tokens() {
            body[self.config.max_tokens_field.as_str()] = json!(max_output);
        }
        if self.config.include_stream_usage {
            body["stream_options"] = json!({"include_usage": true});
        }
        if wire_tools.as_array().is_some_and(|a| !a.is_empty()) {
            body["tools"] = wire_tools;
        }
        body
    }

    /// Effective base URL: an auth-supplied value (dynamic/custom providers)
    /// wins, then the construction-time env / `providers.toml` override, then
    /// the static compat default.
    pub(crate) fn base_url(&self, auth: &ResolvedAuth) -> String {
        auth.base_url
            .as_deref()
            .or(self.resolved_base_url.as_deref())
            .unwrap_or(&self.config.base_url)
            .trim_end_matches('/')
            .to_owned()
    }

    /// Sends `body`, whose top-level `thinking_keys` are fields project added on
    /// its own. There is no way to tell up front which gateways refuse them, so
    /// they go out and a refusal costs one replay without them.
    ///
    /// We only remember the refusal once the replay works. If it fails too,
    /// with a 503 or with a 400 that just happened to name the field, the
    /// fields were not the problem and the next request offers them again.
    pub(crate) async fn stream_with_thinking_retry(
        &self,
        model: &Model,
        headers: &HeaderMap,
        mut body: Value,
        thinking_keys: &[impl AsRef<str> + Sync],
        event_tx: &UnboundedSender<ProviderEvent>,
        auth: &ResolvedAuth,
    ) -> Result<StreamResponse, AgentError> {
        if thinking_keys.is_empty() {
            return self.do_stream(model, headers, &body, event_tx, auth).await;
        }
        let gateway = (self.base_url(auth), model.id.clone());
        let refused_before = THINKING_REFUSED
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .contains(&gateway);
        if !refused_before {
            match self.do_stream(model, headers, &body, event_tx, auth).await {
                Err(error)
                    if thinking_keys
                        .iter()
                        .any(|key| error.rejects_param(key.as_ref())) =>
                {
                    warn!(
                        base_url = %gateway.0,
                        model = %model.id,
                        %error,
                        "gateway refused the thinking fields, retrying without them. \
                         Declare thinking_fields for this model to choose what is sent"
                    )
                }
                result => return result,
            }
        }
        if let Some(object) = body.as_object_mut() {
            for key in thinking_keys {
                object.remove(key.as_ref());
            }
        }
        let result = self.do_stream(model, headers, &body, event_tx, auth).await;
        if result.is_ok() {
            THINKING_REFUSED
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .insert(gateway);
        }
        result
    }

    fn build_request(&self, method: Method, path: &str, auth: &ResolvedAuth) -> RequestBuilder {
        let base = self.base_url(auth);
        self.client.request(method, format!("{base}{path}"))
    }

    /// Where a declaration's static headers meet project's and the credentials.
    /// They go over project's own and under the credentials: no denylist could
    /// say which headers carry a credential (`x-api-key`, `api-key`,
    /// `x-goog-api-key`, ...), so whatever the auth layer wrote stays, key
    /// rotation included.
    pub async fn do_stream(
        &self,
        model: &Model,
        declared_headers: &HeaderMap,
        body: &Value,
        event_tx: &UnboundedSender<ProviderEvent>,
        auth: &ResolvedAuth,
    ) -> Result<StreamResponse, AgentError> {
        let json_body = serde_json::to_vec(body)?;
        let request = auth.finish(
            self.build_request(Method::POST, "/chat/completions", auth)
                .header("content-type", "application/json")
                .headers(declared_headers.clone())
                .body(json_body),
        )?;

        debug!(
            model = %model.id,
            provider = &self.config.provider_name,
            "sending API request"
        );

        super::ok_sse(&self.client, request, self.stream_timeout, |body| {
            parse_sse(body, event_tx)
        })
        .await
    }

    /// Parses the `data` array served at `{base}{path}`, keeping the entries
    /// `parse_fn` accepts. `path` is [`MODELS_PATH`] for most providers.
    pub async fn fetch_and_parse_models(
        &self,
        auth: &ResolvedAuth,
        path: &str,
        parse_fn: impl Fn(&Value) -> Option<crate::model::ModelInfo>,
    ) -> Result<Vec<crate::model::ModelInfo>, AgentError> {
        let base = self.base_url(auth);
        let url = format!("{base}{path}");
        let body_text = self.get_text(auth, &url).await?;
        let body: Value = serde_json::from_str(&body_text)?;

        let mut models: Vec<crate::model::ModelInfo> = body["data"]
            .as_array()
            .map(|arr| arr.iter().filter_map(parse_fn).collect())
            .unwrap_or_default();
        models.sort_by(|a, b| a.id.cmp(&b.id));
        Ok(models)
    }

    fn default_model_parser(m: &Value) -> Option<crate::model::ModelInfo> {
        let id = m["id"].as_str()?;
        let context_window = m["context_length"]
            .as_u64()
            .or_else(|| m["max_model_len"].as_u64())
            .or_else(|| m["max_context_length"].as_u64())
            .and_then(|v| u32::try_from(v).ok());
        let max_output_tokens = m["max_tokens"]
            .as_u64()
            .or_else(|| m["max_output_length"].as_u64())
            .and_then(|v| u32::try_from(v).ok());
        let supports_vision = m["input_modalities"]
            .as_array()
            .or_else(|| m["architecture"]["input_modalities"].as_array())
            .map(|mods| mods.iter().any(|v| v.as_str() == Some("image")));
        Some(crate::model::ModelInfo {
            id: id.to_string(),
            context_window,
            max_output_tokens,
            supports_thinking: None,
            supports_vision,
            tier: None,
            provider_info: None,
            extra: None,
        })
    }

    pub async fn do_list_models(
        &self,
        auth: &ResolvedAuth,
    ) -> Result<Vec<crate::model::ModelInfo>, AgentError> {
        self.fetch_and_parse_models(auth, MODELS_PATH, Self::default_model_parser)
            .await
    }
}

pub fn convert_messages(messages: &[Message], system: &str) -> Vec<Value> {
    let mut out = vec![json!({"role": "system", "content": system})];

    let tool_names: HashMap<&str, &str> = messages
        .iter()
        .flat_map(|msg| {
            msg.content.iter().filter_map(|block| match block {
                ContentBlock::ToolUse { id, name, .. } => Some((id.as_str(), name.as_str())),
                _ => None,
            })
        })
        .collect();

    for msg in messages {
        match msg.role {
            Role::User => {
                let mut tool_results = Vec::new();
                let mut text_parts: Vec<&str> = Vec::new();
                let mut image_parts = Vec::new();

                for block in &msg.content {
                    match block {
                        ContentBlock::Text { text } => text_parts.push(text.as_str()),
                        ContentBlock::Image { source } => {
                            image_parts.push(json!({
                                "type": "image_url",
                                "image_url": { "url": source.to_data_url() }
                            }));
                        }
                        ContentBlock::ToolResult {
                            tool_use_id,
                            content,
                            ..
                        } => {
                            let mut tool_msg = json!({
                                "role": "tool",
                                "tool_call_id": tool_use_id,
                                "content": crate::types::non_empty_tool_result(content),
                            });
                            if let Some(name) = tool_names.get(tool_use_id.as_str()) {
                                tool_msg["name"] = json!(name);
                            }
                            tool_results.push(tool_msg);
                        }
                        ContentBlock::ToolUse { .. }
                        | ContentBlock::Thinking { .. }
                        | ContentBlock::RedactedThinking { .. }
                        | ContentBlock::Unknown(_) => {}
                    }
                }

                // Tool messages must directly follow the assistant's
                // tool_calls, before any user content.
                out.extend(tool_results);
                if !image_parts.is_empty() {
                    let mut parts = image_parts;
                    if !text_parts.is_empty() {
                        parts.push(json!({"type": "text", "text": text_parts.join("\n")}));
                    }
                    out.push(json!({"role": "user", "content": parts}));
                } else if !text_parts.is_empty() {
                    out.push(json!({"role": "user", "content": text_parts.join("\n")}));
                }
            }
            Role::Assistant => {
                let mut text = String::new();
                let mut reasoning_text = String::new();
                let mut tool_calls = Vec::new();

                for block in &msg.content {
                    match block {
                        ContentBlock::Text { text: t } => text.push_str(t),
                        ContentBlock::Thinking { thinking, .. } => {
                            reasoning_text.push_str(thinking);
                        }
                        ContentBlock::ToolUse {
                            id, name, input, ..
                        } => {
                            tool_calls.push(json!({
                                "id": id,
                                "type": "function",
                                "function": {
                                    "name": name,
                                    "arguments": input.to_string(),
                                }
                            }));
                        }
                        ContentBlock::ToolResult { .. }
                        | ContentBlock::Image { .. }
                        | ContentBlock::RedactedThinking { .. }
                        | ContentBlock::Unknown(_) => {}
                    }
                }

                if !text.is_empty() || !tool_calls.is_empty() || !reasoning_text.is_empty() {
                    // Always emit string `content` (""): some OpenAI-compatible
                    // backends reject omitted/null content on assistant tool-call messages.
                    let mut msg_obj = json!({"role": "assistant", "content": text});
                    if !reasoning_text.is_empty() {
                        msg_obj["reasoning_content"] = Value::String(reasoning_text);
                    }
                    if !tool_calls.is_empty() {
                        msg_obj["tool_calls"] = Value::Array(tool_calls);
                    }
                    out.push(msg_obj);
                }
            }
        }
    }

    out
}

/// A tool can reach us without a usable `input_schema`. Dropping it would take
/// the tool away from the model behind its back, and `{}` makes strict providers
/// (MiniMax, Kimi) reject the whole request, so it ships a schema that takes no
/// arguments.
pub(crate) fn tool_parameters(tool: &Value) -> Value {
    match tool.get("input_schema") {
        Some(schema) if schema.is_object() => schema.clone(),
        _ => json!({"type": "object", "properties": {}, "additionalProperties": true}),
    }
}

pub fn convert_tools(tools: &Value) -> Value {
    let Some(tools) = tools.as_array() else {
        return json!([]);
    };

    Value::Array(
        tools
            .iter()
            .filter_map(|t| {
                Some(json!({
                    "type": "function",
                    "function": {
                        "name": t.get("name")?,
                        "description": t.get("description")?,
                        "parameters": tool_parameters(t),
                    }
                }))
            })
            .collect(),
    )
}

#[derive(Deserialize)]
struct ToolCallDelta {
    index: usize,
    id: Option<String>,
    function: Option<FunctionDelta>,
}

#[derive(Deserialize)]
struct FunctionDelta {
    name: Option<String>,
    arguments: Option<String>,
}

#[derive(Deserialize)]
struct ChunkDelta {
    content: Option<ContentDelta>,
    reasoning_content: Option<String>,
    /// vLLM sends `reasoning` instead of `reasoning_content`, and AxonHub
    /// sends both, so a serde alias would fail on the duplicate field.
    reasoning: Option<String>,
    tool_calls: Option<Vec<ToolCallDelta>>,
}

#[derive(Deserialize, Debug)]
#[serde(untagged)]
enum ContentDelta {
    Array(Vec<ContentDeltaPart>),
    String(String),
}

#[derive(Deserialize, Debug)]
#[serde(tag = "type", rename_all = "lowercase")]
enum ContentDeltaPart {
    Text { text: String },
    Thinking { thinking: Vec<ThinkingDelta> },
}

#[derive(Deserialize, Debug)]
#[serde(untagged)]
enum ThinkingDelta {
    Block(ThinkingDeltaBlock),
    String(String),
}

#[derive(Deserialize, Debug)]
#[serde(tag = "type", rename_all = "lowercase")]
enum ThinkingDeltaBlock {
    Text { text: String },
}

#[derive(Deserialize)]
struct ChunkChoice {
    delta: Option<ChunkDelta>,
    #[serde(default)]
    message: Option<ChunkDelta>,
    finish_reason: Option<String>,
}

#[derive(Deserialize)]
struct PromptTokensDetails {
    #[serde(default)]
    cached_tokens: u64,
}

#[derive(Deserialize)]
struct ChunkUsage {
    #[serde(default)]
    prompt_tokens: u64,
    #[serde(default)]
    completion_tokens: u64,
    prompt_tokens_details: Option<PromptTokensDetails>,
    /// DeepSeek reports cache hits here instead of `prompt_tokens_details`.
    #[serde(default)]
    prompt_cache_hit_tokens: u64,
}

#[derive(Deserialize)]
struct SseChunk {
    #[serde(default)]
    choices: Vec<ChunkChoice>,
    usage: Option<ChunkUsage>,
}

struct ToolAccumulator {
    id: String,
    name: String,
    arguments: String,
}

impl ToolAccumulator {
    /// Plenty of providers never send a tool call id, so we hand out our own the
    /// moment the call shows up instead of at the end of the stream, which is
    /// what lets `ToolUseStart` carry an id the agent can match against the
    /// finished call. The counter is process wide because a parent turn and a
    /// subagent turn stream side by side, and numbering per response had both of
    /// them mint `project_unnamed_0`. The per-process tag extends that uniqueness
    /// across runs, so resuming a session cannot re-mint an id its transcript
    /// already carries.
    fn new() -> Self {
        Self {
            id: format!(
                "{UNNAMED_TOOL_ID_PREFIX}{}_{}",
                *PROCESS_TAG,
                NEXT_UNNAMED_TOOL_ID.fetch_add(1, Ordering::Relaxed)
            ),
            name: String::new(),
            arguments: String::new(),
        }
    }
}

/// The text and reasoning streamed so far. The leading whitespace some models
/// open their answer with is trimmed off its first delta.
#[derive(Default)]
pub(crate) struct StreamedText {
    text: String,
    pub(crate) reasoning: String,
    pub(crate) reasoning_id: Option<String>,
    text_started: bool,
}

impl StreamedText {
    pub(crate) fn push_text(
        &mut self,
        delta: String,
        event_tx: &UnboundedSender<ProviderEvent>,
    ) -> Result<(), AgentError> {
        if delta.is_empty() {
            return Ok(());
        }
        let delta = if self.text_started {
            delta
        } else {
            self.text_started = true;
            delta.trim_start().to_owned()
        };
        if !delta.is_empty() {
            self.text.push_str(&delta);
            event_tx.send(ProviderEvent::TextDelta { text: delta })?;
        }
        Ok(())
    }

    pub(crate) fn push_reasoning(
        &mut self,
        delta: String,
        event_tx: &UnboundedSender<ProviderEvent>,
    ) -> Result<(), AgentError> {
        if !delta.is_empty() {
            self.reasoning.push_str(&delta);
            event_tx.send(ProviderEvent::ThinkingDelta { text: delta })?;
        }
        Ok(())
    }

    pub(crate) fn into_blocks(self) -> Vec<ContentBlock> {
        let mut blocks = Vec::new();
        if !self.reasoning.is_empty() {
            blocks.push(ContentBlock::Thinking {
                thinking: self.reasoning,
                signature: None,
                reasoning_id: self.reasoning_id,
            });
        }
        if !self.text.is_empty() {
            blocks.push(ContentBlock::Text { text: self.text });
        }
        blocks
    }
}

pub(crate) fn assistant_response(
    content: Vec<ContentBlock>,
    usage: TokenUsage,
    stop_reason: Option<StopReason>,
) -> StreamResponse {
    StreamResponse {
        message: Message {
            role: Role::Assistant,
            content,
            ..Default::default()
        },
        usage,
        stop_reason,
        ..Default::default()
    }
}

pub async fn parse_sse(
    mut events: SseBody,
    event_tx: &UnboundedSender<ProviderEvent>,
) -> Result<StreamResponse, AgentError> {
    let mut streamed = StreamedText::default();
    let mut tool_accumulators: Vec<ToolAccumulator> = Vec::new();
    let mut usage = TokenUsage::default();
    let mut stop_reason: Option<StopReason> = None;

    while let Some(event) = events.try_next().await? {
        let Some(data) = event.data.as_deref().map(str::trim) else {
            continue;
        };

        if data == STREAM_DONE {
            break;
        }

        if data.contains("\"error\"")
            && let Ok(ev) = serde_json::from_str::<super::SseErrorPayload>(data)
        {
            warn!(error_type = %ev.error.r#type, message = %ev.error.message, "SSE error in stream");
            return Err(ev.into_agent_error());
        }

        let chunk: SseChunk = match serde_json::from_str(data) {
            Ok(c) => c,
            Err(e) => {
                warn!(error = %e, raw_sse = %data, "failed to parse SSE chunk");
                continue;
            }
        };

        if let Some(u) = chunk.usage {
            let cached = u
                .prompt_tokens_details
                .map_or(0, |d| d.cached_tokens)
                .max(u.prompt_cache_hit_tokens);
            usage = TokenUsage {
                input: u.prompt_tokens.saturating_sub(cached),
                output: u.completion_tokens,
                cache_read: cached,
                cache_creation: 0,
            };
        }

        let Some(choice) = chunk.choices.into_iter().next() else {
            continue;
        };

        if let Some(reason) = choice.finish_reason {
            stop_reason = Some(StopReason::from_openai(&reason));
        }

        let Some(delta) = choice.delta.or(choice.message) else {
            continue;
        };

        if let Some(reasoning) = [delta.reasoning_content, delta.reasoning]
            .into_iter()
            .flatten()
            .find(|s| !s.is_empty())
        {
            streamed.push_reasoning(reasoning, event_tx)?;
        }

        match delta.content {
            Some(ContentDelta::String(content)) => streamed.push_text(content, event_tx)?,
            Some(ContentDelta::Array(content_array)) => {
                for part in content_array {
                    match part {
                        ContentDeltaPart::Thinking { thinking } => {
                            for thinking_block in thinking {
                                let content = match thinking_block {
                                    ThinkingDelta::Block(ThinkingDeltaBlock::Text {
                                        text: content_str,
                                    }) => content_str,
                                    ThinkingDelta::String(content_str) => content_str,
                                };
                                streamed.push_reasoning(content, event_tx)?;
                            }
                        }
                        ContentDeltaPart::Text { text } => {
                            streamed.push_text(text, event_tx)?;
                        }
                    }
                }
            }
            _ => {}
        }

        if let Some(tc_deltas) = delta.tool_calls {
            for tc in tc_deltas {
                if tc.index >= MAX_TOOL_CALLS_PER_MESSAGE {
                    warn!(index = tc.index, "ignoring out-of-range tool call index");
                    continue;
                }
                while tool_accumulators.len() <= tc.index {
                    tool_accumulators.push(ToolAccumulator::new());
                }
                let acc = &mut tool_accumulators[tc.index];
                let was_unnamed = acc.name.is_empty();
                // An "" id off the wire is no id at all, and it must not wipe ours.
                if let Some(id) = tc.id.filter(|id| !id.is_empty()) {
                    acc.id = id;
                }
                // GLM-5.2 via Mistral sends "" names in subsequent chunks; skip to keep the accumulated name.
                if let Some(func) = tc.function {
                    if let Some(name) = func.name
                        && !name.is_empty()
                    {
                        acc.name = name;
                    }
                    if let Some(args) = func.arguments {
                        acc.arguments.push_str(&args);
                    }
                }
                if was_unnamed && !acc.name.is_empty() {
                    event_tx.send(ProviderEvent::ToolUseStart {
                        id: acc.id.clone(),
                        name: acc.name.clone(),
                    })?;
                }
            }
        }
    }

    let mut content_blocks = streamed.into_blocks();

    for acc in tool_accumulators {
        let name = if acc.name.is_empty() {
            warn!(id = %acc.id, raw_args = %acc.arguments, "provider sent empty tool_use name; substituting placeholder");
            "project_unknown_tool".to_owned()
        } else {
            acc.name
        };
        let block = match parse_tool_input(&name, &acc.arguments) {
            Ok(input) => ContentBlock::tool_use(acc.id, name, input),
            Err(error) => ContentBlock::invalid_tool_use(acc.id, name, error),
        };
        content_blocks.push(block);
    }

    Ok(assistant_response(content_blocks, usage, stop_reason))
}

#[cfg(test)]
mod tests {
    use super::convert_messages;
    use crate::{ContentBlock, Message, Role};
    use serde_json::json;

    fn assistant_tool_call(id: &str, name: &str) -> Message {
        Message {
            role: Role::Assistant,
            content: vec![ContentBlock::tool_use(id, name, json!({}))],
            ..Default::default()
        }
    }

    fn user_tool_result(id: &str, content: &str) -> Message {
        Message {
            role: Role::User,
            content: vec![ContentBlock::tool_result(id, content, false)],
            ..Default::default()
        }
    }

    #[test]
    fn tool_messages_carry_the_call_name() {
        let wire = convert_messages(
            &[
                assistant_tool_call("call-1", "read"),
                user_tool_result("call-1", "file contents"),
            ],
            "system",
        );
        assert_eq!(
            wire[2],
            json!({
                "role": "tool",
                "tool_call_id": "call-1",
                "name": "read",
                "content": "file contents",
            })
        );
    }

    #[test]
    fn parallel_tool_results_each_get_their_own_name() {
        let wire = convert_messages(
            &[
                Message {
                    role: Role::Assistant,
                    content: vec![
                        ContentBlock::tool_use("call-1", "read", json!({})),
                        ContentBlock::tool_use("call-2", "bash", json!({})),
                    ],
                    ..Default::default()
                },
                Message {
                    role: Role::User,
                    content: vec![
                        ContentBlock::tool_result("call-2", "ran", false),
                        ContentBlock::tool_result("call-1", "read", false),
                    ],
                    ..Default::default()
                },
            ],
            "system",
        );
        assert_eq!(wire[2]["name"], json!("bash"));
        assert_eq!(wire[3]["name"], json!("read"));
    }

    #[test]
    fn tool_result_without_a_calling_assistant_omits_name() {
        let wire = convert_messages(&[user_tool_result("orphan", "stale")], "system");
        assert_eq!(
            wire[1],
            json!({
                "role": "tool",
                "tool_call_id": "orphan",
                "content": "stale",
            })
        );
    }

    #[test]
    fn tool_result_is_named_even_when_result_precedes_call() {
        let wire = convert_messages(
            &[
                user_tool_result("call-1", "early"),
                assistant_tool_call("call-1", "read"),
            ],
            "system",
        );
        assert_eq!(wire[1]["name"], json!("read"));
    }
}
