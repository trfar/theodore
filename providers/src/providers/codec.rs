use std::borrow::Cow;
use std::sync::{Arc, Mutex};

use reqwest::header::HeaderMap;
use serde_json::Value;
use tokio::sync::mpsc::UnboundedSender;

use config::providers::Protocol;
use storage::id::SessionRef;

use super::custom::{self, THINKING_FIELD};
use super::openai_compat::{DEFAULT_MAX_TOKENS_FIELD, OpenAiCompatConfig, OpenAiCompatProvider};
use super::{ResolvedAuth, Timeouts};
use crate::model::Model;
use crate::provider::{BoxFuture, Provider};
use crate::{AgentError, Message, ProviderEvent, RequestOptions, StreamResponse};

/// Everything the openai codec is made of, passed whole so a new option is
/// one more field here rather than one more argument at every call site.
/// `Cow` throughout because the fields land in an [`OpenAiCompatConfig`],
/// which the native providers fill with `&'static str`.
pub struct CodecOptions {
    pub protocol: Protocol,
    /// Never empty: it is the key
    /// [`config::providers::configured_base_url`] looks the user's
    /// `<SLUG>_BASE_URL` and `providers.toml` origin up under.
    pub slug: Cow<'static, str>,
    /// The origin the declaration itself names, and the weakest of the three
    /// (see [`OpenAiCompatProvider::base_url`]): the user's env var and
    /// `providers.toml` beat it.
    pub base_url: Cow<'static, str>,
    /// A log label, the slug by default.
    pub provider_name: Cow<'static, str>,
    pub system_prefix: Option<String>,
}

impl CodecOptions {
    /// Everything but the protocol and the slug behaves as a plain openai
    /// endpoint, so a caller states only what it differs on.
    pub fn new(protocol: Protocol, slug: impl Into<Cow<'static, str>>) -> Self {
        let slug = slug.into();
        Self {
            protocol,
            base_url: Cow::Borrowed(""),
            provider_name: slug.clone(),
            slug,
            system_prefix: None,
        }
    }
}

/// Where a declaration's wire options become the compat layer's, so
/// `max_tokens_field` and `include_stream_usage` pick up their defaults in one
/// place.
fn compat_config(options: &CodecOptions) -> OpenAiCompatConfig {
    OpenAiCompatConfig {
        slug: options.slug.clone(),
        base_url: options.base_url.clone(),
        max_tokens_field: Cow::Borrowed(DEFAULT_MAX_TOKENS_FIELD),
        include_stream_usage: true,
        provider_name: options.provider_name.clone(),
    }
}

/// The one place a protocol picks its codec. Every codec here honours
/// `system_prefix`.
pub fn build(
    options: CodecOptions,
    auth: Arc<Mutex<ResolvedAuth>>,
    timeouts: Timeouts,
) -> Box<dyn Provider> {
    let _ = options.protocol;
    Box::new(CompatProvider {
        compat: OpenAiCompatProvider::new(compat_config(&options), timeouts),
        auth,
        system_prefix: options.system_prefix,
    })
}

pub(crate) struct CompatProvider {
    compat: OpenAiCompatProvider,
    auth: Arc<Mutex<ResolvedAuth>>,
    system_prefix: Option<String>,
}

impl CompatProvider {
    /// GLM and Kimi keep reasoning unless they get the default `thinking`
    /// block, but LiteLLM in front of Azure answers any field it does not know
    /// with a 400, so the block is offered and dropped on refusal.
    async fn stream_chat(
        &self,
        model: &Model,
        headers: &HeaderMap,
        body: Value,
        event_tx: &UnboundedSender<ProviderEvent>,
        auth: &ResolvedAuth,
    ) -> Result<StreamResponse, AgentError> {
        let thinking_keys: &[&str] = if custom::carries_undeclared_thinking(model, &body) {
            &[THINKING_FIELD]
        } else {
            &[]
        };
        self.compat
            .stream_with_thinking_retry(model, headers, body, thinking_keys, event_tx, auth)
            .await
    }
}

#[warn(clippy::missing_trait_methods)]
impl Provider for CompatProvider {
    fn stream_message<'a>(
        &'a self,
        model: &'a Model,
        messages: &'a [Message],
        system: &'a str,
        tools: &'a Value,
        event_tx: &'a UnboundedSender<ProviderEvent>,
        opts: RequestOptions,
        session_id: Option<&'a SessionRef>,
    ) -> BoxFuture<'a, Result<StreamResponse, AgentError>> {
        Box::pin(async move {
            let auth = self.auth.lock().unwrap().clone();
            let mut buf = String::new();
            let system = super::with_prefix(&self.system_prefix, system, &mut buf);
            let mut body = self.compat.build_body(
                model,
                messages,
                system,
                tools,
                opts.thinking,
                auth.top_p,
            );
            opts.thinking.apply_thinking(&mut body, model);
            let _ = session_id;
            self.stream_chat(model, &HeaderMap::new(), body, event_tx, &auth)
                .await
        })
    }

    fn list_models(&self) -> BoxFuture<'_, Result<Vec<crate::model::ModelInfo>, AgentError>> {
        let auth = self.auth.lock().unwrap().clone();
        Box::pin(async move { self.compat.do_list_models(&auth).await })
    }
}
