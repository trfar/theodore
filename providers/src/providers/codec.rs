use std::sync::{Arc, Mutex};

use reqwest::header::HeaderMap;
use serde_json::Value;
use tokio::sync::mpsc::UnboundedSender;

use storage::id::SessionRef;

use super::custom::{self, THINKING_FIELD};
use super::openai_compat::{OpenAiCompatConfig, OpenAiCompatProvider};
use super::{ResolvedAuth, Timeouts};
use crate::model::Model;
use crate::provider::{BoxFuture, Provider};
use crate::{AgentError, Message, ProviderEvent, RequestOptions, StreamResponse};

/// The one place a declaration becomes the compat layer's config, so
/// `max_tokens_field` and `include_stream_usage` pick up their defaults in one
/// place.
fn compat_config(slug: String) -> OpenAiCompatConfig {
    OpenAiCompatConfig {
        slug: slug.clone(),
        base_url: String::new(),
        max_tokens_field: "max_tokens".to_owned(),
        include_stream_usage: true,
        provider_name: slug,
    }
}

pub fn build(
    slug: String,
    auth: Arc<Mutex<ResolvedAuth>>,
    timeouts: Timeouts,
) -> Box<dyn Provider> {
    Box::new(CompatProvider {
        compat: OpenAiCompatProvider::new(compat_config(slug), timeouts),
        auth,
    })
}

pub(crate) struct CompatProvider {
    compat: OpenAiCompatProvider,
    auth: Arc<Mutex<ResolvedAuth>>,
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
            let mut body = self.compat.build_body(model, messages, system, tools, auth.top_p);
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
