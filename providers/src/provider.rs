use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use serde_json::Value;
use tokio::sync::mpsc::UnboundedSender;
use tokio::sync::mpsc::unbounded_channel;
use tracing::{debug, warn};

use config::ModelPolicy;
use storage::blocking;
use storage::id::SessionRef;

use crate::model::{Model, ModelInfo};
use crate::providers::{Timeouts, custom};
use crate::{AgentError, Message, ProviderEvent, RequestOptions, StreamResponse};

pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

pub trait Provider: Send + Sync {
    #[allow(clippy::too_many_arguments)]
    fn stream_message<'a>(
        &'a self,
        model: &'a Model,
        messages: &'a [Message],
        system: &'a str,
        tools: &'a Value,
        event_tx: &'a UnboundedSender<ProviderEvent>,
        opts: RequestOptions,
        session_id: Option<&'a SessionRef>,
    ) -> BoxFuture<'a, Result<StreamResponse, AgentError>>;

    /// The models this provider serves right now. A failed listing must return
    /// an error, never a static or cached fallback: discovery reads a clean
    /// answer as proof that a model missing from it is retired, and hides that
    /// model from the picker's recents.
    fn list_models(&self) -> BoxFuture<'_, Result<Vec<ModelInfo>, AgentError>>;
}

pub fn provider_for_slug(slug: &str, timeouts: Timeouts) -> Result<Box<dyn Provider>, AgentError> {
    custom::create(slug, timeouts)
}

pub fn provider_available(slug: &str) -> bool {
    provider_for_slug(slug, Timeouts::default()).is_ok()
}

pub fn from_model(model: &mut Model, timeouts: Timeouts) -> Result<Box<dyn Provider>, AgentError> {
    let provider = provider_for_slug(&model.provider, timeouts)?;
    debug!(provider = %model.provider, model = %model.id, "provider created");
    Ok(provider)
}

pub fn from_model_fallback(model: &mut Model, timeouts: Timeouts) -> Box<dyn Provider> {
    match from_model(model, timeouts) {
        Ok(provider) => provider,
        Err(e) => {
            warn!(error = %e, "provider creation failed, using unconfigured provider");
            Box::new(UnconfiguredProvider)
        }
    }
}

struct UnconfiguredProvider;

const NOT_CONFIGURED: &str = "no provider configured: run /login or `project auth login`";

impl Provider for UnconfiguredProvider {
    fn stream_message<'a>(
        &'a self,
        _model: &'a Model,
        _messages: &'a [Message],
        _system: &'a str,
        _tools: &'a Value,
        _event_tx: &'a UnboundedSender<ProviderEvent>,
        _opts: RequestOptions,
        _session_id: Option<&'a SessionRef>,
    ) -> BoxFuture<'a, Result<StreamResponse, AgentError>> {
        Box::pin(async {
            Err(AgentError::Config {
                message: NOT_CONFIGURED.to_string(),
            })
        })
    }

    fn list_models(&self) -> BoxFuture<'_, Result<Vec<ModelInfo>, AgentError>> {
        Box::pin(async {
            Err(AgentError::Config {
                message: NOT_CONFIGURED.to_string(),
            })
        })
    }
}

pub async fn from_model_async(
    model: &mut Model,
    timeouts: Timeouts,
) -> Result<Box<dyn Provider>, AgentError> {
    let slug = Arc::clone(&model.provider);
    let id = model.id.clone();
    let provider = blocking(move || provider_for_slug(&slug, timeouts)).await?;
    debug!(provider = %model.provider, model = %id, "provider created");
    Ok(provider)
}

/// One provider's answer to [`fetch_all_models`].
pub struct ModelBatch {
    pub provider: String,
    pub models: Vec<String>,
    pub status: ProviderStatus,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProviderStatus {
    /// Listed live, so a model missing from it is gone.
    Live,
    /// The listing failed with this warning; any models are a static fallback.
    Failed(String),
    /// A `providers.toml` entry with no key to call it with.
    MissingKey,
}

pub(crate) fn provider_of(spec: &str) -> &str {
    spec.split_once('/').map_or(spec, |(provider, _)| provider)
}

/// The offline twin of [`fetch_all_models`]: the models every custom provider
/// declares statically, filtered by the policy.
pub fn available_model_specs(policy: &ModelPolicy) -> Vec<String> {
    let mut specs = custom::declared_model_specs();
    specs.retain(|spec| policy.allows(spec));
    specs
}

pub async fn fetch_all_models(
    policy: &ModelPolicy,
    on_ready: impl FnMut(ModelBatch),
    on_done: Option<Box<dyn FnOnce() + Send>>,
) {
    fetch_built(policy, on_ready, on_done).await;
}

/// [`fetch_all_models`] over custom providers.
pub(crate) async fn fetch_built(
    policy: &ModelPolicy,
    mut on_ready: impl FnMut(ModelBatch),
    on_done: Option<Box<dyn FnOnce() + Send>>,
) {
    let (tx, mut rx) = unbounded_channel();
    let timeouts = Timeouts::default();

    tokio::spawn(custom::discover_models(timeouts, move |batch| {
        let _ = tx.send(batch);
    }));

    while let Some(mut batch) = rx.recv().await {
        batch.models.retain(|spec| policy.allows(spec));
        on_ready(batch);
    }
    if let Some(done) = on_done {
        done();
    }
}

/// A `Model` is a snapshot of the registry, and discovery can land long after it
/// was built, so a headless session calls this before every turn. If the spec no
/// longer resolves, the old model is still better than none.
pub fn refresh_model(model: &mut Model, _provider: &dyn Provider) {
    let spec = model.spec();
    let Ok(resolved) = Model::from_spec(&spec) else {
        return;
    };
    if resolved != *model {
        debug!(
            spec = %spec,
            old_window = model.context_window,
            new_window = resolved.context_window,
            old_max_output = ?model.max_output_tokens,
            new_max_output = ?resolved.max_output_tokens,
            "model metadata refreshed from the registry"
        );
        *model = resolved;
    }
}

