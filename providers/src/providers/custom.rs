use std::sync::{Arc, LazyLock, Mutex};

use config::providers::{
    ModelDef, Protocol, ProviderDef, ProvidersConfig, ThinkingFields, resolve_api_key_env,
    resolve_base_url, resolve_protocol,
};
use storage::blocking;
use serde_json::{Value, json};
use tracing::warn;

use super::codec::CodecOptions;
use super::{KeyPool, ResolvedAuth};
use crate::AgentError;
use crate::model::{Model, ModelEntry, ModelFamily, ModelInfo, ModelTier};
use crate::model_registry::{self, DeclaredTiers};
use crate::provider::{ModelBatch, Provider, ProviderStatus};
use crate::providers::Timeouts;
use crate::spec::ProviderSpec;

pub(crate) const THINKING_FIELD: &str = "thinking";

/// The base spec an `openai`-protocol declaration borrows its fallbacks and
/// family from. No slug is registered under this row: a declaration states its
/// own slug, and this answers only the generic wire defaults.
pub(crate) const OPENAI_BASE_SPEC: ProviderSpec = ProviderSpec {
    slug: "openai",
    display_name: "OpenAI-compatible",
    family: ModelFamily::Generic,
    supports_thinking: false,
    accepts_arbitrary_models: true,
    fallback_max_output: Some(16_384),
    fallback_context_window: 128_000,
};

/// What an `openai` model without `thinking_fields` spells, which is what the
/// chat path sent before the fields existed. Reasoning gateways reason unless
/// told otherwise, and this is how they are told. The model carries it
/// as its own fields, so the codec's one thinking pass sends it and a config
/// that declares fields replaces it wholesale.
static UNDECLARED_THINKING_FIELDS: LazyLock<ThinkingFields> = LazyLock::new(|| ThinkingFields {
    off: json!({THINKING_FIELD: {"type": "disabled"}})
        .as_object()
        .cloned(),
    ..ThinkingFields::default()
});

/// Only the block project adds on its own is ours to drop when a gateway refuses
/// it. Whatever a user or a plugin put there goes out as they wrote it.
pub(crate) fn carries_undeclared_thinking(model: &Model, body: &Value) -> bool {
    let undeclared = &*UNDECLARED_THINKING_FIELDS;
    let project_sends = undeclared
        .off
        .as_ref()
        .and_then(|off| off.get(THINKING_FIELD));
    model.thinking_fields.as_deref() == Some(undeclared)
        && body
            .get(THINKING_FIELD)
            .is_some_and(|sent| project_sends == Some(sent))
}

pub fn base_spec(slug: &str) -> Option<&'static ProviderSpec> {
    let config = ProvidersConfig::load();
    config.get(slug)?.protocol.map(|_| &OPENAI_BASE_SPEC)
}

fn unknown_provider(slug: &str) -> AgentError {
    AgentError::Config {
        message: format!("unknown custom provider '{slug}'"),
    }
}

pub fn create(slug: &str, timeouts: Timeouts) -> Result<Box<dyn Provider>, AgentError> {
    let config = ProvidersConfig::load();
    let def = config.get(slug).ok_or_else(|| unknown_provider(slug))?;
    let pool = KeyPool::resolve(slug, &resolve_api_key_env(slug, Some(def)))?;
    create_from(slug, def, &pool, timeouts)
}

/// The provider for an entry already read from `providers.toml`, on a key
/// already resolved for it, so discovery probes with the key it checked.
fn create_from(
    slug: &str,
    def: &ProviderDef,
    pool: &KeyPool,
    timeouts: Timeouts,
) -> Result<Box<dyn Provider>, AgentError> {
    let protocol = def.protocol.ok_or_else(|| unknown_provider(slug))?;
    let resolved = ResolvedAuth::bearer(slug, pool.current())?
        .with_base_url(resolve_base_url(slug, Some(def)));
    let auth = Arc::new(Mutex::new(resolved));

    // No `base_url`: the auth above already put the configured origin in
    // `auth.base_url`, which outranks anything the config could carry here, so
    // restating it would be the same string twice. The slug is what matters,
    // since that is how the compat layer finds `<SLUG>_BASE_URL` at all.
    let options = CodecOptions::new(protocol, slug.to_owned());
    Ok(super::codec::build(options, auth, timeouts))
}

pub fn lookup_model(slug: &str, model_id: &str) -> Option<Model> {
    let config = ProvidersConfig::load();
    let def = config.get(slug)?;
    def.protocol?;
    Some(model_from_def(def, &OPENAI_BASE_SPEC, slug, model_id))
}

/// A `providers.toml` model as the row every declaration becomes.
impl From<&ModelDef> for ModelEntry {
    fn from(def: &ModelDef) -> Self {
        Self {
            prefixes: vec![def.id.clone()],
            tier: def.tier,
            supports_tool_examples: def.supports_tool_examples,
            supports_thinking: def.supports_thinking,
            requires_thinking: def.requires_thinking.unwrap_or(false),
            supports_vision: def.supports_vision,
            max_output_tokens: def.max_output_tokens,
            context_window: def.context_window,
            thinking_fields: def.thinking_fields.clone(),
            family: None,
            default: false,
            like: def.like.clone(),
        }
    }
}

/// Build a model from an already-loaded provider definition so tier resolution
/// and id lookup can share one `providers.toml` read instead of loading twice.
/// What the entry leaves out, discovery answers before the base spec does.
fn model_from_def(
    def: &ProviderDef,
    base: &'static ProviderSpec,
    slug: &str,
    model_id: &str,
) -> Model {
    let mut row = def
        .models
        .iter()
        .find(|m| m.id == model_id)
        .map(ModelEntry::from)
        .unwrap_or_default();
    let discovered = model_registry::discovered(slug, model_id);
    let discovered = discovered.as_ref();
    // What the endpoint says it serves outranks the row `like` borrows from.
    if row.supports_vision.is_none() {
        row.supports_vision = discovered.and_then(|d| d.supports_vision);
    }
    if !row.inherit_like() {
        warn!(
            slug,
            model = model_id,
            like = row.like.as_deref(),
            "like names no model Project knows, ignoring"
        );
    }
    if row.max_output_tokens.is_none() {
        row.max_output_tokens = discovered.and_then(|d| d.max_output_tokens);
    }
    // Same precedence as the builtin path ([`Model::from_base`]): a proxy that
    // answers /v1/models with its real cap wins over the fallback window.
    if row.context_window.is_none() {
        row.context_window = discovered.and_then(|d| d.context_window);
    }
    // Resolved here rather than left to `Model::supports_thinking`, which would
    // reach the same spec through `custom::base_spec` and so re-read
    // providers.toml on every call, and would answer from whatever the builtin
    // slug discovered for a colliding model id.
    row.supports_thinking = row
        .supports_thinking
        // Spelling out how a model thinks is as good as saying that it does.
        .or_else(|| row.thinking_fields.as_ref().map(|_| true))
        .or(Some(base.supports_thinking));
    // Only the openai chat path merges the fragments into the body: the
    // responses path has no thinking wiring yet. Anywhere else they would
    // vanish without a trace.
    row.thinking_fields = match row.thinking_fields.take() {
        Some(fields) if def.protocol == Some(Protocol::Openai) => Some(fields),
        Some(_) => {
            warn!(
                slug,
                model = model_id,
                protocol = ?def.protocol,
                "thinking_fields only applies to openai-protocol providers, ignoring"
            );
            None
        }
        None if def.protocol == Some(Protocol::Openai) => Some(UNDECLARED_THINKING_FIELDS.clone()),
        None => None,
    };
    row.to_model(slug, base, model_id.to_string())
}

/// Specs declared statically in `providers.toml` (no HTTP).
pub fn declared_model_specs() -> Vec<String> {
    declared_specs_from(&ProvidersConfig::load())
}

fn declared_specs_from(config: &ProvidersConfig) -> Vec<String> {
    let mut specs = Vec::new();
    for (slug, def) in &config.providers {
        if resolve_protocol(slug, Some(def)).is_none() {
            continue;
        }
        for m in &def.models {
            specs.push(format!("{slug}/{}", m.id));
        }
    }
    specs
}

/// Models a custom provider can start on: its own `default_model`, then one
/// declared model per tier. Never the protocol's default model, because a local
/// server or proxy rarely serves it. Sorted by slug, since `providers.toml` is a
/// map and startup should pick the same provider every run.
pub fn startup_specs(tiers: &[ModelTier]) -> Vec<String> {
    startup_specs_from(&ProvidersConfig::load(), tiers)
}

fn startup_specs_from(config: &ProvidersConfig, tiers: &[ModelTier]) -> Vec<String> {
    custom_entries(config)
        .into_iter()
        .flat_map(|(slug, def)| {
            let declared = tiers.iter().filter_map(move |&tier| {
                declared_at(def, tier).map(|m| format!("{slug}/{}", m.id))
            });
            def.default_model.clone().into_iter().chain(declared)
        })
        .collect()
}

/// The tier table [`model_registry`] keeps for custom providers. A broken
/// `providers.toml` reads as no declarations rather than exiting.
pub(crate) fn declared_tiers() -> DeclaredTiers {
    declared_tiers_from(&ProvidersConfig::load_or_default())
}

/// The first model declared at a tier wins, as in [`declared_at`].
fn declared_tiers_from(config: &ProvidersConfig) -> DeclaredTiers {
    let mut declared = DeclaredTiers::new();
    for (slug, def) in custom_entries(config) {
        for model in &def.models {
            declared
                .entry(slug.clone())
                .or_default()
                .entry(model.tier)
                .or_insert_with(|| model.id.clone());
        }
    }
    declared
}

/// Custom entries [`lookup_model`] can build a model for. Sorted by slug,
/// because `providers.toml` loads into a `HashMap` and a startup pick must not
/// change from one run to the next.
fn custom_entries(config: &ProvidersConfig) -> Vec<(&String, &ProviderDef)> {
    let mut entries: Vec<_> = config
        .providers
        .iter()
        .filter(|(_, def)| def.protocol.is_some())
        .collect();
    entries.sort_unstable_by_key(|(slug, _)| *slug);
    entries
}

fn declared_at(def: &ProviderDef, tier: ModelTier) -> Option<&ModelDef> {
    def.models.iter().find(|m| m.tier == tier)
}

/// Outcome of resolving a tier against `providers.toml` in a single read.
pub enum TierLookup {
    Model(Model),
    /// Provider exists but declares no model at this tier.
    NoModelForTier(&'static ProviderSpec),
    Unknown,
}

pub fn resolve_tier(slug: &str, tier: ModelTier) -> TierLookup {
    let config = ProvidersConfig::load();
    let Some(def) = config.get(slug) else {
        return TierLookup::Unknown;
    };
    if def.protocol.is_none() {
        return TierLookup::Unknown;
    }
    match declared_at(def, tier) {
        Some(declared) => {
            TierLookup::Model(model_from_def(def, &OPENAI_BASE_SPEC, slug, &declared.id))
        }
        None => TierLookup::NoModelForTier(&OPENAI_BASE_SPEC),
    }
}

/// Reports each custom provider as one [`ModelBatch`]: a keyless entry as
/// [`ProviderStatus::MissingKey`], a `discover_models` entry with its `/models`
/// answer on top of its declared models, which stay as the fallback when the
/// probe fails, and the rest with their declared models. Entries that need no
/// probe go first, so a slow server holds none of them up. The declared tiers
/// reach the registry from this same read, so tier lookups notice edits to
/// `providers.toml`.
pub async fn discover_models(timeouts: Timeouts, mut emit: impl FnMut(ModelBatch)) {
    let (config, plans) = blocking(move || {
        let config = ProvidersConfig::load();
        let plans: Vec<Discovery> = custom_entries(&config)
            .into_iter()
            .map(|(slug, def)| Discovery::plan(slug, def, timeouts))
            .collect();
        (config, plans)
    })
    .await;
    model_registry::set_declared(declared_tiers_from(&config));
    let mut entries: Vec<_> = custom_entries(&config).into_iter().zip(plans).collect();
    entries.sort_by_key(|((_, def), _)| def.discover_models);
    for ((slug, def), plan) in entries {
        let mut models: Vec<String> = def
            .models
            .iter()
            .map(|m| format!("{slug}/{}", m.id))
            .collect();
        let status = match plan {
            Discovery::MissingKey => {
                models.clear();
                ProviderStatus::MissingKey
            }
            Discovery::Declared => ProviderStatus::Live,
            Discovery::Probe(provider) => match probe(slug, def, provider).await {
                Ok(listed) => {
                    for spec in listed {
                        if !models.contains(&spec) {
                            models.push(spec);
                        }
                    }
                    ProviderStatus::Live
                }
                Err(e) => {
                    warn!(slug, error = %e, "failed to list models for custom provider");
                    ProviderStatus::Failed(format!("{slug}: {e}"))
                }
            },
        };
        emit(ModelBatch {
            provider: slug.clone(),
            models,
            status,
        });
    }
}

/// What discovery does with an entry. Deciding it reads the saved key and
/// `[<slug>.headers]`, so every entry is decided in the blocking job that
/// read `providers.toml`.
enum Discovery {
    MissingKey,
    Declared,
    Probe(Result<Box<dyn Provider>, AgentError>),
}

impl Discovery {
    fn plan(slug: &str, def: &ProviderDef, timeouts: Timeouts) -> Self {
        match KeyPool::resolve(slug, &resolve_api_key_env(slug, Some(def))) {
            Err(_) => Self::MissingKey,
            Ok(_) if !def.discover_models => Self::Declared,
            Ok(pool) => Self::Probe(create_from(slug, def, &pool, timeouts)),
        }
    }
}

async fn probe(
    slug: &str,
    def: &ProviderDef,
    provider: Result<Box<dyn Provider>, AgentError>,
) -> Result<Vec<String>, AgentError> {
    let mut models = provider?.list_models().await?;
    overlay_declared_tiers(def, &mut models);
    model_registry::set_known_models(slug, models.clone());
    Ok(models
        .into_iter()
        .map(|m| format!("{slug}/{}", m.id))
        .collect())
}

/// Discovery via the openai compat layer never reports tiers, so stored models
/// would only resolve positionally in `spec_for_tier`, shadowing tiers declared
/// in `providers.toml`. Copying declared tiers onto the discovered entries lets
/// the metadata candidate win and keeps declared config authoritative.
fn overlay_declared_tiers(def: &ProviderDef, models: &mut [ModelInfo]) {
    for model in models {
        if let Some(declared) = def.models.iter().find(|m| m.id == model.id) {
            model.tier = Some(declared.tier);
        }
    }
}
