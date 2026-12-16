//! Model registry with prefix-based lookup and token accounting.
//! Lookup is prefix-based: a dated snapshot matches its base row,
//! so dated snapshots resolve without registry churn. `context_tokens()` sums input + output
//! + cache reads/writes because the context window limit applies to all of them combined.

use std::any::Any;
use std::ops::AddAssign;
use std::sync::Arc;

use config::ModelPolicy;
use storage::sessions::{
    Effort, MIN_THINKING_BUDGET, StoredTokenUsage, THINKING_ADAPTIVE, THINKING_OFF,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::ThinkingConfig;
use crate::model_registry;
use crate::providers::custom;
use crate::spec::ProviderSpec;
use crate::types::{
    FALLBACK_MAX_THINKING_BUDGET, thinks_by_default,
};
pub use config::providers::ModelTier;
use config::providers::ThinkingFields;

#[derive(Debug, thiserror::Error)]
pub enum ModelError {
    #[error("model must be in 'provider/model' format (e.g. ollama/qwen3)")]
    InvalidFormat,
    #[error("unsupported provider '{0}'")]
    UnsupportedProvider(String),
    #[error("no allowed model for {0}/{1}")]
    NoAllowedModel(String, ModelTier),
    #[error("no default model for {0}/{1}")]
    NoDefault(String, ModelTier),
    #[error("model '{0}' is not allowed by provider model policy")]
    NotAllowed(String),
}

/// Metadata discovered at runtime from a provider's `/models` endpoint.
/// All fields optional -- most providers only return an ID.
///
/// `Deserialize` is what a `list_models` hook in a Lua plugin answers with, so
/// the shape a plugin may state is this one minus [`Self::provider_info`],
/// which is a stash only the Rust provider that filled it can read back. Every
/// optional field defaults, so an omitted one stays distinguishable from a
/// published negative. `Serialize` is the same shape going the other way, so a
/// golden records every field there is rather than a hand-picked few.
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct ModelInfo {
    pub id: String,
    #[serde(default)]
    pub context_window: Option<u32>,
    #[serde(default)]
    pub max_output_tokens: Option<u32>,
    #[serde(default)]
    pub supports_thinking: Option<bool>,
    #[serde(default)]
    pub supports_vision: Option<bool>,
    #[serde(default)]
    pub tier: Option<ModelTier>,
    /// Store of additional metadata from the provider.
    #[serde(skip)]
    pub provider_info: Option<Arc<dyn Any + Send + Sync>>,
    /// Opaque JSON a declaration's `list_models` attaches to the row, handed
    /// back to its `build_body` on every request for the model
    /// (`opts.model_info` in Lua). Never serialized, like
    /// [`Self::provider_info`]: the listing goldens predate it, so the request
    /// bodies of a discovery run are what pin it.
    #[serde(default, skip_serializing)]
    pub extra: Option<Value>,
}

impl ModelInfo {
    pub fn id_only(id: String) -> Self {
        Self {
            id,
            ..Self::default()
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ModelFamily {
    Claude,
    Generic,
    Gemini,
    Glm,
    Gpt,
    Synthetic,
}

impl ModelFamily {
    pub fn supports_tool_examples(self) -> bool {
        matches!(
            self,
            ModelFamily::Claude | ModelFamily::Gpt | ModelFamily::Synthetic
        )
    }

    pub fn supports_vision(self) -> bool {
        matches!(self, Self::Claude | Self::Gpt | Self::Gemini)
    }
}

/// One model as a declaration states it, whoever declared it: a row of a
/// plugin's `models` table or a `providers.toml` model. Keyed by prefix, see
/// [`lookup_entry`].
///
/// `Deserialize` is the plugin surface, decoded straight off the Lua table, so
/// its defaults are the ones a plugin author is promised. A curated file
/// states every field it has instead. `Serialize` mirrors `Deserialize` field
/// for field, defaults included, so a declared row survives a round trip.
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ModelEntry {
    /// Every id this row answers for. `prefixes[0]` is the canonical id,
    /// used wherever a concrete model has to be named.
    pub prefixes: Vec<String>,
    #[serde(default)]
    pub tier: ModelTier,
    #[serde(default)]
    pub supports_tool_examples: Option<bool>,
    #[serde(default)]
    pub supports_thinking: Option<bool>,
    #[serde(default)]
    pub requires_thinking: bool,
    /// Gates vision-only tools (`view_image`) and image blocks at request time.
    #[serde(default)]
    pub supports_vision: Option<bool>,
    /// `None` when the provider never published one. A plugin row that leaves
    /// it out takes its provider's, see [`crate::plugin::ProviderDecl`].
    #[serde(default)]
    pub max_output_tokens: Option<u32>,
    /// `None` for a `providers.toml` model that leaves it to discovery. A
    /// plugin row that leaves it out takes its provider's.
    #[serde(default)]
    pub context_window: Option<u32>,
    #[serde(default)]
    pub thinking_fields: Option<ThinkingFields>,
    /// `None` speaks the family of the spec the row is served through.
    #[serde(default)]
    pub family: Option<ModelFamily>,
    /// The model its tier resolves to when nothing else picked one.
    #[serde(default)]
    pub default: bool,
    /// `<slug>/<model>` this row is a copy of, see [`ModelEntry::inherit_like`].
    #[serde(default)]
    pub like: Option<String>,
}

/// What `like` lends: how a model behaves, which holds wherever it is served.
/// Limits, price and thinking describe one deployment and the wire it speaks,
/// so they stay with the row that borrows.
#[derive(Debug)]
pub(crate) struct Capabilities {
    pub(crate) family: ModelFamily,
    pub(crate) supports_vision: Option<bool>,
    pub(crate) supports_tool_examples: Option<bool>,
}

impl Capabilities {
    /// `target` is `<slug>/<model>` on any provider
    /// [`custom::base_spec`] answers for. Since no provider curates a model
    /// table, capabilities are resolved from the base spec's family.
    pub(crate) fn like(target: &str) -> Option<Self> {
        let (slug, _model_id) = target.split_once('/')?;
        let spec = custom::base_spec(slug)?;
        Some(Self {
            family: spec.family,
            supports_vision: None,
            supports_tool_examples: None,
        })
    }
}

impl ModelEntry {
    /// Fills the capabilities this row leaves out from the row its `like`
    /// names. False when `like` names no row Project knows.
    pub(crate) fn inherit_like(&mut self) -> bool {
        let Some(target) = &self.like else {
            return true;
        };
        let Some(borrowed) = Capabilities::like(target) else {
            return false;
        };
        self.family = self.family.or(Some(borrowed.family));
        self.supports_vision = self.supports_vision.or(borrowed.supports_vision);
        self.supports_tool_examples = self
            .supports_tool_examples
            .or(borrowed.supports_tool_examples);
        true
    }

    /// The row as the model `id`, served through `base`. A limit the row
    /// leaves out is the base's fallback, while an unstated flag stays
    /// unstated, so discovery and the spec still get to answer it.
    pub(crate) fn to_model(&self, slug: &str, base: &ProviderSpec, id: String) -> Model {
        Model {
            id,
            provider: Arc::from(slug),
            tier: self.tier,
            family: self.family.unwrap_or(base.family),
            supports_tool_examples_override: self.supports_tool_examples,
            thinking_override: ThinkingSupport::from_flags(
                self.supports_thinking,
                self.requires_thinking,
            ),
            supports_vision_override: self.supports_vision,
            max_output_tokens: self.max_output_tokens.or(base.fallback_max_output),
            turn_output_tokens: None,
            context_window: self.context_window.unwrap_or(base.fallback_context_window),
            thinking_fields: self.thinking_fields.clone().map(Box::new),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ThinkingSupport {
    No,
    Yes,
    Required,
}

impl ThinkingSupport {
    /// `requires` wins: an API that rejects thinking-off requests
    /// necessarily supports thinking.
    pub fn from_flags(supports: Option<bool>, requires: bool) -> Option<Self> {
        match (requires, supports) {
            (true, _) => Some(Self::Required),
            (false, Some(true)) => Some(Self::Yes),
            (false, Some(false)) => Some(Self::No),
            (false, None) => None,
        }
    }
}

/// One row of the thinking ladder: a value this model accepts, and what it
/// costs here. Frontends render the ladder from this instead of keeping their
/// own copy of the levels.
#[derive(Debug, Serialize, PartialEq, Eq)]
pub struct ThinkingOption {
    pub name: &'static str,
    /// The budget project would send for this row, already floored and capped.
    /// Absent on rows that are not a token budget.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tokens: Option<u32>,
    /// The row this one goes out as. A level the model does not take is
    /// sent as its nearest neighbour, and the picker shows which.
    pub sends: &'static str,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Model {
    pub id: String,
    pub provider: Arc<str>,
    pub tier: ModelTier,
    pub family: ModelFamily,
    pub supports_tool_examples_override: Option<bool>,
    /// Resolved thinking support, used by gateway providers (e.g. Aperture)
    /// that stream through a native provider chosen at runtime. `None` falls
    /// back to discovery, then the provider spec.
    pub thinking_override: Option<ThinkingSupport>,
    pub supports_vision_override: Option<bool>,
    /// What the model declares it can generate, `None` when unknown (see
    /// [`ProviderSpec::fallback_max_output`]). Stays the same across requests,
    /// because [`Self::max_thinking_budget`] scales effort levels off it.
    pub max_output_tokens: Option<u32>,
    /// What this one request may generate, when a caller trimmed the cap to a
    /// turn budget. `None` leaves the declared cap standing.
    pub turn_output_tokens: Option<u32>,
    pub context_window: u32,
    pub thinking_fields: Option<Box<ThinkingFields>>,
}

impl Model {
    pub(crate) fn effective_thinking_fields(&self) -> Option<&ThinkingFields> {
        self.thinking_fields.as_deref()
    }

    pub fn supports_thinking(&self) -> bool {
        if let Some(thinking) = self.thinking_override {
            return thinking != ThinkingSupport::No;
        }
        let Some(spec) = custom::base_spec(&self.provider) else {
            return false;
        };
        model_registry::discovered(spec.slug, &self.id)
            .and_then(|d| d.supports_thinking)
            .unwrap_or(spec.supports_thinking)
    }

    /// A model that spells its own `off` keeps it: the id rule only covers an
    /// `off` that would go out as nothing.
    pub fn requires_thinking(&self) -> bool {
        self.thinking_override == Some(ThinkingSupport::Required)
            || (thinks_by_default(&self.id)
                && self
                    .effective_thinking_fields()
                    .is_none_or(|fields| fields.off.is_none()))
    }

    /// The level `adaptive` is sent as for this model, or `None` where the
    /// API picks the depth itself. Such a level is all `adaptive` is here, so
    /// the ladder leaves the row out.
    pub fn adaptive_effort(&self) -> Option<Effort> {
        self.thinking_sent(ThinkingConfig::Adaptive).level()
    }

    /// What the request carries for `choice`. Every provider takes the choice
    /// as it is.
    pub(crate) fn thinking_sent(&self, choice: ThinkingConfig) -> ThinkingConfig {
        choice
    }

    /// Vision support, most specific first: the per-model override, then
    /// discovery, then the family default. Checked under the model's own slug
    /// too, since a custom slug can be discovered after its `Model` is built.
    pub fn supports_vision(&self) -> bool {
        if let Some(vision) = self.supports_vision_override {
            return vision;
        }
        let discovered = |slug: &str| {
            model_registry::discovered(slug, &self.id)
                .and_then(|d| d.supports_vision)
        };
        if let Some(found) = discovered(&self.provider) {
            return found;
        }
        let Some(spec) = custom::base_spec(&self.provider) else {
            return self.family.supports_vision();
        };
        discovered(spec.slug).unwrap_or_else(|| self.family.supports_vision())
    }

    pub fn supports_tool_examples(&self) -> bool {
        self.supports_tool_examples_override
            .unwrap_or_else(|| self.family.supports_tool_examples())
    }

    /// The `max_tokens` this request should carry.
    ///
    /// The turn budget is clamped on read rather than where it is set, because
    /// providers that resolve limits per request (catalog) rewrite
    /// `max_output_tokens` on the way out, long after the budget was sized.
    /// Doing it here means such a provider only has to report the cap it knows,
    /// and cannot send a budget its endpoint never offered by forgetting to
    /// re-apply the trim.
    pub fn output_tokens(&self) -> Option<u32> {
        [self.turn_output_tokens, self.max_output_tokens]
            .into_iter()
            .flatten()
            .min()
    }

    /// Half the *declared* output window, which is what an effort level is a
    /// percentage of. `None` when the window is unknown: callers must then let
    /// budgets through unclamped. Providers cap further only where the API
    /// documents a hard limit (currently just Google).
    ///
    /// Blind to the turn budget on purpose. A turn budget is what one request
    /// may spend, not what the model can do, so resolving `high` against it
    /// would redefine `high` rather than bound it. [`Self::thinking_ceiling`]
    /// does the bounding.
    pub fn max_thinking_budget(&self) -> Option<u32> {
        self.max_output_tokens
            .map(|n| (n / 2).max(MIN_THINKING_BUDGET))
    }

    /// Named thinking choices, cheapest first. Explicit wire-level names take
    /// precedence over the generic budget ladder and carry no invented token
    /// counts. Empty exactly when the model has no thinking support. A level
    /// the model does not take stays listed, because the session keeps it as
    /// a ceiling for subagents, which may run on a model that does take it.
    pub fn thinking_options(&self) -> Vec<ThinkingOption> {
        if !self.supports_thinking() {
            return Vec::new();
        }
        let declared = self
            .effective_thinking_fields()
            .filter(|fields| !fields.levels.is_empty() || fields.adaptive.is_some());
        let max = self
            .max_thinking_budget()
            .unwrap_or(FALLBACK_MAX_THINKING_BUDGET);
        (!self.requires_thinking())
            .then_some(THINKING_OFF)
            .into_iter()
            .chain(
                (ThinkingConfig::Adaptive.shown(self) == ThinkingConfig::Adaptive)
                    .then_some(THINKING_ADAPTIVE),
            )
            .map(|name| ThinkingOption {
                name,
                tokens: None,
                sends: name,
            })
            .chain(
                Effort::ALL
                    .into_iter()
                    .filter(|level| declared.is_none_or(|fields| fields.levels.contains_key(level)))
                    .map(|level| ThinkingOption {
                        name: level.as_str(),
                        tokens: declared.is_none().then(|| level.budget(max)),
                        sends: ThinkingConfig::Effort(level)
                            .shown(self)
                            .level()
                            .unwrap_or(level)
                            .as_str(),
                    }),
            )
            .collect()
    }

    /// This model carrying one request's output budget, leaving the declared
    /// cap to say what the model can do.
    pub fn with_turn_output(&self, budget: u32) -> Self {
        Self {
            turn_output_tokens: Some(budget),
            ..self.clone()
        }
    }

    /// Ceiling for the thinking one *request* may ask for: half the
    /// `max_tokens` it carries, so the answer always has room after the
    /// thinking, and no dialect is handed a budget its own `max_tokens` refuses
    /// (Anthropic 400s when the two meet).
    pub fn thinking_ceiling(&self) -> Option<u32> {
        self.output_tokens().map(|n| n / 2)
    }

    pub fn spec(&self) -> String {
        format!("{}/{}", self.provider, self.id)
    }

    pub fn provider_display_name(&self) -> &'static str {
        custom::base_spec(&self.provider).map_or("Unknown", |m| m.display_name)
    }

    /// The model for a tier within given provider. This function only picks a
    /// model within the given provider. Use `resolve_tier()` when needed to
    /// resolve a model tier to model spec from any provider.
    pub fn from_tier(slug: &str, tier: ModelTier) -> Result<Self, ModelError> {
        let Some(spec) = model_registry::spec_for_tier(slug, tier) else {
            return Err(ModelError::NoDefault(slug.to_string(), tier));
        };
        Self::from_spec(&spec)
    }

    pub fn from_tier_with_policy(
        slug: &str,
        tier: ModelTier,
        policy: &ModelPolicy,
    ) -> Result<Self, ModelError> {
        if let Ok(model) = Self::from_tier_dynamic(slug, tier)
            && policy.allows(&model.spec())
        {
            return Ok(model);
        }

        Err(ModelError::NoAllowedModel(slug.to_string(), tier))
    }

    pub fn from_tier_dynamic(slug: &str, tier: ModelTier) -> Result<Self, ModelError> {
        match custom::resolve_tier(slug, tier) {
            custom::TierLookup::Model(model) => return Ok(model),
            custom::TierLookup::NoModelForTier(_) => {
                return Err(ModelError::NoDefault(slug.to_string(), tier));
            }
            custom::TierLookup::Unknown => {}
        }
        Err(ModelError::UnsupportedProvider(slug.to_string()))
    }

    pub async fn from_spec_with_policy(
        spec: &str,
        policy: &ModelPolicy,
    ) -> Result<Self, ModelError> {
        if !policy.allows(spec) {
            return Err(ModelError::NotAllowed(spec.to_string()));
        }
        Self::from_spec(spec)
    }

    pub fn from_spec(spec: &str) -> Result<Self, ModelError> {
        let (slug, model_id) = spec.split_once('/').ok_or(ModelError::InvalidFormat)?;

        if let Some(model) = custom::lookup_model(slug, model_id) {
            return Ok(model);
        }

        Err(ModelError::UnsupportedProvider(slug.to_string()))
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TokenUsage {
    /// Non-cached input tokens. Total input = `input + cache_read + cache_creation`.
    /// u64 because a session accumulates these for its whole life; a u32
    /// running total saturates around 4.3 billion tokens.
    #[serde(rename = "input_tokens")]
    pub input: u64,
    #[serde(rename = "output_tokens")]
    pub output: u64,
    #[serde(rename = "cache_creation_input_tokens")]
    pub cache_creation: u64,
    #[serde(rename = "cache_read_input_tokens")]
    pub cache_read: u64,
}

impl From<StoredTokenUsage> for TokenUsage {
    fn from(s: StoredTokenUsage) -> Self {
        Self {
            input: s.input,
            output: s.output,
            cache_creation: s.cache_creation,
            cache_read: s.cache_read,
        }
    }
}

impl TokenUsage {
    pub fn total_input(&self) -> u64 {
        self.input
            .saturating_add(self.cache_read)
            .saturating_add(self.cache_creation)
    }

    pub fn context_tokens(&self) -> u64 {
        self.total_input().saturating_add(self.output)
    }

    pub fn format(&self) -> String {
        format!(
            "{}↑ {}↓",
            format_tokens(self.total_input()),
            format_tokens(self.output)
        )
    }
}

pub fn format_tokens(tokens: impl Into<u64>) -> String {
    let tokens = tokens.into();
    match tokens {
        0..1_000 => tokens.to_string(),
        1_000..1_000_000 => format!("{:.1}k", tokens as f64 / 1_000.0),
        _ => format!("{:.1}m", tokens as f64 / 1_000_000.0),
    }
}

impl AddAssign for TokenUsage {
    fn add_assign(&mut self, rhs: Self) {
        self.input = self.input.saturating_add(rhs.input);
        self.output = self.output.saturating_add(rhs.output);
        self.cache_creation = self.cache_creation.saturating_add(rhs.cache_creation);
        self.cache_read = self.cache_read.saturating_add(rhs.cache_read);
    }
}
