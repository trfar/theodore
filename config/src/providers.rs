use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::fs;
use std::path::PathBuf;
use std::process;
use std::sync::Mutex;
use std::time::SystemTime;

use serde::{Deserialize, Serialize};
use std::str::FromStr;
use tracing::debug;

use storage::paths;
use storage::sessions::Effort;
use serde_json::{Map as JsonMap, Value as JsonValue};

const PROVIDERS_FILE: &str = "providers.toml";
const BAD_CONFIG_EXIT_CODE: i32 = 2;
pub const BASE_URL_ENV_SUFFIX: &str = "_BASE_URL";

/// Where the last parse came from and what the file looked like then. The
/// config path follows the project directory, so one process can read more
/// than one of these.
type FileStamp = (PathBuf, Option<SystemTime>, u64);

/// The parse of `providers.toml`, kept until the file changes.
/// [`ProvidersConfig::load`] runs on nearly every model resolution, and once
/// per row while the model picker builds its list, so without this each of
/// those costs a read plus a full TOML parse. A broken file is kept too, so a
/// caller that polls it parses and reports it once per edit.
static PARSED: Mutex<Option<(FileStamp, Result<ProvidersConfig, String>)>> = Mutex::new(None);

/// Valid `top_p` is in the open interval exclusive of 0, up to 1 inclusive.
const TOP_P_MIN: f64 = 0.0;
const TOP_P_MAX: f64 = 1.0;

/// The role a model plays, which is what tiered requests dispatch on. Lives
/// here rather than in project-providers so `providers.toml` can name it.
///
/// Ordering is a cost guarantee (a subagent may never run on a pricier tier
/// than its parent), so the strength is written down in [`ModelTier::strength`]
/// instead of being inherited from declaration order, where inserting or moving
/// a variant would silently redefine "stronger". `Ord` stays because the tier is
/// also a `BTreeMap` key in `model_registry`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ModelTier {
    Weak,
    #[default]
    Medium,
    Strong,
    Compaction,
}

#[derive(Debug, thiserror::Error)]
#[error("invalid model tier '{0}' (expected: strong, medium, weak)")]
pub struct InvalidTier(String);

impl ModelTier {
    /// `Compaction` is not a capability tier: it is a user-assigned slot for the
    /// cheap model that rewrites history. It therefore ranks below every agent
    /// tier, which makes it the tightest ceiling a parent can impose - a session
    /// on a compaction model hands its children that same model rather than
    /// letting them escalate to a capability tier.
    const fn strength(self) -> u8 {
        match self {
            Self::Compaction => 0,
            Self::Weak => 1,
            Self::Medium => 2,
            Self::Strong => 3,
        }
    }

    /// The single named way to cap a requested tier, so no call site re-derives
    /// the cost rule with an ad-hoc comparison.
    pub fn capped_at(self, ceiling: Self) -> Self {
        if self.strength() <= ceiling.strength() {
            self
        } else {
            ceiling
        }
    }
}

impl Ord for ModelTier {
    fn cmp(&self, other: &Self) -> Ordering {
        self.strength().cmp(&other.strength())
    }
}

impl PartialOrd for ModelTier {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl fmt::Display for ModelTier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Weak => "weak",
            Self::Medium => "medium",
            Self::Strong => "strong",
            Self::Compaction => "compaction",
        })
    }
}

impl FromStr for ModelTier {
    type Err = InvalidTier;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "weak" => Ok(Self::Weak),
            "medium" => Ok(Self::Medium),
            "strong" => Ok(Self::Strong),
            "compaction" => Ok(Self::Compaction),
            other => Err(InvalidTier(other.to_string())),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelDef {
    pub id: String,
    #[serde(default)]
    pub tier: ModelTier,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_window: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub supports_thinking: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub requires_thinking: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking_fields: Option<ThinkingFields>,
    /// Default thinking level for new sessions on this model, e.g. "high".
    /// A stored session choice or `always_thinking` wins over it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub supports_vision: Option<bool>,
}

/// How one model spells thinking on the wire: each mode carries the JSON
/// fragment that project-providers merges into the request body, so any shape a
/// chat template needs works without a schema per provider. Typed rather than
/// a free-form `Value` so a typo'd level key fails the parse and says so,
/// instead of quietly leaving the model without thinking.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ThinkingFields {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub off: Option<JsonMap<String, JsonValue>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adaptive: Option<JsonMap<String, JsonValue>>,
    /// Keyed by [`Effort`]; the declared keys are the levels the model accepts.
    #[serde(flatten)]
    pub levels: BTreeMap<Effort, JsonMap<String, JsonValue>>,
}

/// Normalize a provider name into a lowercase, hyphen-separated slug.
/// "My Cool Provider" -> "my-cool-provider"
pub fn slugify(name: &str) -> String {
    name.trim()
        .to_lowercase()
        .chars()
        .map(|c| if c.is_alphanumeric() { c } else { '-' })
        .collect::<String>()
        .split('-')
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join("-")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Protocol {
    Openai,
}

impl FromStr for Protocol {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "openai" => Ok(Self::Openai),
            _ => Err(format!("unknown protocol: {s}")),
        }
    }
}

/// Every struct in a provider entry refuses unknown keys. Otherwise a key project
/// never reads, like `drop_params` or a typo'd `api_key_evn`, parses fine and
/// quietly does nothing.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct ProviderDef {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub display_name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub protocol: Option<Protocol>,
    /// Legacy v0.6.4 `plugin =` selection, parsed so the slug stays owned and
    /// the user is told to migrate. Not used for selection.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "de_plugin"
    )]
    pub plugin: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub base_url: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub plan: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub api_key_env: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub api_key: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub default_model: Option<String>,
    /// Nucleus sampling threshold sent as `top_p` in the request body to this
    /// provider. When unset, no `top_p` is sent (the provider's own default
    /// applies). Must be in `(0, 1]`.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "de_top_p"
    )]
    pub top_p: Option<f64>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub discover_models: bool,
    /// Extra HTTP headers sent with every request to this provider. Values
    /// expand `${VAR}` from the environment, so gateway credentials (e.g.
    /// service tokens in front of a private endpoint) never land in the
    /// config file:
    ///
    /// ```toml
    /// [acme]
    /// base_url = "https://gw.internal/acme"
    /// [acme.headers]
    /// X-Api-Key = "${ACME_API_KEY}"
    /// ```
    ///
    /// A same-name header (case-insensitive) replaces whatever project, the
    /// plugin or the built-in auth would send under that name, and keeps
    /// winning across key rotations.
    /// An unset or empty variable fails the whole provider so callers see the
    /// missing name instead of a silent 401.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub headers: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub supports_deferred_tools: Option<bool>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub models: Vec<ModelDef>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ProvidersConfig {
    #[serde(flatten)]
    pub providers: HashMap<String, ProviderDef>,
}

impl ProvidersConfig {
    /// Read and parse `providers.toml`. Hard-exits on parse errors so a typo
    /// in tier or pricing surfaces immediately instead of silently dropping
    /// every provider and starting project with an empty registry.
    pub fn load() -> Self {
        Self::read().unwrap_or_else(|e| {
            eprintln!("error: {e}");
            process::exit(BAD_CONFIG_EXIT_CODE);
        })
    }

    /// Same read, but a typo only costs the answer. For callers past startup,
    /// where taking the process down mid-session is never the right trade.
    pub fn load_or_default() -> Self {
        Self::read().unwrap_or_default()
    }

    fn read() -> Result<Self, String> {
        let path = providers_file_path();
        let meta = match fs::metadata(&path) {
            Ok(meta) => meta,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Self::default()),
            Err(e) => {
                tracing::warn!(path = %path.display(), error = %e, "cannot read providers.toml");
                return Ok(Self::default());
            }
        };
        let stamp = (path, meta.modified().ok(), meta.len());
        let mut parsed = PARSED.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((cached, result)) = parsed.as_ref()
            && *cached == stamp
        {
            return result.clone();
        }
        let content = match fs::read_to_string(&stamp.0) {
            Ok(c) => c,
            Err(e) => {
                tracing::warn!(path = %stamp.0.display(), error = %e, "cannot read providers.toml");
                return Ok(Self::default());
            }
        };
        let result = toml::from_str::<ProvidersConfig>(&content)
            .map_err(|e| format!("invalid {}: {e}", stamp.0.display()))
            .inspect(|_| debug!(path = %stamp.0.display(), "loaded providers config"))
            .inspect_err(|e| tracing::warn!(error = %e, "cannot use providers.toml"));
        *parsed = Some((stamp, result.clone()));
        result
    }

    pub fn save(&self) -> Result<(), std::io::Error> {
        let path = providers_file_path();
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let content = toml::to_string_pretty(self)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        fs::write(&path, content)?;
        // A write the cache cannot distinguish from what it holds (same length
        // inside one mtime tick) would otherwise serve the old parse.
        *PARSED.lock().unwrap_or_else(|e| e.into_inner()) = None;
        debug!(path = %path.display(), "saved providers config");
        Ok(())
    }

    pub fn get(&self, slug: &str) -> Option<&ProviderDef> {
        self.providers.get(slug)
    }

    pub fn upsert(&mut self, slug: String, def: ProviderDef) {
        self.providers.insert(slug, def);
    }

    pub fn remove(&mut self, slug: &str) -> bool {
        self.providers.remove(slug).is_some()
    }
}

/// The `providers.toml` we already read, or where a fresh one goes; one file
/// under the config dir is both.
fn providers_file_path() -> PathBuf {
    paths::config_dir()
        .unwrap_or_else(|_| PathBuf::from("."))
        .join(PROVIDERS_FILE)
}

pub fn resolve_api_key_env(slug: &str, def: Option<&ProviderDef>) -> String {
    if let Some(d) = def
        && let Some(env) = &d.api_key_env
    {
        return env.clone();
    }
    format!("{}_API_KEY", slug.to_uppercase().replace('-', "_"))
}

/// The `<SLUG>_BASE_URL` env var name (e.g. `radiance` -> `RADIANCE_BASE_URL`,
/// `llama-cpp` -> `LLAMA_CPP_BASE_URL`).
pub fn base_url_env_var(slug: &str) -> String {
    format!(
        "{}{BASE_URL_ENV_SUFFIX}",
        slug.to_uppercase().replace('-', "_")
    )
}

/// The `<SLUG>_BASE_URL` override, or `None` when unset or empty.
pub fn base_url_override(slug: &str) -> Option<String> {
    std::env::var(base_url_env_var(slug))
        .ok()
        .filter(|url| !url.is_empty())
}

/// Env override then `providers.toml`, without any compiled-in default.
pub fn configured_base_url(slug: &str, def: Option<&ProviderDef>) -> Option<String> {
    base_url_override(slug)
        .or_else(|| def?.base_url.clone())
}

pub fn resolve_base_url(slug: &str, def: Option<&ProviderDef>) -> Option<String> {
    configured_base_url(slug, def)
}

pub fn resolve_protocol(_slug: &str, def: Option<&ProviderDef>) -> Option<Protocol> {
    def?.protocol
}

pub fn resolve_display_name(slug: &str, def: Option<&ProviderDef>) -> String {
    if let Some(d) = def
        && let Some(name) = &d.display_name
    {
        return name.clone();
    }
    slug.to_string()
}

pub fn resolve_default_model(_slug: &str, def: Option<&ProviderDef>) -> Option<String> {
    def?.default_model.clone()
}

/// The provider's configured default as a qualified `slug/id` spec, ready for
/// `Model::from_spec`. `default_model` in `providers.toml` is written as the
/// bare model id, so it is qualified here; an already-qualified value passes
/// through. `None` when the provider declares no default.
pub fn default_model_spec(slug: &str, def: Option<&ProviderDef>) -> Option<String> {
    let id = def?.default_model.as_deref()?.trim();
    if id.is_empty() {
        return None;
    }
    Some(if id.contains('/') {
        id.to_owned()
    } else {
        format!("{slug}/{id}")
    })
}

/// The `top_p` configured for `slug`. Read with `load_or_default` so a
/// mid-session typo in `providers.toml` degrades to the default instead of
/// taking the process down.
pub fn top_p_for(slug: &str) -> Option<f64> {
    ProvidersConfig::load_or_default()
        .get(slug)
        .and_then(|def| def.top_p)
}

fn de_plugin<'de, D>(de: D) -> Result<Option<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = Option::<String>::deserialize(de)?;
    if let Some(name) = &value
        && (name.is_empty() || name.trim() != name)
    {
        return Err(serde::de::Error::custom(
            "plugin must name an owner without surrounding whitespace",
        ));
    }
    Ok(value)
}

fn de_top_p<'de, D>(de: D) -> Result<Option<f64>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = Option::<f64>::deserialize(de)?;
    if let Some(v) = value
        && (v.is_nan() || v <= TOP_P_MIN || v > TOP_P_MAX)
    {
        return Err(serde::de::Error::custom(format!(
            "top_p must be in ({TOP_P_MIN}, {TOP_P_MAX}], got {v}"
        )));
    }
    Ok(value)
}
