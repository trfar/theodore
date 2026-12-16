//! Per-model tier assignments (strong / medium / weak).
//!
//! Three layers, checked in order: user overrides (persisted, one model per
//! tier) > `providers.toml` declarations > auto-assignment by position in the
//! discovered `/models` listing.
//!
//! The global lock never escapes this module: accessors lock internally and
//! return owned data, so a caller can never hold a read guard across model
//! construction (recursive read + queued writer = deadlock). The module owns
//! persistence: [`load`] at startup, [`persist_overrides`] on user edits.
//! Callers never touch the on-disk format directly.
//!
//! Lookups never read a file. `providers.toml` declarations are pushed in by
//! [`load`] and by custom provider discovery, the same way listings are, so a
//! test that calls neither never sees the config of the machine it runs on.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;
use std::sync::{LazyLock, RwLock, RwLockReadGuard, RwLockWriteGuard};

use storage::{StateDir, atomic_write};
use tracing::warn;

use crate::model::{ModelInfo, ModelTier};
use crate::providers::custom;

const TIERS_FILE: &str = "model-tiers";

/// Each custom provider's `providers.toml` models, slug -> tier -> model id.
pub(crate) type DeclaredTiers = BTreeMap<String, BTreeMap<ModelTier, String>>;

static REGISTRY: LazyLock<RwLock<ModelRegistry>> = LazyLock::new(RwLock::default);

fn read() -> RwLockReadGuard<'static, ModelRegistry> {
    REGISTRY.read().unwrap()
}

fn write() -> RwLockWriteGuard<'static, ModelRegistry> {
    REGISTRY.write().unwrap()
}

pub fn spec_for_tier(provider: &str, tier: ModelTier) -> Option<String> {
    read().spec_for_tier(provider, tier)
}

/// The model a tier resolves to, layering user overrides on top of provider
/// defaults: the user's pick for the tier (whatever provider it names) first,
/// then the tier within `provider`, then the tier in any provider.
pub fn resolve_tier(provider: Option<&str>, tier: ModelTier) -> Option<String> {
    read().resolve_tier(provider, tier)
}

pub fn discovered(provider: &str, model_id: &str) -> Option<ModelInfo> {
    read().discovered(provider, model_id).cloned()
}

pub fn tier_for(spec: &str, provider: &str, static_tier: Option<ModelTier>) -> ModelTier {
    read().tier_for(spec, provider, static_tier)
}

pub fn set_known_models(provider: &str, models: Vec<ModelInfo>) {
    write().set_known_models(provider, models);
}

/// Read `providers.toml` before calling, never under the registry lock.
pub(crate) fn set_declared(declared: DeclaredTiers) {
    write().declared = declared;
}

/// Tiers whose override points at `spec`, in descending tier order.
pub fn override_tiers(spec: &str) -> Vec<ModelTier> {
    read().override_tiers(spec)
}

/// Seeds the registry at startup: the user's tier picks from `dir`, and the
/// tiers custom providers declare in `providers.toml`.
pub fn load(dir: &StateDir) {
    let overrides = read_overrides(dir.path().join(TIERS_FILE).as_path());
    write().set_overrides(overrides);
    set_declared(custom::declared_tiers());
}

/// Returns the overrides as of this edit, for [`persist_overrides`]: file IO
/// must never run while holding the registry lock.
pub fn set(spec: String, tier: ModelTier) -> BTreeMap<ModelTier, String> {
    update(|reg| reg.set(spec, tier))
}

pub fn unset(spec: &str, tier: ModelTier) -> BTreeMap<ModelTier, String> {
    update(|reg| reg.unset(spec, tier))
}

fn update(apply: impl FnOnce(&mut ModelRegistry)) -> BTreeMap<ModelTier, String> {
    let mut reg = write();
    apply(&mut reg);
    reg.overrides.clone()
}

pub fn persist_overrides(dir: &StateDir, overrides: &BTreeMap<ModelTier, String>) {
    write_overrides(dir.path().join(TIERS_FILE).as_path(), overrides);
}

#[derive(Debug, Default)]
struct ModelRegistry {
    /// Keyed by tier (not spec) so inserting a model automatically evicts the
    /// previous holder. Persisted to disk.
    overrides: BTreeMap<ModelTier, String>,
    /// Ordered model info per provider, populated from `list_models()`.
    /// Not persisted - rebuilt every session. Used for auto-tier assignment
    /// and discovered metadata lookup.
    known_models: HashMap<String, Vec<ModelInfo>>,
    /// Custom providers' static tier tables.
    declared: DeclaredTiers,
}

impl ModelRegistry {
    fn set_overrides(&mut self, overrides: BTreeMap<ModelTier, String>) {
        self.overrides = overrides;
    }

    fn set_known_models(&mut self, provider: &str, models: Vec<ModelInfo>) {
        self.known_models.insert(provider.to_string(), models);
    }

    fn set(&mut self, spec: String, tier: ModelTier) {
        self.overrides.insert(tier, spec);
    }

    fn unset(&mut self, spec: &str, tier: ModelTier) {
        if self.has_override(spec, tier) {
            self.overrides.remove(&tier);
        }
    }

    fn has_override(&self, spec: &str, tier: ModelTier) -> bool {
        self.overrides.get(&tier).map(String::as_str) == Some(spec)
    }

    /// Lookup discovered metadata for a model by ID.
    fn discovered(&self, provider: &str, model_id: &str) -> Option<&ModelInfo> {
        self.known_models
            .get(provider)?
            .iter()
            .find(|m| m.id == model_id)
    }

    fn tier_for(&self, spec: &str, provider: &str, static_tier: Option<ModelTier>) -> ModelTier {
        // A spec may hold several tiers; prefer the strongest agent tier,
        // falling back to Compaction only when it is the sole assignment.
        let mut tiers = self.override_tiers(spec).into_iter();
        if let Some(first) = tiers.next() {
            return match first {
                ModelTier::Compaction => tiers.next().unwrap_or(first),
                t => t,
            };
        }
        if let Some((_, model_id)) = spec.split_once('/')
            && let Some(models) = self.known_models.get(provider)
            && let Some(pos) = models.iter().position(|model| model.id == model_id)
        {
            if let Some(tier) = models[pos].tier {
                return tier;
            }
            if static_tier.is_none() {
                return tier_for_position(pos);
            }
        }
        if let Some(t) = static_tier {
            return t;
        }
        ModelTier::Medium
    }

    fn spec_for_tier(&self, provider: &str, tier: ModelTier) -> Option<String> {
        let prefix = format!("{provider}/");
        if let Some(spec) = self.overrides.get(&tier)
            && spec.starts_with(&prefix)
        {
            return Some(spec.clone());
        }

        let candidate = self
            .metadata_candidate(provider, tier)
            .or_else(|| self.static_candidate(provider, tier))
            .or_else(|| self.positional_candidate(provider, tier))?;

        (!self.claimed_elsewhere(&candidate, tier)).then_some(candidate)
    }

    /// The `providers.toml` declaration of the tier. Checked at lookup, not
    /// when declarations are stored, so a provider that declares later still
    /// owns it.
    fn static_candidate(&self, provider: &str, tier: ModelTier) -> Option<String> {
        let id = self.declared.get(provider)?.get(&tier)?.as_str();
        Some(format!("{provider}/{id}"))
    }

    /// Lowest ID wins, so the tier default survives provider list reordering.
    fn metadata_candidate(&self, provider: &str, tier: ModelTier) -> Option<String> {
        self.known_models
            .get(provider)?
            .iter()
            .filter(|model| model.tier == Some(tier))
            .map(|model| model.id.as_str())
            .min()
            .map(|id| format!("{provider}/{id}"))
    }

    fn positional_candidate(&self, provider: &str, tier: ModelTier) -> Option<String> {
        let models = self.known_models.get(provider).filter(|m| !m.is_empty())?;
        let slot = match tier {
            ModelTier::Strong => 0,
            ModelTier::Medium => 1,
            ModelTier::Weak => 2,
            ModelTier::Compaction => return None,
        };
        Some(format!(
            "{provider}/{}",
            models[slot.min(models.len() - 1)].id
        ))
    }

    fn claimed_elsewhere(&self, spec: &str, tier: ModelTier) -> bool {
        self.overrides.iter().any(|(&t, s)| s == spec && t != tier)
    }

    fn resolve_tier(&self, provider: Option<&str>, tier: ModelTier) -> Option<String> {
        self.overrides
            .get(&tier)
            .cloned()
            .or_else(|| provider.and_then(|p| self.spec_for_tier(p, tier)))
            .or_else(|| self.spec_for_tier_any(tier))
    }

    /// Slug order, so the pick is the same in every process.
    fn spec_for_tier_any(&self, tier: ModelTier) -> Option<String> {
        self.known_models
            .keys()
            .chain(self.declared.keys())
            .map(String::as_str)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .find_map(|provider| self.spec_for_tier(provider, tier))
    }

    fn override_tiers(&self, spec: &str) -> Vec<ModelTier> {
        self.overrides
            .iter()
            .rev()
            .filter(|(_, s)| s.as_str() == spec)
            .map(|(&t, _)| t)
            .collect()
    }
}

fn tier_for_position(pos: usize) -> ModelTier {
    [ModelTier::Strong, ModelTier::Medium, ModelTier::Weak][pos.min(2)]
}

// On-disk format: { "tier": "spec", ... } keyed by tier, matching the in-memory
// `BTreeMap<ModelTier, String>`. Tier-keyed storage preserves a model assigned
// to multiple tiers; a spec-keyed file would collapse them to a single entry.
// Legacy files were spec-keyed and are inverted on read.

fn read_overrides(path: &Path) -> BTreeMap<ModelTier, String> {
    let Ok(raw) = std::fs::read_to_string(path) else {
        return BTreeMap::new();
    };
    if raw.trim().is_empty() {
        return BTreeMap::new();
    }
    if let Ok(map) = serde_json::from_str::<BTreeMap<ModelTier, String>>(&raw) {
        return map;
    }
    // Legacy format: { "provider/model": "tier" } — invert on read.
    match serde_json::from_str::<BTreeMap<String, ModelTier>>(&raw) {
        Ok(legacy) => legacy.into_iter().map(|(s, t)| (t, s)).collect(),
        Err(e) => {
            warn!(path = %path.display(), error = %e, "failed to parse tier overrides, ignoring");
            BTreeMap::new()
        }
    }
}

fn write_overrides(path: &Path, overrides: &BTreeMap<ModelTier, String>) {
    let json = match serde_json::to_vec_pretty(overrides) {
        Ok(v) => v,
        Err(e) => {
            warn!(error = %e, "failed to serialize tier overrides");
            return;
        }
    };
    if let Err(e) = atomic_write(path, &json) {
        warn!(path = %path.display(), error = %e, "failed to persist tier overrides");
    }
}
