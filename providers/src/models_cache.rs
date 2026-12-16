//! On-disk cache of discovered model specs, so the model picker shows the last
//! discovery instantly instead of waiting on every provider's /models
//! endpoint. Live discovery always runs right after, and each provider's live
//! answer replaces what the cache said about it.
//!
//! The cache only ever feeds the picker list. It never touches the model
//! registry, so context windows, tier picks and discovery only ever see this
//! run's probe.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use config::ModelPolicy;
use storage::{StateDir, blocking};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tracing::{debug, warn};

use crate::provider::{ModelBatch, ProviderStatus, fetch_built, provider_of};
use crate::providers::custom;

const CACHE_FILE: &str = "discovered-models.json";

/// Credential changes are caught by the fingerprint, so the age bound only has
/// to stop a long-abandoned file from seeding a picker with models a provider
/// has since retired. Live discovery corrects the list seconds later either
/// way, which is why this is generous rather than tight.
const MAX_AGE_MS: u64 = 7 * 24 * 60 * 60 * 1000;

#[derive(Serialize, Deserialize, Default)]
struct ModelsCache {
    /// Digest of the credentials this list was discovered under, from
    /// [`fingerprint`]. One cache file serves every project process on the
    /// machine, so without it a shell logged into account A replays its list
    /// into a shell logged into account B and the picker offers models that
    /// account cannot touch.
    fingerprint: String,
    /// Unix milliseconds, for [`MAX_AGE_MS`].
    written_at: u64,
    specs: Vec<String>,
}

/// What the model picker should show right now.
pub struct ModelList {
    pub specs: Vec<String>,
    /// What each provider that answered this run said. A recent missing from
    /// `specs` is retired only if its provider is [`ProviderStatus::Live`];
    /// any other may simply have failed its probe.
    pub providers: HashMap<String, ProviderStatus>,
    /// Some provider has not answered yet, so the list may still grow.
    pub loading: bool,
}

/// One discovery run as the picker sees it: last run's specs, with each
/// provider's share swapped for its live answer as that lands.
#[derive(Default)]
struct Listing {
    replayed: Vec<String>,
    live: Vec<String>,
    providers: HashMap<String, ProviderStatus>,
    /// A provider that cannot be reached warns and falls back to its static
    /// specs, so warnings are how discovery reports a failed probe. Without
    /// this, an empty run reads as "offline" even when the real cause is an
    /// expired token or a revoked key.
    degraded: bool,
}

impl Listing {
    /// Replaces rather than merges, so a model the provider dropped since
    /// last run leaves the picker instead of failing when picked.
    fn add_live(&mut self, batch: &ModelBatch) {
        self.degraded |= matches!(batch.status, ProviderStatus::Failed(_));
        self.replayed
            .retain(|old| provider_of(old) != batch.provider);
        for spec in &batch.models {
            if !self.live.contains(spec) {
                self.live.push(spec.clone());
            }
        }
        self.providers
            .insert(batch.provider.clone(), batch.status.clone());
    }

    fn snapshot(&self) -> ModelList {
        ModelList {
            specs: self.live.iter().chain(&self.replayed).cloned().collect(),
            providers: self.providers.clone(),
            loading: true,
        }
    }

    /// Whatever is still replayed belongs to a provider that never answered
    /// this run (logged out, removed from config), so it goes too.
    fn finish(mut self) -> ModelList {
        self.replayed.clear();
        ModelList {
            specs: self.live,
            providers: self.providers,
            loading: false,
        }
    }
}

fn cache_path() -> Option<PathBuf> {
    storage::paths::cache_dir()
        .ok()
        .map(|d| d.join(CACHE_FILE))
}

/// Providers whose credentials resolve right now, sorted.
fn resolved_providers() -> Vec<String> {
    let mut slugs: Vec<String> = custom::declared_model_specs()
        .iter()
        .filter_map(|spec| spec.split_once('/'))
        .map(|(slug, _)| slug.to_string())
        .collect();
    slugs.sort();
    slugs.dedup();
    slugs
}

/// A stable per-account identifier for `slug`, or `None` when the provider
/// offers nothing stable to key on.
///
/// The value never reaches disk: [`fingerprint`] only ever feeds it to a
/// digest. A key-based provider has nothing else that tells one account from
/// another, so the key itself is hashed in - it is sensitive, which is why it
/// is hashed and never stored, and it is also what has to change for a key
/// downgraded between runs to invalidate the cache.
fn account_identity(dir: &StateDir, slug: &str) -> Option<String> {
    if let Some(creds) = storage::auth::load_provider_credentials(dir, slug) {
        return Some(creds.api_key);
    }
    let def = config::providers::ProvidersConfig::load().get(slug).cloned();
    let env = config::providers::resolve_api_key_env(slug, def.as_ref());
    std::env::var(env).ok().filter(|key| !key.is_empty())
}

fn digest(entries: &[(String, Option<String>)]) -> String {
    let mut hasher = Sha256::new();
    for (slug, identity) in entries {
        // Length-prefixed so ("ab", "c") and ("a", "bc") cannot collide.
        for part in [Some(slug.as_str()), identity.as_deref()] {
            let part = part.unwrap_or_default();
            hasher.update((part.len() as u64).to_le_bytes());
            hasher.update(part.as_bytes());
        }
    }
    hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// Identifies the credentials a discovery was taken under, so a cache written
/// by another account or by a since-downgraded key is treated as missing.
fn fingerprint() -> String {
    let dir = StateDir::resolve().ok();
    let entries: Vec<(String, Option<String>)> = resolved_providers()
        .into_iter()
        .map(|slug| {
            let identity = dir.as_ref().and_then(|d| account_identity(d, &slug));
            (slug, identity)
        })
        .collect();
    digest(&entries)
}

async fn load_from(path: &Path) -> Option<ModelsCache> {
    let bytes = tokio::fs::read(path).await.ok()?;
    // A cache that fails to parse (corrupt, or written by an incompatible
    // version) is treated as absent: live discovery rewrites it.
    serde_json::from_slice(&bytes).ok()
}

fn store_at(path: &Path, cache: &ModelsCache) {
    match serde_json::to_vec(cache) {
        Ok(bytes) => {
            if let Err(e) = storage::atomic_write(path, &bytes) {
                warn!(error = %e, "failed to write discovered-models cache");
            }
        }
        Err(e) => warn!(error = %e, "failed to serialize discovered-models cache"),
    }
}

/// Last run's specs when this run's credentials wrote them and they are not
/// past [`MAX_AGE_MS`], empty otherwise. A miss is not an error: live
/// discovery rewrites the file moments later regardless.
async fn replay(path: &Path, policy: &ModelPolicy, fingerprint: &str, now_ms: u64) -> Vec<String> {
    let Some(cache) = load_from(path).await else {
        return Vec::new();
    };
    if cache.fingerprint != fingerprint {
        debug!("discovered-models cache belongs to other credentials; ignoring");
        return Vec::new();
    }
    if now_ms.saturating_sub(cache.written_at) > MAX_AGE_MS {
        debug!("discovered-models cache is past its maximum age; ignoring");
        return Vec::new();
    }
    // The policy is applied on replay, not trusted from the cache file:
    // exclusions can change between runs.
    let mut specs = cache.specs;
    specs.retain(|spec| policy.allows(spec));
    specs
}

/// Rewrite the cache at `path` from a completed live discovery.
///
/// An empty result is worth recording when discovery itself worked: nothing is
/// configured or authenticated any more, and saying so is what stops
/// yesterday's list replaying at every start after a logout or a revoked key.
/// An empty result from a degraded run is a failed probe, so an existing good
/// cache survives it for the next start.
async fn store_discovery(path: PathBuf, listing: &Listing, fingerprint: String, now_ms: u64) {
    if listing.live.is_empty() && listing.degraded {
        return;
    }
    let cache = ModelsCache {
        fingerprint,
        written_at: now_ms,
        specs: listing.live.clone(),
    };
    blocking(move || store_at(&path, &cache)).await;
}

/// Like [`fetch_all_models`](crate::provider::fetch_all_models), but the
/// first `on_update` comes straight from the on-disk cache. Every call carries
/// the whole list to show, not a delta, plus the warning of the batch that
/// changed it. The last call has `loading` off and holds only this run's live
/// answer.
pub async fn fetch_all_models_cached(
    policy: &ModelPolicy,
    mut on_update: impl FnMut(ModelList, Option<String>),
) {
    let path = cache_path();
    let fingerprint = blocking(fingerprint).await;
    let replayed = match &path {
        Some(path) => replay(path, policy, &fingerprint, storage::auth::now_millis()).await,
        None => Vec::new(),
    };
    let mut listing = Listing {
        replayed,
        ..Listing::default()
    };
    on_update(listing.snapshot(), None);

    fetch_built(
        policy,
        |batch| {
            listing.add_live(&batch);
            let warning = match batch.status {
                ProviderStatus::Failed(warning) => Some(warning),
                ProviderStatus::Live | ProviderStatus::MissingKey => None,
            };
            on_update(listing.snapshot(), warning);
        },
        None,
    )
    .await;

    if let Some(path) = path {
        store_discovery(
            path,
            &listing,
            fingerprint,
            storage::auth::now_millis(),
        )
        .await;
    }
    on_update(listing.finish(), None);
}
