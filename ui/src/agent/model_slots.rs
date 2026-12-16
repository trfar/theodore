use std::collections::HashMap;
use std::sync::Arc;

use config::ModelPolicy;
use providers::provider::{Provider, from_model, from_model_async};
use providers::{AgentError, Model, Timeouts};
use tokio::task::{Id, JoinError, JoinSet};
use tracing::warn;

use super::ModelSlot;

pub(crate) const MODEL_POLICY_ERR: &str = "Model is not allowed by policy";
const INVALID_MODEL_ERR: &str = "Invalid model";
const PROVIDER_INIT_ERR: &str = "Failed to create provider";
const BUILD_PANICKED_ERR: &str = "Building the provider failed unexpectedly";

/// Every model and provider this process has built, keyed by spec.
///
/// Building one can run a script-backed provider's `resolve`, which is a child
/// process under a file lock (see `providers/dynamic.rs`), so a spec is built
/// once and shared by every session on it. A rebuild swaps in a new `Arc`
/// instead of mutating, so whoever holds the old one still has a model and a
/// provider that match.
pub(crate) struct ModelSlots {
    built: HashMap<String, Arc<ModelSlot>>,
    /// What the process started on. Opening a session leans on it so it always
    /// ends up with a model that works.
    fallback: Arc<ModelSlot>,
    policy: Arc<ModelPolicy>,
    timeouts: Timeouts,
    /// How many invalidates there were. A build stamped with an older one ran
    /// on credentials or a catalog that are gone.
    epoch: u64,
    /// The builds running off the event loop, one per spec, whoever asked.
    building: JoinSet<Built>,
    /// The spec each one builds and the epoch it started in.
    in_flight: HashMap<Id, (String, u64)>,
}

type Built = Result<Arc<ModelSlot>, String>;

/// What [`ModelSlots::next_built`] hands to [`ModelSlots::land`].
pub(crate) type Landed = Result<(Id, Built), JoinError>;

fn model(policy: &ModelPolicy, spec: &str) -> Result<Model, String> {
    if !policy.allows(spec) {
        return Err(format!("{MODEL_POLICY_ERR}: {spec}"));
    }
    Model::from_spec(spec).map_err(|e| format!("{INVALID_MODEL_ERR}: {e}"))
}

fn into_slot(
    model: Model,
    provider: Result<Box<dyn Provider>, AgentError>,
) -> Result<Arc<ModelSlot>, String> {
    let provider = provider.map_err(|e| format!("{PROVIDER_INIT_ERR}: {e}"))?;
    Ok(Arc::new(ModelSlot {
        model,
        provider: Arc::from(provider),
    }))
}

impl ModelSlots {
    pub(crate) fn new(
        startup: Arc<ModelSlot>,
        policy: Arc<ModelPolicy>,
        timeouts: Timeouts,
    ) -> Self {
        let spec = startup.model.spec();
        Self {
            built: HashMap::from([(spec, Arc::clone(&startup))]),
            fallback: startup,
            policy,
            timeouts,
            epoch: 0,
            building: JoinSet::new(),
            in_flight: HashMap::new(),
        }
    }

    pub(crate) fn get(&self, spec: &str) -> Option<Arc<ModelSlot>> {
        self.built.get(spec).map(Arc::clone)
    }

    /// Building reads credentials and `providers.toml` and can run a child
    /// process, so only startup, which has nothing to draw yet, builds here.
    fn try_get(&mut self, spec: &str) -> Result<Arc<ModelSlot>, String> {
        if let Some(slot) = self.get(spec) {
            return Ok(slot);
        }
        let mut model = model(&self.policy, spec)?;
        let provider = from_model(&mut model, self.timeouts);
        let slot = into_slot(model, provider)?;
        // Keyed by the requested spec, not the built model's. `from_model`
        // adjusts the model, and later lookups only have the request in hand.
        self.built.insert(spec.to_owned(), Arc::clone(&slot));
        Ok(slot)
    }

    /// Opening a session always gets a slot, plus the reason it is not the one
    /// that was asked for.
    pub(crate) fn get_or_fallback(&mut self, spec: &str) -> (Arc<ModelSlot>, Option<String>) {
        match self.try_get(spec) {
            Ok(slot) => (slot, None),
            Err(reason) => self.fall_back(spec, reason),
        }
    }

    pub(crate) fn fall_back(&self, spec: &str, reason: String) -> (Arc<ModelSlot>, Option<String>) {
        let chosen = self.fallback.model.spec();
        warn!(requested = spec, %chosen, %reason, "session opened on a fallback model");
        (Arc::clone(&self.fallback), Some(reason))
    }

    /// Starts a build of `spec` off the loop unless it has a slot or a build
    /// already. [`Self::next_built`] says when it is done.
    pub(crate) fn request(&mut self, spec: &str) {
        if self.built.contains_key(spec)
            || self
                .in_flight
                .values()
                .any(|(building, _)| building == spec)
        {
            return;
        }
        let (policy, timeouts) = (Arc::clone(&self.policy), self.timeouts);
        let requested = spec.to_owned();
        let task = self.building.spawn(async move {
            let mut model = model(&policy, &requested)?;
            let provider = from_model_async(&mut model, timeouts).await;
            into_slot(model, provider)
        });
        self.in_flight
            .insert(task.id(), (spec.to_owned(), self.epoch));
    }

    /// The next build to finish, `None` while none is running.
    pub(crate) async fn next_built(&mut self) -> Option<Landed> {
        self.building.join_next_with_id().await
    }

    /// Takes in a finished build: the spec it was for and its slot, kept for
    /// the next caller, or why there is none. `None` for a build from before
    /// the last invalidate, which runs again.
    pub(crate) fn land(&mut self, landed: Landed) -> Option<(String, Built)> {
        let (id, built) = match landed {
            Ok((id, built)) => (id, Ok(built)),
            Err(panicked) => (panicked.id(), Err(panicked)),
        };
        let (spec, epoch) = self.in_flight.remove(&id)?;
        if epoch != self.epoch {
            self.request(&spec);
            return None;
        }
        let built = built.unwrap_or_else(|panicked| {
            warn!(%spec, error = %panicked, "slot build panicked");
            Err(format!("{BUILD_PANICKED_ERR}: {spec}"))
        });
        let built = built.map(|slot| Arc::clone(self.built.entry(spec.clone()).or_insert(slot)));
        if let Ok(slot) = &built
            && spec == self.fallback.model.spec()
        {
            self.fallback = Arc::clone(slot);
        }
        Some((spec, built))
    }

    /// Discovery landed or a provider was re-authenticated, so every spec
    /// builds again the next time somebody asks for it. The fallback builds
    /// again right away, or a session that falls back later would get a
    /// provider on the credentials from before.
    pub(crate) fn invalidate(&mut self) {
        self.built.clear();
        self.epoch += 1;
        self.request(&self.fallback.model.spec());
    }
}
