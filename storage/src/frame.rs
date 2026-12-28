//! The prefix every request of a session shares. Engines bind each thinking
//! block to the `system`, `tools` and messages before it, and any provider
//! with prefix caching pays a full miss when they change. So a session keeps
//! one frame, and later changes are told to the model instead of edited in.

use std::collections::BTreeMap;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

/// What a rendered system prompt states that can change later, kept as data
/// so a newer value can be spotted and told as an update.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromptFacts {
    pub date: String,
    pub cwd: String,
    pub model: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub instructions: String,
    /// Prompt hint content keyed by `plugin/slot`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub hints: BTreeMap<String, String>,
}

/// What the model holds true: its frame's facts with every update since
/// applied in transcript order, exactly as it read them.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LiveFacts {
    /// `Some` in plan mode. Never part of a rendered system prompt, so every
    /// frame starts without it and entering plan mode is an update.
    pub plan: Option<PathBuf>,
    /// Lockdown, like plan mode: never part of a rendered system prompt, so
    /// every frame starts unlocked and toggling it is an update.
    pub lockdown: bool,
    /// `None` under a prompt the host wrote. Which facts it states is
    /// unknown, so none of them are tracked.
    pub prompt: Option<PromptFacts>,
}

/// A new variant is not skew-safe: an older build drops the whole message
/// holding it, so it needs a `LOG_FORMAT_VERSION` bump.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlanChange {
    Entered(PathBuf),
    Ended,
}

/// What one context update told the model: only the facts that changed, so
/// an update weighs what it says and not the whole prompt.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FactsUpdate {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub date: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cwd: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instructions: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plan: Option<PlanChange>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lockdown: Option<bool>,
    /// `None` for a hint that no longer applies.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub hints: BTreeMap<String, Option<String>>,
}

impl FactsUpdate {
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }
}

impl LiveFacts {
    pub fn apply(&mut self, update: &FactsUpdate) {
        match &update.plan {
            Some(PlanChange::Entered(path)) => self.plan = Some(path.clone()),
            Some(PlanChange::Ended) => self.plan = None,
            None => {}
        }
        if let Some(lockdown) = update.lockdown {
            self.lockdown = lockdown;
        }
        let Some(prompt) = &mut self.prompt else {
            return;
        };
        for (field, value) in [
            (&mut prompt.date, &update.date),
            (&mut prompt.model, &update.model),
            (&mut prompt.cwd, &update.cwd),
            (&mut prompt.instructions, &update.instructions),
        ] {
            if let Some(value) = value {
                value.clone_into(field);
            }
        }
        for (key, content) in &update.hints {
            match content {
                Some(content) => prompt.hints.insert(key.clone(), content.clone()),
                None => prompt.hints.remove(key),
            };
        }
    }

    /// What `self` has to hear to hold `now`. Prompt facts are only compared
    /// when both sides track them.
    pub fn changes_to(&self, now: &LiveFacts) -> FactsUpdate {
        let mut update = FactsUpdate {
            plan: (self.plan != now.plan).then(|| match &now.plan {
                Some(path) => PlanChange::Entered(path.clone()),
                None => PlanChange::Ended,
            }),
            lockdown: (self.lockdown != now.lockdown).then_some(now.lockdown),
            ..FactsUpdate::default()
        };
        let (Some(told), Some(now)) = (&self.prompt, &now.prompt) else {
            return update;
        };
        let changed = |told: &String, now: &String| (told != now).then(|| now.clone());
        update.date = changed(&told.date, &now.date);
        update.model = changed(&told.model, &now.model);
        update.cwd = changed(&told.cwd, &now.cwd);
        update.instructions = changed(&told.instructions, &now.instructions);
        for (key, content) in &now.hints {
            if told.hints.get(key) != Some(content) {
                update.hints.insert(key.clone(), Some(content.clone()));
            }
        }
        for key in told.hints.keys().filter(|k| !now.hints.contains_key(*k)) {
            update.hints.insert(key.clone(), None);
        }
        update
    }
}

/// Base tools are kept as part of a fingerprint only. They are rebuilt from
/// the registry on every run, and a stored schema could resurrect a tool a
/// newer plugin set dropped.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoredFrame {
    /// `None` for a frame that only holds facts, like an import's. An empty
    /// string is still a real prompt, a plugin session may run without one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    system: Option<String>,
    /// A hash of what no update can carry. A run whose fingerprint differs
    /// starts a new frame.
    pub fingerprint: String,
    /// What `system` says. `None` when the host wrote it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub facts: Option<PromptFacts>,
    /// What the frame this one replaced stated at its start, where `facts`
    /// says otherwise. The transcript still reads that way, so it counts
    /// until an update corrects it, and a rewind can't take that update's
    /// reason away. Updates stay out of it because they live in the
    /// transcript, and a rewind that cuts one must take back what it told.
    /// Only date, cwd and model: the prompt states the rest in full and
    /// nothing in the transcript points back at it.
    #[serde(default, skip_serializing_if = "FactsUpdate::is_empty")]
    pub inherited: FactsUpdate,
}

impl StoredFrame {
    pub fn new(
        system: String,
        fingerprint: String,
        facts: Option<PromptFacts>,
    ) -> Self {
        Self {
            system: Some(system),
            fingerprint,
            facts,
            inherited: FactsUpdate::default(),
        }
    }

    /// What a session holds before its first run builds a real frame, which
    /// replaces this one without losing any cache.
    pub fn facts_only(facts: PromptFacts) -> Self {
        Self {
            system: None,
            fingerprint: String::new(),
            facts: Some(facts),
            inherited: FactsUpdate::default(),
        }
    }

    /// The `system` every request of the frame sends. `None` when there is
    /// none yet, so no reader can send an empty one by mistake.
    pub fn prefix(&self) -> Option<&str> {
        self.system.as_deref()
    }

    /// What the model holds true before any update.
    pub fn facts_at_start(&self) -> LiveFacts {
        let mut facts = LiveFacts {
            plan: None,
            lockdown: false,
            prompt: self.facts.clone(),
        };
        facts.apply(&self.inherited);
        facts
    }
}
