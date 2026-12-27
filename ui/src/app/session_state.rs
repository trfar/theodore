use std::path::{Path, PathBuf};
use std::sync::Arc;

use config::Effect;
use providers::{Model, RequestOptions, ThinkingConfig, TokenUsage};
use storage::StateDir;
use storage::sessions::{SessionClaim, StoredEffect, StoredMode, StoredRule};

use crate::{AppSession, OpenSession};

use super::mode::{Mode, PlanState};

pub(crate) struct SessionState {
    /// Shared with the writer thread, so a checkpoint is just a refcount bump.
    pub session: Arc<AppSession>,
    /// The right to write [`Self::session`]. Every queued snapshot carries a
    /// clone, so swapping this out frees the old session once its last
    /// snapshot lands.
    pub claim: SessionClaim,
    pub model: Model,
    pub token_usage: TokenUsage,
    pub context_size: u32,
    pub mode: Mode,
    pub plan: PlanState,
    pub warnings: Vec<String>,
    pub thinking: ThinkingConfig,
    pub pending_thinking: Option<ThinkingConfig>,
    /// What we actually bill and send.
    pub fast: bool,
}

const PLAN_FILE_MISSING_WARNING: &str = "Plan file was deleted \u{2014} started a new plan";

/// The badge, the cost line and the request all read the same gate, so none of
/// them can advertise a mode this model lacks, or miss one it demands. Fast
/// comes back split into "on now" and "still waiting", which is the only place
/// those two bits are derived.
fn clamp(
    thinking: ThinkingConfig,
    fast: bool,
    model: &Model,
) -> (ThinkingConfig, Option<ThinkingConfig>, bool) {
    let opts = RequestOptions { thinking, fast }.clamped(model);
    (
        opts.thinking,
        (thinking.is_enabled() && !model.supports_thinking()).then_some(thinking),
        opts.fast,
    )
}

impl SessionState {
    /// The caller already resolved this model against the policy and the
    /// provider. Deciding again here is exactly how the app and the agent used
    /// to drift apart, so this adopts what it is handed and stays the only
    /// writer of `session.model`. Drawn, sent and stored then agree for free.
    pub fn from_session(open: OpenSession, model: &Model, storage: &StateDir) -> Self {
        let OpenSession { mut session, claim } = open;
        session.set_model(model.spec());
        let model = model.clone();

        let mode = match session.meta.mode {
            Some(StoredMode::Plan) => Mode::Plan,
            _ => Mode::Build,
        };

        let mut warnings = Vec::new();

        let mut plan = match &session.meta.plan_path {
            Some(p) if Path::new(p).exists() => {
                if session.meta.plan_written {
                    PlanState::Ready {
                        path: PathBuf::from(p),
                        revision: None,
                    }
                } else {
                    PlanState::Drafting(PathBuf::from(p))
                }
            }
            Some(_) => {
                warnings.push(PLAN_FILE_MISSING_WARNING.into());
                PlanState::None
            }
            None => PlanState::None,
        };

        if mode == Mode::Plan {
            plan.allocate_path(storage);
        }

        // Saved model may differ from the live one (updated, removed, etc), so
        // reconcile before anyone reads the toggles.
        // A stored choice wins; with none, the model's declared default
        // beats the global default (already seeded into meta by then).
        let thinking_in: ThinkingConfig = match session.meta.thinking {
            Some(_) => session.meta.thinking.into(),
            None => model.thinking_default.unwrap_or(ThinkingConfig::Off),
        };
        let (thinking, pending_thinking, fast) =
            clamp(thinking_in, session.meta.fast, &model);
        let token_usage = session.token_usage;
        let context_size = session.meta.context_size;

        Self {
            thinking,
            pending_thinking,
            fast,
            session: Arc::new(session),
            claim,
            model,
            token_usage,
            context_size,
            mode,
            plan,
            warnings,
        }
    }

    pub fn session_mut(&mut self) -> &mut AppSession {
        Arc::make_mut(&mut self.session)
    }

    /// What the user asked for. This is the bit that gets persisted.
    pub fn fast_intent(&self) -> bool {
        self.fast
    }

    pub fn thinking_intent(&self) -> ThinkingConfig {
        self.pending_thinking.unwrap_or(self.thinking)
    }

    pub fn set_fast(&mut self, fast: bool) {
        (self.thinking, self.pending_thinking, self.fast) =
            clamp(self.thinking_intent(), fast, &self.model);
    }

    pub fn update_model(&mut self, model: &Model) {
        (self.thinking, self.pending_thinking, self.fast) =
            clamp(self.thinking_intent(), self.fast_intent(), model);
        self.session_mut().set_model(model.spec());
        self.model = model.clone();
    }
}

impl From<Mode> for StoredMode {
    fn from(mode: Mode) -> Self {
        match mode {
            Mode::Build => StoredMode::Build,
            Mode::Plan => StoredMode::Plan,
        }
    }
}

pub(crate) fn rules_to_stored(rules: &[config::PermissionRule]) -> Vec<StoredRule> {
    rules
        .iter()
        .map(|r| {
            let effect = match r.effect {
                Effect::Allow => StoredEffect::Allow,
                Effect::Deny => StoredEffect::Deny,
            };
            StoredRule {
                tool: r.tool.to_string(),
                scope: r.scope.clone(),
                effect,
            }
        })
        .collect()
}

/// Migrate old stored tool key formats to `ToolKey`.
/// Old `mcp:server__tool` and `server.tool` keys are no longer valid and are
/// dropped with a warning.
fn migrate_stored_tool_key(s: &str) -> Option<config::ToolKey> {
    match config::ToolKey::parse(s) {
        Ok(key) => Some(key),
        Err(e) => {
            tracing::error!(key = s, error = %e, "malformed stored tool key: rule DROPPED; a deny rule may have been lost");
            None
        }
    }
}

pub(crate) fn stored_to_rules(stored: &[StoredRule]) -> Vec<config::PermissionRule> {
    stored
        .iter()
        .filter_map(|r| {
            let tool = match migrate_stored_tool_key(&r.tool) {
                Some(t) => t,
                None => {
                    if matches!(r.effect, StoredEffect::Deny) {
                        tracing::error!(
                            key = %r.tool,
                            "SECURITY: stored DENY rule dropped: tool may now be accessible. \
                             Re-add this rule manually in permissions.toml"
                        );
                    }
                    return None;
                }
            };
            let effect = match r.effect {
                StoredEffect::Allow => Effect::Allow,
                StoredEffect::Deny => Effect::Deny,
            };
            Some(config::PermissionRule {
                tool,
                scope: r.scope.clone(),
                effect,
            })
        })
        .collect()
}
