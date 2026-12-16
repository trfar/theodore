mod agent_loop;
pub(crate) mod model_slots;
mod run_cancels;
pub(crate) mod shared_queue;

use std::mem;
use std::sync::Arc;
use std::time::Duration;

use arc_swap::ArcSwap;
use agent::permissions::PermissionManager;
use agent::session::Resumed;
use agent::{
    AgentConfig, AgentSeed, CancelMap, Envelope, HistorySnapshot, HostPrompt, SessionMailbox,
    SharedMessages, ToolOutputLines,
};
use config::ModelPolicy;
use lua::EventHandle;
use storage::id::SessionRef;
use tokio::sync::mpsc::UnboundedReceiver;
use tokio::sync::mpsc::UnboundedSender;
use tokio::sync::mpsc::unbounded_channel;

use self::run_cancels::RunCancels;
use providers::{Message, Timeouts};
use tokio_util::task::AbortOnDropHandle;
use tracing::{info, warn};

use crate::app::App;

use self::agent_loop::{AgentLoop, LoopEnds};
pub(crate) use self::model_slots::ModelSlots;
pub(crate) use self::shared_queue::{QueueSender, QueuedMessage};
pub(crate) use agent::ModelSlot;

/// Why a tab's agent loop is replaced.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Respawn {
    /// The tab's own session moved on (rewind, `/new`). Its meta lags behind
    /// the mailbox then, so the receipts it lists are not lost work.
    Restart,
    /// A stored session was loaded into the tab. The receipts it left
    /// unanswered come back as lost notices, ahead of its restored queue.
    Load,
}

/// What every loop a tab spawns shares: started once by the event loop and
/// shut down at exit, so a respawn hands these on as they are.
#[derive(Clone)]
pub(crate) struct AgentDeps {
    pub(crate) timeouts: Timeouts,
    pub(crate) model_policy: Arc<ModelPolicy>,
    /// Main agent only, so it stays off [`AgentSeed`], which subagents see.
    pub(crate) host_prompt: Arc<HostPrompt>,
}

impl AgentDeps {
    fn seed(
        &self,
        resumed: &Resumed,
        model_slot: &Arc<ArcSwap<ModelSlot>>,
        config: AgentConfig,
        tool_output_lines: ToolOutputLines,
        permissions: &Arc<PermissionManager>,
    ) -> AgentSeed {
        AgentSeed::new(
            resumed.id.clone(),
            Arc::clone(model_slot),
            config,
            tool_output_lines,
            Arc::clone(permissions),
            self.timeouts,
            Arc::clone(&self.model_policy),
        )
    }
}

/// Input channels (`answer_tx`, `queue`) are per-agent, so an old loop can
/// never steal new input. The output channel (`agent_tx`/`agent_rx`) is
/// per-tab: `respawn` reuses it, so anyone still holding a sender (a Lua
/// restore reply, a click, an old agent winding down) can always deliver.
/// Stale events are filtered by `run_id`, not by killing the channel.
pub(crate) struct AgentHandles {
    pub(crate) agent_rx: UnboundedReceiver<Envelope>,
    pub(crate) agent_tx: UnboundedSender<Envelope>,
    pub(crate) answer_tx: UnboundedSender<String>,
    pub(crate) history: SharedMessages,
    pub(crate) deps: AgentDeps,
    pub(crate) queue: QueueSender,
    cancels: Arc<RunCancels>,
    subagent_cancels: Arc<CancelMap<String>>,
    mailbox: SessionMailbox,
    task: AbortOnDropHandle<()>,
}

impl AgentHandles {
    /// Only the agent loop task lives here, see [`AgentDeps`].
    pub(crate) fn spawn(
        model_slot: &Arc<ArcSwap<ModelSlot>>,
        resumed: Resumed,
        config: AgentConfig,
        tool_output_lines: ToolOutputLines,
        permissions: &Arc<PermissionManager>,
        lua_handle: EventHandle,
        deps: AgentDeps,
    ) -> Self {
        let seed = deps.seed(&resumed, model_slot, config, tool_output_lines, permissions);
        spawn_agent_internal(unbounded_channel(), seed, resumed, lua_handle, deps)
    }

    pub(crate) fn apply_to_app(&self, app: &mut App) {
        app.answer_tx = Some(self.answer_tx.clone());
        app.mailbox = Some(self.mailbox.clone());
        app.shared_history = Some(Arc::clone(&self.history));
        app.queue.set_shared(self.queue.clone());
        let restore_tx =
            agent::EventSender::new(self.agent_tx.clone(), crate::app::RESTORE_RUN_ID);
        app.restore_event_tx = Some(restore_tx.clone());
        for chat in &mut app.chats {
            chat.set_restore_channel(Some(restore_tx.clone()));
        }
        self.publish_chat_settings(app);
    }

    /// Background subagents read the chat's mode and thinking from the seed. A
    /// fresh loop gets them right away, before any monitor can look. The event
    /// loop then sends them again on every pass, so code that changes a
    /// setting never has to remember to.
    pub(crate) fn publish_chat_settings(&self, app: &App) {
        if let Some(seed) = self.mailbox.seed() {
            seed.set_chat_settings(app.request_options(), &app.agent_mode());
        }
    }

    /// Esc: stops {run_id} and everything queued behind it.
    pub(crate) fn cancel_run(&self, run_id: u64) {
        self.cancels.cancel(run_id);
    }

    pub(crate) fn cancel_subagent(&self, tool_use_id: String) {
        self.subagent_cancels.cancel(tool_use_id);
    }

    /// Respawn or shutdown: this loop is done, whatever it was in the middle of.
    pub(crate) fn cancel_all(&self) {
        self.cancels.cancel_all();
        self.subagent_cancels.cancel_all();
    }

    pub(crate) fn mailbox(&self) -> &SessionMailbox {
        &self.mailbox
    }

    /// The new loop runs under the app's permissions and Lua handle.
    pub(crate) fn respawn(
        &mut self,
        history: Vec<Message>,
        model_slot: &Arc<ArcSwap<ModelSlot>>,
        config: AgentConfig,
        tool_output_lines: ToolOutputLines,
        app: &mut App,
        reason: Respawn,
    ) {
        // The output channel survives the respawn, so this bump is the only
        // thing that makes the old loop's in-flight envelopes stale. It lives
        // here so no caller can respawn without it.
        app.run_id += 1;
        let resumed = Resumed {
            id: SessionRef::from(app.state.session.id),
            history,
            // A respawn carries the app's last reported count across, so
            // the next request is not left guessing at its own prompt.
            context_size: app.state.context_size,
            frame: app.state.session.frame().cloned(),
            session: None,
        };
        let seed = self.deps.seed(
            &resumed,
            model_slot,
            config,
            tool_output_lines,
            &app.permissions,
        );
        let new = spawn_agent_internal(
            (
                self.agent_tx.clone(),
                mem::replace(&mut self.agent_rx, unbounded_channel().1),
            ),
            seed,
            resumed,
            app.lua_event_handle.clone(),
            self.deps.clone(),
        );
        let old = mem::replace(self, new);
        // Repoint the app at the new queue before dropping `old`, otherwise the app keeps
        // the last old `QueueSender` alive and the old loop parks on its notify receiver forever.
        self.apply_to_app(app);
        // The first restored prompt can start a run at once, and that run
        // has to drain the lost notices with it.
        if reason == Respawn::Load {
            app.restore_lost_background();
        }
        app.flush_restored_queue();
        old.cancel_all();
    }

    pub(crate) fn is_finished(&self) -> bool {
        self.task.is_finished()
    }

    /// Hand back the agent task, dropping every channel so the loop can
    /// wind down. The caller sends `CancelAll` first and then awaits all
    /// tabs at once via [`join_all`] instead of paying a serial timeout
    /// per tab.
    pub(crate) fn into_task(self) -> AbortOnDropHandle<()> {
        self.task
    }
}

/// Wait for every agent task under one shared timeout, not one per task. A
/// task that panicked was logged when it did, and the shutdown after this
/// still has to run, so it only ends its own wait.
pub(crate) async fn join_all(tasks: Vec<AbortOnDropHandle<()>>, timeout: Duration) {
    info!(
        count = tasks.len(),
        "waiting for agents to finish (timeout {timeout:?})"
    );
    let joined = tokio::time::timeout(timeout, async {
        for task in tasks {
            if let Err(error) = task.await {
                warn!(%error, "agent task failed");
            }
        }
    })
    .await;
    if joined.is_err() {
        warn!("agents did not finish within {timeout:?}, forcing shutdown");
    }
}

fn spawn_agent_internal(
    (agent_tx, agent_rx): (UnboundedSender<Envelope>, UnboundedReceiver<Envelope>),
    seed: AgentSeed,
    resumed: Resumed,
    lua_handle: EventHandle,
    deps: AgentDeps,
) -> AgentHandles {
    let (answer_tx, answer_rx) = unbounded_channel::<String>();
    let (queue_tx, queue_rx, notify_rx) = shared_queue::queue();
    // Seeded empty because `AgentLoop::new` below publishes the real snapshot
    // synchronously, before any handle escapes.
    let shared_history: SharedMessages =
        Arc::new(ArcSwap::from_pointee(HistorySnapshot::default()));
    agent::agent::publish_live_history(resumed.id.id(), &shared_history);
    let cancels = RunCancels::new();
    let subagent_cancels: Arc<CancelMap<String>> = Arc::new(CancelMap::new());
    let mailbox = SessionMailbox::register(resumed.id.id());

    let agent_loop = AgentLoop::new(
        seed,
        resumed,
        LoopEnds {
            shared_history: Arc::clone(&shared_history),
            agent_tx: agent_tx.clone(),
            answer_rx,
            queue: Arc::new(queue_rx),
            notify_rx,
            cancels: Arc::clone(&cancels),
            mailbox: mailbox.clone(),
            subagent_cancels: Arc::clone(&subagent_cancels),
        },
        lua_handle,
        Arc::clone(&deps.host_prompt),
    );
    let task = AbortOnDropHandle::new(tokio::spawn(async move {
        agent_loop.run().await;
    }));

    AgentHandles {
        agent_rx,
        agent_tx,
        answer_tx,
        history: shared_history,
        deps,
        queue: queue_tx,
        cancels,
        subagent_cancels,
        mailbox,
        task,
    }
}
