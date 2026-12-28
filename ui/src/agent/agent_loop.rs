use crate::agent::UnboundedSender;
use std::sync::Arc;

use ::agent::agent::{self, AgentHooks};
use ::agent::prompt::ResolvedPrompts;
use ::agent::session::Resumed;
use ::agent::template;
use ::agent::template::Vars;
use ::agent::tools::{BackgroundFor, RequestTools, ToolAudience, ToolRegistry};
use ::agent::{
    Agent, AgentConfig, AgentEvent, AgentInput, AgentParams, AgentRunParams, AgentSeed, CancelMap,
    CancelToken, DoneReason, Envelope, EventSender, History, HostPrompt, Instructions,
    RunContextBuilder, SessionMailbox, SharedMessages,
};
use lua::EventHandle;
use providers::{AgentError, ContextGauge, Model, TokenUsage};
use storage::blocking;
use tokio::sync::Mutex;
use tokio::sync::mpsc::{Receiver, UnboundedReceiver};
use tracing::error;

use super::run_cancels::RunCancels;
use super::shared_queue::{self, Compaction, QueueReceiver, QueueRun};

async fn base_tools(
    vars: &Vars,
    model: &Model,
    config: &AgentConfig,
    excluded: &[&str],
) -> RequestTools {
    RequestTools::build(
        ToolRegistry::global(),
        vars,
        model,
        config,
        excluded,
    )
    .await
}

/// The loop's side of everything it shares with its `AgentHandles`.
pub(super) struct LoopEnds {
    pub(super) shared_history: SharedMessages,
    pub(super) agent_tx: UnboundedSender<Envelope>,
    pub(super) answer_rx: UnboundedReceiver<String>,
    pub(super) queue: Arc<QueueReceiver>,
    pub(super) notify_rx: Receiver<()>,
    pub(super) cancels: Arc<RunCancels>,
    pub(super) mailbox: SessionMailbox,
    pub(super) subagent_cancels: Arc<CancelMap<String>>,
}

pub(super) struct AgentLoop {
    /// The registry only holds the seed weakly, so plugins can reach it for
    /// exactly as long as this loop lives.
    seed: Arc<AgentSeed>,
    vars: Vars,
    instructions: Instructions,
    history: History,
    /// Owned beside `history` because it describes that transcript and outlives
    /// every run over it, so the provider's own counts pile up between turns.
    gauge: ContextGauge,
    cancels: Arc<RunCancels>,
    agent_tx: UnboundedSender<Envelope>,
    answer_rx: Arc<Mutex<UnboundedReceiver<String>>>,
    queue: Arc<QueueReceiver>,
    notify_rx: Receiver<()>,
    mailbox: SessionMailbox,
    lua_handle: EventHandle,
    subagent_cancels: Arc<CancelMap<String>>,
    host_prompt: Arc<HostPrompt>,
}

impl AgentLoop {
    pub(super) fn new(
        seed: AgentSeed,
        resumed: Resumed,
        LoopEnds {
            shared_history,
            agent_tx,
            answer_rx,
            queue,
            notify_rx,
            cancels,
            mailbox,
            subagent_cancels,
        }: LoopEnds,
        lua_handle: EventHandle,
        host_prompt: Arc<HostPrompt>,
    ) -> Self {
        let seed = mailbox.publish_seed(seed);
        Self {
            seed,
            vars: Vars::default(),
            instructions: Instructions::default(),
            history: History::restored(resumed.history)
                .with_frame(resumed.frame)
                .with_mirror(shared_history),
            gauge: ContextGauge::restored(resumed.context_size),
            cancels,
            agent_tx,
            answer_rx: Arc::new(Mutex::new(answer_rx)),
            queue,
            notify_rx,
            mailbox,
            lua_handle,
            subagent_cancels,
            host_prompt,
        }
    }

    pub(super) async fn run(mut self) {
        if !self.initialize().await {
            return;
        }

        while self.notify_rx.recv().await.is_some() {
            let mut last_run_id = None;
            while let Some(mut run) = self.queue.pop_run() {
                let Some(run_id) = run.drop_cancelled(self.cancels.min_run_id()) else {
                    continue;
                };
                last_run_id = Some(run_id);
                self.process_run(run, run_id).await;
            }
            if let Some(run_id) = last_run_id {
                let event_tx = EventSender::new(self.agent_tx.clone(), run_id);
                self.queue
                    .publish_if_empty(|| event_tx.try_send(AgentEvent::QueueDrained));
            }
        }
    }

    async fn process_run(&mut self, run: QueueRun, run_id: u64) {
        let live = self.cancels.start(run_id);
        let result = self.dispatch_run(run, run_id, live.token()).await;
        // A `tool_use_id` only names work inside the run that issued the call,
        // so the run ending is what stops whatever still hangs off one, rather
        // than a group emptying out.
        self.subagent_cancels.cancel_all();

        // A cancel arrives here as `Ok`, since esc is what the user asked for.
        // As an error it would draw a second "Cancelled." bubble under the one
        // the app already drew, leave the status bar red and fail the exit
        // under `--exit-on-done`.
        if let Err(e) = result {
            self.emit_error(run_id, e);
        }
    }

    async fn dispatch_run(
        &mut self,
        run: QueueRun,
        run_id: u64,
        cancel: &CancelToken,
    ) -> Result<(), AgentError> {
        let event_tx = EventSender::new(self.agent_tx.clone(), run_id);
        match run {
            QueueRun::Compact(compaction) => {
                self.do_compact(&event_tx, &compaction, cancel)
                    .await?;
            }
            QueueRun::Messages(messages) => {
                let inputs = messages
                    .into_iter()
                    .map(|queued| {
                        if !queued.displayed {
                            let _ = event_tx.send(AgentEvent::QueueItemConsumed {
                                text: queued.text,
                                images: queued.input.images.clone(),
                            });
                        }
                        queued.input
                    })
                    .collect();
                if let Some(input) = shared_queue::merge_inputs(inputs) {
                    self.do_agent_run(input, event_tx, cancel).await?;
                }
            }
        }
        Ok(())
    }

    /// Startup belongs to the loop, not to any run, so it watches teardown. Esc
    /// only means the user gave up on a prompt, and ending the loop over that
    /// would leave the session on screen with nothing to serve it.
    async fn initialize(&mut self) -> bool {
        let teardown = self.cancels.teardown().clone();
        self.vars = template::env_vars();
        self.reload_instructions().await;
        !teardown.is_cancelled()
    }

    /// What a run would start with now. Every run and `/compact` take it from
    /// here, so the frame a compaction leaves behind is the one the next run
    /// keeps, not a near copy that costs it the cache.
    async fn context_builder(&mut self) -> (RunContextBuilder, Arc<ResolvedPrompts>) {
        let old_cwd = self.vars.apply("{cwd}").into_owned();
        self.vars = template::env_vars();
        if *self.vars.apply("{cwd}") != old_cwd {
            self.reload_instructions().await;
        }
        let prompt_slots = Arc::new(
            self.lua_handle
                .collect_prompt_slots(Some(self.seed.session_id.as_str()))
                .await,
        );
        let spec = Arc::new((
            self.vars.clone(),
            self.instructions.text.clone(),
            Arc::clone(&prompt_slots),
            self.seed.config.clone(),
            Arc::clone(&self.host_prompt),
        ));
        let permissions = Arc::clone(&self.seed.permissions);
        let context: RunContextBuilder = Arc::new(move |model| {
            let (spec, model, permissions) =
                (Arc::clone(&spec), model.clone(), Arc::clone(&permissions));
            Box::pin(async move {
                let (vars, instructions, slots, config, host_prompt) = &*spec;
                // Lockdown is read here, at run start: the network tools
                // leave the request, and the frame rebuild that follows is
                // what tells the model they are gone.
                let excluded: Vec<String> = if permissions.is_lockdown() {
                    ::agent::tools::network_tool_names(ToolRegistry::global())
                } else {
                    Vec::new()
                };
                let excluded: Vec<&str> = excluded.iter().map(String::as_str).collect();
                let tools = base_tools(vars, &model, config, &excluded).await;
                host_prompt.context(vars, instructions, slots, &model, tools)
            })
        });
        (context, prompt_slots)
    }

    async fn do_compact(
        &mut self,
        event_tx: &EventSender,
        compaction: &Compaction,
        cancel: &CancelToken,
    ) -> Result<DoneReason, AgentError> {
        let (context, _) = self.context_builder().await;
        let slot = self.seed.model_slot.load();
        let (provider, model) = agent::resolve_compaction_model(
            &slot.provider,
            &slot.model,
            self.seed.timeouts,
            &self.seed.model_policy,
        )
        .await;
        let hooks = AgentHooks {
            registry: ToolRegistry::global(),
            session_id: Some(&self.seed.session_id),
            task_id: None,
            model: &slot.model,
            cancel,
            context_size: self.gauge.size(),
        };
        agent::compact(
            &*provider,
            &model,
            &mut self.history,
            &mut self.gauge,
            &context,
            event_tx,
            &hooks,
            &self.seed.config,
            compaction.instructions.as_deref(),
            self.seed.timeouts.retry,
            compaction.reason,
        )
        .await
    }

    async fn do_agent_run(
        &mut self,
        input: AgentInput,
        event_tx: EventSender,
        cancel: &CancelToken,
    ) -> Result<DoneReason, AgentError> {
        let (context, prompt_slots) = self.context_builder().await;

        // Read after the awaits above, not before: a switch can land while the
        // run is still starting up, and the frame and the request both have to
        // name the model that is current now.
        let slot = self.seed.model_slot.load();

        while self.answer_rx.lock().await.try_recv().is_ok() {}

        let mut agent = Agent::new(
            AgentParams {
                provider: Arc::clone(&slot.provider),
                model: slot.model.clone(),
                config: self.seed.config.clone(),
                tool_output_lines: self.seed.tool_output_lines,
                permissions: Arc::clone(&self.seed.permissions),
                session_id: Some(self.seed.session_id.clone()),
                background_for: BackgroundFor::None,
                task_id: None,
                mailbox: Some(self.mailbox.clone()),
                timeouts: self.seed.timeouts,
                file_access: Arc::clone(&self.seed.file_access),
                prompt_slots: Arc::clone(&prompt_slots),
                subagent_cancels: Arc::clone(&self.subagent_cancels),
                audience: ToolAudience::MAIN,
                model_policy: Arc::clone(&self.seed.model_policy),
            },
            AgentRunParams {
                history: &mut self.history,
                gauge: &mut self.gauge,
                event_tx,
                context,
            },
        )
        .with_loaded_instructions(
            self.instructions.loaded.clone(),
            self.instructions.files.clone(),
        )
        .with_user_response_rx(Arc::clone(&self.answer_rx))
        .with_reauth(true)
        .with_interrupt_source(Arc::clone(&self.queue) as Arc<dyn ::agent::InterruptSource>)
        .with_cancel(cancel.clone())
        .with_model_sync(Arc::clone(&self.seed.model_slot));

        let result = agent.run(input).await;
        drop(agent);
        result
    }

    async fn reload_instructions(&mut self) {
        let cwd = self.vars.apply("{cwd}").into_owned();
        let config = self.seed.config.instructions.clone();
        self.instructions = blocking(move || agent::load_instructions(&cwd, &config)).await;
        // Background sessions started from the seed read its list, so it has
        // to follow every reload, the startup one included.
        self.seed
            .instruction_files
            .store(Arc::clone(&self.instructions.files));
    }

    fn emit_error(&self, run_id: u64, error: AgentError) {
        error!(error = %error, "agent error");
        let event_tx = EventSender::new(self.agent_tx.clone(), run_id);
        let _ = event_tx.send(AgentEvent::error(&error, TokenUsage::default()));
    }
}

