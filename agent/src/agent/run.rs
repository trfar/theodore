use std::mem;
use std::path::Path;
use std::slice::from_ref;
use std::sync::Arc;

use arc_swap::ArcSwap;
use serde_json::{Value, json};
use tokio::sync::Mutex;
use tokio::sync::mpsc::UnboundedReceiver;
use tracing::{debug, error, info, warn};

use providers::provider::Provider;
use providers::{
    ContentBlock, ContextGauge, IMAGE_PLACEHOLDER, ImageSource, InputTransformation, Message,
    Model, ModelTier, RequestOptions, Role, StopReason, StreamResponse, TokenUsage,
    accept_sent_images, forgive_refused_images, model_registry, refuse_sent_images,
};
use storage::frame::{LiveFacts, PromptFacts};

use super::compaction::{self, CompactReason, CompactSteer, Compacted, CompactionPlan};
use super::display_order::{observation_detail, observation_line};
use super::frame::{
    FRAME_REBUILT, FrameFit, RunContextBuilder, context_update, fingerprint, fit_frame,
};
use super::history::{Cutter, History, sanitize_cancelled_history};
use super::hook::{AgentHooks, AgentSlot};
use super::instructions::{CallInstructions, LoadedInstructions};
use super::streaming::{StreamError, StreamRequest, min_output, stream_with_retry};
use super::tool_dispatch::{self, RecentCalls};
use crate::cancel::{CancelMap, CancelToken};
use crate::permissions::PermissionManager;
use crate::prompt::ResolvedPrompts;
use crate::tools::hook::Verdict;
use crate::tools::{
    BackgroundFor, Deadline, FileAccess, LocalTools, ToolAudience, ToolContext, ToolFilter,
    ToolOutputMode, ToolRegistry,
};
use crate::{
    AgentConfig, AgentError, AgentEvent, AgentInput, AgentMode, DoneReason, EventSender,
    ExtractedCommand, InputSource, InterruptSource, SessionMailbox, SteerKind,
    TurnCompleteEvent,
};
use config::{ModelPolicy, ToolOutputLines};
use storage::id::SessionRef;

const MAX_REAUTH_ATTEMPTS: u32 = 2;
/// One compaction is the whole remedy for an overflowing prompt, so a second
/// overflow in a row means it did not help and retrying only burns a summary.
const MAX_OVERFLOW_RECOVERIES: u32 = 1;
const NUDGE_PROMPT: &str = "You just executed tool calls but returned an empty response. Please process the tool results above and continue with the task.";
/// A model that stalls once often stalls again on the retry, so it gets
/// plenty of chances before the turn ends empty handed.
const MAX_NUDGES: u32 = 20;
/// Counted over non-padding messages.
const RECENT_TOOL_WINDOW: usize = 5;
const USER_INTERRUPT_TAG: &str = "user-interrupt";
const USER_INTERRUPT_NOTE: &str =
    "The user sent a new message while you were working. Address it and continue.";
const PARENT_INTERRUPT_TAG: &str = "parent-interrupt";
const PARENT_INTERRUPT_NOTE: &str = "Your parent agent or a plugin sent this while you were working, not the user. Address it and continue.";
/// A layer that always answers "continue" would never let the run end, and
/// the user would pay for every turn of it. So `agent.stop` gets this many in
/// a row, and the count starts over whenever the user speaks.
const MAX_STOP_CONTINUATIONS: u32 = 3;
const FIELD_TEXT: &str = "text";
const STOP_FINISHED: &str = "finished";
const STOP_MAX_TOKENS: &str = "max_tokens";
const EMPTIED_MESSAGE: &str = "A plugin emptied the message, so there was nothing to send.";
const NO_FRAME: &str = "no prompt frame to send the request under";
/// The reason the API gives when it drops the old model's thinking after a
/// switch. That is expected and does not mean the prefix moved.
const MODEL_BINDING_MISMATCH: &str = "model_binding_mismatch";
const MAX_LOGGED_PATHS: usize = 5;
const THINKING_DROPPED: &str =
    "The prompt changed under earlier reasoning, so it was dropped to keep the session going.";
const IMAGES_WITHHELD: &str = "The server refused the request, retrying without its images:";

pub async fn resolve_compaction_model(
    provider: &Arc<dyn Provider>,
    model: &Model,
    timeouts: providers::Timeouts,
    model_policy: &ModelPolicy,
) -> (Arc<dyn Provider>, Model) {
    // When the tier names the session model, the session's own copy wins,
    // since a rebuild would forget what it learned at runtime, like the
    // context window the server really serves.
    if let Some(spec) = model_registry::resolve_tier(Some(&*model.provider), ModelTier::Compaction)
        && spec != model.spec()
        && let Ok(mut m) = Model::from_spec_with_policy(&spec, model_policy).await
        && let Ok(p) = providers::provider::from_model_async(&mut m, timeouts)
            .await
            .inspect_err(|err| warn!(provider = %m.provider, model = %m.id, error = %err, "compaction model unavailable, falling back to the session model"))
    {
        return (Arc::from(p), m);
    }
    (Arc::clone(provider), model.clone())
}

/// The model and provider a frontend is running. Shared, so a picker can swap
/// it while a run is in flight: [`Agent`] re-reads it every turn.
#[derive(Clone)]
pub struct ModelSlot {
    pub model: Model,
    pub provider: Arc<dyn Provider>,
}

enum TurnOutcome {
    Continue,
    Done(DoneReason),
}

#[derive(Clone)]
pub struct AgentParams {
    pub provider: Arc<dyn Provider>,
    pub model: Model,
    pub config: AgentConfig,
    pub tool_output_lines: ToolOutputLines,
    pub permissions: Arc<PermissionManager>,
    pub session_id: Option<SessionRef>,
    /// The chat session a plugin runs this agent for in the background, `None`
    /// for anything the user watches. Its file writes are denied while the
    /// chat plans, see [`crate::AgentSeed::background_write_block`]. Subagents
    /// inherit it, or a monitor could get around the block by starting one.
    pub background_for: BackgroundFor,
    pub task_id: Option<Arc<str>>,
    pub mailbox: Option<SessionMailbox>,
    pub timeouts: providers::Timeouts,
    pub file_access: Arc<FileAccess>,
    pub prompt_slots: Arc<ResolvedPrompts>,
    pub subagent_cancels: Arc<CancelMap<String>>,
    pub audience: ToolAudience,
    pub model_policy: Arc<ModelPolicy>,
}

pub struct AgentRunParams<'h> {
    pub history: &'h mut History,
    /// Borrowed from the same owner as `history`, since it describes that
    /// transcript. A gauge rebuilt per run would forget every measurement the
    /// session made and fall back to the estimate.
    pub gauge: &'h mut ContextGauge,
    pub event_tx: EventSender,
    /// What the session would start with now. The history's frame is built
    /// from it once, and later only compared against it.
    pub context: RunContextBuilder,
}

pub struct Agent<'h> {
    provider: Arc<dyn Provider>,
    model: Arc<Model>,
    history: &'h mut History,
    gauge: &'h mut ContextGauge,
    event_tx: EventSender,
    context: RunContextBuilder,
    /// What the last context built for this run states. Building one renders
    /// the whole prompt and tools, so it happens at run start, after a
    /// compaction and on a model switch, the only times these facts change
    /// within a run, and not before every request.
    prompt_facts: Option<PromptFacts>,
    mode: AgentMode,
    user_response_rx: Option<Arc<Mutex<UnboundedReceiver<String>>>>,
    interrupt_source: Option<Arc<dyn InterruptSource>>,
    cancel: CancelToken,
    num_turns: u32,
    recent_calls: RecentCalls,
    auto_compact: bool,
    loaded_instructions: LoadedInstructions,
    instruction_files: Arc<Vec<String>>,
    rollback_len: usize,
    carry_from: usize,
    /// A defer over input no turn has answered holds `carry_from` through the
    /// save turn.
    defer_pins: bool,
    config: AgentConfig,
    tool_output_lines: ToolOutputLines,
    reauth: bool,
    reauth_attempts: u32,
    overflow_recoveries: u32,
    permissions: Arc<PermissionManager>,
    opts: RequestOptions,
    session_id: Option<SessionRef>,
    background_for: BackgroundFor,
    /// The task whose tool call opened this run: `Some` only for a task
    /// child, whose hooks see it as `ctx.task_id`.
    task_id: Option<Arc<str>>,
    mailbox: Option<SessionMailbox>,
    timeouts: providers::Timeouts,
    file_access: Arc<FileAccess>,
    prompt_slots: Arc<ResolvedPrompts>,
    subagent_cancels: Arc<crate::cancel::CancelMap<String>>,
    registry: Arc<ToolRegistry>,
    audience: ToolAudience,
    local_tools: LocalTools,
    model_policy: Arc<ModelPolicy>,
    model_sync: Option<Arc<ArcSwap<ModelSlot>>>,
    stop_continuations: u32,
    /// The last tool round moved a call to the background. Its receipt tells
    /// the model to end the turn, so an empty reply after it is no stall.
    moved_last_round: bool,
}

impl<'h> Agent<'h> {
    pub fn new(params: AgentParams, run: AgentRunParams<'h>) -> Self {
        Self {
            provider: params.provider,
            model: Arc::new(params.model),
            config: params.config,
            tool_output_lines: params.tool_output_lines,
            permissions: params.permissions,
            timeouts: params.timeouts,
            history: run.history,
            gauge: run.gauge,
            event_tx: run.event_tx,
            context: run.context,
            prompt_facts: None,
            mode: AgentMode::default(),
            user_response_rx: None,
            interrupt_source: None,
            cancel: CancelToken::none(),
            num_turns: 0,
            recent_calls: RecentCalls::new(),
            auto_compact: compaction::auto_compact_enabled(),
            loaded_instructions: LoadedInstructions::new(),
            instruction_files: Arc::default(),
            rollback_len: 0,
            carry_from: 0,
            defer_pins: false,
            reauth: false,
            reauth_attempts: 0,
            overflow_recoveries: 0,
            opts: RequestOptions::default(),
            session_id: params.session_id,
            background_for: params.background_for,
            task_id: params.task_id,
            mailbox: params.mailbox,
            file_access: params.file_access,
            prompt_slots: params.prompt_slots,
            subagent_cancels: params.subagent_cancels,
            registry: Arc::clone(ToolRegistry::global_arc()),
            audience: params.audience,
            local_tools: LocalTools::default(),
            model_policy: params.model_policy,
            model_sync: None,
            stop_continuations: 0,
            moved_last_round: false,
        }
    }

    /// Lets the run follow the frontend's model picker. Without it the run
    /// keeps the model it started with.
    pub fn with_model_sync(mut self, slot: Arc<ArcSwap<ModelSlot>>) -> Self {
        self.model_sync = Some(slot);
        self
    }

    pub fn with_user_response_rx(mut self, rx: Arc<Mutex<UnboundedReceiver<String>>>) -> Self {
        self.user_response_rx = Some(rx);
        self
    }

    /// On an auth error, emits [`AgentEvent::AuthRequired`] and waits on the
    /// user response channel for a re-login instead of failing the run. Only
    /// a frontend that answers that event may set it, and subagents inherit it.
    pub fn with_reauth(mut self, reauth: bool) -> Self {
        self.reauth = reauth;
        self
    }

    pub fn with_interrupt_source(mut self, source: Arc<dyn InterruptSource>) -> Self {
        self.interrupt_source = Some(source);
        self
    }

    pub fn with_cancel(mut self, cancel: CancelToken) -> Self {
        self.cancel = cancel;
        self
    }

    pub fn with_local_tools(mut self, local_tools: LocalTools) -> Self {
        self.local_tools = local_tools;
        self
    }

    pub fn with_loaded_instructions(
        mut self,
        loaded: LoadedInstructions,
        files: Arc<Vec<String>>,
    ) -> Self {
        self.loaded_instructions = loaded;
        self.instruction_files = files;
        self
    }

    /// Cancellation is an ending, not a failure: it comes back as
    /// `Ok(DoneReason::Cancelled)` so callers only report real errors.
    pub async fn run(&mut self, input: AgentInput) -> Result<DoneReason, AgentError> {
        let AgentInput {
            message,
            mode,
            images,
            preamble,
            earlier,
            thinking,
            fast,
            source,
        } = input;
        self.begin(RequestOptions { thinking, fast });
        self.mode = mode;
        // Each message of a burst is judged on its own, and one kept message is
        // enough for the run to go on.
        let burst = earlier
            .into_iter()
            .map(|e| (e.message, e.images, e.preamble))
            .chain([(message, images, preamble)]);
        let mut prompt = None;
        for (message, images, preamble) in burst {
            let kept = match self
                .filter_user_message(&message, images.len(), source)
                .await
            {
                Err(AgentError::Cancelled) => return self.finish(Err(AgentError::Cancelled)),
                kept => kept?,
            };
            // A burst dropped whole or a run cancelled by now sends nothing,
            // so it must not rebuild the frame either. The next run sees the
            // same change. The input still lands.
            if kept.is_some() && prompt.is_none() {
                match self.refresh_frame().await {
                    Err(AgentError::Cancelled) => {}
                    refreshed => refreshed?,
                }
            }
            let kept = kept.map(|text| {
                self.history.offer_title_source(&message, &text);
                prompt = Some(text.clone());
                Message::user_with_images(text, images)
            });
            self.land_input(preamble, kept, true)?;
        }
        let Some(message) = prompt else {
            self.emit_done(DoneReason::Dropped)?;
            return Ok(DoneReason::Dropped);
        };

        info!(
            model = %self.model.id,
            mode = ?self.mode,
            message_len = message.len(),
            "agent run started"
        );
        self.drive().await
    }

    /// Goes on with the same history: lands {notices}, then whatever the
    /// interrupt source holds, the way it lands between turns, so the model
    /// reads it as an interrupt from whoever sent it. The history alone says
    /// whether there is anything to answer. After a cut turn its marker is
    /// enough, so a dropped message lets the cut work go on. After a finished
    /// answer with nothing new it sends nothing and ends `Dropped`, since a
    /// request must never end on the model's own reply.
    pub async fn resume(
        &mut self,
        notices: Vec<Message>,
        opts: RequestOptions,
    ) -> Result<DoneReason, AgentError> {
        self.begin(opts);
        let landed = async {
            self.land_input(notices, None, false)?;
            self.handle_queued_command().await
        }
        .await;
        if let Err(e) = landed {
            return self.finish(Err(e));
        }
        if !self.awaits_reply() {
            return self.finish(Ok(DoneReason::Dropped));
        }
        self.drive().await
    }

    fn awaits_reply(&self) -> bool {
        self.history
            .as_slice()
            .last()
            .is_some_and(|message| matches!(message.role, Role::User))
    }

    fn begin(&mut self, opts: RequestOptions) {
        self.rollback_len = self.history.len();
        self.carry_from = self.history.len();
        self.stop_continuations = 0;
        self.moved_last_round = false;
        self.opts = opts;
    }

    async fn drive(&mut self) -> Result<DoneReason, AgentError> {
        if let Some((system, tools)) = self.history.request_prefix() {
            self.gauge
                .seed_if_empty(self.history.as_slice(), system, tools);
        }

        let result = self.run_loop().await;
        self.finish(result)
    }

    /// Only asked after the run's token fired. Before that nobody cut it.
    fn cutter(&self) -> Cutter {
        self.interrupt_source
            .as_ref()
            .map(|source| source.cut_by())
            .unwrap_or_default()
    }

    fn finish(&mut self, result: Result<DoneReason, AgentError>) -> Result<DoneReason, AgentError> {
        let reason = match result {
            Ok(reason) => reason,
            Err(AgentError::Cancelled) => {
                let cutter = self.cutter();
                sanitize_cancelled_history(self.history, self.rollback_len, cutter);
                DoneReason::Cancelled
            }
            Err(e) => return Err(e),
        };
        self.emit_done(reason)?;

        Ok(reason)
    }

    /// The preamble lands even when the message was dropped. It holds what the
    /// user already ran (a `!cmd` result), and that is not a layer's to judge.
    /// The mailbox waits for a kept message. Draining it for a dropped one
    /// would bury its notes in a run that ends right away, and eat the wake
    /// they would have caused. A caller that draws the burst's prompts one by
    /// one drains it only with the last, so a note's line comes after every
    /// prompt it was saved ahead of. Whatever changed goes right before the
    /// message, so the model reads the change first and a rewind takes both.
    fn land_input(
        &mut self,
        preamble: Vec<Message>,
        message: Option<Message>,
        drain_mailbox: bool,
    ) -> Result<(), AgentError> {
        for message in preamble {
            self.land_observation(message)?;
        }
        let Some(message) = message else {
            return Ok(());
        };
        if drain_mailbox {
            self.land_mailbox()?;
        }
        self.tell_changes();
        if !message.content.is_empty() {
            self.history.push(message);
        }
        Ok(())
    }

    fn land_mailbox(&mut self) -> Result<(), AgentError> {
        let Some(mailbox) = &self.mailbox else {
            return Ok(());
        };
        for message in mailbox.drain() {
            self.land_observation(message)?;
        }
        Ok(())
    }

    /// The line follows the observation into history, so frontends draw it
    /// once and a restore draws it too. `detail` is what the model reads.
    fn land_observation(&mut self, message: Message) -> Result<(), AgentError> {
        let line = observation_line(&message).map(str::to_owned);
        let detail = line
            .as_ref()
            .and(observation_detail(&message))
            .map(str::to_owned);
        let end = message.answered().map(|settled| settled.end);
        let markdown = message.markdown;
        self.history.push(message);
        if let Some(text) = line {
            self.event_tx.send(AgentEvent::ObservationLine {
                text,
                detail,
                markdown,
                end,
            })?;
        }
        Ok(())
    }

    fn turns_exhausted(&self) -> bool {
        self.config
            .max_turns
            .is_some_and(|max| self.num_turns >= max)
    }

    async fn run_loop(&mut self) -> Result<DoneReason, AgentError> {
        loop {
            // Ahead of `try_auto_compact`: a switch landing after the check
            // would compact against the old window and then overflow the new
            // one.
            self.sync_model().await;
            if self.turns_exhausted() {
                return Ok(DoneReason::MaxTurns);
            }
            self.try_auto_compact().await?;
            match self.turn().await? {
                TurnOutcome::Continue => {}
                TurnOutcome::Done(reason) => return Ok(reason),
            }
        }
    }

    /// The frame lives on while its fingerprint matches. Other tools (a plugin
    /// reload, a model with other capabilities) or new host prompt text can't be
    /// told in a message, so they start a new frame, and the user hears that the
    /// cache is gone.
    async fn refresh_frame(&mut self) -> Result<(), AgentError> {
        let build = (self.context)(&self.model);
        let candidate = self
            .cancel
            .race(build)
            .await
            .map_err(|_| AgentError::Cancelled)?;
        self.prompt_facts.clone_from(&candidate.facts);
        if fit_frame(self.history, candidate, &self.model) == FrameFit::Rebuilt {
            info!(session = ?self.session_id, model = %self.model.id, "frame fingerprint changed, rebuilt the frame");
            self.event_tx.send(AgentEvent::Notice {
                text: FRAME_REBUILT.into(),
            })?;
        }
        Ok(())
    }

    /// Appends an update when the facts differ from what the model last
    /// heard. Every fact is compared every time, so no path that changes one
    /// (a run start, an interrupt switching modes, a model switch, a
    /// compaction) has to remember to tell it.
    fn tell_changes(&mut self) {
        // Plan mode is in no rendered prompt, so only the agent knows it.
        let now = LiveFacts {
            plan: self.mode.plan_path().map(Path::to_path_buf),
            lockdown: self.permissions.is_lockdown(),
            prompt: self.prompt_facts.clone(),
        };
        if let Some(update) = self
            .history
            .told()
            .and_then(|told| context_update(&told, &now, &self.prompt_slots))
        {
            self.history.push(update);
        }
    }

    /// Picks up a model selected or refreshed while the run was working. The
    /// prompt stays, and the next request tells the model about the switch.
    ///
    /// Three kinds of switch wait for the next run. Another provider shapes
    /// history its own way (signed thinking blocks, reasoning fields). Turning
    /// thinking on mid tool loop leaves the last assistant turn without the
    /// thinking block the engine then demands. And a model with other tools
    /// (or without tool search) needs a new frame, which only a run start may
    /// build.
    async fn sync_model(&mut self) {
        let Some(slot) = &self.model_sync else {
            return;
        };
        let current = slot.load_full();
        if current.model == *self.model
            || current.model.provider != self.model.provider
            || current.model.supports_thinking() != self.model.supports_thinking()
        {
            return;
        }
        let build = (self.context)(&current.model);
        let Ok(candidate) = self.cancel.race(build).await else {
            return;
        };
        let fingerprint = fingerprint(&candidate);
        if self
            .history
            .frame()
            .is_none_or(|frame| frame.fingerprint != fingerprint)
        {
            debug!(model = %current.model.id, "model switch waits for the next run, its frame differs");
            return;
        }
        info!(model = %current.model.id, "adopted model update mid-run");
        self.prompt_facts = candidate.facts;
        self.provider = Arc::clone(&current.provider);
        self.model = Arc::new(current.model.clone());
    }

    /// Right before every request. A compaction drops the frame, so it may
    /// have to be built again.
    async fn prepare_request(&mut self) -> Result<(), AgentError> {
        if self.history.live_frame().is_none() {
            self.refresh_frame().await?;
        }
        // After a cut-off answer the request continues it, and an update
        // there would get a reply instead. The next request tells it.
        let continues_answer = self
            .history
            .as_slice()
            .last()
            .is_some_and(|m| matches!(m.role, Role::Assistant));
        if !continues_answer {
            self.tell_changes();
        }
        Ok(())
    }

    async fn turn(&mut self) -> Result<TurnOutcome, AgentError> {
        if self.cancel.is_cancelled() {
            return Err(AgentError::Cancelled);
        }
        self.prepare_request().await?;
        let Some((system, tools)) = self.history.request_prefix() else {
            return Err(no_frame());
        };
        let response = match stream_with_retry(
            StreamRequest {
                provider: &*self.provider,
                model: &self.model,
                messages: self.history.as_slice(),
                system,
                tools,
                opts: self.opts,
                output_budget: self.config.max_turn_output,
                session_id: self.session_id.as_ref(),
                retry: self.timeouts.retry,
            },
            Some(self.gauge),
            &self.event_tx,
            &self.cancel,
        )
        .await
        {
            Ok(r) => {
                self.reauth_attempts = 0;
                self.overflow_recoveries = 0;
                accept_sent_images(&self.model, self.history.as_slice());
                r
            }
            Err(StreamError::Cancelled { streamed }) => {
                let streamed = streamed.trim_end();
                if !streamed.is_empty() {
                    let note = self.cutter().cut_reply_note();
                    self.history.push(Message {
                        role: Role::Assistant,
                        content: vec![ContentBlock::Text {
                            text: format!("{streamed}\n\n{note}"),
                        }],
                        ..Default::default()
                    });
                }
                return Err(AgentError::Cancelled);
            }
            Err(StreamError::Other(e)) if e.is_auth_error() => {
                return self.wait_for_reauth(e).await;
            }
            Err(StreamError::Other(e)) if e.is_context_overflow() => {
                return self.recover_from_overflow(e).await;
            }
            Err(StreamError::Other(e)) if e.is_thinking_unbound() => {
                return self.recover_unbound_thinking(e);
            }
            Err(StreamError::Refused(e)) => {
                return self.recover_refused_body(e);
            }
            Err(StreamError::Other(e)) => {
                error!(error = %e, model = %self.model.id, self.num_turns, "stream_message failed");
                return Err(e);
            }
        };
        self.num_turns += 1;
        self.note_input_transformations(&response.input_transformations);

        let has_tools = response.message.has_tool_calls();
        let stop_reason = response.stop_reason;
        info!(
            input_tokens = response.usage.input,
            output_tokens = response.usage.output,
            cache_creation = response.usage.cache_creation,
            cache_read = response.usage.cache_read,
            has_tools,
            self.num_turns,
            model = %self.model.id,
            stop_reason = stop_reason.map_or("none", Into::into),
            "API response received"
        );

        // The gauge already took the provider's own count inside the stream.
        self.emit_turn_complete(&response)?;

        if has_tools {
            let history_len_before = self.history.len();
            self.moved_last_round = self.process_tool_calls(response).await?;
            self.gauge
                .append(&self.history.as_slice()[history_len_before..]);
        } else {
            if response.message.first_text_content().is_some() {
                self.history.push(response.message);
            } else if self.recover_stalled_turn()? {
                return Ok(TurnOutcome::Continue);
            }

            if stop_reason == Some(StopReason::MaxTokens)
                && self.num_turns <= self.config.max_continuation_turns
            {
                warn!(
                    self.num_turns,
                    "response truncated (max_tokens), re-prompting"
                );
                return Ok(TurnOutcome::Continue);
            }
        }

        // Everything the turn appended is answered, so a compaction from here
        // on may summarize it. Input arriving after this point may not, and a
        // defer over unanswered input holds the carry for this one turn.
        if !mem::take(&mut self.defer_pins) {
            self.carry_from = self.history.len();
        }

        if self.handle_queued_command().await? {
            return Ok(TurnOutcome::Continue);
        }

        // The request is going out anyway, so a notice rides along behind the
        // tool results. After a final answer it stays queued: that is the wake.
        if has_tools {
            self.land_mailbox()?;
            return Ok(TurnOutcome::Continue);
        }
        let reason = stop_reason.into();
        if self.keep_going(reason).await? {
            return Ok(TurnOutcome::Continue);
        }
        Ok(TurnOutcome::Done(reason))
    }

    /// After a model switch the API flags the old model's thinking again on
    /// every request, which is normal, so it only gets a debug line. Anything
    /// else means the prefix moved, and an enforcing account would answer
    /// that with a 400. We log one line per request, not one per block, so a
    /// long session cannot flood the log and hide the warning.
    fn note_input_transformations(&self, transformations: &[InputTransformation]) {
        let (model_switch, moved): (Vec<_>, Vec<_>) = transformations
            .iter()
            .partition(|t| t.reason == MODEL_BINDING_MISMATCH);
        if !model_switch.is_empty() {
            debug!(session = ?self.session_id, model = %self.model.id, count = model_switch.len(), "thinking from another model not carried over");
        }
        if let Some(first) = moved.first() {
            let paths = moved
                .iter()
                .take(MAX_LOGGED_PATHS)
                .map(|t| t.path.as_str())
                .collect::<Vec<_>>()
                .join(",");
            warn!(session = ?self.session_id, model = %self.model.id, count = moved.len(), kind = %first.kind, reason = %first.reason, paths = %paths, "thinking block failed the prefix check");
        }
    }

    /// The session's own model and gauge, even when a compaction summarizes
    /// with another model, because that is the run the layers are steering.
    fn hooks(&self) -> AgentHooks<'_> {
        AgentHooks {
            registry: &self.registry,
            session_id: self.session_id.as_ref(),
            task_id: self.task_id.as_deref(),
            model: &self.model,
            cancel: &self.cancel,
            context_size: self.gauge.size(),
        }
    }

    /// `None` means a layer dropped the message. A rewrite is what history
    /// keeps, and the frontend hears about it so the transcript can show the
    /// two differ. A rewrite down to nothing counts as a drop, or the model
    /// would be asked to answer a transcript with nothing new in it. Blank
    /// text comes back empty, since providers refuse a whitespace-only block.
    async fn filter_user_message(
        &self,
        message: &str,
        images: usize,
        source: InputSource,
    ) -> Result<Option<String>, AgentError> {
        let blank = |text: &str| text.trim().is_empty();
        if blank(message) && images == 0 {
            return Ok(Some(String::new()));
        }
        let hooks = self.hooks();
        let verdict = hooks
            .fire(
                AgentSlot::UserMessage,
                || json!({ FIELD_TEXT: message, "images": images, "source": source.as_str() }),
            )
            .await;
        // A layer that redacts must not be skipped by pressing Esc on it.
        if self.cancel.is_cancelled() && hooks.wraps(AgentSlot::UserMessage) {
            return Err(AgentError::Cancelled);
        }
        let dropped = |reason: String| {
            info!(source = source.as_str(), %reason, "agent.user_message dropped the message");
            self.steer(SteerKind::MessageDropped, reason).map(|()| None)
        };
        let text = match verdict {
            Verdict::Replaced(value) => match value.get(FIELD_TEXT).and_then(Value::as_str) {
                Some(text) if blank(text) && images == 0 => {
                    return dropped(EMPTIED_MESSAGE.into());
                }
                Some(text) if text != message => {
                    info!(
                        source = source.as_str(),
                        "agent.user_message rewrote the message"
                    );
                    self.steer(SteerKind::MessageRewritten, text.to_owned())?;
                    text.to_owned()
                }
                _ => message.to_owned(),
            },
            Verdict::Denied(reason) => return dropped(reason),
            Verdict::Unchanged | Verdict::Ask { .. } => message.to_owned(),
        };
        Ok(Some(if blank(&text) { String::new() } else { text }))
    }

    fn steer(&self, kind: SteerKind, text: String) -> Result<(), AgentError> {
        self.event_tx.send(AgentEvent::Steered { kind, text })
    }

    /// True when a layer kept the run going, with its message now last in
    /// history. A run out of turns is not asked, because its continuation
    /// would just sit there unanswered.
    async fn keep_going(&mut self, reason: DoneReason) -> Result<bool, AgentError> {
        if self.stop_continuations >= MAX_STOP_CONTINUATIONS || self.turns_exhausted() {
            return Ok(false);
        }
        let reason = match reason {
            DoneReason::MaxTokens => STOP_MAX_TOKENS,
            _ => STOP_FINISHED,
        };
        let last_message = self
            .history
            .as_slice()
            .last()
            .filter(|m| matches!(m.role, Role::Assistant))
            .and_then(Message::first_text_content)
            .unwrap_or_default();
        let verdict = self
            .hooks()
            .fire(AgentSlot::Stop, || {
                json!({
                    "reason": reason,
                    "last_message": last_message,
                    "num_turns": self.num_turns,
                })
            })
            .await;
        if self.cancel.is_cancelled() {
            return Err(AgentError::Cancelled);
        }
        let Verdict::Replaced(value) = verdict else {
            return Ok(false);
        };
        let Some(message) = compaction::continue_text(&value) else {
            return Ok(false);
        };
        self.stop_continuations += 1;
        info!(
            continuations = self.stop_continuations,
            "agent.stop kept the run going"
        );
        self.steer(SteerKind::Continued, message.to_owned())?;
        self.history.push(Message::synthetic(message.to_owned()));
        Ok(true)
    }

    /// The gauge is a chars/4 floor, so a prompt can overflow with the
    /// compaction threshold still unmet. Compaction is the only way out and it
    /// is exactly what the gauge would have asked for, so run it and retry.
    /// The counter resets on every successful stream, so a second overflow
    /// means compaction did not help and the error is the honest answer.
    async fn recover_from_overflow(&mut self, err: AgentError) -> Result<TurnOutcome, AgentError> {
        if !self.auto_compact || self.overflow_recoveries >= MAX_OVERFLOW_RECOVERIES {
            error!(error = %err, model = %self.model.id, self.num_turns, "stream_message failed");
            return Err(err);
        }
        self.overflow_recoveries += 1;
        warn!(
            context_size = self.gauge.size(),
            "prompt overflowed below the compaction threshold"
        );
        self.compact_now(CompactReason::Overflow).await?;
        Ok(TurnOutcome::Continue)
    }

    /// The account enforces thinking binding and something before a thinking
    /// block moved: an evicted image, a tool that joined in full. A new frame
    /// never gets here, because it clears the signatures when it is built.
    /// The same body fails the same way every time, so every thinking block
    /// goes, once. That edit is valid on every endpoint and leaves the prefix
    /// append-only from here on. With none left to drop, the error is the
    /// honest answer.
    fn recover_unbound_thinking(&mut self, err: AgentError) -> Result<TurnOutcome, AgentError> {
        let dropped = self.history.strip_thinking();
        if dropped == 0 {
            error!(error = %err, model = %self.model.id, self.num_turns, "stream_message failed");
            return Err(err);
        }
        warn!(session = ?self.session_id, model = %self.model.id, dropped, error = %err, "thinking bound to a moved prefix, dropped it all");
        self.event_tx.send(AgentEvent::Notice {
            text: THINKING_DROPPED.into(),
        })?;
        Ok(TurnOutcome::Continue)
    }

    /// A server that refuses a body refuses it again on every later turn, and
    /// the session is stuck. Each server explains the cause in its own words,
    /// but images are the usual reason (a model that claims vision it lacks,
    /// a format it cannot read, a size limit), and they are the one part of a
    /// request we can drop without breaking it. So we blame images this model
    /// never took, newest first, and retry without them. Only the wire loses
    /// them, history keeps the pixels. Each round blames at least one more
    /// image, so this ends. Once a retry is refused with nothing left to
    /// blame, our guess was wrong, so we take the blame back and show the
    /// real error.
    fn recover_refused_body(&mut self, err: AgentError) -> Result<TurnOutcome, AgentError> {
        let withheld = refuse_sent_images(&self.model, self.history.as_slice());
        if withheld == 0 {
            let restored = forgive_refused_images(&self.model, self.history.as_slice());
            error!(error = %err, model = %self.model.id, self.num_turns, restored, "stream_message failed");
            return Err(err);
        }
        warn!(session = ?self.session_id, model = %self.model.id, withheld, error = %err, "server refused a request with images, retrying without them");
        self.event_tx.send(AgentEvent::Notice {
            text: format!("{IMAGES_WITHHELD} {}", err.user_message()),
        })?;
        Ok(TurnOutcome::Continue)
    }

    async fn wait_for_reauth(&mut self, err: AgentError) -> Result<TurnOutcome, AgentError> {
        if self.reauth_attempts >= MAX_REAUTH_ATTEMPTS {
            error!(error = %err, attempts = self.reauth_attempts, "max re-auth attempts reached");
            return Err(err);
        }
        let Some(rx) = self.user_response_rx.as_ref().filter(|_| self.reauth) else {
            error!(error = %err, model = %self.model.id, self.num_turns, "stream_message failed");
            return Err(err);
        };
        self.reauth_attempts += 1;
        warn!(error = %err, attempt = self.reauth_attempts, "auth error, waiting for re-authentication");
        self.event_tx.send(AgentEvent::AuthRequired)?;
        let mut rx = rx.lock().await;
        match self.cancel.race(rx.recv()).await {
            // The retry re-enters `run_loop`, whose `sync_model` adopts a
            // provider rebuilt after the editor saved, so fresh credentials land here
            // without the provider having to refresh itself.
            Ok(Some(_)) => Ok(TurnOutcome::Continue),
            _ => Err(AgentError::Cancelled),
        }
    }

    fn emit_turn_complete(&self, response: &StreamResponse) -> Result<(), AgentError> {
        self.event_tx
            .send(AgentEvent::TurnComplete(Box::new(TurnCompleteEvent {
                message: response.message.clone(),
                usage: response.usage,
                model: self.model.id.clone(),
                provider: Arc::clone(&self.model.provider),
                context_size: Some(self.gauge.size()),
                context_window: self.model.context_window,
            })))
    }

    fn emit_done(&self, reason: DoneReason) -> Result<(), AgentError> {
        info!(
            self.num_turns,
            %reason,
            "agent run completed"
        );
        self.event_tx.send(AgentEvent::Done {
            usage: TokenUsage::default(),
            context_size: self.gauge.size(),
            context_window: self.model.context_window,
            num_turns: self.num_turns,
            reason,
        })
    }

    /// The turn came back without text, so [`Message::empty_marker`] takes its
    /// place in history. Returns true when the model was nudged to try again.
    fn recover_stalled_turn(&mut self) -> Result<bool, AgentError> {
        let nudges = self.history.recent_nudges();
        let nudge = !self.moved_last_round
            && nudges < MAX_NUDGES
            && self.history.has_recent_tool_results(RECENT_TOOL_WINDOW);
        self.history.push(Message::empty_marker());
        if !nudge {
            return Ok(false);
        }

        warn!(
            nudges = nudges + 1,
            "empty response after tool calls, nudging model to continue"
        );
        self.event_tx.send(AgentEvent::Nudge)?;
        self.history.push(Message::synthetic(NUDGE_PROMPT.into()));
        Ok(true)
    }

    /// Fails closed: the filter is the frame's, and without one no tool may
    /// run under some other set. `true` when a call moved to the background.
    async fn process_tool_calls(&mut self, response: StreamResponse) -> Result<bool, AgentError> {
        let filter = self
            .history
            .live_frame()
            .map(|live| Arc::clone(live.tools.filter()))
            .ok_or_else(no_frame)?;
        let ctx = self.tool_context(filter);
        tool_dispatch::process_tool_calls(
            response,
            &mut self.recent_calls,
            self.history,
            &self.event_tx,
            &ctx,
        )
        .await
    }

    fn tool_context(&self, tool_filter: Arc<ToolFilter>) -> ToolContext {
        ToolContext {
            provider: Arc::clone(&self.provider),
            model: Arc::clone(&self.model),
            event_tx: self.event_tx.clone(),
            mode: self.mode.clone(),
            session_id: self.session_id.clone(),
            background_for: self.background_for.clone(),
            task_id: self.task_id.clone(),
            context_size: self.gauge.size(),
            tool_use_id: None,
            user_response_rx: self.user_response_rx.clone(),
            reauth: self.reauth,
            loaded_instructions: self.loaded_instructions.clone(),
            instruction_files: self.instruction_files.clone(),
            call_instructions: CallInstructions::default(),
            call: None,
            mailbox: self.mailbox.clone(),
            cancel: self.cancel.clone(),
            deadline: Deadline::default(),
            config: self.config.clone(),
            tool_filter,
            tool_output_lines: self.tool_output_lines,
            output_mode: ToolOutputMode::Compact,
            permissions: Arc::clone(&self.permissions),
            timeouts: self.timeouts,
            file_access: Arc::clone(&self.file_access),
            prompt_slots: Arc::clone(&self.prompt_slots),
            opts: self.opts,
            subagent_cancels: Arc::clone(&self.subagent_cancels),
            registry: Arc::clone(&self.registry),
            audience: self.audience,
            local_tools: Arc::clone(&self.local_tools),
            live_sink: None,
            model_policy: Arc::clone(&self.model_policy),
        }
    }

    /// The threshold gate, and the landing spot of a plugin's compaction
    /// request. A landing compaction leaves the continuation message the
    /// model answers next.
    async fn try_auto_compact(&mut self) -> Result<(), AgentError> {
        let pending = self.mailbox.as_ref().and_then(|m| m.take_compact());
        if let Some(request) = pending
            && self
                .run_compaction(CompactReason::Requested, request.instructions.as_deref())
                .await?
        {
            return Ok(());
        }
        let context_size = self.gauge.size();
        if !self.auto_compact
            || !compaction::is_overflow(u64::from(context_size), &self.model, &self.config)
        {
            return Ok(());
        }
        info!(context_size, "auto-compacting");
        self.compact_now(CompactReason::Auto).await
    }

    /// A compaction the user or the model asked for, whatever the context
    /// size; true when one landed. A layer may skip it, since unlike the
    /// overflow guard nothing here has to happen before this very request.
    async fn run_compaction(
        &mut self,
        reason: CompactReason,
        instructions: Option<&str>,
    ) -> Result<bool, AgentError> {
        let CompactionPlan::Proceed(steer) =
            compaction::steer_compaction(&self.hooks(), &self.config, reason, instructions, false)
                .await
        else {
            return Ok(false);
        };
        self.do_compact(steer).await?;
        Ok(true)
    }

    /// A layer may skip an automatic compaction to wait for a better moment,
    /// but only until the provider itself refuses the prompt. A defer skips
    /// one ask and hands the model a nudge; the next gate compacts.
    async fn compact_now(&mut self, reason: CompactReason) -> Result<(), AgentError> {
        // A defer needs room for the turn that saves before it, or the next
        // request would overflow instead of landing the compaction.
        let can_defer = reason == CompactReason::Auto
            && !self.gauge.defer_used()
            && u64::from(self.gauge.size()) + u64::from(min_output(&self.model))
                <= u64::from(self.model.context_window);
        let plan =
            compaction::steer_compaction(&self.hooks(), &self.config, reason, None, can_defer)
                .await;
        match plan {
            CompactionPlan::Skipped => Ok(()),
            CompactionPlan::Deferred(text) => {
                self.gauge.mark_deferred();
                self.defer_pins = self.carry_from < self.history.len();
                self.steer(SteerKind::CompactDeferred, text.clone())?;
                let nudge = Message::synthetic(text);
                self.gauge.append(from_ref(&nudge));
                self.history.push(nudge);
                Ok(())
            }
            CompactionPlan::Proceed(steer) => {
                self.event_tx.send(AgentEvent::AutoCompacting {
                    context_size: self.gauge.size(),
                    context_window: self.model.context_window,
                })?;
                self.do_compact(steer).await
            }
        }
    }

    async fn do_compact(&mut self, steer: CompactSteer) -> Result<(), AgentError> {
        // Compaction replaces the whole transcript, so input no turn has
        // answered yet would be summarized away before the model ever saw it,
        // images and all. `carry_from` is where that input starts: the run's
        // own prompt, plus anything queued in since the last turn ended.
        let mut carry_len = self.history.len().saturating_sub(self.carry_from);
        // `compaction_keep_recent` extends the carry backward by a token
        // budget, so the newest exchange survives word for word instead of
        // being summarized away. Walk back only to a turn boundary (a user
        // message or an assistant message without tool results after it), so
        // the carried tail never starts inside a tool result chain.
        if let Some(budget) = self.config.compaction_keep_recent.filter(|b| *b > 0) {
            let mut used: u64 = 0;
            let mut idx = self.carry_from;
            while idx > 0 {
                let msg = &self.history.as_slice()[idx - 1];
                let cost = u64::from(providers::estimate_message_tokens(from_ref(msg)));
                used += cost;
                idx -= 1;
                // A user message is a turn boundary: the carry now holds a
                // whole turn. Past the budget, stop only at a clean cut,
                // never inside a tool result chain.
                if msg.role == Role::User {
                    break;
                }
                if used > u64::from(budget) {
                    let next_is_result = idx > 0
                        && self.history.as_slice()[idx - 1]
                            .content
                            .iter()
                            .any(|b| matches!(b, ContentBlock::ToolResult { .. }));
                    if !next_is_result {
                        break;
                    }
                }
            }
            carry_len = self.history.len().saturating_sub(idx);
        }
        let context_size_before = self.gauge.size();
        // Asked for before the transcript goes, while a cancel can still end
        // the run with nothing changed. Past the summary the frame is gone,
        // and a run stopping there would leave the gauge at the old size.
        let build = (self.context)(&self.model);
        let next = self
            .cancel
            .race(build)
            .await
            .map_err(|_| AgentError::Cancelled)?;
        let (compact_provider, compact_model) = resolve_compaction_model(
            &self.provider,
            &self.model,
            self.timeouts,
            &self.model_policy,
        )
        .await;
        // Built from the fields, not `self.hooks()`, which would borrow all of
        // `self` while `history` is lent out mutably.
        let hooks = AgentHooks {
            registry: &self.registry,
            session_id: self.session_id.as_ref(),
            task_id: self.task_id.as_deref(),
            model: &self.model,
            cancel: &self.cancel,
            context_size: context_size_before,
        };
        let Compacted {
            summary,
            duration,
            carried,
        } = compaction::compact_history(
            &*compact_provider,
            &compact_model,
            self.history,
            &self.event_tx,
            &hooks,
            &self.config,
            steer.instructions.as_deref(),
            carry_len,
            self.timeouts.retry,
        )
        .await?;
        let carry_from = self.history.len() - carried;
        self.rollback_len = carry_from;
        self.carry_from = carry_from;
        self.defer_pins = false;
        // The old prefix has nothing worth keeping now, so the new prompt picks
        // up every fact told since.
        self.prompt_facts.clone_from(&next.facts);
        fit_frame(self.history, next, &self.model);
        // An unanswered prompt says what to do next better than the generic
        // nudge, so it stands in for it. A layer's own words still go in.
        if let Some(text) = &steer.continue_text {
            self.steer(SteerKind::CompactContinued, text.clone())?;
        }
        if carried == 0 {
            self.history
                .push(Message::synthetic(compaction::continue_message(
                    steer.continue_text.as_deref(),
                )));
        } else if let Some(text) = steer.continue_text {
            self.history.push(Message::synthetic(text));
        }
        // The measurement the gauge holds describes the transcript that was
        // just summarized away, so what is left is all it may count.
        if let Some((system, tools)) = self.history.request_prefix() {
            self.gauge.reset(self.history.as_slice(), system, tools);
        }
        let context_size_after = self.gauge.size();
        self.event_tx.send(AgentEvent::CompactionDone {
            context_size_before,
            context_size_after,
            context_window: self.model.context_window,
            summary,
            duration_ms: duration.as_millis() as u64,
        })
    }

    async fn handle_queued_command(&mut self) -> Result<bool, AgentError> {
        let Some(ref source) = self.interrupt_source else {
            return Ok(false);
        };
        let Some(cmd) = source.poll() else {
            return Ok(false);
        };
        // True only when something new landed for the model. Going on without
        // it would send the finished answer back as the last message.
        match cmd {
            // The burst lands as consecutive user messages, so one request
            // carries all of it.
            ExtractedCommand::Interrupt(inputs) => {
                let mut kept_any = false;
                let last = inputs.len().saturating_sub(1);
                for (index, input) in inputs.into_iter().enumerate() {
                    self.event_tx.send(AgentEvent::QueueItemConsumed {
                        text: input.message.clone(),
                        images: input.images.clone(),
                    })?;
                    let kept = self
                        .filter_user_message(&input.message, input.images.len(), input.source)
                        .await?;
                    let message = kept.map(|text| {
                        self.history.offer_title_source(&input.message, &text);
                        interrupt_message(text, input.images, input.source)
                    });
                    if message.is_some() {
                        self.mode = input.mode;
                        // The user spoke, so `agent.stop` gets its full
                        // allowance back.
                        self.stop_continuations = 0;
                        kept_any = true;
                    }
                    // Each prompt is drawn as it is consumed, so a note
                    // drained earlier would show up between them.
                    self.land_input(input.preamble, message, index == last)?;
                }
                Ok(kept_any)
            }
            ExtractedCommand::Compact {
                instructions,
                reason,
            } => self.run_compaction(reason, instructions.as_deref()).await,
        }
    }
}

fn no_frame() -> AgentError {
    AgentError::Config {
        message: NO_FRAME.into(),
    }
}

fn interrupt_message(message: String, images: Vec<ImageSource>, source: InputSource) -> Message {
    let (tag, note) = match Cutter::of(source) {
        Cutter::Parent => (PARENT_INTERRUPT_TAG, PARENT_INTERRUPT_NOTE),
        Cutter::User => (USER_INTERRUPT_TAG, USER_INTERRUPT_NOTE),
    };
    let wrapped = format!("<{tag}>\n{note}\n\n{message}\n</{tag}>");
    Message {
        display_text: Some(if message.is_empty() && !images.is_empty() {
            IMAGE_PLACEHOLDER.into()
        } else {
            message
        }),
        ..Message::user_with_images(wrapped, images)
    }
}
