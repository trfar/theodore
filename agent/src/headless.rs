use std::future::Future;
use std::iter;
use std::mem;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use arc_swap::ArcSwap;
use config::{ModelPolicy, TheodoreConfig, SessionDefaults};
use providers::model::Model;
use providers::provider::{self, Provider};
use providers::{Message, RequestOptions, Timeouts, TokenUsage};
use storage::blocking;
use storage::id::SessionRef;
use storage::sessions::SessionClaim;
use serde_json::Value;
use tokio::sync::Mutex;
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};
use tokio::sync::watch;
use tokio::time::sleep_until;
use tokio_util::task::AbortOnDropHandle;
use tracing::{error, warn};

use crate::agent::{self, AgentHooks, CompactReason, HostPrompt, RunContext, RunContextBuilder};
use crate::cancel::{CancelMap, CancelToken, CancelTrigger};
use crate::permissions::{PermissionManager, PluginRuleStore};
use crate::prompt::ResolvedPrompts;
use crate::session::{Resumed, SessionTrack};
use crate::template;
use crate::tools::{
    BackgroundFor, FileAccess, LocalTools, RequestTools, ToolAudience, ToolRegistry,
};
use crate::types::EventSender;
use crate::{
    Agent, AgentConfig, AgentError, AgentEvent, AgentInput, AgentMode, AgentParams, AgentSeed,
    DoneReason, EventStreamGuard, ModelSlot, PermissionsConfig,
    SessionEvents, SessionMailbox, ToolOutputLines, event_stream,
};

const UNREPORTED_HEAD: &str = "background task result(s) never reached the model before";
const UNREPORTED_TAIL: &str = "Tasks still running are stopped, and resuming this session \
     tells the model their results are lost.";
const LAPSED_CAUSE: &str = "--background-timeout ran out";
const STOPPED_CAUSE: &str = "project was interrupted";
const FAILED_CAUSE: &str = "the last run failed";

/// What a session does with tool calls that move off their turn.
#[derive(Clone, Debug)]
pub enum BackgroundMode {
    /// No seed is published, so nothing can move and every call blocks.
    Blocking,
    /// Results ride the next prompt. Closing the session stops the work.
    Detached,
    /// Like [`Self::Detached`], and once the input ends the session stays up
    /// to this long, running a turn for each result that wakes it.
    KeepAlive(Duration),
}

impl BackgroundMode {
    /// `None` is a zero `--background-timeout`: background work is off.
    pub fn from_wait(wait: Option<Duration>) -> Self {
        wait.map_or(Self::Blocking, Self::KeepAlive)
    }

    fn seeded(&self) -> bool {
        !matches!(self, Self::Blocking)
    }
}

/// Registered before the first run, so the receipts a stored session left
/// unsettled come back as lost notices that run reads.
fn open_mailbox(resumed: &Resumed) -> SessionMailbox {
    let mailbox = SessionMailbox::register(resumed.id.id());
    if let Some(session) = &resumed.session {
        mailbox.restore_lost(&session.meta.pending_background, session.messages());
    }
    mailbox
}

/// The registry holds the seed weakly, so the caller keeps it for the
/// session's life. Without one no call can move.
fn publish_seed(
    mailbox: &SessionMailbox,
    background: &BackgroundMode,
    seed: impl FnOnce() -> AgentSeed,
) -> Option<Arc<AgentSeed>> {
    background.seeded().then(|| mailbox.publish_seed(seed()))
}

/// Background work reads the chat's thinking and mode from the seed, and a
/// run's input is the chat's latest word on both.
fn adopt_chat_settings(seed: Option<&AgentSeed>, input: &AgentInput) {
    if let Some(seed) = seed {
        let opts = RequestOptions {
            thinking: input.thinking,
            fast: input.fast,
        };
        seed.set_chat_settings(opts, &input.mode);
    }
}

fn warn_unreported(unreported: usize, cause: &str) {
    warn!(unreported, cause, "background results unreported");
    if unreported > 0 {
        eprintln!("warning: {unreported} {UNREPORTED_HEAD} {cause}. {UNREPORTED_TAIL}");
    }
}

/// Holds a session open once its input ends while background work is out,
/// so each result can still wake the model. One deadline covers the whole
/// wait, so a chain of wakes cannot keep the process up for good.
struct KeepAlive {
    mailbox: SessionMailbox,
    /// `None` when the session ends with its input.
    wait: Option<Duration>,
    deadline: Option<Instant>,
    next: AfterInput,
}

/// What the session does once its input ends.
enum AfterInput {
    End,
    /// Wakes turns under the last run's settings.
    Wake(AgentInput),
    /// Ends, warning about what never reached the model.
    Fail,
}

impl KeepAlive {
    fn new(mailbox: SessionMailbox, background: BackgroundMode) -> Self {
        let wait = match background {
            BackgroundMode::KeepAlive(wait) => Some(wait),
            BackgroundMode::Blocking | BackgroundMode::Detached => None,
        };
        Self {
            mailbox,
            wait,
            deadline: None,
            next: AfterInput::End,
        }
    }

    fn follow(&mut self, input: &AgentInput) {
        if self.wait.is_some() {
            self.next = AfterInput::Wake(woken_input(input));
        }
    }

    /// Nobody is left to retry a run that failed once the input ends, and a
    /// woken turn would most likely fail the same way. A later prompt arms
    /// the keep-alive again.
    fn fail(&mut self) {
        if matches!(self.next, AfterInput::Wake(_)) {
            self.next = AfterInput::Fail;
        }
    }

    /// The host switched after the last run, so a woken turn runs in the
    /// mode it switched to.
    fn switch_mode(&mut self, mode: AgentMode) {
        if let AfterInput::Wake(next) = &mut self.next {
            next.mode = mode;
        }
    }

    /// The notices of the next wake, or `None` once nothing is out and
    /// nothing woke, or the deadline passed.
    async fn wake(&mut self) -> Option<Vec<Message>> {
        let wait = self.wait?;
        let deadline = *self.deadline.get_or_insert_with(|| Instant::now() + wait);
        let mailbox = &self.mailbox;
        // This also counts results that came in but would wake a turn
        // past the deadline: they die with the process all the same.
        let lapsed = || {
            warn_unreported(mailbox.unsettled().len(), LAPSED_CAUSE);
            None
        };
        // Lapsed first: a wake queued during the last turn is ready at once.
        // A deadline already behind us is checked against the clock, since
        // the timer only reports it after a trip through the driver.
        if Instant::now() >= deadline {
            return lapsed();
        }
        tokio::select! {
            biased;
            () = sleep_until(deadline.into()) => lapsed(),
            wake = mailbox.next_wake() => wake,
        }
    }

    /// The next woken turn, or `None` once the session may end. What still
    /// runs at a lapse dies with the process, and the session meta keeps its
    /// receipts.
    async fn next_input(&mut self) -> Option<AgentInput> {
        let mut input = match mem::replace(&mut self.next, AfterInput::End) {
            AfterInput::End => return None,
            AfterInput::Fail => {
                warn_unreported(self.mailbox.unsettled().len(), FAILED_CAUSE);
                return None;
            }
            AfterInput::Wake(input) => input,
        };
        input.preamble = self.wake().await?;
        Some(input)
    }
}

enum Next {
    Prompt(AgentInput),
    Woken(AgentInput),
    /// A `/compact`, with the user's guidance for the summary.
    Compact(Option<String>),
}

impl Next {
    /// Whether the turn still runs, on the model it had, once a switch
    /// failed. A prompt's or compaction's caller has its answer in the
    /// error. Woken notices are already out of the mailbox, so skipping the
    /// turn loses them.
    fn survives_failed_switch(&self) -> bool {
        matches!(self, Self::Woken(_))
    }
}

/// Where an interactive session's turns come from.
struct Inputs {
    host: UnboundedReceiver<SessionInput>,
    modes: UnboundedReceiver<AgentMode>,
    keep_alive: KeepAlive,
    /// Ends the session at once, whatever is still out.
    stop: CancelToken,
}

impl Inputs {
    /// While prompts can come, results ride them and nothing wakes a turn.
    /// Once they end, the keep-alive wakes turns, in the mode the host last
    /// switched to. Every prompt carries the mode current when it was sent,
    /// so the last switch is never older than the last prompt.
    ///
    /// The stop wins over an input that is ready in the same poll, so a
    /// stopped session never takes notices it would not deliver.
    async fn next(&mut self) -> Option<Next> {
        let stop = self.stop.clone();
        let next = async {
            if let Some(asked) = self.host.recv().await {
                return Some(match asked {
                    SessionInput::Prompt(input) => Next::Prompt(input),
                    SessionInput::Compact(guidance) => Next::Compact(guidance),
                });
            }
            if let Some(mode) = iter::from_fn(|| self.modes.try_recv().ok()).last() {
                self.keep_alive.switch_mode(mode);
            }
            self.keep_alive.next_input().await.map(Next::Woken)
        };
        tokio::select! {
            biased;
            () = stop.cancelled() => None,
            next = next => next,
        }
    }

    /// What never reached the model dies with the process once stopped.
    fn warn_if_stopped(&self) {
        if self.stop.is_cancelled() {
            warn_unreported(self.keep_alive.mailbox.unsettled().len(), STOPPED_CAUSE);
        }
    }
}

/// Nobody prompted this turn: the notices it is woken with are all it says.
fn woken_input(like: &AgentInput) -> AgentInput {
    AgentInput {
        message: String::new(),
        mode: like.mode.clone(),
        images: Vec::new(),
        preamble: Vec::new(),
        earlier: Vec::new(),
        thinking: like.thinking,
        fast: like.fast,
        source: like.source,
    }
}

/// Resolve a provider, or report the failure on the event stream and let the
/// caller give up. Every site that reaches a provider comes through here, so a
/// failed connect cannot be silent on one path and loud on another. What giving
/// up means is the caller's call: abandon the session, or skip this turn.
async fn connect(
    model: &mut Model,
    timeouts: Timeouts,
    event_tx: &EventSender,
) -> Option<Arc<dyn Provider>> {
    match provider::from_model_async(model, timeouts).await {
        Ok(p) => Some(Arc::from(p)),
        Err(e) => {
            error!(error = %e, "provider error");
            let _ = event_tx.send(AgentEvent::error(&e, TokenUsage::default()));
            None
        }
    }
}

/// Whether the current model has heard back from its provider's listing.
enum Listing {
    Due,
    Answered,
}

/// What a session task ends with. The track is out of the task whatever
/// teardown does, so it never drops on an executor thread after the caller
/// stopped looking.
#[derive(Default)]
pub struct SessionEnd {
    /// `None` when no provider connected. Drop it once the session's
    /// background work is stopped: that writes what the work spent after the
    /// last turn.
    pub track: Option<SessionTrack>,
}

pub type SessionTask = AbortOnDropHandle<SessionEnd>;

/// Read once at startup. A headless host has no `/cd` and its slots come from
/// the caller, so nothing here changes mid-session.
struct ContextSpec {
    vars: template::Vars,
    instructions: String,
    slots: Arc<ResolvedPrompts>,
    config: AgentConfig,
    excluded_tools: Vec<&'static str>,
    background: bool,
    host_prompt: HostPrompt,
}

impl ContextSpec {
    fn new(
        vars: template::Vars,
        instructions: &agent::Instructions,
        slots: Arc<ResolvedPrompts>,
        config: AgentConfig,
        excluded_tools: Vec<&'static str>,
    ) -> Self {
        Self {
            vars,
            instructions: instructions.text.clone(),
            slots,
            config,
            excluded_tools,
            background: true,
            host_prompt: HostPrompt::default(),
        }
    }

    async fn render(&self, model: &Model) -> RunContext {
        let tools = RequestTools::build_with_background(
            ToolRegistry::global(),
            &self.vars,
            model,
            &self.config,
            &self.excluded_tools,
            self.background,
        )
        .await;
        self.host_prompt
            .context(&self.vars, &self.instructions, &self.slots, model, tools)
    }

    fn builder(self) -> RunContextBuilder {
        let spec = Arc::new(self);
        Arc::new(move |model| {
            let (spec, model) = (Arc::clone(&spec), model.clone());
            Box::pin(async move { spec.render(&model).await })
        })
    }
}

/// Names advertised to SDK clients: the base tools.
fn advertised_tool_names(tools: &Value) -> Vec<String> {
    extract_tool_names(tools)
}

pub struct InteractiveParams {
    pub model: Model,
    pub config: AgentConfig,
    pub permissions_config: PermissionsConfig,
    pub timeouts: Timeouts,
    pub prompt_slots: Arc<ResolvedPrompts>,
    pub excluded_tools: Vec<&'static str>,
    pub initial_wd: PathBuf,
    pub resumed: Resumed,
    /// The right to write [`Self::resumed`]'s session, taken before its
    /// transcript was read, in the dir it was read from.
    pub claim: SessionClaim,
    pub yolo: bool,
    /// Nobody answers permission prompts, so they are denied at once instead
    /// of waiting forever.
    pub unattended: bool,
    pub host_prompt: HostPrompt,
    /// The `always_*` knobs are what a host without toggles puts on every
    /// [`AgentInput`] it sends.
    pub defaults: SessionDefaults,
    pub model_policy: Arc<ModelPolicy>,
    pub plugin_rules: Arc<PluginRuleStore>,
    pub theodore_config: TheodoreConfig,
    /// Host-side overrides that shadow a registered tool's execution while
    /// keeping its advertised schema (e.g. ACP answers `question` via elicitation).
    pub local_tools: LocalTools,
    /// While input is open, results ride the next prompt. Only
    /// [`BackgroundMode::KeepAlive`] wakes the model on its own, and only once
    /// the input has ended.
    pub background: BackgroundMode,
    /// Firing it cancels the run in flight and ends the session without
    /// waiting for background work. Inputs still queued never run.
    pub stop: CancelToken,
}

/// What a host asks of its session. One channel carries both, so they run
/// in the order sent, and what is queued when the input ends still runs
/// unless the session is stopped.
pub enum SessionInput {
    Prompt(AgentInput),
    /// A `/compact` with the user's guidance for the summary, cancelled by
    /// [`InteractiveHandle::cancel_tx`]. It ends in `Done` with
    /// [`DoneReason::Compact`] (an empty transcript too, untouched), `Done`
    /// with [`DoneReason::Cancelled`], or `Error`.
    Compact(Option<String>),
}

impl From<AgentInput> for SessionInput {
    fn from(input: AgentInput) -> Self {
        Self::Prompt(input)
    }
}

pub struct InteractiveHandle {
    pub tool_names: Vec<String>,
    /// Dropping it ends the input.
    pub input_tx: UnboundedSender<SessionInput>,
    pub answer_tx: UnboundedSender<String>,
    pub cancel_tx: watch::Sender<()>,
    pub model_tx: UnboundedSender<Model>,
    /// Send through [`Self::switch_mode`], which also tells background work.
    pub mode_tx: UnboundedSender<AgentMode>,
    pub session_id: SessionRef,
    pub permissions: Arc<PermissionManager>,
    pub task: SessionTask,
}

impl InteractiveHandle {
    /// A switch between prompts reaches background work at once, so a switch
    /// to plan mode blocks its next write, and a turn that work wakes once
    /// the input ended runs in the new mode.
    pub fn switch_mode(&self, mode: AgentMode) {
        if let Some(seed) = AgentSeed::live(self.session_id.id()) {
            seed.set_chat_settings(seed.chat_opts(), &mode);
        }
        let _ = self.mode_tx.send(mode);
    }
}

pub async fn spawn_interactive(params: InteractiveParams) -> (InteractiveHandle, SessionEvents) {
    let vars = template::env_vars();
    let cwd = vars.apply("{cwd}").into_owned();
    let config = params.config.instructions.clone();
    let instructions = blocking(move || agent::load_instructions(&cwd, &config)).await;
    let spec = ContextSpec {
        host_prompt: params.host_prompt,
        background: params.background.seeded(),
        ..ContextSpec::new(
            vars,
            &instructions,
            Arc::clone(&params.prompt_slots),
            params.config.clone(),
            params.excluded_tools,
        )
    };
    let initial = spec.render(&params.model).await;
    let context = spec.builder();

    let tool_names = advertised_tool_names(initial.tools.definitions());

    let (guard, events) = event_stream();
    let base_tx = guard.sender(0);
    let (input_tx, input_rx) = unbounded_channel::<SessionInput>();
    let (answer_tx, answer_rx) = unbounded_channel::<String>();
    let (cancel_tx, cancel_rx) = watch::channel(());
    let (model_tx, mut model_rx) = unbounded_channel::<Model>();
    let (mode_tx, mode_rx) = unbounded_channel::<AgentMode>();

    let session_ref = params.resumed.id.clone();
    let mailbox = open_mailbox(&params.resumed);

    let working_dir = params.initial_wd.to_string_lossy().into_owned();
    let mut permissions_config = params.permissions_config;
    permissions_config.yolo |= params.yolo;
    let permissions = Arc::new(PermissionManager::new(
        permissions_config,
        params.initial_wd,
        params.theodore_config,
        Arc::clone(&params.plugin_rules),
    ));

    let answer_rx = Arc::new(Mutex::new(answer_rx));

    let session_ref_clone = session_ref.clone();
    let task_permissions = Arc::clone(&permissions);
    let task = tokio::spawn(run_session(guard, async move {
        let mut model = params.model;
        let mut provider = connect(&mut model, params.timeouts, &base_tx).await?;
        let mut track = SessionTrack::open(
            params.resumed,
            params.claim,
            mailbox.clone(),
            &working_dir,
        );
        let seed = publish_seed(&mailbox, &params.background, || {
            AgentSeed::new(
                session_ref_clone.clone(),
                Arc::new(ArcSwap::from_pointee(ModelSlot {
                    model: model.clone(),
                    provider: Arc::clone(&provider),
                })),
                params.config.clone(),
                ToolOutputLines::default(),
                Arc::clone(&task_permissions),
                params.timeouts,
                Arc::clone(&params.model_policy),
            )
        });
        let file_access = seed
            .as_ref()
            .map_or_else(FileAccess::fresh, |seed| Arc::clone(&seed.file_access));
        let mut inputs = Inputs {
            host: input_rx,
            modes: mode_rx,
            keep_alive: KeepAlive::new(mailbox.clone(), params.background),
            stop: params.stop.clone(),
        };
        let mut run_id: u64 = 0;
        let mut listing = Listing::Due;

        while let Some(next) = inputs.next().await {
            let (trigger, cancel) = params.stop.child();
            let cancel_task = relay_cancel(&cancel_rx, trigger);

            let event_tx = base_tx.with_run_id(run_id);
            let error_tx = event_tx.clone();

            if let Some(mut new_model) = iter::from_fn(|| model_rx.try_recv().ok())
                .last()
                .filter(|candidate| params.model_policy.allows(&candidate.spec()))
                && new_model.spec() != model.spec()
            {
                match connect(&mut new_model, params.timeouts, &error_tx).await {
                    Some(switched) => {
                        provider = switched;
                        model = new_model;
                        listing = Listing::Due;
                    }
                    None if !next.survives_failed_switch() => {
                        run_id += 1;
                        continue;
                    }
                    None => {}
                }
            }
            if matches!(listing, Listing::Due) {
                listing = Listing::Answered;
            }
            // The host or another session can discover the provider long after
            // our own listing gave up, so every turn reads the registry again.
            provider::refresh_model(&mut model, provider.as_ref());
            // Plugin work started off the seed must run on this turn's model.
            if let Some(seed) = &seed {
                seed.model_slot.store(Arc::new(ModelSlot {
                    model: model.clone(),
                    provider: Arc::clone(&provider),
                }));
            }
            let result = match next {
                Next::Compact(guidance) => {
                    compact_session(
                        &mut track,
                        &provider,
                        &model,
                        event_tx,
                        &context,
                        &cancel,
                        &session_ref_clone,
                        &params.config,
                        params.timeouts,
                        &params.model_policy,
                        guidance.as_deref(),
                    )
                    .await
                }
                Next::Prompt(input) | Next::Woken(input) => {
                    // An ask holds this lock from before its request goes out
                    // until its answer lands, so a free lock means nothing
                    // queued has a taker. A call moved to the background can
                    // still be parked on it after its run ended: then whatever
                    // is queued may be its answer, and the new run must not
                    // wait for it to arrive.
                    if let Ok(mut answers) = answer_rx.try_lock() {
                        while answers.try_recv().is_ok() {}
                    }

                    adopt_chat_settings(seed.as_deref(), &input);
                    inputs.keep_alive.follow(&input);

                    // Outlives `agent` and drops with this arm, so the turn is
                    // on disk before the next input is read, without the loop
                    // body remembering to write it.
                    let mut turn = track.turn(model.spec(), &input);
                    let mut agent = Agent::new(
                        AgentParams {
                            provider: Arc::clone(&provider),
                            model: model.clone(),
                            config: params.config.clone(),
                            tool_output_lines: ToolOutputLines::default(),
                            permissions: Arc::clone(&task_permissions),
                            session_id: Some(session_ref_clone.clone()),
                            background_for: BackgroundFor::None,
                            task_id: None,
                            mailbox: Some(mailbox.clone()),
                            timeouts: params.timeouts,
                            file_access: Arc::clone(&file_access),
                            prompt_slots: Arc::clone(&params.prompt_slots),
                            subagent_cancels: Arc::new(CancelMap::new()),
                            audience: ToolAudience::MAIN,
                            model_policy: Arc::clone(&params.model_policy),
                        },
                        turn.run_params(event_tx, Arc::clone(&context)),
                    )
                    .with_loaded_instructions(
                        instructions.loaded.clone(),
                        instructions.files.clone(),
                    )
                    .with_cancel(cancel)
                    .with_local_tools(Arc::clone(&params.local_tools));
                    if !params.unattended {
                        agent = agent.with_user_response_rx(Arc::clone(&answer_rx));
                    }

                    let result = agent.run(input).await;
                    drop(agent);
                    if result.is_err() {
                        inputs.keep_alive.fail();
                    }
                    result
                }
            };
            cancel_task.abort();
            let _ = cancel_task.await;

            if let Err(ref e) = result {
                error!(error = %e, "agent error");
                let _ = error_tx.send(AgentEvent::error(e, TokenUsage::default()));
            }

            run_id += 1;
        }
        inputs.warn_if_stopped();
        Some(track)
    }));

    (
        InteractiveHandle {
            tool_names,
            input_tx,
            answer_tx,
            cancel_tx,
            model_tx,
            mode_tx,
            session_id: session_ref,
            permissions,
            task: AbortOnDropHandle::new(task),
        },
        events,
    )
}

/// One `/compact` on the session's own model and frame. [`agent::compact`]
/// sends every `Done` it ends with, a cancel's too, which leaves an `Err` to
/// the caller.
#[allow(clippy::too_many_arguments)]
async fn compact_session(
    track: &mut SessionTrack,
    provider: &Arc<dyn Provider>,
    model: &Model,
    event_tx: EventSender,
    context: &RunContextBuilder,
    cancel: &CancelToken,
    session_id: &SessionRef,
    config: &AgentConfig,
    timeouts: Timeouts,
    model_policy: &ModelPolicy,
    guidance: Option<&str>,
) -> Result<DoneReason, AgentError> {
    // A cancelled lookup falls back to the session model, which `compact`
    // never asks once it sees the cancel.
    let (summarizer, summary_model) = cancel
        .race(agent::resolve_compaction_model(
            provider,
            model,
            timeouts,
            model_policy,
        ))
        .await
        .unwrap_or_else(|_| (Arc::clone(provider), model.clone()));
    let mut turn = track.turn_as_before(model.spec());
    let run = turn.run_params(event_tx, Arc::clone(context));
    let hooks = AgentHooks {
        registry: ToolRegistry::global(),
        session_id: Some(session_id),
        task_id: None,
        model,
        cancel,
        context_size: run.gauge.size(),
    };
    agent::compact(
        &*summarizer,
        &summary_model,
        run.history,
        run.gauge,
        context,
        &run.event_tx,
        &hooks,
        config,
        guidance,
        timeouts.retry,
        CompactReason::Manual,
    )
    .await
}

/// Fires the turn's token on the host's next cancel. Whatever is in the
/// channel when a turn starts was sent while none ran, so it is dropped as
/// meant for the turn before. Prompt and cancel ride separate channels, so a
/// cancel sent right after a prompt, before the loop picked that prompt up,
/// is dropped with it.
fn relay_cancel(cancel_rx: &watch::Receiver<()>, trigger: CancelTrigger) -> AbortOnDropHandle<()> {
    let mut cancel_rx = cancel_rx.clone();
    cancel_rx.mark_unchanged();
    AbortOnDropHandle::new(tokio::spawn(async move {
        if cancel_rx.changed().await.is_ok() {
            trigger.cancel();
        }
    }))
}

/// Waits for a session task. The task itself is never bounded: one with
/// work left would drop prompts stdin already queued.
pub async fn await_shutdown(task: SessionTask) -> Option<SessionTrack> {
    task.await.expect("session task panicked").track
}

/// Runs a session body and ends its event stream with it.
async fn run_session(
    guard: EventStreamGuard,
    body: impl Future<Output = Option<SessionTrack>>,
) -> SessionEnd {
    let track = body.await;
    drop(guard);
    SessionEnd { track }
}

fn extract_tool_names(tools: &Value) -> Vec<String> {
    tools
        .as_array()
        .map(|arr| {
            arr.iter()
                .filter_map(|t| t["name"].as_str().map(String::from))
                .collect()
        })
        .unwrap_or_default()
}
