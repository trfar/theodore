//! SDK streaming mode: `project --print --input-format stream-json`.
//!
//! Wire protocol matches the SDK interface so tools like Conductor, Windsurf, and custom
//! orchestrators work without adaptation.
//!
//! Per-message wire ids (`uuid`, assistant `message.id`) use `uuid::Uuid::now_v7()` to emit the
//! hyphenated-hex UUIDv7 shape that SDK consumers expect, rather than project's base58
//! `ProjectId` canonical form.

use std::collections::HashMap;
use std::mem;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use color_eyre::Result;
use color_eyre::eyre::{Context, eyre};
use agent::headless::{self, BackgroundMode, InteractiveHandle, InteractiveParams};
use agent::permissions::{PermissionAnswer, PluginRuleStore, TaggedAnswer};
use agent::prompt::ResolvedPrompts;
use agent::session::Resumed;

use agent::{
    AgentConfig, AgentEvent, AgentInput, AgentMode, DoneReason, Envelope, InputSource,
    PermissionsConfig, SessionEndReason, SessionEvents, SteerKind,
};
use config::{ModelPolicy, TheodoreConfig, SessionDefaults};
use lua::session_snapshot::{HeadlessMeta, HeadlessSnapshot, MODE_BUILD, MODE_PLAN};
use providers::model::Model;
use providers::{ImageSource, StopReason, Timeouts, TokenUsage};
use storage::id::SessionRef;
use storage::sessions::SessionClaim;
use storage::stdin;
use serde::Serialize;
use serde_json::Value;
use tokio::io::{AsyncWriteExt, stdout};
use tokio::sync::mpsc::{UnboundedSender, unbounded_channel};
use tokio::task::JoinHandle;
use tracing::warn;

use crate::cli::Cli;
use crate::cp_events::{self, CpEvent};
use crate::interrupt::Interrupt;
use crate::subagent_tasks::{SubagentTasks, TaskMessage};

/// An accepted observation's line, such as a background result. It goes out
/// live only, since the SDK has no history replay.
pub(crate) const NOTICE_SUBTYPE: &str = "notice";
const RESULT_SUCCESS: &str = "success";
const RESULT_ERROR_DURING_EXECUTION: &str = "error_during_execution";
const TOOL_NAME_MAP: &[(&str, &str)] = &[
    ("bash", "Bash"),
    ("read", "Read"),
    ("edit", "Edit"),
    ("write", "Write"),
    ("grep", "Grep"),
    ("glob", "Glob"),
    ("todo_write", "TodoWrite"),
    ("webfetch", "WebFetch"),
    ("websearch", "WebSearch"),
    ("task", "Task"),
    ("multiedit", "MultiEdit"),
    ("code_execution", "CodeExecution"),
    ("index", "Index"),
    ("memory", "Memory"),
    ("question", "Question"),
    ("skill", "Skill"),
];

/// Emits a hyphenated-hex UUIDv7 string for SDK wire ids
/// (message.id, assistant message.id).
#[allow(clippy::disallowed_methods)]
fn wire_uuid() -> String {
    uuid::Uuid::now_v7().to_string()
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum PermissionMode {
    Default,
    AcceptEdits,
    Plan,
    BypassPermissions,
}

impl PermissionMode {
    fn resolve(flag: Option<&str>, yolo: bool) -> Self {
        match flag {
            Some(s) => Self::parse(s).unwrap_or_else(|| {
                eprintln!("warning: unknown permission mode '{s}', using default");
                Self::Default
            }),
            None if yolo => Self::BypassPermissions,
            None => Self::Default,
        }
    }

    fn parse(s: &str) -> Option<Self> {
        match s {
            "default" => Some(Self::Default),
            "acceptEdits" => Some(Self::AcceptEdits),
            "plan" => Some(Self::Plan),
            "bypassPermissions" => Some(Self::BypassPermissions),
            _ => None,
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::AcceptEdits => "acceptEdits",
            Self::Plan => "plan",
            Self::BypassPermissions => "bypassPermissions",
        }
    }

    fn agent_mode(self, cwd: &Path) -> AgentMode {
        match self {
            Self::Plan => AgentMode::Plan(cwd.join("plan.md")),
            _ => AgentMode::Build,
        }
    }
}

#[derive(Serialize)]
struct WireMessage {
    #[serde(flatten)]
    inner: WireInner,
    session_id: SessionRef,
    uuid: String,
}

#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum WireInner {
    System(SystemPayload),
    Assistant(AssistantPayload),
    User(UserPayload),
    Result(ResultPayload),
    StreamEvent(StreamEventPayload),
    ControlResponse(ControlResponsePayload),
    ControlRequest(ControlRequestPayload),
}

#[derive(Serialize)]
struct SystemPayload {
    subtype: &'static str,
    #[serde(flatten)]
    extra: Value,
}

#[derive(Serialize)]
struct AssistantPayload {
    message: AssistantMessage,
    #[serde(skip_serializing_if = "Option::is_none")]
    parent_tool_use_id: Option<String>,
}

#[derive(Serialize)]
struct AssistantMessage {
    id: String,
    model: String,
    role: &'static str,
    content: Value,
    stop_reason: Option<StopReason>,
    usage: TokenUsage,
}

#[derive(Serialize)]
struct UserPayload {
    message: UserMessage,
    #[serde(skip_serializing_if = "Option::is_none")]
    parent_tool_use_id: Option<String>,
}

#[derive(Serialize)]
struct UserMessage {
    role: &'static str,
    content: Value,
}

#[derive(Serialize)]
struct ResultPayload {
    subtype: &'static str,
    is_error: bool,
    duration_ms: u128,
    duration_api_ms: u128,
    num_turns: u32,
    result: String,
    usage: TokenUsage,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    permission_denials: Vec<Value>,
}

#[derive(Serialize)]
struct StreamEventPayload {
    event: Value,
}

#[derive(Serialize)]
struct ControlResponsePayload {
    response: ControlResponseInner,
}

#[derive(Serialize)]
struct ControlResponseInner {
    subtype: &'static str,
    request_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    response: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
}

#[derive(Serialize)]
struct ControlRequestPayload {
    request_id: String,
    request: ControlRequestInner,
}

#[derive(Serialize)]
struct ControlRequestInner {
    subtype: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    input: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_use_id: Option<String>,
}

#[derive(serde::Deserialize)]
struct InboundMessage {
    #[serde(rename = "type")]
    msg_type: String,
    #[serde(flatten)]
    payload: Value,
}

#[derive(serde::Deserialize)]
struct InboundUser {
    message: InboundUserMessage,
}

#[derive(serde::Deserialize)]
struct InboundUserMessage {
    content: Value,
}

#[derive(serde::Deserialize)]
struct InboundControlRequest {
    request_id: String,
    request: InboundControlRequestInner,
}

#[derive(serde::Deserialize)]
struct InboundControlRequestInner {
    subtype: String,
    #[serde(flatten)]
    extra: Value,
}

#[derive(serde::Deserialize)]
struct InboundControlResponse {
    response: Value,
}

#[derive(serde::Deserialize)]
struct InboundControlCancelRequest {
    request_id: String,
}

// StreamSynth owns all stream state. Each method returns every wire
// event the transition needs (closing the old block, opening a new message, ...)
// so callers never have to track block lifecycle themselves.

#[derive(Clone, Copy, PartialEq)]
enum BlockKind {
    Text,
    Thinking,
}

struct StreamSynth {
    block_index: i32,
    started: bool,
    current_block: Option<BlockKind>,
}

impl StreamSynth {
    fn new() -> Self {
        Self {
            block_index: -1,
            started: false,
            current_block: None,
        }
    }

    fn reset(&mut self) {
        *self = Self::new();
    }

    fn text_delta(&mut self, model: &str, text: &str) -> Vec<Value> {
        let mut events = self.ensure_block(model, BlockKind::Text);
        events.push(serde_json::json!({
            "type": "content_block_delta",
            "index": self.block_index,
            "delta": {"type": "text_delta", "text": text}
        }));
        events
    }

    fn thinking_delta(&mut self, model: &str, text: &str) -> Vec<Value> {
        let mut events = self.ensure_block(model, BlockKind::Thinking);
        events.push(serde_json::json!({
            "type": "content_block_delta",
            "index": self.block_index,
            "delta": {"type": "thinking_delta", "thinking": text}
        }));
        events
    }

    fn tool_use(&mut self, model: &str, id: &str, name: &str, input_json: &str) -> Vec<Value> {
        let mut events = self.ensure_started(model);
        events.extend(self.close_block());
        self.block_index += 1;
        events.push(serde_json::json!({
            "type": "content_block_start",
            "index": self.block_index,
            "content_block": {"type": "tool_use", "id": id, "name": name, "input": {}}
        }));
        events.push(serde_json::json!({
            "type": "content_block_delta",
            "index": self.block_index,
            "delta": {"type": "input_json_delta", "partial_json": input_json}
        }));
        events.push(self.block_stop());
        events
    }

    fn finish_message(&mut self, usage: &TokenUsage) -> Vec<Value> {
        if !self.started {
            return Vec::new();
        }
        let mut events: Vec<Value> = self.close_block().into_iter().collect();
        events.push(serde_json::json!({
            "type": "message_delta",
            "delta": {"stop_reason": null},
            "usage": {"output_tokens": usage.output}
        }));
        events.push(serde_json::json!({"type": "message_stop"}));
        self.reset();
        events
    }

    fn ensure_started(&mut self, model: &str) -> Vec<Value> {
        if self.started {
            return Vec::new();
        }
        self.started = true;
        vec![serde_json::json!({
            "type": "message_start",
            "message": {
                "id": wire_uuid(),
                "type": "message",
                "role": "assistant",
                "content": [],
                "model": model,
                "stop_reason": null,
                "usage": {"input_tokens": 0, "output_tokens": 0}
            }
        })]
    }

    fn ensure_block(&mut self, model: &str, kind: BlockKind) -> Vec<Value> {
        let mut events = self.ensure_started(model);
        if self.current_block == Some(kind) {
            return events;
        }
        events.extend(self.close_block());
        self.block_index += 1;
        self.current_block = Some(kind);
        let content_block = match kind {
            BlockKind::Text => serde_json::json!({"type": "text", "text": ""}),
            BlockKind::Thinking => serde_json::json!({"type": "thinking", "thinking": ""}),
        };
        events.push(serde_json::json!({
            "type": "content_block_start",
            "index": self.block_index,
            "content_block": content_block
        }));
        events
    }

    fn close_block(&mut self) -> Option<Value> {
        self.current_block.take().map(|_| self.block_stop())
    }

    fn block_stop(&self) -> Value {
        serde_json::json!({
            "type": "content_block_stop",
            "index": self.block_index,
        })
    }
}

fn project_to_sdk_tool_name(name: &str) -> &str {
    TOOL_NAME_MAP
        .iter()
        .find(|(m, _)| *m == name)
        .map(|(_, c)| *c)
        .unwrap_or(name)
}

#[derive(Clone)]
struct SdkWriter {
    session_id: SessionRef,
    out_tx: UnboundedSender<String>,
}

impl SdkWriter {
    fn emit(&self, inner: WireInner) -> Result<()> {
        let msg = WireMessage {
            inner,
            session_id: self.session_id.clone(),
            uuid: wire_uuid(),
        };
        self.out_tx
            .send(serde_json::to_string(&msg)?)
            .map_err(|_| eyre!("stdout writer closed"))
    }

    fn emit_system(&self, subtype: &'static str, extra: Value) -> Result<()> {
        self.emit(WireInner::System(SystemPayload { subtype, extra }))
    }

    fn emit_control_response(
        &self,
        request_id: &str,
        response: Option<Value>,
        error: Option<String>,
    ) -> Result<()> {
        self.emit(WireInner::ControlResponse(ControlResponsePayload {
            response: ControlResponseInner {
                subtype: if error.is_some() { "error" } else { "success" },
                request_id: request_id.into(),
                response,
                error,
            },
        }))
    }
}

pub struct SdkParams {
    pub cli: Cli,
    /// Which session this run continues and writes under, and where. Resolved
    /// by the caller from the same flags every other entry point reads.
    pub resumed: Resumed,
    /// The right to write [`Self::resumed`]'s session, taken when it was
    /// resolved and held for the whole run.
    pub claim: SessionClaim,
    pub model: Model,
    pub config: AgentConfig,
    pub permissions_config: PermissionsConfig,
    pub timeouts: Timeouts,
    pub prompt_slots: ResolvedPrompts,
    pub defaults: SessionDefaults,
    pub model_policy: Arc<ModelPolicy>,
    pub plugin_rules: Arc<PluginRuleStore>,
    /// Plugins loaded here still want turn events, and this is what fires
    /// them the way `project-ui` does.
    pub lua_handle: lua::EventHandle,
    pub theodore_config: TheodoreConfig,
}

/// Routes permission answers between stdin and the agent.
///
/// Owning the outstanding ids *and* their answer channels is the point: an
/// unanswered request parks the agent forever, so a request may only be
/// recorded while a source that could answer it exists.
struct Permissions {
    /// The main agent's channel. A subagent parks on its own, which its ask
    /// carries instead.
    answer_tx: UnboundedSender<String>,
    /// Wire request id to the agent-side ask it stands for and the channel
    /// parked on it. The agent only accepts an answer naming the ask it is
    /// parked on, so the id it asked with has to survive the round trip
    /// through stdin.
    outstanding: HashMap<String, (String, UnboundedSender<String>)>,
    answerable: bool,
}

impl Permissions {
    fn new(answer_tx: UnboundedSender<String>) -> Self {
        Self {
            answer_tx,
            outstanding: HashMap::new(),
            answerable: true,
        }
    }

    fn answer(answer_tx: &UnboundedSender<String>, ask_id: &str, answer: PermissionAnswer) {
        let _ = answer_tx.send(TaggedAnswer::new(ask_id, answer).encode());
    }

    fn deny_unanswerable(answer_tx: &UnboundedSender<String>, request_id: &str, ask_id: &str) {
        warn!(%request_id, %ask_id, "denying tool permission: stdin closed");
        Self::answer(answer_tx, ask_id, PermissionAnswer::Deny);
    }

    /// Records an outstanding request against the ask it answers. `false` means
    /// nobody is left to answer it, so it was denied here and must not be put
    /// on the wire.
    fn ask(
        &mut self,
        request_id: String,
        ask_id: String,
        answer_tx: UnboundedSender<String>,
    ) -> bool {
        if !self.answerable {
            Self::deny_unanswerable(&answer_tx, &request_id, &ask_id);
            return false;
        }
        self.outstanding.insert(request_id, (ask_id, answer_tx));
        true
    }

    fn resolve(&mut self, request_id: &str, answer: PermissionAnswer) {
        if let Some((ask_id, answer_tx)) = self.outstanding.remove(request_id) {
            Self::answer(&answer_tx, &ask_id, answer);
        }
    }

    /// Sends a free-text answer for a `QuestionRequest` ask.
    fn answer_text(&mut self, request_id: &str, text: &str) {
        if let Some((ask_id, answer_tx)) = self.outstanding.remove(request_id) {
            let _ = answer_tx.send(format!("{ask_id}\u{1f}Q:{text}"));
        }
    }

    /// No further answers can arrive. Idempotent.
    fn close(&mut self) {
        self.answerable = false;
        for (request_id, (ask_id, answer_tx)) in mem::take(&mut self.outstanding) {
            Self::deny_unanswerable(&answer_tx, &request_id, &ask_id);
        }
    }
}

struct Shared {
    model: Model,
    permission_mode: PermissionMode,
    /// When the turn the next result answers started: the prompt that sent
    /// it, or the first event of a turn nobody prompted. Taken by the result.
    turn_start: Option<Instant>,
    permissions: Permissions,
    /// CP side-channel envelope file (`--cp-events-file`), if requested.
    cp_events: Option<std::path::PathBuf>,
    /// How long a permission request may stay unanswered before it is
    /// denied (`--decision-timeout`); `None` waits indefinitely.
    decision_timeout: Option<Duration>,
}

/// Write one CP envelope event, if a side-channel file was requested.
/// A failed write is logged, never fatal: stdout and the run stay pure.
fn cp_emit(shared: &Shared, event: CpEvent) {
    if let Some(path) = &shared.cp_events
        && let Err(e) = cp_events::append_event(path, &event)
    {
        warn!(path = %path.display(), error = %e, "failed to append CP event");
    }
}

/// Environment variables a CP spoke should have scrubbed before spawning
/// `td`. Advisory only: SDK runs warn on stderr (stdout is the protocol)
/// and continue, since a local provider may legitimately need one.
const SENSITIVE_ENV: &[&str] = &[
    "GH_TOKEN",
    "GITHUB_TOKEN",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "SSH_AUTH_SOCK",
];

fn warn_on_sensitive_env() {
    let present: Vec<&str> = SENSITIVE_ENV
        .iter()
        .copied()
        .filter(|k| std::env::var_os(k).is_some_and(|v| !v.is_empty()))
        .collect();
    if !present.is_empty() {
        eprintln!(
            "warning: sensitive environment present in SDK mode ({}); \
             a Control Plane spoke should scrub these before spawning td",
            present.join(", ")
        );
    }
}

/// Hands back the interrupt it ran under, for the caller to exit with once
/// the plugin host is down.
pub async fn run(params: SdkParams) -> Result<Interrupt> {
    let SdkParams {
        cli,
        resumed,
        claim,
        model,
        config,
        permissions_config,
        timeouts,
        prompt_slots,
        defaults,
        model_policy,
        plugin_rules,
        lua_handle,
        theodore_config,
    } = params;
    cli.warn_ignored_flags();
    warn_on_sensitive_env();
    let decision_timeout = cli.decision_timeout();
    let cp_events_file = cli.cp_events_file.clone();
    let permission_mode = PermissionMode::resolve(cli.permission_mode.as_deref(), cli.yolo);
    let interrupt = Interrupt::install();
    let stop = interrupt.stop();

    let cwd = std::env::current_dir().unwrap_or_else(|_| ".".into());
    let working_dir = cwd.to_string_lossy().into_owned();

    let startup_model = model.clone();
    let (handle, events) = headless::spawn_interactive(InteractiveParams {
        model,
        config,
        permissions_config,
        timeouts,
        prompt_slots: Arc::new(prompt_slots),
        excluded_tools: vec![],
        initial_wd: cwd.clone(),
        resumed,
        claim,
        yolo: permission_mode == PermissionMode::BypassPermissions,
        unattended: false,
        host_prompt: cli.host_prompt(),
        defaults,
        model_policy: Arc::clone(&model_policy),
        plugin_rules,
        theodore_config,
        local_tools: Default::default(),
        background: BackgroundMode::from_wait(cli.background_wait()),
        stop: stop.clone(),
    })
    .await;

    let (out_tx, mut out_rx) = unbounded_channel::<String>();
    let writer_task = tokio::spawn(async move {
        let mut out = stdout();
        while let Some(mut line) = out_rx.recv().await {
            line.push('\n');
            if out.write_all(line.as_bytes()).await.is_err() || out.flush().await.is_err() {
                break;
            }
        }
    });

    let writer = SdkWriter {
        session_id: handle.session_id.clone(),
        out_tx,
    };
    let tools: Vec<&str> = handle
        .tool_names
        .iter()
        .map(|t| project_to_sdk_tool_name(t))
        .collect();
    writer.emit_system(
        "init",
        serde_json::json!({
            "cwd": working_dir,
            "tools": tools,
            "model": startup_model.id,
            "permissionMode": permission_mode.as_str(),
            "apiKeySource": "none",
            "mcp_servers": [],
            "slash_commands": [],
            "output_style": "default",
        }),
    )?;

    let shared = Arc::new(Mutex::new(Shared {
        model: startup_model.clone(),
        permission_mode,
        turn_start: None,
        permissions: Permissions::new(handle.answer_tx.clone()),
        cp_events: cp_events_file,
        decision_timeout,
    }));
    cp_emit(
        &shared.lock().unwrap(),
        CpEvent::running(handle.session_id.to_string()),
    );

    let snapshot = HeadlessSnapshot::default();
    let shared_for_mode = Arc::clone(&shared);
    snapshot.install(
        &lua_handle,
        HeadlessMeta {
            id: handle.session_id.to_string(),
            cwd: working_dir.clone(),
            model: startup_model.spec(),
        },
        // `set_permission_mode` can flip this mid-run, so read it per call.
        move || match shared_for_mode.lock().unwrap().permission_mode {
            PermissionMode::Plan => MODE_PLAN,
            _ => MODE_BUILD,
        },
    );

    let pump = EventPump {
        writer: writer.clone(),
        shared: Arc::clone(&shared),
        include_partial_messages: cli.include_partial_messages,
        synth: StreamSynth::new(),
        tool_inputs: HashMap::new(),
        tasks: SubagentTasks::new(project_to_sdk_tool_name),
        result_text: String::new(),
        reported: TokenUsage::default(),
        run_id: None,
        request_counter: 0,
        lua_handle: lua_handle.clone(),
        session_id: handle.session_id.to_string(),
        snapshot,
    }
    .spawn(events);

    // Read on a blocking thread, so a stop does not wait for the next line.
    while let Ok(next) = stop.race(stdin::read_line()).await {
        let Some(line) = next.context("read stdin")? else {
            break;
        };
        if line.is_empty() {
            continue;
        }

        let msg: InboundMessage = match serde_json::from_str(&line) {
            Ok(msg) => msg,
            Err(e) => {
                eprintln!("warning: ignoring malformed input line: {e}");
                continue;
            }
        };

        match msg.msg_type.as_str() {
            "user" => {
                let Some(user) = parse_or_warn::<InboundUser>(msg.payload, "user message") else {
                    continue;
                };
                let content = user.message.content;
                let prompt = content_text(&content).unwrap_or_else(|| content.to_string());
                let images = content_images(&content);
                let mode = {
                    let mut shared = shared.lock().unwrap();
                    shared.turn_start.get_or_insert_with(Instant::now);
                    shared.permission_mode
                };
                let input = AgentInput::from_defaults(
                    prompt,
                    mode.agent_mode(&cwd),
                    images,
                    defaults,
                    InputSource::Headless,
                );
                if handle.input_tx.send(input.into()).is_err() {
                    break;
                }
            }
            "control_request" => {
                let Some(cr) =
                    parse_or_warn::<InboundControlRequest>(msg.payload, "control_request")
                else {
                    continue;
                };
                handle_control_request(
                    &cr,
                    &writer,
                    &handle,
                    &shared,
                    &startup_model,
                    &model_policy,
                    &cwd,
                )
                .await?;
            }
            "control_response" => {
                let Some(cr) =
                    parse_or_warn::<InboundControlResponse>(msg.payload, "control_response")
                else {
                    continue;
                };
                let data = cr.response;
                if let Some(req_id) = data.get("request_id").and_then(Value::as_str) {
                    if let Some(text) = data.get("text").and_then(Value::as_str) {
                        shared.lock().unwrap().permissions.answer_text(req_id, text);
                    } else if let Some(answers) = data.get("answers").and_then(Value::as_array) {
                        let text = answers.iter().filter_map(|a| a.as_str()).collect::<Vec<_>>().join("\n");
                        shared.lock().unwrap().permissions.answer_text(req_id, &text);
                    } else {
                        let answer = decode_permission_response(&data);
                        shared.lock().unwrap().permissions.resolve(req_id, answer);
                    }
                }
            }
            "control_cancel_request" => {
                let Some(ccr) = parse_or_warn::<InboundControlCancelRequest>(
                    msg.payload,
                    "control_cancel_request",
                ) else {
                    continue;
                };
                shared
                    .lock()
                    .unwrap()
                    .permissions
                    .resolve(&ccr.request_id, PermissionAnswer::Deny);
            }
            other => warn!("unknown inbound message type: {other}"),
        }
    }

    // stdin was the only source of permission answers, so a run still in
    // flight has to stop asking now: an unanswerable request parks the agent,
    // and a parked agent never ends the event stream the pump waits on.
    shared.lock().unwrap().permissions.close();

    let InteractiveHandle {
        input_tx,
        task,
        session_id,
        ..
    } = handle;
    drop(input_tx);
    // Unbounded: the pump ends at the stream marker, which the session
    // emits once it has answered every prompt stdin queued.
    let _reported = pump.await.context("event pump")?;
    let track = headless::await_shutdown(task).await;
    // Reaps session-owned plugin jobs before the writer task ends: an
    // orphan inheriting stdout would keep an orchestrator's read blocked
    // after project exits.
    lua_handle
        .end_sessions([session_id.id()], SessionEndReason::Completed)
        .await;
    // Background work and plugin jobs are stopped by now, so nothing spends
    // any more. Dropping the track saves the full bill, also what no result
    // was left to report.
    drop(track);
    drop(writer);
    let _ = writer_task.await;
    Ok(interrupt)
}

fn parse_or_warn<T: serde::de::DeserializeOwned>(payload: Value, what: &str) -> Option<T> {
    match serde_json::from_value(payload) {
        Ok(v) => Some(v),
        Err(e) => {
            eprintln!("warning: ignoring malformed {what}: {e}");
            None
        }
    }
}

fn content_text(content: &Value) -> Option<String> {
    match content {
        Value::String(s) => Some(s.clone()),
        Value::Array(blocks) => Some(
            blocks
                .iter()
                .filter_map(|b| {
                    (b.get("type").and_then(Value::as_str) == Some("text"))
                        .then(|| b.get("text").and_then(Value::as_str))
                        .flatten()
                })
                .collect::<Vec<_>>()
                .join("\n"),
        ),
        _ => None,
    }
}

// stream-json block shape:
// {"type":"image","source":{"type":"base64","media_type":"image/png","data":"..."}}
// `source` deserializes straight into ImageSource; malformed blocks are skipped.
fn content_images(content: &Value) -> Vec<ImageSource> {
    let Value::Array(blocks) = content else {
        return Vec::new();
    };
    blocks
        .iter()
        .filter(|b| b.get("type").and_then(Value::as_str) == Some("image"))
        .filter_map(|b| serde_json::from_value::<ImageSource>(b.get("source")?.clone()).ok())
        .collect()
}

async fn handle_control_request(
    cr: &InboundControlRequest,
    writer: &SdkWriter,
    handle: &InteractiveHandle,
    shared: &Mutex<Shared>,
    startup_model: &Model,
    model_policy: &ModelPolicy,
    cwd: &Path,
) -> Result<()> {
    let ok = Some(Value::Object(Default::default()));
    match cr.request.subtype.as_str() {
        "initialize" => {
            if let Some(extra) = cr.request.extra.as_object()
                && (extra.contains_key("hooks") || extra.contains_key("agents"))
            {
                eprintln!("note: hooks/agents payloads are ignored");
            }
            writer.emit_control_response(
                &cr.request_id,
                Some(serde_json::json!({"commands": []})),
                None,
            )
        }
        "interrupt" => {
            let _ = handle.cancel_tx.send(());
            writer.emit_control_response(&cr.request_id, ok, None)
        }
        "set_permission_mode" => {
            let mode_str = cr.request.extra.get("mode").and_then(Value::as_str);
            match mode_str.and_then(PermissionMode::parse) {
                Some(mode) => {
                    shared.lock().unwrap().permission_mode = mode;
                    handle.switch_mode(mode.agent_mode(cwd));
                    writer.emit_control_response(&cr.request_id, ok, None)
                }
                None => writer.emit_control_response(
                    &cr.request_id,
                    None,
                    Some(format!(
                        "invalid permission mode: {}",
                        mode_str.unwrap_or("<missing>")
                    )),
                ),
            }
        }
        "set_model" => {
            match resolve_set_model(cr.request.extra.get("model"), startup_model, model_policy)
                .await
            {
                Some(model) => {
                    let _ = handle.model_tx.send(model.clone());
                    shared.lock().unwrap().model = model;
                    writer.emit_control_response(&cr.request_id, ok, None)
                }
                None => writer.emit_control_response(
                    &cr.request_id,
                    None,
                    Some("invalid or disallowed model".into()),
                ),
            }
        }
        "compact" => {
            let guidance = cr.request.extra.get("instructions").and_then(Value::as_str).map(str::to_string);
            let _ = handle.input_tx.send(agent::headless::SessionInput::Compact(guidance));
            writer.emit_control_response(&cr.request_id, ok, None)
        }
        other => writer.emit_control_response(
            &cr.request_id,
            None,
            Some(format!("unsupported: {other}")),
        ),
    }
}

async fn resolve_set_model(
    model_val: Option<&Value>,
    startup_model: &Model,
    model_policy: &ModelPolicy,
) -> Option<Model> {
    match model_val? {
        Value::Null => Some(startup_model.clone()),
        Value::String(model_str) => {
            let spec = resolve_model_spec(model_str);
            Model::from_spec_with_policy(&spec, model_policy)
                .await
                .inspect_err(|e| warn!(model = %spec, error = %e, "ignoring requested model"))
                .ok()
        }
        _ => None,
    }
}

fn resolve_model_spec(model_id: &str) -> String {
    if model_id.contains('/') {
        return model_id.to_string();
    }
    model_id.to_string()
}

fn decode_permission_response(data: &Value) -> PermissionAnswer {
    match data.get("behavior").and_then(Value::as_str) {
        Some("allow") if data.get("updatedPermissions").is_some() => PermissionAnswer::AllowSession,
        Some("allow") => PermissionAnswer::AllowOnce,
        Some("deny") => match data.get("message").and_then(Value::as_str) {
            Some(msg) if !msg.is_empty() => PermissionAnswer::DenyWithGuidance(msg.to_string()),
            _ => PermissionAnswer::Deny,
        },
        _ => PermissionAnswer::Deny,
    }
}

struct EventPump {
    writer: SdkWriter,
    shared: Arc<Mutex<Shared>>,
    include_partial_messages: bool,
    synth: StreamSynth,
    tool_inputs: HashMap<String, (String, Value)>,
    tasks: SubagentTasks,
    result_text: String,
    /// What every result so far reported.
    reported: TokenUsage,
    /// The run the last event belonged to. A new one starts a turn.
    run_id: Option<u64>,
    request_counter: u64,
    lua_handle: lua::EventHandle,
    session_id: String,
    snapshot: HeadlessSnapshot,
}

impl EventPump {
    /// Ends with what its results reported.
    fn spawn(mut self, mut events: SessionEvents) -> JoinHandle<TokenUsage> {
        tokio::spawn(async move {
            while let Some(envelope) = events.next().await {
                // Folded in first, so a plugin handling `TurnEnd` finds the
                // finished totals when it calls `project.session.read()`.
                self.snapshot.observe(&envelope);
                lua::agent_autocmd::dispatch(&self.lua_handle, &self.session_id, &envelope);
                if let Err(e) = self.handle(envelope) {
                    warn!(error = %e, "sdk event pump stopped");
                    break;
                }
            }
            let unended = self.tasks.finish();
            if let Err(e) = self.emit_tasks(unended) {
                warn!(error = %e, "sdk event pump could not end its subagent tasks");
            }
            self.reported
        })
    }

    fn model_id(&self) -> String {
        self.shared.lock().unwrap().model.id.clone()
    }

    fn emit_stream(&self, events: Vec<Value>) -> Result<()> {
        events.into_iter().try_for_each(|event| {
            self.writer
                .emit(WireInner::StreamEvent(StreamEventPayload { event }))
        })
    }

    fn reset_turn(&mut self) {
        self.synth.reset();
        self.tool_inputs.clear();
        self.result_text.clear();
    }

    fn emit_turn_result(
        &mut self,
        subtype: &'static str,
        result: String,
        num_turns: u32,
        totals: TokenUsage,
    ) -> Result<()> {
        let duration_ms = self
            .shared
            .lock()
            .unwrap()
            .turn_start
            .take()
            .map_or(0, |start| start.elapsed().as_millis());
        self.reported += totals;
        self.writer.emit(WireInner::Result(ResultPayload {
            subtype,
            is_error: subtype != RESULT_SUCCESS,
            duration_ms,
            duration_api_ms: duration_ms,
            num_turns,
            result,
            usage: totals,
            permission_denials: Vec::new(),
        }))?;
        self.reset_turn();
        Ok(())
    }

    fn handle(&mut self, envelope: Envelope) -> Result<()> {
        let task_messages = self.tasks.observe(&envelope);
        self.emit_tasks(task_messages.before)?;
        self.handle_event(&envelope)?;
        self.emit_tasks(task_messages.after)
    }

    fn emit_tasks(&self, tasks: Vec<TaskMessage>) -> Result<()> {
        tasks.into_iter().try_for_each(|task| {
            self.writer
                .emit_system(task.subtype(), serde_json::to_value(task)?)
        })
    }

    fn handle_event(&mut self, envelope: &Envelope) -> Result<()> {
        // A woken turn has no prompt to time it from.
        if self.run_id.replace(envelope.run_id) != Some(envelope.run_id) {
            self.shared
                .lock()
                .unwrap()
                .turn_start
                .get_or_insert_with(Instant::now);
        }
        let parent_tool_use_id = envelope
            .subagent
            .as_ref()
            .map(|s| s.parent_tool_use_id.clone());

        match &envelope.event {
            AgentEvent::TextDelta { text } => {
                if self.include_partial_messages {
                    let model = self.model_id();
                    let events = self.synth.text_delta(&model, text);
                    self.emit_stream(events)?;
                }
            }
            AgentEvent::ThinkingDelta { text } => {
                if self.include_partial_messages {
                    let model = self.model_id();
                    let events = self.synth.thinking_delta(&model, text);
                    self.emit_stream(events)?;
                }
            }
            AgentEvent::ToolStart(ts) => {
                let name = ts.tool.to_string();
                let input = ts.raw_input.clone().unwrap_or(Value::Null);

                if self.include_partial_messages {
                    let model = self.model_id();
                    let events = self.synth.tool_use(
                        &model,
                        &ts.id,
                        project_to_sdk_tool_name(&name),
                        &serde_json::to_string(&input)?,
                    );
                    self.emit_stream(events)?;
                }
                self.tool_inputs.insert(ts.id.clone(), (name, input));
            }
            AgentEvent::ToolPending { .. }
            | AgentEvent::ToolOutput { .. }
            | AgentEvent::ToolDone(_)
            | AgentEvent::ToolMovable { .. }
            | AgentEvent::ToolParts { .. }
            | AgentEvent::QueueItemConsumed { .. }
            | AgentEvent::QueueDrained
            | AgentEvent::AutoCompacting { .. }
            | AgentEvent::CompactionStarted
            | AgentEvent::CompactionDone { .. }
            | AgentEvent::AuthRequired
            | AgentEvent::AllowedByPlugin { .. }
            | AgentEvent::SubagentHistory { .. }
            | AgentEvent::ToolSnapshot { .. }
            | AgentEvent::ToolHeaderSnapshot { .. }
            | AgentEvent::LiveToolBuf { .. }
            | AgentEvent::Nudge
            | AgentEvent::Notice { .. }
            | AgentEvent::PromptProgress { .. }
            | AgentEvent::StreamClosed => {}
            // A later kept message overwrites this with its own answer, so the
            // reason is the result only when every message was dropped.
            AgentEvent::Steered {
                kind: SteerKind::MessageDropped,
                text,
            } if parent_tool_use_id.is_none() => self.result_text.clone_from(text),
            AgentEvent::Steered { .. } => {}
            AgentEvent::ObservationLine { text, .. } if parent_tool_use_id.is_none() => {
                self.writer
                    .emit_system(NOTICE_SUBTYPE, serde_json::json!({ "text": text }))?;
            }
            AgentEvent::ObservationLine { .. } => {}
            AgentEvent::Retry {
                attempt,
                message,
                delay_ms,
            } => {
                self.writer.emit_system(
                    "api_retry",
                    serde_json::json!({
                        "attempt": attempt,
                        "retry_delay_ms": delay_ms,
                        "error": message,
                    }),
                )?;
            }
            AgentEvent::TurnComplete(tc) => {
                if self.include_partial_messages {
                    let events = self.synth.finish_message(&tc.usage);
                    self.emit_stream(events)?;
                }

                let content_value = serde_json::to_value(&tc.message.content)?;
                if parent_tool_use_id.is_none() {
                    self.result_text = content_text(&content_value).unwrap_or_default();
                }
                self.writer.emit(WireInner::Assistant(AssistantPayload {
                    message: AssistantMessage {
                        id: wire_uuid(),
                        model: tc.model.clone(),
                        role: "assistant",
                        content: map_tool_names_in_content(&content_value),
                        stop_reason: None,
                        usage: tc.usage,
                    },
                    parent_tool_use_id,
                }))?;
            }
            AgentEvent::ToolResultsSubmitted { message } => {
                self.writer.emit(WireInner::User(UserPayload {
                    message: UserMessage {
                        role: "user",
                        content: serde_json::to_value(&message.content)?,
                    },
                    parent_tool_use_id,
                }))?;
            }
            AgentEvent::PermissionRequest { id, tool, .. } => {
                let answer_tx = {
                    let shared = self.shared.lock().unwrap();
                    let answer_tx = match &envelope.subagent {
                        Some(info) => {
                            let Some(answer_tx) = info.answer_tx.clone() else {
                                warn!(
                                    subagent = info.name,
                                    parent_tool_use_id = info.parent_tool_use_id,
                                    tool_use_id = id,
                                    "dropping subagent permission with no answer channel"
                                );
                                return Ok(());
                            };
                            answer_tx
                        }
                        None => shared.permissions.answer_tx.clone(),
                    };
                    if shared.permission_mode == PermissionMode::BypassPermissions {
                        Permissions::answer(&answer_tx, id, PermissionAnswer::AllowSession);
                        return Ok(());
                    }
                    answer_tx
                };

                let (tool_name, input) = self
                    .tool_inputs
                    .get(id)
                    .cloned()
                    .unwrap_or_else(|| (tool.to_string(), Value::Null));

                self.request_counter += 1;
                let req_id = format!("req_{}", self.request_counter);
                if !self.shared.lock().unwrap().permissions.ask(
                    req_id.clone(),
                    id.clone(),
                    answer_tx,
                ) {
                    return Ok(());
                }

                // CP side channel + bounded wait: a request the CP never
                // answers is denied when the timeout fires, not parked on.
                {
                    let shared = self.shared.lock().unwrap();
                    cp_emit(
                        &shared,
                        CpEvent::needs_decision(
                            self.session_id.clone(),
                            req_id.clone(),
                            project_to_sdk_tool_name(&tool_name).to_string(),
                        ),
                    );
                    if let Some(timeout) = shared.decision_timeout {
                        let shared = Arc::clone(&self.shared);
                        let req_id = req_id.clone();
                        tokio::spawn(async move {
                            tokio::time::sleep(timeout).await;
                            let mut shared = shared.lock().unwrap();
                            if shared.permissions.outstanding.contains_key(&req_id) {
                                warn!(%req_id, "decision timeout: denying unanswered permission request");
                                shared.permissions.resolve(&req_id, PermissionAnswer::Deny);
                            }
                        });
                    }
                }

                self.writer
                    .emit(WireInner::ControlRequest(ControlRequestPayload {
                        request_id: req_id,
                        request: ControlRequestInner {
                            subtype: "can_use_tool",
                            tool_name: Some(project_to_sdk_tool_name(&tool_name).into()),
                            input: Some(input),
                            tool_use_id: Some(id.clone()),
                        },
                    }))?;
            }
            AgentEvent::QuestionRequest { id, questions } => {
                let answer_tx = self.shared.lock().unwrap().permissions.answer_tx.clone();
                self.request_counter += 1;
                let req_id = format!("req_{}", self.request_counter);
                if !self.shared.lock().unwrap().permissions.ask(req_id.clone(), id.clone(), answer_tx) {
                    return Ok(());
                }
                {
                    let shared = self.shared.lock().unwrap();
                    cp_emit(&shared, CpEvent::needs_question(self.session_id.clone(), req_id.clone(), questions.clone()));
                    if let Some(timeout) = shared.decision_timeout {
                        let shared = Arc::clone(&self.shared);
                        let req_id = req_id.clone();
                        tokio::spawn(async move {
                            tokio::time::sleep(timeout).await;
                            let mut shared = shared.lock().unwrap();
                            if shared.permissions.outstanding.contains_key(&req_id) {
                                warn!(%req_id, "decision timeout: answering unanswered question");
                                shared.permissions.answer_text(&req_id, "(no answer; timed out)");
                            }
                        });
                    }
                }
                self.writer.emit(WireInner::ControlRequest(ControlRequestPayload {
                    request_id: req_id,
                    request: ControlRequestInner {
                        subtype: "ask_user_question",
                        tool_name: Some("Question".into()),
                        input: Some(serde_json::json!({ "questions": questions })),
                        tool_use_id: Some(id.clone()),
                    },
                }))?;
            }
            AgentEvent::Done {
                usage,
                num_turns,
                reason,
                ..
            } => {
                // An interrupted run leaves a partial answer, a dropped one
                // never ran, so neither is a success.
                let subtype = match reason {
                    DoneReason::Cancelled | DoneReason::Dropped => RESULT_ERROR_DURING_EXECUTION,
                    DoneReason::EndTurn
                    | DoneReason::MaxTokens
                    | DoneReason::MaxTurns
                    | DoneReason::Compact => RESULT_SUCCESS,
                };
                let result = mem::take(&mut self.result_text);
                if subtype == RESULT_SUCCESS {
                    cp_emit(
                        &self.shared.lock().unwrap(),
                        CpEvent::completed(self.session_id.clone(), None),
                    );
                } else {
                    cp_emit(
                        &self.shared.lock().unwrap(),
                        CpEvent::error(self.session_id.clone(), "turn ended with error"),
                    );
                }
                self.emit_turn_result(subtype, result, *num_turns, *usage)?;
            }
            AgentEvent::Error {
                message, usage, ..
            } => {
                cp_emit(
                    &self.shared.lock().unwrap(),
                    CpEvent::error(self.session_id.clone(), message.clone()),
                );
                self.emit_turn_result(RESULT_ERROR_DURING_EXECUTION, message.clone(), 0, *usage)?;
            }
        }
        Ok(())
    }
}

fn map_tool_names_in_content(content: &Value) -> Value {
    match content {
        Value::Array(blocks) => {
            let mapped: Vec<Value> = blocks
                .iter()
                .map(|block| {
                    if block.get("type").and_then(Value::as_str) == Some("tool_use")
                        && let Some(name) = block.get("name").and_then(Value::as_str)
                    {
                        let mut b = block.clone();
                        b["name"] = Value::String(project_to_sdk_tool_name(name).to_string());
                        return b;
                    }
                    block.clone()
                })
                .collect();
            Value::Array(mapped)
        }
        other => other.clone(),
    }
}
