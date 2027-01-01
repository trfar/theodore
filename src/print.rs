//! Non-interactive (headless) mode: `project "prompt" --print`.
//!
//! Wire format follows the SDK shape so existing scripts work
//! unchanged. Keep `PrintResult` fields a strict subset of the SDK's. `StreamJson`
//! is JSONL with the same shape, `Text` prints the raw response only.
//!
//! We adopt new fields when the SDK adds them but never invent our own.
//! Check the SDK docs before changing anything here.

use std::io::{self, Read};
use std::mem;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use clap::ValueEnum;
use color_eyre::Result;
use color_eyre::eyre::{Context, eyre};
use agent::headless::{self, BackgroundMode, InteractiveHandle, InteractiveParams};
use agent::permissions::PluginRuleStore;
use agent::session::Resumed;
use agent::tools::QUESTION_TOOL_NAME;
use agent::{
    AgentConfig, AgentEvent, AgentInput, AgentMode, DoneReason, Envelope, HostPrompt, ImageSource,
    InputSource, PermissionsConfig, SteerKind,
};
use config::{ModelPolicy, TheodoreConfig, SessionDefaults};
use lua::session_snapshot::{HeadlessMeta, HeadlessSnapshot, MODE_BUILD};
use lua::{EventHandle, SessionEndReason};
use providers::TokenUsage;
use providers::model::Model;
use storage::id::SessionRef;
use storage::sessions::SessionClaim;
use serde::Serialize;
use serde_json::Value;

use crate::interrupt::Interrupt;
use crate::sdk_mode::NOTICE_SUBTYPE;
use crate::subagent_tasks::{SubagentTasks, TaskMessage};

const SESSION_LINE_PREFIX: &str = "session: ";

// Fails fast: silently dropping an image the caller explicitly attached
// would be worse than erroring.
fn load_images(paths: &[PathBuf]) -> Result<Vec<ImageSource>> {
    paths
        .iter()
        .map(|path| {
            let media_type = ui::image::media_type_for(path)
                .ok_or_else(|| eyre!("unsupported image type: {}", path.display()))?;
            ui::image::load_file_image(path, media_type)
                .map_err(|e| eyre!("failed to load image: {e}"))
        })
        .collect()
}

#[derive(Clone, ValueEnum)]
pub enum OutputFormat {
    Text,
    Json,
    StreamJson,
}

#[derive(Serialize)]
struct PrintResult {
    #[serde(rename = "type")]
    result_type: &'static str,
    subtype: &'static str,
    is_error: bool,
    duration_ms: u128,
    num_turns: u32,
    result: String,
    stop_reason: Option<DoneReason>,
    session_id: SessionRef,
    usage: TokenUsage,
}

#[derive(Serialize)]
struct InitEvent<'a> {
    #[serde(rename = "type")]
    event_type: &'static str,
    subtype: &'static str,
    cwd: &'a str,
    session_id: &'a SessionRef,
    tools: &'a [String],
    model: &'a str,
}

#[derive(Serialize)]
struct AssistantEvent<'a> {
    #[serde(rename = "type")]
    event_type: &'static str,
    message: AssistantMessage<'a>,
    session_id: &'a SessionRef,
    #[serde(skip_serializing_if = "Option::is_none")]
    parent_tool_use_id: Option<&'a str>,
}

#[derive(Serialize)]
struct AssistantMessage<'a> {
    model: &'a str,
    role: &'static str,
    content: &'a Value,
    usage: &'a TokenUsage,
}

#[derive(Serialize)]
struct UserEvent<'a> {
    #[serde(rename = "type")]
    event_type: &'static str,
    message: UserMessage<'a>,
    session_id: &'a SessionRef,
    #[serde(skip_serializing_if = "Option::is_none")]
    parent_tool_use_id: Option<&'a str>,
}

#[derive(Serialize)]
struct UserMessage<'a> {
    role: &'static str,
    content: &'a Value,
}

/// The wire format has no event for this, so it takes the SDK's shape. Without it
/// a woken turn's assistant messages follow the last turn's with nothing
/// between them that says what woke it.
#[derive(Serialize)]
struct NoticeEvent<'a> {
    #[serde(rename = "type")]
    event_type: &'static str,
    subtype: &'static str,
    text: &'a str,
    session_id: &'a SessionRef,
}

#[derive(Serialize)]
struct TaskEvent<'a> {
    #[serde(rename = "type")]
    event_type: &'static str,
    subtype: &'static str,
    #[serde(flatten)]
    task: TaskMessage,
    session_id: &'a SessionRef,
}

impl<'a> TaskEvent<'a> {
    fn new(task: TaskMessage, session_id: &'a SessionRef) -> Self {
        Self {
            event_type: "system",
            subtype: task.subtype(),
            task,
            session_id,
        }
    }
}

#[derive(Serialize)]
struct RetryEvent<'a> {
    #[serde(rename = "type")]
    event_type: &'static str,
    subtype: &'static str,
    attempt: u32,
    retry_delay_ms: u64,
    error: &'a str,
    session_id: &'a SessionRef,
}

/// What the result reports besides the spend. A turn woken by a background
/// result belongs to the same invocation, so turns add up over every run,
/// and the answer is the last one a run gave. A woken run that says nothing
/// keeps the answer before it.
#[derive(Default)]
struct Totals {
    result_text: String,
    /// The answer of the run still streaming.
    run_text: String,
    is_error: bool,
    num_turns: u32,
    stop_reason: Option<DoneReason>,
}

impl Totals {
    /// `false` once the invocation failed, which ends it.
    fn fold(&mut self, event: &AgentEvent, parent_tool_use_id: Option<&str>) -> bool {
        match event {
            AgentEvent::TextDelta { text } if parent_tool_use_id.is_none() => {
                self.run_text.push_str(text);
            }
            AgentEvent::Steered { .. } => {
                if let Some(reason) = dropped_prompt(event, parent_tool_use_id) {
                    self.is_error = true;
                    self.run_text = reason.to_owned();
                }
            }
            AgentEvent::Done {
                num_turns, reason, ..
            } => {
                self.num_turns += *num_turns;
                self.stop_reason = Some(*reason);
                // A stop cuts the answer short.
                self.is_error |= matches!(reason, DoneReason::Cancelled);
                let run_text = mem::take(&mut self.run_text);
                if !run_text.is_empty() {
                    self.result_text = run_text;
                }
            }
            AgentEvent::Error { message, .. } => {
                self.is_error = true;
                self.result_text = message.clone();
                return false;
            }
            _ => {}
        }
        true
    }
}

enum VerboseOutput {
    StreamJson,
    Json(Vec<Value>),
}

impl VerboseOutput {
    fn emit(&mut self, value: &impl Serialize) -> Result<()> {
        match self {
            Self::StreamJson => println!("{}", serde_json::to_string(value)?),
            Self::Json(events) => events.push(serde_json::to_value(value)?),
        }
        Ok(())
    }

    fn emit_tasks(&mut self, tasks: Vec<TaskMessage>, session_id: &SessionRef) -> Result<()> {
        tasks
            .into_iter()
            .try_for_each(|task| self.emit(&TaskEvent::new(task, session_id)))
    }
}

pub struct PrintParams {
    pub model: Model,
    pub prompt: Option<String>,
    pub image_paths: Vec<PathBuf>,
    pub format: OutputFormat,
    pub verbose: bool,
    pub config: AgentConfig,
    pub permissions_config: PermissionsConfig,
    pub timeouts: providers::Timeouts,
    pub lua_handle: EventHandle,
    pub defaults: SessionDefaults,
    pub model_policy: Arc<ModelPolicy>,
    pub plugin_rules: Arc<PluginRuleStore>,
    pub theodore_config: TheodoreConfig,
    pub host_prompt: HostPrompt,
    /// Which session this run continues and writes under, and where. Resolved
    /// by the caller from the same flags every other entry point reads.
    pub resumed: Resumed,
    /// The right to write [`Self::resumed`]'s session, taken when it was
    /// resolved and held for the whole run.
    pub claim: SessionClaim,
    /// How long to wait for background work once the prompt's run ends.
    /// `None` runs every call blocking instead.
    pub background_wait: Option<Duration>,
}

/// Hands back the interrupt it ran under, for the caller to exit with once
/// the plugin host is down.
pub async fn run(params: PrintParams) -> Result<(Interrupt, bool)> {
    let PrintParams {
        model,
        prompt,
        image_paths,
        format,
        verbose,
        config,
        permissions_config,
        timeouts,
        lua_handle,
        defaults,
        model_policy,
        plugin_rules,
        theodore_config,
        host_prompt,
        resumed,
        claim,
        background_wait,
    } = params;

    let prompt = match prompt {
        Some(p) => p,
        None => {
            let mut buf = String::new();
            io::stdin().read_to_string(&mut buf).context("read stdin")?;
            buf
        }
    };

    let images = load_images(&image_paths)?;
    // After the prompt is read, so a signal still ends a stdin read at once.
    let interrupt = Interrupt::install();

    let prompt_slots = lua_handle
        .collect_prompt_slots(Some(resumed.id.as_str()))
        .await;

    let initial_wd = std::env::current_dir().unwrap_or_else(|_| ".".into());
    let cwd = initial_wd.to_string_lossy().into_owned();

    let (handle, mut events) = headless::spawn_interactive(InteractiveParams {
        model: model.clone(),
        config,
        permissions_config,
        timeouts,
        prompt_slots: Arc::new(prompt_slots),
        excluded_tools: vec![QUESTION_TOOL_NAME],
        initial_wd,
        resumed,
        claim,
        yolo: false,
        unattended: true,
        host_prompt,
        defaults,
        model_policy,
        plugin_rules,
        theodore_config,
        local_tools: Default::default(),
        background: BackgroundMode::from_wait(background_wait),
        stop: interrupt.stop(),
    })
    .await;

    let InteractiveHandle {
        tool_names,
        input_tx,
        session_id,
        task,
        ..
    } = handle;
    // One prompt, then the input ends. A session that never connected has
    // already said why on the event stream.
    let _ = input_tx.send(
        AgentInput::from_defaults(
            prompt,
            AgentMode::Build,
            images,
            defaults,
            InputSource::Headless,
        )
        .into(),
    );
    drop(input_tx);
    let start = Instant::now();

    let mut verbose_out = match format {
        OutputFormat::StreamJson => Some(VerboseOutput::StreamJson),
        _ if verbose => Some(VerboseOutput::Json(Vec::new())),
        _ => None,
    };

    match &mut verbose_out {
        Some(out) => out.emit(&InitEvent {
            event_type: "system",
            subtype: "init",
            cwd: &cwd,
            session_id: &session_id,
            tools: &tool_names,
            model: &model.id,
        })?,
        // Text mode never says which session it wrote, and a later `-r`
        // needs it. On stderr so a pipe reading the answer is unaffected.
        None => eprintln!("{SESSION_LINE_PREFIX}{session_id}"),
    }

    let mut totals = Totals::default();
    // The stream shows Project's own tool names, so a task message does too.
    let mut tasks = SubagentTasks::new(|name| name);

    let snapshot = HeadlessSnapshot::default();
    snapshot.install(
        &lua_handle,
        HeadlessMeta {
            id: session_id.to_string(),
            cwd: cwd.clone(),
            model: model.spec(),
        },
        // `project -p` sends its one prompt in build mode and never switches.
        || MODE_BUILD,
    );

    while let Some(envelope) = events.next().await {
        // Folded in first, so a plugin handling `TurnEnd` finds the finished
        // totals when it calls `project.session.read()`.
        snapshot.observe(&envelope);
        lua::agent_autocmd::dispatch(&lua_handle, &session_id, &envelope);
        let Envelope {
            ref event,
            ref subagent,
            ..
        } = envelope;
        let parent_tool_use_id = subagent.as_ref().map(|s| s.parent_tool_use_id.as_str());

        if !totals.fold(event, parent_tool_use_id) {
            break;
        }
        let task_messages = tasks.observe(&envelope);
        if let Some(out) = &mut verbose_out {
            out.emit_tasks(task_messages.before, &session_id)?;
        }
        match event {
            AgentEvent::TextDelta { .. }
            | AgentEvent::ThinkingDelta { .. }
            | AgentEvent::ToolPending { .. }
            | AgentEvent::ToolStart(_)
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
            | AgentEvent::PermissionRequest { .. }
            | AgentEvent::QuestionRequest { .. }
            | AgentEvent::SubagentHistory { .. }
            | AgentEvent::ToolSnapshot { .. }
            | AgentEvent::ToolHeaderSnapshot { .. }
            | AgentEvent::LiveToolBuf { .. }
            | AgentEvent::Nudge
            | AgentEvent::Notice { .. }
            | AgentEvent::PromptProgress { .. }
            | AgentEvent::StreamClosed
            | AgentEvent::Steered { .. }
            | AgentEvent::Done { .. }
            | AgentEvent::Error { .. } => {}
            AgentEvent::ObservationLine { text, .. } => {
                if let Some(out) = verbose_out
                    .as_mut()
                    .filter(|_| parent_tool_use_id.is_none())
                {
                    out.emit(&NoticeEvent {
                        event_type: "system",
                        subtype: NOTICE_SUBTYPE,
                        text,
                        session_id: &session_id,
                    })?;
                }
            }
            AgentEvent::Retry {
                attempt,
                message,
                delay_ms,
            } => {
                if let Some(out) = &mut verbose_out {
                    out.emit(&RetryEvent {
                        event_type: "system",
                        subtype: "api_retry",
                        attempt: *attempt,
                        retry_delay_ms: *delay_ms,
                        error: message,
                        session_id: &session_id,
                    })?;
                }
            }
            AgentEvent::TurnComplete(tc) => {
                if let Some(out) = &mut verbose_out {
                    let content_value = serde_json::to_value(&tc.message.content)?;
                    out.emit(&AssistantEvent {
                        event_type: "assistant",
                        message: AssistantMessage {
                            model: &tc.model,
                            role: "assistant",
                            content: &content_value,
                            usage: &tc.usage,
                        },
                        session_id: &session_id,
                        parent_tool_use_id,
                    })?;
                }
            }
            AgentEvent::ToolResultsSubmitted { message } => {
                if let Some(out) = &mut verbose_out {
                    let content_value = serde_json::to_value(&message.content)?;
                    out.emit(&UserEvent {
                        event_type: "user",
                        message: UserMessage {
                            role: "user",
                            content: &content_value,
                        },
                        session_id: &session_id,
                        parent_tool_use_id,
                    })?;
                }
            }
        }
        if let Some(out) = &mut verbose_out {
            out.emit_tasks(task_messages.after, &session_id)?;
        }
    }
    let track = headless::await_shutdown(task).await;
    lua_handle
        .end_sessions([session_id.id()], SessionEndReason::Completed)
        .await;
    if let Some(out) = &mut verbose_out {
        out.emit_tasks(tasks.finish(), &session_id)?;
    }
    // Background work and plugin jobs are stopped by now, so nothing spends
    // any more. Dropping the track saves the full bill, also what no turn
    // was left to report.
    drop(track);

    let duration_ms = start.elapsed().as_millis();
    let Totals {
        result_text,
        is_error,
        num_turns,
        stop_reason,
        ..
    } = totals;
    // A stop before the session read the prompt runs nothing at all.
    let is_error = is_error || stop_reason.is_none();

    match format {
        OutputFormat::Text => {
            print!("{result_text}");
        }
        OutputFormat::Json | OutputFormat::StreamJson => {
            let result = PrintResult {
                result_type: "result",
                subtype: if is_error { "error" } else { "success" },
                is_error,
                duration_ms,
                num_turns,
                result: result_text,
                stop_reason,
                session_id,
                usage: TokenUsage::default(),
            };
            match verbose_out {
                Some(VerboseOutput::Json(mut events)) => {
                    events.push(serde_json::to_value(&result)?);
                    println!("{}", serde_json::to_string(&events)?);
                }
                _ => println!("{}", serde_json::to_string(&result)?),
            }
        }
    }

    // The caller exits 1 on a failed run, so the verdict travels with the
    // interrupt instead of being dropped here.
    Ok((interrupt, is_error))
}

/// Nothing reached the model, so the reason is the only answer there is. A
/// script checking the exit status should see that the prompt never ran.
fn dropped_prompt<'a>(event: &'a AgentEvent, parent_tool_use_id: Option<&str>) -> Option<&'a str> {
    match event {
        AgentEvent::Steered {
            kind: SteerKind::MessageDropped,
            text,
        } if parent_tool_use_id.is_none() => Some(text),
        _ => None,
    }
}
