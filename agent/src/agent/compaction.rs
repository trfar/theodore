use std::collections::HashMap;
use std::env;
use std::sync::Arc;
use std::time::{Duration, Instant};

use config::AgentConfig;
use providers::retry::RetryPolicy;
use providers::{
    ContentBlock, ContextGauge, IMAGE_PLACEHOLDER, Message, Model, RequestOptions, Role,
    StreamResponse, TokenUsage,
};
use serde_json::{Value, json};
use tracing::{info, warn};

use super::frame::{RunContextBuilder, fit_frame};
use super::history::{History, remove_orphaned_tool_results, stamp_new, strip_thinking};
use super::hook::{AgentHooks, AgentSlot};
use super::streaming::{StreamError, StreamRequest, min_output, stream_with_retry};
use crate::prompt::COMPACTION_USER;
use crate::tools::hook::Verdict;
use crate::tools::truncate_bytes;
use crate::{
    AgentError, AgentEvent, DoneReason, EventSender, SteerKind, TurnCompleteEvent,
};

const CONTINUE_AFTER_COMPACT: &str = "Continue if you have next steps, or stop and ask for clarification if you are unsure how to proceed. If the summary contains a todo list, restore it with todo_write and keep it updated. If you learned important project context during this session, consider saving it to memory before it's lost.";
const TOOL_RESULT_PLACEHOLDER: &str = "[tool result]";
/// How much of the newest tool output survives a compaction verbatim. This
/// used to be a count, which kept three huge results and threw away thirty
/// cheap ones, so one giant result could sit in the protected tail and blow
/// the window on every retry.
const RECENT_TOOL_RESULT_BUDGET: usize = 64 * 1024;
/// A summary runs to a few thousand tokens. Giving compaction the full turn
/// budget would reserve tens of thousands it cannot use, on the one request
/// already sent under the most context pressure a session ever sees.
const SUMMARY_OUTPUT_BUDGET: u32 = 16_384;
/// Ceiling on everything [`reserved`] holds back, as a share of the window.
///
/// The floor under a reservation is a fixed token count and the buffer can be
/// written as one, so on a small window either can reach the whole context. A
/// reservation that large leaves no usable window at all: every turn reads as
/// an overflow, and compaction cannot get under a threshold of zero, so a
/// llama.cpp server started with `n_ctx 4096` summarized itself before every
/// single turn.
const MAX_RESERVED_PERCENT: u32 = 50;
/// A layer only needs a taste of each result to judge it. Shipping a 40 KB
/// build log to Lua for every result of a long session would cost more than
/// the layer saves. `bytes` still tells the full size.
const PREPARE_TEXT_MAX: usize = 4 * 1024;
/// Overflow pruning and the empty summary retry share this budget.
const MAX_SUMMARY_ATTEMPTS: u32 = 3;

pub(super) const FIELD_SKIP: &str = "skip";
const FIELD_REASON: &str = "reason";
const FIELD_INSTRUCTIONS: &str = "instructions";
pub(super) const FIELD_CONTINUE: &str = "continue";
pub(super) const FIELD_DEFER: &str = "defer";
const FIELD_COLLAPSE: &str = "collapse";

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CompactReason {
    Auto,
    /// The provider already refused the prompt as too long. Compaction is the
    /// only way out, so a layer cannot skip this one.
    Overflow,
    Manual,
    /// A plugin asked through `project.session.request_compact`. Hooks get it as
    /// its own reason so a layer honoring user intent can tell it from a
    /// typed `/compact`.
    Requested,
}

impl CompactReason {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Overflow => "overflow",
            Self::Manual => "manual",
            Self::Requested => "requested",
        }
    }
}

/// Both strings go on top of the configured ones and never replace them, so a
/// plugin cannot quietly drop what the user put in config.
#[derive(Default)]
pub(super) struct CompactSteer {
    /// Already holds the `/compact` request's own words, with the layer's
    /// after them.
    pub instructions: Option<String>,
    pub continue_text: Option<String>,
}

fn join_lines<'a>(parts: impl IntoIterator<Item = Option<&'a str>>) -> Option<String> {
    let joined = parts
        .into_iter()
        .filter_map(normalize)
        .collect::<Vec<_>>()
        .join("\n");
    (!joined.is_empty()).then_some(joined)
}

/// `agent.stop` and `agent.compact.before` both resume the run with it.
pub(super) fn continue_text(value: &Value) -> Option<&str> {
    normalize(value.get(FIELD_CONTINUE).and_then(Value::as_str))
}

/// What a layer settled on for a compaction.
pub(super) enum CompactionPlan {
    /// The compaction is skipped. The gauge stays where it was, so an
    /// automatic one simply asks again before the next turn.
    Skipped,
    /// The layer bought the transcript one turn: the nudge is the model's
    /// next message and the ask after that turn is granted. One defer per
    /// compaction, automatic only, so a layer cannot starve the gauge.
    Deferred(String),
    Proceed(CompactSteer),
}

pub(super) async fn steer_compaction(
    hooks: &AgentHooks<'_>,
    config: &AgentConfig,
    reason: CompactReason,
    request: Option<&str>,
    can_defer: bool,
) -> CompactionPlan {
    let verdict = hooks
        .fire(AgentSlot::CompactBefore, || {
            json!({
                FIELD_REASON: reason.as_str(),
                "context_size": hooks.context_size,
                "usable": usable(hooks.model, config),
                "request_instructions": request,
            })
        })
        .await;
    let (skip, added, continue_with, defer) = match &verdict {
        Verdict::Replaced(value) => (
            value
                .get(FIELD_SKIP)
                .and_then(Value::as_bool)
                .unwrap_or(false),
            value.get(FIELD_INSTRUCTIONS).and_then(Value::as_str),
            continue_text(value),
            normalize(value.get(FIELD_DEFER).and_then(Value::as_str)),
        ),
        Verdict::Denied(why) => {
            info!(reason = %why, "agent.compact.before asked to skip");
            (true, None, None, None)
        }
        Verdict::Unchanged | Verdict::Ask { .. } => (false, None, None, None),
    };
    // A defer is one turn, so it works the same in a task child as in main.
    if can_defer && let Some(nudge) = defer {
        info!("agent.compact.before deferred the compaction");
        return CompactionPlan::Deferred(nudge.to_owned());
    }
    if skip && reason != CompactReason::Overflow {
        info!(
            reason = reason.as_str(),
            "agent.compact.before skipped the compaction"
        );
        return CompactionPlan::Skipped;
    }
    CompactionPlan::Proceed(CompactSteer {
        instructions: join_lines([request, added]),
        continue_text: continue_with.map(str::to_owned),
    })
}

fn percent_of(tokens: u32, percent: u32) -> u32 {
    (u64::from(tokens) * u64::from(percent) / 100) as u32
}

fn normalize(text: Option<&str>) -> Option<&str> {
    text.map(str::trim).filter(|t| !t.is_empty())
}

/// Config instructions steer every compaction, `request` only the one the user
/// asked for with `/compact <guidance>`, so both are kept and neither wins.
fn summary_prompt(config: &AgentConfig, request: Option<&str>) -> String {
    let extras = [
        normalize(config.compaction_instructions.as_deref()),
        normalize(request),
    ]
    .into_iter()
    .flatten()
    .collect::<Vec<_>>()
    .join("\n");
    if extras.is_empty() {
        return COMPACTION_USER.to_string();
    }
    format!("{COMPACTION_USER}\n\nAdditional instructions:\n{extras}")
}

pub(super) fn continue_message(added: Option<&str>) -> String {
    match added {
        Some(extra) => format!("{CONTINUE_AFTER_COMPACT}\n\n{extra}"),
        None => CONTINUE_AFTER_COMPACT.to_string(),
    }
}

pub(super) struct Compacted {
    pub summary: String,
    pub duration: Duration,
    /// How many unanswered messages follow the summary. Context updates are
    /// never among them, see [`History::restart`].
    pub carried: usize,
}

/// Replaces `history` with a summary of itself, retrying on overflow by
/// pruning what it sends, and once on an empty summary.
///
/// The last `carry_len` messages are held out of the summary and re-appended
/// after it, so input no turn has answered yet survives verbatim without ever
/// leaving `history`. Anything less and the mirror would publish a transcript
/// missing that input for the length of the summary request.
#[allow(clippy::too_many_arguments)]
pub(super) async fn compact_history(
    provider: &dyn providers::provider::Provider,
    model: &Model,
    history: &mut History,
    event_tx: &EventSender,
    hooks: &AgentHooks<'_>,
    config: &AgentConfig,
    instructions: Option<&str>,
    carry_len: usize,
    retry: RetryPolicy,
) -> Result<Compacted, AgentError> {
    let compact_start = Instant::now();
    event_tx.send(AgentEvent::CompactionStarted)?;
    let summarized = history.len().saturating_sub(carry_len);
    let mut compaction_history: Vec<Message> = history.as_slice()[..summarized].to_vec();
    remove_orphaned_tool_results(&mut compaction_history);
    strip_images(&mut compaction_history);
    strip_thinking(&mut compaction_history);
    prepare_collapse(hooks, &mut compaction_history, RECENT_TOOL_RESULT_BUDGET).await;
    compaction_history.push(Message::user(summary_prompt(config, instructions)));

    let empty_tools = serde_json::json!([]);
    let mut retried_empty = false;
    let mut attempt = 0;

    loop {
        let can_retry = attempt + 1 < MAX_SUMMARY_ATTEMPTS;
        match stream_with_retry(
            StreamRequest {
                provider,
                model,
                messages: &compaction_history,
                system: crate::prompt::COMPACTION_SYSTEM,
                tools: &empty_tools,
                opts: RequestOptions::default(),
                output_budget: SUMMARY_OUTPUT_BUDGET,
                session_id: hooks.session_id,
                retry,
            },
            // A stripped, collapsed rewrite of the transcript, far smaller than
            // it. Sizing this request as the session would trim the
            // summariser's budget by the weight of the messages it is deleting,
            // and its measurement describes a prompt the session never had.
            None,
            event_tx,
            hooks.cancel,
        )
        .await
        {
            Ok(response) => {
                let stop_reason = response.stop_reason;
                match finish_compact(
                    response, history, summarized, event_tx, model, hooks, config,
                ) {
                    // Just once. This is the biggest request a session sends,
                    // and a model that comes back empty twice, say because its
                    // thinking eats the whole budget, will keep doing it.
                    // Small models often answer with a tool call instead of
                    // text, so the retry says plainly: text only.
                    Err(AgentError::EmptySummary) if can_retry && !retried_empty => {
                        retried_empty = true;
                        compaction_history.push(Message::user(
                            "Reply with plain text only. Do not call any tools.".into(),
                        ));
                        warn!(
                            attempt,
                            model = %model.id,
                            ?stop_reason,
                            "compaction returned no summary text, retrying text-only"
                        );
                    }
                    result => {
                        let (summary, carried) = result?;
                        let duration = compact_start.elapsed();
                        info!(
                            model = %model.id,
                            duration_ms = duration.as_millis() as u64,
                            attempt,
                            "compaction completed"
                        );
                        return Ok(Compacted {
                            summary,
                            duration,
                            carried,
                        });
                    }
                }
            }
            Err(StreamError::Other(e)) if can_retry && e.is_context_overflow() => {
                // Truncation eats from the front, so it can never shrink an
                // oversized result sitting in the protected tail. Collapse that
                // first, and once there is nothing left to collapse, drop the
                // oldest round rather than resend the same request.
                if !collapse_tool_results(&mut compaction_history, 0) {
                    truncate_oldest_round(&mut compaction_history);
                }
            }
            Err(e) => return Err(e.into()),
        }
        attempt += 1;
    }
}

/// Rebuild the transcript after a compaction: a summary pair, then the tail that
/// was not summarized. Returns the new list and the length of the summary pair,
/// so the caller can report how many messages carried over.
///
/// The summary pair carries the first kept message's stamp, not "now". The pair
/// is followed by the carried tail, whose stamps predate the summary call that
/// just returned; stamping the pair now would run the transcript's clock backwards
/// at the join, and a timing reader would see a negative gap. The compaction
/// call's own wall time then falls to the first carried message instead.
fn rebuild_history(
    summary: Message,
    history: &[Message],
    summarized: usize,
    post_compaction_instructions: Option<&str>,
) -> (Vec<Message>, usize) {
    let carried_at = history.get(summarized).and_then(|m| m.created_at);
    let stamp = |msg: Message| {
        stamp_new(Message {
            created_at: carried_at,
            ..msg
        })
    };
    let mut new_history = vec![
        stamp(Message::user("What did we do so far?".into())),
        stamp(summary),
    ];
    // Part of the summary block and not the carried input, so the next
    // compaction summarizes this copy away instead of carrying a duplicate.
    new_history.extend(
        normalize(post_compaction_instructions)
            .map(|text| stamp(Message::synthetic(text.to_owned()))),
    );
    let summary_len = new_history.len();
    new_history.extend_from_slice(&history[summarized..]);
    (new_history, summary_len)
}

fn finish_compact(
    response: StreamResponse,
    history: &mut History,
    summarized: usize,
    event_tx: &EventSender,
    model: &Model,
    hooks: &AgentHooks<'_>,
    config: &AgentConfig,
) -> Result<(String, usize), AgentError> {
    let summary = response.message.first_text_content().map(str::to_owned);
    // An unusable summary leaves the session as it was, so it keeps its size.
    let context_size = if summary.is_some() {
        response.usage.output.min(u32::MAX as u64) as u32
    } else {
        hooks.context_size
    };
    let _ = event_tx.send(AgentEvent::TurnComplete(Box::new(TurnCompleteEvent {
        message: response.message.clone(),
        usage: response.usage,
        model: model.id.clone(),
        provider: Arc::clone(&model.provider),
        context_size: Some(context_size),
        context_window: hooks.model.context_window,
    })));

    // Swapping the history for a summary the model never wrote would throw the
    // session away for nothing.
    let Some(summary) = summary else {
        return Err(AgentError::EmptySummary);
    };

    let (new_history, summary_len) = rebuild_history(
        response.message,
        history.as_slice(),
        summarized,
        config.post_compaction_instructions.as_deref(),
    );
    history.restart(new_history);

    Ok((summary, history.len() - summary_len))
}

/// `context` builds what the session would start with now. The summary goes
/// out under a fresh frame built from it, for the session's own model in `hooks`, so the
/// gauge measures the prompt the next request really sends and the frame never
/// goes missing between runs. `model` is the one writing the summary, billed to
/// Every ending but an `Err` sends its `Done`, a cancel's too, like
/// [`Agent::run`](super::Agent::run). A retry in here can honour a server
/// `Retry-After` that parks the request for an hour, so esc has to reach it.
/// The cancel comes back as `Ok(DoneReason::Cancelled)`, to leave the error
/// path for real failures. One that fired before the call counts too, so a
/// driver that waited on something under the same token need not check.
///
/// An empty history ends at once: summarizing nothing would pay for a summary
/// the model made up.
// The knobs are genuinely orthogonal; bundling them would only move the
// unpacking to the call sites.
#[allow(clippy::too_many_arguments)]
pub async fn compact(
    provider: &dyn providers::provider::Provider,
    model: &Model,
    history: &mut History,
    gauge: &mut ContextGauge,
    context: &RunContextBuilder,
    event_tx: &EventSender,
    hooks: &AgentHooks<'_>,
    config: &AgentConfig,
    instructions: Option<&str>,
    retry: RetryPolicy,
    reason: CompactReason,
) -> Result<DoneReason, AgentError> {
    let size_before = gauge.size();
    // Only a summary that landed is a turn, so an ending that changed nothing
    // reports none.
    let end = |ending: DoneReason,
               summarized: bool,
               context_size: u32|
     -> Result<DoneReason, AgentError> {
        event_tx.send(AgentEvent::Done {
            usage: TokenUsage::default(),
            context_size,
            context_window: hooks.model.context_window,
            num_turns: u32::from(summarized),
            reason: ending,
        })?;
        Ok(ending)
    };
    let plan = if history.is_empty() {
        CompactionPlan::Skipped
    } else {
        steer_compaction(hooks, config, reason, instructions, false).await
    };
    if hooks.cancel.is_cancelled() {
        return end(DoneReason::Cancelled, false, size_before);
    }
    // `Compact` and not `EndTurn`, so a goal loop reading this sees
    // housekeeping and does not treat it as a turn boundary.
    let CompactionPlan::Proceed(steer) = plan else {
        return end(DoneReason::Compact, false, size_before);
    };
    // Asked for before the transcript goes, while a cancel can still end
    // this with nothing changed.
    let Ok(next) = hooks.cancel.race(context(hooks.model)).await else {
        return end(DoneReason::Cancelled, false, size_before);
    };
    let Compacted {
        summary, duration, ..
    } = match compact_history(
        provider,
        model,
        history,
        event_tx,
        hooks,
        config,
        steer.instructions.as_deref(),
        0,
        retry,
    )
    .await
    {
        Ok(compacted) => compacted,
        // `finish_compact` is the only writer in here, so a cancel leaves the
        // transcript and the gauge untouched and the session carries on.
        Err(AgentError::Cancelled) => return end(DoneReason::Cancelled, false, size_before),
        Err(e) => return Err(e),
    };
    if let Some(text) = steer.continue_text {
        event_tx.send(AgentEvent::Steered {
            kind: SteerKind::CompactContinued,
            text: text.clone(),
        })?;
        history.push(Message::synthetic(text));
    }
    fit_frame(history, next, hooks.model);
    if let Some((system, tools)) = history.request_prefix() {
        gauge.reset(history.as_slice(), system, tools);
    }

    let context_size_before = size_before;
    let context_size_after = gauge.size();
    event_tx.send(AgentEvent::CompactionDone {
        context_size_before,
        context_size_after,
        context_window: hooks.model.context_window,
        summary,
        duration_ms: duration.as_millis() as u64,
    })?;
    end(DoneReason::Compact, true, context_size_after)
}

/// Context held back from the transcript.
///
/// Never below [`min_output`], the floor a request may ask for, so under this
/// threshold the window still houses the prompt and an answer and a server
/// checking `prompt + max_tokens <= context_window` has nothing to object to.
/// That floor tracks the model's own cap, or a small-window model would compact
/// itself over output tokens it could never emit.
///
/// Reserving a whole [`AgentConfig::max_turn_output`] would guarantee more and
/// cost more: on a small window that is half the context, and compacting that
/// early hurts worse than the odd turn whose output budget gets trimmed.
///
/// Whatever the floor and the buffer work out to, [`MAX_RESERVED_PERCENT`] has
/// the last word, because a reservation that eats the window leaves compaction
/// nothing to compact into.
pub(super) fn reserved(model: &Model, config: &AgentConfig) -> u32 {
    config
        .compaction_buffer
        .resolve(model.context_window)
        .max(min_output(model))
        .min(percent_of(model.context_window, MAX_RESERVED_PERCENT))
}

/// What [`reserved`] leaves the transcript. Always a real number of tokens, so
/// `>=` against it is a threshold a session can sit below.
pub(super) fn usable(model: &Model, config: &AgentConfig) -> u32 {
    model.context_window - reserved(model, config)
}

pub(super) fn is_overflow(context_tokens: u64, model: &Model, config: &AgentConfig) -> bool {
    context_tokens >= u64::from(usable(model, config))
}

fn strip_images(messages: &mut [Message]) {
    for msg in messages {
        for block in &mut msg.content {
            if matches!(block, ContentBlock::Image { .. }) {
                *block = ContentBlock::Text {
                    text: IMAGE_PLACEHOLDER.into(),
                };
            }
        }
    }
}

/// Where every tool result sits, oldest first, as `(message, block)`.
fn tool_result_positions(messages: &[Message]) -> Vec<(usize, usize)> {
    messages
        .iter()
        .enumerate()
        .flat_map(|(m, msg)| {
            msg.content
                .iter()
                .enumerate()
                .filter(|(_, block)| matches!(block, ContentBlock::ToolResult { .. }))
                .map(move |(b, _)| (m, b))
        })
        .collect()
}

fn tool_result(messages: &[Message], (m, b): (usize, usize)) -> (&str, &str, bool) {
    match &messages[m].content[b] {
        ContentBlock::ToolResult {
            tool_use_id,
            content,
            is_error,
            ..
        } => (tool_use_id, content, *is_error),
        _ => ("", "", false),
    }
}

/// Walks newest first and marks every result that does not fit in what is left
/// of `budget`. One oversized result gets marked on its own and leaves the
/// budget to the older ones. That is the whole point: charging it would spend
/// the tail on a block that is no longer there.
fn default_collapse(
    messages: &[Message],
    positions: &[(usize, usize)],
    mut budget: usize,
) -> Vec<bool> {
    let mut collapse = vec![false; positions.len()];
    for (i, &pos) in positions.iter().enumerate().rev() {
        match budget.checked_sub(tool_result(messages, pos).1.len()) {
            Some(rest) => budget = rest,
            None => collapse[i] = true,
        }
    }
    collapse
}

/// Returns whether anything actually shrank, so a caller retrying on overflow
/// can tell progress from a no-op.
fn apply_collapse(
    messages: &mut [Message],
    positions: &[(usize, usize)],
    collapse: &[bool],
) -> bool {
    let mut collapsed = false;
    for (&(m, b), _) in positions.iter().zip(collapse).filter(|(_, c)| **c) {
        if let ContentBlock::ToolResult { content, .. } = &mut messages[m].content[b] {
            collapsed |= content != TOOL_RESULT_PLACEHOLDER;
            *content = TOOL_RESULT_PLACEHOLDER.into();
        }
    }
    collapsed
}

fn collapse_tool_results(messages: &mut [Message], budget: usize) -> bool {
    let positions = tool_result_positions(messages);
    let collapse = default_collapse(messages, &positions, budget);
    apply_collapse(messages, &positions, &collapse)
}

/// The host's own pick rides along in `collapse`, so a layer that only wants
/// to spare one result edits that list and hands it back, instead of redoing
/// the budget math. Indices start at 1 because a Lua list does.
fn prepare_value(
    messages: &[Message],
    positions: &[(usize, usize)],
    collapse: &[bool],
    budget: usize,
) -> Value {
    let calls: HashMap<&str, (&str, &Value)> = messages
        .iter()
        .flat_map(Message::tool_uses)
        .map(|(id, name, input)| (id, (name, input)))
        .collect();
    let results: Vec<Value> = positions
        .iter()
        .enumerate()
        .map(|(i, &pos)| {
            let (tool_use_id, text, is_error) = tool_result(messages, pos);
            let (tool, input) = calls
                .get(tool_use_id)
                .map_or((None, None), |(name, input)| (Some(*name), Some(*input)));
            json!({
                "index": i + 1,
                "tool": tool,
                "input": input,
                "bytes": text.len(),
                "text": truncate_bytes(text, PREPARE_TEXT_MAX),
                "is_error": is_error,
            })
        })
        .collect();
    let picked: Vec<usize> = collapse
        .iter()
        .enumerate()
        .filter(|(_, c)| **c)
        .map(|(i, _)| i + 1)
        .collect();
    json!({ "results": results, "budget": budget, FIELD_COLLAPSE: picked })
}

/// The layer only picks. The host still makes the edit, so no layer can
/// orphan a tool call or lose the user's message along the way.
async fn prepare_collapse(hooks: &AgentHooks<'_>, messages: &mut [Message], budget: usize) {
    let positions = tool_result_positions(messages);
    if positions.is_empty() {
        return;
    }
    let mut collapse = default_collapse(messages, &positions, budget);
    let verdict = hooks
        .fire(AgentSlot::CompactPrepare, || {
            prepare_value(messages, &positions, &collapse, budget)
        })
        .await;
    if let Verdict::Replaced(value) = verdict
        && let Some(picked) = value.get(FIELD_COLLAPSE).and_then(Value::as_array)
    {
        collapse.fill(false);
        let indices = picked.iter().filter_map(Value::as_u64);
        for i in indices.filter_map(|index| (index as usize).checked_sub(1)) {
            if let Some(slot) = collapse.get_mut(i) {
                *slot = true;
            }
        }
    }
    apply_collapse(messages, &positions, &collapse);
}

fn truncate_oldest_round(messages: &mut Vec<Message>) {
    if messages.len() <= 1 {
        return;
    }

    let removed_user = matches!(messages.remove(0).role, Role::User);
    if removed_user
        && messages.len() > 1
        && matches!(
            messages.first().map(|message| &message.role),
            Some(Role::Assistant)
        )
    {
        messages.remove(0);
    }
    remove_orphaned_tool_results(messages);

    while messages.len() > 1
        && matches!(
            messages.first().map(|message| &message.role),
            Some(Role::Assistant)
        )
    {
        messages.remove(0);
        remove_orphaned_tool_results(messages);
    }
}

pub(super) fn auto_compact_enabled() -> bool {
    env::var("PROJECT_DISABLE_AUTOCOMPACT")
        .map(|v| v != "1" && v != "true")
        .unwrap_or(true)
}
