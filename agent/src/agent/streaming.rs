use std::time::Duration;

use providers::provider::Provider;
use providers::retry::{RetryPolicy, RetryState};
use providers::{
    ContentBlock, ContextGauge, Message, Model, Overflow, ProviderEvent, RequestOptions,
    StreamResponse, estimate_prompt_tokens,
};
use storage::id::SessionRef;
use serde_json::Value;
use tokio::sync::mpsc::UnboundedReceiver;
use tokio::sync::mpsc::unbounded_channel;
use tokio::time::sleep;
use tracing::warn;

use crate::cancel::CancelToken;
use crate::{AgentError, AgentEvent, EventSender};

const FUNCTIONS_PREFIX: &str = "functions.";
/// Floor for the budget below, never applied above the model's own cap.
/// Anthropic derives the thinking budget from `max_tokens` (half of it, at
/// least 1024) and rejects a request where the two are equal, so flooring the
/// cap all the way down to 1024 would trade an overflow for a 400.
const MIN_OUTPUT_TOKENS: u32 = 4096;
/// Each round halves the ask, or lands exactly when the server quoted its own
/// numbers, so two is enough for both. Past that the prompt is the problem.
const MAX_BUDGET_RETRIES: u32 = 2;
/// `AgentError::retry_message` falls back to the raw `API error (400): ...`
/// body for an overflow, which is a paragraph of server arithmetic in a
/// one-line status bar. The only part the user can act on is that the same
/// turn is on its way back, asking for less.
const BUDGET_RETRY_MESSAGE: &str = "output budget too large, retrying smaller";
/// GPT models sometimes emit `functions.<name>`, a Codex training habit.
/// Stripped here at the provider boundary so no raw name enters the agent;
/// the batch plugin mirrors the rule in Lua.
pub(crate) fn canonical_tool_name(name: &str) -> &str {
    name.strip_prefix(FUNCTIONS_PREFIX).unwrap_or(name)
}

fn canonicalize_tool_names(message: &mut Message) {
    for block in &mut message.content {
        if let ContentBlock::ToolUse { name, .. } = block {
            *name = canonical_tool_name(name).to_owned();
        }
    }
}

/// Returns the text the attempt streamed, or `None` when the server sent
/// nothing back at all.
async fn forward_provider_events(
    mut prx: UnboundedReceiver<ProviderEvent>,
    event_tx: &EventSender,
) -> Option<String> {
    let mut streamed: Option<String> = None;
    while let Some(pe) = prx.recv().await {
        let reply = streamed.get_or_insert_default();
        let ae = match pe {
            ProviderEvent::TextDelta { text } => {
                reply.push_str(&text);
                AgentEvent::TextDelta { text }
            }
            ProviderEvent::ThinkingDelta { text } => AgentEvent::ThinkingDelta { text },
            ProviderEvent::ToolUseStart { id, name } => AgentEvent::ToolPending {
                id,
                name: canonical_tool_name(&name).to_owned(),
            },
            ProviderEvent::PromptProgress {
                processed,
                total,
                cache,
            } => AgentEvent::PromptProgress {
                processed,
                total,
                cache,
            },
        };
        if event_tx.send(ae).is_err() {
            break;
        }
    }
    streamed
}

/// Cancelling mid-stream carries the text the user still sees on screen,
/// so the caller can keep it in history. A cancel during the retry backoff
/// carries nothing: the `Retry` event already made the view drop the failed
/// attempt's text (`stream_reset`), and history must agree with the view.
#[derive(Debug)]
pub(crate) enum StreamError {
    Cancelled {
        streamed: String,
    },
    /// The server turned the body down before sending anything back. Only
    /// then can the body be the cause. An error frame after the reply began
    /// means the server took the body and failed later.
    Refused(AgentError),
    Other(AgentError),
}

impl From<AgentError> for StreamError {
    fn from(e: AgentError) -> Self {
        Self::Other(e)
    }
}

impl From<StreamError> for AgentError {
    fn from(e: StreamError) -> Self {
        match e {
            StreamError::Cancelled { .. } => Self::Cancelled,
            StreamError::Refused(e) | StreamError::Other(e) => e,
        }
    }
}

/// The `max_tokens` one turn asks for.
///
/// Deliberately not "everything the window can spare": that ties `max_tokens`
/// to a prompt estimate, and an estimate that reads low buys a rejection from
/// every server enforcing `prompt + max_tokens <= context_window`. A turn asks
/// for what a turn needs, so the size the server checks is one project chose.
///
/// Thinking is the exception, and not a small one. A dialect spends at most
/// half its `max_tokens` on thinking ([`Model::thinking_ceiling`]), so an
/// effort level the user picked arrives cut down unless twice its budget fits
/// here. On a high level that is most of the model's output cap.
///
/// The window clamp at the end is a backstop. Compaction reserves [`min_output`]
/// where the window can spare it ([`compaction::reserved`]), so a session that
/// compacts on schedule only meets it when the thinking reservation is what
/// crowds the window, and then the ceiling walks the thinking back down.
///
/// A model that declares no cap still gets a budget: "let the provider pick" is
/// unbounded on the servers that most need bounding (llama.cpp hands over the
/// rest of the window), and a size project never set is one [`shrunk_budget`]
/// cannot climb down from.
///
/// [`compaction::reserved`]: super::compaction::reserved
fn planned_output(model: &Model, opts: RequestOptions, budget: u32, prompt: u32) -> u32 {
    let thinking_room = opts
        .thinking
        .reserved_thinking(model)
        .map_or(0, |n| n.saturating_mul(2));
    budget
        .max(thinking_room)
        .min(model.max_output_tokens.unwrap_or(u32::MAX))
        .min(model.context_window.saturating_sub(prompt))
        .max(min_output(model))
}

/// Smallest cap a turn may be trimmed to, never above what the model declared,
/// since it would reject a number it never offered. Compaction reserves the
/// same floor, so a session that compacts on schedule never reaches it.
pub(super) fn min_output(model: &Model) -> u32 {
    MIN_OUTPUT_TOKENS.min(model.max_output_tokens.unwrap_or(MIN_OUTPUT_TOKENS))
}

/// The budget to try after a server refused the last one.
///
/// A server that quoted its own numbers already did the arithmetic, so the next
/// attempt fits exactly. Without them, halving converges in a round or two.
/// `None` means nothing above `floor` is small enough and the prompt itself has
/// to give, which is the caller's problem.
fn shrunk_budget(current: u32, overflow: Overflow, window: u32, floor: u32) -> Option<u32> {
    let Overflow::Budget { prompt, limit } = overflow else {
        return None;
    };
    // A quote landing at or above the budget just refused was not the
    // arithmetic the server ran: `window` is project's own number, and providers
    // that resolve limits per request (catalog) override it on the
    // way out. Halving is the honest answer then.
    let next = match prompt.map(|p| limit.unwrap_or(window).saturating_sub(p)) {
        Some(exact) if exact < current => exact,
        _ => current / 2,
    };
    (next >= floor && next < current).then_some(next)
}

/// One request, with everything that describes it. A struct and not a dozen
/// positional arguments, because the retry loop below re-sends it with one
/// field changed, and a caller swapping two `&str` would not be caught.
pub(crate) struct StreamRequest<'a> {
    pub provider: &'a dyn Provider,
    pub model: &'a Model,
    pub messages: &'a [Message],
    pub system: &'a str,
    pub tools: &'a Value,
    pub opts: RequestOptions,
    /// Output tokens this kind of turn may generate. A summary needs far less
    /// than a coding turn, so the caller decides.
    pub output_budget: u32,
    pub session_id: Option<&'a SessionRef>,
    pub retry: RetryPolicy,
}

/// `gauge` is `None` for a request whose messages are not the session's, as
/// compaction's stripped and collapsed rewrite is: neither its size nor the
/// count it comes back with says anything about the session.
pub(crate) async fn stream_with_retry(
    req: StreamRequest<'_>,
    mut gauge: Option<&mut ContextGauge>,
    event_tx: &EventSender,
    cancel: &CancelToken,
) -> Result<StreamResponse, StreamError> {
    let StreamRequest {
        provider,
        model,
        messages,
        system,
        tools,
        opts,
        output_budget,
        session_id,
        retry,
    } = req;
    let opts = opts.clamped(model);
    // The session's own size wins where it is larger, being a count a provider
    // made rather than a byte estimate.
    let measured = gauge.as_deref().map_or(0, ContextGauge::size);
    let prompt = estimate_prompt_tokens(messages, system, tools).max(measured);
    let floor = min_output(model);
    let mut budget = planned_output(model, opts, output_budget, prompt);
    let mut budget_retries = 0;
    // Counted here rather than off `retry`, which neither a budget retry nor a
    // rotation spends, so the number the status bar shows never repeats
    // or walks backwards.
    let mut attempt = 0;
    // Rebuilding images a provider would refuse can take real time on the
    // first request of a session full of screenshots, and it all happens
    // before anything below can observe a cancel.
    let adapted = cancel
        .race(providers::adapt_images_for_model(model, messages))
        .await
        .map_err(|_| StreamError::Cancelled {
            streamed: String::new(),
        })?;
    let messages = &*adapted;
    let mut retry = RetryState::new(retry);
    loop {
        // The turn budget is all that moves. What the model declares stays put:
        // the thinking a request may spend is read off the `max_tokens` this
        // produces, so the two can never disagree, whatever a provider
        // rewrites on the way out.
        let fitted = model.with_turn_output(budget);
        let model = &fitted;
        let (ptx, prx) = unbounded_channel();
        let forwarder = tokio::spawn({
            let event_tx = event_tx.clone();
            async move { forward_provider_events(prx, &event_tx).await }
        });
        // `race` checks the token before it polls, so a run cancelled while a
        // retry slept on a server `Retry-After` never pays for the attempt it
        // woke up to make.
        let result = cancel
            .race(provider.stream_message(model, messages, system, tools, &ptx, opts, session_id))
            .await
            .unwrap_or(Err(AgentError::Cancelled));
        drop(ptx);
        let streamed = forwarder.await.expect("provider event forwarder panicked");
        match result {
            Ok(mut r) => {
                canonicalize_tool_names(&mut r.message);
                if let Some(gauge) = gauge.as_deref_mut() {
                    gauge.record(r.usage.total_input().min(u32::MAX as u64) as u32);
                }
                return Ok(r);
            }
            Err(AgentError::Cancelled) => {
                return Err(StreamError::Cancelled {
                    streamed: streamed.unwrap_or_default(),
                });
            }
            Err(e) => {
                attempt += 1;
                // Nothing below would retry a refused body, so it can leave
                // right here.
                if streamed.is_none() && e.is_body_refused() {
                    return Err(StreamError::Refused(e));
                }
                // Every arm below only decides what the next attempt costs, so
                // the one tail after them is the only way round the loop.
                let (message, delay) = if let Some(kind) = e.retry_kind() {
                    let Some(delay) = retry.next_delay(kind, e.retry_after()) else {
                        return Err(e.into());
                    };
                    (e.retry_message(), delay)
                } else {
                    // A budget overflow is the one rejection project caused itself,
                    // by asking for more output than the prompt left room for.
                    // Asking for less costs nothing, so it happens here instead
                    // of falling through to the caller, whose only remedy is to
                    // summarize the session away.
                    let Some(
                        overflow @ Overflow::Budget {
                            prompt: measured, ..
                        },
                    ) = e.overflow()
                    else {
                        return Err(e.into());
                    };
                    // The server counted the prompt project could only estimate.
                    if let Some(gauge) = gauge.as_deref_mut() {
                        gauge.record(measured.unwrap_or(0));
                    }
                    let Some(next) = (budget_retries < MAX_BUDGET_RETRIES)
                        .then(|| shrunk_budget(budget, overflow, model.context_window, floor))
                        .flatten()
                    else {
                        return Err(e.into());
                    };
                    budget_retries += 1;
                    warn!(
                        model = %model.id,
                        from = budget,
                        to = next,
                        measured_prompt = measured,
                        "output budget did not fit the window, retrying smaller"
                    );
                    budget = next;
                    (BUDGET_RETRY_MESSAGE.to_owned(), Duration::ZERO)
                };
                // Every way back around the loop passes here, and it has to:
                // `AgentEvent::Retry` is the view's only cue to drop what the
                // failed attempt streamed (`stream_reset`). A path that looped
                // in silence would leave that text for the next attempt to be
                // appended to.
                let delay_ms = delay.as_millis() as u64;
                warn!(attempt, delay_ms, error = %e, "retryable, will retry");
                event_tx.send(AgentEvent::Retry {
                    attempt,
                    message,
                    delay_ms,
                })?;
                if !delay.is_zero() {
                    let _ = cancel.race(sleep(delay)).await;
                }
            }
        }
    }
}
