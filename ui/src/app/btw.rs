use std::sync::Arc;

use agent::HistorySnapshot;
use providers::provider::Provider;
use providers::{ContentBlock, Message, Model, ProviderEvent, RequestOptions, Role};
use storage::id::SessionRef;
use storage::sessions::SessionTools;
use serde_json::Value;
use tokio::sync::mpsc::{Sender, channel, unbounded_channel};
use tokio::task::spawn_blocking;

use crate::components::btw_modal::BtwEvent;

use super::App;

const BTW_REMINDER: &str = "<system-reminder>\nThis is a side question. Answer it directly in a \
single response.\n- You have NO tools: you cannot read files, run commands, or take any action.\n\
- Answer ONLY from the existing conversation context and this side conversation.\n\
- Never say \"Let me...\", \"I'll now...\", or promise any action.\n- If you don't know, \
say so; do not offer to look it up.\n</system-reminder>";

const BTW_FALLBACK_SYSTEM: &str = "You are a helpful coding assistant. Answer concisely \
from the conversation context.";

const NO_TOOLS: Value = Value::Array(Vec::new());
const BTW_EVENT_CAPACITY: usize = 64;

/// The reminder leads so the model treats the question as a quick aside, not a task to act on.
fn btw_question(question: &str) -> Message {
    Message::user(format!("{BTW_REMINDER}\n\n{question}"))
}

/// The tools ride along only for the cache; the reminder keeps the model off
/// them. When it reaches for one anyway, say so instead of showing half an answer.
fn reached_for_tool(name: &str) -> String {
    format!(
        "The model tried to call `{name}`, but a side question has no tools. Ask it another way, \
         or send it as a normal message."
    )
}

/// A finished side exchange, replayed as a plain assistant turn: the
/// reminder rides on the first question only, so the prefix a follow-up
/// replays is exactly the one the first request sent.
fn btw_assistant(answer: &str) -> Message {
    if answer.trim().is_empty() {
        Message::empty_marker()
    } else {
        Message {
            role: Role::Assistant,
            content: vec![ContentBlock::Text {
                text: answer.to_string(),
            }],
            ..Default::default()
        }
    }
}

impl App {
    /// Building the request deep-copies the transcript, megabytes on a long
    /// session, so the loop only opens the modal and the copy runs on the
    /// blocking pool.
    pub(crate) fn start_btw(
        &mut self,
        question: String,
        provider: Arc<dyn Provider>,
        model: Model,
    ) {
        self.launch_btw(question, provider, model, false);
    }

    /// A follow-up keeps the modal (and its exchanges) up and replays them
    /// ahead of the new question, instead of starting a fresh side question.
    pub(crate) fn start_btw_followup(
        &mut self,
        question: String,
        provider: Arc<dyn Provider>,
        model: Model,
    ) {
        self.launch_btw(question, provider, model, true);
    }

    fn launch_btw(
        &mut self,
        question: String,
        provider: Arc<dyn Provider>,
        model: Model,
        followup: bool,
    ) {
        let (tx, rx) = channel(BTW_EVENT_CAPACITY);
        let prior = if followup {
            let mut prior = Vec::new();
            self.open_prompt(|app| {
                prior = app.btw_modal.begin_followup(&question, rx);
            });
            prior
        } else {
            self.open_prompt(|app| app.btw_modal.open(&question, rx));
            Vec::new()
        };
        let snapshot = self.shared_history.as_ref().map(|h| h.load_full());
        let opts = self.request_options();
        let session_id = SessionRef::from(self.state.session.id);
        let build = move || {
            BtwRequest::new(
                snapshot.as_deref(),
                &question,
                &prior,
                provider,
                model,
                opts,
                session_id,
            )
        };
        tokio::spawn(async move {
            match spawn_blocking(build).await {
                Ok(request) => request.run(tx).await,
                Err(e) => {
                    let _ = tx.send(BtwEvent::Error(e.to_string())).await;
                }
            }
        });
    }
}

struct BtwRequest {
    provider: Arc<dyn Provider>,
    model: Model,
    system: String,
    tools: Arc<Value>,
    messages: Vec<Message>,
    opts: RequestOptions,
    session_id: SessionRef,
}

impl BtwRequest {
    fn new(
        snapshot: Option<&HistorySnapshot>,
        question: &str,
        prior: &[(String, String)],
        provider: Arc<dyn Provider>,
        model: Model,
        session_opts: RequestOptions,
        session_id: SessionRef,
    ) -> Self {
        // The mirror is verbatim, so mid-turn it can end on an open tool call.
        // Providers reject that, so close them off on our own copy.
        let mut messages = snapshot
            .map(|s| Vec::clone(&s.messages))
            .unwrap_or_default();
        agent::close_dangling_tool_calls(&mut messages, agent::UNAVAILABLE_RESULT);
        let mut first = true;
        for (prior_question, prior_answer) in prior {
            messages.push(if first {
                btw_question(prior_question)
            } else {
                Message::user(prior_question.clone())
            });
            first = false;
            messages.push(btw_assistant(prior_answer));
        }
        messages.push(if first {
            btw_question(question)
        } else {
            Message::user(question.to_string())
        });
        // The session's own prompt, so the side question reads the transcript
        // under the instructions it was written under.
        let system = snapshot
            .and_then(|s| s.frame.as_ref())
            .and_then(|f| f.prefix())
            .unwrap_or(BTW_FALLBACK_SYSTEM)
            .to_owned();
        // Servers key their prefix cache on tools, system, then messages under one
        // thinking setting, so the request repeats the session's tools and
        // thinking (`tool_choice: none` would void it). A resumed session has
        // no wire before its first run, and a switched model has no cache to
        // hit and may reject the old wire. Either way the transcript's
        // thinking signatures are bound to a prefix this request cannot
        // rebuild. With thinking off the API would ignore them, but some
        // models cannot turn it off, so the signatures go and the reasoning
        // text stays.
        let fitted = snapshot
            .and_then(|s| s.tools.as_ref())
            .filter(|tools| tools.model == model.spec());
        let (tools, opts) = match fitted {
            Some(SessionTools { wire, .. }) => (Arc::clone(wire), session_opts),
            None => {
                agent::unbind_thinking(&mut messages);
                (Arc::new(NO_TOOLS), RequestOptions::default())
            }
        };
        Self {
            opts: opts.clamped(&model),
            provider,
            model,
            system,
            tools,
            messages,
            session_id,
        }
    }

    async fn run(self, btw_tx: Sender<BtwEvent>) {
        let (event_tx, mut event_rx) = unbounded_channel();
        let messages = providers::adapt_images_for_model(&self.model, &self.messages).await;

        // The pinned future outlives the stream, so the sender is dropped by
        // hand or `forward` never sees the channel close.
        let stream = async {
            let result = self
                .provider
                .stream_message(
                    &self.model,
                    &messages,
                    &self.system,
                    &self.tools,
                    &event_tx,
                    self.opts,
                    Some(&self.session_id),
                )
                .await;
            drop(event_tx);
            result
        };

        // False when it stopped early, on a tool call or a closed modal, so the
        // stream's outcome never reaches the modal.
        let forward = async {
            while let Some(event) = event_rx.recv().await {
                let event = match event {
                    ProviderEvent::TextDelta { text } => BtwEvent::TextDelta(text),
                    ProviderEvent::ThinkingDelta { text } => BtwEvent::ThinkingDelta(text),
                    ProviderEvent::ToolUseStart { name, .. } => {
                        let _ = btw_tx.send(BtwEvent::Error(reached_for_tool(&name))).await;
                        return false;
                    }
                    ProviderEvent::PromptProgress { .. } => continue,
                };
                if btw_tx.send(event).await.is_err() {
                    return false;
                }
            }
            true
        };

        // The channel only closes once `stream` is done, so `forward` ending
        // first means it stopped early, and returning cancels the request
        // instead of streaming for nobody.
        tokio::pin!(stream, forward);
        let result = tokio::select! {
            biased;
            result = &mut stream => result,
            _ = &mut forward => return,
        };
        if forward.await {
            let _ = btw_tx
                .send(match result {
                    Ok(_) => BtwEvent::Done,
                    Err(e) => BtwEvent::Error(e.to_string()),
                })
                .await;
        }
    }
}
