//! Queue of work handed from the UI to the agent loop.
//!
//! Shutdown rides on `Drop`: when the last [`QueueSender`] goes away, the
//! notify channel closes, so the loop's notify receiver wakes with `None`
//! and the agent loop falls out of its main loop on its own. That way
//! nobody needs a separate "please stop" flag, and callers can't forget to
//! set it.

use std::borrow::Cow;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use agent::{
    AgentInput, AgentMode, CompactReason, EarlierInput, ExtractedCommand, ImageSource,
    InterruptSource,
};
use tokio::sync::mpsc::{Receiver, Sender, channel};

use crate::components::input::Submission;
use crate::components::queue_panel::QueueEntry;
use crate::theme;

const COMPACT_LABEL: &str = ":compact";

type Items = Arc<Mutex<VecDeque<QueueItem>>>;
/// What a message must agree on with its neighbours to share their turn.
type BatchKey = AgentMode;

pub(crate) struct QueuedMessage {
    pub(crate) text: String,
    pub(crate) images: Vec<ImageSource>,
}

impl From<Submission> for QueuedMessage {
    fn from(sub: Submission) -> Self {
        Self {
            text: sub.text,
            images: sub.images,
        }
    }
}

pub(crate) struct QueuedInput {
    pub(crate) text: String,
    pub(crate) input: AgentInput,
    pub(crate) run_id: u64,
    /// `true` when the UI already drew the bubble (immediate dispatch).
    /// The agent then skips `QueueItemConsumed` so we don't draw it twice.
    /// `false` when the user typed while the agent was busy: the UI waits
    /// for `QueueItemConsumed` before drawing.
    pub(crate) displayed: bool,
}

impl QueuedInput {
    /// The set of messages this one may share a turn with, or `None` when it
    /// has to run alone: `mode` is a permission boundary, so a message queued
    /// under one may not execute under another.
    ///
    /// Destructured on purpose: a new `AgentInput` field then has to be
    /// classified here instead of silently merging across.
    fn batch_key(&self) -> Option<BatchKey> {
        let AgentInput {
            mode,
            message: _,
            images: _,
            preamble: _,
            earlier: _,
            thinking: _,
            fast: _,
            source: _,
        } = &self.input;
        Some(mode.clone())
    }
}

pub(crate) struct Compaction {
    pub(crate) run_id: u64,
    pub(crate) instructions: Option<String>,
    pub(crate) reason: CompactReason,
}

impl Compaction {
    fn label(&self) -> Cow<'static, str> {
        match self.instructions {
            Some(ref extra) => Cow::Owned(format!("{COMPACT_LABEL} {extra}")),
            None => Cow::Borrowed(COMPACT_LABEL),
        }
    }
}

pub(crate) enum QueueItem {
    Message(QueuedInput),
    Compact(Compaction),
}

/// One turn's worth of work. Plain messages typed back to back under the same
/// mode and workflow travel together, so the whole burst costs one run and one
/// request. Everything else travels alone and keeps its place, since
/// `/compact` rewrites the history the later messages land in.
pub(crate) enum QueueRun {
    Messages(Vec<QueuedInput>),
    Compact(Compaction),
}

impl QueueRun {
    /// Forgets whatever the user cancelled before we got to it, and reports
    /// the id the rest rides on: the newest one, the only run the UI still
    /// considers current.
    pub(crate) fn drop_cancelled(&mut self, min_run_id: u64) -> Option<u64> {
        match self {
            Self::Messages(messages) => {
                messages.retain(|queued| queued.run_id >= min_run_id);
                Some(messages.last()?.run_id)
            }
            Self::Compact(compaction) => {
                (compaction.run_id >= min_run_id).then_some(compaction.run_id)
            }
        }
    }
}

impl QueueItem {
    fn as_queue_entry(&self) -> QueueEntry<'static> {
        match self {
            Self::Message(queued) => QueueEntry {
                text: Cow::Owned(queued.text.clone()),
                color: theme::current().foreground,
            },
            Self::Compact(compaction) => QueueEntry {
                text: compaction.label(),
                color: theme::current()
                    .queue
                    .fg
                    .unwrap_or(theme::current().foreground),
            },
        }
    }

    fn batch_key(&self) -> Option<BatchKey> {
        match self {
            Self::Message(queued) => queued.batch_key(),
            Self::Compact(_) => None,
        }
    }

    /// Immediate-dispatch messages already sit in the chat, so hiding them
    /// here stops the panel from reserving a row the agent is about to free,
    /// which used to make the bubble hop up by one frame.
    fn visible_in_panel(&self) -> bool {
        match self {
            Self::Message(queued) => !queued.displayed,
            Self::Compact(_) => true,
        }
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

#[derive(Clone)]
pub(crate) struct QueueSender {
    items: Items,
    notify_tx: Sender<()>,
}

pub(crate) struct QueueReceiver {
    items: Items,
}

pub(crate) fn queue() -> (QueueSender, QueueReceiver, Receiver<()>) {
    let (notify_tx, notify_rx) = channel(1);
    let items: Items = Arc::new(Mutex::new(VecDeque::new()));
    (
        QueueSender {
            items: Arc::clone(&items),
            notify_tx,
        },
        QueueReceiver { items },
        notify_rx,
    )
}

impl QueueSender {
    pub(crate) fn push(&self, entry: QueueItem) {
        lock(&self.items).push_back(entry);
        let _ = self.notify_tx.try_send(());
    }

    pub(crate) fn remove(&self, index: usize) -> Option<QueueItem> {
        let mut items = lock(&self.items);
        (index < items.len()).then(|| items.remove(index)).flatten()
    }

    pub(crate) fn len(&self) -> usize {
        lock(&self.items).len()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub(crate) fn clear(&self) {
        lock(&self.items).clear();
    }

    pub(crate) fn text_messages(&self) -> Vec<String> {
        lock(&self.items)
            .iter()
            .filter(|item| item.visible_in_panel())
            .filter_map(|item| match item {
                QueueItem::Message(queued) => Some(queued.text.clone()),
                QueueItem::Compact(_) => None,
            })
            .collect()
    }

    pub(crate) fn panel_len(&self) -> usize {
        lock(&self.items)
            .iter()
            .filter(|item| item.visible_in_panel())
            .count()
    }

    pub(crate) fn panel_entries(&self) -> Vec<QueueEntry<'static>> {
        lock(&self.items)
            .iter()
            .filter(|item| item.visible_in_panel())
            .map(QueueItem::as_queue_entry)
            .collect()
    }
}

impl QueueReceiver {
    /// Takes the next item plus every message queued right behind it that
    /// shares its batch key.
    pub(crate) fn pop_run(&self) -> Option<QueueRun> {
        let mut items = lock(&self.items);
        let first = match items.pop_front()? {
            QueueItem::Compact(compaction) => return Some(QueueRun::Compact(compaction)),
            QueueItem::Message(first) => first,
        };
        let key = first.batch_key();
        let mut run = vec![first];
        while key.is_some() && items.front().and_then(QueueItem::batch_key) == key {
            let Some(QueueItem::Message(next)) = items.pop_front() else {
                break;
            };
            run.push(next);
        }
        Some(QueueRun::Messages(run))
    }

    /// Runs `publish` under the queue lock, so a drain event can never
    /// interleave with a concurrent push.
    pub(crate) fn publish_if_empty(&self, publish: impl FnOnce()) {
        let items = lock(&self.items);
        if items.is_empty() {
            publish();
        }
    }
}

impl InterruptSource for QueueReceiver {
    fn poll(&self) -> Option<ExtractedCommand> {
        Some(match self.pop_run()? {
            QueueRun::Compact(compaction) => ExtractedCommand::Compact {
                instructions: compaction.instructions,
                reason: compaction.reason,
            },
            QueueRun::Messages(run) => {
                ExtractedCommand::Interrupt(run.into_iter().map(|queued| queued.input).collect())
            }
        })
    }
}

/// Folds a run of queued messages into one agent input. The last message
/// drives the run and the earlier ones ride in front of it as their own user
/// messages, so each keeps its images and the model answers the burst in one
/// request. They stay messages rather than preamble, so `agent.user_message`
/// gets to judge every one. The run shares one mode and one workflow by
/// construction, so only the preferences (thinking, fast) come from the last
/// message, the user's most recent intent.
pub(crate) fn merge_inputs(mut inputs: Vec<AgentInput>) -> Option<AgentInput> {
    let mut last = inputs.pop()?;
    last.earlier = inputs.into_iter().map(EarlierInput::from).collect();
    Some(last)
}
