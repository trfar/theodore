use std::collections::HashMap;
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, PoisonError, Weak};

use arc_swap::ArcSwap;
use providers::{ContentBlock, EMPTY_RESPONSE_MARKER, Message, Model, Role};
use serde_json::Value;
use storage::now_millis;
use storage::frame::{LiveFacts, StoredFrame};
use storage::id::ProjectId;
use storage::sessions::{SessionTools, TitleSource, next_epoch};
use strum::Display;
use tracing::warn;

use super::frame::LiveFrame;
use crate::InputSource;
use crate::session::SessionHeader;

/// Older sessions carry this one for every cut, whoever made it.
pub const USER_CANCEL_MARKER: &str = "[Cancelled by user]";
const PARENT_CANCEL_MARKER: &str = "[Cancelled by your parent agent or a plugin, not the user]";
/// Without this note a cancelled reply replays in history as a finished
/// turn, and a model resuming its own cut-off text can wedge the session
/// (seen with llama.cpp stuck on an unterminated tool call).
const USER_CUT_REPLY_NOTE: &str = "[Response cut off by user cancel]";
const PARENT_CUT_REPLY_NOTE: &str = "[Response cut off by your parent agent or a plugin]";
pub const UNAVAILABLE_RESULT: &str = "[Tool result not available]";

pub type HistorySnapshot = storage::sessions::HistorySnapshot<Message>;
pub type SharedMessages = Arc<ArcSwap<HistorySnapshot>>;
pub type SharedHeader = Arc<ArcSwap<SessionHeader>>;

/// Who cut a turn short or stopped a task. A subagent stopped by its parent
/// should not read that the user changed their mind, so the marker names the
/// right one.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Display)]
pub enum Cutter {
    #[default]
    #[strum(serialize = "user")]
    User,
    /// The parent agent (`task_stop`) or a plugin.
    #[strum(serialize = "parent agent")]
    Parent,
}

impl Cutter {
    pub const fn of(source: InputSource) -> Self {
        match source {
            InputSource::Plugin => Self::Parent,
            InputSource::Tui | InputSource::Acp | InputSource::Headless => Self::User,
        }
    }

    pub const fn cancel_marker(self) -> &'static str {
        match self {
            Self::User => USER_CANCEL_MARKER,
            Self::Parent => PARENT_CANCEL_MARKER,
        }
    }

    pub const fn cut_reply_note(self) -> &'static str {
        match self {
            Self::User => USER_CUT_REPLY_NOTE,
            Self::Parent => PARENT_CUT_REPLY_NOTE,
        }
    }
}

struct LiveEntry {
    history: Weak<ArcSwap<HistorySnapshot>>,
    /// Only a driver whose settings live nowhere else publishes one: the TUI
    /// answers for its tabs itself.
    header: Option<Weak<ArcSwap<SessionHeader>>>,
}

impl LiveEntry {
    fn header(&self) -> Option<Arc<SessionHeader>> {
        Some(self.header.as_ref()?.upgrade()?.load_full())
    }
}

/// Weak, so a session that ends takes its transcript with it. The dead entries
/// it leaves behind get swept on the next publish.
static LIVE_HISTORIES: LazyLock<Mutex<HashMap<ProjectId, LiveEntry>>> = LazyLock::new(Mutex::default);

fn live_entries() -> MutexGuard<'static, HashMap<ProjectId, LiveEntry>> {
    LIVE_HISTORIES
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
}

fn publish(session: ProjectId, mirror: &SharedMessages, header: Option<&SharedHeader>) {
    let mut live = live_entries();
    live.retain(|_, entry| entry.history.strong_count() > 0);
    let entry = LiveEntry {
        history: Arc::downgrade(mirror),
        header: header.map(Arc::downgrade),
    };
    live.insert(session, entry);
}

/// A second publish for the same id wins, which is what a reloaded tab wants.
pub fn publish_live_history(session: ProjectId, mirror: &SharedMessages) {
    publish(session, mirror, None);
}

/// [`publish_live_history`] with the session's settings next to it, so a
/// reader answers for a session nothing has saved yet without the disk.
pub fn publish_live_session(session: ProjectId, mirror: &SharedMessages, header: &SharedHeader) {
    publish(session, mirror, Some(header));
}

pub fn live_history(session: ProjectId) -> Option<Arc<Vec<Message>>> {
    live_snapshot(session).map(|snapshot| Arc::clone(&snapshot.messages))
}

/// The messages together with the frame they were sent under, for a reader
/// that has to know what the model was told.
pub fn live_snapshot(session: ProjectId) -> Option<Arc<HistorySnapshot>> {
    let mirror = live_entries().get(&session)?.history.upgrade()?;
    Some(mirror.load_full())
}

/// The settings of a live session a headless driver runs.
pub fn live_header(session: ProjectId) -> Option<Arc<SessionHeader>> {
    live_entries().get(&session)?.header()
}

pub struct History {
    /// The value the mirror publishes, held whole so the two can never
    /// disagree and so a new run can never inherit the last one's epoch.
    snapshot: HistorySnapshot,
    mirror: Option<SharedMessages>,
    /// Set by every change and cleared only once a save lands, so a failed
    /// write is retried by the next turn instead of lost. [`Self::restored`]
    /// leaves it clear: its repair alone is not worth rewriting the file for.
    unsaved: bool,
    /// The in-memory half of `snapshot.frame`. It sits next to the transcript
    /// because messages only make sense under the prefix they were sent with,
    /// and every frontend already keeps a `History` for the whole session.
    live: Option<LiveFrame>,
}

impl History {
    pub fn new(messages: Vec<Message>) -> Self {
        Self {
            snapshot: HistorySnapshot::new(messages),
            mirror: None,
            unsaved: false,
            live: None,
        }
    }

    /// Call before [`Self::with_mirror`], which publishes.
    pub fn with_frame(mut self, frame: Option<Arc<StoredFrame>>) -> Self {
        self.snapshot.frame = frame;
        self
    }

    pub fn frame(&self) -> Option<&Arc<StoredFrame>> {
        self.snapshot.frame.as_ref()
    }

    pub(crate) fn live_frame(&self) -> Option<&LiveFrame> {
        self.live.as_ref()
    }

    /// What the model holds true: the frame's facts, with what it inherited
    /// from the start of the frame it replaced, and every update in the
    /// transcript applied in order. An update from before the frame was built
    /// still counts, because the model reads it after the prompt. The frame
    /// never folds updates in itself, so cutting one also takes back what it
    /// told.
    pub(crate) fn told(&self) -> Option<LiveFacts> {
        Some(facts_told(self.frame()?, self.as_slice()))
    }

    pub(crate) fn request_prefix(&self) -> Option<(&str, &serde_json::Value)> {
        Some((
            self.snapshot.frame.as_ref()?.prefix()?,
            self.live.as_ref()?.wire.as_ref(),
        ))
    }

    pub(crate) fn adopt_frame(&mut self, live: LiveFrame) {
        self.live = Some(live);
        self.publish();
    }

    /// The fingerprint skips the model, so a kept frame follows a switch here.
    pub(crate) fn refit_live(&mut self, model: &Model) {
        let spec = model.spec();
        if let Some(live) = &mut self.live
            && live.model != spec
        {
            live.model = spec;
            self.publish();
        }
    }

    pub(crate) fn set_frame(&mut self, stored: StoredFrame, live: LiveFrame) {
        self.live = Some(live);
        self.snapshot.frame = Some(Arc::new(stored));
        self.unsaved = true;
        self.publish();
    }

    /// For compaction. Once the old messages are summarized, the old prefix
    /// has nothing left worth keeping, so the next request builds a fresh one.
    /// Context updates go too: they were changes against the old prompt, and
    /// the fresh one states them, or they are told again before the next
    /// request.
    pub(crate) fn restart(&mut self, mut messages: Vec<Message>) {
        messages.retain(|m| !m.is_context_update());
        self.live = None;
        self.snapshot.frame = None;
        self.replace(messages);
    }

    pub fn restored(mut messages: Vec<Message>) -> Self {
        sanitize_restored(&mut messages);
        Self::new(messages)
    }

    pub fn has_unsaved(&self) -> bool {
        self.unsaved
    }

    pub fn mark_saved(&mut self) {
        self.unsaved = false;
    }

    pub fn with_mirror(mut self, mirror: SharedMessages) -> Self {
        self.mirror = Some(mirror);
        self.publish();
        self
    }

    pub fn as_slice(&self) -> &[Message] {
        &self.snapshot.messages
    }

    pub(crate) fn snapshot(&self) -> &HistorySnapshot {
        &self.snapshot
    }

    /// Call before pushing a message a layer kept. Only the message that
    /// names the session counts, and its typed text only when the kept text
    /// still holds it whole, as with context a layer wrapped around it. A
    /// layer that dropped or redacted the text may have kept a secret out,
    /// so the title then comes from what it kept.
    pub(crate) fn offer_title_source(&mut self, typed: &str, kept: &str) {
        if self
            .as_slice()
            .iter()
            .any(|m| m.first_user_text().is_some())
        {
            return;
        }
        let typed = typed.trim();
        self.snapshot.title_source =
            (!typed.is_empty() && kept.contains(typed)).then(|| Arc::from(typed));
    }

    pub fn push(&mut self, msg: Message) {
        self.edit(|msgs| msgs.push(stamp_new(msg)));
    }

    /// A run future that gets dropped never reaches its cancel path, so the tool
    /// calls it already recorded stay open. Closing them is an append, which
    /// keeps the prefix and any thinking bound to it valid.
    pub fn close_dangling_tool_calls(&mut self, note: &str) {
        if let Some(results) = dangling_results(self.as_slice(), note) {
            self.push(results);
        }
    }

    pub fn len(&self) -> usize {
        self.snapshot.messages.len()
    }

    pub fn is_empty(&self) -> bool {
        self.snapshot.messages.is_empty()
    }

    /// Skips system padding so repeated nudges cannot push tool results
    /// out of the window.
    pub fn has_recent_tool_results(&self, depth: usize) -> bool {
        self.as_slice()
            .iter()
            .rev()
            .filter(|m| !is_system_padding(m))
            .take(depth)
            .any(|m| {
                m.content
                    .iter()
                    .any(|b| matches!(b, ContentBlock::ToolResult { .. }))
            })
    }

    /// Reads the padding tail instead of keeping a counter, so any real
    /// message resets the nudge budget on its own.
    pub fn recent_nudges(&self) -> u32 {
        self.as_slice()
            .iter()
            .rev()
            .take_while(|m| is_system_padding(m))
            .filter(|m| is_empty_marker(m))
            .count() as u32
    }

    pub fn replace(&mut self, messages: Vec<Message>) {
        self.rewrite(|msgs| *msgs = messages);
    }

    pub fn truncate(&mut self, len: usize) {
        self.rewrite(|msgs| msgs.truncate(len));
    }

    /// Drops every thinking block and thought signature, the one edit that
    /// leaves later ones valid whatever moved under them. Returns how many
    /// thinking blocks went. With none, signatures stay too: no provider that
    /// binds thinking is sent them, so stripping only those would replay the
    /// same failing request.
    pub(crate) fn strip_thinking(&mut self) -> usize {
        let thinking = self
            .as_slice()
            .iter()
            .flat_map(|m| &m.content)
            .filter(|b| b.is_thinking())
            .count();
        if thinking > 0 {
            self.rewrite(|msgs| strip_thinking(msgs));
        }
        thinking
    }

    /// Every signature is bound to the prefix it was written under, so a new
    /// frame voids them all. The reasoning text stays for the transcript, and
    /// a provider that needs a signature leaves unsigned thinking out.
    pub(crate) fn unbind_thinking(&mut self) {
        if self
            .as_slice()
            .iter()
            .flat_map(|m| &m.content)
            .any(is_bound)
        {
            self.rewrite(|msgs| unbind_thinking(msgs));
        }
    }

    pub fn into_vec(self) -> Vec<Message> {
        Arc::unwrap_or_clone(self.snapshot.messages)
    }

    /// An append: whatever a consumer already holds of the list stays good.
    /// Every change goes through here, [`Self::rewrite`] too, so this is the
    /// one place that has to mark the list unsaved.
    fn edit(&mut self, f: impl FnOnce(&mut Vec<Message>)) {
        f(Arc::make_mut(&mut self.snapshot.messages));
        self.unsaved = true;
        self.publish();
    }

    /// Any other change, so a consumer has to start the list over.
    fn rewrite(&mut self, f: impl FnOnce(&mut Vec<Message>)) {
        self.snapshot.epoch = next_epoch();
        self.edit(f);
    }

    /// The mirror gets the messages as they are. Closing dangling tool calls
    /// here used to make the snapshot as long as the real results that came
    /// next, so the log never saw them. Callers that need an API-valid list
    /// close the dangling calls on their own copy.
    ///
    /// Tools come from `live` only here, so a reader always sees the array
    /// the next request sends.
    fn publish(&mut self) {
        self.snapshot.tools = self.live.as_ref().map(|live| SessionTools {
            model: live.model.clone(),
            wire: Arc::clone(&live.wire),
        });
        let Some(mirror) = &self.mirror else { return };
        mirror.store(Arc::new(self.snapshot.clone()));
    }
}

/// [`History::told`] for a transcript held anywhere, a stored or exported one
/// included.
pub(super) fn facts_told(frame: &StoredFrame, messages: &[Message]) -> LiveFacts {
    let mut facts = frame.facts_at_start();
    for update in messages.iter().filter_map(Message::facts_update) {
        facts.apply(update);
    }
    facts
}

pub(super) fn remove_orphaned_tool_results(messages: &mut Vec<Message>) -> bool {
    let mut changed = false;
    let mut i = 0;
    while i < messages.len() {
        if !matches!(messages[i].role, Role::User) {
            i += 1;
            continue;
        }

        let valid_ids: Vec<String> = if i > 0 && matches!(messages[i - 1].role, Role::Assistant) {
            messages[i - 1]
                .tool_uses()
                .map(|(id, _, _)| id.to_owned())
                .collect()
        } else {
            Vec::new()
        };

        let content_len = messages[i].content.len();
        let (mut had_results, mut kept_results) = (false, false);
        messages[i].content.retain(|b| match b {
            ContentBlock::ToolResult { tool_use_id, .. } => {
                had_results = true;
                let keep = valid_ids.iter().any(|id| id == tool_use_id);
                kept_results |= keep;
                keep
            }
            _ => true,
        });
        if had_results && !kept_results {
            messages[i]
                .content
                .retain(|b| !matches!(b, ContentBlock::Image { .. }));
        }
        changed |= messages[i].content.len() != content_len;

        if messages[i].content.is_empty() {
            messages.remove(i);
            changed = true;
        } else {
            i += 1;
        }
    }

    changed
}

/// Thought signatures go with the thinking: they are bound to the same
/// prefix, so whatever voids one voids the other.
pub(super) fn strip_thinking(messages: &mut [Message]) {
    for msg in messages {
        msg.content.retain(|block| !block.is_thinking());
        for block in &mut msg.content {
            if let ContentBlock::ToolUse {
                thought_signature, ..
            } = block
            {
                *thought_signature = None;
            }
        }
    }
}

fn is_bound(block: &ContentBlock) -> bool {
    matches!(
        block,
        ContentBlock::Thinking {
            signature: Some(_),
            ..
        } | ContentBlock::RedactedThinking { .. }
            | ContentBlock::ToolUse {
                thought_signature: Some(_),
                ..
            }
    )
}

/// A redacted block is nothing but its binding, so it goes whole.
pub fn unbind_thinking(messages: &mut [Message]) {
    for msg in messages {
        msg.content
            .retain(|block| !matches!(block, ContentBlock::RedactedThinking { .. }));
        for block in &mut msg.content {
            match block {
                ContentBlock::Thinking { signature, .. } => *signature = None,
                ContentBlock::ToolUse {
                    thought_signature, ..
                } => *thought_signature = None,
                _ => {}
            }
        }
    }
}

/// Empty markers and synthetic prompts (empty `display_text`) are
/// bookkeeping, not conversation.
fn is_system_padding(m: &Message) -> bool {
    is_empty_marker(m)
        || (m.display_text.as_deref() == Some("")
            && m.content
                .iter()
                .all(|b| matches!(b, ContentBlock::Text { .. })))
}

/// Role and `display_text` are part of the shape: a user who types the marker
/// text verbatim writes a real message, and it has to break the nudge streak
/// like any other.
fn is_empty_marker(m: &Message) -> bool {
    matches!(m.role, Role::Assistant)
        && m.display_text.is_none()
        && matches!(&m.content[..], [ContentBlock::Text { text }] if text == EMPTY_RESPONSE_MARKER)
}

/// Restored sessions can have orphaned tool_results or unclosed tool_uses
/// (e.g. the process was killed mid-turn). The API returns 400 if it sees those.
pub(super) fn sanitize_restored(messages: &mut Vec<Message>) {
    let len_before = messages.len();
    // Sessions stuck on a `null` tool input: the call never ran, and the
    // null stays in the history until the model retries. Mark it invalid
    // in place, so the next request carries a fixable error instead.
    let mut changed = false;
    for msg in messages.iter_mut() {
        for block in msg.content.iter_mut() {
            if let ContentBlock::ToolUse { input, input_error, .. } = block
                && input.is_null()
            {
                *input = Value::Object(Default::default());
                *input_error = Some("tool input was null, not an object".to_string());
                changed = true;
            }
        }
    }
    changed |= remove_orphaned_tool_results(messages);
    close_dangling_tool_calls(messages, UNAVAILABLE_RESULT);
    changed |= messages.len() != len_before;

    if changed {
        warn!(
            before = len_before,
            after = messages.len(),
            "sanitized restored history"
        );
    }
}

pub fn close_dangling_tool_calls(messages: &mut Vec<Message>, note: &str) {
    if let Some(results) = dangling_results(messages, note) {
        messages.push(results);
    }
}

/// Fill a message's `created_at` on append. An existing stamp is kept, so a
/// restored or replayed message holds the time it was first recorded, not now.
pub(crate) fn stamp_new(mut msg: Message) -> Message {
    if msg.created_at.is_none() {
        msg.created_at = Some(now_millis());
    }
    msg
}

fn dangling_results(messages: &[Message], note: &str) -> Option<Message> {
    let last = messages.last()?;
    if !matches!(last.role, Role::Assistant) || !last.has_tool_calls() {
        return None;
    }
    let error_results: Vec<ContentBlock> = last
        .tool_uses()
        .map(|(id, _, _)| ContentBlock::tool_result(id.to_owned(), note.to_owned(), true))
        .collect();
    Some(Message {
        role: Role::User,
        content: error_results,
        display_text: Some(String::new()),
        ..Default::default()
    })
}

pub(crate) fn sanitize_cancelled_history(
    history: &mut History,
    rollback_len: usize,
    cutter: Cutter,
) {
    if history.len() <= rollback_len {
        return;
    }
    let marker = cutter.cancel_marker();
    // Close dangling tool calls and add the cancel marker, stamping both. The
    // free `close_dangling_tool_calls` is left for the restore path, which must
    // not re-time messages it is only repairing.
    let closing = dangling_results(history.as_slice(), marker).map(stamp_new);
    history.edit(|msgs| {
        if let Some(closing) = closing {
            msgs.push(closing);
        }
        msgs.push(stamp_new(Message::synthetic(marker.into())));
    });
}
