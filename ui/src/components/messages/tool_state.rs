//! Buf-watching bookkeeping for tool rows.
//!
//! A tool's output can stream into a shared buffer while it runs, and once it
//! settles the last frame is kept as a baked [`BufferSnapshot`] so the row can
//! be redrawn without re-running the tool. This module owns the *bookkeeping*
//! half of that lifecycle: which bufs are live, which finished ones are still
//! watched for warm clicks, and the re-bake bookkeeping. The panel that
//! renders the rows owns the snapshot store and the segment rebuild.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;

use agent::{BufWatch, SharedBuf};
use lua::WARM_TOOL_CAP;

use super::{DisplayMessage, DisplayRole};
use crate::theme;

/// Buf-watching bookkeeping for tool rows, kept apart from the
/// [`MessagesPanel`](super::MessagesPanel) that renders them.
pub(super) struct ToolState {
    /// Bufs of rows that stream, kept apart from `watched_bufs` by
    /// [`Self::sync_buf`] alone.
    live_bufs: HashMap<String, BufWatch>,
    /// Bufs of finished tools we keep polling so runtime-side warm
    /// clicks stay visible. Purely local: every finished-tool click
    /// carries a restore fallback, so we never track the runtime's
    /// warm cache.
    watched_bufs: VecDeque<(String, BufWatch)>,
    /// One re-bake per tool per generation; `snapshot_theme_gen`
    /// only bumps when colors actually land.
    rebake_requested: HashMap<String, u64>,
    /// Calls whose restore waits until their segment nears the viewport, so
    /// loading a long transcript costs what is on screen, not every call in
    /// it. Ids only: the item is built when it goes out, so the output of a
    /// call nobody scrolls to is never copied.
    pending_restores: HashSet<String>,
    /// Per-tool log of post-completion click rows, replayed on restore.
    lua_clicks: HashMap<String, Vec<usize>>,
    theme_generation: u64,
}

impl ToolState {
    pub(super) fn new() -> Self {
        Self {
            live_bufs: HashMap::new(),
            watched_bufs: VecDeque::new(),
            rebake_requested: HashMap::new(),
            pending_restores: HashSet::new(),
            lua_clicks: HashMap::new(),
            theme_generation: theme::generation(),
        }
    }

    pub(super) fn clear(&mut self) {
        self.live_bufs.clear();
        self.watched_bufs.clear();
        self.rebake_requested.clear();
        self.pending_restores.clear();
        self.lua_clicks.clear();
    }

    /// The buf a running tool streams into, live or still watched.
    pub(super) fn live_buf(&self, tool_id: &str) -> Option<Arc<SharedBuf>> {
        self.live_bufs
            .get(tool_id)
            .or_else(|| {
                self.watched_bufs
                    .iter()
                    .find_map(|(id, watch)| (id == tool_id).then_some(watch))
            })
            .map(|watch| Arc::clone(watch.buf()))
    }

    pub(super) fn watching(&self, tool_id: &str) -> bool {
        self.watched_bufs.iter().any(|(id, _)| id == tool_id)
    }

    pub(super) fn stop_watching(&mut self, tool_id: &str) {
        self.watched_bufs.retain(|(id, _)| id != tool_id);
    }

    /// A buf that comes before its row stays live until the row settles it,
    /// see [`Self::sync_buf`]. A part's tab registers the same buf again on
    /// every report.
    pub(super) fn register_live_buf(&mut self, id: String, body: Arc<SharedBuf>) {
        self.stop_watching(&id);
        self.live_bufs.insert(id, BufWatch::new(body));
    }

    /// Files {id}'s buf by what its row is now, after flushing its last
    /// lines: in `live_bufs` while the row [streams](DisplayMessage::streams),
    /// else last in the capped watched set. Whatever changes whether a row
    /// streams calls this, so a buf is live exactly while its call writes
    /// to it: none outlives its call, and no cap evicts one still in use.
    /// Returns the changed snapshot for {id}, if any, plus whether {id} had
    /// a buf at all.
    pub(super) fn sync_buf(&mut self, id: &str, streams: bool) -> (bool, Option<agent::BufferSnapshot>) {
        let watch = self.live_bufs.remove(id).or_else(|| {
            let pos = self
                .watched_bufs
                .iter()
                .position(|(watched, _)| watched == id)?;
            self.watched_bufs.remove(pos).map(|(_, watch)| watch)
        });
        let Some(mut watch) = watch else {
            return (false, None);
        };
        let snapshot = watch.changed();
        if streams {
            self.live_bufs.insert(id.to_owned(), watch);
        } else {
            self.watched_bufs.push_back((id.to_owned(), watch));
            if self.watched_bufs.len() > WARM_TOOL_CAP {
                self.watched_bufs.pop_front();
            }
        }
        (true, snapshot)
    }

    /// Live snapshots (`None`) get the panel's current generation.
    /// Re-bake replies are monotonic: drop if something newer landed.
    pub(super) fn resolve_snapshot_gen(
        &self,
        incoming: Option<u64>,
        applied: Option<u64>,
    ) -> Option<u64> {
        let Some(incoming_gen) = incoming else {
            return Some(self.theme_generation);
        };
        match applied {
            Some(applied_gen) if applied_gen > incoming_gen => None,
            _ => Some(incoming_gen),
        }
    }

    pub(super) fn current_snapshot_gen(&self, tool_id: &str, messages: &[DisplayMessage]) -> Option<u64> {
        find_tool_msg(messages, tool_id).map(|m| m.snapshot_theme_gen)
    }

    pub(super) fn has_snapshot(&self, tool_id: &str, messages: &[DisplayMessage]) -> bool {
        find_tool_msg(messages, tool_id).is_some_and(|m| m.render_snapshot.is_some())
    }

    pub(super) fn mark_rebake(&mut self, tool_id: &str, current_gen: u64) {
        self.rebake_requested.retain(|_, g| *g >= current_gen);
        self.rebake_requested.insert(tool_id.to_owned(), current_gen);
    }

    pub(super) fn needs_rebake(&self, tool_id: &str, stale: bool, current_gen: u64) -> bool {
        stale && self.rebake_requested.get(tool_id) != Some(&current_gen)
    }

    /// Polls every live and watched buf for changes. Returns the changed
    /// snapshots, in no particular order.
    pub(super) fn poll_bufs(&mut self) -> Vec<(String, agent::BufferSnapshot)> {
        self.live_bufs
            .iter_mut()
            .chain(
                self.watched_bufs
                    .iter_mut()
                    .map(|(id, watch)| (&*id, watch)),
            )
            .filter_map(|(id, watch)| watch.changed().map(|snapshot| (id.clone(), snapshot)))
            .collect()
    }

    pub(super) fn theme_generation(&self) -> u64 {
        self.theme_generation
    }

    pub(super) fn set_theme_generation(&mut self, g: u64) {
        self.theme_generation = g;
    }

    pub(super) fn lua_clicks(&self) -> &HashMap<String, Vec<usize>> {
        &self.lua_clicks
    }

    pub(super) fn lua_clicks_mut(&mut self) -> &mut HashMap<String, Vec<usize>> {
        &mut self.lua_clicks
    }

    pub(super) fn pending_restores_take(&mut self, tool_id: &str) -> Option<String> {
        self.pending_restores.take(tool_id)
    }

    pub(super) fn pending_restores_remove(&mut self, tool_id: &str) {
        self.pending_restores.remove(tool_id);
    }

    pub(super) fn set_pending_restores(&mut self, ids: HashSet<String>) {
        self.pending_restores = ids;
    }
}

pub(super) fn find_tool_msg<'a>(
    messages: &'a [DisplayMessage],
    tool_id: &str,
) -> Option<&'a DisplayMessage> {
    messages
        .iter()
        .rev()
        .find(|m| matches!(&m.role, DisplayRole::Tool(t) if t.id == tool_id))
}

pub(super) fn find_tool_msg_mut<'a>(
    messages: &'a mut [DisplayMessage],
    tool_id: &str,
) -> Option<&'a mut DisplayMessage> {
    messages
        .iter_mut()
        .rev()
        .find(|m| matches!(&m.role, DisplayRole::Tool(t) if t.id == tool_id))
}