//! Cooperative cancellation with parent-to-child propagation.
//!
//! `CancelTrigger` fires on Drop, so cleanup happens even if the trigger is forgotten.
//! `cancelled()` uses a double-check around the `Notified` future to close the TOCTOU window between flag read and registration.
//! A parent holds its children weakly and fires them itself, so propagation needs no background task and a dropped child leaves nothing behind.

use std::collections::HashMap;
use std::future::Future;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, Weak};

use tokio::sync::Notify;

#[derive(Default)]
struct Shared {
    cancelled: AtomicBool,
    event: Notify,
    children: Mutex<Vec<Weak<Shared>>>,
}

impl Shared {
    fn fire(&self) {
        self.cancelled.store(true, Ordering::Release);
        self.event.notify_waiters();
        let children = std::mem::take(&mut *self.children());
        for child in children.iter().filter_map(Weak::upgrade) {
            child.fire();
        }
    }

    fn children(&self) -> MutexGuard<'_, Vec<Weak<Shared>>> {
        self.children.lock().unwrap_or_else(|e| e.into_inner())
    }
}

#[derive(Clone)]
pub struct CancelToken(Arc<Shared>);

pub struct CancelTrigger(Arc<Shared>);

/// Fires a token it does not own: dropping it fires nothing.
#[derive(Clone)]
pub struct CancelHandle(Weak<Shared>);

impl CancelToken {
    pub fn new() -> (CancelTrigger, Self) {
        let shared = Arc::<Shared>::default();
        (CancelTrigger(Arc::clone(&shared)), Self(shared))
    }

    pub fn none() -> Self {
        Self(Arc::default())
    }

    pub fn is_cancelled(&self) -> bool {
        self.0.cancelled.load(Ordering::Acquire)
    }

    pub async fn race<T>(&self, future: impl Future<Output = T>) -> Result<T, String> {
        if self.is_cancelled() {
            return Err("cancelled".into());
        }
        tokio::select! {
            output = future => Ok(output),
            () = self.cancelled() => Err("cancelled".into()),
        }
    }

    pub async fn cancelled(&self) {
        loop {
            if self.is_cancelled() {
                return;
            }
            let notified = self.0.event.notified();
            if self.is_cancelled() {
                return;
            }
            notified.await;
        }
    }

    pub fn child(&self) -> (CancelTrigger, Self) {
        let (child_trigger, child_token) = Self::new();
        self.adopt(&child_token);
        (child_trigger, child_token)
    }

    /// A child with no trigger of its own: only a parent fires it.
    pub fn follower(&self) -> Self {
        let token = Self::none();
        self.adopt(&token);
        token
    }

    /// Makes {child} fire with this token, as well as with whatever already
    /// fires it.
    ///
    /// The flag is checked under the children lock, and `fire` raises the
    /// flag before it takes that lock. So a child linked while the parent is
    /// firing is either in the list `fire` drains or sees the flag here.
    pub fn adopt(&self, child: &CancelToken) {
        let mut children = self.0.children();
        if self.is_cancelled() {
            child.0.fire();
        } else {
            children.retain(|child| child.strong_count() > 0);
            children.push(Arc::downgrade(&child.0));
        }
    }

    /// Removes this token from {parent}'s children, so {parent} firing no
    /// longer reaches it. Mirrors [`adopt`](Self::adopt): under a parent that
    /// already fired, this token is fired here, so it never escapes a cancel
    /// that `fire` has not drained yet.
    pub fn unlink(&self, parent: &CancelToken) {
        let mut children = parent.0.children();
        if parent.is_cancelled() {
            self.0.fire();
            return;
        }
        let own = Arc::as_ptr(&self.0);
        children.retain(|child| child.strong_count() > 0 && child.as_ptr() != own);
    }
}

impl CancelTrigger {
    pub fn cancel(self) {
        self.0.fire();
    }

    /// Whether dropping this trigger is what fires {token}. A registry keeps
    /// the triggers and hands out the tokens, so this is how an owner finds its
    /// own row again without an id that somebody else could reuse.
    pub fn fires(&self, token: &CancelToken) -> bool {
        Arc::ptr_eq(&self.0, &token.0)
    }

    /// True once this trigger or a parent of its token fired.
    pub fn is_cancelled(&self) -> bool {
        self.0.cancelled.load(Ordering::Acquire)
    }

    pub fn handle(&self) -> CancelHandle {
        CancelHandle(Arc::downgrade(&self.0))
    }

    pub fn token(&self) -> CancelToken {
        CancelToken(Arc::clone(&self.0))
    }
}

impl CancelHandle {
    pub fn fire(&self) {
        if let Some(shared) = self.0.upgrade() {
            shared.fire();
        }
    }
}

impl Drop for CancelTrigger {
    fn drop(&mut self) {
        self.0.fire();
    }
}

/// Names one registration inside a key's list so its owner can retire it
/// without disturbing the others registered under the same key.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct CancelSlot(u64);

enum Registration {
    /// Dropping it fires the token of the session that registered it.
    Owned(CancelTrigger),
    /// The session owns its trigger, so only an explicit cancel fires it.
    Handle(CancelHandle),
}

impl Registration {
    fn fire(self) {
        match self {
            Self::Owned(trigger) => trigger.cancel(),
            Self::Handle(handle) => handle.fire(),
        }
    }
}

#[derive(Default)]
struct Entry {
    registrations: Vec<(CancelSlot, Registration)>,
    cancelled: bool,
}

/// Triggers grouped under an id a user can name and stop from the outside. One
/// subagent tool call can open several sessions under a single `tool_use_id`,
/// and cancelling that id has to reach all of them, even the ones opened after
/// the cancel.
///
/// So the mark lives on the id until [`cancel_all`](Self::cancel_all) drains
/// the whole map or [`revive`](Self::revive) lifts it. Clearing it when the
/// last sibling retires would lose the cancels that land while the id sits
/// empty, which it does before the first session registers and again between
/// two sessions one tool call opens back to back.
pub struct CancelMap<K> {
    entries: Mutex<HashMap<K, Entry>>,
    next_slot: AtomicU64,
}

impl<K: Eq + std::hash::Hash> Default for CancelMap<K> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K: Eq + std::hash::Hash> CancelMap<K> {
    pub fn new() -> Self {
        Self {
            entries: Mutex::new(HashMap::new()),
            next_slot: AtomicU64::new(0),
        }
    }

    /// Registers {trigger} under {id}, alongside any already there, and
    /// returns the slot to hand back to [`retire`](Self::retire).
    pub fn insert(&self, id: K, trigger: CancelTrigger) -> CancelSlot {
        self.register(id, Registration::Owned(trigger))
    }

    /// Like [`insert`](Self::insert), but the map never owns the token's
    /// lifetime: retiring or [`cancel_all`](Self::cancel_all) leave it running.
    pub fn insert_handle(&self, id: K, handle: CancelHandle) -> CancelSlot {
        self.register(id, Registration::Handle(handle))
    }

    fn register(&self, id: K, registration: Registration) -> CancelSlot {
        let mut map = self.lock();
        let slot = CancelSlot(self.next_slot.fetch_add(1, Ordering::Relaxed));
        let entry = map.entry(id).or_default();
        if entry.cancelled {
            registration.fire();
        } else {
            entry.registrations.push((slot, registration));
        }
        slot
    }

    /// Retires one registration: an owned trigger is dropped, which fires it,
    /// a handle is forgotten. Siblings and the id's cancelled mark stay.
    pub fn retire(&self, id: &K, slot: CancelSlot) {
        let mut map = self.lock();
        let Some(entry) = map.get_mut(id) else {
            return;
        };
        entry
            .registrations
            .retain(|&(registered, _)| registered != slot);
    }

    /// Cancels every registration under {id} and marks the id, so a session
    /// registering under it later is born cancelled too.
    pub fn cancel(&self, id: K) {
        let mut map = self.lock();
        let entry = map.entry(id).or_default();
        entry.cancelled = true;
        for (_, registration) in entry.registrations.drain(..) {
            registration.fire();
        }
    }

    /// A plugin that loads again needs this, or every task it starts would be
    /// born cancelled.
    pub fn revive(&self, id: &K) {
        if let Some(entry) = self.lock().get_mut(id) {
            entry.cancelled = false;
        }
    }

    /// The run that owned these is over: stop the owned triggers, forget the
    /// handles without firing them, and drop the marks, so no cancel of this
    /// run leaks into the next one. A handle's session that is still bound to
    /// the run dies through the token chain anyway, and a moved one must live.
    pub fn cancel_all(&self) {
        self.lock().clear();
    }

    fn lock(&self) -> MutexGuard<'_, HashMap<K, Entry>> {
        self.entries.lock().unwrap_or_else(|e| e.into_inner())
    }
}
