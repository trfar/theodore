//! Background tasks of a chat: subagent sessions a plugin opened by chat
//! session id instead of a tool ctx, and tool calls moved off their turn
//! (Ctrl+B, `expire = "background"`). One lives until the first of: its work
//! ends, the Lua task that opened it ends (only under task scope), its chat
//! session ends, its plugin unloads ([`Kind::Agent`] only), the run it
//! reports to ends, or the user or the model stops it.
//! The agent loop never knows about them, so a turn ending or a rewind that
//! respawns the loop leaves them running.

use std::collections::HashMap;
use std::mem;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use agent::cancel::{CancelHandle, CancelToken, CancelTrigger};
use agent::{
    Activity, AgentEvent, AgentInput, AgentSeed, BackgroundNotice, Cutter, Delivery, EndReason,
    Envelope, MovedTrigger, SessionControl, SessionMailbox, TaskEnd, TaskLabel, ToolDoneEvent,
    result_notice,
};
use storage::id::ProjectId;
use mlua::Lua;
use serde::Serialize;
use tokio::sync::mpsc::UnboundedSender;
use tokio::sync::oneshot;
use tokio::time::{Instant, timeout_at};

use crate::api::session::not_live;
use crate::api::util::command::UiAction;

pub(crate) const NONE_RUNNING: &str = "none running";
pub(crate) const NO_RUNNING_TASK: &str = "no running background task";
pub(crate) const NO_RUNNING_SUBAGENT: &str = "no running background subagent with id";
const RUNNING_LIST: &str = "running:";
pub(crate) const RUN_ENDED: &str = "the run this call reports to has ended";
const TASK_EVENT_RUN_ID: u64 = 0;

/// What an entry is. This alone decides what ends it (besides a stop or its
/// chat ending) and how the model reaches it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    /// A session a plugin opened by chat session id. Ends when its plugin
    /// unloads. The model never reaches it.
    Agent,
    /// A session opened under moved call `parent`, like a `task` in a
    /// `batch`. The model reaches it by its own id or by `parent`, and the
    /// call's result carries what it did. Survives its plugin's unload, as
    /// the call does.
    Nested { parent: String },
    /// A moved tool call. Survives its plugin's unload, as an in-flight call
    /// does.
    Call { tool: Arc<str> },
}

/// How retiring an entry reaches its work.
pub(crate) enum Fire {
    /// The registry owns the work's trigger: dropping it fires.
    Owned(#[expect(dead_code, reason = "held: dropping it fires the work")] CancelTrigger),
    /// A moved call: dropping it is a stop, unless [`Self::finish`] ran first.
    Call(MovedTrigger),
    /// Somebody else owns the trigger (a session stub under a moved call).
    Handle(CancelHandle),
}

impl Fire {
    /// Hands back the live trigger, which fires the work when the caller drops
    /// it outside the lock. An inert one stays behind, so the entry can wait
    /// for its final reply.
    fn disarm(&mut self) -> Self {
        mem::replace(self, Self::Owned(CancelToken::new().0))
    }

    fn finish(&self) {
        if let Self::Call(trigger) = self {
            trigger.finish();
        }
    }
}

impl Drop for Fire {
    fn drop(&mut self) {
        if let Self::Handle(handle) = self {
            handle.fire();
        }
    }
}

pub(crate) struct BackgroundTask {
    pub(crate) info: BackgroundInfo,
    pub(crate) session: ProjectId,
    /// `None` under session scope: nothing but the chat and the plugin ends it.
    pub(crate) task: Option<u64>,
    /// Who stopped it. Only [`Self::stop`] writes it, the first stop sticks,
    /// and it is written before the cancel fires, so the work cut short can
    /// tell who did it.
    pub(crate) stopped: Option<Cutter>,
    /// The subagent session it runs. A session's own entry has it from the
    /// start. A moved `task` call gets it when the session it runs under the
    /// call's id attaches.
    pub(crate) control: Option<Arc<SessionControl>>,
    /// A moved call whose final reply exists: only dispatch's output layers
    /// stand between it and [`BackgroundTasks::deliver`].
    pub(crate) replied: bool,
    pub(crate) cancel: Fire,
    /// Where a moved call reports: the mailbox of the run that made it, kept
    /// open while the work is out, so the run's receipt survives an agent
    /// respawn.
    pub(crate) mailbox: Option<SessionMailbox>,
}

impl BackgroundTask {
    fn is_call(&self) -> bool {
        matches!(self.info.kind, Kind::Call { .. })
    }

    fn has_final(&self) -> bool {
        self.is_call() && self.replied
    }

    fn stop(&mut self, by: Cutter) {
        let by = *self.stopped.get_or_insert(by);
        if let Some(control) = &self.control {
            control.end(EndReason::Stopped(by));
        }
    }

    /// The session a moved call runs under its own id, opened before or after
    /// the move. A stop that came first ends it too.
    pub(crate) fn attach(&mut self, control: Arc<SessionControl>) {
        if let Some(by) = self.stopped {
            control.end(EndReason::Stopped(by));
        }
        self.control = Some(control);
    }

    fn label(&self, tool: &str) -> TaskLabel {
        TaskLabel::new(tool, Some(&self.info.name))
    }

    /// Only a moved call holds a receipt, so a session entry has nothing to
    /// report.
    fn report_lost(&self, mailbox: &SessionMailbox) {
        if let Kind::Call { tool } = &self.info.kind {
            mailbox.lose(&self.info.id, &self.label(tool));
        }
    }

    fn reports_to(&self, mailbox: ProjectId) -> bool {
        self.mailbox
            .as_ref()
            .is_some_and(|own| own.session_id() == mailbox)
    }

    /// The one rule for what the model may reach: only tasks that report to
    /// the mailbox of its run (`asker`). Outside a run (`None`) it reaches
    /// nothing.
    fn answers(&self, asker: Option<ProjectId>) -> bool {
        asker.is_some_and(|asker| self.reports_to(asker))
    }

    fn parent(&self) -> Option<&str> {
        match &self.info.kind {
            Kind::Nested { parent } => Some(parent),
            Kind::Agent | Kind::Call { .. } => None,
        }
    }

    fn live_session(&self) -> Option<&Arc<SessionControl>> {
        self.control
            .as_ref()
            .filter(|control| control.ended().is_none())
    }

    /// The live session `asker` may read and message.
    fn session_for(&self, asker: Option<ProjectId>) -> Option<&Arc<SessionControl>> {
        self.live_session().filter(|_| self.answers(asker))
    }

    /// What `asker` may end with `task_stop`: a call until its stop, a nested
    /// session until it ends.
    fn stoppable_by(&self, asker: Option<ProjectId>) -> bool {
        self.answers(asker)
            && match &self.info.kind {
                Kind::Call { .. } => self.stopped.is_none(),
                Kind::Nested { .. } => self.live_session().is_some(),
                Kind::Agent => false,
            }
    }

    /// The notice text the model reads, the line the transcript shows, and
    /// how the task ended.
    fn notice(&self, done: &ToolDoneEvent, output: &str) -> (String, String, TaskEnd) {
        let tool = match &self.info.kind {
            Kind::Call { tool } => tool,
            Kind::Agent | Kind::Nested { .. } => &done.tool,
        };
        result_notice(
            &self.label(tool),
            &self.info.id,
            done.is_error,
            self.stopped.is_some(),
            output,
        )
    }
}

/// What `theodore.task.stop(ctx)` hands Lua. `output` is missing when the final
/// reply was late, or there is none to wait for (`parent` is set). `name` is
/// how the user knows the task, since the model only knows its id.
#[derive(Debug, PartialEq, Serialize)]
pub(crate) struct ModelStop {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) output: Option<String>,
    pub(crate) name: String,
    /// The moved call a nested session ran under, whose result carries what
    /// the session did.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) parent: Option<String>,
}

/// What `theodore.agent.list()` and `/tasks` show.
#[derive(Clone)]
pub(crate) struct BackgroundInfo {
    pub(crate) id: String,
    pub(crate) plugin: Arc<str>,
    /// A moved call's start summary.
    pub(crate) name: String,
    pub(crate) kind: Kind,
    pub(crate) started_at: u64,
}

/// The one owner of a moved call's end, handed to dispatch as the call's
/// `land`. A final reply delivers, a reply that never comes reports the call
/// lost, and dropping it unlanded (its receipt never reached the model)
/// abandons the call. Each of these and [`BackgroundTasks::lose_all`] takes
/// the entry under one lock, so exactly one settles the receipt.
pub(crate) struct MovedEnd {
    registry: BackgroundTasks,
    id: String,
    ui: Option<UnboundedSender<UiAction>>,
    landed: bool,
}

impl MovedEnd {
    pub(crate) fn new(
        registry: BackgroundTasks,
        id: String,
        ui: Option<UnboundedSender<UiAction>>,
    ) -> Self {
        Self {
            registry,
            id,
            ui,
            landed: false,
        }
    }

    /// A lost call never sends a final result, so nothing else would end its
    /// tab. Only the one that settles the receipt tells it, so it hears once.
    pub(crate) fn land(mut self, done: Option<ToolDoneEvent>) {
        self.landed = true;
        let ui = self.ui.take();
        let Some(done) = done else {
            if let Some(session) = self.registry.lose(&self.id)
                && let Some(ui) = ui
            {
                let _ = ui.send(UiAction::PluginTaskEnded {
                    session,
                    id: self.id.clone(),
                    end: TaskEnd::Lost,
                });
            }
            return;
        };
        self.registry.deliver(&self.id, done, ui);
    }
}

impl Drop for MovedEnd {
    fn drop(&mut self) {
        if !self.landed {
            self.registry.abandon(&self.id);
        }
    }
}

/// Each session handle keeps a clone, and a handle dropped mid-prompt can
/// close from another thread, hence the `Mutex`.
#[derive(Clone, Default)]
pub(crate) struct BackgroundTasks {
    entries: Arc<Mutex<Vec<BackgroundTask>>>,
    /// The model's `task_stop`, parked until the final reply of the call it
    /// stopped. Whoever removes the sender decides who gets the output.
    /// Locked after `entries` when both are, never the other way round.
    waiters: Arc<Mutex<HashMap<String, oneshot::Sender<String>>>>,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

fn is_running_call(entry: &BackgroundTask) -> bool {
    entry.is_call() && entry.stopped.is_none()
}

/// A missed id names what does run, so a model that guessed wrong can fix it
/// by itself.
fn not_found<'a>(
    head: &str,
    id: &str,
    running: impl Iterator<Item = &'a BackgroundTask>,
) -> String {
    let running: Vec<_> = running
        .map(|e| format!("{} ({})", e.info.id, e.info.name))
        .collect();
    let running = if running.is_empty() {
        NONE_RUNNING.to_owned()
    } else {
        format!("{RUNNING_LIST} {}", running.join(", "))
    };
    format!("{head} {id}; {running}")
}

fn subagent_not_found(entries: &[BackgroundTask], asker: Option<ProjectId>, id: &str) -> String {
    let running = entries.iter().filter(|e| e.session_for(asker).is_some());
    not_found(NO_RUNNING_SUBAGENT, id, running)
}

impl BackgroundTasks {
    pub(crate) fn of(lua: &Lua) -> Self {
        if let Some(registry) = lua.app_data_ref::<Self>() {
            return registry.clone();
        }
        let registry = Self::default();
        lua.set_app_data(registry.clone());
        registry
    }

    /// The caller found the seed a while ago, and the chat session may have
    /// ended since, back when `end_session` had nothing of ours to cancel. So
    /// we look again under the lock `end_session` takes, or the entry would
    /// outlive its chat session. The same goes for the run a moved call
    /// reports to: [`Self::end_mailbox`] closes its mailbox before it takes
    /// this lock. A moved call's receipt is tracked from here until
    /// [`Self::deliver`] settles it.
    pub(crate) fn register(&self, entry: BackgroundTask) -> Result<(), String> {
        let mut entries = self.locked();
        if AgentSeed::live(entry.session).is_none() {
            return Err(not_live(entry.session));
        }
        if entry.is_call()
            && let Some(mailbox) = &entry.mailbox
            && !mailbox.track(&entry.info.id)
        {
            return Err(RUN_ENDED.to_owned());
        }
        entries.push(entry);
        Ok(())
    }

    pub(crate) fn update(&self, id: &str, apply: impl FnOnce(&mut BackgroundTask)) {
        if let Some(entry) = self.locked().iter_mut().find(|e| e.info.id == id) {
            apply(entry);
        }
    }

    pub(crate) fn stopped_by(&self, id: &str) -> Option<Cutter> {
        self.locked().iter().find(|e| e.info.id == id)?.stopped
    }

    /// Where moved call `id` reports, which the sessions it runs report to as
    /// well, so its caller reaches them too.
    pub(crate) fn mailbox(&self, id: &str) -> Option<SessionMailbox> {
        self.locked()
            .iter()
            .find(|e| e.info.id == id)?
            .mailbox
            .clone()
    }

    /// Live subagent `id`, if the run reading mailbox `asker` reaches it by
    /// [`BackgroundTask::answers`].
    pub(crate) fn subagent(
        &self,
        asker: Option<ProjectId>,
        id: &str,
    ) -> Result<Arc<SessionControl>, String> {
        let entries = self.locked();
        entries
            .iter()
            .filter(|e| e.info.id == id)
            .find_map(|e| e.session_for(asker))
            .cloned()
            .ok_or_else(|| subagent_not_found(&entries, asker, id))
    }

    /// Sends to every live subagent `asker` reaches by `id`: its own id, or
    /// the moved call it is nested in, so a batch's id reaches each session
    /// in it. Returns the names of those it reached.
    pub(crate) fn send(
        &self,
        asker: Option<ProjectId>,
        id: &str,
        input: impl Fn() -> AgentInput,
        delivery: Delivery,
    ) -> Result<Vec<String>, String> {
        let targets: Vec<_> = self
            .locked()
            .iter()
            .filter(|e| e.info.id == id || e.parent() == Some(id))
            .filter_map(|e| Some((Arc::clone(e.session_for(asker)?), e.info.name.clone())))
            .collect();
        let mut names = Vec::with_capacity(targets.len());
        for (control, name) in targets {
            if control.send(input(), delivery).is_ok() {
                names.push(name);
            }
        }
        if names.is_empty() {
            // Each target may have ended between the lookup and the send, so
            // list again to show what still runs.
            return Err(subagent_not_found(&self.locked(), asker, id));
        }
        Ok(names)
    }

    pub(crate) fn remove(&self, id: &str) {
        self.extract(|e| e.info.id == id);
    }

    /// The stop is recorded before the work is cut short, so the work sees
    /// who stopped it. A moved call stays listed until [`Self::deliver`],
    /// which needs its session, plugin and stop. Its work is fired right away,
    /// outside the lock.
    pub(crate) fn stop(&self, id: &str, by: Cutter) {
        let fired = {
            let mut entries = self.locked();
            let Some(entry) = entries.iter_mut().find(|e| e.info.id == id) else {
                return;
            };
            entry.stop(by);
            entry.is_call().then(|| entry.cancel.disarm())
        };
        if fired.is_none() {
            self.remove(id);
        }
    }

    /// The model's stop of one of the calls it moved, those reporting to its
    /// run's `mailbox` (`None` outside a run: it moved none), or of a session
    /// nested in one. Waits up to `wait` for a call's final reply and returns
    /// its text, and then the run gets no notice of the end. When the reply
    /// is late this returns no output, and the reply still reaches the run as
    /// a quiet notice. A nested session returns at once: its call reports it.
    pub(crate) async fn stop_by_model(
        &self,
        mailbox: Option<ProjectId>,
        id: &str,
        wait: Duration,
    ) -> Result<ModelStop, String> {
        // Armed before the stop fires, so a call that ignores the stop is
        // abandoned (cancel + the same wait) only after this gives up.
        let deadline = Instant::now() + wait;
        let (reply, mut stopped) = self.begin_model_stop(mailbox, id)?;
        let Some(mut reply) = reply else {
            return Ok(stopped);
        };
        let arrived = timeout_at(deadline, &mut reply)
            .await
            .ok()
            .and_then(Result::ok);
        stopped.output = arrived.or_else(|| {
            lock(&self.waiters).remove(id);
            reply.try_recv().ok()
        });
        Ok(stopped)
    }

    /// The final reply to wait on, which only a call has, and the stop so
    /// far.
    fn begin_model_stop(
        &self,
        mailbox: Option<ProjectId>,
        id: &str,
    ) -> Result<(Option<oneshot::Receiver<String>>, ModelStop), String> {
        let (reply, stopped) = {
            let entries = self.locked();
            let stoppable = || entries.iter().filter(|e| e.stoppable_by(mailbox));
            let Some(target) = stoppable().find(|e| e.info.id == id) else {
                return Err(not_found(NO_RUNNING_TASK, id, stoppable()));
            };
            // `deliver` needs this lock too. Parking the waiter before we let
            // go means a final reply can't land in the gap and go unseen.
            let reply = target.is_call().then(|| {
                let (waiter, reply) = oneshot::channel();
                lock(&self.waiters).insert(id.to_owned(), waiter);
                reply
            });
            let stopped = ModelStop {
                output: None,
                name: target.info.name.clone(),
                parent: target.parent().map(str::to_owned),
            };
            (reply, stopped)
        };
        self.stop(id, Cutter::Parent);
        Ok((reply, stopped))
    }

    /// The final reply of a moved call: settles its receipt in the run it
    /// reports to, closes its task tab and retires the entry, which ends the
    /// call but not what it left running past its reply. A model's
    /// `task_stop` that is waiting takes the output instead of the run
    /// getting a notice. Needs no Lua host, so it can land after the host
    /// died.
    pub(crate) fn deliver(
        &self,
        id: &str,
        done: ToolDoneEvent,
        ui: Option<UnboundedSender<UiAction>>,
    ) {
        let Some(task) = self.take(id) else {
            tracing::debug!(id, "final reply of a background task that already settled");
            return;
        };
        task.cancel.finish();
        if let Some(mailbox) = &task.mailbox {
            let output = done.output.as_text();
            if self.hand_to_waiter(id, &output) {
                mailbox.settle(id, None);
            } else {
                let (text, display, end) = task.notice(&done, &output);
                mailbox.settle(
                    id,
                    Some(BackgroundNotice {
                        text,
                        display: Some(&display),
                        wake: task.stopped.is_none(),
                        end,
                        markdown: done.output.is_markdown(),
                    }),
                );
            }
        }
        if let Some(ui) = ui {
            // A killed process usually exits with an error, so the tab hears
            // of the stop first and ends cancelled, not failed.
            if task.stopped.is_some() {
                let _ = ui.send(UiAction::PluginTaskEnded {
                    session: task.session,
                    id: id.to_owned(),
                    end: TaskEnd::Cancelled,
                });
            }
            for event in [
                AgentEvent::ToolDone(Box::new(done)),
                AgentEvent::StreamClosed,
            ] {
                let _ = ui.send(UiAction::PluginTaskEvent {
                    session: task.session,
                    plugin: Arc::clone(&task.info.plugin),
                    envelope: Box::new(Envelope {
                        event,
                        subagent: None,
                        run_id: TASK_EVENT_RUN_ID,
                    }),
                });
            }
        }
    }

    /// Sends the model the result of {part} of moved call `id` now, while the
    /// rest keeps running. It is worded like the final reply of a call that
    /// moved alone, so the transcript reads the same either way. A part that
    /// ran as subagent `task` is named by that id, the one the receipt gave
    /// it, so the model can tell which of its tasks ended. Says `false` once
    /// the call stopped or has its final reply, because that reply will carry
    /// the part and explain the stop. Also `false` when nothing waits on `id`
    /// any more.
    pub(crate) fn report_part(
        &self,
        id: &str,
        task: Option<&str>,
        part: &TaskLabel,
        failed: bool,
        output: &str,
        markdown: bool,
    ) -> bool {
        let Some(mailbox) = self
            .locked()
            .iter()
            .find(|e| e.info.id == id && is_running_call(e) && !e.has_final())
            .and_then(|e| e.mailbox.clone())
        else {
            return false;
        };
        let named = task.unwrap_or(id);
        let (text, display, end) = result_notice(part, named, failed, false, output);
        mailbox.report_part(
            id,
            BackgroundNotice {
                text,
                display: Some(&display),
                wake: true,
                end,
                markdown,
            },
        )
    }

    /// Marks the final reply of moved call `id` as existing, so a host dying
    /// from here on leaves the call to [`Self::deliver`].
    pub(crate) fn final_ready(&self, id: &str) {
        self.update(id, |e| e.replied = true);
    }

    /// Takes the entry out whole, so whoever gets it is the one that settles
    /// it.
    fn take(&self, id: &str) -> Option<BackgroundTask> {
        let mut entries = self.locked();
        let at = entries.iter().position(|e| e.info.id == id)?;
        Some(entries.remove(at))
    }

    /// Under the lock the timeout path takes to withdraw, so the output goes to
    /// exactly one of the stop and the run's mailbox.
    fn hand_to_waiter(&self, id: &str, output: &str) -> bool {
        lock(&self.waiters)
            .remove(id)
            .is_some_and(|waiter| waiter.send(output.to_owned()).is_ok())
    }

    /// A moved call whose receipt never reached the model: the dispatcher
    /// dropped it, and with it the tail that lands the final reply. The work
    /// ends as if it never moved, and its receipt cannot come back as lost on
    /// resume.
    pub(crate) fn abandon(&self, id: &str) {
        self.settle_unanswered(
            |e| e.info.id == id,
            |task, mailbox| {
                mailbox.forget(&task.info.id);
            },
        );
    }

    /// A moved call whose work ended without a final reply, its Lua task
    /// gone with the host or a panic. Returns its chat session, or `None`
    /// when something else settled it first.
    pub(crate) fn lose(&self, id: &str) -> Option<ProjectId> {
        self.settle_unanswered(|e| e.info.id == id, BackgroundTask::report_lost)
            .pop()
    }

    pub(crate) fn end_session(&self, session: ProjectId) {
        self.retire(|e| e.session == session);
    }

    /// The run reading `mailbox` is gone, so its moved calls have nobody to
    /// report to: they stop, and no call can move there any more.
    pub(crate) fn end_mailbox(&self, mailbox: &SessionMailbox) {
        mailbox.close();
        let id = mailbox.session_id();
        self.retire(|e| e.reports_to(id));
    }

    pub(crate) fn end_task(&self, task: u64) {
        self.retire(|e| e.task == Some(task));
    }

    /// Moved calls and the sessions nested in them outlive their plugin's
    /// unload, as in-flight calls do.
    pub(crate) fn end_plugin(&self, plugin: &str) {
        self.retire(|e| e.info.kind == Kind::Agent && &*e.info.plugin == plugin);
    }

    /// The host shut down (`/reload`, exit) and every task died with its
    /// executor, moved calls included. A run holding a receipt for one would
    /// otherwise wait on it for the rest of the process. A call whose final
    /// reply already exists is left to [`Self::deliver`].
    pub(crate) fn lose_all(&self) {
        self.settle_unanswered(|e| !e.has_final(), BackgroundTask::report_lost);
    }

    /// Returns the chat sessions of the entries it settled.
    fn settle_unanswered(
        &self,
        doomed: impl Fn(&BackgroundTask) -> bool,
        settle: impl Fn(&BackgroundTask, &SessionMailbox),
    ) -> Vec<ProjectId> {
        self.extract(doomed)
            .into_iter()
            .map(|task| {
                if let Some(mailbox) = &task.mailbox {
                    settle(&task, mailbox);
                }
                task.session
            })
            .collect()
    }

    /// Hands out a copy, because building Lua tables can run the GC, and a
    /// session handle it collects closes through this same lock.
    pub(crate) fn list(&self, session: ProjectId) -> Vec<BackgroundInfo> {
        self.locked()
            .iter()
            .filter(|e| e.session == session)
            .map(|e| e.info.clone())
            .collect()
    }

    /// What `theodore.agent.list()` shows: the sessions plugins opened by chat id.
    pub(crate) fn list_agents(&self, session: ProjectId) -> Vec<(BackgroundInfo, Activity)> {
        self.locked()
            .iter()
            .filter(|e| e.session == session && e.info.kind == Kind::Agent)
            .filter_map(|e| Some((e.info.clone(), e.control.as_ref()?.activity())))
            .collect()
    }

    /// A moved call ends as a user stop does: fired now and kept until its
    /// final reply, so [`Self::deliver`] stays the one place that settles its
    /// receipt and closes its task tab. [`Self::lose_all`] covers a host that
    /// dies before the reply.
    fn retire(&self, doomed: impl Fn(&BackgroundTask) -> bool) {
        let (fired, retired): (Vec<_>, Vec<_>) = {
            let mut entries = self.locked();
            let fired = entries
                .iter_mut()
                .filter(|e| doomed(e) && is_running_call(e))
                .map(|e| {
                    e.stop(Cutter::User);
                    e.cancel.disarm()
                })
                .collect();
            let retired = entries
                .extract_if(.., |e| doomed(e) && !e.is_call())
                .collect();
            (fired, retired)
        };
        drop(fired);
        self.drop_waiters(&retired);
    }

    fn extract(&self, doomed: impl Fn(&BackgroundTask) -> bool) -> Vec<BackgroundTask> {
        let extracted: Vec<_> = self.locked().extract_if(.., |e| doomed(e)).collect();
        self.drop_waiters(&extracted);
        extracted
    }

    fn drop_waiters(&self, ended: &[BackgroundTask]) {
        if !ended.is_empty() {
            lock(&self.waiters).retain(|id, _| ended.iter().all(|e| e.info.id != *id));
        }
    }

    fn locked(&self) -> MutexGuard<'_, Vec<BackgroundTask>> {
        lock(&self.entries)
    }
}
