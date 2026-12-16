//! The turns of one subagent prompt. A call the subagent moves to the
//! background reports back to the session's mailbox later, and the caller
//! wants the answer that comes after that report. So the prompt runs a turn,
//! waits for every moved call, and resumes on each wake. A sent message
//! wakes it too. An interrupt cuts the running turn, and the prompt resumes
//! with the message.
//!
//! Every run after the first is [`Agent::resume`], which reads the inbox
//! itself and answers only when something is left to answer. So what wakes
//! the prompt and what the run reads cannot drift apart: a message the tab
//! takes back in between leaves nothing to answer, not a request that ends
//! on the model's own reply.

use std::future::Future;
use std::mem;
use std::sync::Arc;

use providers::{Message, RequestOptions};
use thiserror::Error;

use crate::cancel::CancelToken;
use crate::session_control::{Activity, EndReason, SessionControl};
use crate::{Agent, AgentError, AgentInput, DoneReason, InterruptSource, SessionMailbox};

/// What the session's owner does around the runs of [`run_turns`].
pub trait TurnHost {
    /// An agent over the session's history. [`run_turns`] sets its cancel
    /// token and interrupt source.
    fn agent(&mut self) -> Agent<'_>;

    /// Every run, before it is judged. `None` when the caller's cancel
    /// dropped it mid-flight.
    fn run_ended(&mut self, finished: Option<&Result<DoneReason, AgentError>>);
}

/// Why the caller got no answer.
#[derive(Debug, Error)]
pub enum CutShort {
    #[error(transparent)]
    Ended(#[from] EndReason),
    /// The caller's token fired, or the run came back cancelled on its own.
    #[error("cancelled")]
    Cancelled,
    #[error(transparent)]
    Failed(#[from] AgentError),
    /// A layer dropped every message, so nothing reached the model.
    #[error("an `agent.user_message` layer dropped the prompt")]
    Dropped,
}

/// The caller can drop the prompt mid-run, and then nobody else would set the
/// session back to idle.
struct IdleOnDrop<'a>(&'a SessionControl);

impl Drop for IdleOnDrop<'_> {
    fn drop(&mut self) {
        self.0.set_activity(Activity::Idle);
    }
}

/// Runs {input} and every run after it until the session answers. The answer
/// is the last thing the model said in history. {caller} races every run and
/// every wait.
pub async fn run_turns(
    control: &Arc<SessionControl>,
    mailbox: &SessionMailbox,
    caller: Option<&CancelToken>,
    host: &mut impl TurnHost,
    input: AgentInput,
) -> Result<(), CutShort> {
    let _idle = IdleOnDrop(control);
    let opts = RequestOptions {
        thinking: input.thinking,
        fast: input.fast,
    };
    let mut prompt = Some(input);
    let mut notices = Vec::new();
    loop {
        let opening = prompt.is_some();
        let turn = control.enter();
        let mut agent = host
            .agent()
            .with_cancel(turn.clone())
            .with_interrupt_source(Arc::clone(control) as Arc<dyn InterruptSource>);
        let finished = race(caller, async {
            match prompt.take() {
                Some(input) => agent.run(input).await,
                None => agent.resume(mem::take(&mut notices), opts).await,
            }
        })
        .await;
        // Right away, so an interrupt landing while the run is judged finds no
        // turn to cut and leaves alone what its calls kept running.
        control.set_activity(Activity::Waiting);
        drop(agent);
        host.run_ended(finished.as_ref());
        let reason = finished.ok_or(CutShort::Cancelled)??;
        if let Some(end) = control.ended() {
            return Err(end.into());
        }
        match reason {
            // An interrupt cut it. The next run reads the message, or goes
            // on with the cut work if the tab took the message back.
            DoneReason::Cancelled if turn.is_cancelled() => continue,
            DoneReason::Cancelled => return Err(CutShort::Cancelled),
            DoneReason::Dropped if opening => return Err(CutShort::Dropped),
            // A resume with nothing new leaves the last answer standing.
            DoneReason::Dropped
            | DoneReason::EndTurn
            | DoneReason::MaxTokens
            | DoneReason::MaxTurns
            | DoneReason::Compact => {}
        }
        match next_wake(control, mailbox, caller).await? {
            Some(woken) => notices = woken,
            None => return Ok(()),
        }
    }
}

async fn race<T>(caller: Option<&CancelToken>, future: impl Future<Output = T>) -> Option<T> {
    match caller {
        Some(caller) => caller.race(future).await.ok(),
        None => Some(future.await),
    }
}

/// The notices to resume with, none when only the inbox woke it, or `None`
/// once no moved call is out, nothing they reported is left unread and
/// nothing waits in the inbox.
async fn next_wake(
    control: &SessionControl,
    mailbox: &SessionMailbox,
    caller: Option<&CancelToken>,
) -> Result<Option<Vec<Message>>, CutShort> {
    let session = control.token();
    let wake = async {
        tokio::select! {
            biased;
            () = session.cancelled() => None,
            () = control.wait_nonempty() => Some(Vec::new()),
            wake = mailbox.next_wake_before_answer() => wake,
        }
    };
    let woken = race(caller, wake).await.ok_or(CutShort::Cancelled)?;
    match control.ended() {
        Some(end) => Err(end.into()),
        None => Ok(woken),
    }
}
