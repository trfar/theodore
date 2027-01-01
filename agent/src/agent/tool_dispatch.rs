use std::borrow::Cow;
use std::collections::hash_map::DefaultHasher;
use std::collections::{HashMap, HashSet, VecDeque};
use std::future::{Future, pending};
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use futures::future::join_all;
use serde_json::{Value, json};
use tokio_util::task::AbortOnDropHandle;
use tracing::{debug, error, warn};

use crate::agent::CallInstructions;
use crate::call_scope::{CallGuard, CallScope};
use crate::cancel::CancelToken;
use crate::permissions::{LayerAnswer, PermissionCheck, PromptLayers};
use crate::tools::hook::{
    Authority, ChainCut, HookCall, HookStage, OUTPUT_IS_ERROR, OUTPUT_TEXT, Verdict, bounded,
};
use crate::tools::registry::{BoxFuture, InstalledHook, RegisteredTool, Tool, ToolInvocation};
use crate::tools::{
    CallOrigin, FileKey, LocalTool, LocalToolFn, MovedCall, MovedLand, PermissionScopes,
    ToolAudience, ToolContext, ToolExecResult, ToolLive, truncate_bytes,
};
use crate::{
    AgentError, AgentEvent, AgentSeed, CallRecord, ToolDoneEvent, ToolOutput,
    ToolStartEvent,
};
use config::ToolKey;
use storage::id::SessionRef;

const DOOM_LOOP_THRESHOLD: usize = 3;
const DOOM_LOOP_MESSAGE: &str = "You have called this tool with the same (or nearly identical) input 3 times in a row. You are stuck in a loop. Break out and try a different approach.";
const UNKNOWN_TOOL_PREFIX: &str = "unknown tool";
const INVALID_ARGUMENTS_PREFIX: &str = "invalid tool input: the arguments were not valid JSON";
const SOURCE_NATIVE: &str = "native";
const SOURCE_LOCAL: &str = "local";
/// Cap on the input text shown as a permission scope when the tool has no
/// scopes of its own.
const RAW_SCOPE_MAX_BYTES: usize = 200;

const ERROR_CANCELLED: &str = "cancelled";
/// The longest window a chain gets. An input chain ends sooner when its call
/// does. Generous, because a layer may shell out before it decides, but a
/// layer that parks and never comes back has to end somewhere short of "when
/// the user gives up".
const HOOK_CHAIN_MAX: Duration = Duration::from_secs(60);

pub(super) struct RecentCalls(VecDeque<(String, u64)>);

impl RecentCalls {
    pub(super) fn new() -> Self {
        Self(VecDeque::new())
    }

    /// Sorts keys and trims strings first, so key reordering and whitespace
    /// churn around a value do not dodge the guard. Interior whitespace is
    /// kept, it can matter inside a command or pattern.
    fn hash_input(input: &Value) -> u64 {
        let mut input = input.clone();
        input.sort_all_objects();
        trim_strings(&mut input);
        let mut h = DefaultHasher::new();
        input.to_string().hash(&mut h);
        h.finish()
    }

    fn is_doom_loop(&self, name: &str, input: &Value) -> bool {
        let hash = Self::hash_input(input);
        self.0.len() >= DOOM_LOOP_THRESHOLD - 1
            && self
                .0
                .iter()
                .rev()
                .take(DOOM_LOOP_THRESHOLD - 1)
                .all(|(n, h)| n == name && *h == hash)
    }

    fn record(&mut self, name: String, input: &Value) {
        self.0.push_back((name, Self::hash_input(input)));
        if self.0.len() > DOOM_LOOP_THRESHOLD {
            self.0.pop_front();
        }
    }
}

fn trim_strings(value: &mut Value) {
    match value {
        Value::String(s) => *s = s.trim().to_owned(),
        Value::Array(items) => items.iter_mut().for_each(trim_strings),
        Value::Object(map) => map.values_mut().for_each(trim_strings),
        _ => {}
    }
}

/// Every tool call in project lands here (native, Lua, subagents, batch
/// children), which makes it the one place [hooks] fire, and the one place a
/// model call's [`CallInstructions`]
/// are drained onto its output.
///
/// [hooks]: crate::tools::hook
pub async fn run(
    id: String,
    name: &str,
    input: &Value,
    ctx: &ToolContext,
    origin: CallOrigin,
) -> ToolDoneEvent {
    let resolved = resolve(ctx, name);
    let name = resolved.name;
    let hook = Hook::of(ctx, &resolved, origin);

    let verdict = match &hook {
        Some(hook) => hook.filter_input(&id, input).await,
        None => Verdict::Unchanged,
    };
    let (input, ask) = match verdict {
        Verdict::Unchanged => (Cow::Borrowed(input), None),
        Verdict::Replaced(value) => {
            debug!(tool = %name, "input hook rewrote the call");
            (Cow::Owned(value), None)
        }
        Verdict::Ask {
            reason,
            input: rewritten,
        } => {
            debug!(tool = %name, reason = %reason, "input hook escalated the call to the user");
            (
                rewritten.map_or(Cow::Borrowed(input), Cow::Owned),
                Some(reason),
            )
        }
        Verdict::Denied(reason) => {
            warn!(tool = %name, reason = %reason, "input hook stopped the call");
            return ToolDoneEvent::new(id, Arc::from(name), ToolOutput::Plain(reason.into()), true);
        }
    };

    let started = Instant::now();
    let Ran { mut done, moved } = run_inner(
        resolved,
        id,
        &input,
        ctx,
        origin,
        ask.as_deref(),
        hook.as_ref(),
    )
    .await;
    let took = started.elapsed();
    let output = OutputPipeline {
        hook,
        ctx,
        origin,
    };
    match moved {
        None => output.apply(&mut done, &input, Filtered::Final).await,
        Some(moved) => {
            let tail = output.detach(&done, &input);
            tail.publish(&mut done, moved).await;
        }
    }
    done.call = Some(Box::new(CallRecord {
        input: input.into_owned(),
        duration: took,
    }));
    done
}

/// What a route hands back. Only a native call can move, and then `done`
/// holds its receipt.
struct Ran {
    done: ToolDoneEvent,
    moved: Option<MovedCall>,
}

impl From<ToolDoneEvent> for Ran {
    fn from(done: ToolDoneEvent) -> Self {
        Self { done, moved: None }
    }
}

/// What dispatch makes of a tool's result, a moved call's final one included.
fn ran(id: String, tool: Arc<str>, result: ToolExecResult) -> Ran {
    let ToolExecResult {
        output,
        annotation,
        written_path,
        moved,
    } = result;
    let backgrounded = moved.is_some();
    let done = match output {
        Ok(output) => ToolDoneEvent {
            annotation,
            written_path,
            backgrounded,
            ..ToolDoneEvent::new(id, tool, output, false)
        },
        Err(message) => ToolDoneEvent {
            tool,
            backgrounded,
            ..ToolDoneEvent::error(id, message)
        },
    };
    Ran { done, moved }
}

/// Everything a call's output passes through before anyone reads it: the
/// output hook, the instructions its call found. An unmoved call's
/// output takes it in [`run`]. A moved call's receipt takes it in
/// [`MovedPipeline::publish`], and its final result in
/// [`MovedPipeline::land`], so none of them can skip a
/// stage another has. Instructions are drained, so each block rides on the
/// first of them that reaches the model.
struct OutputPipeline<'a> {
    hook: Option<Hook<'a>>,
    ctx: &'a ToolContext,
    origin: CallOrigin,
}

#[derive(Clone, Copy)]
enum Filtered {
    /// Tells a layer the call moved and its result comes later. It can still
    /// carry the call's own output, like the last lines of a command.
    Receipt,
    /// What the call ended with.
    Final,
}

impl OutputPipeline<'_> {
    async fn apply(&self, done: &mut ToolDoneEvent, input: &Value, filtered: Filtered) {
        if let Some(hook) = &self.hook {
            hook.filter_output(done, input, matches!(filtered, Filtered::Receipt))
                .await;
        }
        if self.origin.is_model() {
            attach_call_instructions(self.ctx, done);
        }
    }

    /// The call's own cancel belongs to its turn: a stop fires it before the
    /// final reply exists, which would end the output chain unheard and let
    /// the raw text through. So a moved call's outputs answer to their
    /// [window](Hook::window) alone.
    fn detach(self, receipt: &ToolDoneEvent, input: &Value) -> MovedPipeline {
        MovedPipeline {
            layer: self.hook.map(|hook| hook.layer),
            ctx: ToolContext {
                cancel: CancelToken::none(),
                ..self.ctx.clone()
            },
            origin: self.origin,
            id: receipt.id.clone(),
            tool: Arc::clone(&receipt.tool),
            input: input.clone(),
        }
    }
}

/// A moved call's [`OutputPipeline`], owned, so it outlives the turn that
/// dispatched the call. Only a native call moves, and its registry name is
/// the name it was called by, so `tool` serves as both.
struct MovedPipeline {
    layer: Option<HookLayer>,
    ctx: ToolContext,
    origin: CallOrigin,
    id: String,
    tool: Arc<str>,
    input: Value,
}

impl MovedPipeline {
    fn output(&self) -> OutputPipeline<'_> {
        OutputPipeline {
            hook: self
                .layer
                .clone()
                .map(|layer| layer.bind(&self.ctx, &self.tool)),
            ctx: &self.ctx,
            origin: self.origin,
        }
    }

    /// The one place a move becomes the model's. A receipt the model reads as
    /// an error (an output layer denied it) tells it the call failed, so the
    /// move is dropped unpublished: its work is fired, its receipt forgotten,
    /// and the call ends as the model was told rather than reporting back
    /// later on a call it already retried.
    async fn publish(self, receipt: &mut ToolDoneEvent, moved: MovedCall) {
        self.output()
            .apply(receipt, &self.input, Filtered::Receipt)
            .await;
        if receipt.is_error {
            warn!(
                id = %self.id,
                tool = %self.tool,
                "the receipt reached the model as an error, so the call does not move"
            );
            receipt.backgrounded = false;
            drop(moved);
            return;
        }
        let MovedCall { result, land } = moved;
        tokio::spawn(self.land(result, Landing(Some(land))));
    }

    async fn land(self, result: BoxFuture<'static, Option<ToolExecResult>>, landing: Landing) {
        let Some(result) = result.await else {
            warn!(id = %self.id, tool = %self.tool, "moved call ended without a reply");
            landing.land(None);
            return;
        };
        let mut done = ran(self.id.clone(), Arc::clone(&self.tool), result).done;
        self.output()
            .apply(&mut done, &self.input, Filtered::Final)
            .await;
        landing.land(Some(done));
    }
}

/// A published move's `land`. The model read the receipt, so a pipeline that
/// dies before landing (a panicking layer, an executor shutting down) still
/// lands `None`, and the model hears the call was lost.
struct Landing(Option<MovedLand>);

impl Landing {
    fn land(mut self, done: Option<ToolDoneEvent>) {
        if let Some(land) = self.0.take() {
            land(done);
        }
    }
}

impl Drop for Landing {
    fn drop(&mut self) {
        if let Some(land) = self.0.take() {
            land(None);
        }
    }
}

/// A file counts as seen only once its block is on an output the model reads,
/// and the insert is what settles which of two sibling calls that found the
/// same file in one turn carries it.
fn attach_call_instructions(ctx: &ToolContext, done: &mut ToolDoneEvent) {
    let found = ctx.call_instructions.take();
    if found.is_empty() {
        return;
    }
    let Some(slot) = Arc::make_mut(&mut done.output).instructions_slot() else {
        warn!(
            count = found.len(),
            "output shape cannot carry instruction blocks, dropping them"
        );
        return;
    };
    let blocks: Vec<_> = found
        .into_iter()
        .filter(|block| {
            !ctx.loaded_instructions
                .contains_or_insert(PathBuf::from(&block.path))
        })
        .collect();
    if !blocks.is_empty() {
        *slot = Some(blocks);
    }
}

/// The hook installed on this registry, bound to one call. `None` when nobody
/// installed one, or when the name routes nowhere to run.
///
/// The call id is handed to each stage instead of held, because `run_inner`
/// owns it in between.
struct Hook<'a> {
    layer: HookLayer,
    ctx: &'a ToolContext,
    tool: &'a str,
}

/// The part of a [`Hook`] that borrows nothing, so a moved call keeps the
/// binding it was dispatched with, even after its plugin unloads.
#[derive(Clone)]
struct HookLayer {
    installed: InstalledHook,
    /// Held for `tool_kind`, which borrows from it. Copying the kind out would
    /// cost an allocation on every call, even the ones no layer reads.
    native: Option<Arc<dyn Tool>>,
    origin: CallOrigin,
    authority: Authority,
}

impl HookLayer {
    fn bind<'a>(self, ctx: &'a ToolContext, tool: &'a str) -> Hook<'a> {
        Hook {
            layer: self,
            ctx,
            tool,
        }
    }
}

impl<'a> Hook<'a> {
    fn of(ctx: &'a ToolContext, resolved: &Resolved<'a>, origin: CallOrigin) -> Option<Self> {
        let layer = HookLayer {
            installed: ctx.registry.hook()?,
            native: match &resolved.route {
                Route::Native(entry) => Some(Arc::clone(&entry.tool)),
                _ => None,
            },
            origin,
            authority: resolved.route.authority()?,
        };
        Some(layer.bind(ctx, resolved.name))
    }

    async fn filter_input(&self, tool_id: &str, input: &Value) -> Verdict {
        if !self.layer.installed.wraps(self.tool, HookStage::Input) {
            return Verdict::Unchanged;
        }
        let cancelled = Verdict::Denied(ERROR_CANCELLED.to_owned());
        self.fire(
            HookStage::Input,
            self.call(HookStage::Input, tool_id, None),
            input.clone(),
            cancelled,
        )
        .await
    }

    /// Rewrites the finished event in place. Text and error flag move together,
    /// so a hook that cannot reach the text cannot flip the flag either.
    async fn filter_output(&self, done: &mut ToolDoneEvent, input: &Value, receipt: bool) {
        if !self.layer.installed.wraps(self.tool, HookStage::Output) {
            return;
        }
        let was_error = done.is_error;
        // The output has not reached the session or the UI yet, so `make_mut`
        // takes the allocation instead of cloning it. Publishing the event any
        // earlier would still be correct, only silently back to deep copies.
        debug_assert_eq!(
            Arc::strong_count(&done.output),
            1,
            "a tool output hook ran on an already-published output: whoever \
             published it before this point turned every hook into a deep copy"
        );
        let Some(text) = Arc::make_mut(&mut done.output).filterable_text_mut() else {
            debug!(
                tool = %self.tool,
                "output hook skipped: this output renders from fields, not prose"
            );
            return;
        };
        let value = json!({ OUTPUT_TEXT: &*text, OUTPUT_IS_ERROR: was_error });
        let call = HookCall {
            receipt,
            ..self.call(HookStage::Output, &done.id, Some(input))
        };
        let verdict = self
            .fire(HookStage::Output, call, value, Verdict::Unchanged)
            .await;
        let denied = matches!(verdict, Verdict::Denied(_));
        let (rewritten, is_error) = match verdict {
            Verdict::Unchanged | Verdict::Ask { .. } => return,
            // Nothing left to stop, so the reason becomes what the model reads.
            Verdict::Denied(reason) => (reason, true),
            Verdict::Replaced(value) => match value.get(OUTPUT_TEXT).and_then(Value::as_str) {
                Some(replaced) => (
                    replaced.to_owned(),
                    value
                        .get(OUTPUT_IS_ERROR)
                        .and_then(Value::as_bool)
                        .unwrap_or(was_error),
                ),
                None => {
                    warn!(
                        tool = %self.tool,
                        field = OUTPUT_TEXT,
                        "output hook replaced the output without a text field, leaving it alone"
                    );
                    return;
                }
            },
        };
        *text = rewritten;
        done.is_error = is_error;
        if denied {
            Arc::make_mut(&mut done.output).drop_images();
        }
        debug!(tool = %self.tool, "output hook rewrote the output");
    }

    /// Cancellation outranks a hook: nobody is left to read the verdict, so
    /// the wait ends with `on_cancel`. A chain the host never answers ends like
    /// one the host dropped at its window: the value passes through unchanged.
    async fn fire(
        &self,
        stage: HookStage,
        call: HookCall<'_>,
        value: Value,
        on_cancel: Verdict,
    ) -> Verdict {
        let chain = self.layer.installed.run(stage, value, &call);
        match self.bounded(call.deadline, chain).await {
            Ok(verdict) => verdict,
            Err(ChainCut::Cancelled) => on_cancel,
            Err(ChainCut::Lapsed) => {
                warn!(
                    tool = %self.tool,
                    stage = stage.as_str(),
                    "hook chain never answered within its window, leaving the value as it was"
                );
                Verdict::Unchanged
            }
        }
    }

    async fn bounded<T>(
        &self,
        deadline: Instant,
        chain: impl Future<Output = T>,
    ) -> Result<T, ChainCut> {
        let grace = self.layer.installed.answer_grace();
        bounded(&self.ctx.cancel, deadline, grace, chain).await
    }

    fn call<'b>(
        &'b self,
        stage: HookStage,
        tool_id: &'b str,
        input: Option<&'b Value>,
    ) -> HookCall<'b> {
        HookCall {
            tool: self.tool,
            tool_id,
            tool_kind: self.layer.native.as_deref().and_then(Tool::tool_kind),
            input,
            session_id: self.ctx.session_id.as_ref().map(SessionRef::as_str),
            origin: self.layer.origin,
            output_mode: self.ctx.output_mode,
            authority: self.layer.authority,
            receipt: false,
            cancel: &self.ctx.cancel,
            deadline: self.window(stage),
        }
    }

    /// Read when a stage fires, not once per call. The input chain spends from
    /// the call's budget, as the tool after it does. The output chain gets a
    /// window of its own: the result is in hand by then, and a tool that ran
    /// past its deadline would otherwise run out the layers that redact it.
    fn window(&self, stage: HookStage) -> Instant {
        let cap = Instant::now() + HOOK_CHAIN_MAX;
        match stage {
            HookStage::Input => self.ctx.deadline.at().map_or(cap, |at| at.min(cap)),
            HookStage::Output => cap,
        }
    }
}

/// The hook, bound to the call whose permission prompt it may answer.
struct PromptAsk<'a> {
    hook: &'a Hook<'a>,
    tool_id: &'a str,
    input: &'a Value,
}

impl PromptLayers for PromptAsk<'_> {
    fn answer<'a>(&'a self, scopes: &'a [String]) -> BoxFuture<'a, Option<LayerAnswer>> {
        Box::pin(async move {
            let call = self
                .hook
                .call(HookStage::Input, self.tool_id, Some(self.input));
            let chain = self
                .hook
                .layer
                .installed
                .prompt(self.input, scopes, &call, self.hook.ctx);
            self.hook.bounded(call.deadline, chain).await.ok().flatten()
        })
    }
}

/// Where a name goes for one context. Dispatch reads this one
/// answer, so a name can never be reported as one thing and run as another.
enum Route<'a> {
    Local(&'a LocalTool),
    Native(RegisteredTool),
    Unknown,
}

impl Route<'_> {
    /// What hooking this call would lend. Every route answers here, so a new
    /// one cannot reach a hook without naming its price. Only a declared
    /// capability, or an explicit declaration that the tool reaches nothing,
    /// narrows it: reading undeclared as free is what would let an
    /// unprivileged plugin steer `batch` or `code_execution` into any tool it
    /// likes.
    fn authority(&self) -> Option<Authority> {
        match self {
            Self::Native(entry) => Some(Authority::from(entry.tool.reach())),
            Self::Local(_) => Some(Authority::Unbounded),
            // A rewrite cannot make the name exist, so firing here would hand
            // out a tool's authority without the tool.
            Self::Unknown => None,
        }
    }
}

/// A canonical name paired with where it goes. Only [`resolve`] builds one, so
/// no caller can act on a name it forgot to canonicalize.
struct Resolved<'a> {
    name: &'a str,
    route: Route<'a>,
}

/// Precedence, highest first: client (ACP) tools, the registry.
/// The context is the only input, because resolving against one session and
/// executing against another is how a tool escapes its audience.
///
/// A registry name the request's filter left out goes nowhere: a model told
/// to call `bash` by a prompt that never published it must get nothing back.
fn resolve<'a>(ctx: &'a ToolContext, name: &'a str) -> Resolved<'a> {
    // Names coming back from model JSON (batch children, `call_tool`, the
    // interpreter bridge) never passed through streaming.rs, so clean up here.
    let name = super::streaming::canonical_tool_name(name);
    let route = if let Some(local) = ctx.local_tools.get(name) {
        Route::Local(local)
    } else if let Some(entry) = ctx.registry.get(name) {
        if ctx.tool_filter.matches(name) {
            Route::Native(entry)
        } else {
            Route::Unknown
        }
    } else {
        Route::Unknown
    };
    Resolved { name, route }
}

/// One callable name, as [`resolve`] would route it.
pub struct Callable {
    /// The name to dispatch. Always what `resolve` was asked, never an alias.
    pub name: String,
    /// A name a host that binds tools as identifiers can use, set only when
    /// `name` is not one already. Call `name`, bind `alias`.
    pub alias: Option<String>,
    pub source: &'static str,
    /// The audience of whatever will run, not of whatever shares its name.
    pub audience: ToolAudience,
    /// Registry tools only. Host tools publish their schema to the
    /// model in the request's tool array, so repeating it here would buy an
    /// allocation per call and nothing else.
    pub schema: Option<Value>,
}

/// Every name this context can dispatch, deduplicated in [`resolve`]'s
/// precedence, so an entry always describes the tool that a call to that name
/// would actually reach. It lives beside `resolve` so the two cannot drift into
/// answering differently.
///
/// Filtered by the same filter that built the request's tool array, so a name
/// the model never saw is not one a script can reach either. What is left is
/// the caller's own policy, read off `audience` (a sandbox wants
/// `INTERPRETER`).
pub fn callable(ctx: &ToolContext) -> Vec<Callable> {
    let filter = &ctx.tool_filter;
    let mut out: Vec<Callable> = Vec::new();
    let mut claimed: HashSet<String> = HashSet::new();
    // A name belongs to the first source dispatch would reach, claimed before
    // any filter runs: a registry tool this audience may not call still owns its
    // name.
    let mut claim = |name: &str, audience: ToolAudience| {
        let first = claimed.insert(name.to_owned());
        first && audience.contains(ctx.audience)
    };
    let entry_of = |name: &str, source, audience, schema| Callable {
        name: name.to_owned(),
        alias: None,
        source,
        audience,
        schema,
    };

    let mut local: Vec<(&String, &LocalTool)> = ctx.local_tools.iter().collect();
    local.sort_by(|a, b| a.0.cmp(b.0));
    for (name, tool) in local {
        if claim(name, tool.audience) {
            out.push(entry_of(name, SOURCE_LOCAL, tool.audience, None));
        }
    }
    for entry in ctx.registry.iter().iter() {
        let audience = entry.tool.audience();
        if !claim(entry.name(), audience) || !filter.matches(entry.name()) {
            continue;
        }
        out.push(entry_of(
            entry.name(),
            SOURCE_NATIVE,
            audience,
            Some(entry.tool.schema()),
        ));
    }
    assign_aliases(&mut out);
    out
}

/// Fills in `alias` for names an identifier cannot hold. A collision leaves
/// both aliases unset rather than pointing one name at the other's tool.
fn assign_aliases(tools: &mut [Callable]) {
    let aliases: Vec<Option<String>> = tools.iter().map(|t| identifier_alias(&t.name)).collect();
    let mut claims: HashMap<String, usize> = HashMap::new();
    for claimant in tools
        .iter()
        .map(|t| t.name.clone())
        .chain(aliases.iter().flatten().cloned())
    {
        *claims.entry(claimant).or_default() += 1;
    }
    // An alias always claims itself once, and never its own name, or
    // `identifier_alias` would have declined it. A second claim is therefore
    // another tool's name or alias, and then neither of them may have it.
    for (tool, alias) in tools.iter_mut().zip(aliases) {
        if alias.as_deref().is_some_and(|a| claims[a] == 1) {
            tool.alias = alias;
        }
    }
}

fn identifier_alias(name: &str) -> Option<String> {
    let is_body = |c: char| c.is_ascii_alphanumeric() || c == '_';
    // A leading digit is not something substitution can fix without inventing a
    // character the model never saw.
    if name.is_empty() || name.starts_with(|c: char| c.is_ascii_digit()) {
        return None;
    }
    name.chars().any(|c| !is_body(c)).then(|| {
        name.chars()
            .map(|c| if is_body(c) { c } else { '_' })
            .collect()
    })
}

/// Pure router: every arm owns its own start event and permission gate, so
/// adding a source never means editing another one's path.
///
/// `ask` is an input layer's reason to show the call to the user. Native tools
/// raise it at their own gate, so the prompt names the scopes their rules
/// would have judged. Local tools have no gate, so they get one here.
async fn run_inner(
    resolved: Resolved<'_>,
    id: String,
    input: &Value,
    ctx: &ToolContext,
    origin: CallOrigin,
    ask: Option<&str>,
    hook: Option<&Hook<'_>>,
) -> Ran {
    let name = resolved.name;
    // Headless/SDK: the question tool parks on the user-response channel
    // instead of opening a UI form. The TUI (no channel) uses the Lua form.
    if name == crate::tools::QUESTION_TOOL_NAME
        && let Some(rx) = ctx.user_response_rx.as_ref()
    {
        let _ = ctx.event_tx.send(AgentEvent::QuestionRequest {
            id: id.clone(),
            questions: input.get("questions").cloned().unwrap_or(serde_json::Value::Null),
        });
        let mut rx = rx.lock().await;
        let answer = ctx.cancel.race(rx.recv()).await;
        let text = match answer {
            Ok(Some(raw)) => raw
                .split_once('\u{1f}')
                .and_then(|(ask, payload)| if ask == id { Some(payload) } else { None })
                .and_then(|payload| payload.strip_prefix("Q:").map(str::to_string))
                .unwrap_or_else(|| "(question dismissed by user)".to_string()),
            _ => "(question dismissed by user)".to_string(),
        };
        return ToolDoneEvent::new(
            id,
            Arc::from(name),
            ToolOutput::Plain(format!("User answered:\n{text}").into()),
            false,
        )
        .into();
    }
    if let (Some(_), Route::Local(_)) = (ask, &resolved.route)
        && let Err(e) = gate_on_input(ctx, &ToolKey::native(name), &id, input, ask, None).await
    {
        return ToolDoneEvent {
            tool: Arc::from(name),
            ..ToolDoneEvent::error(id, e)
        }
        .into();
    }
    match resolved.route {
        Route::Local(local) => run_local_tool(&local.handler, id, name, input, ctx, origin)
            .await
            .into(),
        Route::Native(entry) => {
            run_native_tool(entry, id, name, input, ctx, origin, ask, hook).await
        }
        Route::Unknown => {
            warn!(tool = %name, "unknown tool");
            let text = format!("{UNKNOWN_TOOL_PREFIX}: {name}");
            ToolDoneEvent::new(
                id,
                Arc::from(UNKNOWN_TOOL_PREFIX),
                ToolOutput::Plain(text.into()),
                true,
            )
            .into()
        }
    }
}

/// Parse errors skip the start event so the UI never shows a phantom spinner.
#[allow(clippy::too_many_arguments)]
async fn run_native_tool(
    entry: RegisteredTool,
    id: String,
    name: &str,
    input: &Value,
    ctx: &ToolContext,
    origin: CallOrigin,
    ask: Option<&str>,
    hook: Option<&Hook<'_>>,
) -> Ran {
    let tool_id: Arc<str> = Arc::from(entry.tool.name());
    let started = Instant::now();

    let done_error = |msg: String| -> Ran {
        ToolDoneEvent {
            tool: Arc::clone(&tool_id),
            ..ToolDoneEvent::error(id.clone(), msg)
        }
        .into()
    };

    let invocation = match entry.tool.parse(input) {
        Ok(inv) => inv,
        Err(e) => {
            warn!(
                tool = %name,
                source = %entry.source.as_log_field(),
                input_preview = %crate::tools::schema::preview(&input.to_string()),
                error = %e,
                "tool input parse failed"
            );
            return done_error(e.to_string());
        }
    };

    // The one declaration a file-mutating tool makes, and the only place its
    // four consequences live: plan-mode block, boundary block, write
    // serialization, and the stale-read check. Keyed once so all four agree on
    // what "the same file" means.
    let mutated = invocation.mutable_path().map(FileKey::new);

    if let Some(key) = &mutated
        && let Some(reason) = mutation_block(ctx, name, key)
    {
        return done_error(reason);
    }

    let header_result = invocation.start_header().await;
    let start = ToolStartEvent {
        id: id.clone(),
        tool: Arc::clone(&tool_id),
        summary: header_result.text(),
        render_header: header_result.snapshot(),
        annotation: invocation.start_annotation(),
        input: None,
        raw_input: Some(input.clone()),
        output: invocation.start_output(ctx),
    };
    if origin.is_model() {
        let _ = ctx.event_tx.send(AgentEvent::ToolStart(Box::new(start)));
    }

    invocation.start(ctx).await;

    if let Err(e) = enforce_permission(invocation.as_ref(), name, input, ctx, &id, ask, hook).await
    {
        return done_error(e);
    }

    // Taken after the permission gate, so a pending approval prompt never
    // holds a file lock, and around the whole handler, so it may `await`
    // freely without a sibling call on the same file interleaving its
    // read-modify-write. Every early return below drops it.
    //
    // The stale-read check belongs inside the lock: outside it, two siblings
    // both pass before either writes.
    let _guard = match &mutated {
        Some(key) => {
            let guard = ctx.file_access.acquire(key).await;
            if ctx.config.stale_read_check
                && let Err(message) = ctx.file_access.check_before_edit(key)
            {
                return done_error(message);
            }
            Some(guard)
        }
        None => None,
    };

    let result = invocation.execute(ctx).await;

    // Nothing else could have touched the file while the guard was held, so the
    // mtime is refreshed here instead of by each write plugin remembering to.
    // Only on success: a failed or half-finished write must leave the changed
    // mtime visible, so the next edit is correctly told the file moved. A
    // receipt is half-finished: the moved work may still write.
    if result.output.is_ok()
        && result.moved.is_none()
        && let Some(key) = &mutated
    {
        ctx.file_access.record_read(key);
        crate::tools::content_cache_global().invalidate(key.as_path());
    }

    let elapsed_ms = started.elapsed().as_millis() as u64;
    match &result.output {
        Ok(_) => debug!(
            tool = %name,
            source = %entry.source.as_log_field(),
            elapsed_ms,
            backgrounded = result.moved.is_some(),
            "tool ok"
        ),
        Err(message) => warn!(
            tool = %name,
            source = %entry.source.as_log_field(),
            elapsed_ms,
            error = %message,
            "tool failed"
        ),
    }
    ran(id, tool_id, result)
}

/// Local tools never go through invocation parsing,
/// so there is no parsed input to show; the UI gets the raw JSON instead.
fn emit_raw_start(
    ctx: &ToolContext,
    origin: CallOrigin,
    id: &str,
    tool: &Arc<str>,
    summary: String,
    input: &Value,
) {
    if !origin.is_model() {
        return;
    }
    let start = ToolStartEvent {
        id: id.to_owned(),
        tool: Arc::clone(tool),
        summary,
        render_header: None,
        annotation: None,
        input: None,
        raw_input: Some(input.clone()),
        output: None,
    };
    let _ = ctx.event_tx.send(AgentEvent::ToolStart(Box::new(start)));
}

/// Why a file-mutating tool is stopped before its permission check, if it is.
fn mutation_block(ctx: &ToolContext, name: &str, key: &FileKey) -> Option<String> {
    if let Some(chat) = ctx.background_for.chat()
        && let Some(reason) = AgentSeed::background_write_block(chat)
    {
        warn!(
            tool = %name,
            %chat,
            target = %key.as_path().display(),
            reason = %reason,
            "blocked background write"
        );
        return Some(reason);
    }
    let plan = ctx.mode.plan_path();
    if plan.is_some_and(|plan| FileKey::new(plan) == *key) {
        return None;
    }
    if plan.is_some() {
        warn!(
            tool = %name,
            target = %key.as_path().display(),
            "blocked write in plan mode"
        );
        return Some(crate::tools::PLAN_WRITE_RESTRICTED.into());
    }
    ctx.permissions.boundary_block_reason(key.as_path())
}

/// May `tool` change `path` right now without asking anyone? This is for a
/// plugin that changes the disk itself, so there is no tool call to prompt
/// on, and no call to hand an input hook that could rewrite, deny or
/// escalate it. A rule or YOLO must already allow it.
pub fn silent_mutation_check(ctx: &ToolContext, tool: &str, path: &str) -> Result<(), String> {
    if let Some(reason) = mutation_block(ctx, tool, &FileKey::new(Path::new(path))) {
        return Err(reason);
    }
    if ctx
        .registry
        .hook()
        .is_some_and(|hook| hook.wraps(tool, HookStage::Input))
    {
        return Err(format!(
            "a plugin hooks `{tool}`, so it must run as a tool call"
        ));
    }
    match ctx
        .permissions
        .check(&ToolKey::native(tool), path, ctx.mode.plan_path())
    {
        PermissionCheck::Allowed => Ok(()),
        PermissionCheck::Denied(reason) => Err(reason),
        PermissionCheck::NeedsPrompt { .. } => Err(format!("`{tool}` on {path} needs permission")),
    }
}

async fn run_local_tool(
    local: &LocalToolFn,
    id: String,
    name: &str,
    input: &Value,
    ctx: &ToolContext,
    origin: CallOrigin,
) -> ToolDoneEvent {
    let tool_id: Arc<str> = Arc::from(name);
    emit_raw_start(ctx, origin, &id, &tool_id, name.to_owned(), input);
    let tool_ctx = ToolContext {
        tool_use_id: Some(id.clone()),
        ..ctx.clone()
    };
    let (output, is_error) = match local(input.clone(), tool_ctx).await {
        Ok(output) => (output, false),
        Err(e) => {
            warn!(tool = %name, error = %e, "local tool failed");
            (e, true)
        }
    };
    ToolDoneEvent::new(id, tool_id, ToolOutput::Plain(output.into()), is_error)
}

/// Enforce permission for a native tool.
///
/// Returns an error if `name` contains dots (not a valid native tool name).
async fn enforce_permission(
    inv: &dyn ToolInvocation,
    name: &str,
    input: &Value,
    ctx: &ToolContext,
    id: &str,
    ask: Option<&str>,
    hook: Option<&Hook<'_>>,
) -> Result<(), String> {
    if name.contains('.') {
        return Err(format!(
            "enforce_permission called with dotted name: {name}"
        ));
    }
    match (inv.permission_scopes().await, ask) {
        (Some(scopes), ask) => {
            gate(ctx, &ToolKey::native(name), &scopes, id, input, ask, hook).await
        }
        (None, Some(_)) => gate_on_input(ctx, &ToolKey::native(name), id, input, ask, hook).await,
        (None, None) => Ok(()),
    }
}

/// Every permission check passes through here, so this is where the clock
/// stops while the user decides. Someone who answers a minute later should
/// not find the call already timed out before it even started.
async fn gate(
    ctx: &ToolContext,
    tool: &ToolKey,
    scopes: &PermissionScopes,
    id: &str,
    input: &Value,
    ask: Option<&str>,
    hook: Option<&Hook<'_>>,
) -> Result<(), String> {
    let layers = hook.map(|hook| PromptAsk {
        hook,
        tool_id: id,
        input,
    });
    // The prompt channel belongs to the turn. A moved call has left it, so
    // nobody there answers for it, and a wait would hold the channel from
    // every later ask. A move during the wait withdraws the ask.
    let unmoved = ctx.call.as_deref().filter(|call| call.home().is_none());
    let moved = ctx.call.is_some() && unmoved.is_none();
    let user_response_rx = ctx.user_response_rx.as_deref().filter(|_| !moved);
    let (withdraw, ask_cancel) = ctx.cancel.child();
    let decision = ctx.permissions.enforce(
        tool,
        scopes,
        ctx.session_id.as_ref(),
        &ctx.event_tx,
        user_response_rx,
        id,
        &ask_cancel,
        ctx.mode.plan_path(),
        ask,
        layers.as_ref().map(|layers| layers as &dyn PromptLayers),
    );
    let withdrawn = async move {
        if let Some(call) = unmoved {
            call.moved().await;
            withdraw.cancel();
        }
        pending().await
    };
    let allowed_by = ctx
        .deadline
        .paused_while(async {
            tokio::select! {
                decision = decision => decision,
                never = withdrawn => never,
            }
        })
        .await
        .map_err(|e| e.to_string())?;
    if let Some(plugin) = allowed_by {
        mark_allowed_by(ctx, plugin);
    }
    Ok(())
}

/// The user never saw a prompt for this call, so its row says who let it
/// through. A call inside `batch` or `code_execution` has no row of its own,
/// so the mark goes up its caller's live stream, and `project.agent.call_tool`
/// puts it on the closest row that can show it.
pub fn mark_allowed_by(ctx: &ToolContext, plugin: Arc<str>) {
    if let Some(id) = &ctx.tool_use_id {
        let _ = ctx.event_tx.send(AgentEvent::AllowedByPlugin {
            id: id.clone(),
            plugin: plugin.to_string(),
        });
    } else if let Some(sink) = &ctx.live_sink {
        let _ = sink.send(ToolLive::AllowedBy(plugin));
    }
}

/// For a call with no scopes of its own, like an escalated tool without a
/// gate. The input becomes the scope, so the prompt has something to show.
async fn gate_on_input(
    ctx: &ToolContext,
    tool: &ToolKey,
    id: &str,
    input: &Value,
    ask: Option<&str>,
    hook: Option<&Hook<'_>>,
) -> Result<(), String> {
    let scope = truncate_bytes(&input.to_string(), RAW_SCOPE_MAX_BYTES);
    gate(
        ctx,
        tool,
        &PermissionScopes::single(scope),
        id,
        input,
        ask,
        hook,
    )
    .await
}

/// Deduplicates doom-loop repeats, then runs remaining calls in parallel.
/// `true` when one of them moved to the background.
pub(super) async fn process_tool_calls(
    response: providers::StreamResponse,
    recent_calls: &mut RecentCalls,
    history: &mut super::history::History,
    event_tx: &crate::EventSender,
    ctx: &ToolContext,
) -> Result<bool, AgentError> {
    let tool_uses: Vec<(String, String, Value, Option<String>)> = response
        .message
        .tool_uses_with_input_errors()
        .map(|(id, name, input, input_error)| {
            (
                id.to_owned(),
                name.to_owned(),
                input.clone(),
                input_error.map(ToOwned::to_owned),
            )
        })
        .collect();

    history.push(response.message);

    let mut immediate_errors: Vec<ToolDoneEvent> = Vec::new();
    let mut runnable: Vec<(String, String, Value)> = Vec::new();

    for (id, name, input, input_error) in tool_uses {
        if recent_calls.is_doom_loop(&name, &input) {
            warn!(tool = %name, "doom loop detected, skipping execution");
            immediate_errors.push(ToolDoneEvent::error(id.clone(), DOOM_LOOP_MESSAGE));
        } else if let Some(error) = input_error {
            warn!(tool = %name, error = %error, "tool call arguments were not valid JSON");
            let text = format!(
                "{INVALID_ARGUMENTS_PREFIX} ({error}). Send the call again with complete JSON arguments."
            );
            immediate_errors.push(ToolDoneEvent::new(
                id,
                Arc::from(name.as_str()),
                ToolOutput::Plain(text.into()),
                true,
            ));
        } else {
            debug!(
                tool = %name,
                id = %id,
                input_preview = %crate::tools::schema::preview(&input.to_string()),
                "parsing tool call"
            );
            runnable.push((id, name.clone(), input.clone()));
        }
        recent_calls.record(name, &input);
    }

    for err in &immediate_errors {
        event_tx.try_send(AgentEvent::ToolDone(Box::new(err.clone())));
    }

    let mut ids = Vec::with_capacity(runnable.len());
    let mut calls = Vec::with_capacity(runnable.len());
    for (id, name, input) in runnable {
        let event_tx_clone = ctx.event_tx.clone();
        let scope = Arc::new(CallScope::new(id.clone(), &ctx.cancel));
        let tool_ctx = ToolContext {
            tool_use_id: Some(id.clone()),
            call_instructions: CallInstructions::default(),
            cancel: scope.cancel().clone(),
            call: Some(Arc::clone(&scope)),
            ..ctx.clone()
        };
        let guard = CallGuard::new(scope);
        ids.push(id.clone());
        // Abort on drop, so a run that ends mid-turn takes its calls with it.
        calls.push(AbortOnDropHandle::new(tokio::spawn(async move {
            let _guard = guard;
            let done = run(id, &name, &input, &tool_ctx, CallOrigin::Model).await;
            event_tx_clone.try_send(AgentEvent::ToolDone(Box::new(done.clone())));
            done
        })));
    }

    // In the order the model issued the calls, whatever order they finished in.
    let results: Vec<ToolDoneEvent> = join_all(calls)
        .await
        .into_iter()
        .zip(ids)
        .map(|(joined, id)| {
            joined.unwrap_or_else(|e| {
                error!(error = %e, "tool task panicked");
                ToolDoneEvent::error(id, format!("internal error: tool panicked: {e}"))
            })
        })
        .collect();

    let moved = results.iter().any(|done| done.backgrounded);
    let mut all_results = results;
    all_results.extend(immediate_errors);
    let tool_msg = crate::types::tool_results(all_results);
    event_tx.send(AgentEvent::ToolResultsSubmitted {
        message: Box::new(tool_msg.clone()),
    })?;
    history.push(tool_msg);
    Ok(moved)
}
