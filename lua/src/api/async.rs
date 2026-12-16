use std::sync::Arc;
use std::time::Duration;

use futures::future::join_all;
use agent::cancel::CancelToken;
use lua_macro::{lua_class, lua_fn, lua_table};
use mlua::{Function, Lua, MultiValue, Result as LuaResult, Table, Value};
use tokio::sync::mpsc::channel;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};
use tokio::task::yield_now;

use crate::docs::{FnDoc, ParamDoc};
use crate::runtime::{
    SpawnedTask, TaskHandle, enqueue_async_task, enqueue_spawned_task, lock_cell,
    register_cancel_hook,
};

const AWAIT_MIN_ARGS: usize = 2;
const PERMIT_RELEASED_ERR: &str = "permit already released";
const SLEEP_NEGATIVE_ERR: &str = "theodore.async.sleep: ms must be >= 0";

/// Cancel-aware counting semaphore. Permits release on `:release()` or gc.
struct LuaSemaphore {
    sem: Arc<Semaphore>,
}

struct LuaPermit {
    guard: Option<OwnedSemaphorePermit>,
}

/// Wait for a permit from the semaphore. Your coroutine suspends until a slot
/// opens up. If the owning task is cancelled, the acquire is cancelled too.
///
/// @return (theodore.async.Permit) A permit handle. Call `:release()` when done, or let it be garbage collected.
/// @example
/// local sem = theodore.async.semaphore(3)
/// local permit = sem:acquire()
/// -- do work that needs the slot
/// permit:release()
#[lua_fn]
async fn acquire(lua: Lua, this: mlua::UserDataRef<LuaSemaphore>) -> LuaResult<LuaPermit> {
    let sem = Arc::clone(&this.sem);
    drop(this);
    let cancel = lua
        .app_data_ref::<TaskHandle>()
        .map(|h| lock_cell(&h).cancel.clone())
        .unwrap_or_else(CancelToken::none);
    let guard = cancel
        .race(sem.acquire_owned())
        .await
        .map_err(mlua::Error::runtime)?
        .map_err(mlua::Error::external)?;
    Ok(LuaPermit { guard: Some(guard) })
}

/// Take a permit only if a slot is free right now, without waiting.
///
/// @return (theodore.async.Permit|nil) A permit handle, or nil when every slot is taken.
/// @example
/// local permit = sem:try_acquire()
/// if not permit then
///   print("waiting for a free slot")
///   permit = sem:acquire()
/// end
#[lua_fn]
fn try_acquire(_lua: &Lua, this: &LuaSemaphore) -> LuaResult<Option<LuaPermit>> {
    Ok(Arc::clone(&this.sem)
        .try_acquire_owned()
        .ok()
        .map(|guard| LuaPermit { guard: Some(guard) }))
}

lua_class! {
    /// A counting semaphore for limiting how many tasks run at once.
    ///
    /// Create one with `theodore.async.semaphore(n)`, then call `:acquire()` to
    /// get a permit before doing work. If the task is cancelled, the acquire
    /// is cancelled too.
    "theodore.async.Semaphore" => LuaSemaphore, SEMAPHORE_DOCS [acquire, try_acquire]
}

/// Give the permit back to the semaphore so another task can acquire it.
/// Throws if you already released this permit.
#[lua_fn]
fn release(_lua: &Lua, this: &mut LuaPermit) -> LuaResult<()> {
    this.guard
        .take()
        .map(drop)
        .ok_or_else(|| mlua::Error::runtime(PERMIT_RELEASED_ERR))
}

lua_class! {
    /// One slot in a semaphore, obtained from `Semaphore:acquire()`.
    ///
    /// The slot is held until you call `:release()` or until the permit is
    /// garbage collected. Releasing early lets other tasks acquire sooner.
    "theodore.async.Permit" => LuaPermit, PERMIT_DOCS [release]
}

/// Start {fn} as a background task without waiting for it. Pass
/// {on_finish} to get the result. The task stops when its caller ends, or
/// after 60 seconds. A tool handler's task can outlive the reply: it runs
/// until the turn ends, or until the call is stopped if it was moved to the
/// background. For work that outlives the caller, use `theodore.async.spawn`.
///
/// @param fn function Zero-argument function to execute.
/// @param on_finish function? Optional callback `function(err, result)`. Called once {fn} completes.
/// @example
/// theodore.async.run(function()
///   local data = expensive_fetch()
///   process(data)
/// end)
#[lua_fn]
fn run(
    lua: &Lua,
    #[ctx] plugin: Arc<str>,
    r#fn: Function,
    on_finish: Option<Function>,
) -> LuaResult<()> {
    let actual_work = if let Some(cb) = on_finish {
        lua.load(
            r#"
                local work, finish = ...
                return function()
                    local ok, result = pcall(work)
                    if ok then
                        finish(nil, result)
                    else
                        finish(result)
                    end
                end
            "#,
        )
        .call::<Function>((r#fn, cb))?
    } else {
        r#fn
    };
    let work_key = lua.create_registry_value(actual_work)?;
    enqueue_async_task(lua, &plugin, work_key)?;
    Ok(())
}

/// Run {fn} in a task that lives as long as your plugin, such as a
/// repeating timer or a connection opened at load.
///
/// The task has no deadline and outlives the call that started it, so a
/// tool handler can spawn it and return. It ends when {fn} returns or
/// raises, when you call `task:cancel()`, or when the plugin unloads.
/// Errors are logged and flashed with the plugin name.
///
/// Spawned at the top level of a plugin file, it starts after the plugin
/// loads. It does not keep project alive: `project -p` drops it on exit.
///
/// Code that runs 5 seconds without yielding is still stopped. See
/// `theodore.async.sleep`.
///
/// @param fn function Zero-argument function to run.
/// @return (theodore.async.Task) Handle with `:cancel()`.
/// @example
/// local task = theodore.async.spawn(function()
///   while true do
///     theodore.async.sleep(2000)
///     report()
///   end
/// end)
///
/// task:cancel()
#[lua_fn]
fn spawn(lua: &Lua, #[ctx] plugin: Arc<str>, r#fn: Function) -> LuaResult<SpawnedTask> {
    let work_key = lua.create_registry_value(r#fn)?;
    enqueue_spawned_task(lua, plugin, work_key)
}

/// Stop the task. A task that is waiting ends right away and runs its
/// `theodore.async.on_cancel` hooks. A task that cancels itself stops at its
/// next yield. Extra calls do nothing.
///
/// @return
#[lua_fn]
fn cancel(lua: &Lua, this: &SpawnedTask) -> LuaResult<()> {
    this.cancel(lua);
    Ok(())
}

lua_class! {
    /// Handle returned by `theodore.async.spawn`.
    "theodore.async.Task" => SpawnedTask, TASK_DOCS [cancel]
}

/// Register {fn} to run as soon as the current task is cancelled or hits
/// its deadline, without waiting for whatever it is doing to finish. Use
/// it to paint the cancelled state: a handler waiting on children
/// (`gather`, `call_tool`) stays parked until they wind down, so anything
/// after the wait is too late to reach the screen.
///
/// The callback receives the reason (`"cancelled"`, `"timeout"`, or
/// `"stopped"` when the model's `task_stop` ended a background task) and may
/// still call `ctx:finish`; the host prefers that reply over the generic
/// cancelled/timeout error. Mark it `is_error = true` and end it with a
/// marker, so the model knows the output it gets is cut short.
///
/// The callback runs outside your coroutine, so it must not yield. It
/// fires at most once, immediately if the task is already cancelled. An
/// error inside it is logged and never reaches your handler, and the
/// other hooks still run.
///
/// @param fn function Function to run on cancel; receives the reason string.
/// @example
/// theodore.async.on_cancel(function(reason)
///   view:append({ { reason, "tool_error" } })
///   ctx:finish({ llm_output = partial .. "\n[cancelled; output is partial]", is_error = true })
/// end)
/// theodore.async.gather(children)
#[lua_fn]
fn on_cancel(lua: &Lua, r#fn: Function) -> LuaResult<()> {
    register_cancel_hook(lua, r#fn)
}

/// Run all functions in {fns} at the same time and collect their results.
/// Unlike `join`, this gives you back the return value (or error) from each
/// function. The results are in the same order as the input.
///
/// Each entry in the result array has `ok` (boolean), and either `value`
/// (on success) or `err` (string, on failure).
///
/// @param fns table Array of zero-argument functions.
/// @return (table) Array of result tables, one per function.
/// @example
/// local results = theodore.async.gather({
///   function() return fetch("a.txt") end,
///   function() return fetch("b.txt") end,
/// })
/// for i, r in ipairs(results) do
///   if r.ok then print(r.value) else print("error: " .. r.err) end
/// end
#[lua_fn]
async fn gather(lua: Lua, fns: Table) -> LuaResult<Table> {
    let count = fns.raw_len();
    let mut children = Vec::with_capacity(count);
    for i in 1..=count {
        let f: Function = fns
            .raw_get(i)
            .map_err(|_| mlua::Error::runtime(format!("gather: funs[{i}] must be a function")))?;
        children.push(f.call_async::<Value>(()));
    }
    let results = join_all(children).await;
    let out = lua.create_table_with_capacity(count, 0)?;
    for (i, res) in results.into_iter().enumerate() {
        let entry = lua.create_table()?;
        match res {
            Ok(value) => {
                entry.set("ok", true)?;
                entry.set("value", value)?;
            }
            Err(e) => {
                entry.set("ok", false)?;
                entry.set("err", e.to_string())?;
            }
        }
        out.raw_set(i + 1, entry)?;
    }
    Ok(out)
}

/// Suspend the calling task for {ms} milliseconds. Other tasks and the UI
/// keep running. Cancelling the task ends the sleep early with an error.
///
/// All plugins share one Lua thread. Code that runs for 5 seconds without
/// yielding is stopped with an error. `sleep(0)` lets every other ready
/// task run once, then returns. Call it periodically in long loops.
///
/// A repeating timer is a sleep loop inside `theodore.async.spawn`. For a
/// one-shot timer that outlives the tool call, such as a toast that
/// dismisses itself, use `theodore.defer_fn`.
///
/// @param ms integer Milliseconds to wait. Negative values raise an error.
/// @return
/// @example
/// theodore.async.spawn(function()
///   while true do
///     poll()
///     theodore.async.sleep(5000)
///   end
/// end)
///
/// -- A long loop that keeps the rest of project responsive:
/// for i, line in ipairs(lines) do
///   if i % 1000 == 0 then
///     theodore.async.sleep(0)
///   end
///   process(line)
/// end
#[lua_fn]
async fn sleep(lua: Lua, ms: i64) -> LuaResult<()> {
    if ms < 0 {
        return Err(mlua::Error::runtime(SLEEP_NEGATIVE_ERR));
    }
    // A zero timer is ready on its first poll and never hands the thread back.
    if ms == 0 {
        yield_now().await;
        return Ok(());
    }
    let cancel = lua
        .app_data_ref::<TaskHandle>()
        .map(|h| lock_cell(&h).cancel.clone())
        .unwrap_or_else(CancelToken::none);
    cancel
        .race(tokio::time::sleep(Duration::from_millis(ms as u64)))
        .await
        .map_err(mlua::Error::runtime)?;
    Ok(())
}

/// Create a counting semaphore that allows at most {n} concurrent permits.
/// Use this to limit how many tasks hit a resource at the same time.
///
/// @param n integer Maximum number of concurrent permits. Values below 1 are clamped to 1.
/// @return (theodore.async.Semaphore) A new semaphore.
/// @example
/// local sem = theodore.async.semaphore(5)
/// -- each task acquires a permit before doing work
/// local permit = sem:acquire()
/// do_work()
/// permit:release()
#[lua_fn]
fn semaphore(_lua: &Lua, n: usize) -> LuaResult<LuaSemaphore> {
    Ok(LuaSemaphore {
        sem: Arc::new(Semaphore::new(n.clamp(1, Semaphore::MAX_PERMITS))),
    })
}

/// `await`, `wrap`, and `join` are registered by hand below: `await`
/// consumes a raw `MultiValue` and the other two are Lua chunks closing over
/// the table.
#[allow(non_upper_case_globals)]
const await__doc: FnDoc = FnDoc {
    name: "await",
    args: "{argc}, {fn}, {...}",
    desc: "Turn a callback-based function into a normal call you can use in a coroutine. It calls `fn(..., callback)`, inserting the callback at position {argc}, then suspends your coroutine until the callback fires. You get back whatever the callback was called with.",
    params: &[
        ParamDoc {
            name: "{argc}",
            ty: "integer",
            desc: "Total number of positional arguments {fn} expects (including the callback). Must be >= 1.",
        },
        ParamDoc {
            name: "{fn}",
            ty: "function",
            desc: "Callback-based function to call.",
        },
        ParamDoc {
            name: "{...}",
            ty: "any",
            desc: "Extra arguments forwarded to {fn} before the injected callback.",
        },
    ],
    returns: "(...) Values passed by the caller to the injected callback.",
    guard: None,
    value: false,
    example: "local result = theodore.async.await(2, http.get, url)",
};

#[allow(non_upper_case_globals)]
const wrap__doc: FnDoc = FnDoc {
    name: "wrap",
    args: "{argc}, {fn}",
    desc: "Create a coroutine-friendly wrapper around a callback-based function. The wrapper calls `theodore.async.await` for you, so you can use the result like a normal function call.",
    params: &[
        ParamDoc {
            name: "{argc}",
            ty: "integer",
            desc: "Callback position, forwarded to `theodore.async.await`.",
        },
        ParamDoc {
            name: "{fn}",
            ty: "function",
            desc: "Callback-based function to wrap.",
        },
    ],
    returns: "(function) Wrapped function you can call like a normal function.",
    guard: None,
    value: false,
    example: "local get = theodore.async.wrap(2, http.get)\nlocal body = get(url)",
};

#[allow(non_upper_case_globals)]
const join__doc: FnDoc = FnDoc {
    name: "join",
    args: "{max_jobs}, {fns}",
    desc: "Run all functions in {fns} with at most {max_jobs} going at once. Waits until every function has finished. Unlike `gather`, this does not return individual results.",
    params: &[
        ParamDoc {
            name: "{max_jobs}",
            ty: "integer",
            desc: "Maximum number of functions running at the same time.",
        },
        ParamDoc {
            name: "{fns}",
            ty: "table",
            desc: "Array of zero-argument functions to execute.",
        },
    ],
    returns: "",
    guard: None,
    value: false,
    example: "theodore.async.join(4, {\n  function() process(files[1]) end,\n  function() process(files[2]) end,\n  function() process(files[3]) end,\n})",
};

lua_table! {
    /// Tools for running things concurrently in Lua plugins.
    ///
    /// `run` starts a background task that ends with its caller, and `spawn`
    /// one that lives as long as the plugin. `gather` and `join` run several
    /// functions at once, and `semaphore` limits how many. `await` and `wrap`
    /// turn callback APIs into coroutine calls.
    ///
    /// ```lua
    /// local results = theodore.async.gather({
    ///   function() return fetch("a.txt") end,
    ///   function() return fetch("b.txt") end,
    /// })
    /// ```
    extend "theodore.async" => pub(crate) fn add_async_fns(plugin: Arc<str>), DOCS [
        run(plugin), spawn(plugin), sleep, manual r#await, manual wrap, manual join, gather, semaphore, on_cancel,
    ]
}

pub(crate) fn create_async_table(lua: &Lua, plugin: Arc<str>) -> LuaResult<Table> {
    let tbl = lua.create_table()?;
    add_async_fns(&tbl, lua, plugin)?;

    tbl.set(
        "await",
        lua.create_async_function(|lua, args: MultiValue| async move {
            let mut args_vec: Vec<Value> = args.into_vec();
            if args_vec.len() < AWAIT_MIN_ARGS {
                return Err(mlua::Error::runtime(
                    "theodore.async.await requires at least 2 arguments: argc, fun, ...",
                ));
            }
            let argc = match &args_vec[0] {
                Value::Integer(n) if *n >= 1 => *n as usize,
                Value::Integer(_) => {
                    return Err(mlua::Error::runtime("argc must be >= 1"));
                }
                _ => return Err(mlua::Error::runtime("argc must be an integer")),
            };
            args_vec.remove(0);
            let fun = match args_vec.remove(0) {
                Value::Function(f) => f,
                _ => return Err(mlua::Error::runtime("second argument must be a function")),
            };

            let (tx, mut rx) = channel(1);

            let callback = lua.create_function(move |_lua, values: MultiValue| {
                tx.try_send(values).ok();
                Ok(())
            })?;

            let insert_pos = (argc - 1).min(args_vec.len());
            args_vec.insert(insert_pos, Value::Function(callback));

            fun.call::<()>(MultiValue::from_iter(args_vec))?;

            let result = rx
                .recv()
                .await
                .ok_or_else(|| mlua::Error::runtime("async.await: callback was never called"))?;
            Ok(result)
        })?,
    )?;

    tbl.set(
        "join",
        lua.load(
            r#"
            local async_tbl = ...
            return function(max_jobs, funs)
                if #funs == 0 then return end
                max_jobs = math.min(max_jobs, #funs)
                local remaining = {}
                for i = max_jobs + 1, #funs do
                    remaining[#remaining + 1] = funs[i]
                end
                local to_go = #funs
                async_tbl.await(1, function(on_finish)
                    local function run_next()
                        to_go = to_go - 1
                        if to_go == 0 then
                            on_finish()
                        elseif #remaining > 0 then
                            async_tbl.run(table.remove(remaining, 1), run_next)
                        end
                    end
                    for i = 1, max_jobs do
                        async_tbl.run(funs[i], run_next)
                    end
                end)
            end
        "#,
        )
        .call::<Function>(&tbl)?,
    )?;

    tbl.set(
        "wrap",
        lua.load(
            r#"
            local async_tbl = ...
            return function(argc, fun)
                return function(...)
                    return async_tbl.await(argc, fun, ...)
                end
            end
        "#,
        )
        .call::<Function>(&tbl)?,
    )?;

    Ok(tbl)
}
