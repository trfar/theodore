use serde_json::Value;

use crate::agent::tool_dispatch;

use super::{CallOrigin, ToolContext};

pub const IMAGE_NOT_VISIBLE_NOTE: &str =
    "image pixels are not visible from here; call the tool directly to see them";

pub async fn dispatch(ctx: &ToolContext, name: &str, input: &Value) -> Result<String, String> {
    ctx.deadline.check()?;
    let done = tool_dispatch::run(String::new(), name, input, ctx, CallOrigin::Nested).await;
    flatten(&done)
}

/// The one place a `ToolDoneEvent` becomes text a caller can read.
/// Both the interpreter and `project.agent.call_tool` come through here,
/// so the two can never drift apart.
pub fn flatten(done: &crate::ToolDoneEvent) -> Result<String, String> {
    let mut text = done.output.as_text();
    // The pixels are dropped here; say so instead of implying they were seen.
    if !done.is_error && !done.output.images().is_empty() {
        text = format!("{text} ({IMAGE_NOT_VISIBLE_NOTE})");
    }
    if done.is_error { Err(text) } else { Ok(text) }
}

pub fn build_tool_input(args: &[Value], kwargs: &[(String, Value)]) -> Result<Value, String> {
    if let Some(first) = args.first()
        && first.is_object()
    {
        return Ok(first.clone());
    }

    if !kwargs.is_empty() {
        let mut obj = serde_json::Map::new();
        for (k, v) in kwargs {
            obj.insert(k.clone(), v.clone());
        }
        return Ok(Value::Object(obj));
    }

    if args.is_empty() {
        return Ok(serde_json::json!({}));
    }

    Err("pass arguments as keyword arguments (e.g. read(path='/file'))".into())
}
