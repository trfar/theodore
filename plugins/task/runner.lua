-- What the task tool runs, from input checks to the prompt loop. A background
-- task is the same call moved off its turn, so it shares all of it.
--
-- Structured-output story: the subagent gets a session-local structured_output
-- tool whose handler validates the result and keeps it in `capture`. Invalid
-- input is an inline tool error the model can fix in the same run. This plugin
-- owns structured output and subagent concurrency. Rust exposes primitives only
-- (`theodore.agent.session`, `theodore.json.schema_validator`, `theodore.async.semaphore`).

local STRUCTURED_OUTPUT_NAME = "structured_output"
local STRUCTURED_OUTPUT_DESCRIPTION = "Report your final result. Call it exactly once when your task is complete."
local STRUCTURED_OUTPUT_ACK = "Output recorded."
local STRUCTURED_OUTPUT_PROMPT_SUFFIX = "\n\nWhen finished, call the structured_output tool with your final result."
local MAX_NUDGES = 2
local MAX_SCHEMA_ERRORS = 3
local SCHEMA_COMPILE_ERROR = "invalid output_schema"
local SCHEMA_ROOT_ERROR = "output_schema must have type object"
local STRUCTURED_MISSING_ERROR = "subagent finished without calling structured_output"
local STRUCTURED_INVALID_ERROR = "subagent result does not match output_schema"
local SUMMARY_MISSING_ERROR = "subagent finished without providing a summary"
local NUDGE_MISSING =
  "You did not call the structured_output tool. Call it now with your final result matching its input schema."
local NUDGE_SUMMARY =
  "You finished your work but did not provide a summary. Reply with a concise summary of what you did and found."
local ASSIGNED_MODEL_CONTEXT = "model `%s`, assigned to the %s tier: "
local INVALID_INPUT_PREFIX =
  "Input does not match the required schema. Fix the errors and call structured_output again:\n"

local Runner = {}

local opts = theodore.api.register_options({
  max_concurrent = { default = 8, min = 1, desc = "Max concurrently running subagents." },
  allow_background = {
    default = true,
    desc = "Expose a `background` input that pushes subagent results to the chat when they finish.",
  },
  allow_model = {
    default = false,
    desc = "Expose a `model` input that overrides the subagent model. Only enable if you trust callers to pick an exact model themselves.",
  },
  keep_days = {
    default = 7,
    min = -1,
    desc = "Days to keep a failed subagent's checkpoint for resume. -1 keeps them forever.",
  },
  live_lines = {
    default = 3,
    min = 0,
    desc = "Recent subagent steps shown under each task row in /tasks.",
  },
})

local schema = {
  type = "object",
  required = { "description", "prompt" },
  additionalProperties = false,
  properties = {
    description = {
      type = "string",
      description = "Short (3-5 words) description of the task",
    },
    prompt = {
      type = "string",
      description = "Detailed task prompt for the agent",
    },
    subagent_type = {
      type = "string",
      description = 'Subagent type: "research" (read-only, default) or "general" (can modify files)',
    },
    model_tier = {
      type = "string",
      description = 'Model tier (optional, omit to use current model, capped at current tier):\n- "strong" (e.g. Opus): Deep reasoning, complex architecture, subtle bugs, most critical sections. ~5x cost of medium.\n- "medium" (e.g. Sonnet): Balanced. Refactors, features, multi-file changes.\n- "weak" (e.g. Haiku): Fast/cheap. Search, summarize, boilerplate, simple edits.',
    },
    thinking = {
      description = "Thinking: off|adaptive|minimal|low|medium|high|xhigh|max|int budget. Omit to inherit parent; capped at parent.",
    },
    output_schema = {
      type = "object",
      description = "JSON Schema (object) the subagent's final result must match. When set, the result is returned as a validated JSON string.",
    },
    resume = {
      type = "string",
      description = "Resume id of a failed subagent (from its error). Continues from its saved conversation with `prompt` as new instructions, instead of starting fresh.",
    },
  },
}

-- Only advertise `model` when the plugin opts in: it costs tokens in every
-- task schema, and an off-by-default flag keeps the common path lean.
if opts.allow_model then
  schema.properties.model = {
    type = "string",
    description = 'Exact model spec, e.g. "radiance/Qwen4-35B-A3B". You tell project the model; project will not guess. Overrides model_tier.',
  }
end

if opts.allow_background then
  schema.properties.background = {
    type = "boolean",
    description = "Run in the background. The result arrives as a message. Default to true unless your next step needs the result. Launch all in one batch. Never sleep or poll, end your turn when idle.",
    needs_background = true,
  }
end

Runner.allow_background = opts.allow_background
Runner.live_lines = opts.live_lines
Runner.schema = schema

local slots = theodore.async.semaphore(opts.max_concurrent)

-- Checkpoints live under the task plugin's session data dir, one file per
-- task call. A resume id is the call's own id, so the parent that started
-- the task is the one that can name it.
local function checkpoint_dir()
  local dir, err = theodore.session.data_dir()
  if not dir then
    return nil, err
  end
  return theodore.fs.joinpath(dir, "checkpoints")
end

local swept = false
local function sweep_checkpoints(dir)
  if swept or opts.keep_days < 0 then
    return
  end
  swept = true
  local cutoff = os.time() - opts.keep_days * 86400
  for _, entry in ipairs(theodore.fs.dir(dir) or {}) do
    if entry[2] == "file" and entry[1]:sub(-5) == ".json" then
      local meta = theodore.fs.metadata(theodore.fs.joinpath(dir, entry[1]))
      if meta and meta.mtime < cutoff then
        theodore.fs.rm(theodore.fs.joinpath(dir, entry[1]))
      end
    end
  end
end

-- {on_wait} runs only when every slot is taken, right before the call parks
-- for one.
function Runner.acquire_slot(on_wait)
  local permit = slots:try_acquire()
  if permit then
    return permit
  end
  on_wait()
  return slots:acquire()
end

local function bounded_errors(errors)
  local out = {}
  for i = 1, math.min(#errors, MAX_SCHEMA_ERRORS) do
    out[i] = errors[i]
  end
  return table.concat(out, "\n")
end

function Runner.prepare(input, ctx)
  local subagent_type = input.subagent_type or "research"
  if subagent_type ~= "research" and subagent_type ~= "general" then
    return nil, "unknown subagent type: " .. subagent_type
  end

  local dir, dir_err = checkpoint_dir()
  if not dir then
    return nil, "checkpoint dir unavailable: " .. tostring(dir_err)
  end
  sweep_checkpoints(dir)

  -- A resume continues the saved conversation on the checkpoint's model,
  -- unless the caller picks a model explicitly.
  local resume_id, checkpoint_path, history, resume_spec
  if input.resume then
    resume_id = input.resume
    checkpoint_path = theodore.fs.joinpath(dir, resume_id .. ".json")
    local cp, cp_err = theodore.agent.load_checkpoint(checkpoint_path)
    if not cp then
      return nil, "cannot resume: " .. tostring(cp_err)
    end
    history = cp.messages
    resume_spec = cp.model_spec
    input = {
      description = input.description or cp.name or "resumed subagent",
      prompt = (input.prompt and input.prompt ~= "" and input.prompt) or "Continue from where you left off.",
      subagent_type = subagent_type,
      model_tier = input.model_tier,
      model = input.model,
      output_schema = input.output_schema,
      thinking = input.thinking,
      background = input.background,
    }
  else
    resume_id = ctx:task_id() or ("manual-" .. tostring(os.time()))
    checkpoint_path = theodore.fs.joinpath(dir, resume_id .. ".json")
  end
  theodore.fs.mkdir(dir, { parents = true })

  -- Compile early: a bad schema costs zero tokens. Models often leave out
  -- the root type, and tool inputs are always objects, so fill it in
  -- instead of bouncing the call.
  local validator
  local output_schema = input.output_schema
  if output_schema then
    if (output_schema.type or "object") ~= "object" then
      return nil, SCHEMA_ROOT_ERROR
    end
    output_schema.type = "object"
    local compile_err
    validator, compile_err = theodore.json.schema_validator(output_schema)
    if compile_err then
      return nil, SCHEMA_COMPILE_ERROR .. ": " .. compile_err
    end
  end

  local model, model_err = theodore.agent.resolve_model(ctx, {
    tier = input.model_tier,
    spec = opts.allow_model and input.model or resume_spec,
  })
  if model_err then
    return nil, model_err
  end

  local audience = subagent_type == "research" and "research_sub" or "general_sub"
  local prompt_id = subagent_type == "research" and "research" or "general"
  local tool_defs, tools_err = theodore.agent.tools(ctx, {
    audience = audience,
    spec = model.spec,
  })
  if tools_err then
    return nil, tools_err
  end

  local system, system_err = theodore.agent.system_prompt(ctx, {
    prompt_id = prompt_id,
    instructions = true,
    tools = tool_defs,
  })
  if system_err then
    return nil, system_err
  end

  local capture = validator and {} or nil
  local local_tools
  if validator then
    local_tools = {
      [STRUCTURED_OUTPUT_NAME] = {
        description = STRUCTURED_OUTPUT_DESCRIPTION,
        input_schema = output_schema,
        handler = function(value)
          local errs = validator:validate(value)
          if errs then
            capture.last_errors = bounded_errors(errs)
            return nil, INVALID_INPUT_PREFIX .. capture.last_errors
          end
          capture.value = value
          return STRUCTURED_OUTPUT_ACK
        end,
      },
    }
  end

  return {
    options = {
      model_spec = model.spec,
      system = system,
      tools = tool_defs,
      local_tools = local_tools,
      audience = audience,
      name = input.description,
      thinking = input.thinking,
      history = history,
      checkpoint = checkpoint_path,
    },
    message = input.prompt .. (validator and STRUCTURED_OUTPUT_PROMPT_SUFFIX or ""),
    capture = capture,
    checkpoint_path = checkpoint_path,
    resume_id = resume_id,
    -- The user may have made the assignment long ago and logged out of its
    -- provider since. Naming it turns a bare 401 into something they can fix.
    error_context = model.assigned_tier and string.format(ASSIGNED_MODEL_CONTEXT, model.spec, model.assigned_tier)
      or "",
  }
end

function Runner.run(sess, prepared)
  local capture = prepared.capture
  local result, err = sess:prompt(prepared.message)
  local rounds = err and 0 or 1
  local retries = 0
  while not err and retries < MAX_NUDGES do
    if capture and not capture.value then
      retries = retries + 1
      result, err = sess:prompt(NUDGE_MISSING)
    elseif not capture and result.text == "" then
      retries = retries + 1
      result, err = sess:prompt(NUDGE_SUMMARY)
    else
      break
    end
    if not err then
      rounds = rounds + 1
    end
  end

  if err then
    err = prepared.error_context .. err
    -- A checkpoint from a finished round is worth resuming, unless the
    -- user stopped the task on purpose: a stopped task stays stopped.
    local user_stop = err:find("stopped by user", 1, true) or err:find("cancelled", 1, true)
      or err:find("stopped by parent agent", 1, true) or err:find("session closed", 1, true)
    if user_stop and prepared.checkpoint_path then
      -- A stopped task stays stopped: drop its checkpoint so nothing
      -- offers it for resume.
      theodore.fs.rm(prepared.checkpoint_path)
    end
    local hint = ""
    if not user_stop and rounds > 0 and prepared.checkpoint_path then
      hint = string.format(
        "\nResume it with task(..., resume = %q, prompt = \"<new instructions>\").",
        prepared.resume_id
      )
    end
    -- A result alongside the error means the run was cut short after
    -- streaming some text, and half a transcript beats a bare error.
    if result then
      return {
        llm_output = "sub-agent interrupted (" .. err .. "). Partial output:\n" .. result.text .. hint,
        is_error = true,
      }
    end
    return { llm_output = "sub-agent error: " .. err .. hint, is_error = true }
  end
  if capture and not capture.value then
    local msg = capture.last_errors and (STRUCTURED_INVALID_ERROR .. ":\n" .. capture.last_errors)
      or STRUCTURED_MISSING_ERROR
    return { llm_output = msg, is_error = true }
  end
  if not capture and result.text == "" then
    return { llm_output = SUMMARY_MISSING_ERROR, is_error = true }
  end
  -- A finished task has nothing left to resume.
  if prepared.checkpoint_path then
    theodore.fs.rm(prepared.checkpoint_path)
  end
  return { llm_output = capture and theodore.json.encode(capture.value) or result.text, format = "markdown" }
end

return Runner
