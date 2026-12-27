local ToolView = require("theodore.tool_view")
local helpers = require("memory_helpers")

local WRITE_TOOLS = { "write", "edit", "multiedit", "edit_lines", "insert_lines" }

local function memories_path_suffix(): string?
  local cwd = theodore.uv.cwd()
  if not cwd then
    return nil
  end
  local root = theodore.fs.root(cwd, ".git") or cwd
  return "projects/" .. helpers.project_id(root) .. "/memories"
end

-- Notes live outside cwd, where file-write tools normally prompt; pre-allow
-- them here so the agent can edit notes directly.
local function register_write_rules()
  local state = theodore.env.state_dir()
  local suffix = memories_path_suffix()
  if not state or not suffix then
    return
  end
  local dir = theodore.fs.joinpath(state, suffix)
  for _, tool in ipairs(WRITE_TOOLS) do
    -- The edit sub-tools are opt-in, and a rule naming an unregistered tool
    -- is dropped with a warning. Ask first, or a default config logs that
    -- warning at every startup.
    if theodore.api.get_tool(tool) then
      theodore.api.register_permission_rule({ tool = tool, scope = dir .. "/**" })
    end
  end
end
register_write_rules()

-- Reads and writes share one directory: the state dir. `~/.project` is read only
-- by `project migrate xdg`, so preferring it here would return a directory this
-- version never writes to.
local function resolve_dir(): string?
  local suffix = memories_path_suffix()
  local state = theodore.env.state_dir()
  if not state then
    return nil, "cannot resolve state dir"
  end
  if not suffix then
    return nil, "cannot resolve project dir"
  end
  return theodore.fs.joinpath(state, suffix)
end

theodore.api.register_prompt_hint({
  prompt = "system",
  slot = "after_instructions",
  content = function()
    local dir = resolve_dir()
    if not dir then
      return nil
    end
    local tag_line = helpers.format_tag_line(dir, helpers.MAX_TAGS)
    if not tag_line then
      return nil
    end
    return "\n\nMemory tags (memory `read` by `tags`): " .. tag_line .. "\n"
  end,
})

theodore.api.register_prompt_hint({
  slot = "tool_usage",
  content = "- Proactively save non-obvious project gotchas and architecture decisions to **memory**.",
})

local function render_content(content, path, ctx)
  local buf = theodore.ui.buf()
  local tol = ctx:tool_output_lines()
  local view = ToolView.new(buf, {
    max_lines = (tol and tol.write) or 5,
    keep = "head",
  })
  buf:on("click", function()
    view:toggle()
  end)

  local ext = path:match("%.([^%.]+)$") or "md"
  if not view:set_highlight(content, ext) then
    view:append_text(content)
  end
  view:finish()
  return buf
end

local function cmd_read(path, dir, ctx)
  local file_path, err = helpers.safe_resolve(dir, path)
  if not file_path then
    return nil, err
  end
  local content, read_err = theodore.fs.read(file_path)
  if not content then
    return nil, "read error: " .. read_err
  end
  local formatted =
    helpers.cap_read_output(helpers.format_read_entry(path, #content, content), helpers.CAP_HINT_REWRITE, ctx)
  return {
    llm_output = formatted,
    body = render_content(formatted, path, ctx),
  }
end

-- A frontmatter block in `content` is honoured but worth teaching around, so the
-- result says where the tags went instead of leaving that to guesswork.
local function cmd_write(path, content, tags, dir, ctx, force)
  local file_path, err = helpers.safe_resolve(dir, path)
  if not file_path then
    return nil, err
  end
  -- Replacing an existing note drops everything in it, so refuse unless the
  -- caller says so: `append` and `edit` are the ways to change a note in place.
  if not force and theodore.fs.metadata(file_path) then
    return nil, "'" .. path .. "' already exists. Use append to add to it, edit for targeted changes, or pass force = true to replace it."
  end

  local inline_tags, body, stripped = helpers.take_frontmatter(content)
  local size_err = helpers.validate_write_size(body)
  if size_err then
    return nil, size_err
  end
  local explicit = tags and #tags > 0
  local adopted = not explicit and inline_tags ~= nil
  local normalized, tag_err, note = helpers.validate_write_tags(explicit and tags or inline_tags or {})
  if tag_err then
    return nil, tag_err
  end
  local full = helpers.encode_frontmatter(normalized) .. body
  local _, mkdir_err = theodore.fs.mkdir(dir, { parents = true })
  if mkdir_err then
    return nil, "write error: " .. mkdir_err
  end
  local ok, write_err = theodore.fs.write(file_path, full)
  if not ok then
    return nil, "write error: " .. tostring(write_err)
  end
  return {
    llm_output = "wrote "
      .. path
      .. " (tags: "
      .. (#normalized > 0 and table.concat(normalized, ", ") or helpers.TAGS_FROM_STEM)
      .. ")"
      .. helpers.advisory_suffix(note, stripped, adopted),
    body = render_content(body, path, ctx),
  }
end

-- A running note grows by delta, so `append` never asks the model to re-send what
-- is already on it. The reply view shows the delta, not the whole note.
local function cmd_append(path, content, tags, dir, ctx)
  local res, err = helpers.append_note(dir, path, content, tags)
  if not res then
    return nil, err
  end
  res.body = render_content(res.body, path, ctx)
  return res
end

local function cmd_delete(path, dir)
  local file_path, err = helpers.safe_resolve(dir, path)
  if not file_path then
    return nil, err
  end
  if not theodore.fs.metadata(file_path) then
    return nil, "'" .. path .. "' does not exist"
  end
  local ok, rm_err = theodore.fs.rm(file_path)
  if not ok then
    return nil, "delete error: " .. tostring(rm_err)
  end
  return "deleted " .. path
end

local function with_dir(res, dir)
  local prefix = "dir: " .. dir .. "\n\n"
  if type(res) == "string" then
    return prefix .. res
  end
  res.llm_output = prefix .. res.llm_output
  return res
end

theodore.api.register_tool({
  name = "memory",
  description = "Persistent, project-scoped scratchpad for learnings, patterns, decisions, and gotchas across sessions.\n\n"
    .. "- Notes are retrieved by tag; reuse the tags from your system prompt when they fit.\n"
    .. "- Save important context before compaction or to build up project knowledge.\n"
    .. "- Keep entries concise and current. Delete outdated information.\n"
    .. "- `append` adds to a note without reading it back or resending what is on it; `write` condenses or replaces a note.\n"
    .. "- Notes are plain files; `list` and `read` report the dir, so use the edit tool on `<dir>/<name>` for targeted changes.",

  schema = {
    type = "object",
    properties = {
      command = {
        type = "string",
        enum = { "list", "read", "write", "append", "delete" },
        hint = "memory has no search. Use list or read with tags to find an entry, then write it back with the new content.",
        description = "- `list`: tag-grouped index, no bodies; optional `tags`.\n"
          .. "- `read`: one body by `path`, or collated bodies by `tags`.\n"
          .. "- `write`: create `path` with `content`; optional `tags`. Overwriting an existing note needs `force = true`.\n"
          .. "- `append`: add `content` to the end of `path`, creating it with `tags` when missing. Refused when the note would pass the read cap, condense it with `write`.\n"
          .. "- `delete`: `path`.",
        required = true,
      },
      path = {
        type = "string",
        description = "Relative path, e.g. 'architecture.md'.",
      },
      content = {
        type = "string",
        description = "Body for write or append. Tags go in `tags`. Never include frontmatter.",
      },
      tags = {
        type = "array",
        items = { type = "string" },
        description = "snake_case tags. Filter for list/read; assigned on write, or on append when the memory is new (defaults to the filename stem).",
      },
      force = {
        type = "boolean",
        description = "With `write`: replace an existing note. Without it, writing over an existing note is refused; use append or edit instead.",
      },
    },
  },

  header = function(input)
    local parts = { input.command or "" }
    if input.path then
      parts[#parts + 1] = input.path
    elseif input.tags then
      parts[#parts + 1] = table.concat(input.tags, ",")
    end
    return table.concat(parts, " ")
  end,

  restore = function(input, output, _is_error, ctx)
    local content = ((input.command == "write" or input.command == "append") and input.content) or output
    return render_content(content, input.path or "memory.md", ctx)
  end,

  handler = function(input, ctx)
    if type(input.tags) == "string" then
      input.tags = { input.tags }
    end
    local cmd = input.command
    local dir, dir_err = resolve_dir()
    local verr = helpers.validate_input(input, dir)
    if verr then
      return { llm_output = "error: " .. verr, is_error = true }
    end
    if not dir then
      return { llm_output = "error: " .. dir_err, is_error = true }
    end

    local result, err
    if cmd == "list" then
      result, err = helpers.format_list(dir, input.tags, ctx)
    elseif cmd == "read" then
      if input.tags and #input.tags > 0 then
        result, err = helpers.format_read(dir, input.tags, ctx)
      else
        result, err = cmd_read(input.path, dir, ctx)
      end
    elseif cmd == "write" then
      result, err = cmd_write(input.path, input.content, input.tags, dir, ctx, input.force)
    elseif cmd == "append" then
      result, err = cmd_append(input.path, input.content, input.tags, dir, ctx)
    elseif cmd == "delete" then
      result, err = cmd_delete(input.path, dir)
    end
    if err then
      return { llm_output = "error: " .. err, is_error = true }
    end
    if cmd == "list" or cmd == "read" then
      return with_dir(result, dir)
    end
    return result
  end,
})

-- Memory command removed - use the memory tool directly
