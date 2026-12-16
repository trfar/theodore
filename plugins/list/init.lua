local dir_listing = require("theodore.dir_listing")
local list_helpers = require("list_helpers")
local shorten_path = require("theodore.shorten_path")

local DESCRIPTION =
  [[List directory contents. Returns entry names sorted alphabetically, directories first with a trailing /.

- Includes dotfiles.
- Filters out instruction files (AGENTS.md, CLAUDE.md, COPILOT.md).]]

theodore.api.register_prompt_hint({
  slot = "tool_usage",
  content = [[
- Use the **list** tool to see what a directory contains.]],
})

theodore.api.register_tool({
  name = "list",
  starts_early = true,
  permission = "fs_read",
  kind = "read",
  description = DESCRIPTION,

  schema = {
    type = "object",
    properties = {
      path = {
        type = "string",
        description = "Absolute path to the directory",
        required = true,
      },
    },
  },

  header = function(input)
    local buf = theodore.ui.buf()
    buf:line({ { shorten_path(input.path or ""), "path" } })
    return buf
  end,

  restore = function(_input, output, is_error, ctx)
    if is_error then
      return nil
    end
    return dir_listing.view(output, ctx)
  end,

  handler = function(input, ctx)
    local result = list_helpers.handler(input, ctx)
    if not result.is_error then
      result.body = dir_listing.view(result.llm_output, ctx)
    end
    return result
  end,
})
