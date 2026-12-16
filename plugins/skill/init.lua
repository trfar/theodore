local SKILL_FILE = "SKILL.md"
local NOT_FOUND = "skill not found: "
local REFERENCE_FILE = "lua-api.md"
local REFERENCE_UNAVAILABLE = "(unavailable; full reference inlined below)"
local shorten_path = require("theodore.shorten_path")
local ToolView = require("theodore.tool_view")
local helpers = require("skill_helpers")
local parse_frontmatter = helpers.parse_frontmatter
local skill_fields = helpers.skill_fields
local build_skill_list = helpers.build_skill_list
local format_output = helpers.format_output
local parse_output = helpers.parse_output

local PROJECT_SKILL_DIRS = {
  ".project/skills",
  ".claude/skills",
  ".opencode/skills",
  ".agents/skills",
}
local GLOBAL_SKILL_DIRS = {
  ".claude/skills",
  ".config/opencode/skills",
  ".agents/skills",
}

local function scan_skill_dir(dir, skills)
  local entries = theodore.fs.dir(dir)
  if not entries then
    return
  end
  for _, entry in ipairs(entries) do
    if entry[2] == "directory" then
      local skill_path = theodore.fs.joinpath(dir, entry[1], SKILL_FILE)
      local content = theodore.fs.read(skill_path)
      if content then
        local fm, body = parse_frontmatter(content)
        if body and #body > 0 then
          local name, description = skill_fields(fm, entry[1])
          skills[name] = {
            name = name,
            description = description,
            content = body,
            location = skill_path,
          }
        end
      end
    end
  end
end

local function find_project_ancestors()
  local cwd = theodore.uv.cwd()
  if not cwd then
    return {}
  end
  local dirs = { cwd }
  if theodore.fs.metadata(theodore.fs.joinpath(cwd, ".git")) then
    return dirs
  end
  for _, parent in ipairs(theodore.fs.parents(cwd)) do
    dirs[#dirs + 1] = parent
    if theodore.fs.metadata(theodore.fs.joinpath(parent, ".git")) then
      break
    end
  end
  return dirs
end

local opts = theodore.api.register_options({
  plugin_dev = { default = true, desc = "Offer the builtin theodore-plugin-dev skill for writing project plugins." },
})

local ok, builtin, reference = pcall(function()
  return require("plugin_dev"), require("plugin_dev_reference")
end)
if not ok then
  theodore.log.warn("builtin plugin_dev skill unavailable: " .. tostring(builtin))
  builtin = nil
end

local function resolve_builtin_content()
  local state = theodore.env.state_dir()
  if state then
    local dir = theodore.fs.joinpath(state, "docs")
    local path = theodore.fs.joinpath(dir, REFERENCE_FILE)
    local _, err = theodore.fs.mkdir(dir, { parents = true })
    if not err then
      _, err = theodore.fs.write(path, reference.content)
    end
    if not err then
      return (builtin.content:gsub(builtin.reference_placeholder, function()
        return path
      end))
    end
    theodore.log.warn("failed to write lua api reference to " .. path .. ": " .. tostring(err))
  end
  local content = builtin.content:gsub(builtin.reference_placeholder, REFERENCE_UNAVAILABLE)
  return content .. "\n---\n\n" .. reference.content
end

local function discover_skills()
  local skills = {}

  if builtin and opts.plugin_dev then
    skills[builtin.name] = {
      name = builtin.name,
      description = builtin.description,
      content = builtin.content,
      location = "builtin:" .. builtin.name,
      resolve = resolve_builtin_content,
    }
  end

  local config = theodore.env.config_dir()
  if config then
    scan_skill_dir(theodore.fs.joinpath(config, "skills"), skills)
  end

  local home = theodore.uv.os_homedir()
  if home then
    for _, rel in ipairs(GLOBAL_SKILL_DIRS) do
      scan_skill_dir(theodore.fs.joinpath(home, rel), skills)
    end
  end

  for _, ancestor in ipairs(find_project_ancestors()) do
    for _, rel in ipairs(PROJECT_SKILL_DIRS) do
      scan_skill_dir(theodore.fs.joinpath(ancestor, rel), skills)
    end
  end

  return skills
end

local function view_opts(ctx)
  local tol = ctx:tool_output_lines()
  return { max_lines = (tol and tol.other) or 3, keep = "head" }
end

-- Live call and restore both draw from the llm text, so the two views
-- cannot drift. Nil when the text is not a skill listing.
local function skill_view(output, ctx)
  local location, content = parse_output(output)
  if not location then
    return nil
  end

  local buf = theodore.ui.buf()
  local view = ToolView.new(buf, view_opts(ctx))
  buf:on("click", function()
    view:toggle()
  end)
  view:set_highlight(content, location:match("%.([^%.]+)$") or "md")
  view:finish()

  local header = theodore.ui.buf()
  header:line({ { shorten_path(location), "path" } })
  return { body = buf, header = header }
end

local boot_skills = discover_skills()
local description = "Load a skill that provides instructions and workflows for specific tasks."
  .. build_skill_list(boot_skills)

theodore.api.register_tool({
  name = "skill",
  kind = "read",
  description = description,
  permission = "fs_read",

  schema = {
    type = "object",
    properties = {
      name = { type = "string", description = "Name of the skill to load", required = true },
    },
  },

  header = function(input)
    return input.name
  end,

  restore = function(_input, output, _is_error, ctx)
    return skill_view(output, ctx) or ToolView.restore(output, view_opts(ctx))
  end,

  handler = function(input, ctx)
    if not input.name then
      return { llm_output = "error: name is required", is_error = true }
    end

    local skills = discover_skills()
    local skill = skills[input.name]
    if not skill then
      local available = build_skill_list(skills)
      return { llm_output = NOT_FOUND .. input.name .. available, is_error = true }
    end
    if skill.resolve then
      skill.content = skill.resolve()
    end

    local llm_output = format_output(skill.location, skill.content)
    local result = skill_view(llm_output, ctx)
    if not result then
      return { llm_output = llm_output, is_error = true }
    end
    result.llm_output = llm_output
    return result
  end,
})
