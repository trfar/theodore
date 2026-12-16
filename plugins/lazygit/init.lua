-- Hand the terminal to an external TUI -- lazygit by default -- on <C-l>.
--
-- This plugin is a thin Lua layer over the `theodore.ui.run_external` host API:
-- the TUI is torn down, the program owns the tty, and the terminal is restored
-- when it exits. Background agent work keeps running during the handoff -- it
-- lives on the runtime's workers, not the UI thread -- so a model planning the
-- next feature in the background keeps going while you push.
--
-- The `command` option points it at any TUI ("lazygit", "gitui", "k9s", ...).
-- Opt-in by design: only users who install this plugin get the <C-l> binding.
-- The model picker no longer needs <C-l>; it is reachable with :model.

local opts = theodore.api.register_options({
  command = {
    default = "lazygit",
    desc = 'Program to run on the terminal, e.g. "lazygit", "gitui", "k9s".',
  },
  cwd = {
    type = "string",
    desc = "Directory to run in; defaults to the directory project launched from.",
  },
})

-- run_external takes an argv table and runs no shell, so split the configured
-- command on whitespace. Quoted arguments are not supported.
local function split_cmd(s)
  local argv = {}
  for word in s:gmatch("%S+") do
    argv[#argv + 1] = word
  end
  return argv
end

local function open()
  -- The host API is new; on a build without it, say so instead of throwing.
  if type(theodore.ui.run_external) ~= "function" then
    theodore.ui.flash("this build has no theodore.ui.run_external")
    return
  end

  local run_opts = opts.cwd and { cwd = opts.cwd } or nil
  local code = theodore.ui.run_external(split_cmd(opts.command), run_opts)
  if code == -1 then
    theodore.ui.flash(opts.command .. " failed to start -- is it installed and on PATH?")
  end
end

theodore.api.register_command({
  name = ":lazygit",
  description = "Open lazygit (or the configured TUI) in the terminal",
  handler = open,
})

theodore.keymap.set({ "n", "i" }, "<C-l>", open, { desc = "Open lazygit" })