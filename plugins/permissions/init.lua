-- :permissions — browse the rules deciding what the agent may do without
-- asking, and remove the ones a session or a config file holds. Built-in
-- rules are read-only. Removing a config rule edits its file and takes
-- effect on the next prompt; a session rule disappears at the next
-- checkpoint.

local ListPicker = require("theodore.list_picker")

local SECTIONS = {
  { origin = "session", title = "Session" },
  { origin = "config", title = "Config" },
  { origin = "builtin", title = "Built-in" },
}

local function build_items(rules)
  local items = {}
  for _, section in ipairs(SECTIONS) do
    for _, rule in ipairs(rules[section.origin] or {}) do
      items[#items + 1] = {
        label = rule.tool,
        detail = (rule.scope or "*") .. " · " .. rule.effect,
        section = section.title,
        origin = section.origin,
        tool = rule.tool,
        scope = rule.scope,
        effect = rule.effect,
        removable = section.origin ~= "builtin",
      }
    end
  end
  return items
end

local function open()
  while true do
    local rules, err = theodore.permissions.list()
    if not rules then
      theodore.ui.flash(err)
      return
    end
    local items = build_items(rules)
    if #items == 0 then
      theodore.ui.flash("No permission rules")
      return
    end
    local result = ListPicker.open(items, {
      title = " Permissions ",
      footer = {
        { "Ctrl+D", "remove" },
        { "Esc", "close" },
      },
      key = function(item)
        return item.origin .. "|" .. item.tool .. "|" .. (item.scope or "*") .. "|" .. item.effect
      end,
    })
    if result.type ~= "delete" then
      return
    end
    local item = result.item
    if not item or not item.removable then
      theodore.ui.flash("Built-in rules can't be removed")
    else
      local _, remove_err = theodore.permissions.remove(item.origin, item.tool, item.scope, item.effect)
      if remove_err then
        theodore.ui.flash(remove_err)
      else
        theodore.ui.flash("Removed " .. item.tool .. " (" .. item.effect .. ")")
      end
    end
    -- Reopen with a fresh list, so the removal shows at once.
  end
end

theodore.api.register_command({
  name = ":permissions",
  description = "Browse and remove permission rules",
  handler = open,
})