local docsearch = theodore.docsearch

theodore.api.register_tool({
  name = "docsearch",
  description = [[Search project code and documentation by name or keywords.
Returns the best-matching sections with path and line range.
Use this FIRST to find where a function, class or struct is defined.

Supports: code files (Rust, Python, JS, TS, C, C++, etc.) and documentation (Markdown).
Ranking: BM25 with definition boost for exact symbol matches.]],

  schema = {
    type = "object",
    properties = {
      query = { type = "string", description = "What to find: function names, classes, keywords", required = true },
      k = { type = "integer", description = "Results to return (default 6)", min = 1, max = 20 },
      path = { type = "string", description = "Only files under this path (optional)" },
    },
  },

  permission = "fs_read",
  starts_early = true,
  kind = "search",

  handler = function(input, ctx)
    local query = input.query
    local k = input.k or 6
    local path = input.path

    if not query or query == "" then
      return { llm_output = "error: query is required", is_error = true }
    end

    -- Search the index
    local results, err = docsearch.search(query, k, path)
    if err then
      return { llm_output = "error: " .. err, is_error = true }
    end

    if #results == 0 then
      return {
        llm_output = "No sections match '" .. query .. "'. Try other words or names, or use grep for exact text matches.",
        is_error = false,
      }
    end

    -- Format output: top 3 with full text, rest as pointers
    local output_lines = {}
    local annotations = {}

    for i, hit in ipairs(results) do
      if i <= 3 then
        -- Full text for top 3
        table.insert(output_lines, string.format("── %s:%d-%d · %s",
          hit.path, hit.line_start, hit.line_end, hit.heading))
        table.insert(output_lines, hit.text)
        table.insert(output_lines, "")
      else
        -- Pointer for rest
        table.insert(output_lines, string.format("   %s:%d-%d · %s",
          hit.path, hit.line_start, hit.line_end, hit.heading))
      end
    end

    local llm_output = table.concat(output_lines, "\n")
    local annotation = string.format("%d sections (%d ms)", #results, hit.micros / 1000)

    return {
      llm_output = llm_output,
      annotation = annotation,
    }
  end,
})

-- Register prompt hint to encourage docsearch usage
theodore.api.register_prompt_hint({
  slot = "tool_usage",
  content = "- Use **docsearch** first to find where functions, classes or structs are defined. It searches across all files and returns exact line ranges. Use grep for exact text matches or regex patterns.",
})