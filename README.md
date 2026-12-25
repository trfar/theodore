# theodore

An agentic coding harness designed for local models.

theodore is built to keep context small. most of the codebase are just tricks to keep whole files, command
output, and dead ends out of your context window.

## Key Design Choices

* `index` - tree-sitter grammars for 30+ languages compiled into the binary.turns each
  file into a skeleton with exact line ranges. Model reads 15 lines instead of 400. In testing,
  this results in ~80% reduced token usage
* `docsearch` - BM25 symbol search over code and markdown, with a definition
  boost for exact matches. One cheap search beats a grep tour in larger codebases.
* `code_execution` — a sandboxed interpreter (monty) with every other tool as
  an async function. Theodore filters, pipes, and summarizes there so model work never
  hits your context.
* Subagent tiers - The subagent's greps and dead ends burn its own context;
  only the summary comes back.
* Background tasks - `Ctrl-B` a slow build and keep working; the result
  arrives as a message when it's done.
* Neovim-style everything - modal input, ctrl keymaps, and a Lua API where
  tools, slash commands, keymaps, and UI are all plugins, built-ins included
  (~23 ship with the binary). `theodore.pack.add` pulls packages from git,
  pinned in `pack-lock.json`, and `theodore.d.luau` gives your editor LSP
  completion for the API.

  (currently my lazygit plugin is built into theodores release. will be removed
  in future releases.)

## Install

No Rust toolchain needed. The installer downloads the prebuilt `td` binary
(macOS arm64 and Intel, Linux, Windows), verifies its checksum, puts it in
`~/.local/bin` (adding that to your shell's `PATH` if needed), and seeds
`~/.config/theodore/providers.toml` from the example if you don't have one yet:

```sh
curl -fsSL https://raw.githubusercontent.com/trfar/theodore/main/install.sh | sh
```

Then edit the seeded `providers.toml` to point at your engine, and run `td` in
a project. `td update` / `td rollback` keep the install current.

Prefer building from source? `cargo install --locked --git
https://github.com/trfar/theodore.git td`, or from a clone: `cargo install
--locked --path .`

## Configure

Providers and models live in `~/.config/theodore/providers.toml` (seeded by
the installer; `td` creates the directory on a source build). Point a provider
at your local inference engine:

```toml
[radiance]
display_name = "Radiance"
protocol = "openai"
base_url = "http://localhost:1024/v1"
api_key_env = "RADIANCE_API_KEY"
top_p = 0.95
default_model = "Qwen4-35B-A3B"

[[radiance.models]]
id = "Qwen4-35B-A3B"
tier = "medium"
context_window = 250000
max_output_tokens = 32000
supports_thinking = true
supports_vision = true

[strata]
display_name = "Strata"
protocol = "openai"
base_url = "http://localhost:8080/v1"
api_key_env = "STRATA_API_KEY"
default_model = "Qwen4-35B-A3B"

[[strata.models]]
id = "Qwen4-35B-A3B"
```

Then run `td` in a project. `td models` lists what's available.
