# Control Plane contract

The Control Plane drives Theodore only through the existing SDK mode.
There is no separate headless mode and no git, worktree, or push logic
inside Theodore; those live in the spoke runner.

## Canonical invocation

```bash
td --print \
  --input-format stream-json \
  --output-format stream-json \
  --session-id <cp-session-id> \
  --permission-mode default \
  --decision-timeout 300 \
  --cp-events-file <state-dir>/<task-id>/events.jsonl \
  --allowed-tools <allowlist> \
  --disallowed-tools <denylist> \
  --max-turns <n> \
  --trust
```

- Stdout is pure SDK stream-json. The CP envelope is a separate JSONL
  side channel (`--cp-events-file`), never interleaved with stdout.
- `--yolo` / `bypassPermissions` are never the CP default. Every
  permission `control_request` is answered by the CP, or denied when
  `--decision-timeout` fires (default 300s; `0` waits indefinitely).

## CP event envelope

One JSON object per line, in `src/cp_events.rs`:

```json
{"type":"running","ts":...,"session_id":"..."}
{"type":"needs_decision","ts":...,"session_id":"...","request_id":"req_1","tool":"Bash","options":["allow_once","allow_session","deny","deny_with_guidance"]}
{"type":"completed","ts":...,"session_id":"...","stop_reason":null}
{"type":"error","ts":...,"session_id":"...","error":"..."}
```

## Hold / stop / resume

| CP action | Behavior |
|---|---|
| Hold | Keep the process alive; do not answer the pending `control_request`. |
| Stop | Deny pending requests and terminate the process. On stdin EOF, Theodore denies outstanding requests and drains. |
| Resume | Start a new process with `--resume <session-id>`. Resume is turn-boundary only: a killed process cannot resume mid-turn. |

Sessions persist as append-only JSONL under the state dir, so resume
works across process restarts but not inside an in-flight tool call.

## Scrubbed environment

The runner must scrub the environment before spawning `td`; Theodore
inherits it for bash. Set at least:

```bash
HOME=<scrubbed-home>
THEODORE_CONFIG_DIR=<config>
THEODORE_DATA_DIR=<data>
THEODORE_STATE_DIR=<state>
THEODORE_CACHE_DIR=<cache>
CARGO_TARGET_DIR=<shared-build-cache>
PATH=<minimal>
```

Unset `GH_TOKEN`, `GITHUB_TOKEN`, `AWS_*`, `OPENAI_API_KEY`,
`ANTHROPIC_API_KEY`, and `SSH_AUTH_SOCK`. SDK mode warns on stderr
(stdout stays protocol-pure) if any of these are present.

`THEODORE_*_DIR` overrides win over the XDG/HOME-derived layout
(`storage/src/paths.rs`); empty values count as unset.

## Local checkpointing (runner-side)

After a `completed` event, the runner may stage and commit locally in
the isolated worktree — see `examples/cp-spoke/checkpoint.sh`. It
refuses to run off an `agent/*` branch and never pushes. A human
reviews and pushes.
