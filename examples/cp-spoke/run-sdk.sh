#!/usr/bin/env bash
# Canonical Control Plane spoke invocation. The runner owns the
# environment, the worktree, and checkpointing; td owns only the agent
# run. See docs/control-plane.md.
#
# Required environment (set by the runner, scrubbed):
#   HOME, THEODORE_CONFIG_DIR, THEODORE_DATA_DIR, THEODORE_STATE_DIR,
#   THEODORE_CACHE_DIR, CARGO_TARGET_DIR, PATH
# Required arguments:
#   $1 worktree dir, $2 session id, $3 events file
set -euo pipefail

worktree="${1:?usage: run-sdk.sh <worktree-dir> <session-id> <events-file>}"
session_id="${2:?usage: run-sdk.sh <worktree-dir> <session-id> <events-file>}"
events_file="${3:?usage: run-sdk.sh <worktree-dir> <session-id> <events-file>}"

cd "$worktree"

exec td --print \
  --input-format stream-json \
  --output-format stream-json \
  --session-id "$session_id" \
  --permission-mode default \
  --decision-timeout 300 \
  --cp-events-file "$events_file" \
  --trust
