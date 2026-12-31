#!/usr/bin/env bash
# Local-only checkpoint for a Control Plane spoke worktree.
#
# Stages and commits on the current branch, which must be an isolated
# `agent/<task-id>` branch. Never pushes, never creates or switches
# branches, never touches worktrees. A human reviews and pushes.
set -euo pipefail

worktree="${1:?usage: checkpoint.sh <worktree-dir> <task-id>}"
task_id="${2:?usage: checkpoint.sh <worktree-dir> <task-id>}"

cd "$worktree"

branch="$(git symbolic-ref --quiet --short HEAD || true)"
case "$branch" in
  agent/*) ;;
  *)
    echo "refusing to checkpoint on branch '$branch' (want agent/*)" >&2
    exit 1
    ;;
esac

if git diff --quiet && git diff --cached --quiet && [ -z "$(git status --porcelain)" ]; then
  echo "nothing to checkpoint"
  exit 0
fi

git add -A
git commit -m "agent: $task_id"
git rev-parse HEAD
