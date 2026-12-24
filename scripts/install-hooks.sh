#!/usr/bin/env bash
# Enable the versioned git hooks in .githooks/ for this clone.
set -euo pipefail
repo_root="$(git rev-parse --show-toplevel)"
cd "$repo_root"
git config core.hooksPath .githooks
chmod +x .githooks/* 2>/dev/null || true
echo "Git hooks enabled: core.hooksPath=.githooks (pre-commit runs clippy::all with -D warnings)."
if ! cargo clippy --version >/dev/null 2>&1; then
  echo "Note: clippy is not installed; run: rustup component add clippy"
fi
