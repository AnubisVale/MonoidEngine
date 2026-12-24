#!/usr/bin/env bash
# MonoidEngine file-length gate: every Rust file in rust/src and rust/tests MUST be < 1,000 lines.
# Split a file into submodules before it reaches 1,000 lines. Used by .githooks/pre-commit and CI.
set -euo pipefail

repo_root="$(git rev-parse --show-toplevel)"
limit=1000
cd "$repo_root"

violations="$(find rust/src rust/tests -type f -name '*.rs' -print0 \
  | xargs -0 wc -l \
  | awk -v limit="$limit" '$2 != "total" && $1 >= limit { print $1, $2 }')"

if [ -n "$violations" ]; then
  echo "check-file-length: these .rs files have >= $limit lines; split them into submodules:" >&2
  printf '%s\n' "$violations" >&2
  exit 1
fi

count="$(find rust/src rust/tests -type f -name '*.rs' | wc -l | tr -d ' ')"
echo "check-file-length: all $count .rs files in rust/src and rust/tests are under $limit lines."
