#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
KEEP_LCOV=0
if [[ "${1:-}" == "--keep-lcov" ]]; then
  KEEP_LCOV=1
fi

UNIT_MIN="75.0"
INT_MIN="50.0"

UNIT_LCOV="$ROOT/rust/coverage-unit.lcov"
INT_LCOV="$ROOT/rust/coverage-integration.lcov"
ALL_LCOV="$ROOT/rust/coverage-all.lcov"

cleanup() {
  if [[ "$KEEP_LCOV" -eq 0 ]]; then
    rm -f "$UNIT_LCOV" "$INT_LCOV" "$ALL_LCOV"
  fi
}
trap cleanup EXIT

cd "$ROOT/rust"

echo "==> Measuring unit coverage (--lib)..."
cargo llvm-cov --lib --lcov --output-path "$UNIT_LCOV" >/dev/null

echo "==> Measuring integration coverage (--test '*')..."
cargo llvm-cov --test '*' --lcov --output-path "$INT_LCOV" >/dev/null

echo "==> Measuring combined coverage (--all-targets)..."
cargo llvm-cov --all-targets --lcov --output-path "$ALL_LCOV" >/dev/null

lcov_stats() {
  awk -F: '
    /^LF:/ { lf += $2 }
    /^LH:/ { lh += $2 }
    END {
      pct = (lf > 0) ? (lh * 100.0 / lf) : 0.0;
      printf "%d %d %.2f", lh, lf, pct;
    }
  ' "$1"
}

read -r U_LH U_LF U_PCT <<< "$(lcov_stats "$UNIT_LCOV")"
read -r I_LH I_LF I_PCT <<< "$(lcov_stats "$INT_LCOV")"
read -r A_LH A_LF A_PCT <<< "$(lcov_stats "$ALL_LCOV")"

echo ""
echo "================ MonoidEngine Coverage Summary ================"
printf "  %-14s %6d / %-6d  (%6.2f%%)  [target >= %s%%]
" "Unit (--lib):" "$U_LH" "$U_LF" "$U_PCT" "$UNIT_MIN"
printf "  %-14s %6d / %-6d  (%6.2f%%)  [target >= %s%%]
" "Integration:" "$I_LH" "$I_LF" "$I_PCT" "$INT_MIN"
printf "  %-14s %6d / %-6d  (%6.2f%%)
" "Combined:" "$A_LH" "$A_LF" "$A_PCT"
echo "==============================================================="

FAIL=0
if awk -v p="$U_PCT" -v m="$UNIT_MIN" 'BEGIN { exit !(p < m) }'; then
  echo "FAIL: Unit coverage ${U_PCT}% is below target ${UNIT_MIN}%"
  FAIL=1
fi
if awk -v p="$I_PCT" -v m="$INT_MIN" 'BEGIN { exit !(p < m) }'; then
  echo "FAIL: Integration coverage ${I_PCT}% is below target ${INT_MIN}%"
  FAIL=1
fi

if [[ "$FAIL" -ne 0 ]]; then
  exit 1
fi
echo "PASS: Unit (>=${UNIT_MIN}%) and Integration (>=${INT_MIN}%) Codecov thresholds satisfied."
