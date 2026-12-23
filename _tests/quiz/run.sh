#!/usr/bin/env bash
# Tests the quiz app: FSRS against py-fsrs, unit tests for the pure modules, and a headless
# Chrome click-through at phone and desktop sizes. Needs uv, node and Google Chrome.
# Set QUIZ_SCREENSHOTS=<dir> to keep the browser check's screenshots.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$here/../.."
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

echo "== py-fsrs 6.3.4 reference cases"
uv run --no-project --with fsrs==6.3.4 python -I "$here/fsrs_reference.py" > "$tmp/fsrs_cases.json"
echo "== unit tests"
FSRS_CASES="$tmp/fsrs_cases.json" node --test "$here"/*.test.js
if [ -f "$here/browser_check.js" ]; then
  echo "== browser check (phone + desktop)"
  node "$here/browser_check.js" "$root" "${QUIZ_SCREENSHOTS:-$tmp/screenshots}"
fi
