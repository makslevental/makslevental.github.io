#!/usr/bin/env bash
# Type-checks and tests the Python and C++ templates in the graph LeetCode patterns post,
# extracting them straight from the post. Needs uv (for mypy), python3.13 and clang++.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
post="$here/../../_posts/2026-12-21-graph-leetcode-patterns.md"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

python3 -I "$here/build_python.py" "$post" "$tmp/templates.py"
echo "== mypy --strict"
(cd "$tmp" && uvx --python 3.13 mypy --strict templates.py)
echo "== Python tests"
PYTHONPATH="$tmp" python3.13 "$here/test_python.py"

python3 -I "$here/build_cpp.py" "$post" "$tmp/snippets.inc"
echo "== C++ build (-Wall -Wextra, ASan + UBSan) and tests"
clang++ -std=c++20 -O1 -Wall -Wextra -Wno-sign-compare -Werror -fsanitize=address,undefined \
    -I "$tmp" "$here/test_cpp.cpp" -o "$tmp/test_cpp"
"$tmp/test_cpp"
