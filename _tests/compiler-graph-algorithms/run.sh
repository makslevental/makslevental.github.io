#!/usr/bin/env bash
# Type-checks and tests the Python and C++ templates in "Graph algorithms for compiler
# engineering interviews", extracting them straight from the post.
# Needs uv (for mypy), python3.13 and clang++.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
posts="$here/../../_posts"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

python3 -I "$here/../extract_blocks.py" python "$posts/2026-12-21-compiler-graph-algorithms.md" "$tmp/tpl.py"
echo "== mypy --strict"
(cd "$tmp" && uvx --python 3.13 mypy --strict tpl.py)
echo "== Python tests"
PYTHONPATH="$tmp" python3.13 "$here/test_python.py"

python3 -I "$here/../extract_blocks.py" cpp "$posts/2026-12-21-compiler-graph-algorithms.md" "$tmp/post2.inc"
echo "== C++ build (-Wall -Wextra, ASan + UBSan) and tests"
clang++ -std=c++20 -O1 -Wall -Wextra -Wno-sign-compare -Werror -fsanitize=address,undefined \
    -I "$tmp" "$here/test_cpp.cpp" -o "$tmp/test_cpp"
"$tmp/test_cpp"
