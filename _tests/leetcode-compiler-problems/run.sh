#!/usr/bin/env bash
# Type-checks and tests the Python and C++ solutions to the "missing" problems in the compiler post,
# extracting them straight from the post. Needs uv (for mypy), python3.13 and clang++.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
post="$here/../../_posts/2026-12-25-leetcode-compiler-problems.md"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

python3 -I "$here/extract.py" python "$tmp/templates.py" "$post"
echo "== mypy --strict"
(cd "$tmp" && uvx --python 3.13 mypy --strict templates.py)
echo "== Python tests"
PYTHONPATH="$tmp" python3.13 "$here/test_python.py"

python3 -I "$here/extract.py" cpp "$tmp/snippets.inc" "$post"
echo "== C++ build (-Wall -Wextra, ASan + UBSan) and tests"
clang++ -std=c++20 -O1 -Wall -Wextra -Wno-sign-compare -Werror -fsanitize=address,undefined \
    -I "$tmp" "$here/test_cpp.cpp" -o "$tmp/test_cpp"
"$tmp/test_cpp"
