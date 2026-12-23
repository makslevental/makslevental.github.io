#!/usr/bin/env bash
# Type-checks and tests the Python and C++ templates in "Still more graph algorithms for
# compiler engineering interviews", extracting them straight from the posts (the tests also
# use the second post's dominators and the fourth post's Liu ordering).
# Needs uv (for mypy), python3.13 and clang++.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
posts="$here/../../_posts"
x="$here/../extract_blocks.py"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

python3 -I "$x" python "$posts/2026-12-21-compiler-graph-algorithms.md" "$tmp/tpl.py"
python3 -I "$x" python "$posts/2026-12-21-even-more-compiler-graph-algorithms.md" "$tmp/tpl4.py" \
    "from tpl import dominance_checker, dominance_frontiers, min_cut, place_phis, rename"
python3 -I "$x" python "$posts/2026-12-21-still-more-compiler-graph-algorithms.md" "$tmp/tpl5.py"
echo "== mypy --strict"
(cd "$tmp" && uvx --python 3.13 mypy --strict tpl5.py)
echo "== Python tests"
PYTHONPATH="$tmp" python3.13 "$here/test_python.py"

python3 -I "$x" cpp "$posts/2026-12-21-compiler-graph-algorithms.md" "$tmp/post2.inc"
python3 -I "$x" cpp "$posts/2026-12-21-still-more-compiler-graph-algorithms.md" "$tmp/post5.inc"
echo "== C++ build (-Wall -Wextra, ASan + UBSan) and tests"
clang++ -std=c++20 -O1 -Wall -Wextra -Wno-sign-compare -Werror -fsanitize=address,undefined \
    -I "$tmp" "$here/test_cpp.cpp" -o "$tmp/test_cpp"
"$tmp/test_cpp"
