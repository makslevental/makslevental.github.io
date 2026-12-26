#!/usr/bin/env bash
# Type-checks and tests the Python and C++ solutions in the LeetCode math-factoids post.
#   run.sh          -> run every test in tests/
#   run.sh KEY ...  -> run only tests/KEY_test.{py,cpp} (e.g. run.sh nt1 games)
# Needs uv (for mypy), python3.13 and clang++.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
post="$here/../../_posts/2026-12-25-leetcode-math-factoids.md"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

mds=("$post")
if [ $# -eq 0 ]; then
    keys=()
    for f in "$here"/tests/*_test.py; do k="$(basename "$f" _test.py)"; keys+=("$k"); done
else
    keys=("$@")
fi

python3 -I "$here/extract.py" python "$tmp/templates.py" "${mds[@]}"
echo "== mypy --strict"
(cd "$tmp" && uvx --python 3.13 mypy --strict templates.py)
for k in "${keys[@]}"; do
    echo "== Python tests: $k"
    PYTHONPATH="$tmp" python3.13 "$here/tests/${k}_test.py"
done

python3 -I "$here/extract.py" cpp "$tmp/snippets.inc" "${mds[@]}"
{
    echo '#include "snippets.inc"'
    for k in "${keys[@]}"; do echo "#include \"$here/tests/${k}_test.cpp\""; done
    echo '#include <cstdio>'
    echo 'int main() {'
    for k in "${keys[@]}"; do echo "    test_${k}(); std::puts(\"${k}: ok\");"; done
    echo '}'
} > "$tmp/main.cpp"
echo "== C++ build (-Wall -Wextra, ASan + UBSan) and tests"
clang++ -std=c++20 -O1 -Wall -Wextra -Wno-sign-compare -Werror -fsanitize=address,undefined \
    -I "$tmp" "$tmp/main.cpp" -o "$tmp/test_cpp"
"$tmp/test_cpp"
