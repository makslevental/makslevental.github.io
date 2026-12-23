"""Extract the Python templates from the post into one importable module (for mypy and the tests)."""
import re
import sys

post, out = sys.argv[1], sys.argv[2]
s = open(post).read()
blocks = [m.group(2) for m in re.finditer(r"^( *)```python\n(.*?)^\1```$", s, re.M | re.S)]
assert len(blocks) == 28, f"expected 28 Python blocks, found {len(blocks)}"
module = []
for i, b in enumerate(blocks, 1):
    if i == 9:  # the indented Dijkstra path-counting fragment inside a gotcha: not a function
        continue
    if i == 5:  # the second has_cycle (explicit stack) shadows the recursive one
        b = b.replace("def has_cycle(", "def has_cycle_iterative(")
    module.append(b)
open(out, "w").write("\n\n".join(module) + "\n")
