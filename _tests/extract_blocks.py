"""Join all fenced code blocks of one language from a post into a single file.

usage: extract_blocks.py LANG POST OUT [PRELUDE]
PRELUDE (optional) is written first, e.g. an import of the previous post's code.
"""
import re
import sys

lang, post, out = sys.argv[1:4]
prelude = sys.argv[4] + "\n" if len(sys.argv) > 4 else ""
s = open(post).read()
blocks = [m.group(2) for m in re.finditer(rf"^( *)```{lang}\n(.*?)^\1```$", s, re.M | re.S)]
assert blocks, f"no {lang} blocks in {post}"
open(out, "w").write(prelude + "\n\n".join(blocks) + "\n")
