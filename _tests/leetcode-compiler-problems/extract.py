"""Concatenate every top-level ```<lang> block from the given markdown files into one file.

usage: extract.py {python,cpp} OUT MD [MD ...]
"""
import re
import sys

lang, out, *mds = sys.argv[1:]
blocks = []
for md in mds:
    s = open(md).read()
    blocks += [m.group(1) for m in re.finditer(rf"^```{lang}\n(.*?)^```$", s, re.M | re.S)]
assert blocks, f"no {lang} blocks in {mds}"
open(out, "w").write("\n\n".join(blocks) + "\n")
print(f"{len(blocks)} {lang} blocks")
