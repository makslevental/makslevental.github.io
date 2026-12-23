#!/usr/bin/env python3
"""Pull decode throughput per batch size out of the part-2 benchmark log.
usage: results_to_csv.py results.log WEIGHTS(BF16|Q8_0) out.csv
Writes series,B,tg (tok/s summed over the batch)."""
import re, sys

log, weights, out = sys.argv[1:4]
rows, section = [], None
for line in open(log):
    if line.startswith("=="):
        section = line.strip()
        continue
    if section is None or not section.endswith(weights):
        continue
    f = [c.strip() for c in line.split("|")]
    if section.startswith("== llama.cpp") and len(f) > 9 and f[3].isdigit():
        rows.append(("llama.cpp", int(f[3]), float(f[8])))
    m = re.match(r"level (\d+):", line)
    if section.startswith("== engine") and m and len(f) > 7 and f[3].isdigit():
        rows.append((f"level {m.group(1)}", int(f[3]), float(f[7])))
with open(out, "w") as fo:
    fo.write("series,B,tg\n")
    for r in rows:
        fo.write(f"{r[0]},{r[1]},{r[2]}\n")
