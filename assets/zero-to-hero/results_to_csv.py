#!/usr/bin/env python3
"""Pull the BF16 depth-0 ladder out of the benchmark log into ladder.csv.
usage: results_to_csv.py results.log ladder.csv"""
import re, sys

NAMES = ["naive", "coalesced GEMV", "parallel RMSNorm", "fusion", "HIP graph",
         "WMMA GEMM", "split-K decode attn", "WMMA flash attn"]
vals, section = {}, None
for line in open(sys.argv[1]):
    if line.startswith("=="):
        section = line.strip()
    m = re.match(r"level (\d+)\s+(pp512|tg128) @ d(\d+):\s+([\d.]+)", line)
    if m and section == "== engine ladder, BF16, d0" and m.group(3) == "0":
        vals.setdefault(int(m.group(1)), {})[m.group(2)] = m.group(4)
with open(sys.argv[2], "w") as f:
    f.write("level,name,pp512,tg128\n")
    for L in sorted(vals):
        f.write(f"{L},{NAMES[L]},{vals[L]['pp512']},{vals[L]['tg128']}\n")
missing = sorted(set(range(8)) - set(vals))
print("missing levels:", missing) if missing else None
