#!/usr/bin/env python3
"""Serving chart for part 3: output throughput, median time to first token
(log scale) and p99 time between tokens, against load, for llama-server and
two engine levels. Inline SVG using the site's CSS tokens (follows the
light/dark toggle); every point has a <title> tooltip; the post's tables are
the text view.  usage: serving_chart.py sweep.csv OUT.svg"""
import csv, math, sys
from collections import defaultdict
d = defaultdict(dict)
for r in csv.DictReader(open(sys.argv[1])):
    d[r["system"]][r["trace"]] = {k: float(r[k]) for k in ("tps", "ttft50", "ttft99", "tbt50", "tbt99")}
TRACES = [("rate0.25", "0.25"), ("rate0.5", "0.5"), ("rate1", "1"), ("burst", "all at once")]
SERIES = [("engine_l5", "s1", "engine, level 5"), ("engine_l1", "s2", "engine, level 1"),
          ("llama_np32", "s3", "llama-server, 32 slots"), ("llama_np16", "s4", "llama-server, 16 slots")]
W, PW, PH, LEFT, GAP, TOP = 920, 236, 230, 60, 60, 96
H = TOP + PH + 50
xs = lambda i, x0: x0 + 18 + i * (PW - 36) / (len(TRACES) - 1)
out = [f'<svg class="zths-chart" viewBox="0 0 {W} {H}" width="100%" role="img" aria-labelledby="zths-t zths-d" xmlns="http://www.w3.org/2000/svg">',
       '<title id="zths-t">Serving: throughput, time to first token and time between tokens against load</title>',
       '<desc id="zths-d">Line charts; the same numbers are in the results table.</desc>',
       """<style>
.zths-chart { --s1: #2a78d6; --s2: #eb6834; --s3: #1baf7a; --s4: #eda100; font-family: var(--font-sans, sans-serif); }
:root[data-theme="dark"] .zths-chart { --s1: #3987e5; --s2: #d95926; --s3: #199e70; --s4: #c98500; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) .zths-chart { --s1: #3987e5; --s2: #d95926; --s3: #199e70; --s4: #c98500; } }
.zths-chart text { fill: var(--fg, #1f2328); font-size: 13px; }
.zths-chart .muted { fill: var(--muted, #59636e); font-size: 12px; }
.zths-chart .head { font-weight: 600; font-size: 14px; }
.zths-chart .grid { stroke: var(--line, #d1d9e0); stroke-width: 1; }
.zths-chart .base { stroke: var(--muted, #59636e); stroke-width: 1; }
.zths-chart .line { fill: none; stroke-width: 2; stroke-linejoin: round; stroke-linecap: round; }
.zths-chart .hit { fill: transparent; }
.zths-chart .s1 { stroke: var(--s1); } .zths-chart .dot.s1 { fill: var(--s1); }
.zths-chart .s2 { stroke: var(--s2); } .zths-chart .dot.s2 { fill: var(--s2); }
.zths-chart .s3 { stroke: var(--s3); } .zths-chart .dot.s3 { fill: var(--s3); }
.zths-chart .s4 { stroke: var(--s4); } .zths-chart .dot.s4 { fill: var(--s4); }
.zths-chart .dot { stroke: var(--bg, #fff); stroke-width: 2; }
</style>"""]
for i, (name, cls, label) in enumerate(SERIES):  # legend grid, 2 per row
    lx, ly = LEFT + (i % 2) * 300, 16 + (i // 2) * 22
    out.append(f'<line class="line {cls}" x1="{lx}" x2="{lx + 18}" y1="{ly}" y2="{ly}"/><circle class="dot {cls}" cx="{lx + 9}" cy="{ly}" r="4"/>'
               f'<text x="{lx + 24}" y="{ly + 4}">{label}</text>')
def panel(p, title, key, ticks, lo, hi, log, fmt):
    x0 = LEFT + p * (PW + GAP)
    f = (lambda v: math.log10(v)) if log else (lambda v: v)
    sy = lambda v: TOP + PH - (f(v) - f(lo)) / (f(hi) - f(lo)) * PH
    out.append(f'<text class="head" x="{x0}" y="{TOP - 24}">{title}</text>')
    for t in ticks:
        out.append(f'<line class="grid" x1="{x0}" x2="{x0 + PW}" y1="{sy(t):.1f}" y2="{sy(t):.1f}"/>'
                   f'<text class="muted" x="{x0 - 8}" y="{sy(t) + 4:.1f}" text-anchor="end">{t:g}</text>')
    for i, (tr, lab) in enumerate(TRACES):
        out.append(f'<text class="muted" x="{xs(i, x0):.1f}" y="{TOP + PH + 18}" text-anchor="middle">{lab}</text>')
    out.append(f'<text class="muted" x="{x0 + PW / 2}" y="{TOP + PH + 38}" text-anchor="middle">arrival rate (requests/s)</text>')
    out.append(f'<line class="base" x1="{x0}" x2="{x0 + PW}" y1="{TOP + PH}" y2="{TOP + PH}"/>')
    for name, cls, label in SERIES:
        pts = [(i, d[name][tr][key]) for i, (tr, _) in enumerate(TRACES) if tr in d[name]]
        out.append(f'<path class="line {cls}" d="' + " ".join(f"{'M' if j == 0 else 'L'}{xs(i, x0):.1f},{sy(v):.1f}" for j, (i, v) in enumerate(pts)) + '"/>')
        for i, v in pts:
            out.append(f'<g><title>{label}, {TRACES[i][1]}: {fmt(v)}</title><circle class="hit" cx="{xs(i, x0):.1f}" cy="{sy(v):.1f}" r="9"/>'
                       f'<circle class="dot {cls}" cx="{xs(i, x0):.1f}" cy="{sy(v):.1f}" r="4"/></g>')
panel(0, "Output throughput (tok/s)", "tps", [0, 100, 200, 300, 400], 0, 400, False, lambda v: f"{v:.0f} tok/s")
panel(1, "Time to first token, p50 (s)", "ttft50", [1, 10, 100, 500], 0.5, 500, True, lambda v: f"{v:.2f} s")
panel(2, "Time between tokens, p99 (ms)", "tbt99", [0, 400, 800, 1200], 0, 1200, False, lambda v: f"{v:.0f} ms")
out.append("</svg>")
open(sys.argv[2], "w").write("\n".join(out) + "\n")
