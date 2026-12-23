#!/usr/bin/env python3
"""Batched-decode chart for part 2: decode throughput and time per decode step
against batch size, one line per ladder level plus llama.cpp.

Reads results_to_csv.py's output (series,B,tg) and writes an inline SVG that
uses the site's CSS tokens, so it follows the light/dark toggle. Every point
has a <title> tooltip; the table in the post is the text view.

usage: python3 batched_chart.py decode_bf16.csv OUT.svg
"""
import csv, math, sys
from collections import defaultdict

data = defaultdict(dict)
for r in csv.DictReader(open(sys.argv[1])):
    data[r["series"]][int(r["B"])] = float(r["tg"])
out = sys.argv[2]

# Levels in the fixed categorical order (level 4 only changes Q8_0); llama.cpp in neutral ink.
SERIES = [("level 0", "s1", "0: sequential"),
          ("level 1", "s2", "1: batched pass"),
          ("level 2", "s3", "2: WMMA GEMV"),
          ("level 3", "s4", "3: + multi-token"),
          ("level 5", "s5", "5: shared activations"),
          ("llama.cpp", "ref", "llama.cpp")]
BS = [1, 2, 4, 8, 16, 32, 64]

W, PW, PH = 920, 380, 250
LEFT, GAP, TOP = 56, 76, 108
H = TOP + PH + 46


def x_of(b, x0):
    return x0 + math.log2(b) / math.log2(64) * PW


def panel(x0, title, y_max, ticks, value, fmt, unit, clip):
    svg = [f'<text class="head" x="{x0}" y="{TOP - 26}">{title}</text>']
    sy = lambda v: TOP + PH - v / y_max * PH
    for t in ticks:
        svg.append(f'<line class="grid" x1="{x0}" x2="{x0 + PW}" y1="{sy(t):.1f}" y2="{sy(t):.1f}"/>')
        svg.append(f'<text class="muted" x="{x0 - 8}" y="{sy(t) + 4:.1f}" text-anchor="end">{t:g}</text>')
    for b in BS:
        svg.append(f'<text class="muted" x="{x_of(b, x0):.1f}" y="{TOP + PH + 18}" text-anchor="middle">{b}</text>')
    svg.append(f'<text class="muted" x="{x0 + PW / 2}" y="{TOP + PH + 38}" text-anchor="middle">batch size B (sequences)</text>')
    svg.append(f'<line class="base" x1="{x0}" x2="{x0 + PW}" y1="{TOP + PH}" y2="{TOP + PH}"/>')
    for name, cls, label in SERIES:
        pts = [(b, value(b, data[name][b])) for b in BS if b in data[name]]
        pts = [(b, v) for b, v in pts if v <= clip]
        if not pts:
            continue
        path = " ".join(f"{'M' if i == 0 else 'L'}{x_of(b, x0):.1f},{sy(v):.1f}" for i, (b, v) in enumerate(pts))
        svg.append(f'<path class="line {cls}" d="{path}"/>')
        for b, v in pts:
            tg = data[name][b]
            tip = f"{label}, B = {b}: {tg:,.1f} tok/s, {1000 * b / tg:.1f} ms per step"
            svg.append(f'<g><title>{tip}</title><circle class="hit" cx="{x_of(b, x0):.1f}" cy="{sy(v):.1f}" r="9"/>'
                       f'<circle class="dot {cls}" cx="{x_of(b, x0):.1f}" cy="{sy(v):.1f}" r="4"/></g>')
    return svg


svg = [f'<svg class="zthb-chart" viewBox="0 0 {W} {H}" width="100%" role="img" '
       f'aria-labelledby="zthb-title zthb-desc" xmlns="http://www.w3.org/2000/svg">',
       '<title id="zthb-title">Batched decode throughput and time per step, by ladder level and llama.cpp</title>',
       '<desc id="zthb-desc">Line charts; the same numbers are in the ladder table.</desc>',
       """<style>
.zthb-chart { --s1: #2a78d6; --s2: #eb6834; --s3: #1baf7a; --s4: #eda100; --s5: #e87ba4; --ref: var(--fg, #1f2328);
  font-family: var(--font-sans, sans-serif); }
:root[data-theme="dark"] .zthb-chart { --s1: #3987e5; --s2: #d95926; --s3: #199e70; --s4: #c98500; --s5: #d55181; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) .zthb-chart {
  --s1: #3987e5; --s2: #d95926; --s3: #199e70; --s4: #c98500; --s5: #d55181; } }
.zthb-chart text { fill: var(--fg, #1f2328); font-size: 13px; }
.zthb-chart .muted { fill: var(--muted, #59636e); font-size: 12px; }
.zthb-chart .head { font-weight: 600; font-size: 14px; }
.zthb-chart .grid { stroke: var(--line, #d1d9e0); stroke-width: 1; }
.zthb-chart .base { stroke: var(--muted, #59636e); stroke-width: 1; }
.zthb-chart .line { fill: none; stroke-width: 2; stroke-linejoin: round; stroke-linecap: round; }
.zthb-chart .dot { stroke: var(--bg, #ffffff); stroke-width: 2; }
.zthb-chart .hit { fill: transparent; }
.zthb-chart .s1 { stroke: var(--s1); } .zthb-chart .dot.s1 { fill: var(--s1); stroke: var(--bg, #fff); }
.zthb-chart .s2 { stroke: var(--s2); } .zthb-chart .dot.s2 { fill: var(--s2); stroke: var(--bg, #fff); }
.zthb-chart .s3 { stroke: var(--s3); } .zthb-chart .dot.s3 { fill: var(--s3); stroke: var(--bg, #fff); }
.zthb-chart .s4 { stroke: var(--s4); } .zthb-chart .dot.s4 { fill: var(--s4); stroke: var(--bg, #fff); }
.zthb-chart .s5 { stroke: var(--s5); } .zthb-chart .dot.s5 { fill: var(--s5); stroke: var(--bg, #fff); }
.zthb-chart .ref { stroke: var(--ref); } .zthb-chart .dot.ref { fill: var(--ref); stroke: var(--bg, #fff); }
.zthb-chart .key { stroke-width: 2; }
</style>"""]

# legend: a fixed grid, 3 entries per row (text widths aren't reliable to estimate)
for i, (name, cls, label) in enumerate(SERIES):
    lx, ly = LEFT + (i % 3) * 280, 16 + (i // 3) * 22
    svg.append(f'<line class="key {cls}" x1="{lx}" x2="{lx + 18}" y1="{ly}" y2="{ly}"/>'
               f'<circle class="dot {cls}" cx="{lx + 9}" cy="{ly}" r="4"/>')
    svg.append(f'<text x="{lx + 24}" y="{ly + 4}">{label}</text>')

svg += panel(LEFT, "Decode throughput (tok/s, all sequences)", 800, [0, 200, 400, 600, 800],
             lambda b, tg: tg, None, None, clip=1e9)
svg += panel(LEFT + PW + GAP, "Time per decode step (ms, lower is better)", 160, [0, 40, 80, 120, 160],
             lambda b, tg: 1000 * b / tg, None, None, clip=160)
svg.append("</svg>")
open(out, "w").write("\n".join(svg) + "\n")
