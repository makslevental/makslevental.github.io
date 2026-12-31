#!/usr/bin/env python3
"""Ladder bar chart for the zero-to-hero post.

Reads ladder.csv (level,name,pp512,tg128,pp512_d4096,tg128_d4096,estimated;
BF16; `estimated` lists the cells that were estimated, not timed) and
writes an inline SVG to _includes/zero-to-hero/ladder.svg: two side-by-side
panels (prefill, decode) sharing the level labels, with two bars per level
(d0 = empty KV cache, d4096 = 4096 tokens of context) and llama.cpp as the
last row. Colors come from the blog's CSS tokens plus two series colors that
are stepped per theme, so the chart follows the site's light/dark toggle.
Each bar has a <title> for a hover tooltip.

usage: python3 ladder_chart.py ladder.csv OUT.svg
"""
import csv, math, sys

LLAMA = {"pp512": 1990, "tg128": 25.3, "pp512_d4096": 1753, "tg128_d4096": 24.1}
TITLE = {"pp512": "Prefill: pp512 (tok/s)", "tg128": "Decode: tg128 (tok/s)"}
SERIES = (("", "d0", "empty KV cache"), ("_d4096", "d4096", "4096 tokens of context"))

rows = list(csv.DictReader(open(sys.argv[1])))
rows.append({"level": "", "name": "llama.cpp", "estimated": "", **{k: str(v) for k, v in LLAMA.items()}})
est = lambda r, k: k in (r.get("estimated") or "").split()  # cells that were estimated, not timed
out = sys.argv[2]

W, ROW, BAR, SGAP = 920, 34, 12, 2    # width, row pitch, bar thickness, gap between a row's bars
LABEL_W, GAP, TOP, BOTTOM = 210, 36, 74, 30
SEP = 10                              # extra space above the llama.cpp row
PANEL_W = (W - LABEL_W - GAP) / 2 - 10
N = len(rows)
PLOT_H = ROW * N + SEP
H = TOP + PLOT_H + BOTTOM


def row_y(i):
    return TOP + i * ROW + (SEP if i == N - 1 else 0)


def nice_ticks(vmax):
    step = 10 ** math.floor(math.log10(vmax / 4))
    for m in (1, 2, 2.5, 5, 10):
        if vmax / (step * m) <= 5:
            step *= m
            break
    return [i * step for i in range(int(vmax // step) + 1)]


def fmt(v):
    if v >= 100: return f"{v:,.0f}"
    if v >= 1: return f"{v:.1f}"
    return f"{v:.2f}" if v >= 0.1 else f"{v:.1g}"


def labelled(key):
    """Selective direct labels: first, last level, llama.cpp, and every step that gains >= 1.4x."""
    vals = [float(r[key]) for r in rows[:-1]]
    return {0, len(vals) - 1, N - 1} | {i for i in range(1, len(vals)) if vals[i] >= 1.4 * vals[i - 1]}


def ratio(x):
    return f"{x:.2f}x" if x >= 0.01 else "&lt;0.01x"


def rounded_bar(x, y, w, h, r=4):
    """Square at the baseline (left), 4px rounded at the data end (right)."""
    r = min(r, w / 2, h / 2)
    if w <= 0.5:
        return ""
    return (f"M{x:.1f},{y:.1f} H{x + w - r:.1f} A{r},{r} 0 0 1 {x + w:.1f},{y + r:.1f} "
            f"V{y + h - r:.1f} A{r},{r} 0 0 1 {x + w - r:.1f},{y + h:.1f} H{x:.1f} Z")


svg = [f'<svg class="zth-ladder" viewBox="0 0 {W} {H}" width="100%" role="img" '
       f'aria-labelledby="zth-ladder-title zth-ladder-desc" xmlns="http://www.w3.org/2000/svg">',
       '<title id="zth-ladder-title">Prefill and decode throughput by optimization level, at depth 0 and 4096</title>',
       '<desc id="zth-ladder-desc">Grouped bar chart; every value is in the bar tooltips and in ladder.csv.</desc>',
       """<style>
.zth-ladder { --zth-s0: #2a78d6; --zth-s1: #f47230; font-family: var(--font-sans, sans-serif); }
:root[data-theme="dark"] .zth-ladder { --zth-s0: #3987e5; --zth-s1: #e76624; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) .zth-ladder { --zth-s0: #3987e5; --zth-s1: #e76624; } }
.zth-ladder .s0 { fill: var(--zth-s0); }
.zth-ladder .s1 { fill: var(--zth-s1); }
.zth-ladder g:hover .bar { opacity: .8; }
.zth-ladder .grid { stroke: var(--line, #d1d9e0); stroke-width: 1; }
.zth-ladder .base { stroke: var(--muted, #59636e); stroke-width: 1; }
.zth-ladder text { fill: var(--fg, #1f2328); font-size: 13px; }
.zth-ladder .muted { fill: var(--muted, #59636e); font-size: 12px; }
.zth-ladder .val { font-size: 11px; }
.zth-ladder .head { font-weight: 600; font-size: 14px; }
.zth-ladder .bold { font-weight: 600; }
</style>"""]

# legend (top left, above the level labels)
lx = 12
for s, (_, name, desc) in enumerate(SERIES):
    svg.append(f'<rect class="s{s}" x="{lx}" y="{16 + s * 20}" width="12" height="12" rx="2"/>'
               f'<text x="{lx + 18}" y="{26.5 + s * 20}">{name}</text>')

# level labels (shared by both panels)
for i, r in enumerate(rows):
    y = row_y(i) + ROW / 2
    if r["level"]:
        svg.append(f'<text x="{LABEL_W - 12}" y="{y + 4.5:.1f}" text-anchor="end">'
                   f'<tspan class="muted">{r["level"]}</tspan>  {r["name"]}</text>')
    else:
        svg.append(f'<text class="bold" x="{LABEL_W - 12}" y="{y + 4.5:.1f}" text-anchor="end">{r["name"]}</text>')

for p, key in enumerate(("pp512", "tg128")):
    x0 = LABEL_W + p * (PANEL_W + GAP)
    vmax = max(float(r[key + sfx]) for r in rows for sfx, _, _ in SERIES) * 1.12
    sx = lambda v: x0 + v / vmax * PANEL_W
    svg.append(f'<text class="head" x="{x0}" y="{TOP - 22}">{TITLE[key]}</text>')
    for t in nice_ticks(vmax):
        svg.append(f'<line class="grid" x1="{sx(t):.1f}" x2="{sx(t):.1f}" y1="{TOP - 6}" y2="{TOP + PLOT_H}"/>')
        svg.append(f'<text class="muted" x="{sx(t):.1f}" y="{TOP + PLOT_H + 18}" text-anchor="middle">{fmt(t) if t else 0}</text>')
    svg.append(f'<line class="base" x1="{x0}" x2="{x0}" y1="{TOP - 6}" y2="{TOP + PLOT_H}"/>')
    for s, (sfx, sname, _) in enumerate(SERIES):
        lab = labelled(key + sfx)
        for i, r in enumerate(rows):
            v = float(r[key + sfx])
            y = row_y(i) + (ROW - 2 * BAR - SGAP) / 2 + s * (BAR + SGAP)
            who = "llama.cpp" if not r["level"] else f'Level {r["level"]}: {r["name"]}'
            approx = "≈" if est(r, key + sfx) else ""
            tip = (f'{who}, {sname}: {approx}{fmt(v)} tok/s ({ratio(v / LLAMA[key + sfx])} llama.cpp)'
                   + (" (estimate)" if approx else ""))
            # hit target spans the bar's half of the row so tiny bars are still hoverable
            svg.append(f'<g><title>{tip}</title><rect x="{x0}" y="{y - SGAP / 2:.1f}" width="{PANEL_W}" '
                       f'height="{BAR + SGAP}" fill="transparent"/>'
                       f'<path class="bar s{s}" d="{rounded_bar(x0, y, sx(v) - x0, BAR)}"/></g>')
            if i in lab:
                svg.append(f'<text class="val" x="{sx(v) + 5:.1f}" y="{y + BAR / 2 + 4:.1f}">{approx}{fmt(v)}</text>')

svg.append("</svg>")
open(out, "w").write("\n".join(svg) + "\n")
