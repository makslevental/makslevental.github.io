#!/usr/bin/env python3
"""Ladder bar chart for the zero-to-hero post.

Reads ladder.csv (level,name,pp512,tg128 at depth 0, BF16) and writes an
inline SVG to _includes/zero-to-hero/ladder.svg: two side-by-side panels
(prefill, decode) sharing the level labels, one horizontal bar per level,
llama.cpp as a reference line. Colors come from the blog's CSS tokens plus a
bar color that is stepped per theme, so the chart follows the site's
light/dark toggle. Each bar has a <title> for a hover tooltip.

usage: python3 ladder_chart.py ladder.csv OUT.svg
"""
import csv, math, sys

LLAMA = {"pp512": 1859, "tg128": 25.3}
UNIT = {"pp512": "tok/s", "tg128": "tok/s"}
TITLE = {"pp512": "Prefill: pp512 (tok/s)", "tg128": "Decode: tg128 (tok/s)"}

rows = list(csv.DictReader(open(sys.argv[1])))
out = sys.argv[2]

W, ROW, BAR = 920, 30, 18          # width, row pitch, bar thickness (<= 24px)
LABEL_W, GAP, TOP, BOTTOM = 210, 36, 58, 30
PANEL_W = (W - LABEL_W - GAP) / 2 - 10
H = TOP + ROW * len(rows) + BOTTOM


def nice_ticks(vmax):
    step = 10 ** math.floor(math.log10(vmax / 4))
    for m in (1, 2, 2.5, 5, 10):
        if vmax / (step * m) <= 5:
            step *= m
            break
    return [i * step for i in range(int(vmax // step) + 1)]


def fmt(v):
    if v == int(v) and v >= 10:
        return f"{v:,.0f}"
    return f"{v:,.0f}" if v >= 100 else f"{v:.1f}"


def labelled(key):
    """Selective direct labels: first, last, and every step that gains >= 1.5x."""
    vals = [float(r[key]) for r in rows]
    return {0, len(vals) - 1} | {i for i in range(1, len(vals)) if vals[i] >= 1.5 * vals[i - 1]}


def rounded_bar(x, y, w, h, r=4):
    """Square at the baseline (left), 4px rounded at the data end (right)."""
    r = min(r, w / 2, h / 2)
    if w <= 0.5:
        return ""
    return (f"M{x:.1f},{y:.1f} H{x + w - r:.1f} A{r},{r} 0 0 1 {x + w:.1f},{y + r:.1f} "
            f"V{y + h - r:.1f} A{r},{r} 0 0 1 {x + w - r:.1f},{y + h:.1f} H{x:.1f} Z")


svg = [f'<svg class="zth-ladder" viewBox="0 0 {W} {H}" width="100%" role="img" '
       f'aria-labelledby="zth-ladder-title zth-ladder-desc" xmlns="http://www.w3.org/2000/svg">',
       '<title id="zth-ladder-title">Prefill and decode throughput by optimization level</title>',
       '<desc id="zth-ladder-desc">Bar chart; the same numbers are in the table above.</desc>',
       """<style>
.zth-ladder { --zth-bar: #2a78d6; font-family: var(--font-sans, sans-serif); }
:root[data-theme="dark"] .zth-ladder { --zth-bar: #3987e5; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) .zth-ladder { --zth-bar: #3987e5; } }
.zth-ladder .bar { fill: var(--zth-bar); }
.zth-ladder .bar:hover { opacity: .8; }
.zth-ladder .grid { stroke: var(--line, #d1d9e0); stroke-width: 1; }
.zth-ladder .base { stroke: var(--muted, #59636e); stroke-width: 1; }
.zth-ladder .ref { stroke: var(--fg, #1f2328); stroke-width: 1.5; }
.zth-ladder text { fill: var(--fg, #1f2328); font-size: 13px; }
.zth-ladder .muted { fill: var(--muted, #59636e); font-size: 12px; }
.zth-ladder .head { font-weight: 600; font-size: 14px; }
</style>"""]

# level labels (shared by both panels)
for i, r in enumerate(rows):
    y = TOP + i * ROW + ROW / 2
    svg.append(f'<text x="{LABEL_W - 12}" y="{y + 4.5:.1f}" text-anchor="end">'
               f'<tspan class="muted">{r["level"]}</tspan>  {r["name"]}</text>')

for p, key in enumerate(("pp512", "tg128")):
    x0 = LABEL_W + p * (PANEL_W + GAP)
    vmax = max(max(float(r[key]) for r in rows), LLAMA[key]) * 1.12
    sx = lambda v: x0 + v / vmax * PANEL_W
    svg.append(f'<text class="head" x="{x0}" y="22">{TITLE[key]}</text>')
    for t in nice_ticks(vmax):
        svg.append(f'<line class="grid" x1="{sx(t):.1f}" x2="{sx(t):.1f}" y1="{TOP - 6}" y2="{TOP + ROW * len(rows)}"/>')
        svg.append(f'<text class="muted" x="{sx(t):.1f}" y="{TOP + ROW * len(rows) + 18}" text-anchor="middle">{fmt(t) if t else 0}</text>')
    svg.append(f'<line class="base" x1="{x0}" x2="{x0}" y1="{TOP - 6}" y2="{TOP + ROW * len(rows)}"/>')
    lab = labelled(key)
    for i, r in enumerate(rows):
        v = float(r[key])
        y = TOP + i * ROW + (ROW - BAR) / 2
        w = sx(v) - x0
        tip = f'Level {r["level"]} ({r["name"]}): {fmt(v)} {UNIT[key]} ({v / LLAMA[key]:.2f}x llama.cpp)'
        # hit target spans the whole row so tiny bars are still hoverable
        svg.append(f'<g><title>{tip}</title><rect x="{x0}" y="{TOP + i * ROW}" width="{PANEL_W}" height="{ROW}" fill="transparent"/>'
                   f'<path class="bar" d="{rounded_bar(x0, y, w, BAR)}"/></g>')
        if i in lab:
            svg.append(f'<text x="{sx(v) + 6:.1f}" y="{y + BAR / 2 + 4.5:.1f}">{fmt(v)}</text>')
    xr = sx(LLAMA[key])
    svg.append(f'<line class="ref" x1="{xr:.1f}" x2="{xr:.1f}" y1="{TOP - 10}" y2="{TOP + ROW * len(rows)}"/>')
    svg.append(f'<text class="muted" x="{xr:.1f}" y="{TOP - 16}" text-anchor="middle">llama.cpp {fmt(LLAMA[key])}</text>')

svg.append("</svg>")
open(out, "w").write("\n".join(svg) + "\n")
