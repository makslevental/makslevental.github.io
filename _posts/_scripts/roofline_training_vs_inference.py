"""Roofline for 'Training vs inference' post: H100 SXM, Llama 3 70B workloads (BF16)."""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PEAK = 989.0   # TFLOP/s dense BF16
BW = 3.35      # TB/s HBM3
RIDGE = PEAK / BW

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"

def attainable(i):
    return np.minimum(PEAK, BW * i)

# (label, intensity FLOP/B, color, marker, label offset in points, ha)
points = [
    ("Training matmul\n(4096 tokens)", 2048, BLUE, "o", (0, 10), "center"),
    ("Decode weights, B=1", 1, ORANGE, "s", (8, -4), "left"),
    ("Decode weights, B=32", 32, ORANGE, "s", (8, -4), "left"),
    ("Decode weights, B=190\n(KV-capacity limit, 8K ctx)", 190, ORANGE, "s", (8, -14), "left"),
    ("Decode attention (GQA 8:1)\nany batch size", 8, AQUA, "^", (-8, 6), "right"),
]

plt.rcParams.update({"font.family": "sans-serif", "font.size": 11})
fig, ax = plt.subplots(figsize=(8.5, 5.2), facecolor=SURFACE)
ax.set_facecolor(SURFACE)

x = np.logspace(-0.3, 4, 400)
ax.plot(x, attainable(x), color=INK, lw=2, zorder=2)
ax.axvline(RIDGE, color=INK2, lw=1, ls=(0, (3, 3)), zorder=1)
ax.annotate(f"ridge ≈ {RIDGE:.0f} FLOP/B", (RIDGE, 3), xytext=(6, 0),
            textcoords="offset points", color=INK2, fontsize=10)
ax.text(0.6, 400, "memory-bound:\n3.35 TB/s × intensity", color=INK2, fontsize=10, ha="left")
ax.text(9500, PEAK * 0.8, "compute-bound:\n989 TFLOP/s", color=INK2, fontsize=10, ha="right", va="top")

for label, i, c, m, off, ha in points:
    y = attainable(i)
    ax.scatter([i], [y], s=120, color=c, marker=m, edgecolor=SURFACE, linewidth=2, zorder=3)
    ax.annotate(f"{label}\n{i:g} FLOP/B → {y:.0f} TFLOP/s", (i, y), xytext=off,
                textcoords="offset points", ha=ha, va="bottom" if off[1] > 0 else "top",
                fontsize=9.5, color=INK,
                bbox=dict(boxstyle="square,pad=0.15", fc=SURFACE, ec="none"))

ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(0.5, 1e4); ax.set_ylim(1, 3000)
ax.set_xlabel("Arithmetic intensity (FLOP per byte from HBM)", color=INK2)
ax.set_ylabel("Attainable TFLOP/s", color=INK2)
ax.set_title("H100 SXM roofline, Llama 3 70B in BF16", color=INK, loc="left", fontsize=13)
ax.grid(True, which="major", color=GRID, lw=0.8)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color(GRID)
ax.tick_params(colors=INK2)

fig.tight_layout()
fig.savefig(sys.argv[1], facecolor=SURFACE)
