"""Diagrams for "Wtf is a swizzle".

    python3 diagrams.py ../../images/wtf-swizzle/
"""

import sys
from pathlib import Path

from svgfonts import fix_fonts

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["svg.fonttype"] = "none"
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
OUT.mkdir(parents=True, exist_ok=True)

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
EMPTY = "#e9e8e4"
# validated categorical palette, fixed order
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
HIT, CONFLICT = SERIES[0], SERIES[1]


def cell(ax, x, y, color, text=None, w=1, h=1, tc="white", fs=7, lw=1.5, ec=SURFACE):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=color, edgecolor=ec, linewidth=lw))
    if text is not None:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc)


def save(fig, name):
    p = OUT / name
    fig.savefig(p, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    fix_fonts(p)
    print("wrote", p)


# --------------------------------------------------------------------------
# 1. Coalescing: which 128 B lines a wave touches for strides 1, 2, 8.
# --------------------------------------------------------------------------
def coalescing():
    strides = [1, 2, 8]
    fig, axes = plt.subplots(len(strides), 1, figsize=(12, 1.3 * len(strides) + 0.4), facecolor=SURFACE)
    lines_shown = 8
    for ax, s in zip(axes, strides):
        touched = {lane * s for lane in range(32)}
        for line in range(lines_shown):
            x0 = line * 33  # one-cell gap between lines
            hit_line = any(line * 32 <= a < (line + 1) * 32 for a in touched)
            for e in range(32):
                a = line * 32 + e
                color = HIT if a in touched else (EMPTY if hit_line else SURFACE)
                cell(ax, x0 + e, 0, color, h=6, lw=0.6, ec=SURFACE if hit_line or a in touched else EMPTY)
            ax.text(x0 + 16, -0.8, f"line {line}", ha="center", va="top", fontsize=8,
                    color=INK if hit_line else INK2)
        n_lines = len({a // 32 for a in touched})
        ax.set_title(f"stride {s}: 32 lanes read 128 B of useful data from {n_lines} line{'s' if n_lines > 1 else ''}"
                     f" ({n_lines * 128} B moved)", loc="left", fontsize=10, color=INK)
        ax.set_xlim(-1, lines_shown * 33)
        ax.set_ylim(-4, 7)
        ax.axis("off")
    save(fig, "coalescing.svg")


# --------------------------------------------------------------------------
# 2. Banks: where 16 lanes (half a wave) land for strides 1, 2, 32, 33.
# --------------------------------------------------------------------------
def banks():
    strides = [1, 2, 32, 33]
    rows = 16
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), facecolor=SURFACE)
    axes = axes.ravel()
    for ax, s in zip(axes, strides):
        hits = {}
        for lane in range(16):
            a = lane * s
            hits.setdefault(a % 32, []).append((a // 32, lane))
        worst = max(len(v) for v in hits.values())
        for r in range(rows):
            for b in range(32):
                cell(ax, b, rows - 1 - r, EMPTY, lw=0.5)
        for b, items in hits.items():
            for r, lane in items:
                if r < rows:
                    cell(ax, b, rows - 1 - r, CONFLICT if len(items) > 1 else HIT, str(lane), lw=0.5, fs=7)
        for b in (0, 8, 16, 24, 31):
            ax.text(b + 0.5, rows + 0.3, str(b), ha="center", va="bottom", fontsize=7, color=INK2)
        ax.text(16, rows + 1.6, "bank", ha="center", va="bottom", fontsize=8, color=INK2)
        label = "conflict-free" if worst == 1 else f"{worst}-way conflict"
        ax.set_title(f"stride {s}: {label}", fontsize=10, color=INK, pad=22)
        ax.set_xlim(-0.5, 32.5)
        ax.set_ylim(-0.5, rows + 3)
        ax.set_aspect("equal")
        ax.axis("off")
    for ax in axes[::2]:
        ax.text(-0.8, rows / 2, "← word row (address ÷ 32)", rotation=90, ha="right", va="center",
                fontsize=8, color=INK2)
    save(fig, "banks.svg")


# --------------------------------------------------------------------------
# 3. Transpose tile: naive vs padded vs XOR swizzle, 8 banks / 8x8 for legibility.
#    Each cell is labelled with its *logical* column; column 0 (what one
#    column-read touches) is drawn in the first series colour, the rest muted.
# --------------------------------------------------------------------------
def tiles():
    n = 8
    layouts = [
        ("naive: tile[r][c]", lambda r, c: (r, c), n),
        ("padded: tile[r][c] at r*(8+1)+c", None, n),
        ("swizzled: tile[r][c ^ r]", lambda r, c: (r, c ^ r), n),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), facecolor=SURFACE)
    for ax, (title, place, _) in zip(axes, layouts):
        # physical grid: rows of 8 banks
        if place is None:  # padded: linear address r*9 + c, then wrap at 8 banks
            pos = {(r, c): divmod(r * (n + 1) + c, n) for r in range(n) for c in range(n)}
            nrows = (n * (n + 1) + n - 1) // n
        else:
            pos = {(r, c): place(r, c) for r in range(n) for c in range(n)}
            nrows = n
        for pr in range(nrows):
            for b in range(n):
                cell(ax, b, nrows - 1 - pr, SURFACE, ec=EMPTY, lw=0.8)
        col_banks = []
        for (r, c), (pr, b) in pos.items():
            on = c == 0
            if on:
                col_banks.append(b)
            cell(ax, b, nrows - 1 - pr, SERIES[c], f"{r},{c}", fs=7, tc="white")
            if on:
                ax.add_patch(Rectangle((b + 0.06, nrows - 1 - pr + 0.06), 0.88, 0.88, fill=False,
                                       edgecolor=INK, linewidth=2))
        worst = max(col_banks.count(b) for b in set(col_banks))
        for b in range(n):
            ax.text(b + 0.5, nrows + 0.15, f"b{b}", ha="center", va="bottom", fontsize=8, color=INK2)
        verdict = "column 0: all in bank 0 (8-way)" if worst > 1 else "column 0: one per bank"
        ax.set_title(f"{title}\n{verdict}", fontsize=10, color=INK, pad=14)
        ax.set_xlim(-0.2, n + 0.2)
        ax.set_ylim(-0.2, max(nrows, 9) + 1)
        ax.set_aspect("equal")
        ax.axis("off")
    save(fig, "tiles.svg")


# --------------------------------------------------------------------------
# 4. The WMMA A-tile: 16 rows x 8 chunks of 16 B. Lanes 0-7 read logical
#    chunk 0 of rows 0-7 (outlined). Naive puts them all in banks 0-3.
# --------------------------------------------------------------------------
def wmma_tile():
    rows, chunks = 16, 8
    fig, axes = plt.subplots(1, 2, figsize=(12, 7.2), facecolor=SURFACE)
    for ax, (title, f) in zip(axes, [("naive: slot = r*8 + c", lambda r, c: c),
                                     ("swizzled: slot = r*8 + (c ^ (r % 8))", lambda r, c: c ^ (r % 8))]):
        for r in range(rows):
            for c in range(chunks):
                pc = f(r, c)
                y = rows - 1 - r
                cell(ax, pc, y, SERIES[c], str(c), fs=8)
                if c == 0 and r < 8:
                    ax.add_patch(Rectangle((pc + 0.06, y + 0.06), 0.88, 0.88, fill=False,
                                           edgecolor=INK, linewidth=2.2))
            ax.text(-0.15, rows - 1 - r + 0.5, f"row {r} ← lane {r}" if r < 8 else f"row {r}", ha="right", va="center", fontsize=7, color=INK2)
        for pc in range(chunks):
            ax.text(pc + 0.5, rows + 0.15, f"banks\n{4 * pc}–{4 * pc + 3}", ha="center", va="bottom",
                    fontsize=7, color=INK2)
        ax.set_title(title, fontsize=10, color=INK, pad=34)
        ax.set_xlim(-2.6, chunks + 0.2)
        ax.set_ylim(-0.3, rows + 1.4)
        ax.set_aspect("equal")
        ax.axis("off")
    save(fig, "wmma_tile.svg")


coalescing()
banks()
tiles()
wmma_tile()
