"""Scoreboard allocators on matmul_bf16 (RTX PRO 6000, sm_120): SM cycles per GEMM as % of cuBLAS
(cuBLAS cycles / kernel cycles), for two instruction orders, one row per allocator, plus the
ptxas-compiled CUDA twin (separate: it uses a simpler software pipeline, so it is not a
like-for-like allocator comparison).

    python3 allocators.py ../../images/scoreboarding/ [--png]

Numbers: solo steady state from the benchmark harness (each kernel alone 3 s, stats over the last
1 s, mean of 2 passes), copied from the allocator sweep's summary. The "greedy, refined model" row (greedy2) exists only for
pe; on v6 it is the same SASS as greedy, so its v6 dot repeats the greedy value (drawn, not measured
separately). The x axis is truncated
(starts at 80%) because the differences are a few percent; the axis break is marked.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "gpu-latency-hiding"))
from svgfonts import fix_fonts  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
matplotlib.rcParams["svg.fonttype"] = "none"
matplotlib.rcParams["font.size"] = 14
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

OUT = Path(sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else ".")
OUT.mkdir(parents=True, exist_ok=True)
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
SASS, CUBLAS_C = "#2a78d6", "#eb6834"
V6, PE = "v6", "v6 − prefetch placement"
ALLOCS = ["cubit", "cubit-assign", "ptxas-emu", "greedy", "exact", "greedy2"]
LABELS = ["cubit (as emitted)", "cubit's assignment,\nminimal waits", "ptxas-style\nround-robin",
          "greedy", "exact", "greedy,\nrefined model"]
TWIN_LABEL = "CUDA twin\n(ptxas, simpler\npipeline)"
XMIN, XMAX = 80, 103

# % of cuBLAS (cuBLAS cycles / kernel cycles), as the harness prints it (mean Mcyc of 2 passes,
# ratio taken before rounding): PCT[size][order][allocator]
PCT = {
    "4096³": {
        V6: dict(zip(ALLOCS, [97.9, 97.9, 97.8, 97.8, 97.7, 97.8])),
        PE: dict(zip(ALLOCS, [87.0, 91.9, 88.3, 93.4, 93.5, 94.3])),
    },
    "8192³": {
        V6: dict(zip(ALLOCS, [98.1, 98.1, 98.2, 98.2, 98.2, 98.2])),
        PE: dict(zip(ALLOCS, [87.0, 92.0, 88.6, 93.7, 93.6, 94.8])),
    },
}
TWIN = {"4096³": 84.3, "8192³": 84.0}


def main():
    fig, axes = plt.subplots(1, 2, figsize=(10, 6.4), facecolor=SURFACE, sharey=True)
    n = len(ALLOCS)
    ytwin = -1.4
    for ax, size in zip(axes, PCT):
        ax.set_facecolor(SURFACE)
        for i, a in enumerate(ALLOCS):
            y = n - 1 - i
            pe = PCT[size][PE][a]
            v6 = PCT[size][V6][a]
            ax.plot([pe, v6], [y, y], color=GRID, lw=3, zorder=1, solid_capstyle="round")
            ax.scatter([v6], [y], s=90, color=SASS, zorder=3)
            ax.scatter([pe], [y], s=90, facecolor=SURFACE, edgecolor=SASS, linewidth=2.2, zorder=3)
            for v in (pe, v6):
                ax.text(v, y + 0.2, f"{v:.1f}", ha="center", va="bottom", fontsize=11, color=INK)
        tw = TWIN[size]
        ax.scatter([tw], [ytwin], s=90, color=INK2, zorder=3)
        ax.text(tw, ytwin + 0.2, f"{tw:.1f}", ha="center", va="bottom", fontsize=11, color=INK)
        ax.axhline(-0.7, color=INK2, lw=0.8, ls=(0, (3, 3)), zorder=1)
        ax.axvline(100, color=CUBLAS_C, lw=2, zorder=2)
        ax.text(99.6, n - 0.35, "cuBLAS = 100%", color=INK2, fontsize=12, ha="right", va="bottom")
        ax.set_xlim(XMIN, XMAX)
        ax.set_ylim(ytwin - 0.6, n - 0.1)
        ax.set_xticks(range(80, 101, 5))
        ax.set_xticklabels([f"{t}%" for t in range(80, 101, 5)])
        ax.set_xlabel("cuBLAS cycles / ours (axis starts at 80%)", color=INK2,
                      fontsize=11.5)
        ax.set_title(f"M = N = K = {size[:-1]}", loc="left", fontsize=14, color=INK,
                     fontweight="bold", pad=22)
        ax.grid(True, axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(INK2)
        ax.tick_params(colors=INK2, length=0, axis="y")
        ax.tick_params(colors=INK2, axis="x")

    axes[0].set_yticks(list(range(n - 1, -1, -1)) + [ytwin])
    axes[0].set_yticklabels(LABELS + [TWIN_LABEL], fontsize=12, color=INK)
    handles = [
        Line2D([], [], marker="o", ls="", ms=9, color=SASS, label="v6 (the SASSy post's final order)"),
        Line2D([], [], marker="o", ls="", ms=9, mfc=SURFACE, mec=SASS, mew=2,
               label="v6 − prefetch placement"),
    ]
    fig.legend(handles=handles, loc="upper right", ncol=2, frameon=False, fontsize=12,
               bbox_to_anchor=(0.99, 0.945))
    fig.suptitle("Scoreboard allocation alone, instruction order held fixed (RTX PRO 6000)",
                 x=0.01, ha="left", fontsize=15, color=INK, fontweight="bold")
    fig.subplots_adjust(left=0.22, right=0.985, bottom=0.12, top=0.80, wspace=0.06)
    svg = OUT / "allocators.svg"
    fig.savefig(svg, dpi=160, facecolor=SURFACE)
    fix_fonts(svg)
    print(f"wrote {svg}")
    if "--png" in sys.argv:
        fig.savefig("/tmp/allocators.png", facecolor=SURFACE, dpi=100)


if __name__ == "__main__":
    main()
