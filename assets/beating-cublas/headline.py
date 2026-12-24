"""Headline charts: our SASS bf16 matmul after each optimization step vs cuBLAS,
on an RTX PRO 6000 (sm_120). headline.svg is wall-clock throughput at the power cap;
cycles.svg is SM cycles per GEMM (clock-normalized).

    python3 headline.py ../../images/beating-cublas/

Numbers: solo steady state from the benchmark harness's ablation run:
each kernel runs alone for 3 s, stats over the last 1 s, mean of 2 passes. Every step is the
kernel as of that commit, except that three commits are left out: grouped rasterization and
the persistent loop, which changed nothing at steady state (stream-K is built on top of the
persistent loop), and the bookkeeping-only gap filling, which is merged into v6 (v6 is the next
commit, "2 LDSMs per gap", which has both the bookkeeping and the prefetch LDSMs in the HMMA
gaps). v1-v6 come from ablate_host; v7 (stream-K) from the persistent host's solo section in
the same job. cuBLAS (GemmEx default) was measured in both sections;
the reference is the mean of the two (4096^3: 377.35 and 373.05; 8192^3: 390.65 and 389.65).
Bars are measured TFLOP/s (right axis); the left axis is the same bar divided by that reference.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "gpu-latency-hiding"))
from svgfonts import fix_fonts  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
matplotlib.rcParams["svg.fonttype"] = "none"
matplotlib.rcParams["font.size"] = 14   # the figure is shown at ~65% in the post column
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
OUT.mkdir(parents=True, exist_ok=True)

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e6e5e1"
SASS = "#2a78d6"   # categorical slot 1
CUBLAS = "#eb6834"  # categorical slot 2 (pair validated on SURFACE)

STEPS = [
    "v1\nfirst\nHMMA",
    "v2\nwarp\ntiles",
    "v3\nLDGSTS\nring",
    "v4\nfrag\noverlap",
    "v5\nlate\nprefetch",
    "v6\nfill\ngaps",
    "v7\nstream\n-K",
]
TFLOPS = {  # measured, steady state
    "4096³": [136.90, 163.15, 293.35, 312.50, 344.75, 369.45, 378.60],
    "8192³": [89.05, 109.00, 318.50, 332.65, 357.40, 382.70, 382.35],
}
CUBLAS_REF = {"4096³": (377.35 + 373.05) / 2, "8192³": (390.65 + 389.65) / 2}

# SM cycles per GEMM (Mcyc = ms x MHz / 1000), same runs. cuBLAS reference: mean of its two
# measurements (4096^3: 0.845 and 0.8455; 8192^3: 6.005 and 6.010).
MCYC = {
    "4096³": [2.431, 2.041, 1.135, 1.065, 0.960, 0.866, 0.803],
    "8192³": [29.903, 24.250, 8.088, 7.572, 6.819, 6.120, 6.1055],
}
CUBLAS_MCYC = {"4096³": (0.845 + 0.8455) / 2, "8192³": (6.005 + 6.010) / 2}
MAX_MHZ = 2430
N = {"4096³": 4096, "8192³": 8192}


def chart(name, title, pct_of, ref_label, right_label, right_of_pct):
    """pct_of(size) -> bar heights in % of cuBLAS; right_of_pct(size, pct) -> right-axis value."""
    fig, axes = plt.subplots(2, 1, figsize=(10, 9.4), facecolor=SURFACE, sharex=True)
    x = np.arange(len(STEPS))
    for ax, size in zip(axes, N):
        pct = pct_of(size)
        ax.set_facecolor(SURFACE)
        ax.bar(x, pct, 0.62, color=SASS, zorder=2)
        for xi, p in zip(x, pct):
            above = p > 99.5   # inside the bar it would sit on the cuBLAS line
            ax.text(xi, p + 1.5 if above else p - 3, f"{p:.1f}%" if above else f"{p:.0f}%",
                    ha="center", va="bottom" if above else "top", fontsize=13,
                    color=INK if above else SURFACE, fontweight="bold", zorder=4,
                    bbox=dict(boxstyle="square,pad=0.1", facecolor=SURFACE, edgecolor="none")
                    if above else None)
        ax.axhline(100, color=CUBLAS, linewidth=2, zorder=3)
        ax.text(-0.45, 103, ref_label(size), color=INK2, fontsize=13, ha="left", va="bottom")
        ax.set_ylim(0, 118)
        ax.set_yticks(range(0, 101, 25))
        ax.set_yticklabels([f"{t}%" for t in range(0, 101, 25)])
        ax.set_ylabel(name, color=INK2)
        ax.set_title(f"M = N = K = {size[:-1]}", loc="left", fontsize=14, color=INK,
                     fontweight="bold")

        # right axis: the same bars in TFLOP/s (a linear rescale of the left axis)
        tf = ax.twinx()
        tf.set_ylim(0, right_of_pct(size, 118))
        tf.set_yticks(range(0, int(right_of_pct(size, 118)) + 1, 100))
        tf.set_ylabel(right_label, color=INK2)

        ax.grid(True, axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for a in (ax, tf):
            a.spines["top"].set_visible(False)
            for side in ("left", "right", "bottom"):
                a.spines[side].set_color(INK2)
            a.tick_params(colors=INK2)

    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels(STEPS, fontsize=12.5)
    axes[-1].set_xlim(-0.6, len(STEPS) - 0.4)
    fig.suptitle(title, x=0.01, ha="left", fontsize=15, color=INK, fontweight="bold")
    fig.tight_layout()
    return fig


def save(fig, stem):
    fig.savefig(OUT / f"{stem}.svg", dpi=160, bbox_inches="tight", facecolor=SURFACE)
    fix_fonts(OUT / f"{stem}.svg")
    if "--png" in sys.argv:
        fig.savefig(f"/tmp/{stem}.png", dpi=100, bbox_inches="tight", facecolor=SURFACE)
    print("wrote", OUT / f"{stem}.svg")


# 1. wall clock at the power cap: bars are measured TFLOP/s
save(chart("SASS / cuBLAS (throughput)",
           "Same steps, wall clock:\nthroughput vs cuBLAS at the 600 W power cap (same runs)",
           lambda sz: [100 * v / CUBLAS_REF[sz] for v in TFLOPS[sz]],
           lambda sz: f"cuBLAS: {CUBLAS_REF[sz]:.0f} TFLOP/s = 100%",
           "TFLOP/s",
           lambda sz, p: p * CUBLAS_REF[sz] / 100),
     "headline")


# 2. clock-normalized: cuBLAS cycles / our cycles; right axis = TFLOP/s if run at MAX_MHZ
def tflops_at_max(sz, mcyc):
    return 2 * N[sz] ** 3 / (mcyc * 1e6 / (MAX_MHZ * 1e6)) / 1e12


save(chart("cuBLAS cycles / SASS cycles",
           "bf16 GEMM in SASS after each optimization step vs cuBLAS:\n"
           "SM cycles per GEMM (RTX PRO 6000, steady state)",
           lambda sz: [100 * CUBLAS_MCYC[sz] / m for m in MCYC[sz]],
           lambda sz: f"cuBLAS: {CUBLAS_MCYC[sz]:.3f} M cycles per GEMM = 100%",
           f"TFLOP/s at {MAX_MHZ} MHz",
           lambda sz, p: p / 100 * tflops_at_max(sz, CUBLAS_MCYC[sz])),
     "cycles")
