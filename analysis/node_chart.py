"""Exposed communication against tokens per GPU on one eight-H100 node, at sequence length 1,024.

    python -m analysis.node_chart      # writes notes/figures/h100-node-exposure.png

Worst and median rank come from data/breakdowns/ exactly as NODE.md reports them. The least-exposed line comes
from data/breakdowns/comm/ (analysis.node_comm). Grid points without a profile are drawn as gaps, not interpolated.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator

from analysis.node_comm import summarize
from analysis.node_report import rank_stats

GRID = (1024, 2048, 4096, 8192, 12288, 16384)   # the planned fixed-length points, midpoint included
SERIES = (("worst", "Most exposed GPU (the 5% rule uses this)", "#257de0"),
          ("median", "Median GPU", "#f47230"),
          ("least", "Least-exposed sum: waiting for other GPUs removed", "#00b894"))


def points(data: Path):
    out = {}
    for n in GRID:
        key = f"s2-always-g8-baseline-s1024-t{n}"
        profile, comm = data / "breakdowns" / f"{key}.json", data / "breakdowns" / "comm" / f"{key}.json"
        if not profile.exists():
            continue
        _, _, _, mid, worst = rank_stats(json.loads(profile.read_text()))
        s = summarize(json.loads(comm.read_text()))
        out[n] = {"worst": worst * 100, "median": mid * 100, "least": s["exposed_floor_ms"] / s["step_ms"] * 100}
    return out


def make_chart(root: Path):
    data = points(root / "data")
    measured = [n for n in GRID if n in data]
    missing = [n for n in GRID if n not in data]
    ink, muted, grid = "#191919", "#666666", "#e4e4e4"
    fig = plt.figure(figsize=(10, 5.6), facecolor="white")
    ax = fig.add_axes([.085, .235, .86, .5], facecolor="white")
    fig.text(.045, .925, "LLAMA 3  /  1B      •      EIGHT H100 SXM, ONE NODE      •      SEQUENCE LENGTH 1,024",
             color=muted, fontsize=9.4, weight="bold")
    fig.text(.045, .84, "Exposed communication passes the 5% rule only above 8,192 tokens per GPU",
             fontsize=15.5, weight="bold", color=ink)
    fig.text(.045, .78, "Share of a training step spent in NCCL with no compute running. The forecast was 1,397 tokens.",
             fontsize=11.5, color=ink)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    for n in missing:
        ax.axvspan(n / 1.07, n * 1.07, color="#f2f2f2", zorder=0)
        ax.text(n, 54, "not measured", ha="center", va="top", fontsize=8.6, color=muted, rotation=90)
    ax.axhline(5, color=ink, linewidth=1.1, linestyle=(0, (4, 3)), zorder=1)
    ax.text(GRID[0] * 1.13, 5.25, "5% rule", ha="left", va="bottom", fontsize=9.6, color=ink, weight="bold")
    # Break the line wherever a grid point between two measured points has no profile.
    runs, current = [], []
    for n in GRID:
        if n in data:
            current.append(n)
        elif current:
            runs.append(current)
            current = []
    if current:
        runs.append(current)
    for key, label, color in SERIES:
        for i, run in enumerate(runs):
            ax.plot(run, [data[n][key] for n in run], color=color, linewidth=2, marker="o", markersize=7,
                    markeredgecolor="white", markeredgewidth=1.6, label=label if not i else None, zorder=3)
    for n in measured:
        # The last point sits just under the rule line, so its labels go to the right of the markers.
        last = n == measured[-1]
        ax.annotate(f'{data[n]["worst"]:.1f}%', (n, data[n]["worst"]), xytext=(10, -1) if last else (0, 9),
                    textcoords="offset points", ha="left" if last else "center", fontsize=9.6, color=ink,
                    weight="bold")
        ax.annotate(f'{data[n]["least"]:.1f}%', (n, data[n]["least"]), xytext=(10, -5) if last else (0, -15),
                    textcoords="offset points", ha="left" if last else "center", fontsize=9.6, color=ink)
    ax.set_xlim(GRID[0] / 1.15, GRID[-1] * 1.24)
    ax.set_ylim(1.8, 60)
    ax.xaxis.set_major_locator(FixedLocator(GRID))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([f"{n:,}" for n in GRID])
    ax.yaxis.set_major_locator(FixedLocator([2.5, 5, 10, 20, 40]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticklabels(["2.5%", "5%", "10%", "20%", "40%"])
    ax.tick_params(axis="both", length=0, colors=muted, labelsize=9.6, pad=6)
    ax.set_xlabel("Tokens per GPU per step", color=muted, fontsize=10, labelpad=7)
    ax.grid(axis="y", color=grid, linewidth=.9)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    fig.legend(loc="lower left", bbox_to_anchor=(.035, .045), ncol=3, frameon=False, fontsize=9.8,
               labelcolor=ink, handlelength=1.6, columnspacing=1.6)
    fig.text(.045, .025, "Three profiled steps on each of eight GPUs per point; single profiles, no repeats yet. "
             "Log scales. Gaps are planned points without a profile.", color=muted, fontsize=9)
    output = root / "notes/figures/h100-node-exposure.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)
    return data


if __name__ == "__main__":
    for n, row in make_chart(Path(".")).items():
        print(n, {k: round(v, 2) for k, v in row.items()})
