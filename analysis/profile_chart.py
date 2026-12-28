"""Render the measured BF16 and FP8 profile comparison for the project report."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


def make_chart(root: Path):
    rows = []
    for name in ("compile", "fp8"):
        key = f"s1-{name}-flex-b4"
        trace = json.loads((root / f"data/breakdowns/aligned/{key}.rank0_trace.json").read_text())
        if trace["run_id"] != key or trace["steps"] != 3 or len(trace["gpu_events_per_step"]) != 3:
            raise ValueError(f"Unexpected trace for {key}")
        r = trace["mean"]
        tail = sum(r[k + "_ms"] for k in ("optimizer", "memcpy", "idle", "exposed_comm"))
        rows.append([r["matmul_ms"], r["attention_ms"], r["other_ms"], tail])
        if abs(sum(rows[-1]) - r["step_ms"]) > 1e-5:
            raise ValueError("Step accounting differs from category sum")
    delta = [b-a for a,b in zip(*rows)]
    bg, ink, muted = "#FCFBF7", "#122C3B", "#486372"
    colors = ["#144D71", "#508F88", "#F49B55", "#CDDBE0"]
    fig = plt.figure(figsize=(10, 4.95), facecolor=bg)
    ax = fig.add_axes([.165, .275, .77, .38], facecolor=bg)
    fig.text(.045, .905, "LLAMA 3  /  1B      •      ONE H100 SXM      •      16,384 TOKENS PER STEP",
             color=muted, fontsize=9.4, weight="bold")
    fig.text(.045, .795, "Faster matrix kernels, slower FP8 training", fontsize=21, weight="bold", color=ink)
    fig.text(.045, .722, f"FP8 saved {-delta[0]:.1f} ms in matrix kernels. Other GPU work grew by {delta[2]:.1f} ms.",
             fontsize=12, color=ink)
    for y, values in zip((1, 0), rows):
        left = 0
        for i, value in enumerate(values):
            ax.barh(y, value, left=left, height=.64, color=colors[i], edgecolor=bg, linewidth=1.5)
            if i != 3:
                ax.text(left + value/2, y, f"{value:.1f}", ha="center", va="center",
                        color="white" if i < 2 else ink, fontsize=11, weight="bold")
            left += value
        ax.text(left+5, y, f"{left:.1f} ms", color=ink, weight="bold", ha="left", va="center", fontsize=11)
    ax.set_xlim(0, max(map(sum, rows))*1.16)
    ax.set_ylim(-.58, 1.58)
    ax.set_yticks([1, 0], ["Compiled BF16", "Rowwise FP8"], weight="bold", fontsize=10.5)
    ax.tick_params(axis="y", length=0, colors=ink, pad=9)
    ax.tick_params(axis="x", length=0, colors=muted, labelsize=9)
    ax.set_xticks(range(0, 401, 100))
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#DDE3E2", linewidth=.9)
    ax.spines[:].set_visible(False)
    labels = ["Matrix kernels", "Attention", "Other GPU work", "Optimizer, copies and idle time"]
    fig.legend(handles=[Patch(color=c, label=l) for c,l in zip(colors, labels)], loc="lower left",
               bbox_to_anchor=(.034, .115), ncol=4, frameon=False, fontsize=10.2, labelcolor=ink, handlelength=1.25)
    fig.text(.045, .06, "Mean of three profiled steps per recipe. Throughput was measured separately.",
             color=muted, fontsize=9.6)
    output = root / "notes/figures/h100-fp8.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, facecolor=bg)
    plt.close(fig)


if __name__ == "__main__":
    make_chart(Path("."))
