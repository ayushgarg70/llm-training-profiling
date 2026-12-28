"""Render the article charts from the checked-in measurements. Run from the repository root."""
import argparse
import csv
import json
import re
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

INK = "#162e42"
BLUE = "#206197"
TEAL = "#087971"
RED = "#bb4a20"
PALE = "#a9c9db"
MUTED = "#506375"
RULE = "#d8e1e6"
plt.rcParams.update({"font.size": 13, "font.family": "DejaVu Sans", "text.color": INK,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.left": False,
                     "axes.spines.right": False, "axes.spines.bottom": False,
                     "xtick.major.size": 0, "ytick.major.size": 0, "axes.axisbelow": True})


def rows(note, heading, index=0):
    lines = Path(f"notes/{note}.md").read_text().splitlines()
    start = next(i for i, s in enumerate(lines) if s.lstrip("# ").startswith(heading) and s.startswith("#"))
    headers = [i for i in range(start + 1, len(lines)) if lines[i].startswith("|---")]
    data = []
    for line in lines[headers[index] + 1:]:
        if not line.startswith("|"):
            break
        data.append([s.strip() for s in line.strip("|").split("|")])
    return data


def value(s):
    return float(s.replace(",", "").replace("%", "").replace("x", "").strip())


def base(title, subtitle, h=5.1, left=.25, bottom=.1, top=1.24):
    f = plt.figure(figsize=(10, h))
    f.text(.035, 1-.36/h, title, fontsize=19, weight="bold", va="center")
    f.text(.035, 1-.79/h, subtitle, fontsize=13, color=MUTED, va="center")
    a = f.add_axes([left, bottom, .965-left, 1-bottom-top/h])
    return f, a


def save(fig, path):
    fig.savefig(path, dpi=180, facecolor="white", metadata={"Software": "Training profiling"})
    plt.close(fig)


def bars(path, title, sub, labels, data, colors, fmt, forecast=None, left=.25, height=5):
    f, a = base(title, sub, height, left, top=1.05)
    y = np.arange(len(data))
    a.barh(y, data, color=colors, height=.55)
    a.set_yticks(y, labels)
    a.tick_params(axis="y", pad=12)
    a.invert_yaxis()
    a.set_xlim(0, max(data)*1.23)
    a.set_xticks([])
    a.axvline(0, color=RULE)
    if forecast is not None:
        a.vlines(forecast, y-.36, y+.36, lw=6, color="white")
        a.vlines(forecast, y-.36, y+.36, lw=3, color=INK)
    for i, num in enumerate(data):
        end = max(forecast[i], num) if forecast is not None else num
        a.text(end+max(data)*.023, i, fmt.format(num), va="center", weight="bold")
    save(f, path)


def stacked(path, title, sub, labels, parts, series, colors, fmt, left=.23, totals=None):
    f, a = base(title, sub, h=5.0, left=left, top=1.64)
    start = np.zeros(len(labels))
    y = np.arange(len(labels))
    for name, nums, color in zip(parts, series, colors):
        a.barh(y, nums, left=start, color=color, height=.53, label=name)
        if len(parts) == 2 or path.stem == "02-fp8":
            for i, num in enumerate(nums):
                if num < 40:
                    a.text(start[i]+num/2, i-.35, f"{num:.0f}", color=INK, ha="center", va="center", fontsize=11)
                else:
                    a.text(start[i]+num/2, i, f"{num:.0f}", color=INK if color==PALE else "white",
                           ha="center", va="center", fontsize=12, weight="bold")
        start += nums
    a.set_yticks(y, labels)
    a.tick_params(axis="y", pad=10)
    a.invert_yaxis()
    a.set_xticks([])
    a.axvline(0, color=RULE)
    a.set_ylim(len(labels)-.39, -.61)
    for i, num in enumerate(start if totals is None else totals):
        a.text(num+max(start)*.02, i, fmt.format(num), va="center", weight="bold")
    a.set_xlim(0,max(start)*1.23)
    f.legend(loc="upper left", bbox_to_anchor=(.024,.796), ncol=len(parts), frameon=False,
             handlelength=1.05, handletextpad=.45, columnspacing=1.25, fontsize=12)
    save(f, path)


def training(out):
    with open("data/runs.csv", newline="") as file:
        data = list(csv.DictReader(file))

    def step(config):
        prefix = "s4-" + config + "-baseline-s1024-t4096-r"
        return mean(float(r["step_ms_median"]) for r in data if r["run_id"].startswith(prefix))

    bars(out/"01-scaling.png", "One network setting more than doubled step time",
         "Llama 3 1B   /   4 × 1,024 tokens per GPU   /   timed step",
         ["8 GPUs · one node", "16 GPUs · 8 cards", "32 GPUs · 8 cards", "32 GPUs · 1 card"],
         [step(c) for c in ["node-n1g8-c8", "pair-n2g16-c8", "fsdp-n4g32-c8", "fsdp-n4g32-c1"]],
         [BLUE]*3+[RED], "{:.1f} ms", left=.27)

    times = {r[0]: r for r in rows("NODE","Communication visible")}
    xs = [1024, 2048, 4096, 8192, 12288, 16384]
    ids = [f"s2-always-g8-baseline-s1024-t{x}" for x in xs]
    ys = [value(times[k][5]) for k in ids]
    ref = value(rows("NODE","NVLink calibration")[-1][-1])
    f,a = base("How much communication ran alone?", "8 H100s   /   1,024 tokens per sequence   /   most exposed GPU", 5.9, .11, .19)
    a.set_xscale("log",base=2)
    a.set_xticks(xs, [f"{x:,}" for x in xs], fontsize=11)
    a.set_xlim(830,18500)
    a.set_ylim(0,64)
    a.yaxis.set_major_formatter(FuncFormatter(lambda x,_: f"{x:g}%"))
    a.grid(axis="y",color=RULE)
    a.axvline(ref, color=MUTED, ls="--", lw=1.5)
    a.text(ref*1.055,57,f"{ref:,.0f} tokens\nEqual durations", va="top",color=MUTED,fontsize=12)
    a.axhline(5, color=RED, lw=1.8, ls="--")
    a.text(1800,7,"5% target",color=RED,weight="bold")
    a.plot(xs,ys,"o-",color=BLUE,ms=8,lw=3)
    for x,y in zip(xs,ys):
        a.text(x,y+3.2,f"{y:.2f}%",ha="center",fontsize=11,weight="bold")
    a.set_xlabel("Tokens per GPU",labelpad=10)
    save(f,out/"01-threshold.png")

    f,a = base("The transfers at the ends stay exposed", "8 H100s   /   least exposed GPU in one step   /   1,024 tokens per sequence",
               5.1, .18, .22, 1.72)
    for i,t in enumerate((4096,16384)):
        doc = json.loads(Path(f"data/breakdowns/comm/s2-always-g8-baseline-s1024-t{t}.json").read_text())
        rank = min(doc["ranks"], key=lambda r:sum(b-a-o for _,a,b,o in r["steps"][1]))
        t0 = rank["windows"][1][0]
        calls = rank["steps"][1]
        assert len(calls) == 53
        for op,start,end,hidden in calls:
            a.barh(1-i,(end-start)/1000, height=.38, left=(start-t0)/1000,
                   color=BLUE if hidden > (end-start)/2 else RED)
        if i:
            for j,dx,txt in [(1,18,"First gather"),(-1,-25,"Final scatter")]:
                _,s,e,_ = calls[j]
                pos = ((s+e)/2-t0)/1000
                a.annotate(txt,xy=(pos,.21),xytext=(pos+dx,.49),ha="center",fontsize=11,
                           arrowprops=dict(arrowstyle="-",color=RED),color=RED)
    a.set_yticks([1,0],["4,096 tokens","16,384 tokens"])
    a.set_ylim(-.43,1.43)
    a.set_xlim(-2,325)
    a.set_xlabel("Milliseconds from the start of the step", labelpad=9)
    a.grid(axis="x",color=RULE)
    f.text(.035,.73,"■   Mostly overlapping compute",color=BLUE)
    f.text(.49,.73,"■   Mostly exposed",color=RED)
    save(f,out/"01-timeline.png")

    ends = {r[0]: r for r in rows("NODE_COMM","The two collectives")}
    stacked(out/"01-ends.png", "Two transfers dominate at larger batches",
            "1,024 tokens per sequence   /   minimum exposed time for each collective",
            [f"{x:,} tokens" for x in xs[1:]], ["First gather","Last scatter","Other 51 collectives"],
            [[value(ends[k][j]) for k in ids[1:]] for j in [1,2,3]], [BLUE, TEAL, PALE], "{:.2f} ms", totals=[value(ends[k][4]) for k in ids[1:]])

    cards = {r[0]:r for r in rows("CLUSTER","Every rank pinned",2)}
    lines = [cards[f"s3p-fsdp-n2g16-c{n}-baseline-s1024-t16384"] for n in [8,4,2,1]]
    bars(out/"01-cards.png","One cluster, four bandwidths",
         "16 H100s   /   16 × 1,024 tokens per GPU   /   exposure   /   ticks show forecast",
         ["8 cards","4 cards","2 cards","1 card"], [value(r[3]) for r in lines],
         [BLUE]*3+[RED],"{:.1f}%", [value(r[8]) for r in lines], left=.16)
    row = rows("CONTENTION","1. The benchmark")[0]
    bars(out/"01-contention.png","What slowed down the matrix multiplications?",
         "1B   /   4 × 1,024 tokens   /   1× = all eight GPUs doing only matrix multiplies",
         ["Other GPUs idle","Other GPUs communicating","All-gathers on this GPU","Reduce-scatters on this GPU","Local copies on this GPU"],
         [value(row[j]) for j in (2,3,4,6,7)], [BLUE,BLUE,RED,RED,TEAL],"{:.2f}×",left=.405)


def shapes(out):
    # Dimensions of TorchTitan 0.3.0 layer groups. Compare against the opt-in
    # rowwise heuristic of torchao 0.18.0, with all widths divisible by 16.
    from analysis.predict import LLAMA_1B, LLAMA_8B
    from analysis.fp8_cost import linears, skipped_by_filter
    f,a = base("Which layers would the size filter skip?",
               "torchao 0.18   /   rowwise FP8   /   architecture only, no timing data", 6.6,.29,.13,1.74)
    a.set_axis_off()
    a.set_xlim(0,2)
    a.set_ylim(5.55,-.55)
    for j,m in enumerate([LLAMA_1B,LLAMA_8B]):
        sizes = [(k, n) for _, k, n, _ in linears(m)]
        a.text(j+.5,-.81, m.name+"   ·   "+str(m.n_layers)+" blocks",ha="center", weight="bold")
        for i, ((k,n), name) in enumerate(zip(sizes,["Fused QKV","Attention output","FFN gate","FFN up","FFN down","Output head"])):
            skip = skipped_by_filter(k,n)
            if j == 0:
                a.text(-.04,i,name, ha="right", va="center")
            a.add_patch(plt.Rectangle((j+.012,i-.44),.976,.88,color="#ffe8da" if skip else "#e2f2ef"))
            a.text(j+.5,i,f"{k:,} → {n:,}   {'skip' if skip else 'keep'}", ha="center",va="center",
                   color=RED if skip else TEAL, weight="bold", fontsize=12)
    f.text(.5,.045,"Input → output width   /   the first five rows repeat in every block",ha="center",color=MUTED)
    save(f,out/"02-layers.png")


def waterfall(out):
    """Compare two independent controls with the measured gap, using full-precision medians."""
    from analysis.fp8_controls import middle, rows as measurements, timed

    runs = {k: v for k, v in measurements().items() if v["experiment"] == "T9"}

    def step(name):
        values = timed(runs, f"s7-{name}-flex-b4")
        assert len(values) == 3
        return middle(values)

    start, end = step("compile"), step("fp8")
    blocks, head = step("fp8-nohead") - start, step("fp8-head") - start
    combined = start + blocks + head
    levels = [start, start + blocks, combined, end]
    f, a = base("One layer reproduced 80% of the slowdown",
                "1B   /   one H100   /   4 × 4,096 tokens   /   milliseconds per timed step",
                h=5.7, left=.105, bottom=.165, top=1.18)
    a.set_xlim(-.56, 4.56)
    a.set_ylim(280, 402)
    a.set_yticks([280, 300, 320, 340, 360, 380, 400])
    a.grid(axis="y", color=RULE, linewidth=.8)
    a.set_xticks(range(5), ["Compiled\nBF16", "80 block\nlayers only", "Output\nhead only", "Remainder", "All 81 layers\nin FP8"])
    a.tick_params(axis="x", labelsize=12, pad=9)
    a.tick_params(axis="y", labelsize=11, labelcolor=MUTED)
    width = .69
    for x, height in enumerate(levels):
        a.plot([x+width/2, x+1-width/2], [height, height], color=MUTED, ls="--", lw=1.1)
    for x, (low, high, color) in enumerate([
            (0, start, INK), (start, levels[1], BLUE), (levels[1], combined, RED),
            (combined, end, MUTED), (0, end, INK)]):
        a.bar(x, high-low, width=width, bottom=low, color=color, linewidth=0)
        label = f"{high:.1f}" if x in (0, 4) else f"{high-low:+.1f}"
        a.text(x, high+2.3, label, va="bottom", ha="center", color=color,
               weight="bold", fontsize=15)
    save(f, out/"02-waterfall.png")


def compiled(out):
    """FP8's step against compiled BF16 of the same session, with the output head left out of compilation and in it."""
    from analysis.fp8_controls import middle, rows as measurements, timed

    runs = measurements()

    def step(name):
        values = timed(runs, f"{name}-flex-b4")
        assert len(values) == 3
        return middle(values)

    labels = ["Head only · card 3\nhead not compiled", "Head only · card 3\nhead compiled",
              "All 81 layers · card 2\nhead not compiled", "All 81 layers · card 3\nhead compiled"]
    data = [step("s8-fp8-head") - step("s8-compile"), step("s8-fp8-head-chead") - step("s8-compile"),
            step("s7-fp8") - step("s7-compile"), step("s8-fp8-chead") - step("s8-compile")]
    f, a = base("Compiling one more layer removed most of the penalty",
                "1B   /   one H100 per run   /   4 × 4,096 tokens   /   ms per step vs. BF16 on that card",
                h=5.1, left=.30, bottom=.03, top=1.12)
    y = np.array([0, 1, 2.3, 3.3])
    a.barh(y, data, color=[RED if v > 0 else TEAL for v in data], height=.62)
    a.set_yticks(y, labels)
    a.tick_params(axis="y", pad=12)
    a.invert_yaxis()
    a.set_xlim(-22, 92)
    a.set_xticks([])
    a.axvline(0, color=INK, lw=1.2)
    a.set_ylim(3.85, -.5)
    for i, v in zip(y, data):
        a.text(v + (1.8 if v > 0 else -1.8), i, f"{v:+.1f} ms", va="center", ha="left" if v > 0 else "right",
               weight="bold", color=RED if v > 0 else TEAL)
    save(f, out/"02-compiled.png")


def single(out):
    waterfall(out)
    from analysis.fp8_controls import rows as measurements
    if any(run.startswith("s8-") for run in measurements()):   # the head runs (T10); absent from a T9-only checkout
        compiled(out)
    ladder = rows("RESULTS","What each change added")
    # Incremental gains from the Dec 20 predictions in notes/PREDICTIONS.md.
    prev = [value(r[1]) for r in ladder]
    f,a = base("The speedup I expected from FP8 went the other way",
               "One H100   /   4 × 4,096 tokens   /   tokens per second   /   grey = forecast",5.2,.26,.11,1.17)
    labels = ["Baseline","+ Fused AdamW","+ CUDA graphs","+ Compilation","+ Rowwise FP8"]
    y = np.arange(5)
    a.barh(y,prev,height=.43,color=[BLUE,BLUE,BLUE,TEAL,RED])
    for i,(lo,hi) in enumerate([(1,3),(None,3),(10,25),(10,25)],1):
        right = prev[i-1]*(1+hi/100)
        if lo is not None:
            a.plot([prev[i-1]*(1+lo/100),right],[i-.34]*2,lw=6,color=MUTED,solid_capstyle="butt")
        else:
            a.plot([right],[i-.34],marker="<",color=MUTED)
    for i,num in enumerate(prev):
        a.text(num+1200, i, f"{num:,.0f}", va="center",weight="bold")
    a.set_yticks(y,labels)
    a.set_ylim(4.59,-.51)
    a.set_xlim(0,71000)
    a.set_xticks([0,20000,40000,60000],["0","20k","40k","60k"])
    a.grid(axis="x",color=RULE)
    save(f,out/"02-ladder.png")
    shapes(out)
    cap = rows("RESULTS","Repeated configurations")[:2]
    bars(out/"02-capacity.png","Five sequences fit. Four trained faster.",
         "One H100   /   4,096 tokens per sequence   /   baseline tokens per second",
         ["Batch of 4","Batch of 5"], [value(r[3]) for r in cap], [BLUE,RED],"{:,.0f}",height=3.5,left=.19)
    profile = rows("TRACES","Compiled BF16 and rowwise FP8")
    stacked(out/"02-fp8.png","The multiplies got faster. The step got longer.",
            "One H100   /   4 × 4,096 tokens   /   milliseconds per profiled step",
            ["Compiled BF16","Rowwise FP8"],["Matrix kernels","Other GPU work","Attention, optimizer, copies and idle"],
            [[value(profile[i][j]) for j in (1,2)] for i in [0,4]]+
            [[sum(value(profile[i][j]) for i in [1,2,3,5]) for j in (1,2)]],
            [BLUE, RED, PALE], "{:.1f} ms")


def layouts(out):
    prof = rows("LAYOUTS","Where the step goes")
    stacked(out/"03-overlap.png","How much of the exchange could the GPU hide?",
            "8B   /   16 × 4,096 tokens total   /   mean communication time per GPU",
            ["16 shards","8-way tensor\nparallelism"],["Alongside computation","Exposed"],
            [[value(prof[i][k]) for i in (0,2)] for k in (11,8)], [BLUE,RED],"{:.0f} ms")
    raw = rows("LAYOUTS","The 8B on 16 GPUs")
    tab = [raw[i] for i in [0,1,4,3,2]]
    bars(out/"03-layouts.png","The same batch split five ways",
         "16 H100s   /   16 × 4,096 tokens per step   /   ticks show forecast",
         ["16 shards","2 replicas","2-way TP","4-way TP","8-way TP"],
         [mean(value(x) for x in r[1].split("/")) for r in tab], [TEAL,BLUE,BLUE,BLUE,RED],
         "{:.1f} ms",[value(r[2]) for r in tab],left=.20)
    parts = rows("LAYOUTS","How the 8B's compute")[:3]
    bars(out/"03-pieces.png","Where the prediction went wrong",
         "16 shards   /   16 × 4,096 tokens total   /   profiled time   /   ticks show forecast",
         ["Matrix multiplications","Attention","Other GPU work"],[value(r[2]) for r in parts],
         [BLUE,BLUE,RED],"{:.0f} ms", [value(r[1]) for r in parts],left=.32,height=4.3)
    pipes = rows("LAYOUTS","Pipelines of the 8B")
    bars(out/"03-pipelines.png","Every pipeline beat the simple estimate",
         "4,096 tokens per sequence   /   relative to 16 shards   /   ticks show ideal fraction",
         [r[0].replace(" x "," stages × ")+" micro-batches" for r in pipes],
         [100*value(r[4]) for r in pipes], [BLUE,BLUE,TEAL,BLUE,BLUE],"{:.0f}%",
         [100*value(r[6]) for r in pipes], left=.425)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("figures"))
    target = parser.parse_args().out
    target.mkdir(parents=True,exist_ok=True)
    for draw in (training, single, layouts):
        draw(target)
