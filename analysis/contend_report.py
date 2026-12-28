"""Generate notes/CONTENTION.md: what hidden communication costs the compute beside it (Stage 6, one node).

    python -m analysis.contend_report > notes/CONTENTION.md

Inputs: data/contend (the multiply benchmark, bench/contend.py), data/runs.csv (timed runs, experiments T8 and
T8-solo), data/breakdowns and traces/ (profiles of twelve steps). Predictions are in notes/PREDICTIONS.md
("Stage 6 forecast" and the block added during the session); this file only reports what was measured.

Run IDs: s6-solo-g<k>-...-r<n>-g<gpu> is one of k independent one-GPU training runs at once, s6-always-g8-... the
eight-shard step. Benchmark files: s6-contend-<model>-t<tokens>[-short<train>][-pause<ms>]-r<n>.
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

from analysis.pilot_report import table
from bench.contend import summarize

SHAPES = (("1b", 4096, 12), ("1b", 16384, 40), ("8b", 4096, 12))   # model, tokens per GPU, operations of a short train
NAMES = {"1b": "1B", "8b": "8B"}


def bench(data: Path, model: str, tokens: int, short: int | None = None, pause: int | None = None, r: int = 1):
    name = f"s6-contend-{model}-t{tokens}" + (f"-short{short}" if short else "") + (f"-pause{pause}" if pause else "") + f"-r{r}"
    path = data / "contend" / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def cell(row: dict, key: str, digits: int = 2) -> str:
    return f"{row[key]:.{digits}f}" if key in row else "—"


def benchmark(data: Path):
    yield "## 1. The benchmark: one block's multiplies, timed with and without something beside them\n"
    yield ("`bench/contend.py`, no profiler. Each GPU runs a burst of 84 multiplies (the seven linear layers of a decoder block, "
           "forward and both gradients, four blocks' worth, on the shapes of a real step, BF16) and a CUDA event between every two "
           "gives each multiply's time on the GPU's own clock. The burst runs alone on every GPU at once, on GPU 0 only, beside a "
           "train of all-gathers of one block's parameters, of reduce-scatters of its gradients, of plain copies of the same bytes "
           "inside the GPU, and on GPU 0 while the other seven all-gather among themselves. A multiply counts as beside a train "
           "only if it lies wholly inside it. Every ratio is against the same multiplies in `alone` (all eight GPUs at once, "
           "nothing beside): for each of the 84 positions the median over GPUs and repetitions, summed. 12 repetitions kept of 14.\n")
    yield ("**With a pause.** Every GPU idles 200 ms before each repetition, so every condition starts from the same state "
           "(why that matters is below). These are the numbers to quote.\n")
    rows = []
    for model, tokens, _ in SHAPES:
        doc = bench(data, model, tokens, pause=200)
        if doc is None:
            continue
        t = summarize(doc)
        rows.append([f"{NAMES[model]}, {tokens:,} tokens", cell(t["alone"], "burst_ms"), cell(t["alone1"], "ratio", 3), cell(t["neighbours"], "ratio", 3),
                     cell(t["gather"], "ratio"), f"{t['gather']['ratio_p10']:.2f} to {t['gather']['ratio_p90']:.2f}",
                     cell(t["scatter"], "ratio"), cell(t["copy"], "ratio"),
                     f"{t['gather']['train_ms'] / t['gather']['train_alone_ms']:.2f}", f"{t['scatter']['train_ms'] / t['scatter']['train_alone_ms']:.2f}",
                     f"{t['copy']['train_ms'] / t['copy']['train_alone_ms']:.2f}"])
    yield from table(["Shapes", "Burst alone (ms)", "GPU 0 by itself", "GPU 0, neighbours all-gathering", "Beside all-gathers",
                      "by position, 10th to 90th percentile", "Beside reduce-scatters", "Beside plain copies",
                      "All-gather train, slowed by the burst", "Reduce-scatter train", "Copy train"], rows)
    yield ""
    yield ("**Short trains, with the pause: does the cost outlast the overlap?** Here every train ends about halfway through the "
           "burst, so some multiplies run beside it and some begin after it has ended (multiplies across its end count nowhere).\n")
    rows = []
    for model, tokens, short in SHAPES:
        doc = bench(data, model, tokens, short=short, pause=200)
        if doc is None:
            continue
        t = summarize(doc)
        for kind, label in (("gather", "all-gathers"), ("scatter", "reduce-scatters"), ("copy", "plain copies")):
            rows.append([f"{NAMES[model]}, {tokens:,} tokens", f"{doc['train'][kind]} {label}", str(t[kind].get("positions", 0)), cell(t[kind], "ratio"),
                         str(t[kind].get("rest_positions", 0)), cell(t[kind], "rest_ratio", 3)])
    yield from table(["Shapes", "Train", "Positions beside it", "Beside, against alone", "Positions after it", "After, against alone"], rows)
    yield ""
    yield ("**Without the pause** (the first two runs of the session and the short trains before the pause was added). The "
           "conditions follow each other with no gap.\n")
    rows = []
    for model, tokens, short in SHAPES:
        for label, doc in (("run 1", bench(data, model, tokens)), ("run 2", bench(data, model, tokens, r=2)), ("short trains", bench(data, model, tokens, short=short))):
            if doc is None:
                continue
            t = summarize(doc)
            rows.append([f"{NAMES[model]}, {tokens:,} tokens", label, cell(t["alone1"], "ratio", 3), cell(t["neighbours"], "ratio", 3),
                         cell(t["gather"], "ratio"), cell(t["scatter"], "ratio"), cell(t["copy"], "ratio")])
    yield from table(["Shapes", "Run", "GPU 0 by itself", "GPU 0, neighbours all-gathering", "Beside all-gathers", "Beside reduce-scatters",
                      "Beside plain copies"], rows)
    yield ""
    yield from after_a_burst(data)


def after_a_burst(data: Path):
    """GPU 0 runs its `alone` burst right after its `alone1` burst; the other GPUs were idle during `alone1`."""
    yield ("**A GPU is briefly slower right after a burst.** In every repetition GPU 0 runs `alone1` and then, with no gap, `alone`; "
           "the other seven GPUs sat idle during `alone1`. So in `alone` GPU 0 is the only GPU that has just worked. Its burst "
           "against the other seven's (medians over the kept repetitions):\n")
    rows, hot, rested = [], [], []
    for model, tokens, short in SHAPES:
        for label, doc in (("no pause", bench(data, model, tokens)), ("no pause, short trains", bench(data, model, tokens, short=short)),
                           ("200 ms pause", bench(data, model, tokens, pause=200)), ("200 ms pause, short trains", bench(data, model, tokens, short=short, pause=200))):
            if doc is None:
                continue
            drop = doc["config"]["discard"]
            burst = lambda rank, cond: median(r["burst_ms"] for r in doc["ranks"][rank]["conditions"][cond][drop:])
            others = median(burst(r, "alone") for r in range(1, 8))
            if others > 20:
                (rested if "200" in label else hot).append(burst(0, "alone") / others)
            rows.append([f"{NAMES[model]}, {tokens:,} tokens", label, f"{burst(0, 'alone'):.2f}", f"{others:.2f}", f"{burst(0, 'alone') / others:.3f}",
                         f"{burst(0, 'alone1'):.2f}", f"{burst(0, 'neighbours'):.2f}"])
    yield from table(["Shapes", "Run", "GPU 0 in `alone` (ms)", "Other seven GPUs in `alone`, median (ms)", "Ratio", "GPU 0 by itself (ms)",
                      "GPU 0, neighbours all-gathering (ms)"], rows)
    yield ""
    if not hot or not rested:
        return
    yield (f"Reading: where bursts last about 30 ms and follow each other without a gap, the GPU that has just worked is "
           f"{100 * (min(hot) - 1):.0f} to {100 * (max(hot) - 1):.0f}% slower than the ones that rested, whatever runs beside it; with 200 ms "
           f"of idling the difference is {100 * (min(rested) - 1):.1f} to {100 * (max(rested) - 1):.1f}%, and 8 ms bursts barely show it. "
           "The cause was not looked for (the node's GPUs report a 700 W power limit). It is why the short trains "
           "without a pause show GPU 0 slow by itself and with neighbours communicating: its bursts then follow each other "
           "back to back. It does not touch the training runs below, where every GPU works without pause in every configuration.\n")


def timed(data: Path):
    yield "## 2. Timed training steps, no profiler\n"
    yield ("The 1B at sequence length 1,024, 60 timed steps after a warm-up process and 20 discarded steps, every process pinned to its "
           "own 16 cores. Independent runs are separate one-GPU processes started together (`launch/solo.sh`): no sharding, no "
           "process group larger than one, no communication.\n")
    with (data / "runs.csv").open(newline="") as f:
        runs = [r for r in csv.DictReader(f) if r["run_id"].startswith("s6-")]
    groups = defaultdict(list)
    for r in runs:
        groups[r["run_id"].rsplit("-g", 1)[0] if r["experiment"] == "T8-solo" else r["run_id"]].append(r)
    rows = []
    for tokens in (4096, 16384):
        for repeat in (1, 2):
            one = groups.get(f"s6-solo-g1-baseline-s1024-t{tokens}-r{repeat}")
            eight = groups.get(f"s6-solo-g8-baseline-s1024-t{tokens}-r{repeat}")
            fsdp = groups.get(f"s6-always-g8-baseline-s1024-t{tokens}-r{repeat}")
            if not (one and eight and fsdp):
                continue
            steps = sorted(float(r["step_ms_median"]) for r in eight)
            gpu0 = next(float(r["step_ms_median"]) for r in eight if r["run_id"].endswith("-g0"))
            alone = float(one[0]["step_ms_median"])
            rows.append([f"{tokens:,}", str(repeat), f"{alone:.1f}", f"{median(steps):.1f}", f"{steps[0]:.1f} to {steps[-1]:.1f}", f"{gpu0:.1f}",
                         f"{median(steps) / alone:.3f}", f"{float(fsdp[0]['step_ms_median']):.1f}"])
    yield from table(["Tokens per GPU", "Run", "One GPU alone (ms)", "Eight independent GPUs, median (ms)", "slowest to fastest GPU",
                      "GPU 0 among the eight", "Eight against one", "Eight shards, FSDP (ms)"], rows)
    yield ""
    yield ("Reading: a GPU trains as fast with seven others training beside it as it does alone. Eight GPUs working at once cost "
           "nothing by themselves on this node.\n")


def calls_of(trace: Path):
    if trace.parents[2].name == "calls" and not trace.exists():
        from analysis.call_samples import read
        return read(trace.parents[1] / (trace.name.split("_")[0] + ".csv"))
    from analysis.open_questions import calls
    return calls(trace)


def versus(traces: Path, one_run: str, run: str, ranks):
    """Every multiply of `run` against the same call position's median in the one-GPU profile `one_run`."""
    base, kernel = defaultdict(list), {}
    for position, name, duration, _ in calls_of(traces / one_run / "iteration_35" / "rank0_trace.json.gz"):
        base[position].append(duration)
        kernel[position] = name
    solo = {k: median(v) for k, v in base.items()}
    alone, beside, totals, shares, extra = defaultdict(list), defaultdict(list), [], [], defaultdict(list)
    for rank in ranks:
        found = calls_of(traces / run / "iteration_35" / f"rank{rank}_trace.json.gz")
        if any(kernel.get(position) != name for position, name, _, _ in found):
            raise ValueError(f"{run} does not make the multiplies of {one_run}")
        steps = len(found) / len(solo)
        totals.append(sum(d for _, _, d, _ in found) / steps / 1e3)
        shares.append(sum(d * s for _, _, d, s in found) / steps / 1e3)
        split = defaultdict(float)
        for position, _, duration, share in found:
            kind = "beside" if share > 0.8 else "alone" if share < 0.2 else "partly"
            split[kind] += (duration - solo[position]) / steps / 1e3
            if kind == "beside":
                beside[position].append(duration)
            elif kind == "alone":
                alone[position].append(duration)
        for kind in ("alone", "partly", "beside"):
            extra[kind].append(split[kind])
    a = [k for k in alone if len(alone[k]) >= 3]
    b = [k for k in beside if len(beside[k]) >= 3]
    both = [k for k in a if k in b]
    return dict(one_ms=sum(solo.values()) / 1e3, positions=len(solo), ms=median(totals), by_gpu=totals, beside_ms=median(shares),
                alone_positions=len(a), alone_ratio=sum(median(alone[k]) for k in a) / sum(solo[k] for k in a) if a else None,
                beside_positions=len(b), beside_ratio=sum(median(beside[k]) for k in b) / sum(solo[k] for k in b) if b else None,
                both=len(both), inside_ratio=sum(median(beside[k]) for k in both) / sum(median(alone[k]) for k in both) if both else None,
                extra={k: median(v) for k, v in extra.items()})


def profiles(data: Path, traces: Path):
    yield "## 3. Profiles of twelve steps: each multiply against the same multiply on one GPU alone\n"
    one = {n: f"s6-solo-g1-baseline-s1024-t{n}" for n in (4096, 16384)}
    if not (traces / one[4096]).exists():
        yield "The traces are not on this machine: section skipped.\n"
        return
    yield ("A step of the 1B makes the same 243 matrix multiplies in the same order whether one GPU trains alone or eight share "
           "the model. So every multiply of an eight-GPU step is compared with the same call's median on one GPU alone (twelve "
           "profiled steps each, this machine). \"No NCCL beside\" means an NCCL kernel overlapped under 20% of the call, "
           "\"beside\" over 80%. Stage 2's node (three profiled steps, `notes/QUESTIONS.md`) is repeated in the last row.\n")
    rows, cost, seen = [], [], {}
    cases = [("This node, 4,096 tokens: eight independent GPUs", one[4096], "s6-solo-g8-baseline-s1024-t4096"),
             ("This node, 4,096 tokens: eight shards", one[4096], "s6-always-g8-baseline-s1024-t4096"),
             ("This node, 16,384 tokens: eight shards", one[16384], "s6-always-g8-baseline-s1024-t16384"),
             ("Stage 2's node, 4,096 tokens: eight shards", "s2-replicate-g1-baseline-s1024-t4096", "s2-always-g8-baseline-s1024-t4096")]
    for label, base, run in cases:
        if not (traces / base).exists() or not (traces / run).exists():
            continue
        v = versus(traces, base, run, range(8))
        seen[label] = v
        ratio = lambda key: f"{v[key]:.3f}" if v[key] is not None else "—"
        rows.append([label, f"{v['one_ms']:.1f}", f"{v['ms']:.1f}", f"{min(v['by_gpu']):.1f} to {max(v['by_gpu']):.1f}", f"{v['beside_ms']:.1f}",
                     f"{ratio('alone_ratio')} ({v['alone_positions']})", f"{ratio('beside_ratio')} ({v['beside_positions']})",
                     f"{ratio('inside_ratio')} ({v['both']})"])
        if "solo-g8" in run:
            continue
        doc = json.loads((data / "breakdowns" / f"{run}.json").read_text())
        hidden = median(r["mean"]["overlapped_comm_ms"] for r in doc["ranks"])
        exposed = median(r["mean"]["exposed_comm_ms"] for r in doc["ranks"])
        step = median(r["mean"]["step_ms"] for r in doc["ranks"])
        total = v["ms"] - v["one_ms"]
        cost.append([label, f"{step:.1f}", f"{exposed:.1f}", f"{hidden:.1f}", f"{total:.1f}",
                     f"{v['extra']['alone']:+.1f} / {v['extra']['partly']:+.1f} / {v['extra']['beside']:+.1f}", f"{100 * total / hidden:.0f}%",
                     f"{100 * total / step:.1f}%"])
    yield from table(["Profile", "One GPU alone: multiplies per step (ms)", "This profile (ms, median of GPUs)", "lowest to highest GPU",
                      "of it beside NCCL (ms)", "Calls with no NCCL beside, against one GPU alone (positions)",
                      "Calls beside NCCL, against one GPU alone (positions)", "Same call beside against not beside, inside the run (positions)"], rows)
    yield ""
    yield ("**What hiding costs per step.** The eight-shard step's extra multiply time over one GPU alone, where it sits, and how it "
           "compares with the communication that was hidden (NCCL time during which the GPU also computed, from the breakdown).\n")
    yield from table(["Profile", "Profiled step (ms)", "Exposed communication (ms)", "Hidden communication (ms)", "Extra multiply time (ms)",
                      "in calls with no NCCL beside / partly / beside", "Extra as a share of the hidden time", "as a share of the step"], cost)
    yield ""
    here = [v for label, v in seen.items() if label.startswith("This node") and v["beside_ratio"]]
    ratios = " and ".join(f"{v['beside_ratio']:.2f}" for v in here)
    alone = " and ".join(f"{v['alone_ratio']:.3f}" for v in here)
    yield ("Reading: multiplies with nothing beside them cost about the same in an eight-GPU step as on one GPU alone "
           f"({alone} times on this node), and so do all "
           f"multiplies of eight independent GPUs. Multiplies beside NCCL take {ratios} times as long at 4,096 and 16,384 tokens "
           "per GPU, as in the benchmark. Most of the extra sits in the calls that had communication beside them. Only the "
           "multiplies are compared: the one-GPU step orders its other kernels differently, so attention, normalisation and "
           "the rest have no call-by-call counterpart, and the cost given here is a lower bound on what hiding costs the step.\n")


def render(data: Path = Path("data"), traces: Path = Path("traces")):
    yield "# What hidden communication costs the compute beside it: one node, 8 H100s (generated)\n"
    yield ("`python -m analysis.contend_report > notes/CONTENTION.md`. Session of Dec 25 on one Together node. Predictions and their "
           "scorecard: `notes/PREDICTIONS.md`.\n")
    yield from benchmark(data)
    yield from timed(data)
    if not (traces / "s6-solo-g1-baseline-s1024-t4096").exists():
        traces = data / "calls"
    yield from profiles(data, traces)


if __name__ == "__main__":
    print("\n".join(render()))
