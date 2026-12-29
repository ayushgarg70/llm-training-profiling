"""Plots and table readers for the published lab report."""
from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path
from statistics import mean, median

from . import charts as c

ROOT = Path(__file__).resolve().parents[2]
NOTES, DATA = ROOT / "notes", ROOT / "data"

BREAKDOWN = ["Matrix multiplies", "Attention", "Everything else", "Optimizer", "Communication not hidden", "No kernel running"]
BCLASS = ["c1", "c2", "c3", "c4", "c5", "c6"]
TOK = lambda n: f"{n:,}"


# ---------------------------------------------------------------- reading the notes

def note_tables(name: str) -> list[dict]:
    out, heading, lines = [], "", (NOTES / f"{name}.md").read_text().splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("#"):
            heading = line.lstrip("#").strip()
        if line.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s:|-]+\|$", lines[i + 1]):
            cells = lambda s: [x.strip() for x in s.strip().strip("|").split("|")]
            headers, rows = cells(line), []
            i += 2
            while i < len(lines) and lines[i].startswith("|"):
                rows.append(cells(lines[i]))
                i += 1
            out.append({"heading": heading, "headers": headers, "rows": rows})
            continue
        i += 1
    return out


def tab(name: str, heading: str, n: int = 0):
    found = [t for t in note_tables(name) if heading.lower() in t["heading"].lower()]
    if len(found) <= n:
        raise KeyError(f"{name}.md has no table {n} under a heading containing {heading!r}")
    return found[n]["headers"], found[n]["rows"]


def nums(cell: str) -> list[float]:
    return [float(x.replace(",", "")) for x in re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", cell.replace("−", "-"))]


def first(cell):
    v = nums(cell)
    return v[0] if v else None


def avg(cell):
    v = nums(cell)
    return mean(v) if v else None


def row(rows, key, col=0):
    for r in rows:
        if key in r[col].replace("`", ""):
            return r
    raise KeyError(key)


def runs() -> list[dict]:
    with (DATA / "runs.csv").open(newline="") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------- figures

def kpis():
    all_runs = runs()
    profiles = len(list((DATA / "breakdowns").glob("*.json")))
    _, wide = tab("WIDE", "32 shards, 8 cards", 1)
    return c.tiles([
        (f"{len(all_runs)}", "run records", "timings, controls, repeated runs and loss checks"),
        (f"{profiles}", "profile summaries", "separate profiling runs, usually three steps per rank"),
        ("32", "H100s at most", "four nodes of eight GPUs each"),
        (f"{first(row(wide, '16,384')[2]) / 1e6:.2f} M", "tokens per second", "1B on 32 GPUs at 16,384 tokens per GPU"),
    ])


def ib_cards():
    _, rows = tab("CLUSTER", "InfiniBand calibration")
    groups = [f"{r[0]} card{'s' if r[0] != '1' else ''} per node" for r in rows]
    return c.vbars("ib", "Network bandwidth follows the number of cards", "Bus bandwidth of one collective among 16 GPUs on two nodes, 1 GiB messages, GB/s (Dec 24 cluster)",
                   groups, ["All-gather", "Reduce-scatter"], [[nums(r[1])[1] for r in rows], [nums(r[2])[1] for r in rows]], unit="GB/s", digits=0,
                   note="One card carries 48 GB/s, two 96, four about 190. Eight reach about 315: 6.5 times one card, not 8.")


def memory():
    _, rows = tab("RESULTS", "Memory probes")
    groups = [f"batch {r[1]}" for r in rows]
    return c.vbars("mem", "Peak memory on one H100: predicted against measured", "1B model, sequences of 4,096 tokens, GiB. The six-sequence warm-up did not complete.",
                   groups, ["Predicted peak", "Measured, allocated", "Measured, reserved by the allocator"],
                   [[first(r[2]) for r in rows], [first(r[3]) for r in rows], [first(r[4]) for r in rows]], unit="GiB",
                   refs=[(81559 / 1024, "the card: 79.6 GiB")],
                   note="The prediction said five sequences would not fit (84.9 GiB). They fit at 72.6 GiB allocated, and trained 31% slower than four.")


def ladder():
    _, rows = tab("RESULTS", "What each change added")
    return c.vbars("ladder", "The optimization ladder on one H100", "Tokens per second, 1B model, four sequences of 4,096 tokens. Each bar keeps the changes to its left.",
                   [r[0] for r in rows], ["Tokens per second"], [[first(r[1]) for r in rows]], unit="tok/s", digits=0,
                   note="With rowwise FP8, throughput fell 20.3% from compiled BF16. Dec 28 traced most of that to one uncompiled layer.")


def fp8():
    _, rows = tab("RESULTS", "Separate profiler runs")
    order = [("s1-baseline-flex-b4", "Baseline"), ("s1-fused-flex-b4", "+ fused AdamW"), ("s1-cuda_graphs-flex-b4", "+ CUDA graphs"),
             ("s1-compile-flex-b4", "+ compiled (BF16)"), ("s1-fp8-flex-b4", "+ rowwise FP8")]
    values = []
    for key, _ in order:
        r = row(rows, key)  # Trace, Steps, Total, GEMM, Attention, Optimizer, Copy, Other, Exposed, Idle
        values.append([first(r[3]), first(r[4]), first(r[7]) + first(r[6]), first(r[5]), 0, first(r[9])])
    return c.hstack("fp8", "Where one step's GPU time goes, recipe by recipe", "Milliseconds per step from separate profiled runs (three steps each), one H100",
                    [label for _, label in order], BREAKDOWN, values, classes=BCLASS,
                    note="FP8 halves the matrix multiplies (154 to 84 ms) and more than triples everything else (62 to 218 ms): converting tensors and computing a scale per row. Copies are counted in \"everything else\".")


def fp8_layers():
    _, rows = tab("FP8_CONTROLS", "3. Where the difference comes from")
    return c.hbars("fp8layers", "FP8 by subsets of layers: what each adds to the step", "ms per timed step against compiled BF16 (305.6 ms), one H100, Dec 28. The head is not compiled in any of these.",
                   [(r[0], first(r[1])) for r in rows], unit="ms", digits=1, labelw=420, signed=True,
                   note="Each row is its own recipe, timed three times. The head alone reproduces 60.8 of all-layer FP8's 75.7 ms; the 33 layers torchao's size filter keeps cost more than all 81.")


def fp8_head_steps():
    _, rows = tab("FP8_HEAD", "1. Timed runs")
    # The table's order; differences from the unrounded medians in data/runs.csv, so they agree with the note's own text.
    names = ["compile", "fp8-head", "compile-chead", "fp8-head-chead", "fp8-chead"]
    recorded = {r["run_id"]: float(r["step_ms_median"]) for r in runs()}
    mid = [median(recorded[f"s8-{n}-flex-b4-r{i}"] for i in (1, 2, 3)) for n in names]
    assert all(abs(m - first(r[5])) < 0.06 for m, r in zip(mid, rows)), "the note's table and the rows disagree"
    base = mid[0]                                  # compiled BF16 on this card
    where = lambda r: f"head {'compiled' if r[2] == 'yes' else 'not compiled'}"
    bars = [(f"{r[0]}, {where(r)}", m - base) for r, m in zip(rows[1:5], mid[1:])]
    return c.hbars("fp8headsteps", "One compile call on the head", f"ms per timed step against compiled BF16 on the same card ({base:.1f} ms), middle of three runs, Dec 28. The blocks are compiled in all four.",
                   bars, unit="ms", digits=1, labelw=330, diverging=True,
                   note="The two runs with nothing compiled (343.7 and 715.2 ms) are in the table below; on this scale the second would be a bar five times the width of the chart.")


def fp8_rate():
    _, rows = tab("FP8_HEAD", "2. What the conversions cost")
    return c.hbars("fp8rate", "FP8 conversion time by compiler coverage", "Growth of conversion kernels per billion elements converted, ms, from three profiled steps of each recipe",
                   [(r[0], first(r[6])) for r in rows], unit="ms", digits=1, labelw=330,
                   note="The head converts 4.8 billion elements a step, the 80 block layers 22.9 billion. Uncompiled, either costs 17 to 19 ms per billion; compiled, 2 to 3.5.")


def one_gpu_floor():
    _, tested = tab("RESULTS", "Testing the single-GPU predictions")
    _, repeated = tab("RESULTS", "Repeated configurations")
    _, ref = tab("PREDICTIONS", "Single-GPU controls")
    xs = [512, 1024, 2048, 4096, 8192, 16384]
    measured, original, calibrated = {}, {}, {}
    for r in tested:
        t = int(first(r[0]))
        measured[t], calibrated[t] = first(r[2]), first(r[5])
    for t in (1024, 2048):
        measured[t] = first(row(repeated, f"s1-control-baseline-flex-s1024-t{t}")[2])
    for r in ref:
        original[int(first(r[0]))] = first(r[3])
    return c.lines("floor", "One GPU: the step has a floor the FLOP count does not know about", "Step time in ms against tokens per step, 1B baseline, sequence length 1,024 (512 for the first point)",
                   xs, ["Measured", "Forecast of Dec 20: 30% of peak", "Forecast of Dec 23: floor + measured rate"],
                   [[measured.get(x) for x in xs], [original.get(x) for x in xs], [calibrated.get(x) for x in xs]],
                   xlabel="Tokens per step", dashed=("Forecast of Dec 20: 30% of peak", "Forecast of Dec 23: floor + measured rate"),
                   note="From 512 to 2,048 tokens the step barely moves (107 to 115 ms): something other than the GPU's arithmetic sets it. The second forecast was built from the 1,024 and 2,048 points, so it has no value there.")


def exposure8():
    _, node = tab("NODE", "Communication visible in separate profiles")
    _, commt = tab("NODE_COMM", "Transfer and waiting", 1)
    xs = [1024, 2048, 4096, 8192, 12288, 16384]
    # Exact names: a prefix match on t1024 would not do, and neither would a substring.
    most = [first(next(r for r in node if r[0] == f"s2-always-g8-baseline-s1024-t{x}")[5]) for x in xs]
    least = [first(next(r for r in commt if r[0] == f"s2-always-g8-baseline-s1024-t{x}")[3]) for x in xs]
    mark = math.log2(1397) - 10
    return c.lines("exposure8", "Eight GPUs: how much of the step is communication that compute did not hide", "Share of the step, %, 1B on one node. Each point is one profiled run of three steps.",
                   xs, ["Most exposed GPU (the rule's number)", "With waiting for other GPUs left out"], [most, least], unit="%", digits=2,
                   refs=[(5, "5% line")], xmarks=[(mark, "formula said 1,397")], xlabel="Tokens per GPU", endlabels=False,
                   note="The formula put the crossing at 1,397 tokens per GPU. Measured: between 8,192 and 12,288. Off by a factor of six to nine.")


def anatomy():
    spans, rows, notes = [], [], {}
    table_rows = []
    for r_i, t in enumerate((4096, 16384)):
        doc = json.loads((DATA / "breakdowns" / "comm" / f"s2-always-g8-baseline-s1024-t{t}.json").read_text())
        step = 1
        exposed = lambda rank: sum((k[2] - k[1]) - k[3] for k in rank["steps"][step])
        rank = min(doc["ranks"], key=exposed)
        start = rank["windows"][step][0]
        row_spans = []
        for i, (op, a, b, overlap) in enumerate(rank["steps"][step], 1):
            dur, bare = (b - a) / 1e3, ((b - a) - overlap) / 1e3
            kind = 1 if bare > 0.5 * dur else 0
            name = {"AllGather": "all-gather", "ReduceScatter": "reduce-scatter", "AllReduce": "all-reduce"}.get(op, op)
            row_spans.append(((a - start) / 1e3, (b - start) / 1e3, kind,
                              (f"Collective {i} of {len(rank['steps'][step])}: {name}", f"lasted {dur:.2f} ms", f"{bare:.2f} ms of it with nothing else running")))
            if dur > 2:
                table_rows.append([f"{t:,}", str(i), name, f"{(a - start) / 1e3:.1f}", f"{dur:.2f}", f"{bare:.2f}"])
        big = [s for s in row_spans if s[1] - s[0] > 2 and s[2] == 1]
        notes[r_i] = [((big[0][0] + big[0][1]) / 2, "embedding table gathered"), ((big[-1][0] + big[-1][1]) / 2, "its gradient scattered")] if len(big) >= 2 else []
        spans.append(row_spans)
        rows.append(f"{t:,} tokens per GPU")
    return c.timeline("anatomy", "One training step as the GPU saw its communication", "Every NCCL kernel of one profiled step on one of eight GPUs (the GPU that waited least). 53 collectives per step.",
                      rows, spans, [("Hidden: compute runs beside it", "mute"), ("Exposed: nothing else runs", "c2")], annotations=notes,
                      table=(["Tokens per GPU", "Collective", "Kind", "Starts at (ms)", "Lasts (ms)", "Exposed (ms)"], table_rows),
                      note="At 4,096 tokens the forward pass's per-layer gathers (the run of short bars at the left) are exposed too. At 16,384 only the two ends are. The table lists the collectives longer than 2 ms.")


def ends():
    _, rows = tab("NODE_COMM", "The two collectives with nothing to hide behind")
    xs = [512, 1024, 2048, 4096, 8192, 12288, 16384]
    pick = lambda x: next(r for r in rows if re.fullmatch(rf"s2-always-g8-baseline-s\d+-t{x}", r[0]))
    return c.hstack("ends", "What stays exposed as the batch grows: two collectives", "Exposed communication with waiting left out, ms per step, eight GPUs, by tokens per GPU",
                    [f"{x:,} tokens" for x in xs], ["First gather of the step", "Last scatter of the step", "The other 51 collectives"],
                    [[first(pick(x)[1]), first(pick(x)[2]), first(pick(x)[3])] for x in xs], classes=["c2", "c7", "mute"], digits=2, labelw=130,
                    note="The first gather and the last scatter cost 7.7 to 7.9 ms at every size. They are the embedding table. For those two alone to be under 5%, the step has to last about 155 ms.")


def modes8():
    _, rows = tab("NODE", "Where the time goes at 4,096")
    order = [("s2-replicate-g1-baseline-s1024-t4096", "One GPU alone"), ("s2-replicate-g8-baseline-s1024-t4096", "8 GPUs, replicated (whole model on each)"),
             ("s2-always-g8-baseline-s1024-t4096", "8 GPUs, FSDP"), ("s2-never-g8-baseline-s1024-t4096", "8 GPUs, FSDP, weights kept gathered"),
             ("s2-always-g8-compile-s1024-t4096", "8 GPUs, FSDP, compiled")]
    values = []
    for key, _ in order:
        r = next(x for x in rows if x[0] == key)  # Configuration, Step, Matrix, Attention, Optimizer, Copy, Other, Exposed, Idle
        values.append([first(r[2]), first(r[3]), first(r[6]) + first(r[5]), first(r[4]), first(r[7]), first(r[8])])
    return c.hstack("modes8", "Why eight GPUs are faster per step than one: the optimizer", "GPU time per step in ms at 4,096 tokens per GPU, from profiles (medians over GPUs, so rows are close to but not exactly the step)",
                    [label for _, label in order], BREAKDOWN, values, classes=BCLASS, labelw=270,
                    note="Sharded eight ways, each GPU's optimizer updates an eighth of the parameters: 4.2 ms instead of 33.6. Replicated mode keeps all 33.5 ms on every GPU.")


def one_vs_eight():
    _, rows = tab("NODE_COMM", "Optimizer work per GPU")
    xs = [512, 1024, 2048, 4096, 8192, 12288, 16384]
    pick = lambda x: next(r for r in rows if re.fullmatch(rf"s2-always-g8-baseline-s\d+-t{x}", r[0]))
    return c.lines("one8", "The same work per GPU, alone and as one of eight", "Step time in ms, 1B baseline, unprofiled timing runs",
                   xs, ["One GPU alone", "One of eight GPUs (FSDP)"], [[first(pick(x)[1]) for x in xs], [first(pick(x)[2]) for x in xs]],
                   xlabel="Tokens per GPU", note="Eight-way FSDP is 15 to 33 ms faster per step at every size, although it adds 53 collectives.")


def pinning():
    _, rows = tab("CLUSTER", "Every rank pinned")
    xs = [int(first(r[0])) for r in rows]
    cols = {"One node, Dec 23": 1, "One node, Dec 24, pinned": 3, "16 GPUs, unpinned": 4, "16 GPUs, pinned": 5}
    return c.lines("pinning", "CPU affinity and step time across one and two nodes", "Step time in ms, 1B baseline, by tokens per GPU. Where a cell has several runs the first is drawn.",
                   xs, list(cols), [[first(r[i]) for r in rows] for i in cols.values()], xlabel="Tokens per GPU", height=350, endlabels=False,
                   note="Unpinned, every 16-GPU run at or below 4,096 tokens sat near 138 ms whatever the batch. Pinning each process to its own 16 cores removed that state.")


def cards_step():
    _, base = tab("CLUSTER", "Every rank pinned")
    _, other = tab("CLUSTER", "Every rank pinned", 1)
    cards, sizes = ["8", "4", "2", "1"], ["4,096", "16,384"]
    values = []
    for size in sizes:
        line = [first(next(r for r in base if r[0] == size)[6])]
        for n in cards[1:]:
            line.append(first(next(r for r in other if r[0] == "fsdp" and r[1] == n and r[2] == size)[5]))
        values.append(line)
    return c.vbars("cards_step", "Step time as adapter count decreases", "Milliseconds added to the one-node step, 16 GPUs sharded across two nodes, pinned",
                   [f"{n} card{'s' if n != '1' else ''} per node" for n in cards], [f"{s} tokens per GPU" for s in sizes], values, unit="ms",
                   note="With one card the step is communication-bound at every batch that fits: even 16,384 tokens per GPU lose 16% to the network.")


def cards_exposed():
    _, rows = tab("CLUSTER", "Every rank pinned", 2)
    cards = ["8", "4", "2", "1"]
    pick = lambda n: next(r for r in rows if r[0] == f"s3p-fsdp-n2g16-c{n}-baseline-s1024-t16384")
    return c.vbars("cards_exposed", "Exposed communication against bandwidth: forecast and measurement", "Most exposed GPU, % of the step, 16 GPUs at 16,384 tokens per GPU, pinned",
                   [f"{n} card{'s' if n != '1' else ''} per node" for n in cards], ["Forecast, frozen before the runs", "Measured"],
                   [[first(pick(n)[8]) for n in cards], [first(pick(n)[3]) for n in cards]], unit="%", refs=[(5, "5% line")],
                   note="The forecast is low by a point or two everywhere and right about the shape: exposed time follows 1 / bandwidth.")


def scale32():
    _, rows = tab("WIDE", "32 shards, 8 cards")
    return c.vbars("scale32", "8, 16 and 32 GPUs: the step barely moves", "Step time in ms, 1B baseline, all three on the four-node cluster of Dec 25, 8 cards per node, pinned",
                   [f"{r[0]} tokens per GPU" for r in rows], ["8 GPUs, one node", "16 GPUs, two nodes", "32 GPUs, four nodes"],
                   [[avg(r[1]) for r in rows], [avg(r[2]) for r in rows], [avg(r[4]) for r in rows]], unit="ms",
                   note="At 16,384 tokens per GPU four times the GPUs cost 2.2% more time per step.")


def exposed32():
    _, rows = tab("WIDE", "32 shards, 8 cards", 2)
    return c.vbars("exposed32", "32 GPUs: the forecast of exposed communication was too pessimistic", "Most exposed GPU, % of the profiled step, 1B, 8 cards per node",
                   [f"{r[0]} tokens per GPU" for r in rows], ["Forecast for 32 GPUs (frozen)", "Measured, 32 GPUs", "Measured, 16 GPUs, same cluster"],
                   [[nums(r[8])[2] for r in rows], [first(r[5]) for r in rows], [nums(r[2])[2] for r in rows]], unit="%", refs=[(5, "5% line")],
                   note="The forecast multiplied Dec 24's 16-GPU exposure by 1.34. Both factors were wrong: the baseline was inflated by one lagging process, and the two collectives that stay exposed do not slow down with more GPUs.")


def _signed(cell):
    return first(cell)


def errors4():
    out = [("32 shards, 8 cards per node", None)]
    _, rows = tab("WIDE", "32 shards, 8 cards")
    out += [(f"{r[0]} tokens per GPU", _signed(r[7])) for r in rows]
    _, rows = tab("WIDE", "32 shards, 8 cards", 3)
    out += [(f"{r[0]} tokens per GPU", _signed(r[5])) for r in rows]
    out.append(("32 shards, one card per node", None))
    _, rows = tab("WIDE", "one card per node")
    out += [(f"{r[0]} tokens per GPU", _signed(r[5])) for r in rows]
    out.append(("Four replicas of 8 shards", None))
    _, rows = tab("WIDE", "Replicas")
    out += [(f"{r[0]} tokens, {r[1]} card{'s' if r[1] != '1' else ''}", _signed(r[7])) for r in rows]
    out.append(("The 8B on 32 GPUs", None))
    _, rows = tab("WIDE", "The 8B on 32 GPUs")
    out += [(r[0], _signed(r[5])) for r in rows]
    return c.hbars("err4", "32 GPUs · Step error against the initial four-node forecast", "Percent. Left of zero: faster than forecast. Right: slower.",
                   out, diverging=True, labelw=300,
                   note="Within 1.5% wherever bandwidth sets the answer (one card, the 8B). The forecast was too pessimistic by up to 14% at small batches on 8 cards, and too optimistic by 13% for replicas on one card.")


def errors5():
    out = [("The 8B in five layouts (16 GPUs)", None)]
    _, rows = tab("LAYOUTS", "The 8B on 16 GPUs")
    out += [(r[0], _signed(r[3])) for r in rows]
    text_ = (NOTES / "LAYOUTS.md").read_text()
    m = re.search(r"\*\*One network card per node, 16 shards:\*\* ([\d,.]+) ms a step.*?forecast about ([\d,.]+) ms", text_)
    if m:
        a, b = (float(x.replace(",", "")) for x in m.groups())
        out.append(("16 shards, one card per node", (a / b - 1) * 100))
    out.append(("Pipelines of the 8B (stages × micro-batches)", None))
    _, rows = tab("LAYOUTS", "Pipelines of the 8B")
    out += [(r[0].replace("x", "×"), _signed(r[3])) for r in rows]
    out.append(("Sequence length, 1B, 16,384 tokens per GPU", None))
    _, rows = tab("LAYOUTS", "Sequence length")
    out += [(f"length {r[0]}", (first(r[1]) / first(r[2]) - 1) * 100) for r in rows]
    _, rows = tab("LAYOUTS", "full activation checkpointing")
    out += [(f"length {r[0]}, full checkpointing", (first(r[1]) / first(r[2]) - 1) * 100) for r in rows]
    return c.hbars("err5", "The 8B, pipelines and sequence length: measured step against the frozen forecast", "Percent. Left of zero: faster than forecast. Right: slower.",
                   out, diverging=True, labelw=300,
                   note="Almost everything came in faster than forecast. Only tensor parallelism across 4 or 8 GPUs was slower. The sequence-length error grows with length because the forecast drew a straight line through zero.")


def layouts8b():
    _, rows = tab("LAYOUTS", "Where the step goes")
    _, steps = tab("LAYOUTS", "The 8B on 16 GPUs")
    values = [[first(r[1]), first(r[2]), first(r[3]), first(r[6]), first(r[8]), first(r[12])] for r in rows]
    marks = {i: (first(next(s for s in steps if s[0] == r[0])[2]), "Forecast step") for i, r in enumerate(rows)}
    return c.hstack("layouts8b", "The 8B on 16 GPUs: where each layout's step goes", "Milliseconds per step, mean over the 16 GPUs, from profiles. The dashed tick is the forecast step.",
                    [r[0] for r in rows], BREAKDOWN, values, classes=BCLASS, labelw=215, marks=marks, digits=0,
                    note="GPU work is nearly the same in every layout. What differs is communication with nothing running beside it: 21 ms with 16 shards, 205 ms with 8-way tensor parallelism.")


def pipes():
    _, rows = tab("LAYOUTS", "Pipelines of the 8B")
    return c.vbars("pipes", "Pipeline throughput and predicted utilization", "Throughput per GPU relative to the 16-shard run (1.0 = no pipeline). Stages × micro-batches.",
                   [r[0].replace("x", "×") for r in rows], ["Textbook: m / (m + p − 1)", "Forecast", "Measured"],
                   [[first(r[6]) for r in rows], [first(r[5]) for r in rows], [first(r[4]) for r in rows]], unit="", digits=2, ymax=1.0,
                   note="Measured is 3 to 7 points above the textbook. In the 16-shard reference, matrix calls overlapped more communication and took longer.")


def seqlen():
    _, rows = tab("LAYOUTS", "Sequence length")
    xs = [int(first(r[0])) for r in rows]
    return c.lines("seqlen", "Longer sequences, same tokens: attention grows less than in proportion", "Step time in ms, 1B on one node, 16,384 tokens per GPU cut into sequences of each length",
                   xs, ["Measured", "Forecast"], [[first(r[1]) for r in rows], [first(r[2]) for r in rows]], dashed=("Forecast",), numeric=True,
                   xlabel="Sequence length (tokens)", ymin=None,
                   note="Memory did not move with length (48.0 GiB at every point), as forecast.")


def attention_kernels():
    _, rows = tab("QUESTIONS", "Attention's kernel time")
    xs = [1024, 2048, 4096, 8192, 16384]
    back = [first(x) for x in next(r for r in rows if r[0].endswith("flex_attention_backward") and "tem" in r[0])[2:7]]
    fwd = [first(x) for x in next(r for r in rows if r[0] == "triton_tem_fused_flex_attention")[2:7]]
    prop = [back[0] * x / 1024 for x in xs]
    return c.lines("attn", "Attention's kernels have a part that does not grow with length", "Microseconds per call (16 calls a step), by sequence length, at a fixed 16,384 tokens per GPU",
                   xs, ["Backward kernel", "Forward kernel", "Backward, if it were proportional to length"], [back, fwd, prop], unit="µs", digits=0,
                   dashed=("Backward, if it were proportional to length",), numeric=True, xlabel="Sequence length (tokens)", classes=["c1", "c2", "mute"],
                   note="Sixteen times the length costs about ten times the time. The dashed line is arithmetic from the 1,024 point, not a measurement.")


def hidden32():
    _, rows = tab("QUESTIONS", "Where the extra collective time")
    eight = [r for r in rows if r[0] == "8"]
    sizes = ["4,096", "8,192", "16,384"]
    get = lambda size, layout, col: first(next(r for r in eight if r[1] == size and r[2] == layout)[col])
    groups = [f"{s} tokens" for s in sizes]
    series = ["16 GPUs", "32 GPUs"]
    top = max(get(s, "32 shards", 4) for s in sizes) * 1.1
    c.W = 440  # two charts side by side: draw each at half width so the text keeps its size
    a = c.vbars("hidden32a", "NCCL time that runs beside compute", "ms per step, mean over GPUs", groups, series,
                [[get(s, "16 shards", 4) for s in sizes], [get(s, "32 shards", 4) for s in sizes]], ymax=top, height=280)
    b = c.vbars("hidden32b", "Exposed communication, waiting left out", "ms per step (least-exposed sum), same scale", groups, series,
                [[get(s, "16 shards", 6) for s in sizes], [get(s, "32 shards", 6) for s in sizes]], ymax=top, height=280)
    c.W = 760
    return f'<div class="two">{a}{b}</div>'


def slowdown():
    _, rows = tab("QUESTIONS", "Why pipelines beat", 1)
    return c.hbars("slowdown", "The same matrix multiply, alone and with communication beside it", "How many times longer the same call takes when an NCCL kernel shares the GPU with it",
                   [(r[0], first(r[5])) for r in rows], unit="×", digits=2, labelw=330, ref=(1.0, "1.0 = no slowdown"),
                   note="Only call positions seen both ways are compared (32 to 76 of the 243 or 483 multiplies in a step), three profiled steps on eight GPUs per profile.")


def contend():
    _, rows = tab("CONTENTION", "1. The benchmark", 0)
    bars = []
    for r in rows:
        bars += [(r[0], None), ("This GPU by itself, the other seven idle", first(r[2])), ("Neighbours all-gathering, this GPU not", first(r[3])),
                 ("Beside all-gathers on this GPU", first(r[4])), ("Beside reduce-scatters on this GPU", first(r[6])), ("Beside plain copies on this GPU", first(r[7]))]
    return c.hbars("contend", "A block's multiplies, timed with something beside them", "Time against the same multiplies with nothing beside them, all eight GPUs at once. No profiler.",
                   bars, unit="×", digits=2, labelw=330, ref=(1.0, "1.0 = alone"),
                   note="84 multiplies per burst on the shapes of a real step, 12 repetitions on 8 GPUs, every GPU idle for 200 ms before each. The first two bars of each group are controls.")


def solo8():
    _, rows = tab("CONTENTION", "2. Timed training", 0)
    groups = [f"{r[0]} tokens" + (f", run {r[1]}" if sum(x[0] == r[0] for x in rows) > 1 else "") for r in rows]
    return c.vbars("solo8", "A GPU with seven busy neighbours trains as fast as one alone", "Timed step in ms, no profiler, no communication in either case",
                   groups, ["One GPU alone", "Eight independent GPUs at once (median)"], [[first(r[2]) for r in rows], [first(r[3]) for r in rows]],
                   note="Independent runs are separate one-GPU processes started together on one node. 60 timed steps each.")


def hiding_cost():
    _, rows = tab("CONTENTION", "3. Profiles", 1)
    groups = [r[0].replace(": eight shards", "") for r in rows]
    return c.vbars("hidingcost", "What hiding costs", "ms per step in an eight-shard step of the 1B",
                   groups, ["Communication hidden behind compute", "Extra time in the multiplies, against one GPU alone"],
                   [[first(r[3]) for r in rows], [first(r[4]) for r in rows]],
                   note="Extra time: the step's matrix multiplies against the same 243 calls on one GPU training alone on the same machine. Only multiplies can be compared this way, so it is a lower bound.")


def levels():
    wanted = [("s3p-fsdp-n2g16-c8-baseline-s1024-t1024-r1", "1,024 tokens · 16 GPUs · Dec 24"), ("s3p-fsdp-n2g16-c8-baseline-s1024-t1024-r2", "1,024 tokens · 16 GPUs · Dec 25"),
              ("s4-fsdp-n4g32-c8-baseline-s1024-t1024-r1", "1,024 tokens · 32 GPUs · run 1"), ("s4-fsdp-n4g32-c8-baseline-s1024-t1024-r2", "1,024 tokens · 32 GPUs · run 2"),
              ("s3p-fsdp-n2g16-c8-baseline-s1024-t2048-r1", "2,048 tokens · 16 GPUs · Dec 24"), ("s3p-fsdp-n2g16-c8-baseline-s1024-t2048-r2", "2,048 tokens · 16 GPUs · Dec 25"),
              ("s4-fsdp-n4g32-c8-baseline-s1024-t2048-r1", "2,048 tokens · 32 GPUs · run 1"), ("s4-fsdp-n4g32-c8-baseline-s1024-t2048-r2", "2,048 tokens · 32 GPUs · run 2"),
              ("s3p-node-n1g8-c8-baseline-s1024-t2048-r1", "2,048 tokens · 8 GPUs · Dec 24"),
              ("s3p-fsdp-n2g16-c8-baseline-s1024-t4096-r1", "4,096 tokens · 16 GPUs · Dec 24"), ("s4-fsdp-n4g32-c8-baseline-s1024-t4096-r1", "4,096 tokens · 32 GPUs · run 1")]
    rows, values, info = [], [], []
    retained = json.loads((DATA / "step_times.json").read_text())
    for run, label in wanted:
        steps = retained[run]
        rows.append(label)
        values.append(steps)
        info.append((f"median {median(steps):.1f} ms over {len(steps)} steps", f"{sum(s < 96 for s in steps) / len(steps):.0%} of steps under 96 ms"))
    cut = 150
    beyond = [v for row_ in values for v in row_ if v > cut]
    more = f" {len(beyond)} step{'s' if len(beyond) != 1 else ''} above {cut} ms (the longest {max(beyond):.0f} ms) {'are' if len(beyond) != 1 else 'is'} not drawn." if beyond else ""
    return c.strip("levels", "Small batches: the step has two levels", "Rank 0, 60 retained steps per run, ms. Pinned, 8 cards per node. The CSV combines ranks at each step.", rows, values,
                   refs=[(96, "96 ms")], summary=info, xmax=cut,
                   note="At 1,024 and 2,048 tokens per GPU a run sits a little above 90 ms or near 100 ms, whatever the cluster or GPU count. At 4,096 there is one level." + more)


def laggard():
    out = []
    c.W = 440
    for run, label in (("s3p-fsdp-n2g16-c8-baseline-s1024-t4096", "Dec 24 cluster"), ("s4-pair-n2g16-c8-baseline-s1024-t4096", "Dec 25 cluster")):
        ranks = [r["mean"] for r in json.loads((DATA / "breakdowns" / f"{run}.json").read_text())["ranks"]]
        out.append(c.hstack(f"laggard-{run[:3]}{len(out)}", f"16 GPUs, 4,096 tokens per GPU: {label}", "ms per profiled step on each GPU",
                            [f"GPU {i}" for i in range(len(ranks))], ["Communication not hidden", "No kernel running"],
                            [[r["exposed_comm_ms"], r["idle_ms"]] for r in ranks], classes=["c5", "c6"], labelw=60))
    c.W = 760
    return f'<div class="two">{"".join(out)}</div>'


def replicas():
    _, wide = tab("WIDE", "32 shards, 8 cards")
    _, rep = tab("WIDE", "Replicas")
    _, pinned = tab("CLUSTER", "Every rank pinned", 1)
    sizes = ["4,096", "8,192", "16,384"]
    w = lambda s: next(r for r in wide if r[0] == s)
    two = lambda s: first(next(r for r in pinned if r[0] == "hsdp" and r[1] == "8" and r[2] == s)[5])
    four = lambda s: first(next(r for r in rep if r[0] == s and r[1] == "8")[9])
    return c.vbars("replicas", "Full sharding and one replica per node at full bandwidth", "Milliseconds added to the one-node step, 1B, 8 cards per node, pinned",
                   [f"{s} tokens per GPU" for s in sizes], ["16 shards", "32 shards", "2 replicas of 8 shards", "4 replicas of 8 shards"],
                   [[avg(w(s)[2]) - avg(w(s)[1]) for s in sizes], [avg(w(s)[4]) - avg(w(s)[1]) for s in sizes], [two(s) for s in sizes], [four(s) for s in sizes]],
                   unit="ms", note="Replicas pay for a gradient all-reduce between nodes for every layer. On one card per node the order flipped on 16 GPUs but not on 32.")


def runs_table():
    cols = [("run_id", "Run"), ("date", "Date"), ("experiment", "Exp."), ("model", "Model"), ("gpus", "GPUs"), ("seq_len", "Seq"),
            ("tokens_per_gpu_per_microstep", "Tokens/GPU"), ("step_ms_median", "Step ms"), ("step_ms_p10", "p10"), ("step_ms_p90", "p90"),
            ("tokens_per_s_per_gpu", "Tok/s/GPU"), ("mfu_bf16", "MFU"), ("peak_mem_alloc_gb", "Peak GiB"), ("final_loss", "Final loss")]
    def cell(key, v):
        if v in ("", None):
            return ""
        try:
            x = float(v)
        except ValueError:
            return c.esc(v)
        if key == "mfu_bf16":
            return f"{x:.1%}" if x <= 1.5 else f"{x:.1f}%"
        if key in ("step_ms_median", "step_ms_p10", "step_ms_p90", "peak_mem_alloc_gb"):
            return f"{x:,.1f}"
        if key == "final_loss":
            return f"{x:.5f}"
        if key in ("tokens_per_s_per_gpu", "tokens_per_gpu_per_microstep", "gpus", "seq_len"):
            return f"{x:,.0f}"
        return c.esc(v)
    all_runs = runs()
    head = "".join(f"<th>{label}</th>" for _, label in cols)
    body = "".join("<tr>" + "".join(f"<td>{cell(k, r.get(k, ''))}</td>" for k, _ in cols) + "</tr>" for r in all_runs)
    return (f'<p><input id="runfilter" class="filter" placeholder="Filter: e.g. s4 fsdp t16384, or T7" aria-label="Filter runs"> '
            f'<span id="runcount" class="small">{len(all_runs)} runs</span></p>'
            f'<div class="tablewrap" style="max-height:560px;overflow-y:auto"><table class="runs"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>')


FIGURES = {f.__name__: f for f in (kpis, ib_cards, memory, ladder, fp8, one_gpu_floor, exposure8, anatomy, ends, modes8, one_vs_eight, pinning,
                                   cards_step, cards_exposed, scale32, exposed32, errors4, errors5, layouts8b, pipes, seqlen, attention_kernels,
                                   hidden32, slowdown, contend, solo8, hiding_cost, levels, laggard, replicas, runs_table,
                                   fp8_layers, fp8_head_steps, fp8_rate)}
