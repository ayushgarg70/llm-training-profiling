"""Generate notes/QUESTIONS.md: the questions the sessions left open, answered from files already on disk.

    python -m analysis.open_questions > notes/QUESTIONS.md

No new run. Inputs: data/breakdowns (profiles), data/breakdowns/comm (every collective of every profiled step,
written by analysis.node_comm.extract), outputs/timing (per-step times of the timed runs), traces/ (only for
the attention kernels by name) and data/ib_s4 (collectives timed alone).

1. Why did a third more collective time among 32 GPUs not show up as exposed communication?
2. Why do profiles of the same layout show different exposed time on different clusters?
3. Why does the step at 1,024 and 2,048 tokens per GPU come out 8 to 10 ms apart between runs?
4. Why does a pipeline stage do less GPU work per micro-batch than its share of the unpipelined step?
5. Why is attention's kernel time not proportional to sequence length?
"""
from __future__ import annotations

import csv
import glob
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from analysis.node_comm import summarize
from analysis.pilot_report import table

WORK = ("matmul_ms", "attention_ms", "other_ms", "memcpy_ms")
SIZES = (4096, 8192, 16384)
PER_NODE = 8


def ranks_of(data: Path, pattern: str) -> list[dict] | None:
    found = glob.glob(str(data / "breakdowns" / f"{pattern}.json"))
    if len(found) != 1:
        return None
    return [r["mean"] for r in json.loads(Path(found[0]).read_text())["ranks"]]


def comm(data: Path, run: str) -> dict | None:
    """Per-collective summary of one profile; ranks of one node share a clock, all ranks gather together."""
    path = data / "breakdowns" / "comm" / f"{run}.json"
    if not path.exists():
        return None
    doc = json.loads(path.read_text())
    n = len(doc["ranks"])
    clocks = [list(range(i, i + PER_NODE)) for i in range(0, n, PER_NODE)]
    return summarize(doc, [list(range(n))], clocks)


def shards(data: Path):
    yield "## 1. Where the extra collective time among 32 GPUs went\n"
    yield ("Timed alone, a step's collectives take 1.32 times as long among 32 GPUs as among 16 on the same machines, and the forecast "
           "assumed exposed communication would grow by that factor. Profiles of 16 shards and 32 shards follow: with 8 cards both are "
           "from the four-node cluster (16 shards on its first two nodes); with one card the 16-shard profile is from the two-node "
           "cluster of the morning of Dec 25. \"Floor\" adds up, collective by collective, the shortest duration on any GPU: the closest "
           "view of the transfer itself. \"Overlapped\" is NCCL kernel time with a compute kernel running beside it, \"exposed\" "
           "without one. \"Least-exposed sum\" takes, for each collective, the smallest exposed part on any GPU, which leaves out "
           "time spent waiting for a GPU that is behind.\n")
    rows, seen = [], {}
    cases = [(8, t) for t in SIZES] + [(1, t) for t in SIZES[1:]]
    for cards, t in cases:
        pair = f"s4-pair-n2g16-c8-baseline-s1024-t{t}" if cards == 8 else f"s3p-fsdp-n2g16-c1-baseline-s1024-t{t}"
        for label, run in (("16 shards", pair), ("32 shards", f"s4-fsdp-n4g32-c{cards}-baseline-s1024-t{t}")):
            p, c = ranks_of(data, run), comm(data, run)
            if p is None or c is None:
                continue
            seen[(cards, t, label)] = (c, p)
            rows.append([str(cards), f"{t:,}", label, f"{c['floor_ms']:.1f}", f"{mean(r['overlapped_comm_ms'] for r in p):.1f}",
                         f"{mean(r['exposed_comm_ms'] for r in p):.1f}", f"{c['exposed_floor_ms']:.1f}",
                         f"{c['exposed_first_gather_ms'] + c['exposed_last_scatter_ms']:.1f}", f"{mean(r['matmul_ms'] for r in p):.1f}",
                         f"{mean(r['step_ms'] for r in p):.1f}"])
    yield from table(["Cards per node", "Tokens per GPU", "Layout", "Floor of all collectives (ms)", "Overlapped, mean over GPUs (ms)",
                      "Exposed, mean over GPUs (ms)", "Exposed, least-exposed sum (ms)", "of which first gather + last scatter (ms)",
                      "Matrix multiplies (ms)", "Profiled step (ms)"], rows)
    yield ""
    pairs = [(cards, t, seen[(cards, t, "16 shards")], seen[(cards, t, "32 shards")]) for cards, t in cases
             if (cards, t, "16 shards") in seen and (cards, t, "32 shards") in seen]
    ends = lambda c: c["exposed_first_gather_ms"] + c["exposed_last_scatter_ms"]
    wide = [(b[0]["floor_ms"] - a[0]["floor_ms"], mean(r["overlapped_comm_ms"] for r in b[1]) - mean(r["overlapped_comm_ms"] for r in a[1]),
             b[0]["exposed_floor_ms"] - a[0]["exposed_floor_ms"], ends(b[0]) / ends(a[0])) for cards, t, a, b in pairs if cards == 8]
    one = [ends(b[0]) / ends(a[0]) for cards, t, a, b in pairs if cards == 1]
    big = [(ends(a[0]) / a[0]["exposed_floor_ms"]) for cards, t, a, b in pairs if cards == 8 and t >= 8192]
    if wide and one and big:
        yield (f"Reading: with 8 cards the transfers take {min(w[0] for w in wide):.1f} to {max(w[0] for w in wide):.1f} ms longer per step "
               f"among 32 GPUs, and the time NCCL runs beside compute grows by {min(w[1] for w in wide):.1f} to {max(w[1] for w in wide):.1f} "
               f"ms: the added time went behind compute. Exposed time with waiting left out moved by {min(w[2] for w in wide):+.1f} to "
               f"{max(w[2] for w in wide):+.1f} ms. From 8,192 tokens up, {min(big):.0%} to {max(big):.0%} of that exposed time on 16 GPUs is "
               "two collectives, the first gather and the last scatter of the step (the embedding table), and among 32 GPUs those two take "
               f"{min(w[3] for w in wide):.2f} to {max(w[3] for w in wide):.2f} times what they take among 16 ({min(one):.2f} to "
               f"{max(one):.2f} times with one card). They are the largest messages of the step, so bandwidth sets their duration, and the "
               "bandwidth-bound part of a ring grows by (31/32) / (15/16) = 1.03 from 16 to 32 GPUs. What does get slower with more GPUs is "
               "the fixed cost per collective, which dominates the small per-layer messages, and those run beside compute. The forecast "
               "took one factor for all collectives together (1.32, mostly the small ones' fixed cost) and applied it to exposed time, "
               "which is mostly the two large ones. Taking cards away slows every message by the same factor, the two large ones "
               "included, which is why the rule fitted there.\n")


def clusters(data: Path):
    yield "## 2. Why profiles of the same layout disagree between clusters\n"
    yield ("16 shards on two nodes, pinned, profiled on the Dec 24 cluster and on the first two nodes of the four-node cluster, next "
           "to 32 shards on the latter. \"Idle\" is time in the step with no kernel at all on that GPU.\n")
    rows = []
    for t in SIZES:
        for label, run in (("16 shards, Dec 24 cluster", f"s3p-fsdp-n2g16-c8-baseline-s1024-t{t}"), ("16 shards, four-node cluster", f"s4-pair-n2g16-c8-baseline-s1024-t{t}"),
                           ("32 shards, four-node cluster", f"s4-fsdp-n4g32-c8-baseline-s1024-t{t}")):
            p = ranks_of(data, run)
            if p is None:
                continue
            idle, exposed = [r["idle_ms"] for r in p], [r["exposed_comm_ms"] for r in p]
            rows.append([f"{t:,}", label, f"{mean(r['step_ms'] for r in p):.1f}", f"{min(exposed):.1f}", f"{median(exposed):.1f}", f"{max(exposed):.1f}",
                         f"{median(idle):.1f}", f"{max(idle):.1f}"])
    yield from table(["Tokens per GPU", "Profile", "Profiled step (ms)", "Exposed: least exposed GPU", "Median GPU", "Most exposed GPU",
                      "Idle: median GPU", "Idle: the GPU that idles most"], rows)
    yield ""
    yield ("Reading: the GPU that idles most is the one whose process fell behind; the others wait for it inside NCCL kernels, and the "
           "breakdown counts that waiting as exposed communication. How far one process falls behind differs from profile to profile, and "
           "it was furthest behind in the Dec 24 profiles. The least exposed GPU is the one that waits least, and its exposure is the "
           "same on both clusters and for both GPU counts at 4,096 and 16,384 tokens. So the control that \"failed\" on Dec 25 was "
           "comparing how unlucky two profiles were, not two clusters. This limit was written down on Dec 24 (REPORT.md: below 16,384 "
           "tokens the profiles cannot be read as communication cost) and the 32-GPU forecast used those profiles anyway. The exposure "
           "figure to quote below 16,384 tokens is the least-exposed one.\n")


def levels(data: Path, timing: Path):
    yield "## 3. The two levels of the step at small token counts\n"
    if not timing.exists():
        yield "outputs/timing is not on this machine: section skipped.\n"
        return
    with (data / "runs.csv").open(newline="") as f:
        runs = [r for r in csv.DictReader(f) if r["run_id"].startswith(("s3p-", "s4-")) and not r["final_loss"] and r["model"] == "1B"
                and "-c8-" in r["run_id"] and int(r["tokens_per_gpu_per_microstep"]) <= 2048]
    rows = []
    for r in sorted(runs, key=lambda r: (int(r["tokens_per_gpu_per_microstep"]), int(r["gpus"]), r["run_id"])):
        doc = json.loads((timing / f"{r['run_id']}_rank0.json").read_text())
        steps = doc["step_ms"][20:]
        low = sum(s < 96 for s in steps) / len(steps)
        high = sum(96 <= s < 112 for s in steps) / len(steps)
        rows.append([r["run_id"], r["gpus"], f"{median(steps):.1f}", f"{low:.0%}", f"{high:.0%}", f"{max(0.0, 1 - low - high):.0%}",
                     f"{max(doc['data_wait_ms']):.1f}"])
    yield ("Every pinned timed run of the 1B at 2,048 tokens per GPU or fewer, 8 cards. Shares are of the 60 retained steps on rank 0: "
           "below 96 ms, 96 to 112 ms, and above.\n")
    yield from table(["Run", "GPUs", "Median step (ms)", "Steps below 96 ms", "96 to 112 ms", "Above 112 ms", "Longest wait for data (ms)"], rows)
    yield ""
    yield ("Reading: where the GPU is not the limit the step sits on one of two levels, one a little above 90 ms and one near 100 ms, and a run "
           "mostly keeps the level it starts on; a few switch. Both levels appear on one node, on 16 GPUs and on 32, and on every "
           "cluster, so the 10% difference between the two 16-GPU clusters at these sizes and the gap between the two 32-GPU runs at "
           "1,024 tokens are the same thing, not a property of a cluster or of the GPU count. The steps above 112 ms come in bursts of consecutive steps. "
           "The data loader is not the cause (it never waits a millisecond). What sets the level is "
           "not visible in timing files: it needs a profile of both states.\n")


def pipelines(data: Path, traces: Path):
    yield "## 4. Why pipelines beat the bubble formula: the unpipelined step's compute is slower\n"
    yield ("The 8B, one 4,096-token sequence per GPU. GPU work for one sequence through the whole model, by kind of kernel. For a "
           "pipeline it is the sum over stages of a stage's work per micro-batch. \"Overlapped\" is NCCL kernel time that runs beside "
           "compute, per sequence.\n")
    rows = []
    for label, pattern in (("16 shards", "s5-fsdp-n2g16-c8-8b-*"), ("2 replicas of 8 shards", "s5-hsdp-n2g16-c8-8b-*"), ("32 shards", "s4-fsdp-n4g32-c8-8b-*"),
                           ("4 replicas of 8 shards", "s4-hsdp-n4g32-c8-8b-*")):
        p = ranks_of(data, pattern)
        if p:
            parts = {k: mean(r[k] for r in p) for k in WORK}
            rows.append([label, f"{parts['matmul_ms']:.1f}", f"{parts['attention_ms']:.1f}", f"{parts['other_ms']:.1f}", f"{sum(parts.values()):.1f}",
                         f"{mean(r['overlapped_comm_ms'] for r in p):.1f}"])
    for name, stages, m in (("pp2m2", 2, 2), ("pp2m4", 2, 4), ("pp2m8", 2, 8), ("pp4m4", 4, 4), ("pp4m8", 4, 8)):
        p = ranks_of(data, f"s5-{name}-*")
        if p:
            per = len(p) // stages
            part = lambda k: sum(mean(r[k] for r in p[s * per:(s + 1) * per]) / m for s in range(stages))
            rows.append([f"Pipeline, {stages} stages, {m} micro-batches", f"{part('matmul_ms'):.1f}", f"{part('attention_ms'):.1f}", f"{part('other_ms'):.1f}",
                         f"{sum(part(k) for k in WORK):.1f}", f"{part('overlapped_comm_ms'):.1f}"])
    yield from table(["Layout", "Matrix multiplies (ms)", "Attention (ms)", "Everything else (ms)", "All GPU work (ms)", "Overlapped communication (ms)"], rows)
    yield ""
    pipe = [float(r[1]) for r in rows if r[0].startswith("Pipeline")]
    flat = [float(r[1]) for r in rows if not r[0].startswith("Pipeline")]
    pipe_over = [float(r[5]) for r in rows if r[0].startswith("Pipeline")]
    flat_over = [float(r[5]) for r in rows if not r[0].startswith("Pipeline")]
    yield (f"Reading: the same matrix multiplies take {min(pipe):.0f} to {max(pipe):.0f} ms in a pipeline and {min(flat):.0f} to "
           f"{max(flat):.0f} ms in the sharded layouts. What differs is how long NCCL kernels run beside compute: {min(pipe_over):.0f} to "
           f"{max(pipe_over):.0f} ms per sequence in a pipeline, whose stages share weights inside one node, and {min(flat_over):.0f} to "
           f"{max(flat_over):.0f} ms when 16 or 32 GPUs share them across nodes.\n")
    yield from contention(traces)
    yield from against_one_gpu(traces)


def calls(trace: Path) -> list[tuple]:
    """Every matrix-multiply kernel of the profiled steps: (position in its step, name, duration, share overlapped by NCCL)."""
    import bisect

    from analysis.breakdown import align_single_gpu, classify, load, union
    kernels, steps, _, launches = load(trace)
    kernels, windows, _ = align_single_gpu(kernels, steps, launches)
    nccl = union([k["window"] for k in kernels if classify(k["name"]) == "communication"])
    starts = [c[0] for c in nccl]
    out = []
    for w in windows:
        mm = sorted((k["window"] + (k["name"],) for k in kernels if classify(k["name"]) == "matmul" and w[0] <= k["window"][0] < w[1]))
        for i, (start, end, name) in enumerate(mm):
            j, covered = max(0, bisect.bisect_left(starts, start) - 1), 0.0
            while j < len(nccl) and nccl[j][0] < end:
                covered += max(0.0, min(end, nccl[j][1]) - max(start, nccl[j][0]))
                j += 1
            if end > start:
                out.append((i, name, end - start, covered / (end - start)))
    return out


def contention(traces: Path):
    yield ("**The same call, with and without communication beside it.** A step makes the same matrix-multiply calls in the same order "
           "on every GPU and in every profiled step, so the n-th call is the same operation on the same shapes each time. Whether an "
           "NCCL kernel happens to run beside it varies between GPUs and steps. For every call position that was seen at least three "
           "times fully beside an NCCL kernel (over 80% of its duration) and at least three times alone (under 20%), the table compares "
           "the two medians. Eight GPUs per profile (every second or fourth rank), three steps each.\n")
    rows = []
    for label, run, ranks in (("8B, 16 shards", "s5-fsdp-n2g16-c8-8b-s4096-t4096", range(0, 16, 2)),
                              ("8B, 32 shards", "s4-fsdp-n4g32-c8-8b-s4096-t4096", range(0, 32, 4)),
                              ("1B, 16 shards, 16,384 tokens per GPU", "s4-pair-n2g16-c8-baseline-s1024-t16384", range(0, 16, 2)),
                              ("1B, 32 shards, 16,384 tokens per GPU", "s4-fsdp-n4g32-c8-baseline-s1024-t16384", range(0, 32, 4)),
                              ("1B, 8 shards on one node, 16,384 tokens per GPU", "s5-node-n1g8-c8-baseline-s1024-t16384", range(8))):
        folder = traces / run / "iteration_35"
        if not folder.exists():
            continue
        beside, alone = defaultdict(list), defaultdict(list)
        for rank in ranks:
            for position, name, duration, share in calls(folder / f"rank{rank}_trace.json.gz"):
                if share > 0.8:
                    beside[(position, name)].append(duration)
                elif share < 0.2:
                    alone[(position, name)].append(duration)
        both = [k for k in beside if len(beside[k]) >= 3 and len(alone[k]) >= 3]
        if not both:
            continue
        ratios = sorted(median(beside[k]) / median(alone[k]) for k in both)
        with_, without = sum(median(beside[k]) for k in both) / 1e3, sum(median(alone[k]) for k in both) / 1e3
        always = sum(median(beside[k]) for k in beside if len(beside[k]) >= 3 and len(alone[k]) < 3) / 1e3
        rows.append([label, str(len({k[0] for k in list(beside) + list(alone)})), str(len(both)), f"{without:.1f}", f"{with_:.1f}", f"{with_ / without:.2f}",
                     f"{ratios[len(ratios) // 10]:.2f} to {ratios[9 * len(ratios) // 10]:.2f}", f"{always:.1f}"])
    if not rows:
        yield "The traces are not on this machine: test skipped.\n"
        return
    yield from table(["Profile", "Calls per step", "Call positions seen both ways", "Those calls alone (ms)", "The same calls beside NCCL (ms)", "Ratio",
                      "Ratio by position, 10th to 90th percentile", "Calls that are always beside NCCL (ms per step)"], rows)
    yield ""
    yield ("Reading: the same multiply takes about 1.3 times as long when a communication kernel shares the GPU with it. So communication "
           "that hides behind compute is not free: it does not add its own duration to the step, but it stretches the compute it hides "
           "behind. The pipelines were scored against the 16-shard step, which carries that cost in most of its multiplies, and a "
           "pipeline stage carries much less of it. That accounts for the direction and roughly the size of the gap in the table above. "
           "It is also where part of the 32-GPU step's small extra cost sits: more of its multiplies run beside NCCL. The last column "
           "cannot be turned into an exact cost, because the calls that are always beside NCCL were never seen alone.\n")


def against_one_gpu(traces: Path):
    """The same multiplies in an eight-GPU step and on one GPU alone (Stage 2's node, 4,096 tokens per GPU)."""
    one = traces / "s2-replicate-g1-baseline-s1024-t4096" / "iteration_35" / "rank0_trace.json.gz"
    if not one.exists():
        return
    base, kernel = defaultdict(list), {}
    for position, name, duration, _ in calls(one):
        base[position].append(duration)
        kernel[position] = name
    solo = {k: median(v) for k, v in base.items()}
    yield ("**Against one GPU alone.** The comparison above stays inside one run. Stage 2's node also has a profile of one GPU "
           "training alone, with no communication at all, and its step makes the same multiplies in the same order (the same "
           f"kernel at all {len(solo)} call positions). So every multiply of an eight-GPU step can be compared with the same "
           "multiply on one GPU: the ones that had no NCCL kernel beside them (under 20% of their duration) and the ones that "
           f"were beside one (over 80%). 4,096 tokens per GPU, all eight GPUs, three steps each. One GPU alone: {sum(solo.values()) / 1e3:.1f} ms "
           "of multiplies per step.\n")
    rows = []
    for label, run in (("8 shards (FSDP)", "s2-always-g8-baseline-s1024-t4096"), ("8 shards, never resharded", "s2-never-g8-baseline-s1024-t4096"),
                       ("8 replicas", "s2-replicate-g8-baseline-s1024-t4096")):
        folder = traces / run / "iteration_35"
        if not folder.exists():
            continue
        alone, beside, totals, extra = defaultdict(list), defaultdict(list), [], defaultdict(list)
        for rank in range(8):
            found = calls(folder / f"rank{rank}_trace.json.gz")
            if any(kernel.get(position) != name for position, name, _, _ in found):
                raise ValueError(f"{run} does not make the one-GPU step's multiplies")
            steps = len(found) / len(solo)
            totals.append(sum(d for _, _, d, _ in found) / steps / 1e3)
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
        ratios = sorted(median(alone[k]) / solo[k] for k in a)
        rows.append([label, f"{median(totals):.1f}", str(len(a)), f"{sum(median(alone[k]) for k in a) / sum(solo[k] for k in a):.3f}",
                     f"{ratios[len(ratios) // 10]:.2f} to {ratios[9 * len(ratios) // 10]:.2f}", str(len(b)),
                     f"{sum(median(beside[k]) for k in b) / sum(solo[k] for k in b):.2f}",
                     f"{median(extra['alone']):+.1f}", f"{median(extra['partly']):+.1f}", f"{median(extra['beside']):+.1f}"])
    if not rows:
        return
    yield from table(["Eight-GPU profile", "Multiplies per step (ms)", "Call positions seen with no NCCL beside", "Those, against one GPU alone",
                      "By position, 10th to 90th percentile", "Call positions seen beside NCCL", "Those, against one GPU alone",
                      "Extra ms per step in calls with no NCCL beside", "in calls partly beside", "in calls beside NCCL"], rows)
    yield ""
    yield ("Reading: a multiply with no communication beside it takes the same time in an eight-GPU step as on one GPU alone, within about "
           "1%. So eight GPUs working at once do not slow each other's multiplies. A multiply with an NCCL kernel beside it takes about "
           "1.5 times as long on this node. The last three columns split the eight-GPU step's extra multiply time over one GPU by where it "
           "sits (median over the eight GPUs; each call against the same call's median on one GPU): nearly all of it is in the calls that "
           "had communication beside them. That is the per-step price of hiding communication, for the multiplies, at this size on this "
           "node. Limits: one GPU alone was profiled at 4,096 tokens only and for three steps, the profiler was on in both, and the other "
           "kernels of a step (attention, normalisation, the optimizer) are not in this comparison because the one-GPU step does its "
           "bookkeeping differently.\n")


def attention(traces: Path):
    yield "## 5. Attention's kernel time against sequence length\n"
    names = defaultdict(dict)
    try:
        from analysis.breakdown import align_single_gpu, classify, load
        for length in (1024, 2048, 4096, 8192, 16384):
            kernels, steps, _, launches = load(traces / f"s5-node-n1g8-c8-baseline-s{length}-t16384" / "iteration_35" / "rank0_trace.json.gz")
            kernels, windows, _ = align_single_gpu(kernels, steps, launches)
            sums = defaultdict(lambda: [0, 0.0])
            for k in kernels:
                if classify(k["name"]) == "attention" and windows[0][0] <= k["window"][0] < windows[-1][1]:
                    key = re.sub(r"_\d+$", "", k["name"])
                    sums[key][0] += 1
                    sums[key][1] += k["window"][1] - k["window"][0]
            for key, (count, total) in sums.items():
                names[key][length] = (count / len(windows), total / count)
    except FileNotFoundError:
        yield "The traces are not on this machine: section skipped.\n"
        return
    yield ("The 1B on one node, 16,384 tokens per GPU cut into sequences of each length (rank 0, three profiled steps). The model has "
           "16 layers, so each kernel runs 16 times a step.\n")
    rows = []
    for key, by in sorted(names.items(), key=lambda kv: -kv[1][16384][1]):
        rows.append([key, f"{by[1024][0]:.0f}"] + [f"{by[n][1]:,.0f}" for n in (1024, 2048, 4096, 8192, 16384)] + [f"{by[16384][1] / by[1024][1]:.1f}x"])
    yield from table(["Kernel", "Calls per step", "1,024: µs per call", "2,048", "4,096", "8,192", "16,384", "16,384 over 1,024"], rows)
    yield ""
    fwd = names.get("triton_tem_fused_flex_attention")
    if fwd:
        slope = (fwd[2048][1] - fwd[1024][1])
        yield (f"Reading: sixteen times the length costs about ten times the time. The forward kernel grows by {slope:,.0f} µs per 1,024 "
               f"tokens of length from 1,024 to 2,048, which leaves about {fwd[1024][1] - slope:,.0f} of its {fwd[1024][1]:,.0f} µs at 1,024 "
               "as a part that does not depend on length. The FLOP count has only the length-squared term and leaves such a part out. What "
               "it is, the trace does not say; reading the queries, keys and values and writing the output is work per token and would "
               "behave this way. The backward kernel also "
               "gets cheaper per unit of length as sequences grow. The forecast drew a straight line through zero from the 1,024 point, "
               "so it charged that fixed part sixteen times over.\n")


def render(data: Path = Path("data"), timing: Path = Path("outputs/timing"), traces: Path = Path("traces")):
    yield "# Open questions, answered from the traces and timings on disk (generated)\n"
    yield "`python -m analysis.open_questions > notes/QUESTIONS.md`. No new run was made for any of this.\n"
    yield from shards(data)
    yield from clusters(data)
    yield from levels(data, timing)
    yield from pipelines(data, traces)
    yield from attention(traces)


if __name__ == "__main__":
    print("\n".join(render()))
