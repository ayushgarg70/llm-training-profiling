"""Selected measurements from the public release, using the study's inline charts."""
from html import escape
import json
import re
from statistics import mean, median
from unittest.mock import patch

from reporting.common import charts as c, figures as source
from reporting.common.figures import first, tab, row


def bars(key, title, sub, labels, values, unit="ms", digits=1, colors=None, signed=False, note="", data_table=None):
    """A fluid plot with a common zero. Labels stack over their bars on narrow screens."""
    lo, hi = min(0, *values), max(values)
    zero = 100 * -lo / (hi - lo)
    marks, table = [], []
    for i, (label, v) in enumerate(zip(labels, values, strict=True)):
        value = f"{v:+,.{digits}f}" if signed else c.num(v, digits)
        value = value.replace("-", "−")
        shown = value + ("" if unit == "%" else " ") + unit
        width = abs(v) / (hi - lo) * 100
        start = zero if v > 0 else zero - width
        color = colors[i] if colors else "c1"
        tip_lines = []
        if data_table:
            headers, records = data_table
            tip_lines = [f"{head} {val}" for head, val in zip(headers[1:-1], records[i][1:-1], strict=True)]
        marks.append(f'<div class="bar" data-tip="{c.tip(label, shown, *tip_lines)}">'
                     f'<span>{escape(label)}</span><div class="track" style="--zero:{zero:.3f}%">'
                     f'<i style="left:{start:.3f}%;width:{width:.3f}%;background:var(--{color})"></i>'
                     f'</div><b>{shown}</b></div>')
        table.append([label, value])
    return c.figure(key, title, sub, '<div class="bars">' + ''.join(marks) + '</div>',
                    table=data_table or (["Configuration", unit], table), note=note)


def responsive(draw):
    """Same data on both widths. Recompute SVG geometry and keep just one accessible table."""
    full = draw(False)
    with patch.object(c, "W", 354):
        narrow = draw(True)
    svg = re.compile(r'<svg .*?</svg>', re.S)
    small = svg.search(narrow).group()
    return svg.sub(lambda m: '<div class="wide">' + m.group() + '</div><div class="narrow">' + small + '</div>', full)


def measurements(prefix, names, runs):
    def time(name):
        return median(float(runs[f"{prefix}-{name}-flex-b4-r{i}"]["step_ms_median"]) for i in (1, 2, 3))
    ref = time('compile')
    return ref, [time(name) - ref for name in names]


def single_gpu_floor():
    """Use all six reference points, keeping in-sample data out of the revised forecast."""
    references = tab("PREDICTIONS", "Single-GPU controls")[1]
    measured = tab("RESULTS", "Repeated configurations")[1]
    tests = tab("RESULTS", "Testing the single-GPU predictions")[1]
    tokens = [512, 1024, 2048, 4096, 8192, 16384]
    actual, original = [], []
    calibrated = {int(first(r[0])): first(r[5]) for r in tests}
    assert set(calibrated) == {512, 4096, 8192, 16384}
    for count in tokens:
        ref = next(r for r in references if first(r[0]) == count)
        length = int(first(ref[1]))
        run = row(measured, f"s1-control-baseline-flex-s{length}-t{count}")
        assert first(run[1]) == 3
        actual.append(first(run[2]))
        original.append(first(ref[3]))
    series = ["Measured", "30% MFU", "Floor and 41.5% MFU"]
    return responsive(lambda sm: c.lines(
        "floor", "The single-GPU step-time floor",
        "1B BF16 baseline · Median of three runs per point · Each tick doubles the token count",
        tokens, series, [actual, original, [calibrated.get(t) for t in tokens]],
        dashed=series[1:], digits=2, endlabels=False, xlabel="Tokens per step",
        height=255 if sm else 310,
        note="The 512-token run used a shorter sequence. All other sequences have 1,024 tokens. "
             "The two points used to estimate the floor have no second forecast."))


def bf16_step():
    """Read the unrounded means so displayed totals come from the original intervals."""
    rows = ["baseline", "fused", "cuda_graphs", "compile"]
    groups = ["matmul", "attention", "optimizer", "other", "memcpy", "idle"]
    values = []
    for key in rows:
        file = source.DATA / "breakdowns" / "aligned" / f"s1-{key}-flex-b4.rank0_trace.json"
        profile = json.loads(file.read_text())
        mean = profile["mean"]
        values.append([mean[group + "_ms"] for group in groups])
        assert profile["steps"] == 3 and abs(sum(values[-1]) - mean["step_ms"]) < .001
    return responsive(lambda sm: c.hstack(
        "step-profile", "Where the BF16 step spends time",
        "One H100 · Four sequences of 4,096 tokens · Mean of three profiled steps, in ms",
        ["Baseline", "Fused AdamW", "CUDA graphs", "Compiled"],
        ["Matrix kernels", "Attention", "Optimizer", "Other GPU work", "Copies", "Idle"],
        values, labelw=96 if sm else 120, classes=["c1", "c3", "c7", "c2", "c4", "mute"],
        note="Each row retains the changes above it. Other GPU work includes operations such as normalization, "
             "activations and casts. A fused kernel can perform several operations."))


def sharding_controls():
    _, exposure = tab("NODE_COMM", "The two collectives")
    configs = ["always-g8-baseline", "never-g8-baseline", "always-g8-compile"]
    values = []
    for key in configs:
        r = row(exposure, f"s2-{key}-s1024-t4096")
        ends, middle = first(r[1]) + first(r[2]), first(r[3])
        assert abs(ends + middle - first(r[4])) < 0.011
        values.append([ends, middle])
    return responsive(lambda sm: c.hstack(
        "node-controls", "Which transfers changed with the training configuration?",
        "1B · Eight GPUs · 4,096 tokens per GPU · Sum of minimum exposed durations in ms",
        ["Baseline", "Keep weights", "Compiled"], ["First gather and last scatter", "All other collectives"],
        values, labelw=94 if sm else 125, digits=2, classes=["c1", "c2"],
        note="The compiled configuration also uses fused AdamW and CUDA graphs. It releases weights after forward, as in the baseline."))


def optimizer_saving(sizes):
    """Keep the measured ratio distinct from the accounting adjustment in NODE_COMM."""
    timing = tab("NODE", "Training throughput")[1]
    adjusted = tab("NODE_COMM", "Optimizer work per GPU")[1]
    names = [f"s2-always-g8-baseline-s1024-t{t}" for t in sizes]
    observed = [first(row(timing, name)[5]) for name in names]
    counterfactual = [first(row(adjusted, name)[5]) for name in names]
    for name, rate, estimate in zip(names, observed, counterfactual, strict=True):
        _, single, sharded, _, opt, _ = row(adjusted, name)
        assert abs(rate - 100 * first(single) / first(sharded)) < .02
        assert abs(estimate - 100 * (first(single) - 33.62 + first(opt)) / first(sharded)) < .03
    return responsive(lambda sm: c.lines(
        "optimizer", "Per-GPU throughput with eight shards relative to one GPU",
        "1B BF16 · Sequences of 1,024 tokens · 100% means equal per-GPU throughput",
        sizes, ["Measured", "After optimizer adjustment"], [observed, counterfactual],
        unit="%", digits=2, endlabels=False, numeric=True, ymin=80, refs=[(100, "")],
        xlabel="Tokens per GPU", dashed=("After optimizer adjustment",), height=243 if sm else 290,
        note="The dashed line adjusts the one-GPU reference using the profiled optimizer saving. "
             "Only the solid line represents a measured throughput ratio."))


def matched_profile():
    """Compare matching positions against the one-GPU time, in two overlap ranges."""
    _, records = tab("CONTENTION", "3. Profiles of twelve steps")
    profiles = [row(records, f"This node, {count} tokens: eight shards") for count in ["4,096", "16,384"]]
    return responsive(lambda sm: c.vbars(
        "matched", "The same matrix calls with different amounts of overlap",
        "Eight shards · Duration relative to the same call on one GPU · 1.0 means equal time",
        ["4,096", "16,384"], ["Under 20% overlap", "Over 80% overlap"],
        [[first(r[col]) for r in profiles] for col in (5, 6)], unit="×", digits=2,
        height=232 if sm else 260, xlabel="Tokens per GPU", classes=["c1", "c2"],
        note="Overlap is the fraction of a matrix call’s duration that coincides with NCCL. "
             "A call position can fall into different groups on different steps or GPUs."))


def mean_time(runs, config, repeats):
    """Average run medians before rounding. Include only the named 60-step timing runs."""
    records = [runs[f"{config}-r{i}"] for i in range(1, repeats + 1)]
    assert all(r["steps_timed"] == "60" and not r["final_loss"] for r in records)
    return mean(float(r["step_ms_median"]) for r in records)


def replicas(runs):
    """Compare pinned configurations at the same local batch in each pair."""
    pairs = []
    for adapters in (8, 1):
        for nodes in (2, 4):
            stage = "s3p" if nodes == 2 else "s4"
            suffix = f"n{nodes}g{nodes * 8}-c{adapters}-baseline-s1024-t8192"
            label = f"{nodes} nodes · {adapters} adapter" + ("s" if adapters == 8 else "")
            full, hybrid = [mean_time(runs, f"{stage}-{layout}-{suffix}", 2 if adapters == 8 else 1)
                            for layout in ("fsdp", "hsdp")]
            pairs.append((label, full, hybrid))
    changes = [rep - full for _, full, rep in pairs]
    table = (["Configuration", "Full sharding (ms)", "Hybrid (ms)", "Change (ms)"],
             [[name, f"{full:.1f}", f"{rep:.1f}", f"{rep - full:+.1f}"] for name, full, rep in pairs])
    return bars(
        "replicas", "Change in step time with one replica per node",
        "1B · 8,192 tokens per GPU · Adapter counts are per node · Negative favors hybrid sharding",
        [p[0] for p in pairs], changes, signed=True, data_table=table,
        colors=["c3" if delta < 0 else "c2" for delta in changes],
        note="Eight adapters use the mean of two run medians per layout. The one-adapter comparisons have one run per layout. "
             "Differences are computed before rounding.")


def end_transfer_times(checkout, bandwidths):
    """Mean of the least-exposed first gather and last scatter in each of three pinned steps."""
    rows = []
    for count in (8, 4, 2, 1):
        key = f"s3p-fsdp-n2g16-c{count}-baseline-s1024-t16384"
        path = checkout / "data/breakdowns/comm" / f"{key}.json"
        ranks = json.loads(path.read_text())["ranks"]
        assert len(ranks) == 16 and all(len(r["steps"]) == 3 for r in ranks)
        def least(rank_steps, op, index):
            matching = [[b - a - overlap for kind, a, b, overlap in step if kind == op]
                        for step in rank_steps]
            return min(times[index] for times in matching) / 1e3
        ends = []
        for steps in zip(*(r["steps"] for r in ranks), strict=True):
            ends.append(least(steps, "AllGather", 0) + least(steps, "ReduceScatter", -1))
        bandwidth = row(bandwidths, str(count))
        rows.append([str(count), bandwidth[1], bandwidth[2], f"{mean(ends):.1f}"])
    return rows


def data_tables(checkout):
    """Compact comparisons where the magnitude or direction of a difference matters."""
    with patch.object(source, "NOTES", checkout / "notes"):
        batch = tab("RESULTS", "Compiled BF16 by batch size")[1]
        scale = tab("WIDE", "32 shards, 8 cards", 1)[1]
        exposure = tab("WIDE", "32 shards, 8 cards", 2)[1]
        repeat = tab("WIDE", "The 8B on 32 GPUs")[1]
        parts = tab("LAYOUTS", "How the 8B's compute scaled")[1]
        bandwidths = tab("CLUSTER", "Forecast from the measured bandwidth")[1]
    def table(headers, rows):
        return c.table_html(headers, rows, cls="comparison")

    labels = {"32 shards": "Full sharding", "4 replicas of 8 shards": "Hybrid",
              "4 shards of 8 tensor-parallel": "8-way TP",
              "4 stages of 8 shards, 4 micro-batches": "4 stages × 4"}
    return {
        "compiled": table(["Sequences", "Tokens/s", "MFU", "Peak GiB"],
                          [[r[0], r[3], f"{first(r[4]):.1f}%", f"{first(r[5]):.1f}"] for r in batch]),
        "scaling": table(["Tokens per GPU", "Rate retained", "MFU", "Most exposed rank"],
                         [[r[0], r[4], r[3], row(exposure, r[0])[5]] for r in scale]),
        "ends": table(["Adapters", "Gather (GB/s)", "Scatter (GB/s)", "Exposed pair (ms)"],
                      end_transfer_times(checkout, bandwidths)),
        "costs": table(["GPU work", "Forecast (ms)", "Profile (ms)", "Change from forecast"],
                       [[name, r[1], r[2], r[3].replace("-", "−")] for name, r in zip(
                           ["Matrix products", "Attention", "Other compute", "Idle gaps"], parts, strict=True)]),
        "transfer": table(["Layout", "16 GPUs (ms)", "32 GPUs forecast (ms)", "32 GPUs measured (ms)"],
                          [[labels[r[0]], r[1], r[3], r[2]] for r in repeat]),
    }


def timeline():
    """One rank per shape, one full step. Show each collective in its recorded position."""
    spans, rows, annotations = [], [], {}
    for t in (4096, 16384):
        path = source.DATA / "breakdowns" / "comm" / f"s2-always-g8-baseline-s1024-t{t}.json"
        ranks = json.loads(path.read_text())["ranks"]
        def exposure(rank):
            return sum(b - a - overlap for _, a, b, overlap in rank["steps"][1])
        rank = min(ranks, key=exposure)
        zero = rank["windows"][1][0]
        items = []
        for i, (op, a, b, overlap) in enumerate(rank["steps"][1], 1):
            duration, exposed = (b - a) / 1000, (b - a - overlap) / 1000
            start = (a - zero) / 1000
            name = {"AllGather": "All-gather", "ReduceScatter": "Reduce-scatter", "AllReduce": "All-reduce"}[op]
            items.append((start, start + duration, int(exposed > 0.5 * duration),
                          (f"{t:,} tokens · {name} {i}/53", f"Duration {duration:.3f} ms", f"Exposed {exposed:.3f} ms")))
            rows.append([f"{t:,}", str(i), name, f"{start:.3f}", f"{duration:.3f}", f"{exposed:.3f}"])
        assert len(items) == 53
        operations = [op for op, *_ in rank["steps"][1]]
        first_gather = items[operations.index("AllGather")]
        final_scatter = items[-1 - operations[::-1].index("ReduceScatter")]
        annotations[len(spans)] = [
            ((first_gather[0] + first_gather[1]) / 2, "First gather"),
            ((final_scatter[0] + final_scatter[1]) / 2, "Last scatter"),
        ]
        spans.append(items)
    return responsive(lambda sm: c.timeline(
        "timeline", "Collective operations within a training step",
        "Rows show tokens per GPU. Orange marks operations exposed for more than half their duration.",
        ["4,096", "16,384"], spans, [("At least half overlapped", "mute"), ("Mostly exposed", "c2")],
        annotations=annotations, labelw=56 if sm else 78,
        table=(["Tokens", "#", "Operation", "Start (ms)", "Total (ms)", "Exposed (ms)"], rows),
        note="For each batch, the timeline shows the second profiled step on the rank with the least total exposure in that step."))


def plots(checkout):
    # Redirect the study's table reader for the duration of this render only.
    with patch.multiple(source, NOTES=checkout / "notes", DATA=checkout / "data"):
        return render()


def render():
    figures = {}
    runs = {r["run_id"]: r for r in source.runs()}
    scale_runs = [("node-n1g8-c8", 1), ("pair-n2g16-c8", 1), ("fsdp-n4g32-c8", 2), ("fsdp-n4g32-c1", 1)]
    figures["scaling"] = bars(
        "scaling", "Step time as the number of GPUs increases",
        "Llama 3 1B · 4,096 tokens per GPU · Eight InfiniBand adapters per node unless indicated",
        ["8 GPUs · 1 node", "16 GPUs · 2 nodes", "32 GPUs · 4 nodes", "32 GPUs · 1 adapter per node"],
        [mean_time(runs, f"s4-{name}-baseline-s1024-t4096", n) for name, n in scale_runs],
        colors=["c1", "c1", "c1", "c2"],
        note="All four configurations use the same local batch of four 1,024-token sequences. The 32-GPU result at full bandwidth averages two run medians.")
    figures["floor"] = single_gpu_floor()
    figures["step_profile"] = bf16_step()
    recipes = tab("RESULTS", "What each change added")[1]
    figures["ladder"] = bars(
        "ladder", "Throughput after each optimization", "One H100 · 16,384 tokens per step · Higher is faster",
        [("＋ " if i else "") + r[0] for i, r in enumerate(recipes)], [first(r[1]) for r in recipes],
        unit="tok/s", digits=0, colors=["c1", "c1", "c1", "c3", "c2"])
    profile = tab("TRACES", "Compiled BF16 and rowwise FP8")[1]
    # Use the profile total to avoid accumulating rounding error across small categories.
    breakdown = []
    for i in (1, 2):
        matrix, other, total = [first(row(profile, name)[i]) for name in ("Matrix kernels", "Other GPU work", "Total")]
        breakdown.append([matrix, other, total - matrix - other])
    figures["fp8"] = responsive(lambda sm: c.hstack(
        "fp8", "GPU time with and without FP8", "Profiled milliseconds per step · Compiled blocks, uncompiled head",
        ["BF16", "FP8"], ["Matrix kernels", "Other GPU work", "Remaining time"], breakdown,
        labelw=55 if sm else 80, classes=["c1", "c2", "mute"],
        note="Remaining time includes attention, optimizer, copies and idle intervals. Timed and profiled runs are separate."))
    base, differences = measurements("s7", ["compile-casts", "fp8-small", "fp8-nohead", "fp8-head", "fp8-filter", "fp8"], runs)
    figures["fp8_layers"] = bars(
        "fp8-layers", "Step-time increase by layer selection",
        f"Compared with compiled BF16 on the same GPU ({base:.1f} ms) · Head uncompiled",
        ["Compiler setting only", "48 layers left out by filter", "80 block layers", "Output head only",
         "33 layers kept by filter", "All 81 layers"], differences, signed=True,
        colors=["mute", "c1", "c1", "c2", "c1", "c1"])
    base, differences = measurements("s8", ["fp8-head", "compile-chead", "fp8-head-chead", "fp8-chead"], runs)
    figures["fp8_head_steps"] = bars(
        "fp8-head", "Effect of compiling the output head",
        f"Change from the fastest BF16 control on this GPU ({base:.1f} ms) · Negative means a shorter step",
        ["Head FP8, uncompiled", "BF16, head compiled", "Head FP8, compiled", "All FP8, head compiled"], differences,
        signed=True, colors=["c2", "c1", "c3", "c1"])
    measurements_by_id = {r[0]: first(r[5]) for r in tab("NODE", "Communication visible")[1]}
    sizes = [1024, 2048, 4096, 8192, 12288, 16384]
    values = [measurements_by_id[f"s2-always-g8-baseline-s1024-t{size}"] for size in sizes]
    figures["exposure"] = responsive(lambda sm: c.lines(
        "exposure", "Exposed communication as a share of the step", "1B · Eight GPUs · Highest rank share over three profiled steps",
        sizes, ["Most exposed rank"], [values], unit="%", digits=2, refs=[(5, "5% criterion")],
        xlabel="Tokens per GPU", endlabels=False, numeric=True, height=242 if sm else 290))
    figures["timeline"] = timeline()
    figures["node_controls"] = sharding_controls()
    figures["optimizer"] = optimizer_saving(sizes)
    figures["matched"] = matched_profile()
    paused = tab("CONTENTION", "1. The benchmark")[1]
    figures["contention"] = responsive(lambda sm: c.vbars(
        "contention", "Duration of the same matrix operations under concurrent load",
        "Relative to running alone (1.0) · One block’s matrix shapes · No profiler",
        ["Peers only", "All-gather", "Reduce scatter" if sm else "Reduce-scatter", "Local copy"],
        [r[0] for r in paused],
        [[first(r[k]) for k in (3, 4, 6, 7)] for r in paused], unit="×", digits=2,
        labels=False, height=225 if sm else 260, classes=["c1", "c3", "c7"],
        note="In the first group, only the other seven GPUs communicate. In the other groups, the additional operation runs on the measured GPU."))
    lengths = tab("LAYOUTS", "Sequence length")[1]
    figures["attention"] = responsive(lambda sm: c.lines(
        "attention", "Attention time at fixed tokens per GPU", "1B · Eight GPUs · 16,384 tokens per GPU · Milliseconds per step",
        [int(first(r[0])) for r in lengths], ["Profile", "Proportional forecast"],
        [[first(r[i]) for r in lengths] for i in (3, 4)], numeric=True, endlabels=False, digits=0,
        xlabel="Sequence length (tokens)", dashed=("Proportional forecast",), height=236 if sm else 286))
    nic = tab("CLUSTER", "pinned", 2)[1]
    adapters = [8, 4, 2, 1]
    selected = [row(nic, f"s3p-fsdp-n2g16-c{i}-baseline-s1024-t16384") for i in adapters]
    figures["adapters"] = responsive(lambda sm: c.vbars(
        "adapters", "Exposed share as inter-node bandwidth falls",
        "1B · 16 GPUs · 16,384 tokens per GPU · Most exposed rank",
        [str(i) for i in adapters], ["Forecast", "Profile"],
        [[first(r[k]) for r in selected] for k in (8, 3)],
        unit="%", digits=1, classes=["c7", "c1"], height=235 if sm else 265,
        xlabel="InfiniBand adapters per node", labels=True,
        note="One three-step profile per adapter count. The eight-adapter profile used the first two-node cluster. "
             "All three restricted profiles used a second two-node cluster of the same type."))
    figures["replicas"] = replicas(runs)
    order = ["fsdp", "hsdp", "tp2", "tp4", "tp8"]
    def layout_time(name):
        return mean_time(runs, f"s5-{name}-n2g16-c8-8b-s4096-t4096", 2)
    figures["layouts"] = bars(
        "layouts", "Step time at fixed global batch size", "8B · 16 GPUs · Mean of two run medians per layout",
        ["Full sharding", "Hybrid sharding", "2-way TP", "4-way TP", "8-way TP"], [layout_time(n) for n in order])
    layouts = tab("LAYOUTS", "Where the step goes")[1]
    names = ["16 shards", "2 replicas of 8", "8 shards of 2", "4 shards of 4", "2 shards of 8"]
    figures["layout_comm"] = responsive(lambda sm: c.hstack(
        "layout-comm", "How much communication coincides with compute?",
        "NCCL activity in milliseconds per step · Mean across 16 GPUs",
        ["FSDP", "Hybrid", "2-way TP", "4-way TP", "8-way TP"], ["Overlapped", "Exposed"],
        [[first(row(layouts, name)[k]) for k in (11, 8)] for name in names],
        labelw=72 if sm else 95, digits=0,
        note="These totals count time spent in NCCL kernels. Overlapped time already contributes to the computation intervals."))
    pipes = tab("LAYOUTS", "Pipelines of the 8B")[1]
    figures["pipeline"] = responsive(lambda sm: c.vbars(
        "pipeline", "Pipeline throughput and busy time", "8B · 16 GPUs · Throughput normalized to full sharding",
        [r[0].replace(" x ", " × ") for r in pipes], ["Ideal busy fraction", "Profiled busy fraction", "Relative throughput"],
        [[first(r[k]) for r in pipes] for k in (6, 7, 4)], unit="", digits=2, ymax=1, labels=False,
        classes=["mute", "c1", "c3"], xlabel="Stages × microbatches", height=235 if sm else 275))
    comparisons = tab("LAYOUTS", "Loss after 400 steps")[1]
    checks = [
        ("Exact repeat", "again-loss"), ("New weights A", "init1-loss"), ("New weights B", "init2-loss"),
        ("Hybrid sharding", "hsdp-"), ("8-way TP", "tp8-"), ("Pipeline, 2 × 2", "pp2m2-"), ("Pipeline, 4 × 4", "pp4m4-"),
    ]
    figures["loss"] = bars(
        "loss", "How much did the final loss change?",
        "8B · 16 GPUs · Relative to full sharding · Mean loss over the last 20 of 400 steps",
        [name for name, _ in checks], [first(row(comparisons, key, col=1)[3]) for _, key in checks],
        unit="%", digits=2, signed=True, colors=["mute", "c7", "c7", "c1", "c1", "c1", "c1"],
        note="Purple bars change only the starting weights. Blue bars change the layout and can also change the starting weights. "
             "The data order and number of tokens per step were held fixed.")
    return figures
