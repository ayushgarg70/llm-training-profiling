"""How much of the NCCL kernel time in a Stage 2 profile is transfer, and how much is waiting for peers.

    python -m analysis.node_comm --extract     # traces/s2-*/ -> data/breakdowns/comm/<run_id>.json (never overwritten)
    python -m analysis.node_comm               # print notes/NODE_COMM.md from those files, runs.csv and the breakdowns

An NCCL kernel starts on a rank when that rank's GPU reaches it and ends when the collective has finished for
everyone, so on a rank that arrives early its duration includes waiting for the last rank. All ranks of one node
share a clock, so the same collective can be matched across the eight traces by position within the step. The
shortest duration across ranks is the closest view we have of the transfer alone ("floor"). It is an upper bound
on the transfer: even the last rank to arrive can wait, and concurrent compute kernels slow the copy.

The 5% rule in PREDICTIONS.md uses the largest exposed fraction across ranks. This module does not change that
rule. It reports what that number is made of.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import median

from analysis.breakdown import align_single_gpu, classify, intersect, length, load, union
from analysis.node_forecast import prediction, rates
from analysis.pilot_report import table

OPS = ("AllGather", "ReduceScatter", "AllReduce")
SINGLE_GPU_PROFILE = "data/breakdowns/aligned/s1-baseline-flex-b4.rank0_trace.json"


def op_of(name: str) -> str:
    for op in OPS:
        if f"_{op}_" in name:
            return op
    raise ValueError(f"Unknown NCCL kernel {name}")


def extract(folder: Path, ranks: int = 8) -> dict:
    """Every NCCL kernel of every profiled step on every rank: [op, start, end, overlapped with compute] in µs."""
    out = []
    for rank in range(ranks):
        kernels, steps, _, launches = load(folder / "iteration_35" / f"rank{rank}_trace.json.gz")
        kernels, windows, _ = align_single_gpu(kernels, steps, launches)
        compute = union([k["window"] for k in kernels if classify(k["name"]) != "communication"])
        per_step = []
        for start, end in windows:
            comm = sorted((k for k in kernels if classify(k["name"]) == "communication"
                           and start <= k["window"][0] < end), key=lambda k: k["window"][0])
            per_step.append([[op_of(k["name"]), *k["window"], length(intersect([k["window"]], compute))]
                             for k in comm])
        out.append({"rank": rank, "windows": [list(w) for w in windows], "steps": per_step})
    return {"run_id": folder.name, "ranks": out}


def per_collective(doc: dict, groups=None, clocks=None) -> list[list[dict]]:
    """For each profiled step, one entry per collective in program order.

    groups: lists of rank indices that run the same collective together. One node, or 16 shards across two
    nodes, is one group. Two replicas of eight shards are two groups: each gathers and scatters on its own.
    clocks: lists of rank indices that share a clock (one list per node). End times are compared only inside one.
    A value that belongs to a group is averaged over the groups.
    """
    ranks = doc["ranks"]
    everyone = [list(range(len(ranks)))]
    groups, clocks = groups or everyone, clocks or everyone
    out = []
    for s in range(len(ranks[0]["steps"])):
        calls = [r["steps"][s] for r in ranks]
        order = [c[0] for c in calls[0]]
        # Gathers and scatters run on one communicator, so every rank must see them in the same order. A
        # two-replica run also all-reduces each gradient on a second communicator, and where that kernel lands
        # between its neighbours differs from rank to rank. So the k-th call of each kind is matched across ranks,
        # in rank 0's order.
        shard = [op for op in order if op != "AllReduce"]
        if any(len(rank) != len(order) or [c[0] for c in rank if c[0] != "AllReduce"] != shard for rank in calls):
            raise ValueError(f"{doc['run_id']}: ranks disagree on the collectives in step {s}")
        by_op = [{op: [c for c in rank if c[0] == op] for op in set(order)} for rank in calls]
        seen: dict[str, int] = {}
        step = []
        for op in order:
            k = seen.get(op, 0)
            seen[op] = k + 1
            same = [rank[op][k] for rank in by_op]
            floors = [min(same[r][2] - same[r][1] for r in g) for g in groups]
            least = [min(same[r][2] - same[r][1] - same[r][3] for r in g) for g in groups]
            spread = [max(same[r][2] for r in c) - min(same[r][2] for r in c) for c in clocks]
            step.append(dict(op=op, floor=sum(floors) / len(groups), least_exposed=sum(least) / len(groups),
                             end_spread=max(spread)))
        out.append(step)
    return out


def summarize(doc: dict, groups=None, clocks=None) -> dict:
    """Means over the profiled steps, in ms. Raises if ranks disagree on the order of collectives."""
    ranks = doc["ranks"]
    steps = len(ranks[0]["steps"])
    rows = []
    for s, collectives in enumerate(per_collective(doc, groups, clocks)):
        calls = [r["steps"][s] for r in ranks]
        order = [c["op"] for c in collectives]
        floor = {op: sum(c["floor"] for c in collectives if c["op"] == op) for op in OPS}
        least = [c["least_exposed"] for c in collectives]
        exposed_floor = sum(least)
        spread = [c["end_spread"] for c in collectives]
        total = [sum(end - start for _, start, end, _ in rank) for rank in calls]
        exposed = [sum(end - start - overlap for _, start, end, overlap in rank) for rank in calls]
        step = [r["windows"][s][1] - r["windows"][s][0] for r in ranks]
        rows.append({
            "collectives": len(order),
            "floor_gather_ms": floor["AllGather"] / 1e3,
            "floor_scatter_ms": floor["ReduceScatter"] / 1e3,
            "floor_reduce_ms": floor["AllReduce"] / 1e3,
            "floor_ms": sum(floor.values()) / 1e3,
            "kernel_median_ms": median(total) / 1e3,
            "kernel_max_ms": max(total) / 1e3,
            "exposed_floor_ms": exposed_floor / 1e3,
            # The first gather has no earlier compute to hide behind, the last scatter no later compute.
            # A replicated run has neither; it only all-reduces gradients.
            "exposed_first_gather_ms": least[order.index("AllGather")] / 1e3 if "AllGather" in order else 0.0,
            "exposed_last_scatter_ms": (least[len(order) - 1 - order[::-1].index("ReduceScatter")] / 1e3
                                        if "ReduceScatter" in order else 0.0),
            "exposed_min_ms": min(exposed) / 1e3,
            "exposed_max_ms": max(exposed) / 1e3,
            "step_ms": median(step) / 1e3,
            "end_spread_us": median(spread),
        })
    if len({r["collectives"] for r in rows}) != 1:
        raise ValueError(f"{doc['run_id']}: the number of collectives changes between steps")
    return {k: sum(r[k] for r in rows) / steps for k in rows[0]}


def tokens(run_id: str) -> int:
    return int(run_id.rsplit("-t", 1)[1])


def timed(data: Path) -> dict[str, float]:
    """Median step per configuration from unprofiled timing runs."""
    groups: dict[str, list[float]] = {}
    with (data / "runs.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            if row["experiment"] in ("T1-control", "T3") and not row["final_loss"]:
                groups.setdefault(row["run_id"].rsplit("-r", 1)[0], []).append(float(row["step_ms_median"]))
    return {k: median(v) for k, v in groups.items()}


def render(data: Path):
    # The token sweep first, then the other modes and recipes at 4,096 tokens.
    docs = sorted((json.loads(p.read_text()) for p in (data / "breakdowns" / "comm").glob("s2-*.json")),
                  key=lambda d: (not d["run_id"].startswith("s2-always-g8-baseline-"), tokens(d["run_id"]), d["run_id"]))
    replicated, reshard, keep, _ = (x * 1e3 for x in prediction(8, dict(rates(data / "nvlink", 8))))
    forecasts = {"always": reshard, "never": keep, "replicate": replicated}
    forecast = reshard
    yield "# What the eight-GPU profiles count as communication"
    yield ""
    yield ("Generated with `python -m analysis.node_comm` from the 40 rank traces of the first sweep. "
           "All times are milliseconds per step, means of three profiled steps. Nothing here is a new run.")
    yield ""
    yield "## Transfer and waiting inside the NCCL kernels"
    yield ""
    yield ("An NCCL kernel ends when the collective has finished on every GPU, so a rank that reaches it early "
           "spends part of the kernel waiting. Floor adds up, collective by collective, the shortest duration "
           "seen on any rank. It bounds the transfer from above. The forecast is the calibrated time for the "
           f"same bytes in isolation: {reshard:.2f} ms when weights are resharded after the forward pass, "
           f"{keep:.2f} ms when they are kept, {replicated:.2f} ms for the replicated all-reduce. Kernel time is the sum of NCCL kernel durations on a "
           "rank. Exposed is the part of it with no compute kernel running. Least-exposed adds up the smallest "
           "exposed part of each collective across ranks.")
    yield ""
    rows, checks, ends = [], [], []
    for d in docs:
        s = summarize(d)
        forecast = forecasts[d["run_id"].split("-")[1]]
        rows.append([d["run_id"], s["collectives"] if s["collectives"] % 1 else int(s["collectives"]),
                     f'{s["floor_gather_ms"]:.2f}', f'{s["floor_scatter_ms"]:.2f}', f'{s["floor_ms"]:.2f}',
                     f'{s["floor_ms"] / forecast:.2f}×', f'{s["kernel_median_ms"]:.2f}',
                     f'{s["kernel_max_ms"]:.2f}', f'{1 - s["floor_ms"] / s["kernel_median_ms"]:.0%}'])
        rest = s["exposed_floor_ms"] - s["exposed_first_gather_ms"] - s["exposed_last_scatter_ms"]
        ends.append([d["run_id"], f'{s["exposed_first_gather_ms"]:.2f}', f'{s["exposed_last_scatter_ms"]:.2f}',
                     f"{rest:.2f}", f'{s["exposed_floor_ms"]:.2f}',
                     f'{(s["exposed_first_gather_ms"] + s["exposed_last_scatter_ms"]) * 20:.0f}'
                     if s["exposed_first_gather_ms"] + s["exposed_last_scatter_ms"] else "—"])
        checks.append([d["run_id"], f'{s["step_ms"]:.2f}', f'{s["exposed_floor_ms"]:.2f}',
                       f'{s["exposed_floor_ms"] / s["step_ms"]:.2%}', f'{s["exposed_min_ms"]:.2f}',
                       f'{s["exposed_max_ms"]:.2f}', f'{s["exposed_max_ms"] / s["step_ms"]:.2%}',
                       f'{s["end_spread_us"]:.0f}'])
    yield from table(["Configuration", "Collectives", "Floor gather", "Floor scatter", "Floor", "Floor ÷ forecast",
                      "Kernel time, median rank", "Kernel time, highest rank", "Waiting share, median rank"], rows)
    yield ""
    yield ("Exposed time by rank. The last column is the median, over collectives, of how far apart the eight "
           "ranks record the end of the same collective, in microseconds. It checks the matching across traces.")
    yield ""
    yield from table(["Configuration", "Step", "Least-exposed sum", "Share of step", "Least exposed rank",
                      "Most exposed rank", "Share of step (most)", "End spread µs"], checks)
    yield ""
    yield ("The most exposed rank here sums per-step windows and can differ slightly from NODE.md, which divides "
           "mean exposed time by mean step time per rank. NODE.md remains the source for the 5% rule.")
    yield ""
    yield "## The two collectives with nothing to hide behind"
    yield ""
    yield ("The least-exposed sum split by position in the step. The first all-gather runs before any layer has "
           "started and the last reduce-scatter after the backward pass has finished, so neither has compute "
           "to overlap. Both are several times longer than a decoder block's. They are the token embedding "
           "table: with tied weights TorchTitan puts the embedding, the final norm and the output head in "
           "one FSDP group, so a step has 17 groups, the table and 16 decoder blocks. The table is gathered "
           "first in the forward pass and stays gathered until the output head has used it. It is gathered "
           "again at the start of the backward pass, where it hides behind compute, and its gradient is the "
           "last reduce-scatter. The trace does not name weights; this rests on the grouping in TorchTitan's "
           "source (`torchtitan/distributed/fsdp.py`) and on the positions and durations in the trace. "
           "The last column is the step length at which these two alone would be 5% of the step.")
    yield ""
    yield from table(["Configuration", "First gather", "Last scatter", "All other collectives", "Least-exposed sum",
                      "Step for 5%"], ends)
    yield ""
    yield "## Optimizer work per GPU and the scaling efficiency"
    yield ""
    single = json.loads(Path(SINGLE_GPU_PROFILE).read_text())
    if single["run_id"] != "s1-baseline-flex-b4" or single["steps"] != 3:
        raise ValueError("Unexpected single-GPU profile")
    one_opt, source = single["mean"]["optimizer_ms"], "`s1-baseline-flex-b4`, a different node and a longer sequence"
    control = data / "breakdowns" / "s2-replicate-g1-baseline-s1024-t4096.json"
    if control.exists():
        # The one-GPU diagnostic at the same shape as the eight-GPU anchor, on a Stage 2 node.
        doc = json.loads(control.read_text())
        if len(doc["ranks"]) != 1 or doc["ranks"][0]["steps"] != 3:
            raise ValueError("Unexpected one-GPU control profile")
        one_opt, source = doc["ranks"][0]["mean"]["optimizer_ms"], "`s2-replicate-g1-baseline-s1024-t4096`, the one-GPU control at sequence length 1,024"
        yield (f"The earlier one-GPU profile `s1-baseline-flex-b4` had {single['mean']['optimizer_ms']:.2f} ms "
               "in the optimizer on a different node and at a longer sequence.")
        yield ""
    yield ("FSDP gives each of eight GPUs one eighth of every weight, so the optimizer on each GPU updates one "
           f"eighth of the parameters. The one-GPU profile ({source}) "
           f"spent {one_opt:.2f} ms per step in the optimizer; one eighth of that is {one_opt / 8:.2f} ms. "
           "One-GPU and eight-GPU steps are medians of unprofiled timing runs. The last column subtracts the "
           "optimizer difference from the one-GPU step, then divides by the eight-GPU step. It is a "
           "decomposition, not a replacement for the efficiency in NODE.md. The one-GPU step is the Stage 1 "
           "control where one exists at that shape, otherwise the one-GPU control measured in Stage 2.")
    yield ""
    steps = timed(data)
    rows = []
    for p in sorted((data / "breakdowns").glob("s2-always-g8-baseline-*.json"), key=lambda p: tokens(p.stem)):
        d = json.loads(p.read_text())
        key = d["run_id"]
        seq, n = key.split("-")[4], tokens(key)
        one = steps.get(f"s1-control-baseline-flex-{seq}-t{n}", steps.get(f"s2-replicate-g1-baseline-{seq}-t{n}"))
        eight = steps.get(key)
        opt = median(r["mean"]["optimizer_ms"] for r in d["ranks"])
        if one is None or eight is None:
            rows.append([key, "—", "—", "—", f"{opt:.2f}", "—"])
            continue
        rows.append([key, f"{one:.3f}", f"{eight:.3f}", f"{eight - one:+.3f}", f"{opt:.2f}",
                     f"{(one - (one_opt - opt)) / eight:.2%}"])
    yield from table(["Configuration", "One GPU step", "Eight GPU step", "Difference", "Optimizer on eight",
                      "Adjusted one-GPU step ÷ eight-GPU step"], rows)
    yield ""
    modes = [[k, f"{steps[k]:.3f}", f"{steps[k] - steps['s1-control-baseline-flex-s1024-t4096']:+.3f}"]
             for k in (f"s2-{m}-g8-baseline-s1024-t4096" for m in ("replicate", "always", "never")) if k in steps]
    if modes:
        yield ("Three eight-GPU modes at 4,096 tokens per GPU on the same node, against the one-GPU control. "
               "Replicated keeps all the weights and the whole optimizer on every GPU.")
        yield ""
        yield from table(["Configuration", "Step", "Minus one-GPU step"], modes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--extract", action="store_true", help="Read the raw traces and write the per-collective files")
    args = parser.parse_args()
    if args.extract:
        target = Path("data/breakdowns/comm")
        target.mkdir(parents=True, exist_ok=True)
        for folder in sorted(Path("traces").glob("s2-*-g8-*")):
            out = target / f"{folder.name}.json"
            if out.exists():
                print("kept", out)
                continue
            out.write_text(json.dumps(extract(folder)))
            print("wrote", out)
    else:
        print("\n".join(render(Path("data"))))
