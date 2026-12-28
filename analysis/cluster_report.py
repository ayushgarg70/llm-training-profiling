"""Generate the Stage 3 report: 16 H100s on two nodes, from recorded timings, traces and T0c.

    python -m analysis.cluster_report --extract    # traces/s3-*/ -> data/breakdowns/comm/<run_id>.json (never overwritten)
    python -m analysis.cluster_report              # print notes/CLUSTER.md

Run IDs are s3-<mode>-n<nodes>g<gpus>-c<cards>-<recipe>-s<seq>-t<tokens>. fsdp is one group of 16 shards,
hsdp is two replicas of eight shards (one per node), node is eight shards on the head node alone.
Ranks 0 to 7 are the head node and 8 to 15 the other node. Each node has its own clock, so end times of a
collective are compared only between ranks of one node; durations need no shared clock.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import median

from analysis import cluster_forecast
from analysis.node_comm import extract, per_collective, summarize
from analysis.pilot_report import table

RUN = re.compile(r"s3(p?)-(fsdp|hsdp|node|nodepin)-n(\d)g(\d+)-c([1248])-(baseline|compile)-s(\d+)-t(\d+)")
PER_NODE = 8
SIZES = (2**29, 2**30)   # message sizes shown for T0c: 512 MiB and 1 GiB


def parse(run_id: str) -> dict:
    m = RUN.fullmatch(run_id)
    if not m:
        raise ValueError(f"Not a Stage 3 configuration: {run_id}")
    pin, mode, nodes, gpus, cards, recipe, seq, tokens = m.groups()
    # Pinned runs (every rank on its own CPU cores) are named s3p-…; the first three were named s3-nodepin-….
    out = dict(mode="node" if mode == "nodepin" else mode, nodes=int(nodes), gpus=int(gpus), cards=int(cards),
               recipe=recipe, seq=int(seq), tokens=int(tokens), pinned=bool(pin) or mode == "nodepin")
    if out["gpus"] != PER_NODE * out["nodes"] or (out["mode"] == "node") != (out["nodes"] == 1):
        raise ValueError(f"Inconsistent run ID {run_id}")
    return out


def layout(run_id: str) -> tuple[list[list[int]], list[list[int]]]:
    """(groups that run a gather or scatter together, ranks that share a clock)."""
    c = parse(run_id)
    clocks = [list(range(n * PER_NODE, (n + 1) * PER_NODE)) for n in range(c["nodes"])]
    return (clocks if c["mode"] == "hsdp" else [list(range(c["gpus"]))]), clocks


def rank_stats(trace: dict) -> dict:
    world = parse(trace["run_id"])["gpus"]
    ranks = trace["ranks"]
    if sorted(r["rank"] for r in ranks) != list(range(world)) or any(r["steps"] != 3 for r in ranks):
        raise ValueError(f"Incomplete trace {trace['run_id']}")
    means = [r["mean"] for r in ranks]
    fractions = [r["exposed_comm_ms"] / r["step_ms"] for r in means]
    if any(not 0 <= f <= 1 for f in fractions):
        raise ValueError("Invalid exposed fraction")
    worst = max(range(world), key=lambda i: fractions[i])
    return dict(step=median(r["step_ms"] for r in means), exposed=median(r["exposed_comm_ms"] for r in means),
                overlapped=median(r["overlapped_comm_ms"] for r in means), median_share=median(fractions),
                worst_share=fractions[worst], worst_ms=means[worst]["exposed_comm_ms"], worst_rank=worst,
                optimizer=median(r["optimizer_ms"] for r in means))


def crossing(points: dict[int, float]) -> str:
    """The same sustained 5% rule as Stage 2, on whatever token counts this series has at sequence length 1,024."""
    grid = sorted(points)
    if len(grid) < 2:
        return "too few points"
    for i, t in enumerate(grid):
        if all(points[n] <= .05 for n in grid[i:]):
            return f"at or below {t:,} (first tested point)" if not i else f"above {grid[i-1]:,} and at or below {t:,}"
    return f"not reached through {grid[-1]:,}"


def load_rows(data: Path):
    skipped = set()
    if (data / "excluded_runs.csv").exists():
        with (data / "excluded_runs.csv").open(newline="") as f:
            skipped = {r["run_id"] for r in csv.DictReader(f)}
    groups, losses = defaultdict(list), []
    with (data / "runs.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            if row["run_id"] in skipped or row["experiment"] not in ("T1-control", "T3", "T4", "T4-control", "T4-gpu"):
                continue
            if row["data"] != "shards" or row["clock"] != "cuda_event" or int(row["steps_timed"]) < 50:
                continue
            if row["final_loss"]:
                if row["experiment"].startswith("T4") and row["run_id"].startswith("s3-"):
                    losses.append([row["run_id"], row["final_loss"], row["parity_ok"] or "reference"])
            else:
                groups[row["run_id"].rsplit("-r", 1)[0]].append(row)
    return groups, losses, skipped


def pinned_section(data: Path, groups: dict, forecasts: dict, skipped: set):
    """Runs with every rank pinned to its own CPU cores (experiment T4-pin), next to the unpinned ones."""
    pinned = defaultdict(list)
    with (data / "runs.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            if row["experiment"] != "T4-pin" or row["run_id"] in skipped or row["final_loss"]:
                continue
            if row["data"] != "shards" or row["clock"] != "cuda_event" or int(row["steps_timed"]) < 50:
                continue
            c = parse(row["run_id"].rsplit("-r", 1)[0])
            if not c["pinned"] or c["recipe"] != "baseline":
                raise ValueError(f"{row['run_id']} is labelled T4-pin but is not a pinned baseline run")
            pinned[c["mode"], c["cards"], c["seq"], c["tokens"]].append(row)
    if not pinned:
        return
    step = lambda rows: median(float(r["step_ms_median"]) for r in rows)
    each = lambda rows: ", ".join(f'{float(r["step_ms_median"]):.1f}' for r in rows) if rows else "—"
    yield "## Every rank pinned to its own CPU cores"
    yield ""
    yield ("Unpinned, an eight-rank run on these nodes lands in one of two states at small token counts, about "
           "45 ms per step apart, and the 16-rank runs sat in the slow one. With every rank pinned to 16 cores "
           "on its GPU's socket (experiment T4-pin) the slow state is gone. Steps are medians of unprofiled "
           "timing runs in ms; where a configuration has several runs each one is listed. Pinned runs named -r1 "
           "are from the Dec 24 cluster; those named -r2, and the points first measured on Dec 25, are from a "
           "second cluster of the same kind (see LAYOUTS.md for its links). Stage 2 is "
           "the one-node run on another provider's machine.")
    yield ""
    rows = []
    for seq, tokens in sorted({k[2:] for k in pinned}, key=lambda k: k[1]):
        tail = f"baseline-s{seq}-t{tokens}"
        node, both = pinned.get(("node", 8, seq, tokens), []), pinned.get(("fsdp", 8, seq, tokens), [])
        stage2 = groups.get(f"s2-always-g8-{tail}", [])
        rows.append([f"{tokens:,}", f"{step(stage2):.1f}" if stage2 else "—",
                     each(groups.get(f"s3-node-n1g8-c8-{tail}", [])), each(node),
                     each(groups.get(f"s3-fsdp-n2g16-c8-{tail}", [])), each(both),
                     f"{step(both) - step(node):+.1f}" if node and both else "—",
                     f"{step(node) / step(both):.1%}" if node and both else "—"])
    yield from table(["Tokens/GPU", "Stage 2 node", "One node, unpinned", "One node, pinned", "Two nodes, unpinned",
                      "Two nodes, pinned", "Two nodes − one node, pinned", "Per-GPU rate against one node, pinned"], rows)
    yield ""
    others = []
    for (mode, cards, seq, tokens), rs in sorted(pinned.items(), key=lambda kv: (kv[0][0], -kv[0][1], kv[0][3])):
        if mode == "node" or (mode, cards) == ("fsdp", 8):
            continue
        tail = f"baseline-s{seq}-t{tokens}"
        node = pinned.get(("node", 8, seq, tokens), [])
        others.append([mode, cards, f"{tokens:,}", each(groups.get(f"s3-{mode}-n2g16-c{cards}-{tail}", [])), each(rs),
                       f"{step(rs) - step(node):+.1f}" if node else "—", f"{step(node) / step(rs):.1%}" if node else "—"])
    if others:
        yield "The other pinned two-node points, against the pinned one-node step at the same tokens per GPU."
        yield ""
        yield from table(["Mode", "Cards", "Tokens/GPU", "Unpinned", "Pinned", "Pinned − one node, pinned",
                          "Per-GPU rate against one node, pinned"], others)
        yield ""
    profiles = []
    for p in sorted((data / "breakdowns").glob("s3p-*.json")):
        d = json.loads(p.read_text())
        if d["run_id"] in skipped:
            continue
        c, s = parse(d["run_id"]), rank_stats(d)
        plain = data / "breakdowns" / (d["run_id"].replace("s3p-", "s3-", 1) + ".json")
        u = rank_stats(json.loads(plain.read_text())) if plain.exists() else None
        f = forecasts.get((c["mode"], c["cards"]), {})
        point = f.get("share", {}).get(c["tokens"])
        profiles.append([d["run_id"], f'{s["step"]:.1f}', f'{s["worst_ms"]:.1f}', f'{s["worst_share"]:.1%}',
                         f'{u["step"]:.1f}' if u else "—", f'{u["worst_ms"]:.1f}' if u else "—",
                         f'{u["worst_share"]:.1%}' if u else "—",
                         f'{f["exposed_ms"]:.1f}' if point else "—", f'{point["share"]:.1%}' if point else "—"])
    if profiles:
        yield ("Pinned profiles: profiled step, then exposed NCCL time and its share of the step on the most "
               "exposed rank, next to the unpinned profile of the same configuration and the frozen forecast.")
        yield ""
        yield from table(["Configuration", "Step", "Exposed ms", "Share", "Unpinned step", "Unpinned exposed ms",
                          "Unpinned share", "Forecast ms", "Forecast share"], profiles)
        yield ""
    yield "Individual pinned timing runs."
    yield ""
    yield from table(["Run", "Timed steps", "p10", "Median", "p90"],
                     [[r[k] for k in ("run_id", "steps_timed", "step_ms_p10", "step_ms_median", "step_ms_p90")]
                      for rs in pinned.values() for r in rs])
    yield ""


def bandwidth(ib: Path):
    rows = []
    for cards in cluster_forecast.CARDS:
        row = [cards]
        for op, gpus in (("all_gather", 16), ("reduce_scatter", 16), ("all_reduce", 16), ("all_reduce", 2)):
            path = ib / f"{op}-n2g{gpus}-c{cards}.json"
            if not path.exists():
                row.append("—")
                continue
            doc = json.loads(path.read_text())
            if (doc["gpus"], doc["nodes"], doc["cards_per_node"]) != (gpus, 2, cards):
                raise ValueError(f"{path} is not the sweep it is named for")
            by_size = {r["bytes"]: r["out_of_place"]["bus_GB_s"] for r in doc["results"]}
            row.append(" / ".join(f"{by_size[s]:.1f}" for s in SIZES))
        rows.append(row)
    return rows


def render(data: Path = Path("data")):
    groups, losses, skipped = load_rows(data)
    med = lambda rows, key: median(float(r[key]) for r in rows)
    yield "# Two nodes with sixteen H100s"
    yield ""
    yield "Generated with `python -m analysis.cluster_report`. All timings are in milliseconds."
    yield ""
    ib = data / "ib"
    if ib.exists():
        yield "## InfiniBand calibration"
        yield ""
        yield ("Bus bandwidth in GB/s across both nodes, out of place, at 512 MiB / 1 GiB, with NCCL limited to "
               "the given number of cards per node. The last column is one GPU on each node.")
        yield ""
        yield from table(["Cards per node", "All-gather", "Reduce-scatter", "All-reduce", "All-reduce, one GPU per node"],
                         bandwidth(ib))
        yield ""
    complete = ib.exists() and all((ib / f"{op}-n2g16-c{c}.json").exists() for op in ("all_gather", "reduce_scatter")
                                   for c in cluster_forecast.CARDS) and (ib / "all_reduce-n2g2-c8.json").exists()
    forecasts = {}
    if complete:
        nvlink = cluster_forecast.nvlink_rates(data / "nvlink")
        s2 = cluster_forecast.stage2(data, nvlink)
        rates = {c: cluster_forecast.cluster_rates(ib, c) for c in cluster_forecast.CARDS}
        forecasts = {(m, c): cluster_forecast.forecast(m, c, rates[c], nvlink, s2)
                     for m in ("fsdp", "hsdp") for c in cluster_forecast.CARDS}
        yield "## Forecast from the measured bandwidth"
        yield ""
        yield ("The same calculation as the forecast frozen in [PREDICTIONS.md](PREDICTIONS.md) before the first "
               "training run. It reads Stage 2 and T0c, never a two-node training result.")
        yield ""
        yield from cluster_forecast.render(ib, data / "nvlink", data)
        yield ""

    timing = []
    # One GPU alone on the cluster's head node (experiment T4-gpu): a baseline, not a configuration of its own.
    alone = {key: rows for key, rows in groups.items() if key.startswith("s3-gpu-")}
    for key in alone:
        del groups[key]
    for key, rows in sorted(groups.items()):
        if not key.startswith("s3-"):
            continue
        c, r = parse(key), rows[0]
        if int(r["gpus"]) != c["gpus"] or int(r["nodes"]) != c["nodes"]:
            raise ValueError(f"{key} is recorded with a different shape")
        if c["nodes"] > 1 and any(x["notes"] != f"ib_cards={c['cards']}" for x in rows):
            raise ValueError(f"{key} is not labelled with its InfiniBand cards")
        rate = med(rows, "tokens_per_s_per_gpu")
        one = groups.get(f"s1-control-baseline-flex-s{c['seq']}-t{c['tokens']}", []) if c["recipe"] == "baseline" else []
        node = groups.get(f"s2-always-g8-{c['recipe']}-s{c['seq']}-t{c['tokens']}", [])
        # The same two baselines measured on this cluster's own head node, where they exist.
        here = groups.get(f"s3-node-n1g8-c8-{c['recipe']}-s{c['seq']}-t{c['tokens']}", []) if c["mode"] != "node" else []
        gpu = alone.get(f"s3-gpu-n1g1-c8-{c['recipe']}-s{c['seq']}-t{c['tokens']}", [])
        timing.append([key, len(rows), f'{med(rows, "step_ms_median"):.3f}', f"{rate:,.0f}", f"{rate * c['gpus']:,.0f}",
                       f'{rate / med(one, "tokens_per_s_per_gpu"):.2%}' if one else "—",
                       f'{rate / med(node, "tokens_per_s_per_gpu"):.2%}' if node else "—",
                       f'{rate / med(gpu, "tokens_per_s_per_gpu"):.2%}' if gpu else "—",
                       f'{rate / med(here, "tokens_per_s_per_gpu"):.2%}' if here else "—",
                       f'{med(rows, "peak_mem_alloc_gb"):.2f}'])
    if timing:
        yield "## Training throughput"
        yield ""
        yield ("Medians across unprofiled timing runs. fsdp is 16 shards across both nodes, hsdp is two replicas "
               "of eight shards, node is eight shards on the head node alone. c is the number of InfiniBand "
               "cards per node NCCL was allowed. The ratios compare tokens per second per GPU with one GPU "
               "and with one eight-GPU node at the same recipe, sequence length and tokens per GPU: first "
               "against Stages 1 and 2, which ran on another provider's machines, then against the same two "
               "baselines measured on this cluster's head node.")
        yield ""
        yield from table(["Configuration", "Runs", "Step", "Tokens/s/GPU", "Total tokens/s", "Against one GPU, Stage 1",
                          "Against one node, Stage 2", "Against one GPU here", "Against one node here", "Peak GiB"], timing)
        yield ""
        if alone:
            yield ("One GPU alone on the head node, against the Stage 1 control at the same sequence length and "
                   "tokens. No collectives run, so the difference is the machine.")
            yield ""
            solo = []
            for key, rows in sorted(alone.items(), key=lambda kv: int(kv[0].rsplit("-t", 1)[1])):
                seq, tokens = key.split("-s")[-1].split("-t")
                one = groups.get(f"s1-control-baseline-flex-s{seq}-t{tokens}", [])
                solo.append([key, len(rows), f'{med(rows, "step_ms_median"):.3f}',
                             f'{med(one, "step_ms_median"):.3f}' if one else "—",
                             f'{med(rows, "step_ms_median") / med(one, "step_ms_median"):.3f}' if one else "—"])
            yield from table(["Configuration", "Runs", "Step", "Stage 1 step", "Ratio"], solo)
            yield ""
        pairs = []
        for key, rows in sorted(groups.items()):
            if key.startswith("s3-fsdp-") and key.replace("s3-fsdp-", "s3-hsdp-") in groups:
                c = parse(key)
                f, h = med(rows, "step_ms_median"), med(groups[key.replace("s3-fsdp-", "s3-hsdp-")], "step_ms_median")
                pairs.append([c["cards"], f"{c['tokens']:,}", c["recipe"], f"{f:.3f}", f"{h:.3f}", f"{f / h:.3f}"])
        if pairs:
            yield "Sixteen shards against two replicas of eight, at the same cards and tokens per GPU."
            yield ""
            yield from table(["Cards", "Tokens/GPU", "Recipe", "FSDP step", "HSDP step", "FSDP ÷ HSDP"], pairs)
            yield ""

    yield from pinned_section(data, groups, forecasts, skipped)

    profiles, series, measured = [], defaultdict(dict), {}
    for p in sorted((data / "breakdowns").glob("s3-*.json")):
        d = json.loads(p.read_text())
        key = d["run_id"]
        if key in skipped:
            continue
        c, s = parse(key), rank_stats(d)
        measured[key] = s
        profiles.append([key, f'{s["step"]:.2f}', f'{s["exposed"]:.2f}', f'{s["overlapped"]:.2f}',
                         f'{s["median_share"]:.2%}', f'{s["worst_share"]:.2%}', f'{s["worst_ms"]:.2f}', s["worst_rank"]])
        if c["seq"] == 1024 and c["recipe"] == "baseline":
            series[c["mode"], c["cards"]][c["tokens"]] = s["worst_share"]
    if profiles:
        yield "## Communication visible in separate profiles"
        yield ""
        yield ("Three profiled steps per rank. Durations are medians of rank means. Fractions divide mean "
               "exposed NCCL time by mean step time on that rank. Most exposed is the largest fraction across "
               "all ranks of the run, the number the 5% rule uses, with that rank's exposed time and index "
               "(0 to 7 head node, 8 to 15 the other node).")
        yield ""
        yield from table(["Configuration", "Step", "Exposed", "Overlapped", "Median exposed", "Most exposed",
                          "Most exposed ms", "Rank"], profiles)
        yield ""
        yield ("Sustained 5% crossing by series, on the tested token counts at sequence length 1,024: the most "
               "exposed rank is at or under 5% there and at every higher tested point.")
        yield ""
        yield from table(["Mode", "Cards", "Tokens/GPU tested", "Crossing"],
                         [[m, c, ", ".join(f"{t:,}" for t in sorted(pts)), crossing(pts)]
                          for (m, c), pts in sorted(series.items(), key=lambda kv: (kv[0][0], -kv[0][1]))])
        yield ""
    if forecasts and measured:
        rows = []
        for key, s in measured.items():
            c = parse(key)
            f = forecasts.get((c["mode"], c["cards"]))
            if f is None or c["tokens"] not in f["share"] or c["recipe"] != "baseline":
                continue
            rows.append([key, f'{f["exposed_ms"]:.1f}', f'{s["worst_ms"]:.1f}', f'{f["share"][c["tokens"]]["step_ms"]:.0f}',
                         f'{s["step"]:.0f}', f'{f["share"][c["tokens"]]["share"]:.1%}', f'{s["worst_share"]:.1%}'])
        if rows:
            yield "## Forecast against measurement"
            yield ""
            yield ("The end-collective forecast for the most exposed GPU against the profile, at the two token "
                   "counts the forecast covers. Steps here are from the profiled runs.")
            yield ""
            yield from table(["Configuration", "Exposed, forecast", "Exposed, measured", "Step, forecast",
                              "Step, measured", "Share, forecast", "Share, measured"], rows)
            yield ""
        sweep = defaultdict(dict)
        for key, s in measured.items():
            c = parse(key)
            if c["mode"] == "fsdp" and c["recipe"] == "baseline" and c["seq"] == 1024:
                sweep[c["tokens"]][c["cards"]] = s["worst_ms"]
        rows = []
        for tokens, by_cards in sorted(sweep.items()):
            if 8 not in by_cards or len(by_cards) < 2:
                continue
            base = (by_cards[8] - s2["margin_ms"]) * rates[8]["gather_embed"]
            for cards in sorted(by_cards, reverse=True):
                rest = by_cards[cards] - s2["margin_ms"]
                rows.append([f"{tokens:,}", cards, f'{rates[cards]["gather_embed"]:.1f}', f"{by_cards[cards]:.2f}",
                             f"{rest:.2f}", f'{rest * rates[cards]["gather_embed"] / base:.2f}'])
        if rows:
            yield "## Does exposed time follow the bandwidth?"
            yield ""
            yield (f"FSDP on 16 shards. Stage 2's margin M = {s2['margin_ms']:.2f} ms is subtracted from the most "
                   "exposed GPU's time. If the rest is the two end collectives moving at the measured rate, then "
                   "rest × bandwidth is the same for every card count. The last column is that product relative "
                   "to eight cards; the prediction was within 30% of 1.")
            yield ""
            yield from table(["Tokens/GPU", "Cards", "Gather bandwidth GB/s", "Most exposed ms", "Minus M",
                              "Rest × bandwidth, relative"], rows)
            yield ""

    comm = []
    for p in sorted((data / "breakdowns" / "comm").glob("s3-*.json")):
        d = json.loads(p.read_text())
        if d["run_id"] in skipped:
            continue
        g, clocks = layout(d["run_id"])
        s = summarize(d, g, clocks)
        comm.append([d["run_id"], s["collectives"] if s["collectives"] % 1 else int(s["collectives"]),
                     f'{s["floor_gather_ms"]:.2f}', f'{s["floor_scatter_ms"]:.2f}', f'{s["floor_reduce_ms"]:.2f}',
                     f'{s["kernel_median_ms"]:.2f}', f'{s["exposed_first_gather_ms"]:.2f}',
                     f'{s["exposed_last_scatter_ms"]:.2f}', f'{s["exposed_floor_ms"]:.2f}',
                     f'{s["exposed_max_ms"]:.2f}', f'{s["end_spread_us"]:.0f}'])
    if comm:
        yield "## Collectives per step"
        yield ""
        yield ("From the per-collective files. Floor adds up the shortest duration of each collective across the "
               "ranks that run it together: all 16 for fsdp, the eight of one node for hsdp (averaged over the two "
               "nodes; the all-reduce between replicas is taken the same way, as the shortest seen on a node). "
               "It bounds the transfer from above. First gather and last scatter are the least exposed time of "
               "those two collectives. End spread is how far apart the ranks of one node record the end of the "
               "same collective, median over collectives, in microseconds.")
        yield ""
        yield from table(["Configuration", "Collectives", "Floor gather", "Floor scatter", "Floor all-reduce",
                          "Kernel time, median rank", "First gather", "Last scatter", "Least-exposed sum",
                          "Most exposed rank", "End spread µs"], comm)
        yield ""
    if losses:
        yield "## Matched loss checks"
        yield ""
        yield from table(["Run", "Mean of final 20 steps", "Within 1%"], losses)
        yield ""
    rows = [[r[k] for k in ("run_id", "steps_timed", "step_ms_p10", "step_ms_median", "step_ms_p90")]
            for key, rs in list(groups.items()) + list(alone.items()) if key.startswith("s3-") for r in rs]
    if rows:
        yield "## Individual timing runs"
        yield ""
        yield from table(["Run", "Steps", "p10", "Median", "p90"], rows)


def largest(doc: dict, count: int = 6) -> list[list]:
    """The collectives with the most least-exposed time, by position: where the unhidden time sits."""
    g, clocks = layout(doc["run_id"])
    steps = per_collective(doc, g, clocks)
    n = len(steps[0])
    mean = [dict(position=i, op=steps[0][i]["op"], floor=sum(s[i]["floor"] for s in steps) / len(steps) / 1e3,
                 least=sum(s[i]["least_exposed"] for s in steps) / len(steps) / 1e3) for i in range(n)]
    return [[m["position"] + 1, n, m["op"], f'{m["floor"]:.2f}', f'{m["least"]:.2f}']
            for m in sorted(mean, key=lambda m: -m["least"])[:count]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--extract", action="store_true", help="Read the raw traces and write the per-collective files")
    parser.add_argument("--largest", metavar="RUN_ID", help="List the collectives of one run with the most unhidden time")
    args = parser.parse_args()
    target = Path("data/breakdowns/comm")
    if args.extract:
        target.mkdir(parents=True, exist_ok=True)
        for folder in sorted(Path("traces").glob("s3-*")):
            out = target / f"{folder.name}.json"
            if out.exists():
                print("kept", out)
                continue
            out.write_text(json.dumps(extract(folder, parse(folder.name)["gpus"])))
            print("wrote", out)
    elif args.largest:
        print("\n".join(table(["Position", "Of", "Collective", "Floor ms", "Least exposed ms"],
                              largest(json.loads((target / f"{args.largest}.json").read_text())))))
    else:
        print("\n".join(render()))
