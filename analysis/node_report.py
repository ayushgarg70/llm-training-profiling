"""Generate the Stage 2 report from recorded timings and validated per-rank traces."""
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median

from analysis.node_forecast import render as forecast
from analysis.pilot_report import table

POINTS = (512, 1024, 2048, 4096, 8192, 16384)


def rank_stats(trace):
    ranks = trace["ranks"]
    world = 1 if trace["run_id"] == "s2-replicate-g1-baseline-s1024-t4096" else 8
    if sorted(r["rank"] for r in ranks) != list(range(world)) or any(r["steps"] != 3 for r in ranks):
        raise ValueError(f"Incomplete trace {trace['run_id']}")
    means = [r["mean"] for r in ranks]
    fractions = [r["exposed_comm_ms"] / r["step_ms"] for r in means]
    if any(not 0 <= f <= 1 for f in fractions):
        raise ValueError("Invalid exposed fraction")
    return (median(r["step_ms"] for r in means), median(r["exposed_comm_ms"] for r in means),
            median(r["overlapped_comm_ms"] for r in means), median(fractions), max(fractions))


def crossing(points, *, midpoint=False):
    # Sequence length is fixed at 1024 for the main comparison.
    grid = sorted((*POINTS[1:], 12288)) if midpoint else POINTS[1:]
    if any(t not in points for t in grid):
        return "The fixed-length sweep is incomplete."
    for i, t in enumerate(grid):
        if all(points[n] <= .05 for n in grid[i:]):
            if not i:
                return f"The first tested point already meets the criterion at {t:,} tokens/GPU. The lower bound is unknown."
            return f"The sustained 5% crossing lies above {grid[i-1]:,} and at or below {t:,} tokens/GPU on this grid."
    return "No sustained crossing through 16,384 tokens/GPU."


def render(data):
    yield "# One node with eight H100s"
    yield ""
    yield "Generated with `python -m analysis.node_report`. All timings are in milliseconds."
    yield ""
    yield "## NVLink calibration"
    yield ""
    yield ("Bus bandwidth comes from 128 MiB all-gathers and 256 MiB reduce-scatters and all-reduces. "
           "Communication times and crossover counts are model predictions. See [the original forecasts](PREDICTIONS.md).")
    yield ""
    yield from forecast(data / "nvlink")
    yield ""
    exclude = data / "excluded_runs.csv"
    skipped = set()
    if exclude.exists():
        with exclude.open(newline="") as f:
            skipped = {r["run_id"] for r in csv.DictReader(f)}
    groups, losses = defaultdict(list), []
    with (data / "runs.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            if row["run_id"] in skipped or row["experiment"] not in ("T1-control","T3"):
                continue
            if row["data"] != "shards" or row["clock"] != "cuda_event" or int(row["steps_timed"]) < 50:
                continue
            if row["final_loss"]:
                losses.append([row["run_id"], row["final_loss"], row["parity_ok"] or "reference"])
            else:
                groups[row["run_id"].rsplit("-r", 1)[0]].append(row)
    timing = []
    for key, rows in sorted(groups.items()):
        if not key.startswith("s2-"):
            continue
        r = rows[0]
        n, seq = int(r["tokens_per_gpu_per_microstep"]), int(r["seq_len"])
        step, rate, mem = [median(float(x[k]) for x in rows) for k in
                           ("step_ms_median", "tokens_per_s_per_gpu", "peak_mem_alloc_gb")]
        reference = (f"s2-replicate-g1-compile-s{seq}-t{n}" if r["compile"] == "True" else
                     f"s1-control-baseline-flex-s{seq}-t{n}")
        if n == 12288:
            reference = "s2-replicate-g1-baseline-s1024-t12288"
        controls = groups.get(reference, [])
        efficiency = "—"
        if controls and key != reference:
            efficiency = f'{rate / median(float(x["tokens_per_s_per_gpu"]) for x in controls):.2%}'
        timing.append([key, len(rows), f"{step:.3f}", f"{rate:,.0f}", f"{rate*int(r['gpus']):,.0f}",
                       efficiency, f"{mem:.2f}"])
    if timing:
        yield "## Training throughput"
        yield ""
        yield ("Medians across runs. Efficiency compares per-GPU throughput to a single GPU at the same "
               "recipe, sequence length and local batch. Replicate uses TorchTitan with shard degree one. "
               "Always and never describe whether FSDP reshards weights after forward. "
               "The original baseline controls remain the denominator at their measured shapes. "
               "The additional 12,288-token point uses a single-rank control on this node.")
        yield ""
        yield from table(["Configuration","Runs","Step","Tokens/s/GPU","Total tokens/s","Efficiency","Peak GiB"], timing)
        yield ""
    profiles, points, phases = [], {}, []
    for p in sorted((data / "breakdowns").glob("s2-*.json")):
        d = json.loads(p.read_text())
        key = d["run_id"]
        if key in skipped:
            continue
        step, exposed, overlap, mid, worst = rank_stats(d)
        if key.endswith("-s1024-t4096"):
            phases.append([key, *[f'{median(r["mean"][f"{field}_ms"] for r in d["ranks"]):.2f}'
                                  for field in ("step", "matmul", "attention", "optimizer", "memcpy",
                                                "other", "exposed_comm", "idle")]])
        profiles.append([key, f"{step:.2f}", f"{exposed:.2f}", f"{overlap:.2f}", f"{mid:.2%}", f"{worst:.2%}"])
        if key.startswith("s2-always-g8-baseline-"):
            points[int(key.rsplit("-t", 1)[1])] = worst
    if profiles:
        yield "## Communication visible in separate profiles"
        yield ""
        yield ("Three profiled steps per rank. Durations are medians of rank means. Fractions divide mean "
               "exposed NCCL time by mean step time on that rank. The crossing uses the maximum across "
               "eight ranks and requires all higher tested points to pass as well. The 512-token run has "
               "a shorter sequence and is considered separately.")
        yield ""
        yield from table(["Configuration","Step","Exposed","Overlapped","Median exposed","Worst exposed"],profiles)
        yield ""
        yield crossing(points)
        yield ""
        if 12288 in points:
            yield "With the additional midpoint included, the result is as follows."
            yield ""
            yield crossing(points, midpoint=True)
            yield ""
    if phases:
        yield "## Where the time goes at 4,096 tokens per GPU"
        yield ""
        yield "Medians of rank means from separate profiles. Column medians can come from different ranks."
        yield ""
        yield from table(["Configuration","Step","Matrix","Attention","Optimizer","Copy","Other","Exposed","Idle"], phases)
        yield ""
    if losses:
        yield "## Matched loss checks"
        yield ""
        yield from table(["Run","Mean of final 20 steps","Within 1%"], losses)
        yield ""
    yield "## Individual timing runs"
    yield ""
    yield from table(["Run","Steps","p10","Median","p90"], [
        [r[k] for k in ("run_id","steps_timed","step_ms_p10","step_ms_median","step_ms_p90")]
        for key, rows in groups.items() if key.startswith("s2-") for r in rows])


if __name__ == "__main__":
    print("\n".join(render(Path("data"))))
