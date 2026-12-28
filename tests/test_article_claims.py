"""Recalculate the headline comparisons from the released measurements, on CPU."""
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean, median

from analysis.call_samples import read
from analysis.contend_report import render
from analysis.node_forecast import prediction, rates
from analysis.node_report import rank_stats

DATA = Path("data")


def runs():
    with (DATA / "runs.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    by_id = {row["run_id"]: row for row in rows}
    assert len(by_id) == len(rows) == 284
    return by_id


def profile(stem):
    return json.loads((DATA / "breakdowns" / f"{stem}.json").read_text())


def test_weak_scaling_and_single_card_control():
    rows = runs()
    for kind, count, expected in [
        ("node-n1g8-c8", 1, 115.2),
        ("pair-n2g16-c8", 1, 116.6),
        ("fsdp-n4g32-c8", 2, 120.8),
        ("fsdp-n4g32-c1", 1, 258.9),
    ]:
        stem = f"s4-{kind}-baseline-s1024-t4096"
        group = [rows[f"{stem}-r{i+1}"] for i in range(count)]
        assert all(int(r["global_batch_tokens"]) == 4096 * int(r["gpus"]) for r in group)
        assert round(mean(float(r["step_ms_median"]) for r in group), 1) == expected


def test_crossover_and_exposed_share_are_separate_calculations():
    _, seconds, _, crossover = prediction(8, dict(rates(DATA / "nvlink", 8)))
    assert (round(1000 * seconds, 2), round(crossover)) == (27.60, 1397)
    observed = []
    for tokens in (4096, 8192, 12288, 16384):
        trace = profile(f"s2-always-g8-baseline-s1024-t{tokens}")
        observed.append(round(100 * rank_stats(trace)[-1], 2))
    assert observed == [20.09, 6.15, 4.91, 3.84]


def test_single_gpu_throughput():
    rows = runs()

    def throughput(recipe):
        return median(float(rows[f"t2-{recipe}-flex-b4-r{i}"]["tokens_per_s_per_gpu"])
                      for i in (1, 2, 3))

    bf16, fp8 = throughput("compile"), throughput("fp8")
    assert (round(bf16), round(fp8)) == (53756, 42823)
    assert round(100 * (fp8 / bf16 - 1), 1) == -20.3


def test_fixed_batch_layouts_and_communication_split():
    rows = runs()
    for name, ms, split in [
        ("fsdp", 516.9, (302, 21)),
        ("hsdp", 547.2, None),
        ("tp2", 558.6, None),
        ("tp4", 616.0, None),
        ("tp8", 692.6, (155, 205)),
    ]:
        stem = f"s5-{name}-n2g16-c8-8b-s4096-t4096"
        group = [rows[f"{stem}-r{i}"] for i in (1, 2)]
        assert all(int(r["global_batch_tokens"]) == 65536 for r in group)
        assert round(mean(float(r["step_ms_median"]) for r in group), 1) == ms
        if split:
            ranks = profile(stem)["ranks"]
            assert len(ranks) == 16
            assert tuple(round(mean(rank["mean"][field] for rank in ranks))
                         for field in ("overlapped_comm_ms", "exposed_comm_ms")) == split


def test_8b_matched_matrix_calls():
    folder = DATA / "calls" / "s5-fsdp-n2g16-c8-8b-s4096-t4096"
    beside, alone = defaultdict(list), defaultdict(list)
    for rank in range(0, 16, 2):
        for pos, kernel, us, overlap in read(folder / f"rank{rank}.csv"):
            if overlap > 0.8:
                beside[pos, kernel].append(us)
            elif overlap < 0.2:
                alone[pos, kernel].append(us)
    both = [k for k in beside if len(beside[k]) >= 3 and len(alone[k]) >= 3]
    assert len({k[0] for k in set(beside) | set(alone)}) == 483
    assert len(both) == 76
    totals = [sum(median(samples[k]) for k in both) / 1000 for samples in (alone, beside)]
    assert [round(t, 1) for t in totals] == [25.7, 33.3]
    assert round(totals[1] / totals[0], 2) == 1.30


def test_contention_report_from_numeric_samples():
    rebuilt = "\n".join(render(traces=Path("no-raw-traces")))
    assert rebuilt.strip() == Path("notes/CONTENTION.md").read_text().strip()
