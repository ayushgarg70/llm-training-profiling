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
    assert len(by_id) == len(rows) == 335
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


def test_fp8_control_steps_and_waterfall():
    from analysis.fp8_controls import RECIPES

    t9 = {k: row for k, row in runs().items() if row["experiment"] == "T9"}
    assert len(t9) == 26
    expected = {
        "compile": (305.6, 47.03), "compile-casts": (306.1, 47.03),
        "fp8-small": (309.8, 42.03), "fp8-nohead": (319.8, 41.03),
        "fp8-head": (366.3, 63.00), "fp8-filter": (385.7, 62.00), "fp8": (381.3, 57.00),
    }
    medians = {}
    for recipe, pair in expected.items():
        group = [t9[f"s7-{recipe}-flex-b4-r{i}"] for i in (1, 2, 3)]
        _, layers, casts = RECIPES[recipe]
        for row in group:
            assert (row["steps_timed"], row["global_batch_tokens"]) == ("60", "16384")
            assert row["notes"] == f"float8_layers={layers}/81 precision_casts={casts}"
        medians[recipe] = median(float(r["step_ms_median"]) for r in group)
        assert (round(medians[recipe], 1), median(float(r["peak_mem_alloc_gb"]) for r in group)) == pair
    gap = {key: ms - medians["compile"] for key, ms in medians.items()}
    blocks, head, total = gap["fp8-nohead"], gap["fp8-head"], gap["fp8"]
    assert [round(x, 1) for x in (blocks, head, total - blocks - head, total)] == [14.3, 60.8, 0.7, 75.7]
    assert round(100 * head / total) == 80
    assert round(100 * blocks / medians["compile"], 1) == 4.7
    assert round(gap["fp8-filter"] - total, 1) == 4.4
    assert round(gap["fp8-filter"], 1) == 80.2
    assert round(head + blocks - gap["fp8-small"], 1) == 70.8
    assert round(gap["compile-casts"], 1) == 0.5


def test_fp8_loss_coverage():
    t9 = {k: r for k, r in runs().items() if r["experiment"] == "T9" and r["final_loss"]}
    expected = {"base": 0.0, "compile": 0.16, "compile-casts": 0.24, "fp8-filter": 0.92, "fp8": 0.90}
    assert len(t9) == len(expected)
    ref = float(t9["s7-base-flex-b4-loss"]["final_loss"])
    for name, delta in expected.items():
        row = t9[f"s7-{name}-flex-b4-loss"]
        assert row["steps_timed"] == "380"
        assert round(100 * (float(row["final_loss"]) / ref - 1), 2) == delta
        if name != "base":
            assert row["parity_ok"] == "True"


def test_fp8_profile_aggregates_and_report():
    from analysis import fp8_controls as controls

    data = json.loads(controls.AGGREGATES.read_text())
    assert set(data) == {run for _, run in controls.PROFILES}
    for name, run in controls.PROFILES:
        stats = data[run]
        assert stats["steps"] == 3
        layers = controls.RECIPES[name.split()[0]][1]
        assert stats["fp8_calls"] == 3 * 3 * layers
        assert stats["bf16_calls"] == 3 * 3 * (81 - layers)

    def duration(recipe, group):
        calls = controls.kernels_by_name(data[f"s7-{recipe}-flex-b4"])
        return sum(ms for (category, _), (_, ms) in calls.items() if category == group)

    for recipe, group, expected in [
        ("fp8-head", "matmul", -15.4), ("fp8-head", "plain", 80.6),
        ("fp8-nohead", "matmul", -58.5), ("fp8-nohead", "compiled", 78.4),
    ]:
        assert round(duration(recipe, group) - duration("compile", group), 1) == expected
    assert "\n".join(controls.render()) + "\n" == Path("notes/FP8_CONTROLS.md").read_text()


def test_original_pilot_keeps_its_own_calibration():
    from analysis.pilot_report import render as pilot

    assert "\n".join(pilot(DATA)) + "\n" == Path("notes/RESULTS.md").read_text()


def test_t10_head_timing_controls():
    from analysis.fp8_head import RECIPES

    t10 = {key: row for key, row in runs().items() if row["experiment"] == "T10"}
    assert len(t10) == 25
    expected = {
        "compile": (308.0, 47.03), "fp8-head": (368.3, 63.00),
        "compile-chead": (308.8, 47.03), "fp8-head-chead": (300.4, 47.00),
        "fp8-chead": (316.1, 41.00), "fused": (343.7, 61.04), "fp8-blocks-eager": (715.2, 61.04),
    }
    times = {}
    for name, pair in expected.items():
        _, layers, head, blocks, _ = RECIPES[name]
        group = [t10[f"s8-{name}-flex-b4-r{i}"] for i in (1, 2, 3)]
        casts, compiled = ("on" if layers else "off"), ("yes" if head else "no")
        for row in group:
            assert (row["steps_timed"], row["global_batch_tokens"], row["compile"]) == ("60", "16384", str(blocks))
            assert row["notes"] == f"float8_layers={layers}/81 precision_casts={casts} head_compiled={compiled}"
        times[name] = median(float(r["step_ms_median"]) for r in group)
        assert (round(times[name], 1), median(float(r["peak_mem_alloc_gb"]) for r in group)) == pair

    bf16, both = times["compile"], times["compile-chead"]
    before, after, all_layers = times["fp8-head"], times["fp8-head-chead"], times["fp8-chead"]
    assert [round(x, 1) for x in (before - bf16, before - after, both - bf16)] == [60.4, 67.9, 0.8]
    assert [round(ref - after, 1) for ref in (bf16, both)] == [7.6, 8.4]
    assert [round(all_layers - ref, 1) for ref in (bf16, both)] == [8.2, 7.4]
    assert round(100 * (1 - after / bf16), 1) == 2.5


def test_t10_loss_comparisons():
    ref = "s8-base-flex-b4-loss"
    rows = runs()
    baseline = float(rows[ref]["final_loss"])
    assert baseline == 6.26305 and rows[ref]["steps_timed"] == "380"
    for recipe, expected in [("compile-chead", 0.16), ("fp8-head-chead", 0.91), ("fp8-chead", 0.94)]:
        row = rows[f"s8-{recipe}-flex-b4-loss"]
        assert (row["steps_timed"], row["parity_baseline"], row["parity_ok"]) == ("380", ref, "True")
        assert round(100 * (float(row["final_loss"]) / baseline - 1), 2) == expected


def test_t10_kernel_calls_and_profile_totals():
    from analysis import fp8_head as head

    records = json.loads(head.AGGREGATES.read_text())
    assert set(records) == set(head.PROFILES.values())
    groups = {}
    for name, run in head.PROFILES.items():
        record = records[run]
        aligned = profile(f"aligned/{run}.rank0_trace")
        assert record["steps"] == aligned["steps"] == 3
        assert sum(k["calls"] for k in record["kernel_totals"]) == sum(aligned["gpu_events_per_step"])
        groups[name] = head.by_group(head.by_name(record))

    # Only the head accounts for the nine exceptionally long calls across these three steps.
    for name, expected in [("compile-chead", 32.5), ("fp8-head-chead", 18.0)]:
        record = records[head.PROFILES[name]]
        calls = [k["duration_us"] for k in record["longest_matmul_calls"]]
        assert len(calls) == 12 and calls[8] > 5 * calls[9]
        assert round(sum(calls[:9]) / 3000, 1) == expected
        assert all(k["name"] != "copy of an FP8 tensor" for k in record["kernel_totals"])

    for name, ref, part, expected in [
        ("fp8-head", "compile", "head", 16.8), ("fp8-head-chead", "compile-chead", "head", 2.3),
        ("fp8-nohead", "compile", "blocks", 3.4), ("fp8-blocks-eager", "fused", "blocks", 18.5),
    ]:
        delta = {k: groups[name][k] - groups[ref][k] for k in head.GROUPS}
        other = delta["plain"] + delta["compiled"]
        assert round(other / head.elements()[part], 1) == expected
        if name == "fp8-head-chead":
            assert (round(delta["matmul"], 1), round(other, 1)) == (-17.3, 11.0)
