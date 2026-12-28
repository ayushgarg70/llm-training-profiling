"""Freeze the second session's timing forecast using only the first pilot's nine calibration runs."""
import csv
from pathlib import Path
from statistics import median

from analysis.predict import LLAMA_1B, compute_seconds


def calibration(rows):
    def center(group, key):
        return median(float(rows[f"{group}-r{r}"][key]) for r in (1, 2, 3))

    floor = median(center(f"s1-control-baseline-flex-s1024-t{t}", "step_ms_median") for t in (1024, 2048))
    return floor, center("t1-base-flex-b4", "mfu_bf16")


def predictions(floor, utilization):
    for tokens in (512, 4096, 8192, 16384):
        seq = min(tokens, 1024)
        original = 1000 * compute_seconds(LLAMA_1B, seq, tokens, .30)
        compute_ms = 1000 * compute_seconds(LLAMA_1B, seq, tokens, utilization)
        yield tokens, seq, original, compute_ms, max(floor, compute_ms)


def comparison(runs):
    rows = {r["run_id"]: r for r in runs if int(r["steps_timed"]) >= 50 and not r["final_loss"]}
    try:
        floor, utilization = calibration(rows)
    except KeyError:
        return
    for tokens, seq, original, _, calibrated in predictions(floor, utilization):
        ids = [f"s1-control-baseline-flex-s{seq}-t{tokens}-r{i}" for i in (1, 2, 3)]
        if not all(i in rows for i in ids):
            continue
        measured = median(float(rows[i]["step_ms_median"]) for i in ids)
        yield [f"{tokens:,}", f"{seq:,}", f"{measured:.2f}", f"{original:.2f}",
               f"{original-measured:+.2f}", f"{calibrated:.2f}", f"{calibrated-measured:+.2f}"]


def forecast(data: Path):
    from analysis.pilot_report import table

    with (data / "runs.csv").open(newline="") as f:
        rows = {r["run_id"]: r for r in csv.DictReader(f)}
    excluded = data / "excluded_runs.csv"
    if excluded.exists():
        with excluded.open(newline="") as f:
            for r in csv.DictReader(f):
                rows.pop(r["run_id"], None)

    floor, utilization = calibration(rows)
    yield f"Observed small-batch floor {floor:.3f} ms. Large-batch reference {utilization:.2%} BF16 MFU."
    yield ""
    estimates = []
    for tokens, seq, _, compute_ms, calibrated in predictions(floor, utilization):
        estimates.append([f"{tokens:,}", f"{seq:,}", f"{compute_ms:.2f}", f"{calibrated:.2f}"])
    yield from table(["Tokens", "Sequence", "Compute only (ms)", "With floor (ms)"], estimates)


if __name__ == "__main__":
    print("\n".join(forecast(Path("data"))))
