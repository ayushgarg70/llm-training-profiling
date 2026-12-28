"""Extract only the numeric measurements for the two overlap comparisons.

python -m analysis.call_samples --out data/calls     # requires original local traces
"""
import argparse
import csv
from pathlib import Path

SAMPLES = {
    "s2-replicate-g1-baseline-s1024-t4096": 1,
    "s2-always-g8-baseline-s1024-t4096": 8,
    "s6-solo-g1-baseline-s1024-t4096": 1,
    "s6-solo-g8-baseline-s1024-t4096": 8,
    "s6-always-g8-baseline-s1024-t4096": 8,
    "s6-solo-g1-baseline-s1024-t16384": 1,
    "s6-always-g8-baseline-s1024-t16384": 8,
    "s5-fsdp-n2g16-c8-8b-s4096-t4096": 8,
}


def extract(folder):
    from analysis.open_questions import calls
    ids = {}
    for run, nranks in SAMPLES.items():
        target = folder / run
        target.mkdir(parents=True, exist_ok=True)
        for i in range(nranks):
            rank = i*2 if run.startswith("s5-") else i
            src = Path("traces") / run / "iteration_35" / f"rank{rank}_trace.json.gz"
            events = calls(src)
            n = 483 if run.startswith("s5-") else 243
            assert len(events) == n * (12 if run.startswith("s6-") else 3)
            with (target/f"rank{rank}.csv").open("x",newline="") as f:
                writer = csv.writer(f,lineterminator="\n")
                writer.writerow(["step","position","kernel_id","duration_us","overlap_fraction"])
                for j,(pos,kernel,dt,frac) in enumerate(events):
                    assert pos == j % n and dt > 0 and 0 <= frac <= 1.000001
                    writer.writerow([j//n,pos,ids.setdefault(kernel,len(ids)),float(dt),float(frac)])
        print(run, flush=True)


def read(path):
    with path.open(newline="") as f:
        return [(int(r["position"]),int(r["kernel_id"]),float(r["duration_us"]),
                 float(r["overlap_fraction"])) for r in csv.DictReader(f)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/calls"))
    extract(parser.parse_args().out)
