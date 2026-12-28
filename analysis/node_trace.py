"""Check every rank before accepting a Stage 2 profile. Preserve raw traces if attribution fails."""
import argparse
import json
from pathlib import Path
from analysis.breakdown import breakdown


def analyze(folder, ranks, steps=3, solo=False):
    # Compare as sets and walk in rank order: sorted names put rank10 before rank2.
    files = set(folder.glob("iteration_*/rank*_trace.json.gz"))
    expected = [folder / "iteration_35" / f"rank{i}_trace.json.gz" for i in range(ranks)]
    if files != set(expected):
        raise ValueError(f"Expected exactly {ranks} rank traces for {folder.name} at step 35")
    results = []
    for rank, path in enumerate(expected):
        trace = breakdown(path, align_gpu=True)
        if trace["steps"] != steps or any(r["step_ms"] <= r["idle_ms"] for r in trace["per_step"]):
            raise ValueError(f"Invalid GPU windows on rank {rank}")
        comm = trace["mean"]["exposed_comm_ms"] + trace["mean"]["overlapped_comm_ms"]
        if ranks > 1 and not solo and comm <= 0:
            raise ValueError(f"No NCCL activity classified on rank {rank}. Inspect the trace.")
        if solo and comm > 0:
            raise ValueError(f"NCCL activity in an independent one-GPU process (rank {rank}). Inspect the trace.")
        results.append(dict(rank=rank, **trace))
    return dict(run_id=folder.name, ranks=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--ranks", type=int, choices=(1, 2, 4, 8, 16, 32), required=True)
    parser.add_argument("--steps", type=int, default=3, help="profiled steps each trace must hold")
    parser.add_argument("--solo", action="store_true",
                        help="the ranks are independent one-GPU processes (launch/solo.sh): no communication may appear")
    args = parser.parse_args()
    target = Path("data/breakdowns") / f"{args.folder.name}.json"
    result = analyze(args.folder, args.ranks, args.steps, args.solo)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and json.loads(target.read_text()) != result:
        raise ValueError(f"Conflicting breakdown {target}")
    if not target.exists():
        tmp = Path("outputs") / f"{target.name}.tmp"
        tmp.write_text(json.dumps(result, indent=1))
        tmp.replace(target)
    for row in result["ranks"]:
        print("Rank", row["rank"], "exposed", row["mean"]["exposed_comm_ms"], "ms")
