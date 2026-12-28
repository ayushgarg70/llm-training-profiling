"""Where one training step's time goes on the GPU, from a PyTorch-profiler (Kineto) Chrome trace.

    python -m analysis.breakdown traces/<run_id>/rank0_trace.json.gz --run-id <run_id> [--out data/breakdowns]

Every GPU kernel inside the profiled steps is put in a category by name (`RULES`), and the step is split into
parts that add up to the step time:

    matmul + attention + optimizer + other kernels   time when compute kernels run
    exposed communication                            NCCL kernels running while no compute kernel runs
    idle                                             no kernel running at all (CPU overhead, waiting on data or peers)

and, reported next to them because it is not extra time:

    overlapped communication                         NCCL kernels running at the same time as compute

The split uses intervals on the GPU timeline, so two kernels on different streams are never counted twice.
Kernels that match no rule go to "other" and are listed by name, largest first: review that list on every
new trace. The rules below were written before any real trace existed and must be checked against the first one.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
from collections import defaultdict
from pathlib import Path

Interval = tuple[float, float]

# First match wins. Kernel names as Kineto reports them (demangled or not).
RULES: list[tuple[str, re.Pattern]] = [
    ("communication", re.compile(r"ncclDevKernel|ncclKernel", re.I)),
    ("attention", re.compile(r"flash|fmha|flex_attention|triton_.*attn|scaled_dot_product", re.I)),
    ("matmul", re.compile(r"gemm|cutlass|sgemm|gemv|xmma|matmul|^nvjet_sm90_(?:qq)?tst_", re.I)),
    ("memcpy", re.compile(r"^Memcpy|^Memset", re.I)),
]
COMPUTE = ("matmul", "attention", "optimizer", "memcpy", "other")
OPTIMIZER_SPAN = re.compile(r"Optimizer\.step")
STEP_SPAN = re.compile(r"^ProfilerStep#(\d+)$")


def classify(name: str) -> str:
    for category, pattern in RULES:
        if pattern.search(name):
            return category
    return "other"


def union(intervals: list[Interval]) -> list[Interval]:
    out: list[Interval] = []
    for start, end in sorted(intervals):
        if out and start <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], end))
        else:
            out.append((start, end))
    return out


def length(intervals: list[Interval]) -> float:
    return sum(end - start for start, end in intervals)


def intersect(a: list[Interval], b: list[Interval]) -> list[Interval]:
    """Intersection of two sorted, non-overlapping interval lists."""
    out, i, j = [], 0, 0
    while i < len(a) and j < len(b):
        start, end = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if start < end:
            out.append((start, end))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out


def clip(intervals: list[Interval], window: Interval) -> list[Interval]:
    return [(max(s, window[0]), min(e, window[1])) for s, e in intervals if e > window[0] and s < window[1]]


def load(trace_path: Path) -> tuple[list[dict], list[Interval], list[Interval], dict[int, Interval]]:
    """Kernels, step windows, optimizer windows (CPU side) and the CPU launch window of each correlation id."""
    opener = gzip.open if trace_path.suffix == ".gz" else open  # TorchTitan writes rank<N>_trace.json.gz
    with opener(trace_path, "rt") as f:
        events = json.load(f)
    events = events["traceEvents"] if isinstance(events, dict) else events
    kernels, steps, optimizer_spans, launches = [], {}, [], {}
    for e in events:
        if e.get("ph") != "X":
            continue
        cat, name, window = e.get("cat", ""), e.get("name", ""), (e["ts"], e["ts"] + e["dur"])
        if cat in ("kernel", "gpu_memcpy", "gpu_memset"):
            kernels.append({"name": name, "window": window, "correlation": e.get("args", {}).get("correlation")})
        elif cat == "user_annotation" and (m := STEP_SPAN.match(name)):
            steps[int(m.group(1))] = window
        elif cat == "user_annotation" and OPTIMIZER_SPAN.search(name):
            optimizer_spans.append(window)
        elif cat in ("cuda_runtime", "cuda_driver") and "correlation" in e.get("args", {}):
            launches[e["args"]["correlation"]] = window
    return kernels, [steps[k] for k in sorted(steps)], optimizer_spans, launches


def align_single_gpu(kernels, steps, launches):
    """Identify GPU work by its CPU launch, including graph replays and driver API launches.

    Use only for serial, single-device steps. A profiler can start with work already in
    flight and finish collecting GPU events well after the last CPU annotation.
    """
    groups = [[] for _ in steps]
    unassigned = []
    for kernel in kernels:
        launch = launches.get(kernel["correlation"])
        for i, (start, end) in enumerate(steps):
            if launch and start <= launch[0] < end:
                groups[i].append(kernel)
                break
        else:
            unassigned.append(kernel)
    if not all(groups):
        raise ValueError("Missing correlated GPU activity for a step")
    bounds = [(min(k["window"][0] for k in group), max(k["window"][1] for k in group))
              for group in groups]
    if any(a[1] > b[0] for a, b in zip(bounds, bounds[1:])):
        raise ValueError("GPU steps overlap, cannot infer serial boundaries")
    if any(k["window"][1] > bounds[0][0] and k["window"][0] < bounds[-1][1] for k in unassigned):
        raise ValueError("Unassigned GPU activity inside the measured steps")
    # Include dispatch gaps between steps, and stop at the final completed kernel.
    windows = [(a[0], b[0]) for a, b in zip(bounds, bounds[1:])] + bounds[-1:]
    diagnostics = {
        "gpu_events_per_step": [len(group) for group in groups],
        "outside_events": len(unassigned),
        "start_delay_ms": [(w[0]-s[0])/1000 for w, s in zip(windows, steps)],
    }
    return [k for group in groups for k in group], windows, diagnostics


def breakdown(trace_path: Path, *, align_gpu=False) -> dict:
    kernels, steps, optimizer_spans, launches = load(trace_path)
    if not steps:
        raise ValueError(f"{trace_path}: no ProfilerStep#N spans; was the trace taken with the PyTorch profiler's step()?")
    diagnostics = {}
    if align_gpu:
        kernels, steps, diagnostics = align_single_gpu(kernels, steps, launches)

    def launched_in_optimizer(kernel: dict) -> bool:
        launch = launches.get(kernel["correlation"])
        return launch is not None and any(s <= launch[0] < e for s, e in optimizer_spans)

    by_category: dict[str, list[Interval]] = defaultdict(list)
    other_names: dict[str, float] = defaultdict(float)
    for k in kernels:
        category = classify(k["name"])
        if category != "communication" and launched_in_optimizer(k):
            category = "optimizer"  # a kernel belongs to the optimizer if the CPU launched it inside Optimizer.step
        by_category[category].append(k["window"])
        if category == "other":
            other_names[k["name"]] += k["window"][1] - k["window"][0]

    per_step = []
    for window in steps:
        cats = {c: union(clip(by_category[c], window)) for c in (*COMPUTE, "communication")}
        compute = union([iv for c in COMPUTE for iv in cats[c]])
        comm = cats["communication"]
        overlapped = length(intersect(comm, compute))
        busy = length(union(compute + comm))
        step = window[1] - window[0]
        part = {c: length(cats[c]) for c in COMPUTE}
        # Compute kernels on different streams can overlap each other; scale so the compute parts sum to the
        # time compute was actually running, and report how much was folded.
        raw = sum(part.values())
        scale = length(compute) / raw if raw else 1.0
        row = {f"{c}_ms": part[c] * scale / 1e3 for c in COMPUTE}
        row.update(
            step_ms=step / 1e3,
            exposed_comm_ms=(length(comm) - overlapped) / 1e3,
            overlapped_comm_ms=overlapped / 1e3,
            idle_ms=(step - busy) / 1e3,
            compute_overlap_folded_ms=(raw - length(compute)) / 1e3,
        )
        per_step.append(row)

    keys = per_step[0].keys()
    mean = {k: sum(r[k] for r in per_step) / len(per_step) for k in keys}
    total_other = sum(other_names.values()) or 1.0
    return {
        **diagnostics,
        "trace": trace_path.name,
        "steps": len(per_step),
        "mean": mean,
        "per_step": per_step,
        "comm_overlap_fraction": mean["overlapped_comm_ms"] / (mean["overlapped_comm_ms"] + mean["exposed_comm_ms"]) if mean["overlapped_comm_ms"] + mean["exposed_comm_ms"] else None,
        "other_kernels": [{"name": n, "ms": t / 1e3, "share_of_other": t / total_other} for n, t in sorted(other_names.items(), key=lambda kv: -kv[1])[:40]],
    }


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("trace", type=Path)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--expected-steps", type=int)
    ap.add_argument("--align-gpu", action="store_true", help="Align serial GPU steps by launch correlation")
    ap.add_argument("--out", type=Path, default=Path("data/breakdowns"))
    args = ap.parse_args(argv)
    result = {"run_id": args.run_id, **breakdown(args.trace, align_gpu=args.align_gpu)}
    if args.expected_steps is not None:
        if result["steps"] != args.expected_steps:
            raise ValueError(f"Expected {args.expected_steps} steps, got {result['steps']}")
        if any(step["step_ms"] <= step["idle_ms"] for step in result["per_step"]):
            raise ValueError("Missing GPU activity in a profiled step")
    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / f"{args.run_id}.{args.trace.name.split('.')[0]}.json"
    if out.exists():
        raise SystemExit(f"{out} exists; breakdowns are not overwritten")
    out.write_text(json.dumps(result, indent=1))
    mean = result["mean"]
    print(f"{args.run_id}: {result['steps']} steps, mean step {mean['step_ms']:.1f} ms")
    for key in ("matmul_ms", "attention_ms", "optimizer_ms", "memcpy_ms", "other_ms", "exposed_comm_ms", "idle_ms"):
        print(f"  {key[:-3]:16s} {mean[key]:8.2f} ms  {100 * mean[key] / mean['step_ms']:5.1f}%")
    print(f"  overlapped comm  {mean['overlapped_comm_ms']:8.2f} ms  (not additional time)")
    for k in result["other_kernels"][:8]:
        print(f"    other: {k['ms']:8.2f} ms  {k['name'][:90]}")
    return result


if __name__ == "__main__":
    main()
