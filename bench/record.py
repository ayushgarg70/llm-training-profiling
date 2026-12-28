"""Turn one finished run's timing files (one per rank, written by harness/trainer.py) into one row of data/runs.csv.

    python -m bench.record --run-id t1-1b-base-r1 --experiment T1 [--dump-folder outputs] [--nodes 1]
                           [--provider nebius --preemptible] [--bus-bw-gbps 320] [--parity-baseline RUN_ID] [--notes "..."]

The CSV is append-only: a run_id can be recorded once. Step time per step is the median over ranks (they are
synchronized by the collectives, so they should agree in steady state); the first --discard steps are dropped and at
least --min-steps must remain.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
from pathlib import Path

import numpy as np

COLUMNS = [
    "run_id", "date", "experiment", "model", "nodes", "gpus", "dp_shard", "dp_replicate", "tp", "pp", "cp",
    "reshard_after_forward", "precision", "attention", "compile", "cuda_graphs", "optimizer_impl", "act_ckpt", "data",
    "micro_batch", "seq_len", "grad_accum", "global_batch_tokens", "tokens_per_gpu_per_microstep", "log_freq",
    "bus_bw_gbps", "steps_timed", "step_ms_median", "step_ms_p10", "step_ms_p90", "tokens_per_s_per_gpu",
    "flops_per_token", "mfu_bf16", "peak_mem_alloc_gb", "peak_mem_reserved_gb", "data_wait_ms_median",
    "final_loss", "parity_baseline", "parity_ok", "clock", "provider", "preemptible", "gpu", "driver", "cuda", "nccl",
    "torch", "torchtitan", "torchao", "git_sha", "notes",
]
PARITY_TOLERANCE = 0.01  # final smoothed loss within 1% of the baseline's
FINAL_LOSS_WINDOW = 20  # steps averaged for "final loss"


def load_ranks(dump_folder: Path, run_id: str) -> list[dict]:
    files = sorted((dump_folder / "timing").glob(f"{run_id}_rank*.json"))
    ranks = sorted((json.loads(f.read_text()) for f in files), key=lambda r: r["rank"])
    if not ranks:
        raise FileNotFoundError(f"no timing files for run {run_id!r} under {dump_folder / 'timing'}")
    world = ranks[0]["world_size"]
    if any(r["run_id"] != run_id or r["world_size"] != world for r in ranks):
        raise ValueError(f"run {run_id!r}: inconsistent run IDs or world sizes")
    if [r["rank"] for r in ranks] != list(range(world)):
        raise ValueError(f"run {run_id!r}: expected ranks 0..{world - 1}, found {[r['rank'] for r in ranks]}")
    if len({len(r["step_ms"]) for r in ranks}) != 1:
        raise ValueError(f"run {run_id!r}: ranks disagree on the number of steps")
    if world > 1:
        for key in ("tokens_per_step_this_rank", "seq_len", "local_batch_size", "grad_accum", "clock"):
            if len({r[key] for r in ranks}) != 1:
                raise ValueError(f"run {run_id!r}: ranks disagree on {key}")
        if len({"loss_this_rank" in r for r in ranks}) != 1:
            raise ValueError(f"run {run_id!r}: missing rank losses")
    return ranks


def summarize(ranks: list[dict], *, discard: int, min_steps: int) -> dict:
    r0, config = ranks[0], ranks[0]["config"]
    step_ms = np.median([r["step_ms"] for r in ranks], axis=0)[discard:]
    if len(step_ms) < min_steps:
        raise ValueError(f"only {len(step_ms)} steps left after discarding {discard}; need {min_steps}")
    wait_ms = np.median([r["data_wait_ms"] for r in ranks], axis=0)[discard:]
    median = float(np.median(step_ms))
    par, training = config["parallelism"], config["training"]
    gpus = r0["world_size"]
    # Only data-parallel ranks read their own batch. The ranks of one tensor-, pipeline- or context-parallel
    # group work on the same sequences, so they count once.
    model_ranks = par["tensor_parallel_degree"] * par["pipeline_parallel_degree"] * par["context_parallel_degree"]
    if gpus % model_ranks:
        raise ValueError(f"{gpus} ranks cannot hold groups of {model_ranks}")
    global_tokens = r0["tokens_per_step_this_rank"] * (gpus // model_ranks)
    tokens_per_s = global_tokens / gpus / (median / 1e3)
    on_gpu = r0["clock"] == "cuda_event"
    row = {
        "model": r0["model"],
        "gpus": gpus,
        "dp_shard": par["data_parallel_shard_degree"],
        "dp_replicate": par["data_parallel_replicate_degree"],
        "tp": par["tensor_parallel_degree"],
        "pp": par["pipeline_parallel_degree"],
        "cp": par["context_parallel_degree"],
        "reshard_after_forward": par["fsdp_reshard_after_forward"],
        "precision": training["mixed_precision_param"],
        "attention": r0["attention"],
        "compile": config["compile"]["enable"],
        "cuda_graphs": not training["disable_cuda_graphs"],
        "optimizer_impl": config["optimizer"]["implementation"],
        "act_ckpt": r0["activation_checkpoint"],
        "data": config["dataloader"]["dataset"],
        "micro_batch": r0["local_batch_size"],
        "seq_len": r0["seq_len"],
        "grad_accum": r0["grad_accum"],
        "global_batch_tokens": global_tokens,
        "tokens_per_gpu_per_microstep": r0["local_batch_size"] * r0["seq_len"] // model_ranks,
        "log_freq": r0["log_freq"],
        "steps_timed": len(step_ms),
        "step_ms_median": round(median, 3),
        "step_ms_p10": round(float(np.percentile(step_ms, 10)), 3),
        "step_ms_p90": round(float(np.percentile(step_ms, 90)), 3),
        "tokens_per_s_per_gpu": round(tokens_per_s, 1),
        "flops_per_token": r0["flops_per_token"],
        # MFU only means something against a GPU's peak; a CPU run gets none.
        "mfu_bf16": round(r0["flops_per_token"] * tokens_per_s / r0["peak_flops"], 4) if on_gpu else "",
        "peak_mem_alloc_gb": round(max(r["peak_mem_alloc_bytes"] for r in ranks) / 2**30, 2) if on_gpu else "",
        "peak_mem_reserved_gb": round(max(r["peak_mem_reserved_bytes"] for r in ranks) / 2**30, 2) if on_gpu else "",
        "data_wait_ms_median": round(float(np.median(wait_ms)), 3),
        "final_loss": "",
        "clock": r0["clock"],
    }
    if all("loss_this_rank" in r for r in ranks):
        # With pipeline parallelism only the last stage has a loss; the other stages record -1 every step.
        # With tensor parallelism every rank of a group records the same value, so the sum counts it tp times.
        have = [r["loss_this_rank"] for r in ranks if not all(x == -1 for x in r["loss_this_rank"])]
        expected = gpus // par["pipeline_parallel_degree"]
        if len(have) != expected or par["context_parallel_degree"] != 1:
            raise ValueError(f"{len(have)} ranks recorded a loss, expected {expected}")
        loss = np.sum(have, axis=0) / par["tensor_parallel_degree"]
        row["final_loss"] = round(float(np.mean(loss[-FINAL_LOSS_WINDOW:])), 5)
    env = r0["env"]
    row.update({k: env.get(k, "") for k in ("gpu", "driver", "cuda", "nccl", "torch", "torchtitan", "torchao")})
    row["git_sha"] = env["git_sha"] + ("+dirty" if env.get("git_dirty") else "")
    return row


def existing_rows(csv_path: Path) -> list[dict]:
    if not csv_path.exists():
        return []
    with csv_path.open(newline="") as f:
        return list(csv.DictReader(f))


def append_row(csv_path: Path, row: dict) -> None:
    rows = existing_rows(csv_path)
    if any(r["run_id"] == row["run_id"] for r in rows):
        raise ValueError(f"run {row['run_id']!r} is already in {csv_path}")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not csv_path.exists()
    with csv_path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        if new_file:
            writer.writeheader()
        writer.writerow({c: row.get(c, "") for c in COLUMNS})


def what_ran(r0: dict, float8_layers: int | None, precision_casts: str | None, head_compiled: str | None = None,
             needs_head: bool = False) -> str:
    """A run's own account of which layers were FP8 and of one compiler setting, checked against what was meant.

    The FP8 controls (T9) differ only in these two things and neither shows in a row's other columns.
    """
    if float8_layers is None or precision_casts is None:
        raise ValueError("State the FP8 layer count and the compiler setting (--float8-layers, --precision-casts)")
    seen = (r0["float8_layers"], "on" if r0["emulate_precision_casts"] else "off")
    if seen != (float8_layers, precision_casts):
        raise ValueError(f"The run had {seen[0]} FP8 layers of {r0['linear_layers']} and precision casts {seen[1]}; "
                         f"expected {float8_layers} and {precision_casts}")
    described = f"float8_layers={seen[0]}/{r0['linear_layers']} precision_casts={seen[1]}"
    if head_compiled is None and not needs_head:
        return described
    # The head runs (T10) also differ in whether the output head went through torch.compile.
    if head_compiled is None:
        raise ValueError("State whether the output head was compiled (--head-compiled)")
    head = "yes" if r0["head_compiled"] else "no"
    if head != head_compiled:
        raise ValueError(f"The run's output head was compiled: {head}; expected {head_compiled}")
    return f"{described} head_compiled={head}"


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-id")
    ap.add_argument("--experiment")
    ap.add_argument("--what-ran", type=Path, help="only check one rank-0 timing file against --float8-layers and --precision-casts; records nothing")
    ap.add_argument("--dump-folder", type=Path, default=Path("outputs"))
    ap.add_argument("--csv", type=Path, default=Path("data/runs.csv"))
    ap.add_argument("--discard", type=int, default=20)
    ap.add_argument("--min-steps", type=int, default=50)
    ap.add_argument("--nodes", type=int, default=1)
    ap.add_argument("--provider", default="")
    ap.add_argument("--preemptible", action="store_true")
    ap.add_argument("--bus-bw-gbps", default="")
    ap.add_argument("--parity-baseline", default="", help="run_id whose final loss this run must match within 1%%")
    ap.add_argument("--notes", default="")
    ap.add_argument("--float8-layers", type=int, help="T9: how many linear layers the run must have had in FP8")
    ap.add_argument("--precision-casts", choices=("on", "off"), help="T9: the compiler's emulate_precision_casts during the run")
    ap.add_argument("--head-compiled", choices=("yes", "no"), help="T10: whether the output head ran through torch.compile")
    args = ap.parse_args(argv)
    if args.what_ran:
        print(args.what_ran.name + ":", what_ran(json.loads(args.what_ran.read_text()), args.float8_layers, args.precision_casts, args.head_compiled))
        return {}
    if not args.run_id or not args.experiment:
        ap.error("--run-id and --experiment are required")

    ranks = load_ranks(args.dump_folder, args.run_id)
    row = summarize(ranks, discard=args.discard, min_steps=args.min_steps)
    # T8: the one-node follow-up. T8-solo is one of several independent one-GPU processes running at once.
    node_runs = args.experiment in ("T3", "T4", "T4-control", "T8", "T8-solo")
    if args.experiment == "T4" and (args.nodes < 2 or row["gpus"] != 8 * args.nodes):
        raise ValueError("A cluster run uses all eight GPUs of at least two nodes")
    if args.experiment in ("T3", "T4-control", "T8", "T8-solo") and args.nodes != 1:
        raise ValueError("Expected a single-node run")
    if args.experiment == "T8-solo" and (row["gpus"] != 1 or not args.notes.startswith("solo=")):
        raise ValueError("An independent process is one GPU, and its row says how many ran at once (--notes solo=<k>)")
    if node_runs:
        if row["dp_shard"] * row["dp_replicate"] != row["gpus"] or row["clock"] != "cuda_event":
            raise ValueError("Expected the declared Stage 2 data-parallel ranks on CUDA")
        if row["data"] != "shards" or row["grad_accum"] != 1 or row["steps_timed"] < 50 or args.discard < 20:
            raise ValueError("Invalid Stage 2 training sample")
        if any(not np.isfinite(r["step_ms"]).all() or min(r["step_ms"]) <= 0 for r in ranks):
            raise ValueError("Invalid Stage 2 step duration")
        if any("loss_this_rank" in r and (len(r["loss_this_rank"]) != len(r["step_ms"])
                                         or not np.isfinite(r["loss_this_rank"]).all()) for r in ranks):
            raise ValueError("Invalid Stage 2 loss data")
    if args.experiment in ("T9", "T10"):
        if row["gpus"] != 1 or row["clock"] != "cuda_event" or row["data"] != "shards" or args.nodes != 1:
            raise ValueError("Expected one GPU on CUDA reading the token shards")
        if args.experiment == "T9" and args.head_compiled is not None:
            raise ValueError("--head-compiled belongs to T10")
        described = what_ran(ranks[0], args.float8_layers, args.precision_casts, args.head_compiled, needs_head=args.experiment == "T10")
        args.notes = f"{args.notes}; {described}" if args.notes else described
    row.update(run_id=args.run_id, date=datetime.date.today().isoformat(), experiment=args.experiment, nodes=args.nodes,
               provider=args.provider, preemptible=args.preemptible, bus_bw_gbps=args.bus_bw_gbps, notes=args.notes)
    if args.parity_baseline:
        base = [r for r in existing_rows(args.csv) if r["run_id"] == args.parity_baseline]
        if not base or base[0]["final_loss"] == "" or row["final_loss"] == "":
            raise ValueError(f"parity needs a recorded final loss for both this run and {args.parity_baseline!r}")
        if node_runs:
            for key in ("data", "model", "global_batch_tokens", "seq_len", "steps_timed"):
                if base[0][key] != str(row[key]):
                    raise ValueError(f"Unmatched loss comparison on {key}")
        base_loss = float(base[0]["final_loss"])
        row["parity_baseline"] = args.parity_baseline
        row["parity_ok"] = abs(row["final_loss"] - base_loss) <= PARITY_TOLERANCE * base_loss
    append_row(args.csv, row)
    print(f"{row['run_id']}: {row['step_ms_median']} ms/step (p10 {row['step_ms_p10']}, p90 {row['step_ms_p90']}), "
          f"{row['tokens_per_s_per_gpu']:,} tokens/s/GPU, MFU {row['mfu_bf16']}, final loss {row['final_loss']}")
    return row


if __name__ == "__main__":
    main()
