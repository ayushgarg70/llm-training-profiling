"""Stage 2 NVLink calibration using NVIDIA nccl-tests v2.22.0, one process on one node."""
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

OPS = ("all_reduce", "all_gather", "reduce_scatter")
SIZES = [2**i for i in range(20, 33)]


def summarize(report, world):
    cfg = report["config"]
    if (cfg["ngpus"] != world or cfg["nthreads"] != 1 or cfg["validation"] < 1
            or cfg["warmup_iters"] < 20 or not report["out_of_bounds"]["okay"]):
        raise ValueError("Wrong GPU count or invalid NCCL validation")
    if [r["size"] for r in report["results"]] != SIZES:
        raise ValueError("Incomplete NCCL message sweep")
    table = []
    for item in report["results"]:
        row = {"bytes": item["size"]}
        for mode in ("out_of_place", "in_place"):
            result = item[mode]
            samples = item[mode + "_per_iter"]["times_us"]
            bus = result["bus_bw"]
            if (result["nwrong"] != 0 or not np.isfinite(bus) or bus <= 0
                    or len(samples) != 60 or not np.isfinite(samples).all() or min(samples) <= 0):
                raise ValueError(f"Bad samples for {mode} at {item['size']} bytes")
            p10, median, p90 = np.percentile(samples, [10, 50, 90])
            row[mode] = dict(bus_GB_s=bus, p10_us=p10, median_us=median, p90_us=p90, samples_us=samples)
        table.append(row)
    return table


def run(op, world, folder):
    target = folder / f"{op}-g{world}.json"
    if target.exists():
        print("Already measured", target)
        return
    binary = Path("outputs/nccl-tests/build") / (op + "_perf")
    # The native JSON contains the environment and machine identifiers. Keep only measurement fields.
    # NCCL_SOCKET_IFNAME: on a pod that shares its node's network NCCL's own choice of interface failed
    # ("remote process exited or there was a network error") even though every GPU is in this one process.
    env = {k: os.environ[k] for k in ("PATH", "CUDA_VISIBLE_DEVICES", "NCCL_SOCKET_IFNAME") if k in os.environ}
    env["LD_LIBRARY_PATH"] = str(Path("outputs/nccl/lib").resolve()) + ":" + os.getenv("LD_LIBRARY_PATH", "")
    with tempfile.TemporaryDirectory(dir="outputs") as temp:
        raw = Path(temp) / "report.json"
        args = ["-g", str(world), "-b", str(SIZES[0]), "-e", str(SIZES[-1]), "-f", "2",
                "-w", "20", "-n", "60", "-c", "1", "-I", "1", "-d", "float"]
        subprocess.run([binary, *args, "-J", raw], env=env, check=True)
        report = json.loads(raw.read_text())
        rows = summarize(report, world)
        result = dict(collective=op, gpus=world, version="2.22.0", nccl=report["nccl_version"],
                      args=args, results=rows)
        clean = Path(temp) / "result.json"
        clean.write_text(json.dumps(result, indent=1))
        clean.replace(target)
        print(target, rows[-1]["out_of_place"]["bus_GB_s"], "GB/s at 4 GiB", flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="NCCL collective bandwidth between the GPUs of one node")
    parser.add_argument("--folder", type=Path, default=Path("data/nvlink"),
                        help="Where the sweeps go. Every node type gets its own folder: a file that exists is never measured again")
    folder = parser.parse_args().folder
    folder.mkdir(parents=True, exist_ok=True)
    for world in (8, 4, 2):
        for op in OPS:
            run(op, world, folder)
