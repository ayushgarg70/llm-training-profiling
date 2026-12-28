"""T3 analytical reference and optional T0b calibration. Never fits distributed training results."""
import json
from pathlib import Path

from analysis.pilot_report import table
from analysis.predict import LLAMA_1B as MODEL, collective_seconds, tokens_per_s

OPS = {"all_gather": 2, "reduce_scatter": 4, "all_reduce": 4}


def rates(folder, ranks):
    # Choose the nearest tested message size to a decoder block. Exclude tied embeddings here.
    for op, width in OPS.items():
        doc = json.loads((folder / f"{op}-g{ranks}.json").read_text())
        if doc["gpus"] != ranks or doc["collective"] != op:
            raise ValueError("Wrong calibration file")
        message = MODEL.layer_params * width
        near = min(doc["results"], key=lambda r: abs(r["bytes"] - message))
        yield op, near["out_of_place"]["bus_GB_s"]


def prediction(ranks, bus):
    # Sum costs at the measured per-collective rates, before overlap with compute.
    seconds = {op: collective_seconds(op, width * MODEL.total_params, ranks, bus[op] * 1e9)
               for op, width in OPS.items()}
    gather, scatter = seconds["all_gather"], seconds["reduce_scatter"]
    always = 2 * gather + scatter
    return (seconds["all_reduce"], always, gather + scatter,
            always * tokens_per_s(MODEL, 1024, .40))


def render(folder=None):
    rows = []
    for ranks in (2, 4, 8):
        bus = dict(rates(folder, ranks)) if folder else dict.fromkeys(OPS, 350.)
        ddp, always, never, threshold = prediction(ranks, bus)
        rows.append([ranks, *[f"{bus[op]:.1f}" for op in OPS],
                     *[f"{x*1000:.2f}" for x in (ddp, always, never)], f"{threshold:,.0f}"])
    yield from table(["GPUs", "Gather GB/s", "Scatter GB/s", "All-reduce GB/s", "Replicated ms",
                      "Reshard ms", "Keep ms", "Reshard tokens/GPU"], rows)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibrate", type=Path, help="Folder of T0b JSON files")
    print("\n".join(render(parser.parse_args().calibrate)))
