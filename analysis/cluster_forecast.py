"""Stage 3 forecast: 16 GPUs on two nodes, with NCCL limited to 8, 4, 2 or 1 InfiniBand cards per node.

    python -m analysis.cluster_forecast                                        # assumed bandwidths
    python -m analysis.cluster_forecast --calibrate data/ib --nvlink data/nvlink   # measured in T0c

It never reads a two-node training result. It does read Stage 2 (one node), because Stage 2 changed the
model: communication that could hide behind compute did, except the first all-gather and the last
reduce-scatter of a step, which have nothing to hide behind. So the forecast has two parts.

1. The original formula: all communication of a step at the collective's rate in isolation, and the
   tokens per GPU at which compute lasts that long. Stage 2 missed this by a factor of six to nine.
   It is kept so that the same formula is scored again.
2. The end-collective model: exposed time on the most exposed GPU = K * (first gather + last scatter in
   isolation) + M, plus for two replicas the last gradient all-reduce between them. K and M come from
   Stage 2: K is observed over isolated time for those two collectives on NVLink, M is how much more
   the most exposed GPU showed than the least-exposed sum at 8,192 tokens and above.
   The first gather and last scatter are the tied embedding table: TorchTitan groups the embedding,
   the final norm and the output head in one FSDP group (see notes/NODE_COMM.md).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median

from analysis.pilot_report import table
from analysis.predict import BF16, FP32, LLAMA_1B as MODEL, collective_seconds, hsdp_seconds, tokens_per_s

CARDS = (8, 4, 2, 1)
GRID = (8192, 16384)          # token counts where Stage 2 was in the end-collective regime
# Assumptions used until T0c has run. 320 GB/s is the middle of the sample in Nebius's own four-node
# all-reduce tutorial (283 to 328). One 400 Gb/s card is 50 GB/s. Both are scaled by cards / 8.
ASSUMED_CLUSTER, ASSUMED_CARD, ASSUMED_NVLINK = 320.0, 50.0, 350.0
EMBED_GATHER = MODEL.embedding_params * BF16
EMBED_SCATTER = MODEL.embedding_params * FP32


def nearest(path: Path, size: float, **expect) -> float:
    """Bus bandwidth in GB/s at the tested message size closest to `size` bytes."""
    doc = json.loads(path.read_text())
    if any(doc.get(k) != v for k, v in expect.items()):
        raise ValueError(f"{path} is not the calibration it is named for")
    return min(doc["results"], key=lambda r: abs(r["bytes"] - size))["out_of_place"]["bus_GB_s"]


def nvlink_rates(folder: Path | None) -> dict:
    if folder is None:
        return dict.fromkeys(("gather_embed", "scatter_embed", "gather_all", "scatter_all"), ASSUMED_NVLINK)
    g, s = folder / "all_gather-g8.json", folder / "reduce_scatter-g8.json"
    layer = MODEL.layer_params
    return dict(gather_embed=nearest(g, EMBED_GATHER, gpus=8), scatter_embed=nearest(s, EMBED_SCATTER, gpus=8),
                gather_all=nearest(g, layer * BF16, gpus=8), scatter_all=nearest(s, layer * FP32, gpus=8))


def cluster_rates(folder: Path | None, cards: int) -> dict:
    """Rates across both nodes. `pair` is one GPU on each node, the all-reduce two replicas do."""
    if folder is None:
        both, pair = ASSUMED_CLUSTER * cards / 8, ASSUMED_CARD * cards / 8
        return dict(gather_embed=both, scatter_embed=both, gather_all=both, scatter_all=both, pair=pair, pair_measured=False)
    expect = dict(gpus=16, nodes=2, cards_per_node=cards)
    g, s = (folder / f"{op}-n2g16-c{cards}.json" for op in ("all_gather", "reduce_scatter"))
    layer = MODEL.layer_params
    # Eight pairs reduce at once. With fewer than eight cards they share, so a pair gets cards / 8 of
    # what one pair reached with every card available. An assumption: only one pair is measured.
    pair = nearest(folder / "all_reduce-n2g2-c8.json", EMBED_SCATTER / 8, gpus=2, nodes=2, cards_per_node=8) * cards / 8
    return dict(gather_embed=nearest(g, EMBED_GATHER, **expect), scatter_embed=nearest(s, EMBED_SCATTER, **expect),
                gather_all=nearest(g, layer * BF16, **expect), scatter_all=nearest(s, layer * FP32, **expect),
                pair=pair, pair_measured=True)


def ends_ms(ranks: int, rate: dict) -> float:
    """First gather plus last scatter of the embedding table, in isolation."""
    return 1e3 * (collective_seconds("all_gather", EMBED_GATHER, ranks, rate["gather_embed"] * 1e9)
                  + collective_seconds("reduce_scatter", EMBED_SCATTER, ranks, rate["scatter_embed"] * 1e9))


def stage2(data: Path, nvlink: dict) -> dict:
    """What Stage 2 measured on one node: K, M, and per token count the step and the most exposed GPU."""
    from analysis.node_comm import summarize
    docs = {}
    for path in sorted((data / "breakdowns" / "comm").glob("s2-always-g8-baseline-s1024-t*.json")):
        docs[int(path.stem.rsplit("-t", 1)[1])] = summarize(json.loads(path.read_text()))
    high = [docs[t] for t in sorted(docs) if t >= 8192]
    if len(high) < 2:
        raise ValueError("Stage 2 profiles at 8,192 tokens and above are missing")
    observed = mean(d["exposed_first_gather_ms"] + d["exposed_last_scatter_ms"] for d in high)
    steps: dict[int, list[float]] = {}
    with (data / "runs.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            if row["run_id"].startswith("s2-always-g8-baseline-s1024-t") and row["experiment"] == "T3" and not row["final_loss"]:
                steps.setdefault(int(row["tokens_per_gpu_per_microstep"]), []).append(float(row["step_ms_median"]))
    return dict(k=observed / ends_ms(8, nvlink), observed_ends_ms=observed,
                margin_ms=mean(d["exposed_max_ms"] - d["exposed_floor_ms"] for d in high),
                step_ms={t: median(v) for t, v in steps.items()},
                worst_ms={t: d["exposed_max_ms"] for t, d in docs.items()})


def forecast(mode: str, cards: int, cluster: dict, nvlink: dict, s2: dict) -> dict:
    """mode: "fsdp" is 16 shards across both nodes, "hsdp" is two replicas of eight shards."""
    if mode == "fsdp":
        total = 1e3 * (2 * collective_seconds("all_gather", MODEL.total_params * BF16, 16, cluster["gather_all"] * 1e9)
                       + collective_seconds("reduce_scatter", MODEL.total_params * FP32, 16, cluster["scatter_all"] * 1e9))
        exposed = s2["k"] * ends_ms(16, cluster) + s2["margin_ms"]
        optimizer_saved = 1 / 8 - 1 / 16
    elif mode == "hsdp":
        parts = hsdp_seconds(MODEL, 8, 2, nvlink["gather_all"] * 1e9, cluster["pair"] * 1e9)
        total = 1e3 * parts.total_s
        last_reduce = 1e3 * collective_seconds("all_reduce", EMBED_SCATTER / 8, 2, cluster["pair"] * 1e9)
        exposed = s2["observed_ends_ms"] + s2["margin_ms"] + last_reduce
        optimizer_saved = 0.0
    else:
        raise ValueError(mode)
    out = dict(mode=mode, cards=cards, total_ms=total, hide_tokens=total / 1e3 * tokens_per_s(MODEL, 1024, .40),
               exposed_ms=exposed, step_for_5pct_ms=20 * exposed, share={})
    for tokens in GRID:
        # Stage 2's step at this token count, with its own exposed time swapped for this forecast's.
        step = s2["step_ms"][tokens] - s2["worst_ms"][tokens] + exposed - optimizer_saved * ONE_GPU_OPTIMIZER_MS
        out["share"][tokens] = dict(step_ms=step, share=exposed / step)
    return out


ONE_GPU_OPTIMIZER_MS = 33.62   # s2-replicate-g1-baseline-s1024-t4096 profile; checked against the file below


def render(ib: Path | None, nvlink_folder: Path | None, data: Path = Path("data")):
    control = json.loads((data / "breakdowns" / "s2-replicate-g1-baseline-s1024-t4096.json").read_text())
    if round(control["ranks"][0]["mean"]["optimizer_ms"], 2) != ONE_GPU_OPTIMIZER_MS:
        raise ValueError("The one-GPU optimizer time changed")
    nvlink = nvlink_rates(nvlink_folder)
    s2 = stage2(data, nvlink)
    yield ("Bandwidths: " + ("measured in T0c." if ib else
           f"assumed. {ASSUMED_CLUSTER:.0f} GB/s across both nodes and {ASSUMED_CARD:.0f} GB/s per card pair with eight cards, "
           "both in proportion to the number of cards.") + " NVLink: " + ("measured in Stage 2." if nvlink_folder else "assumed."))
    yield ""
    yield (f"From Stage 2: the first gather and last scatter took {s2['observed_ends_ms']:.2f} ms exposed, K = {s2['k']:.2f} times "
           f"their isolated time on NVLink. The most exposed GPU showed M = {s2['margin_ms']:.2f} ms more than the least-exposed sum.")
    yield ""
    rows, results = [], []
    for cards in CARDS:
        cluster = cluster_rates(ib, cards)
        rows.append([cards, *[f"{cluster[k]:.1f}" for k in ("gather_embed", "scatter_embed", "gather_all", "scatter_all", "pair")]])
        results += [forecast(mode, cards, cluster, nvlink, s2) for mode in ("fsdp", "hsdp")]
    yield from table(["Cards per node", "Gather, embedding GB/s", "Scatter, embedding GB/s", "Gather, layer GB/s",
                      "Scatter, layer GB/s", "One pair all-reduce GB/s"], rows)
    yield ""
    yield from table(["Mode", "Cards", "All communication ms", "Formula: tokens/GPU to hide it", "Most exposed GPU ms",
                      "Step needed for 5% ms", *[f"Step at {t:,} ms" for t in GRID], *[f"Exposed at {t:,}" for t in GRID]],
                     [[r["mode"], r["cards"], f'{r["total_ms"]:.1f}', f'{r["hide_tokens"]:,.0f}', f'{r["exposed_ms"]:.1f}',
                       f'{r["step_for_5pct_ms"]:.0f}', *[f'{r["share"][t]["step_ms"]:.0f}' for t in GRID],
                       *[f'{r["share"][t]["share"]:.1%}' for t in GRID]] for r in results])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--calibrate", type=Path, help="Folder of T0c JSON files (data/ib)")
    parser.add_argument("--nvlink", type=Path, help="Folder of T0b JSON files (data/nvlink)")
    options = parser.parse_args()
    print("\n".join(render(options.calibrate, options.nvlink)))
