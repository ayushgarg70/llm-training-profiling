"""Stage 4 forecast: 32 H100s on four nodes, from what 16 on two nodes measured.

    python -m analysis.wide_forecast                          # before the session: 32-GPU link times from a ring model
    python -m analysis.wide_forecast --calibrate data/ib_s4   # after the session's own sweep, before any training run

It never reads a four-node training result. The rule it applies was found on two nodes and is checked there
first, on the dial that existed: the number of network cards.

    exposed communication grows in proportion to the time the step's collectives take in isolation.

So for 32 shards: exposed(32) = exposed(16) x T(32) / T(16), where T is every FSDP collective of one step timed
alone (two all-gathers and one reduce-scatter per parameter group), and
step(32) = step(16) + the growth in exposed time - what the optimizer saves on half the parameters per GPU.
For replicas the same with the gradient all-reduce between them: its cost over one node grows in proportion
to the all-reduce's isolated time among four GPUs instead of two.

T(16) comes from the two-node sweeps. T(32) comes from the four-node sweeps once they exist (--calibrate) and
until then from a ring model: a collective among n GPUs takes n - 1 steps, so the part of its time that does
not depend on size grows with n - 1, and the part that does (bytes over bandwidth) with (n - 1) / n.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from analysis.layout_forecast import pinned_steps
from analysis.pilot_report import table
from analysis.predict import BF16, FP32, LLAMA_1B, LLAMA_8B, Model

TWO_NODES = "ib_s5"            # the Dec 25 cluster's sweeps: 16 GPUs with 8, 4, 2, 1 cards, and one GPU per node
TOKENS = (4096, 8192, 16384)   # where a pinned 16-GPU profile exists
SMALL = (512, 1024, 2048)
ONE_CARD_BOUND = 1.30          # the 1B on one card at 4,096 tokens: step over isolated communication (Dec 24)


def curve(path: Path, **expect) -> list[tuple[int, float]]:
    """(bytes, seconds) of one sweep, out of place, median."""
    doc = json.loads(path.read_text())
    if any(doc.get(k) != v for k, v in expect.items()):
        raise ValueError(f"{path} is not the sweep it is named for")
    return sorted((r["bytes"], r["out_of_place"]["median_us"] / 1e6) for r in doc["results"])


def at(points: list[tuple[int, float]], size: float) -> float:
    """Time of a message of `size` bytes, between the two measured sizes around it."""
    for (s0, t0), (s1, t1) in zip(points, points[1:]):
        if s0 <= size <= s1:
            return t0 + (t1 - t0) * (size - s0) / (s1 - s0)
    raise ValueError(f"{size:.0f} bytes is outside the sweep")


def ring(points: list[tuple[int, float]], size: float, ranks: int, to: int) -> float:
    """The same collective among `to` GPUs, predicted from its sweep among `ranks`."""
    (s0, t0), (s1, t1) = points[-2:]
    per_byte = (t1 - t0) / (s1 - s0)                  # the two largest messages: bandwidth alone
    fixed = max(0.0, at(points, size) - per_byte * size)
    return fixed * (to - 1) / (ranks - 1) + per_byte * size * ((to - 1) / to) / ((ranks - 1) / ranks)


def step_comm(m: Model, gather, scatter) -> float:
    """Every FSDP collective of one step in isolation, seconds: per group, two gathers (BF16) and one scatter (FP32)."""
    groups = [m.layer_params] * m.n_layers + [m.embedding_params] * (1 if m.tied else 2)
    return sum(2 * gather(g * BF16) + scatter(g * FP32) for g in groups)


def replica_comm(m: Model, reduce) -> float:
    """The gradient all-reduce between replicas for every group: each GPU reduces its eighth of the group."""
    groups = [m.layer_params] * m.n_layers + [m.embedding_params] * (1 if m.tied else 2)
    return sum(reduce(g * FP32 / 8) for g in groups)


def links(data: Path, calibrate: Path | None, cards: int) -> dict:
    """Isolated times on 16 and on 32 GPUs with `cards` cards per node, for both models."""
    two = data / TWO_NODES
    g16 = curve(two / f"all_gather-n2g16-c{cards}.json", gpus=16, cards_per_node=cards)
    s16 = curve(two / f"reduce_scatter-n2g16-c{cards}.json", gpus=16, cards_per_node=cards)
    out = dict(measured=calibrate is not None)
    if calibrate is not None:
        g32 = curve(calibrate / f"all_gather-n4g32-c{cards}.json", gpus=32, nodes=4, cards_per_node=cards)
        s32 = curve(calibrate / f"reduce_scatter-n4g32-c{cards}.json", gpus=32, nodes=4, cards_per_node=cards)
        gather32, scatter32 = (lambda b: at(g32, b)), (lambda b: at(s32, b))
    else:
        gather32, scatter32 = (lambda b: ring(g16, b, 16, 32)), (lambda b: ring(s16, b, 16, 32))
    for m in (LLAMA_1B, LLAMA_8B):
        t16 = step_comm(m, lambda b: at(g16, b), lambda b: at(s16, b))
        t32 = step_comm(m, gather32, scatter32)
        out[m.name] = dict(t16_ms=1e3 * t16, t32_ms=1e3 * t32, ratio=t32 / t16,
                           layer_gather_ms=(1e3 * at(g16, m.layer_params * BF16), 1e3 * gather32(m.layer_params * BF16)),
                           embed_gather_ms=(1e3 * at(g16, m.embedding_params * BF16), 1e3 * gather32(m.embedding_params * BF16)))
    if cards in (8, 1):
        r2 = curve(two / f"all_reduce-n2g2-c{cards}.json", gpus=2, cards_per_node=cards)
        if calibrate is not None:
            r4 = curve(calibrate / f"all_reduce-n4g4-c{cards}.json", gpus=4, nodes=4, cards_per_node=cards)
            reduce4 = lambda b: at(r4, b)
        else:
            reduce4 = lambda b: ring(r2, b, 2, 4)
        a2, a4 = replica_comm(LLAMA_1B, lambda b: at(r2, b)), replica_comm(LLAMA_1B, reduce4)
        out["replicas"] = dict(two_ms=1e3 * a2, four_ms=1e3 * a4, ratio=a4 / a2)
    return out


def two_node_comm(data: Path, cards: int, m: Model = LLAMA_1B) -> float:
    g = curve(data / TWO_NODES / f"all_gather-n2g16-c{cards}.json", gpus=16, cards_per_node=cards)
    s = curve(data / TWO_NODES / f"reduce_scatter-n2g16-c{cards}.json", gpus=16, cards_per_node=cards)
    return step_comm(m, lambda b: at(g, b), lambda b: at(s, b))


def profile(data: Path, name: str) -> dict:
    doc = json.loads((data / "breakdowns" / f"{name}.json").read_text())
    ranks = [r["mean"] for r in doc["ranks"]]
    return dict(exposed=mean(r["exposed_comm_ms"] for r in ranks), worst=max(r["exposed_comm_ms"] for r in ranks),
                optimizer=mean(r["optimizer_ms"] for r in ranks), step=mean(r["step_ms"] for r in ranks))


def card_dial(data: Path) -> list[dict]:
    """The rule on two nodes: exposed time with fewer cards against exposed with eight, next to the ratio of isolated times."""
    out = []
    for tokens, cards in ((16384, 4), (16384, 2), (16384, 1), (8192, 1)):
        base, less = (profile(data, f"s3p-fsdp-n2g16-c{c}-baseline-s1024-t{tokens}") for c in (8, cards))
        t = {c: two_node_comm(data, c) for c in (8, cards)}
        out.append(dict(tokens=tokens, cards=cards, isolated=t[cards] / t[8], exposed=less["exposed"] / base["exposed"]))
    return out


def forecast(data: Path = Path("data"), calibrate: Path | None = None) -> dict:
    steps = pinned_steps(data)
    eight, one = links(data, calibrate, 8), links(data, calibrate, 1)
    out = dict(links={8: eight, 1: one}, dial=card_dial(data), fsdp={}, small={}, one_card={}, hsdp={}, hsdp_one_card={}, halves={}, big={})
    rho = eight["1B"]["ratio"]
    for tokens in TOKENS:
        p = profile(data, f"s3p-fsdp-n2g16-c8-baseline-s1024-t{tokens}")
        saved = p["optimizer"] / 2
        step = steps[("fsdp", 8, tokens)] + (rho - 1) * p["exposed"] - saved
        out["fsdp"][tokens] = dict(step16=steps[("fsdp", 8, tokens)], exposed16=p["exposed"], worst16=p["worst"],
                                   exposed=rho * p["exposed"], worst=rho * p["worst"], step=step, share=rho * p["worst"] / step,
                                   share16=p["worst"] / p["step"])
    # Below 4,096 tokens the 16-GPU step sits on a floor that does not move with tokens: nothing hides, so the
    # whole growth of the isolated time is added.
    for tokens in SMALL:
        s16 = steps[("fsdp", 8, tokens)]
        out["small"][tokens] = dict(step16=s16, step=s16 + eight["1B"]["t32_ms"] - eight["1B"]["t16_ms"])
    rho1 = one["1B"]["ratio"]
    for tokens in TOKENS:
        s16 = steps[("fsdp", 1, tokens)]
        name = f"s3p-fsdp-n2g16-c1-baseline-s1024-t{tokens}"
        if (data / "breakdowns" / f"{name}.json").exists():
            p = profile(data, name)
            step = s16 + (rho1 - 1) * p["exposed"] - p["optimizer"] / 2
        else:   # 4,096 tokens: set by communication
            step = s16 + ONE_CARD_BOUND * (one["1B"]["t32_ms"] - one["1B"]["t16_ms"])
        out["one_card"][tokens] = dict(step16=s16, step=step)
    for cards, link, store in ((8, eight, "hsdp"), (1, one, "hsdp_one_card")):
        for tokens in TOKENS:
            if ("hsdp", cards, tokens) not in steps:
                continue
            node, two = steps[("node", 8, tokens)], steps[("hsdp", cards, tokens)]
            out[store][tokens] = dict(node=node, two=two, step=node + (two - node) * link["replicas"]["ratio"])
    # Two replicas of 16 shards: each replica is the two-node layout, and the pair pays what two replicas of 8 paid.
    for tokens in (4096, 8192):
        out["halves"][tokens] = steps[("fsdp", 8, tokens)] + steps[("hsdp", 8, tokens)] - steps[("node", 8, tokens)]
    p = profile(data, "s5-fsdp-n2g16-c8-8b-s4096-t4096")
    with (data / "runs.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    timed = lambda layout: mean(float(r["step_ms_median"]) for r in rows if r["run_id"].startswith(f"s5-{layout}-n2g16-c8-8b-s4096-t4096-r"))
    big16 = timed("fsdp")
    out["big"] = dict(step16=big16, exposed16=p["exposed"], worst16=p["worst"], ratio=eight["8B"]["ratio"],
                      step=big16 + (eight["8B"]["ratio"] - 1) * p["exposed"] - p["optimizer"] / 2,
                      worst=eight["8B"]["ratio"] * p["worst"])
    # The 8B in the other layouts. Four replicas: what two cost, plus the growth of the exposed time they added.
    # Tensor parallelism and the pipeline keep their groups inside a node, as on 16 GPUs: unchanged.
    q = profile(data, "s5-hsdp-n2g16-c8-8b-s4096-t4096")
    out["big_layouts"] = dict(hsdp16=timed("hsdp"), hsdp=timed("hsdp") + (eight["replicas"]["ratio"] - 1) * max(0.0, q["exposed"] - p["exposed"]),
                              tp8=timed("tp8"), pp4m4=timed("pp4m4"))
    return out


def render(data: Path = Path("data"), calibrate: Path | None = None):
    f = forecast(data, calibrate)
    source = "measured on this cluster (four nodes)" if calibrate else "from the ring model, no four-node measurement"
    yield f"32-GPU link times: {source}. 16-GPU link times: the two-node sweeps of Dec 25 (data/{TWO_NODES}).\n"
    yield "### The rule, checked on two nodes with fewer cards\n"
    yield from table(["Tokens per GPU", "Cards per node", "Isolated time of a step's collectives, against 8 cards", "Exposed time in the profile, against 8 cards"],
                     [[f"{d['tokens']:,}", d["cards"], f"{d['isolated']:.2f}x", f"{d['exposed']:.2f}x"] for d in f["dial"]])
    yield ""
    yield "### A step's collectives in isolation, 16 GPUs against 32\n"
    rows = []
    for cards, link in f["links"].items():
        for name in ("1B", "8B"):
            v = link[name]
            rows.append([name, cards, f"{v['layer_gather_ms'][0]:.2f}", f"{v['layer_gather_ms'][1]:.2f}", f"{v['embed_gather_ms'][0]:.2f}",
                         f"{v['embed_gather_ms'][1]:.2f}", f"{v['t16_ms']:.1f}", f"{v['t32_ms']:.1f}", f"{v['ratio']:.2f}x"])
    yield from table(["Model", "Cards per node", "One layer's gather, 16 (ms)", "32 (ms)", "Embedding gather, 16 (ms)", "32 (ms)",
                      "Whole step, 16 (ms)", "32 (ms)", "32 over 16"], rows)
    yield ""
    yield from table(["Cards per node", "Gradient all-reduce of a step between 2 replicas (ms)", "Between 4 (ms)", "4 over 2"],
                     [[c, f"{l['replicas']['two_ms']:.1f}", f"{l['replicas']['four_ms']:.1f}", f"{l['replicas']['ratio']:.2f}x"] for c, l in f["links"].items()])
    yield ""
    yield "### 32 shards, 8 cards per node, the 1B\n"
    yield from table(["Tokens per GPU", "16 GPUs: step (ms)", "Exposed, mean of GPUs", "Most exposed GPU", "Its share",
                      "32 GPUs: step (ms)", "Exposed, mean of GPUs", "Most exposed GPU", "Its share"],
                     [[f"{t:,}", f"{v['step16']:.1f}", f"{v['exposed16']:.1f}", f"{v['worst16']:.1f}", f"{v['share16']:.1%}",
                       f"{v['step']:.1f}", f"{v['exposed']:.1f}", f"{v['worst']:.1f}", f"{v['share']:.1%}"] for t, v in f["fsdp"].items()])
    yield ""
    yield from table(["Tokens per GPU", "16 GPUs: step (ms)", "32 GPUs: step (ms)"],
                     [[f"{t:,}", f"{v['step16']:.1f}", f"{v['step']:.1f}"] for t, v in f["small"].items()])
    yield ""
    yield "### 32 shards, one card per node\n"
    yield from table(["Tokens per GPU", "16 GPUs: step (ms)", "32 GPUs: step (ms)"],
                     [[f"{t:,}", f"{v['step16']:.1f}", f"{v['step']:.1f}"] for t, v in f["one_card"].items()])
    yield ""
    yield "### Four replicas of 8 shards, one per node\n"
    rows = [[f"{t:,}", 8, f"{v['node']:.1f}", f"{v['two']:.1f}", f"{v['step']:.1f}"] for t, v in f["hsdp"].items()]
    rows += [[f"{t:,}", 1, f"{v['node']:.1f}", f"{v['two']:.1f}", f"{v['step']:.1f}"] for t, v in f["hsdp_one_card"].items()]
    yield from table(["Tokens per GPU", "Cards per node", "One node: step (ms)", "2 replicas: step (ms)", "4 replicas: step (ms)"], rows)
    yield ""
    yield ("**Two replicas of 16 shards** (each replica is two nodes), 8 cards: the 16-shard step plus what two replicas of 8 cost "
           "over one node: " + ", ".join(f"{v:.1f} ms at {t:,} tokens" for t, v in f["halves"].items()) + ".\n")
    b = f["big"]
    yield (f"**The 8B on 32 shards**, one 4,096-token sequence per GPU: the step's collectives take {b['ratio']:.2f} times as long in "
           f"isolation as on 16, so the exposed {b['exposed16']:.1f} ms (mean; {b['worst16']:.1f} on the most exposed GPU) become "
           f"{b['ratio'] * b['exposed16']:.1f} ({b['worst']:.1f}), the optimizer saves half its time, and the step goes from "
           f"{b['step16']:.0f} to **{b['step']:.0f} ms**.")
    yield ""
    l = f["big_layouts"]
    yield (f"**The 8B's other layouts on 32 GPUs.** Four replicas of 8 shards: the two-replica step ({l['hsdp16']:.0f} ms) plus the growth of "
           f"the exposed time two replicas added over 16 shards: **{l['hsdp']:.0f} ms**. Four shards of 8-way tensor parallelism and a "
           f"4-stage pipeline of 8 shards keep their groups inside a node as they did on 16 GPUs: unchanged, **{l['tp8']:.0f}** and "
           f"**{l['pp4m4']:.0f} ms**.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--calibrate", type=Path, help="Folder of this cluster's four-node sweeps (data/ib_s4)")
    print("\n".join(render(calibrate=parser.parse_args().calibrate)))
