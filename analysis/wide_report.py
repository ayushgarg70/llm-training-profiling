"""Generate notes/WIDE.md: 32 GPUs on four nodes against the forecast.

    python -m analysis.wide_report > notes/WIDE.md

Measured numbers come from data/runs.csv, data/breakdowns and data/ib_s4. Forecast numbers are read from the two
blocks of notes/PREDICTIONS.md, never recomputed: "frozen" was written before the cluster existed (32-GPU link
times from a ring model), "calibrated" after this cluster's own bandwidth sweep and before any timed run.

Run IDs: s4-<layout>-n<nodes>g<gpus>-c<cards>-<baseline|8b>-s<sequence>-t<tokens per GPU per step>-r<N> or -loss.
fsdp: 32 shards. hsdp: four replicas of 8 shards. hsdp2: two replicas of 16. pair and node: 16 shards on the
cluster's first two nodes and 8 on its first, the references. In a profile, "exposed" communication is NCCL
kernel time during which the GPU runs nothing else.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from statistics import mean

from analysis import wide_forecast
from analysis.layout_report import both, load, runs_of, step
from analysis.pilot_report import table
from analysis.predict import LLAMA_1B, LLAMA_8B

FROZEN = "## 2026-12-25 · Stage 4 forecast (32 GPUs on four nodes)"
CALIBRATED = "## 2026-12-25 · Stage 4 forecast, calibrated"
TOKENS = (4096, 8192, 16384)
SMALL = (512, 1024, 2048)
MISSING = "not run"


def number(cell: str) -> float:
    return float(cell.replace(",", "").replace("%", "").replace("x", "").strip())


def block(predictions: Path, heading: str) -> dict:
    """One forecast block: its tables as lists of cell lists, keyed by the ### heading above them, and its text."""
    text = predictions.read_text()
    body = text[text.index(heading):]
    end = body.find("\n## ", 1)
    body = body if end < 0 else body[:end]
    tables, section, lines = {}, "", body.splitlines()
    i = 0
    while i < len(lines):
        if lines[i].startswith("### "):
            section = lines[i][4:].strip()
        if lines[i].startswith("| ") and i + 1 < len(lines) and lines[i + 1].startswith("|---"):
            rows, i = [], i + 2
            while i < len(lines) and lines[i].startswith("| "):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            tables.setdefault(section, []).append(rows)
            continue
        i += 1
    return dict(tables=tables, text=body)


def by_tokens(rows: list[list[str]], column: int, key: int = 1) -> dict:
    """{tokens or (tokens, cards): value} from a forecast table whose first column is tokens per GPU."""
    if key == 1:
        return {int(number(r[0])): number(r[column]) for r in rows}
    return {(int(number(r[0])), int(r[1])): number(r[column]) for r in rows}


def stem(mode: str, tokens: int, cards: int = 8, model: str = "baseline") -> str:
    shape = {"fsdp": "n4g32", "hsdp": "n4g32", "hsdp2": "n4g32", "tp8": "n4g32", "pp4m4": "n4g32", "pair": "n2g16", "node": "n1g8"}[mode]
    seq = 4096 if model == "8b" else 512 if tokens == 512 else 1024
    return f"s4-{mode}-{shape}-c{cards}-{model}-s{seq}-t{tokens}"


def ms(found: list[dict]) -> str:
    return both(found) if found else MISSING


def mean_ms(found: list[dict]) -> str:
    return f"{step(found):,.1f}" if found else MISSING


def against(found: list[dict], forecast: float) -> str:
    return f"{step(found) / forecast - 1:+.1%}" if found else "—"


def profile(data: Path, name: str) -> dict | None:
    path = data / "breakdowns" / f"{name}.json"
    if not path.exists():
        return None
    ranks = [r["mean"] for r in json.loads(path.read_text())["ranks"]]
    return dict(exposed=mean(r["exposed_comm_ms"] for r in ranks), worst=max(r["exposed_comm_ms"] for r in ranks),
                share=max(r["exposed_comm_ms"] / r["step_ms"] for r in ranks), step=mean(r["step_ms"] for r in ranks),
                optimizer=mean(r["optimizer_ms"] for r in ranks), ranks=len(ranks))


def same_cluster_comm(folder: Path, model, shape: str, gpus: int) -> float | None:
    """A step's FSDP collectives in isolation on this cluster with 8 cards, ms."""
    files = [folder / f"{op}-{shape}-c8.json" for op in ("all_gather", "reduce_scatter")]
    if not all(f.exists() for f in files):
        return None
    g, s = (wide_forecast.curve(f, gpus=gpus) for f in files)
    return 1e3 * wide_forecast.step_comm(model, lambda b: wide_forecast.at(g, b), lambda b: wide_forecast.at(s, b))


def render(data: Path = Path("data"), predictions: Path = Path("notes/PREDICTIONS.md")):
    rows = load(data)
    frozen, calibrated = block(predictions, FROZEN), block(predictions, CALIBRATED)
    get = lambda mode, tokens, cards=8, model="baseline": runs_of(rows, stem(mode, tokens, cards, model))
    count = sum(1 for k in rows if k.startswith("s4-"))
    yield "# 32 GPUs on four nodes against the forecast (generated)\n"
    yield ("`python -m analysis.wide_report > notes/WIDE.md`. Measured: data/runs.csv, data/breakdowns, data/ib_s4. Forecasts: the two "
           "\"Stage 4\" blocks of [PREDICTIONS.md](PREDICTIONS.md), read as written. \"Frozen\" was written before the cluster existed; "
           "\"calibrated\" after this cluster's bandwidth sweep and before any timed run.")
    yield (f"\n{count} recorded runs. Every run pinned, the 1B at sequence length 1,024 (512 for the 512-token point), steps are the "
           "median of 60 after discarding the first 20 of 80. Where two runs exist both are shown and comparisons use their mean.\n")

    yield "## A step's collectives timed alone: 32 GPUs against 16\n"
    link = "A step's collectives in isolation, 16 GPUs against 32"
    out = []
    for f_row, c_row in zip(frozen["tables"][link][0], calibrated["tables"][link][0]):
        model = LLAMA_1B if f_row[0] == "1B" else LLAMA_8B
        own = same_cluster_comm(data / "ib_s4", model, "n2g16", 16) if f_row[1] == "8" else None
        out.append([f_row[0], f_row[1], f_row[6], f"{own:.1f}" if own else "—", f_row[7], c_row[7], f_row[8], c_row[8],
                    f"{number(c_row[7]) / own:.2f}x" if own else "—"])
    yield from table(["Model", "Cards per node", "16 GPUs, Dec 25 cluster (ms)", "16 GPUs, this cluster's first two nodes (ms)",
                      "32 GPUs, ring model (ms)", "32 GPUs, measured (ms)", "32 over 16, ring model", "Measured over Dec 25's 16",
                      "Measured over this cluster's 16"], out)
    yield ""
    f_red, c_red = frozen["tables"][link][1], calibrated["tables"][link][1]
    yield from table(["Cards per node", "Gradient all-reduce between 2 replicas, Dec 25 (ms)", "Between 4, ring model (ms)",
                      "Between 4, measured (ms)", "4 over 2, ring model", "Measured"],
                     [[f[0], f[1], f[2], c[2], f[3], c[3]] for f, c in zip(f_red, c_red)])

    yield "\n## 32 shards, 8 cards per node (the 1B)\n"
    head = "32 shards, 8 cards per node, the 1B"
    f_main, c_main = frozen["tables"][head][0], calibrated["tables"][head][0]
    f_step, c_step, old16 = by_tokens(f_main, 5), by_tokens(c_main, 5), by_tokens(f_main, 1)
    out = []
    for t in TOKENS:
        node, pair, wide = get("node", t), get("pair", t), get("fsdp", t)
        out.append([f"{t:,}", ms(node), ms(pair), f"{old16[t]:.1f}", ms(wide), f"{f_step[t]:.1f}", f"{c_step[t]:.1f}",
                    against(wide, f_step[t]), against(wide, c_step[t]),
                    f"{step(wide) / step(pair):.3f}" if wide and pair else "—", f"{f_step[t] / old16[t]:.3f}"])
    yield from table(["Tokens per GPU", "One node, 8 shards (ms)", "Two nodes, 16 shards (ms)", "16 shards on Dec 24 and 25 (ms)",
                      "32 shards (ms)", "Frozen forecast", "Calibrated", "Measured against frozen", "Against calibrated",
                      "32 over 16 shards, this cluster", "Forecast of that ratio"], out)
    yield ""
    out = []
    for t in TOKENS:
        wide, node = get("fsdp", t), get("node", t)
        if not wide:
            continue
        r = wide[0]
        eff = f"{step(node) / step(wide):.1%}" if node else "—"
        out.append([f"{t:,}", f"{mean(float(x['tokens_per_s_per_gpu']) for x in wide):,.0f}",
                    f"{32 * mean(float(x['tokens_per_s_per_gpu']) for x in wide):,.0f}", f"{mean(float(x['mfu_bf16']) for x in wide):.1%}",
                    eff, f"{float(r['peak_mem_alloc_gb']):.1f}"])
    if out:
        yield from table(["Tokens per GPU", "Tokens per second per GPU", "All 32 GPUs", "MFU", "Per-GPU throughput against one node",
                          "Peak allocated (GiB)"], out)
        yield ""
    yield ("Exposed communication in the profiles. The 16-shard profiles on this cluster's first two nodes were added during the "
           "session as a control (prediction in PREDICTIONS.md): the forecast was built on Dec 24's, from another cluster.\n")
    out = []
    for t in TOKENS:
        p = profile(data, stem("fsdp", t))
        f, c = next(r for r in f_main if int(number(r[0])) == t), next(r for r in c_main if int(number(r[0])) == t)
        measured = [f"{p['exposed']:.1f}", f"{p['worst']:.1f}", f"{p['share']:.1%}"] if p else [MISSING, "—", "—"]
        q = profile(data, stem("pair", t))
        own = f"{q['exposed']:.1f} / {q['worst']:.1f} / {q['share']:.1%}" if q else MISSING
        grew = f"{p['exposed'] / q['exposed']:.2f}x" if p and q else "—"
        out.append([f"{t:,}", f"{f[2]} / {f[3]} / {f[4]}", own, *measured, grew, f"{number(f[6]) / number(f[2]):.2f}x",
                    f"{f[6]} / {f[7]} / {f[8]}", f"{c[6]} / {c[7]} / {c[8]}"])
    yield from table(["Tokens per GPU", "16 GPUs, Dec 24: mean ms / most exposed GPU ms / its share", "16 GPUs, this cluster: the same",
                      "32 GPUs: mean of GPUs (ms)", "Most exposed GPU (ms)", "Its share of the step", "32 over 16, this cluster (mean)",
                      "Forecast of that ratio (frozen)", "Frozen forecast: mean / most / share", "Calibrated"], out)
    yield ""
    f_small, c_small = frozen["tables"][head][1], calibrated["tables"][head][1]
    yield from table(["Tokens per GPU", "16 shards on Dec 24 and 25 (ms)", "32 shards (ms)", "Frozen forecast", "Calibrated", "Against frozen"],
                     [[f"{t:,}", f"{by_tokens(f_small, 1)[t]:.1f}", ms(get("fsdp", t)), f"{by_tokens(f_small, 2)[t]:.1f}",
                       f"{by_tokens(c_small, 2)[t]:.1f}", against(get("fsdp", t), by_tokens(f_small, 2)[t])] for t in SMALL])

    yield "\n## 32 shards, one card per node\n"
    head = "32 shards, one card per node"
    f_one, c_one = frozen["tables"][head][0], calibrated["tables"][head][0]
    out = []
    for t in TOKENS:
        wide, p = get("fsdp", t, 1), profile(data, stem("fsdp", t, 1))
        out.append([f"{t:,}", f"{by_tokens(f_one, 1)[t]:.1f}", ms(wide), f"{by_tokens(f_one, 2)[t]:.1f}", f"{by_tokens(c_one, 2)[t]:.1f}",
                    against(wide, by_tokens(f_one, 2)[t]), f"{p['worst']:.1f} ms, {p['share']:.1%}" if p else "no profile"])
    yield from table(["Tokens per GPU", "16 shards on Dec 24 and 25 (ms)", "32 shards (ms)", "Frozen forecast", "Calibrated",
                      "Against frozen", "Most exposed GPU in the profile"], out)

    yield "\n## Replicas\n"
    head = "Four replicas of 8 shards, one per node"
    f_rep, c_rep = frozen["tables"][head][0], calibrated["tables"][head][0]
    f4, c4 = by_tokens(f_rep, 4, key=2), by_tokens(c_rep, 4, key=2)
    old_node, old_two = by_tokens(f_rep, 2, key=2), by_tokens(f_rep, 3, key=2)
    out = []
    for (t, cards) in f4:
        four, node = get("hsdp", t, cards), get("node", t)
        if not four and cards == 1 and t != 8192:
            continue   # on one card only 8,192 tokens was planned
        extra = "—"
        if four and node:
            extra = f"{step(four) - step(node):.1f} ms, {(step(four) - step(node)) / (old_two[(t, cards)] - old_node[(t, cards)]):.2f}x"
        p = profile(data, stem("hsdp", t, cards))
        out.append([f"{t:,}", cards, ms(node), f"{old_two[(t, cards)]:.1f}", ms(four), f"{f4[(t, cards)]:.1f}", f"{c4[(t, cards)]:.1f}",
                    against(four, f4[(t, cards)]), against(four, c4[(t, cards)]), extra,
                    f"{p['worst']:.1f} ms, {p['share']:.1%}" if p else "no profile"])
    yield from table(["Tokens per GPU", "Cards per node", "One node, this cluster (ms)", "2 replicas on Dec 24 and 25 (ms)", "4 replicas (ms)",
                      "Frozen forecast", "Calibrated", "Against frozen", "Against calibrated",
                      "4 replicas' cost over one node, and against 2 replicas' on Dec 24 and 25", "Most exposed GPU in the profile"], out)
    yield ""
    halves = [float(x.replace(",", "")) for x in re.findall(r"([\d.]+) ms at [\d,]+ tokens", frozen["text"][frozen["text"].index("**Two replicas of 16 shards**"):])[:2]]
    out = []
    for t, forecast in zip((4096, 8192), halves):
        two, wide, four = get("hsdp2", t), get("fsdp", t), get("hsdp", t)
        out.append([f"{t:,}", mean_ms(wide), ms(two), mean_ms(four), f"{forecast:.1f}", against(two, forecast)])
    yield from table(["Tokens per GPU", "32 shards (ms)", "2 replicas of 16 shards (ms)", "4 replicas of 8 (ms)",
                      "Forecast for 2 replicas of 16 (both blocks)", "Against forecast"], out)

    yield "\n## Do the references reproduce?\n"
    out = []
    for t in TOKENS:
        node, pair = get("node", t), get("pair", t)
        out.append([f"{t:,}", f"{old_node[(t, 8)]:.1f}", ms(node), against(node, old_node[(t, 8)]), f"{old16[t]:.1f}", ms(pair), against(pair, old16[t])])
    yield from table(["Tokens per GPU", "One node on Dec 24 and 25 (ms)", "This cluster's first node (ms)", "Difference",
                      "16 shards on Dec 24 and 25 (ms)", "This cluster's first two nodes (ms)", "Difference"], out)

    yield "\n## Loss after 400 steps on the same 128 sequences per step\n"
    names = {"s4-fsdp-n4g32-c8-baseline-s1024-t4096-loss": "32 shards", "s4-hsdp-n4g32-c8-baseline-s1024-t4096-loss": "4 replicas of 8 shards",
             "s4-pair-n2g16-c8-baseline-s1024-t8192-loss": "16 shards on two nodes"}
    base = rows.get("s4-fsdp-n4g32-c8-baseline-s1024-t4096-loss")
    out = []
    for run, label in names.items():
        r = rows.get(run)
        if r is None:
            out.append([label, MISSING, "—"])
        else:
            out.append([label, f"{float(r['final_loss']):.5f}",
                        "baseline" if r is base else f"{float(r['final_loss']) / float(base['final_loss']) - 1:+.2%}" if base else "—"])
    yield from table(["Layout", "Final loss (mean of the last 20 logged steps)", "Against 32 shards"], out)

    yield "\n## The 8B on 32 GPUs, one 4,096-token sequence per GPU\n"
    def bold(text: str, start: str) -> list[float]:
        part = text[text.index(start):].split("\n\n")[0]
        return [float(x.replace(",", "")) for x in re.findall(r"\*\*([\d,.]+)(?: ms)?\*\*", part)]
    f_big = bold(frozen["text"], "**The 8B on 32 shards**") + bold(frozen["text"], "**The 8B's other layouts")
    c_big = bold(calibrated["text"], "**The 8B on 32 shards**") + bold(calibrated["text"], "**The 8B's other layouts")
    labels = {"fsdp": "32 shards", "hsdp": "4 replicas of 8 shards", "tp8": "4 shards of 8 tensor-parallel", "pp4m4": "4 stages of 8 shards, 4 micro-batches"}
    out = []
    for (mode, label), f, c in zip(labels.items(), f_big, c_big):
        found = get(mode, 4096, 8, "8b")
        was = runs_of(rows, f"s5-{mode}-n2g16-c8-8b-s4096-t4096")
        p = profile(data, stem(mode, 4096, 8, "8b"))
        r = found[0] if found else None
        out.append([label, mean_ms(was), ms(found), f"{f:,.0f}", f"{c:,.0f}", against(found, f),
                    f"{float(r['tokens_per_s_per_gpu']):,.0f}" if r else "—", f"{float(r['mfu_bf16']):.1%}" if r else "—",
                    f"{float(r['peak_mem_alloc_gb']):.1f}" if r else "—", f"{p['worst']:.1f} ms, {p['share']:.1%}" if p else "no profile"])
    yield from table(["Layout", "Same layout on 16 GPUs, Dec 25 (ms)", "32 GPUs (ms)", "Frozen forecast", "Calibrated", "Against frozen",
                      "Tokens per second per GPU", "MFU", "Peak allocated (GiB)", "Most exposed GPU in the profile"], out)


if __name__ == "__main__":
    print("\n".join(render()))
