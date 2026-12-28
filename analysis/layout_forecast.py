"""Stage 5 forecast, written before any 8B run: the 8B model on 16 GPUs in five layouts (T5), pipeline
parallelism (T7) and sequence length on the 1B (T6).

    python -m analysis.layout_forecast            # markdown, frozen into notes/PREDICTIONS.md

It reads only what was measured through Stage 3: the pinned 1B profiles and timings on two nodes, the
InfiniBand sweeps of that cluster and Stage 2's NVLink sweeps. It never reads an 8B result or an s5- row.

**Compute.** A profiled step's GPU time splits into matrix multiplies, attention kernels, everything else
(elementwise work, and the copying FSDP does around its collectives) and the optimizer. Each is a straight
line in tokens per GPU on the 1B (fitted here at 8,192 and 16,384). Going to the 8B each piece scales by
what it physically depends on:

    matrix multiplies, per token      parameters that multiply a token (6 FLOPs each)          x 6.07
    attention, per token              layers x width x sequence length                          x 16 at 4,096
    everything else, per token        layers x width (elementwise over activations)             x 4
    everything else, fixed            parameters a GPU passes through FSDP each step            x 6.50
    optimizer                         parameters a GPU holds
    idle gaps                         layers                                                    x 2

**Communication.** Stage 2 and 3: what can hide behind compute does; a step shows the first all-gather and
the last reduce-scatter (the embedding table) on the most exposed GPU, K x their isolated time + M. Tensor
parallelism is different in kind: its collectives sit between a layer's own operations, so nothing can hide
them, and they are counted in full at the rate NVLink measured for that many GPUs and that message size.

Assumptions that are not measurements are named where they are used.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import mean, median

from analysis import memory
from analysis.cluster_forecast import nearest, nvlink_rates, stage2
from analysis.pilot_report import table
from analysis.predict import (BF16, FP32, H100_SXM_PEAK_BF16, LLAMA_1B, LLAMA_8B, Model, attention_flops_per_token,
                              attention_share, collective_seconds, flops_per_token, model_state_bytes, pipeline_bubble)

SEQ = 4096                     # the 8B's sequence length in T5 and T7
GPUS = 16
GIB = 2**30
PROFILE = "s3p-fsdp-n2g16-c8-baseline-s1024-t{}"       # pinned, 16 shards on two nodes, Dec 24
PARTS = ("matmul_ms", "attention_ms", "other_ms", "optimizer_ms", "idle_ms")
TP_LAYOUTS = (8, 4, 2)
PIPELINES = ((2, 2), (2, 4), (2, 8), (4, 4), (4, 8))    # (stages, micro-batches of one sequence)
# TorchTitan v0.3.0's own split of 32 layers (pipeline_parallel._generate_llm_fqn_per_model_part), checked in
# tests/test_layout_forecast.py. The first stage also holds the embedding table, the last the output head.
STAGE_LAYERS = {2: (16, 16), 4: (8, 9, 8, 7)}
T6_TOKENS = 16384
T6_SEQS = (1024, 2048, 4096, 8192, 16384)


def components(data: Path) -> dict:
    """Per-rank mean of each kind of GPU time in the pinned 1B profiles, as intercept and slope in tokens."""
    at = {}
    for tokens in (8192, 16384):
        doc = json.loads((data / "breakdowns" / (PROFILE.format(tokens) + ".json")).read_text())
        if len(doc["ranks"]) != GPUS:
            raise ValueError("Expected sixteen ranks in the pinned profiles")
        at[tokens] = {k: mean(r["mean"][k] for r in doc["ranks"]) for k in PARTS}
    out = {}
    for k in PARTS:
        slope = (at[16384][k] - at[8192][k]) / 8192
        out[k] = dict(per_token=slope, fixed=at[16384][k] - 16384 * slope, at_16384=at[16384][k])
    return out


def pinned_steps(data: Path) -> dict:
    """Median timed step of the pinned 1B runs, by (mode, cards, tokens per GPU). Never a loss run."""
    found: dict[tuple, list[float]] = {}
    with (data / "runs.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            name = row["run_id"].split("-")
            if row["experiment"] != "T4-pin" or row["final_loss"] or name[0] not in ("s3p", "s3"):
                continue
            mode = "node" if name[1] in ("node", "nodepin") else name[1]
            found.setdefault((mode, int(name[3][1:]), int(row["tokens_per_gpu_per_microstep"])), []).append(float(row["step_ms_median"]))
    return {k: median(v) for k, v in found.items()}


def scale(m: Model, seq: int) -> dict:
    """How each kind of GPU time grows from the 1B at sequence length 1,024 to model `m` at `seq`."""
    base = LLAMA_1B
    return dict(matmul=m.active_params / base.active_params,
                attention=attention_flops_per_token(m, seq) / attention_flops_per_token(base, 1024),
                other=(m.n_layers * m.dim) / (base.n_layers * base.dim),
                params=m.total_params / base.total_params,
                layers=m.n_layers / base.n_layers)


def work_ms(parts: dict, m: Model, seq: int, tokens: int, fsdp_share: float = 1.0) -> dict:
    """GPU work of one forward and backward pass over `tokens` tokens, without optimizer, gaps or communication.
    `fsdp_share` is the part of the model's parameters one GPU passes through FSDP (1/k under tensor parallelism)."""
    s = scale(m, seq)
    return dict(matmul=tokens * parts["matmul_ms"]["per_token"] * s["matmul"] + parts["matmul_ms"]["fixed"] * s["layers"],
                attention=tokens * parts["attention_ms"]["per_token"] * s["attention"],
                other=tokens * parts["other_ms"]["per_token"] * s["other"],
                fsdp_copies=parts["other_ms"]["fixed"] * s["params"] * fsdp_share)


def optimizer_ms(parts: dict, m: Model, holders: int) -> float:
    """AdamW over the parameters one GPU holds. The 1B's 16 shards measured it; it is per parameter."""
    per_param = parts["optimizer_ms"]["at_16384"] / (LLAMA_1B.total_params / GPUS)
    return per_param * m.total_params / holders


def ends_ms(k: float, margin: float, ranks: int, gather_bytes: float, scatter_bytes: float, gather_rate: float, scatter_rate: float) -> float:
    """Exposed time of the first gather and last scatter on the most exposed GPU (the Stage 2 model)."""
    isolated = 1e3 * (collective_seconds("all_gather", gather_bytes, ranks, gather_rate * 1e9)
                      + collective_seconds("reduce_scatter", scatter_bytes, ranks, scatter_rate * 1e9))
    return k * isolated + margin


def cluster_rate(ib: Path, op: str, size: float, cards: int, ranks: int = GPUS) -> float:
    """Bus bandwidth across both nodes at the nearest measured size. Groups smaller than 16 GPUs run side by
    side and share the cards, so a group of `ranks` is given ranks/16 of the 16-GPU rate: an assumption. The one
    check available, two GPUs on eight cards, measured 40 to 46 GB/s against 39 from this rule."""
    return nearest(ib / f"{op}-n2g16-c{cards}.json", size * GPUS / ranks, gpus=16, nodes=2, cards_per_node=cards) * ranks / GPUS


def nvlink_rate(folder: Path, op: str, size: float, ranks: int) -> float:
    return nearest(folder / f"{op}-g{ranks}.json", size, gpus=ranks)


def total_fsdp_ms(m: Model, ib: Path, cards: int) -> float:
    """All of a step's FSDP communication in isolation, 16 shards, at the rate measured for one layer's message."""
    gather = cluster_rate(ib, "all_gather", m.layer_params * BF16, cards)
    scatter = cluster_rate(ib, "reduce_scatter", m.layer_params * FP32, cards)
    return 1e3 * (2 * collective_seconds("all_gather", m.total_params * BF16, GPUS, gather * 1e9)
                  + collective_seconds("reduce_scatter", m.total_params * FP32, GPUS, scatter * 1e9))


def tensor_parallel_ms(m: Model, nvlink: Path, k: int, sequences: int, seq: int) -> dict:
    """Blocking collectives of a tensor-parallel group of k GPUs. Per layer and pass: the activation is gathered
    before attention and before the FFN and reduce-scattered after each (sequence parallelism), so 4 forward
    and 4 backward. Outside the layers: one reduce-scatter after the embedding, one gather before the head,
    and their two backward counterparts. Each moves [sequences x seq x width] in BF16."""
    size = sequences * seq * m.dim * BF16
    gather = collective_seconds("all_gather", size, k, nvlink_rate(nvlink, "all_gather", size, k) * 1e9)
    scatter = collective_seconds("reduce_scatter", size, k, nvlink_rate(nvlink, "reduce_scatter", size, k) * 1e9)
    count = 8 * m.n_layers + 4
    return dict(count=count, message_mb=size / 1e6, ms=1e3 * (gather + scatter) * count / 2)


def stage_work(work: dict, m: Model, stages: int) -> list[float]:
    """One micro-batch's work in each pipeline stage. Attention and elementwise work are per layer; matrix
    multiplies follow the parameters that multiply a token (the head goes to the last stage); FSDP's copies
    follow every parameter (the embedding table goes to the first stage)."""
    out = []
    layers = STAGE_LAYERS[stages]
    for i, n in enumerate(layers):
        gemm = n * m.layer_params + (m.embedding_params if i == stages - 1 else 0)
        held = n * m.layer_params + (m.embedding_params if i in (0, stages - 1) else 0)
        if stages == 1:
            held = m.total_params
        out.append((work["attention"] + work["other"]) * n / m.n_layers + work["matmul"] * gemm / m.active_params
                   + work["fsdp_copies"] * held / m.total_params)
    return out


def tp_memory(m: Model, k: int, sequences: int, seq: int, shards: int) -> dict:
    """Peak memory of one GPU in a tensor-parallel group of k reading `sequences` sequences. Sharded tensors hold
    1/k of the group's tokens or features. Three saved tensors are whole on every GPU: the gathered inputs of
    the attention projections and of the FFN (each saved once for backward), and the head's input."""
    tokens = sequences * seq
    layer = memory.saved_per_layer(m)
    whole = ("q/k/v projection input", "FFN input")
    per_layer = sum(v * (tokens if name in whole else tokens / k) for name, v in layer.items())
    outside = memory.saved_outside_layers(m)
    rest = sum(v * (tokens if name == "output head input" else tokens / k) for name, v in outside.items())
    parts = {
        "model state": model_state_bytes(m, shards * k),
        "FSDP working copy": memory.fsdp_unsharded_bytes(m, True) / k,
        "saved for backward": m.n_layers * per_layer + rest,
        "loss temporaries": memory.loss_transient_per_token(m) * tokens / k,
    }
    parts["total"] = sum(parts.values())
    return parts


def pipeline_memory(m: Model, stages: int, microbatches: int, seq: int) -> float:
    """Largest stage's peak. In a 1F1B schedule stage i holds at most (stages - i) micro-batches at once."""
    layer = sum(memory.saved_per_layer(m).values())
    peaks = []
    for i, n in enumerate(STAGE_LAYERS[stages]):
        held = n * m.layer_params + (m.embedding_params if i in (0, stages - 1) else 0)
        in_flight = min(microbatches, stages - i)
        saved = n * layer * seq * in_flight
        if i == stages - 1:
            saved += (sum(memory.saved_outside_layers(m).values()) + memory.loss_transient_per_token(m)) * seq
        peaks.append(16 * held / (GPUS // stages) + memory.fsdp_unsharded_bytes(m, True) + saved)
    return max(peaks)


def forecast(data: Path = Path("data")) -> dict:
    ib, nvlink = data / "ib", data / "nvlink"
    parts, steps = components(data), pinned_steps(data)
    s2 = stage2(data, nvlink_rates(nvlink))
    k, margin = s2["k"], s2["margin_ms"]
    m = LLAMA_8B
    embed_g, embed_s = m.embedding_params * BF16, m.embedding_params * FP32
    work = work_ms(parts, m, SEQ, SEQ)
    idle = parts["idle_ms"]["at_16384"] * scale(m, SEQ)["layers"]
    out = dict(parts=parts, scale=scale(m, SEQ), work=work, idle_ms=idle, k=k, margin_ms=margin, layouts={}, pipelines={})

    def layout(name, work_total, holders, exposed, blocking=0.0, extra=0.0, cards=8, note=""):
        opt = optimizer_ms(parts, m, holders)
        step = work_total + opt + idle + exposed + blocking + extra
        out["layouts"][name] = dict(work_ms=work_total, optimizer_ms=opt, exposed_ms=exposed, blocking_ms=blocking,
                                    extra_ms=extra, step_ms=step, cards=cards, note=note,
                                    tokens_per_s=1e3 * SEQ / step,
                                    mfu=flops_per_token(m, SEQ) * 1e3 * SEQ / step / H100_SXM_PEAK_BF16)
        return step

    total = sum(work.values())
    # 16 shards: every collective crosses InfiniBand.
    exposed = ends_ms(k, margin, GPUS, embed_g, embed_s, cluster_rate(ib, "all_gather", embed_g, 8),
                      cluster_rate(ib, "reduce_scatter", embed_s, 8))
    fsdp = layout("fsdp", total, GPUS, exposed)
    # The same on one card per node. One layer's communication now outlasts its compute, so the step is set by
    # communication: the 1B on one card at 4,096 tokens took this many times its isolated communication.
    ratio = steps[("fsdp", 1, 4096)] / total_fsdp_ms(LLAMA_1B, ib, 1)
    one_card = total_fsdp_ms(m, ib, 1)
    layer_comm = one_card / m.n_layers * (m.n_layers * m.layer_params / m.total_params)
    layer_work = total / m.n_layers
    out["one_card"] = dict(total_comm_ms=one_card, ratio=ratio, layer_comm_ms=layer_comm, layer_work_ms=layer_work,
                           step_ms=max(fsdp, ratio * one_card))
    # Two replicas of 8 shards. On the 1B (pinned, 8 cards) two replicas cost the same number of milliseconds
    # more than 16 shards at 4,096 and at 8,192 tokens: a cost per parameter, not per token. Part of it is the
    # optimizer holding twice the parameters; the rest is scaled by the parameter count.
    penalty = mean(steps[("hsdp", 8, t)] - steps[("fsdp", 8, t)] for t in (4096, 8192))
    opt_1b = parts["optimizer_ms"]["at_16384"]            # the difference between 8 and 16 shards on the 1B
    replica_extra = (penalty - opt_1b) * scale(m, SEQ)["params"]
    out["replica_penalty_1b_ms"] = penalty
    layout("hsdp", total, GPUS // 2, exposed, extra=replica_extra)
    # Tensor parallelism inside a node, FSDP across the nodes between the 16/k groups' counterparts.
    for tp in TP_LAYOUTS:
        dp = GPUS // tp
        w = sum(work_ms(parts, m, SEQ, SEQ, 1 / tp).values())
        block = tensor_parallel_ms(m, nvlink, tp, tp, SEQ)
        exposed_dp = ends_ms(k, margin, dp, embed_g / tp, embed_s / tp,
                             cluster_rate(ib, "all_gather", embed_g / tp, 8, dp),
                             cluster_rate(ib, "reduce_scatter", embed_s / tp, 8, dp))
        layout(f"tp{tp}", w, GPUS, exposed_dp, blocking=block["ms"],
               note=f"{block['count']} collectives of {block['message_mb']:.0f} MB")
    # Pipelines: p stages of 16/p shards, m micro-batches of one sequence, 1F1B. A stage's FSDP stays on NVLink.
    for p, mb in PIPELINES:
        stage = stage_work(work, m, p)
        ranks = GPUS // p
        exposed_pp = ends_ms(k, margin, ranks, embed_g, embed_s, nvlink_rate(nvlink, "all_gather", embed_g, ranks),
                             nvlink_rate(nvlink, "reduce_scatter", embed_s, ranks))
        # Hand-offs between stages: one sequence's activations forward and their gradient back, per boundary
        # and micro-batch, at the rate one pair of GPUs reached across the nodes (inside a node it is faster).
        pair = nearest(ib / "all_reduce-n2g2-c8.json", SEQ * m.dim * BF16, gpus=2, nodes=2, cards_per_node=8)
        handoff = 2 * (p - 1) * mb * 1e3 * SEQ * m.dim * BF16 / (pair * 1e9)
        step = (mb - 1) * max(stage) + sum(stage) + optimizer_ms(parts, m, GPUS) + idle + exposed_pp + handoff
        per_gpu = mb * SEQ / p
        out["pipelines"][(p, mb)] = dict(stage_ms=stage, step_ms=step, tokens_per_gpu=per_gpu,
                                         tokens_per_s=1e3 * per_gpu / step, against_control=(per_gpu / step) / (SEQ / fsdp),
                                         ideal=1 - pipeline_bubble(p, mb), busy=mb * sum(stage) / (p * step),
                                         memory_gib=pipeline_memory(m, p, mb, SEQ) / GIB)
    # Memory.
    one = memory.peak_bytes(LLAMA_1B, 16, 1024, shards=8)["total"] / GIB
    measured = None
    with (data / "runs.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            if row["run_id"] == "s3p-node-n1g8-c8-baseline-s1024-t16384-r1":
                measured = float(row["peak_mem_alloc_gb"])
    out["memory"] = dict(
        model_over_measured=dict(model=one, measured=measured),
        fsdp=memory.peak_bytes(m, 1, SEQ, shards=16)["total"] / GIB,
        fsdp_two=memory.peak_bytes(m, 2, SEQ, shards=16)["total"] / GIB,
        fsdp_three=memory.peak_bytes(m, 3, SEQ, shards=16)["total"] / GIB,
        hsdp=memory.peak_bytes(m, 1, SEQ, shards=8)["total"] / GIB,
        **{f"tp{tp}": tp_memory(m, tp, tp, SEQ, GPUS // tp)["total"] / GIB for tp in TP_LAYOUTS})
    # T6: the 1B on one node at 16,384 tokens per GPU. Only attention's work depends on the sequence length.
    base = steps[("node", 8, T6_TOKENS)]
    attn = parts["attention_ms"]["at_16384"]
    one_b = LLAMA_1B
    saved = sum(memory.saved_per_layer(one_b).values())
    ac_per_token = (BF16 * one_b.dim * one_b.n_layers + saved + sum(memory.saved_outside_layers(one_b).values())
                    + memory.loss_transient_per_token(one_b))
    fixed = (model_state_bytes(one_b, 8) + memory.fsdp_unsharded_bytes(one_b, True)) / GIB
    gpu_work = sum(parts[key]["at_16384"] for key in ("matmul_ms", "other_ms"))
    out["t6"] = dict(base_ms=base, attention_1024_ms=attn, rows=[], ac={})
    for seq in T6_SEQS:
        a = attn * seq / 1024
        step = base + a - attn
        out["t6"]["rows"].append(dict(seq=seq, attention_ms=a, step_ms=step, flop_share=attention_share(one_b, seq), time_share=a / step))
    for seq, tokens in ((16384, 16384), (32768, 32768)):
        # Full activation checkpointing runs every block's forward pass twice: one third more GPU work.
        a = attn * (tokens / T6_TOKENS) * seq / 1024
        w = gpu_work * tokens / T6_TOKENS + a
        out["t6"]["ac"][seq] = dict(step_ms=base - gpu_work - attn + w * 4 / 3, time_share=a / w,
                                    memory_gib=fixed + ac_per_token * tokens / GIB,
                                    memory_without_gib=memory.peak_bytes(one_b, 1, tokens, shards=8)["total"] / GIB)
    return out


def render(data: Path = Path("data")):
    f = forecast(data)
    p, s = f["parts"], f["scale"]
    yield "### How the 8B's compute is scaled from the 1B\n"
    yield from table(["Kind of GPU time", "1B, per token (µs)", "1B, fixed (ms)", "Scale to the 8B at 4,096", "8B, one sequence per GPU (ms)"], [
        ["Matrix multiplies", f"{1e3 * p['matmul_ms']['per_token']:.2f}", f"{p['matmul_ms']['fixed']:.1f}", f"{s['matmul']:.2f} per token, {s['layers']:.0f} fixed", f"{f['work']['matmul']:.0f}"],
        ["Attention", f"{1e3 * p['attention_ms']['per_token']:.2f}", "0", f"{s['attention']:.0f}", f"{f['work']['attention']:.0f}"],
        ["Everything else, per token", f"{1e3 * p['other_ms']['per_token']:.2f}", "", f"{s['other']:.0f}", f"{f['work']['other']:.0f}"],
        ["Everything else, fixed (FSDP's copies)", "", f"{p['other_ms']['fixed']:.1f}", f"{s['params']:.2f}", f"{f['work']['fsdp_copies']:.0f}"],
        ["Gaps between kernels", "", f"{p['idle_ms']['at_16384']:.1f}", f"{s['layers']:.0f}", f"{f['idle_ms']:.0f}"]])
    yield ""
    yield (f"From the pinned 16-GPU profiles at 8,192 and 16,384 tokens. Exposure model from Stage 2: K = {f['k']:.2f}, "
           f"M = {f['margin_ms']:.2f} ms.\n")
    yield "### T5: the 8B on 16 GPUs, one 4,096-token sequence per GPU, pinned, 8 cards\n"
    names = dict(fsdp="16 shards", hsdp="2 replicas of 8 shards", tp8="2 shards of 8 tensor-parallel",
                 tp4="4 shards of 4 tensor-parallel", tp2="8 shards of 2 tensor-parallel")
    base = f["layouts"]["fsdp"]["step_ms"]
    yield from table(["Layout", "GPU work", "Optimizer", "Exposed FSDP", "Blocking tensor-parallel", "Other", "Step (ms)", "Tokens/s per GPU", "MFU", "Against 16 shards", "Peak memory (GiB)"],
                [[names[n], f"{v['work_ms']:.0f}", f"{v['optimizer_ms']:.0f}", f"{v['exposed_ms']:.0f}", f"{v['blocking_ms']:.0f}" if v["blocking_ms"] else "",
                  f"{v['extra_ms']:.0f}" if v["extra_ms"] else "", f"{v['step_ms']:.0f}", f"{v['tokens_per_s']:,.0f}", f"{v['mfu']:.1%}",
                  f"{base / v['step_ms']:.2f}x", f"{f['memory'][n]:.0f}"] for n, v in f["layouts"].items()])
    yield ""
    yield (f"\"Gaps between kernels\" ({f['idle_ms']:.0f} ms) is in every step. \"Other\" for two replicas is their extra cost on the 1B "
           f"({f['replica_penalty_1b_ms']:.1f} ms more than 16 shards at both 4,096 and 8,192 tokens, less the optimizer's share) scaled by "
           f"the parameter count, on top of the 16-shard step. "
           f"Tensor parallelism: {', '.join(f'{n}: ' + v['note'] for n, v in f['layouts'].items() if v['note'])}.\n")
    c = f["one_card"]
    yield (f"**One card per node, 16 shards.** One layer's communication in isolation ({c['layer_comm_ms']:.0f} ms) outlasts its compute "
           f"({c['layer_work_ms']:.0f} ms), so the step is set by communication: {c['total_comm_ms']:.0f} ms of it in isolation, times "
           f"{c['ratio']:.2f} (what the 1B on one card showed at 4,096 tokens) = **{c['step_ms']:.0f} ms**.\n")
    mm = f["memory"]["model_over_measured"]
    yield (f"**Memory.** Two sequences per GPU with 16 shards: {f['memory']['fsdp_two']:.0f} GiB by the model, three: "
           f"{f['memory']['fsdp_three']:.0f} GiB. The model has run high: the 1B on one node at 16,384 tokens measured "
           f"{mm['measured']:.1f} GiB against {mm['model']:.1f}. So two should fit in 80 GiB and three should not.\n")
    yield "### T7: pipelines of the 8B, 1F1B, micro-batches of one sequence\n"
    yield from table(["Stages x micro-batches", "Slowest stage per micro-batch (ms)", "Step (ms)", "Tokens/s per GPU", "Against 16 shards, no pipeline",
                 "1 - bubble, (p-1)/(m+p-1)", "GPU busy share", "Peak memory (GiB)"],
                [[f"{pp} x {mb}", f"{max(v['stage_ms']):.0f}", f"{v['step_ms']:.0f}", f"{v['tokens_per_s']:,.0f}", f"{v['against_control']:.2f}",
                  f"{v['ideal']:.2f}", f"{v['busy']:.2f}", f"{v['memory_gib']:.0f}"] for (pp, mb), v in f["pipelines"].items()])
    yield ""
    yield ("Step = (micro-batches - 1) x the slowest stage + one pass through every stage + optimizer + gaps + exposed FSDP + hand-offs. "
           "Stages are uneven (TorchTitan's split, and the head sits in the last one), which is why the forecast differs from the bubble formula.\n")
    t6 = f["t6"]
    yield "### T6: sequence length, the 1B on one node, 16,384 tokens per GPU, pinned\n"
    yield from table(["Sequence length", "Attention's share of FLOPs", "Attention kernels (ms)", "Step (ms)", "Attention's share of the step"],
                [[f"{r['seq']:,}", f"{r['flop_share']:.1%}", f"{r['attention_ms']:.0f}", f"{r['step_ms']:.0f}", f"{r['time_share']:.1%}"] for r in t6["rows"]])
    yield ""
    yield (f"Attention's kernels took {t6['attention_1024_ms']:.1f} ms at sequence length 1,024 and are taken to grow in proportion to it; "
           f"nothing else changes. The step at 1,024 is the pinned one-node measurement ({t6['base_ms']:.1f} ms). Peak memory is predicted "
           "not to change with sequence length: the attention kernel keeps no sequence-by-sequence matrix.\n")
    yield from table(["One sequence of", "Without checkpointing (GiB)", "With full activation checkpointing (GiB)", "Step with it (ms)", "Attention's share of GPU work"],
                [[f"{seq:,}", f"{v['memory_without_gib']:.0f}", f"{v['memory_gib']:.0f}", f"{v['step_ms']:.0f}", f"{v['time_share']:.0%}"] for seq, v in t6["ac"].items()])


if __name__ == "__main__":
    print("\n".join(render()))
