"""notes/FP8_HEAD.md: is the output head's FP8 cost about its size or about not being compiled? (experiment T10)

    python -m analysis.fp8_head             # notes/FP8_HEAD.md from data/runs.csv and data/fp8_head_kernels.json
    python -m analysis.fp8_head --extract-kernels outputs/new.json   # requires all original traces

The runs are `runs/s8.sh`; the predictions are in notes/PREDICTIONS.md under "The head, compiled", written before
any of them. Everything here is computed from recorded rows and profile traces; a run that is missing shows as such.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from analysis.fp8_controls import middle, rows, timed, verdict
from analysis.pilot_report import table

ROOT = Path(__file__).resolve().parents[1]
AGGREGATES = ROOT / "data/fp8_head_kernels.json"
# name -> (label, FP8 layers of 81, head compiled, blocks compiled, the BF16 run it is compared with)
RECIPES = {
    "compile": ("BF16", 0, False, True, None),
    "fp8-head": ("FP8 on the head alone", 1, False, True, "compile"),
    "compile-chead": ("BF16", 0, True, True, "compile"),
    "fp8-head-chead": ("FP8 on the head alone", 1, True, True, "compile-chead"),
    "fp8-chead": ("FP8 on all 81 layers", 81, True, True, "compile-chead"),
    "fused": ("BF16", 0, False, False, None),
    "fp8-blocks-eager": ("FP8 on the 80 block layers", 80, False, False, "fused"),
}
# Profiles: this session's, and the three of the earlier session (runs/s7.sh) the comparison needs.
PROFILES = {"compile": "s7-compile-flex-b4", "fp8-head": "s7-fp8-head-flex-b4", "fp8-nohead": "s7-fp8-nohead-flex-b4",
            "compile-chead": "s8-compile-chead-flex-b4", "fp8-head-chead": "s8-fp8-head-chead-flex-b4",
            "fp8-chead": "s8-fp8-chead-flex-b4", "fused": "s8-fused-flex-b4", "fp8-blocks-eager": "s8-fp8-blocks-eager-flex-b4"}
GROUPS = ("matmul", "compiled", "plain", "rest")


def extract() -> dict:
    """Per profile: kernels launched inside the three profiled steps, summed by group and by name."""
    from analysis.breakdown import align_single_gpu, classify, load
    from analysis.fp8_cost import short

    result = {}
    for name, run in PROFILES.items():
        found = list((ROOT / "traces" / run).glob("iteration_*/rank0_trace.json.gz"))
        if len(found) != 1:
            continue
        kernels, steps, _, launches = load(found[0])
        if len(steps) != 3:
            raise ValueError(f"Expected three complete profile steps for {run}")
        totals, calls = {}, []
        for kernel in align_single_gpu(kernels, steps, launches)[0]:
            group = classify(kernel["name"])
            if group == "matmul":
                calls.append((kernel["window"][1] - kernel["window"][0], short(kernel["name"])))
            if group in ("other", "memcpy"):
                group = "compiled" if kernel["name"].startswith("triton") else "plain"
            entry = totals.setdefault((group, short(kernel["name"])), [0, 0.0])
            entry[0] += 1
            entry[1] += kernel["window"][1] - kernel["window"][0]
        # The twelve longest matrix calls of the three steps. In BF16 the head's three multiplies a step stand out:
        # nine calls of about 11 ms, then the block layers' at under 1 ms.
        longest = [{"name": n, "duration_us": us} for us, n in sorted(calls, reverse=True)[:12]]
        result[run] = {"steps": 3, "longest_matmul_calls": longest, "kernel_totals": [{"group": g, "name": n, "calls": c, "duration_us": us}
                                                     for (g, n), (c, us) in sorted(totals.items())]}
    return result


def by_name(record: dict) -> dict:
    """(group, kernel) -> [calls, milliseconds], both per profiled step."""
    return {(k["group"], k["name"]): [k["calls"] / record["steps"], k["duration_us"] / (1000 * record["steps"])]
            for k in record["kernel_totals"]}


def by_group(kernels: dict) -> dict:
    """The split of notes/FP8_CONTROLS.md: matmul; of the kernels analysis.breakdown has no class for, `compiled` (generated
    by torch.compile) and `plain` (PyTorch's own); and `rest`, every class that has a name (attention, the optimizer...)."""
    out = dict.fromkeys(GROUPS, 0.0)
    for (group, _), (_, ms) in kernels.items():
        out[group if group in GROUPS else "rest"] += ms
    return out


def elements() -> dict:
    """Billions of elements a step converts to FP8: the head, and the 80 layers inside the blocks."""
    from analysis.fp8_cost import TOKENS, converted_elements, linears
    from analysis.predict import LLAMA_1B

    out = {"head": 0, "blocks": 0}
    for _, i, o, n in linears(LLAMA_1B):
        out["head" if o > 100_000 else "blocks"] += n * converted_elements(i, o, TOKENS)
    return {k: v / 1e9 for k, v in out.items()}


def render():
    recorded = rows()
    runs = {name: timed(recorded, f"s8-{name}-flex-b4") for name in RECIPES}
    mid = {name: middle(r) if len(r) == 3 else None for name, r in runs.items()}
    morning = {name: middle(timed(recorded, f"s7-{name}-flex-b4")) for name in ("compile", "fp8-head", "fp8-nohead", "fp8")}
    yield "# FP8 and the output head: size, or not being compiled? (experiment T10)\n"
    yield ("Generated by `python -m analysis.fp8_head` from `data/runs.csv` and `data/fp8_head_kernels.json`. One H100, the 1B "
           "model, four sequences of 4,096 tokens a step. Predictions: [PREDICTIONS.md](PREDICTIONS.md), \"The head, compiled\", "
           "written before these runs. The earlier session's runs are in [FP8_CONTROLS.md](FP8_CONTROLS.md).\n")
    yield ("The earlier session's finding (09:32 UTC the same day): FP8 on the output head alone costs "
           f"{morning['fp8-head'] - morning['compile']:.1f} ms a step of all-layer FP8's {morning['fp8'] - morning['compile']:.1f}. "
           "The head is the largest layer and also the only linear layer TorchTitan's compilation leaves out, so that run "
           "could not say which of the two is the cause. These runs compile the head, and separately stop compiling the blocks.\n")

    yield "## 1. Timed runs\n"
    yield "Median step of each of three runs, then the middle one. The comparison is with the BF16 run compiled the same way.\n"
    body = []
    for name, (label, layers, head, blocks, ref) in RECIPES.items():
        r = runs[name]
        if not r:
            body.append([label, "yes" if blocks else "no", "yes" if head else "no", layers, "not run", "", "", ""])
            continue
        medians = " / ".join(f"{float(x['step_ms_median']):.1f}" for x in r)
        m = mid[name]
        against = f"{m - mid[ref]:+.1f} ms ({(m / mid[ref] - 1) * 100:+.1f}%)" if m and ref and mid[ref] else ("reference" if m else "")
        body.append([label, "yes" if blocks else "no", "yes" if head else "no", layers, medians, f"{m:.1f}" if m else "incomplete", against,
                     f"{middle(r, 'peak_mem_alloc_gb'):.2f}"])
    yield from table(["Recipe", "Blocks compiled", "Head compiled", "FP8 layers", "Three runs, ms", "Middle, ms", "Against its BF16 run", "Peak allocated, GiB"], body)
    yield ""

    if mid["compile"] and mid["fp8-head"] and mid["fp8-head-chead"] and mid["compile-chead"]:
        before, after = mid["fp8-head"] - mid["compile"], mid["fp8-head-chead"] - mid["compile-chead"]
        yield (f"FP8 on the head alone costs {before:+.1f} ms a step with the head left uncompiled "
               f"({morning['fp8-head'] - morning['compile']:+.1f} in the earlier session) and {after:+.1f} ms with the head compiled. "
               f"Compiling the head with no FP8 changes the step by {mid['compile-chead'] - mid['compile']:+.1f} ms.\n")
    if mid["fp8-chead"] and mid["compile-chead"] and mid["compile"]:
        best = min(mid["compile"], mid["compile-chead"])
        yield (f"FP8 on all 81 layers with everything compiled: {mid['fp8-chead']:.1f} ms, {mid['fp8-chead'] - best:+.1f} ms "
               f"({(mid['fp8-chead'] / best - 1) * 100:+.1f}%) against the faster of the two BF16 runs ({best:.1f} ms); "
               f"the earlier session's all-layer FP8 with the head uncompiled was {morning['fp8']:.1f} ms.\n")
    if mid["fused"] and mid["fp8-blocks-eager"]:
        yield (f"With nothing compiled, FP8 on the 80 block layers costs {mid['fp8-blocks-eager'] - mid['fused']:+.1f} ms a step; "
               f"compiled, the same 80 layers cost {morning['fp8-nohead'] - morning['compile']:+.1f} ms in the earlier session.\n")

    aggregates = json.loads(AGGREGATES.read_text()) if AGGREGATES.exists() else {}
    profiles = {name: by_name(aggregates[run]) for name, run in PROFILES.items() if run in aggregates}
    pairs = [("Head, not compiled (earlier session)", "fp8-head", "compile", "head"), ("Head, compiled", "fp8-head-chead", "compile-chead", "head"),
             ("80 block layers, compiled (earlier session)", "fp8-nohead", "compile", "blocks"), ("80 block layers, not compiled", "fp8-blocks-eager", "fused", "blocks")]
    billions = elements()
    yield "## 2. What the conversions cost, per billion elements converted\n"
    yield ("From three profiled steps of each recipe: kernel time summed per step, against the BF16 profile compiled the same "
           "way. I use the net change in plain and other compiled kernels to estimate what scaling, rounding, casting "
           "and copying cost. The profiler adds overhead, so I measure step times in separate runs.\n")
    body = []
    for label, name, ref, part in pairs:
        if name not in profiles or ref not in profiles:
            body.append([label, f"{billions[part]:.1f}", "no profile", "", "", "", ""])
            continue
        a, b = by_group(profiles[name]), by_group(profiles[ref])
        rest = (a["compiled"] - b["compiled"]) + (a["plain"] - b["plain"])
        body.append([label, f"{billions[part]:.1f}", f"{a['matmul'] - b['matmul']:+.1f}", f"{a['compiled'] - b['compiled']:+.1f}",
                     f"{a['plain'] - b['plain']:+.1f}", f"{a['rest'] - b['rest']:+.1f}", f"{rest / billions[part]:.1f}"])
    yield from table(["FP8 on", "Elements converted, billions", "Multiplies, ms", "Other compiled kernels, ms", "Plain kernels, ms",
                 "Kernels with a class of their own, ms", "Conversion ms per billion elements"], body)
    yield ("\nThe last column is the growth of the two middle groups, where the conversions run, over the elements converted. "
           "Kernels with a class of their own are attention, the optimizer, normalisation and the like, which FP8 does not touch. "
           "These are proxies, not timers on the conversions: differences of summed kernel time between two profiles, in which "
           "a fused kernel can also do work BF16 needed. The two rows marked as the earlier session come from another card "
           "and their FP8 runs differ from this session's in more than compilation (which layers are converted; and the "
           "uncompiled run sits on the fused-optimizer rung). The matched comparison is in section 1: the same head, the "
           "same conversion, the same card, compiled and not.")
    yield ""

    for title, name, ref in (("3. The head compiled: which kernels changed", "fp8-head-chead", "compile-chead"),
                             ("4. The blocks not compiled: which kernels changed", "fp8-blocks-eager", "fused")):
        if name not in profiles or ref not in profiles:
            continue
        yield f"## {title}\n"
        yield f"`{name}` against `{ref}`, per profiled step: the ten largest changes.\n"
        a, b = profiles[name], profiles[ref]
        if name == "fp8-head-chead":
            # The head's own multiplies, call by call: in BF16 the nine longest matrix calls of the three steps.
            longest = [c["duration_us"] / 1000 for c in aggregates[PROFILES[ref]]["longest_matmul_calls"]]
            assert longest[8] > 5 * longest[9], "the head's BF16 multiplies should stand clear of the block layers'"
            head_bf16 = sum(longest[:9]) / 3
            head_fp8 = sum(ms for (group, kernel), (_, ms) in a.items() if group == "matmul" and "qqtst" in kernel)
            names = {c["name"] for c in aggregates[PROFILES[ref]]["longest_matmul_calls"][:9]}
            assert len(names) == 3
            family = sum(b[k][1] - a.get(k, [0, 0])[1] for k in b if k[0] == "matmul" and k[1] in names)
            yield (f"The head's own three multiplies, measured call by call: in BF16 they are the three longest matrix calls of "
                   f"every step ({longest[8]:.1f} to {longest[0]:.1f} ms each; the next longest call is {longest[9]:.2f} ms) and "
                   f"take {head_bf16:.1f} ms a step together. In FP8 the three calls take {head_fp8:.1f} ms, "
                   f"{head_bf16 / head_fp8:.2f} times as fast. The three kernel families those calls belong to fell by {family:.1f} ms a step in total: "
                   f"the other {family - head_bf16:.1f} ms is the block layers' own multiplies running slightly faster in this "
                   f"profile, not something FP8 did.\n")
        changes = sorted(((a.get(k, [0, 0])[1] - b.get(k, [0, 0])[1], k) for k in {*a, *b}), key=lambda x: -abs(x[0]))[:10]
        yield from table(["Kernel", "Group", "Calls a step", "ms a step", "Change, ms"],
                    [[k[1], k[0], f"{a.get(k, [0, 0])[0]:.0f}", f"{a.get(k, [0, 0])[1]:.2f}", f"{d:+.2f}"] for d, k in changes])
        yield ""

    loss = {name: recorded.get(f"s8-{name}-flex-b4-loss") for name in ("base", "compile-chead", "fp8-head-chead", "fp8-chead")}
    if loss["base"]:
        yield "## 5. Loss after 400 steps\n"
        yield "Same seed, data order and batch. Only these recipes had loss runs in this session.\n"
        base = float(loss["base"]["final_loss"])
        yield from table(["Recipe", "Final smoothed loss", "Against the baseline"],
                    [[label, f"{float(r['final_loss']):.5f}", f"{(float(r['final_loss']) / base - 1) * 100:+.2f}%" if name != "base" else "reference"]
                     for name, label in (("base", "Baseline (nothing on)"), ("compile-chead", "Compiled BF16, head compiled"),
                                         ("fp8-head-chead", "FP8 on the head alone, head compiled"), ("fp8-chead", "FP8 on all 81, head compiled"))
                     if (r := loss[name])])
        old = {k: float(recorded[f"{v}-loss"]["final_loss"]) for k, v in (("base", "t1-base-flex-b4"), ("compile", "t2-compile-flex-b4"), ("fp8", "t2-fp8-flex-b4"))}
        yield (f"\nFor comparison, with the head not compiled (Dec 22): baseline {old['base']:.5f}, compiled BF16 {old['compile']:.5f} "
               f"({(old['compile'] / old['base'] - 1) * 100:+.2f}%), FP8 on all 81 {old['fp8']:.5f} ({(old['fp8'] / old['base'] - 1) * 100:+.2f}%).\n")

    if mid["fp8-head-chead"] and mid["compile"] and "fp8-head-chead" in profiles and "compile-chead" in profiles:
        a_, b_ = by_group(profiles["fp8-head-chead"]), by_group(profiles["compile-chead"])
        conv = lambda x, y: x["compiled"] - y["compiled"] + x["plain"] - y["plain"]
        cost = {label: conv(by_group(profiles[name]), by_group(profiles[ref])) / billions[part] for label, name, ref, part in pairs
                if name in profiles and ref in profiles}
        slow = [v for k, v in cost.items() if "not compiled" in k]
        fast = [v for k, v in cost.items() if "not compiled" not in k]
        blocks = by_group(profiles["fp8-nohead"]), by_group(profiles["compile"])
        yield "## Where this leaves FP8 at this size\n"
        swing = (mid["fp8-head"] - mid["compile"]) - (mid["fp8-head-chead"] - mid["compile"])
        yield (f"- The matched comparison: the same head, the same conversion and the same card. FP8 on the head alone takes "
               f"{mid['fp8-head']:.1f} ms with the head uncompiled and {mid['fp8-head-chead']:.1f} ms with it compiled, a swing of "
               f"{swing:.1f} ms, while compiling the head moves BF16 by {mid['compile-chead'] - mid['compile']:+.1f} ms. That is "
               f"the evidence that compilation is what made FP8 dear at the head.\n"
               f"- The proxy per billion elements converted points the same way ({min(slow):.1f} to {max(slow):.1f} ms uncompiled, "
               f"{min(fast):.1f} to {max(fast):.1f} compiled) but it spans two sessions and two different groups of layers, so it "
               f"does not show that size is irrelevant in general.\n"
               f"- With the head compiled, FP8 on the head alone is {mid['compile'] - mid['fp8-head-chead']:.1f} ms a step "
               f"({(1 - mid['fp8-head-chead'] / mid['compile']) * 100:.1f}%) faster than compiled BF16 and "
               f"{mid['compile-chead'] - mid['fp8-head-chead']:.1f} ms ({(1 - mid['fp8-head-chead'] / mid['compile-chead']) * 100:.1f}%) "
               f"faster than BF16 with the head compiled too, at a peak of {middle(runs['fp8-head-chead'], 'peak_mem_alloc_gb'):.2f} "
               f"against {middle(runs['compile'], 'peak_mem_alloc_gb'):.2f} GiB. Across its profile matrix time falls "
               f"{-(a_['matmul'] - b_['matmul']):.1f} ms and the kernels outside the named classes grow {conv(a_, b_):.1f} ms.\n"
               f"- Inside the blocks the same trade still loses: the earlier session's profile has matrix time falling "
               f"{-(blocks[0]['matmul'] - blocks[1]['matmul']):.1f} ms and those other kernels growing {conv(*blocks):.1f}. FP8 on "
               f"all 81 layers is {mid['fp8-chead'] - mid['compile']:.1f} ms slower than compiled BF16 with everything compiled "
               f"({mid['fp8-chead'] - mid['compile-chead']:+.1f} against BF16 with the head compiled), with "
               f"{middle(runs['compile'], 'peak_mem_alloc_gb') - middle(runs['fp8-chead'], 'peak_mem_alloc_gb'):.0f} GiB less memory. "
               f"The earlier session's {morning['fp8'] - morning['compile']:.1f} ms penalty was on another card, so the two are not "
               f"one matched ablation.\n"
               f"- Loss figures are distances from the unoptimized baseline on one seed over 400 steps; they do not isolate "
               f"any layer's share.\n"
               f"- Not run: torchao's size filter (the head and the 32 widest block layers) with the head compiled, and anything at "
               f"another model size or batch.\n")
    yield "## 6. Scorecard\n"
    yield "The predictions as written before the runs, in order. Number 9 was added during the session, before its run.\n"
    d = lambda a, b: mid[a] - mid[b] if mid[a] and mid[b] else None
    pct = lambda name: (float(loss[name]["final_loss"]) / float(loss["base"]["final_loss"]) - 1) * 100 if loss.get(name) and loss["base"] else None
    show = lambda v, unit=" ms", sign=True: "not measured" if v is None else (f"{v:+.1f}{unit}" if sign else f"{v:.1f}{unit}")
    gap = d("fp8-head", "compile")
    head_profile = profiles.get("fp8-head-chead"), profiles.get("compile-chead")
    plain = by_group(head_profile[0])["plain"] - by_group(head_profile[1])["plain"] if all(head_profile) else None
    copies = head_profile[0].get(("plain", "copy of an FP8 tensor"), [0, 0])[0] if head_profile[0] else None
    memory = middle(runs["fp8-chead"], "peak_mem_alloc_gb") if len(runs["fp8-chead"]) == 3 else None
    eager = d("fp8-blocks-eager", "fused")
    base_loss = float(loss["base"]["final_loss"]) if loss["base"] else None
    chead_loss = (float(loss["compile-chead"]["final_loss"]) / 6.27312 - 1) * 100 if loss["compile-chead"] else None
    score = [
        [1, "Anchors repeat: FP8 on the head alone (head not compiled) 55 to 66 ms above compiled BF16", show(gap), verdict(gap, 55, 66, 50, 72)],
        [2, "Compiling the head with no FP8: within 1% of compiled BF16", show(d("compile-chead", "compile") and d("compile-chead", "compile") / mid["compile"] * 100, "%"),
         verdict(d("compile-chead", "compile") and d("compile-chead", "compile") / mid["compile"] * 100, -1, 1, -2, 2)],
        [3, "FP8 on the head alone, head compiled: 5 ms faster to 20 ms slower than compiled BF16", show(d("fp8-head-chead", "compile")),
         verdict(d("fp8-head-chead", "compile"), -5, 20, None, 40) + (" (faster than the range allowed)" if d("fp8-head-chead", "compile") is not None and d("fp8-head-chead", "compile") < -5 else "")],
        [4, "FP8 on all 81, head compiled: 8 to 36 ms slower than compiled BF16; still no win", show(d("fp8-chead", "compile")), verdict(d("fp8-chead", "compile"), 8, 36, 0, None)],
        [5, "Its peak memory: 40 to 50 GiB", show(memory, " GiB", False), verdict(memory, 40, 50, None, 55)],
        [6, "Nothing compiled: FP8 on the 80 block layers 230 to 420 ms slower than BF16", show(eager), verdict(eager, 230, 420, 120, None)],
        [7, "Head compiled: the copies of an FP8 tensor are gone and plain kernels grow by under 10 ms",
         "not measured" if plain is None else f"{copies:.0f} copies, plain kernels {plain:+.1f} ms", verdict(plain, -1e9, 10, None, 40) if copies == 0 else "**wrong**" if copies else "not measured"],
        [8, "Loss: baseline 6.26305 again; FP8 on all 81 (head compiled) within 1%; compiled BF16 (head compiled) within 0.2% of 6.27312",
         "not measured" if base_loss is None or pct("fp8-chead") is None or chead_loss is None else f"{base_loss:.5f}; {pct('fp8-chead'):+.2f}%; {chead_loss:+.2f}%",
         "not measured" if base_loss is None or pct("fp8-chead") is None or chead_loss is None
         else "held" if f"{base_loss:.4f}" == "6.2630" and abs(pct("fp8-chead")) <= 1 and abs(chead_loss) <= 0.2 else "**wrong**"],
        [9, "Loss of FP8 on the head alone (head compiled): 0.1% to 0.9% above the baseline", "not measured" if pct("fp8-head-chead") is None else f"{pct('fp8-head-chead'):+.2f}%", verdict(pct("fp8-head-chead"), 0.1, 0.9, None, 1.0)],
    ]
    yield from table(["#", "Prediction", "Measured", "Verdict"], score)
    if all(n in profiles for n in ("fp8-head-chead", "compile-chead", "fp8-blocks-eager", "fused")):
        rate = {}
        for name, ref, part in (("fp8-head-chead", "compile-chead", "head"), ("fp8-blocks-eager", "fused", "blocks")):
            a, b = by_group(profiles[name]), by_group(profiles[ref])
            rate[part] = (a["compiled"] - b["compiled"] + a["plain"] - b["plain"]) / billions[part]
        yield (f"\nThe reading fixed before the runs: the cost follows compilation if the head compiled lands near 3 to 5 ms per billion "
               f"elements and the blocks uncompiled near 13 to 21. Measured: {rate['head']:.1f} and {rate['blocks']:.1f}. "
               f"{'It follows compilation' if rate['head'] < 8 and rate['blocks'] > 10 else 'It does not follow compilation'}"
               f"{'; the compiled head is cheaper per element than the range I gave.' if rate['head'] < 3 else '.'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract-kernels", type=Path, metavar="NEW_FILE",
                        help="Extract kernel totals and longest calls from the original local traces")
    target = parser.parse_args().extract_kernels
    if target:
        summaries = extract()
        missing = set(PROFILES.values()) - summaries.keys()
        if missing:
            parser.error("Expected one original trace per profile. Check " + ", ".join(sorted(missing)))
        with target.open("x") as handle:
            json.dump(summaries, handle, indent=1)
            handle.write("\n")
    else:
        print("\n".join(render()))
