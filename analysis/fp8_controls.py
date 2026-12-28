"""The FP8 controls (experiment T9, one H100, Dec 28): which layers were converted, and one compiler setting.

    python -m analysis.fp8_controls > notes/FP8_CONTROLS.md

Everything from `data/runs.csv` (the `T9` rows and the Dec 22 `T2` rows they repeat), the aligned profiles in
`data/breakdowns/aligned`, the trace aggregates in `data/fp8_kernels.json` and `data/ceilings`. The predictions are
quoted from `notes/PREDICTIONS.md` ("FP8 controls", written before the runs); this module only scores them.
"""
from __future__ import annotations

import csv
import argparse
import json
from pathlib import Path
import statistics

from analysis.pilot_report import table

ROOT = Path(__file__).resolve().parents[1]
# name in the run ID -> label, FP8 layers of 81, the compiler setting
RECIPES = {"compile": ("Compiled BF16", 0, "off"), "compile-casts": ("Compiled BF16, compiler setting on", 0, "on"),
           "fp8-filter": ("Rowwise FP8, the 33 layers the size filter keeps", 33, "on"),
           "fp8": ("Rowwise FP8, all 81 layers", 81, "on"), "base": ("Baseline (nothing on)", 0, "off"),
           # added during the session, timed only
           "fp8-head": ("Rowwise FP8, the output head alone", 1, "on"),
           "fp8-nohead": ("Rowwise FP8, the 80 layers inside the blocks", 80, "on"),
           "fp8-small": ("Rowwise FP8, the 48 layers the size filter leaves out", 48, "on")}
OLD = {"compile": "t2-compile-flex-b4", "fp8": "t2-fp8-flex-b4", "base": "t1-base-flex-b4"}


def rows() -> dict[str, dict]:
    with (ROOT / "data/runs.csv").open(newline="") as f:
        return {r["run_id"]: r for r in csv.DictReader(f)}


def timed(table_rows: dict, prefix: str) -> list[dict]:
    return [table_rows[k] for k in (f"{prefix}-r{i}" for i in (1, 2, 3)) if k in table_rows]


def middle(runs: list[dict], column: str = "step_ms_median") -> float:
    return statistics.median(float(r[column]) for r in runs)


PROFILES = (
    ("compile (Dec 22)", "s1-compile-flex-b4"), ("fp8 (Dec 22)", "s1-fp8-flex-b4"),
    ("compile", "s7-compile-flex-b4"), ("compile-casts", "s7-compile-casts-flex-b4"),
    ("fp8-nohead", "s7-fp8-nohead-flex-b4"), ("fp8-head", "s7-fp8-head-flex-b4"),
    ("fp8-filter", "s7-fp8-filter-flex-b4"), ("fp8", "s7-fp8-flex-b4"),
)
AGGREGATES = ROOT / "data/fp8_kernels.json"


def extract_kernels() -> dict:
    """Keep counts for section 5 and per-name totals for section 8. Requires original traces."""
    from analysis.breakdown import align_single_gpu, classify, load
    from analysis.fp8_cost import short

    result = {}
    for name, run in PROFILES:
        trace, = (ROOT / "traces" / run).glob("iteration_*/rank0_trace.json.gz")
        kernels, steps, _, launches = load(trace)
        selected = align_single_gpu(kernels, steps, launches)[0]
        if len(steps) != 3:
            raise ValueError(f"Expected three complete profile steps for {run}")
        counts = [sum(k["name"].startswith(prefix) for k in selected)
                  for prefix in ("nvjet_sm90_tst_", "nvjet_sm90_qqtst_")]
        result[run] = {"steps": len(steps), "bf16_calls": counts[0], "fp8_calls": counts[1]}
        if name not in ("compile", "fp8-head", "fp8-nohead", "fp8"):
            continue
        totals = {}
        for kernel in selected:
            group = classify(kernel["name"])
            if group in ("other", "memcpy"):
                group = "compiled" if kernel["name"].startswith("triton") else "plain"
            entry = totals.setdefault((group, short(kernel["name"])), [0, 0.0])
            entry[0] += 1
            start, end = kernel["window"]
            entry[1] += end - start
        result[run]["kernel_totals"] = [
            {"group": group, "name": label, "calls": count, "duration_us": us}
            for (group, label), (count, us) in sorted(totals.items())
        ]
    return result


def kernels_by_name(record: dict) -> dict:
    """Return mean calls and summed duration in milliseconds per profiled step."""
    n = record["steps"]
    return {(k["group"], k["name"]): [k["calls"] / n, k["duration_us"] / (1000 * n)]
            for k in record["kernel_totals"]}


def aligned(run: str) -> dict | None:
    path = ROOT / f"data/breakdowns/aligned/{run}.rank0_trace.json"
    return json.loads(path.read_text()) if path.exists() else None


def verdict(value: float | None, low: float, high: float, wrong_low: float | None = None, wrong_high: float | None = None) -> str:
    """held: inside the predicted range. wrong: past the line the prediction named. Otherwise: missed its range."""
    if value is None:
        return "not measured"
    if low <= value <= high:
        return "held"
    if (wrong_low is not None and value <= wrong_low) or (wrong_high is not None and value >= wrong_high):
        return "**wrong**"
    return "outside the range, short of the line that makes it wrong"


def render():
    aggregates = json.loads(AGGREGATES.read_text())
    r = rows()
    t9 = {k: v for k, v in r.items() if v["experiment"] == "T9"}
    yield "# FP8 controls on one H100 (experiment T9)\n"
    yield ("Generated by `python -m analysis.fp8_controls`. The 1B at four sequences of 4,096 tokens (16,384 tokens a "
           f"step), one H100, {len(t9)} recorded runs. Every row here was recorded only after the run itself reported the "
           "number of FP8 layers and the compiler setting shown (`bench/record.py`). \"Compiler setting\" is "
           "`torch._inductor.config.emulate_precision_casts`, which TorchTitan turns on for the whole compiled model when "
           "the rowwise FP8 recipe is used.\n")

    yield ('The [filter test](../tests/test_fp8_controls.py) found that TorchTitan 0.3.0’s '
           '`filter_fqns=["auto_filter_small_kn"]` converts zero layers. The measured filtered run used '
           '[`fp8_small_layers`](../configs/recipes.py) to apply torchao’s rule directly and exclude 48 names. '
           'The [kernel aggregates](../data/fp8_kernels.json) supply the counts and durations in sections 5 and 8.\n')
    yield "## 1. Timed runs\n"
    yield "Three runs each, 60 timed steps after 20 discarded; the middle run's median is the figure used.\n"
    base = timed(t9, "s7-compile-flex-b4")
    ref = middle(base) if base else None
    out, mid = [], {}
    for name in ("compile", "compile-casts", "fp8-small", "fp8-nohead", "fp8-head", "fp8-filter", "fp8"):
        runs = timed(t9, f"s7-{name}-flex-b4")
        if not runs:
            continue
        label, layers, casts = RECIPES[name]
        mid[name] = middle(runs)
        seen = {x["notes"].split("; ")[-1] for x in runs}
        assert seen == {f"float8_layers={layers}/81 precision_casts={casts}"}, seen
        out.append([label, f"{layers} of 81", casts, " / ".join(f"{float(x['step_ms_median']):.1f}" for x in runs), f"{mid[name]:.1f}",
                    f"{middle(runs, 'tokens_per_s_per_gpu'):,.0f}", f"{mid[name] / ref:.3f}" if ref else "",
                    f"{middle(runs, 'peak_mem_alloc_gb'):.2f}"])
    yield from table(["Recipe", "FP8 layers", "Compiler setting", "Step, ms (three runs)", "Middle", "Tokens/s", "Step against compiled BF16", "Peak memory, GiB"], out)

    yield "\n## 2. The Dec 22 pair, repeated\n"
    out = []
    for name in ("compile", "fp8"):
        old = timed(r, OLD[name])
        if old and name in mid:
            out.append([RECIPES[name][0], f"{middle(old):.1f}", f"{mid[name]:.1f}", f"{100 * (mid[name] / middle(old) - 1):+.1f}%"])
    old_ratio = middle(timed(r, OLD["fp8"])) / middle(timed(r, OLD["compile"]))
    ratio = mid["fp8"] / mid["compile"] if {"fp8", "compile"} <= mid.keys() else None
    if ratio:
        out.append(["All-layer FP8 against compiled BF16", f"{old_ratio:.3f}", f"{ratio:.3f}", ""])
    yield from table(["", "Dec 22", "Dec 28", "Change"], out)

    yield "\n## 3. Where the difference comes from\n"
    if ref and "fp8" in mid:
        gap = mid["fp8"] - ref
        out = [["All-layer FP8", f"{gap:+.1f}", "100%"]]
        for name, label in (("fp8-filter", "FP8 on the 33 filtered layers (32 in the feed-forwards and the head)"),
                            ("fp8-head", "FP8 on the head alone"), ("fp8-nohead", "FP8 on the 80 layers inside the blocks"),
                            ("fp8-small", "FP8 on the 48 layers the filter leaves out"), ("compile-casts", "The compiler setting alone, no FP8")):
            if name in mid:
                out.append([label, f"{mid[name] - ref:+.1f}", f"{100 * (mid[name] - ref) / gap:.0f}%"])
        yield from table(["Against compiled BF16", "ms per step", "Share of all-layer FP8's gap"], out)

    if {"compile", "fp8", "fp8-head", "fp8-nohead", "fp8-filter"} <= mid.keys():
        parts = (mid["fp8-head"] - ref) + (mid["fp8-nohead"] - ref)
        repeat = [float(x["step_ms_median"]) for x in timed(t9, "s7-fp8-head-flex-b4")]
        memory = lambda name: middle(timed(t9, f"s7-{name}-flex-b4"), "peak_mem_alloc_gb")
        yield (f"\nThe waterfall uses unrounded medians. The two separate increases "
               f"sum to {parts:.1f} ms. The difference from the all-layer increase is {gap-parts:+.1f} ms, "
               f"compared with a {max(repeat)-min(repeat):.1f} ms spread across the head-only medians. "
               f"The block-only step took {100*(mid['fp8-nohead']/ref-1):.1f}% longer than compiled BF16 "
               f"with {memory('compile')-memory('fp8-nohead'):.0f} GiB less peak allocated memory. "
               f"The filtered step took {mid['fp8-filter']-mid['fp8']:.1f} ms longer than all-layer FP8.")

    yield "\n## 4. Loss after 400 steps (same seed, data order and batch)\n"
    yield "Only these five recipes had loss runs. Each loss is the mean of the final 20 steps.\n"
    out, losses = [], {}
    for name in ("base", "compile", "compile-casts", "fp8-filter", "fp8"):
        row = t9.get(f"s7-{name}-flex-b4-loss")
        if row:
            losses[name] = float(row["final_loss"])
    for name, loss in losses.items():
        old = r.get(OLD[name] + "-loss") if name in OLD else None
        out.append([RECIPES[name][0], f"{loss:.5f}", f"{100 * (loss / losses['base'] - 1):+.2f}%" if "base" in losses else "",
                    t9[f"s7-{name}-flex-b4-loss"]["parity_ok"], f"{float(old['final_loss']):.5f}" if old and old["final_loss"] else ""])
    yield from table(["Recipe", "Final loss", "Against today's baseline", "Within 1%", "Dec 22"], out)

    yield "\n## 5. Profiles (three steps each, profiler on: read the shares, not the step time)\n"
    out, prof = [], {}
    for name, run in PROFILES:
        doc = aligned(run)
        if not doc:
            raise FileNotFoundError(f"Missing aligned breakdown for {run}")
        record = aggregates[run]
        m = doc["mean"]
        counts = tuple(record[key] / record["steps"] for key in ("bf16_calls", "fp8_calls"))
        prof[name] = dict(m, counts=counts)
        label = RECIPES[name.split(" ")[0]][0] + (" (Dec 22)" if "Dec 22" in name else "")
        out.append([label, f"{m['step_ms']:.1f}", f"{m['matmul_ms']:.2f}", f"{m['attention_ms']:.1f}", f"{m['other_ms']:.1f}",
                    f"{counts[0]:.0f} + {counts[1]:.0f}" if counts else ""])
    yield from table(["Profile", "Step, ms", "Matrix kernels, ms", "Attention, ms", "Other GPU work, ms", "Matrix kernels a step, BF16 family + FP8 family"], out)

    yield "\n## 6. The bare multiply and the copy rate on each card\n"
    cards = {day: json.loads((ROOT / f"data/ceilings/{name}.json").read_text()) for day, name in (("Dec 22", "s1-t0a"), ("Dec 28", "s7-t0a"))
             if (ROOT / f"data/ceilings/{name}.json").exists()}
    keys = (("BF16 multiply, TFLOP/s", "bf16"), ("FP8 multiply, inputs already converted, TFLOP/s", "fp8_e4m3_tensorwise"), ("Copy inside the GPU, TB/s", "device_copy"))
    yield from table(["", *cards], [[label, *(f"{doc[key]['rate'] / 1e12:,.2f}" if key == "device_copy" else f"{doc[key]['rate'] / 1e12:,.0f}" for doc in cards.values())]
                                   for label, key in keys])

    yield "\n## 7. Scorecard for the predictions of Dec 28, 09:25 UTC\n"
    yield ("The [original forecast](PREDICTIONS.md) put the filtered step near 351 ms. It assumed the 33 "
           "layers would retain 60% of the elements converted and 60% of the additional work.\n")
    rel = lambda name: mid[name] / ref if ref and name in mid else None
    out = []
    out.append(["1", "All-layer FP8 against compiled BF16: 1.22 to 1.29 (wrong outside 1.20 to 1.31); compiled BF16 293 to 317 ms, all-layer FP8 367 to 398 ms",
                f"{ratio:.3f}; {mid['compile']:.1f} and {mid['fp8']:.1f} ms" if ratio else "",
                "held" if ratio and 1.22 <= ratio <= 1.29 and 293 <= mid["compile"] <= 317 and 367 <= mid["fp8"] <= 398 else
                "**wrong**" if ratio and not 1.20 <= ratio <= 1.31 else "not measured" if not ratio else "outside the range, short of the line that makes it wrong"])
    v = rel("fp8-filter")
    near_all = v is not None and "fp8" in mid and mid["fp8-filter"] >= 0.98 * mid["fp8"]
    out.append(["2", "Filtered FP8: 335 to 368 ms, 1.10 to 1.21 times compiled BF16 (wrong at 1.01 or under, or within 2% of all-layer FP8)",
                f"{mid['fp8-filter']:.1f} ms, {v:.3f}" if v else "", "**wrong**" if near_all else verdict(v, 1.10, 1.21, wrong_low=1.01)])
    v = rel("compile-casts")
    out.append(["3", "The compiler setting alone: 0 to 3% slower (wrong if more than 5% slower or more than 1% faster)",
                f"{100 * (v - 1):+.1f}%" if v else "", verdict(v, 1.0, 1.03, wrong_low=0.99, wrong_high=1.05)])
    runs = timed(t9, "s7-fp8-filter-flex-b4")
    v = middle(runs, "peak_mem_alloc_gb") if runs else None
    out.append(["4", "Filtered FP8's peak memory: 51 to 55 GiB (wrong outside 49 to 57)", f"{v:.2f}" if v else "", verdict(v, 51, 55, wrong_low=49, wrong_high=57)])
    if {"base", "fp8-filter", "compile", "compile-casts"} <= losses.keys():
        f = abs(losses["fp8-filter"] / losses["base"] - 1)
        c = abs(losses["compile-casts"] / losses["compile"] - 1)
        further = "fp8" in losses and f > abs(losses["fp8"] / losses["base"] - 1)
        out.append(["5", "Filtered FP8's loss within 1% of the baseline's and no further than all-layer FP8's; the compiler setting moves compiled BF16's loss by under 0.1%",
                    f"{100 * (losses['fp8-filter'] / losses['base'] - 1):+.2f}%; {100 * (losses['compile-casts'] / losses['compile'] - 1):+.3f}%",
                    "**wrong**: over 1% from the baseline" if f > 0.01 else
                    "**wrong** by its own line: within 1%, but further from the baseline than all-layer FP8" if further else
                    "held" if c < 0.001 else "first half held, the compiler setting moved the loss more than 0.1%"])
    drift = {name: abs(losses[name] / float(r[OLD[name] + "-loss"]["final_loss"]) - 1) for name in OLD if name in losses and OLD[name] + "-loss" in r}
    if drift:
        worst = max(drift.values())
        out.append(["6", "Baseline, compiled BF16 and all-layer FP8 losses within 0.2% of Dec 22's (wrong beyond 0.5%)",
                    ", ".join(f"{100 * (losses[n] / float(r[OLD[n] + '-loss']['final_loss']) - 1):+.3f}%" for n in drift), verdict(worst, 0, 0.002, wrong_high=0.005)])
    p = prof.get("fp8-filter")
    if p and p["counts"]:
        ok = p["counts"] == (144, 99)
        out.append(["7", "Filtered profile: 243 matrix kernels a step, 99 from the FP8 family; they take 105 to 113 ms",
                    f"{p['counts'][0]:.0f} + {p['counts'][1]:.0f}; {p['matmul_ms']:.2f} ms",
                    "**wrong**: the recipe did not convert what it says" if not ok else "held" if 105 <= p["matmul_ms"] <= 113 else "the count held, the time did not"])
    if len(cards) == 2:
        change = [cards["Dec 28"][key]["rate"] / cards["Dec 22"][key]["rate"] - 1 for _, key in keys]
        worst = max(abs(c) for c in change)
        out.append(["8", "Bare multiplies and copy rate within 3% of Dec 22's (wrong beyond 5%)", ", ".join(f"{100 * c:+.1f}%" for c in change),
                    verdict(worst, 0, 0.03, wrong_high=0.05)])
    yield from table(["#", "Prediction", "Measured", "Verdict"], out)

    base = kernels_by_name(aggregates["s7-compile-flex-b4"])
    splits = {name: kernels_by_name(aggregates[f"s7-{name}-flex-b4"]) for name in ("fp8-head", "fp8-nohead", "fp8")}
    if base and all(splits.values()):
        yield "\n## 8. The head against the blocks, kernel by kernel\n"
        yield ("TorchTitan compiles each transformer block and not the output head (`apply_compile`: \"Apply "
               "torch.compile to each TransformerBlock\"). Summed kernel durations per profiled step, as the change from "
               "today's compiled BF16 profile. \"Compiled\" kernels are the ones torch.compile generated (several "
               "operations fused into one pass); \"plain\" kernels are stock PyTorch ones, one operation over a whole "
               "tensor each. Durations of kernels that overlap are both counted.\n")
        groups = (("matmul", "Matrix multiplies"), ("attention", "Attention kernels"), ("compiled", "Other compiled kernels"),
                  ("plain", "Plain PyTorch kernels"), ("optimizer", "Optimizer"))
        total = lambda doc, group: sum(v[1] for (g, _), v in doc.items() if g == group)
        rows_ = [[label, *(f"{total(doc, group) - total(base, group):+.1f}" for doc in splits.values())] for group, label in groups]
        rows_.append(["All kernels", *(f"{sum(v[1] for v in doc.values()) - sum(v[1] for v in base.values()):+.1f}" for doc in splits.values())])
        rows_.append(["Timed step (section 1)", *(f"{mid[name] - ref:+.1f}" if name in mid and ref else "" for name in splits)])
        yield from table(["Change from compiled BF16, ms per step", "FP8 on the head alone", "FP8 on the 80 block layers", "FP8 on all 81"], rows_)
        for name, label in (("fp8-head", "FP8 on the head alone"), ("fp8-nohead", "FP8 on the 80 block layers")):
            doc = splits[name]
            change = sorted(((doc.get(k, [0, 0])[1] - base.get(k, [0, 0])[1], k) for k in doc.keys() | base.keys()), reverse=True)
            yield f"\n**{label}: the eight kernels that grew most and the four that shrank most**\n"
            yield from table(["Kernel", "Kind", "Calls a step, BF16", "Calls a step, here", "ms a step, BF16", "ms a step, here", "Change"],
                             [[f"`{k[1][:70]}`", k[0], f"{base.get(k, [0, 0])[0]:.0f}", f"{doc.get(k, [0, 0])[0]:.0f}", f"{base.get(k, [0, 0])[1]:.2f}",
                               f"{doc.get(k, [0, 0])[1]:.2f}", f"{d:+.2f}"] for d, k in change[:8] + change[-4:]])
        from analysis.fp8_cost import TOKENS, converted_elements, linears
        from analysis.predict import LLAMA_1B
        elements = {"head": 0, "blocks": 0}
        for _, i, o, n in linears(LLAMA_1B):
            elements["head" if o > 100_000 else "blocks"] += n * converted_elements(i, o, TOKENS)
        head_ms = total(splits["fp8-head"], "plain") - total(base, "plain")
        block_ms = total(splits["fp8-nohead"], "compiled") - total(base, "compiled")
        yield (f"\nPer element converted: the head converts {elements['head'] / 1e9:.1f} billion elements a step and its plain kernels "
               f"grew by {head_ms:.1f} ms, {head_ms / (elements['head'] / 1e9):.1f} ms per billion; the 80 block layers convert "
               f"{elements['blocks'] / 1e9:.1f} billion and their compiled kernels grew by {block_ms:.1f} ms, "
               f"{block_ms / (elements['blocks'] / 1e9):.1f} ms per billion. The head is both the one layer outside the compiled "
               "blocks and the largest layer, so these runs cannot say which of the two makes its conversions dearer.")
        from analysis.fp8_cost import summary
        entries = TOKENS * LLAMA_1B.vocab
        yield (f"\nThe head produces {TOKENS:,} × {LLAMA_1B.vocab:,} scores. The gradient has {entries / 1e9:.1f} "
               f"billion elements and is converted twice. The [two-pass estimate](FP8.md) of {summary()['two_pass_ms']:.1f} ms "
               "assumes uniform cost per element across the model. The two kernel groups above give indirect measures "
               "that differ by about fivefold. T9 kept the head outside compilation throughout.")
        if {"fp8-filter", "fp8-head", "fp8-nohead", "fp8-small"} <= mid.keys():
            parts = (mid["fp8-head"] - ref) + (mid["fp8-nohead"] - ref) - (mid["fp8-small"] - ref)
            yield (f"\nBy subtraction, the 32 feed-forward layers the filter keeps cost {(mid['fp8-nohead'] - ref) - (mid['fp8-small'] - ref):+.1f} ms "
                   f"(the 80 block layers less the 48 small ones). With the head's {mid['fp8-head'] - ref:+.1f} ms that makes {parts:+.1f} ms for the "
                   f"filter's 33 layers, against {mid['fp8-filter'] - ref:+.1f} ms measured: the splits add up for head plus blocks "
                   "(section 9, prediction 12) but not exactly for this mix, so the per-group figures are good to about 10 ms.")
        copies = {name: doc.get(("plain", "copy of an FP8 tensor"), [0, 0]) for name, doc in splits.items()}
        yield ("\nThe expectation written before these two profiles (copies of an FP8 tensor: in the head-only profile, "
               "not in the one without the head): " + ", ".join(f"{name} {c[0]:.0f} calls and {c[1]:.2f} ms a step" for name, c in copies.items()) + ".")

    if ref and {"fp8-small", "fp8-head", "fp8-nohead"} & mid.keys():
        yield "\n## 9. Scorecard for the predictions added during the session (09:53 UTC, before the three split runs)\n"
        gap = lambda name: mid[name] - ref if name in mid else None
        out = []
        v = mid.get("fp8-small")
        out.append(["9", "FP8 on the 48 small layers alone: 296 to 310 ms (wrong at 315 ms or more)", f"{v:.1f} ms" if v else "", verdict(v, 296, 310, wrong_high=315)])
        v = gap("fp8-head")
        out.append(["10", "FP8 on the head alone: 40 to 75 ms over compiled BF16 (wrong under 25 ms)", f"{v:+.1f} ms" if v is not None else "", verdict(v, 40, 75, wrong_low=25)])
        v = gap("fp8-nohead")
        out.append(["11", "FP8 on the 80 block layers: at most 30 ms over compiled BF16 (wrong over 45 ms)", f"{v:+.1f} ms" if v is not None else "", verdict(v, -6, 30, wrong_high=45)])
        if gap("fp8-head") is not None and gap("fp8-nohead") is not None:
            v = gap("fp8-head") + gap("fp8-nohead")
            out.append(["12", f"The head's gap and the blocks' gap add up to 60 to 90 ms (all 81 layers: {mid['fp8'] - ref:+.1f}; wrong outside 50 to 100)",
                        f"{v:+.1f} ms", verdict(v, 60, 90, wrong_low=50, wrong_high=100)])
        yield from table(["#", "Prediction", "Measured", "Verdict"], out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract-kernels", type=Path, metavar="NEW_FILE",
                        help="Extract compact kernel totals from the original local traces")
    target = parser.parse_args().extract_kernels
    if target:
        summaries = extract_kernels()
        with target.open("x") as handle:
            json.dump(summaries, handle, indent=2)
            handle.write("\n")
    else:
        print("\n".join(render()))
