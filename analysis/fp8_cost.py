"""Why rowwise FP8 lost on the 1B: the arithmetic behind it, from shapes and rates already measured.

    python -m analysis.fp8_cost > notes/FP8.md

No new measurement. Layer shapes come from analysis.predict, the bare multiply and copy rates from data/ceilings,
kernel times from the aligned profiles in data/breakdowns/aligned. Everything here was worked out after the runs:
it is an explanation a reader can check, not a prediction.

What a converted layer does each step (torchao 0.18, recipe "rowwise", read from float8_linear.py): three multiplies
(output, gradient of the input, gradient of the weight) and, for each, both operands scaled and stored as FP8. The
input, the weight and the output's gradient are each converted twice, along different axes: six conversions a layer.
"""
from __future__ import annotations

import json
from pathlib import Path

from analysis.pilot_report import table
from analysis.predict import LLAMA_1B, LLAMA_8B, Model

ROOT = Path(__file__).resolve().parents[1]
CEILINGS = ROOT / "data/ceilings/s1-t0a.json"
ALIGNED = ROOT / "data/breakdowns/aligned"
BF16_RUN, FP8_RUN = "s1-compile-flex-b4", "s1-fp8-flex-b4"
TOKENS = 4 * 4096                 # the ladder's step: four sequences of 4,096 tokens
CONVERSIONS = 6                   # per layer per step, see the module docstring
BYTES_PER_ELEMENT = 2 + 2 + 1     # the two-pass model: read BF16 for the row maximum, read it again to scale, write FP8
FP8_MARKS = ("float8", "scaled_mm", "amax", "exp2")


def linears(m: Model) -> list[tuple[str, int, int, int]]:
    """(name, inputs, outputs, how many) for every linear layer. TorchTitan fuses query, key and value into one."""
    d, h, kv = m.dim, m.ffn_dim, m.n_kv_heads * m.head_dim
    return [("Attention: query, key, value (one layer)", d, d + 2 * kv, m.n_layers),
            ("Attention: output", d, d, m.n_layers),
            ("Feed-forward: w1", d, h, m.n_layers),
            ("Feed-forward: w3", d, h, m.n_layers),
            ("Feed-forward: w2", h, d, m.n_layers),
            ("Output head", d, m.vocab, 1)]


def skipped_by_filter(inputs: int, outputs: int) -> bool:
    """torchao's opt-in `auto_filter_small_kn` for the rowwise recipe (float8_linear_utils._auto_filter_for_rowwise):
    True where it leaves a layer in BF16 because "dims below these thresholds may result in worse performance"."""
    n, k = outputs, inputs
    return n % 16 != 0 or k % 16 != 0 or n <= 2048 or k <= 1024 or (n <= 4096 and k <= 2048)


def multiply_flops(inputs: int, outputs: int, tokens: int) -> int:
    """Three multiplies a step, each 2 x inputs x outputs per token."""
    return 6 * inputs * outputs * tokens


def converted_elements(inputs: int, outputs: int, tokens: int) -> int:
    """Elements passed through a conversion each step: input, weight and output gradient, twice each."""
    return (CONVERSIONS // 3) * (tokens * inputs + inputs * outputs + tokens * outputs)


def rates() -> dict:
    doc = json.loads(CEILINGS.read_text())
    return dict(bf16=doc["bf16"]["rate"], fp8=doc["fp8_e4m3_tensorwise"]["rate"], copy=doc["device_copy"]["rate"],
                size=doc["matrix_size"])


def profile(run: str) -> dict:
    return json.loads((ALIGNED / f"{run}.rank0_trace.json").read_text())


def short(name: str) -> str:
    """A kernel name a table can hold: Triton names as they are, PyTorch's by the operation inside them."""
    if name.startswith("triton"):
        return name if len(name) <= 86 else name[:83] + "..."
    for mark, label in (("float8_copy_kernel", "copy of an FP8 tensor"), ("ConvertToFloat8", "convert FP32 to FP8"),
                        ("MulFunctor<c10::complex<float>", "multiply, complex FP32"), ("MulFunctor<float>", "multiply, FP32"), ("launch_clamp_scalar", "clamp, FP32"),
                        ("AbsFunctor<c10::BFloat16>", "absolute value, BF16"), ("direct_copy_kernel", "copy"),
                        ("bfloat16_copy_kernel", "copy to BF16"), ("CUDAFunctor_add<float>", "add, FP32"),
                        ("chunk_cat", "concatenate"), ("multi_tensor_apply", "optimizer (multi-tensor)"),
                        ("FillFunctor", "fill")):
        if mark in name:
            return label
    return name.split("(")[0][-70:]


def is_fp8_work(name: str) -> bool:
    return any(mark in name for mark in FP8_MARKS) or "Float8" in name


def summary(m: Model = LLAMA_1B, tokens: int = TOKENS) -> dict:
    r = rates()
    layers = linears(m)
    flops = sum(multiply_flops(i, o, tokens) * n for _, i, o, n in layers)
    elements = sum(converted_elements(i, o, tokens) * n for _, i, o, n in layers)
    bf16_ms, fp8_ms = 1e3 * flops / r["bf16"], 1e3 * flops / r["fp8"]
    two_pass_ms = 1e3 * elements * BYTES_PER_ELEMENT / r["copy"]
    return dict(layers=sum(n for *_, n in layers), skipped=sum(n for _, i, o, n in layers if skipped_by_filter(i, o)),
                flops=flops, elements=elements, bf16_ms=bf16_ms, fp8_ms=fp8_ms, saved_ms=bf16_ms - fp8_ms,
                two_pass_ms=two_pass_ms, net_ms=bf16_ms - fp8_ms - two_pass_ms)


def render():
    r, bf16, fp8 = rates(), profile(BF16_RUN), profile(FP8_RUN)
    yield "# Rowwise FP8 on the 1B: the arithmetic behind the result\n"
    yield ("Generated by `python -m analysis.fp8_cost`. No new measurement: shapes, the bare multiply and copy rates "
           "(`data/ceilings`) and the aligned profiles (`data/breakdowns/aligned`). Worked out after the runs, so it is an "
           "explanation to check and not a prediction. Times are milliseconds per step of four 4,096-token sequences.\n")

    yield "## 1. The layers, against torchao's size filter\n"
    yield ("The Dec 22 recipe converted all 81 linear layers. torchao 0.18.0’s `_auto_filter_for_rowwise` "
           "would leave a layer in BF16 if it has at most 2,048 outputs, at most 1,024 inputs, or at most "
           "4,096 outputs with at most 2,048 inputs. The thresholds came from H100 benchmarks.\n")
    yield ('In TorchTitan 0.3.0, `filter_fqns=["auto_filter_small_kn"]` silently converts **zero** layers. '
           'TorchTitan passes a configuration to a filter that expects an `nn.Linear`. The [test](../tests/test_fp8_controls.py) '
           'checks both model sizes. For the [Dec 28 controls](FP8_CONTROLS.md), '
           '[`fp8_small_layers`](../configs/recipes.py) called torchao’s function on linear layers of the right shapes '
           'and passed the rejected names to the converter. That run converted 33 layers, including the output head.\n')
    rows = []
    for m in (LLAMA_1B, LLAMA_8B):
        for name, i, o, n in linears(m):
            rows.append([m.name, name, f"{i:,}", f"{o:,}", n, "left in BF16" if skipped_by_filter(i, o) else "converted"])
    yield from table(["Model", "Layer", "Inputs", "Outputs", "Layers", "With the filter"], rows)
    for m in (LLAMA_1B, LLAMA_8B):
        s = summary(m)
        yield f"\n{m.name}: {s['layers']} linear layers, of which the filter would leave {s['skipped']} in BF16."

    s = summary()
    yield "\n## 2. What the multiplies should save\n"
    yield (f"A bare {r['size']:,} x {r['size']:,} multiply ran at {r['bf16'] / 1e12:,.0f} TFLOP/s in BF16 and "
           f"{r['fp8'] / 1e12:,.0f} with FP8 inputs already converted. A step's linear layers do "
           f"{s['flops'] / 1e12:,.1f} TFLOP of multiplies (three per layer: 6 x inputs x outputs per token).\n")
    yield from table(["", "At the bare multiply's rate", "Matrix kernels in the profile"],
                     [["Compiled BF16", f"{s['bf16_ms']:.1f}", f"{bf16['mean']['matmul_ms']:.2f}"],
                      ["Rowwise FP8", f"{s['fp8_ms']:.1f}", f"{fp8['mean']['matmul_ms']:.2f}"],
                      ["Saved", f"{s['saved_ms']:.1f}", f"{bf16['mean']['matmul_ms'] - fp8['mean']['matmul_ms']:.2f}"]])

    yield "\n## 3. A two-pass estimate of the conversions\n"
    yield (f"Each layer converts its input, its weight and its output's gradient twice a step: {s['elements'] / 1e9:,.1f} "
           "billion elements across the model. The estimate rests on three assumptions: every conversion makes two passes "
           f"over its tensor and moves {BYTES_PER_ELEMENT} bytes per element (read the BF16 value to find its row's largest, "
           "read it again to scale it, write one FP8 byte); that traffic moves at the copy rate measured on this card "
           f"({r['copy'] / 1e12:.2f} TB/s, reads plus writes); and nothing else costs time. It is an estimate, not a bound "
           "in either direction: a fused kernel could keep a row on the chip between the two passes, the second read could "
           "come from cache, and one copy kernel's rate is not the memory's limit.\n")
    other = fp8["mean"]["other_ms"] - bf16["mean"]["other_ms"]
    yield from table(["", "ms per step"],
                     [["Saved by the multiplies, at the bare rates", f"{s['saved_ms']:.1f}"],
                      ["Conversions, two-pass estimate", f"{s['two_pass_ms']:.1f}"],
                      ["Estimated change in the step", f"{-s['net_ms']:+.1f}"],
                      ["Measured: matrix kernels", f"{fp8['mean']['matmul_ms'] - bf16['mean']['matmul_ms']:+.2f}"],
                      ["Measured: other GPU work", f"{other:+.2f}"],
                      ["Measured: the profiled step", f"{fp8['mean']['step_ms'] - bf16['mean']['step_ms']:+.2f}"]])
    yield (f"\nThe measured increase in other work is {other / s['two_pass_ms']:.1f} times the estimate. The two are not "
           "the same quantity: the kernels below work partly in FP32, and the same fused kernels also do normalisation "
           "and activations, so not all of the added time is conversion.\n")
    rows = []
    for name, i, o, n in linears(LLAMA_1B):
        saved = 1e9 * multiply_flops(i, o, 1) * (1 / r["bf16"] - 1 / r["fp8"])
        cost = 1e9 * converted_elements(i, o, TOKENS) / TOKENS * BYTES_PER_ELEMENT / r["copy"]
        rows.append([name, f"{saved:.1f}", f"{cost:.1f}", f"{saved - cost:+.1f}", "left in BF16" if skipped_by_filter(i, o) else "converted"])
    yield "The same per layer and per token, in nanoseconds, for the 1B at this batch:\n"
    yield from table(["Layer", "Multiplies save", "Conversions, two-pass estimate", "Net", "With the filter"], rows)

    yield "\n## 4. The kernels the FP8 step added\n"
    yield ("The ten largest kernels of \"other GPU work\" in each profile, as summed durations per step (they can overlap, "
           "so they do not add up to the breakdown's figure). \"FP8 work\" marks names that contain `float8`, `scaled_mm`, "
           "`amax` or `exp2`.\n")
    for label, doc in (("Rowwise FP8", fp8), ("Compiled BF16", bf16)):
        yield f"**{label}** ({doc['gpu_events_per_step'][0]:,} GPU events per step)\n"
        yield from table(["Kernel", "ms per step", "FP8 work"],
                         [[f"`{short(k['name'])}`", f"{k['ms'] / doc['steps']:.2f}", "yes" if is_fp8_work(k["name"]) else ""]
                          for k in doc["other_kernels"][:10]])
        yield ""
    marked = sum(k["ms"] for k in fp8["other_kernels"] if is_fp8_work(k["name"])) / fp8["steps"]
    listed = sum(k["ms"] for k in fp8["other_kernels"]) / fp8["steps"]
    yield (f"Of the {len(fp8['other_kernels'])} largest such kernels in the FP8 profile ({listed:.1f} ms per step summed), "
           f"those marked as FP8 work sum to {marked:.1f} ms. Plain multiply, clamp, absolute-value and copy kernels are not "
           "marked, although the conversions use them too, because the names alone do not say what they served.")


if __name__ == "__main__":
    print("\n".join(render()))
