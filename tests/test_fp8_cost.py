"""The FP8 arithmetic: layer shapes, torchao's size filter, and the numbers the article quotes from notes/FP8.md."""
from pathlib import Path

import pytest

from analysis import fp8_cost
from analysis.predict import LLAMA_1B, LLAMA_8B

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("model", [LLAMA_1B, LLAMA_8B])
def test_linear_layers_hold_every_matrix_weight(model):
    weights = sum(i * o * n for _, i, o, n in fp8_cost.linears(model))
    norms = model.n_layers * 2 * model.dim + model.dim
    tables = model.embedding_params if not model.tied else 0   # an untied input table is looked up, never multiplied
    assert weights == model.total_params - norms - tables


def test_filter_matches_torchao():
    torch = pytest.importorskip("torch")
    utils = pytest.importorskip("torchao.float8.float8_linear_utils")
    for model in (LLAMA_1B, LLAMA_8B):
        for name, i, o, _ in fp8_cost.linears(model):
            layer = torch.nn.Linear(i, o, bias=False, device="meta")
            converted = utils._auto_filter_for_rowwise(layer, name, filter_fqns=[])
            assert converted != fp8_cost.skipped_by_filter(i, o), name


def test_the_1b_is_mostly_below_the_filter_and_the_8b_is_not():
    small, large = fp8_cost.summary(LLAMA_1B), fp8_cost.summary(LLAMA_8B, tokens=4096)
    assert (small["layers"], small["skipped"]) == (81, 48)
    assert (large["layers"], large["skipped"]) == (161, 0)


def test_arithmetic_of_one_layer():
    assert fp8_cost.multiply_flops(2048, 8192, 1) == 3 * 2 * 2048 * 8192
    assert fp8_cost.converted_elements(2048, 8192, 10) == 2 * (10 * 2048 + 2048 * 8192 + 10 * 8192)


def test_numbers_quoted_from_the_note():
    s = fp8_cost.summary()
    assert s["flops"] == 6 * (LLAMA_1B.total_params - 33 * LLAMA_1B.dim) * fp8_cost.TOKENS
    assert round(s["bf16_ms"], 1) == 159.4 and round(s["fp8_ms"], 1) == 87.0 and round(s["saved_ms"], 1) == 72.4
    assert round(s["elements"] / 1e9, 1) == 27.7 and round(s["two_pass_ms"], 1) == 46.5
    bf16, fp8 = fp8_cost.profile(fp8_cost.BF16_RUN), fp8_cost.profile(fp8_cost.FP8_RUN)
    assert round(bf16["mean"]["matmul_ms"], 2) == 154.36 and round(fp8["mean"]["matmul_ms"], 2) == 84.13
    assert round(fp8["mean"]["other_ms"] - bf16["mean"]["other_ms"], 2) == 155.84


def test_note_is_current():
    note = ROOT / "notes/FP8.md"
    assert note.read_text() == "\n".join(fp8_cost.render()) + "\n"
