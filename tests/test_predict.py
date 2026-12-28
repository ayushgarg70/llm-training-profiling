"""The prediction model must reproduce the numbers in the analytical model, and its parameter and FLOP
counts must agree with TorchTitan's own."""

import pytest

from analysis import predict as p
from analysis.predict import LLAMA_1B, LLAMA_8B

MFU = 0.40


def test_param_counts():
    # Llama-3.2-1B and Llama-3.1-8B, as published.
    assert LLAMA_1B.total_params == 1_235_814_400
    assert LLAMA_1B.active_params == LLAMA_1B.total_params  # tied: the table is the output head
    assert LLAMA_8B.total_params == 8_030_261_248
    assert LLAMA_8B.active_params == 8_030_261_248 - 128256 * 4096


@pytest.mark.parametrize(
    "model, s, f_tok_g, tps",
    [(LLAMA_1B, 1024, 7.82, 50_600), (LLAMA_1B, 4096, 9.03, 43_800), (LLAMA_8B, 1024, 46.6, 8_480), (LLAMA_8B, 4096, 51.5, 7_690)],
)
def test_flops_and_throughput(model, s, f_tok_g, tps):
    assert p.flops_per_token(model, s) / 1e9 == pytest.approx(f_tok_g, abs=0.05)
    assert p.tokens_per_s(model, s, MFU) == pytest.approx(tps, rel=0.002)
    # mfu() is the inverse of tokens_per_s()
    assert p.mfu(model, s, p.tokens_per_s(model, s, MFU)) == pytest.approx(MFU)


def test_attention_share():
    assert p.attention_share(LLAMA_1B, 4096) == pytest.approx(0.18, abs=0.01)
    assert p.attention_share(LLAMA_8B, 4096) == pytest.approx(0.13, abs=0.01)


def test_model_state():
    assert p.model_state_bytes(LLAMA_1B) / 1e9 == pytest.approx(19.8, abs=0.1)
    assert p.model_state_bytes(LLAMA_8B) / 1e9 == pytest.approx(128.5, abs=0.1)  # does not fit in 80 GB
    assert p.model_state_bytes(LLAMA_8B, shards=8) / 1e9 == pytest.approx(16.1, abs=0.1)


def test_collective_time_follows_nccl_tests_definition():
    # all_reduce busbw = (S / t) * 2(n-1)/n ; all_gather busbw = (S / t) * (n-1)/n
    assert p.collective_seconds("all_reduce", 8e9, 8, 100e9) == pytest.approx(8e9 * 2 * 7 / 8 / 100e9)
    assert p.collective_seconds("all_gather", 8e9, 8, 100e9) == pytest.approx(8e9 * 7 / 8 / 100e9)
    assert p.collective_seconds("reduce_scatter", 8e9, 1, 100e9) == 0.0


def test_fsdp_bytes():
    n = LLAMA_1B.total_params
    assert p.fsdp_bytes(LLAMA_1B) == 8 * n  # 2 BF16 gathers + FP32 reduce
    assert p.fsdp_bytes(LLAMA_1B, reshard_after_forward=False) == 6 * n
    assert p.fsdp_seconds(LLAMA_1B, 32, 320e9) == pytest.approx(8 * n * 31 / 32 / 320e9)


@pytest.mark.parametrize(
    "model, s, expected",  # the table in HANDOFF §4.3: bus bandwidth GB/s -> tokens
    [
        (LLAMA_1B, 1024, {50: 10_000, 100: 5_000, 200: 2_500, 320: 1_560, 400: 1_250}),
        (LLAMA_1B, 4096, {50: 8_700, 100: 4_300, 200: 2_200, 320: 1_350, 400: 1_080}),
        (LLAMA_8B, 4096, {50: 9_900, 100: 4_900, 200: 2_500, 320: 1_540, 400: 1_230}),
    ],
)
def test_fsdp_threshold_table(model, s, expected):
    # The handoff's table leaves out the (n-1)/n factor, so compare without it (n -> infinity).
    for bw, tokens in expected.items():
        t = p.hide_threshold_tokens(p.fsdp_bytes(model) / (bw * 1e9), p.tokens_per_s(model, s, MFU))
        assert t == pytest.approx(tokens, rel=0.02)
    # With the factor, 32 ranks need 31/32 of that.
    with_factor = p.fsdp_threshold_tokens(model, s, 32, 320e9, MFU)
    assert with_factor == pytest.approx(expected[320] * 31 / 32, rel=0.02)


def test_fsdp_vs_hsdp_1b_four_nodes():
    assert p.fsdp_seconds(LLAMA_1B, 32, 320e9) * 1e3 == pytest.approx(29.9, abs=0.1)
    h = p.hsdp_seconds(LLAMA_1B, shard_ranks=8, replicas=4, busbw_intra=360e9, busbw_inter_per_gpu=50e9)
    assert h.intra_s * 1e3 == pytest.approx(24.0, abs=0.1)
    assert h.inter_s * 1e3 == pytest.approx(18.5, abs=0.1)
    assert h.total_s == h.intra_s + h.inter_s


def test_compute_time_small_steps():
    # At 1,024 tokens the 1B's micro-step is only about 20 ms of compute.
    assert p.compute_seconds(LLAMA_1B, 1024, 1024, MFU) * 1e3 == pytest.approx(20.2, abs=0.1)


def test_t8_duration():
    # 25B tokens on 32 GPUs at 40% MFU, seq 4,096: about 5 hours, about 160 GPU-hours.
    hours = 25e9 / (32 * p.tokens_per_s(LLAMA_1B, 4096, MFU)) / 3600
    assert hours == pytest.approx(4.95, abs=0.05)


def test_tp_and_pipeline():
    one = p.collective_seconds("all_reduce", 8192 * 4096 * 2, 8, 360e9)
    assert p.tp_seconds(LLAMA_8B, tokens=8192, tp_degree=8, busbw=360e9) == pytest.approx(4 * 32 * one)
    assert p.pipeline_bubble(4, 8) == pytest.approx(3 / 11)
    assert p.pipeline_bubble(1, 8) == 0


# --- Against TorchTitan itself ---------------------------------------------------------------------


@pytest.mark.parametrize("model", [LLAMA_1B, LLAMA_8B])
def test_matches_torchtitan(model):
    """Build TorchTitan's own model on the `meta` device (shapes only, no memory) and compare its
    parameter count and FLOPs per token with ours."""
    torch = pytest.importorskip("torch")
    registry = pytest.importorskip("torchtitan.models.llama3").model_registry

    cfg = registry(model.name).model
    assert cfg.enable_weight_tying == model.tied
    with torch.device("meta"):
        net = cfg.build()
    for s in (1024, 4096):
        nparams, flops = cfg.get_nparams_and_flops(net, s)
        assert nparams == model.total_params
        assert flops == p.flops_per_token(model, s)


def test_peak_flops_matches_torchtitan():
    utils = pytest.importorskip("torchtitan.tools.utils")
    assert utils.get_peak_flops("NVIDIA H100 80GB HBM3") == p.H100_SXM_PEAK_BF16
