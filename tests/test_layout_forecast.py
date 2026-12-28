"""Stage 5 forecast: the arithmetic, and the facts about TorchTitan it leans on."""
from pathlib import Path

import pytest

from analysis import layout_forecast as lf
from analysis.predict import BF16, LLAMA_1B, LLAMA_8B, pipeline_bubble

DATA = Path(__file__).resolve().parents[1] / "data"
pytestmark = pytest.mark.skipif(not (DATA / "breakdowns" / (lf.PROFILE.format(16384) + ".json")).exists(),
                                reason="needs the Stage 3 profiles")


def test_stage_split_is_torchtitans():
    from torchtitan.distributed.pipeline_parallel import _generate_llm_fqn_per_model_part as split
    for stages, layers in lf.STAGE_LAYERS.items():
        parts = split(stages, LLAMA_8B.n_layers, 1, 1)
        assert tuple(sum(name.startswith("layers.") for name in p) for p in parts) == layers
        assert parts[0][0] == "tok_embeddings" and parts[-1][-1] == "lm_head"


def test_scaling_reproduces_the_1b_and_splits_the_8b():
    parts = lf.components(DATA)
    # Scaled by one, the pieces are the 1B's own profile again.
    work = lf.work_ms(parts, LLAMA_1B, 1024, 16384)
    measured = sum(parts[k]["at_16384"] for k in ("matmul_ms", "attention_ms", "other_ms"))
    assert sum(work.values()) == pytest.approx(measured, rel=0.01)
    assert lf.optimizer_ms(parts, LLAMA_1B, 16) == pytest.approx(parts["optimizer_ms"]["at_16384"])
    s = lf.scale(LLAMA_8B, 4096)
    assert s["attention"] == 16 and s["other"] == 4 and s["layers"] == 2
    assert s["matmul"] == pytest.approx(6.07, abs=0.01) and s["params"] == pytest.approx(6.50, abs=0.01)
    # A pipeline's stages share out exactly one pass of the model's work.
    work = lf.work_ms(parts, LLAMA_8B, 4096, 4096)
    for stages in (2, 4):
        assert sum(lf.stage_work(work, LLAMA_8B, stages)) == pytest.approx(sum(work.values()))


def test_forecast_is_consistent():
    f = lf.forecast(DATA)
    fsdp = f["layouts"]["fsdp"]
    assert fsdp["step_ms"] == pytest.approx(fsdp["work_ms"] + fsdp["optimizer_ms"] + fsdp["exposed_ms"] + f["idle_ms"])
    # More tensor-parallel GPUs move bigger messages between every layer's operations.
    block = [f["layouts"][f"tp{k}"]["blocking_ms"] for k in (2, 4, 8)]
    assert block == sorted(block) and block[0] > 0
    message = lf.tensor_parallel_ms(LLAMA_8B, DATA / "nvlink", 8, 8, 4096)
    assert message["count"] == 8 * 32 + 4 and message["message_mb"] == pytest.approx(8 * 4096 * 4096 * BF16 / 1e6)
    for (p, m), v in f["pipelines"].items():
        assert v["tokens_per_gpu"] == m * 4096 / p and v["ideal"] == pytest.approx(1 - pipeline_bubble(p, m))
        # Even stages and nothing fixed would give the bubble formula exactly; the forecast stays near it.
        assert abs(v["against_control"] - v["ideal"]) < 0.06 and v["busy"] < v["ideal"]
    assert f["one_card"]["step_ms"] > 2 * fsdp["step_ms"]
    assert f["memory"]["fsdp_two"] < 80 < f["memory"]["fsdp_three"]
    rows = f["t6"]["rows"]
    assert rows[0]["step_ms"] == pytest.approx(f["t6"]["base_ms"]) and rows[-1]["attention_ms"] == pytest.approx(16 * rows[0]["attention_ms"])
    assert f["t6"]["ac"][32768]["memory_gib"] < 80 < f["t6"]["ac"][32768]["memory_without_gib"]
    assert sum(line.startswith("|---") for line in "\n".join(lf.render(DATA)).splitlines()) == 5
