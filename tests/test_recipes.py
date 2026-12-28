"""Every recipe builds a config, and each ladder step changes exactly what it says."""

import pytest

from configs import recipes


def switches(config):
    converters = [type(layer.attention.inner_attention).__qualname__.split(".")[0] for layer in config.model_spec.model.layers[:1]]
    return {
        "optimizer": config.optimizer.implementation,
        "cuda_graphs": not config.training.disable_cuda_graphs,
        "compile": config.compile.enable,
        "act_ckpt": config.activation_checkpoint,
        "attention": converters[0],
        "precision": config.training.mixed_precision_param,
    }


def test_baseline_has_every_optimization_off():
    config = recipes.llama1b_baseline()
    assert switches(config) == {"optimizer": "foreach", "cuda_graphs": False, "compile": False, "act_ckpt": None, "attention": "FlexAttention", "precision": "bfloat16"}
    assert (config.training.seq_len, config.model_spec.flavor, config.dataloader.dataset) == (4096, "1B", "shards")
    assert not config.checkpoint.enable and not config.validator.enable


def test_each_ladder_step_adds_one_change():
    base, fused, graphs, compiled = (switches(f()) for f in (recipes.llama1b_baseline, recipes.llama1b_fused, recipes.llama1b_cuda_graphs, recipes.llama1b_compile))
    assert fused == {**base, "optimizer": "fused"}
    assert graphs == {**fused, "cuda_graphs": True}
    assert compiled == {**graphs, "compile": True}


def test_fp8_is_wired_to_the_float8_converter():
    import torch

    if torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 9):
        layer = recipes.llama1b_fp8().model_spec.model.layers[0]
        assert "Float8" in type(layer.feed_forward.w1).__qualname__
    else:  # no such GPU here: the converter itself must be what refuses
        with pytest.raises(ValueError, match="float8 is only supported on NVIDIA SM89"):
            recipes.llama1b_fp8()


@pytest.mark.parametrize("name, attention", [("llama1b_attn_flex_flash", "FlexAttention"), ("llama1b_attn_varlen", "VarlenAttention"), ("llama1b_attn_sdpa", "ScaledDotProductAttention")])
def test_attention_variants(name, attention):
    if name == "llama1b_attn_flex_flash":
        with pytest.raises(ValueError, match="only supported on Ho"):  # needs a Hopper GPU; proves the option is wired
            getattr(recipes, name)()
        return
    assert switches(getattr(recipes, name)())["attention"] == attention


def test_8b_and_tiny():
    assert recipes.llama8b_baseline().model_spec.flavor == "8B"
    tiny = recipes.tiny()
    assert (tiny.dataloader.dataset, tiny.model_spec.flavor) == ("synthetic", "debugmodel")
