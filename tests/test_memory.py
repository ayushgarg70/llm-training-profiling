"""The activation-memory model against what autograd actually saves, on the CPU.

The tiny model goes through TorchTitan's trainer, so dtypes are the real ones (BF16 activations from FSDP's
mixed-precision policy, FP32 inside RMSNorm). The attention backend is plain SDPA here; the GPU backends
may save different tensors, which Stage 1 checks.
"""

import pytest
import torch

from analysis import memory
from analysis.predict import LLAMA_1B, LLAMA_8B, Model
from analysis.saved_tensors import activations, saved_tensors
from configs import recipes

DEBUG = Model(name="debug", dim=256, n_layers=6, n_heads=16, n_kv_heads=16, ffn_dim=768, vocab=2048, tied=False)


@pytest.fixture
def single_process_env(monkeypatch):
    for key, value in {"RANK": "0", "LOCAL_RANK": "0", "WORLD_SIZE": "1", "LOCAL_WORLD_SIZE": "1", "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": "29518"}.items():
        monkeypatch.setenv(key, value)


def measured_saved_bytes(config, batch: int, seq_len: int) -> int:
    config.training.seq_len, config.training.local_batch_size = seq_len, batch
    trainer = config.build()
    try:
        model, vocab = trainer.model_parts[0], trainer.model_config.vocab_size
        tokens, labels = torch.randint(0, vocab, (batch, seq_len)), torch.randint(0, vocab, (batch, seq_len))
        pred = model(tokens, positions=torch.arange(seq_len).expand(batch, seq_len))
        assert pred.dtype == torch.bfloat16
        loss = trainer.loss_fn(pred, labels, torch.tensor(batch * seq_len))
        loss = loss[0] if isinstance(loss, tuple) else loss
        # batch * seq_len must not equal a weight dimension, or weights would be mistaken for activations
        return sum(s.nbytes for s in activations(saved_tensors(loss), batch, seq_len))
    finally:
        trainer.close()


@pytest.mark.parametrize("batch, seq_len", [(3, 100), (2, 75)])
def test_saved_activations_match_autograd_exactly(single_process_env, batch, seq_len):
    measured = measured_saved_bytes(recipes.tiny(), batch, seq_len)
    assert measured == memory.saved_per_token(DEBUG) * batch * seq_len


def test_grouped_query_attention_saves_fewer_k_and_v(single_process_env):
    # Same model with 4 KV heads for 16 query heads, the ratio the 1B and 8B models use.
    from torchtitan.models.common.attention import ScaledDotProductAttention
    from torchtitan.models.common.rope import ComplexRoPE
    from torchtitan.models.llama3 import _build_llama3_layers

    config = recipes.tiny()
    old = config.model_spec.model.layers[0]
    config.model_spec.model.layers = _build_llama3_layers(
        n_layers=6, dim=256, n_heads=16, n_kv_heads=4, hidden_dim=768, attn_backend="flex", rope=ComplexRoPE.Config(dim=16, max_seq_len=131072, theta=old.attention.rope.theta),
    )
    for layer in config.model_spec.model.layers:
        layer.attention.inner_attention = ScaledDotProductAttention.Config()
    gqa = Model(name="debug-gqa", dim=256, n_layers=6, n_heads=16, n_kv_heads=4, ffn_dim=768, vocab=2048, tied=False)
    assert measured_saved_bytes(config, 3, 100) == memory.saved_per_token(gqa) * 300
    assert memory.saved_per_token(gqa) < memory.saved_per_token(DEBUG)


def test_predictions_for_the_real_models():
    assert LLAMA_1B.n_kv_heads / LLAMA_1B.n_heads == LLAMA_8B.n_kv_heads / LLAMA_8B.n_heads == 0.25
    assert memory.saved_per_token(LLAMA_1B) == pytest.approx(2.41e6, rel=0.005)
    assert memory.saved_per_token(LLAMA_8B) == pytest.approx(7.52e6, rel=0.005)
    # 1B on one 80 GiB GPU at 4,096 tokens: 4 sequences fit, 5 do not.
    assert memory.max_batch(LLAMA_1B, 4096) == 4
    assert memory.peak_bytes(LLAMA_1B, 4, 4096)["total"] / memory.GIB == pytest.approx(71.8, abs=0.1)
    # The 8B's model state alone (16 bytes per parameter) is larger than one GPU.
    assert memory.max_batch(LLAMA_8B, 4096) == 0
    assert memory.max_batch(LLAMA_8B, 4096, shards=8) >= 1
    # The FP32 norms cost more than attention's q, k, v.
    layer = memory.saved_per_layer(LLAMA_1B)
    assert layer["attention norm (FP32)"] + layer["FFN norm (FP32)"] > 5 * layer["attention q, k, v"]
