"""Predicted GPU memory for one training step: what each part of the model keeps for the backward pass.

    python -m analysis.memory            # the 1B and 8B tables

Counted tensor by tensor from the Llama-3 block as TorchTitan v0.3.0 runs it: BF16 activations (FSDP's
mixed-precision policy casts the weights to BF16 even on one GPU, there is no autocast), but RMSNorm
computes in FP32. `tests/test_memory.py` checks the saved-activation part exactly against autograd's own
graph on the CPU (`analysis/saved_tensors.py`). The rest of the peak (model state, the loss's temporary
tensors, allocator overhead) is an estimate that Stage 1 measures.

All sizes are bytes per token (per position of one sequence) unless a name says otherwise.
"""

from __future__ import annotations

import argparse

from analysis.predict import LLAMA_1B, LLAMA_8B, MODELS, Model, fsdp_unsharded_bytes, model_state_bytes

BF16, FP32, INT64 = 2, 4, 8
GIB = 2**30
H100_BYTES = 80 * GIB  # nominal; the usable figure is read from the device in Stage 1


def saved_per_layer(m: Model) -> dict[str, float]:
    """What one transformer block saves for backward, per token."""
    d, h = m.dim, m.ffn_dim
    kv = m.n_kv_heads / m.n_heads
    return {
        # RMSNorm upcasts to FP32 and saves its input and the normalized value, plus one scale per token.
        "attention norm (FP32)": 2 * FP32 * d + FP32,
        "q/k/v projection input": BF16 * d,
        # The attention kernel saves q, k and v (k and v only for the KV heads) and one log-sum-exp per head.
        "attention q, k, v": BF16 * d * (1 + 2 * kv) + FP32 * m.n_heads,
        "rotary frequencies": 8 * m.head_dim // 2,  # complex64, one per pair of head dimensions
        "output projection input": BF16 * d,
        "FFN norm (FP32)": 2 * FP32 * d + FP32,
        "FFN input": BF16 * d,  # shared by the two input projections
        # SwiGLU: SiLU's input, both factors of the gate product, and the product (input of the last projection).
        "FFN hidden (4 tensors)": 4 * BF16 * h,
    }


def saved_outside_layers(m: Model) -> dict[str, float]:
    return {
        "token ids and labels": 2 * INT64,
        "final norm (FP32)": 2 * FP32 * m.dim + FP32,
        "output head input": BF16 * m.dim,
        "log-softmax over the vocabulary (FP32)": FP32 * m.vocab,
    }


def saved_per_token(m: Model) -> float:
    """Bytes kept for backward per token, whole model, no activation checkpointing."""
    return m.n_layers * sum(saved_per_layer(m).values()) + sum(saved_outside_layers(m).values())


def loss_transient_per_token(m: Model) -> float:
    """Short-lived tensors around the loss, on top of what is saved. An estimate, not checked on the CPU:
    at the start of backward the FP32 gradient of the log-softmax and the FP32 gradient of the logits exist
    together (2 × 4 bytes × vocabulary). The forward-side peak (BF16 logits + their FP32 copy) is smaller."""
    return 2 * FP32 * m.vocab


def peak_bytes(m: Model, batch: int, seq_len: int, shards: int = 1, reshard_after_forward: bool = True) -> dict[str, float]:
    tokens = batch * seq_len
    parts = {
        "model state (weights, gradients, AdamW; FP32)": model_state_bytes(m, shards),
        "FSDP's BF16 working copy": fsdp_unsharded_bytes(m, reshard_after_forward),
        "saved for backward": saved_per_token(m) * tokens,
        "loss temporaries (estimate)": loss_transient_per_token(m) * tokens,
    }
    parts["total"] = sum(parts.values())
    return parts


def max_batch(m: Model, seq_len: int, capacity: float = H100_BYTES, shards: int = 1) -> int:
    """Largest micro-batch whose predicted peak fits in `capacity` bytes."""
    batch = 0
    while peak_bytes(m, batch + 1, seq_len, shards)["total"] <= capacity:
        batch += 1
    return batch


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seq-len", type=int, default=4096)
    args = ap.parse_args()
    s = args.seq_len
    for m in (LLAMA_1B, LLAMA_8B):
        print(f"\n{m.name}: saved for backward {saved_per_token(m) / 1e6:.2f} MB per token = {saved_per_token(m) * s / GIB:.2f} GiB per {s:,}-token sequence")
        layer = saved_per_layer(m)
        for name, b in layer.items():
            print(f"    {name:42s} {b:>10,.0f} B/token/layer  {100 * b / sum(layer.values()):5.1f}% of a layer")
        for name, b in saved_outside_layers(m).items():
            print(f"    {name:42s} {b:>10,.0f} B/token        {100 * b / saved_per_token(m):5.1f}% of the total")
        print(f"  predicted peak on one GPU at sequence length {s:,} (GiB):")
        for batch in (1, 2, 4, 8):
            parts = peak_bytes(m, batch, s)
            print(f"    batch {batch}: " + ", ".join(f"{k.split(' (')[0]} {v / GIB:.1f}" for k, v in parts.items()))
        print(f"  largest micro-batch predicted to fit in {H100_BYTES / GIB:.0f} GiB: {max_batch(m, s)}")


if __name__ == "__main__":
    main()
