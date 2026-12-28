"""First-principles predictions for one training step (the analytical model).

Pure arithmetic: no torch import, so it runs anywhere and is cheap to test.

Every ceiling passed in here (peak FLOP/s, bus bandwidth) is either a datasheet value or an assumption
until T0 has measured it. `python -m analysis.predict` prints the tables and says which one it used.

Conventions
-----------
- FLOPs per token follow TorchTitan v0.3.0 (`torchtitan/models/utils.py`):
      F_tok = 6 * N_active + 12 * L * d * s
  N_active is every parameter except the embedding table, unless the table is tied to the output head
  (then it takes part in the lm_head matmul and is counted). The attention term ignores that causal
  attention does about half that work.
- "Micro-step" is one forward + backward pass. Tokens per GPU per micro-step = micro-batch * seq_len.
- Bus bandwidth is what nccl-tests reports. For a message of S bytes over n ranks:
      all_gather / reduce_scatter:  time = S * (n-1)/n / busbw      (S = the full, unsharded size)
      all_reduce:                   time = S * 2(n-1)/n / busbw     (S = the size each rank holds)
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

# NVIDIA datasheet, dense BF16 tensor-core peak for H100 SXM. TorchTitan uses the same value for MFU.
H100_SXM_PEAK_BF16 = 989e12

BF16 = 2  # bytes
FP32 = 4


@dataclass(frozen=True)
class Model:
    """A Llama-3 style decoder: GQA attention, SwiGLU FFN, RMSNorm, no biases."""

    name: str
    dim: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    ffn_dim: int
    vocab: int
    tied: bool  # input embedding shares its weight with the output head

    @property
    def head_dim(self) -> int:
        return self.dim // self.n_heads

    @property
    def layer_params(self) -> int:
        d, kv = self.dim, self.n_kv_heads * self.head_dim
        attention = d * d + 2 * d * kv + d * d  # q, (k, v), o
        ffn = 3 * d * self.ffn_dim  # w1, w2, w3
        norms = 2 * d
        return attention + ffn + norms

    @property
    def embedding_params(self) -> int:
        return self.vocab * self.dim

    @property
    def total_params(self) -> int:
        """Distinct parameters (a tied table is counted once)."""
        tables = 1 if self.tied else 2
        return self.n_layers * self.layer_params + self.dim + tables * self.embedding_params

    @property
    def active_params(self) -> int:
        """Parameters that take part in a matmul for every token (the MFU convention above)."""
        return self.total_params if self.tied else self.total_params - self.embedding_params


LLAMA_1B = Model("1B", dim=2048, n_layers=16, n_heads=32, n_kv_heads=8, ffn_dim=8192, vocab=128256, tied=True)
LLAMA_8B = Model("8B", dim=4096, n_layers=32, n_heads=32, n_kv_heads=8, ffn_dim=14336, vocab=128256, tied=False)
MODELS = {m.name: m for m in (LLAMA_1B, LLAMA_8B)}


# --- FLOPs and throughput -------------------------------------------------------------------------


def attention_flops_per_token(m: Model, seq_len: int) -> int:
    return 12 * m.n_layers * m.dim * seq_len


def flops_per_token(m: Model, seq_len: int) -> int:
    return 6 * m.active_params + attention_flops_per_token(m, seq_len)


def attention_share(m: Model, seq_len: int) -> float:
    return attention_flops_per_token(m, seq_len) / flops_per_token(m, seq_len)


def tokens_per_s(m: Model, seq_len: int, mfu: float, peak_flops: float = H100_SXM_PEAK_BF16) -> float:
    """Tokens per second per GPU at a given MFU (0..1)."""
    return mfu * peak_flops / flops_per_token(m, seq_len)


def mfu(m: Model, seq_len: int, tokens_per_s_per_gpu: float, peak_flops: float = H100_SXM_PEAK_BF16) -> float:
    return flops_per_token(m, seq_len) * tokens_per_s_per_gpu / peak_flops


def compute_seconds(m: Model, seq_len: int, tokens: int, mfu: float, peak_flops: float = H100_SXM_PEAK_BF16) -> float:
    """Time one GPU needs for a micro-step of `tokens` tokens at a given MFU."""
    return tokens / tokens_per_s(m, seq_len, mfu, peak_flops)


# --- Memory ---------------------------------------------------------------------------------------


def model_state_bytes(m: Model, shards: int = 1, param_bytes: int = FP32, grad_bytes: int = FP32, adam_bytes: int = 2 * FP32) -> float:
    """Weights + gradients + AdamW's two moments held by one GPU. TorchTitan keeps all of them in FP32
    (`training.dtype="float32"`) and runs the forward pass in BF16, so this is 16 bytes per parameter,
    divided by the number of FSDP shards."""
    return (param_bytes + grad_bytes + adam_bytes) * m.total_params / shards


def fsdp_unsharded_bytes(m: Model, reshard_after_forward: bool, gather_bytes: int = BF16) -> float:
    """Extra memory for the gathered (full, BF16) copies FSDP keeps while a layer is in use.
    Without resharding every layer stays gathered from forward to backward, so the whole model is held
    once more in BF16. With resharding only the layers in flight are: one transformer block being used
    plus the next one being prefetched is the working assumption, to be checked in T3."""
    if not reshard_after_forward:
        return gather_bytes * m.total_params
    return gather_bytes * 2 * max(m.layer_params, m.embedding_params)


# --- Communication --------------------------------------------------------------------------------

_BUS_FACTOR = {"all_gather": 1.0, "reduce_scatter": 1.0, "all_reduce": 2.0}


def collective_seconds(kind: str, size_bytes: float, n_ranks: int, busbw: float) -> float:
    """Time for one collective, from the nccl-tests definition of bus bandwidth (see module docstring)."""
    if n_ranks <= 1:
        return 0.0
    return size_bytes * _BUS_FACTOR[kind] * (n_ranks - 1) / n_ranks / busbw


def fsdp_bytes(m: Model, reshard_after_forward: bool = True, gather_bytes: int = BF16, reduce_bytes: int = FP32) -> float:
    """Unsharded bytes FSDP moves per micro-step, before the (n-1)/n factor.
    Forward all-gather, backward all-gather (only if the layer was resharded after forward), then the
    gradient reduce-scatter. TorchTitan's defaults are BF16 gathers and FP32 reduction: 8 bytes/param."""
    gathers = 2 if reshard_after_forward else 1
    return (gathers * gather_bytes + reduce_bytes) * m.total_params


def fsdp_seconds(m: Model, n_ranks: int, busbw: float, reshard_after_forward: bool = True, gather_bytes: int = BF16, reduce_bytes: int = FP32) -> float:
    """Communication time per micro-step for FSDP over `n_ranks`, if nothing else limits it."""
    gathers = 2 if reshard_after_forward else 1
    t = gathers * collective_seconds("all_gather", gather_bytes * m.total_params, n_ranks, busbw)
    return t + collective_seconds("reduce_scatter", reduce_bytes * m.total_params, n_ranks, busbw)


@dataclass(frozen=True)
class HsdpTime:
    intra_s: float  # gathers + reduce-scatter inside the node
    inter_s: float  # gradient all-reduce across the replicas

    @property
    def total_s(self) -> float:
        """Upper bound: assumes the two do not overlap each other."""
        return self.intra_s + self.inter_s


def hsdp_seconds(m: Model, shard_ranks: int, replicas: int, busbw_intra: float, busbw_inter_per_gpu: float, reshard_after_forward: bool = True, reduce_bytes: int = FP32) -> HsdpTime:
    """HSDP: FSDP over `shard_ranks` GPUs inside a node, the model replicated across `replicas` nodes.
    After the reduce-scatter each GPU holds 1/shard_ranks of the gradient and all-reduces it with its
    counterparts on the other nodes. Those all-reduces run one per GPU, each through that GPU's own
    network card, so the bandwidth to use is the per-GPU one, not the node's total."""
    intra = fsdp_seconds(m, shard_ranks, busbw_intra, reshard_after_forward, reduce_bytes=reduce_bytes)
    inter = collective_seconds("all_reduce", reduce_bytes * m.total_params / shard_ranks, replicas, busbw_inter_per_gpu)
    return HsdpTime(intra, inter)


def ddp_seconds(m: Model, n_ranks: int, busbw: float, grad_bytes: int = FP32) -> float:
    """DDP: one all-reduce of the full gradient per optimizer step."""
    return collective_seconds("all_reduce", grad_bytes * m.total_params, n_ranks, busbw)


def hide_threshold_tokens(comm_seconds: float, tokens_per_s_per_gpu: float) -> float:
    """Tokens per GPU per micro-step above which compute lasts at least as long as communication, so
    communication can be hidden completely (it still has to overlap in practice)."""
    return comm_seconds * tokens_per_s_per_gpu


def fsdp_threshold_tokens(m: Model, seq_len: int, n_ranks: int, busbw: float, mfu: float, peak_flops: float = H100_SXM_PEAK_BF16, reshard_after_forward: bool = True) -> float:
    return hide_threshold_tokens(fsdp_seconds(m, n_ranks, busbw, reshard_after_forward), tokens_per_s(m, seq_len, mfu, peak_flops))


def tp_seconds(m: Model, tokens: int, tp_degree: int, busbw: float, act_bytes: int = BF16) -> float:
    """Tensor parallelism: per layer, the attention and FFN blocks each need the full activation
    [tokens x dim] in and reduce it on the way out, forward and again backward. As all-reduces that is
    4 per layer; with sequence parallelism each becomes an all-gather plus a reduce-scatter, which moves
    the same bytes."""
    one = collective_seconds("all_reduce", tokens * m.dim * act_bytes, tp_degree, busbw)
    return 4 * m.n_layers * one


def pipeline_bubble(stages: int, microbatches: int) -> float:
    """Idle fraction of a 1F1B pipeline schedule."""
    return (stages - 1) / (microbatches + stages - 1)


# --- Tables ---------------------------------------------------------------------------------------


def load_ceilings(path: str | Path = "data/ceilings.json") -> dict:
    """Measured ceilings from T0, if they exist yet."""
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else {}


def _main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mfu", type=float, default=0.40, help="assumed MFU for throughput and thresholds")
    ap.add_argument("--ceilings", default="data/ceilings.json")
    a = ap.parse_args()
    c = load_ceilings(a.ceilings)
    peak = c.get("peak_flops_bf16", H100_SXM_PEAK_BF16)
    print(f"peak FLOP/s: {peak:.3e} ({'measured' if 'peak_flops_bf16' in c else 'datasheet'}); MFU assumed {a.mfu:.0%}")
    print("bus bandwidths below are ASSUMED until T0 measures them\n")

    print("model  total      active     s      F_tok     attn  tok/s/GPU  state GB")
    for m in MODELS.values():
        for s in (1024, 4096):
            print(f"{m.name:5} {m.total_params / 1e9:7.4f}B  {m.active_params / 1e9:7.4f}B {s:5}  {flops_per_token(m, s) / 1e9:6.2f}G  "
                  f"{attention_share(m, s):4.0%}  {tokens_per_s(m, s, a.mfu, peak):9.0f}  {model_state_bytes(m) / 1e9:6.1f}")

    print("\nFSDP hide threshold, tokens per GPU per micro-step (32 ranks, reshard after forward)")
    bws = (50, 100, 200, 320, 400)
    print("model  s     " + "".join(f"{b:>7} GB/s" for b in bws))
    for m in MODELS.values():
        for s in (1024, 4096):
            print(f"{m.name:5} {s:5} " + "".join(f"{fsdp_threshold_tokens(m, s, 32, b * 1e9, a.mfu, peak):12.0f}" for b in bws))

    m = LLAMA_1B
    h = hsdp_seconds(m, 8, 4, 360e9, 50e9)
    print(f"\n1B on 4 nodes, communication per micro-step: FSDP(32) at 320 GB/s {fsdp_seconds(m, 32, 320e9) * 1e3:.1f} ms; "
          f"HSDP(8x4) NVLink at 360 GB/s {h.intra_s * 1e3:.1f} ms + inter-node at 50 GB/s {h.inter_s * 1e3:.1f} ms")


if __name__ == "__main__":
    _main()
