"""Run configurations, as TorchTitan v0.3.0 recipes (Python functions that return a full config).

    python -m launch.train --module configs.recipes --config <function> [--training.steps 100 ...]

`baseline()` is the deliberately plain starting point of the optimization ladder (T1): everything that
is an optimization is switched off, including things TorchTitan turns on by default (CUDA graphs for
the forward+backward pass, fused AdamW, selective activation checkpointing). Each later experiment is a
named function that changes one thing.
"""

from __future__ import annotations

import os

from torchtitan.components.checkpoint import CheckpointManager
from torchtitan.components.loss import CrossEntropyLoss
from torchtitan.components.metrics import MetricsProcessor
from torchtitan.components.optimizer import default_adamw, LRSchedulersContainer
from torchtitan.components.quantization.float8 import Float8LinearConverter
from torchtitan.components.validate import Validator
from torchtitan.config import TrainingConfig
from torchtitan.distributed.activation_checkpoint import FullAC
from torchtitan.models.common.attention import ScaledDotProductAttention
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.models.llama3 import model_registry

from harness.data import NoTokenizer, PackedTokenLoader
from harness.trainer import TimedTrainer

SEED = 1234


def _model_spec(flavor: str, attn_backend: str):
    """`attn_backend`: TorchTitan's "flex" (its default), "flex_flash" or "varlen", or "sdpa".

    "sdpa" is PyTorch's `scaled_dot_product_attention` with a plain causal mask. TorchTitan no longer
    offers it for language models because it cannot mask document boundaries inside a sequence; our
    loader treats every sequence as one document (positions 0..seq_len-1), so here it computes the
    same thing. It is also the only one of the four with a backward pass on CPU.
    """
    if attn_backend != "sdpa":
        return model_registry(flavor, attn_backend=attn_backend)
    spec = model_registry(flavor, attn_backend="flex")
    for layer in spec.model.layers:
        layer.attention.inner_attention = ScaledDotProductAttention.Config()
    return spec


def baseline(flavor: str = "1B", *, seq_len: int = 4096, local_batch_size: int = 1, steps: int = 100, attn_backend: str = "flex", dataset: str = "shards", dataset_path: str | None = "data/shards") -> TimedTrainer.Config:
    spec = _model_spec(flavor, attn_backend)
    vocab = decoder_vocab_size(spec)
    config = TimedTrainer.Config(
        model_spec=spec,
        loss=CrossEntropyLoss.Config(global_vocab_size=vocab),
        tokenizer=NoTokenizer.Config(vocab_size=vocab),
        dataloader=PackedTokenLoader.Config(dataset=dataset, dataset_path=dataset_path, vocab_size=vocab, seed=SEED),
        optimizer=default_adamw(lr=3e-4),
        lr_scheduler=LRSchedulersContainer.Config(warmup_steps=20),
        training=TrainingConfig(local_batch_size=local_batch_size, seq_len=seq_len, steps=steps, disable_cuda_graphs=True),
        metrics=MetricsProcessor.Config(log_freq=10),
        checkpoint=CheckpointManager.Config(enable=False),
        validator=Validator.Config(enable=False),
        activation_checkpoint=None,
    )
    config.optimizer.implementation = "foreach"  # PyTorch's default AdamW; "fused" is a ladder step
    config.debug.seed = SEED
    return config


# --- T1 / T2: the 1B model on one GPU. Each ladder step is the one before it plus one change. ----------
# Micro-batch, steps and run ID are command-line overrides, e.g. `--training.local_batch_size 8 --run_id t2-fused-r1`.

LADDER = ("fused", "cuda_graphs", "compile", "fp8")


def fp8_small_layers(flavor: str = "1B") -> list[str]:
    """Names of the linear layers that torchao's size filter for the rowwise recipe leaves in BF16.

    TorchTitan v0.3.0 has a switch for that filter (`filter_fqns=["auto_filter_small_kn"]`), but it hands
    torchao a layer's config where torchao tests `isinstance(mod, nn.Linear)`, so every layer is rejected
    and nothing is converted. Here torchao's own function decides, on a real `nn.Linear` of each layer's
    shape (on the "meta" device: shapes only, no memory), and the names go to the converter's skip list.
    """
    import torch
    from torchao.float8.float8_linear_utils import _auto_filter_for_rowwise
    from torchtitan.models.common.linear import Linear

    spec = model_registry(flavor, attn_backend="flex")  # the attention backend does not change a layer's name or shape
    skip = []
    for fqn, linear, _parent, _attr in spec.model.traverse(Linear.Config):
        module = torch.nn.Linear(linear.in_features, linear.out_features, bias=False, device="meta")
        if not _auto_filter_for_rowwise(module, fqn, []):
            skip.append(fqn)
    # The converter skips a layer when any entry is a substring of its name, so no entry may sit inside the
    # name of a layer that should be converted.
    names = [fqn for fqn, *_ in spec.model.traverse(Linear.Config)]
    assert not any(s in n for s in skip for n in names if n not in skip)
    return skip


def ladder(upto: str | None, flavor: str = "1B", *, fp8_size_filter: bool = False, fp8_skip: tuple[str, ...] = (),
           fp8_uncompiled: bool = False, **kwargs) -> TimedTrainer.Config:
    """The baseline plus every ladder step up to and including `upto` (None: the baseline itself).

    The attention backend comes from the environment variable TP_ATTN (default "flex") unless a recipe names one:
    the run list compares the backends first, then runs the whole ladder on the chosen one.
    """
    kwargs.setdefault("attn_backend", os.environ.get("TP_ATTN", "flex"))
    steps = LADDER[: LADDER.index(upto) + 1] if upto else ()
    config = baseline(flavor, **kwargs)
    if "fused" in steps:
        config.optimizer.implementation = "fused"
    if "cuda_graphs" in steps:
        config.training.disable_cuda_graphs = False  # TorchTitan's own default
    if "compile" in steps:
        config.compile.enable = True
    if fp8_uncompiled:
        # Rowwise FP8 on a rung below the compiled one: the conversions then run as plain kernels, layer by layer.
        assert not steps or "compile" not in steps
        steps = (*steps, "fp8")
    if "fp8" in steps:
        # Rebuild the model with its linear layers converted. The converter has to know whether the model is compiled.
        attn = kwargs.get("attn_backend", "flex")
        assert attn != "sdpa", "combine fp8 with a TorchTitan attention backend"
        # fp8_skip: name fragments of layers to leave in BF16 (the converter skips a layer whose name contains one).
        skip = fp8_small_layers(flavor) if fp8_size_filter else list(fp8_skip)
        converter = Float8LinearConverter.Config(recipe_name="rowwise", filter_fqns=skip, model_compile_enabled="compile" in steps)
        config.model_spec = model_registry(flavor, attn_backend=attn, converters=[converter])
    return config


def llama1b_baseline() -> TimedTrainer.Config:
    """T1: nothing optimized."""
    return ladder(None)


def llama1b_fused() -> TimedTrainer.Config:
    return ladder("fused")


def llama1b_cuda_graphs() -> TimedTrainer.Config:
    return ladder("cuda_graphs")


def llama1b_compile() -> TimedTrainer.Config:
    return ladder("compile")


def llama1b_fp8() -> TimedTrainer.Config:
    return ladder("fp8")


def llama1b_fp8_filter() -> TimedTrainer.Config:
    """Rowwise FP8 on the layers torchao's size filter keeps (33 of the 1B's 81); the rest stay in BF16."""
    return ladder("fp8", fp8_size_filter=True)


# Three splits of the 81 layers, added during the Dec 28 session after the filtered run came out slower than the
# all-layer one: where does rowwise FP8's cost sit? The head is `lm_head` (2,048 to 128,256); `layers.` is every
# layer inside a block; the feed-forward's first and third layers are the 32 block layers the size filter keeps.
def llama1b_fp8_nohead() -> TimedTrainer.Config:
    """Rowwise FP8 on the 80 linear layers inside the blocks; the output head stays in BF16."""
    return ladder("fp8", fp8_skip=("lm_head",))


def llama1b_fp8_head() -> TimedTrainer.Config:
    """Rowwise FP8 on the output head alone."""
    return ladder("fp8", fp8_skip=("layers.",))


def llama1b_fp8_small() -> TimedTrainer.Config:
    """Rowwise FP8 on exactly the 48 layers the size filter would leave in BF16 (the filtered recipe's complement)."""
    return ladder("fp8", fp8_skip=("feed_forward.w1", "feed_forward.w3", "lm_head"))


# The head compiled or not, and the blocks compiled or not (experiment T10, runs/s8.sh). On Dec 28 FP8 on the head
# alone cost 60.8 ms a step and the head is both the largest layer and the only one TorchTitan leaves uncompiled.
def llama1b_compile_chead() -> TimedTrainer.Config:
    """Compiled BF16 with the output head compiled as well (no FP8): what compiling the head does by itself."""
    config = ladder("compile")
    config.compile_head = True
    return config


def llama1b_fp8_head_chead() -> TimedTrainer.Config:
    """Rowwise FP8 on the output head alone, with the head compiled."""
    config = ladder("fp8", fp8_skip=("layers.",))
    config.compile_head = True
    return config


def llama1b_fp8_chead() -> TimedTrainer.Config:
    """Rowwise FP8 on all 81 linear layers, with the head compiled as well as the blocks."""
    config = ladder("fp8")
    config.compile_head = True
    return config


def llama1b_fp8_blocks_eager() -> TimedTrainer.Config:
    """Nothing compiled (the fused-optimizer rung): rowwise FP8 on the 80 layers inside the blocks, the head in BF16."""
    return ladder("fused", fp8_skip=("lm_head",), fp8_uncompiled=True)


def llama1b_compile_casts() -> TimedTrainer.Config:
    """Compiled BF16 with the one compiler setting the rowwise FP8 recipe turns on for the whole model.

    TorchTitan sets it when it builds the rowwise converter (a workaround for a PyTorch issue). Setting it
    here, with no FP8 layer, shows what the setting costs by itself. It is process-wide, and a recipe is
    built in the process that trains.
    """
    import torch._inductor.config

    torch._inductor.config.emulate_precision_casts = True
    return ladder("compile")


def llama1b_attn_flex_flash() -> TimedTrainer.Config:
    """Attention backends are compared on the baseline, before the ladder; the winner becomes the default."""
    return ladder(None, attn_backend="flex_flash")


def llama1b_attn_varlen() -> TimedTrainer.Config:
    return ladder(None, attn_backend="varlen")


def llama1b_attn_sdpa() -> TimedTrainer.Config:
    return ladder(None, attn_backend="sdpa")


def llama1b_full_ac() -> TimedTrainer.Config:
    """T6: the baseline with full activation checkpointing (each block keeps only its input and runs its
    forward pass again during backward), so that one sequence of 32,768 tokens fits on an 80 GB GPU."""
    config = ladder(None)
    config.activation_checkpoint = FullAC.Config()
    return config


def llama8b_baseline() -> TimedTrainer.Config:
    return ladder(None, "8B")


def tiny() -> TimedTrainer.Config:
    """TorchTitan's 6-layer debug model on synthetic tokens: for local CPU tests of the pipeline only."""
    config = baseline("debugmodel", seq_len=256, local_batch_size=4, steps=12, attn_backend="sdpa", dataset="synthetic", dataset_path=None)
    config.metrics.log_freq = 1
    return config
