"""Data for the training runs: fixed-length sequences cut from one long stream of token IDs.

Two sources:
- "shards":    pre-tokenized uint32 files (`*.bin`) written by `data_prep/`, loaded into RAM.
- "synthetic": seeded random token IDs. Only for throughput sanity checks and local tests. Loss on it
               means nothing, and every run that uses it is labelled `data=synthetic` in the results.

Order is fixed by global sequence index, so a run sees the same sequences in each optimizer step no
matter how many GPUs it is split over (needed for the loss-parity checks): with local batch b over W
data-parallel ranks, step t of rank r reads sequences t*b*W + r*b + [0, b).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.distributed.checkpoint.stateful import Stateful
from torch.utils.data import IterableDataset

from torchtitan.components.dataloader import ParallelAwareDataloader
from torchtitan.components.tokenizer import BaseTokenizer


def sequence_index(sample: int, local_batch: int, rank: int, world: int) -> int:
    """Global index of the `sample`-th sequence read by `rank` (see module docstring)."""
    step, k = divmod(sample, local_batch)
    return step * local_batch * world + rank * local_batch + k


def load_shards(path: str | Path) -> np.ndarray:
    """All `*.bin` shards under `path`, in name order, as one uint32 array in RAM."""
    files = sorted(Path(path).glob("*.bin"))
    if not files:
        raise FileNotFoundError(f"no *.bin token shards under {path}")
    return np.concatenate([np.fromfile(f, dtype=np.uint32) for f in files])


class PackedTokens(IterableDataset, Stateful):
    def __init__(self, *, tokens: np.ndarray | None, vocab_size: int, seed: int, seq_len: int, local_batch: int, rank: int, world: int, infinite: bool = True):
        self.tokens, self.vocab_size, self.seed = tokens, vocab_size, seed
        self.seq_len, self.local_batch, self.rank, self.world = seq_len, local_batch, rank, world
        self.infinite = infinite
        self._sample = 0
        if tokens is not None:
            self.n_sequences = (len(tokens) - 1) // seq_len
            if self.n_sequences < local_batch * world:
                raise ValueError(f"{len(tokens):,} tokens are not enough for one global batch at seq_len {seq_len}")
        self._positions = torch.arange(seq_len, dtype=torch.long)

    def _sequence(self, n: int) -> np.ndarray:
        """seq_len + 1 token IDs: inputs are [:-1], labels are [1:]."""
        if self.tokens is None:
            rng = np.random.default_rng((self.seed, n))
            return rng.integers(0, self.vocab_size, self.seq_len + 1, dtype=np.int64)
        start = (n % self.n_sequences) * self.seq_len
        return self.tokens[start : start + self.seq_len + 1].astype(np.int64)

    def __iter__(self):
        while True:
            n = sequence_index(self._sample, self.local_batch, self.rank, self.world)
            if self.tokens is not None and not self.infinite and n >= self.n_sequences:
                return
            seq = torch.from_numpy(self._sequence(n))
            self._sample += 1
            # `positions` restart at 0 for every sequence: TorchTitan builds its causal mask from them.
            yield {"input": seq[:-1], "positions": self._positions}, seq[1:]

    def state_dict(self) -> dict[str, Any]:
        return {"sample": self._sample}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self._sample = state_dict["sample"]


class PackedTokenLoader(ParallelAwareDataloader):
    @dataclass(kw_only=True, slots=True)
    class Config(ParallelAwareDataloader.Config):
        dataset: str = "synthetic"
        """'synthetic' (random token IDs) or 'shards' (uint32 *.bin files under dataset_path)."""

        vocab_size: int = 128256
        """Range of the random token IDs. Only used by 'synthetic'."""

        seed: int = 0
        """Seed of the random token IDs. Only used by 'synthetic'."""

        infinite: bool = True
        """Wrap around when the shards run out."""

    def __init__(self, config: Config, *, dp_world_size: int, dp_rank: int, tokenizer: BaseTokenizer, seq_len: int, local_batch_size: int, snapshot_every_n_steps: int | None = 1, **kwargs):
        if config.dataset == "synthetic":
            tokens = None
        elif config.dataset == "shards":
            tokens = load_shards(config.dataset_path)
            if (Path(config.dataset_path) / "node.bin").exists():
                # 16 ranks is the two-node cluster. Its largest reads are 400 loss steps of 64 sequences and
                # 80 timed steps of 256: both fit in the corpus's 32,768 sequences of 1,024 tokens.
                # 32 ranks is the four-node cluster, which brings a corpus twice that size (80 timed steps of
                # 512 sequences). A run that outruns its corpus ends early and is never recorded.
                if dp_world_size not in (1, 2, 4, 8, 16, 32):
                    raise ValueError("Node data supports 1, 2, 4, 8, 16 or 32 ranks")
                config.infinite = False
            if (Path(config.dataset_path) / "pilot.bin").exists():
                if dp_world_size != 1:
                    raise ValueError("Pilot data is for single-rank runs only")
                config.infinite = False
        else:
            raise ValueError(f"unknown dataset {config.dataset!r}")
        ds = PackedTokens(tokens=tokens, vocab_size=config.vocab_size, seed=config.seed, seq_len=seq_len, local_batch=local_batch_size, rank=dp_rank, world=dp_world_size, infinite=config.infinite)
        super().__init__(ds, dp_rank=dp_rank, dp_world_size=dp_world_size, num_workers=config.num_workers, persistent_workers=config.persistent_workers,
                         pin_memory=config.pin_memory, prefetch_factor=config.prefetch_factor, snapshot_every_n_steps=snapshot_every_n_steps, batch_size=local_batch_size)


class NoTokenizer(BaseTokenizer):
    """The runs read token IDs that are already tokenized, so training needs no tokenizer files."""

    @dataclass(kw_only=True, slots=True)
    class Config(BaseTokenizer.Config):
        vocab_size: int = 128256

    def __init__(self, config: Config, *, tokenizer_path: str = ""):
        super().__init__()
        self.config = config

    def encode(self, *args, **kwargs) -> list[int]:
        raise NotImplementedError("NoTokenizer: data is pre-tokenized")

    def decode(self, *args, **kwargs) -> str:
        raise NotImplementedError("NoTokenizer: data is pre-tokenized")

    def get_vocab_size(self) -> int:
        return self.config.vocab_size
