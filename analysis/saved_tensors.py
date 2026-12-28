"""What autograd keeps alive for the backward pass: walk the graph from a loss and list every saved tensor.

This is the measured side of the activation-memory model (analysis/memory.py is the predicted side). It runs on any
device, so the model's formula can be checked on the CPU before a GPU is rented.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Saved:
    op: str  # the backward node, e.g. "MmBackward0"
    attr: str  # e.g. "_saved_self"
    shape: tuple[int, ...]
    dtype: str
    nbytes: int


def saved_tensors(loss: torch.Tensor) -> list[Saved]:
    """Every distinct tensor saved in the graph of `loss`, each storage counted once.

    This includes the weights that matmuls save (under FSDP, the BF16 copies), so callers that want
    activations only filter by shape (see `activations`).
    """
    seen_nodes, seen_storage, out = set(), set(), []
    stack = [loss.grad_fn]
    while stack:
        node = stack.pop()
        if node is None or node in seen_nodes:
            continue
        seen_nodes.add(node)
        stack.extend(fn for fn, _ in node.next_functions)
        for attr in dir(node):
            if not attr.startswith("_saved_"):
                continue
            try:
                value = getattr(node, attr)
            except RuntimeError:  # already freed
                continue
            for t in value if isinstance(value, (tuple, list)) else (value,):
                if not isinstance(t, torch.Tensor) or t.numel() == 0:
                    continue
                ptr = t.untyped_storage().data_ptr()
                if ptr in seen_storage:
                    continue
                seen_storage.add(ptr)
                out.append(Saved(type(node).__name__, attr, tuple(t.shape), str(t.dtype).removeprefix("torch."), t.untyped_storage().nbytes()))
    return out


def activations(saved: list[Saved], batch: int, seq_len: int) -> list[Saved]:
    """The saved tensors that scale with the batch: leading dimension `batch` or `batch * seq_len`."""
    return [s for s in saved if s.shape and s.shape[0] in (batch, batch * seq_len)]


def by_op(saved: list[Saved]) -> dict[str, int]:
    """Bytes per backward-node type, largest first."""
    totals: dict[str, int] = defaultdict(int)
    for s in saved:
        totals[s.op] += s.nbytes
    return dict(sorted(totals.items(), key=lambda kv: -kv[1]))
