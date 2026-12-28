"""Check diagnostic hooks with a tiny stand-in. Never emit these as GPU results."""
from types import SimpleNamespace

import torch

from bench import memory_probe


def test_probe_samples_only_complete_steps(monkeypatch):
    parameter = torch.nn.Parameter(torch.ones(3))

    class Trainer:
        model_parts = [torch.nn.ParameterList([parameter])]

        def loss_fn(self):
            return parameter.sum(), None

        def forward_backward_step(self):
            self.loss_fn()[0].backward()

        def train_step(self):
            parameter.grad = None
            self.forward_backward_step()

        def train(self):
            for self.step in range(1, 25):
                self.train_step()

        def close(self):
            self.closed = True

    trainer = Trainer()
    config = SimpleNamespace(training=SimpleNamespace(seq_len=4096), metrics=SimpleNamespace(), build=lambda: trainer)
    monkeypatch.setattr(memory_probe.recipes, "llama1b_baseline", lambda: config)
    for field in ("memory_allocated", "max_memory_allocated", "memory_reserved", "reset_peak_memory_stats"):
        monkeypatch.setattr(torch.cuda, field, lambda: 0)
    monkeypatch.setattr(torch.cuda, "memory_stats", lambda: {"num_alloc_retries": 0})
    result = memory_probe.probe(4)
    records = result["records"]
    assert trainer.closed
    assert len(records) == 28
    assert {r["step"] for r in records} == {21, 22, 23, 24}
    assert [r["grad_elements"] for r in records[:7]] == [3, 0, 0, 0, 0, 3, 3]
