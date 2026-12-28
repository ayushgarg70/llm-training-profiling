"""Single-rank baseline allocation diagnostic. Never mix these measurements with timed runs."""
import argparse
import json
from pathlib import Path

import torch

from configs import recipes


def probe(batch):
    config = recipes.llama1b_baseline()
    config.training.local_batch_size = batch
    config.training.steps = 24
    config.metrics.log_freq = 50
    trainer = config.build()
    records = []
    try:
        loss_fn = trainer.loss_fn
        forward_backward = trainer.forward_backward_step
        train_step = trainer.train_step

        def mark(phase):
            if trainer.step > 20:
                records.append(dict(step=trainer.step, phase=phase,
                                    allocated=torch.cuda.memory_allocated(),
                                    peak=torch.cuda.max_memory_allocated(),
                                    alloc_retries=torch.cuda.memory_stats()["num_alloc_retries"],
                                    reserved=torch.cuda.memory_reserved(),
                                    grad_elements=sum(p.grad.numel() for p in trainer.model_parts[0].parameters()
                                                      if p.grad is not None)))
                torch.cuda.reset_peak_memory_stats()

        def loss(*args, **kwargs):
            mark("before_loss")
            result = loss_fn(*args, **kwargs)
            mark("after_loss")
            result[0].register_hook(lambda grad: mark("before_backward"))
            return result

        def body(**kwargs):
            mark("before_forward")
            result = forward_backward(**kwargs)
            mark("after_backward")
            return result

        def step(*args, **kwargs):
            mark("before_zero_grad")
            result = train_step(*args, **kwargs)
            mark("after_optimizer")
            return result

        trainer.loss_fn = loss
        trainer.forward_backward_step = body
        trainer.train_step = step
        trainer.train()
        if len(records) != 4 * 7:
            raise ValueError("Incomplete phase measurements")
        return dict(batch=batch, seq_len=config.training.seq_len, records=records)
    finally:
        trainer.close()
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", required=True, type=int)
    args = parser.parse_args()
    out = Path(f"data/memory/s1-b{args.batch}.json")
    if out.exists():
        raise SystemExit(f"{out} exists")
    result = probe(args.batch)
    out.parent.mkdir(exist_ok=True, parents=True)
    with out.open("x") as f:
        json.dump(result, f, indent=2)
