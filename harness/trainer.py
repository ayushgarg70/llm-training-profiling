"""TorchTitan's Trainer plus per-step timing that does not disturb the run.

After every optimizer step it records a CUDA event on the GPU's own timeline (no synchronization, so
the CPU keeps running ahead exactly as it would in an untimed run) and a CPU timestamp. When the run
ends, the time between consecutive events is each step's duration as the GPU saw it. On a CPU-only
machine the CPU timestamps are used instead.

Written per rank to `<dump_folder>/timing/<run_id>_rank<r>.json`; `bench/record.py` turns the ranks of
one run into one row of `data/runs.csv`. Step 1 includes compilation and warm-up: the reader of this
file decides what to discard, nothing is dropped here.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import torch

from torchtitan.trainer import Trainer


class TimedTrainer(Trainer):
    @dataclass(kw_only=True, slots=True)
    class Config(Trainer.Config):
        run_id: str = ""
        """Names the timing file. Empty: no timing file is written."""

        record_loss: bool = False
        """Keep every step's loss (one scalar copy per micro-step, read back only when the run ends).
        On for the correctness runs that compare loss curves; off for timing runs."""

        compile_head: bool = False
        """Also compile the output head (`lm_head`), the way TorchTitan compiles each transformer block.
        TorchTitan's own compilation stops at the blocks. Needs `compile.enable`."""

    def __init__(self, config: Config):
        super().__init__(config)
        if config.compile_head:
            if not config.compile.enable:
                raise ValueError("compile_head needs compile.enable: it uses the same backend as the blocks")
            for part in self.model_parts:
                # The same call TorchTitan makes for a block (torchtitan/distributed/compile.py).
                part.lm_head.compile(backend=config.compile.backend, fullgraph=True)
        self._on_cuda = self.device.type == "cuda"
        self._events: list[torch.cuda.Event] = []
        self._cpu_marks: list[float] = []
        self._data_wait_s: list[float] = []
        self._wait = 0.0
        self._peak_alloc = 0
        self._peak_reserved = 0
        self._micro_losses: list[torch.Tensor] = []

    def _mark(self) -> None:
        if self._on_cuda:
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            self._events.append(event)
            # TorchTitan resets the peak counters when it logs, so keep our own running maximum.
            self._peak_alloc = max(self._peak_alloc, torch.cuda.max_memory_allocated())
            self._peak_reserved = max(self._peak_reserved, torch.cuda.max_memory_reserved())
        self._cpu_marks.append(time.perf_counter())

    def batch_generator(self, data_iterable):
        batches = super().batch_generator(data_iterable)
        while True:
            start = time.perf_counter()
            try:
                batch = next(batches)
            except StopIteration:
                return
            self._wait += time.perf_counter() - start
            yield batch

    def forward_backward_step(self, **kwargs) -> torch.Tensor:
        loss = super().forward_backward_step(**kwargs)
        if self.config.record_loss:
            # A copy: with CUDA graphs the returned tensor is overwritten by the next replay.
            self._micro_losses.append(loss.detach().clone())
        return loss

    def train_step(self, data_iterator):
        if not self._cpu_marks:
            self._mark()  # start of step 1
        self._wait = 0.0
        super().train_step(data_iterator)
        self._mark()
        self._data_wait_s.append(self._wait)

    def _write_timing(self) -> None:
        cpu_ms = [1e3 * (b - a) for a, b in zip(self._cpu_marks, self._cpu_marks[1:])]
        if self._on_cuda:
            torch.cuda.synchronize()
            step_ms = [a.elapsed_time(b) for a, b in zip(self._events, self._events[1:])]
        else:
            step_ms = cpu_ms
        training = self.config.training
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        metrics = self.metrics_processor
        out = {
            "run_id": self.config.run_id,
            "rank": rank,
            "world_size": int(os.environ.get("WORLD_SIZE", 1)),
            "device": torch.cuda.get_device_name() if self._on_cuda else "cpu",
            "clock": "cuda_event" if self._on_cuda else "cpu_wall",
            "seq_len": training.seq_len,
            "local_batch_size": training.local_batch_size,
            "grad_accum": self.gradient_accumulation_steps,
            "tokens_per_step_this_rank": training.local_batch_size * training.seq_len * self.gradient_accumulation_steps,
            "log_freq": self.config.metrics.log_freq,
            "flops_per_token": int(metrics.num_flops_per_token),
            "peak_flops": float(metrics.gpu_peak_flops),
            "step_ms": step_ms,
            "cpu_step_ms": cpu_ms,
            "data_wait_ms": [1e3 * w for w in self._data_wait_s],
            "peak_mem_alloc_bytes": self._peak_alloc,
            "peak_mem_reserved_bytes": self._peak_reserved,
        }
        if self._micro_losses:
            # Each value is this rank's loss sum / global token count, so one step's loss is the sum
            # over its micro-steps (÷ grad_accum) on this rank, then summed over ranks.
            accum = self.gradient_accumulation_steps
            # A pipeline stage that is not the last one returns a one-element placeholder of -1, not a scalar.
            micro = torch.stack([x.reshape(-1)[0] for x in self._micro_losses]).float().cpu().tolist()
            out["loss_this_rank"] = [sum(micro[i : i + accum]) / accum for i in range(0, len(micro), accum)]
        if rank == 0:
            from bench import env

            config = self.config.to_dict()
            spec = config.pop("model_spec")
            ac = self.config.activation_checkpoint
            out["model"] = spec["flavor"]
            out["activation_checkpoint"] = type(ac).__qualname__.split(".")[0] if ac is not None else "none"
            out["attention"] = type(self.model_config.first_attention.inner_attention).__qualname__.split(".")[0]
            out["config"] = config
            out["env"] = env.capture()
            # What the run was, read from the model and the compiler and not from the recipe's name: how many of
            # its linear layers are FP8 ones, and the compiler setting the rowwise FP8 recipe switches on.
            linears = [m for part in self.model_parts for m in part.modules() if isinstance(m, torch.nn.Linear)]
            out["linear_layers"] = len(linears)
            out["float8_layers"] = sum("Float8" in type(m).__name__ for m in linears)
            import torch._inductor.config as inductor

            out["emulate_precision_casts"] = bool(inductor.emulate_precision_casts)
            # Whether the output head runs through torch.compile, read from the module itself.
            heads = [getattr(part, "lm_head", None) for part in self.model_parts]
            out["head_compiled"] = any(getattr(h, "_compiled_call_impl", None) is not None for h in heads)
        path = Path(self.config.dump_folder) / "timing" / f"{self.config.run_id}_rank{rank}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out))

    def close(self) -> None:
        # Only a run that finished every step gets a timing file.
        if self.config.run_id and len(self._data_wait_s) == self.config.training.steps:
            self._write_timing()
        super().close()
