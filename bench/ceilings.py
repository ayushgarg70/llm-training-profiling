"""T0a single-GPU calibration. CUDA events for compute/copy, CPU time for loader."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np
import torch

from bench import env
from data_prep.pilot import verify_shards

WARMUP, SAMPLES = 25, 100
N = 8192
COPY_BYTES = 256 * 2**20


def summarize(ms, work: int, unit: str) -> dict:
    values = np.asarray(ms, dtype=float)
    if values.ndim != 1 or len(values) < 50 or not np.all(np.isfinite(values) & (values > 0)):
        raise ValueError("Expected at least 50 positive finite timings")
    p10, median, p90 = np.percentile(values, [10, 50, 90])
    return dict(samples_ms=values.tolist(), p10_ms=float(p10), median_ms=float(median),
                p90_ms=float(p90), work_per_sample=work, unit=unit, rate=float(work * 1000 / median))


def cuda_times(operation):
    for _ in range(WARMUP):
        operation()
    torch.cuda.synchronize()
    pairs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
             for _ in range(SAMPLES)]
    for start, end in pairs:
        start.record()
        operation()
        end.record()
    torch.cuda.synchronize()
    return [start.elapsed_time(end) for start, end in pairs]


def matmul(fp8: bool) -> dict:
    dtype = torch.float8_e4m3fn if fp8 else torch.bfloat16
    a, b = [torch.randn((N, N), device="cuda", dtype=torch.bfloat16).to(dtype) for _ in range(2)]
    bt = b.t()
    if fp8:
        # Prequantized inputs with unit tensor scales. This isolates GEMM from conversion cost.
        scale = torch.ones(1, device="cuda", dtype=torch.float32)

        def multiply():
            return torch._scaled_mm(a, bt, scale, scale, out_dtype=torch.bfloat16, use_fast_accum=True)
    else:
        def multiply():
            return torch.mm(a, bt)

    if not torch.isfinite(multiply()).all().item():
        raise ValueError("Nonfinite GEMM output")
    return summarize(cuda_times(multiply), 2 * N**3, "FLOP/s")


def copy_bandwidth() -> dict:
    src = torch.empty(COPY_BYTES, device="cuda", dtype=torch.uint8).random_()
    dst = torch.empty_like(src)
    # Count one read and one write. Report effective copy traffic, not read-only bandwidth.
    result = summarize(cuda_times(lambda: dst.copy_(src)), 2 * COPY_BYTES, "byte/s")
    if not torch.equal(dst, src):
        raise ValueError("Copy verification failed")
    return result


def loader_rate(folder: Path, batch: int = 4, seq: int = 4096) -> dict:
    from harness.data import PackedTokenLoader

    config = PackedTokenLoader.Config(dataset="shards", dataset_path=str(folder), infinite=False)
    iterator = iter(PackedTokenLoader(config, dp_world_size=1, dp_rank=0, tokenizer=None,
                                      seq_len=seq, local_batch_size=batch))
    for _ in range(WARMUP):
        next(iterator)
    ms = []
    for _ in range(SAMPLES):
        start = time.perf_counter_ns()
        _, labels = next(iterator)
        ms.append((time.perf_counter_ns() - start) / 1e6)
        if labels.numel() != batch * seq:
            raise ValueError("Incomplete loader batch")
    return summarize(ms, batch * seq, "token/s")


@torch.no_grad()
def measure() -> dict:
    if torch.cuda.device_count() != 1 or "H100" not in torch.cuda.get_device_name(0):
        raise RuntimeError("T0a requires exactly one visible H100")
    tokens = verify_shards()
    torch.manual_seed(1234)
    return dict(timestamp=datetime.now(timezone.utc).isoformat(), env=env.capture(),
                tokens=tokens, warmup=WARMUP, matrix_size=N, copy_bytes=COPY_BYTES,
                bf16=matmul(False), fp8_e4m3_tensorwise=matmul(True),
                device_copy=copy_bandwidth(), loader=loader_rate(Path("data/shards")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    if output.exists():
        parser.error(f"{output} already exists, choose a fresh run ID")
    result = measure()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
    for name, metric in result.items():
        if isinstance(metric, dict) and "rate" in metric:
            print(f"{name}: {metric['rate']:.5g} {metric['unit']}")
