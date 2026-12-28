# What the eight-GPU profiles count as communication

Generated with `python -m analysis.node_comm` from the 40 rank traces of the first sweep. All times are milliseconds per step, means of three profiled steps. Nothing here is a new run.

## Transfer and waiting inside the NCCL kernels

An NCCL kernel ends when the collective has finished on every GPU, so a rank that reaches it early spends part of the kernel waiting. Floor adds up, collective by collective, the shortest duration seen on any rank. It bounds the transfer from above. The forecast is the calibrated time for the same bytes in isolation: 27.60 ms when weights are resharded after the forward pass, 20.39 ms when they are kept, 20.22 ms for the replicated all-reduce. Kernel time is the sum of NCCL kernel durations on a rank. Exposed is the part of it with no compute kernel running. Least-exposed adds up the smallest exposed part of each collective across ranks.

| Configuration | Collectives | Floor gather | Floor scatter | Floor | Floor ÷ forecast | Kernel time, median rank | Kernel time, highest rank | Waiting share, median rank |
|---|---|---|---|---|---|---|---|---|
| s2-always-g8-baseline-s512-t512 | 53 | 17.87 | 16.50 | 34.39 | 1.25× | 87.34 | 96.87 | 61% |
| s2-always-g8-baseline-s1024-t1024 | 53 | 18.68 | 16.57 | 35.27 | 1.28× | 64.80 | 89.81 | 46% |
| s2-always-g8-baseline-s1024-t2048 | 53 | 20.16 | 16.65 | 36.83 | 1.33× | 70.68 | 88.64 | 48% |
| s2-always-g8-baseline-s1024-t4096 | 53 | 20.44 | 17.63 | 38.09 | 1.38× | 55.20 | 68.36 | 31% |
| s2-always-g8-baseline-s1024-t8192 | 53 | 22.53 | 16.75 | 39.31 | 1.42× | 67.87 | 75.64 | 42% |
| s2-always-g8-baseline-s1024-t12288 | 53 | 24.65 | 17.22 | 41.90 | 1.52× | 67.57 | 86.65 | 38% |
| s2-always-g8-baseline-s1024-t16384 | 53 | 24.93 | 17.97 | 42.92 | 1.56× | 80.90 | 102.25 | 47% |
| s2-always-g8-compile-s1024-t4096 | 53 | 19.71 | 17.02 | 36.76 | 1.33× | 42.84 | 46.04 | 14% |
| s2-never-g8-baseline-s1024-t4096 | 36 | 8.96 | 18.50 | 27.48 | 1.35× | 45.58 | 53.88 | 40% |
| s2-replicate-g8-baseline-s1024-t4096 | 18 | 0.00 | 0.00 | 32.51 | 1.61× | 40.54 | 44.99 | 20% |

Exposed time by rank. The last column is the median, over collectives, of how far apart the eight ranks record the end of the same collective, in microseconds. It checks the matching across traces.

| Configuration | Step | Least-exposed sum | Share of step | Least exposed rank | Most exposed rank | Share of step (most) | End spread µs |
|---|---|---|---|---|---|---|---|
| s2-always-g8-baseline-s512-t512 | 116.12 | 26.70 | 22.99% | 27.44 | 77.90 | 67.09% | 88 |
| s2-always-g8-baseline-s1024-t1024 | 116.70 | 23.45 | 20.09% | 25.97 | 65.11 | 55.79% | 92 |
| s2-always-g8-baseline-s1024-t2048 | 115.63 | 19.03 | 16.46% | 23.49 | 49.39 | 42.71% | 90 |
| s2-always-g8-baseline-s1024-t4096 | 123.07 | 13.44 | 10.92% | 14.36 | 25.75 | 20.92% | 76 |
| s2-always-g8-baseline-s1024-t8192 | 174.51 | 8.59 | 4.92% | 9.45 | 10.87 | 6.23% | 111 |
| s2-always-g8-baseline-s1024-t12288 | 244.27 | 8.73 | 3.58% | 9.27 | 12.16 | 4.98% | 133 |
| s2-always-g8-baseline-s1024-t16384 | 312.07 | 8.60 | 2.76% | 9.55 | 12.15 | 3.89% | 141 |
| s2-always-g8-compile-s1024-t4096 | 91.41 | 8.80 | 9.63% | 9.16 | 10.05 | 11.00% | 63 |
| s2-never-g8-baseline-s1024-t4096 | 115.59 | 13.20 | 11.42% | 13.57 | 25.38 | 21.95% | 87 |
| s2-replicate-g8-baseline-s1024-t4096 | 163.56 | 9.16 | 5.60% | 9.46 | 10.07 | 6.16% | 73 |

The most exposed rank here sums per-step windows and can differ slightly from NODE.md, which divides mean exposed time by mean step time per rank. NODE.md remains the source for the 5% rule.

## The two collectives with nothing to hide behind

The least-exposed sum split by position in the step. The first all-gather runs before any layer has started and the last reduce-scatter after the backward pass has finished, so neither has compute to overlap. Both are several times longer than a decoder block's. They are the token embedding table: with tied weights TorchTitan puts the embedding, the final norm and the output head in one FSDP group, so a step has 17 groups, the table and 16 decoder blocks. The table is gathered first in the forward pass and stays gathered until the output head has used it. It is gathered again at the start of the backward pass, where it hides behind compute, and its gradient is the last reduce-scatter. The trace does not name weights; this rests on the grouping in TorchTitan's source (`torchtitan/distributed/fsdp.py`) and on the positions and durations in the trace. The last column is the step length at which these two alone would be 5% of the step.

| Configuration | First gather | Last scatter | All other collectives | Least-exposed sum | Step for 5% |
|---|---|---|---|---|---|
| s2-always-g8-baseline-s512-t512 | 2.55 | 5.16 | 18.99 | 26.70 | 154 |
| s2-always-g8-baseline-s1024-t1024 | 2.55 | 5.14 | 15.76 | 23.45 | 154 |
| s2-always-g8-baseline-s1024-t2048 | 2.55 | 5.13 | 11.35 | 19.03 | 154 |
| s2-always-g8-baseline-s1024-t4096 | 2.56 | 5.17 | 5.71 | 13.44 | 155 |
| s2-always-g8-baseline-s1024-t8192 | 2.59 | 5.20 | 0.79 | 8.59 | 156 |
| s2-always-g8-baseline-s1024-t12288 | 2.62 | 5.21 | 0.91 | 8.73 | 157 |
| s2-always-g8-baseline-s1024-t16384 | 2.60 | 5.25 | 0.75 | 8.60 | 157 |
| s2-always-g8-compile-s1024-t4096 | 2.63 | 5.19 | 0.98 | 8.80 | 156 |
| s2-never-g8-baseline-s1024-t4096 | 2.56 | 5.18 | 5.46 | 13.20 | 155 |
| s2-replicate-g8-baseline-s1024-t4096 | 0.00 | 0.00 | 9.16 | 9.16 | — |

## Optimizer work per GPU and the scaling efficiency

The earlier one-GPU profile `s1-baseline-flex-b4` had 33.57 ms in the optimizer on a different node and at a longer sequence.

FSDP gives each of eight GPUs one eighth of every weight, so the optimizer on each GPU updates one eighth of the parameters. The one-GPU profile (`s2-replicate-g1-baseline-s1024-t4096`, the one-GPU control at sequence length 1,024) spent 33.62 ms per step in the optimizer; one eighth of that is 4.20 ms. One-GPU and eight-GPU steps are medians of unprofiled timing runs. The last column subtracts the optimizer difference from the one-GPU step, then divides by the eight-GPU step. It is a decomposition, not a replacement for the efficiency in NODE.md. The one-GPU step is the Stage 1 control where one exists at that shape, otherwise the one-GPU control measured in Stage 2.

| Configuration | One GPU step | Eight GPU step | Difference | Optimizer on eight | Adjusted one-GPU step ÷ eight-GPU step |
|---|---|---|---|---|---|
| s2-always-g8-baseline-s512-t512 | 106.899 | 82.012 | -24.887 | 4.17 | 94.44% |
| s2-always-g8-baseline-s1024-t1024 | 113.974 | 80.744 | -33.230 | 4.22 | 104.75% |
| s2-always-g8-baseline-s1024-t2048 | 115.292 | 84.588 | -30.704 | 4.20 | 101.52% |
| s2-always-g8-baseline-s1024-t4096 | 132.974 | 111.129 | -21.845 | 4.15 | 93.14% |
| s2-always-g8-baseline-s1024-t8192 | 194.481 | 171.921 | -22.560 | 4.21 | 96.02% |
| s2-always-g8-baseline-s1024-t12288 | 261.653 | 243.004 | -18.649 | 4.24 | 95.58% |
| s2-always-g8-baseline-s1024-t16384 | 325.250 | 309.773 | -15.477 | 4.24 | 95.51% |

Three eight-GPU modes at 4,096 tokens per GPU on the same node, against the one-GPU control. Replicated keeps all the weights and the whole optimizer on every GPU.

| Configuration | Step | Minus one-GPU step |
|---|---|---|
| s2-replicate-g8-baseline-s1024-t4096 | 151.276 | +18.302 |
| s2-always-g8-baseline-s1024-t4096 | 111.129 | -21.845 |
| s2-never-g8-baseline-s1024-t4096 | 103.008 | -29.966 |
