# One node with eight H100s

Generated with `python -m analysis.node_report`. All timings are in milliseconds.

## NVLink calibration

Bus bandwidth comes from 128 MiB all-gathers and 256 MiB reduce-scatters and all-reduces. Communication times and crossover counts are model predictions. See [the original forecasts](PREDICTIONS.md).

| GPUs | Gather GB/s | Scatter GB/s | All-reduce GB/s | Replicated ms | Reshard ms | Keep ms | Reshard tokens/GPU |
|---|---|---|---|---|---|---|---|
| 2 | 226.2 | 232.7 | 300.2 | 16.47 | 21.55 | 16.08 | 1,090 |
| 4 | 286.1 | 301.3 | 338.2 | 21.92 | 25.26 | 18.78 | 1,278 |
| 8 | 300.2 | 327.9 | 427.8 | 20.22 | 27.60 | 20.39 | 1,397 |

## Training throughput

Medians across runs. Efficiency compares per-GPU throughput to a single GPU at the same recipe, sequence length and local batch. Replicate uses TorchTitan with shard degree one. Always and never describe whether FSDP reshards weights after forward. The original baseline controls remain the denominator at their measured shapes. The additional 12,288-token point uses a single-rank control on this node.

| Configuration | Runs | Step | Tokens/s/GPU | Total tokens/s | Efficiency | Peak GiB |
|---|---|---|---|---|---|---|
| s2-always-g2-baseline-s1024-t4096 | 3 | 121.230 | 33,787 | 67,574 | 109.69% | 18.49 |
| s2-always-g4-baseline-s1024-t4096 | 3 | 113.286 | 36,156 | 144,625 | 117.38% | 15.04 |
| s2-always-g8-baseline-s1024-t1024 | 1 | 80.744 | 12,682 | 101,457 | 141.16% | 5.38 |
| s2-always-g8-baseline-s1024-t12288 | 1 | 243.004 | 50,567 | 404,537 | 107.67% | 36.42 |
| s2-always-g8-baseline-s1024-t16384 | 1 | 309.773 | 52,890 | 423,122 | 105.00% | 47.97 |
| s2-always-g8-baseline-s1024-t2048 | 1 | 84.588 | 24,211 | 193,691 | 136.30% | 7.54 |
| s2-always-g8-baseline-s1024-t4096 | 3 | 111.129 | 36,858 | 294,864 | 119.66% | 13.31 |
| s2-always-g8-baseline-s1024-t8192 | 1 | 171.921 | 47,650 | 381,198 | 113.12% | 24.86 |
| s2-always-g8-baseline-s512-t512 | 1 | 82.012 | 6,243 | 49,944 | 130.34% | 5.15 |
| s2-always-g8-compile-s1024-t4096 | 3 | 90.132 | 45,445 | 363,558 | 113.99% | 10.09 |
| s2-never-g8-baseline-s1024-t4096 | 3 | 103.008 | 39,764 | 318,110 | 129.09% | 16.10 |
| s2-replicate-g1-baseline-s1024-t12288 | 1 | 261.653 | 46,963 | 46,963 | — | 49.48 |
| s2-replicate-g1-baseline-s1024-t4096 | 1 | 133.177 | 30,756 | 30,756 | 99.85% | 26.38 |
| s2-replicate-g1-compile-s1024-t4096 | 3 | 102.741 | 39,867 | 39,867 | — | 27.06 |
| s2-replicate-g8-baseline-s1024-t4096 | 3 | 151.276 | 27,076 | 216,610 | 87.90% | 26.38 |

## Communication visible in separate profiles

Three profiled steps per rank. Durations are medians of rank means. Fractions divide mean exposed NCCL time by mean step time on that rank. The crossing uses the maximum across eight ranks and requires all higher tested points to pass as well. The 512-token run has a shorter sequence and is considered separately.

| Configuration | Step | Exposed | Overlapped | Median exposed | Worst exposed |
|---|---|---|---|---|---|
| s2-always-g8-baseline-s1024-t1024 | 116.70 | 46.78 | 19.23 | 40.09% | 55.79% |
| s2-always-g8-baseline-s1024-t12288 | 244.27 | 10.59 | 57.56 | 4.34% | 4.91% |
| s2-always-g8-baseline-s1024-t16384 | 312.07 | 10.72 | 73.53 | 3.43% | 3.84% |
| s2-always-g8-baseline-s1024-t2048 | 115.62 | 37.72 | 28.95 | 32.62% | 42.71% |
| s2-always-g8-baseline-s1024-t4096 | 123.07 | 21.00 | 34.18 | 17.07% | 20.09% |
| s2-always-g8-baseline-s1024-t8192 | 174.51 | 10.41 | 56.31 | 5.96% | 6.15% |
| s2-always-g8-baseline-s512-t512 | 116.12 | 65.69 | 14.58 | 56.57% | 66.62% |
| s2-always-g8-compile-s1024-t4096 | 91.41 | 9.81 | 33.24 | 10.73% | 10.95% |
| s2-never-g8-baseline-s1024-t4096 | 115.59 | 23.79 | 21.64 | 20.58% | 21.95% |
| s2-replicate-g1-baseline-s1024-t4096 | 144.36 | 0.00 | 0.00 | 0.00% | 0.00% |
| s2-replicate-g8-baseline-s1024-t4096 | 163.55 | 9.79 | 30.12 | 5.98% | 6.16% |

The sustained 5% crossing lies above 8,192 and at or below 16,384 tokens/GPU on this grid.

With the additional midpoint included, the result is as follows.

The sustained 5% crossing lies above 8,192 and at or below 12,288 tokens/GPU on this grid.

## Where the time goes at 4,096 tokens per GPU

Medians of rank means from separate profiles. Column medians can come from different ranks.

| Configuration | Step | Matrix | Attention | Optimizer | Copy | Other | Exposed | Idle |
|---|---|---|---|---|---|---|---|---|
| s2-always-g8-baseline-s1024-t4096 | 123.07 | 45.61 | 5.04 | 4.15 | 0.40 | 35.66 | 21.00 | 10.73 |
| s2-always-g8-compile-s1024-t4096 | 91.41 | 46.51 | 6.13 | 1.45 | 0.52 | 23.46 | 9.81 | 3.54 |
| s2-never-g8-baseline-s1024-t4096 | 115.59 | 43.85 | 5.10 | 4.21 | 0.32 | 30.99 | 23.79 | 6.65 |
| s2-replicate-g1-baseline-s1024-t4096 | 144.36 | 38.14 | 5.04 | 33.62 | 7.89 | 41.45 | 0.00 | 18.22 |
| s2-replicate-g8-baseline-s1024-t4096 | 163.55 | 45.20 | 5.09 | 33.55 | 8.55 | 43.18 | 9.79 | 18.30 |

## Matched loss checks

| Run | Mean of final 20 steps | Within 1% |
|---|---|---|
| s2-replicate-g8-baseline-s1024-t4096-loss | 5.94411 | reference |
| s2-always-g8-baseline-s1024-t4096-loss | 5.94259 | True |
| s2-never-g8-baseline-s1024-t4096-loss | 5.94259 | True |
| s2-always-g8-compile-s1024-t4096-loss | 5.94131 | True |

## Individual timing runs

| Run | Steps | p10 | Median | p90 |
|---|---|---|---|---|
| s2-always-g8-baseline-s1024-t4096-r1 | 60 | 109.162 | 110.111 | 112.26 |
| s2-always-g8-baseline-s1024-t4096-r2 | 60 | 109.892 | 111.129 | 113.98 |
| s2-always-g8-baseline-s1024-t4096-r3 | 60 | 110.952 | 112.018 | 116.779 |
| s2-always-g8-baseline-s512-t512-r1 | 60 | 80.84 | 82.012 | 90.162 |
| s2-always-g8-baseline-s1024-t2048-r1 | 60 | 83.677 | 84.588 | 88.837 |
| s2-always-g8-baseline-s1024-t8192-r1 | 60 | 170.066 | 171.921 | 173.381 |
| s2-always-g8-baseline-s1024-t16384-r1 | 60 | 307.463 | 309.773 | 312.147 |
| s2-always-g2-baseline-s1024-t4096-r1 | 60 | 120.111 | 120.599 | 122.369 |
| s2-always-g2-baseline-s1024-t4096-r2 | 60 | 120.668 | 121.23 | 122.07 |
| s2-always-g2-baseline-s1024-t4096-r3 | 60 | 120.634 | 121.489 | 123.308 |
| s2-always-g4-baseline-s1024-t4096-r1 | 60 | 112.12 | 113.264 | 115.259 |
| s2-always-g4-baseline-s1024-t4096-r2 | 60 | 111.691 | 113.286 | 114.455 |
| s2-always-g4-baseline-s1024-t4096-r3 | 60 | 113.308 | 114.618 | 116.45 |
| s2-replicate-g8-baseline-s1024-t4096-r1 | 60 | 150.3 | 150.827 | 151.983 |
| s2-replicate-g8-baseline-s1024-t4096-r2 | 60 | 150.341 | 151.276 | 152.03 |
| s2-replicate-g8-baseline-s1024-t4096-r3 | 60 | 151.205 | 151.857 | 153.765 |
| s2-never-g8-baseline-s1024-t4096-r1 | 60 | 101.029 | 102.143 | 103.372 |
| s2-never-g8-baseline-s1024-t4096-r2 | 60 | 103.145 | 103.558 | 105.147 |
| s2-never-g8-baseline-s1024-t4096-r3 | 60 | 102.327 | 103.008 | 105.027 |
| s2-always-g8-baseline-s1024-t1024-r1 | 60 | 79.628 | 80.744 | 85.157 |
| s2-always-g8-baseline-s1024-t12288-r1 | 60 | 240.814 | 243.004 | 244.49 |
| s2-replicate-g1-baseline-s1024-t12288-r1 | 60 | 259.585 | 261.653 | 263.244 |
| s2-replicate-g1-baseline-s1024-t4096-r1 | 60 | 132.776 | 133.177 | 134.228 |
| s2-replicate-g1-compile-s1024-t4096-r1 | 60 | 102.153 | 102.604 | 103.006 |
| s2-replicate-g1-compile-s1024-t4096-r2 | 60 | 102.29 | 102.814 | 103.195 |
| s2-replicate-g1-compile-s1024-t4096-r3 | 60 | 102.035 | 102.741 | 103.213 |
| s2-always-g8-compile-s1024-t4096-r1 | 60 | 89.366 | 90.132 | 91.822 |
| s2-always-g8-compile-s1024-t4096-r2 | 60 | 89.279 | 89.996 | 90.598 |
| s2-always-g8-compile-s1024-t4096-r3 | 60 | 89.449 | 90.349 | 91.832 |
