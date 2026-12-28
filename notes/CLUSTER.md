# Two nodes with sixteen H100s

Generated with `python -m analysis.cluster_report`. All timings are in milliseconds.

## InfiniBand calibration

Bus bandwidth in GB/s across both nodes, out of place, at 512 MiB / 1 GiB, with NCCL limited to the given number of cards per node. The last column is one GPU on each node.

| Cards per node | All-gather | Reduce-scatter | All-reduce | All-reduce, one GPU per node |
|---|---|---|---|---|
| 8 | 308.1 / 313.6 | 317.0 / 324.1 | 422.7 / 438.3 | 44.0 / 44.1 |
| 4 | 190.8 / 186.2 | 190.3 / 192.0 | 279.6 / 296.3 | — |
| 2 | 96.5 / 95.8 | 96.4 / 96.0 | 155.0 / 160.5 | — |
| 1 | 48.1 / 48.2 | 47.9 / 48.1 | 82.6 / 84.3 | 15.5 / 15.4 |

## Forecast from the measured bandwidth

The same calculation as the forecast frozen in [PREDICTIONS.md](PREDICTIONS.md) before the first training run. It reads Stage 2 and T0c, never a two-node training result.

Bandwidths: measured in T0c. NVLink: measured in Stage 2.

From Stage 2: the first gather and last scatter took 7.83 ms exposed, K = 1.94 times their isolated time on NVLink. The most exposed GPU showed M = 3.08 ms more than the least-exposed sum.

| Cards per node | Gather, embedding GB/s | Scatter, embedding GB/s | Gather, layer GB/s | Scatter, layer GB/s | One pair all-reduce GB/s |
|---|---|---|---|---|---|
| 8 | 308.1 | 324.1 | 212.8 | 277.5 | 40.2 |
| 4 | 190.8 | 192.0 | 165.5 | 173.8 | 20.1 |
| 2 | 96.5 | 96.0 | 94.8 | 96.4 | 10.0 |
| 1 | 48.1 | 48.1 | 48.2 | 48.2 | 5.0 |

| Mode | Cards | All communication ms | Formula: tokens/GPU to hide it | Most exposed GPU ms | Step needed for 5% ms | Step at 8,192 ms | Step at 16,384 ms | Exposed at 8,192 | Exposed at 16,384 |
|---|---|---|---|---|---|---|---|---|---|
| fsdp | 8 | 38.5 | 1,947 | 12.1 | 241 | 171 | 308 | 7.1% | 3.9% |
| hsdp | 8 | 44.2 | 2,237 | 14.2 | 284 | 175 | 312 | 8.1% | 4.5% |
| fsdp | 4 | 54.7 | 2,766 | 18.0 | 361 | 177 | 314 | 10.2% | 5.7% |
| hsdp | 4 | 59.6 | 3,015 | 17.4 | 349 | 179 | 315 | 9.8% | 5.5% |
| fsdp | 2 | 97.0 | 4,908 | 32.9 | 657 | 192 | 328 | 17.1% | 10.0% |
| hsdp | 2 | 90.3 | 4,572 | 24.0 | 480 | 185 | 322 | 13.0% | 7.5% |
| fsdp | 1 | 192.2 | 9,726 | 62.6 | 1253 | 222 | 358 | 28.3% | 17.5% |
| hsdp | 1 | 151.9 | 7,686 | 37.1 | 741 | 198 | 335 | 18.7% | 11.1% |

## Training throughput

Medians across unprofiled timing runs. fsdp is 16 shards across both nodes, hsdp is two replicas of eight shards, node is eight shards on the head node alone. c is the number of InfiniBand cards per node NCCL was allowed. The ratios compare tokens per second per GPU with one GPU and with one eight-GPU node at the same recipe, sequence length and tokens per GPU: first against Stages 1 and 2, which ran on another provider's machines, then against the same two baselines measured on this cluster's head node.

| Configuration | Runs | Step | Tokens/s/GPU | Total tokens/s | Against one GPU, Stage 1 | Against one node, Stage 2 | Against one GPU here | Against one node here | Peak GiB |
|---|---|---|---|---|---|---|---|---|---|
| s3-fsdp-n2g16-c1-baseline-s1024-t16384 | 1 | 369.702 | 44,317 | 709,069 | 87.98% | 83.79% | 88.03% | 84.01% | 47.10 |
| s3-fsdp-n2g16-c1-baseline-s1024-t2048 | 1 | 247.652 | 8,270 | 132,315 | 46.55% | 34.16% | — | 37.85% | 6.67 |
| s3-fsdp-n2g16-c1-baseline-s1024-t4096 | 3 | 251.500 | 16,286 | 260,581 | 52.87% | 44.19% | 55.11% | 55.87% | 12.45 |
| s3-fsdp-n2g16-c1-baseline-s1024-t8192 | 1 | 261.574 | 31,318 | 501,090 | 74.35% | 65.73% | — | 70.51% | 24.00 |
| s3-fsdp-n2g16-c2-baseline-s1024-t16384 | 1 | 334.165 | 49,030 | 784,475 | 97.33% | 92.70% | 97.39% | 92.95% | 47.10 |
| s3-fsdp-n2g16-c2-baseline-s1024-t2048 | 1 | 156.506 | 13,086 | 209,373 | 73.67% | 54.05% | — | 59.89% | 6.67 |
| s3-fsdp-n2g16-c2-baseline-s1024-t4096 | 1 | 164.901 | 24,839 | 397,427 | 80.64% | 67.39% | 84.05% | 85.21% | 12.45 |
| s3-fsdp-n2g16-c2-baseline-s1024-t8192 | 1 | 204.269 | 40,104 | 641,666 | 95.21% | 84.16% | — | 90.30% | 24.00 |
| s3-fsdp-n2g16-c4-baseline-s1024-t16384 | 1 | 317.891 | 51,540 | 824,635 | 102.32% | 97.45% | 102.38% | 97.70% | 47.10 |
| s3-fsdp-n2g16-c4-baseline-s1024-t2048 | 1 | 142.627 | 14,359 | 229,746 | 80.83% | 59.31% | — | 65.72% | 6.67 |
| s3-fsdp-n2g16-c4-baseline-s1024-t4096 | 1 | 141.936 | 28,858 | 461,730 | 93.69% | 78.30% | 97.64% | 98.99% | 12.45 |
| s3-fsdp-n2g16-c4-baseline-s1024-t8192 | 1 | 190.468 | 43,010 | 688,160 | 102.11% | 90.26% | — | 96.84% | 24.00 |
| s3-fsdp-n2g16-c8-baseline-s1024-t1024 | 1 | 139.038 | 7,365 | 117,838 | 81.97% | 58.07% | 84.11% | 80.82% | 4.52 |
| s3-fsdp-n2g16-c8-baseline-s1024-t16384 | 1 | 313.312 | 52,293 | 836,686 | 103.81% | 98.87% | 103.88% | 99.13% | 47.10 |
| s3-fsdp-n2g16-c8-baseline-s1024-t2048 | 1 | 138.818 | 14,753 | 236,050 | 83.05% | 60.93% | — | 67.53% | 6.67 |
| s3-fsdp-n2g16-c8-baseline-s1024-t4096 | 3 | 138.903 | 29,488 | 471,810 | 95.73% | 80.00% | 99.78% | 101.15% | 12.45 |
| s3-fsdp-n2g16-c8-baseline-s1024-t8192 | 3 | 186.081 | 44,024 | 704,381 | 104.51% | 92.39% | — | 99.12% | 24.00 |
| s3-fsdp-n2g16-c8-baseline-s512-t512 | 1 | 138.487 | 3,697 | 59,154 | 77.19% | 59.22% | — | 98.96% | 4.06 |
| s3-hsdp-n2g16-c1-baseline-s1024-t16384 | 1 | 359.123 | 45,622 | 729,955 | 90.57% | 86.26% | 90.62% | 86.49% | 47.97 |
| s3-hsdp-n2g16-c1-baseline-s1024-t4096 | 1 | 214.503 | 19,095 | 305,525 | 61.99% | 51.81% | 64.61% | 65.50% | 13.31 |
| s3-hsdp-n2g16-c8-baseline-s1024-t1024 | 1 | 155.507 | 6,585 | 105,358 | 73.29% | 51.92% | 75.21% | 72.26% | 5.38 |
| s3-hsdp-n2g16-c8-baseline-s1024-t16384 | 1 | 321.457 | 50,968 | 815,488 | 101.18% | 96.37% | 101.24% | 96.62% | 47.97 |
| s3-hsdp-n2g16-c8-baseline-s1024-t2048 | 1 | 151.791 | 13,492 | 215,875 | 75.95% | 55.73% | — | 61.75% | 7.54 |
| s3-hsdp-n2g16-c8-baseline-s1024-t4096 | 3 | 155.841 | 26,283 | 420,530 | 85.33% | 71.31% | 88.93% | 90.16% | 13.31 |
| s3-hsdp-n2g16-c8-baseline-s1024-t8192 | 3 | 199.604 | 41,041 | 656,661 | 97.43% | 86.13% | — | 92.41% | 24.86 |
| s3-hsdp-n2g16-c8-baseline-s512-t512 | 1 | 151.325 | 3,383 | 54,134 | 70.64% | 54.20% | — | 90.56% | 5.15 |
| s3-node-n1g8-c8-baseline-s1024-t1024 | 2 | 116.868 | 9,113 | 72,902 | 101.43% | 71.85% | 104.08% | — | 5.38 |
| s3-node-n1g8-c8-baseline-s1024-t16384 | 1 | 310.590 | 52,751 | 422,009 | 104.72% | 99.74% | 104.79% | — | 47.97 |
| s3-node-n1g8-c8-baseline-s1024-t2048 | 1 | 93.737 | 21,848 | 174,786 | 122.99% | 90.24% | — | — | 7.54 |
| s3-node-n1g8-c8-baseline-s1024-t4096 | 3 | 140.504 | 29,152 | 233,218 | 94.64% | 79.09% | 98.64% | — | 13.31 |
| s3-node-n1g8-c8-baseline-s1024-t8192 | 1 | 184.446 | 44,414 | 355,312 | 105.44% | 93.21% | — | — | 24.86 |
| s3-node-n1g8-c8-baseline-s512-t512 | 3 | 137.048 | 3,736 | 29,887 | 78.00% | 59.84% | — | — | 5.15 |

One GPU alone on the head node, against the Stage 1 control at the same sequence length and tokens. No collectives run, so the difference is the machine.

| Configuration | Runs | Step | Stage 1 step | Ratio |
|---|---|---|---|---|
| s3-gpu-n1g1-c8-baseline-s1024-t1024 | 1 | 116.950 | 113.974 | 1.026 |
| s3-gpu-n1g1-c8-baseline-s1024-t4096 | 1 | 138.591 | 132.974 | 1.042 |
| s3-gpu-n1g1-c8-baseline-s1024-t16384 | 1 | 325.453 | 325.250 | 1.001 |

Sixteen shards against two replicas of eight, at the same cards and tokens per GPU.

| Cards | Tokens/GPU | Recipe | FSDP step | HSDP step | FSDP ÷ HSDP |
|---|---|---|---|---|---|
| 1 | 16,384 | baseline | 369.702 | 359.123 | 1.029 |
| 1 | 4,096 | baseline | 251.500 | 214.503 | 1.172 |
| 8 | 1,024 | baseline | 139.038 | 155.507 | 0.894 |
| 8 | 16,384 | baseline | 313.312 | 321.457 | 0.975 |
| 8 | 2,048 | baseline | 138.818 | 151.791 | 0.915 |
| 8 | 4,096 | baseline | 138.903 | 155.841 | 0.891 |
| 8 | 8,192 | baseline | 186.081 | 199.604 | 0.932 |
| 8 | 512 | baseline | 138.487 | 151.325 | 0.915 |

## Every rank pinned to its own CPU cores

Unpinned, an eight-rank run on these nodes lands in one of two states at small token counts, about 45 ms per step apart, and the 16-rank runs sat in the slow one. With every rank pinned to 16 cores on its GPU's socket (experiment T4-pin) the slow state is gone. Steps are medians of unprofiled timing runs in ms; where a configuration has several runs each one is listed. Pinned runs named -r1 are from the Dec 24 cluster; those named -r2, and the points first measured on Dec 25, are from a second cluster of the same kind (see LAYOUTS.md for its links). Stage 2 is the one-node run on another provider's machine.

| Tokens/GPU | Stage 2 node | One node, unpinned | One node, pinned | Two nodes, unpinned | Two nodes, pinned | Two nodes − one node, pinned | Per-GPU rate against one node, pinned |
|---|---|---|---|---|---|---|---|
| 512 | 82.0 | 135.6, 137.0, 138.2 | 92.1 | 138.5 | 92.8, 91.2 | -0.1 | 100.1% |
| 1,024 | 80.7 | 93.9, 139.8 | 92.5 | 139.0 | 100.9, 91.2 | +3.5 | 96.4% |
| 2,048 | 84.6 | 93.7 | 93.1 | 138.8 | 102.6, 91.5 | +3.9 | 96.0% |
| 4,096 | 111.1 | 137.7, 140.5, 142.9 | 115.2, 115.4, 114.5 | 136.0, 138.9, 142.7 | 118.8, 116.3 | +2.3 | 98.0% |
| 8,192 | 171.9 | 184.4 | 171.9, 172.0 | 184.2, 186.2, 186.1 | 174.0, 173.8 | +2.0 | 98.9% |
| 16,384 | 309.8 | 310.6 | 309.6, 309.3 | 313.3 | 311.8, 312.2 | +2.5 | 99.2% |

The other pinned two-node points, against the pinned one-node step at the same tokens per GPU.

| Mode | Cards | Tokens/GPU | Unpinned | Pinned | Pinned − one node, pinned | Per-GPU rate against one node, pinned |
|---|---|---|---|---|---|---|
| fsdp | 4 | 4,096 | 141.9 | 126.0 | +10.8 | 91.4% |
| fsdp | 4 | 16,384 | 317.9 | 316.9 | +7.4 | 97.7% |
| fsdp | 2 | 4,096 | 164.9 | 145.0 | +29.8 | 79.5% |
| fsdp | 2 | 16,384 | 334.2 | 332.4 | +23.0 | 93.1% |
| fsdp | 1 | 4,096 | 251.3, 251.5, 251.9 | 250.1 | +134.9 | 46.1% |
| fsdp | 1 | 8,192 | 261.6 | 261.1 | +89.1 | 65.9% |
| fsdp | 1 | 16,384 | 369.7 | 367.9 | +58.4 | 84.1% |
| hsdp | 8 | 1,024 | 155.5 | 106.1 | +13.6 | 87.2% |
| hsdp | 8 | 4,096 | 153.0, 156.7, 155.8 | 130.1, 130.1 | +14.9 | 88.6% |
| hsdp | 8 | 8,192 | 199.6, 199.9, 199.3 | 185.3, 185.3 | +13.4 | 92.8% |
| hsdp | 8 | 16,384 | 321.5 | 320.1 | +10.7 | 96.7% |
| hsdp | 1 | 4,096 | 214.5 | 194.6 | +79.4 | 59.2% |
| hsdp | 1 | 8,192 | — | 222.7 | +50.8 | 77.2% |
| hsdp | 1 | 16,384 | 359.1 | 357.1 | +47.6 | 86.7% |

Pinned profiles: profiled step, then exposed NCCL time and its share of the step on the most exposed rank, next to the unpinned profile of the same configuration and the frozen forecast.

| Configuration | Step | Exposed ms | Share | Unpinned step | Unpinned exposed ms | Unpinned share | Forecast ms | Forecast share |
|---|---|---|---|---|---|---|---|---|
| s3p-fsdp-n2g16-c1-baseline-s1024-t16384 | 368.4 | 73.6 | 20.0% | 371.4 | 75.9 | 20.4% | 62.6 | 17.5% |
| s3p-fsdp-n2g16-c1-baseline-s1024-t8192 | 261.4 | 102.7 | 39.3% | 289.2 | 131.3 | 45.4% | 62.6 | 28.3% |
| s3p-fsdp-n2g16-c2-baseline-s1024-t16384 | 333.8 | 36.3 | 10.9% | 337.5 | 38.9 | 11.5% | 32.9 | 10.0% |
| s3p-fsdp-n2g16-c4-baseline-s1024-t16384 | 318.9 | 21.1 | 6.6% | 324.6 | 22.9 | 7.1% | 18.0 | 5.7% |
| s3p-fsdp-n2g16-c8-baseline-s1024-t16384 | 311.5 | 14.5 | 4.7% | 321.9 | 19.4 | 6.0% | 12.1 | 3.9% |
| s3p-fsdp-n2g16-c8-baseline-s1024-t4096 | 150.9 | 52.3 | 34.6% | 217.0 | 117.2 | 54.0% | — | — |
| s3p-fsdp-n2g16-c8-baseline-s1024-t8192 | 191.0 | 27.3 | 14.3% | 216.3 | 51.3 | 23.7% | 12.1 | 7.1% |
| s3p-hsdp-n2g16-c1-baseline-s1024-t8192 | 233.8 | 65.7 | 28.1% | — | — | — | 37.1 | 18.7% |
| s3p-hsdp-n2g16-c8-baseline-s1024-t16384 | 323.0 | 23.2 | 7.2% | 332.0 | 25.2 | 7.6% | 14.2 | 4.5% |
| s3p-hsdp-n2g16-c8-baseline-s1024-t4096 | 146.7 | 38.8 | 26.4% | 225.3 | 120.3 | 53.4% | — | — |
| s3p-hsdp-n2g16-c8-baseline-s1024-t8192 | 195.0 | 28.3 | 14.5% | 231.6 | 61.8 | 26.7% | 14.2 | 8.1% |
| s3p-node-n1g8-c8-baseline-s1024-t4096 | 135.9 | 34.6 | 25.5% | 136.6 | 35.4 | 25.9% | — | — |

Individual pinned timing runs.

| Run | Timed steps | p10 | Median | p90 |
|---|---|---|---|---|
| s3-nodepin-n1g8-c8-baseline-s1024-t4096-r1 | 60 | 114.611 | 115.212 | 117.119 |
| s3p-node-n1g8-c8-baseline-s1024-t4096-r1 | 60 | 114.55 | 115.396 | 117.085 |
| s3p-node-n1g8-c8-baseline-s1024-t4096-r2 | 60 | 113.984 | 114.506 | 116.443 |
| s3-nodepin-n1g8-c8-baseline-s512-t512-r1 | 60 | 91.377 | 92.116 | 94.498 |
| s3-nodepin-n1g8-c8-baseline-s1024-t1024-r1 | 60 | 91.53 | 92.54 | 101.21 |
| s3p-fsdp-n2g16-c8-baseline-s1024-t4096-r1 | 60 | 118.451 | 118.793 | 120.366 |
| s3p-fsdp-n2g16-c8-baseline-s1024-t4096-r2 | 60 | 115.77 | 116.302 | 118.361 |
| s3p-fsdp-n2g16-c8-baseline-s1024-t1024-r1 | 60 | 100.409 | 100.873 | 104.969 |
| s3p-fsdp-n2g16-c8-baseline-s1024-t1024-r2 | 60 | 89.665 | 91.186 | 98.818 |
| s3p-fsdp-n2g16-c8-baseline-s1024-t8192-r1 | 60 | 172.682 | 174.009 | 175.369 |
| s3p-fsdp-n2g16-c8-baseline-s1024-t8192-r2 | 60 | 172.522 | 173.848 | 175.17 |
| s3p-fsdp-n2g16-c8-baseline-s1024-t2048-r1 | 60 | 101.945 | 102.554 | 106.836 |
| s3p-fsdp-n2g16-c8-baseline-s1024-t2048-r2 | 60 | 90.17 | 91.46 | 106.169 |
| s3p-fsdp-n2g16-c8-baseline-s1024-t16384-r1 | 60 | 309.443 | 311.755 | 313.733 |
| s3p-fsdp-n2g16-c8-baseline-s1024-t16384-r2 | 60 | 308.86 | 312.175 | 313.759 |
| s3p-fsdp-n2g16-c8-baseline-s512-t512-r1 | 60 | 91.066 | 92.787 | 103.05 |
| s3p-fsdp-n2g16-c8-baseline-s512-t512-r2 | 60 | 90.092 | 91.244 | 94.039 |
| s3p-node-n1g8-c8-baseline-s1024-t2048-r1 | 60 | 92.165 | 93.116 | 95.475 |
| s3p-node-n1g8-c8-baseline-s1024-t8192-r1 | 60 | 170.451 | 171.895 | 173.388 |
| s3p-node-n1g8-c8-baseline-s1024-t8192-r2 | 60 | 170.263 | 171.988 | 174.151 |
| s3p-node-n1g8-c8-baseline-s1024-t16384-r1 | 60 | 306.635 | 309.623 | 311.946 |
| s3p-node-n1g8-c8-baseline-s1024-t16384-r2 | 60 | 306.616 | 309.268 | 311.0 |
| s3p-hsdp-n2g16-c8-baseline-s1024-t4096-r1 | 60 | 129.04 | 130.05 | 132.266 |
| s3p-hsdp-n2g16-c8-baseline-s1024-t4096-r2 | 60 | 129.3 | 130.139 | 131.856 |
| s3p-hsdp-n2g16-c8-baseline-s1024-t8192-r1 | 60 | 184.061 | 185.271 | 186.315 |
| s3p-hsdp-n2g16-c8-baseline-s1024-t8192-r2 | 60 | 184.291 | 185.335 | 186.604 |
| s3p-fsdp-n2g16-c1-baseline-s1024-t4096-r1 | 60 | 249.716 | 250.104 | 252.184 |
| s3p-fsdp-n2g16-c1-baseline-s1024-t8192-r1 | 60 | 259.986 | 261.061 | 263.552 |
| s3p-fsdp-n2g16-c1-baseline-s1024-t16384-r1 | 60 | 365.349 | 367.857 | 369.505 |
| s3p-fsdp-n2g16-c4-baseline-s1024-t4096-r1 | 60 | 122.772 | 126.042 | 127.296 |
| s3p-fsdp-n2g16-c2-baseline-s1024-t4096-r1 | 60 | 143.516 | 144.973 | 147.674 |
| s3p-hsdp-n2g16-c8-baseline-s1024-t16384-r1 | 60 | 318.475 | 320.15 | 321.615 |
| s3p-hsdp-n2g16-c8-baseline-s1024-t1024-r1 | 60 | 105.194 | 106.121 | 108.625 |
| s3p-hsdp-n2g16-c1-baseline-s1024-t4096-r1 | 60 | 193.44 | 194.577 | 195.783 |
| s3p-hsdp-n2g16-c1-baseline-s1024-t8192-r1 | 60 | 221.329 | 222.727 | 225.221 |
| s3p-hsdp-n2g16-c1-baseline-s1024-t16384-r1 | 60 | 355.053 | 357.056 | 358.244 |
| s3p-fsdp-n2g16-c4-baseline-s1024-t16384-r1 | 60 | 315.366 | 316.881 | 318.718 |
| s3p-fsdp-n2g16-c2-baseline-s1024-t16384-r1 | 60 | 330.188 | 332.439 | 334.596 |

## Communication visible in separate profiles

Three profiled steps per rank. Durations are medians of rank means. Fractions divide mean exposed NCCL time by mean step time on that rank. Most exposed is the largest fraction across all ranks of the run, the number the 5% rule uses, with that rank's exposed time and index (0 to 7 head node, 8 to 15 the other node).

| Configuration | Step | Exposed | Overlapped | Median exposed | Most exposed | Most exposed ms | Rank |
|---|---|---|---|---|---|---|---|
| s3-fsdp-n2g16-c1-baseline-s1024-t16384 | 371.37 | 73.32 | 194.97 | 19.74% | 20.43% | 75.88 | 8 |
| s3-fsdp-n2g16-c1-baseline-s1024-t2048 | 269.22 | 214.96 | 41.93 | 79.84% | 80.06% | 215.55 | 2 |
| s3-fsdp-n2g16-c1-baseline-s1024-t4096 | 275.67 | 182.65 | 78.82 | 66.26% | 66.77% | 184.07 | 0 |
| s3-fsdp-n2g16-c1-baseline-s1024-t8192 | 289.20 | 129.18 | 139.58 | 44.67% | 45.41% | 131.34 | 0 |
| s3-fsdp-n2g16-c2-baseline-s1024-t16384 | 337.55 | 38.15 | 148.28 | 11.30% | 11.54% | 38.94 | 7 |
| s3-fsdp-n2g16-c2-baseline-s1024-t2048 | 224.98 | 163.46 | 48.88 | 72.66% | 73.16% | 164.59 | 11 |
| s3-fsdp-n2g16-c2-baseline-s1024-t4096 | 222.99 | 121.66 | 86.47 | 54.56% | 55.24% | 123.17 | 0 |
| s3-fsdp-n2g16-c2-baseline-s1024-t8192 | 232.99 | 64.49 | 123.14 | 27.68% | 28.19% | 65.67 | 15 |
| s3-fsdp-n2g16-c4-baseline-s1024-t16384 | 324.57 | 21.90 | 143.69 | 6.75% | 7.06% | 22.92 | 15 |
| s3-fsdp-n2g16-c4-baseline-s1024-t2048 | 215.25 | 153.43 | 49.04 | 71.28% | 71.68% | 154.28 | 0 |
| s3-fsdp-n2g16-c4-baseline-s1024-t4096 | 216.53 | 114.78 | 84.31 | 53.01% | 53.68% | 116.25 | 15 |
| s3-fsdp-n2g16-c4-baseline-s1024-t8192 | 218.00 | 52.74 | 94.46 | 24.19% | 24.45% | 53.30 | 5 |
| s3-fsdp-n2g16-c8-baseline-s1024-t1024 | 212.40 | 170.62 | 30.58 | 80.33% | 80.66% | 171.32 | 4 |
| s3-fsdp-n2g16-c8-baseline-s1024-t16384 | 321.91 | 18.23 | 144.50 | 5.66% | 6.01% | 19.35 | 2 |
| s3-fsdp-n2g16-c8-baseline-s1024-t2048 | 215.34 | 154.04 | 48.07 | 71.53% | 71.73% | 154.47 | 11 |
| s3-fsdp-n2g16-c8-baseline-s1024-t4096 | 216.97 | 115.97 | 82.40 | 53.45% | 54.02% | 117.20 | 8 |
| s3-fsdp-n2g16-c8-baseline-s1024-t8192 | 216.27 | 50.84 | 93.59 | 23.51% | 23.74% | 51.35 | 7 |
| s3-fsdp-n2g16-c8-baseline-s512-t512 | 213.14 | 181.43 | 21.22 | 85.12% | 85.37% | 181.96 | 15 |
| s3-hsdp-n2g16-c1-baseline-s1024-t16384 | 370.00 | 58.65 | 176.96 | 15.85% | 16.24% | 60.11 | 1 |
| s3-hsdp-n2g16-c1-baseline-s1024-t4096 | 262.33 | 155.86 | 66.71 | 59.41% | 60.70% | 159.29 | 11 |
| s3-hsdp-n2g16-c8-baseline-s1024-t1024 | 224.54 | 175.38 | 28.72 | 78.11% | 79.98% | 179.58 | 10 |
| s3-hsdp-n2g16-c8-baseline-s1024-t16384 | 332.04 | 24.63 | 131.62 | 7.42% | 7.59% | 25.19 | 6 |
| s3-hsdp-n2g16-c8-baseline-s1024-t2048 | 223.96 | 158.35 | 50.72 | 70.71% | 71.19% | 159.44 | 2 |
| s3-hsdp-n2g16-c8-baseline-s1024-t4096 | 225.34 | 118.87 | 85.87 | 52.75% | 53.39% | 120.31 | 3 |
| s3-hsdp-n2g16-c8-baseline-s1024-t8192 | 231.57 | 58.59 | 85.34 | 25.30% | 26.69% | 61.80 | 15 |
| s3-hsdp-n2g16-c8-baseline-s512-t512 | 226.63 | 190.34 | 23.64 | 83.99% | 84.57% | 191.66 | 3 |
| s3-node-n1g8-c8-baseline-s1024-t1024 | 215.11 | 149.92 | 25.25 | 69.69% | 79.12% | 170.20 | 3 |
| s3-node-n1g8-c8-baseline-s1024-t4096 | 136.63 | 28.52 | 34.46 | 20.88% | 25.91% | 35.41 | 3 |

Sustained 5% crossing by series, on the tested token counts at sequence length 1,024: the most exposed rank is at or under 5% there and at every higher tested point.

| Mode | Cards | Tokens/GPU tested | Crossing |
|---|---|---|---|
| fsdp | 8 | 1,024, 2,048, 4,096, 8,192, 16,384 | not reached through 16,384 |
| fsdp | 4 | 2,048, 4,096, 8,192, 16,384 | not reached through 16,384 |
| fsdp | 2 | 2,048, 4,096, 8,192, 16,384 | not reached through 16,384 |
| fsdp | 1 | 2,048, 4,096, 8,192, 16,384 | not reached through 16,384 |
| hsdp | 8 | 1,024, 2,048, 4,096, 8,192, 16,384 | not reached through 16,384 |
| hsdp | 1 | 4,096, 16,384 | not reached through 16,384 |
| node | 8 | 1,024, 4,096 | not reached through 4,096 |

## Forecast against measurement

The end-collective forecast for the most exposed GPU against the profile, at the two token counts the forecast covers. Steps here are from the profiled runs.

| Configuration | Exposed, forecast | Exposed, measured | Step, forecast | Step, measured | Share, forecast | Share, measured |
|---|---|---|---|---|---|---|
| s3-fsdp-n2g16-c1-baseline-s1024-t16384 | 62.6 | 75.9 | 358 | 371 | 17.5% | 20.4% |
| s3-fsdp-n2g16-c1-baseline-s1024-t8192 | 62.6 | 131.3 | 222 | 289 | 28.3% | 45.4% |
| s3-fsdp-n2g16-c2-baseline-s1024-t16384 | 32.9 | 38.9 | 328 | 338 | 10.0% | 11.5% |
| s3-fsdp-n2g16-c2-baseline-s1024-t8192 | 32.9 | 65.7 | 192 | 233 | 17.1% | 28.2% |
| s3-fsdp-n2g16-c4-baseline-s1024-t16384 | 18.0 | 22.9 | 314 | 325 | 5.7% | 7.1% |
| s3-fsdp-n2g16-c4-baseline-s1024-t8192 | 18.0 | 53.3 | 177 | 218 | 10.2% | 24.4% |
| s3-fsdp-n2g16-c8-baseline-s1024-t16384 | 12.1 | 19.4 | 308 | 322 | 3.9% | 6.0% |
| s3-fsdp-n2g16-c8-baseline-s1024-t8192 | 12.1 | 51.3 | 171 | 216 | 7.1% | 23.7% |
| s3-hsdp-n2g16-c1-baseline-s1024-t16384 | 37.1 | 60.1 | 335 | 370 | 11.1% | 16.2% |
| s3-hsdp-n2g16-c8-baseline-s1024-t16384 | 14.2 | 25.2 | 312 | 332 | 4.5% | 7.6% |
| s3-hsdp-n2g16-c8-baseline-s1024-t8192 | 14.2 | 61.8 | 175 | 232 | 8.1% | 26.7% |

## Does exposed time follow the bandwidth?

FSDP on 16 shards. Stage 2's margin M = 3.08 ms is subtracted from the most exposed GPU's time. If the rest is the two end collectives moving at the measured rate, then rest × bandwidth is the same for every card count. The last column is that product relative to eight cards; the prediction was within 30% of 1.

| Tokens/GPU | Cards | Gather bandwidth GB/s | Most exposed ms | Minus M | Rest × bandwidth, relative |
|---|---|---|---|---|---|
| 2,048 | 8 | 308.1 | 154.47 | 151.39 | 1.00 |
| 2,048 | 4 | 190.8 | 154.28 | 151.20 | 0.62 |
| 2,048 | 2 | 96.5 | 164.59 | 161.51 | 0.33 |
| 2,048 | 1 | 48.1 | 215.55 | 212.47 | 0.22 |
| 4,096 | 8 | 308.1 | 117.20 | 114.12 | 1.00 |
| 4,096 | 4 | 190.8 | 116.25 | 113.17 | 0.61 |
| 4,096 | 2 | 96.5 | 123.17 | 120.09 | 0.33 |
| 4,096 | 1 | 48.1 | 184.07 | 180.99 | 0.25 |
| 8,192 | 8 | 308.1 | 51.35 | 48.27 | 1.00 |
| 8,192 | 4 | 190.8 | 53.30 | 50.22 | 0.64 |
| 8,192 | 2 | 96.5 | 65.67 | 62.59 | 0.41 |
| 8,192 | 1 | 48.1 | 131.34 | 128.25 | 0.41 |
| 16,384 | 8 | 308.1 | 19.35 | 16.27 | 1.00 |
| 16,384 | 4 | 190.8 | 22.92 | 19.84 | 0.76 |
| 16,384 | 2 | 96.5 | 38.94 | 35.86 | 0.69 |
| 16,384 | 1 | 48.1 | 75.88 | 72.80 | 0.70 |

## Collectives per step

From the per-collective files. Floor adds up the shortest duration of each collective across the ranks that run it together: all 16 for fsdp, the eight of one node for hsdp (averaged over the two nodes; the all-reduce between replicas is taken the same way, as the shortest seen on a node). It bounds the transfer from above. First gather and last scatter are the least exposed time of those two collectives. End spread is how far apart the ranks of one node record the end of the same collective, median over collectives, in microseconds.

| Configuration | Collectives | Floor gather | Floor scatter | Floor all-reduce | Kernel time, median rank | First gather | Last scatter | Least-exposed sum | Most exposed rank | End spread µs |
|---|---|---|---|---|---|---|---|---|---|---|
| s3-fsdp-n2g16-c1-baseline-s1024-t16384 | 53 | 111.30 | 106.56 | 0.03 | 267.92 | 20.05 | 40.70 | 67.74 | 76.11 | 483 |
| s3-fsdp-n2g16-c1-baseline-s1024-t2048 | 53 | 109.25 | 116.02 | 0.04 | 257.04 | 19.65 | 40.68 | 191.72 | 215.62 | 700 |
| s3-fsdp-n2g16-c1-baseline-s1024-t4096 | 53 | 112.88 | 115.90 | 0.04 | 261.60 | 19.77 | 40.69 | 163.99 | 184.07 | 608 |
| s3-fsdp-n2g16-c1-baseline-s1024-t8192 | 53 | 115.60 | 116.53 | 0.06 | 269.29 | 20.18 | 41.27 | 118.60 | 131.44 | 495 |
| s3-fsdp-n2g16-c2-baseline-s1024-t16384 | 53 | 64.29 | 59.82 | 0.04 | 185.99 | 9.91 | 20.28 | 33.28 | 39.03 | 251 |
| s3-fsdp-n2g16-c2-baseline-s1024-t2048 | 53 | 56.73 | 52.70 | 0.05 | 212.63 | 9.84 | 20.07 | 82.55 | 164.59 | 317 |
| s3-fsdp-n2g16-c2-baseline-s1024-t4096 | 53 | 61.90 | 57.61 | 0.03 | 208.03 | 10.19 | 20.33 | 69.89 | 123.44 | 310 |
| s3-fsdp-n2g16-c2-baseline-s1024-t8192 | 53 | 63.81 | 57.03 | 0.03 | 187.45 | 10.38 | 20.26 | 48.11 | 65.72 | 300 |
| s3-fsdp-n2g16-c4-baseline-s1024-t16384 | 53 | 40.17 | 33.17 | 0.05 | 166.21 | 5.15 | 10.10 | 16.51 | 23.00 | 186 |
| s3-fsdp-n2g16-c4-baseline-s1024-t2048 | 53 | 32.19 | 29.98 | 0.04 | 202.52 | 4.99 | 10.51 | 47.75 | 154.33 | 174 |
| s3-fsdp-n2g16-c4-baseline-s1024-t4096 | 53 | 35.72 | 29.80 | 0.05 | 199.32 | 5.14 | 10.04 | 40.21 | 116.33 | 357 |
| s3-fsdp-n2g16-c4-baseline-s1024-t8192 | 53 | 36.27 | 32.10 | 0.05 | 146.88 | 5.14 | 10.10 | 25.92 | 53.35 | 132 |
| s3-fsdp-n2g16-c8-baseline-s1024-t1024 | 53 | 24.84 | 19.23 | 0.04 | 201.28 | 3.03 | 6.13 | 38.52 | 171.32 | 127 |
| s3-fsdp-n2g16-c8-baseline-s1024-t16384 | 53 | 38.15 | 28.74 | 0.04 | 164.71 | 3.33 | 5.86 | 10.29 | 20.41 | 184 |
| s3-fsdp-n2g16-c8-baseline-s1024-t2048 | 53 | 27.25 | 19.87 | 0.04 | 202.18 | 3.05 | 5.97 | 36.05 | 154.61 | 140 |
| s3-fsdp-n2g16-c8-baseline-s1024-t4096 | 53 | 31.27 | 20.39 | 0.03 | 198.23 | 3.05 | 5.93 | 30.68 | 117.57 | 123 |
| s3-fsdp-n2g16-c8-baseline-s1024-t8192 | 53 | 32.29 | 23.81 | 0.04 | 143.65 | 3.22 | 5.90 | 18.43 | 52.51 | 144 |
| s3-fsdp-n2g16-c8-baseline-s512-t512 | 53 | 24.63 | 19.50 | 0.05 | 202.76 | 3.07 | 5.90 | 41.08 | 181.98 | 111 |
| s3-hsdp-n2g16-c1-baseline-s1024-t16384 | 70 | 26.07 | 17.53 | 82.74 | 255.79 | 2.56 | 5.22 | 38.60 | 66.06 | 261 |
| s3-hsdp-n2g16-c1-baseline-s1024-t4096 | 70 | 20.57 | 16.20 | 111.91 | 269.91 | 2.56 | 5.16 | 98.02 | 194.98 | 124 |
| s3-hsdp-n2g16-c8-baseline-s1024-t1024 | 70 | 17.87 | 15.62 | 92.76 | 231.38 | 2.56 | 5.16 | 107.90 | 228.35 | 128 |
| s3-hsdp-n2g16-c8-baseline-s1024-t16384 | 70 | 26.43 | 17.25 | 35.78 | 168.22 | 2.56 | 5.22 | 20.26 | 26.79 | 243 |
| s3-hsdp-n2g16-c8-baseline-s1024-t2048 | 70 | 18.65 | 15.53 | 51.04 | 229.14 | 2.56 | 5.15 | 63.23 | 195.57 | 97 |
| s3-hsdp-n2g16-c8-baseline-s1024-t4096 | 70 | 20.50 | 15.80 | 43.27 | 221.64 | 2.55 | 5.16 | 43.87 | 139.89 | 123 |
| s3-hsdp-n2g16-c8-baseline-s1024-t8192 | 70 | 21.28 | 16.79 | 43.34 | 154.67 | 2.57 | 5.17 | 28.28 | 64.56 | 147 |
| s3-hsdp-n2g16-c8-baseline-s512-t512 | 70 | 16.88 | 15.44 | 59.03 | 233.71 | 2.56 | 5.15 | 79.90 | 251.65 | 101 |
| s3-node-n1g8-c8-baseline-s1024-t1024 | 53 | 17.40 | 15.58 | 0.03 | 176.21 | 2.55 | 5.15 | 29.80 | 170.20 | 64 |
| s3-node-n1g8-c8-baseline-s1024-t4096 | 53 | 21.41 | 17.60 | 0.03 | 64.09 | 2.55 | 5.16 | 13.67 | 35.41 | 84 |

## Matched loss checks

| Run | Mean of final 20 steps | Within 1% |
|---|---|---|
| s3-hsdp-n2g16-c8-baseline-s1024-t4096-loss | 5.72805 | reference |
| s3-fsdp-n2g16-c8-baseline-s1024-t4096-loss | 5.69588 | True |
| s3-fsdp-n2g16-c1-baseline-s1024-t4096-loss | 5.70199 | True |

## Individual timing runs

| Run | Steps | p10 | Median | p90 |
|---|---|---|---|---|
| s3-node-n1g8-c8-baseline-s1024-t4096-r1 | 60 | 136.274 | 137.69 | 140.587 |
| s3-node-n1g8-c8-baseline-s1024-t4096-r2 | 60 | 139.768 | 140.504 | 143.369 |
| s3-node-n1g8-c8-baseline-s1024-t4096-r3 | 60 | 142.042 | 142.934 | 145.485 |
| s3-fsdp-n2g16-c8-baseline-s1024-t4096-r1 | 60 | 135.282 | 136.022 | 138.855 |
| s3-fsdp-n2g16-c8-baseline-s1024-t4096-r2 | 60 | 137.647 | 138.903 | 142.366 |
| s3-fsdp-n2g16-c8-baseline-s1024-t4096-r3 | 60 | 141.485 | 142.666 | 145.521 |
| s3-hsdp-n2g16-c8-baseline-s1024-t4096-r1 | 60 | 152.308 | 152.961 | 155.244 |
| s3-hsdp-n2g16-c8-baseline-s1024-t4096-r2 | 60 | 154.143 | 156.742 | 159.159 |
| s3-hsdp-n2g16-c8-baseline-s1024-t4096-r3 | 60 | 153.733 | 155.841 | 158.08 |
| s3-fsdp-n2g16-c8-baseline-s512-t512-r1 | 60 | 137.178 | 138.487 | 140.857 |
| s3-fsdp-n2g16-c8-baseline-s1024-t1024-r1 | 60 | 137.648 | 139.038 | 142.49 |
| s3-fsdp-n2g16-c8-baseline-s1024-t2048-r1 | 60 | 137.088 | 138.818 | 140.995 |
| s3-fsdp-n2g16-c8-baseline-s1024-t8192-r1 | 60 | 182.695 | 184.19 | 189.08 |
| s3-fsdp-n2g16-c8-baseline-s1024-t8192-r2 | 60 | 184.892 | 186.169 | 188.072 |
| s3-fsdp-n2g16-c8-baseline-s1024-t8192-r3 | 60 | 184.936 | 186.081 | 188.813 |
| s3-fsdp-n2g16-c8-baseline-s1024-t16384-r1 | 60 | 311.303 | 313.312 | 315.65 |
| s3-fsdp-n2g16-c1-baseline-s1024-t2048-r1 | 60 | 246.133 | 247.652 | 251.597 |
| s3-fsdp-n2g16-c1-baseline-s1024-t4096-r1 | 60 | 250.535 | 251.34 | 253.689 |
| s3-fsdp-n2g16-c1-baseline-s1024-t4096-r2 | 60 | 250.364 | 251.5 | 253.982 |
| s3-fsdp-n2g16-c1-baseline-s1024-t4096-r3 | 60 | 250.651 | 251.897 | 254.08 |
| s3-fsdp-n2g16-c1-baseline-s1024-t8192-r1 | 60 | 261.064 | 261.574 | 263.808 |
| s3-fsdp-n2g16-c1-baseline-s1024-t16384-r1 | 60 | 366.934 | 369.702 | 371.682 |
| s3-hsdp-n2g16-c8-baseline-s512-t512-r1 | 60 | 150.378 | 151.325 | 154.3 |
| s3-hsdp-n2g16-c8-baseline-s1024-t1024-r1 | 60 | 153.199 | 155.507 | 159.745 |
| s3-hsdp-n2g16-c8-baseline-s1024-t2048-r1 | 60 | 150.869 | 151.791 | 154.627 |
| s3-hsdp-n2g16-c8-baseline-s1024-t8192-r1 | 60 | 198.332 | 199.604 | 201.45 |
| s3-hsdp-n2g16-c8-baseline-s1024-t8192-r2 | 60 | 198.643 | 199.881 | 202.631 |
| s3-hsdp-n2g16-c8-baseline-s1024-t8192-r3 | 60 | 197.913 | 199.256 | 201.585 |
| s3-hsdp-n2g16-c8-baseline-s1024-t16384-r1 | 60 | 320.435 | 321.457 | 324.29 |
| s3-fsdp-n2g16-c2-baseline-s1024-t2048-r1 | 60 | 155.825 | 156.506 | 159.122 |
| s3-fsdp-n2g16-c2-baseline-s1024-t4096-r1 | 60 | 164.2 | 164.901 | 166.732 |
| s3-fsdp-n2g16-c2-baseline-s1024-t8192-r1 | 60 | 203.238 | 204.269 | 206.358 |
| s3-fsdp-n2g16-c2-baseline-s1024-t16384-r1 | 60 | 331.607 | 334.165 | 336.024 |
| s3-fsdp-n2g16-c4-baseline-s1024-t2048-r1 | 60 | 141.414 | 142.627 | 145.267 |
| s3-fsdp-n2g16-c4-baseline-s1024-t4096-r1 | 60 | 141.197 | 141.936 | 143.924 |
| s3-fsdp-n2g16-c4-baseline-s1024-t8192-r1 | 60 | 189.36 | 190.468 | 193.244 |
| s3-fsdp-n2g16-c4-baseline-s1024-t16384-r1 | 60 | 315.401 | 317.891 | 320.074 |
| s3-hsdp-n2g16-c1-baseline-s1024-t4096-r1 | 60 | 213.267 | 214.503 | 216.466 |
| s3-hsdp-n2g16-c1-baseline-s1024-t16384-r1 | 60 | 357.618 | 359.123 | 360.846 |
| s3-node-n1g8-c8-baseline-s512-t512-r1 | 60 | 134.076 | 135.56 | 137.518 |
| s3-node-n1g8-c8-baseline-s512-t512-r2 | 60 | 136.459 | 137.048 | 139.83 |
| s3-node-n1g8-c8-baseline-s512-t512-r3 | 60 | 137.372 | 138.249 | 141.519 |
| s3-node-n1g8-c8-baseline-s1024-t1024-r1 | 60 | 93.012 | 93.942 | 95.498 |
| s3-node-n1g8-c8-baseline-s1024-t1024-r2 | 60 | 138.136 | 139.794 | 142.08 |
| s3-node-n1g8-c8-baseline-s1024-t2048-r1 | 60 | 92.653 | 93.737 | 95.993 |
| s3-node-n1g8-c8-baseline-s1024-t8192-r1 | 60 | 183.69 | 184.446 | 186.736 |
| s3-node-n1g8-c8-baseline-s1024-t16384-r1 | 60 | 308.505 | 310.59 | 312.531 |
| s3-gpu-n1g1-c8-baseline-s1024-t1024-r1 | 60 | 116.447 | 116.95 | 119.352 |
| s3-gpu-n1g1-c8-baseline-s1024-t4096-r1 | 60 | 138.316 | 138.591 | 139.392 |
| s3-gpu-n1g1-c8-baseline-s1024-t16384-r1 | 60 | 323.307 | 325.453 | 327.89 |
