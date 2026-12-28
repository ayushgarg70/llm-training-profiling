# 32 GPUs on four nodes against the forecast (generated)

`python -m analysis.wide_report > notes/WIDE.md`. Measured: data/runs.csv, data/breakdowns, data/ib_s4. Forecasts: the two "Stage 4" blocks of [PREDICTIONS.md](PREDICTIONS.md), read as written. "Frozen" was written before the cluster existed; "calibrated" after this cluster's bandwidth sweep and before any timed run.

37 recorded runs. Every run pinned, the 1B at sequence length 1,024 (512 for the 512-token point), steps are the median of 60 after discarding the first 20 of 80. Where two runs exist both are shown and comparisons use their mean.

## A step's collectives timed alone: 32 GPUs against 16

| Model | Cards per node | 16 GPUs, Dec 25 cluster (ms) | 16 GPUs, this cluster's first two nodes (ms) | 32 GPUs, ring model (ms) | 32 GPUs, measured (ms) | 32 over 16, ring model | Measured over Dec 25's 16 | Measured over this cluster's 16 |
|---|---|---|---|---|---|---|---|---|
| 1B | 8 | 40.3 | 39.6 | 54.0 | 52.2 | 1.34x | 1.29x | 1.32x |
| 8B | 8 | 197.1 | 197.4 | 216.4 | 225.7 | 1.10x | 1.15x | 1.14x |
| 1B | 1 | 192.7 | — | 199.9 | 200.7 | 1.04x | 1.04x | — |
| 8B | 1 | 1248.7 | — | 1291.2 | 1289.9 | 1.03x | 1.03x | — |

| Cards per node | Gradient all-reduce between 2 replicas, Dec 25 (ms) | Between 4, ring model (ms) | Between 4, measured (ms) | 4 over 2, ring model | Measured |
|---|---|---|---|---|---|
| 8 | 15.9 | 28.3 | 21.4 | 1.78x | 1.35x |
| 1 | 39.8 | 60.9 | 48.1 | 1.53x | 1.21x |

## 32 shards, 8 cards per node (the 1B)

| Tokens per GPU | One node, 8 shards (ms) | Two nodes, 16 shards (ms) | 16 shards on Dec 24 and 25 (ms) | 32 shards (ms) | Frozen forecast | Calibrated | Measured against frozen | Against calibrated | 32 over 16 shards, this cluster | Forecast of that ratio |
|---|---|---|---|---|---|---|---|---|---|---|
| 4,096 | 115.2 | 116.6 | 117.5 | 119.3 / 122.2 | 133.1 | 130.9 | -9.3% | -7.7% | 1.035 | 1.133 |
| 8,192 | 172.3 | 175.0 | 173.9 | 176.1 / 176.5 | 181.6 | 180.4 | -2.9% | -2.3% | 1.007 | 1.044 |
| 16,384 | 310.2 | 315.3 | 312.0 | 316.8 / 316.9 | 315.3 | 314.7 | +0.5% | +0.7% | 1.005 | 1.011 |

| Tokens per GPU | Tokens per second per GPU | All 32 GPUs | MFU | Per-GPU throughput against one node | Peak allocated (GiB) |
|---|---|---|---|---|---|
| 4,096 | 33,923 | 1,085,550 | 26.8% | 95.4% | 12.0 |
| 8,192 | 46,473 | 1,487,128 | 36.7% | 97.7% | 23.6 |
| 16,384 | 51,708 | 1,654,651 | 40.9% | 97.9% | 46.7 |

Exposed communication in the profiles. The 16-shard profiles on this cluster's first two nodes were added during the session as a control (prediction in PREDICTIONS.md): the forecast was built on Dec 24's, from another cluster.

| Tokens per GPU | 16 GPUs, Dec 24: mean ms / most exposed GPU ms / its share | 16 GPUs, this cluster: the same | 32 GPUs: mean of GPUs (ms) | Most exposed GPU (ms) | Its share of the step | 32 over 16, this cluster (mean) | Forecast of that ratio (frozen) | Frozen forecast: mean / most / share | Calibrated |
|---|---|---|---|---|---|---|---|---|---|
| 4,096 | 49.3 / 52.3 / 34.6% | 39.4 / 42.4 / 30.3% | 38.5 | 40.0 | 29.1% | 0.98x | 1.34x | 66.0 / 69.9 / 52.5% | 63.8 / 67.6 / 51.6% |
| 8,192 | 25.9 / 27.3 / 14.3% | 17.8 / 19.1 / 10.5% | 22.6 | 24.2 | 12.8% | 1.27x | 1.34x | 34.7 / 36.5 / 20.1% | 33.5 / 35.3 / 19.6% |
| 16,384 | 13.3 / 14.5 / 4.7% | 14.7 / 16.1 / 5.1% | 16.0 | 18.1 | 5.7% | 1.09x | 1.33x | 17.7 / 19.5 / 6.2% | 17.1 / 18.8 / 6.0% |

| Tokens per GPU | 16 shards on Dec 24 and 25 (ms) | 32 shards (ms) | Frozen forecast | Calibrated | Against frozen |
|---|---|---|---|---|---|
| 512 | 92.0 | 103.0 / 103.2 | 105.7 | 103.8 | -2.5% |
| 1,024 | 96.0 | 90.7 / 98.6 | 109.7 | 107.9 | -13.7% |
| 2,048 | 97.0 | 104.2 / 104.0 | 110.7 | 108.8 | -6.0% |

## 32 shards, one card per node

| Tokens per GPU | 16 shards on Dec 24 and 25 (ms) | 32 shards (ms) | Frozen forecast | Calibrated | Against frozen | Most exposed GPU in the profile |
|---|---|---|---|---|---|---|
| 4,096 | 250.1 | 258.9 | 259.4 | 260.4 | -0.2% | no profile |
| 8,192 | 261.1 | 267.7 | 263.7 | 264.1 | +1.5% | 111.8 ms, 41.6% |
| 16,384 | 367.9 | 371.5 | 369.4 | 369.7 | +0.6% | 80.6 ms, 21.7% |

## Replicas

| Tokens per GPU | Cards per node | One node, this cluster (ms) | 2 replicas on Dec 24 and 25 (ms) | 4 replicas (ms) | Frozen forecast | Calibrated | Against frozen | Against calibrated | 4 replicas' cost over one node, and against 2 replicas' on Dec 24 and 25 | Most exposed GPU in the profile |
|---|---|---|---|---|---|---|---|---|---|---|
| 4,096 | 8 | 115.2 | 130.1 | 136.5 / 137.0 | 141.7 | 135.3 | -3.5% | +1.1% | 21.6 ms, 1.45x | 54.8 ms, 35.2% |
| 8,192 | 8 | 172.3 | 185.3 | 192.5 / 192.4 | 195.7 | 190.0 | -1.7% | +1.3% | 20.2 ms, 1.51x | 35.1 ms, 17.4% |
| 16,384 | 8 | 310.2 | 320.1 | 329.3 / 329.3 | 328.5 | 323.9 | +0.2% | +1.7% | 19.1 ms, 1.78x | 30.7 ms, 9.3% |
| 8,192 | 1 | 172.3 | 222.7 | 282.3 | 249.5 | 233.2 | +13.2% | +21.1% | 110.1 ms, 2.17x | no profile |

| Tokens per GPU | 32 shards (ms) | 2 replicas of 16 shards (ms) | 4 replicas of 8 (ms) | Forecast for 2 replicas of 16 (both blocks) | Against forecast |
|---|---|---|---|---|---|
| 4,096 | 120.8 | 127.6 | 136.8 | 132.4 | -3.7% |
| 8,192 | 176.3 | 182.6 | 192.4 | 187.3 | -2.5% |

## Do the references reproduce?

| Tokens per GPU | One node on Dec 24 and 25 (ms) | This cluster's first node (ms) | Difference | 16 shards on Dec 24 and 25 (ms) | This cluster's first two nodes (ms) | Difference |
|---|---|---|---|---|---|---|
| 4,096 | 115.2 | 115.2 | -0.0% | 117.5 | 116.6 | -0.7% |
| 8,192 | 171.9 | 172.3 | +0.2% | 173.9 | 175.0 | +0.7% |
| 16,384 | 309.4 | 310.2 | +0.3% | 312.0 | 315.3 | +1.1% |

## Loss after 400 steps on the same 128 sequences per step

| Layout | Final loss (mean of the last 20 logged steps) | Against 32 shards |
|---|---|---|
| 32 shards | 5.37136 | baseline |
| 4 replicas of 8 shards | 5.40366 | +0.60% |
| 16 shards on two nodes | 5.39947 | +0.52% |

## The 8B on 32 GPUs, one 4,096-token sequence per GPU

| Layout | Same layout on 16 GPUs, Dec 25 (ms) | 32 GPUs (ms) | Frozen forecast | Calibrated | Against frozen | Tokens per second per GPU | MFU | Peak allocated (GiB) | Most exposed GPU in the profile |
|---|---|---|---|---|---|---|---|---|---|
| 32 shards | 516.9 | 518.9 | 512 | 513 | +1.3% | 7,894 | 41.1% | 29.4 | 30.8 ms, 6.0% |
| 4 replicas of 8 shards | 547.2 | 559.8 | 555 | 551 | +0.9% | 7,316 | 38.1% | 37.8 | 45.1 ms, 8.1% |
| 4 shards of 8 tensor-parallel | 692.6 | 692.4 | 693 | 693 | -0.1% | 5,916 | 30.8% | 46.0 | no profile |
| 4 stages of 8 shards, 4 micro-batches | 829.9 | 824.1 | 830 | 830 | -0.7% | 4,970 | 25.9% | 32.6 | no profile |
