# Experiment reference tables

The tables preserve the model assumptions, controls and intermediate comparisons in the lab report. Times are in milliseconds unless stated. The rate and bus-bandwidth measurements use the same units as their linked experiment notes. A forecast records the model available at the time.

These are transcribed reference tables. The measured timings, memory and final losses can be checked against [the run table](../data/runs.csv). The calibration, model estimates and profile comparisons link to their respective sources. The batch-six allocation failure and per-process warning counts are aggregates from the original diagnostic logs. The individual logs are excluded. The early forecasts and initial readings retain their original precision.

## Setup

[Data manifest](../data_prep/manifest_2files.json) and [software environment](../data/environment/s1-base.txt).

| Component | Configuration |
| --- | --- |
| Models | Llama-3 1B (1,235,814,400 parameters; input embedding tied to the output head) and 8B (8,030,261,248) |
| Framework | TorchTitan **v0.3.0**, PyTorch 2.14.0, torchao 0.18.0 |
| FP8 configuration | TorchTitan v0.3.0 with torchao 0.18.0 for the H100 rowwise tests. The results are specific to these versions and do not establish behavior in v0.4.0. |
| Data | FineWeb-Edu `sample/10BT`, 2 of 14 files: 1,455,000 documents, 1,463,878,932 tokens (Llama 3.1 tokenizer, BOS + text + EOS per document), cut into fixed-length sequences |
| Hardware | H100 SXM 80 GB; 8 per node, NVLink inside a node, one 400 Gb/s InfiniBand card per GPU between nodes |

## Compute assumptions

From [the model calculation](../analysis/predict.py). The 40% rate is illustrative.

| Model | Sequence | F per token | Attention's share | Tokens/s/GPU at 40% MFU | Model state |
| --- | --- | --- | --- | --- | --- |
| 1B | 1,024 | 7.82 G | 5% | 50,604 | 19.8 GB |
| 1B | 4,096 | 9.03 G | 18% | 43,831 | 19.8 GB |
| 8B | 1,024 | 46.64 G | 3% | 8,482 | 128.5 GB |
| 8B | 4,096 | 51.47 G | 13% | 7,686 | 128.5 GB |

## Activation storage

Saved tensors for one 1B block. See [the memory model](../analysis/memory.py).

| Kept for backward | Bytes/token/layer | Share of a layer |
| --- | --- | --- |
| FFN hidden activations (4 tensors of the hidden size, BF16) | 65,536 | 56.0% |
| Attention RMSNorm (2 tensors, **FP32**) | 16,388 | 14.0% |
| FFN RMSNorm (2 tensors, **FP32**) | 16,388 | 14.0% |
| Attention's q, k, v | 6,272 | 5.4% |
| Inputs of the three projections (q/k/v, output, FFN) | 12,288 | 10.5% |
| Rotary frequencies | 256 | 0.2% |

## Projected peak memory

Initial estimate at sequence length 4,096 including 1.0 GiB for a working copy. Five sequences subsequently fit.

| Micro-batch | Model state | Kept for backward | Loss temporaries (estimate) | Total |
| --- | --- | --- | --- | --- |
| 1 | 18.4 | 9.2 | 3.9 | 32.5 GiB |
| 2 | 18.4 | 18.4 | 7.8 | 45.6 GiB |
| 4 | 18.4 | 36.7 | 15.7 | 71.8 GiB |
| 5 |  |  |  | 84.9 GiB (does not fit) |

## Equal compute and transfer time

The 32-GPU calculation at 40% MFU. Entries are tokens per GPU for assumed bus bandwidths.

| Model | Sequence | 50 GB/s | 100 GB/s | 200 GB/s | 320 GB/s | 400 GB/s |
| --- | --- | --- | --- | --- | --- | --- |
| 1B | 1,024 | 9,693 | 4,847 | 2,423 | 1,515 | 1,212 |
| 1B | 4,096 | 8,396 | 4,198 | 2,099 | 1,312 | 1,049 |
| 8B | 1,024 | 10,557 | 5,279 | 2,639 | 1,650 | 1,320 |
| 8B | 4,096 | 9,566 | 4,783 | 2,392 | 1,495 | 1,196 |

## Experiment register

The first eight test groups. T8, T9 and T10 were added after the main sweeps.

| Test | What | Status |
| --- | --- | --- |
| T0 | Single-GPU compute, copy and loader rates, then collective bandwidth inside and across nodes | T0a, T0b and T0c (two nodes, 8, 4, 2 and 1 cards) measured |
| T1 | 1B on one GPU, every optimization off | Baselines complete for batches 4 and 5 |
| T2 | Attention, fused AdamW, CUDA graphs, compilation, FP8 and micro-batch size | Five profiles, batch sweep and four backend timings complete. Loss checked on the FlexAttention ladder |
| T3 | One node, 8 GPUs | Complete: seven token counts profiled, three-run timings for seven configurations, four matched loss runs |
| T4 | 8 → 16 → 32 GPUs; exposed communication vs tokens per GPU; bandwidth sweep | Two-node part measured: 40 planned runs and 27 profiles unpinned, then 20 runs and 5 profiles with pinned CPU cores, plus same-machine one-GPU and one-node baselines. Four nodes measured on Dec 25: 37 runs and 13 profiles on 32 GPUs (`notes/WIDE.md`) |
| T5 | 8B on 16 GPUs with FSDP, HSDP and tensor parallelism | measured Dec 25, see [LAYOUTS.md](LAYOUTS.md) |
| T6 | Sequence length | measured Dec 25, see [LAYOUTS.md](LAYOUTS.md) |
| T7 | Pipeline idle time across different stage counts and micro-batch counts | measured Dec 25, see [LAYOUTS.md](LAYOUTS.md) |

## CPU placement

[Node and cluster controls](CLUSTER.md) at sequence length 1,024 except at 512 tokens. Entries list step times for each run.

| Tokens per GPU | One node, Stage 2 | One node, Dec 24, unpinned | One node, Dec 24, pinned | 16 GPUs, Dec 24, unpinned | 16 GPUs, Dec 24, pinned |
| --- | --- | --- | --- | --- | --- |
| 512 | 82.0 | 135.6, 137.0, 138.2 | 92.1 | 138.5 | 92.8 |
| 1,024 | 80.7 | 93.9, 139.8 | 92.5 | 139.0 | 100.9 |
| 2,048 | 84.6 | 93.7 | 93.1 | 138.8 | 102.6 |
| 4,096 | 111.1 | 137.7, 140.5, 142.9 | 115.2, 115.4 | 136.0, 138.9, 142.7 | 118.8 |
| 8,192 | 171.9 | 184.4 | 171.9 | 184.2, 186.2, 186.1 | 174.0 |
| 16,384 | 309.8 | 310.6 | 309.6 | 313.3 | 311.8 |

## 16 GPU layouts

[8B measurements](LAYOUTS.md) at 65,536 tokens per update. Exposure is a mean across ranks.

| Layout | Step (ms) | Forecast | Throughput against 16 shards | Communication not hidden (ms) |
| --- | --- | --- | --- | --- |
| 16 shards | 517 | 566 | 1.00 | 21 |
| 2 replicas of 8 shards | 547 | 639 | 0.94 | 31 |
| 8 shards × 2-way tensor parallel | 559 | 564 | 0.93 | 80 |
| 4 shards × 4-way tensor parallel | 616 | 588 | 0.84 | 122 |
| 2 shards × 8-way tensor parallel | 693 | 668 | 0.75 | 205 |

## Weak scaling

[1B measurements](WIDE.md) at eight network adapters per node. The last two columns are ratios of step durations.

| Tokens per GPU | One node, 8 shards | Two nodes, 16 shards | Four nodes, 32 shards | 32 over 16 | Forecast of that |
| --- | --- | --- | --- | --- | --- |
| 4,096 | 115.2 ms | 116.6 ms | 120.8 ms | 1.035 | 1.13 |
| 8,192 | 172.3 ms | 175.0 ms | 176.3 ms | 1.007 | 1.04 |
| 16,384 | 310.2 ms | 315.3 ms | 316.9 ms | 1.005 | 1.01 |

## Dec 22 · Capacity limits

The following observations summarize allocator diagnostics from the capacity sweep and its timing repeats. The six-sequence test stopped during warm-up before a timed row could be recorded. The counts refer to mapping warnings across a process. Allocator retries in the [memory probes](../data/memory) are measured per step in a separate diagnostic.

| Test | Measurement | Result |
|---|---|---|
| t1-base-flex-b4-r1 through r3 | Mapping warnings per timing process | 0, 0, 0 |
| t1-base-flex-b5-r1 through r3 | Mapping warnings per timing process | 158, 158, 158 |
| t1-mem-b6 | Allocation requested at failure | 11.74 GiB, with 11.29 GiB free |

## Dec 23 · Additional T3 controls

[Single-node run and profile summaries](NODE.md).

| Run | Prediction (09:19 UTC) | Measured |
| --- | --- | --- |
| One-GPU control, 4,096 tokens, timed step | 129.0 to 137.0 ms | 133.177 ms (Stage 1 node: 132.974) |
| Same, profiled optimizer time | 31.6 to 35.6 ms | 33.62 ms |
| Midpoint 12,288, most exposed rank | 4.3% to 5.1%, expected 4.7% | 4.91% |
| Midpoint 12,288, least-exposed sum | 7.6 to 9.6 ms | 8.73 ms |

## Dec 23 · First InfiniBand calibration

Bus bandwidth in GB/s at 512 MiB and 1 GiB. [Initial measurements](../data/ib_proving).

| Cards per node | All-gather | Reduce-scatter | All-reduce | All-reduce, one GPU per node |
| --- | --- | --- | --- | --- |
| 8 | 309.0 / 314.4 | 315.2 / 323.1 | 417.5 / 441.1 | 43.8 |
| 4 | 194.9 / 195.6 | 194.3 / 195.4 | 271.6 / 293.8 | not planned |
| 2 | 98.2 / 98.3 | 98.2 / 97.9 | 157.0 / 162.6 | not planned |
| 1 | 49.2 / 49.2 | not measured | 83.2 / 84.8 | not measured |

## Dec 24 · Second InfiniBand calibration

Bus bandwidth in GB/s at 512 MiB and 1 GiB. [Training cluster measurements](../data/ib).

| Cards per node | All-gather | Reduce-scatter | All-reduce | All-reduce, one GPU per node |
| --- | --- | --- | --- | --- |
| 8 | 308.1 / 313.6 | 317.0 / 324.1 | 422.7 / 438.3 | 44.0 / 44.1 |
| 4 | 190.8 / 186.2 | 190.3 / 192.0 | 279.6 / 296.3 | not measured |
| 2 | 96.5 / 95.8 | 96.4 / 96.0 | 155.0 / 160.5 | not measured |
| 1 | 48.1 / 48.2 | 47.9 / 48.1 | 82.6 / 84.3 | 15.5 / 15.4 |

## Dec 24 · Comparing the local control

Eight GPUs, 4,096 tokens per GPU. One node in each environment, before CPU pinning.

| Interval (ms) | Single-node reference | One node of two-node cluster |
| --- | --- | --- |
| Profiled step | 123.07 | 136.63 |
| matmul, rank 0 | 46.0 | 43.6 |
| other kernels, rank 0 | 35.7 | 35.9 |
| Sum of shortest observed collective durations | 38.09 | 39.04 |
| First gather / last scatter, exposure minima | 2.56 / 5.17 | 2.55 / 5.16 |
| NCCL kernel time, median rank | 55.20 | 64.09 |
| Exposed, least to most exposed rank | 14.36 to 25.75 | 16.68 to 35.41 |
| Idle, per rank | 5.6 to 18.6 | 9.2 to 30.9 |

## Dec 25 · Layout and pipeline timings

| Run | Step ms (p10 to p90) | Forecast ms | Tokens/s per GPU | Of 16 shards | MFU | Reserved GiB |
|---|---|---|---|---|---|---|
| s5-fsdp-n2g16-c8-8b-s4096-t4096-r1 | 516.6 (512.9 to 519.7) | 566 | 7,928 | 1.000 | 41.3% | 36.0 |
| s5-hsdp-n2g16-c8-8b-s4096-t4096-r1 | 547.4 (543.5 to 549.7) | 639 | 7,482 | 0.944 | 38.9% | 43.6 |
| s5-tp8-n2g16-c8-8b-s4096-t4096-r1 | 692.8 (690.9 to 694.2) | 668 | 5,913 | 0.746 | 30.8% | 52.6 |
| s5-tp4-n2g16-c8-8b-s4096-t4096-r1 | 616.1 (614.2 to 618.0) | 588 | 6,649 | 0.839 | 34.6% | 44.4 |
| s5-tp2-n2g16-c8-8b-s4096-t4096-r1 | 559.3 (555.3 to 560.3) | 564 | 7,323 | 0.924 | 38.1% | 40.8 |
| s5-pp2m2-n2g16-c8-8b-s4096-t4096-r1 | 740.0 (735.7 to 742.9) | 836 | 5,535 | 0.698 | 28.8% | 43.9 |
| s5-pp2m4-n2g16-c8-8b-s4096-t8192-r1 | 1210.7 (1200.0 to 1217.2) | 1377 | 6,766 | 0.853 | 35.2% | 46.0 |
| s5-pp4m4-n2g16-c8-8b-s4096-t4096-r1 | 830.2 (825.3 to 833.8) | 996 | 4,934 | 0.622 | 25.7% | 40.5 |
| s5-pp2m8-n2g16-c8-8b-s4096-t16384-r1 | 2154.5 (2142.8 to 2160.6) | 2459 | 7,604 | 0.959 | 39.6% | 47.7 |
| s5-pp4m8-n2g16-c8-8b-s4096-t8192-r1 | 1320.0 (1308.4 to 1326.5) | 1566 | 6,206 | 0.783 | 32.3% | 42.3 |

## Dec 25 · Loss, capacity and sequence controls

| Run | Step ms (p10 to p90) | Tokens/s per GPU | MFU | Reserved GiB | Allocated GiB | Final loss |
|---|---|---|---|---|---|---|
| s5-fsdp-n2g16-c8-8b-s4096-t4096-loss | 519.7 (516.2 to 522.4) | 7,882 | 41.0% | 36.0 | 32.2 | 5.43565 |
| s5-hsdp-n2g16-c8-8b-s4096-t4096-loss | 549.8 (547.5 to 552.2) | 7,450 | 38.8% | 43.6 | 37.8 | 5.3682 (parity False) |
| s5-tp8-n2g16-c8-8b-s4096-t4096-loss | 693.6 (692.7 to 694.5) | 5,906 | 30.7% | 52.6 | 48.8 | 5.49649 (parity False) |
| s5-pp2m2-n2g16-c8-8b-s4096-t4096-loss | 742.3 (739.3 to 745.0) | 5,518 | 28.7% | 43.9 | 39.5 | 5.43819 (parity True) |
| s5-fsdp-n2g16-c1-8b-s4096-t4096-r1 | 1,301.8 (1,300.4 to 1,331.1) | 3,146 | 16.4% | 36.0 | 32.2 |  |
| s5-fsdp-n2g16-c8-8b-s4096-t8192-r1 | 881.1 (877.1 to 885.9) | 9,297 | 48.4% | 65.5 | 58.7 |  |
| s5-node-n1g8-c8-baseline-s1024-t16384-r1 | 309.6 (306.7 to 312.3) | 52,920 | 41.8% | 55.0 | 48.0 |  |
| s5-node-n1g8-c8-baseline-s4096-t16384-r1 | 347.4 (344.3 to 348.9) | 47,160 | 43.0% | 55.0 | 48.0 |  |
| s5-node-n1g8-c8-baseline-s16384-t16384-r1 | 486.4 (481.3 to 489.1) | 33,686 | 47.2% | 55.1 | 48.0 |  |
| s5-node-n1g8-c8-baseline-s2048-t16384-r1 | 322.4 (320.1 to 325.2) | 50,813 | 42.2% | 55.0 | 48.0 |  |
| s5-node-n1g8-c8-baseline-s8192-t16384-r1 | 394.1 (390.8 to 396.1) | 41,575 | 44.7% | 55.0 | 48.0 |  |
| s5-node-n1g8-c8-fullac-s16384-t16384-r1 | 603.8 (596.8 to 606.5) | 27,133 | 38.0% | 33.4 | 26.4 |  |
| s5-node-n1g8-c8-fullac-s32768-t32768-r1 | 1,603.8 (1,593.6 to 1,609.0) | 20,431 | 41.9% | 62.0 | 51.1 |  |

## Dec 25 · Pinned two-node repeats and bandwidth controls

| Run | Step ms (p10 to p90) | Tokens/s per GPU | Dec 24 first run, ms | Change |
|---|---|---|---|---|
| s3p-fsdp-n2g16-c8-baseline-s1024-t4096-r2 | 116.3 (115.8 to 118.4) | 35,218 | 118.8 | -2.1% |
| s3p-fsdp-n2g16-c8-baseline-s1024-t8192-r2 | 173.8 (172.5 to 175.2) | 47,122 | 174.0 | -0.1% |
| s3p-fsdp-n2g16-c8-baseline-s1024-t16384-r2 | 312.2 (308.9 to 313.8) | 52,483 | 311.8 | +0.1% |
| s3p-fsdp-n2g16-c8-baseline-s1024-t1024-r2 | 91.2 (89.7 to 98.8) | 11,230 | 100.9 | -9.6% |
| s3p-fsdp-n2g16-c8-baseline-s1024-t2048-r2 | 91.5 (90.2 to 106.2) | 22,392 | 102.6 | -10.8% |
| s3p-fsdp-n2g16-c8-baseline-s512-t512-r2 | 91.2 (90.1 to 94.0) | 5,611 | 92.8 | -1.7% |
| s3p-node-n1g8-c8-baseline-s1024-t4096-r2 | 114.5 (114.0 to 116.4) | 35,771 | 115.4 | -0.8% |
| s3p-node-n1g8-c8-baseline-s1024-t8192-r2 | 172.0 (170.3 to 174.2) | 47,631 | 171.9 | +0.1% |
| s3p-node-n1g8-c8-baseline-s1024-t16384-r2 | 309.3 (306.6 to 311.0) | 52,977 | 309.6 | -0.1% |
| s3p-hsdp-n2g16-c8-baseline-s1024-t16384-r1 | 320.1 (318.5 to 321.6) | 51,176 |  | |
| s3p-hsdp-n2g16-c8-baseline-s1024-t1024-r1 | 106.1 (105.2 to 108.6) | 9,649 |  | |
| s3p-hsdp-n2g16-c8-baseline-s1024-t4096-r2 | 130.1 (129.3 to 131.9) | 31,474 | 130.1 | +0.1% |
| s3p-hsdp-n2g16-c8-baseline-s1024-t8192-r2 | 185.3 (184.3 to 186.6) | 44,201 | 185.3 | +0.0% |
| s3p-hsdp-n2g16-c1-baseline-s1024-t4096-r1 | 194.6 (193.4 to 195.8) | 21,051 |  | |
| s3p-hsdp-n2g16-c1-baseline-s1024-t8192-r1 | 222.7 (221.3 to 225.2) | 36,780 |  | |
| s3p-hsdp-n2g16-c1-baseline-s1024-t16384-r1 | 357.1 (355.1 to 358.2) | 45,886 |  | |
| s3p-fsdp-n2g16-c4-baseline-s1024-t16384-r1 | 316.9 (315.4 to 318.7) | 51,704 |  | |
| s3p-fsdp-n2g16-c2-baseline-s1024-t16384-r1 | 332.4 (330.2 to 334.6) | 49,284 |  | |

## Dec 25 · Initial weights and final loss

| Loss run | Final loss | Against the 16-shard baseline |
|---|---|---|
| s5-fsdp-n2g16-c8-8b-s4096-t4096-loss | 5.43565 | +0.00% |
| s5-hsdp-n2g16-c8-8b-s4096-t4096-loss | 5.3682 | -1.24% |
| s5-tp8-n2g16-c8-8b-s4096-t4096-loss | 5.49649 | +1.12% |
| s5-pp2m2-n2g16-c8-8b-s4096-t4096-loss | 5.43819 | +0.05% |
| s5-fsdp-n2g16-c8-8b-s4096-t4096-again-loss | 5.43565 | +0.00% |
| s5-fsdp-n2g16-c8-8b-s4096-t4096-init1-loss | 5.60443 | +3.11% |
| s5-fsdp-n2g16-c8-8b-s4096-t4096-init2-loss | 5.49247 | +1.05% |
| s5-pp4m4-n2g16-c8-8b-s4096-t4096-loss | 5.54622 | +2.03% |

## Dec 25 · Same-cluster repeats

| Run | Step ms | First run ms | Change |
|---|---|---|---|
| s5-pp2m2-n2g16-c8-8b-s4096-t4096-r2 | 739.1 | 740.0 | -0.12% |
| s5-pp2m4-n2g16-c8-8b-s4096-t8192-r2 | 1210.2 | 1210.7 | -0.04% |
| s5-pp4m4-n2g16-c8-8b-s4096-t4096-r2 | 829.6 | 830.2 | -0.07% |
| s5-fsdp-n2g16-c8-8b-s4096-t4096-r2 | 517.2 | 516.6 | +0.12% |
| s5-hsdp-n2g16-c8-8b-s4096-t4096-r2 | 547.0 | 547.4 | -0.08% |
| s5-tp8-n2g16-c8-8b-s4096-t4096-r2 | 692.5 | 692.8 | -0.04% |
| s5-tp4-n2g16-c8-8b-s4096-t4096-r2 | 615.9 | 616.1 | -0.04% |
| s5-tp2-n2g16-c8-8b-s4096-t4096-r2 | 557.9 | 559.3 | -0.26% |

## Dec 25 · Matrix work and NCCL overlap

1B at 4,096 tokens per GPU. Per-step totals from the original profiles.

| Profile | Matrix multiplies per step (ms) | NCCL beside compute (ms) | Against one GPU alone |
| --- | --- | --- | --- |
| One GPU alone (`s2-replicate-g1-…`) | 38.1 | 0 | 1.00 |
| 8 GPUs, never reshard | 43.8 | 21.6 | 1.15 |
| 8 GPUs, replicated | 45.2 | 30.1 | 1.19 |
| 8 GPUs, FSDP | 45.6 | 34.2 | 1.20 |
| 8 GPUs, FSDP, compiled | 46.5 | 33.2 | 1.22 |

## Dec 25 · Matched matrix calls

Each ratio compares matched call positions with one GPU. Values in parentheses are the number of positions. [Methods and further controls](CONTENTION.md).

| Eight-GPU profile, 4,096 tokens per GPU | Multiplies per step (ms) | Calls with no NCCL beside, against one GPU alone | Calls beside NCCL, against one GPU alone | Extra ms per step: no NCCL / partly / beside |
| --- | --- | --- | --- | --- |
| 8 shards (FSDP) | 46.7 | 1.013 (181 positions) | 1.52 (112 positions) | +0.2 / +1.4 / +6.4 |
| 8 shards, never resharded | 44.3 | 1.013 (191) | 1.52 (98) | +0.2 / +1.1 / +4.9 |
| 8 replicas | 45.2 | 0.995 (179) | 1.59 (93) | -0.1 / +0.6 / +6.8 |

## Dec 28 · FP8 layer subsets

[T9 controls](FP8_CONTROLS.md) relative to compiled BF16.

| Recipe | FP8 layers | Step | Against compiled BF16 | Peak memory, GiB |
| --- | --- | --- | --- | --- |
| compiled BF16, the compiler setting on | 0 | 306.1 | +0.5 | 47.03 |
| FP8 on the 48 layers the filter leaves out | 48 | 309.8 | +4.2 | 42.03 |
| FP8 on the 80 block layers (no head) | 80 | 319.8 | +14.3 | 41.03 |
| FP8 on the head alone | 1 | 366.3 | +60.8 | 63.00 |
| FP8 on the 33 layers the filter keeps | 33 | 385.7 | +80.2 | 62.00 |
| FP8 on all 81 | 81 | 381.3 | +75.7 | 57.00 |

## Dec 28 · Head compilation

[T10 controls](FP8_HEAD.md). Median of three run medians.

| Recipe | ms | GiB |
| --- | --- | --- |
| Compiled BF16 (`s8-compile`) | 307.974 | 47.03 |
| FP8 on the head alone, head not compiled (`s8-fp8-head`) | 368.325 | 63.00 |
| BF16, head compiled (`s8-compile-chead`) | 308.787 | 47.03 |
| FP8 on the head alone, head compiled (`s8-fp8-head-chead`) | 300.412 | 47.00 |
| FP8 on all 81, head compiled (`s8-fp8-chead`) | 316.141 | 41.00 |
| Nothing compiled, BF16 (`s8-fused`) | 343.744 | 61.04 |
| Nothing compiled, FP8 on the 80 block layers (`s8-fp8-blocks-eager`) | 715.156 | 61.04 |
