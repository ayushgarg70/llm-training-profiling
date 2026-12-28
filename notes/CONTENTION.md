# What hidden communication costs the compute beside it: one node, 8 H100s (generated)

`python -m analysis.contend_report > notes/CONTENTION.md`. Session of Dec 25 on one Together node. Predictions and their scorecard: `notes/PREDICTIONS.md`.

## 1. The benchmark: one block's multiplies, timed with and without something beside them

`bench/contend.py`, no profiler. Each GPU runs a burst of 84 multiplies (the seven linear layers of a decoder block, forward and both gradients, four blocks' worth, on the shapes of a real step, BF16) and a CUDA event between every two gives each multiply's time on the GPU's own clock. The burst runs alone on every GPU at once, on GPU 0 only, beside a train of all-gathers of one block's parameters, of reduce-scatters of its gradients, of plain copies of the same bytes inside the GPU, and on GPU 0 while the other seven all-gather among themselves. A multiply counts as beside a train only if it lies wholly inside it. Every ratio is against the same multiplies in `alone` (all eight GPUs at once, nothing beside): for each of the 84 positions the median over GPUs and repetitions, summed. 12 repetitions kept of 14.

**With a pause.** Every GPU idles 200 ms before each repetition, so every condition starts from the same state (why that matters is below). These are the numbers to quote.

| Shapes | Burst alone (ms) | GPU 0 by itself | GPU 0, neighbours all-gathering | Beside all-gathers | by position, 10th to 90th percentile | Beside reduce-scatters | Beside plain copies | All-gather train, slowed by the burst | Reduce-scatter train | Copy train |
|---|---|---|---|---|---|---|---|---|---|---|
| 1B, 4,096 tokens | 8.04 | 1.006 | 1.002 | 1.58 | 1.26 to 1.98 | 1.63 | 1.71 | 1.19 | 1.12 | 1.33 |
| 1B, 16,384 tokens | 30.57 | 1.007 | 1.006 | 1.25 | 1.13 to 1.97 | 1.35 | 1.18 | 1.29 | 1.22 | 1.38 |
| 8B, 4,096 tokens | 26.94 | 1.009 | 1.008 | 1.38 | 1.26 to 1.99 | 1.39 | 1.82 | 1.18 | 1.13 | 1.36 |

**Short trains, with the pause: does the cost outlast the overlap?** Here every train ends about halfway through the burst, so some multiplies run beside it and some begin after it has ended (multiplies across its end count nowhere).

| Shapes | Train | Positions beside it | Beside, against alone | Positions after it | After, against alone |
|---|---|---|---|---|---|
| 1B, 4,096 tokens | 12 all-gathers | 40 | 1.64 | 45 | 1.011 |
| 1B, 4,096 tokens | 12 reduce-scatters | 65 | 1.63 | 23 | 1.012 |
| 1B, 4,096 tokens | 12 plain copies | 15 | 1.72 | 69 | 1.001 |
| 1B, 16,384 tokens | 40 all-gathers | 62 | 1.24 | 23 | 1.012 |
| 1B, 16,384 tokens | 40 reduce-scatters | 84 | 1.36 | 1 | 1.020 |
| 1B, 16,384 tokens | 40 plain copies | 32 | 1.25 | 52 | 1.001 |
| 8B, 4,096 tokens | 12 all-gathers | 55 | 1.36 | 40 | 1.015 |
| 8B, 4,096 tokens | 12 reduce-scatters | 81 | 1.41 | 4 | 1.016 |
| 8B, 4,096 tokens | 12 plain copies | 11 | 3.30 | 72 | 1.001 |

**Without the pause** (the first two runs of the session and the short trains before the pause was added). The conditions follow each other with no gap.

| Shapes | Run | GPU 0 by itself | GPU 0, neighbours all-gathering | Beside all-gathers | Beside reduce-scatters | Beside plain copies |
|---|---|---|---|---|---|---|
| 1B, 4,096 tokens | run 1 | 1.004 | 1.003 | 1.59 | 1.62 | 1.70 |
| 1B, 4,096 tokens | run 2 | 1.004 | 1.001 | 1.59 | 1.62 | 1.70 |
| 1B, 4,096 tokens | short trains | 1.032 | 1.024 | 1.63 | 1.64 | 1.75 |
| 1B, 16,384 tokens | run 1 | 1.008 | 1.006 | 1.33 | 1.36 | 1.19 |
| 1B, 16,384 tokens | run 2 | 1.008 | 1.006 | 1.31 | 1.36 | 1.19 |
| 1B, 16,384 tokens | short trains | 1.020 | 1.158 | 1.34 | 1.46 | 1.33 |
| 8B, 4,096 tokens | run 1 | 1.009 | 1.009 | 1.44 | 1.40 | 1.83 |
| 8B, 4,096 tokens | run 2 | 1.008 | 1.009 | 1.43 | 1.42 | 1.83 |
| 8B, 4,096 tokens | short trains | 1.020 | 1.144 | 1.42 | 1.52 | 3.42 |

**A GPU is briefly slower right after a burst.** In every repetition GPU 0 runs `alone1` and then, with no gap, `alone`; the other seven GPUs sat idle during `alone1`. So in `alone` GPU 0 is the only GPU that has just worked. Its burst against the other seven's (medians over the kept repetitions):

| Shapes | Run | GPU 0 in `alone` (ms) | Other seven GPUs in `alone`, median (ms) | Ratio | GPU 0 by itself (ms) | GPU 0, neighbours all-gathering (ms) |
|---|---|---|---|---|---|---|
| 1B, 4,096 tokens | no pause | 8.14 | 8.11 | 1.004 | 8.16 | 8.14 |
| 1B, 4,096 tokens | no pause, short trains | 8.23 | 8.11 | 1.015 | 8.40 | 8.32 |
| 1B, 4,096 tokens | 200 ms pause | 8.04 | 8.02 | 1.002 | 8.08 | 8.05 |
| 1B, 4,096 tokens | 200 ms pause, short trains | 8.03 | 8.01 | 1.003 | 8.05 | 8.03 |
| 1B, 16,384 tokens | no pause | 32.84 | 30.63 | 1.072 | 30.96 | 30.80 |
| 1B, 16,384 tokens | no pause, short trains | 33.60 | 30.65 | 1.096 | 31.47 | 35.59 |
| 1B, 16,384 tokens | 200 ms pause | 30.66 | 30.50 | 1.005 | 30.75 | 30.72 |
| 1B, 16,384 tokens | 200 ms pause, short trains | 30.72 | 30.49 | 1.008 | 30.68 | 30.69 |
| 8B, 4,096 tokens | no pause | 28.85 | 26.92 | 1.072 | 27.25 | 27.25 |
| 8B, 4,096 tokens | no pause, short trains | 29.21 | 27.13 | 1.077 | 27.78 | 30.99 |
| 8B, 4,096 tokens | 200 ms pause | 27.10 | 26.87 | 1.008 | 27.17 | 27.15 |
| 8B, 4,096 tokens | 200 ms pause, short trains | 27.08 | 26.88 | 1.007 | 27.13 | 27.13 |

Reading: where bursts last about 30 ms and follow each other without a gap, the GPU that has just worked is 7 to 10% slower than the ones that rested, whatever runs beside it; with 200 ms of idling the difference is 0.5 to 0.8%, and 8 ms bursts barely show it. The cause was not looked for (the node's GPUs report a 700 W power limit). It is why the short trains without a pause show GPU 0 slow by itself and with neighbours communicating: its bursts then follow each other back to back. It does not touch the training runs below, where every GPU works without pause in every configuration.

## 2. Timed training steps, no profiler

The 1B at sequence length 1,024, 60 timed steps after a warm-up process and 20 discarded steps, every process pinned to its own 16 cores. Independent runs are separate one-GPU processes started together (`launch/solo.sh`): no sharding, no process group larger than one, no communication.

| Tokens per GPU | Run | One GPU alone (ms) | Eight independent GPUs, median (ms) | slowest to fastest GPU | GPU 0 among the eight | Eight against one | Eight shards, FSDP (ms) |
|---|---|---|---|---|---|---|---|
| 4,096 | 1 | 137.4 | 137.7 | 137.2 to 138.2 | 138.0 | 1.003 | 115.9 |
| 4,096 | 2 | 136.5 | 138.2 | 137.0 to 138.5 | 138.0 | 1.012 | 115.5 |
| 16,384 | 1 | 328.6 | 326.8 | 323.4 to 331.4 | 328.5 | 0.995 | 311.8 |

Reading: a GPU trains as fast with seven others training beside it as it does alone. Eight GPUs working at once cost nothing by themselves on this node.

## 3. Profiles of twelve steps: each multiply against the same multiply on one GPU alone

A step of the 1B makes the same 243 matrix multiplies in the same order whether one GPU trains alone or eight share the model. So every multiply of an eight-GPU step is compared with the same call's median on one GPU alone (twelve profiled steps each, this machine). "No NCCL beside" means an NCCL kernel overlapped under 20% of the call, "beside" over 80%. Stage 2's node (three profiled steps, `notes/QUESTIONS.md`) is repeated in the last row.

| Profile | One GPU alone: multiplies per step (ms) | This profile (ms, median of GPUs) | lowest to highest GPU | of it beside NCCL (ms) | Calls with no NCCL beside, against one GPU alone (positions) | Calls beside NCCL, against one GPU alone (positions) | Same call beside against not beside, inside the run (positions) |
|---|---|---|---|---|---|---|---|
| This node, 4,096 tokens: eight independent GPUs | 37.3 | 37.1 | 36.8 to 37.8 | 0.0 | 0.994 (243) | — (0) | — (0) |
| This node, 4,096 tokens: eight shards | 37.3 | 46.7 | 45.5 to 48.4 | 23.9 | 1.019 (195) | 1.587 (185) | 1.560 (137) |
| This node, 16,384 tokens: eight shards | 155.1 | 170.8 | 170.2 to 171.8 | 47.3 | 1.028 (221) | 1.342 (108) | 1.261 (86) |
| Stage 2's node, 4,096 tokens: eight shards | 38.1 | 46.7 | 45.7 to 48.4 | 22.0 | 1.013 (181) | 1.517 (112) | 1.453 (51) |

**What hiding costs per step.** The eight-shard step's extra multiply time over one GPU alone, where it sits, and how it compares with the communication that was hidden (NCCL time during which the GPU also computed, from the breakdown).

| Profile | Profiled step (ms) | Exposed communication (ms) | Hidden communication (ms) | Extra multiply time (ms) | in calls with no NCCL beside / partly / beside | Extra as a share of the hidden time | as a share of the step |
|---|---|---|---|---|---|---|---|
| This node, 4,096 tokens: eight shards | 137.7 | 29.3 | 38.7 | 9.4 | +0.4 / +1.4 / +7.7 | 24% | 6.8% |
| This node, 16,384 tokens: eight shards | 311.3 | 11.0 | 72.1 | 15.7 | +2.5 / +2.9 / +9.7 | 22% | 5.0% |
| Stage 2's node, 4,096 tokens: eight shards | 123.1 | 21.0 | 34.2 | 8.5 | +0.2 / +1.4 / +6.4 | 25% | 6.9% |

Reading: multiplies with nothing beside them cost about the same in an eight-GPU step as on one GPU alone (1.019 and 1.028 times on this node), and so do all multiplies of eight independent GPUs. Multiplies beside NCCL take 1.59 and 1.34 times as long at 4,096 and 16,384 tokens per GPU, as in the benchmark. Most of the extra sits in the calls that had communication beside them. Only the multiplies are compared: the one-GPU step orders its other kernels differently, so attention, normalisation and the rest have no call-by-call counterpart, and the cost given here is a lower bound on what hiding costs the step.

