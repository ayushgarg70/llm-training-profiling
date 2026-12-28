# Open questions, answered from the traces and timings on disk (generated)

`python -m analysis.open_questions > questions-local.md`. No new run was made for any of this.

## 1. Where the extra collective time among 32 GPUs went

Timed alone, a step's collectives take 1.32 times as long among 32 GPUs as among 16 on the same machines, and the forecast assumed exposed communication would grow by that factor. Profiles of 16 shards and 32 shards follow: with 8 cards both are from the four-node cluster (16 shards on its first two nodes); with one card the 16-shard profile is from the two-node cluster of the morning of Dec 25. "Floor" adds up, collective by collective, the shortest duration on any GPU: the closest view of the transfer itself. "Overlapped" is NCCL kernel time with a compute kernel running beside it, "exposed" without one. "Least-exposed sum" takes, for each collective, the smallest exposed part on any GPU, which leaves out time spent waiting for a GPU that is behind.

| Cards per node | Tokens per GPU | Layout | Floor of all collectives (ms) | Overlapped, mean over GPUs (ms) | Exposed, mean over GPUs (ms) | Exposed, least-exposed sum (ms) | of which first gather + last scatter (ms) | Matrix multiplies (ms) | Profiled step (ms) |
|---|---|---|---|---|---|---|---|---|---|
| 8 | 4,096 | 16 shards | 55.3 | 55.0 | 39.4 | 19.7 | 9.7 | 49.4 | 139.9 |
| 8 | 4,096 | 32 shards | 64.2 | 67.9 | 38.5 | 22.8 | 9.3 | 51.9 | 137.2 |
| 8 | 8,192 | 16 shards | 58.1 | 68.7 | 17.8 | 11.3 | 9.2 | 88.9 | 181.9 |
| 8 | 8,192 | 32 shards | 71.5 | 98.2 | 22.6 | 14.1 | 9.4 | 93.8 | 188.8 |
| 8 | 16,384 | 16 shards | 66.2 | 107.6 | 14.7 | 10.8 | 9.3 | 175.5 | 316.6 |
| 8 | 16,384 | 32 shards | 82.7 | 135.1 | 16.0 | 11.5 | 9.6 | 178.9 | 319.0 |
| 1 | 8,192 | 16 shards | 235.2 | 138.8 | 101.5 | 98.2 | 60.6 | 88.0 | 261.4 |
| 1 | 8,192 | 32 shards | 241.5 | 140.8 | 110.0 | 103.5 | 62.4 | 88.6 | 268.7 |
| 1 | 16,384 | 16 shards | 229.2 | 187.2 | 71.6 | 69.1 | 61.5 | 171.2 | 368.4 |
| 1 | 16,384 | 32 shards | 237.7 | 205.5 | 76.2 | 70.2 | 62.4 | 172.7 | 371.7 |

Reading: with 8 cards the transfers take 8.9 to 16.5 ms longer per step among 32 GPUs, and the time NCCL runs beside compute grows by 12.8 to 29.6 ms: the added time went behind compute. Exposed time with waiting left out moved by +0.8 to +3.0 ms. From 8,192 tokens up, 81% to 87% of that exposed time on 16 GPUs is two collectives, the first gather and the last scatter of the step (the embedding table), and among 32 GPUs those two take 0.96 to 1.03 times what they take among 16 (1.02 to 1.03 times with one card). They are the largest messages of the step, so bandwidth sets their duration, and the bandwidth-bound part of a ring grows by (31/32) / (15/16) = 1.03 from 16 to 32 GPUs. What does get slower with more GPUs is the fixed cost per collective, which dominates the small per-layer messages, and those run beside compute. The forecast took one factor for all collectives together (1.32, mostly the small ones' fixed cost) and applied it to exposed time, which is mostly the two large ones. Taking cards away slows every message by the same factor, the two large ones included, which is why the rule fitted there.

## 2. Why profiles of the same layout disagree between clusters

16 shards on two nodes, pinned, profiled on the Dec 24 cluster and on the first two nodes of the four-node cluster, next to 32 shards on the latter. "Idle" is time in the step with no kernel at all on that GPU.

| Tokens per GPU | Profile | Profiled step (ms) | Exposed: least exposed GPU | Median GPU | Most exposed GPU | Idle: median GPU | Idle: the GPU that idles most |
|---|---|---|---|---|---|---|---|
| 4,096 | 16 shards, Dec 24 cluster | 150.9 | 29.7 | 50.4 | 52.3 | 4.2 | 37.4 |
| 4,096 | 16 shards, four-node cluster | 139.9 | 30.1 | 40.9 | 42.4 | 6.6 | 18.7 |
| 4,096 | 32 shards, four-node cluster | 137.2 | 29.5 | 39.0 | 40.0 | 4.6 | 18.1 |
| 8,192 | 16 shards, Dec 24 cluster | 191.0 | 19.5 | 26.6 | 27.3 | 6.2 | 16.4 |
| 8,192 | 16 shards, four-node cluster | 181.9 | 15.8 | 17.9 | 19.1 | 6.9 | 9.8 |
| 8,192 | 32 shards, four-node cluster | 188.8 | 15.8 | 22.9 | 24.2 | 5.5 | 15.8 |
| 16,384 | 16 shards, Dec 24 cluster | 311.5 | 12.2 | 13.2 | 14.5 | 6.0 | 6.8 |
| 16,384 | 16 shards, four-node cluster | 316.6 | 12.2 | 15.0 | 16.1 | 5.9 | 6.5 |
| 16,384 | 32 shards, four-node cluster | 319.0 | 12.8 | 16.1 | 18.1 | 5.6 | 6.3 |

Reading: the GPU that idles most is the one whose process fell behind; the others wait for it inside NCCL kernels, and the breakdown counts that waiting as exposed communication. How far one process falls behind differs from profile to profile, and it was furthest behind in the Dec 24 profiles. The least exposed GPU is the one that waits least, and its exposure is the same on both clusters and for both GPU counts at 4,096 and 16,384 tokens. So the control that "failed" on Dec 25 was comparing how unlucky two profiles were, not two clusters. This limit was written down on Dec 24 (REPORT.md: below 16,384 tokens the profiles cannot be read as communication cost) and the 32-GPU forecast used those profiles anyway. The exposure figure to quote below 16,384 tokens is the least-exposed one.

## 3. The two levels of the step at small token counts

Every pinned timed run of the 1B at 2,048 tokens per GPU or fewer, 8 cards. Shares are of the 60 retained steps on rank 0: below 96 ms, 96 to 112 ms, and above.

| Run | GPUs | Median step (ms) | Steps below 96 ms | 96 to 112 ms | Above 112 ms | Longest wait for data (ms) |
|---|---|---|---|---|---|---|
| s3p-fsdp-n2g16-c8-baseline-s512-t512-r1 | 16 | 92.8 | 77% | 15% | 8% | 0.8 |
| s3p-fsdp-n2g16-c8-baseline-s512-t512-r2 | 16 | 91.2 | 98% | 2% | 0% | 0.8 |
| s4-fsdp-n4g32-c8-baseline-s512-t512-r1 | 32 | 103.0 | 0% | 98% | 2% | 0.8 |
| s4-fsdp-n4g32-c8-baseline-s512-t512-r2 | 32 | 103.2 | 0% | 93% | 7% | 0.8 |
| s3p-fsdp-n2g16-c8-baseline-s1024-t1024-r1 | 16 | 100.9 | 0% | 92% | 8% | 0.9 |
| s3p-fsdp-n2g16-c8-baseline-s1024-t1024-r2 | 16 | 91.2 | 83% | 8% | 8% | 0.8 |
| s3p-hsdp-n2g16-c8-baseline-s1024-t1024-r1 | 16 | 106.1 | 0% | 98% | 2% | 0.7 |
| s4-fsdp-n4g32-c8-baseline-s1024-t1024-r1 | 32 | 90.7 | 95% | 3% | 2% | 0.8 |
| s4-fsdp-n4g32-c8-baseline-s1024-t1024-r2 | 32 | 98.6 | 2% | 98% | 0% | 0.8 |
| s3p-node-n1g8-c8-baseline-s1024-t2048-r1 | 8 | 93.1 | 93% | 7% | 0% | 0.8 |
| s3p-fsdp-n2g16-c8-baseline-s1024-t2048-r1 | 16 | 102.6 | 0% | 92% | 8% | 0.9 |
| s3p-fsdp-n2g16-c8-baseline-s1024-t2048-r2 | 16 | 91.5 | 83% | 8% | 8% | 0.7 |
| s4-fsdp-n4g32-c8-baseline-s1024-t2048-r1 | 32 | 104.1 | 45% | 53% | 2% | 0.6 |
| s4-fsdp-n4g32-c8-baseline-s1024-t2048-r2 | 32 | 104.0 | 15% | 70% | 15% | 0.8 |

Reading: where the GPU is not the limit the step sits on one of two levels, one a little above 90 ms and one near 100 ms, and a run mostly keeps the level it starts on; a few switch. Both levels appear on one node, on 16 GPUs and on 32, and on every cluster, so the 10% difference between the two 16-GPU clusters at these sizes and the gap between the two 32-GPU runs at 1,024 tokens are the same thing, not a property of a cluster or of the GPU count. The steps above 112 ms come in bursts of consecutive steps. The data loader is not the cause (it never waits a millisecond). What sets the level is not visible in timing files: it needs a profile of both states.

## 4. Why pipelines beat the bubble formula: the unpipelined step's compute is slower

The 8B, one 4,096-token sequence per GPU. GPU work for one sequence through the whole model, by kind of kernel. For a pipeline it is the sum over stages of a stage's work per micro-batch. "Overlapped" is NCCL kernel time that runs beside compute, per sequence.

| Layout | Matrix multiplies (ms) | Attention (ms) | Everything else (ms) | All GPU work (ms) | Overlapped communication (ms) |
|---|---|---|---|---|---|
| 16 shards | 288.5 | 60.5 | 122.8 | 473.2 | 302.4 |
| 2 replicas of 8 shards | 289.6 | 61.3 | 132.2 | 484.8 | 362.5 |
| 32 shards | 294.7 | 62.3 | 120.9 | 479.2 | 366.5 |
| 4 replicas of 8 shards | 292.8 | 61.1 | 132.4 | 488.1 | 386.1 |
| Pipeline, 2 stages, 2 micro-batches | 248.8 | 57.4 | 129.0 | 436.5 | 98.6 |
| Pipeline, 2 stages, 4 micro-batches | 252.6 | 57.9 | 119.0 | 430.6 | 89.5 |
| Pipeline, 2 stages, 8 micro-batches | 256.1 | 58.2 | 114.1 | 429.4 | 89.3 |
| Pipeline, 4 stages, 4 micro-batches | 242.5 | 55.9 | 123.7 | 423.3 | 65.2 |
| Pipeline, 4 stages, 8 micro-batches | 246.4 | 56.6 | 117.7 | 421.7 | 63.0 |

Reading: the same matrix multiplies take 242 to 256 ms in a pipeline and 288 to 295 ms in the sharded layouts. What differs is how long NCCL kernels run beside compute: 63 to 99 ms per sequence in a pipeline, whose stages share weights inside one node, and 302 to 386 ms when 16 or 32 GPUs share them across nodes.

**The same call, with and without communication beside it.** A step makes the same matrix-multiply calls in the same order on every GPU and in every profiled step, so the n-th call is the same operation on the same shapes each time. Whether an NCCL kernel happens to run beside it varies between GPUs and steps. For every call position that was seen at least three times fully beside an NCCL kernel (over 80% of its duration) and at least three times alone (under 20%), the table compares the two medians. Eight GPUs per profile (every second or fourth rank), three steps each.

| Profile | Calls per step | Call positions seen both ways | Those calls alone (ms) | The same calls beside NCCL (ms) | Ratio | Ratio by position, 10th to 90th percentile | Calls that are always beside NCCL (ms per step) |
|---|---|---|---|---|---|---|---|
| 8B, 16 shards | 483 | 76 | 25.7 | 33.3 | 1.30 | 1.20 to 1.46 | 210.4 |
| 8B, 32 shards | 483 | 51 | 16.3 | 22.2 | 1.36 | 1.27 to 1.45 | 242.1 |
| 1B, 16 shards, 16,384 tokens per GPU | 243 | 39 | 23.0 | 29.6 | 1.29 | 1.13 to 1.42 | 63.1 |
| 1B, 32 shards, 16,384 tokens per GPU | 243 | 51 | 25.4 | 32.1 | 1.26 | 1.14 to 1.86 | 88.6 |
| 1B, 8 shards on one node, 16,384 tokens per GPU | 243 | 32 | 10.6 | 13.2 | 1.25 | 1.18 to 1.39 | 33.7 |

Reading: the same multiply takes about 1.3 times as long when a communication kernel shares the GPU with it. So communication that hides behind compute is not free: it does not add its own duration to the step, but it stretches the compute it hides behind. The pipelines were scored against the 16-shard step, which carries that cost in most of its multiplies, and a pipeline stage carries much less of it. That accounts for the direction and roughly the size of the gap in the table above. It is also where part of the 32-GPU step's small extra cost sits: more of its multiplies run beside NCCL. The last column cannot be turned into an exact cost, because the calls that are always beside NCCL were never seen alone.

**Against one GPU alone.** The comparison above stays inside one run. Stage 2's node also has a profile of one GPU training alone, with no communication at all, and its step makes the same multiplies in the same order (the same kernel at all 243 call positions). So every multiply of an eight-GPU step can be compared with the same multiply on one GPU: the ones that had no NCCL kernel beside them (under 20% of their duration) and the ones that were beside one (over 80%). 4,096 tokens per GPU, all eight GPUs, three steps each. One GPU alone: 38.1 ms of multiplies per step.

| Eight-GPU profile | Multiplies per step (ms) | Call positions seen with no NCCL beside | Those, against one GPU alone | By position, 10th to 90th percentile | Call positions seen beside NCCL | Those, against one GPU alone | Extra ms per step in calls with no NCCL beside | in calls partly beside | in calls beside NCCL |
|---|---|---|---|---|---|---|---|---|---|
| 8 shards (FSDP) | 46.7 | 181 | 1.013 | 0.99 to 1.01 | 112 | 1.52 | +0.2 | +1.4 | +6.4 |
| 8 shards, never resharded | 44.3 | 191 | 1.013 | 0.99 to 1.03 | 98 | 1.52 | +0.2 | +1.1 | +4.9 |
| 8 replicas | 45.2 | 179 | 0.995 | 0.99 to 1.00 | 93 | 1.59 | -0.1 | +0.6 | +6.8 |

Reading: a multiply with no communication beside it takes the same time in an eight-GPU step as on one GPU alone, within about 1%. So eight GPUs working at once do not slow each other's multiplies. A multiply with an NCCL kernel beside it takes about 1.5 times as long on this node. The last three columns split the eight-GPU step's extra multiply time over one GPU by where it sits (median over the eight GPUs; each call against the same call's median on one GPU): nearly all of it is in the calls that had communication beside them. That is the per-step price of hiding communication, for the multiplies, at this size on this node. Limits: one GPU alone was profiled at 4,096 tokens only and for three steps, the profiler was on in both, and the other kernels of a step (attention, normalisation, the optimizer) are not in this comparison because the one-GPU step does its bookkeeping differently.

## 5. Attention's kernel time against sequence length

The 1B on one node, 16,384 tokens per GPU cut into sequences of each length (rank 0, three profiled steps). The model has 16 layers, so each kernel runs 16 times a step.

| Kernel | Calls per step | 1,024: µs per call | 2,048 | 4,096 | 8,192 | 16,384 | 16,384 over 1,024 |
|---|---|---|---|---|---|---|---|
| triton_tem_fused_flex_attention_backward | 16 | 878 | 1,506 | 2,657 | 4,916 | 8,911 | 10.2x |
| triton_tem_fused_flex_attention | 16 | 341 | 544 | 989 | 1,813 | 3,339 | 9.8x |
| triton_per_fused_flex_attention_backward | 16 | 48 | 47 | 48 | 48 | 44 | 0.9x |

Reading: sixteen times the length costs about ten times the time. The forward kernel grows by 203 µs per 1,024 tokens of length from 1,024 to 2,048, which leaves about 137 of its 341 µs at 1,024 as a part that does not depend on length. The FLOP count has only the length-squared term and leaves such a part out. What it is, the trace does not say; reading the queries, keys and values and writing the output is work per token and would behave this way. The backward kernel also gets cheaper per unit of length as sequences grow. The forecast drew a straight line through zero from the 1,024 point, so it charged that fixed part sixteen times over.

