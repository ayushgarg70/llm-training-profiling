# Predictions, written before the runs

Each block is dated and never edited after its runs start; corrections go in a new dated block. Numbers come from
`python -m analysis.predict` and `python -m analysis.memory` (tests in `tests/`). "Derived" means it follows from the model's
shapes; "expected" means an informed guess with no derivation behind it, written down so it can be wrong.

## Stage 1: the 1B model on one H100 (written 2026-12-20, before any GPU run)

**Setup assumed.** Llama-3 1B (1,235,814,400 parameters, tied embedding), BF16 forward with FP32 weights, sequence length
4,096, H100 SXM, peak 989 TFLOP/s (datasheet, dense BF16).

### Derived
| Quantity | Prediction |
|---|---|
| FLOPs per token at sequence length 4,096 | 9.03 G (attention's quadratic part: 17.8%) |
| Model state (weights + gradients + AdamW, all FP32) | 16 bytes/parameter = 18.4 GiB |
| Kept for the backward pass, no activation checkpointing | 2.41 MB per token = 9.18 GiB per 4,096-token sequence |
| ...of which the FFN's four hidden-size tensors | 56% of each layer |
| ...of which the two RMSNorms (computed in FP32) | 28% of each layer |
| ...of which the FP32 log-softmax over 128,256 vocabulary entries | 21% of the total |
| Largest micro-batch that fits in 80 GiB at 4,096 tokens | **4** (predicted peak 71.8 GiB; 5 would need 84.9 GiB) |
| Same at 1,024 / 2,048 / 8,192 tokens | 18 / 9 / 2 |
| Step time at micro-batch 4 if the GPU ran at 100% of peak | 149.5 ms, so step time = 149.5 ms ÷ MFU |
| Tokens/s at 30% / 40% / 50% MFU | 32,900 / 43,800 / 54,800 |

The memory prediction's saved-activation part is exact on the CPU for the tiny model with plain attention
(`tests/test_memory.py`). Not covered by that check, so most likely to be off: the temporary tensors around the loss
(estimated at 8 bytes × vocabulary per token = 3.9 GiB per sequence), what FlexAttention saves compared with plain attention,
and allocator overhead (reserved vs allocated).

### Expected (guesses)
- **Baseline MFU 25–35%** (step time 430–600 ms at micro-batch 4). Reasoning: nothing is fused or compiled, so the
  element-wise work (FP32 norms, SwiGLU, residuals, rotary embedding) runs as many small memory-bound kernels on top of
  matmuls that are themselves smaller than the 8B's.
- **Fused AdamW: +1–3%.** The optimizer touches 16 bytes × 1.24B parameters once per step; at ~16k tokens per step that is
  a small share of a ~500 ms step.
- **CUDA graphs: under +3%** at this batch size, because the kernels are long and launch overhead is small in comparison.
  It should matter more at small micro-batches.
- **`torch.compile`: the largest single step, +10–25%**, from fusing the element-wise chains; it should also lower peak memory.
- **FP8 rowwise: +10–25% over compiled BF16**, well short of 2×: only the linear layers speed up, and rowwise scaling adds
  its own work. MFU against the BF16 peak rises; against the FP8 peak it falls.
- **Attention backend:** FlexAttention (TorchTitan's default) and `flex_flash` within 10% of each other at 4,096 tokens,
  where attention is under a fifth of the FLOPs.
- **Data wait: under 1 ms per step.** Tokens are already in RAM; a batch is 16k integers.

### What would make these wrong
- MFU above 45% without compile: the element-wise kernels are cheaper than assumed.
- Micro-batch 5 fits, or 4 does not: check the loss temporaries and the attention backend's saved tensors first.
- Compile changes nothing: FlexAttention already dominates the non-matmul time, or CUDA graphs already removed the overhead.

## Single-GPU controls, 2026-12-23, before the H100 pilot

Take 30% of the assumed dense BF16 peak as a fixed reference across token counts. This is the midpoint of
the baseline estimate above. Compare actual throughput and step time with this reference. Small batches may
fall short because dispatch and optimizer costs remain even as token counts shrink. Keep the actual one-GPU
timings as controls for the distributed comparison.

The table uses `analysis.predict.compute_seconds` and `analysis.memory.peak_bytes` with LLAMA_1B, one shard
and no activation checkpointing. Sequence length changes at the smallest point. Treat it separately.

| Tokens | Sequence | Batch | Reference step (ms) | Estimated peak (GiB) |
|---:|---:|---:|---:|---:|
| 512 | 512 | 1 | 13.14 | 21.0 |
| 1,024 | 1,024 | 1 | 26.98 | 22.7 |
| 2,048 | 1,024 | 2 | 53.96 | 25.9 |
| 4,096 | 1,024 | 4 | 107.92 | 32.5 |
| 8,192 | 1,024 | 8 | 215.85 | 45.6 |
| 16,384 | 1,024 | 16 | 431.69 | 71.8 |
| 32,768 | 1,024 | 32 | 863.38 | 124.2 |

Skip the final point for the baseline on an 80 GiB device unless measured memory evidence warrants a retry.
For the later communication sweeps, report the first tested count where exposed NCCL time is at most 5% of
step time and stays below or at that limit for all higher tested counts. Report the adjacent tested bounds,
a one-sided bound at the edge, or no crossing. Also report throughput versus matched controls. The threshold
is an operational definition and concurrent GPU kernels may still slow one another down.

## 2026-12-23 · Calibrated predictions for the remaining single-GPU controls

This second estimate uses the completed pilot only. We keep the original 30% prediction for comparison.
Use the larger of two times for each step. One is the median of the two measured step medians at 1,024 and
2,048 tokens. The other comes from the FLOP count at the new sequence length and the measured baseline
utilization for four sequences of length 4,096. The floor is a testable approximation. It assumes the work
that limits small batches can overlap with the extra computation. It does not identify that work.

Generated before measuring these four points with `python -m analysis.control_forecast`.

Observed small-batch floor 114.633 ms. Large-batch reference 41.50% BF16 MFU.

| Tokens | Sequence | Compute only (ms) | With floor (ms) |
|---|---|---|---|
| 512 | 512 | 9.50 | 114.63 |
| 4,096 | 1,024 | 78.02 | 114.63 |
| 8,192 | 1,024 | 156.03 | 156.03 |
| 16,384 | 1,024 | 312.07 | 312.07 |

Report the signed error of both forecasts against each new three-run median, even when the original is
closer. Keep the 512-token point separate because the sequence length changes. These one-GPU results
will be controls for the distributed study. They cannot establish a communication threshold on their own.

## 2026-12-23 · Stage 2 before any NVLink or distributed training measurements

Assume an effective 350 GB/s per GPU for each collective as a working hypothesis and 40% of dense
BF16 peak at a sequence length of 1,024. Resharding gathers BF16 weights twice and scatters FP32
gradients once. Keeping weights gathered removes the backward gather. The replicated case models
an FP32 gradient all-reduce. All times below describe communication in isolation. The last column
estimates when computation lasts as long as the collectives. The effective throughput changes with
batch size, so this crossover is only a reference for the measured 5% criterion.

Generated with `python -m analysis.node_forecast`.

| GPUs | Gather GB/s | Scatter GB/s | All-reduce GB/s | Replicated ms | Reshard ms | Keep ms | Reshard tokens/GPU |
|---|---|---|---|---|---|---|---|
| 2 | 350.0 | 350.0 | 350.0 | 14.12 | 14.12 | 10.59 | 715 |
| 4 | 350.0 | 350.0 | 350.0 | 21.19 | 21.19 | 15.89 | 1,072 |
| 8 | 350.0 | 350.0 | 350.0 | 24.72 | 24.72 | 18.54 | 1,251 |

After T0b and before T3, freeze the calibrated version with
`python -m analysis.node_forecast --calibrate data/nvlink`. Use the out-of-place bus rate closest
to one decoder block per operation. The selected sizes are 128 MiB for the BF16 gather and 256 MiB
for the two FP32 reductions. Applying that rate to all parameters approximates the embedding costs.
The float32 microbenchmark gives a bandwidth reference for the gather at an equivalent byte count.

Use 4,096 tokens per GPU at sequence length 1,024 to compare rank counts. Reuse the measured Stage 1
baseline at the same shape. For each eight-GPU profile, compute the ratio of mean exposed NCCL time
to mean step time per rank and take the largest ratio. A crossing requires that ratio to be at most
5% there and at every larger feasible point. Report missing points, the adjacent bracket and any
trace alignment failures. Evaluate the sequence length 512 case separately. Defer 32,768 tokens
unless a memory probe supports it. No post-hoc selection of a faster denominator.

## 2026-12-23 · Measured NVLink rates before T3

Generated with `python -m analysis.node_forecast --calibrate data/nvlink` using T0b only.

| GPUs | Gather GB/s | Scatter GB/s | All-reduce GB/s | Replicated ms | Reshard ms | Keep ms | Reshard tokens/GPU |
|---|---|---|---|---|---|---|---|
| 2 | 226.2 | 232.7 | 300.2 | 16.47 | 21.55 | 16.08 | 1,090 |
| 4 | 286.1 | 301.3 | 338.2 | 21.92 | 25.26 | 18.78 | 1,278 |
| 8 | 300.2 | 327.9 | 427.8 | 20.22 | 27.60 | 20.39 | 1,397 |

## 2026-12-23 · Additional point after the first T3 sweep

The initial profiles at 8,192 and 16,384 tokens per GPU place the maximum exposed fraction on
opposite sides of 5%. Before measuring 12,288 tokens, add this midpoint at sequence length 1,024
and a single-rank control on the same host. Use the original 5% rule and report both brackets.
This point is adaptive and does not count as validation of a new fitted model.

## 2026-12-23 · After the offline trace review, before refine, midpoint, control, compare and repeats

Written at 09:19 UTC with Stage 2 paused after the second preemption. No run below has been measured or
imported. The basis is [the trace review](NODE_COMM.md), which uses only the first sweep. These are
derived from five profiles of three steps each, so they can be wrong in ordinary ways.

**What the review suggests.** Two collectives have no compute to overlap in this schedule: the first
all-gather of a step and the last reduce-scatter. Together they took 7.68 to 7.85 ms at every token count
from 512 to 16,384. The forward gathers of the decoder blocks are also exposed while a step is short,
and stop being exposed by 8,192 tokens per GPU. On top of that, ranks that arrive early wait inside the
NCCL kernel. The earlier threshold formula assumed all of the compute could overlap all of the transfer.

| Run | Prediction | Wrong if |
|---|---|---|
| Same-node one-GPU control, 4,096 tokens | Timed step within 3% of the Stage 1 control (132.974 ms): 129.0 to 137.0 ms. Profiled optimizer time 31.6 to 35.6 ms (33.57 on the Stage 1 node) | Step under 125 ms: this node is faster and the optimizer does not explain the gain on its own |
| Midpoint, 12,288 tokens | Least-exposed sum 7.6 to 9.6 ms. Most exposed rank 4.3% to 5.1% of the step, expected 4.7%, so a narrow pass and a bracket of 8,192 to 12,288 | Above 5.5%, or least-exposed sum above 10 ms |
| Refine, 1,024 tokens | First gather plus last scatter 7.4 to 8.0 ms. Least-exposed sum 20 to 26 ms. Most exposed rank 45% to 65% of the step | Least-exposed sum under 15 ms |
| Never reshard, 4,096 tokens, profile | 37 collectives per step instead of 53 (18 gathers, 17 scatters, 2 small all-reduces). Floor gather 9 to 12 ms against 20.44. First gather plus last scatter still 7.4 to 8.0 ms | Still 34 gathers, or the two end collectives shrink |
| Replicated, 4,096 tokens, profile | Optimizer 31.6 to 35.6 ms on every rank, not 4.2 | Optimizer under 10 ms |
| Repeat timings, resharding at 4,096 | Each within 2% of 110.111 ms, including across the VM restart | A repeat outside 107.9 to 112.3 ms |

The 5% rule and its denominator stay as written on 2026-12-23 above. The least-exposed sum is reported
next to the rule and does not replace it.

## 2026-12-23 · Results against the 09:19 UTC predictions

Written at 10:40 UTC after all Stage 2 runs. The block above is unchanged. Numbers are from
[NODE.md](NODE.md) and [NODE_COMM.md](NODE_COMM.md). The 1,024-token profile ran on the first node; every
other new run was measured on the second, on-demand node.

| Run | Prediction | Measured | Verdict |
|---|---|---|---|
| One-GPU control, 4,096 tokens, timed step | 129.0 to 137.0 ms | 133.177 ms | Held |
| One-GPU control, profiled optimizer | 31.6 to 35.6 ms | 33.62 ms | Held |
| Midpoint 12,288, most exposed rank | 4.3% to 5.1%, expected 4.7% | 4.91% | Held |
| Midpoint 12,288, least-exposed sum | 7.6 to 9.6 ms | 8.73 ms | Held |
| Refine 1,024, first gather plus last scatter | 7.4 to 8.0 ms | 7.69 ms | Held |
| Refine 1,024, least-exposed sum | 20 to 26 ms | 23.45 ms | Held |
| Refine 1,024, most exposed rank | 45% to 65% | 55.79% | Held |
| Never reshard, collectives per step | 37 (18 gathers) | 36 (17 gathers) | Missed by one |
| Never reshard, floor gather | 9 to 12 ms | 8.96 ms | Missed, just below |
| Never reshard, first gather plus last scatter | 7.4 to 8.0 ms | 7.74 ms | Held |
| Replicated, optimizer on every rank | 31.6 to 35.6 ms | 33.54 to 33.74 ms | Held |
| Repeat timings, resharding at 4,096 | each within 107.9 to 112.3 ms | 111.129 and 112.018 ms | Held |

The count was wrong because the resharded run's 34 gathers are 17 in each direction, not 18 forward and
16 backward as assumed. The floor-gather range was built on the same miscount.

Not predicted, seen in the compiled eight-GPU profile at 4,096 tokens: the 51 collectives other than the
two at the ends of the step are exposed for 0.98 ms in total, against 5.71 ms uncompiled. The two end
collectives are unchanged at 7.82 ms.

## 2026-12-23 · Stage 3, two nodes, before any two-node run

Written at 11:04 UTC on Dec 23, after Stage 2 closed and before any cluster exists. Stage 3 is 16 H100s
on two nodes joined by InfiniBand, each GPU with its own 400 Gb/s card. Two layouts: FSDP with one
group of 16 shards (every gather and scatter crosses InfiniBand), and HSDP with two replicas of 8 shards
(each node is one replica, gathers and scatters stay on NVLink, one gradient all-reduce per parameter
group crosses InfiniBand). NCCL is then limited to 4, 2 and 1 cards per node to see whether exposure
follows bandwidth.

Nothing below has been measured on a cluster. The InfiniBand bandwidths are assumptions: 320 GB/s for a
collective across both nodes with eight cards (the middle of the 283 to 328 GB/s in Nebius's own
all-reduce tutorial), 50 GB/s for one pair of GPUs through one card, both in proportion to the number of
cards. A second forecast from the measured bandwidths is appended after T0c and before the first
two-node training run; this block is not edited then.

The table is the output of `python -m analysis.cluster_forecast --nvlink data/nvlink`. It scores two
models. "Formula" is the original first-principles one, which Stage 2 missed by a factor of six to nine;
it is kept so the same formula is tested again. "Most exposed GPU" is the end-collective model that
Stage 2 suggested: K times the first gather and last scatter in isolation, plus a margin M, plus for
HSDP the last gradient all-reduce between the replicas. It assumes those two collectives are the tied
embedding table, which has not been confirmed from a trace with module names.

Bandwidths: assumed. 320 GB/s across both nodes and 50 GB/s per card pair with eight cards, both in proportion to the number of cards. NVLink: measured in Stage 2.

From Stage 2: the first gather and last scatter took 7.83 ms exposed, K = 1.94 times their isolated time on NVLink. The most exposed GPU showed M = 3.08 ms more than the least-exposed sum.

| Cards per node | Gather, embedding GB/s | Scatter, embedding GB/s | Gather, layer GB/s | Scatter, layer GB/s | One pair all-reduce GB/s |
|---|---|---|---|---|---|
| 8 | 320.0 | 320.0 | 320.0 | 320.0 | 50.0 |
| 4 | 160.0 | 160.0 | 160.0 | 160.0 | 25.0 |
| 2 | 80.0 | 80.0 | 80.0 | 80.0 | 12.5 |
| 1 | 40.0 | 40.0 | 40.0 | 40.0 | 6.2 |

| Mode | Cards | All communication ms | Formula: tokens/GPU to hide it | Most exposed GPU ms | Step needed for 5% ms | Step at 8,192 ms | Step at 16,384 ms | Exposed at 8,192 | Exposed at 16,384 |
|---|---|---|---|---|---|---|---|---|---|
| fsdp | 8 | 29.0 | 1,466 | 12.0 | 241 | 171 | 308 | 7.0% | 3.9% |
| hsdp | 8 | 41.2 | 2,084 | 13.5 | 271 | 175 | 311 | 7.8% | 4.3% |
| fsdp | 4 | 57.9 | 2,931 | 21.0 | 420 | 180 | 317 | 11.7% | 6.6% |
| hsdp | 4 | 53.5 | 2,709 | 16.2 | 323 | 177 | 314 | 9.1% | 5.2% |
| fsdp | 2 | 115.9 | 5,863 | 38.9 | 777 | 198 | 334 | 19.6% | 11.6% |
| hsdp | 2 | 78.2 | 3,960 | 21.4 | 428 | 182 | 319 | 11.7% | 6.7% |
| fsdp | 1 | 231.7 | 11,726 | 74.7 | 1493 | 234 | 370 | 32.0% | 20.2% |
| hsdp | 1 | 127.7 | 6,461 | 31.9 | 638 | 193 | 330 | 16.5% | 9.7% |

The 5% rule is unchanged: exposed NCCL time on the most exposed GPU, as a share of that GPU's step, at
sequence length 1,024, sustained at every larger tested point. The two-node grid is 512 (sequence 512),
1,024, 2,048, 4,096, 8,192 and 16,384 tokens per GPU. It has no 12,288 point.

**T0c, bus bandwidth across the two nodes (nccl-tests, 16 processes, 512 MiB to 1 GiB messages)**

| Quantity | Prediction | Wrong if |
|---|---|---|
| All-gather and reduce-scatter, 8 cards | 250 to 380 GB/s | below 200 |
| Same with 4, 2, 1 cards | 120 to 200, 60 to 100, 30 to 50 GB/s | the 1-card value is more than a quarter of the 8-card value |
| All-reduce between one GPU on each node, 128 MiB, 8 cards | 35 to 50 GB/s | above 60 (one pair using more than one card) |
| Same with 1 card | within 15% of the 8-card value | |
| NCCL log | InfiniBand with GPUDirect RDMA on exactly the chosen cards | anything else: stop |

**Training, 16 GPUs**

| Run | Prediction | Wrong if |
|---|---|---|
| Head node alone, 8 GPUs, 4,096 tokens, step | 107.9 to 114.3 ms (Stage 2: 110.1 to 112.0 on two other nodes) | outside 105 to 117 |
| FSDP, 8 cards, step at 8,192 and 16,384 | 163 to 185 ms and 295 to 325 ms (forecast 171 and 308) | |
| FSDP, 8 cards, most exposed GPU at 8,192 | 5.5% to 9.0% (forecast 7.0%) | at or below 5% |
| FSDP, 8 cards, most exposed GPU at 16,384 | 3.0% to 5.0% (forecast 3.9%) | above 6% |
| FSDP, 8 cards, 5% crossing | above 8,192 and at or below 16,384, as on one node | |
| FSDP, 4 cards, most exposed GPU at 16,384 | 5.0% to 8.5% (forecast 6.6%): no crossing on this grid, narrowly | below 4.5% |
| FSDP, 2 and 1 cards, most exposed GPU at 16,384 | 9% to 15% and 15% to 26% (forecast 11.6% and 20.2%): no crossing | either at or below 5% |
| FSDP, exposed time on the most exposed GPU at 16,384, minus M = 3.08 ms | in proportion to 1 / measured bandwidth across the four card counts, within 30% | 1 card less than 4 times 8 cards |
| FSDP, collectives per step | 53, as on one node (34 gathers, 17 scatters, 2 all-reduces) | |
| HSDP, collectives per step | the same 53 plus 16 or 17 gradient all-reduces | fewer than 69 or more than 72 |
| HSDP, 8 cards, most exposed GPU at 8,192 and 16,384 | 6.0% to 10.0% and 3.3% to 5.5% (forecast 7.8% and 4.3%) | |
| HSDP step ÷ FSDP step, 8 cards, 4,096 to 16,384 | 1.00 to 1.06: HSDP is not faster when every card is available | HSDP faster by more than 2% |
| FSDP step ÷ HSDP step, 1 card, 8,192 | 1.10 to 1.35 (forecast 1.21): HSDP wins when InfiniBand is scarce | below 1.05 |
| Tokens per second per GPU, FSDP on 16 GPUs with 8 cards, at 16,384 | at least 95% of the one-node figure (52,890) | below 90% |
| Loss after 400 steps, FSDP 8 cards and FSDP 1 card against HSDP 8 cards | within 1% | |
| Original formula | far too low again: its 1,466 tokens for FSDP with 8 cards is below the measured crossing by four times or more | crossing at or below 4,096 |

What would change the picture most: if the first gather and last scatter can overlap something on
InfiniBand that they could not on NVLink, the end-collective model is wrong and exposure will not follow
bandwidth. If one node is slower than the other, the most exposed GPU will sit on the faster node,
waiting, and the per-node split of exposed time will show it.

## 2026-12-23 · T0c results against the 11:04 UTC predictions

Written at 11:42 UTC. The block above is unchanged. One two-node spot session measured 12 of the 14
sweeps before a node was preempted; no training ran. Numbers are from `data/ib/`.

| Quantity | Prediction | Measured | Verdict |
|---|---|---|---|
| All-gather and reduce-scatter, 8 cards, 512 MiB to 1 GiB | 250 to 380 GB/s | 309.0 to 323.1 | Held |
| Same with 4, 2, 1 cards | 120 to 200, 60 to 100, 30 to 50 | 194.3 to 195.6, 97.9 to 98.3, 49.2 (gather only) | Held |
| 1-card value at most a quarter of the 8-card value | | 49.2 against 314.4: about one sixth | Held |
| All-reduce between one GPU per node, 128 MiB, 8 cards | 35 to 50 GB/s | 43.8 | Held |
| Same with 1 card | within 15% | not measured (preemption) | Open |
| NCCL log | InfiniBand with GPUDirect RDMA on exactly the chosen cards | so for all four card counts | Held |

The assumption that bandwidth is in proportion to cards holds from one to four cards and not to eight:
eight cards give 6.4 times one card. The forecast table above assumed 320, 160, 80 and 40 GB/s; measured
is about 315, 195, 98 and 49. The measured forecast (`python -m analysis.cluster_forecast --calibrate
data/ib --nvlink data/nvlink`) needs the one-card reduce-scatter sweep, which is missing, and must come
from the cluster that runs the training. It is frozen then, before the first training block.

## 2026-12-24 · Stage 3 forecast frozen from this cluster's measured bandwidths, before any two-node training run

Written at 18:51 UTC on Dec 24, after the T0c sweeps on the cluster that runs the training (Together AI,
us-central-8, two eight-H100 nodes, eight 400 Gb/s InfiniBand cards per node: all 14 sweeps in data/ib) and
before its first training block. Generated by `python -m analysis.cluster_forecast --calibrate data/ib --nvlink data/nvlink`
and pasted unedited. K, M and the NVLink rates are Stage 2's, measured on a Nebius node: this cluster's own
NVLink was not measured, and its one-node control run will show whether a node here matches Stage 2.
The Dec 23 proving sweeps (data/ib_proving, a Nebius cluster) are not used here.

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

## 2026-12-24 · Stage 3 results against the Dec 23 predictions and the frozen forecast

Written at 21:45 UTC on Dec 24, after the two-node session closed. Nothing above is edited. Every number is in
[CLUSTER.md](CLUSTER.md), generated from `data/runs.csv`, `data/breakdowns/` and `data/ib/`.

One thing no prediction covered decides how to read the rest. Unpinned, an eight-rank-per-node run on this
cluster's nodes (KVM guests) usually sat in a slow state, about 137 ms per step at any token count up to 4,096
per GPU. Pinning each rank to 16 CPU cores on its GPU's socket removed it. The planned list ran unpinned; the
main points were then repeated pinned (experiment T4-pin, run IDs `s3p-`). Both are given. The unpinned rows at
16,384 tokens are compute-bound and agree with the pinned ones; below that the unpinned rows describe the
scheduler more than the network.

**T0c on this cluster** (the Dec 23 block above scored the same predictions on the earlier proving cluster)

| Quantity | Prediction | Measured | Verdict |
|---|---|---|---|
| All-gather and reduce-scatter, 8 cards | 250 to 380 GB/s | 308.1 to 324.1 | inside |
| Same with 4, 2, 1 cards | 120 to 200, 60 to 100, 30 to 50 | 186.2 to 192.0, 95.8 to 96.5, 47.9 to 48.2 | inside; 1 card is 16% of 8 cards |
| One pair all-reduce, 128 MiB, 8 cards | 35 to 50 GB/s | 40.2 | inside |
| Same with 1 card | within 15% of the 8-card value | 15.6, which is 39% of it | wrong, as on the proving cluster |
| NCCL log | InfiniBand with GPUDirect RDMA on the chosen cards | so, for all four card counts | as predicted |

**Training**

| Run | Prediction | Unpinned (planned list) | Pinned | Verdict |
|---|---|---|---|---|
| Head node alone, 4,096 tokens, step | 107.9 to 114.3 ms, wrong outside 105 to 117 | 137.7, 140.5, 142.9 | 115.2, 115.4 | wrong unpinned; pinned just above the range, inside the wrong-if bounds |
| FSDP, 8 cards, step at 8,192 and 16,384 | 163 to 185 and 295 to 325 ms (forecast 171 and 308) | 186.1 and 313.3 | 174.0 and 311.8 | pinned inside both; unpinned 1 ms over at 8,192 |
| FSDP, 8 cards, most exposed GPU at 8,192 | 5.5% to 9.0%, wrong at or below 5% | 23.7% | 14.3% | too low, in the direction not named as "wrong"; the profiled steps here are slower than the timed ones (191 against 174 ms pinned) |
| FSDP, 8 cards, most exposed GPU at 16,384 | 3.0% to 5.0%, wrong above 6% | 6.0% (19.4 ms) | 4.7% (14.5 ms) | pinned inside; unpinned at the wrong-if line |
| FSDP, 8 cards, 5% crossing | above 8,192, at or below 16,384 | not reached through 16,384 | above 8,192, at or below 16,384 | right pinned |
| FSDP, 4 cards, most exposed GPU at 16,384 | 5.0% to 8.5% | 7.1% | not profiled | inside |
| FSDP, 2 and 1 cards, at 16,384 | 9% to 15% and 15% to 26% | 11.5% and 20.4% | not profiled | inside |
| Exposed minus M at 16,384 against 1 / bandwidth | proportional within 30%; wrong if 1 card is under 4 times 8 cards | 16.3, 19.8, 35.9, 72.8 ms for 8, 4, 2, 1 cards: 1 card is 4.5 times 8 cards; time × bandwidth falls to 0.76, 0.69, 0.70 of the 8-card value | — | not wrong; proportionality is at the 30% edge (24%, 31%, 30% off) |
| FSDP, collectives per step | 53 | 53 | — | right |
| HSDP, collectives per step | 69 to 72 | 70 (34 gathers, 17 scatters, 19 all-reduces) | — | right |
| HSDP, 8 cards, most exposed GPU at 8,192 and 16,384 | 6.0% to 10.0% and 3.3% to 5.5% | 26.7% and 7.6% | not profiled | too low at both |
| HSDP step ÷ FSDP step, 8 cards, 4,096 to 16,384 | 1.00 to 1.06; wrong if HSDP is faster by more than 2% | 1.12, 1.07, 1.03 | 1.09 and 1.06 at 4,096 and 8,192 | not wrong: HSDP is never faster; it is slower than the range at 4,096, and at 8,192 unpinned |
| FSDP step ÷ HSDP step, 1 card, 8,192 | 1.10 to 1.35 | HSDP with 1 card was run at 4,096 and 16,384 only: 1.17 and 1.03 | — | not tested at 8,192; the direction holds |
| Tokens/s/GPU, FSDP 16 GPUs, 8 cards, 16,384 | at least 95% of one node (52,890), wrong below 90% | 52,293, which is 98.9% | 99.3% of the pinned node here | right |
| Loss after 400 steps against HSDP 8 cards (5.72805) | within 1% | FSDP 8 cards 5.69588, FSDP 1 card 5.70199 | — | right (0.56% and 0.45%) |
| Original formula | far too low: 1,466 tokens (1,947 with measured bandwidths) | crossing above 8,192 | same | right: low by more than four times |

**The frozen forecast for the most exposed GPU, at 16,384 tokens** (the only token count where every profile is
compute-bound and clean)

| Mode | Cards | Forecast ms | Measured ms, unpinned | Measured ms, pinned | Forecast share | Measured share, unpinned | Pinned |
|---|---|---|---|---|---|---|---|
| fsdp | 8 | 12.1 | 19.4 | 14.5 | 3.9% | 6.0% | 4.7% |
| fsdp | 4 | 18.0 | 22.9 | — | 5.7% | 7.1% | — |
| fsdp | 2 | 32.9 | 38.9 | — | 10.0% | 11.5% | — |
| fsdp | 1 | 62.6 | 75.9 | — | 17.5% | 20.4% | — |
| hsdp | 8 | 14.2 | 25.2 | — | 4.5% | 7.6% | — |
| hsdp | 1 | 37.1 | 60.1 | — | 11.1% | 16.2% | — |

The forecast is low everywhere, by 5 to 13 ms for FSDP unpinned and 2.4 ms for the one pinned point. Its shape
across card counts is right. HSDP is off by more (11 and 23 ms): the model adds one last gradient all-reduce,
and the profile shows 19 all-reduces whose placement varies by rank.

What the two "what would change the picture" lines came to. The first gather and last scatter took 3.33 and
5.86 ms in isolation with 8 cards and 20.05 and 40.70 ms with 1 card at 16,384 tokens (2.55 and 5.16 on one node):
they scale with bandwidth, so the end-collective model's premise holds on InfiniBand. Neither node is the slow
one: pinned at 16,384 tokens the exposed time is 12.3 to 14.5 ms on the head node's ranks and 12.2 to 13.6 on
the other's, and unpinned the lagging ranks moved between nodes from run to run. Even pinned, the profile at
4,096 tokens has one rank (head node, rank 5) with 37 ms of no kernel running where the other fifteen have 4 to
5 ms, so its 34.6% exposed share is still mostly ranks waiting for one host under the profiler.

What was not predicted and should have been asked: whether eight processes per node keep their CPU cores. One GPU
alone ran within 0 to 4% of Stage 1 on this machine, and the node's GPU kernels and NVLink collectives matched
Stage 2's to a few percent, yet the unpinned eight-rank step was 24% slower at 4,096 tokens.

## 2026-12-25 · Stage 5 forecast (the 8B in five layouts, pipelines, sequence length), before any 8B run

Written at 06:17 UTC on Dec 25. No 8B run, no tensor-parallel or pipeline run and no run at a sequence length
other than 512, 1,024 or 4,096 exists yet on any GPU. Generated by `python -m analysis.layout_forecast`
and pasted unedited below the list. It reads the pinned 1B profiles and timings of Dec 24 (data/breakdowns,
data/runs.csv), that cluster's InfiniBand sweeps (data/ib) and Stage 2's NVLink sweeps (data/nvlink, a Nebius
node). The session that tests it is a new cluster: its own NVLink and InfiniBand rates are measured first
(data/nvlink_s5, data/ib_s5), for the scoring, and **this forecast is not recomputed from them**.

What it commits to, with what would count as wrong:

1. **16 shards beats tensor parallelism across a node.** Tensor parallelism over 8 GPUs is the slowest of the
   five layouts, 10% to 25% behind 16 shards, even though its messages travel over NVLink and FSDP's over
   InfiniBand: FSDP's hide behind compute, tensor parallelism's 260 per step cannot. Wrong if 8-way tensor
   parallelism is within 5% of 16 shards or faster.
2. **The cost of tensor parallelism grows with the group.** 2-way is within 4% of 16 shards, 4-way is 2% to 8%
   behind, 8-way is last. Wrong if the order is not 2, 4, 8.
3. **Two replicas are slower than 16 shards, by 8% to 16%**, because their extra cost on the 1B was a fixed
   11.3 ms, which is a cost per parameter, and the 8B has 6.5 times the parameters. Wrong if two replicas are
   within 4% of 16 shards or faster. This is the least certain line: it rests on two 1B points.
4. **16 shards: 566 ms a step, 7,234 tokens per second per GPU, 37.7% MFU.** Right if the step is within 15%.
   The most exposed GPU shows about 21 ms of communication (3.7% of the step): under the 5% line at 4,096
   tokens per GPU, where the 1B needed 16,384.
5. **On one card per node the 8B is set by communication: about 1,630 ms a step**, 2.9 times the 8-card step.
   Right if between 1,250 ms (its communication alone) and 1,900 ms.
6. **Memory.** One sequence per GPU: 42 GiB with 16 shards, 50 with two replicas, 55 with 8-way tensor
   parallelism (the gathered inputs of attention and the FFN are kept whole on every GPU for backward).
   Measured peaks should come in at 80% to 100% of these, as the 1B's did (86%). Two sequences per GPU fit
   with 16 shards.
7. **Pipelines follow the bubble formula to within 6 points of throughput**, measured as tokens per second per
   GPU against 16 shards without a pipeline: 0.68, 0.82, 0.92 for 2 stages with 2, 4, 8 micro-batches, and
   0.57, 0.72 for 4 stages with 4, 8. A profile should show each GPU busy for the "GPU busy share" of the step.
   Not modelled: what the schedule itself costs on the host. Wrong if any point is more than 10 points off.
8. **Sequence length (the 1B, one node, 16,384 tokens per GPU).** Attention's kernels grow in proportion to the
   sequence length and nothing else changes: the step goes from 310 ms at 1,024 to 610 ms at 16,384, where
   attention is 53% of the step against 46% of the FLOPs. Attention's share of time is above its share of
   FLOPs at every length, because its kernels reach about 33% of the GPU's peak where the matrix multiplies
   reach about 75%. Peak memory does not change with sequence length. One sequence of 32,768 tokens does not
   fit (108 GiB by the model); with full activation checkpointing it does (56 GiB) at about 2.4 s a step.
9. **Loss.** Two replicas, 8-way tensor parallelism and both pipelines end within 1% of 16 shards after 400
   steps on the same data order and global batch. Tensor parallelism and pipelines draw their initial weights
   differently (seen on the CPU with the tiny model: the first step's loss differs in the third decimal), so
   their curves are not expected to match step for step.
10. **The 1B's open point from Dec 23:** two replicas on one card at 8,192 tokens, forecast on Dec 24 at
   198 ms a step with 18.7% exposed, is scored by a pinned run and profile in this session. Unchanged.

Not modelled anywhere above: the host-side cost of 260 extra blocking calls per step under tensor
parallelism, and whether these virtual machines slow the 8B's host-side work the way they slowed the 1B's.
Both push the same way (slower than forecast).

### How the 8B's compute is scaled from the 1B

| Kind of GPU time | 1B, per token (µs) | 1B, fixed (ms) | Scale to the 8B at 4,096 | 8B, one sequence per GPU (ms) |
|---|---|---|---|---|
| Matrix multiplies | 10.03 | 7.6 | 6.07 per token, 2 fixed | 265 |
| Attention | 1.25 | 0 | 16 | 82 |
| Everything else, per token | 5.12 |  | 4 | 84 |
| Everything else, fixed (FSDP's copies) |  | 13.6 | 6.50 | 88 |
| Gaps between kernels |  | 6.0 | 2 | 12 |

From the pinned 16-GPU profiles at 8,192 and 16,384 tokens. Exposure model from Stage 2: K = 1.94, M = 3.08 ms.

### T5: the 8B on 16 GPUs, one 4,096-token sequence per GPU, pinned, 8 cards

| Layout | GPU work | Optimizer | Exposed FSDP | Blocking tensor-parallel | Other | Step (ms) | Tokens/s per GPU | MFU | Against 16 shards | Peak memory (GiB) |
|---|---|---|---|---|---|---|---|---|---|---|
| 16 shards | 519 | 14 | 21 |  |  | 566 | 7,234 | 37.7% | 1.00x | 42 |
| 2 replicas of 8 shards | 519 | 29 | 21 |  | 59 | 639 | 6,407 | 33.3% | 0.89x | 50 |
| 2 shards of 8 tensor-parallel | 442 | 14 | 13 | 188 |  | 668 | 6,129 | 31.9% | 0.85x | 55 |
| 4 shards of 4 tensor-parallel | 453 | 14 | 17 | 91 |  | 588 | 6,969 | 36.3% | 0.96x | 47 |
| 8 shards of 2 tensor-parallel | 475 | 14 | 20 | 43 |  | 564 | 7,265 | 37.8% | 1.00x | 43 |

"Gaps between kernels" (12 ms) is in every step. "Other" for two replicas is their extra cost on the 1B (11.3 ms more than 16 shards at both 4,096 and 8,192 tokens, less the optimizer's share) scaled by the parameter count, on top of the 16-shard step. Tensor parallelism: tp8: 260 collectives of 268 MB, tp4: 260 collectives of 134 MB, tp2: 260 collectives of 67 MB.

**One card per node, 16 shards.** One layer's communication in isolation (34 ms) outlasts its compute (16 ms), so the step is set by communication: 1253 ms of it in isolation, times 1.30 (what the 1B on one card showed at 4,096 tokens) = **1630 ms**.

**Memory.** Two sequences per GPU with 16 shards: 75 GiB by the model, three: 107 GiB. The model has run high: the 1B on one node at 16,384 tokens measured 48.0 GiB against 55.7. So two should fit in 80 GiB and three should not.

### T7: pipelines of the 8B, 1F1B, micro-batches of one sequence

| Stages x micro-batches | Slowest stage per micro-batch (ms) | Step (ms) | Tokens/s per GPU | Against 16 shards, no pipeline | 1 - bubble, (p-1)/(m+p-1) | GPU busy share | Peak memory (GiB) |
|---|---|---|---|---|---|---|---|
| 2 x 2 | 269 | 836 | 4,899 | 0.68 | 0.67 | 0.62 | 36 |
| 2 x 4 | 269 | 1377 | 5,949 | 0.82 | 0.80 | 0.75 | 36 |
| 2 x 8 | 269 | 2459 | 6,663 | 0.92 | 0.89 | 0.84 | 36 |
| 4 x 4 | 137 | 996 | 4,114 | 0.57 | 0.57 | 0.52 | 37 |
| 4 x 8 | 137 | 1566 | 5,230 | 0.72 | 0.73 | 0.66 | 37 |

Step = (micro-batches - 1) x the slowest stage + one pass through every stage + optimizer + gaps + exposed FSDP + hand-offs. Stages are uneven (TorchTitan's split, and the head sits in the last one), which is why the forecast differs from the bubble formula.

### T6: sequence length, the 1B on one node, 16,384 tokens per GPU, pinned

| Sequence length | Attention's share of FLOPs | Attention kernels (ms) | Step (ms) | Attention's share of the step |
|---|---|---|---|---|
| 1,024 | 5.2% | 20 | 310 | 6.5% |
| 2,048 | 9.8% | 40 | 330 | 12.2% |
| 4,096 | 17.8% | 80 | 370 | 21.7% |
| 8,192 | 30.3% | 160 | 450 | 35.6% |
| 16,384 | 46.5% | 321 | 610 | 52.6% |

Attention's kernels took 20.0 ms at sequence length 1,024 and are taken to grow in proportion to it; nothing else changes. The step at 1,024 is the pinned one-node measurement (309.6 ms). Peak memory is predicted not to change with sequence length: the attention kernel keeps no sequence-by-sequence matrix.

| One sequence of | Without checkpointing (GiB) | With full activation checkpointing (GiB) | Step with it (ms) | Attention's share of GPU work |
|---|---|---|---|---|
| 16,384 | 56 | 30 | 807 | 54% |
| 32,768 | 108 | 56 | 2449 | 70% |

## 2026-12-25 · Control added during the session: how far apart do two 16-shard loss runs end?

Written at 08:53 UTC on Dec 25, after the four 8B loss runs and before the three runs it predicts.

What was measured: against the 16-shard baseline (final loss 5.43565, mean of the last 20 of 380 steps), 2 replicas
ended at 5.36820 (1.24% lower), 8-way tensor parallelism at 5.49649 (1.12% higher), the 2-stage pipeline at
5.43819 (0.05% higher). The forecast said all three within 1%: two of three miss. The four runs read the same
batches but their first-step losses already differ (12.2495, 12.2737, 12.2501, 12.2387), so each layout draws
different initial weights: the comparison is between different starting points, not between identical runs.

Prediction for three more 16-shard runs (block `t5d`):
1. The same configuration again ends within 0.2% of 5.43565. Wrong if it differs by more: then the runs are not
   repeatable and no layout comparison at this length means anything.
2. Two runs with other initial weights (`--debug.seed 1001`, `1002`; same data order) end as far from the
   baseline as the layouts did: at least one of them 0.5% or more away, in either direction. Wrong if both end
   within 0.3%: then the gaps of 2 replicas and tensor parallelism are not explained by initial weights and need
   another cause.

## 2026-12-25 · Scorecard for the Stage 5 forecast and the loss control

Written at 10:15 UTC on Dec 25, after the session (53 rows, 24 profiles). Every number is from
[LAYOUTS.md](LAYOUTS.md), generated by `python -m analysis.layout_report` from `data/`. The forecast above is
untouched. Steps are the mean of two runs' medians where two exist.

| # | Forecast | Measured | Verdict |
|---|---|---|---|
| 1 | 8-way tensor parallelism is the slowest layout, 10% to 25% behind 16 shards | Slowest: 692.6 ms against 516.9, 25.4% behind in throughput | Held, at the edge of the range. Its communication that cannot hide: 205 ms measured, 201 forecast |
| 2 | 2-way within 4% of 16 shards, 4-way 2% to 8% behind, order 2, 4, 8 | 7.5%, 16.1% and 25.4% behind | Order held, both sizes missed: tensor parallelism costs about twice the forecast at 2 and 4 |
| 3 | Two replicas 8% to 16% slower than 16 shards | 5.5% slower (547.2 ms) | Missed low. Not "wrong" by the stated test (within 4%), but outside the range |
| 4 | 16 shards: 566 ms, within 15%; most exposed GPU about 21 ms, 3.7% of the step | 516.9 ms (8.7% faster), 41.2% MFU; most exposed GPU 24 ms, 4.7% | Held |
| 5 | One card per node: about 1,630 ms, right if 1,250 to 1,900 | 1,301.8 ms, 2.52 times the 8-card step | Held, at the bottom: the step is the isolated communication (1,253 ms) plus 4%, not plus 30% |
| 6 | Peak memory at 80% to 100% of 42, 50, 55 GiB; two sequences per GPU fit | Allocated 32.2, 37.8, 48.8 GiB: 77%, 76%, 89%. Two sequences: 58.7 GiB allocated, 65.5 reserved | Fit held; 16 shards and two replicas came in just under the range |
| 7 | Pipelines within 6 points of 0.68, 0.82, 0.92, 0.57, 0.72 of 16-shard throughput | 0.70, 0.85, 0.96, 0.62, 0.78: above forecast by 1.9, 3.4, 4.0, 5.3, 6.3 points | Held for four, 4 x 8 is 0.3 points over. All five are above the forecast and 3 to 7 points above the bubble formula. GPU busy share 0.61, 0.72, 0.80, 0.52, 0.65 against 0.62, 0.75, 0.84, 0.52, 0.66 |
| 8a | Attention's kernels grow in proportion to sequence length: 20 ms at 1,024 to 321 ms at 16,384; step 310 to 610 ms | 20, 33, 59, 107, 198 ms; step 309.6 to 486.4 ms | Missed. Sixteen times the length cost 9.7 times the attention time |
| 8b | Attention's share of time is above its share of FLOPs at every length | Above at 1,024 and 2,048 (6.5% and 10.3% against 5.2% and 9.8%), below from 4,096 (40.8% against 46.5% at 16,384) | Missed |
| 8c | Peak memory does not change with sequence length | 47.97 to 48.03 GiB allocated | Held |
| 8d | One 32,768-token sequence fits only with full activation checkpointing: 56 GiB, about 2.4 s a step | With it: 51.1 GiB allocated, 1.60 s. Without it: not run | Fit held, step 35% faster than forecast. "Does not fit without" was not tested |
| 9 | Two replicas, tensor parallelism and both pipelines end within 1% of 16 shards | -1.24%, +1.12%, +0.05% (2 x 2), +2.03% (4 x 4) | Missed as written. See the control |
| 10 | The 1B, two replicas on one card at 8,192 tokens: 198 ms, 18.7% exposed | 222.7 ms; most exposed GPU 65.7 ms, 28.1% of the profiled step | Missed: exposure underestimated |
| Control 1 | The same 16-shard run again ends within 0.2% | 5.43565 both times | Held |
| Control 2 | Other initial weights move the final loss 0.5% or more | +3.11% and +1.05% | Held |

What the misses have in common.

- **The 8B's "everything else" was scaled too high.** Forecast 172 ms, measured 124. The part of it that does not
  depend on tokens (FSDP's copies, 13.6 ms on the 1B) was multiplied by 6.5 for the parameter count. Matrix
  multiplies came in 9% above (289 against 265 ms) and attention 26% below (61 against 82). The three errors
  mostly cancel in the 16-shard step, which is why line 4 held while lines 2, 3 and 7, which are ratios to that
  step or built from its pieces, moved.
- **Two replicas' extra cost does not scale with parameters.** The extra 30 ms is the optimizer on twice the
  parameters per GPU (+14 ms, as forecast), +10 ms of exposed communication and +9 ms of other kernels. The
  forecast's 59 ms "other", scaled from 11.3 ms on the 1B, did not appear.
- **Attention is not linear in sequence length on this kernel.** The forecast took one point (20 ms at 1,024)
  and a straight line through zero. At 1,024 the kernels carry a cost per token that does not grow with length.
- **A pipeline stage's work per micro-batch is below half (or a quarter) of the unpipelined step's work.** Two
  stages: 203 and 233 ms per micro-batch against 473 ms for the whole model in the 16-shard profile. Why the
  same layers cost less GPU time inside a pipeline is not explained yet; it is the reason every pipeline beats
  the bubble formula when measured against 16 shards.
- **Loss.** The 1% rule assumes identical starting weights. Every layout draws its own, and two 16-shard runs
  from other weights end 1% and 3% apart at 380 steps. The data supports "no layout differs by more than
  initial weights alone do" and nothing stronger.

## 2026-12-25 · Stage 4 forecast (32 GPUs on four nodes), before any four-node cluster exists

Written at 10:55 UTC on Dec 25. No run on more than 16 GPUs or more than two nodes exists, and no bandwidth
sweep on more than two nodes. Generated by `python -m analysis.wide_forecast` and pasted unedited below the
list. It reads the pinned 16-GPU and one-node timings and profiles of Dec 24 and 25 (data/runs.csv,
data/breakdowns) and the two-node InfiniBand sweeps of Dec 25 (data/ib_s5).

How it works, in one paragraph. A profile says how much of a step a GPU spends waiting on communication that
compute did not hide ("exposed"). On two nodes, taking cards away made a step's collectives slower in
isolation by a known factor, and the exposed time grew by about that factor (first table: 1.43, 2.44 and 4.78
times in isolation gave 1.52, 2.69 and 5.40 times exposed at 16,384 tokens, and 3.91 at 8,192). The forecast
applies the same rule to going from 16 to 32 GPUs. What it does not have is the isolated time on 32 GPUs, so
it takes it from a ring model: a collective among n GPUs takes n - 1 hops, its fixed cost grows with n - 1
and its bandwidth-bound cost with (n - 1) / n. **That is the weakest input.** The session measures it first
(block `ib4`, sweeps among 32 GPUs and among 4, one per node); the forecast is then regenerated with
`--calibrate data/ib_s4` and appended below as a second block before any four-node training run. Both blocks
stay; the scorecard scores both.

What it commits to, with what would count as wrong. "Same cluster" means the 16-shard and one-node runs
repeated on the four-node cluster's first two nodes and first node (block `ref`).

1. **A step's collectives take 1.34 times as long among 32 GPUs as among 16** with 8 cards per node (the 1B:
   40 to 54 ms), and 1.04 times with one card. Right if the measured ratio is 1.15 to 1.6 with 8 cards and
   1.0 to 1.1 with one. Outside that, the ring model is wrong and the calibrated block replaces it.
2. **32 shards cost more per step than 16 where communication shows, and nothing where it hides.** Step
   against the same cluster's 16 shards, 8 cards: 1.13 times at 4,096 tokens per GPU (133 ms), 1.04 at 8,192
   (182 ms), 1.01 at 16,384 (315 ms). Wrong if 32 shards are more than 1% faster than 16 at 4,096 or 8,192,
   or more than 25%, 10%, 5% slower at the three sizes.
3. **The 5% line moves out.** The most exposed GPU waits 70, 37 and 20 ms: 52%, 20% and 6.2% of the step,
   against 35%, 14% and 4.7% on 16 GPUs. At 16,384 tokens per GPU, where 16 GPUs got under 5%, 32 do not
   quite. The rule is good to about 20% (first table), so the commitment is the direction and a range:
   exposed share at 16,384 between 4.7% and 8%. Wrong if it is below the 16-GPU share at any of the three sizes.
4. **Below 4,096 tokens per GPU the step sits on a floor, and the floor rises by the growth of the isolated
   time, about 14 ms:** 106, 110 and 111 ms at 512, 1,024 and 2,048 tokens. Right if within 100 to 125 ms.
   (These three points were 10% shorter on the second two-node cluster than on the first; the base is the
   median of both.)
5. **On one card per node, 32 shards cost what 16 did:** 259, 264 and 369 ms at 4,096, 8,192 and 16,384
   (16 GPUs: 250, 261, 368). A bandwidth-bound ring gains only (31/32) / (15/16) = 3% from twice the GPUs,
   and every node's card still carries one stream in and one out. Wrong if any is more than 10% off.
6. **Four replicas cost more than two, and stay behind 32 shards on 8 cards:** 142, 196 and 329 ms (two
   replicas: 130, 185, 320; one node: 115, 172, 309). On one card at 8,192 tokens the order flips as it did on
   16 GPUs: four replicas 250 ms, 32 shards 264. This is the least certain line: it scales the all-reduce
   from 2 ranks to 4 with the ring model, and the Dec 25 scorecard (line 10) already showed replicas' exposure
   underestimated. Right if four replicas' extra cost over one node is 1.2 to 2.5 times two replicas'.
   Wrong if four replicas beat 32 shards on 8 cards at 4,096 or 16,384. Two replicas of 16 shards land between:
   132 and 187 ms at 4,096 and 8,192.
7. **The 8B does not notice.** 32 shards: 512 ms a step (16 shards: 517), most exposed GPU about 26 ms. Right
   if between 480 and 560 ms. Four replicas 555 ms (two: 547). Four shards of 8-way tensor parallelism 693 ms
   and the 4-stage pipeline of 8 shards 830 ms, both unchanged from 16 GPUs because their groups stay inside a
   node; right if within 6%. So the order of layouts is the one measured on 16 GPUs.
8. **The references reproduce.** 16 shards on two of the four nodes and 8 shards on one node, pinned, come
   within 3% of Dec 25's steps at 4,096 tokens per GPU and above (117.5, 173.9, 312.0 and 115.2, 171.9,
   309.4 ms). If they do not, the 32-GPU numbers are scored against this cluster's references only.
9. **Loss.** Three runs read the same 128 sequences per step for 400 steps: 32 shards, four replicas, and 16
   shards on two nodes. Each layout draws its own initial weights (Dec 25 control), so the first-step losses
   differ and the final losses are not expected within 1% by rule. On the 1B on Dec 24 two replicas and 16
   shards ended 0.56% apart. Expected here: all three within 1.5% of each other, in no particular order.
   Wrong if any pair is more than 3.1% apart, the spread initial weights alone gave on the 8B.

Not modelled: whether 32 ranks slow the host side of a step (Python, the data loader, 32 processes on
virtual machines), and whether the four nodes sit on one InfiniBand switch. Both push the same way (slower
than forecast) and the second would show in line 1.

32-GPU link times: from the ring model, no four-node measurement. 16-GPU link times: the two-node sweeps of Dec 25 (data/ib_s5).

### The rule, checked on two nodes with fewer cards

| Tokens per GPU | Cards per node | Isolated time of a step's collectives, against 8 cards | Exposed time in the profile, against 8 cards |
|---|---|---|---|
| 16,384 | 4 | 1.43x | 1.52x |
| 16,384 | 2 | 2.44x | 2.69x |
| 16,384 | 1 | 4.78x | 5.40x |
| 8,192 | 1 | 4.78x | 3.91x |

### A step's collectives in isolation, 16 GPUs against 32

| Model | Cards per node | One layer's gather, 16 (ms) | 32 (ms) | Embedding gather, 16 (ms) | 32 (ms) | Whole step, 16 (ms) | 32 (ms) | 32 over 16 |
|---|---|---|---|---|---|---|---|---|
| 1B | 8 | 0.61 | 0.89 | 1.62 | 1.75 | 40.3 | 54.0 | 1.34x |
| 8B | 8 | 1.39 | 1.54 | 3.18 | 3.37 | 197.1 | 216.4 | 1.10x |
| 1B | 1 | 2.38 | 2.48 | 10.21 | 10.55 | 192.7 | 199.9 | 1.04x |
| 8B | 1 | 8.48 | 8.76 | 20.41 | 21.09 | 1248.7 | 1291.2 | 1.03x |

| Cards per node | Gradient all-reduce of a step between 2 replicas (ms) | Between 4 (ms) | 4 over 2 |
|---|---|---|---|
| 8 | 15.9 | 28.3 | 1.78x |
| 1 | 39.8 | 60.9 | 1.53x |

### 32 shards, 8 cards per node, the 1B

| Tokens per GPU | 16 GPUs: step (ms) | Exposed, mean of GPUs | Most exposed GPU | Its share | 32 GPUs: step (ms) | Exposed, mean of GPUs | Most exposed GPU | Its share |
|---|---|---|---|---|---|---|---|---|
| 4,096 | 117.5 | 49.3 | 52.3 | 34.6% | 133.1 | 66.0 | 69.9 | 52.5% |
| 8,192 | 173.9 | 25.9 | 27.3 | 14.3% | 181.6 | 34.7 | 36.5 | 20.1% |
| 16,384 | 312.0 | 13.3 | 14.5 | 4.7% | 315.3 | 17.7 | 19.5 | 6.2% |

| Tokens per GPU | 16 GPUs: step (ms) | 32 GPUs: step (ms) |
|---|---|---|
| 512 | 92.0 | 105.7 |
| 1,024 | 96.0 | 109.7 |
| 2,048 | 97.0 | 110.7 |

### 32 shards, one card per node

| Tokens per GPU | 16 GPUs: step (ms) | 32 GPUs: step (ms) |
|---|---|---|
| 4,096 | 250.1 | 259.4 |
| 8,192 | 261.1 | 263.7 |
| 16,384 | 367.9 | 369.4 |

### Four replicas of 8 shards, one per node

| Tokens per GPU | Cards per node | One node: step (ms) | 2 replicas: step (ms) | 4 replicas: step (ms) |
|---|---|---|---|---|
| 4,096 | 8 | 115.2 | 130.1 | 141.7 |
| 8,192 | 8 | 171.9 | 185.3 | 195.7 |
| 16,384 | 8 | 309.4 | 320.1 | 328.5 |
| 4,096 | 1 | 115.2 | 194.6 | 236.4 |
| 8,192 | 1 | 171.9 | 222.7 | 249.5 |
| 16,384 | 1 | 309.4 | 357.1 | 382.1 |

**Two replicas of 16 shards** (each replica is two nodes), 8 cards: the 16-shard step plus what two replicas of 8 cost over one node: 132.4 ms at 4,096 tokens, 187.3 ms at 8,192 tokens.

**The 8B on 32 shards**, one 4,096-token sequence per GPU: the step's collectives take 1.10 times as long in isolation as on 16, so the exposed 20.7 ms (mean; 24.2 on the most exposed GPU) become 22.7 (26.5), the optimizer saves half its time, and the step goes from 517 to **512 ms**.

**The 8B's other layouts on 32 GPUs.** Four replicas of 8 shards: the two-replica step (547 ms) plus the growth of the exposed time two replicas added over 16 shards: **555 ms**. Four shards of 8-way tensor parallelism and a 4-stage pipeline of 8 shards keep their groups inside a node as they did on 16 GPUs: unchanged, **693** and **830 ms**.

## 2026-12-25 · Stage 4 forecast, calibrated from this cluster's four-node sweeps, before any timed four-node run

Written at 11:29 UTC on Dec 25, after block `ib4` (collectives among 32 GPUs and among 4, one per node, with 8 and
with 1 card; data/ib_s4) and before any four-node training run is timed (a six-step smoke test is running).
Generated by `python -m analysis.wide_forecast --calibrate data/ib_s4` and pasted unedited below. The frozen
block above is untouched; the scorecard scores both.

**Line 1 of the frozen forecast, scored now.** A step's collectives among 32 GPUs against 16: forecast 1.34
times with 8 cards (right if 1.15 to 1.6) and 1.04 with one (right if 1.0 to 1.1). Measured: 1.29 and 1.04
for the 1B (8B: 1.15 against 1.10 forecast). Held: the ring model stands. Those ratios divide this cluster's
32-GPU times by the Dec 25 cluster's 16-GPU times; on this cluster's own first two nodes, 8 cards:
1B: 39.6 ms among 16 GPUs on this cluster's first two nodes, 52.2 ms among 32: 1.32x; 8B: 197.4 ms among 16 GPUs on this cluster's first two nodes, 225.7 ms among 32: 1.14x.
The gradient all-reduce between four replicas is 1.35 times that between two with 8 cards and 1.21 with one,
where the ring model said 1.78 and 1.53: four replicas are now forecast closer to two (135, 190, 324 ms).

What changes against the frozen block: 32 shards 131, 180, 315 ms (were 133, 182, 315); four replicas 135,
190, 324 ms (were 142, 196, 329), and on one card at 8,192 tokens 233 ms (was 250). The "wrong if" lines
stand as written.

32-GPU link times: measured on this cluster (four nodes). 16-GPU link times: the two-node sweeps of Dec 25 (data/ib_s5).

### The rule, checked on two nodes with fewer cards

| Tokens per GPU | Cards per node | Isolated time of a step's collectives, against 8 cards | Exposed time in the profile, against 8 cards |
|---|---|---|---|
| 16,384 | 4 | 1.43x | 1.52x |
| 16,384 | 2 | 2.44x | 2.69x |
| 16,384 | 1 | 4.78x | 5.40x |
| 8,192 | 1 | 4.78x | 3.91x |

### A step's collectives in isolation, 16 GPUs against 32

| Model | Cards per node | One layer's gather, 16 (ms) | 32 (ms) | Embedding gather, 16 (ms) | 32 (ms) | Whole step, 16 (ms) | 32 (ms) | 32 over 16 |
|---|---|---|---|---|---|---|---|---|
| 1B | 8 | 0.61 | 0.84 | 1.62 | 1.90 | 40.3 | 52.2 | 1.29x |
| 8B | 8 | 1.39 | 1.65 | 3.18 | 3.30 | 197.1 | 225.7 | 1.15x |
| 1B | 1 | 2.38 | 2.50 | 10.21 | 10.55 | 192.7 | 200.7 | 1.04x |
| 8B | 1 | 8.48 | 8.76 | 20.41 | 21.09 | 1248.7 | 1289.9 | 1.03x |

| Cards per node | Gradient all-reduce of a step between 2 replicas (ms) | Between 4 (ms) | 4 over 2 |
|---|---|---|---|
| 8 | 15.9 | 21.4 | 1.35x |
| 1 | 39.8 | 48.1 | 1.21x |

### 32 shards, 8 cards per node, the 1B

| Tokens per GPU | 16 GPUs: step (ms) | Exposed, mean of GPUs | Most exposed GPU | Its share | 32 GPUs: step (ms) | Exposed, mean of GPUs | Most exposed GPU | Its share |
|---|---|---|---|---|---|---|---|---|
| 4,096 | 117.5 | 49.3 | 52.3 | 34.6% | 130.9 | 63.8 | 67.6 | 51.6% |
| 8,192 | 173.9 | 25.9 | 27.3 | 14.3% | 180.4 | 33.5 | 35.3 | 19.6% |
| 16,384 | 312.0 | 13.3 | 14.5 | 4.7% | 314.7 | 17.1 | 18.8 | 6.0% |

| Tokens per GPU | 16 GPUs: step (ms) | 32 GPUs: step (ms) |
|---|---|---|
| 512 | 92.0 | 103.8 |
| 1,024 | 96.0 | 107.9 |
| 2,048 | 97.0 | 108.8 |

### 32 shards, one card per node

| Tokens per GPU | 16 GPUs: step (ms) | 32 GPUs: step (ms) |
|---|---|---|
| 4,096 | 250.1 | 260.4 |
| 8,192 | 261.1 | 264.1 |
| 16,384 | 367.9 | 369.7 |

### Four replicas of 8 shards, one per node

| Tokens per GPU | Cards per node | One node: step (ms) | 2 replicas: step (ms) | 4 replicas: step (ms) |
|---|---|---|---|---|
| 4,096 | 8 | 115.2 | 130.1 | 135.3 |
| 8,192 | 8 | 171.9 | 185.3 | 190.0 |
| 16,384 | 8 | 309.4 | 320.1 | 323.9 |
| 4,096 | 1 | 115.2 | 194.6 | 210.9 |
| 8,192 | 1 | 171.9 | 222.7 | 233.2 |
| 16,384 | 1 | 309.4 | 357.1 | 366.9 |

**Two replicas of 16 shards** (each replica is two nodes), 8 cards: the 16-shard step plus what two replicas of 8 cost over one node: 132.4 ms at 4,096 tokens, 187.3 ms at 8,192 tokens.

**The 8B on 32 shards**, one 4,096-token sequence per GPU: the step's collectives take 1.15 times as long in isolation as on 16, so the exposed 20.7 ms (mean; 24.2 on the most exposed GPU) become 23.7 (27.7), the optimizer saves half its time, and the step goes from 517 to **513 ms**.

**The 8B's other layouts on 32 GPUs.** Four replicas of 8 shards: the two-replica step (547 ms) plus the growth of the exposed time two replicas added over 16 shards: **551 ms**. Four shards of 8-way tensor parallelism and a 4-stage pipeline of 8 shards keep their groups inside a node as they did on 16 GPUs: unchanged, **693** and **830 ms**.

## 2026-12-25 · Control added during the Stage 4 session: this cluster's own 16-shard profiles

Written at 11:49 UTC on Dec 25, after block `w32a` (32 shards, 8 cards: six timed runs, three profiles) and before
the three profiles it predicts (block `refp`: 16 shards on this cluster's first two nodes at 4,096, 8,192 and
16,384 tokens per GPU, 8 cards).

What was measured: the 32-shard profiles show less exposed communication than the 16-shard profiles of Dec 24
at the two smaller sizes: 38.5 ms (mean of GPUs) against 49.3 at 4,096 tokens and 22.6 against 25.9 at 8,192;
more at 16,384 (16.0 against 13.3). The frozen forecast said exposure grows at every size and called itself
wrong otherwise: it is wrong at 4,096 and 8,192 as written, and the steps there came in below forecast (119.3
against 133.1 ms, 176.1 against 181.6). But the comparison is between two clusters: no 16-shard profile exists
on this one. The run list had only timed references.

Prediction for the three 16-shard profiles on this cluster:
1. They show what Dec 24's showed, within 10%: about 49, 26 and 13 ms of exposed communication (mean of GPUs).
   Basis: pinned 16-GPU steps reproduced within 0.1% on a second cluster on Dec 25. Then the drop at small
   token counts belongs to 32 shards, not to the cluster, and needs an explanation from the traces (each GPU's
   piece of every message is half as large).
2. Wrong if this cluster's 16 shards expose 42 ms or less at 4,096 tokens: then exposure differs between
   clusters by more than the effect being measured, and the rule can only be scored with profiles from one
   cluster, which these three then provide.

## 2026-12-25 · Scorecard for the Stage 4 forecast (32 GPUs) and its control

Written at 12:57 UTC on Dec 25, after the session (37 rows, 13 profiles). Every number is from [WIDE.md](WIDE.md),
generated by `python -m analysis.wide_report` from `data/`. The frozen block, the calibrated block and the
control are untouched. Steps are the mean of two runs' medians where two exist. "Same cluster" is 16 shards on
this cluster's first two nodes.

| # | Frozen forecast | Measured | Verdict |
|---|---|---|---|
| 1 | A step's collectives among 32 GPUs take 1.34 times as long as among 16 with 8 cards, 1.04 with one (right if 1.15 to 1.6 and 1.0 to 1.1) | 1.29 and 1.04 against Dec 25's 16-GPU sweeps; 1.32 with 8 cards against this cluster's own | Held. The ring model stands for the shards' collectives. For the all-reduce between replicas it was too pessimistic: 1.35 and 1.21 against 1.78 and 1.53 |
| 2 | 32 shards against the same cluster's 16: 1.13, 1.04, 1.01 times the step at 4,096, 8,192, 16,384 tokens per GPU (133, 182, 315 ms) | 1.035, 1.007, 1.005 (120.8, 176.3, 316.9 ms) | Not wrong by the stated test, but too high where it mattered: measured 9.3% below the forecast at 4,096, 2.9% below at 8,192, 0.5% above at 16,384 |
| 3 | Most exposed GPU waits 52%, 20%, 6.2% of the step; at 16,384 between 4.7% and 8%; wrong if below the 16-GPU share at any size | 29.1%, 12.8%, 5.7%. 16 GPUs: 34.6%, 14.3%, 4.7% on Dec 24; 30.3%, 10.5%, 5.1% on this cluster | Wrong as written at 4,096 and 8,192 against Dec 24's profiles; against this cluster's, below at 4,096 only. The 16,384 range held. 32 GPUs do not get under 5% at 16,384, as forecast |
| 3a | The rule behind it: exposed time grows by the growth of the isolated time (1.34x) | Same cluster, mean of GPUs: 38.5 against 39.4 ms (0.98x), 22.6 against 17.8 (1.27x), 16.0 against 14.7 (1.09x) | Missed at two of three sizes. The rule fitted the card dial; it does not carry over to doubling the GPUs |
| 4 | Below 4,096 tokens the floor rises about 14 ms: 106, 110, 111 ms at 512, 1,024, 2,048 (right if 100 to 125) | 103.1, 94.7, 104.1 ms; the two 1,024 runs were 90.7 and 98.6 | Held at 512 and 2,048. Missed at 1,024, the one point whose two runs disagree by 8 ms |
| 5 | One card per node: 259, 264, 369 ms, what 16 GPUs cost (wrong if more than 10% off) | 258.9, 267.7, 371.5 ms | Held, within 1.5% |
| 6a | Four replicas, 8 cards: 142, 196, 329 ms; their cost over one node 1.2 to 2.5 times two replicas'; behind 32 shards | 136.8, 192.4, 329.3 ms; 21.6, 20.2, 19.1 ms over one node, 1.45, 1.51, 1.78 times two replicas'; behind 32 shards at every size | Held. The calibrated block is closer: 135, 190, 324 |
| 6b | On one card at 8,192 tokens four replicas (250 ms) beat 32 shards (264) | 282.3 ms against 267.7 | Missed, and the order did not flip: 13% over the frozen forecast, 21% over the calibrated one |
| 6c | Two replicas of 16 shards land between: 132, 187 ms at 4,096, 8,192 | 127.6, 182.6 ms, between 32 shards and four replicas | Held, 3.7% and 2.5% under |
| 7 | The 8B: 32 shards 512 ms (right if 480 to 560), four replicas 555, tensor parallel 693, 4-stage pipeline 830 (right if within 6%) | 518.9, 559.8, 692.4, 824.1 ms | Held, all within 1.3%. Most exposed GPU on 32 shards: 30.8 ms, 6.0% (forecast about 26 ms) |
| 8 | The references reproduce within 3% of Dec 25's steps | One node 115.2, 172.3, 310.2 ms (115.2, 171.9, 309.4); 16 shards 116.6, 175.0, 315.3 (117.5, 173.9, 312.0) | Held, within 1.1% |
| 9 | Loss: three layouts within 1.5% of each other, first-step losses differ; wrong if any pair is more than 3.1% apart | 5.37136 (32 shards), 5.40366 (four replicas, +0.60%), 5.39947 (16 shards, +0.52%). First step on rank 0, same four sequences: 12.31455 against 12.31251 | Held |
| Control | This cluster's 16-shard profiles show Dec 24's exposure within 10% (49, 26, 13 ms); wrong if 42 ms or less at 4,096 | 39.4, 17.8, 14.7 ms | Wrong. Dec 24's cluster showed 25% and 46% more exposed time than this one at 4,096 and 8,192 tokens, although the timed steps agree within 1.1% |

What the results say.

- **Doubling the GPUs from 16 to 32 is nearly free for the 1B on 8 cards.** The collectives take a third
  longer when timed alone, and the step grows by 3.5%, 0.7% and 0.5%. Almost all of the added time hides.
  The forecast assumed the added time would be exposed in proportion; it was not.
- **Why the rule failed is not explained yet.** It was calibrated by taking cards away, which slows the part of
  a collective that is bound by bandwidth. Twice the GPUs mostly adds hops (fixed cost per message, 41% of a
  1B layer's gather). The two kinds of slowness evidently do not expose in the same way. To be checked in the
  traces, which exist for both GPU counts on this cluster.
- **Where bandwidth binds, the forecast was right.** One card per node: within 1.5% at all three sizes. The
  8B, whose messages are large: within 1.3% in four layouts.
- **Replicas on one card were underestimated again** (Dec 25 scorecard line 10 was the same miss on two
  replicas): 282 ms against 250 forecast. Scaling two replicas' cost by the all-reduce's isolated time does
  not capture it.
- **Exposed time in a profile is not portable between clusters.** Same layout, same pinning, timed steps within
  1.1%, exposed time 25% and 46% apart at 4,096 and 8,192 tokens. Comparisons of exposure belong inside one cluster.

## 2026-12-25 · Stage 6 forecast: what hidden communication costs the compute beside it (written about 14:15 UTC, before any run of the session)

One node, 8 H100s, run list `runs/s6.sh`. Nothing of this session has run. The session tests one claim from the
profiles: a matrix multiply takes longer when an NCCL kernel runs beside it on the same GPU.

What is known, all from profiles (`notes/QUESTIONS.md`, section 4):

- Inside one run, the same multiply beside an NCCL kernel against the same multiply alone: 1.25 to 1.36 times on
  the two- and four-node clusters (the 8B, and the 1B at 16,384 tokens per GPU), 32 to 76 call positions a profile.
- Against one GPU training alone on Stage 2's node at 4,096 tokens per GPU: multiplies with no NCCL beside them
  take 0.995 to 1.013 times as long as on one GPU (179 to 191 of 243 call positions), multiplies beside NCCL
  1.52 to 1.59 times (93 to 112 positions). Of the eight-shard step's 8.6 ms of extra multiply time,
  6.4 ms sits in calls beside NCCL, 1.4 ms in calls partly beside, 0.2 ms in calls with none.
- Not known: whether it shows without a profiler, whether it is NCCL or any second kernel, whether a GPU's
  neighbours matter, and what one GPU alone does at 16,384 tokens (no such profile exists).

### The benchmark (`bench/contend.py`): the block's multiplies timed with CUDA events, no profiler

| # | Prediction | Wrong if |
|---|---|---|
| 1 | All eight GPUs multiplying at once (`alone`) against GPU 0 by itself (`alone1`): the same, within 2% | more than 3% apart |
| 2 | Multiplies wholly beside a train of all-gathers: 1.35 to 1.65 times the same multiplies alone for the 1B at 4,096 tokens, 1.2 to 1.45 for the 1B at 16,384 and for the 8B at 4,096 | under 1.15 for any of the three: the profiles' effect does not reproduce in a direct test |
| 3 | Beside a train of reduce-scatters: slower as well, 1.2 to 1.7 times. No separate evidence for this one | under 1.1 |
| 4 | Beside a train of plain copies inside the GPU: less than half the all-gather's slowdown (a guess about the mechanism: NCCL's kernels hold part of the GPU's processors busy for as long as they run, a driver copy does not) | the copy slows the multiplies as much as the all-gather does: then it is any second kernel, not NCCL |
| 5 | GPU 0 multiplying while the other seven all-gather among themselves (`neighbours`): no effect, within 2% of `alone` | more than 3% slower: the cost is not confined to the GPU that communicates |
| 6 | Multiplies of the same bursts that ran after the train had ended (`rest`): within 3% of `alone` | more than 5% slower: the cost outlasts the overlap |
| 7 | The train is slowed in turn: 1.05 to 1.5 times its time alone. No evidence behind the range | the train is not slower at all, or more than twice as slow |

### Timed training runs, no profiler

| # | Prediction | Wrong if |
|---|---|---|
| 8 | Eight independent one-GPU runs at once against one alone: the step is the same within 2% at 4,096 and at 16,384 tokens (GPU 0 against itself, and the median of the eight) | more than 3% slower: eight busy GPUs cost something by themselves, and block `dose` runs |
| 9 | References reproduce: eight shards 115 and 310 ms at 4,096 and 16,384 tokens (Dec 25: 115.2 and 310.2), one GPU alone 131 to 140 and 320 to 332 ms (earlier: 133.0 to 138.6 and 325) | more than 4% outside |

### Profiles of twelve steps, each multiply against the same multiply on one GPU alone, this machine

| # | Prediction | Wrong if |
|---|---|---|
| 10 | 4,096 tokens: in the eight-shard step, multiplies with no NCCL beside them within 2% of one GPU alone, multiplies beside NCCL 1.35 to 1.65 times; the step's multiplies take 6 to 10 ms more than one GPU's (Stage 2: 8.6) | no-NCCL calls more than 3% slower, or the extra outside 5 to 12 ms |
| 11 | Eight independent GPUs, 4,096 tokens: every GPU's multiplies per step within 2% of one GPU alone | any GPU more than 3% slower |
| 12 | 16,384 tokens: one GPU alone spends 152 to 162 ms a step in multiplies (four times the 38.1 ms of 4,096 tokens, or slightly more); the eight-shard step 8 to 20 ms more (Stage 2 and Dec 25: 170 to 173 ms, of which 47.6 ms beside NCCL); multiplies beside NCCL 1.2 to 1.45 times | one GPU under 150 or over 166 ms, or the ratio outside 1.15 to 1.6 |

What each outcome would mean. If 2 holds with 1, 5 and 8: hidden communication is paid for by the compute on the
same GPU, at about a quarter of the hidden time (8 of 34 ms at 4,096 tokens on Stage 2's node), and the hide threshold is where exposed time ends but
not where the cost of communication ends. If 2 fails while 10 holds: the effect needs something a training step
has and the benchmark lacks, and the claim stays "seen in profiles". If 8 or 11 fails: part of what the profiles
show is eight GPUs working at once, and Stage 2's above-linear scaling needs another look.

## 2026-12-25 · Added during the Stage 6 session (15:50 UTC), before the `paused` block: a GPU is briefly slower after a burst

Seen in the benchmark files already synced: at 16,384 tokens GPU 0's burst takes 32.8 to 33.6 ms when it follows
its own `alone1` burst with no gap, the other seven GPUs' 30.3 to 31.4 ms, and GPU 0's own burst 30.8 to 31.0 ms
after a rest; with short trains (no rests between conditions) `alone1` and `neighbours` come out 2% to 16% slow.
Reading (mine, untested): a GPU that has just run flat out for some tens of milliseconds is a few percent slower
for a while, whatever runs beside it. The block repeats the benchmark with every GPU idle for 200 ms before each
repetition, with the default trains and with short ones.

| # | Prediction | Wrong if |
|---|---|---|
| 13 | With the pause, GPU 0's `alone` burst is within 2% of the other GPUs' median at all three shapes | still 5% or more slower: the reading above is wrong |
| 14 | With the pause, `alone1` and `neighbours` are within 2% of `alone` for both train lengths | more than 3% off |
| 15 | With the pause, multiplies beside a train: within 0.06 of the first run's ratios for reduce-scatter and copy, which already started rested (1.62, 1.36, 1.40 and 1.70, 1.19, 1.83) | more than 0.1 away |
| 16 | With the pause and short trains, multiplies that began after the train had ended are within 3% of `alone` (prediction 6, now testable) | more than 5% slower |

## 2026-12-25 · Stage 6 scorecard (written after the session; the two forecast blocks above are unchanged)

Measured numbers are in `notes/CONTENTION.md` (generated). Fifteen of sixteen held; the one that failed is the
guess about the mechanism.

| # | Predicted | Measured | Verdict |
|---|---|---|---|
| 1 | Eight GPUs multiplying at once against GPU 0 by itself: within 2% | 1.004, 1.008, 1.009 (run 1), the same in run 2; 1.006 to 1.009 with the pause | held |
| 2 | Beside all-gathers: 1.35 to 1.65 (1B, 4,096 tokens), 1.2 to 1.45 (1B at 16,384; 8B at 4,096) | 1.59, 1.33, 1.44 (run 1); 1.59, 1.31, 1.43 (run 2); 1.58, 1.25, 1.38 with the pause | held |
| 3 | Beside reduce-scatters: 1.2 to 1.7 | 1.62, 1.36, 1.40; with the pause 1.63, 1.35, 1.39 | held |
| 4 | Beside plain copies: less than half the all-gather's slowdown | 1.70, 1.19, 1.83; with the pause 1.71, 1.18, 1.82. More than the all-gather's slowdown at 4,096-token shapes (1.2 and 2 times it), 0.6 to 0.74 of it at 16,384 | **wrong**: a second kernel of any kind does it, not NCCL in particular |
| 5 | GPU 0 while its neighbours all-gather: within 2% of alone | 1.003, 1.006, 1.009; with the pause 1.002, 1.006, 1.008 | held |
| 6 | Multiplies after the train has ended: within 3% of alone | Not testable with the default trains (they outlast the burst). With short trains and the pause: 1.001 to 1.020 over 1 to 72 positions | held (as prediction 16) |
| 7 | The train is slowed in turn: 1.05 to 1.5 times | 1.12 to 1.38 times across the nine pairs, with the pause | held |
| 8 | Eight independent one-GPU runs against one alone: the step within 2% | 137.7 against 137.4 ms and 138.2 against 136.5 ms at 4,096 tokens (1.003, 1.012); 326.8 against 328.6 ms at 16,384 (0.995). GPU 0 against itself: 1.004, 1.011, 1.000 | held; block `dose` not run |
| 9 | Eight shards 115 and 310 ms; one GPU alone 131 to 140 and 320 to 332 ms | 115.9 and 115.5; 311.8; 137.4 and 136.5; 328.6 | held |
| 10 | 4,096 tokens: no-NCCL calls within 2% of one GPU alone, calls beside NCCL 1.35 to 1.65, 6 to 10 ms extra per step | 1.019 (195 positions), 1.587 (185 positions), 9.4 ms | held (the first at its edge) |
| 11 | Eight independent GPUs: every GPU's multiplies within 2% of one GPU alone | 36.8 to 37.8 ms against 37.3 ms | held |
| 12 | 16,384 tokens: one GPU 152 to 162 ms of multiplies; eight shards 8 to 20 ms more; beside NCCL 1.2 to 1.45 | 155.1 ms; 15.7 ms more; 1.342 (108 positions). The one-GPU profile fitted in memory | held |
| 13 | With the pause, GPU 0's `alone` burst within 2% of the other GPUs' | 1.002 to 1.008 (1.07 to 1.10 without it at the two 30 ms shapes) | held |
| 14 | With the pause, GPU 0 by itself and with neighbours communicating within 2% of alone, both train lengths | 1.002 to 1.009 | held |
| 15 | With the pause, reduce-scatter and copy within 0.06 of run 1 | at most 0.01 away | held |
| 16 | With the pause and short trains, multiplies after the train within 3% of alone | 1.001 to 1.020 | held |

Not predicted: a GPU that has just run a 30 ms burst is 7 to 10% slower in the next one if no pause separates them
(prediction 13's block was added because of it). No calls with NCCL beside them at 16,384 tokens were predicted to
be slower than one GPU alone without it: they are 1.028 times as slow (221 positions, 2.5 ms a step).

## 2026-12-28 · FP8 controls (experiment T9), written about 09:25 UTC, before any run of the session

One H100, run list `runs/s7.sh`, the 1B at four sequences of 4,096 tokens (16,384 tokens a step), as in the Dec 22
ladder. Nothing of this session has run and no machine exists. The session separates two things the Dec 22 pair
(compiled BF16 against rowwise FP8) could not: which layers were converted, and one compiler setting.

What is known (Dec 22 rows `t2-compile-flex-b4-r*`, `t2-fp8-flex-b4-r*`, their profiles, `notes/FP8.md`):

- Compiled BF16 304.3 to 305.2 ms a step (53,680 to 53,836 tokens/s). Rowwise FP8 on all 81 linear layers 382.5 to
  382.8 ms (42,806 to 42,830): 1.255 times the step. Loss after 400 steps 6.27312 and 6.31997; baseline 6.26305.
- In the profiles the linear layers' multiplies fell from 154.36 to 84.13 ms (70.23 saved) and the rest of the GPU's
  work grew by 155.84 ms.
- torchao's size filter would keep 33 of the 81 layers in FP8 (the feed-forward's first and third layers and the
  head) and leave 48 in BF16. By the bare multiply rates the 33 hold 46.8 ms of the 72.4 ms the multiplies could
  save and 60% of the elements that are converted.
- TorchTitan's own switch for that filter converts no layer at all in v0.3.0 (found today on a laptop). The filtered
  recipe here calls torchao's function directly and passes the names it rejects as a skip list
  (`configs.recipes.fp8_small_layers`).
- For the rowwise recipe TorchTitan turns on `emulate_precision_casts` for the whole compiled model. Its cost has
  never been measured. It is on in every FP8 run here, filtered or not.

My estimate for the filtered run, stated so it can be wrong: if the extra work is proportional to the elements
converted, the 33 layers cost 0.60 × 155.84 = 93.5 ms and save 46.8 × (70.23 / 72.4) = 45.4 ms, a net 48 ms in a
profiled step, about 46 ms in a timed one: a step near 351 ms, still 15% slower than compiled BF16. torchao's
comment on its filter implies the opposite sign for exactly these layers on this GPU.

| # | Prediction | Wrong if |
|---|---|---|
| 1 | The anchors repeat on this card: compiled BF16 293 to 317 ms and all-layer FP8 367 to 398 ms (Dec 22 within 4%, the spread seen between rented H100s), and their ratio 1.22 to 1.29 (Dec 22: 1.255) | the ratio is outside 1.20 to 1.31: then Dec 22's result belongs to that machine and everything below is read against today's anchors only |
| 2 | FP8 on the 33 filtered layers is faster than on all 81 and still slower than compiled BF16: 335 to 368 ms a step, 1.10 to 1.21 times today's compiled BF16 | at or under 1.01 times compiled BF16: the filter was the whole story, torchao's thresholds hold for this model and my proportional estimate is wrong. Or within 2% of all-layer FP8: the 48 small layers were not what cost |
| 3 | Compiled BF16 with `emulate_precision_casts` on: 0 to 3% slower than without. A guess: I have no evidence for the size, only that the kernels which grew in the FP8 profile are named after the scaling operations | more than 5% slower: a real part of FP8's loss is the compiler setting, not FP8. Or more than 1% faster |
| 4 | Peak allocated memory of the filtered run between the two anchors, 51 to 55 GiB (Dec 22: 47.03 compiled BF16, 57.00 all-layer FP8; 60% of the converted elements remain) | outside 49 to 57 GiB |
| 5 | Loss after 400 steps, against today's baseline: filtered FP8 within 1% (between compiled BF16's +0.16% and all-layer FP8's +0.91% on Dec 22); the compiler setting moves compiled BF16's loss by less than 0.1% of itself | filtered FP8 more than 1% from the baseline, or further than all-layer FP8 |
| 6 | Today's baseline, compiled BF16 and all-layer FP8 losses within 0.2% of Dec 22's (6.26305, 6.27312, 6.31997): same seed, data and software on another card | more than 0.5% apart: the loss comparison across sessions is not usable and only today's pairs count |
| 7 | Filtered profile: 243 matrix-multiply kernels a step as before, 99 of them from the FP8 family (`nvjet_sm90_qqtst`, three for each of 33 layers); the linear layers' multiplies take 105 to 113 ms (154.36 less about 45) | a different count of FP8 kernels: the recipe did not convert what it says, and the run is void whatever its row says |
| 8 | The bare multiplies and the copy rate on this card (`data/ceilings/s7-t0a.json`) within 3% of Dec 22's 762 and 1,396 TFLOP/s and 2.98 TB/s | more than 5% apart |

How the result will be read, fixed now. Take today's compiled BF16 as 1. If the filtered run lands under 1.01, the
article's "two runs I didn't do" becomes "the filter fixes it, and TorchTitan's switch for it is broken". If it
lands where I predict, the conclusion stands with one more leg under it: at 16,384 tokens a step rowwise FP8 costs
more than it saves on this model even on the layers torchao picks. Prediction 3 decides how much of either is the
compiler setting. A row is recorded only if the run reports the layer count and setting its name claims
(`bench/record.py`, T9), so a mislabelled run cannot enter the table.

## 2026-12-28 · Added during the FP8 session (09:53 UTC), before the `where` block: which layers carry the cost

Known at this point (timed rows of this session, not yet scored): compiled BF16 305.6 ms, all-layer FP8 381.3 ms
(+75.7), FP8 on the 33 filtered layers 385.7 ms (+80.1: slower than all 81, prediction 2 is wrong), the compiler
setting alone 306.1 ms (+0.5). Peak memory 47.0, 57.0 and 62.0 GiB for compiled BF16, all-layer and filtered FP8.
The profiles and loss runs of this session have not been read. Three more recipes, each three timed runs, the
count of FP8 layers checked by the recorder as before:

- `fp8-small`: FP8 on exactly the 48 layers the size filter would leave in BF16.
- `fp8-head`: FP8 on the output head alone (2,048 to 128,256), 1 layer.
- `fp8-nohead`: FP8 on the 80 layers inside the blocks, the head in BF16.

Why the head: TorchTitan compiles each block, not the head, so the head's conversions would run as separate
kernels. Its output's gradient is 16,384 x 128,256 = 2.1 billion elements, converted twice a step, and the recipe
scales in FP32 (8.4 GB each time). The Dec 22 FP8 profile has about 69 ms a step of plain FP32 multiply, clamp,
convert and copy kernels that the compiled BF16 profile lacks or has far less of. That is a reading of kernel
names, not an attribution.

| # | Prediction | Wrong if |
|---|---|---|
| 9 | `fp8-small`: if costs add up layer by layer, 381.3 - 385.7 + 305.6 = 301 ms. I predict 296 to 310 ms, within 3% of compiled BF16 either way | 315 ms or more: the costs do not add, and the small layers lose by themselves as torchao says |
| 10 | `fp8-head`: 345 to 380 ms, 40 to 75 ms over compiled BF16: the head alone carries more than half of all-layer FP8's 75.7 ms | under 25 ms over compiled BF16: the head is not special and the reading of the kernel names is wrong |
| 11 | `fp8-nohead`: 300 to 335 ms, at most 30 ms over compiled BF16, and faster than every other FP8 recipe here except possibly `fp8-small` | more than 45 ms over compiled BF16: the cost sits in the blocks after all |
| 12 | The two gaps add up: (`fp8-head` - compiled BF16) + (`fp8-nohead` - compiled BF16) is 60 to 90 ms, against 75.7 for all 81 | outside 50 to 100 ms: the layers interact and a split by layer does not explain the total |

Added at 10:18 UTC, before two more profiles (`fp8-head`, `fp8-nohead`; the three timed splits above are in and
not yet scored here). Not a forecast of a number: an expectation to check. In today's all-layer FP8 profile only
two kernels a step outside the multiplies run longer than 2 ms that compiled BF16 lacks: two copies of an FP8
tensor, 8.5 ms each. I expect both in the head-only profile and neither in the profile without the head. I do
not know what the rest of the head's cost is made of; that is what the profile is for.

## 2026-12-28 · Scorecard for the FP8 controls (written after the session; the blocks above are unchanged)

Generated tables: `notes/FP8_CONTROLS.md`, sections 7 and 9 (`python -m analysis.fp8_controls`).

| # | Predicted | Measured | Verdict |
|---|---|---|---|
| 1 | anchors repeat, ratio 1.22 to 1.29 | 305.6 and 381.3 ms, 1.248 | held |
| 2 | filtered FP8 335 to 368 ms, faster than all-layer | 385.7 ms, slower than all-layer | **wrong** |
| 3 | the compiler setting alone 0 to 3% slower | +0.2% | held |
| 4 | filtered FP8's peak memory 51 to 55 GiB | 62.00 GiB | **wrong** |
| 5 | filtered FP8's loss within 1% and no further than all-layer's; the setting moves the loss under 0.1% | +0.92% against +0.90% for all-layer; +0.081% | **wrong** by its own line (further than all-layer, by 0.02 points) |
| 6 | losses within 0.2% of Dec 22's | +0.000%, +0.000%, -0.005% | held |
| 7 | filtered profile: 144 + 99 matrix kernels, 105 to 113 ms | 144 + 99, 107.90 ms | held |
| 8 | bare rates within 3% of Dec 22's | -1.9%, -3.1%, -0.2% | missed by 0.1 point on the FP8 multiply, short of the 5% line |
| 9 | FP8 on the 48 small layers 296 to 310 ms | 309.8 ms | held (at the edge) |
| 10 | the head alone 40 to 75 ms over compiled BF16 | +60.8 ms | held |
| 11 | the 80 block layers at most 30 ms over | +14.3 ms | held |
| 12 | head and blocks add up to 60 to 90 ms | +75.0 ms (all 81: +75.7) | held |

The first forecast's central claim was wrong, and usefully: I assumed the cost of the conversions was spread over
the layers in proportion to the elements converted. It is not. One layer, the output head, carries 80% of it. The
second set of predictions was written after seeing that the filter had not helped and before the runs that
located the cost; all four held. The expectation written before the last two profiles also held: the long copies
of an FP8 tensor are in the head-only profile (3 a step, 17.4 ms) and absent without the head.


## 2026-12-28 · The head, compiled (experiment T10), written about 10:44 UTC, before any run of the session

One H100, run list `runs/s8.sh`, the 1B at 16,384 tokens a step as before. Nothing of this session has run and no
machine exists. Dec 28's runs found that FP8 on the output head alone costs 60.8 ms a step, and left one thing
open: the head is both the largest layer (its gradient has 2.1 billion elements) and the only linear layer
TorchTitan does not compile. This session moves each of the two the other way.

- `*-chead`: the head compiled as well, by the same call TorchTitan makes for a block (`harness/trainer.py`,
  `compile_head`). Run with no FP8, with FP8 on the head alone, and with FP8 on all 81 layers.
- `fp8-blocks-eager`: nothing compiled (the fused-optimizer rung, 339.9 ms and 61.0 GiB on Dec 22), FP8 on the 80
  layers inside the blocks. Their conversions then run as plain kernels, as the head's did.

What is known (`notes/FP8_CONTROLS.md`): compiled BF16 305.6 ms; FP8 on the head alone 366.3 (its multiplies 15.4
ms faster, plain kernels +80.6 ms, 16.8 ms per billion elements converted); FP8 on the 80 block layers 319.8
(multiplies -58.5 ms, other compiled kernels +78.4 ms, 3.4 ms per billion). Peak memory 47.0 GiB compiled BF16, 63.0
with FP8 on the head alone.

My reading, stated so it can be wrong: it is the compilation, not the size. Both kinds of tensor are far larger
than any cache, so a pass over either moves at the memory's rate; what differs is how many passes there are and
whether they go through FP32.

| # | Prediction | Wrong if |
|---|---|---|
| 1 | Anchors repeat: compiled BF16 300 to 311 ms, FP8 on the head alone (head not compiled) 359 to 374 ms, 55 to 66 ms apart | the gap is outside 50 to 72 ms |
| 2 | Compiling the head with no FP8 changes nothing: within 1% of compiled BF16 | more than 2% either way |
| 3 | FP8 on the head alone with the head compiled: between 5 ms faster and 20 ms slower than compiled BF16 (central +5), against +60.8 uncompiled. At the blocks' rate the 4.8 billion elements would cost 16 ms and the multiplies save 15 | more than 40 ms slower: the head's size is what costs, compiled or not. If the head does not compile with FP8 at all, that is the result and it is reported as such |
| 4 | FP8 on all 81 with the head compiled: 8 to 36 ms slower than compiled BF16 (the blocks' 14.3 plus the head's). Still no win | at or under compiled BF16: rowwise FP8 wins at this size once everything is compiled, and the first article's conclusion is wrong |
| 5 | Its peak memory: 40 to 50 GiB (the 16 GiB the uncompiled head added does not appear) | over 55 GiB |
| 6 | Nothing compiled: the fused BF16 rung repeats at 333 to 347 ms, and FP8 on the 80 block layers is 230 to 420 ms slower than it. At the head's uncompiled rate, 16.8 ms per billion over 22.9 billion elements is 385 ms, less the multiplies' 58 | under 120 ms slower: unfused conversions are much cheaper on block-sized tensors than at the head, so size matters after all. An out-of-memory failure is recorded as the result, not retried at another size |
| 7 | Profiles: with the head compiled, the copies of an FP8 tensor (3 a step, 17 ms) are gone and plain kernels grow by under 10 ms against compiled BF16 with the head compiled | plain kernels still grow by more than 40 ms |
| 8 | Loss after 400 steps: the baseline is 6.26305 again; FP8 on all 81 with the head compiled within 1% of it; compiled BF16 with the head compiled within 0.2% of 6.27312 | the baseline differs in the fourth decimal, or either other limit is passed |

How the result will be read, fixed now: a two-by-two table of milliseconds per billion elements converted. Head not
compiled 16.8 and blocks compiled 3.4 are measured. If the head compiled lands near 3 to 5 and the blocks
uncompiled near 13 to 21, the cost follows compilation. If the head stays dear compiled, or the blocks stay cheap
uncompiled, it follows size and my reading is wrong.

### Added during the head session (11:10 UTC), before the `eager`, `trace` and `loss` blocks

Measured so far (anchors and `head`, 15 rows): compiled BF16 308.0 ms; FP8 on the head alone 368.3 with the head
uncompiled and 300.4 with it compiled; BF16 with the head compiled 308.8; FP8 on all 81 with the head compiled
316.1. FP8 on the head alone with the head compiled is the first FP8 recipe faster than compiled BF16, which the
plan did not expect, so it gets a loss run that the plan did not have: `s8-fp8-head-chead-flex-b4-loss`, 400 steps
against the same baseline. By this project's rule it counts as an optimization only if that loss is within 1%.

| # | Prediction | Wrong if |
|---|---|---|
| 9 | Loss of FP8 on the head alone (head compiled) after 400 steps: 0.1% to 0.9% above the baseline's. All-layer FP8 was +0.90% in the morning and compilation alone +0.16%, so one FP8 layer should sit between | above 1%: the recipe is faster but does not count |

Nothing else changes: `eager`, `trace` and the other two loss runs as planned.

### Scorecard for the head session (written 11:40 UTC on Dec 28, after the runs; generated table in [FP8_HEAD.md](FP8_HEAD.md))

| # | Predicted | Measured | Verdict |
|---|---|---|---|
| 1 | Anchors: FP8 on the head alone 55 to 66 ms above compiled BF16 | 308.0 and 368.3 ms, +60.4 | held |
| 2 | Compiling the head with no FP8: within 1% | +0.8 ms, +0.3% | held |
| 3 | FP8 on the head alone, head compiled: 5 ms faster to 20 ms slower than compiled BF16 | 300.4 ms, 7.6 ms faster | outside the range on the fast side; the reading behind it held, the size of the effect did not |
| 4 | FP8 on all 81, head compiled: 8 to 36 ms slower | 316.1 ms, +8.2 | held, at the edge (against BF16 with the head compiled it is +7.4) |
| 5 | Its peak memory 40 to 50 GiB | 41.00 | held |
| 6 | Nothing compiled: BF16 333 to 347 ms; FP8 on the 80 block layers 230 to 420 ms slower | 343.7; +371.4 | held |
| 7 | Head compiled: no copies of an FP8 tensor, plain kernels grow by under 10 ms | 0 copies, plain kernels unchanged | held |
| 8 | Loss: baseline 6.26305; FP8 on all 81 within 1%; BF16 with the head compiled within 0.2% of 6.27312 | 6.26305; +0.94%; 6.27312 exactly | held |
| 9 | Loss of FP8 on the head alone, head compiled: 0.1% to 0.9% above the baseline | +0.91% | outside the range by 0.01 of a point, inside the 1% rule |

The two-by-two, in ms per billion elements converted: head uncompiled 16.8, head compiled 2.3 (I said 3 to 5),
blocks compiled 3.4, blocks uncompiled 18.5 (I said 13 to 21). The cost follows compilation. What I did not
predict: that FP8 on the head alone would be faster than compiled BF16. I had "still no win" for all 81 and
never wrote a line for the head alone being a win.

