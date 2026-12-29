# Reader guide: where each answer lives

This guide is for readers who want to check a number or ask a follow-up question, and for coding agents asked to do that on their behalf. It maps questions to files, gives the exact run keys, lists the mistakes that are easy to make with this data, and ends with checks that run on a laptop.

Everything here was checked against the released files. The examples in the last section print the numbers shown.

## Read by topic or by experiment

Open [the local index](docs/index.html) in a clone. Use `python3 -m analysis.reader --list` to list the section and figure identifiers, or `python3 -m analysis.reader --search "60.8"` to locate a passage. The tool reads the checked-in HTML and CSV without importing the training stack. Appendix notes are searchable directly in `notes/`.

| Question | Technical report | Lab report |
|---|---|---|
| How were FLOPs, timing and MFU defined? | `report:method` | `lab:setup`, `lab:model` |
| What sets the step floor and the memory ceiling? | `report:single` | `lab:t0`, `lab:t1`, `lab:t2` |
| When do communication and computation overlap? | `report:sharding`, `report:overlap` | `lab:t3`, `lab:after`, `lab:direct` |
| How do bandwidth and rank count affect exposure? | `report:network` | `lab:t4a`, `lab:t4b` |
| How do parallelism and context length affect throughput and loss? | `report:layouts`, `report:pipeline`, `report:context`, `report:validation` | `lab:t5`, `lab:t7`, `lab:t6`, `lab:loss` |
| Why did FP8 change with compiler coverage? | `report:fp8` | `lab:fp8a`, `lab:t9`, `lab:t10` |
| Which predictions failed and what remains open? | `report:evidence` | `lab:scorecard`, `lab:wrong`, `lab:open` |

For example, `python3 -m analysis.reader --section lab:t4a` prints the two-node experiment with its chart values. Use `--figure lab:levels` for a single chart or `--run s8-fp8-head-chead-flex-b4-r1` for the original CSV fields. The [additional tables](notes/EXPERIMENT_TABLES.md) document the batch-six warm-up failure and the 158 mapping warnings per batch-five timing process. Those are distinct from the two allocator retries per step in the probe.

## Rules for an agent answering from this repository

1. Quote a number only with its source: a run key in `data/runs.csv`, a profile file, or a note and section. If the released files cannot support a claim, say so. The section "What the released data cannot recover" lists the common cases.
2. Take step times from `data/runs.csv`. Take shares and kernel times from the profiles. A profiled step is longer than a timed one, and the two come from separate processes.
3. Say how many runs a number rests on. Many multi-node results rest on one timing run or one three-step profile.
4. Compare within one machine. The notes name the same-machine control for each result. Different cards and clusters differ by a few percent on identical work.
5. Read `notes/PREDICTIONS.md` as written. Forecasts are dated blocks, with corrections in later blocks. The repository's history begins at export, so its commit times cannot date a forecast independently.
6. Write regenerated reports to a scratch file. Never redirect a report command over a file in `notes/`. Two reports lose sections without the original traces.
7. Loss values are a parity check over 400 steps on one seed. They do not show equal convergence, and across 8B layouts they are confounded by different initial weights.

## Setup

Python 3.11 and [uv](https://github.com/astral-sh/uv). No GPU, model weights, token data or account is needed.

```bash
uv sync --frozen --python 3.11
uv run --frozen pytest -q
```

`tests/test_article_claims.py` recomputes the headline comparisons from the released measurements. The Python examples at the end of this guide use only the standard library and run with any `python3` from the repository root.

## The files

| Path | Holds |
|---|---|
| `docs/report/` and `docs/lab/` | Standalone technical and chronological editions. Use `docs/index.html` as the local entry point. |
| `analysis/reader.py` and `reporting/` | Extract sections, plots or run records and rebuild the pages. |
| `data/step_times.json` | Eleven rank-zero series retained for the small-batch plot, 60 measurements each. |
| `notes/EXPERIMENT_TABLES.md` | Transcribed estimates and measurements. The capacity warning counts and batch-six failure summarize logs that are excluded from the release. |
| `data/runs.csv` | 335 rows, one per recorded run. The schema is in `DATA.md` and `bench/record.py`. |
| `data/breakdowns/<key>.json` | Per-rank summary of a profile: time per kernel category, exposed and overlapped communication, idle time. `<key>` is the run key without `-rN`. |
| `data/breakdowns/aligned/<key>.rank0_trace.json` | The one-GPU profiles (T2, T9, T10), with GPU events tied to their step. Use these for one-GPU comparisons. |
| `data/breakdowns/comm/<key>.json` | Every collective of every profiled step on every rank: operation, start, end, and how much of it overlapped computation, in microseconds. |
| `data/calls/<key>/rankN.csv` | Every matrix multiply of a profile: step, position in the step, duration, and the fraction of it that overlapped an NCCL kernel. |
| `data/contend/*.json` | The contention benchmark (T8): multiplies timed with CUDA events, alone and beside collectives. |
| `data/ceilings/*.json` | Bare matrix multiply, copy and loader rates on the first and second one-GPU cards. |
| `data/memory/s1-b4.json`, `s1-b5.json` | Allocator readings at seven points of a step, batch four and batch five, in bytes. |
| `data/nvlink*`, `data/ib*` | Collective bandwidth by message size: inside a node, and between nodes with 8, 4, 2 or 1 network cards. |
| `data/fp8_kernels.json`, `data/fp8_head_kernels.json` | Kernel totals and the longest matrix calls of the FP8 profiles (T9, T10). |
| `notes/*.md` | Generated reports. `notes/PREDICTIONS.md` is the forecast log and is not generated. |
| `CLAIMS.md` | Claim-by-claim keys for the three articles. |

Which calibration folder belongs to which machine:

| Folder | Machine | Used by |
|---|---|---|
| `data/nvlink` | Stage 2 · T3 reference node | `notes/NODE.md` |
| `data/ib` | Stage 3 · T4 on Dec 24 | `notes/CLUSTER.md` |
| `data/ib_proving` | Stage 3 · Initial calibration on Dec 23, no training | Nothing. `notes/PREDICTIONS.md` says so. |
| `data/nvlink_s5`, `data/ib_s5` | Stage 5 · Two nodes (Dec 25, T5, T6, T7 and pinned 1B repeats) | `notes/LAYOUTS.md`, the 32-GPU forecast |
| `data/nvlink_s4`, `data/ib_s4` | Stage 4 · Four nodes (Dec 25) | `notes/WIDE.md`, `notes/QUESTIONS.md` |

## How to read a run key

A key names the session, the layout, the machine size and the batch. A trailing `-r1`, `-r2`, `-r3` marks a repeat. A trailing `-loss` marks a 400-step loss run. Profiles use the key without the repeat suffix.

| Key | Meaning |
|---|---|
| `t1-base-flex-b4-r1` | One GPU, baseline recipe, FlexAttention, four sequences of 4,096 tokens. `t2-` keys are the ladder: `fused`, `cuda_graphs`, `compile`, `fp8`, each keeping the earlier changes. |
| `s1-control-baseline-flex-s1024-t4096-r1` | One-GPU control. `s1024` is the sequence length. `t4096` is tokens per GPU per step. |
| `s2-always-g8-baseline-s1024-t4096-r1` | One node, eight GPUs, eight shards. `always` releases gathered weights after the forward pass. `never` keeps them until backward. `replicate` gives each GPU a full replica. `g1`, `g2`, `g4` use fewer GPUs. |
| `s3-fsdp-n2g16-c8-baseline-s1024-t4096-r1` | Two nodes, 16 GPUs, 8 network cards per node, the 1B. `s3p-` is the same with every rank pinned to its own CPU cores. `s4-` is the four-node cluster. `s5-` is the second two-node cluster. |
| `fsdp`, `hsdp`, `hsdp2` | Every GPU a shard; one replica per node with 8 shards each; two replicas of 16 shards (four nodes only). |
| `node`, `pair`, `gpu` | Controls on the same cluster: one node of eight shards, two nodes of the four-node cluster, one GPU. |
| `s5-tp8-n2g16-c8-8b-s4096-t4096-r1` | The 8B with eight-way tensor parallelism. `tp4`, `tp2` likewise. `pp2m8` is a pipeline of two stages and eight micro-batches. |
| `s5-node-n1g8-c8-fullac-s32768-t32768-r1` | The 1B on one node with full activation checkpointing, one 32,768-token sequence per GPU. |
| `s6-solo-g8-baseline-s1024-t4096-r1-g3` | One of eight independent one-GPU jobs running at once (GPU 3). `s6-solo-g1` is one job alone. |
| `s7-fp8-head-flex-b4-r1` | T9. Recipes: `compile`, `compile-casts`, `fp8`, `fp8-filter`, `fp8-head`, `fp8-nohead`, `fp8-small`. |
| `s8-fp8-head-chead-flex-b4-r1` | T10. `-chead` means the output head is compiled too. `fp8-blocks-eager` has nothing compiled. |

The layout columns say the same thing in numbers: `dp_shard`, `dp_replicate`, `tp`, `pp`. The network card count is in `notes` as `ib_cards=N`. Pinning is in the key (`s3p-`, and every `s4-`, `s5-`, `s6-` run is pinned).

## Question to file

Each entry gives the result, the note that reports it, the run keys, and how the number is formed.

### T0 · Calibration: what the hardware does at best

| Question | Answer | Where |
|---|---|---|
| How fast is a bare matrix multiply? | 762 TFLOP/s in BF16 and 1,396 with FP8 inputs already converted, on the first card. 747 and 1,353 on the second. | `data/ceilings/s1-t0a.json`, `s7-t0a.json`. `notes/RESULTS.md`, "Calibration". `notes/FP8_CONTROLS.md`, section 6. |
| How fast is a copy inside the GPU? | 2.98 TB/s, reads plus writes. | Same files. |
| Is data loading a limit? | No. The loader delivers 270 million tokens per second, and the median wait for a batch is under 0.4 ms in every one-GPU run. | `data_wait_ms_median` in `data/runs.csv`. |
| What do the links carry? | NVLink, 8 GPUs: 300 GB/s for a 128 MiB all-gather, 328 GB/s for a 256 MiB reduce-scatter. InfiniBand, 16 GPUs, 512 MiB all-gather: 308 GB/s with 8 cards per node and 48 GB/s with one. | `data/nvlink`, `data/ib`. `notes/NODE.md` and `notes/CLUSTER.md`, the calibration sections. |

Bandwidth depends on message size. At 64 MiB the InfiniBand all-gather reaches 142 GB/s, under half its rate at 512 MiB. Quote a rate with its size.

### T1 · One GPU, everything off

| Question | Answer | Where |
|---|---|---|
| What is the baseline? | 360.3 ms a step, 45,477 tokens/s, 41.5% MFU at four sequences of 4,096 tokens. Forecast: 25 to 35% MFU. | `t1-base-flex-b4-r1` to `r3`. `notes/RESULTS.md`, "Repeated configurations". |
| Does the largest batch that fits run fastest? | No. Five sequences fit at 72.59 GiB and deliver 30.8% less throughput than four. | `t1-base-flex-b5-r*`, `t1-mem-b*`. |
| Why? | The allocator retries twice per step at batch five and none at batch four. Reserved memory falls from 75.51 to 23.40 GiB across the backward pass and grows again. | `data/memory/s1-b5.json`. `notes/RESULTS.md`, "Allocation diagnostic". |
| Is there a floor under small steps? | Yes. 106.9, 114.0 and 115.3 ms at 512, 1,024 and 2,048 tokens per step. The first forecast said 13 ms at 512. | `s1-control-baseline-flex-s512-t512`, `-s1024-t1024`, `-s1024-t2048`. `notes/RESULTS.md`, "Testing the single-GPU predictions". |

The `s1-control-*` rows have `experiment` set to `T1-control`. They are the one-GPU reference for every distributed comparison at sequence length 1,024.

### T2 · The optimization ladder

| Question | Answer | Where |
|---|---|---|
| What did each change add? | Fused AdamW +6.0%, CUDA graphs −0.8%, compile +12.4%, rowwise FP8 −20.3%, each against the previous rung. | `t2-fused-`, `t2-cuda_graphs-`, `t2-compile-`, `t2-fp8-flex-b4-r*`. `notes/RESULTS.md`, "What each change added". |
| Where did the FP8 step's time go? | Matrix kernels −70.23 ms, other GPU work +155.84 ms. | `data/breakdowns/aligned/s1-compile-flex-b4.rank0_trace.json` and `s1-fp8-flex-b4`. `notes/TRACES.md`. |
| Do attention backends differ? | 45,492 to 47,661 tokens/s across four backends, two runs each. Only FlexAttention has a loss check. | `t2-attn-*`. `notes/RESULTS.md`, "Attention backends". |
| How does compiled BF16 scale with batch? | 36,194, 46,476, 51,292 and 53,756 tokens/s at one to four sequences. Batches one to three are single runs. | `t2-compile-flex-b1`, `b2`, `b3` (`experiment` `T2-batch`). |

T2's FP8 result is superseded in part by T9 and T10. Read them together.

### T3 · One node, eight GPUs

| Question | Answer | Where |
|---|---|---|
| How many tokens per GPU hide the transfers? | The formula says about 1,400 (27.60 ms of transfers). By the 5% test on the most exposed GPU the share is 20.09%, 6.15%, 4.91% and 3.84% at 4,096, 8,192, 12,288 and 16,384. | `notes/NODE.md`, "NVLink calibration" and "Communication visible in separate profiles". Profiles `s2-always-g8-baseline-s1024-t*`. |
| Which transfers stay exposed? | The first all-gather and the last reduce-scatter: 2.60 and 5.25 ms at 16,384 tokens. The other 51 collectives leave 0.75 ms. | `notes/NODE_COMM.md`, "The two collectives with nothing to hide behind". `data/breakdowns/comm/s2-always-g8-baseline-s1024-t16384.json`. |
| Does keeping the gathered weights help? | Step 111.1 ms releasing them, 103.0 ms keeping them, at 4,096 tokens. | `s2-always-g8-` and `s2-never-g8-baseline-s1024-t4096-r*`. |
| What do full replicas cost? | 151.3 ms against 133.2 ms for one GPU on the same node. | `s2-replicate-g8-` and `s2-replicate-g1-baseline-s1024-t4096`. |
| Why can eight shards beat one GPU per GPU? | Each GPU updates one eighth of the parameters. With that saving removed, the one-GPU step is 93 to 96% of the eight-GPU step from 4,096 tokens up. | `notes/NODE_COMM.md`, "Optimizer work per GPU and the scaling efficiency". |

Two definitions of exposure are in use and they give different numbers. The 5% test uses one GPU's exposed time over its profiled step and takes the largest across GPUs. `notes/NODE_COMM.md` takes, for each collective, the smallest exposed time across GPUs, which removes time a GPU spent waiting for the others. At 8,192 tokens the first gives 6.15% and the second 4.92%.

### T4 · Two and four nodes

| Question | Answer | Where |
|---|---|---|
| What does a second node cost with full bandwidth? | 2 to 3 ms a step at 4,096 to 16,384 tokens per GPU, pinned. | `notes/CLUSTER.md`, "Every rank pinned to its own CPU cores". `s3p-fsdp-n2g16-c8-` against `s3p-node-n1g8-c8-`. |
| How does exposure change with fewer network cards? | 4.7%, 6.6%, 10.9% and 20.0% on the most exposed GPU with 8, 4, 2 and 1 cards per node, at 16,384 tokens. Forecast: 3.9, 5.7, 10.0, 17.5%. | Profiles `s3p-fsdp-n2g16-c{8,4,2,1}-baseline-s1024-t16384`. `notes/CLUSTER.md`, the pinned profile table. |
| What happens from 8 to 32 GPUs? | 115.2, 116.6 and 120.8 ms on 8, 16 and 32 GPUs at 4,096 tokens per GPU, same cluster. 258.9 ms on 32 GPUs with one card per node. | `s4-node-n1g8-c8-`, `s4-pair-n2g16-c8-`, `s4-fsdp-n4g32-c8-` (two runs, averaged), `s4-fsdp-n4g32-c1-`. `notes/WIDE.md`. |
| Did collectives slow as forecast? | Timed alone, a step's collectives take 1.32 times as long on 32 GPUs as on 16 (forecast 1.34). The step grew 1.035 times (forecast 1.13), because most of the added time overlapped computation. | `notes/WIDE.md`, first section. `notes/QUESTIONS.md`, section 1. |
| When does one replica per node help? | With one card per node. On two nodes it saved time. On four nodes at 8,192 tokens it cost time (282.3 against 267.7 ms). | `s3p-hsdp-`, `s4-hsdp-n4g32-c1-`. `notes/CLUSTER.md`, `notes/WIDE.md` "Replicas". |
| Why do unpinned runs disagree? | Without CPU pinning the same run fell into different states, for instance 93.9 and 139.8 ms at 1,024 tokens on one node. | `s3-node-n1g8-c8-baseline-s1024-t1024-r*`. Compare `s3-` with `s3p-`. |

`s3p-` rows come from two clusters. Use the `date` column: Dec 24 is the first two-node cluster, Dec 25 the second. The controls are `T4-control` (one node), `T4-gpu` (one GPU) and `T4-pin` (pinned) in the `experiment` column.

### T5 · The 8B in five layouts

| Question | Answer | Where |
|---|---|---|
| Which layout is fastest for 65,536 tokens on 16 GPUs? | Full sharding, 516.9 ms. One replica per node 547.2, two-way TP 558.6, four-way 616.0, eight-way 692.6. Each is the mean of two runs. | `s5-{fsdp,hsdp,tp2,tp4,tp8}-n2g16-c8-8b-s4096-t4096-r1`, `r2`. `notes/LAYOUTS.md`, first section. |
| Why is tensor parallelism slower? | Its exchanges block the operation waiting for them. Mean exposed time per GPU is 205 ms with eight-way TP and 21 ms with full sharding. | `notes/LAYOUTS.md`, "Where the step goes". Profiles `s5-*-8b-s4096-t4096`. |
| How wrong was the scaling from the 1B? | Step forecast 566 ms, measured 517. Matrix time +9%, attention −26%, other work −28% against forecast. | `notes/LAYOUTS.md`, "How the 8B's compute scaled from the 1B". |
| Does it hold on 32 GPUs? | 518.9, 559.8 and 692.4 ms for full sharding, one replica per node and eight-way TP. One run each. | `s4-{fsdp,hsdp,tp8}-n4g32-c8-8b-s4096-t4096-r1`. `notes/WIDE.md`, last table. |
| Did the layouts reach the same loss? | Not within 1%, and the test cannot say why. A rerun of the baseline reproduced 5.43565 exactly. Changing only the initial weights moved the loss by 3.11% and 1.05%. | `s5-*-loss`, including `-again-loss`, `-init1-loss`, `-init2-loss`. `notes/LAYOUTS.md`, "Loss after 400 steps". |

### T6 · Sequence length

| Question | Answer | Where |
|---|---|---|
| What does a longer sequence cost at a fixed token count? | The step goes from 309.6 ms at sequence length 1,024 to 486.4 ms at 16,384, with 16,384 tokens per GPU throughout. MFU rises from 41.8% to 47.2% because the FLOP count includes attention's quadratic part. | `s5-node-n1g8-c8-baseline-s{1024,2048,4096,8192,16384}-t16384-r1`. `notes/LAYOUTS.md`, "Sequence length". |
| Does attention time grow with the square? | No. The kernel time is 20, 33, 59, 107 and 198 ms against a forecast of 20 to 321. | Same section. `notes/QUESTIONS.md`, section 5. |
| What does activation checkpointing cost? | 603.8 ms against 486.4 at 16,384, with peak memory 26.4 GiB against 48.0. | `s5-node-n1g8-c8-fullac-s16384-t16384-r1`. |

### T7 · Pipelines of the 8B

| Question | Answer | Where |
|---|---|---|
| How close does a pipeline come to full sharding? | Per-GPU throughput is 0.70, 0.85 and 0.96 of full sharding with two stages and 2, 4 and 8 micro-batches, and 0.62 and 0.78 with four stages and 4 and 8. | `s5-pp2m2-`, `s5-pp2m4-`, `s5-pp2m8-`, `s5-pp4m4-`, `s5-pp4m8-`. `notes/LAYOUTS.md`, "Pipelines of the 8B". |
| Why do they beat the textbook bubble formula? | The unpipelined step's own matrix work runs slower beside its transfers, which makes the reference slower. | `notes/QUESTIONS.md`, section 4. `data/calls/s5-fsdp-n2g16-c8-8b-s4096-t4096`. |

Pipeline rows process different global batches (65,536 to 262,144 tokens). Compare `tokens_per_s_per_gpu`, never `step_ms_median`.

### T8 · What hidden communication costs the computation beside it

| Question | Answer | Where |
|---|---|---|
| Do eight busy GPUs slow each other without communication? | No. Eight independent jobs against one alone: 1.003, 1.012 and 0.995. | `s6-solo-g8-*` and `s6-solo-g1-*` (`experiment` `T8-solo`). `notes/CONTENTION.md`, section 2. |
| How much slower is a multiply beside a collective? | In the benchmark at the 1B's 4,096-token shapes: 1.58 times beside all-gathers, 1.63 beside reduce-scatters, 1.71 beside plain copies. | `data/contend/s6-contend-1b-t4096-pause200-r1.json`. `notes/CONTENTION.md`, section 1. |
| What does that cost a real step? | 15.7 ms of extra multiply time at 16,384 tokens per GPU: 22% of the 72.1 ms of hidden communication, 5.0% of the step. | `notes/CONTENTION.md`, section 3. `data/calls/s6-*`. |

Use the benchmark files with `pause200` in the name. Without the pause a GPU is slower for a moment after a burst, and the conditions do not start from the same state.

### T9 · FP8 by subsets of layers

| Question | Answer | Where |
|---|---|---|
| Does the original FP8 result repeat? | Yes. 305.6 ms compiled BF16 and 381.3 ms all-layer FP8 on a second card, a gap of 75.7 ms. | `s7-compile-flex-b4-r*`, `s7-fp8-flex-b4-r*`. `notes/FP8_CONTROLS.md`, sections 1 and 2. |
| Does torchao's size filter fix it? | No. 385.7 ms with the 33 layers it keeps, slower than all 81. Forecast 351. | `s7-fp8-filter-flex-b4-r*`. |
| Is the compiler setting the cause? | No. +0.5 ms. | `s7-compile-casts-flex-b4-r*`. |
| Where does the gap come from? | FP8 on the output head alone adds 60.8 ms. On the 80 block layers 14.3 ms. On the 48 small layers 4.2 ms. | `s7-fp8-head-`, `s7-fp8-nohead-`, `s7-fp8-small-flex-b4-r*`. Section 3. |
| Does TorchTitan's own filter switch work? | No. In 0.3.0 it converts zero layers and reports nothing. | `tests/test_fp8_controls.py`. `notes/FP8.md`, section 1. |

Each figure is a separate comparison against the same BF16 control. They are not parts of one run. Head plus blocks sum to 75.0 ms against 75.7 measured, but the filter's mix does not add up (70.8 by subtraction, 80.2 measured).

### T10 · The output head, compiled

| Question | Answer | Where |
|---|---|---|
| Size, or not being compiled? | Compilation. The same head with the same conversion on the same card took 368.3 ms uncompiled and 300.4 ms compiled. Compiling the head in BF16 moved the step by 0.8 ms. | `s8-fp8-head-flex-b4-r*`, `s8-fp8-head-chead-`, `s8-compile-`, `s8-compile-chead-`. `notes/FP8_HEAD.md`, section 1. |
| Does any FP8 recipe beat compiled BF16? | One. FP8 on the head alone with the head compiled is 7.6 ms (2.5%) faster. All 81 layers with the head compiled are 8.2 ms slower. | `s8-fp8-chead-flex-b4-r*`. |
| What if nothing is compiled? | FP8 on the 80 block layers takes 715.2 ms against 343.7 for BF16. | `s8-fp8-blocks-eager-`, `s8-fused-flex-b4-r*`. |
| What changed in the kernels? | The head's three multiplies take 32.5 ms in BF16 and 18.0 ms in FP8. The three copies of an FP8 tensor are gone. | `data/fp8_head_kernels.json`. `notes/FP8_HEAD.md`, section 3. |
| Does the loss hold? | +0.91% for the head-only recipe, inside the 1% rule on one seed. | `s8-fp8-head-chead-flex-b4-loss`. Section 5. |

The 75.7 ms (T9) and 8.2 ms (T10) all-layer gaps were measured on different cards. The matched evidence is the 67.9 ms head-only pair within T10.

## How numbers are aggregated

The reports do not all combine repeats the same way. Match the report you are checking.

| Where | Rule |
|---|---|
| Every run | `step_ms_median` is computed by taking the median across ranks at each step, discarding warm-up steps, then taking the median over retained steps. The p10 and p90 use the same retained values. Main sweeps retain 60 of 80 steps. Loss runs retain 380 of 400. |
| One GPU (T1, T2, T9, T10) | For the main ladder and FP8 timings use the middle of three run medians. Capacity probes, batch sweeps and exploratory backend comparisons can have fewer repeats. Differences are taken before rounding. |
| Two and four nodes, the 8B (T4, T5, T7) | Where two runs exist, their mean. Many points have one run. |
| Eight independent jobs (T8) | The median across the eight processes of one launch. |
| Profiles | The mean of three profiled steps per GPU (twelve in T8's profiles). Then a statistic across GPUs that the note names: the largest for the 5% test, the mean in the 8B tables. |
| Loss | `final_loss` is the mean of the last 20 steps of a `-loss` run. |
| Throughput | `tokens_per_s_per_gpu` counts distinct text tokens. `mfu_bf16` is a fraction of the dense BF16 peak, also for FP8 runs. |

Before grouping rows, filter out what is not a timing run: keys ending in `-loss`, the `T1-mem` probes (20 steps) and the two `smoke` rows.

## Pitfalls

**In the run table**

- `precision` reads `bfloat16` on FP8 runs too. Identify FP8 by `-fp8-` in the key. For T9 and T10, `notes` records the converted layer count, for instance `float8_layers=33/81`.
- `compile` describes the transformer blocks. For T10 the head's state is `head_compiled=yes` or `no` in `notes`.
- `peak_mem_alloc_gb` and `peak_mem_reserved_gb` are in GiB.
- `global_batch_tokens` grows with the GPU count in the 1B sweeps. A longer step on more GPUs is not slower training. Compare per-GPU throughput or steps at equal tokens per GPU.
- With tensor or pipeline parallelism several GPUs share a batch. `micro_batch` and `tokens_per_gpu_per_microstep` then describe the group. Use `global_batch_tokens`.
- `git_sha` and `bus_bw_gbps` are empty on every row. Bandwidth is in the sweep folders.
- `parity_ok` compares a loss run with its named baseline. It is blank on timing rows and on rows without a baseline.

**In the profiles**

- The five files `data/breakdowns/s1-*.rank0_trace.json` at the top level are the first, uncorrected breakdowns. They report zero matrix time. Use `data/breakdowns/aligned/`.
- A profiled step is not a timing. At 4,096 tokens on eight GPUs the timed step is 111.1 ms and the profiled step 123.1 ms. Use profiles for shares and kernel times.
- `overlapped_comm_ms` is not a part of the step. It ran at the same time as computation that is already counted. The categories that sum to `step_ms` are matrix, attention, optimizer, copy, other, exposed communication and idle.
- Exposed communication includes waiting. A GPU that reaches a collective early waits inside the NCCL kernel for the others, so the most exposed GPU is often an early one, not the one holding the step back.
- Idle and exposed time trade places between GPUs. A late GPU shows the same interval as idle. Add the two before comparing GPUs.
- Kernel totals (`kernel_totals`, `other_kernels`) sum durations, and kernels that overlap are both counted. They do not add up to the step. Divide by the number of profiled steps, and by 1,000 for milliseconds.
- A fused kernel does several jobs. A name containing `clamp` and `exp2` points at FP8 scaling, but the same kernel may also do normalization or an activation.
- Each profile is three steps of one process. Small differences between profiles of the same layout on different clusters are within what `notes/QUESTIONS.md`, section 2, reports.

**Across sessions**

- Unpinned (`s3-`) and pinned (`s3p-`) runs of the same layout differ. Use pinned runs for conclusions, and the unpinned ones only to see the effect of pinning.
- Each cluster has its own controls. Compare `s4-` rows with `s4-node` and `s4-pair`, not with `s3p-`.
- The two FP8 follow-up sessions used different cards. Each repeats its own BF16 control first.
- The one-GPU controls at sequence length 1,024 (`s1-control-`) are from the first one-GPU machine. On the eight-GPU node of T3 a one-GPU control exists at 4,096 and 12,288 tokens only (`s2-replicate-g1-`). The first two-node cluster has its own at 1,024, 4,096 and 16,384 (`s3-gpu-`).

## What the released data cannot recover

- **Raw profiler traces.** Only the summaries above are released. `python -m analysis.review_traces` stops with "No local Stage 1 traces". `python -m analysis.open_questions` runs but skips section 3, the matched-call test in section 4 and section 5. The released `notes/TRACES.md` and `notes/QUESTIONS.md` keep the original results.
- **Per-step timings.** A run has its median, p10 and p90. The exception is `data/step_times.json`, which preserves all 60 retained rank-zero durations for each of the 11 small-batch chart series. Other individual-step distributions are unavailable.
- **Loss curves.** Only the mean of the last 20 steps of each loss run.
- **Which weight each collective carried.** The order and size of collectives are recorded. The mapping to parameters is inferred from the implementation.
- **The cost of the allocator retries in milliseconds.** The probe counts retries. It does not time them.
- **Why the four-node replica result reversed.** It rests on one timing run per layout with no profile.
- **Convergence.** Runs are 80 or 400 steps from random initial weights.
- **Token data and weights.** `data_prep/manifest_2files.json` names the source files. None ship.
- **Independent dating of forecasts.** See rule 5.
- **Anything at other sizes.** FP8 was measured on the 1B at 16,384 tokens per step only. The size filter with a compiled head was not run.

## Verification examples

### Regenerate a report and compare

Ten reports regenerate from the released files and match the published notes exactly. Each command prints Markdown. The comparison writes nothing into `notes/`.

```bash
for pair in pilot_report:RESULTS fp8_cost:FP8 fp8_controls:FP8_CONTROLS fp8_head:FP8_HEAD \
            node_report:NODE node_comm:NODE_COMM cluster_report:CLUSTER wide_report:WIDE \
            layout_report:LAYOUTS contend_report:CONTENTION; do
  uv run --frozen python -m analysis.${pair%%:*} | diff -q - notes/${pair##*:}.md \
    && echo "${pair##*:} identical"
done
```

The contention benchmark has its own summary:

```bash
uv run --frozen python -m bench.contend --summarize data/contend/s6-contend-1b-t4096-pause200-r1.json
```

Its `ratio` column reads 1.584 for `gather`, 1.626 for `scatter` and 1.712 for `copy`.

### Standard-library checks

Each block is self-contained. Run it from the repository root with `python3`.

**1. The ladder and the small-batch floor (T1, T2).** The middle of three medians.

```python
import csv, re, statistics
rows = list(csv.DictReader(open("data/runs.csv")))

def middle(stem, column="step_ms_median"):
    values = [float(r[column]) for r in rows if re.fullmatch(re.escape(stem) + r"-r\d+", r["run_id"])]
    return statistics.median(values)

rate = {k: middle(f"{k}-flex-b4", "tokens_per_s_per_gpu")
        for k in ("t1-base", "t2-fused", "t2-cuda_graphs", "t2-compile", "t2-fp8")}
keys = list(rate)
for before, after in zip(keys, keys[1:]):
    print(f"{after}: {rate[after]:,.0f} tokens/s, {100 * (rate[after] / rate[before] - 1):+.1f}%")
for seq, tokens in ((512, 512), (1024, 1024), (1024, 2048)):
    print(f"{tokens} tokens: {middle(f's1-control-baseline-flex-s{seq}-t{tokens}'):.1f} ms")
```

```text
t2-fused: 48,196 tokens/s, +6.0%
t2-cuda_graphs: 47,834 tokens/s, -0.8%
t2-compile: 53,756 tokens/s, +12.4%
t2-fp8: 42,823 tokens/s, -20.3%
512 tokens: 106.9 ms
1024 tokens: 114.0 ms
2048 tokens: 115.3 ms
```

**2. FP8 by layer subsets and the compiled head (T9, T10).** Differences are taken before rounding, and the layer count comes from the run itself.

```python
import csv, re, statistics
rows = list(csv.DictReader(open("data/runs.csv")))

def middle(stem):
    values = [float(r["step_ms_median"]) for r in rows if re.fullmatch(re.escape(stem) + r"-r\d+", r["run_id"])]
    assert len(values) == 3
    return statistics.median(values)

def layers(stem):
    return next(r["notes"] for r in rows if r["run_id"] == stem + "-r1")

bf16 = middle("s7-compile-flex-b4")
for recipe in ("compile-casts", "fp8-small", "fp8-nohead", "fp8-head", "fp8-filter", "fp8"):
    stem = f"s7-{recipe}-flex-b4"
    print(f"T9 {recipe}: {middle(stem) - bf16:+.1f} ms  [{layers(stem)}]")
head = middle("s7-fp8-head-flex-b4") - bf16
blocks = middle("s7-fp8-nohead-flex-b4") - bf16
print(f"T9 head + blocks: {head + blocks:.1f} ms")

bf16 = middle("s8-compile-flex-b4")
for recipe in ("fp8-head", "compile-chead", "fp8-head-chead", "fp8-chead"):
    stem = f"s8-{recipe}-flex-b4"
    print(f"T10 {recipe}: {middle(stem):.1f} ms, {middle(stem) - bf16:+.1f}  [{layers(stem)}]")
print(f"T10 same head, compiled or not: {middle('s8-fp8-head-flex-b4') - middle('s8-fp8-head-chead-flex-b4'):.1f} ms")
```

```text
T9 compile-casts: +0.5 ms  [float8_layers=0/81 precision_casts=on]
T9 fp8-small: +4.2 ms  [float8_layers=48/81 precision_casts=on]
T9 fp8-nohead: +14.3 ms  [float8_layers=80/81 precision_casts=on]
T9 fp8-head: +60.8 ms  [float8_layers=1/81 precision_casts=on]
T9 fp8-filter: +80.2 ms  [float8_layers=33/81 precision_casts=on]
T9 fp8: +75.7 ms  [float8_layers=81/81 precision_casts=on]
T9 head + blocks: 75.0 ms
T10 fp8-head: 368.3 ms, +60.4  [float8_layers=1/81 precision_casts=on head_compiled=no]
T10 compile-chead: 308.8 ms, +0.8  [float8_layers=0/81 precision_casts=off head_compiled=yes]
T10 fp8-head-chead: 300.4 ms, -7.6  [float8_layers=1/81 precision_casts=on head_compiled=yes]
T10 fp8-chead: 316.1 ms, +8.2  [float8_layers=81/81 precision_casts=on head_compiled=yes]
T10 same head, compiled or not: 67.9 ms
```

**3. Where the FP8 step's time went, and the uncorrected files (T2).**

```python
import json

def mean(path):
    return json.load(open(path))["mean"]

folder = "data/breakdowns/aligned/"
bf16 = mean(folder + "s1-compile-flex-b4.rank0_trace.json")
fp8 = mean(folder + "s1-fp8-flex-b4.rank0_trace.json")
for part in ("matmul_ms", "other_ms", "step_ms"):
    print(f"{part}: {bf16[part]:.2f} -> {fp8[part]:.2f} ({fp8[part] - bf16[part]:+.2f})")
old = mean("data/breakdowns/s1-compile-flex-b4.rank0_trace.json")
print(f"top-level file, not aligned: matmul_ms = {old['matmul_ms']}")
```

```text
matmul_ms: 154.36 -> 84.13 (-70.23)
other_ms: 62.38 -> 218.22 (+155.84)
step_ms: 303.62 -> 384.20 (+80.58)
top-level file, not aligned: matmul_ms = 0.0
```

**4. Exposed communication on one node, by both definitions (T3).**

```python
import json, statistics

def ranks(key, folder="data/breakdowns/"):
    return json.load(open(f"{folder}{key}.json"))["ranks"]

for tokens in (4096, 8192, 12288, 16384):
    key = f"s2-always-g8-baseline-s1024-t{tokens}"
    profile = ranks(key)
    share = max(r["mean"]["exposed_comm_ms"] / r["mean"]["step_ms"] for r in profile)
    step = statistics.mean(r["mean"]["step_ms"] for r in profile)
    least = []      # per profiled step: for each collective, the smallest exposed time across GPUs
    for per_rank in zip(*(r["steps"] for r in ranks(key, "data/breakdowns/comm/"))):
        kinds = [call[0] for call in per_rank[0]]
        times = [min(s[i][2] - s[i][1] - s[i][3] for s in per_rank) / 1000 for i in range(len(kinds))]
        least.append((sum(times), times[kinds.index("AllGather")],
                      times[len(kinds) - 1 - kinds[::-1].index("ReduceScatter")]))
    total, first, last = (statistics.mean(column) for column in zip(*least))
    print(f"{tokens}: most exposed GPU {100 * share:.2f}% of {step:.1f} ms; "
          f"sum of minima {100 * total / step:.2f}%; first gather {first:.2f} ms, last scatter {last:.2f} ms")
```

```text
4096: most exposed GPU 20.09% of 123.1 ms; sum of minima 10.92%; first gather 2.56 ms, last scatter 5.17 ms
8192: most exposed GPU 6.15% of 174.5 ms; sum of minima 4.92%; first gather 2.59 ms, last scatter 5.20 ms
12288: most exposed GPU 4.91% of 244.3 ms; sum of minima 3.58%; first gather 2.62 ms, last scatter 5.21 ms
16384: most exposed GPU 3.84% of 312.1 ms; sum of minima 2.76%; first gather 2.60 ms, last scatter 5.25 ms
```

**5. Fewer network cards on two nodes (T4).**

```python
import json, statistics

def ranks(key, folder="data/breakdowns/"):
    return json.load(open(f"{folder}{key}.json"))["ranks"]

def least(per_rank, operation, index):
    calls = [[end - start - overlap for kind, start, end, overlap in step if kind == operation] for step in per_rank]
    return min(c[index] for c in calls) / 1000

for cards in (8, 4, 2, 1):
    key = f"s3p-fsdp-n2g16-c{cards}-baseline-s1024-t16384"
    share = max(r["mean"]["exposed_comm_ms"] / r["mean"]["step_ms"] for r in ranks(key))
    ends = [least(per_rank, "AllGather", 0) + least(per_rank, "ReduceScatter", -1)
            for per_rank in zip(*(r["steps"] for r in ranks(key, "data/breakdowns/comm/")))]
    print(f"{cards} card{'s' * (cards > 1)}: most exposed GPU {100 * share:.1f}%, first gather + last scatter {statistics.mean(ends):.1f} ms")
```

```text
8 cards: most exposed GPU 4.7%, first gather + last scatter 9.3 ms
4 cards: most exposed GPU 6.6%, first gather + last scatter 15.1 ms
2 cards: most exposed GPU 10.9%, first gather + last scatter 30.3 ms
1 card: most exposed GPU 20.0%, first gather + last scatter 61.5 ms
```

**6. From 8 to 32 GPUs, and the 8B layouts (T4, T5, T7).** Means of the available runs.

```python
import csv, re, statistics
rows = list(csv.DictReader(open("data/runs.csv")))

def runs(stem, column="step_ms_median"):
    return [float(r[column]) for r in rows if re.fullmatch(re.escape(stem) + r"-r\d+", r["run_id"])]

for layout in ("node-n1g8-c8", "pair-n2g16-c8", "fsdp-n4g32-c8", "fsdp-n4g32-c1"):
    values = runs(f"s4-{layout}-baseline-s1024-t4096")
    print(f"1B {layout}: {statistics.mean(values):.1f} ms ({len(values)} run{'s' * (len(values) > 1)})")
for layout in ("fsdp", "hsdp", "tp2", "tp4", "tp8"):
    print(f"8B {layout}: {statistics.mean(runs(f's5-{layout}-n2g16-c8-8b-s4096-t4096')):.1f} ms")
reference = statistics.mean(runs("s5-fsdp-n2g16-c8-8b-s4096-t4096", "tokens_per_s_per_gpu"))
for pipeline, tokens in (("pp2m2", 4096), ("pp2m4", 8192), ("pp2m8", 16384), ("pp4m4", 4096), ("pp4m8", 8192)):
    rate = statistics.mean(runs(f"s5-{pipeline}-n2g16-c8-8b-s4096-t{tokens}", "tokens_per_s_per_gpu"))
    print(f"8B {pipeline}: {rate / reference:.2f} of full sharding per GPU")
```

```text
1B node-n1g8-c8: 115.2 ms (1 run)
1B pair-n2g16-c8: 116.6 ms (1 run)
1B fsdp-n4g32-c8: 120.8 ms (2 runs)
1B fsdp-n4g32-c1: 258.9 ms (1 run)
8B fsdp: 516.9 ms
8B hsdp: 547.2 ms
8B tp2: 558.6 ms
8B tp4: 616.0 ms
8B tp8: 692.6 ms
8B pp2m2: 0.70 of full sharding per GPU
8B pp2m4: 0.85 of full sharding per GPU
8B pp2m8: 0.96 of full sharding per GPU
8B pp4m4: 0.62 of full sharding per GPU
8B pp4m8: 0.78 of full sharding per GPU
```

**7. The loss controls of the 8B (T5).**

```python
import csv
loss = {r["run_id"]: float(r["final_loss"]) for r in csv.DictReader(open("data/runs.csv")) if r["final_loss"]}
stem = "s5-{}-n2g16-c8-8b-s4096-t4096{}-loss"
baseline = loss[stem.format("fsdp", "")]
for layout, tag in (("fsdp", "-again"), ("fsdp", "-init1"), ("fsdp", "-init2"),
                    ("hsdp", ""), ("tp8", ""), ("pp2m2", ""), ("pp4m4", "")):
    value = loss[stem.format(layout, tag)]
    print(f"{layout}{tag}: {value:.5f} ({100 * (value / baseline - 1):+.2f}%)")
```

```text
fsdp-again: 5.43565 (+0.00%)
fsdp-init1: 5.60443 (+3.11%)
fsdp-init2: 5.49247 (+1.05%)
hsdp: 5.36820 (-1.24%)
tp8: 5.49649 (+1.12%)
pp2m2: 5.43819 (+0.05%)
pp4m4: 5.54622 (+2.03%)
```

**8. Sequence length, independent jobs, and the memory probe (T6, T8, T1).**

```python
import csv, json, statistics
rows = {r["run_id"]: r for r in csv.DictReader(open("data/runs.csv"))}

for seq in (1024, 16384):
    r = rows[f"s5-node-n1g8-c8-baseline-s{seq}-t16384-r1"]
    print(f"sequence {seq}: {float(r['step_ms_median']):.1f} ms, MFU {100 * float(r['mfu_bf16']):.1f}%")

for tokens, run in ((4096, "r1"), (4096, "r2"), (16384, "r1")):
    eight = [float(r["step_ms_median"]) for k, r in rows.items() if k.startswith(f"s6-solo-g8-baseline-s1024-t{tokens}-{run}-g")]
    one = float(rows[f"s6-solo-g1-baseline-s1024-t{tokens}-{run}-g0"]["step_ms_median"])
    print(f"{tokens} tokens, {run}: eight independent jobs against one = {statistics.median(eight) / one:.3f}")

for batch in (4, 5):
    records = json.load(open(f"data/memory/s1-b{batch}.json"))["records"]
    start = [r for r in records if r["phase"] == "before_zero_grad"]
    retries = [b["alloc_retries"] - a["alloc_retries"] for a, b in zip(start, start[1:])]
    reserved = {p: statistics.median(r["reserved"] for r in records if r["phase"] == p) / 2**30
                for p in ("before_backward", "after_backward")}
    print(f"batch {batch}: retries per step {retries}, reserved {reserved['before_backward']:.2f} -> {reserved['after_backward']:.2f} GiB")
```

```text
sequence 1024: 309.6 ms, MFU 41.8%
sequence 16384: 486.4 ms, MFU 47.2%
4096 tokens, r1: eight independent jobs against one = 1.003
4096 tokens, r2: eight independent jobs against one = 1.012
16384 tokens, r1: eight independent jobs against one = 0.995
batch 4: retries per step [0, 0, 0], reserved 72.74 -> 72.74 GiB
batch 5: retries per step [2, 2, 2], reserved 75.51 -> 23.40 GiB
```

**9. Calibration (T0).**

```python
import json
for card, name in (("first card", "s1-t0a"), ("second card", "s7-t0a")):
    c = json.load(open(f"data/ceilings/{name}.json"))
    print(f"{card}: BF16 {c['bf16']['rate'] / 1e12:.0f} TFLOP/s, FP8 {c['fp8_e4m3_tensorwise']['rate'] / 1e12:.0f} TFLOP/s, "
          f"copy {c['device_copy']['rate'] / 1e12:.2f} TB/s")

def rate(path, mebibytes):
    results = json.load(open(path))["results"]
    return next(r["out_of_place"]["bus_GB_s"] for r in results if r["bytes"] == mebibytes << 20)

print(f"NVLink, 8 GPUs: all-gather 128 MiB {rate('data/nvlink/all_gather-g8.json', 128):.1f} GB/s, "
      f"reduce-scatter 256 MiB {rate('data/nvlink/reduce_scatter-g8.json', 256):.1f} GB/s")
for cards in (8, 4, 2, 1):
    path = f"data/ib/all_gather-n2g16-c{cards}.json"
    print(f"InfiniBand, {cards} card{'s' * (cards > 1)}: all-gather 64 MiB {rate(path, 64):.1f} GB/s, 512 MiB {rate(path, 512):.1f} GB/s")
```

```text
first card: BF16 762 TFLOP/s, FP8 1396 TFLOP/s, copy 2.98 TB/s
second card: BF16 747 TFLOP/s, FP8 1353 TFLOP/s, copy 2.97 TB/s
NVLink, 8 GPUs: all-gather 128 MiB 300.2 GB/s, reduce-scatter 256 MiB 327.9 GB/s
InfiniBand, 8 cards: all-gather 64 MiB 141.9 GB/s, 512 MiB 308.1 GB/s
InfiniBand, 4 cards: all-gather 64 MiB 135.9 GB/s, 512 MiB 190.8 GB/s
InfiniBand, 2 cards: all-gather 64 MiB 86.3 GB/s, 512 MiB 96.5 GB/s
InfiniBand, 1 card: all-gather 64 MiB 47.4 GB/s, 512 MiB 48.1 GB/s
```

If a block prints something else, the files differ from the release this guide was written against.
