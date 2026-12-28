# Guide to the article results

These are the keys to check in [runs.csv](data/runs.csv), [profile summaries](data/breakdowns/) and generated reports. Start with `python -m pytest tests/test_article_claims.py tests/test_fp8_cost.py`. Those checks use local data.

## Where does training time go?

| Comparison | Evidence |
|---|---|
| 115.2, 116.6, 120.8 and 258.9 ms | [WIDE](notes/WIDE.md), 4,096 tokens. `s4-node-n1g8-c8`, `s4-pair-n2g16-c8` and `s4-fsdp-n4g32-c8/c1`, baseline, sequence 1,024. Average the two 32-GPU full-bandwidth run medians. |
| 27.60 ms, 1,397 tokens | [NODE](notes/NODE.md), calibrated 8-GPU row. The crossover uses 40% of BF16 peak. The 5% profile test has a different definition. |
| 20.09%, 6.15%, 4.91%, 3.84% | [NODE](notes/NODE.md), `s2-always-g8-baseline-s1024`. The 12,288-token point was added after the first sweep. |
| 53 collectives, 2.60 + 5.25 ms at the ends, 0.75 ms elsewhere | [NODE_COMM](notes/NODE_COMM.md), `t16384`. The end times use the smallest exposed interval per collective. Weight identity is inferred from the implementation and ordering. |
| CPU pinning, eight to one network cards | [CLUSTER](notes/CLUSTER.md), pinned repeats and 16,384-token exposure table. Compare `s3-` and `s3p-`. |
| 32 GPUs, 1.65M tokens/s, the 1.32× collective slowdown | [WIDE](notes/WIDE.md), full bandwidth. [QUESTIONS](notes/QUESTIONS.md) section 1 splits exposed and overlapping time. |
| 1.58× all-gather and 1.71× copy, 72.1 ms hidden and 15.7 ms extra | [CONTENTION](notes/CONTENTION.md), paused benchmark at 4,096, then section 3 at 16,384. The second comparison is between real 1B steps on one node. Only matrix multiplications are matched. |

## Rowwise FP8

| Comparison | Evidence |
|---|---|
| 762 and 1,396 TFLOP/s | [Calibration](data/ceilings/s1-t0a.json). The isolated FP8 inputs were preconverted. |
| Four versus five sequences of 4,096 | [RESULTS](notes/RESULTS.md), `t1-base-flex-b4/b5` and the two [memory diagnostics](data/memory/). |
| 53,756 versus 42,823 tokens/s | [RESULTS](notes/RESULTS.md), `t2-compile-flex-b4` and `t2-fp8-flex-b4`. Three timing medians each, separate `-loss` rows. |
| −70.23 ms matrix, +155.84 ms other | [TRACES](notes/TRACES.md), from [aligned breakdowns](data/breakdowns/aligned/). Fused kernels may do several kinds of work. |
| Layer filter and conversion estimate | [FP8](notes/FP8.md) and [source](analysis/fp8_cost.py). The conversion traffic model and filter analysis are retrospective. There is no filtered timing run. |

## How to split 8B

| Comparison | Evidence |
|---|---|
| 516.9 to 692.6 ms | [LAYOUTS](notes/LAYOUTS.md), `s5-`, `-c8-8b-s4096-t4096`. Average the two medians for each layout. The batch has 65,536 distinct tokens. |
| 302 + 21 versus 155 + 205 ms | [LAYOUTS](notes/LAYOUTS.md), mean over 16 ranks. The first number in each pair is overlapped, the second exposed. |
| 260 operations and 201 ms exposed forecast | [Prediction log](notes/PREDICTIONS.md), Stage 5, and [counting code](analysis/layout_forecast.py). |
| 1,302 ms single-card run and 32-GPU repeats | [LAYOUTS](notes/LAYOUTS.md), single-card paragraph, and [WIDE](notes/WIDE.md), final table. |
| Five pipeline ratios, 76 comparable calls | [LAYOUTS](notes/LAYOUTS.md), pipeline table. [QUESTIONS](notes/QUESTIONS.md), section 4. The comparison uses per-GPU throughput because batch sizes vary. |
| Loss at 400 steps and the two initialization controls | [LAYOUTS](notes/LAYOUTS.md), `again-loss`, `init1-loss` and `init2-loss`. The control limits what can be concluded about parity. |
