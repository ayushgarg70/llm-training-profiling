# Reading the measurements

## Run table

[Each row](data/runs.csv) is a recorded run or one independent process in a solo control. The 335 rows include warm-up checks, calibration probes, repeats and loss runs. Profiles live separately. The [recorder](bench/record.py) defines the schema.

| Fields | Interpretation |
|---|---|
| `run_id`, `date`, `experiment` | Join key, date and experiment family. Reruns usually end in `-r1` or `-r2`. Remove that suffix to find the matching profile when one was captured. Solo processes also have a GPU suffix. |
| `model`, `nodes`, `gpus` | TorchTitan configuration and world size. The independent eight-job control has eight rows with one GPU each. |
| `dp_shard`, `dp_replicate`, `tp`, `pp`, `cp` | Shard, replica, tensor, pipeline and context parallel degrees. A shard degree of −1 lets the framework infer it. |
| `reshard_after_forward`, `precision`, `attention`, `compile`, `cuda_graphs`, `optimizer_impl`, `act_ckpt` | Recipe settings. **Identify rowwise FP8 by `-fp8-` in the run ID.** The surrounding mixed-precision setting remains `bfloat16`. |
| `data`, `micro_batch`, `seq_len`, `grad_accum` | Input source, local batch, tokens per sequence and gradient accumulation count. Synthetic rows are for testing only. |
| `global_batch_tokens`, `tokens_per_gpu_per_microstep` | Distinct text tokens in the global step and normalized per-GPU work. Tensor and pipeline parallel ranks can share a batch. Read `seq_len` alongside token counts. |
| `steps_timed`, `step_ms_median`, `step_ms_p10`, `step_ms_p90` | Retained step count and latency statistics within each run, in milliseconds. Different reports combine repeats differently. |
| `tokens_per_s_per_gpu`, `flops_per_token`, `mfu_bf16` | Per-GPU throughput, estimated training arithmetic per token and utilization as a fraction of dense BF16 peak. The FLOP convention counts full-square attention. |
| `peak_mem_alloc_gb`, `peak_mem_reserved_gb` | PyTorch peak allocated and reserved memory, in **GiB** despite the suffix. |
| `data_wait_ms_median`, `log_freq`, `clock` | Median batch wait in ms, logging interval and timing source. |
| `final_loss`, `parity_baseline`, `parity_ok` | Separate loss comparisons. A blank field means no recorded value. See the initialization control in [LAYOUTS](notes/LAYOUTS.md). |
| `provider`, `preemptible`, `gpu`, `driver`, `cuda`, `nccl`, `torch`, `torchtitan`, `torchao` | Machine class, scheduling and software context. The sessions used Nebius and Together. Comparisons use same-machine controls. |
| `git_sha`, `bus_bw_gbps`, `notes` | The revision field is empty on the original runs. Read the network sweeps for bandwidth in GB/s. The notes field includes card counts and control flags. T9 and T10 record the number of converted layers and the precision-cast setting reported by the model. T10 also records `head_compiled`. |

Two step counts in the original notes need clarification. The 8B loss runs used 400 steps. The recorder retained 380 for timing after dropping 20, then averaged the final 20 loss values. The historical prediction log calls this 380 steps. For the four-node performance runs, 60 of 80 steps determined each median. The public LAYOUTS and WIDE reports use these counts. The prediction log and CSV are unchanged.

## Evidence for the HTML reports

[docs/index.html](docs/index.html) opens the two editions. Both use this run table. The thematic report links to the measurement revision it was checked against. The chronological report adds the [experiment tables](notes/EXPERIMENT_TABLES.md), including the original model estimates, capacity diagnostics, repeats and negative results. The failed batch-six warm-up has no timing row.

[step_times.json](data/step_times.json) maps 11 exact run IDs to 60 consecutive rank-zero step durations in milliseconds per run, after discarding the first 20 steps. These are the points for the lab report’s small-batch figure (`#fig-levels`). Use the full values for statistics. The display caps its horizontal scale at 150 ms. Unlike these rank-zero samples, the CSV uses the median across ranks at each step before computing summary statistics, so medians may differ slightly. These samples cover only the selected runs.

For single-GPU kernels use [the aligned summaries](data/breakdowns/aligned/). The five historical top-level `data/breakdowns/s1-*.rank0_trace.json` files predate the H100 classifier correction. They place matrix work in `other_ms` and show zero `matmul_ms`. Do not pool those five files with their corrected counterparts. The lab index counts 91 top-level summary files, including the historical versions, once each.

## What you can regenerate

Run `python -m analysis.MODULE` from the root inside the pinned environment. The report commands below print Markdown. Keep comparisons in scratch files so the original tables stay available.

| Module | Inputs and output |
|---|---|
| `predict`, `memory`, `node_forecast --calibrate data/nvlink` | Arithmetic and calibration. The original forecasts are in [PREDICTIONS](notes/PREDICTIONS.md). A new forecast may see later controls. |
| `pilot_report`, `fp8_cost` | RESULTS and FP8 from the CSV, calibration, memory diagnostics and aligned one-GPU summaries. |
| `fp8_controls` | FP8_CONTROLS from the 26 T9 rows, earlier controls, aligned profiles, calibrations and the compact kernel totals. All nine sections regenerate without raw traces. |
| `fp8_head` | [FP8_HEAD](notes/FP8_HEAD.md) from 25 T10 rows, earlier controls and the [kernel totals and longest calls](data/fp8_head_kernels.json). Includes the forecast scorecard. |
| `node_report`, `node_comm` | NODE and NODE_COMM from timings, NVLink measurements and the per-rank and per-collective summaries. |
| `cluster_report`, `wide_report`, `layout_report` | CLUSTER, WIDE and LAYOUTS from measured rates, timings, profiles and forecasts. |
| `contend_report` | CONTENTION. Without full traces, the release reads numeric per-call samples under `data/calls`. |
| `figures` | Article figures. The forecast ranges in the ladder are the Dec 20 increments applied to each measured previous rung. The triangle marks the upper prediction for CUDA graphs. |

`data/breakdowns` holds per-rank kernel category times. Use `aligned` for the single-GPU comparisons. In `comm` each collective records the operation, start, end and overlapping computation in microseconds. Each step uses its own window. Compare the share of time without compute on the most exposed rank for the 5% test. Taking the minimum exposed time for each collective across ranks is a separate diagnostic to reduce waiting for peers.

`data/calls` records step index, matrix position, integer kernel identity, duration in microseconds and fraction overlapping NCCL. The integer identity is assigned to identical kernel names within this extraction. [Extractor](analysis/call_samples.py) · [comparisons](analysis/contend_report.py). Use the benchmark files containing `pause200` when checking the isolated slowdown. Those repetitions began after an idle interval. The benchmark uses separate query, key and value multiplies while training combines them.

Full profiler traces and per-step host logs are omitted. Keep the supplied QUESTIONS and TRACES reports. Without the original inputs, running `analysis.open_questions` can succeed with missing sections. Redirecting it over `notes/QUESTIONS.md` would erase those sections. Use a new scratch file for any partial regeneration. [TRACES](notes/TRACES.md) and [QUESTIONS](notes/QUESTIONS.md) preserve the original results. The selected small-step distributions are available in `data/step_times.json`. Recomputing launch correlations and every individual kernel analysis requires the original inputs. You can still check the main conclusions against the included breakdowns, numeric samples and tests. The later QUESTIONS analysis supersedes the early interpretation of the four-node forecast.

## FP8 controls on one H100

The [run list](runs/s7.sh) and [report](notes/FP8_CONTROLS.md) cover 21 timing runs, five loss runs and six separate profiles. For the T9 rows use the `notes` column to verify the conversion count and `precision_casts` setting. The `precision` field stays BF16 even on a model with FP8 layers. The 33-layer recipe applies torchao’s rule to real linear modules on the meta device. See the [test of the built-in switch and the workaround](tests/test_fp8_controls.py).

[Kernel aggregates](data/fp8_kernels.json) contain BF16 and FP8 matrix-call counts over all three profiled steps for two Dec 22 runs and six Dec 28 runs. For the four profiles in section 8, `kernel_totals` also contains the group, shortened kernel name, summed call count and summed duration in microseconds, across those same three steps. Divide calls by the step count and durations by 1,000 times that count to reproduce the per-step table. Sums count both kernels when they overlap. These values answer a different question from elapsed step time.

To regenerate the file on a machine holding all eight original traces, run `python -m analysis.fp8_controls --extract-kernels outputs/fp8-new.json` with a fresh destination under an existing directory. The extractor aligns launches to the step windows before grouping them. The standard report reads the checked-in aggregates.

To repeat the timings, use a dedicated scratch checkout with the pinned Linux GPU environment and a single H100. Place just the first 64 MiB of the reference `00000.bin` in `data/shards/pilot.bin`. The verifier checks the reference digest. Keep the full corpus elsewhere. Run `runs/s7.sh setup` and set `CSV` to a fresh file under `outputs` and `RECORD_ARGS` to your own provider flags. Run the `anchors`, `filter`, `casts` and `where` blocks for the seven recipes, then `loss` for the five loss checks. The `trace` and `t0a` blocks check for existing results, so use clean destinations for new profiles and calibration. Only the first two of the three extra layer splits have profiles. None of the three has a loss run.

## Compiling the output head

The [T10 run list](runs/s8.sh) covers seven recipes with three timing runs each, four loss runs and five separate [aligned profiles](data/breakdowns/aligned/). Each run uses one H100 and 16,384 tokens per step. In the CSV, `compile` describes the blocks. Read `head_compiled=yes` or `head_compiled=no` in `notes` for the output head. The [recorder](bench/record.py) checks those settings against the model.

[The T10 aggregate](data/fp8_head_kernels.json) includes all five T10 profiles and three T9 references. Each entry has three steps. The `kernel_totals` entries group calls by category and shortened kernel name. The `longest_matmul_calls` list retains the twelve longest individual matrix calls across those steps, in descending order. In the two profiles compared in section 3, the first nine calls are the head’s three multiplies per step. Divide their summed durations by 3,000 for milliseconds per step. Kernel sums count overlapping calls separately, while the aligned breakdowns apportion overlapping compute time across categories.

To repeat T10, use the same 64 MiB pilot shard and single-H100 setup as T9 in a fresh scratch checkout. Set `CSV` to a new file and `RECORD_ARGS` to your provider flags. Run `runs/s8.sh setup`, then the `anchors`, `head`, `eager`, `trace` and `loss` blocks in order. The trace block writes standard summaries. To rebuild an aligned summary separately, run `python -m analysis.breakdown "$TRACE" --run-id "$RUN_ID" --expected-steps 3 --align-gpu --out outputs/aligned` with the trace path and its run ID.

The report reads the released aggregates directly. To re-extract them with all eight original traces present, run `python -m analysis.fp8_head --extract-kernels outputs/head-new.json`. Use a fresh destination in an existing directory.

## Cluster runs

[Run lists](runs/) are experiment records for dedicated machines. The original one-node and two-node sweeps live in `s2.sh` and `s3.sh`. The 8B study is in the `s5-` blocks of `s3.sh`. See `s4.sh` for four nodes and `s6.sh` for the independent controls.

Use identical environments and paths on each worker. The distributed launcher assumes an isolated set of nodes with verified SSH access, rsync, one GPU per process and a reachable network interface. The [setup check](scripts/setup_cluster.sh) expects eight active InfiniBand cards per node, Open MPI with headers, NVLink, and the v2.22.0 nccl-tests source archive at `outputs/nccl-tests-2.22.0.tar.gz`. The [build script](scripts/setup_nccl.sh) checks its digest. The check expects the verified first 128 MiB of the reference shard as `data/shards/node.bin` on each node, or 256 MiB for four nodes. Keep it separate from the full corpus. The original pinned runs used 16 adjacent CPU cores per GPU. Adapt placement to the host.

Set `CSV` to a new file, `RECORD_ARGS` to the provider flags matching your run and `STOP_AT` to an absolute Unix cutoff time for the blocks that require it. A start-time check cannot terminate a rental. Manage worker cleanup and resource lifetime yourself. Run the benchmarks in a scratch copy so that existing IDs, traces and calibration files cannot be reused inadvertently.
