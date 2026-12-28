# Where does training time go?

I profiled short Llama 3 pretraining runs on 1 to 32 H100 SXMs with PyTorch and TorchTitan. Before each experiment I wrote down what I expected to happen. This repository contains the forecasts, 310 recorded runs, profile breakdowns, and the code to check the results.

![Step times on eight, sixteen and thirty-two H100s, including the single-card control](figures/01-scaling.png)

At 4,096 tokens per GPU the 1B step went from **115.2 ms on eight GPUs to 120.8 ms on 32**. Restricting those same 32 GPUs to one InfiniBand card per node took it to **258.9 ms**. Each GPU processed four 1,024-token sequences, so the global batch grew with GPU count.

## Three investigations

| Question | Result on this stack | Follow the evidence |
|---|---|---|
| Where does training time go? | Two large transfers stayed exposed. Even overlapped transfers slowed the matrix multiplications sharing the GPU. | [Eight GPUs](notes/NODE.md) · [Collectives](notes/NODE_COMM.md) · [Two nodes](notes/CLUSTER.md) · [Four nodes](notes/WIDE.md) · [Contention](notes/CONTENTION.md) |
| Why did rowwise FP8 lose on one H100? | Throughput fell 20.3% on the original run. On a second card, the output head alone reproduced 60.8 ms of a 75.7 ms penalty. | [Layer controls](notes/FP8_CONTROLS.md) · [Throughput](notes/RESULTS.md) · [Profiles](notes/TRACES.md) · [Layer sizes and conversion model](notes/FP8.md) |
| How should I split the 8B across 16 GPUs? | For the same 65,536 tokens, full sharding took 516.9 ms. Eight-way tensor parallelism with two shards took 692.6 ms. | [Five layouts, pipelines, sequence length and loss](notes/LAYOUTS.md) · [Follow-up analysis](notes/QUESTIONS.md) |

Start with the [claim-by-claim guide](CLAIMS.md) and [data dictionary](DATA.md). The [prediction log](notes/PREDICTIONS.md) retains the dated hypotheses, corrections and scorecards. It was carried over from the experiment workspace. The publication history begins at export, so its timestamps cannot independently date those forecasts. Read the later measurements alongside early forecasts.

## One layer, 80% of the slowdown

![The 80 block layers in FP8 added 14.3 ms. The output head alone added 60.8 ms. Both compare with compiled BF16.](figures/02-waterfall.png)

The [Dec 28 controls](notes/FP8_CONTROLS.md) repeated the original comparison on another H100, with four 4,096-token sequences per step. Compiled BF16 took 305.6 ms. FP8 on all 81 linear layers took 381.3 ms. Keeping only the 33 layers selected by torchao’s size rule took **385.7 ms**. That rule kept the output head. The [recipe](configs/recipes.py) applied the filter directly because TorchTitan 0.3.0’s built-in switch silently converted zero layers.

The head was the largest linear layer and the only one outside the compiled blocks. These runs leave those two effects confounded. With the head in BF16, the step still took 4.7% longer than compiled BF16, though peak allocated memory fell by 6 GiB. The increases in the chart come from separate experiments against the same control. The final 0.7 ms is the difference between their sum and the measured all-layer increase, calculated before rounding.

## Check the results on a laptop

The charts, predictions, numeric comparisons and CPU training tests need no GPU, model download, tokenized corpus or cloud account. Use Python 3.11 with [uv](https://github.com/astral-sh/uv). From the root of a fresh clone run

```bash
uv sync --frozen --python 3.11
uv run --frozen pytest -q
uv run --frozen python -m analysis.node_forecast --calibrate data/nvlink
uv run --frozen python -m analysis.contend_report
uv run --frozen python -m analysis.fp8_cost
uv run --frozen python -m analysis.fp8_controls
uv run --frozen python -m analysis.figures --out outputs/figures
```

The tests include a tiny model that learns a deterministic sequence on the CPU. The figure command reads the released CSV, JSON summaries and generated tables. [DATA.md](DATA.md) lists which reports can be regenerated and which sections require original traces.

## Repeating GPU runs

These are short performance measurements on rented H100s, using TorchTitan 0.3.0, torch 2.14.0, torchao 0.18.0, CUDA 13.0 and NCCL 2.30.7. See the [GPU environment](data/environment/s1-base.txt). Timed steps and profiler steps come from separate processes. For the main sweeps a 25-step warm-up process preceded an 80-step run. I dropped 20 steps and recorded the median and p10/p90 of 60. Short probes, smoke tests and loss checks have different lengths.

1. Prepare your own training data. The input was a packed stream from two FineWeb-Edu sample files, using the Llama 3.1 tokenizer. You need access to the tokenizer or a compatible local tokenizer JSON. Follow the access terms of the [tokenizer](https://huggingface.co/meta-llama/Llama-3.1-8B) and [dataset](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu). The [manifest](data_prep/manifest_2files.json) records the reference files. No weights, token shards or source documents ship here.
2. On a compatible Linux CUDA machine with the environment above, run the commands below. The first command downloads and tokenizes several GB unless you supply local inputs. The second verifies the reference data. The final two run a baseline block on your GPU and record fresh rows in a separate CSV.

```bash
uv run --frozen python -m data_prep.tokenize --tokenizer meta-llama/Llama-3.1-8B --files 2 --out data/shards
uv run --frozen python -m data_prep.pilot check
mkdir -p outputs logs
B=4 TP_ATTN=flex CSV=outputs/repeat.csv RECORD_ARGS="--provider local" runs/s1.sh t1
```

The t1 block includes warm-ups and repeats. See [the run list](runs/s1.sh) before starting. The reported ladder uses batch four with `TP_ATTN=flex`. To run the next block, keep the same environment variables and replace `t1` with `ladder`. Existing IDs in the selected CSV are skipped. Use a scratch clone for profiling and bandwidth experiments since some blocks write to fixed paths. The [T9 reproduction notes](DATA.md#fp8-controls-on-one-h100) cover the separate follow-up run list and its data requirements.

3. For a focused eight-H100 test independent of the training corpus, run the paused benchmark on an idle node. It launches a distributed job and times the operations with CUDA events.

```bash
.venv/bin/torchrun --standalone --nproc_per_node=8 -m bench.contend \
  --model 1b --tokens 4096 --pause-ms 200 --folder outputs/contend --name repeat
.venv/bin/python -m bench.contend --summarize outputs/contend/repeat.json
```

4. For multi-node work, the [two-node list](runs/s3.sh) includes the 8B and pipeline experiments and the [four-node list](runs/s4.sh) includes same-cluster controls. These lists document the original hardware and are specific to its topology. Read [the cluster notes](DATA.md#cluster-runs) before adapting them.

## Scope

The 1B and 8B are randomly initialized TorchTitan configurations. This study measures performance over short stretches of training. The 1% loss check was meaningful for runs sharing initial weights. Across the 8B layouts even the same seed produced different starting weights, and a same-layout seed control moved loss by up to 3.11%. The measurements do not establish equivalent convergence.

No license has been chosen for this repository.

The related [decode profiling study](https://github.com/ayushgarg70/llm-decode-profiling) follows inference on H100 and B200.
