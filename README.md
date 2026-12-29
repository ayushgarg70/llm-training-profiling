# Where does training time go?

Two reports on Llama 3 pretraining with PyTorch and TorchTitan, based on **335 recorded runs on 1 to 32 H100 SXMs**. The measurements cover one-GPU performance, FP8 conversion, communication overlap, network scaling and 8B layouts.

## Read the reports

| Edition | Where to start | Standalone HTML |
|---|---|---|
| **Technical report** · 20 figures | Findings by topic, with links to evidence | [Download](https://raw.githubusercontent.com/ayushgarg70/llm-training-profiling/main/docs/report/index.html) · [Source](reporting/report/content/) |
| **Chronological lab report** · 34 figures | T0 through T10 in execution order, with forecasts, controls, run search and source tables | [Download](https://raw.githubusercontent.com/ayushgarg70/llm-training-profiling/main/docs/lab/index.html) · [Source](reporting/lab/content/) |

Save either HTML file and open it locally. GitHub may display the HTML as text. In a clone, open [docs/index.html](docs/index.html) in a browser to choose an edition. The charts and tables work offline. See [reporting](reporting/README.md) for rebuild instructions.

## Ask a follow-up question

Open this repository in **Claude Code or Codex**. The [reader guide](GUIDE.md) maps questions to runs, profile summaries, source code and CPU checks. For example, ask

> Why did the output projection reproduce 60.8 ms of the T9 penalty, yet improve on BF16 in T10? Compute both comparisons from the run table. Cite the run IDs and explain which baselines can be compared.

The lookup tool needs only Python 3.11 or 3.12. Run it at the repository root.

```bash
python3 -m analysis.reader --list
python3 -m analysis.reader --section report:overlap
python3 -m analysis.reader --section lab:t10
python3 -m analysis.reader --figure lab:fp8headsteps
python3 -m analysis.reader --run s8-fp8-head-chead-flex-b4-r1
python3 -m analysis.reader --search "60.8"
```

## Measurements at a glance

![Step times on eight, sixteen and thirty-two H100s, including the single-card control](figures/01-scaling.png)

At 4,096 tokens per GPU the 1B step went from **115.2 ms on eight GPUs to 120.8 ms on 32**. Restricting those same 32 GPUs to one InfiniBand card per node took it to **258.9 ms**. Each GPU processed four 1,024-token sequences, so the global batch grew with GPU count.

## Three investigations

| Question | Result on this stack | Follow the evidence |
|---|---|---|
| Where does training time go? | Two large transfers stayed exposed. Even overlapped transfers slowed the matrix multiplications sharing the GPU. | [Eight GPUs](notes/NODE.md) · [Collectives](notes/NODE_COMM.md) · [Two nodes](notes/CLUSTER.md) · [Four nodes](notes/WIDE.md) · [Contention](notes/CONTENTION.md) |
| When did rowwise FP8 win on one H100? | Throughput fell 20.3% on the original run. Compiling the output head and using FP8 only there gave a **2.5% shorter step** than the fastest BF16 control on the same card. | [Layer controls](notes/FP8_CONTROLS.md) · [Compiling the head](notes/FP8_HEAD.md) · [Throughput](notes/RESULTS.md) · [Profiles](notes/TRACES.md) · [Conversion model](notes/FP8.md) |
| How should I split the 8B across 16 GPUs? | For the same 65,536 tokens, full sharding took 516.9 ms. Eight-way tensor parallelism with two shards took 692.6 ms. | [Five layouts, pipelines, sequence length and loss](notes/LAYOUTS.md) · [Follow-up analysis](notes/QUESTIONS.md) |

Start with the [claim-by-claim guide](CLAIMS.md) and [data dictionary](DATA.md). The [prediction log](notes/PREDICTIONS.md) retains the dated hypotheses, corrections and scorecards. It was carried over from the experiment workspace. The publication history begins at export, so its timestamps cannot independently date those forecasts. Read the later measurements alongside early forecasts.

## FP8 on the output projection

![The 80 block layers in FP8 added 14.3 ms. The output head alone added 60.8 ms. Both compare with compiled BF16.](figures/02-waterfall.png)

The [Dec 28 controls](notes/FP8_CONTROLS.md) repeated the original comparison on another H100, with four 4,096-token sequences per step. Compiled BF16 took 305.6 ms. FP8 on all 81 linear layers took 381.3 ms. Keeping only the 33 layers selected by torchao’s size rule took **385.7 ms**. That rule kept the output head. The [recipe](configs/recipes.py) applied the filter directly because TorchTitan 0.3.0’s built-in switch silently converted zero layers.

A separate run converting the head alone reproduced 60.8 ms of the 75.7 ms slowdown. The chart compares separate runs against the same control. The final 0.7 ms is the difference between the sum of the two increases and the measured all-layer increase, calculated before rounding.

## Compiling the output projection

The head was the largest linear layer and the only one outside the compiled blocks. On a third H100 I kept its dimensions fixed and added [one compile call](harness/trainer.py). With FP8 on the head alone, the step fell from **368.3 to 300.4 ms**. Compiling the head in BF16 moved the step from 308.0 to 308.8 ms.

![Head-only FP8 on card 3 went from 60.4 ms slower to 7.6 ms faster than compiled BF16. All-layer FP8 still took 8.2 ms longer with the head compiled.](figures/02-compiled.png)

In the [profiles](notes/FP8_HEAD.md), the head’s three multiplies took 32.5 ms per step in BF16 and 18.0 ms in FP8. The three separate FP8 copies disappeared. The winning recipe used 47 GiB, effectively level with BF16. Converting all 81 layers took 316.1 ms and used 41 GiB.

The head-only recipe finished 0.91% above the unoptimized baseline on my 400-step loss check. It cleared my 1% cutoff on one seed. Longer training and the size filter with a compiled head remain untested.

## Check the results on a laptop

The charts, predictions, numeric comparisons and CPU training tests need no GPU, model download, tokenized corpus or cloud account. Use Python 3.11 with [uv](https://github.com/astral-sh/uv). From the root of a fresh clone run

```bash
uv sync --frozen --python 3.11
uv run --frozen pytest -q
uv run --frozen python -m analysis.node_forecast --calibrate data/nvlink
uv run --frozen python -m analysis.contend_report
uv run --frozen python -m analysis.fp8_cost
uv run --frozen python -m analysis.fp8_controls
uv run --frozen python -m analysis.fp8_head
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

The t1 block includes warm-ups and repeats. See [the run list](runs/s1.sh) before starting. The reported ladder uses batch four with `TP_ATTN=flex`. To run the next block, keep the same environment variables and replace `t1` with `ladder`. Existing IDs in the selected CSV are skipped. Use a scratch clone for profiling and bandwidth experiments since some blocks write to fixed paths. The [T9 layer controls](DATA.md#fp8-controls-on-one-h100) and [T10 compilation tests](DATA.md#compiling-the-output-head) use separate run lists and a smaller input shard.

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
